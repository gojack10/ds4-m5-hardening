#!/usr/bin/env python3
"""Unified, generalizable ds4 optimization harness.

Provides:
  receipt  - Precomputed raw environment, deployment, GGUF, telemetry,
             m5-max-dashboard, and SiftText map facts (read-only, no GPU).
  lease    - Fail-closed exclusive GPU lease wrapper around /tmp/gpu-lease.lock
             and managed :8002 idle checks.
  decode   - Production-matched decode benchmarking (single run, counterbalanced
             two-phase per-step --toggle, or cross-binary A/B/B/A).
  prefill  - Production-matched prefill benchmarking (single run, ABBA/interleaved
             --toggle via metal_prefill_variant_bench, or cross-binary A/B/B/A).
  verify   - Multi-level correctness checks: two-session determinism, full-logit
             toggle diff (KEEP_GOING), and cross-binary per-step logit-hash parity.
  timeline - Metal per-kernel encoder timeline (resolved PSO names, zero whitelist).
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

HOME = Path.home()
DEFAULT_REPO = HOME / "ds4"
STATE_DIR = HOME / ".dsv4"
PROFILE_DIR = STATE_DIR / "profile"
WRAPPER_PATH = STATE_DIR / "dsv4-server-wrapper.sh"
DESIRED_MODEL_PATH = STATE_DIR / "desired-model"
GPU_LEASE_LOCK = Path("/tmp/gpu-lease.lock")
PI_AGENT_DIR = HOME / ".pi" / "agent"
MANAGED_SWITCH_PATH = PI_AGENT_DIR / "managed_switch.py"
SIFTTEXT_HOME = HOME / "sifttext"
DS4_SIFTTEXT_ROOT = "f8bc33ea-ad61-4e3f-9dd5-dd3be05c5733"

if str(PI_AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(PI_AGENT_DIR))

# GGUF v3 type metadata matching ds4.c gguf_types[]
GGUF_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("f32", 1, 4),
    1: ("f16", 1, 2),
    2: ("q4_0", 32, 18),
    3: ("q4_1", 32, 20),
    6: ("q5_0", 32, 22),
    7: ("q5_1", 32, 24),
    8: ("q8_0", 32, 34),
    9: ("q8_1", 32, 40),
    10: ("q2_k", 256, 84),
    11: ("q3_k", 256, 110),
    12: ("q4_k", 256, 144),
    13: ("q5_k", 256, 176),
    14: ("q6_k", 256, 210),
    15: ("q8_k", 256, 292),
    16: ("iq2_xxs", 256, 66),
    17: ("iq2_xs", 256, 74),
    18: ("iq3_xxs", 256, 98),
    19: ("iq1_s", 256, 110),
    20: ("iq4_nl", 256, 50),
    21: ("iq3_s", 256, 110),
    22: ("iq2_s", 256, 82),
    23: ("iq4_xs", 256, 136),
    24: ("i8", 1, 1),
    25: ("i16", 1, 2),
    26: ("i32", 1, 4),
    27: ("i64", 1, 8),
    28: ("f64", 1, 8),
    29: ("iq1_m", 256, 56),
    30: ("bf16", 1, 2),
    39: ("mxfp4", 32, 17),
}

GGUF_SCALAR_FMTS: dict[int, tuple[str, int]] = {
    0: ("<B", 1),
    1: ("<b", 1),
    2: ("<H", 2),
    3: ("<h", 2),
    4: ("<I", 4),
    5: ("<i", 4),
    6: ("<f", 4),
    7: ("<?", 1),
    10: ("<Q", 8),
    11: ("<q", 8),
    12: ("<d", 8),
}


def run_capture(cmd: list[str], cwd: Path | None = None, timeout: float = 30.0) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except Exception as exc:
        return -1, "", str(exc)


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fp:
        while True:
            chunk = fp.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    xs = sorted(values)
    idx = (len(xs) - 1) * p
    lo = int(idx)
    hi = min(lo + 1, len(xs) - 1)
    frac = idx - lo
    return round(xs[lo] * (1.0 - frac) + xs[hi] * frac, 3)


def mean_round(values: list[float], digits: int = 3) -> float | None:
    return round(statistics.mean(values), digits) if values else None


def find_dashboard_bin() -> str | None:
    found = shutil.which("m5-max-dashboard")
    if found:
        return found
    candidate = HOME / ".nix-profile/bin/m5-max-dashboard"
    return str(candidate) if candidate.is_file() else None


def find_sifttext_bin() -> str | None:
    found = shutil.which("sifttext")
    if found:
        return found
    candidate = HOME / ".local/share/sifttext/sifttext"
    return str(candidate) if candidate.is_file() else None


def capture_dashboard_once(timeout: float = 10.0) -> dict[str, Any]:
    dash = find_dashboard_bin()
    if not dash:
        return {"error": "m5-max-dashboard not found"}
    rc, out, err = run_capture([dash, "--once", "--json"], timeout=timeout)
    if rc != 0 or not out.strip():
        return {"error": f"m5-max-dashboard exited {rc}: {err.strip()}"}
    try:
        return json.loads(out)
    except json.JSONDecodeError as exc:
        return {"error": f"invalid dashboard json: {exc}"}


class DashboardRecorder:
    """Record 1 Hz raw m5-max-dashboard --watch --json samples to machine.jsonl."""

    def __init__(self, out_path: Path):
        self.out_path = out_path
        self.proc: subprocess.Popen[str] | None = None
        self.thread: threading.Thread | None = None
        self.samples: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def start(self) -> None:
        dash = find_dashboard_bin()
        if not dash:
            return
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.proc = subprocess.Popen(
            [dash, "--watch", "--json"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self.thread = threading.Thread(target=self._pump, daemon=True)
        self.thread.start()

    def _pump(self) -> None:
        assert self.proc is not None and self.proc.stdout is not None
        with self.out_path.open("a", encoding="utf-8") as fp:
            for line in self.proc.stdout:
                if not line.strip():
                    continue
                fp.write(line)
                fp.flush()
                try:
                    parsed = json.loads(line)
                except json.JSONDecodeError:
                    continue
                with self._lock:
                    self.samples.append(parsed)

    def stop(self) -> dict[str, Any]:
        if self.proc is not None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=3)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
        if self.thread is not None:
            self.thread.join(timeout=2)
        with self._lock:
            if not self.samples:
                return capture_dashboard_once()
            # Pick the raw sample with peak GPU activity so dashboard_during.json
            # captures active compute rather than startup/load; falls back to midpoint.
            best = max(
                self.samples,
                key=lambda s: float((s.get("gpu") or {}).get("active_pct") or -1.0),
            )
            if float((best.get("gpu") or {}).get("active_pct") or -1.0) >= 0.0:
                return best
            return self.samples[len(self.samples) // 2]


def _expand_shell_vars(text: str, env_vars: dict[str, str]) -> str:
    def repl(match: re.Match[str]) -> str:
        name = match.group(1) or match.group(2)
        return env_vars.get(name, match.group(0))

    return re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)", repl, text)


def parse_wrapper_config(selected_model: str | None = None) -> dict[str, Any]:
    desired = None
    if DESIRED_MODEL_PATH.is_file():
        desired = DESIRED_MODEL_PATH.read_text(encoding="utf-8").strip()
    target = selected_model or desired or "ds41"
    wrapper_real = WRAPPER_PATH.resolve() if WRAPPER_PATH.exists() else (DEFAULT_REPO / "deployment/dsv4-server-wrapper.sh")
    raw = wrapper_real.read_text(encoding="utf-8")

    # Join backslash-continued lines for clean statement parsing.
    logical_lines: list[str] = []
    buf = ""
    for line in raw.splitlines():
        stripped = line.strip()
        if not buf and (not stripped or stripped.startswith("#")):
            continue
        if stripped.endswith("\\"):
            buf += stripped[:-1].rstrip() + " "
        else:
            buf += stripped
            logical_lines.append(buf.strip())
            buf = ""
    if buf:
        logical_lines.append(buf.strip())

    vars_map: dict[str, str] = {"HOME": str(HOME)}
    case_stack: list[tuple[str, bool]] = []  # (case_var, branch_active)
    env_exports: dict[str, str] = {}
    exec_argv: list[str] = []

    def in_active_context() -> bool:
        return all(active for _, active in case_stack)

    for line in logical_lines:
        m_case = re.match(r'^case\s+"?\$(\w+)"?\s+in$', line)
        if m_case:
            case_stack.append((m_case.group(1), False))
            continue
        if line == "esac":
            if case_stack:
                case_stack.pop()
            continue
        if case_stack and line.endswith(")") and not line.startswith("if "):
            patterns = [p.strip() for p in line[:-1].split("|")]
            case_var = case_stack[-1][0]
            val = target if case_var == "desired" else vars_map.get(case_var, "")
            matched = any(p == val or p == "*" for p in patterns)
            # Only activate if all outer cases are active.
            outer_ok = all(active for _, active in case_stack[:-1])
            case_stack[-1] = (case_var, outer_ok and matched)
            continue
        if line == ";;":
            if case_stack:
                case_stack[-1] = (case_stack[-1][0], False)
            continue
        if not in_active_context():
            continue

        # Default assignment: : "${VAR:=VAL}"
        m_def = re.match(r'^:\s*"?\$\{(\w+):=([^}]+)\}"?$', line)
        if m_def:
            vars_map.setdefault(m_def.group(1), _expand_shell_vars(m_def.group(2), vars_map))
            continue
        # Export assignment: export VAR=VAL or export VAR
        if line.startswith("export "):
            for tok in shlex.split(line[len("export "):]):
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    v_exp = _expand_shell_vars(v, vars_map)
                    vars_map[k] = v_exp
                    env_exports[k] = v_exp
                else:
                    if tok in vars_map:
                        env_exports[tok] = vars_map[tok]
            continue
        if line.startswith("unset "):
            for tok in shlex.split(line[len("unset "):]):
                env_exports.pop(tok, None)
            continue
        if line.startswith("exec "):
            tokens = shlex.split(line[len("exec "):])
            exec_argv = [_expand_shell_vars(t, vars_map) for t in tokens]
            continue
        m_assign = re.match(r'^([A-Za-z_][A-Za-z0-9_]*)=(.*)$', line)
        if m_assign:
            k, v = m_assign.group(1), m_assign.group(2).strip()
            if (v.startswith('"') and v.endswith('"')) or (v.startswith("'") and v.endswith("'")):
                v = v[1:-1]
            if not v.startswith("$("):
                vars_map[k] = _expand_shell_vars(v, vars_map)

    model_id = vars_map.get("model_id", target)
    binary = vars_map.get("binary")
    runtime = vars_map.get("runtime")
    model_path = vars_map.get("model")

    # Parse structured flags from exec_argv (skipping binary itself).
    args_only = exec_argv[1:] if exec_argv else []
    steering_file = None
    steering_strength = None
    steering_positive_only = False
    ssd_streaming = False
    cache_experts_arg = None
    power_arg = None
    ctx_arg = None
    i = 0
    while i < len(args_only):
        a = args_only[i]
        if a == "--dir-steering-file" and i + 1 < len(args_only):
            steering_file = args_only[i + 1]
            i += 2
            continue
        if a == "--dir-steering-strength" and i + 1 < len(args_only):
            steering_strength = args_only[i + 1]
            i += 2
            continue
        if a == "--dir-steering-positive-only":
            steering_positive_only = True
            i += 1
            continue
        if a == "--ssd-streaming":
            ssd_streaming = True
            i += 1
            continue
        if a == "--ssd-streaming-cache-experts" and i + 1 < len(args_only):
            cache_experts_arg = args_only[i + 1]
            i += 2
            continue
        if a == "--power" and i + 1 < len(args_only):
            power_arg = args_only[i + 1]
            i += 2
            continue
        if a == "--ctx" and i + 1 < len(args_only):
            ctx_arg = args_only[i + 1]
            i += 2
            continue
        i += 1

    pinned_sha = None
    try:
        import managed_switch
        cfg = managed_switch.MODELS.get(model_id)
        if cfg:
            pinned_sha = cfg.get("sha")
    except Exception:
        pass

    bin_path = Path(binary) if binary else None
    bin_sha = sha256_file(bin_path) if bin_path else None
    bin_mtime = (
        dt.datetime.fromtimestamp(bin_path.stat().st_mtime, tz=dt.timezone.utc).isoformat()
        if bin_path and bin_path.is_file()
        else None
    )
    model_size = Path(model_path).stat().st_size if model_path and Path(model_path).is_file() else None

    return {
        "desired_model": desired,
        "selected_model": model_id,
        "wrapper_path": str(wrapper_real),
        "binary": binary,
        "binary_exists": bool(bin_path and bin_path.is_file()),
        "binary_sha256": bin_sha,
        "binary_mtime": bin_mtime,
        "pinned_sha256": pinned_sha,
        "sha_matches_pin": (bin_sha == pinned_sha) if (bin_sha and pinned_sha) else None,
        "runtime": runtime,
        "model_path": model_path,
        "model_size_bytes": model_size,
        "env": env_exports,
        "exec_argv": exec_argv,
        "flags": {
            "ssd_streaming": ssd_streaming,
            "cache_experts": cache_experts_arg,
            "power": int(power_arg) if power_arg and power_arg.isdigit() else None,
            "ctx": int(ctx_arg) if ctx_arg and ctx_arg.isdigit() else None,
            "steering": {
                "file": steering_file,
                "strength": float(steering_strength) if steering_strength else None,
                "positive_only": steering_positive_only,
            }
            if steering_file
            else None,
        },
    }


def _gguf_read_str(fp) -> str:
    n = struct.unpack("<Q", fp.read(8))[0]
    return fp.read(n).decode("utf-8", errors="replace")


def _gguf_skip_or_read_value(fp, vtype: int, keep: bool) -> Any:
    if vtype == 8:  # string
        n = struct.unpack("<Q", fp.read(8))[0]
        if keep and n <= 1024:
            return fp.read(n).decode("utf-8", errors="replace")
        fp.seek(n, os.SEEK_CUR)
        return None
    if vtype == 9:  # array
        elem_type, count = struct.unpack("<IQ", fp.read(12))
        if elem_type in GGUF_SCALAR_FMTS:
            _, sz = GGUF_SCALAR_FMTS[elem_type]
            fp.seek(sz * count, os.SEEK_CUR)
            return {"array_len": count, "elem_type": elem_type} if keep else None
        if elem_type == 8:
            for _ in range(count):
                n = struct.unpack("<Q", fp.read(8))[0]
                fp.seek(n, os.SEEK_CUR)
            return {"array_len": count, "elem_type": "string"} if keep else None
        for _ in range(count):
            _gguf_skip_or_read_value(fp, elem_type, False)
        return {"array_len": count, "elem_type": elem_type} if keep else None
    fmt, sz = GGUF_SCALAR_FMTS[vtype]
    raw = fp.read(sz)
    return struct.unpack(fmt, raw)[0] if keep else None


def read_gguf_constants(model_path: str | None, flags: dict[str, Any], env_exports: dict[str, str]) -> dict[str, Any]:
    if not model_path or not Path(model_path).is_file():
        return {"error": f"model file missing: {model_path}"}
    p = Path(model_path)
    kv: dict[str, Any] = {}
    layer_exps: dict[int, dict[str, tuple[str, int, int, int]]] = {}
    engram_bytes = 0
    total_routed_bytes = 0
    non_routed_bytes = 0
    with p.open("rb") as fp:
        magic = fp.read(4)
        if magic != b"GGUF":
            return {"error": f"not a GGUF file: {magic!r}"}
        version, n_tensors, n_kv = struct.unpack("<IQQ", fp.read(20))
        for _ in range(n_kv):
            key = _gguf_read_str(fp)
            vtype = struct.unpack("<I", fp.read(4))[0]
            # Keep all scalar/short-string metadata plus token array length; skip huge blobs.
            keep = (vtype in GGUF_SCALAR_FMTS) or (vtype == 8) or (key == "tokenizer.ggml.tokens")
            val = _gguf_skip_or_read_value(fp, vtype, keep)
            if keep and val is not None:
                kv[key] = val
        for _ in range(n_tensors):
            name = _gguf_read_str(fp)
            ndim = struct.unpack("<I", fp.read(4))[0]
            dims = struct.unpack(f"<{ndim}Q", fp.read(8 * ndim))
            ttype, _offset = struct.unpack("<IQ", fp.read(12))
            tname, blk_elems, blk_bytes = GGUF_TYPES.get(ttype, (f"type_{ttype}", 1, 1))
            elems = 1
            for d in dims:
                elems *= d
            nbytes = (elems // blk_elems) * blk_bytes if blk_elems else 0
            m_exp = re.match(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$", name)
            if m_exp:
                il = int(m_exp.group(1))
                kind = m_exp.group(2)
                n_exp = int(dims[-1]) if ndim >= 3 else 1
                per_exp = nbytes // n_exp if n_exp else 0
                layer_exps.setdefault(il, {})[kind] = (tname, per_exp, nbytes, n_exp)
                total_routed_bytes += nbytes
            elif "engram" in name.lower() or "ngram" in name.lower():
                engram_bytes += nbytes
            else:
                non_routed_bytes += nbytes

    arch = kv.get("general.architecture", "")

    def get_arch_kv(*suffixes: str) -> Any:
        for suffix in suffixes:
            if arch and f"{arch}.{suffix}" in kv:
                return kv[f"{arch}.{suffix}"]
            for k, v in kv.items():
                if k.endswith(f".{suffix}"):
                    return v
        return None

    vocab = get_arch_kv("vocab_size")
    if vocab is None and isinstance(kv.get("tokenizer.ggml.tokens"), dict):
        vocab = kv["tokenizer.ggml.tokens"].get("array_len")

    per_layer_expert_bytes: dict[int, int] = {}
    quant_hist: dict[str, int] = {}
    tensor_experts: int | None = None
    for il, parts in sorted(layer_exps.items()):
        if {"gate", "up", "down"}.issubset(parts.keys()):
            per_layer_expert_bytes[il] = parts["gate"][1] + parts["up"][1] + parts["down"][1]
            if tensor_experts is None:
                tensor_experts = parts["gate"][3]
            sig = f"gate={parts['gate'][0]},up={parts['up'][0]},down={parts['down'][0]}"
            quant_hist[sig] = quant_hist.get(sig, 0) + 1

    uniform_expert_bytes = None
    if per_layer_expert_bytes:
        first_il = min(per_layer_expert_bytes.keys())
        uniform_expert_bytes = per_layer_expert_bytes[first_il]
    boosted_layers = (
        [il for il, b in per_layer_expert_bytes.items() if b != uniform_expert_bytes]
        if uniform_expert_bytes is not None
        else []
    )

    cache_est: dict[str, Any] = {}
    if uniform_expert_bytes and uniform_expert_bytes > 0:
        cache_arg = flags.get("cache_experts")
        if cache_arg:
            m_gb = re.match(r"^(\d+(?:\.\d+)?)\s*[gG][bB]?$", cache_arg)
            if m_gb:
                cache_est["configured_cache_gib"] = float(m_gb.group(1))
                cache_est["configured_slots_upper_bound"] = int((float(m_gb.group(1)) * (1 << 30)) // uniform_expert_bytes)
            elif cache_arg.isdigit():
                cache_est["configured_slots"] = int(cache_arg)
        for env_key, label in (
            ("DS4_METAL_STREAMING_DECODE_CACHE_EXTENSION_EXTRA_GIB", "decode_ext_extra_slots"),
            ("DS4_METAL_STREAMING_DECODE_CACHE_EXTENSION_PREFILL_KEEP_GIB", "prefill_keep_slots"),
        ):
            val = env_exports.get(env_key)
            if val and val.isdigit():
                cache_est[label] = int((int(val) << 30) // uniform_expert_bytes)

    compact_kv = {
        k: v
        for k, v in kv.items()
        if k != "tokenizer.ggml.tokens" and not isinstance(v, dict)
    }

    return {
        "gguf_version": version,
        "file_size_bytes": p.stat().st_size,
        "tensor_count": n_tensors,
        "architecture": arch or None,
        "name": kv.get("general.name"),
        "quantization": get_arch_kv("quantization"),
        "layers": get_arch_kv("block_count", "num_hidden_layers") or (len(per_layer_expert_bytes) or None),
        "experts": get_arch_kv("expert_count", "n_routed_experts") or tensor_experts,
        "experts_used": get_arch_kv("expert_used_count", "num_experts_per_tok"),
        "embedding_length": get_arch_kv("embedding_length", "hidden_size"),
        "expert_feed_forward_length": get_arch_kv("expert_feed_forward_length", "moe_intermediate_size"),
        "context_length": get_arch_kv("context_length", "max_position_embeddings"),
        "vocab_size": vocab,
        "routed_layers_count": len(per_layer_expert_bytes),
        "uniform_per_expert_bytes": uniform_expert_bytes,
        "uniform_per_expert_mib": round(uniform_expert_bytes / (1 << 20), 3) if uniform_expert_bytes else None,
        "routed_quant_signatures": quant_hist,
        "off_slab_routed_layers": boosted_layers,
        "total_routed_expert_bytes": total_routed_bytes,
        "total_routed_expert_gib": round(total_routed_bytes / (1 << 30), 2),
        "non_routed_weight_bytes": non_routed_bytes,
        "non_routed_weight_gib": round(non_routed_bytes / (1 << 30), 2),
        "engram_bytes": engram_bytes,
        "engram_gib": round(engram_bytes / (1 << 30), 2),
        "cache_slot_estimates": cache_est,
        "gguf_kv": compact_kv,
    }


def _file_span_stats(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"path": str(path), "exists": False}
    size = path.stat().st_size
    first_ts = None
    last_ts = None
    first_line = None
    last_line = None
    lines: int | None = None
    with path.open("rb") as fp:
        first_line = fp.readline()
        if size <= 64 * 1024 * 1024 or path.name.startswith("tokens"):
            fp.seek(0)
            lines = 0
            while True:
                buf = fp.read(1 << 20)
                if not buf:
                    break
                lines += buf.count(b"\n")
        if size > 0:
            tail_bytes = min(size, 65536)
            fp.seek(size - tail_bytes)
            chunk = fp.read(tail_bytes)
            non_empty = [ln for ln in chunk.splitlines() if ln.strip()]
            if non_empty:
                last_line = non_empty[-1]
    for raw, target in ((first_line, "first"), (last_line, "last")):
        if not raw:
            continue
        try:
            obj = json.loads(raw.decode("utf-8", errors="replace"))
            ts = obj.get("ts", obj.get("sampled_at"))
            if target == "first":
                first_ts = ts
            else:
                last_ts = ts
        except Exception:
            pass
    return {
        "path": str(path),
        "exists": True,
        "bytes": size,
        "lines": lines,
        "first_ts": first_ts,
        "last_ts": last_ts,
    }


def summarize_tokens_jsonl(tokens_path: Path, max_sessions: int = 12) -> list[dict[str, Any]]:
    """Summarize numeric tokens.jsonl grouped by startup session (strictly numeric)."""
    if not tokens_path.is_file():
        return []
    sessions: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None

    def new_session(start_row: dict[str, Any] | None) -> dict[str, Any]:
        return {
            "pid": start_row.get("pid") if start_row else None,
            "start_ts": start_row.get("ts") if start_row else None,
            "binary": start_row.get("binary") if start_row else None,
            "binary_sha256": start_row.get("binary_sha256") if start_row else None,
            "git_sha": start_row.get("git_sha") if start_row else None,
            "ds4_env": start_row.get("ds4_env") if start_row else None,
            "engine": None,
            "steering": None,
            "_prefill": [],
            "_token": [],
        }

    with tokens_path.open("r", encoding="utf-8", errors="replace") as fp:
        for line in fp:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            k = row.get("k")
            if k == "start":
                cur = new_session(row)
                sessions.append(cur)
                continue
            if cur is None:
                cur = new_session(None)
                sessions.append(cur)
            if k == "engine":
                cur["engine"] = {ek: ev for ek, ev in row.items() if ek not in ("k", "pid", "ts")}
            elif k == "steering":
                cur["steering"] = {ek: ev for ek, ev in row.items() if ek not in ("k", "pid", "ts")}
            elif k == "prefill":
                cur["_prefill"].append(row)
            elif k == "token":
                cur["_token"].append(row)

    out: list[dict[str, Any]] = []
    for sess in sessions[-max_sessions:]:
        pf = sess["_prefill"]
        tk = sess["_token"]

        def agg(rows: list[dict[str, Any]], include_pos: bool) -> dict[str, Any]:
            if not rows:
                return {"count": 0}
            wall = [float(r["wall_ms"]) for r in rows if "wall_ms" in r]
            gpu = [float(r["gpu_ms"]) for r in rows if "gpu_ms" in r]
            rd = [float(r["read_ms"]) for r in rows if "read_ms" in r]
            idle = [float(r["idle_ms"]) for r in rows if "idle_ms" in r]
            rd_mb = [float(r["read_mb"]) for r in rows if "read_mb" in r]
            reads = [float(r["reads"]) for r in rows if "reads" in r]
            mhz = [float(r["gpu_mhz"]) for r in rows if r.get("gpu_mhz") is not None]
            act = [float(r["gpu_active"]) for r in rows if r.get("gpu_active") is not None]
            watts = [float(r["gpu_w"]) for r in rows if r.get("gpu_w") is not None]
            prof = [float(r["prof_us"]) for r in rows if r.get("prof_us") is not None]
            res: dict[str, Any] = {
                "count": len(rows),
                "wall_ms_p50": percentile(wall, 0.5),
                "wall_ms_p90": percentile(wall, 0.9),
                "wall_ms_mean": mean_round(wall),
                "gpu_ms_p50": percentile(gpu, 0.5),
                "read_ms_p50": percentile(rd, 0.5),
                "idle_ms_p50": percentile(idle, 0.5),
                "read_mb_mean": mean_round(rd_mb, 2),
                "reads_mean": mean_round(reads, 2),
                "gpu_mhz_p50": percentile(mhz, 0.5),
                "gpu_active_p50": percentile(act, 0.5),
                "gpu_w_p50": percentile(watts, 0.5),
                "prof_us_p50": percentile(prof, 0.5),
            }
            if include_pos:
                pos = [int(r["pos"]) for r in rows if isinstance(r.get("pos"), int) and r["pos"] >= 0]
                res["pos_min"] = min(pos) if pos else None
                res["pos_max"] = max(pos) if pos else None
            return res

        out.append(
            {
                "pid": sess["pid"],
                "start_ts": sess["start_ts"],
                "binary": sess["binary"],
                "binary_sha256": sess["binary_sha256"],
                "git_sha": sess["git_sha"],
                "ds4_env": sess["ds4_env"],
                "engine": sess["engine"],
                "steering": sess["steering"],
                "prefill": agg(pf, include_pos=False),
                "token": agg(tk, include_pos=True),
            }
        )
    return out


def summarize_prefill_layers_jsonl(events_path: Path) -> dict[str, Any]:
    if not events_path.is_file():
        return {"count": 0}
    rows: list[dict[str, Any]] = []
    with events_path.open("r", encoding="utf-8", errors="replace") as fp:
        for line in fp:
            if '"prefill_layer"' not in line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if obj.get("k") == "prefill_layer":
                rows.append(obj)
    if not rows:
        return {"count": 0}
    return {
        "count": len(rows),
        "unique_layers": len({r["layer"] for r in rows}),
        "total_map_ms": round(sum(float(r.get("map_ms", 0.0)) for r in rows), 3),
        "total_engram_ms": round(sum(float(r.get("engram_ms", 0.0)) for r in rows), 3),
        "total_encode_ms": round(sum(float(r.get("encode_ms", 0.0)) for r in rows), 3),
        "total_drain_ms": round(sum(float(r.get("drain_ms", 0.0)) for r in rows), 3),
        "total_seed_ms": round(sum(float(r.get("seed_ms", 0.0)) for r in rows), 3),
    }


def read_live_local_ai() -> dict[str, Any]:
    import local_ai

    pid = local_ai.proxy_pid()
    holders = local_ai.external_gpu_lease_holders()
    if not pid:
        return {
            "panel_pid": None,
            "health": None,
            "queue": None,
            "gpu_lease_holders": holders,
            "gpu_free_for_bench": False,
        }
    health = None
    queue_state = None
    stats = None
    try:
        health = local_ai.request("/health")
        queue_state = local_ai.request("/admin/api/queue")
        stats = local_ai.request("/admin/api/stats")
    except Exception as exc:
        return {
            "panel_pid": pid,
            "error": str(exc),
            "gpu_lease_holders": holders,
            "gpu_free_for_bench": False,
        }
    free = bool(
        health
        and stats
        and health.get("status") == "ok"
        and health.get("resident_model") is None
        and not health.get("active_requests")
        and not health.get("ds4_active_requests")
        and not health.get("unloading")
        and not any((health.get("models_by_backend") or {}).values())
        and not stats.get("queue_depth")
        and not stats.get("chat_owner")
        and not (stats.get("active_models") or {}).get("models")
        and not holders
    )
    return {
        "panel_pid": pid,
        "health": health,
        "queue": queue_state,
        "gpu_lease_holders": holders,
        "gpu_free_for_bench": free,
    }


def read_live_ds4_server() -> dict[str, Any] | None:
    try:
        import managed_switch

        pid = managed_switch.service_pid()
    except Exception:
        pid = None
    if not pid:
        return None
    rc, out, _ = run_capture(["/bin/ps", "-p", str(pid), "-o", "pid=,lstart=,etime=,command="])
    if rc != 0 or not out.strip():
        return {"pid": pid}
    return {"pid": pid, "ps": out.strip()}


def read_repo_info(repo: Path) -> dict[str, Any]:
    _, branch, _ = run_capture(["git", "-C", str(repo), "rev-parse", "--abbrev-ref", "HEAD"])
    _, sha, _ = run_capture(["git", "-C", str(repo), "rev-parse", "HEAD"])
    _, subj, _ = run_capture(["git", "-C", str(repo), "log", "-1", "--format=%s"])
    _, status_out, _ = run_capture(["git", "-C", str(repo), "status", "--porcelain"])
    _, wt_out, _ = run_capture(["git", "-C", str(repo), "worktree", "list", "--porcelain"])
    worktrees: list[dict[str, Any]] = []
    cur_wt: dict[str, Any] = {}
    for line in wt_out.splitlines():
        if not line.strip():
            if cur_wt:
                worktrees.append(cur_wt)
                cur_wt = {}
            continue
        k, _, v = line.partition(" ")
        cur_wt[k] = v if v else True
    if cur_wt:
        worktrees.append(cur_wt)
    _, cc_out, _ = run_capture(["cc", "--version"])
    rc_metal, metal_path, _ = run_capture(["xcrun", "--find", "metal"])
    metal_srcs = sorted((repo / "metal").glob("*.metal")) if (repo / "metal").is_dir() else []
    return {
        "path": str(repo),
        "branch": branch.strip(),
        "head_sha": sha.strip(),
        "head_subject": subj.strip(),
        "dirty_files": [ln for ln in status_out.splitlines() if ln.strip()],
        "worktrees": worktrees,
        "build_targets": [
            "ds4-server",
            "ds4-bench",
            "metal-decode-schedule-bench",
            "metal-prefill-variant-bench",
        ],
        "toolchain": {
            "cc": cc_out.splitlines()[0] if cc_out.splitlines() else None,
            "xcrun_metal": metal_path.strip() if rc_metal == 0 else None,
            "metal_sources_count": len(metal_srcs),
        },
    }


def read_sifttext_map(root_id: str) -> dict[str, Any]:
    st_bin = find_sifttext_bin()
    if not st_bin or not SIFTTEXT_HOME.is_dir():
        return {"root_id": root_id, "error": "sifttext CLI or store unavailable"}
    _, asc_out, _ = run_capture([st_bin, "outline", str(SIFTTEXT_HOME), root_id, "asc"])
    _, shallow_out, _ = run_capture([st_bin, "outline", str(SIFTTEXT_HOME), root_id])
    return {
        "store": str(SIFTTEXT_HOME),
        "root_id": root_id,
        "asc": asc_out.strip(),
        "shallow": shallow_out.strip(),
    }


def cmd_receipt(args: argparse.Namespace) -> int:
    repo = Path(args.repo).resolve()
    deploy = parse_wrapper_config(args.model)
    pdir = Path(args.profile_dir)
    files = {
        name: _file_span_stats(pdir / name)
        for name in (
            "tokens.jsonl",
            "tokens.1.jsonl",
            "events.jsonl",
            "events.1.jsonl",
            "machine.jsonl",
            "machine.1.jsonl",
        )
    }
    receipt: dict[str, Any] = {
        "collected_at": dt.datetime.now(tz=dt.timezone.utc).isoformat(),
        "collected_ts": round(time.time(), 3),
        "repo": read_repo_info(repo),
        "deployment": {
            **deploy,
            "live_server": read_live_ds4_server(),
        },
        "local_ai": read_live_local_ai(),
        "model_constants": read_gguf_constants(deploy.get("model_path"), deploy["flags"], deploy["env"]),
        "telemetry_inventory": {
            "profile_dir": str(pdir),
            "files": files,
            "sessions": summarize_tokens_jsonl(pdir / "tokens.jsonl"),
        },
        "sifttext_map": read_sifttext_map(args.sifttext_root),
    }
    if not args.no_dashboard:
        receipt["machine_dashboard"] = capture_dashboard_once()
    emit_json(receipt, Path(args.out) if args.out else None)
    return 0


def wait_for_idle_and_unload(idle_sec: int, poll_sec: float = 5.0) -> None:
    import local_ai

    quiet_since: float | None = None
    while True:
        try:
            h = local_ai.request("/health")
            a = local_ai.request("/admin/api/stats")
            q = local_ai.request("/admin/api/queue")
        except Exception as exc:
            print(f"{time.strftime('%H:%M:%S')} health check failed: {exc}", file=sys.stderr, flush=True)
            quiet_since = None
            time.sleep(min(30.0, max(poll_sec, 5.0)))
            continue
        work = any(m.get("prefilling") or m.get("generating") for m in (a.get("active_models") or {}).get("models", []))
        busy = bool(
            h.get("active_requests")
            or h.get("ds4_active_requests")
            or a.get("queue_depth")
            or h.get("unloading")
            or q.get("holder")
            or work
        )
        if not busy and h.get("resident_model") is None and not any((h.get("models_by_backend") or {}).values()):
            return
        if busy:
            if quiet_since is not None:
                print(f"{time.strftime('%H:%M:%S')} activity seen; quiet clock reset", file=sys.stderr, flush=True)
            quiet_since = None
        elif quiet_since is None:
            quiet_since = time.monotonic()
            print(
                f"{time.strftime('%H:%M:%S')} quiet; unloading after {idle_sec}s with no requests",
                file=sys.stderr,
                flush=True,
            )
        elif time.monotonic() - quiet_since >= idle_sec:
            print(f"{time.strftime('%H:%M:%S')} quiet for {idle_sec}s; unloading", file=sys.stderr, flush=True)
            local_ai.unload()
            return
        time.sleep(poll_sec)


@contextmanager
def gpu_lease(wait_idle: int | None = None, poll_sec: float = 5.0):
    import local_ai

    if wait_idle is not None:
        wait_for_idle_and_unload(wait_idle, poll_sec=poll_sec)

    fd = os.open(str(GPU_LEASE_LOCK), os.O_RDWR | os.O_CREAT, 0o666)
    lock_fp = os.fdopen(fd, "r+b", buffering=0)
    try:
        try:
            fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            holders = local_ai.external_gpu_lease_holders()
            raise SystemExit(
                f"GPU lease ({GPU_LEASE_LOCK}) already held: {json.dumps(holders)}"
            ) from None

        h = local_ai.request("/health")
        a = local_ai.request("/admin/api/stats")
        q = local_ai.request("/admin/api/queue")
        if (
            h.get("status") != "ok"
            or h.get("resident_model") is not None
            or h.get("active_requests")
            or h.get("ds4_active_requests")
            or h.get("unloading")
            or any((h.get("models_by_backend") or {}).values())
            or a.get("queue_depth")
            or a.get("chat_owner")
            or q.get("holder")
            or (a.get("active_models") or {}).get("models")
        ):
            raise SystemExit(
                "GPU unavailable (resident, owner, request, queue or admission); did not run"
            )
        local_ai.engines_off()
        os.set_inheritable(lock_fp.fileno(), True)
        yield lock_fp
    finally:
        try:
            fcntl.flock(lock_fp.fileno(), fcntl.LOCK_UN)
        except Exception:
            pass
        lock_fp.close()


def run_child_checked(cmd: list[str], cwd: Path, env: dict[str, str], log_path: Path | None = None) -> tuple[int, str]:
    """Run child in its own process group and forward SIGINT/SIGTERM cleanly."""
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )

    def _forward(signum: int, _frame: Any) -> None:
        try:
            os.killpg(proc.pid, signum)
        except ProcessLookupError:
            pass

    prev_int = signal.signal(signal.SIGINT, _forward)
    prev_term = signal.signal(signal.SIGTERM, _forward)
    try:
        out, _ = proc.communicate()
    finally:
        signal.signal(signal.SIGINT, prev_int)
        signal.signal(signal.SIGTERM, prev_term)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(out, encoding="utf-8")
    return proc.returncode, out


def cmd_lease(args: argparse.Namespace) -> int:
    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        raise SystemExit("ds4-harness lease requires a command after --")
    with gpu_lease(wait_idle=args.wait_idle, poll_sec=args.poll):
        proc = subprocess.Popen(cmd, close_fds=False)
        try:
            return proc.wait()
        except KeyboardInterrupt:
            proc.terminate()
            return proc.wait()


@contextmanager
def prepared_checkout(spec: str, source_repo: Path, targets: list[str], no_build: bool):
    """Resolve an existing directory or create a temporary /private/tmp worktree for a git ref."""
    path = Path(spec).expanduser()
    temp_wt: Path | None = None
    if path.is_dir():
        work_dir = path.resolve()
    else:
        slug = re.sub(r"[^A-Za-z0-9._-]+", "-", spec)[:24]
        temp_wt = Path(tempfile.mkdtemp(prefix=f"ds4-harness-wt-{slug}-", dir="/private/tmp"))
        rc, _, err = run_capture(
            ["git", "-C", str(source_repo), "worktree", "add", "--detach", str(temp_wt), spec],
            timeout=60.0,
        )
        if rc != 0:
            shutil.rmtree(temp_wt, ignore_errors=True)
            raise SystemExit(f"failed to create worktree for {spec!r}: {err.strip()}")
        work_dir = temp_wt
    try:
        if not no_build and targets:
            jobs = str(max(1, min(os.cpu_count() or 4, 12)))
            rc, out, err = run_capture(["make", "-C", str(work_dir), f"-j{jobs}", *targets], timeout=300.0)
            if rc != 0:
                raise SystemExit(f"make {' '.join(targets)} failed in {work_dir}:\n{out}\n{err}")
        yield work_dir
    finally:
        if temp_wt is not None:
            run_capture(["git", "-C", str(source_repo), "worktree", "remove", "--force", str(temp_wt)], timeout=30.0)
            shutil.rmtree(temp_wt, ignore_errors=True)


def build_base_env(deploy: dict[str, Any], extra_envs: list[str], profile_dir: Path | None) -> dict[str, str]:
    env = dict(os.environ)
    env.update(deploy.get("env") or {})
    # Never write benchmark telemetry into production ~/.dsv4/profile!
    if profile_dir is not None:
        profile_dir.mkdir(parents=True, exist_ok=True)
        env["DS4_PROFILE_DIR"] = str(profile_dir)
    else:
        env.pop("DS4_PROFILE_DIR", None)
    for item in extra_envs:
        if "=" not in item:
            raise SystemExit(f"--env expects KEY=VAL, got {item!r}")
        k, v = item.split("=", 1)
        if v == "":
            env.pop(k, None)
        else:
            env[k] = v
    return env


def common_model_args(deploy: dict[str, Any], include_power: bool = True) -> list[str]:
    flags = deploy["flags"]
    args = ["-m", deploy["model_path"]]
    if flags.get("ssd_streaming"):
        args.append("--ssd-streaming")
    if flags.get("cache_experts"):
        args.extend(["--ssd-streaming-cache-experts", str(flags["cache_experts"])])
    if include_power and flags.get("power"):
        args.extend(["--power", str(flags["power"])])
    steer = flags.get("steering")
    if steer and steer.get("file"):
        args.extend(["--dir-steering-file", steer["file"]])
        if steer.get("strength") is not None:
            args.extend(["--dir-steering-strength", str(steer["strength"])])
        if steer.get("positive_only"):
            args.append("--dir-steering-positive-only")
    return args


def make_out_dir(explicit: str | None, tag: str) -> Path:
    if explicit:
        p = Path(explicit).resolve()
        p.mkdir(parents=True, exist_ok=True)
        return p
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    p = Path(tempfile.mkdtemp(prefix=f"ds4-harness-{tag}-{stamp}-", dir="/private/tmp"))
    return p


def parse_bench_csv(csv_path: Path) -> list[dict[str, Any]]:
    if not csv_path.is_file():
        return []
    lines = [ln.strip() for ln in csv_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(lines) < 2:
        return []
    header = lines[0].split(",")
    rows: list[dict[str, Any]] = []
    for ln in lines[1:]:
        vals = ln.split(",")
        row: dict[str, Any] = {}
        for k, v in zip(header, vals):
            try:
                row[k] = int(v) if re.fullmatch(r"-?\d+", v) else float(v)
            except ValueError:
                row[k] = v
        rows.append(row)
    return rows


def parse_toggle_steps(log_texts: list[str], warmup: int) -> dict[str, Any]:
    v0_all: list[float] = []
    v1_all: list[float] = []
    diffs: list[float] = []  # v0 - v1 (positive means variant 1 faster)
    v1_wins = 0
    total_pairs = 0
    per_run: list[dict[str, Any]] = []
    for txt in log_texts:
        rows = [
            (int(g), int(v), float(ms))
            for g, v, ms in re.findall(r"^step (\d+) ([01]) ([\d.]+)$", txt, re.M)
        ]
        kept = [r for r in rows if r[0] >= warmup]
        r_v0: list[float] = []
        r_v1: list[float] = []
        r_pairs = 0
        r_wins = 0
        for (_, va, ma), (_, vb, mb) in zip(kept[::2], kept[1::2]):
            if va == vb:
                continue
            m0, m1 = (ma, mb) if va == 0 else (mb, ma)
            v0_all.append(m0)
            v1_all.append(m1)
            r_v0.append(m0)
            r_v1.append(m1)
            diffs.append(m0 - m1)
            total_pairs += 1
            r_pairs += 1
            if m1 < m0:
                v1_wins += 1
                r_wins += 1
        per_run.append(
            {
                "steps_total": len(rows),
                "pairs_kept": r_pairs,
                "variant0_mean_ms": mean_round(r_v0, 3),
                "variant1_mean_ms": mean_round(r_v1, 3),
                "variant1_faster_pairs": r_wins,
            }
        )
    return {
        "warmup_dropped": warmup,
        "total_pairs": total_pairs,
        "variant0_mean_ms": mean_round(v0_all, 3),
        "variant1_mean_ms": mean_round(v1_all, 3),
        "mean_saved_ms": round(statistics.mean(v0_all) - statistics.mean(v1_all), 3) if v0_all else None,
        "median_paired_saved_ms": round(statistics.median(diffs), 3) if diffs else None,
        "variant1_faster_pairs": v1_wins,
        "per_phase": per_run,
    }


def emit_json(payload: dict[str, Any], out_path: Path | None = None) -> None:
    pretty = json.dumps(payload, indent=2) + "\n"
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(pretty, encoding="utf-8")
    if len(pretty) <= 32768:
        print(pretty, end="")
    else:
        print(json.dumps(payload, separators=(",", ":")))


def save_dashboard_bundle(out_dir: Path, before: dict[str, Any], during: dict[str, Any], after: dict[str, Any], machine_path: Path) -> dict[str, Any]:
    paths: dict[str, str] = {"machine_jsonl": str(machine_path)}
    for name, payload in (("before", before), ("during", during), ("after", after)):
        p = out_dir / f"dashboard_{name}.json"
        p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        paths[f"dashboard_{name}"] = str(p)
    return {
        "paths": paths,
        "during": during,
    }


def cmd_decode(args: argparse.Namespace) -> int:
    source_repo = Path(args.source_repo).resolve()
    deploy = parse_wrapper_config(args.model)
    out_dir = make_out_dir(args.out_dir, "decode")
    ctx_alloc = args.ctx_alloc or (args.ctx + args.gen_tokens + 64)

    with prepared_checkout(args.repo, source_repo, ["ds4-bench"], args.no_build) as cand_dir:
        prompt = Path(args.prompt_file).resolve() if args.prompt_file else (cand_dir / "speed-bench/promessi_sposi.txt")
        if args.baseline:
            with prepared_checkout(args.baseline, source_repo, ["ds4-bench"], args.no_build) as base_dir:
                return _run_decode_body(args, deploy, out_dir, cand_dir, base_dir, prompt, ctx_alloc)
        return _run_decode_body(args, deploy, out_dir, cand_dir, None, prompt, ctx_alloc)


def _run_decode_body(
    args: argparse.Namespace,
    deploy: dict[str, Any],
    out_dir: Path,
    cand_dir: Path,
    base_dir: Path | None,
    prompt: Path,
    ctx_alloc: int,
) -> int:
    machine_path = out_dir / "machine.jsonl"
    runs_out: list[dict[str, Any]] = []
    toggle_logs: list[str] = []

    with gpu_lease(wait_idle=args.wait_idle):
        dash_before = capture_dashboard_once()
        recorder = DashboardRecorder(machine_path)
        recorder.start()
        try:
            if args.toggle:
                for phase in (0, 1):
                    pdir = out_dir / f"profile-p{phase}"
                    csv_path = out_dir / f"decode-p{phase}.csv"
                    log_path = out_dir / f"decode-p{phase}.log"
                    env = build_base_env(deploy, args.env, pdir)
                    env["DS4_BENCH_STEPS"] = "1"
                    env["DS4_BENCH_TOGGLE"] = args.toggle
                    env["DS4_BENCH_PHASE"] = str(phase)
                    env["DS4_BENCH_SPAN"] = str(args.span)
                    cmd = [
                        str(cand_dir / "ds4-bench"),
                        *common_model_args(deploy),
                        "--metal",
                        "--prompt-file", str(prompt),
                        "--ctx-start", str(args.ctx),
                        "--ctx-max", str(args.ctx),
                        "--ctx-alloc", str(ctx_alloc),
                        "--gen-tokens", str(args.gen_tokens),
                        "--csv", str(csv_path),
                    ]
                    rc, txt = run_child_checked(cmd, cand_dir, env, log_path)
                    toggle_logs.append(txt)
                    runs_out.append(
                        {
                            "arm": f"toggle-p{phase}",
                            "rc": rc,
                            "binary_sha256": sha256_file(cand_dir / "ds4-bench"),
                            "csv_rows": parse_bench_csv(csv_path),
                            "profile_dir": str(pdir),
                            "profile_sessions": summarize_tokens_jsonl(pdir / "tokens.jsonl"),
                            "prefill_layers": summarize_prefill_layers_jsonl(pdir / "events.jsonl"),
                            "log": str(log_path),
                        }
                    )
                    if rc != 0:
                        break
            elif base_dir is not None:
                order = [("baseline", base_dir), ("candidate", cand_dir), ("candidate", cand_dir), ("baseline", base_dir)]
                for rep in range(args.repeats):
                    for slot, (label, d) in enumerate(order):
                        tag = f"r{rep+1}-s{slot+1}-{label}"
                        pdir = out_dir / f"profile-{tag}"
                        csv_path = out_dir / f"{tag}.csv"
                        log_path = out_dir / f"{tag}.log"
                        env = build_base_env(deploy, args.env if label == "candidate" else [], pdir)
                        env["DS4_BENCH_STEPS"] = "1"
                        cmd = [
                            str(d / "ds4-bench"),
                            *common_model_args(deploy),
                            "--metal",
                            "--prompt-file", str(prompt),
                            "--ctx-start", str(args.ctx),
                            "--ctx-max", str(args.ctx),
                            "--ctx-alloc", str(ctx_alloc),
                            "--gen-tokens", str(args.gen_tokens),
                            "--csv", str(csv_path),
                        ]
                        rc, _ = run_child_checked(cmd, d, env, log_path)
                        runs_out.append(
                            {
                                "arm": label,
                                "repeat": rep + 1,
                                "slot": slot + 1,
                                "rc": rc,
                                "binary_sha256": sha256_file(d / "ds4-bench"),
                                "csv_rows": parse_bench_csv(csv_path),
                                "profile_dir": str(pdir),
                                "profile_sessions": summarize_tokens_jsonl(pdir / "tokens.jsonl"),
                                "prefill_layers": summarize_prefill_layers_jsonl(pdir / "events.jsonl"),
                                "log": str(log_path),
                            }
                        )
                        if rc != 0:
                            break
            else:
                pdir = out_dir / "profile"
                csv_path = out_dir / "decode.csv"
                log_path = out_dir / "decode.log"
                env = build_base_env(deploy, args.env, pdir)
                env["DS4_BENCH_STEPS"] = "1"
                cmd = [
                    str(cand_dir / "ds4-bench"),
                    *common_model_args(deploy),
                    "--metal",
                    "--prompt-file", str(prompt),
                    "--ctx-start", str(args.ctx),
                    "--ctx-max", str(args.ctx),
                    "--ctx-alloc", str(ctx_alloc),
                    "--gen-tokens", str(args.gen_tokens),
                    "--csv", str(csv_path),
                ]
                rc, _ = run_child_checked(cmd, cand_dir, env, log_path)
                runs_out.append(
                    {
                        "arm": "single",
                        "rc": rc,
                        "binary_sha256": sha256_file(cand_dir / "ds4-bench"),
                        "csv_rows": parse_bench_csv(csv_path),
                        "profile_dir": str(pdir),
                        "profile_sessions": summarize_tokens_jsonl(pdir / "tokens.jsonl"),
                        "prefill_layers": summarize_prefill_layers_jsonl(pdir / "events.jsonl"),
                        "log": str(log_path),
                    }
                )
        finally:
            dash_during = recorder.stop()
            dash_after = capture_dashboard_once()

    result: dict[str, Any] = {
        "mode": "decode",
        "out_dir": str(out_dir),
        "model": deploy["selected_model"],
        "ctx": args.ctx,
        "gen_tokens": args.gen_tokens,
        "toggle": args.toggle,
        "runs": runs_out,
        "dashboard": save_dashboard_bundle(out_dir, dash_before, dash_during, dash_after, machine_path),
    }
    if args.toggle:
        result["paired_toggle"] = parse_toggle_steps(toggle_logs, args.warmup)
    elif base_dir is not None:
        by_arm: dict[str, list[dict[str, Any]]] = {"baseline": [], "candidate": []}
        for r in runs_out:
            if r["csv_rows"]:
                by_arm[r["arm"]].append(r["csv_rows"][-1])
        result["ab_aggregate"] = {
            arm: {
                "runs": len(rows),
                "prefill_tps_mean": mean_round([float(x["prefill_tps"]) for x in rows], 2),
                "gen_first_ms_mean": mean_round([float(x["gen_first_ms"]) for x in rows], 3),
                "gen_steady_tps_mean": mean_round([float(x["gen_steady_tps"]) for x in rows], 3),
            }
            for arm, rows in by_arm.items()
        }
    emit_json(result, out_dir / "result.json")
    return 0 if all(r["rc"] == 0 for r in runs_out) else 1


def parse_prefill_variant_log(txt: str) -> dict[str, Any]:
    runs = [
        {
            "run": int(m.group(1)),
            "repeat": int(m.group(2)),
            "pattern": m.group(3),
            "slot": int(m.group(4)),
            "variant": m.group(5),
            "tokens": int(m.group(6)),
            "seconds": float(m.group(7)),
            "tokens_per_second": float(m.group(8)),
        }
        for m in re.finditer(
            r"run=(\d+) repeat=(\d+) pattern=(\S+) slot=(\d+) variant=(\S+) tokens=(\d+) seconds=([\d.]+) tokens_per_second=([\d.]+)",
            txt,
        )
    ]
    aggs = {
        m.group(1): {
            "runs": int(m.group(2)),
            "tokens": int(m.group(3)),
            "seconds": float(m.group(4)),
            "tokens_per_second": float(m.group(5)),
        }
        for m in re.finditer(
            r"aggregate variant=(\S+) runs=(\d+) tokens=(\d+) seconds=([\d.]+) tokens_per_second=([\d.]+)",
            txt,
        )
    }
    drifts = [
        {
            "run": int(m.group(1)),
            "max_abs": float(m.group(2)),
            "mean_abs": float(m.group(3)),
            "top1_reference": int(m.group(4)),
            "top1_observed": int(m.group(5)),
            "top1_agree": m.group(6) == "yes",
        }
        for m in re.finditer(
            r"run=(\d+) drift max_abs=([\d.eE+-]+) mean_abs=([\d.eE+-]+) top1_reference=(\d+) top1_observed=(\d+) top1_agree=(yes|no)",
            txt,
        )
    ]
    delta_m = re.search(r"candidate_delta_percent=([\d.eE+-]+)", txt)
    return {
        "runs": runs,
        "aggregate": aggs,
        "candidate_delta_percent": float(delta_m.group(1)) if delta_m else None,
        "drift": drifts,
    }


def cmd_prefill(args: argparse.Namespace) -> int:
    source_repo = Path(args.source_repo).resolve()
    deploy = parse_wrapper_config(args.model)
    out_dir = make_out_dir(args.out_dir, "prefill")
    targets = ["metal-prefill-variant-bench"] if args.toggle else ["ds4-bench"]

    with prepared_checkout(args.repo, source_repo, targets, args.no_build) as cand_dir:
        prompt = Path(args.prompt_file).resolve() if args.prompt_file else (cand_dir / "speed-bench/promessi_sposi.txt")
        if args.baseline and not args.toggle:
            with prepared_checkout(args.baseline, source_repo, targets, args.no_build) as base_dir:
                return _run_prefill_body(args, deploy, out_dir, cand_dir, base_dir, prompt)
        return _run_prefill_body(args, deploy, out_dir, cand_dir, None, prompt)


def _run_prefill_body(
    args: argparse.Namespace,
    deploy: dict[str, Any],
    out_dir: Path,
    cand_dir: Path,
    base_dir: Path | None,
    prompt: Path,
) -> int:
    machine_path = out_dir / "machine.jsonl"
    runs_out: list[dict[str, Any]] = []
    parsed_toggle = None

    with gpu_lease(wait_idle=args.wait_idle):
        dash_before = capture_dashboard_once()
        recorder = DashboardRecorder(machine_path)
        recorder.start()
        try:
            if args.toggle:
                pdir = out_dir / "profile"
                log_path = out_dir / "prefill-toggle.log"
                env = build_base_env(deploy, args.env, pdir)
                cmd = [
                    str(cand_dir / "speed-bench/metal_prefill_variant_bench"),
                    *common_model_args(deploy),
                    "--prompt-file", str(prompt),
                    "--toggle", args.toggle,
                    "--prefix-tokens", str(args.prefix_tokens),
                    "--initial-tokens", str(args.initial_tokens),
                    "--prefill-chunk", str(args.prefill_chunk),
                    "--repeats", str(args.repeats),
                    "--tolerate-drift",
                ]
                if args.interleave:
                    cmd.append("--interleave")
                rc, txt = run_child_checked(cmd, cand_dir, env, log_path)
                parsed_toggle = parse_prefill_variant_log(txt)
                runs_out.append(
                    {
                        "arm": "toggle",
                        "rc": rc,
                        "binary_sha256": sha256_file(cand_dir / "speed-bench/metal_prefill_variant_bench"),
                        "profile_dir": str(pdir),
                        "profile_sessions": summarize_tokens_jsonl(pdir / "tokens.jsonl"),
                        "prefill_layers": summarize_prefill_layers_jsonl(pdir / "events.jsonl"),
                        "log": str(log_path),
                    }
                )
            elif base_dir is not None:
                order = [("baseline", base_dir), ("candidate", cand_dir), ("candidate", cand_dir), ("baseline", base_dir)]
                ctx_alloc = args.prefix_tokens + args.gen_tokens + 64
                for rep in range(args.repeats):
                    for slot, (label, d) in enumerate(order):
                        tag = f"r{rep+1}-s{slot+1}-{label}"
                        pdir = out_dir / f"profile-{tag}"
                        csv_path = out_dir / f"{tag}.csv"
                        log_path = out_dir / f"{tag}.log"
                        env = build_base_env(deploy, args.env if label == "candidate" else [], pdir)
                        cmd = [
                            str(d / "ds4-bench"),
                            *common_model_args(deploy),
                            "--metal",
                            "--prompt-file", str(prompt),
                            "--ctx-start", str(args.prefix_tokens),
                            "--ctx-max", str(args.prefix_tokens),
                            "--ctx-alloc", str(ctx_alloc),
                            "--gen-tokens", str(args.gen_tokens),
                            "--csv", str(csv_path),
                        ]
                        rc, _ = run_child_checked(cmd, d, env, log_path)
                        runs_out.append(
                            {
                                "arm": label,
                                "repeat": rep + 1,
                                "slot": slot + 1,
                                "rc": rc,
                                "binary_sha256": sha256_file(d / "ds4-bench"),
                                "csv_rows": parse_bench_csv(csv_path),
                                "profile_dir": str(pdir),
                                "profile_sessions": summarize_tokens_jsonl(pdir / "tokens.jsonl"),
                                "prefill_layers": summarize_prefill_layers_jsonl(pdir / "events.jsonl"),
                                "log": str(log_path),
                            }
                        )
                        if rc != 0:
                            break
            else:
                ctx_alloc = args.prefix_tokens + args.gen_tokens + 64
                pdir = out_dir / "profile"
                csv_path = out_dir / "prefill.csv"
                log_path = out_dir / "prefill.log"
                env = build_base_env(deploy, args.env, pdir)
                cmd = [
                    str(cand_dir / "ds4-bench"),
                    *common_model_args(deploy),
                    "--metal",
                    "--prompt-file", str(prompt),
                    "--ctx-start", str(args.prefix_tokens),
                    "--ctx-max", str(args.prefix_tokens),
                    "--ctx-alloc", str(ctx_alloc),
                    "--gen-tokens", str(args.gen_tokens),
                    "--csv", str(csv_path),
                ]
                rc, _ = run_child_checked(cmd, cand_dir, env, log_path)
                runs_out.append(
                    {
                        "arm": "single",
                        "rc": rc,
                        "binary_sha256": sha256_file(cand_dir / "ds4-bench"),
                        "csv_rows": parse_bench_csv(csv_path),
                        "profile_dir": str(pdir),
                        "profile_sessions": summarize_tokens_jsonl(pdir / "tokens.jsonl"),
                        "prefill_layers": summarize_prefill_layers_jsonl(pdir / "events.jsonl"),
                        "log": str(log_path),
                    }
                )
        finally:
            dash_during = recorder.stop()
            dash_after = capture_dashboard_once()

    result: dict[str, Any] = {
        "mode": "prefill",
        "out_dir": str(out_dir),
        "model": deploy["selected_model"],
        "prefix_tokens": args.prefix_tokens,
        "initial_tokens": args.initial_tokens,
        "gen_tokens": args.gen_tokens,
        "toggle": args.toggle,
        "runs": runs_out,
        "dashboard": save_dashboard_bundle(out_dir, dash_before, dash_during, dash_after, machine_path),
    }
    if parsed_toggle is not None:
        result["toggle_prefill"] = parsed_toggle
    elif base_dir is not None:
        by_arm: dict[str, list[dict[str, Any]]] = {"baseline": [], "candidate": []}
        for r in runs_out:
            if r["csv_rows"]:
                by_arm[r["arm"]].append(r["csv_rows"][-1])
        result["ab_aggregate"] = {
            arm: {
                "runs": len(rows),
                "prefill_tps_mean": mean_round([float(x["prefill_tps"]) for x in rows], 2),
                "gen_first_ms_mean": mean_round([float(x["gen_first_ms"]) for x in rows], 3),
            }
            for arm, rows in by_arm.items()
        }
    emit_json(result, out_dir / "result.json")
    return 0 if all(r["rc"] == 0 for r in runs_out) else 1


def parse_schedule_bench_log(txt: str) -> dict[str, Any]:
    tps = {
        m.group(1): float(m.group(2))
        for m in re.finditer(r"variant=(control|candidate) .*?tokens_per_second=([\d.]+)", txt)
    }
    exact = re.search(r"exact_rows=(\d+) exact_floats=(\d+) exact_selected_ids=(\d+) vocab=(\d+)", txt)
    mm = re.search(
        r"mismatch_rows=(\d+) mismatch_tokens=(\d+) mismatch_selected=(\d+) max_abs_diff=([\d.eE+-]+)",
        txt,
    )
    return {
        "tokens_per_second": tps,
        "exact_rows": int(exact.group(1)) if exact else None,
        "vocab": int(exact.group(4)) if exact else None,
        "mismatch_rows": int(mm.group(1)) if mm else None,
        "mismatch_tokens": int(mm.group(2)) if mm else None,
        "mismatch_selected": int(mm.group(3)) if mm else None,
        "max_abs_diff": float(mm.group(4)) if mm else None,
    }


def cmd_verify(args: argparse.Namespace) -> int:
    source_repo = Path(args.source_repo).resolve()
    deploy = parse_wrapper_config(args.model)
    out_dir = make_out_dir(args.out_dir, "verify")

    checks = [c.strip() for c in args.checks.split(",") if c.strip()] if args.checks else []
    if not checks:
        checks = ["session-match"]
        if args.toggle:
            checks.append("toggle-logits")
        if args.baseline:
            checks.append("hash-parity")

    cand_targets = []
    if "session-match" in checks or "toggle-logits" in checks:
        cand_targets.append("metal-decode-schedule-bench")
    if "hash-parity" in checks:
        cand_targets.append("ds4-bench")

    with prepared_checkout(args.repo, source_repo, cand_targets, args.no_build) as cand_dir:
        prompt = Path(args.prompt_file).resolve() if args.prompt_file else (cand_dir / "speed-bench/promessi_sposi.txt")
        if "hash-parity" in checks and args.baseline:
            with prepared_checkout(args.baseline, source_repo, ["ds4-bench"], args.no_build) as base_dir:
                return _run_verify_body(args, deploy, out_dir, cand_dir, base_dir, prompt, checks)
        return _run_verify_body(args, deploy, out_dir, cand_dir, None, prompt, checks)


def _run_verify_body(
    args: argparse.Namespace,
    deploy: dict[str, Any],
    out_dir: Path,
    cand_dir: Path,
    base_dir: Path | None,
    prompt: Path,
    checks: list[str],
) -> int:
    machine_path = out_dir / "machine.jsonl"
    check_results: dict[str, Any] = {}
    all_rc_zero = True

    with gpu_lease(wait_idle=args.wait_idle):
        dash_before = capture_dashboard_once()
        recorder = DashboardRecorder(machine_path)
        recorder.start()
        try:
            if "session-match" in checks:
                log_path = out_dir / "session-match.log"
                env = build_base_env(deploy, args.env, None)
                env["DS4_BENCH_KEEP_GOING"] = "1"
                ctx = max(args.prefix_tokens + args.session_tokens + 64, 448)
                cmd = [
                    str(cand_dir / "speed-bench/metal_decode_schedule_bench"),
                    *common_model_args(deploy),
                    "--prompt-file", str(prompt),
                    "--prefix-tokens", str(args.prefix_tokens),
                    "--ctx", str(ctx),
                    "--warmup", "0",
                    "--tokens", str(args.session_tokens),
                    "--same-variant",
                    "--include-selection",
                ]
                rc, txt = run_child_checked(cmd, cand_dir, env, log_path)
                if rc != 0:
                    all_rc_zero = False
                check_results["session_match"] = {
                    "rc": rc,
                    "log": str(log_path),
                    **parse_schedule_bench_log(txt),
                }

            if "toggle-logits" in checks and args.toggle:
                log_path = out_dir / "toggle-logits.log"
                env = build_base_env(deploy, args.env, None)
                env["DS4_BENCH_KEEP_GOING"] = "1"
                ctx = max(args.prefix_tokens + args.warmup + args.tokens + 64, 448)
                cmd = [
                    str(cand_dir / "speed-bench/metal_decode_schedule_bench"),
                    *common_model_args(deploy),
                    "--prompt-file", str(prompt),
                    "--prefix-tokens", str(args.prefix_tokens),
                    "--ctx", str(ctx),
                    "--warmup", str(args.warmup),
                    "--tokens", str(args.tokens),
                    "--include-selection",
                    "--candidate-env", args.toggle,
                ]
                rc, txt = run_child_checked(cmd, cand_dir, env, log_path)
                if rc != 0:
                    all_rc_zero = False
                check_results["toggle_logits"] = {
                    "rc": rc,
                    "toggle": args.toggle,
                    "log": str(log_path),
                    **parse_schedule_bench_log(txt),
                }

            if "hash-parity" in checks and base_dir is not None:
                ctx_alloc = args.parity_ctx + args.parity_tokens + 64
                hashes: dict[str, list[tuple[int, str]]] = {}
                arm_meta: dict[str, Any] = {}
                for label, d, extra in (("baseline", base_dir, []), ("candidate", cand_dir, args.env)):
                    log_path = out_dir / f"parity-{label}.log"
                    csv_path = out_dir / f"parity-{label}.csv"
                    env = build_base_env(deploy, extra, None)
                    env["DS4_BENCH_DECODE_LOGITS_HASH"] = "1"
                    cmd = [
                        str(d / "ds4-bench"),
                        *common_model_args(deploy),
                        "--metal",
                        "--prompt-file", str(prompt),
                        "--ctx-start", str(args.parity_ctx),
                        "--ctx-max", str(args.parity_ctx),
                        "--ctx-alloc", str(ctx_alloc),
                        "--gen-tokens", str(args.parity_tokens),
                        "--csv", str(csv_path),
                    ]
                    rc, txt = run_child_checked(cmd, d, env, log_path)
                    if rc != 0:
                        all_rc_zero = False
                    found = [(int(s), h) for s, h in re.findall(r"decode-hash frontier=\d+ step=(\d+) ([0-9a-f]+)", txt)]
                    hashes[label] = found
                    arm_meta[label] = {
                        "rc": rc,
                        "binary_sha256": sha256_file(d / "ds4-bench"),
                        "steps_hashed": len(found),
                        "log": str(log_path),
                    }
                base_h = hashes.get("baseline", [])
                cand_h = hashes.get("candidate", [])
                n_cmp = min(len(base_h), len(cand_h))
                same = sum(a == b for a, b in zip(base_h, cand_h))
                first_diff = next((i for i in range(n_cmp) if base_h[i] != cand_h[i]), None)
                check_results["hash_parity"] = {
                    "compared_steps": n_cmp,
                    "identical_steps": same,
                    "first_diff_step": first_diff,
                    "arms": arm_meta,
                }
        finally:
            dash_during = recorder.stop()
            dash_after = capture_dashboard_once()

    result = {
        "mode": "verify",
        "out_dir": str(out_dir),
        "model": deploy["selected_model"],
        "checks": check_results,
        "dashboard": save_dashboard_bundle(out_dir, dash_before, dash_during, dash_after, machine_path),
    }
    emit_json(result, out_dir / "result.json")
    return 0 if all_rc_zero else 1


def parse_timeline_tsv(tsv_path: Path) -> dict[str, Any]:
    if not tsv_path.is_file():
        return {"error": f"timeline file not created: {tsv_path}"}
    batches = 0
    batch_gpu_us = 0.0
    kernel_stats: dict[str, dict[str, Any]] = {}
    total_enc_us = 0.0
    total_gap_us = 0.0
    unknown_entries = 0
    for line in tsv_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if parts[0] == "B" and len(parts) >= 5:
            batches += 1
            s_ns, e_ns = float(parts[3]), float(parts[4])
            if e_ns >= s_ns:
                batch_gpu_us += (e_ns - s_ns) / 1000.0
        elif parts[0] == "E" and len(parts) >= 12:
            dur_us = float(parts[5])
            gap_us = float(parts[6])
            n_disp = int(parts[8])
            kernel = parts[11]
            if kernel == "?" or "+?" in kernel or "?+" in kernel:
                unknown_entries += 1
            if dur_us > 0:
                total_enc_us += dur_us
            if gap_us > 0:
                total_gap_us += gap_us
            entry = kernel_stats.setdefault(
                kernel,
                {"kernel": kernel, "encoders": 0, "dispatches": 0, "total_gpu_us": 0.0},
            )
            entry["encoders"] += 1
            entry["dispatches"] += n_disp
            if dur_us > 0:
                entry["total_gpu_us"] += dur_us

    ranked = sorted(kernel_stats.values(), key=lambda x: x["total_gpu_us"], reverse=True)
    for item in ranked:
        item["total_gpu_us"] = round(item["total_gpu_us"], 2)
        item["mean_gpu_us"] = round(item["total_gpu_us"] / item["encoders"], 2) if item["encoders"] else 0.0
        item["pct_gpu_time"] = round(100.0 * item["total_gpu_us"] / total_enc_us, 2) if total_enc_us > 0 else 0.0
    return {
        "timeline_tsv": str(tsv_path),
        "batches": batches,
        "batch_gpu_ms": round(batch_gpu_us / 1000.0, 3),
        "encoder_sum_gpu_ms": round(total_enc_us / 1000.0, 3),
        "inter_encoder_gap_ms": round(total_gap_us / 1000.0, 3),
        "unique_kernels": len(ranked),
        "unknown_kernel_entries": unknown_entries,
        "kernels": ranked,
    }


def cmd_timeline(args: argparse.Namespace) -> int:
    source_repo = Path(args.source_repo).resolve()
    deploy = parse_wrapper_config(args.model)
    out_dir = make_out_dir(args.out_dir, "timeline")
    ctx_alloc = args.ctx + args.gen_tokens + 64
    machine_path = out_dir / "machine.jsonl"

    with prepared_checkout(args.repo, source_repo, ["ds4-bench"], args.no_build) as cand_dir:
        prompt = Path(args.prompt_file).resolve() if args.prompt_file else (cand_dir / "speed-bench/promessi_sposi.txt")
        tsv_path = out_dir / "timeline.tsv"
        csv_path = out_dir / "timeline.csv"
        log_path = out_dir / "timeline.log"
        pdir = out_dir / "profile"
        env = build_base_env(deploy, args.env, pdir)
        env["DS4_METAL_ENCODER_TIMELINE"] = str(tsv_path)
        env["DS4_METAL_ENCODER_TIMELINE_DEFER"] = "1"
        env["DS4_BENCH_TIMELINE_PHASE"] = args.phase
        env["DS4_BENCH_TIMELINE_START"] = str(args.timeline_start)
        if args.timeline_count > 0:
            env["DS4_BENCH_TIMELINE_COUNT"] = str(args.timeline_count)

        cmd = [
            str(cand_dir / "ds4-bench"),
            *common_model_args(deploy),
            "--metal",
            "--prompt-file", str(prompt),
            "--ctx-start", str(args.ctx),
            "--ctx-max", str(args.ctx),
            "--ctx-alloc", str(ctx_alloc),
            "--gen-tokens", str(args.gen_tokens),
            "--csv", str(csv_path),
        ]

        with gpu_lease(wait_idle=args.wait_idle):
            dash_before = capture_dashboard_once()
            recorder = DashboardRecorder(machine_path)
            recorder.start()
            try:
                rc, _ = run_child_checked(cmd, cand_dir, env, log_path)
            finally:
                dash_during = recorder.stop()
                dash_after = capture_dashboard_once()

        result = {
            "mode": "timeline",
            "rc": rc,
            "out_dir": str(out_dir),
            "model": deploy["selected_model"],
            "phase": args.phase,
            "ctx": args.ctx,
            "gen_tokens": args.gen_tokens,
            "binary_sha256": sha256_file(cand_dir / "ds4-bench"),
            "csv_rows": parse_bench_csv(csv_path),
            "timeline": parse_timeline_tsv(tsv_path),
            "profile_dir": str(pdir),
            "profile_sessions": summarize_tokens_jsonl(pdir / "tokens.jsonl"),
            "prefill_layers": summarize_prefill_layers_jsonl(pdir / "events.jsonl"),
            "log": str(log_path),
            "dashboard": save_dashboard_bundle(out_dir, dash_before, dash_during, dash_after, machine_path),
        }
        emit_json(result, out_dir / "result.json")
        return rc


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ds4-harness", description=__doc__)
    sub = p.add_subparsers(dest="subcmd", required=True)

    p_rec = sub.add_parser("receipt", help="Emit raw environment, deployment, GGUF, telemetry, dashboard, and SiftText facts")
    p_rec.add_argument("--repo", default=str(DEFAULT_REPO))
    p_rec.add_argument("--model", default=None, help="Override ~/.dsv4/desired-model")
    p_rec.add_argument("--profile-dir", default=str(PROFILE_DIR))
    p_rec.add_argument("--sifttext-root", default=DS4_SIFTTEXT_ROOT)
    p_rec.add_argument("--no-dashboard", action="store_true")
    p_rec.add_argument("--out", default=None)
    p_rec.set_defaults(func=cmd_receipt)

    p_lease = sub.add_parser("lease", help="Run a command under the exclusive GPU lease")
    p_lease.add_argument("--wait-idle", type=int, default=None, help="Wait SEC quiet seconds then unload before running")
    p_lease.add_argument("--poll", type=float, default=5.0)
    p_lease.add_argument("cmd", nargs=argparse.REMAINDER)
    p_lease.set_defaults(func=cmd_lease)

    def add_common_bench(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--repo", default=str(DEFAULT_REPO), help="Candidate checkout path or git ref")
        sp.add_argument("--source-repo", default=str(DEFAULT_REPO), help="Base git repo when --repo/--baseline is a git ref")
        sp.add_argument("--model", default=None, help="Override ~/.dsv4/desired-model")
        sp.add_argument("--prompt-file", default=None)
        sp.add_argument("--env", action="append", default=[], help="Extra candidate KEY=VAL (repeatable; empty value unsets)")
        sp.add_argument("--out-dir", default=None)
        sp.add_argument("--wait-idle", type=int, default=None)
        sp.add_argument("--no-build", action="store_true")

    p_dec = sub.add_parser("decode", help="Production-matched decode benchmarking")
    add_common_bench(p_dec)
    p_dec.add_argument("--baseline", default=None, help="Baseline checkout path or git ref for cross-binary A/B/B/A")
    p_dec.add_argument("--toggle", default=None, help="Per-step env spec (NAME or NAME=CAND:CTRL,...)")
    p_dec.add_argument("--span", type=int, default=1)
    p_dec.add_argument("--ctx", type=int, default=2048)
    p_dec.add_argument("--ctx-alloc", type=int, default=0)
    p_dec.add_argument("--gen-tokens", type=int, default=64)
    p_dec.add_argument("--warmup", type=int, default=16)
    p_dec.add_argument("--repeats", type=int, default=1)
    p_dec.set_defaults(func=cmd_decode)

    p_pre = sub.add_parser("prefill", help="Production-matched prefill benchmarking")
    add_common_bench(p_pre)
    p_pre.add_argument("--baseline", default=None, help="Baseline checkout path or git ref for cross-binary A/B/B/A")
    p_pre.add_argument("--toggle", default=None, help="Env spec for metal_prefill_variant_bench")
    p_pre.add_argument("--prefix-tokens", type=int, default=4096)
    p_pre.add_argument("--initial-tokens", type=int, default=0)
    p_pre.add_argument("--prefill-chunk", type=int, default=2048)
    p_pre.add_argument("--gen-tokens", type=int, default=1, help="Decode tokens after prefill (ds4-bench mode; captures TTFT)")
    p_pre.add_argument("--repeats", type=int, default=1)
    p_pre.add_argument("--interleave", action="store_true")
    p_pre.set_defaults(func=cmd_prefill)

    p_ver = sub.add_parser("verify", help="Two-session determinism, full-logit diff, and hash parity")
    add_common_bench(p_ver)
    p_ver.add_argument("--baseline", default=None, help="Baseline checkout path or git ref for hash-parity")
    p_ver.add_argument("--toggle", default=None, help="Env spec for toggle-logits")
    p_ver.add_argument("--checks", default=None, help="Comma list from: session-match,toggle-logits,hash-parity")
    p_ver.add_argument("--prefix-tokens", type=int, default=96)
    p_ver.add_argument("--session-tokens", type=int, default=4)
    p_ver.add_argument("--warmup", type=int, default=8)
    p_ver.add_argument("--tokens", type=int, default=32)
    p_ver.add_argument("--parity-ctx", type=int, default=2048)
    p_ver.add_argument("--parity-tokens", type=int, default=32)
    p_ver.set_defaults(func=cmd_verify)

    p_tl = sub.add_parser("timeline", help="Raw per-kernel Metal encoder timeline")
    add_common_bench(p_tl)
    p_tl.add_argument("--phase", choices=("decode", "prefill", "all"), default="decode")
    p_tl.add_argument("--ctx", type=int, default=2048)
    p_tl.add_argument("--gen-tokens", type=int, default=16)
    p_tl.add_argument("--timeline-start", type=int, default=4)
    p_tl.add_argument("--timeline-count", type=int, default=4)
    p_tl.set_defaults(func=cmd_timeline)

    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
