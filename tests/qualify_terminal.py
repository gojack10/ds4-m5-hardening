"""uv run python tests/qualify_terminal.py ARTIFACT_DIR [MODEL.gguf]
No signals, HTTP, service changes or kill-on-timeout calls. Refuses a resident
engine; a stuck child intentionally retains the lease for supervised recovery.
"""
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

root = Path(__file__).resolve().parents[1]
out = Path(sys.argv[1]).resolve()
out.mkdir(parents=True, exist_ok=False)
journal = (out / "controller.jsonl").open("w")


def event(kind, **fields):
    journal.write(json.dumps(dict(event=kind, time=time.time(), **fields)) + "\n")
    journal.flush()


def absent():
    ps = subprocess.check_output(["ps", "-axo", "pid=,command="], text=True)
    for line in ps.splitlines():
        parts = line.split(None, 2)
        if len(parts) < 2:
            continue
        exe = Path(parts[1]).name.lower()
        # comm alone hides `python -m mlx_lm.server`; inspect its full argv.
        resident = exe == "ds4-server" or exe.startswith(("mlx_lm", "mlx-lm"))
        resident |= ("python" in exe or exe == "uv") and "mlx" in line.lower()
        assert not resident, line
    p = subprocess.Popen(["launchctl", "print", "gui/501/com.dsv4.server"],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    text, _ = p.communicate()  # no timeout kills
    assert p.returncode != 0 and 'Could not find service' in text, text
    p = subprocess.Popen(["lsof", "-nP", "-iTCP:8001", "-sTCP:LISTEN"],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    ports, _ = p.communicate()
    assert p.returncode == 1 and not ports, ports
    event("engines_absent", launchctl=text, process_snapshot=ps)


def publish(control, name, text):
    tmp = control / (name + ".controller-tmp")
    with tmp.open("x") as f:
        os.chmod(tmp, 0o600)
        f.write(text)
    tmp.replace(control / name)


def audit(path):
    pending, seen, complete, keepalive = set(), set(), set(), set()
    closed = False
    for line in (path / "stderr.log").read_text().splitlines():
        if line.startswith("TERMINAL_GPU close="):
            closed = True
        elif line.startswith("TERMINAL_GPU release="):
            closed = False
        m = re.match(r"FREEZE_BUFFER submit=(\d+) keepalive=(\d+)", line)
        if m:
            seq = int(m[1])
            assert not closed and seq not in seen, line
            pending.add(seq)
            seen.add(seq)
            if m[2] == "1":
                keepalive.add(seq)
        m = re.match(r"FREEZE_BUFFER complete=(\d+) keepalive=(\d+) status=(\d+) error=(\d+)", line)
        if m:
            seq = int(m[1])
            assert seq in pending and seq not in complete and (m[3], m[4]) == ('4', '0'), line
            assert (m[2] == '1') == (seq in keepalive), line
            pending.remove(seq)
            complete.add(seq)
    assert not pending and seen == complete
    result = dict(submitted=len(seen), individually_completed=len(complete),
                  keepalive_completed=len(keepalive), pending=sorted(pending))
    (path / "audit.json").write_text(json.dumps(result, indent=2))
    return result


def run(name, argv, gate=True, live=False):
    absent()
    path = out / name
    path.mkdir()
    control = path / "control"
    control.mkdir(mode=0o700)
    env = dict(os.environ)
    env.pop("DS4_METAL_DISABLE_QUEUE_KEEPALIVE", None)
    if gate:
        env["DS4_FREEZE_DIR"] = str(control)
    else:
        env.pop("DS4_FREEZE_DIR", None)
    with (path / "stdout.log").open("w") as stdout, (path / "stderr.log").open("w") as stderr:
        p = subprocess.Popen(argv, cwd=root, env=env, stdout=stdout, stderr=stderr)
        try:
            event("started", name=name, pid=p.pid)
            if live:
                for ticket, phase in [(1, "prefill"), (2, "decode")]:
                    deadline = time.monotonic() + 180
                    while True:
                        assert p.poll() is None, f"live child ended before {phase} ack"
                        try:
                            ack = json.loads((control / "ack").read_text())
                        except FileNotFoundError:
                            ack = {}
                        if ack.get("ticket") == ticket:
                            break
                        assert time.monotonic() < deadline, f"no {phase} ack"
                        time.sleep(0.01)
                    assert ack["pid"] == p.pid and ack["phase"] == phase
                    assert ack["submitted"] == ack["completed"] and ack["outstanding"] == 0
                    publish(control, "resume", f"{p.pid} {ticket + 1000}\n")
                    before = (path / "stdout.log").read_bytes()
                    time.sleep(1.2)  # real default-period keepalive must reach retained wait
                    assert p.poll() is None and (path / "stdout.log").read_bytes() == before
                    assert json.loads((control / "ack").read_text()) == ack
                    (path / f"ack-{phase}.json").write_text(json.dumps(ack, indent=2))
                    event("held_wrong_resume", name=name, ack=ack)
                    publish(control, "resume", f"{p.pid} {ticket}\n")
            rc = p.wait(timeout=180)
            assert rc == 0, (name, rc)
        finally:
            if p.poll() is None:
                event("stalled_NO_SIGNAL_lease_retained", name=name, pid=p.pid)
                # Never restore/release over a live unknown GPU child.
                p.wait()
    result = audit(path)
    event("settled", name=name, rc=rc, audit=result)
    return path


with open("/tmp/gpu-lease.lock", "a+") as lease:
    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
    event("lease_acquired")
    absent()
    for mode in ("off", "clean", "denied", "unknown", "pause"):
        run(mode, [str(root / "tests/test_terminal_metal"), mode], gate=mode != "off")
    if len(sys.argv) > 2:
        model = sys.argv[2]
        baseline = run("request-off", [str(root / "tests/test_terminal_request"), model, "baseline"], gate=False)
        held = run("request-held", [str(root / "tests/test_terminal_request"), model, "pause"], live=True)
        tokens = lambda p: re.findall(r"^TOKEN (\d+)$", (p / "stdout.log").read_text(), re.M)
        assert tokens(baseline) and tokens(baseline) == tokens(held)
        log = (held / "stderr.log").read_text()
        assert log.count("unchanged=1") == 2 and log.count("FREEZE_REJECT") >= 2
        event("live_request_equal", tokens=tokens(held))
    absent()
    event("lease_released_no_service_changes")
print(out)
