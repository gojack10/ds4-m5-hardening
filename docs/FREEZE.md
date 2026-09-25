# Opt-in retained Metal handoff

`DS4_FREEZE_DIR` enables a local, process-wide submission gate and boundary
telemetry. **Unset or empty is OFF.** The normal commit path still calls the same
Metal `commit`; it does not lock, retain extra buffers, drain, hash state, read
control files, or park a request. No HTTP API or automatic handoff policy is added.

Supported boundary owners: one serial text request in the Metal Qwen3.8 or
DeepSeek V4.1 server. Batched serving, distributed/TP ownership, other model
families, and multimodal prefill are not enabled by this interface. Every Metal
command-buffer producer, including ordinary and TP keepalive, uses the common
gate. This is not proof of a TP/distributed handoff or global exclusion of other
macOS applications.

## Controller contract

1. Before starting the process, create a unique **0700**, user-owned directory;
   set `DS4_FREEZE_DIR` to its absolute path. Keep the environment immutable for
   the process lifetime. Do not reuse an old directory across launches.
2. Serialize admission using the existing proxy chat ownership. Send the real
   request through `:8002` with a unique `X-Pi-Request-Id`.
3. Atomically rename a file to `request`, containing:
   ```text
   PID POSITIVE_MONOTONIC_TICKET prefill REQUEST_ID
   ```
   or use phase `decode`. Tickets are unsigned 64-bit decimal and increase for
   the lifetime of the process. No spaces in request IDs. A nonmatching PID,
   request ID, phase, or stale/malformed ticket cannot request a pause.
4. Wait for atomically published `ack` JSON with matching PID/ticket/phase.
   **Only ACK grants permission to borrow compute.** It records session,
   position, retained-state fingerprint, submitted/completed counts and
   `outstanding:0`. Every submitted buffer has individually reached successful
   Metal completion; the gate is closed before the final drain. GPU errors or
   state/accounting/publication inconsistencies fail closed, not false-success.
5. Finish/drain the borrower. Atomically publish `resume` containing:
   ```text
   PID TICKET
   ```
   Both must match. Wrong tickets are logged as `FREEZE_REJECT` and cannot reopen
   the gate. Wait for `FREEZE_STATE RESUME ... unchanged=1` and `FREEZE_GPU RESUME`.

Use regular owner-controlled files in the private directory. Symlinks and
world/group-writable control files are rejected. Do not create `ack.tmp` yourself.
Directory validation and per-process/request binding are guardrails against
accidental misuse; this is not a sandbox against another process running as you.

## Retention and lifecycle

Prefill parks after checkpoint tokens/graph position are advanced and the chunk
has finished, before evaluating the next range. V4.1 deferred-decoder chunks are
not eligible. Decode parks at the serial generation-loop boundary, retaining its
stack, MTP state, logits, model, graph and KV. No rewind, invalidation, disk-KV,
checkpoint reload, or interruption recovery is introduced.

The FNV-64 hash is observational, not cryptographic or serialization. It covers
session metadata, checkpoint tokens, valid logits, V4.1 live KV/residual, or Qwen
recurrent/PLE state, used attention/index prefix and MTP residual. It does not
hash every scratch allocation or every speculative snapshot, which still remain
resident. `FREEZE_PREFILL` and `FREEZE_RESET` show whether input ranges replayed.

**No automatic timeout, cancellation, or SIGTERM resume:** after ACK a borrower
may own the GPU. Silently reopening on a timeout/disconnect would violate that
lease. The controller must drain its borrower and return the matching ticket even
on error, then let the request finish/cancel before graceful service shutdown.
A lost controller can strand an intentionally closed gate; recover explicitly,
never SIGKILL or shorten launchd/proxy drain timeouts. This is an opt-in capability,
not an unattended crash-recovering coordinator. It does not unload model memory.

`make test-freeze-control` checks parser, default-OFF, directory and file safety.
Live acceptance must additionally check stale-ticket refusal, real keepalive
blocking, equal counters, retained prompt ranges, correct output and subsequent
inference through production proxy wiring. Default-OFF live checks must include
ordinary generation, cache reuse and tool turns. Do not launch a second model
instance for these checks.
