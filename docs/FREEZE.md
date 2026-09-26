# Opt-in retained Metal handoff

`DS4_FREEZE_DIR` enables a local, process-wide submission gate and boundary
telemetry. **Unset or empty is OFF.** The normal commit path still calls the same
Metal `commit`; it does not lock, retain extra buffers, drain, hash state, read
control files, or park a request. No HTTP API or automatic handoff policy is added.
The independent terminal protocol below is also OFF unless this variable is set.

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
   **Only a valid held ACK establishes eligibility to borrow compute; the host
   coordinator still owns the grant.** It records session,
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
recurrent/PLE state, attention/index prefix through the greater of trunk and
predictor frontiers, MTP residual, all allocated snap/snap2/snap0 recurrent/PLE
buffers and saved verifier-logit rows. Draft IDs, snapshot validity/positions,
`mtp_pos`, depth policy and pointer identities are part of session metadata.
It does not hash every transient scratch allocation or unused future KV row.
`FREEZE_MTP` makes these frontiers/drafts/snapshot-presence flags visible beside
the fingerprint. `FREEZE_PREFILL` and `FREEZE_RESET` show whether input ranges replayed.

**No automatic timeout, cancellation, or SIGTERM resume:** after ACK a borrower
may own the GPU. Silently reopening on a timeout/disconnect would violate that
lease. The controller must drain its borrower even on error. It can then return
the matching resume ticket, or explicitly retire a supported cancelled Qwen hold
as below. Neither a disconnect nor SIGTERM issues either command automatically.
A lost controller can strand an intentionally closed gate; recover explicitly,
never SIGKILL or shorten launchd/proxy drain timeouts. This is an opt-in capability,
not an unattended crash-recovering coordinator. It does not unload model memory.

## Qwen serial MTP progress (isolated qualification)

With the gate enabled and a bound request, the engine emits `FREEZE_BIND`
(PID/request nonce/session/request ID) and `FREEZE_TOKEN` from the common Qwen
speculative-cycle return, **before HTTP buffering or token pruning**. Each token
record carries PID, nonce, session, strictly increasing `ordinal`, one-based
committed `position`, token ID, last consumed native `resume_ticket` (0 before
first resume), and an engine monotonic diagnostic time. Unverified predictions
are not records. Native ordinals count successfully returned cycle tokens,
including ones the caller might subsequently discard; they never rewind.
`FREEZE_REWIND` records actual position and predictor rollback.

Pause `ack` adds `generated` (the ordinal high-water) and `resume_ticket`.
After retained-state equality and native reopen succeed, `FREEZE_EPOCH` binds
the new resume ticket to that unchanged high-water/position. The host must map
that saved ticket to its new core run, require the same execution/request/cache,
and accept progress only with that ticket and an ordinal strictly above the
saved high-water. Old logs, buffered SSE, predicted drafts, or position alone
cannot pay progress debt. Each record must be consumed at most once; this log
is private evidence, not a receipt/grant endpoint. The host must separately
bind process incarnation and current log offset/lifecycle; PID/pointer alone
are insufficient. Missing telemetry or unqualified paths remain ineligible.

Only cooperative **between-cycle** holds are provided. A pause arriving during
verify/draft/snapshot work waits until it returns; it does not interrupt a kernel
or park halfway through a mutation. Retirement uses the same boundary, before
another cycle. `tests/test_mtp_request.c` exercises the real `glm_mtp=true` engine
with production 500000 context capacity/YaRN2 and natural accept/reject, explicit
snapshot rewind, OFF/unpaused/held equality and independent negative processes.
The research controller additionally launches the actual private `ds4-server
--mtp` loopback path. See `/Users/jack/research/bend/ds4-mtp-qualification-2026-09-25.md`
for the actual outcome and exact tested/excluded modes; source availability does
not by itself qualify every MTP path or authorize deployment.

## Terminal close/drain (idle serial owner)

This is a **different boundary and receipt**, not a retained pause or a cancellation
command. The serial worker services it only after `generate_job` cleanup and
`job_complete`. Admission also counts client-side request parsing (which can encode
images before enqueue); a nonempty queue or any admitted request denies close.
The worker and request admission share `server.mu`. Native close then serializes
with *every* Metal buffer commit. HTTP EOF, empty activity telemetry, or a tail
fence alone is never a receipt.

At startup the private directory receives `terminal-engine` JSON: `pid`, an
opaque decimal-string `engine` incarnation, and `supported` (exactly 0/1).
Support is limited to non-batched, single-session Metal Qwen3.8/V4.1 without
TP/distributed or SSD streaming. All other/unknown states deny. No separate
control thread is created; the opted-in idle worker polls at 10 ms.

Atomically publish a private regular `terminal` file:

```text
PID ENGINE POSITIVE_COMMAND_SERIAL POSITIVE_TERMINAL_TICKET close
```

`ENGINE` is copied exactly from this process's `terminal-engine`. Serials and
terminal tickets are positive uint64 decimals; serials increase for **every**
command, including denials. Tickets increase for each new terminal hold. They
are a separate namespace from retained pause tickets. Use actions `status`,
`release`, or `retire` with the held ticket and a **new serial**. Wrong identity,
malformed commands and repeated/older serials are ignored (never a new ack).
Wrong/stale tickets are refused. A failed/uncertain close retains request
admission closed; there is no implicit recovery or reopen.

`terminal-ack` is atomically published, never use `terminal-ack.tmp`. Require
`kind="terminal"`, the exact pid/incarnation/serial/ticket/action, `ok=1`,
`admission_closed=1`, `retired=0`, `closed=1`, `clean=1`, `failed=0`, `outstanding=0`,
`submitted=completed`, and `keepalive_submitted=keepalive_completed`.
Boolean-like fields are exactly integer 0/1, never general truthiness. Release
and retirement acks are not borrowing receipts. Before consuming a held receipt, issue a fresh
`status` challenge and check live process incarnation and continuous ownership.
Host ticket maps must make receipt consumption one-shot; the file is historical
data, not a reusable capability or grant. This receipt identifies an idle engine,
not a retained request/cache or which request finished: the serialized outer
admission owner must bind it to the exact main request/run before MainFinished. Missing/stale status, identity loss,
error or any uncertainty denies. Never relabel `ack` as `terminal-ack`, or use a
receipt after its matching release. `retire` permanently prevents release and
new request admission; it does not cancel a parked request or terminate the
process. Graceful shutdown remains separately supervised.

The opt-in native ledger retains every committed buffer until that individual
buffer reports Metal `Completed` without error. `FREEZE_BUFFER` diagnostics name
each submit/completion ID and mark keepalive buffers. This includes tail work
not in the normal engine pending-buffer list. Close does not submit an extra
fence: it closes first, then reaps that ledger (5 s deadline; timeout/errors
poison and deny). Unsubmitted owner batch/deferred work is unknown and denies,
not a guessed successful drain.

Main and TP keepalive use the same admission lock. During a terminal hold their
periodic, uncommitted buffers are discarded at that lock and counted as
`keepalive_parked`, not submitted/completed; the real thread is not disabled for
qualification. Previously admitted keepalive buffers must individually finish.
On clean explicit release keepalive can submit again. In contrast the existing
retained pause still blocks keepalive until its matching `resume`; neither
terminal release nor retirement can consume a retained pause.

Any *other* native submission after terminal close logs `TERMINAL_DENIED`,
returns failure immediately through the C GPU API (no wait on an uncommitted
buffer), and permanently poisons the receipt. Catching/ignoring that error cannot
restore it: status is failed/unclean, release and new close deny; restart requires
separate supervised authority. An HTTP admission rejection does not attempt a
GPU submission and does not poison a healthy receipt. Clean empty native teardown
does not manufacture a submission. Full Metal cleanup ends execution identity
and revokes the hold permanently, even if this PID later reinitializes Metal.
Real admitted GPU/driver work must still finish;
a timeout is not permission to destroy it or overlap another owner.

This proves only accounted DS4-owned Metal work for the qualified path, not
other applications, CPU idleness, memory release, all model families, arbitrary
extensions, or a crash-recovering coordinator. No timeout, disconnect,
cancellation or SIGTERM automatically resumes either kind of hold. Idle terminal
close does not dispose of a retained request; use the separate protocol below.

Build model-free checks with `make tests/test_terminal_metal`. With other engines
absent, `uv run python tests/qualify_terminal.py /absolute/new/artifact-directory`
acquires the shared `/tmp/gpu-lease.lock`, qualifies real keepalive/tail buffers,
denial/poison, stale tickets, held teardown and existing native pause/resume.
An optional GGUF argument additionally runs the same real serial engine request
OFF and parked at prefill/decode, checking equal output tokens and unchanged
retained fingerprints. This is direct engine testing, **not** a production HTTP
or proxy integration trial. The harness never signals children or services; it
refuses a resident engine and retains the lease if a child stalls.

## Cancelled held Qwen request (post-unwind receipt)

Only the pinned single serial Metal **Qwen text** path supports this retirement.
V4.1 retirement is denied: its unwind can run a pending output head. Terminal
`supported=1` is not a retirement capability assertion. No TP/distributed, SSD,
batched or multimodal retirement is qualified. The host must retain its outer
reservation and stop/drain every borrower before sending this command.

The live `ack` now includes a random decimal-string request `nonce`, retained for
this request only. Bind it to the actual process incarnation, request ID, session,
cache and saved pause ticket. Atomically publish the private regular file `retire`:

```text
PID NONCE SAVED_PAUSE_TICKET REQUEST_ID
```

The held loop checks all four fields, before checking resume. A match converts
the native pause to an **irreversible closed hold**, without an intervening
reopen. Keepalive wakes only into intentional terminal parking. Qwen prefill or
decode returns to its owning serial worker without ordinary cancellation's
rewind/re-prefill. Invalid identity/ticket does not unwind or acknowledge.
Never intentionally send competing resume and retire actions: host sequencing
owns that race. No resume, terminal release, or reused retire can reopen a
retired hold; supervised future process recovery is a separate lifecycle task.

Only after the request stack returns, `job_complete` runs, and every admitted
reader/parser finishes cleanup does the worker publish **`retire-ack`**. It is
not `ack` or `terminal-ack`, and neither request EOF nor an exception is equivalent.
Require `kind="cancelled-held"`, matching pid/nonce/ticket, `stack_unwound=1`,
`ok=closed=clean=1`, `failed=outstanding=0`, and `submitted=completed`. These are
integer fields except the nonce string. The native ledger covers each successful
buffer including keepalive. Unsubmitted owner work, denied submissions or
uncertain native state cannot produce an eligible receipt.

The first post-unwind receipt has serial0. Before consuming it, send a new
private `retire-status` challenge:

```text
PID NONCE SAVED_PAUSE_TICKET POSITIVE_INCREASING_SERIAL
```

Only the same serial owner can answer from the still-closed native ledger.
Wrong/old serials or identities produce no fresh ack. Require the exact serial,
continuous incarnation/hold and clean status; never reuse a historical file or
mix counters from different processes. The host consumes retirement once and
tombstones its ticket. A fresh status is health evidence, not a second retirement
or compute grant. Retired session/cache allocations may remain pinned: no new
request admission is permitted, and final resource release must itself not
submit. Unknown cleanup retains the global reservation.

`tests/test_retire_request.c` exercises real Qwen prefill/decode stack return,
wrong/consumed native ticket denial, poisoned and unsubmitted cleanup states.
The external controller in `two-gaps-work/qualify.py` (research workspace) drives
identity/replay/status checks and audits individual Metal completions. This is
direct-engine evidence, not HTTP disconnect or proxy qualification.

`make test-freeze-control` checks the parsers, default-OFF, directory and file safety.
Live acceptance must additionally check stale-ticket refusal, real keepalive
blocking, equal counters, retained prompt ranges, correct output and subsequent
inference through production proxy wiring. Default-OFF live checks must include
ordinary generation, cache reuse and tool turns. Do not launch a second model
instance for these checks.
