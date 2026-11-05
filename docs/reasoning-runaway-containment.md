# Exact reasoning-loop containment

DeepSeek V4.1 chat requests in the HTTP server abort with `reasoning_repetition`
on an uninterrupted exact
native-token period of 1–16 tokens lasting **at least 512 tokens AND 128 cycles**
in generated reasoning. The repeated unit must contain an ASCII letter and only
ASCII letters/digits/spaces/apostrophes. It is not a token ban, logit penalty,
command rewrite, fake successful stop, general output limit, or root-cause fix.
No public setting is needed for this narrow fixed safety boundary. Other model
syntaxes, raw completion requests, CLI and built-in agent generation are unchanged
and are not protected by this candidate.

Explicit ASCII/curly quotations, backtick/tilde code spans/fences, actual tool
scope, any tool-like marker in unclosed reasoning, and all answer/output text are
exempt. Delimiter state crosses native-token boundaries. Unmatched delimiters
fail toward exemption. Contraction apostrophes do not open quotes. Ordinary
intermittent/rhetorical repeats reset the exact run. Prompt tokens never enter
history. Tool/parser recovery is NOT attempted after the containment failure.

Failure is an HTTP 422 (`generation_error`, code `reasoning_repetition`) or an
SSE `error` event with a specific explanation; no
DONE, successful message stop, parsed tool call, or response checkpoint is
published. Provisional reasoning deltas already sent cannot be retracted.
The existing clean-abort restoration/invalidation and generation wrapper still
own session cleanup, cancellation callback release and safe worker completion.
No native admission, retirement or pending-owner drain implementation changes.
The non-streaming status deliberately avoids retryable 5xx; the server never
retries this failure. External client retry policies still require inspection.

## Evidence and limits

Two historical first-2048 native-token prefixes detect at generated ordinals
**1639** (`I'll do that`, onset 1128, period 4) and **660** (`I0`, onset 149,
period 2). Offline replay of the actual vocabulary-decoded native IDs measures
28.85 / 29.78 seconds from observed loop onset to these ordinals, rather than
18 minutes / nearly 4 hours until human interruption. These are historical
counterfactual stops, NOT fresh GPU reproductions or live native qualification.

The threshold is an engineering safety choice: 128 exact cycles and at least
512 uninterrupted tokens exceed normal short rhetorical repetition while both
captured incidents still fit the retained trace. It is not a learned semantic
classifier. Legitimate explicitly quoted/code/output repetition is exempt;
unmarked prose demanding 512+ identical tokens can still be rejected. Explicit
quoting is required for such data. Unmarked code cannot be identified reliably
by a token heuristic. Periods >16, newline/punctuation/non-ASCII units, changing
loops, unclosed quotes/code and tool-like spans can evade it. This is deliberately
NOT a general unattended-reliability guarantee or protection against command
corruption. It does not establish why token 43 was selected.

Detection is token-count bounded, not wall-clock bounded. For an eligible period
p it trips after max(512,128*p) tokens (at most 2048). Scalar decode has no extra
evaluation. A speculative block may already have evaluated up to 16 additional
tokens; none are parsed/published and normal abort cleanup discards the session
frontier. A wedged native evaluation is outside this mechanism's scope.
