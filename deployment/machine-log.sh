#!/bin/sh
# Append the M5 Max dashboard's per-second machine sample to
# ~/.dsv4/profile/machine.jsonl while the engine process ENGINE_PID runs.
# Rows join the recorder's tokens.jsonl by time: sampled_at against ts.
# Samples are ~25 KB with full shader-core and bandwidth telemetry; the file
# rotates once to machine.1.jsonl at 64 MiB (at most 128 MiB retained).
set -u
engine_pid="$1"
out="$HOME/.dsv4/profile/machine.jsonl"
cap=$((64 * 1024 * 1024))
dashboard="$HOME/.nix-profile/bin/m5-max-dashboard"

mkdir -p "$(dirname "$out")"
"$dashboard" --watch --json | while IFS= read -r line; do
    kill -0 "$engine_pid" 2>/dev/null || exit 0
    printf '%s\n' "$line" >> "$out"
    if [ "$(stat -f %z "$out")" -ge "$cap" ]; then
        mv "$out" "${out%.jsonl}.1.jsonl"
    fi
done
