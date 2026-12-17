#!/bin/sh
set -eu

HOME_DIR="/Users/jack"
DS4_DIR="$HOME_DIR/ds4"
STATE_DIR="$HOME_DIR/.dsv4"
MODEL_DIR="$STATE_DIR/models"
GLM_DIR="$DS4_DIR/runtimes/glm-1485eb283928"
QWEN_DIR="$DS4_DIR/runtimes/qwen-23f9e6d99db3"
PORT="8001"

mkdir -p "$STATE_DIR"
desired="$(tr -d ' \t\r\n' < "$STATE_DIR/desired-model")"
: "${DS4_METAL_MEMORY_REPORT:=1}"
export DS4_METAL_MEMORY_REPORT

case "$desired" in
    ds41|deepseek-v4.1-flash)
        model_id="deepseek-v4.1-flash"
        binary="$DS4_DIR/ds4-server"
        runtime="$DS4_DIR"
        model="$MODEL_DIR/DeepSeek-V4.1-Flash-1214-IQ2_XXS-Q2_K-imatrix.gguf"
        ;;
    qwen|qwen3.8-flash-next)
        model_id="qwen3.8-flash-next"
        binary="$QWEN_DIR/ds4-server"
        runtime="$QWEN_DIR"
        model="$MODEL_DIR/Qwen3.8-Flash-Next-Q4.gguf"
        ;;
    glm|glm-5.3-flash)
        model_id="glm-5.3-flash"
        binary="$GLM_DIR/ds4-server"
        runtime="$GLM_DIR"
        model="$MODEL_DIR/GLM-5.3-Flash-Q2.gguf"
        ;;
    *)
        printf 'Unknown desired DS4 model: %s\n' "$desired" >&2
        exit 1
        ;;
esac

if [ ! -f "$model" ]; then
    printf 'Model weights are missing: %s\n' "$model" >&2
    exit 1
fi
if [ "$model_id" = "glm-5.3-flash" ] && \
   [ "$(/usr/bin/shasum -a 256 "$binary" | cut -d ' ' -f 1)" != "1485eb2839289b738f2fb90c6e99034a7ca7fc6e652cd881ec2266a617fcd986" ]; then
    printf 'GLM runtime binary is not qualified\n' >&2
    exit 1
fi
printf '%s\n' "$model_id" > "$STATE_DIR/active-model.intent"
printf '[%s] starting %s on port %s\n' "$(date)" "$model_id" "$PORT" >> "$STATE_DIR/dsv4-wrapper.log"

case "$model_id" in
    deepseek-v4.1-flash)
        export DS4_METAL_STREAMING_SLAB_RESIDENCY=1
        export DS4_PROFILE_DIR="$STATE_DIR/profile"
        export DS4_ENGRAM_PARALLEL_DECODE=1
        # GiB the expert cache borrows during decode beyond the prefill
        # reserve. 10 filled the engine's GPU working-set rule at --ctx
        # 1000000 (107.0 of ~107.5 GiB allocated under load on December 16);
        # 7 leaves room for the ~0.9 GiB vision encoder plus about 2 GiB spare.
        export DS4_METAL_STREAMING_DECODE_CACHE_EXTENSION_EXTRA_GIB=7
        # GiB of that borrowed cache a long prompt read leaves in place. The
        # read's memory peak sat 6-10 GiB under decode's on November 24.
        export DS4_METAL_STREAMING_DECODE_CACHE_EXTENSION_PREFILL_KEEP_GIB=8
        # One log line per layer of each long prompt read: time waiting for
        # the layer to load, and time on the GPU.
        export DS4_METAL_GRAPH_PREFILL_PROFILE=1
        # Machine state beside the recorder; exec keeps this shell's PID, and
        # launchd stops the logger with the engine's job.
        "$DS4_DIR/deployment/machine-log.sh" "$$" </dev/null >/dev/null 2>&1 &
        exec "$binary" --chdir "$runtime" -m "$model" \
            --metal --ssd-streaming --power 100 \
            --ssd-streaming-cache-experts 64GB --ctx 1000000 \
            --dir-steering-file "$STATE_DIR/adapters/msuiche-1214-writer-fold.ds41dir" \
            --dir-steering-strength 1.0 --block-reasoning-repeats \
            --vision "$MODEL_DIR/DeepSeek-V4.1-Flash-1214-Vision.gguf" \
            --kv-disk-dir "$STATE_DIR/kv" --port "$PORT"
        ;;
    qwen3.8-flash-next)
        export DS4_QWEN4_YARN_FACTOR=4
        export DS4_QWEN4_PREFILL_CHUNK=4096
        exec "$binary" --chdir "$runtime" -m "$model" --mtp --ctx 750000 --port "$PORT"
        ;;
    glm-5.3-flash)
        unset DS4_QWEN4_YARN_FACTOR DS4_QWEN4_PREFILL_CHUNK
        unset DS4_METAL_STREAMING_SLAB_RESIDENCY DS4_METAL_GPU_BUSY_PROFILE
        unset DS4_METAL_STREAMING_EXPERT_TIMING_SUMMARY DS4_ENGRAM_PARALLEL_DECODE
        exec "$binary" --chdir "$runtime" -m "$model" --metal --power 100 --ctx 500000 --port "$PORT"
        ;;
esac
