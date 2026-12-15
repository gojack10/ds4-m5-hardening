/* V4.1 writer intervention: edit only a positive directional component.
 * This is a projection rule, not a classifier of refusal or other behavior. */
kernel void kernel_dsv4_directional_steering_positive_f32(
        constant ds4_metal_args_dsv4_directional_steering_project & args,
        device float *x,
        device const float *directions,
        threadgroup float *scratch [[threadgroup(0)]],
        uint row [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]) {
    if (row >= args.rows || args.width == 0) return;

    device float *xr = x + (uint64_t)row * args.width;
    device const float *dir = directions + (uint64_t)args.layer * args.width;
    const uint nth = args.n_threads;

    float sum = 0.0f;
    for (uint i = tid; i < args.width; i += nth) sum += xr[i] * dir[i];
    scratch[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint step = nth >> 1; step > 0; step >>= 1) {
        if (tid < step) scratch[tid] += scratch[tid + step];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float component = scratch[0];
    if (component > 0.0f) {
        const float coeff = args.scale * component;
        for (uint i = tid; i < args.width; i += nth) xr[i] -= coeff * dir[i];
    }
}

/* Exact 0-ULP 2-barrier binary-tree reduction for nth == 256 (matching the
 * original 8-barrier loop scratch[tid] += scratch[tid + step] bit-for-bit). */
static inline float ds4_exact_tree_reduce_256(
        float sum,
        threadgroup float * scratch,
        uint tid,
        uint nth) {
    scratch[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (nth == 256u) {
        if (tid < 32u) {
            #pragma clang fp reassociate(off)
            const float s0 = scratch[tid] + scratch[tid + 128u];
            const float s1 = scratch[tid + 64u] + scratch[tid + 192u];
            const float s2 = scratch[tid + 32u] + scratch[tid + 160u];
            const float s3 = scratch[tid + 96u] + scratch[tid + 224u];
            const float a = s0 + s1;
            const float b = s2 + s3;
            float v = a + b;
            v += simd_shuffle_down(v, 16u);
            v += simd_shuffle_down(v, 8u);
            v += simd_shuffle_down(v, 4u);
            v += simd_shuffle_down(v, 2u);
            v += simd_shuffle_down(v, 1u);
            if (tid == 0u) scratch[0] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return scratch[0];
    }
    for (uint step = nth >> 1; step > 0u; step >>= 1) {
        if (tid < step) scratch[tid] += scratch[tid + step];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return scratch[0];
}

/* Fused single-token V4.1 positive-only writer steering + BF16 rounding + HC=4 expand.
 * Uses 2-barrier exact binary-tree reduction for 0-ULP parity with
 * kernel_dsv4_directional_steering_positive_f32. */
kernel void kernel_dsv41_writer_positive_bf16_hc_expand4(
        constant ds4_metal_args_dsv4_directional_steering_project & args [[buffer(0)]],
        device const float * x          [[buffer(1)]],
        device const float * directions [[buffer(2)]],
        device const float * residual   [[buffer(3)]],
        device const float * post       [[buffer(4)]],
        device const float * comb       [[buffer(5)]],
        device       float * dst        [[buffer(6)]],
        threadgroup  float * scratch    [[threadgroup(0)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]) {
    const uint width = args.width;
    const uint nth = args.n_threads;
    if (width == 0u || nth == 0u) return;

    device const float *dir = directions + (uint64_t)args.layer * width;
    float sum = 0.0f;
    for (uint i = tid; i < width; i += nth) sum += x[i] * dir[i];
    const float component = ds4_exact_tree_reduce_256(sum, scratch, tid, nth);
    const uint d = tg * nth + tid;
    if (d >= width) return;

    float block_v = x[d];
    if (component > 0.0f) {
        block_v -= (args.scale * component) * dir[d];
    }
    block_v = ds4_bf16_round(block_v);

    const float r0 = residual[d];
    const float r1 = residual[d + width];
    const float r2 = residual[d + 2u * width];
    const float r3 = residual[d + 3u * width];
    FOR_UNROLL (uint dst_hc = 0u; dst_hc < 4u; ++dst_hc) {
        float acc = block_v * post[dst_hc];
        acc += comb[dst_hc + 0u] * r0;
        acc += comb[dst_hc + 4u] * r1;
        acc += comb[dst_hc + 8u] * r2;
        acc += comb[dst_hc + 12u] * r3;
        dst[d + dst_hc * width] = ds4_bf16_round(acc);
    }
}

/* Fused single-token writer steering + BF16 + HC=4 expand + deferred_collapse_part:
 * Launched with 32 TGs x 256 threads for width == 5120 (n4 == 1280).
 * Every TG computes exact component in 2 barriers, then simdgroup 0 (32 lanes)
 * writes both after_attn (4 streams) and collapsed (g->x) and reduces slots[tg]
 * in the exact order of kernel_dsv41_deferred_collapse_part. */
kernel void kernel_dsv41_writer_positive_bf16_hc_expand4_collapse_part(
        constant ds4_metal_args_dsv4_directional_steering_project & args [[buffer(0)]],
        device const float * x          [[buffer(1)]],
        device const float * directions [[buffer(2)]],
        device const float * residual   [[buffer(3)]],
        device const float * split      [[buffer(4)]],
        device       float * dst        [[buffer(5)]],
        device       float * collapsed  [[buffer(6)]],
        device       float * slots      [[buffer(7)]],
        threadgroup  float * scratch    [[threadgroup(0)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]) {
    const uint width = args.width;
    const uint nth = args.n_threads;
    if (width == 0u || nth == 0u) return;

    device const float *dir = directions + (uint64_t)args.layer * width;
    float sum = 0.0f;
    for (uint i = tid; i < width; i += nth) sum += x[i] * dir[i];
    const float component = ds4_exact_tree_reduce_256(sum, scratch, tid, nth);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float * pre  = split;
    device const float * post = split + 4u;
    device const float * comb = split + 8u;
    const float w0 = pre[0], w1 = pre[1], w2 = pre[2], w3 = pre[3];

    const uint d = (tid < 128u) ? (tg * 128u + tid) : (4096u + tg * 128u + (tid - 128u));
    if (d < width) {
        float block_v = x[d];
        if (component > 0.0f) {
            block_v -= (args.scale * component) * dir[d];
        }
        block_v = ds4_bf16_round(block_v);

        const float r0 = residual[d];
        const float r1 = residual[d + width];
        const float r2 = residual[d + 2u * width];
        const float r3 = residual[d + 3u * width];
        float oh[4];
        FOR_UNROLL (uint dst_hc = 0u; dst_hc < 4u; ++dst_hc) {
            float acc = block_v * post[dst_hc];
            acc += comb[dst_hc + 0u] * r0;
            acc += comb[dst_hc + 4u] * r1;
            acc += comb[dst_hc + 8u] * r2;
            acc += comb[dst_hc + 12u] * r3;
            const float r = ds4_bf16_round(acc);
            dst[d + dst_hc * width] = r;
            oh[dst_hc] = r;
        }
        const float cv = ds4_bf16_round(fma(oh[3], w3, fma(oh[2], w2, fma(oh[1], w1, oh[0] * w0))));
        collapsed[d] = cv;
        scratch[tid] = cv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 32u) {
        threadgroup const float4 * s4 = (threadgroup const float4 *)scratch;
        float sumf = 0.0f;
        const float4 v0 = s4[tid];
        sumf += dot(v0, v0);
        if (tg < 8u) {
            const float4 v1 = s4[32u + tid];
            sumf += dot(v1, v1);
        }
        sumf = simd_sum(sumf);
        if (tid == 0u) slots[tg] = sumf;
    }
}
