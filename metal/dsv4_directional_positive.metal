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

/* Fused single-token V4.1 positive-only writer steering + BF16 rounding + HC=4 expand.
 * Every threadgroup runs the exact same 256-thread strided dot-product reduction as
 * kernel_dsv4_directional_steering_positive_f32 (40 KB total in L2/SLC) for 0-ULP parity,
 * then writes its 256 columns straight into the four BF16 HC residual streams. */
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
    scratch[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint step = nth >> 1; step > 0u; step >>= 1) {
        if (tid < step) scratch[tid] += scratch[tid + step];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float component = scratch[0];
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
