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
