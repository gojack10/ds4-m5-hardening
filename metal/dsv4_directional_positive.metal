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

/* Fused single-token V4.1 writer steering (positive-only or full projection) +
 * BF16 rounding + HC=4 expand. Uses 2-barrier exact binary-tree reduction for
 * 0-ULP parity with kernel_dsv4_directional_steering_{positive,project}_f32. */
template <bool POSITIVE_ONLY>
static inline void ds4_writer_bf16_hc_expand4_impl(
        constant ds4_metal_args_dsv4_directional_steering_project & args,
        device const float * x,
        device const float * directions,
        device const float * residual,
        device const float * post,
        device const float * comb,
        device       float * dst,
        threadgroup  float * scratch,
        uint tg,
        uint tid) {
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
    if (!POSITIVE_ONLY || component > 0.0f) {
        const float coeff = args.scale * component;
        block_v -= coeff * dir[d];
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
    ds4_writer_bf16_hc_expand4_impl<true>(args, x, directions, residual, post, comb, dst, scratch, tg, tid);
}

kernel void kernel_dsv41_writer_project_bf16_hc_expand4(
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
    ds4_writer_bf16_hc_expand4_impl<false>(args, x, directions, residual, post, comb, dst, scratch, tg, tid);
}

/* Fused single-token writer steering + BF16 + HC=4 expand + deferred_collapse_part:
 * Launched with 32 TGs x 256 threads for width == 5120 (n4 == 1280).
 * Every TG computes exact component in 2 barriers, then simdgroup 0 (32 lanes)
 * writes both after_attn (4 streams) and collapsed (g->x) and reduces slots[tg]
 * in the exact order of kernel_dsv41_deferred_collapse_part. */
template <bool POSITIVE_ONLY>
static inline void ds4_writer_bf16_hc_expand4_collapse_part_impl(
        constant ds4_metal_args_dsv4_directional_steering_project & args,
        device const float * x,
        device const float * directions,
        device const float * residual,
        device const float * split,
        device       float * dst,
        device       float * collapsed,
        device       float * slots,
        threadgroup  float * scratch,
        uint tg,
        uint tid) {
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
        if (!POSITIVE_ONLY || component > 0.0f) {
            const float coeff = args.scale * component;
            block_v -= coeff * dir[d];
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
    ds4_writer_bf16_hc_expand4_collapse_part_impl<true>(
        args, x, directions, residual, split, dst, collapsed, slots, scratch, tg, tid);
}

kernel void kernel_dsv41_writer_project_bf16_hc_expand4_collapse_part(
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
    ds4_writer_bf16_hc_expand4_collapse_part_impl<false>(
        args, x, directions, residual, split, dst, collapsed, slots, scratch, tg, tid);
}

/* Pass 1 of fused single-token post-FFN HC=4 expand (routed + shared) + mean
 * for residual_mean_equal (0-ULP exact to kernel_dsv4_hc_expand4_serial_add_bf16
 * followed by kernel_ds41_residual_mean_equal with nth=256).
 * Launched as 40 TGs x 128 threads = 5,120 threads (1 thread per column across all 40 cores);
 * writes dst[4 x 5120] and L2-hot mean_buf[5120] (20 KB). */
kernel void kernel_dsv41_hc_expand4_add_bf16_residual_dot(
        constant ds4_metal_args_dsv4_directional_steering_project & args [[buffer(0)]],
        device const float * block_out  [[buffer(1)]],
        device const float * block_add  [[buffer(2)]],
        device const float * residual   [[buffer(3)]],
        device const float * split      [[buffer(4)]],
        device const float * directions [[buffer(5)]],
        device       float * dst        [[buffer(6)]],
        device       float * mean_buf   [[buffer(7)]],
        uint gid [[thread_position_in_grid]]) {
    (void)args; (void)directions;
    if (gid >= 5120u) return;
    const uint d = gid;
    device const float * post = split + 4u;
    device const float * comb = split + 8u;

    const float block_v = ds4_bf16_round(block_out[d] + block_add[d]);
    const float r0 = residual[d];
    const float r1 = residual[5120u + d];
    const float r2 = residual[2u * 5120u + d];
    const float r3 = residual[3u * 5120u + d];

    float oh[4];
    for (uint dst_hc = 0u; dst_hc < 4u; ++dst_hc) {
        float acc = block_v * post[dst_hc];
        acc += comb[dst_hc + 0u] * r0;
        acc += comb[dst_hc + 4u] * r1;
        acc += comb[dst_hc + 8u] * r2;
        acc += comb[dst_hc + 12u] * r3;
        const float o = ds4_bf16_round(acc);
        dst[dst_hc * 5120u + d] = o;
        oh[dst_hc] = o;
    }
    mean_buf[d] = ((oh[0] + oh[1]) + (oh[2] + oh[3])) * 0.25f;
}

/* Pass 2 of fused post-FFN residual_mean_equal + BF16 (+ optional next-layer collapse_part).
 * Computes exact dot(mean_buf, dir) from L2-hot 20 KB mean_buf in 2 barriers (0-ULP exact),
 * subtracts coeff*dir[d] from all 4 HC streams, rounds to BF16, and optionally writes
 * next-layer collapsed + slots[tg]. */
template <bool DO_COLLAPSE>
static inline void ds4_residual_apply_bf16_impl(
        constant ds4_metal_args_dsv4_directional_steering_project & args,
        device const float * mean_buf,
        device const float * directions,
        device const float * split,
        device       float * dst,
        device       float * collapsed,
        device       float * slots,
        threadgroup  float * scratch,
        uint tg,
        uint tid) {
    const uint width = args.width;
    const uint nth = args.n_threads;
    device const float * dir = directions + (uint64_t)args.layer * width;
    float dsum = 0.0f;
    for (uint j = tid; j < width; j += nth) {
        dsum += mean_buf[j] * dir[j];
    }
    const float component = ds4_exact_tree_reduce_256(dsum, scratch, tid, nth);
    if (DO_COLLAPSE) threadgroup_barrier(mem_flags::mem_threadgroup);

    const float coeff = args.scale * component;

    const uint d = DO_COLLAPSE
        ? ((tid < 128u) ? (tg * 128u + tid) : (4096u + tg * 128u + (tid - 128u)))
        : (tg * 256u + tid);
    if (d < 5120u) {
        const float dj = dir[d];
        float oh[4];
        for (uint h = 0u; h < 4u; ++h) {
            float v = dst[h * 5120u + d];
            v -= coeff * dj;
            const float r = ds4_bf16_round(v);
            dst[h * 5120u + d] = r;
            oh[h] = r;
        }
        if (DO_COLLAPSE) {
            const float w0 = split[0], w1 = split[1], w2 = split[2], w3 = split[3];
            const float cv = ds4_bf16_round(fma(oh[3], w3, fma(oh[2], w2, fma(oh[1], w1, oh[0] * w0))));
            collapsed[d] = cv;
            scratch[tid] = cv;
        }
    }
    if (DO_COLLAPSE) {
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
}

kernel void kernel_ds41_residual_apply_bf16(
        constant ds4_metal_args_dsv4_directional_steering_project & args [[buffer(0)]],
        device const float * partial    [[buffer(1)]],
        device const float * directions [[buffer(2)]],
        device const float * split      [[buffer(3)]],
        device       float * dst        [[buffer(4)]],
        threadgroup  float * scratch    [[threadgroup(0)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]) {
    ds4_residual_apply_bf16_impl<false>(args, partial, directions, split, dst, dst, dst, scratch, tg, tid);
}

kernel void kernel_ds41_residual_apply_bf16_collapse_part(
        constant ds4_metal_args_dsv4_directional_steering_project & args [[buffer(0)]],
        device const float * partial    [[buffer(1)]],
        device const float * directions [[buffer(2)]],
        device const float * split      [[buffer(3)]],
        device       float * dst        [[buffer(4)]],
        device       float * collapsed  [[buffer(5)]],
        device       float * slots      [[buffer(6)]],
        threadgroup  float * scratch    [[threadgroup(0)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]) {
    ds4_residual_apply_bf16_impl<true>(args, partial, directions, split, dst, collapsed, slots, scratch, tg, tid);
}

/* Fused single-token unsteered post-FFN HC=4 expand (routed + shared) + next-layer collapse_part.
 * Launched as 32 TGs x 256 threads for width == 5120. */
kernel void kernel_dsv41_hc_expand4_add_bf16_collapse_part(
        device const float * block_out [[buffer(0)]],
        device const float * block_add [[buffer(1)]],
        device const float * residual  [[buffer(2)]],
        device const float * split     [[buffer(3)]],
        device       float * dst       [[buffer(4)]],
        device       float * collapsed [[buffer(5)]],
        device       float * slots     [[buffer(6)]],
        threadgroup  float * scratch   [[threadgroup(0)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]) {
    device const float * pre  = split;
    device const float * post = split + 4u;
    device const float * comb = split + 8u;
    const float w0 = pre[0], w1 = pre[1], w2 = pre[2], w3 = pre[3];
    const uint d = (tid < 128u) ? (tg * 128u + tid) : (4096u + tg * 128u + (tid - 128u));
    if (d < 5120u) {
        const float block_v = ds4_bf16_round(block_out[d] + block_add[d]);
        const float r0 = residual[d];
        const float r1 = residual[5120u + d];
        const float r2 = residual[10240u + d];
        const float r3 = residual[15360u + d];
        float oh[4];
        FOR_UNROLL (uint dst_hc = 0u; dst_hc < 4u; ++dst_hc) {
            float acc = block_v * post[dst_hc];
            acc += comb[dst_hc + 0u] * r0;
            acc += comb[dst_hc + 4u] * r1;
            acc += comb[dst_hc + 8u] * r2;
            acc += comb[dst_hc + 12u] * r3;
            const float r = ds4_bf16_round(acc);
            dst[d + dst_hc * 5120u] = r;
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

/* Single-TG exact 256-lane dot(x, dir[layer]) for width == 5120 -> scalar_out[0].
 * Eliminates the 32x redundant dot reduction across all 32 TGs of writer/residual steering. */
kernel void kernel_dsv41_dot_256_scalar(
        constant ds4_metal_args_dsv4_directional_steering_project & args [[buffer(0)]],
        device const float * x          [[buffer(1)]],
        device const float * directions [[buffer(2)]],
        device       float * scalar_out [[buffer(3)]],
        threadgroup  float * scratch    [[threadgroup(0)]],
        uint tid [[thread_index_in_threadgroup]]) {
    const uint width = args.width;
    device const float * dir = directions + (uint64_t)args.layer * width;
    float dsum = 0.0f;
    if (width == 5120u) {
        FOR_UNROLL (uint k = 0u; k < 20u; ++k) {
            const uint j = tid + k * 256u;
            dsum += x[j] * dir[j];
        }
    } else {
        for (uint j = tid; j < width; j += 256u) {
            dsum += x[j] * dir[j];
        }
    }
    const float component = ds4_exact_tree_reduce_256(dsum, scratch, tid, 256u);
    if (tid == 0u) scalar_out[0] = component;
}

/* Fast 32 TGs x 256 threads writer steering + BF16 + HC=4 expand + collapse_part:
 * Reads precomputed scalar component from scalar_in[0] (ZERO 32x redundant dot!).
 * Matches the exact 1-element/thread 3.0us layout of kernel_dsv41_hc_expand4_add_bf16_collapse_part. */
template <bool POSITIVE_ONLY>
static inline void ds4_writer_bf16_hc_expand4_collapse_part_scalar_impl(
        constant ds4_metal_args_dsv4_directional_steering_project & args,
        device const float * x,
        device const float * directions,
        device const float * residual,
        device const float * split,
        device const float * scalar_in,
        device       float * dst,
        device       float * collapsed,
        device       float * slots,
        threadgroup  float * scratch,
        uint tg,
        uint tid) {
    const float component = scalar_in[0];
    const bool do_steer = (!POSITIVE_ONLY) || (component > 0.0f);
    const float coeff = do_steer ? (args.scale * component) : 0.0f;
    device const float * dir  = directions + (uint64_t)args.layer * 5120u;
    device const float * pre  = split;
    device const float * post = split + 4u;
    device const float * comb = split + 8u;
    const float w0 = pre[0], w1 = pre[1], w2 = pre[2], w3 = pre[3];

    const uint d = (tid < 128u) ? (tg * 128u + tid) : (4096u + tg * 128u + (tid - 128u));
    if (d < 5120u) {
        float block_v = x[d];
        if (do_steer) {
            block_v -= coeff * dir[d];
        }
        block_v = ds4_bf16_round(block_v);

        const float r0 = residual[d];
        const float r1 = residual[5120u + d];
        const float r2 = residual[10240u + d];
        const float r3 = residual[15360u + d];
        float oh[4];
        FOR_UNROLL (uint dst_hc = 0u; dst_hc < 4u; ++dst_hc) {
            float acc = block_v * post[dst_hc];
            acc += comb[dst_hc + 0u] * r0;
            acc += comb[dst_hc + 4u] * r1;
            acc += comb[dst_hc + 8u] * r2;
            acc += comb[dst_hc + 12u] * r3;
            const float r = ds4_bf16_round(acc);
            dst[d + dst_hc * 5120u] = r;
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

kernel void kernel_dsv41_writer_positive_bf16_hc_expand4_collapse_part_scalar(
        constant ds4_metal_args_dsv4_directional_steering_project & args [[buffer(0)]],
        device const float * x          [[buffer(1)]],
        device const float * directions [[buffer(2)]],
        device const float * residual   [[buffer(3)]],
        device const float * split      [[buffer(4)]],
        device const float * scalar_in  [[buffer(5)]],
        device       float * dst        [[buffer(6)]],
        device       float * collapsed  [[buffer(7)]],
        device       float * slots      [[buffer(8)]],
        threadgroup  float * scratch    [[threadgroup(0)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]) {
    ds4_writer_bf16_hc_expand4_collapse_part_scalar_impl<true>(
        args, x, directions, residual, split, scalar_in, dst, collapsed, slots, scratch, tg, tid);
}

kernel void kernel_dsv41_writer_project_bf16_hc_expand4_collapse_part_scalar(
        constant ds4_metal_args_dsv4_directional_steering_project & args [[buffer(0)]],
        device const float * x          [[buffer(1)]],
        device const float * directions [[buffer(2)]],
        device const float * residual   [[buffer(3)]],
        device const float * split      [[buffer(4)]],
        device const float * scalar_in  [[buffer(5)]],
        device       float * dst        [[buffer(6)]],
        device       float * collapsed  [[buffer(7)]],
        device       float * slots      [[buffer(8)]],
        threadgroup  float * scratch    [[threadgroup(0)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]) {
    ds4_writer_bf16_hc_expand4_collapse_part_scalar_impl<false>(
        args, x, directions, residual, split, scalar_in, dst, collapsed, slots, scratch, tg, tid);
}

/* Fast 32 TGs x 256 threads residual apply + collapse_part reading precomputed scalar_in[0]. */
template <bool DO_COLLAPSE>
static inline void ds4_residual_apply_bf16_scalar_impl(
        constant ds4_metal_args_dsv4_directional_steering_project & args,
        device const float * scalar_in,
        device const float * directions,
        device const float * split,
        device       float * dst,
        device       float * collapsed,
        device       float * slots,
        threadgroup  float * scratch,
        uint tg,
        uint tid) {
    const float coeff = args.scale * scalar_in[0];
    device const float * dir = directions + (uint64_t)args.layer * 5120u;
    const uint d = DO_COLLAPSE
        ? ((tid < 128u) ? (tg * 128u + tid) : (4096u + tg * 128u + (tid - 128u)))
        : (tg * 256u + tid);
    if (d < 5120u) {
        const float dj = dir[d];
        float oh[4];
        FOR_UNROLL (uint h = 0u; h < 4u; ++h) {
            float v = dst[h * 5120u + d];
            v -= coeff * dj;
            const float r = ds4_bf16_round(v);
            dst[h * 5120u + d] = r;
            oh[h] = r;
        }
        if (DO_COLLAPSE) {
            const float w0 = split[0], w1 = split[1], w2 = split[2], w3 = split[3];
            const float cv = ds4_bf16_round(fma(oh[3], w3, fma(oh[2], w2, fma(oh[1], w1, oh[0] * w0))));
            collapsed[d] = cv;
            scratch[tid] = cv;
        }
    }
    if (DO_COLLAPSE) {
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
}

kernel void kernel_ds41_residual_apply_bf16_collapse_part_scalar(
        constant ds4_metal_args_dsv4_directional_steering_project & args [[buffer(0)]],
        device const float * scalar_in  [[buffer(1)]],
        device const float * directions [[buffer(2)]],
        device const float * split      [[buffer(3)]],
        device       float * dst        [[buffer(4)]],
        device       float * collapsed  [[buffer(5)]],
        device       float * slots      [[buffer(6)]],
        threadgroup  float * scratch    [[threadgroup(0)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]) {
    ds4_residual_apply_bf16_scalar_impl<true>(
        args, scalar_in, directions, split, dst, collapsed, slots, scratch, tg, tid);
}

kernel void kernel_ds41_residual_apply_bf16_scalar(
        constant ds4_metal_args_dsv4_directional_steering_project & args [[buffer(0)]],
        device const float * scalar_in  [[buffer(1)]],
        device const float * directions [[buffer(2)]],
        device const float * split      [[buffer(3)]],
        device       float * dst        [[buffer(4)]],
        threadgroup  float * scratch    [[threadgroup(0)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]) {
    ds4_residual_apply_bf16_scalar_impl<false>(
        args, scalar_in, directions, split, dst, dst, dst, scratch, tg, tid);
}
