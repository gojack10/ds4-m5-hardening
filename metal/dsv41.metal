// DeepSeek V4.1 keeps the RoPE tail in the quantized KV vector. Unlike V4,
// indexer Q/K have no Hadamard transform, and compressed KV has E4M3 scales.
struct ds4_metal_args_dsv41_quantize {
    uint width;
    uint rows;
    uint mode;
};

static inline float dsv41_bf16(float x) {
    uint bits = as_type<uint>(x);
    if ((bits & 0x7f800000u) != 0x7f800000u)
        bits += 0x7fffu + ((bits >> 16u) & 1u);
    return as_type<float>(bits & 0xffff0000u);
}
static inline float4 dsv41_bf16(float4 v) {
    return float4(dsv41_bf16(v.x), dsv41_bf16(v.y), dsv41_bf16(v.z), dsv41_bf16(v.w));
}

static inline float dsv41_pow2_ceil(float x) {
    const uint bits = as_type<uint>(x);
    return as_type<float>((bits & 0x7f800000u) +
                         ((bits & 0x7fffffu) ? 0x800000u : 0u));
}

kernel void kernel_dsv41_bf16_linear(
        constant ulong &count,
        device uint *x,
        uint gid [[thread_position_in_grid]]) {
    const ulong first = (ulong)gid * 4u;
    if (first + 4u <= count) {
        uint4 bits = *((device uint4 *)(x + first));
        const bool4 finite = (bits & 0x7f800000u) != 0x7f800000u;
        bits += select(uint4(0), uint4(0x7fffu) + ((bits >> 16u) & 1u), finite);
        *((device uint4 *)(x + first)) = bits & 0xffff0000u;
    } else {
        for (ulong i = first; i < count; i++) {
            uint bits = x[i];
            if ((bits & 0x7f800000u) != 0x7f800000u)
                bits += 0x7fffu + ((bits >> 16u) & 1u);
            x[i] = bits & 0xffff0000u;
        }
    }
}

struct ds4_metal_args_dsv41_router {
    uint n_expert, top_k, has_bias;
    float scale;
    uint seq_value;
};

// One-token router for up to 1024 experts in one dispatch: the softplus/sqrt
// probability transform, the biased top-k through the same bitonic network as
// kernel_argsort_f32_i32_desc (padding indices sort last), and the weights
// normalised as the generic chain does: gather, SIMD sum over the top_k lanes,
// clamp, divide, scale. Threadgroup memory holds nth ints and 2 * nth floats.
kernel void kernel_dsv41_router_one(
        constant ds4_metal_args_dsv41_router &args,
        device const float *logits,
        device const float *bias,
        device float *probs,
        device int32_t *selected,
        device float *weights,
        threadgroup int32_t *shmem_i32 [[threadgroup(0)]],
        uint2 tg [[threadgroup_position_in_grid]],
        uint2 tpos [[thread_position_in_threadgroup]],
        uint2 tsize [[threads_per_threadgroup]]) {
    const uint col = tpos.x, ntg = tsize.x;
    const int width = (int)args.n_expert;
    logits += tg.y * args.n_expert;   /* one threadgroup per row */
    probs += tg.y * args.n_expert;
    selected += tg.y * args.top_k;
    weights += tg.y * args.top_k;
    threadgroup float *score = (threadgroup float *)(shmem_i32 + ntg);
    threadgroup float *prob = score + ntg;
    shmem_i32[col] = (int)col;
    if ((int)col < width) {
        const float x = logits[col];
        const float ex = exp(x);
        const float em = min(ex, 0.03125f);
        const float poly = em*(1.0f - em*(0.5f - em*(1.0f/3.0f - 0.25f*em)));
        const float sp = select(select(log(1.0f + ex), poly, ex < 0.03125f), x, x > 20.0f);
        const float p = sqrt(sp);
        probs[col] = p;
        prob[col] = p;
        score[col] = args.has_bias ? p + bias[col] : p;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int k = 2; k <= (int)ntg; k *= 2) {
        for (int j = k / 2; j > 0; j /= 2) {
            const int ixj = (int)col ^ j;
            if (ixj > (int)col) {
                const int a = shmem_i32[col], b = shmem_i32[ixj];
                const bool swap = ((int)col & k) == 0 ?
                    (a >= width || (b < width && score[a] < score[b])) :
                    (b >= width || (a < width && score[a] > score[b]));
                if (swap) { shmem_i32[col] = b; shmem_i32[ixj] = a; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (col < args.top_k) {
        const int32_t idx = shmem_i32[col];
        selected[col] = idx;
        const float w = prob[idx];
        const float total = clamp(simd_sum(w), 6.103515625e-5f, INFINITY);
        // two stores as in the generic chain: the quotient is rounded before the scale
        threadgroup volatile float *quotient = (threadgroup volatile float *)(prob + ntg) + col;
        *quotient = w / total;
        weights[col] = *quotient * args.scale;
    }
}

// Fast 1-simdgroup (32-thread) V4.1 router for n_expert == 384, top_k <= 32:
// replaces the 512-thread 45-barrier bitonic sort with 12 register slots per lane
// and top_k register-only simd_max / simd_min passes (zero threadgroup barriers).
// Preserves exact softplus/sqrt math, lowest-index tie-breaking, and quotient rounding.
// 12 simdgroups (384 threads = 1 expert/thread): parallel exp/log/sqrt, local warp top-k,
// one single threadgroup barrier, and exact 12-way merge in simdgroup 0.
kernel void kernel_dsv41_router_one_384(
        constant ds4_metal_args_dsv41_router &args,
        device const float *logits,
        device const float *bias,
        device float *probs,
        device int32_t *selected,
        device float *weights,
        device uint *poll_out,
        threadgroup float *shmem_f32 [[threadgroup(0)]],
        uint2 tg [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    logits += tg.y * 384u;
    probs += tg.y * 384u;
    selected += tg.y * args.top_k;
    weights += tg.y * args.top_k;

    const uint col = (uint)sgitg * 32u + (uint)lane;
    const float x = logits[col];
    const float ex = exp(x);
    const float em = min(ex, 0.03125f);
    const float poly = em * (1.0f - em * (0.5f - em * (1.0f / 3.0f - 0.25f * em)));
    const float sp = select(select(log(1.0f + ex), poly, ex < 0.03125f), x, x > 20.0f);
    const float p = sqrt(sp);
    probs[col] = p;
    const float sc = args.has_bias ? p + bias[col] : p;

    /* Layout in shmem_f32 (1568 B): sh_s[120], sh_p[120], sh_i[120], quotient[32]. */
    threadgroup float *sh_s = shmem_f32;
    threadgroup float *sh_p = sh_s + 120;
    threadgroup uint  *sh_i = (threadgroup uint *)(sh_p + 120);
    threadgroup float *sh_q = sh_p + 240;

    const uint n_pick = (args.seq_value != 0u && args.top_k == 6u) ? 10u : args.top_k;
    bool active = true;
    for (uint k = 0u; k < n_pick; ++k) {
        const float cur_s = active ? sc : -INFINITY;
        const float smax = simd_max(cur_s);
        const uint cand = (active && cur_s == smax) ? col : 0xffffffffu;
        const uint win = simd_min(cand);
        const float win_p = simd_broadcast(p, (ushort)(win & 31u));
        if (lane == 0u) {
            const uint slot = (uint)sgitg * 10u + k;
            sh_s[slot] = smax;
            sh_p[slot] = win_p;
            sh_i[slot] = win;
        }
        if (col == win) active = false;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0u) {
        uint cursor = 0u;
        float cur_s = (lane < 12u) ? sh_s[(uint)lane * 10u] : -INFINITY;
        float cur_p = (lane < 12u) ? sh_p[(uint)lane * 10u] : 0.0f;
        uint  cur_i = (lane < 12u) ? sh_i[(uint)lane * 10u] : 0xffffffffu;
        int32_t sel_idx = 0;
        float sel_prob = 0.0f;
        float sel_score = 0.0f;

        for (uint pick = 0u; pick < n_pick; ++pick) {
            const float gmax = simd_max(cur_s);
            const uint cand = (lane < 12u && cur_s == gmax) ? cur_i : 0xffffffffu;
            const uint win_idx = simd_min(cand);
            const ushort win_sg = (ushort)(win_idx >> 5u);
            const float win_prob = simd_broadcast(cur_p, win_sg);
            if (lane == win_sg) {
                cursor += 1u;
                if (cursor < n_pick) {
                    const uint slot = (uint)lane * 10u + cursor;
                    cur_s = sh_s[slot];
                    cur_p = sh_p[slot];
                    cur_i = sh_i[slot];
                } else {
                    cur_s = -INFINITY;
                    cur_p = 0.0f;
                    cur_i = 0xffffffffu;
                }
            }
            if ((uint)lane == pick) {
                sel_idx = (int32_t)win_idx;
                sel_prob = win_prob;
                sel_score = gmax;
            }
        }

        const float w = ((uint)lane < args.top_k) ? sel_prob : 0.0f;
        const float total = clamp(simd_sum(w), 6.103515625e-5f, INFINITY);
        if ((uint)lane < args.top_k) {
            selected[lane] = sel_idx;
            threadgroup volatile float *quotient = (threadgroup volatile float *)sh_q + lane;
            *quotient = w / total;
            weights[lane] = *quotient * args.scale;
        }
        if (args.seq_value != 0u) {
            uint cksum = args.seq_value * 0x9e3779b9u;
            for (uint k = 0u; k < args.top_k; ++k) {
                const int32_t id_k = simd_broadcast(sel_idx, (ushort)k);
                if (lane == 0u) {
                    poll_out[2u + k] = (uint)id_k;
                    cksum ^= ((uint)id_k + 0x7f4a7c15u) * (k + 1u);
                }
            }
            if (n_pick == 10u) {
                const float s6 = simd_broadcast(sel_score, 5u);
                for (uint r = 0u; r < 4u; ++r) {
                    const int32_t rid = simd_broadcast(sel_idx, (ushort)(6u + r));
                    const float sr = simd_broadcast(sel_score, (ushort)(6u + r));
                    if (lane == 0u) {
                        poll_out[8u + r] = (uint)rid;
                        poll_out[12u + r] = as_type<uint>(s6 - sr);
                    }
                }
            }
            if (lane == 0u) {
                poll_out[1u] = cksum;
                atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
                atomic_store_explicit((device atomic_uint *)poll_out, args.seq_value, memory_order_relaxed);
            }
        }
    }
}

struct ds4_metal_args_dsv41_rope {
    uint width, heads, rows, start, inverse, stride;
    float frequencies[32];
    uint round_all;
};

kernel void kernel_dsv41_rope(
        constant ds4_metal_args_dsv41_rope &args,
        device float *x,
        uint2 group [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    const float theta = float(args.start + group.y * args.stride) * args.frequencies[lane];
    const float c = precise::cos(theta);
    const float s = args.inverse ? -precise::sin(theta) : precise::sin(theta);
    const ulong head = ((ulong)group.y * args.heads + group.x) * args.width;
    if (args.round_all) {
        for (uint k = lane; k + 64u < args.width; k += 32u) x[head + k] = dsv41_bf16(x[head + k]);
    }
    const ulong i = head + args.width - 64u + 2u * lane;
    float re = x[i], im = x[i + 1u];
    if (args.round_all) { re = dsv41_bf16(re); im = dsv41_bf16(im); }
    x[i] = dsv41_bf16(re * c - im * s);
    x[i + 1u] = dsv41_bf16(re * s + im * c);
}

kernel void kernel_dsv41_quantize(
        constant ds4_metal_args_dsv41_quantize &args,
        device float *x,
        uint2 group [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint block = args.mode == 3u ? 16u : 32u;
    const uint column = group.x * block + lane;
    const bool valid = lane < block && column < args.width;
    const ulong index = (ulong)group.y * args.width + column;
    const float value = valid ? dsv41_bf16(x[index]) : 0.0f;
    const float amax = simd_max(abs(value));
    float result = value;
    if (args.mode == 1u) {
        const float scale = dsv41_pow2_ceil(max(amax, 1.0e-4f) * (1.0f / 448.0f));
        result = copysign(dsv4_e4m3fn_dequant(abs(value) / scale), value) * scale;
    } else if (args.mode == 2u || args.mode == 3u) {
        // Exact divisions: a fast-math reciprocal can land one ulp past a
        // rounding midpoint and flip the E4M3 scale or E2M1 value.
        const float scale = args.mode == 3u
            ? dsv4_e4m3fn_dequant(precise::divide(max(amax, 0.01171875f), 6.0f))
            : dsv41_pow2_ceil(max(amax, 7.052966104933725e-38f) * (1.0f / 6.0f));
        result = copysign(dsv4_e2m1fn_dequant(precise::divide(abs(value), scale)), value) * scale;
    }
    if (valid) x[index] = dsv41_bf16(result);
}

struct ds4_metal_args_dsv41_rope_quantize {
    uint width, start, inverse, mode;
    float frequencies[32];
};

// One row's rope, quantization and store into a cache row: the rotation of
// the last 64 columns as kernel_dsv41_rope applies it, then the block
// quantization of kernel_dsv41_quantize, written to dst.
static inline void dsv41_rope_quantize_body(
        constant ds4_metal_args_dsv41_rope_quantize &args,
        device const float *x,
        device float *dst,
        uint group,
        uint lane) {
    const uint block = args.mode == 3u ? 16u : 32u;
    const uint column = group * block + lane;
    const bool valid = lane < block && column < args.width;
    float value = valid ? x[column] : 0.0f;
    const float other = simd_shuffle_xor(value, 1u);
    const uint rotary = args.width - 64u;
    if (valid && column >= rotary) {
        const float theta = float(args.start) * args.frequencies[(column - rotary) >> 1u];
        const float c = precise::cos(theta);
        const float s = args.inverse ? -precise::sin(theta) : precise::sin(theta);
        const float re = (column & 1u) ? other : value;
        const float im = (column & 1u) ? value : other;
        // the contraction kernel_dsv41_rope compiles to
        value = (column & 1u) ? dsv41_bf16(fma(im, c, re * s)) : dsv41_bf16(fma(re, c, -(im * s)));
    }
    value = dsv41_bf16(value);
    const float amax = simd_max(abs(value));
    float result = value;
    if (args.mode == 1u) {
        const float scale = dsv41_pow2_ceil(max(amax, 1.0e-4f) * (1.0f / 448.0f));
        result = copysign(dsv4_e4m3fn_dequant(abs(value) / scale), value) * scale;
    } else if (args.mode == 2u || args.mode == 3u) {
        const float scale = args.mode == 3u
            ? dsv4_e4m3fn_dequant(max(amax, 0.01171875f) / 6.0f)
            : dsv41_pow2_ceil(max(amax, 7.052966104933725e-38f) * (1.0f / 6.0f));
        result = copysign(dsv4_e2m1fn_dequant(abs(value) / scale), value) * scale;
    }
    if (valid) dst[column] = dsv41_bf16(result);
}

static inline void dsv41_rope_quantize_body_dual(
        constant ds4_metal_args_dsv41_rope_quantize &args,
        device const float *x,
        device float *dst0,
        device float *dst1,
        uint write_dst1,
        uint group,
        uint lane) {
    const uint block = args.mode == 3u ? 16u : 32u;
    const uint column = group * block + lane;
    const bool valid = lane < block && column < args.width;
    float value = valid ? x[column] : 0.0f;
    const float other = simd_shuffle_xor(value, 1u);
    const uint rotary = args.width - 64u;
    if (valid && column >= rotary) {
        const float theta = float(args.start) * args.frequencies[(column - rotary) >> 1u];
        const float c = precise::cos(theta);
        const float s = args.inverse ? -precise::sin(theta) : precise::sin(theta);
        const float re = (column & 1u) ? other : value;
        const float im = (column & 1u) ? value : other;
        value = (column & 1u) ? dsv41_bf16(fma(im, c, re * s)) : dsv41_bf16(fma(re, c, -(im * s)));
    }
    value = dsv41_bf16(value);
    const float amax = simd_max(abs(value));
    float result = value;
    if (args.mode == 1u) {
        const float scale = dsv41_pow2_ceil(max(amax, 1.0e-4f) * (1.0f / 448.0f));
        result = copysign(dsv4_e4m3fn_dequant(abs(value) / scale), value) * scale;
    } else if (args.mode == 2u || args.mode == 3u) {
        const float scale = args.mode == 3u
            ? dsv4_e4m3fn_dequant(max(amax, 0.01171875f) / 6.0f)
            : dsv41_pow2_ceil(max(amax, 7.052966104933725e-38f) * (1.0f / 6.0f));
        result = copysign(dsv4_e2m1fn_dequant(abs(value) / scale), value) * scale;
    }
    if (valid) {
        const float outv = dsv41_bf16(result);
        dst0[column] = outv;
        if (write_dst1) dst1[column] = outv;
    }
}

static inline void dsv41_rope_quantize_body_dual_tab(
        constant ds4_metal_args_dsv41_rope_quantize &args,
        device const float *x,
        device float *dst0,
        device float *dst1,
        device const float2 *rope_tab,
        uint write_dst1,
        uint group,
        uint lane) {
    const uint block = args.mode == 3u ? 16u : 32u;
    const uint column = group * block + lane;
    const bool valid = lane < block && column < args.width;
    float value = valid ? x[column] : 0.0f;
    const float other = simd_shuffle_xor(value, 1u);
    const uint rotary = args.width - 64u;
    if (valid && column >= rotary) {
        const float2 cs = rope_tab[(column - rotary) >> 1u];
        const float c = cs.x;
        const float s = args.inverse ? -cs.y : cs.y;
        const float re = (column & 1u) ? other : value;
        const float im = (column & 1u) ? value : other;
        value = (column & 1u) ? dsv41_bf16(fma(im, c, re * s)) : dsv41_bf16(fma(re, c, -(im * s)));
    }
    value = dsv41_bf16(value);
    const float amax = simd_max(abs(value));
    float result = value;
    if (args.mode == 1u) {
        const float scale = dsv41_pow2_ceil(max(amax, 1.0e-4f) * (1.0f / 448.0f));
        result = copysign(dsv4_e4m3fn_dequant(abs(value) / scale), value) * scale;
    } else if (args.mode == 2u || args.mode == 3u) {
        const float scale = args.mode == 3u
            ? dsv4_e4m3fn_dequant(max(amax, 0.01171875f) / 6.0f)
            : dsv41_pow2_ceil(max(amax, 7.052966104933725e-38f) * (1.0f / 6.0f));
        result = copysign(dsv4_e2m1fn_dequant(abs(value) / scale), value) * scale;
    }
    if (valid) {
        const float outv = dsv41_bf16(result);
        dst0[column] = outv;
        if (write_dst1) dst1[column] = outv;
    }
}

kernel void kernel_dsv41_rope_quantize(
        constant ds4_metal_args_dsv41_rope_quantize &args,
        device const float *x,
        device float *dst,
        uint group [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    dsv41_rope_quantize_body(args, x, dst, group, lane);
}

struct ds4_metal_args_dsv41_rope_quantize_rows {
    uint width, heads, rows, start, stride, inverse, mode;
    float frequencies[32];
};

/* Multi-row, multi-head RoPE + block quantization matching dsv41_rope_quantize_body
 * bit-for-bit (same fast-math division and FMA contraction). Safe in-place (x == dst). */
kernel void kernel_dsv41_rope_quantize_rows(
        constant ds4_metal_args_dsv41_rope_quantize_rows &args,
        device const float *x,
        device float *dst,
        uint3 group [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    const ulong off = ((ulong)group.z * args.heads + group.y) * args.width;
    device const float *xr = x + off;
    device float *dr = dst + off;
    const uint block = args.mode == 3u ? 16u : 32u;
    const uint column = group.x * block + lane;
    const bool valid = lane < block && column < args.width;
    float value = valid ? xr[column] : 0.0f;
    const float other = simd_shuffle_xor(value, 1u);
    const uint rotary = args.width - 64u;
    if (valid && column >= rotary) {
        const float theta = float(args.start + group.z * args.stride) * args.frequencies[(column - rotary) >> 1u];
        const float c = precise::cos(theta);
        const float s = args.inverse ? -precise::sin(theta) : precise::sin(theta);
        const float re = (column & 1u) ? other : value;
        const float im = (column & 1u) ? value : other;
        value = (column & 1u) ? dsv41_bf16(fma(im, c, re * s)) : dsv41_bf16(fma(re, c, -(im * s)));
    }
    value = dsv41_bf16(value);
    const float amax = simd_max(abs(value));
    float result = value;
    if (args.mode == 1u) {
        const float scale = dsv41_pow2_ceil(max(amax, 1.0e-4f) * (1.0f / 448.0f));
        result = copysign(dsv4_e4m3fn_dequant(abs(value) / scale), value) * scale;
    } else if (args.mode == 2u || args.mode == 3u) {
        const float scale = args.mode == 3u
            ? dsv4_e4m3fn_dequant(max(amax, 0.01171875f) / 6.0f)
            : dsv41_pow2_ceil(max(amax, 7.052966104933725e-38f) * (1.0f / 6.0f));
        result = copysign(dsv4_e2m1fn_dequant(abs(value) / scale), value) * scale;
    }
    if (valid) dr[column] = dsv41_bf16(result);
}

/* The decode indexer query's rope and quantization in one dispatch over every head, in place: dsv41_rope_quantize_body
 * with (cos, sin) read from the step's RoPE table (the same theta and contraction, so the same bits). */
kernel void kernel_dsv41_rope_quantize_heads_tab(
        constant ds4_metal_args_dsv41_rope_quantize &args,
        device float *x,
        device const float2 *tab,
        uint2 group [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    device float *row = x + (ulong)group.y * args.width;
    const uint block = args.mode == 3u ? 16u : 32u;
    const uint column = group.x * block + lane;
    const bool valid = lane < block && column < args.width;
    float value = valid ? row[column] : 0.0f;
    const float other = simd_shuffle_xor(value, 1u);
    const uint rotary = args.width - 64u;
    if (valid && column >= rotary) {
        const float2 cs = tab[(column - rotary) >> 1u];
        const float c = cs.x;
        const float s = args.inverse ? -cs.y : cs.y;
        const float re = (column & 1u) ? other : value;
        const float im = (column & 1u) ? value : other;
        /* the contraction kernel_dsv41_rope compiles to */
        value = (column & 1u) ? dsv41_bf16(fma(im, c, re * s)) : dsv41_bf16(fma(re, c, -(im * s)));
    }
    value = dsv41_bf16(value);
    const float amax = simd_max(abs(value));
    float result = value;
    if (args.mode == 1u) {
        const float scale = dsv41_pow2_ceil(max(amax, 1.0e-4f) * (1.0f / 448.0f));
        result = copysign(dsv4_e4m3fn_dequant(abs(value) / scale), value) * scale;
    } else if (args.mode == 2u || args.mode == 3u) {
        const float scale = args.mode == 3u
            ? dsv4_e4m3fn_dequant(max(amax, 0.01171875f) / 6.0f)
            : dsv41_pow2_ceil(max(amax, 7.052966104933725e-38f) * (1.0f / 6.0f));
        result = copysign(dsv4_e2m1fn_dequant(abs(value) / scale), value) * scale;
    }
    if (valid) row[column] = dsv41_bf16(result);
}

struct ds4_metal_args_dsv41_norm_pair {
    uint n0, n1, ntg0, ntg1;
    float eps;
};

// Two weighted RMS norms in one dispatch, each row on its own thread count
// (ntg0 threads then ntg1), so every reduction matches the single-row kernel.
kernel void kernel_dsv41_norm_pair(
        constant ds4_metal_args_dsv41_norm_pair &args,
        device const float4 *x0,
        device const float4 *w0,
        device float4 *y0,
        device const float4 *x1,
        device const float4 *w1,
        device float4 *y1,
        threadgroup float *shmem [[threadgroup(0)]],
        uint2 tg [[threadgroup_position_in_grid]],
        ushort2 tpos [[thread_position_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const ushort tid = tpos.x;
    const bool second = tid >= args.ntg0;
    const uint ntg = second ? args.ntg1 : args.ntg0;
    const uint t = second ? tid - args.ntg0 : tid;
    const uint sg = second ? sgitg - args.ntg0 / 32u : sgitg;
    const int n = int(second ? args.n1 : args.n0);
    const int ne00_t = n / 4;
    const uint row = tg.y;   /* grid row = activation row */
    device const float4 *x = (second ? x1 : x0) + (ulong)row * ne00_t;
    device const float4 *w = second ? w1 : w0;
    device float4 *y = (second ? y1 : y0) + (ulong)row * ne00_t;
    threadgroup float *sh = shmem + (second ? 32u : 0u);
    if (sg == 0) {
        sh[tiisg] = 0.0f;
    }
    float sumf = 0.0f;
    for (int i = int(t); i < ne00_t; i += int(ntg)) {
        sumf += dot(x[i], x[i]);
    }
    sumf = simd_sum(sumf);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg == 0) {
        sh[sg] = sumf;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sumf = sh[tiisg];
    sumf = simd_sum(sumf);
    const float mean  = sumf/n;
    const float scale = 1.0f/sqrt(mean + args.eps);
    for (int i = int(t); i < ne00_t; i += int(ntg)) {
        float4 v = x[i]*scale;
        v = v*w[i];
        y[i] = ds4_bf16_round(v);
    }
}

struct ds4_metal_args_dsv41_engram {
    uint width;
    uint rows;
    float eps;
    uint masked;
};

kernel void kernel_dsv41_engram_add(
        constant ds4_metal_args_dsv41_engram &args,
        device float *residual,
        device const float *kv,
        device const float *q_weight,
        device const float *k_weight,
        device const uchar *mask,
        uint2 group [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    if (args.masked && !mask[group.x]) return;
    const ulong offset = ((ulong)group.x * 4u + group.y) * args.width;
    const ulong key_offset = ((ulong)group.x * 5u + group.y) * args.width;
    const ulong value_offset = ((ulong)group.x * 5u + 4u) * args.width;
    float h2 = 0.0f, k2 = 0.0f, dot = 0.0f;
    for (uint i = lane; i < args.width; i += 32u) {
        const float h = residual[offset + i];
        const float k = dsv41_bf16(kv[key_offset + i]);
        const uint wi = group.y * args.width + i;
        h2 += h * h;
        k2 += k * k;
        dot += h * (q_weight[wi] * k_weight[wi]) * k;
    }
    h2 = simd_sum(h2);
    k2 = simd_sum(k2);
    dot = simd_sum(dot) * rsqrt(h2 / args.width + args.eps) *
          rsqrt(k2 / args.width + args.eps) * rsqrt(float(args.width));
    const float gate = 1.0f / (1.0f + exp(-copysign(sqrt(max(abs(dot), 1.0e-6f)), dot)));
    for (uint i = lane; i < args.width; i += 32u)
        residual[offset + i] = dsv41_bf16(residual[offset + i] +
            gate * dsv41_bf16(kv[value_offset + i]));
}

/* A single product, rounded as written: fast math may not reassociate it into a neighbouring product. */
static inline float dsv41_engram_mul(float a, float b) {
#pragma METAL fp math_mode(safe)
    return a * b;
}

/* kernel_dsv41_engram_add over eight SIMD groups per stream (width 5120): each lane's chain runs in order, segment by
 * segment, handing its three accumulators on, with the fma contractions the 32-lane kernel compiles to written out. */
kernel void kernel_dsv41_engram_add_tg256(
        constant ds4_metal_args_dsv41_engram &args,
        device float *residual,
        device const float *kv,
        device const float *q_weight,
        device const float *k_weight,
        device const uchar *mask,
        threadgroup float *sh [[threadgroup(0)]],
        uint2 group [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]],
        uint sg [[simdgroup_index_in_threadgroup]]) {
    if (args.masked && !mask[group.x]) return;
    constexpr uint W = 5120u, J = W / 256u;
    const uint e0 = sg * 32u * J + lane;
    device float *hp = residual + ((ulong)group.x * 4u + group.y) * W + e0;
    device const float *kp = kv + ((ulong)group.x * 5u + group.y) * W + e0;
    device const float *vp = kv + ((ulong)group.x * 5u + 4u) * W + e0;
    device const float *qp = q_weight + (ulong)group.y * W + e0;
    device const float *wp = k_weight + (ulong)group.y * W + e0;
    float h[J], k[J], p[J], v[J];
    for (uint j = 0; j < J; j++) {
        h[j] = hp[32u * j];
        k[j] = dsv41_bf16(kp[32u * j]);
        p[j] = dsv41_engram_mul(dsv41_engram_mul(h[j], qp[32u * j]), wp[32u * j]);
        v[j] = vp[32u * j];
    }
    float h2 = 0.0f, k2 = 0.0f, dot = 0.0f;
    for (uint s = 0; s < 8u; s++) {
        if (sg == s) {
            if (s) { h2 = sh[lane]; k2 = sh[32u + lane]; dot = sh[64u + lane]; }
            for (uint j = 0; j < J; j++) {
                h2 = fma(h[j], h[j], h2);
                k2 = fma(k[j], k[j], k2);
                dot = fma(p[j], k[j], dot);
            }
            if (s < 7u) { sh[lane] = h2; sh[32u + lane] = k2; sh[64u + lane] = dot; }
        }
        if (s < 7u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sg == 7u) {
        h2 = simd_sum(h2);
        k2 = simd_sum(k2);
        dot = simd_sum(dot) * rsqrt(h2 / args.width + args.eps) *
              rsqrt(k2 / args.width + args.eps) * rsqrt(float(args.width));
        const float gate = 1.0f / (1.0f + exp(-copysign(sqrt(max(abs(dot), 1.0e-6f)), dot)));
        if (lane == 0u) sh[96] = gate;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float gate = sh[96];
    for (uint j = 0; j < J; j++)
        hp[32u * j] = dsv41_bf16(fma(gate, dsv41_bf16(v[j]), h[j]));
}

struct ds4_metal_args_dsv41_pool {
    uint width;
    uint pairs;
    uint tail;
};

kernel void kernel_dsv41_pool2(
        constant ds4_metal_args_dsv41_pool &args,
        device float *out,
        device const float *kv,
        device const float *scores,
        device const float *previous_kv,
        device const float *previous_scores,
        uint2 index [[thread_position_in_grid]]) {
    if (index.x >= args.width || index.y >= args.pairs) return;
    const long a = (long)index.y * 2 - args.tail;
    const ulong b = (ulong)(a + 1) * args.width + index.x;
    const float ka = a < 0 ? previous_kv[index.x] : kv[(ulong)a * args.width + index.x];
    const float sa = a < 0 ? previous_scores[index.x] : scores[(ulong)a * args.width + index.x];
    const float sb = scores[b], peak = max(sa, sb);
    const float ea = exp(sa - peak), eb = exp(sb - peak);
    out[(ulong)index.y * args.width + index.x] = dsv41_bf16((ka * ea + kv[b] * eb) / (ea + eb));
}

struct ds4_metal_args_dsv41_indexer_all {
    uint rows;
    uint start;
    uint ratio;
    uint top_k;
};

// Rows with at most top_k visible keys attend to all of them.
kernel void kernel_dsv41_indexer_all(
        constant ds4_metal_args_dsv41_indexer_all &args,
        device int *ids,
        uint2 index [[thread_position_in_grid]]) {
    if (index.x >= args.top_k || index.y >= args.rows) return;
    const uint visible = (args.start + index.y + 1u) / args.ratio;
    if (index.x < min(visible, args.top_k))
        ids[(ulong)index.y * args.top_k + index.x] = (int)index.x;
}

struct ds4_metal_args_dsv41_candidates {
    uint width;
    uint rows;
    uint start;
    uint ratio;
    uint mask_stride;
};

kernel void kernel_dsv41_candidate_blocks(
        constant ds4_metal_args_dsv41_candidates &args,
        device const float *scores,
        device float *blocks,
        device const float *unused,
        uint2 index [[thread_position_in_grid]]) {
    (void)unused;
    const uint count = (args.width + 7u) / 8u;
    if (index.x >= count || index.y >= args.rows) return;
    const uint visible = min(args.width, (args.start + index.y + 1u) / args.ratio);
    float best = -INFINITY;
    for (uint i = index.x * 8u; i < min(visible, (index.x + 1u) * 8u); i++)
        best = max(best, scores[(ulong)index.y * args.width + i]);
    if (visible && index.x == (visible - 1u) / 8u) best = INFINITY;
    blocks[(ulong)index.y * count + index.x] = best;
}

kernel void kernel_dsv41_candidate_filter(
        constant ds4_metal_args_dsv41_candidates &args,
        device const float *scores,
        device float *out,
        device const float *block_mask,
        uint2 index [[thread_position_in_grid]]) {
    if (index.x >= args.width || index.y >= args.rows) return;
    const ulong offset = (ulong)index.y * args.width + index.x;
    const uint visible = min(args.width, (args.start + index.y + 1u) / args.ratio);
    out[offset] = index.x < visible &&
        block_mask[(ulong)index.y * args.mask_stride + index.x / 8u] == 0.0f
        ? scores[offset] : -INFINITY;
}

/* The 2048 candidate blocks of a 0/-inf mask in ascending order; one
 * threadgroup of 1024 threads, four mask entries per thread and step. */
kernel void kernel_dsv41_candidate_list(
        constant uint &blocks,
        device const float *mask,
        device uint *list,
        uint tid [[thread_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]],
        uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint part[33];
    uint base = 0u;
    for (uint b0 = 0u; b0 < blocks; b0 += 4096u) {
        const uint b = b0 + tid * 4u;
        bool keep[4];
        uint count = 0u;
        for (uint j = 0u; j < 4u; j++) {
            keep[j] = b + j < blocks && mask[b + j] == 0.0f;
            count += keep[j] ? 1u : 0u;
        }
        const uint before = simd_prefix_exclusive_sum(count);
        if (lane == 31u) part[simd] = before + count;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd == 0u) {
            const uint c = part[lane], c_before = simd_prefix_exclusive_sum(c);
            part[lane] = c_before;
            if (lane == 31u) part[32] = c_before + c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint at = base + part[simd] + before;
        for (uint j = 0u; j < 4u; j++) {
            if (keep[j] && at < 2048u) list[at] = b + j;
            at += keep[j] ? 1u : 0u;
        }
        base += part[32];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* Positions in the candidate list back to key ids, in place and in order. */
kernel void kernel_dsv41_candidate_ids(
        constant uint &count,
        device const uint *list,
        device int *selected,
        uint i [[thread_position_in_grid]]) {
    if (i >= count) return;
    const uint p = (uint)selected[i];
    selected[i] = (int)(list[p >> 3] * 8u + (p & 7u));
}

struct ds4_metal_args_dsv41_carry {
    uint width, rows, words, format, pack;
};

kernel void kernel_dsv41_carry_copy(
        constant ds4_metal_args_dsv41_carry &args,
        device uint *packed, device float *plain,
        uint2 group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint col = group.x * 128u + tid;
    const ulong row = group.y;
    if (args.format == 0u) {
        if (col >= args.width) return;
        device ushort *p = (device ushort *)(packed + row * args.words);
        if (args.pack) p[col] = ushort(as_type<uint>(plain[row * args.width + col]) >> 16);
        else plain[row * args.width + col] = as_type<float>(uint(p[col]) << 16);
    } else {
        const uint word = col / 32u;
        if (args.pack) {
            const bool allowed = col < args.width && plain[row * args.width + col] == 0.0f;
            const uint bits = simd_sum(allowed ? 1u << lane : 0u);
            if (!lane && word < args.words) packed[row * args.words + word] = bits;
        } else if (col < args.width) {
            const uint bits = packed[row * args.words + word];
            plain[row * args.width + col] = bits & (1u << lane) ? 0.0f : -INFINITY;
        }
    }
}

#ifdef DS4_METAL_HAS_TENSOR
kernel void kernel_dsv41_indexer_pack(
        constant uint4 &args,
        device const float *q, device const float *keys,
        device uint *flags, device bfloat *packed_q, device bfloat *packed_keys,
        threadgroup uint *valid [[threadgroup(0)]],
        uint group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    const bool query = group < args.y;
    const uint count = query ? 32u * 128u : 64u * 128u;
    const ulong offset = query ? (ulong)group * count : (ulong)(group - args.y) * count;
    bool exact = true;
    for (uint i = tid; i < count; i += 128u) {
        const float value = query ? q[offset + i] :
            offset + i < (ulong)args.x * 128u ? keys[offset + i] : 0.0f;
        const bfloat converted = bfloat(value);
        if (query) packed_q[offset + i] = converted;
        else packed_keys[offset + i] = converted;
        exact = exact && float(converted) == value;
    }
    const bool same = simd_all(exact);
    if (!(tid % 32u)) valid[tid / 32u] = same;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!tid) flags[group] = valid[0] && valid[1] && valid[2] && valid[3];
}

/* Single-token decode scores over the bf16 index-key view (antirez/ds4 #1285):
 * 64 keys per threadgroup through the tensor API. The view and the query hold
 * FP4 values exactly, so this is the packed path's bf16 arithmetic without a
 * pack. The view is padded to whole 64-row tiles. */
kernel void kernel_dsv41_indexer_scores_bf16(
        constant uint4 &args,
        device const bfloat *q, device const float *weights,
        device const bfloat *keys, device float *scores,
        threadgroup float *scratch [[threadgroup(0)]],
        uint2 group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int HEADS = 32, KEYS = 64, DIM = 128;
    const uint width = args.x, token = group.y, row0 = group.x * KEYS;
    const uint visible = (args.z + token + 1u) / args.w;
    if (row0 >= visible) {
        if (tid < KEYS && row0 + tid < width)
            scores[(ulong)token * width + row0 + tid] = -INFINITY;
        return;
    }
    matmul2d<matmul2d_descriptor(HEADS, KEYS, DIM, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>> mm;
    auto result = tensor(scratch, dextents<int32_t, 2>(KEYS, HEADS));
    auto query = tensor((device bfloat *)q + (ulong)token * HEADS * DIM,
                         dextents<int32_t, 2>(DIM, HEADS));
    auto key = tensor((device bfloat *)keys + (ulong)row0 * DIM,
                       dextents<int32_t, 2>(DIM, KEYS));
    auto dots = mm.template get_destination_cooperative_tensor<decltype(query), decltype(key), float>();
    for (uint16_t i = 0; i < dots.get_capacity(); i++)
        if (dots.is_valid_element(i)) dots[i] = 0;
    mm.run(query, key, dots);
    dots.store(result);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < KEYS && row0 + tid < width) {
        float sum = 0;
        for (uint h = 0; h < HEADS; h++)
            sum += max(scratch[h * KEYS + tid] * (1.0f / 64.0f), 0.0f) * weights[token * HEADS + h];
        scores[(ulong)token * width + row0 + tid] = row0 + tid < visible ? sum : -INFINITY;
    }
}

kernel void kernel_dsv41_indexer_scores_packed(
        constant uint4 &args, constant uint2 &range,
        device const float *q, device const float *weights,
        device const float *keys, device float *scores,
        device const uint *flags, device const bfloat *packed_q,
        device const bfloat *packed_keys,
        threadgroup float *scratch [[threadgroup(0)]],
        uint2 group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int HEADS = 32, KEYS = 64, DIM = 128;
    const uint width = args.x, token = group.y, row0 = group.x * KEYS;
    const uint visible = (args.z + token + 1u) / args.w;
    if (row0 >= visible) {
        if (tid < KEYS && row0 + tid < width)
            scores[(ulong)token * width + row0 + tid] = -INFINITY;
        return;
    }
    matmul2d<matmul2d_descriptor(HEADS, KEYS, DIM, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>> mm;
    auto result = tensor(scratch, dextents<int32_t, 2>(KEYS, HEADS));
    if (flags[range.y + token] && flags[range.x + group.x]) {
        auto query = tensor((device bfloat *)packed_q + (ulong)(range.y + token) * HEADS * DIM,
                             dextents<int32_t, 2>(DIM, HEADS));
        auto key = tensor((device bfloat *)packed_keys + (ulong)row0 * DIM,
                           dextents<int32_t, 2>(DIM, KEYS));
        auto dots = mm.template get_destination_cooperative_tensor<decltype(query), decltype(key), float>();
        for (uint16_t i = 0; i < dots.get_capacity(); i++)
            if (dots.is_valid_element(i)) dots[i] = 0;
        mm.run(query, key, dots);
        dots.store(result);
    } else {
        auto query = tensor((device float *)q + (ulong)token * HEADS * DIM,
                             dextents<int32_t, 2>(DIM, HEADS));
        auto all_keys = tensor((device float *)keys, dextents<int32_t, 2>(DIM, int(width)));
        auto key = all_keys.slice(0, int(row0));
        auto dots = mm.template get_destination_cooperative_tensor<decltype(query), decltype(key), float>();
        for (uint16_t i = 0; i < dots.get_capacity(); i++)
            if (dots.is_valid_element(i)) dots[i] = 0;
        mm.run(query, key, dots);
        dots.store(result);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < KEYS && row0 + tid < width) {
        float sum = 0;
        for (uint h = 0; h < HEADS; h++)
            sum += max(scratch[h * KEYS + tid] * (1.0f / 64.0f), 0.0f) * weights[token * HEADS + h];
        scores[(ulong)token * width + row0 + tid] = row0 + tid < visible ? sum : -INFINITY;
    }
}
#endif

// Single-Mac decode: the block input's collapse (the weighted sum of the four streams with the previous block's
// weights) and its norm run first, then the block's own hyper-connection weights run inside the query projection's
// grid, each with its original reduction order. The query groups read the first collapse's norm; the weights' groups
// run dsv41_hc_block_input_body whole, including its own copy of the collapse and norm, without which the compiled
// Sinkhorn split's bits change.
struct ds4_deferred_hc_args {
    int32_t n_embd, n_hc, sinkhorn_iters;
    float hc_eps, norm_eps;
};
kernel void kernel_dsv41_deferred_collapse(
        constant ds4_deferred_hc_args &args,
        device const float *x, device const float *pre,
        device float *collapsed, device const float *norm_weight,
        device float *norm_dst, device atomic_uint *counter,
        threadgroup float *shared [[threadgroup(0)]],
        ushort tid [[thread_position_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort ntg [[threads_per_threadgroup]]) {

    const uint n_embd = (uint)args.n_embd;
    const uint n4 = n_embd >> 2;

    threadgroup float4 *row = (threadgroup float4 *)shared;
    threadgroup float  *sum_shmem = shared + n_embd;

    /* kernel_rms_norm_fuse_impl zeroes its 32 accumulator slots from
     * simdgroup 0 before the parallel sum. */
    if (sgitg == 0) {
        sum_shmem[tiisg] = 0.0f;
    }

    /* --- Collapse with the preceding sublayer's pre weights, then its BF16
     * boundary, and the weighted RMS partial sum over the rounded values. --- */
    const float w0 = pre[0], w1 = pre[1], w2 = pre[2], w3 = pre[3];
    device const float4 *x0 = (device const float4 *)(x + 0u * n_embd);
    device const float4 *x1 = (device const float4 *)(x + 1u * n_embd);
    device const float4 *x2 = (device const float4 *)(x + 2u * n_embd);
    device const float4 *x3 = (device const float4 *)(x + 3u * n_embd);
    device float4 *collapsed4 = (device float4 *)collapsed;

    float sumf = 0.0f;
    for (uint i = tid; i < n4; i += ntg) {
        float4 acc = 0.0f;
        acc += x0[i] * w0;
        acc += x1[i] * w1;
        acc += x2[i] * w2;
        acc += x3[i] * w3;
        const float4 v = float4(dsv41_bf16(acc.x), dsv41_bf16(acc.y),
                                dsv41_bf16(acc.z), dsv41_bf16(acc.w));
        collapsed4[i] = v;
        row[i] = v;
        sumf += dot(v, v);
    }

    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        sum_shmem[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = sum_shmem[tiisg];
    sumf = simd_sum(sumf);

    const float mean  = sumf / (float)args.n_embd;
    const float rscale = 1.0f / sqrt(mean + args.norm_eps);

    device const float4 *w = (device const float4 *)norm_weight;
    device float4 *y = (device float4 *)norm_dst;
    for (uint i = tid; i < n4; i += ntg) {
        const float4 v = (row[i] * rscale) * w[i];
        y[i] = float4(dsv41_bf16(v.x), dsv41_bf16(v.y),
                      dsv41_bf16(v.z), dsv41_bf16(v.w));
    }

    if (tid == 0) atomic_store_explicit(counter, 0u, memory_order_relaxed);

}

/* kernel_dsv41_deferred_collapse as two dispatches over 32 + 10 groups: group s does the original's simdgroup s (the
 * same fma chain, written out) and the norm repeats its second simd_sum on the same 32 partials, so the same bits. */
kernel void kernel_dsv41_deferred_collapse_part(
        constant ds4_deferred_hc_args &args,
        device const float *x, device const float *pre,
        device float *collapsed, device float *slots,
        uint group [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint n_embd = (uint)args.n_embd, n4 = n_embd >> 2;
    const uint i0 = group * 32u + tiisg, i1 = i0 + 1024u;
    const bool h0 = i0 < n4, h1 = i1 < n4;
    device const float4 *x0 = (device const float4 *)(x + 0u * n_embd);
    device const float4 *x1 = (device const float4 *)(x + 1u * n_embd);
    device const float4 *x2 = (device const float4 *)(x + 2u * n_embd);
    device const float4 *x3 = (device const float4 *)(x + 3u * n_embd);
    const float w0 = pre[0], w1 = pre[1], w2 = pre[2], w3 = pre[3];
    float4 a0 = 0.0f, b0 = 0.0f, c0 = 0.0f, d0 = 0.0f, a1 = 0.0f, b1 = 0.0f, c1 = 0.0f, d1 = 0.0f;
    if (h0) { a0 = x0[i0]; b0 = x1[i0]; c0 = x2[i0]; d0 = x3[i0]; }
    if (h1) { a1 = x0[i1]; b1 = x1[i1]; c1 = x2[i1]; d1 = x3[i1]; }
    device float4 *collapsed4 = (device float4 *)collapsed;
    float sumf = 0.0f;
    if (h0) {
        const float4 v = dsv41_bf16(fma(d0, w3, fma(c0, w2, fma(b0, w1, a0 * w0))));
        collapsed4[i0] = v;
        sumf += dot(v, v);
    }
    if (h1) {
        const float4 v = dsv41_bf16(fma(d1, w3, fma(c1, w2, fma(b1, w1, a1 * w0))));
        collapsed4[i1] = v;
        sumf += dot(v, v);
    }
    sumf = simd_sum(sumf);
    if (tiisg == 0) slots[group] = sumf;
}

kernel void kernel_dsv41_deferred_collapse_norm(
        constant ds4_deferred_hc_args &args,
        device const float *collapsed, device const float *slots,
        device const float *norm_weight, device float *norm_dst, device atomic_uint *counter,
        uint gid [[thread_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint n4 = (uint)args.n_embd >> 2;
    float sumf = slots[tiisg];
    sumf = simd_sum(sumf);
    const float mean  = sumf / (float)args.n_embd;
    const float rscale = 1.0f / sqrt(mean + args.norm_eps);
    if (gid < n4) {
        const float4 r = ((device const float4 *)collapsed)[gid];
        const float4 v = (r * rscale) * ((device const float4 *)norm_weight)[gid];
        ((device float4 *)norm_dst)[gid] = float4(dsv41_bf16(v.x), dsv41_bf16(v.y), dsv41_bf16(v.z), dsv41_bf16(v.w));
    }
    if (gid == 0) atomic_store_explicit(counter, 0u, memory_order_relaxed);
}

kernel void kernel_dsv41_query_deferred_hc_nr2(
        constant ds4_metal_args_hc_norm_mix &hc [[buffer(0)]],
        constant ds4_metal_args_dsv4_hc_split_weighted_sum_norm &split_args [[buffer(1)]],
        device const char *residual [[buffer(2)]], device const char *hc_weight [[buffer(3)]],
        device char *mix [[buffer(4)]], device const float *scale [[buffer(5)]],
        device const float *base [[buffer(6)]], device char *split [[buffer(7)]],
        device atomic_uint *completion [[buffer(8)]],
        constant ds4_metal_args_mul_mv &mv [[buffer(9)]],
        device const char *weight [[buffer(10)]], device const char *x [[buffer(11)]],
        device float *q [[buffer(12)]], constant ds4_metal_args_mv_rope &rope [[buffer(13)]],
        device char *collapsed [[buffer(14)]], device const char *norm_weight [[buffer(15)]],
        device char *norm [[buffer(16)]], device const float *pre [[buffer(17)]],
        constant ds4_metal_args_dsv41_rope_quantize &kv_args [[buffer(18)]],
        device const float *kv [[buffer(19)]], device float *cache [[buffer(20)]],
        threadgroup char *shmem [[threadgroup(0)]], uint3 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]], ushort simd [[simdgroup_index_in_threadgroup]]) {
    if (group.x < 16u) {
        dsv41_hc_block_input_body<2>(hc, split_args, residual, hc_weight, mix,
            scale, base, split, collapsed, norm_weight, norm, pre, completion, shmem,
            group, lane, simd);
        return;
    }
    if (group.x < 18u) {
        dsv41_rope_quantize_body(kv_args, kv, cache, (group.x - 16u) * 8u + simd, lane);
        return;
    }
    const uint tile = group.x - 18u;
    const uint row = (tile * 8u + simd) * 2u;
    const float2 vals = ds4_q8_short_value2<40, false>(mv, weight, x, row, lane);
    if (lane == 0) {
        const uint col = row % rope.width;
        const float re = vals.x, im = vals.y;
        if (col >= rope.width - 64u) {
            const float theta = float(rope.start) * rope.frequencies[(col - (rope.width - 64u)) >> 1u];
            const float c = precise::cos(theta);
            const float sn = precise::sin(theta);
            q[row] = ds4_bf16_round(fma(re, c, -(im * sn)));
            q[row + 1u] = ds4_bf16_round(fma(im, c, re * sn));
        } else { q[row] = re; q[row + 1u] = im; }
    }
}


kernel void kernel_dsv41_query_deferred_hc(
        constant ds4_metal_args_hc_norm_mix &hc [[buffer(0)]],
        constant ds4_metal_args_dsv4_hc_split_weighted_sum_norm &split_args [[buffer(1)]],
        device const char *residual [[buffer(2)]], device const char *hc_weight [[buffer(3)]],
        device char *mix [[buffer(4)]], device const float *scale [[buffer(5)]],
        device const float *base [[buffer(6)]], device char *split [[buffer(7)]],
        device atomic_uint *completion [[buffer(8)]],
        constant ds4_metal_args_mul_mv &mv [[buffer(9)]],
        device const char *weight [[buffer(10)]], device const char *x [[buffer(11)]],
        device float *q [[buffer(12)]], constant ds4_metal_args_mv_rope &rope [[buffer(13)]],
        device char *collapsed [[buffer(14)]], device const char *norm_weight [[buffer(15)]],
        device char *norm [[buffer(16)]], device const float *pre [[buffer(17)]],
        constant ds4_metal_args_dsv41_rope_quantize &kv_args [[buffer(18)]],
        device const float *kv [[buffer(19)]], device float *cache [[buffer(20)]],
        threadgroup char *shmem [[threadgroup(0)]], uint3 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]], ushort simd [[simdgroup_index_in_threadgroup]]) {
    if (group.x < 16u) {
        dsv41_hc_block_input_body<2>(hc, split_args, residual, hc_weight, mix,
            scale, base, split, collapsed, norm_weight, norm, pre, completion, shmem,
            group, lane, simd);
        return;
    }
    if (group.x < 18u) {
        dsv41_rope_quantize_body(kv_args, kv, cache, (group.x - 16u) * 8u + simd, lane);
        return;
    }
    const uint tile = group.x - 18u;
    const float value = ds4_q8_short_value<40, false>(mv, weight, x, uint3(tile*2u,0,0), lane, simd);
    threadgroup float *pairs = (threadgroup float *)shmem;
    if (lane == 0) pairs[simd] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0 && (simd & 1u) == 0) {
        const uint row = tile * 8u + simd, col = row % rope.width;
        const float re = pairs[simd], im = pairs[simd + 1u];
        if (col >= rope.width - 64u) {
            const float theta = float(rope.start) * rope.frequencies[(col - (rope.width - 64u)) >> 1u];
            const float c = precise::cos(theta);
            const float sn = precise::sin(theta);
            q[row] = ds4_bf16_round(fma(re, c, -(im * sn)));
            q[row + 1u] = ds4_bf16_round(fma(im, c, re * sn));
        } else { q[row] = re; q[row + 1u] = im; }
    }
}


/* Query + deferred HC mix-split-only (6 TGs NR0=4, zero redundant collapse/norm) +
 * dual-output KV rope-quantize (writes window[il] and raw_log[il], eliminating 40 blits/tok). */
kernel void kernel_dsv41_query_deferred_hc_mix_only(
        constant ds4_metal_args_hc_norm_mix &hc [[buffer(0)]],
        constant ds4_metal_args_dsv4_hc_split_weighted_sum_norm &split_args [[buffer(1)]],
        device const char *residual [[buffer(2)]], device const char *hc_weight [[buffer(3)]],
        device char *mix [[buffer(4)]], device const float *scale [[buffer(5)]],
        device const float *base [[buffer(6)]], device char *split [[buffer(7)]],
        device atomic_uint *completion [[buffer(8)]],
        constant ds4_metal_args_mul_mv &mv [[buffer(9)]],
        device const char *weight [[buffer(10)]], device const char *x [[buffer(11)]],
        device float *q [[buffer(12)]], constant ds4_metal_args_mv_rope &rope [[buffer(13)]],
        constant ds4_metal_args_dsv41_rope_quantize &kv_args [[buffer(14)]],
        device const float *kv [[buffer(15)]], device float *cache [[buffer(16)]],
        device float *raw_log [[buffer(17)]], constant uint &write_raw_log [[buffer(18)]],
        threadgroup char *shmem [[threadgroup(0)]], uint3 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]], ushort simd [[simdgroup_index_in_threadgroup]]) {
    if (group.x < 6u) {
        dsv41_hc_mix_split_only_body<4>(hc, split_args, residual, hc_weight, mix,
            scale, base, split, completion, shmem, group, lane, simd);
        return;
    }
    if (group.x < 8u) {
        dsv41_rope_quantize_body_dual(kv_args, kv, cache, raw_log, write_raw_log,
            (group.x - 6u) * 8u + simd, lane);
        return;
    }
    const uint tile = group.x - 8u;
    const float value = ds4_q8_short_value<40, false>(mv, weight, x, uint3(tile * 2u, 0, 0), lane, simd);
    threadgroup float *pairs = (threadgroup float *)shmem;
    if (lane == 0) pairs[simd] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0 && (simd & 1u) == 0) {
        const uint row = tile * 8u + simd, col = row % rope.width;
        const float re = pairs[simd], im = pairs[simd + 1u];
        if (col >= rope.width - 64u) {
            const float theta = float(rope.start) * rope.frequencies[(col - (rope.width - 64u)) >> 1u];
            const float c = precise::cos(theta);
            const float sn = precise::sin(theta);
            q[row] = ds4_bf16_round(fma(re, c, -(im * sn)));
            q[row + 1u] = ds4_bf16_round(fma(im, c, re * sn));
        } else { q[row] = re; q[row + 1u] = im; }
    }
}


/* NR0=2 (2 rows/SG = 1 RoPE pair) query + deferred HC mix-split-only + dual-output KV rope-quantize.
 * Eliminates the threadgroup barrier & shmem pair exchange on all query TGs, halves query TGs (2048 vs 4096),
 * and reuses input x loads across 2 rows via ds4_q8_short_value2<40, false>. Bit-identical to NR0=1. */
kernel void kernel_dsv41_query_deferred_hc_mix_only_nr2(
        constant ds4_metal_args_hc_norm_mix &hc [[buffer(0)]],
        constant ds4_metal_args_dsv4_hc_split_weighted_sum_norm &split_args [[buffer(1)]],
        device const char *residual [[buffer(2)]], device const char *hc_weight [[buffer(3)]],
        device char *mix [[buffer(4)]], device const float *scale [[buffer(5)]],
        device const float *base [[buffer(6)]], device char *split [[buffer(7)]],
        device atomic_uint *completion [[buffer(8)]],
        constant ds4_metal_args_mul_mv &mv [[buffer(9)]],
        device const char *weight [[buffer(10)]], device const char *x [[buffer(11)]],
        device float *q [[buffer(12)]], constant ds4_metal_args_mv_rope &rope [[buffer(13)]],
        constant ds4_metal_args_dsv41_rope_quantize &kv_args [[buffer(14)]],
        device const float *kv [[buffer(15)]], device float *cache [[buffer(16)]],
        device float *raw_log [[buffer(17)]], constant uint &write_raw_log [[buffer(18)]],
        threadgroup char *shmem [[threadgroup(0)]], uint3 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]], ushort simd [[simdgroup_index_in_threadgroup]]) {
    if (group.x < 6u) {
        dsv41_hc_mix_split_only_body<4>(hc, split_args, residual, hc_weight, mix,
            scale, base, split, completion, shmem, group, lane, simd);
        return;
    }
    if (group.x < 8u) {
        dsv41_rope_quantize_body_dual(kv_args, kv, cache, raw_log, write_raw_log,
            (group.x - 6u) * 8u + simd, lane);
        return;
    }
    const uint tile = group.x - 8u;
    const uint row = (tile * 8u + simd) * 2u;
    const float2 vals = ds4_q8_short_value2<40, false>(mv, weight, x, row, lane);
    if (lane == 0) {
        const uint col = row % rope.width;
        const float re = vals.x, im = vals.y;
        if (col >= rope.width - 64u) {
            const float theta = float(rope.start) * rope.frequencies[(col - (rope.width - 64u)) >> 1u];
            const float c = precise::cos(theta);
            const float sn = precise::sin(theta);
            q[row] = ds4_bf16_round(fma(re, c, -(im * sn)));
            q[row + 1u] = ds4_bf16_round(fma(im, c, re * sn));
        } else { q[row] = re; q[row + 1u] = im; }
    }
}

/* Same as kernel_dsv41_query_deferred_hc_mix_only_nr2, reading precomputed (cos, sin)
 * from the step's RoPE coefficient table instead of calling precise::cos/sin 2048+ times/layer. */
kernel void kernel_dsv41_query_deferred_hc_mix_only_nr2_tab(
        constant ds4_metal_args_hc_norm_mix &hc [[buffer(0)]],
        constant ds4_metal_args_dsv4_hc_split_weighted_sum_norm &split_args [[buffer(1)]],
        device const char *residual [[buffer(2)]], device const char *hc_weight [[buffer(3)]],
        device char *mix [[buffer(4)]], device const float *scale [[buffer(5)]],
        device const float *base [[buffer(6)]], device char *split [[buffer(7)]],
        device atomic_uint *completion [[buffer(8)]],
        constant ds4_metal_args_mul_mv &mv [[buffer(9)]],
        device const char *weight [[buffer(10)]], device const char *x [[buffer(11)]],
        device float *q [[buffer(12)]], constant ds4_metal_args_mv_rope &rope [[buffer(13)]],
        constant ds4_metal_args_dsv41_rope_quantize &kv_args [[buffer(14)]],
        device const float *kv [[buffer(15)]], device float *cache [[buffer(16)]],
        device float *raw_log [[buffer(17)]], constant uint &write_raw_log [[buffer(18)]],
        device const float2 *rope_tab [[buffer(19)]],
        threadgroup char *shmem [[threadgroup(0)]], uint3 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]], ushort simd [[simdgroup_index_in_threadgroup]]) {
    if (group.x < 6u) {
        dsv41_hc_mix_split_only_body<4>(hc, split_args, residual, hc_weight, mix,
            scale, base, split, completion, shmem, group, lane, simd);
        return;
    }
    if (group.x < 8u) {
        dsv41_rope_quantize_body_dual_tab(kv_args, kv, cache, raw_log, rope_tab, write_raw_log,
            (group.x - 6u) * 8u + simd, lane);
        return;
    }
    const uint tile = group.x - 8u;
    const uint row = (tile * 8u + simd) * 2u;
    const float2 vals = ds4_q8_short_value2<40, false>(mv, weight, x, row, lane);
    if (lane == 0) {
        const uint col = row % rope.width;
        const float re = vals.x, im = vals.y;
        if (col >= rope.width - 64u) {
            const float2 cs = rope_tab[(col - (rope.width - 64u)) >> 1u];
            const float c = cs.x;
            const float sn = cs.y;
            q[row] = ds4_bf16_round(fma(re, c, -(im * sn)));
            q[row + 1u] = ds4_bf16_round(fma(im, c, re * sn));
        } else { q[row] = re; q[row + 1u] = im; }
    }
}

/* The decode reduce of flash_attn.metal with V4.1's transforming writer. */
kernel void kernel_dsv41_flash_attn_vec_reduce_heads(
        constant ds4_metal_args_flash_attn_ext_vec_reduce & args,
        device  const char * htmp,
        device        char * dst,
        device const float2 * rope_tab,
        uint   tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    ds4_flash_attn_vec_reduce_row<true>(args, htmp, dst, rope_tab, tgpig, tiisg, sgitg,
                                        (short)FC_flash_attn_ext_vec_reduce_NWG,
                                        (short)FC_flash_attn_ext_vec_reduce_DV);
}

/* Single-pass packed FlashAttention + V4.1 bf16/inverse-RoPE heads writer:
 * eliminates the 4.2 MB/layer tmp partial buffer write+read and second reduce dispatch. */
kernel void kernel_dsv41_flash_attn_vec_packed32_reduce_heads(
        constant ds4_metal_args_flash_attn_ext_vec & args [[buffer(0)]],
        device const char * q                         [[buffer(1)]],
        device const char * k                         [[buffer(2)]],
        device const char * v                         [[buffer(3)]],
        device const char * mask                      [[buffer(4)]],
        device const char * sinks                     [[buffer(5)]],
        device const char * pad                       [[buffer(6)]],
        device       char * dst                       [[buffer(7)]],
        device const float2 * rope_tab                [[buffer(8)]],
        threadgroup char * shmem [[threadgroup(0)]],
        uint head       [[threadgroup_position_in_grid]],
        ushort tiisg    [[thread_index_in_simdgroup]],
        ushort sgitg    [[simdgroup_index_in_threadgroup]]) {
    if (!FC_flash_attn_ext_vec_has_mask ||
        !FC_flash_attn_ext_vec_has_sinks ||
         FC_flash_attn_ext_vec_has_bias ||
         FC_flash_attn_ext_vec_has_scap ||
         FC_flash_attn_ext_vec_nsg != 1 ||
         FC_flash_attn_ext_vec_nwg != 32 ||
         FC_flash_attn_ext_vec_ns10 != 512 ||
         FC_flash_attn_ext_vec_ns20 != 512 ||
         args.ne01 != 1 || args.ne02 != 64 || args.ne03 != 1 ||
         args.ne_12_2 != 1 || args.ne_12_3 != 1 ||
         args.ne31 != 1 || args.ne32 != 1 || args.ne33 != 1 ||
         args.ne11 <= 0 || args.ne11 > 1024 || head >= (uint)args.ne02 ||
         args.nb02 != 2048 || args.nb11 != 1024 || args.nb21 != 1024) {
        return;
    }
    ds4_flash_attn_vec_packed8_reduce_f16_512<true>(
        args, q, k, v, mask, sinks, pad, dst, shmem, head, tiisg, sgitg, rope_tab);
}

/* 64-TG 1-head packed FlashAttention for V4.1 decode (ne11 <= 640):
 * trims NWG from 32 -> 20 (8,240 B shmem instead of 13,184 B) and skips empty splits 20..31. */
kernel void kernel_dsv41_flash_attn_vec_packed20_reduce_heads(
        constant ds4_metal_args_flash_attn_ext_vec & args [[buffer(0)]],
        device const char * q                         [[buffer(1)]],
        device const char * k                         [[buffer(2)]],
        device const char * v                         [[buffer(3)]],
        device const char * mask                      [[buffer(4)]],
        device const char * sinks                     [[buffer(5)]],
        device const char * pad                       [[buffer(6)]],
        device       char * dst                       [[buffer(7)]],
        device const float2 * rope_tab                [[buffer(8)]],
        threadgroup char * shmem [[threadgroup(0)]],
        uint head       [[threadgroup_position_in_grid]],
        ushort tiisg    [[thread_index_in_simdgroup]],
        ushort sgitg    [[simdgroup_index_in_threadgroup]]) {
    if (!FC_flash_attn_ext_vec_has_mask ||
        !FC_flash_attn_ext_vec_has_sinks ||
         FC_flash_attn_ext_vec_has_bias ||
         FC_flash_attn_ext_vec_has_scap ||
         FC_flash_attn_ext_vec_nsg != 1 ||
         FC_flash_attn_ext_vec_nwg != 32 ||
         FC_flash_attn_ext_vec_ns10 != 512 ||
         FC_flash_attn_ext_vec_ns20 != 512 ||
         args.ne01 != 1 || args.ne02 != 64 || args.ne03 != 1 ||
         args.ne_12_2 != 1 || args.ne_12_3 != 1 ||
         args.ne31 != 1 || args.ne32 != 1 || args.ne33 != 1 ||
         args.ne11 <= 0 || args.ne11 > 640 || head >= (uint)args.ne02 ||
         args.nb02 != 2048 || args.nb11 != 1024 || args.nb21 != 1024) {
        return;
    }
    ds4_flash_attn_vec_packed8_reduce_f16_512<true, 20>(
        args, q, k, v, mask, sinks, pad, dst, shmem, head, tiisg, sgitg, rope_tab);
}

struct ds4_metal_args_dsv41_attn_exact_rows {
    uint start;
    uint previous;
    uint ratio;
    uint n_rows;
    uint n_head;
    uint top_k;
    float scale;
};

/* Multi-row exact V4.1 decode attention matching ds4_flash_attn_vec_packed8_reduce_f16_512<false>
 * bit-for-bit for each query row (pos = start + row) with <=13,184 B threadgroup memory
 * for 2x occupancy. Reads raw_prefill and compressed cache directly without staging. */
kernel void kernel_dsv41_flash_attn_vec_exact_rows(
        constant ds4_metal_args_dsv41_attn_exact_rows & args [[buffer(0)]],
        device const float4 * q           [[buffer(1)]],
        device const float4 * raw_prefill [[buffer(2)]],
        device const float4 * comp_cache  [[buffer(3)]],
        device const int32_t * sel_comp   [[buffer(4)]],
        device const float  * sinks       [[buffer(5)]],
        device       float4 * dst         [[buffer(6)]],
        threadgroup  char   * shmem       [[threadgroup(0)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NW = 32;
    constexpr short C = 32;
    constexpr short NSG = 8;
    constexpr short NWG = 32;
    constexpr short DK4 = 128;

    const uint head = tgpig.x;
    const uint row  = tgpig.y;
    if (head >= args.n_head || row >= args.n_rows) return;

    const uint pos = args.start + row;
    const uint n_raw = min(pos + 1u, 128u);
    const uint raw_base = args.previous + row + 1u - n_raw;
    const uint n_comp_t = args.ratio ? ((pos + 1u) / args.ratio) : 0u;
    const uint attended_t = min(n_comp_t, args.top_k);
    const uint n_keys_t = n_raw + attended_t;
    device const int32_t * sel_row = sel_comp + (uint64_t)row * args.top_k;

    /* 13,184 bytes: weights (4096) + stats (256) + sink_scale (128) + partial_plane 32x17xf4 (8704). */
    threadgroup float  * weights       = (threadgroup float *)shmem;
    threadgroup float  * stats         = weights + NWG * C;
    threadgroup float  * sink_scale    = stats + 2 * NWG;
    threadgroup float4 * partial_plane = (threadgroup float4 *)(sink_scale + NWG);

    const short lane = (short)tiisg;

    /* Keep Q in registers (4 half4s per lane). */
    device const float4 * q4 = q + ((uint64_t)row * args.n_head + head) * DK4;
    half4 qr[4];
    FOR_UNROLL (short ii = 0; ii < 4; ++ii) {
        qr[ii] = (half4)q4[lane + ii * NW];
    }

    for (short iwg = (short)sgitg; iwg < NWG; iwg += NSG) {
        float S = 0.0f;
        float M = -FLT_MAX / 2;
        float out_scale = 1.0f;
        const uint ic = (uint)iwg * C;

        weights[(uint)iwg * C + (uint)lane] = 0.0f;

        if (ic < n_keys_t) {
            const uint my_key = ic + (uint)lane;
            int my_src = INT_MIN;
            if (my_key < n_raw) {
                my_src = ~(int)(raw_base + my_key);
            } else if (my_key < n_keys_t) {
                my_src = sel_row[my_key - n_raw];
            }

            float lane_mqk = 0.0f;
            for (short cc = 0; cc < C; ++cc) {
                const int src = simd_broadcast(my_src, (ushort)cc);
                float mqk = 0.0f;
                if (src != INT_MIN) {
                    device const float4 * krow = (src < 0)
                        ? (raw_prefill + (uint64_t)(~src) * DK4)
                        : (comp_cache + (uint64_t)src * DK4);
                    FOR_UNROLL (short ii = 0; ii < 4; ++ii) {
                        mqk += dot((float4)(half4)krow[lane + ii * NW], (float4)qr[ii]);
                    }
                }
                mqk = simd_sum(mqk);
                if (lane == cc) {
                    lane_mqk = mqk;
                }
            }

            const half m_lane = (my_key < n_keys_t) ? (half)0.0h : (half)(-MAXHALF);
            const float score = fma(lane_mqk, args.scale, (float)m_lane);
            const float old_m = M;
            M = simd_max(max(M, score));
            const float ms = exp(old_m - M);
            const float vs = exp(score - M);
            S = S * ms + simd_sum(vs);
            weights[(uint)iwg * C + (uint)lane] = vs;
        }

        if (iwg == 0) {
            const float old_m = M;
            const float sink = lane == 0 ? sinks[head] : -FLT_MAX / 2;
            M = simd_max(max(M, sink));
            const float ms = exp(old_m - M);
            const float vs = exp(sink - M);
            S = S * ms + simd_sum(vs);
            out_scale = ms;
        }

        if (lane == 0) {
            stats[2 * (uint)iwg + 0] = S;
            stats[2 * (uint)iwg + 1] = M;
            sink_scale[(uint)iwg] = out_scale;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const short split = lane;
    float reduce_S = stats[2 * (uint)split + 0];
    float reduce_M = stats[2 * (uint)split + 1];
    const float reduce_max = simd_max(reduce_M);
    const float reduce_ms = exp(reduce_M - reduce_max);
    reduce_S = simd_sum(reduce_S * reduce_ms);
    const float reduce_inv = reduce_S == 0.0f ? 0.0f : 1.0f / reduce_S;

    device float4 * dst4 = dst + ((uint64_t)row * args.n_head + head) * DK4;
    const short sub = lane >> 4;
    const short col16 = lane & 15;

    for (short hq = 0; hq < 8; ++hq) {
        const short oc = hq * 16 + col16;
        FOR_UNROLL (short pair = 0; pair < 2; ++pair) {
            const short iwg = (short)sgitg + (pair * 2 + sub) * NSG;
            float4 lo = float4(0.0f);
            const uint ic = (uint)iwg * C;
            if (ic < n_keys_t) {
                threadgroup const float * sw = weights + (uint)iwg * C;
                const uint lim = min((uint)C, n_keys_t - ic);
                for (uint cc = 0; cc < lim; ++cc) {
                    const uint key_idx = ic + cc;
                    device const float4 * vrow = (key_idx < n_raw)
                        ? (raw_prefill + (uint64_t)(raw_base + key_idx) * DK4)
                        : (comp_cache + (uint64_t)sel_row[key_idx - n_raw] * DK4);
                    lo += float4((half4)vrow[oc]) * float4(sw[cc]);
                }
                if (iwg == 0) {
                    lo *= sink_scale[0];
                }
            }
            partial_plane[(uint)iwg * 17u + (uint)col16] = lo;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (short out_col = (short)sgitg; out_col < 16; out_col += NSG) {
            const float4 materialized = partial_plane[(uint)lane * 17u + (uint)out_col];
            const float4 reduced = simd_sum(materialized * reduce_ms);
            if (lane == 0) {
                dst4[hq * 16 + out_col] = reduced * reduce_inv;
            }
        }

        if (hq < 7) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

/* 4-head shared-KV multi-row exact V4.1 decode attention:
 * Processes 4 query heads per threadgroup (4x fewer K/V loads, gathers, and
 * half4 casts) while preserving exact per-head reduction order bit-for-bit.
 * Requires n_keys_t <= 640 (NWG_ACT=20 -> 15,888 B shmem <= 16 KiB). */
kernel void kernel_dsv41_flash_attn_vec_exact_rows_h4(
        constant ds4_metal_args_dsv41_attn_exact_rows & args [[buffer(0)]],
        device const float4 * q           [[buffer(1)]],
        device const float4 * raw_prefill [[buffer(2)]],
        device const float4 * comp_cache  [[buffer(3)]],
        device const int32_t * sel_comp   [[buffer(4)]],
        device const float  * sinks       [[buffer(5)]],
        device       float4 * dst         [[buffer(6)]],
        threadgroup  char   * shmem       [[threadgroup(0)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NW = 32;
    constexpr short C = 32;
    constexpr short NSG = 8;
    constexpr short NWG = 32;
    constexpr short NWG_ACT = 20;
    constexpr short DK4 = 128;

    const uint head0 = tgpig.x * 4u;
    const uint row   = tgpig.y;
    if (head0 + 3u >= args.n_head || row >= args.n_rows) return;

    const uint pos = args.start + row;
    const uint n_raw = min(pos + 1u, 128u);
    const uint raw_base = args.previous + row + 1u - n_raw;
    const uint n_comp_t = args.ratio ? ((pos + 1u) / args.ratio) : 0u;
    const uint attended_t = min(n_comp_t, args.top_k);
    const uint n_keys_t = n_raw + attended_t;
    device const int32_t * sel_row = sel_comp + (uint64_t)row * args.top_k;

    /* 15,888 bytes: weights 4*20*32 (10240) + stats 4*2*32 (1024) +
     * sink_scale 4 (16) + partial_plane 32*9*float4 (4608). */
    threadgroup float  * weights       = (threadgroup float *)shmem;
    threadgroup float  * stats         = weights + 4 * NWG_ACT * C;
    threadgroup float  * sink_scale    = stats + 4 * 2 * NWG;
    threadgroup float4 * partial_plane = (threadgroup float4 *)(sink_scale + 4);

    const short lane = (short)tiisg;

    half4 qr[4][4];
    FOR_UNROLL (short h = 0; h < 4; ++h) {
        device const float4 * q4 = q + ((uint64_t)row * args.n_head + (head0 + (uint)h)) * DK4;
        FOR_UNROLL (short ii = 0; ii < 4; ++ii) {
            qr[h][ii] = (half4)q4[lane + ii * NW];
        }
    }

    for (short iwg = (short)sgitg; iwg < NWG; iwg += NSG) {
        float S[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        float M[4] = { -FLT_MAX / 2, -FLT_MAX / 2, -FLT_MAX / 2, -FLT_MAX / 2 };
        float out_scale[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
        const uint ic = (uint)iwg * C;

        if (iwg < NWG_ACT) {
            FOR_UNROLL (short h = 0; h < 4; ++h) {
                weights[((uint)h * NWG_ACT + (uint)iwg) * C + (uint)lane] = 0.0f;
            }
        }

        if (ic < n_keys_t) {
            const uint my_key = ic + (uint)lane;
            int my_src = INT_MIN;
            if (my_key < n_raw) {
                my_src = ~(int)(raw_base + my_key);
            } else if (my_key < n_keys_t) {
                my_src = sel_row[my_key - n_raw];
            }

            float lane_mqk[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            for (short cc = 0; cc < C; cc += 2) {
                const int src0 = simd_broadcast(my_src, (ushort)(cc + 0));
                const int src1 = simd_broadcast(my_src, (ushort)(cc + 1));
                float mqk0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                float mqk1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                if (src0 != INT_MIN) {
                    device const float4 * krow0 = (src0 < 0)
                        ? (raw_prefill + (uint64_t)(~src0) * DK4)
                        : (comp_cache + (uint64_t)src0 * DK4);
                    FOR_UNROLL (short ii = 0; ii < 4; ++ii) {
                        const float4 kv = (float4)(half4)krow0[lane + ii * NW];
                        FOR_UNROLL (short h = 0; h < 4; ++h) {
                            mqk0[h] += dot(kv, (float4)qr[h][ii]);
                        }
                    }
                }
                if (src1 != INT_MIN) {
                    device const float4 * krow1 = (src1 < 0)
                        ? (raw_prefill + (uint64_t)(~src1) * DK4)
                        : (comp_cache + (uint64_t)src1 * DK4);
                    FOR_UNROLL (short ii = 0; ii < 4; ++ii) {
                        const float4 kv = (float4)(half4)krow1[lane + ii * NW];
                        FOR_UNROLL (short h = 0; h < 4; ++h) {
                            mqk1[h] += dot(kv, (float4)qr[h][ii]);
                        }
                    }
                }
                FOR_UNROLL (short h = 0; h < 4; ++h) {
                    const float r0 = simd_sum(mqk0[h]);
                    const float r1 = simd_sum(mqk1[h]);
                    if (lane == cc + 0) lane_mqk[h] = r0;
                    else if (lane == cc + 1) lane_mqk[h] = r1;
                }
            }

            const half m_lane = (my_key < n_keys_t) ? (half)0.0h : (half)(-MAXHALF);
            FOR_UNROLL (short h = 0; h < 4; ++h) {
                const float score = fma(lane_mqk[h], args.scale, (float)m_lane);
                const float old_m = M[h];
                M[h] = simd_max(max(M[h], score));
                const float ms = exp(old_m - M[h]);
                const float vs = exp(score - M[h]);
                S[h] = S[h] * ms + simd_sum(vs);
                weights[((uint)h * NWG_ACT + (uint)iwg) * C + (uint)lane] = vs;
            }
        }

        if (iwg == 0) {
            FOR_UNROLL (short h = 0; h < 4; ++h) {
                const float old_m = M[h];
                const float sink = lane == 0 ? sinks[head0 + (uint)h] : -FLT_MAX / 2;
                M[h] = simd_max(max(M[h], sink));
                const float ms = exp(old_m - M[h]);
                const float vs = exp(sink - M[h]);
                S[h] = S[h] * ms + simd_sum(vs);
                out_scale[h] = ms;
            }
        }

        if (lane == 0) {
            FOR_UNROLL (short h = 0; h < 4; ++h) {
                stats[((uint)h * NWG + (uint)iwg) * 2u + 0u] = S[h];
                stats[((uint)h * NWG + (uint)iwg) * 2u + 1u] = M[h];
            }
            if (iwg == 0) {
                FOR_UNROLL (short h = 0; h < 4; ++h) {
                    sink_scale[h] = out_scale[h];
                }
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const short split = lane;
    float reduce_ms[4];
    float reduce_inv[4];
    FOR_UNROLL (short h = 0; h < 4; ++h) {
        const float rS = stats[((uint)h * NWG + (uint)split) * 2u + 0u];
        const float rM = stats[((uint)h * NWG + (uint)split) * 2u + 1u];
        const float rmax = simd_max(rM);
        const float rms = exp(rM - rmax);
        const float sumS = simd_sum(rS * rms);
        reduce_ms[h] = rms;
        reduce_inv[h] = sumS == 0.0f ? 0.0f : 1.0f / sumS;
    }

    const short sub4 = lane >> 3;
    const short col8 = lane & 7;
    const short iwg = (short)sgitg + sub4 * NSG;
    const uint ic = (uint)iwg * C;

    for (short hq = 0; hq < 16; ++hq) {
        const short oc = hq * 8 + col8;
        float4 lo[4] = { float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f) };
        if (ic < n_keys_t) {
            const uint lim = min((uint)C, n_keys_t - ic);
            for (uint cc = 0; cc < lim; ++cc) {
                const uint key_idx = ic + cc;
                device const float4 * vrow = (key_idx < n_raw)
                    ? (raw_prefill + (uint64_t)(raw_base + key_idx) * DK4)
                    : (comp_cache + (uint64_t)sel_row[key_idx - n_raw] * DK4);
                const float4 vv = float4((half4)vrow[oc]);
                FOR_UNROLL (short h = 0; h < 4; ++h) {
                    lo[h] += vv * float4(weights[((uint)h * NWG_ACT + (uint)iwg) * C + cc]);
                }
            }
            if (iwg == 0) {
                FOR_UNROLL (short h = 0; h < 4; ++h) {
                    lo[h] *= sink_scale[h];
                }
            }
        }

        FOR_UNROLL (short h = 0; h < 4; ++h) {
            partial_plane[(uint)iwg * 9u + (uint)col8] = lo[h];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float4 materialized = partial_plane[(uint)lane * 9u + (uint)sgitg];
            const float4 reduced = simd_sum(materialized * reduce_ms[h]);
            if (lane == 0) {
                device float4 * dst4 = dst + ((uint64_t)row * args.n_head + (head0 + (uint)h)) * DK4;
                dst4[hq * 8 + sgitg] = reduced * reduce_inv[h];
            }
            if (h < 3 || hq < 15) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

struct ds4_metal_args_dsv41_fa_2p {
    uint  raw_cap;
    uint  raw_start;
    uint  n_raw;
    uint  n_comp;
    uint  n_keys;
    uint  nwg;
    uint  comp_mode; /* 0 = f32 direct, 1 = f32 gathered via comp_ids, 2 = f16 direct */
    uint  nsg_p2;    /* (nwg + 1) / 2: 10 for nwg==20, 16 for nwg==32 */
    float scale;
};

/* Stage raw_kv + comp_kv into contiguous zero-padded half4 kv_f16[0 .. nwg*32 - 1]
 * once per layer so Phase 1 and Phase 2 read L2-resident half4 with zero indirection. */
kernel void kernel_dsv41_flash_attn_2p_stage(
        constant ds4_metal_args_dsv41_fa_2p & args [[buffer(0)]],
        device const char    * raw_kv   [[buffer(1)]],
        device const char    * comp_kv  [[buffer(2)]],
        device const int32_t * comp_ids [[buffer(3)]],
        device       half4   * kv_f16   [[buffer(4)]],
        uint gid [[thread_position_in_grid]]) {
    constexpr uint DK4 = 128u;
    const uint total_vecs = args.nwg * 32u * DK4;
    if (gid >= total_vecs) return;
    const uint key = gid >> 7u;
    const uint col = gid & 127u;
    if (key >= args.n_keys) {
        kv_f16[gid] = half4(0.0h);
        return;
    }
    if (key < args.n_raw) {
        uint phys = args.raw_start + key;
        if (phys >= args.raw_cap) phys -= args.raw_cap;
        device const float4 * raw4 = (device const float4 *)raw_kv;
        kv_f16[gid] = (half4)raw4[(uint64_t)phys * DK4 + col];
    } else if (args.comp_mode == 1u) {
        const uint cid = (uint)comp_ids[key - args.n_raw];
        device const float4 * comp4 = (device const float4 *)comp_kv;
        kv_f16[gid] = (half4)comp4[(uint64_t)cid * DK4 + col];
    } else if (args.comp_mode == 2u) {
        device const half4 * comp_h4 = (device const half4 *)comp_kv;
        kv_f16[gid] = comp_h4[(uint64_t)(key - args.n_raw) * DK4 + col];
    } else {
        device const float4 * comp4 = (device const float4 *)comp_kv;
        kv_f16[gid] = (half4)comp4[(uint64_t)(key - args.n_raw) * DK4 + col];
    }
}

/* Phase 1: Grid = (nwg, 8, 1) = 160 TGs (4 TGs/core), threads = (32, 2, 1), 4 heads/SG.
 * Zero barriers, zero shmem, 4-key unrolled QK reading L2-hot contiguous half4 kv_f16
 * (4x K reuse in registers per SG, 16 total head-quads across all 64 heads).
 * Bit-for-bit identical to ds4_flash_attn_vec_packed8_reduce_f16_512<true>. */
kernel void kernel_dsv41_flash_attn_2p_qk(
        constant ds4_metal_args_dsv41_fa_2p & args [[buffer(0)]],
        device const float4  * q       [[buffer(1)]],
        device const half4   * kv_f16  [[buffer(2)]],
        device const float   * sinks   [[buffer(3)]],
        device       float   * scratch [[buffer(4)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NW = 32;
    constexpr short C = 32;
    constexpr short DK4 = 128;

    const uint iwg = tgpig.x;
    const uint hg  = tgpig.y;
    if (iwg >= args.nwg || hg >= 8u) return;

    const uint h_base = hg * 8u + (uint)sgitg * 4u;
    const short lane = (short)tiisg;
    const uint ic = iwg * (uint)C;

    half4 qr0[4], qr1[4], qr2[4], qr3[4];
    device const float4 * q0 = q + (uint64_t)(h_base + 0u) * DK4;
    device const float4 * q1 = q + (uint64_t)(h_base + 1u) * DK4;
    device const float4 * q2 = q + (uint64_t)(h_base + 2u) * DK4;
    device const float4 * q3 = q + (uint64_t)(h_base + 3u) * DK4;
    FOR_UNROLL (short ii = 0; ii < 4; ++ii) {
        const uint col = (uint)lane + (uint)ii * (uint)NW;
        qr0[ii] = (half4)q0[col];
        qr1[ii] = (half4)q1[col];
        qr2[ii] = (half4)q2[col];
        qr3[ii] = (half4)q3[col];
    }

    device const half4 * pk4 = kv_f16 + (uint64_t)ic * DK4 + (uint)lane;
    float lane_mqk[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (short cc = 0; cc < C; cc += 2) {
        float mqk0_a = 0.0f, mqk1_a = 0.0f, mqk2_a = 0.0f, mqk3_a = 0.0f;
        float mqk0_b = 0.0f, mqk1_b = 0.0f, mqk2_b = 0.0f, mqk3_b = 0.0f;
        device const half4 * pka = pk4 + (uint)cc * DK4;
        device const half4 * pkb = pka + DK4;
        FOR_UNROLL (short ii = 0; ii < 4; ++ii) {
            const float4 kfa = (float4)pka[(uint)ii * (uint)NW];
            const float4 kfb = (float4)pkb[(uint)ii * (uint)NW];
            const float4 q0f = (float4)qr0[ii];
            const float4 q1f = (float4)qr1[ii];
            const float4 q2f = (float4)qr2[ii];
            const float4 q3f = (float4)qr3[ii];
            mqk0_a += dot(kfa, q0f); mqk0_b += dot(kfb, q0f);
            mqk1_a += dot(kfa, q1f); mqk1_b += dot(kfb, q1f);
            mqk2_a += dot(kfa, q2f); mqk2_b += dot(kfb, q2f);
            mqk3_a += dot(kfa, q3f); mqk3_b += dot(kfb, q3f);
        }
        mqk0_a = simd_sum(mqk0_a); mqk0_b = simd_sum(mqk0_b);
        mqk1_a = simd_sum(mqk1_a); mqk1_b = simd_sum(mqk1_b);
        mqk2_a = simd_sum(mqk2_a); mqk2_b = simd_sum(mqk2_b);
        mqk3_a = simd_sum(mqk3_a); mqk3_b = simd_sum(mqk3_b);
        if (lane == cc) {
            lane_mqk[0] = mqk0_a; lane_mqk[1] = mqk1_a;
            lane_mqk[2] = mqk2_a; lane_mqk[3] = mqk3_a;
        } else if (lane == cc + 1) {
            lane_mqk[0] = mqk0_b; lane_mqk[1] = mqk1_b;
            lane_mqk[2] = mqk2_b; lane_mqk[3] = mqk3_b;
        }
    }

    device float * weights    = scratch;
    device float * stats_S    = weights + 65536u;
    device float * stats_M    = stats_S + 2048u;
    device float * sink_scale = stats_M + 2048u;
    const half m_lane = (ic + (uint)lane < args.n_keys) ? (half)0.0h : (half)(-MAXHALF);

    FOR_UNROLL (short h = 0; h < 4; ++h) {
        const uint head = h_base + (uint)h;
        float M = -FLT_MAX / 2;
        float S = 0.0f;
        float out_scale = 1.0f;
        const float score = fma(lane_mqk[h], args.scale, (float)m_lane);
        const float old_m = M;
        M = simd_max(max(M, score));
        const float ms = exp(old_m - M);
        const float vs = exp(score - M);
        S = S * ms + simd_sum(vs);
        weights[(iwg * 64u + head) * 32u + (uint)lane] = vs;

        if (iwg == 0u) {
            const float old_m2 = M;
            const float sink = (lane == 0) ? sinks[head] : (-FLT_MAX / 2);
            M = simd_max(max(M, sink));
            const float ms2 = exp(old_m2 - M);
            const float vs2 = exp(sink - M);
            S = S * ms2 + simd_sum(vs2);
            out_scale = ms2;
        }

        if (lane == 0) {
            stats_S[head * 32u + iwg] = S;
            stats_M[head * 32u + iwg] = M;
            if (iwg == 0u) sink_scale[head] = out_scale;
        }
    }
}

/* Phase 2: Grid = (8, 32, 1) = 256 TGs, threads = (32, nsg_p2, 1)
 * where nsg_p2 = (nwg+1)/2. Each half-warp (16 lanes) owns one split iwg and reads
 * 16 contiguous half4 columns once across 2 heads. */
kernel void kernel_dsv41_flash_attn_2p_v(
        constant ds4_metal_args_dsv41_fa_2p & args [[buffer(0)]],
        device const half4  * kv_f16   [[buffer(1)]],
        device const float  * scratch  [[buffer(2)]],
        device const float2 * rope_tab [[buffer(3)]],
        device       float4 * dst4     [[buffer(4)]],
        threadgroup  char   * shmem    [[threadgroup(0)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short C = 32;
    constexpr short DV4 = 128;

    const uint col_tile = tgpig.x;
    const uint h_base   = tgpig.y * 2u;
    if (col_tile >= 8u || h_base >= 64u) return;

    const uint lane  = (uint)tiisg;
    const uint col16 = lane & 15u;
    const uint sub   = lane >> 4u;
    const uint iwg   = (uint)sgitg * 2u + sub;
    const uint oc    = col_tile * 16u + col16;
    const uint nwg   = args.nwg;

    device const float * weights    = scratch;
    device const float * stats_S    = weights + 65536u;
    device const float * stats_M    = stats_S + 2048u;
    device const float * sink_scale = stats_M + 2048u;

    float4 lo0 = float4(0.0f);
    float4 lo1 = float4(0.0f);

    if (iwg < nwg) {
        const uint ic = iwg * (uint)C;
        device const half4 * pv = kv_f16 + (uint64_t)ic * DV4 + oc;
        device const float * w0 = weights + (iwg * 64u + h_base) * 32u;
        device const float * w1 = w0 + 32u;
        FOR_UNROLL (short cc = 0; cc < C; ++cc) {
            const float4 vf = (float4)pv[(uint)cc * DV4];
            lo0 += vf * float4(w0[cc]);
            lo1 += vf * float4(w1[cc]);
        }
        if (iwg == 0u) {
            lo0 *= sink_scale[h_base + 0u];
            lo1 *= sink_scale[h_base + 1u];
        }
    }

    threadgroup float4 * partial = (threadgroup float4 *)shmem;
    const uint head_stride = nwg * 17u;
    if (iwg < nwg) {
        partial[iwg * 17u + col16] = lo0;
        partial[head_stride + iwg * 17u + col16] = lo1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float rms_h[2];
    float rinv_h[2];
    FOR_UNROLL (uint h = 0u; h < 2u; ++h) {
        const uint head = h_base + h;
        const float rS = (lane < nwg) ? stats_S[head * 32u + lane] : 0.0f;
        const float rM = (lane < nwg) ? stats_M[head * 32u + lane] : (-FLT_MAX / 2);
        const float rmax = simd_max(rM);
        const float rms = exp(rM - rmax);
        const float sumS = simd_sum(rS * rms);
        rms_h[h] = rms;
        rinv_h[h] = (sumS == 0.0f) ? 0.0f : (1.0f / sumS);
    }

    for (uint idx = (uint)sgitg; idx < 32u; idx += args.nsg_p2) {
        const uint h = idx >> 4u;
        const uint c = idx & 15u;
        const uint head = h_base + h;
        const float4 materialized = (lane < nwg)
            ? partial[h * head_stride + lane * 17u + c] : float4(0.0f);
        const float4 reduced = simd_sum(materialized * rms_h[h]);
        if (lane == 0u) {
            const uint out_col = col_tile * 16u + c;
            const float4 t = reduced * rinv_h[h];
            float4 r = float4(ds4_bf16_round(t.x), ds4_bf16_round(t.y),
                              ds4_bf16_round(t.z), ds4_bf16_round(t.w));
            if (out_col >= 112u) {
                const uint p0 = 2u * (out_col - 112u);
                const float2 c0 = rope_tab[p0];
                const float2 c1 = rope_tab[p0 + 1u];
                const float s0 = -c0.y, s1 = -c1.y;
                const float re0 = r.x, im0 = r.y, re1 = r.z, im1 = r.w;
                r.x = ds4_bf16_round(fma(re0, c0.x, -(im0 * s0)));
                r.y = ds4_bf16_round(fma(im0, c0.x, re0 * s0));
                r.z = ds4_bf16_round(fma(re1, c1.x, -(im1 * s1)));
                r.w = ds4_bf16_round(fma(im1, c1.x, re1 * s1));
            }
            dst4[head * DV4 + out_col] = r;
        }
    }
}

struct ds4_metal_args_dsv41_fa_rows_2p {
    uint  start;
    uint  previous;
    uint  ratio;
    uint  row_offset;
    uint  chunk_rows;
    uint  n_head;
    uint  top_k;
    uint  nwg_max;
    uint  nsg_p2;
    float scale;
};

/* Batched 2-Phase Exact Attention Phase 1 (QK + online per-split softmax) for short_prefill_exact:
 * Zero barriers, zero shmem, skips empty splits (ic >= n_keys_t) and matches
 * kernel_dsv41_flash_attn_vec_exact_rows_h4 bit-for-bit. */
kernel void kernel_dsv41_fa_rows_2p_qk(
        constant ds4_metal_args_dsv41_fa_rows_2p & args [[buffer(0)]],
        device const float4  * q           [[buffer(1)]],
        device const float4  * raw_prefill [[buffer(2)]],
        device const float4  * comp_cache  [[buffer(3)]],
        device const int32_t * sel_comp    [[buffer(4)]],
        device const float   * sinks       [[buffer(5)]],
        device       float   * scratch     [[buffer(6)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NW = 32;
    constexpr short C = 32;
    constexpr short DK4 = 128;

    const uint iwg = tgpig.x;
    const uint hg  = tgpig.y;
    const uint local_row = tgpig.z;
    if (iwg >= args.nwg_max || hg >= 8u || local_row >= args.chunk_rows) return;

    const uint row = args.row_offset + local_row;
    const uint pos = args.start + row;
    const uint n_raw = min(pos + 1u, 128u);
    const uint raw_base = args.previous + row + 1u - n_raw;
    const uint n_comp_t = args.ratio ? ((pos + 1u) / args.ratio) : 0u;
    const uint attended_t = min(n_comp_t, args.top_k);
    const uint n_keys_t = n_raw + attended_t;

    const uint h_base = hg * 8u + (uint)sgitg * 4u;
    const short lane = (short)tiisg;
    const uint ic = iwg * (uint)C;

    const uint64_t w_base = (uint64_t)args.chunk_rows * args.nwg_max * 2048ull;
    const uint64_t s_base = w_base;
    const uint64_t m_base = s_base + (uint64_t)args.chunk_rows * 2048ull;
    const uint64_t k_base = m_base + (uint64_t)args.chunk_rows * 2048ull;
    device float * weights    = scratch;
    device float * stats_S    = scratch + s_base;
    device float * stats_M    = scratch + m_base;
    device float * sink_scale = scratch + k_base;

    if (ic >= n_keys_t) {
        if (lane == 0) {
            FOR_UNROLL (short h = 0; h < 4; ++h) {
                const uint head = h_base + (uint)h;
                const uint64_t st_idx = (uint64_t)local_row * 2048ull + (uint64_t)head * 32ull + iwg;
                stats_S[st_idx] = 0.0f;
                stats_M[st_idx] = -FLT_MAX / 2;
            }
        }
        return;
    }

    half4 qr[4][4];
    FOR_UNROLL (short h = 0; h < 4; ++h) {
        device const float4 * q4 = q + ((uint64_t)row * args.n_head + (h_base + (uint)h)) * DK4;
        FOR_UNROLL (short ii = 0; ii < 4; ++ii) {
            qr[h][ii] = (half4)q4[(uint)lane + (uint)ii * (uint)NW];
        }
    }

    device const int32_t * sel_row = sel_comp + (uint64_t)row * args.top_k;
    const uint my_key = ic + (uint)lane;
    int my_src = INT_MIN;
    if (my_key < n_raw) {
        my_src = ~(int)(raw_base + my_key);
    } else if (my_key < n_keys_t) {
        my_src = sel_row[my_key - n_raw];
    }

    float lane_mqk[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (short cc = 0; cc < C; cc += 2) {
        const int src0 = simd_broadcast(my_src, (ushort)(cc + 0));
        const int src1 = simd_broadcast(my_src, (ushort)(cc + 1));
        float mqk0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        float mqk1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        if (src0 != INT_MIN) {
            device const float4 * krow0 = (src0 < 0)
                ? (raw_prefill + (uint64_t)(~src0) * DK4)
                : (comp_cache + (uint64_t)src0 * DK4);
            FOR_UNROLL (short ii = 0; ii < 4; ++ii) {
                const float4 kv = (float4)(half4)krow0[(uint)lane + (uint)ii * (uint)NW];
                FOR_UNROLL (short h = 0; h < 4; ++h) {
                    mqk0[h] += dot(kv, (float4)qr[h][ii]);
                }
            }
        }
        if (src1 != INT_MIN) {
            device const float4 * krow1 = (src1 < 0)
                ? (raw_prefill + (uint64_t)(~src1) * DK4)
                : (comp_cache + (uint64_t)src1 * DK4);
            FOR_UNROLL (short ii = 0; ii < 4; ++ii) {
                const float4 kv = (float4)(half4)krow1[(uint)lane + (uint)ii * (uint)NW];
                FOR_UNROLL (short h = 0; h < 4; ++h) {
                    mqk1[h] += dot(kv, (float4)qr[h][ii]);
                }
            }
        }
        FOR_UNROLL (short h = 0; h < 4; ++h) {
            const float r0 = simd_sum(mqk0[h]);
            const float r1 = simd_sum(mqk1[h]);
            if (lane == cc + 0) lane_mqk[h] = r0;
            else if (lane == cc + 1) lane_mqk[h] = r1;
        }
    }

    const half m_lane = (my_key < n_keys_t) ? (half)0.0h : (half)(-MAXHALF);
    FOR_UNROLL (short h = 0; h < 4; ++h) {
        const uint head = h_base + (uint)h;
        float M = -FLT_MAX / 2;
        float S = 0.0f;
        float out_scale = 1.0f;
        const float score = fma(lane_mqk[h], args.scale, (float)m_lane);
        const float old_m = M;
        M = simd_max(max(M, score));
        const float ms = exp(old_m - M);
        const float vs = exp(score - M);
        S = S * ms + simd_sum(vs);
        const uint64_t w_idx = ((uint64_t)local_row * args.nwg_max + iwg) * 2048ull +
                               (uint64_t)head * 32ull + (uint)lane;
        weights[w_idx] = vs;

        if (iwg == 0u) {
            const float old_m2 = M;
            const float sink = (lane == 0) ? sinks[head] : (-FLT_MAX / 2);
            M = simd_max(max(M, sink));
            const float ms2 = exp(old_m2 - M);
            const float vs2 = exp(sink - M);
            S = S * ms2 + simd_sum(vs2);
            out_scale = ms2;
        }
        if (lane == 0) {
            const uint64_t st_idx = (uint64_t)local_row * 2048ull + (uint64_t)head * 32ull + iwg;
            stats_S[st_idx] = S;
            stats_M[st_idx] = M;
            if (iwg == 0u) sink_scale[(uint64_t)local_row * 64ull + head] = out_scale;
        }
    }
}

/* Batched 2-Phase Exact Attention Phase 2 (V accumulation + split reduction):
 * Grid = (8, 32, chunk_rows), threads = (32, nsg_p2, 1), ONLY 2 barriers total (vs 128)
 * and ~2.7 KB shmem (vs 15.9 KB), matching exact_rows_h4 bit-for-bit. */
kernel void kernel_dsv41_fa_rows_2p_v(
        constant ds4_metal_args_dsv41_fa_rows_2p & args [[buffer(0)]],
        device const float4  * raw_prefill [[buffer(1)]],
        device const float4  * comp_cache  [[buffer(2)]],
        device const int32_t * sel_comp    [[buffer(3)]],
        device const float   * scratch     [[buffer(4)]],
        device       float4  * dst         [[buffer(5)]],
        threadgroup  char    * shmem       [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short C = 32;
    constexpr short DK4 = 128;

    const uint col_tile = tgpig.x;
    const uint h_base   = tgpig.y * 2u;
    const uint local_row = tgpig.z;
    if (col_tile >= 8u || h_base >= 64u || local_row >= args.chunk_rows) return;

    const uint row = args.row_offset + local_row;
    const uint pos = args.start + row;
    const uint n_raw = min(pos + 1u, 128u);
    const uint raw_base = args.previous + row + 1u - n_raw;
    const uint n_comp_t = args.ratio ? ((pos + 1u) / args.ratio) : 0u;
    const uint attended_t = min(n_comp_t, args.top_k);
    const uint n_keys_t = n_raw + attended_t;
    device const int32_t * sel_row = sel_comp + (uint64_t)row * args.top_k;

    const uint lane  = (uint)tiisg;
    const uint col16 = lane & 15u;
    const uint sub   = lane >> 4u;
    const uint iwg   = (uint)sgitg * 2u + sub;
    const uint oc    = col_tile * 16u + col16;
    const uint nwg   = args.nwg_max;

    const uint64_t s_base = (uint64_t)args.chunk_rows * nwg * 2048ull;
    const uint64_t m_base = s_base + (uint64_t)args.chunk_rows * 2048ull;
    const uint64_t k_base = m_base + (uint64_t)args.chunk_rows * 2048ull;
    device const float * weights    = scratch;
    device const float * stats_S    = scratch + s_base;
    device const float * stats_M    = scratch + m_base;
    device const float * sink_scale = scratch + k_base;

    float4 lo0 = float4(0.0f);
    float4 lo1 = float4(0.0f);

    if (iwg < nwg) {
        const uint ic = iwg * (uint)C;
        if (ic < n_keys_t) {
            const uint lim = min((uint)C, n_keys_t - ic);
            device const float * w0 = weights + ((uint64_t)local_row * nwg + iwg) * 2048ull + (uint64_t)h_base * 32ull;
            device const float * w1 = w0 + 32u;
            for (uint cc = 0u; cc < lim; ++cc) {
                const uint key_idx = ic + cc;
                device const float4 * vrow = (key_idx < n_raw)
                    ? (raw_prefill + (uint64_t)(raw_base + key_idx) * DK4)
                    : (comp_cache + (uint64_t)sel_row[key_idx - n_raw] * DK4);
                const float4 vv = float4((half4)vrow[oc]);
                lo0 += vv * float4(w0[cc]);
                lo1 += vv * float4(w1[cc]);
            }
            if (iwg == 0u) {
                lo0 *= sink_scale[(uint64_t)local_row * 64ull + h_base + 0u];
                lo1 *= sink_scale[(uint64_t)local_row * 64ull + h_base + 1u];
            }
        }
    }

    threadgroup float4 * partial = (threadgroup float4 *)shmem;

    float rms_h[2];
    float rinv_h[2];
    FOR_UNROLL (uint h = 0u; h < 2u; ++h) {
        const uint head = h_base + h;
        const uint64_t st_base = (uint64_t)local_row * 2048ull + (uint64_t)head * 32ull;
        const float rS = (lane < nwg) ? stats_S[st_base + lane] : 0.0f;
        const float rM = (lane < nwg) ? stats_M[st_base + lane] : (-FLT_MAX / 2);
        const float rmax = simd_max(rM);
        const float rms = exp(rM - rmax);
        const float sumS = simd_sum(rS * rms);
        rms_h[h] = rms;
        rinv_h[h] = (sumS == 0.0f) ? 0.0f : (1.0f / sumS);
    }

    FOR_UNROLL (uint h = 0u; h < 2u; ++h) {
        if (iwg < nwg) {
            partial[iwg * 17u + col16] = (h == 0u) ? lo0 : lo1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint head = h_base + h;
        const float rms = rms_h[h];
        const float rinv = rinv_h[h];
        device float4 * dst4 = dst + ((uint64_t)row * args.n_head + head) * DK4;

        for (uint c = (uint)sgitg; c < 16u; c += args.nsg_p2) {
            const float4 materialized = (lane < nwg) ? partial[lane * 17u + c] : float4(0.0f);
            const float4 reduced = simd_sum(materialized * rms);
            if (lane == 0u) {
                dst4[col_tile * 16u + c] = reduced * rinv;
            }
        }

        if (h == 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
