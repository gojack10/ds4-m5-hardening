// DS4 Metal matvec kernels used by generation.

constant short FC_mul_mv_nsg   [[function_constant(FC_MUL_MV + 0)]];
constant short FC_mul_mv_nxpsg [[function_constant(FC_MUL_MV + 1)]];

// Round to the nearest bfloat16 value in f32 storage (DeepSeek V4.1 keeps its
// activations at bf16 precision between operators).
static inline float ds4_bf16_round(float v) {
    uint bits = as_type<uint>(v);
    if ((bits & 0x7f800000u) != 0x7f800000u) bits += 0x7fffu + ((bits >> 16u) & 1u);
    return as_type<float>(bits & 0xffff0000u);
}
static inline float4 ds4_bf16_round(float4 v) {
    uint4 bits = as_type<uint4>(v);
    const bool4 finite = (bits & 0x7f800000u) != 0x7f800000u;
    bits += select(uint4(0), uint4(0x7fffu) + ((bits >> 16u) & 1u), finite);
    return as_type<float4>(bits & 0xffff0000u);
}

struct ds4_metal_args_mul_mv {
    int ne00;
    int ne01;
    int ne02;
    ulong nb00;
    ulong nb01;
    ulong nb02;
    ulong nb03;
    int ne10;
    int ne11;
    int ne12;
    ulong nb10;
    ulong nb11;
    ulong nb12;
    ulong nb13;
    int ne0;
    int ne1;
    int nr0;
    short r2;
    short r3;
};

struct ds4_metal_args_compressor_pair_store {
    uint32_t width;
    uint32_t ratio;
    uint32_t pos;
    uint32_t ape_type;
};

struct ds4_metal_args_mul_mm {
    int32_t ne00;
    int32_t ne02;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t ne12;
    uint64_t nb10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    int32_t ne0;
    int32_t ne1;
    int16_t r2;
    int16_t r3;
};

struct ds4_metal_args_mul_mv_ext {
    int32_t ne00;
    int32_t ne01;
    int32_t ne02;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t ne10;
    int32_t ne11;
    int32_t ne12;
    uint64_t nb10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    int32_t ne0;
    int32_t ne1;
    int16_t r2;
    int16_t r3;
};

template<short NR0, bool ROUND = false>
static inline void helper_mv_reduce_and_write(
        device float * dst_f32,
        float sumf[NR0],
        const int r0,
        const int ne01,
        ushort tiisg,
        ushort sgitg,
        threadgroup char * shmem) {
    constexpr short NW = N_SIMDWIDTH;

    threadgroup float * shmem_f32[NR0];

    for (short row = 0; row < NR0; ++row) {
        shmem_f32[row] = (threadgroup float *) shmem + NW*row;

        if (sgitg == 0) {
            shmem_f32[row][tiisg] = 0.0f;
        }

        sumf[row] = simd_sum(sumf[row]);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short row = 0; row < NR0; ++row) {
        if (tiisg == 0) {
            shmem_f32[row][sgitg] = sumf[row];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short row = 0; row < NR0 && r0 + row < ne01; ++row) {
        float tot = simd_sum(shmem_f32[row][tiisg]);

        if (tiisg == 0 && sgitg == 0) {
            dst_f32[r0 + row] = ROUND ? ds4_bf16_round(tot) : tot;
        }
    }
}

// Q8's single-use reduction keeps the same two simd_sum stages and the
// same positive-zero lanes as helper_mv_reduce_and_write. Each SIMD group
// publishes only its own partial; padding is supplied in registers instead
// of clearing shared memory before a separate barrier. Only group 0 needs
// the final reduction. No caller may reuse this scratch before another
// threadgroup barrier: the other groups can finish before group 0 reads it.
template<short NR0>
static inline void helper_q8_mv_reduce_and_write(
        device float * dst_f32,
        float sumf[NR0],
        const int r0,
        const int ne01,
        ushort tiisg,
        ushort sgitg,
        threadgroup char * shmem) {
    constexpr short NW = N_SIMDWIDTH;
    const short NSG = FC_mul_mv_nsg;
    threadgroup float * partials = (threadgroup float *) shmem;

    for (short row = 0; row < NR0; ++row) {
        sumf[row] = simd_sum(sumf[row]);
        if (NSG > 1 && tiisg == 0) {
            partials[NW*row + sgitg] = sumf[row];
        }
    }

    if (NSG > 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sgitg == 0) {
        for (short row = 0; row < NR0 && r0 + row < ne01; ++row) {
            // Preserve the second reduction even for NSG=1, including its
            // positive-zero padding rather than directly storing sumf.
            float value = 0.0f;
            if (NSG == 1) {
                if (tiisg == 0) value = sumf[row];
            } else if (tiisg < NSG) {
                value = partials[NW*row + tiisg];
            }
            const float tot = simd_sum(value);
            if (tiisg == 0) dst_f32[r0 + row] = tot;
        }
    }
}

template<short NR0, typename args_t>
void kernel_mul_mv_q8_0_f32_plain_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;

    const int nb = args.ne00/QK8_0;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const float * y = (device const float *) (src1 + offset1);

    device const block_q8_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;

        ax[row] = (device const block_q8_0 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NQ);
    const short il = tiisg%(NW/NQ);

    const int ib0 = sgitg*NQ + ix;

    float yl[NQ];

    device const float * yb = y + ib0*QK8_0 + il*NQ;

    for (int ib = ib0; ib < nb; ib += NSG*NQ) {
        // Packed activation loads also permit scalar-aligned tensor views.
        const float4 y0 = float4(((device const packed_float4 *)yb)[0]);
        const float4 y1 = float4(((device const packed_float4 *)yb)[1]);
        FOR_UNROLL (short i = 0; i < 4; ++i) {
            yl[i] = y0[i];
            yl[i + 4] = y1[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const int8_t * qs = ax[row][ib].qs + il*NQ;

            float sumq = 0.f;
            // Preserve the reference eight-term loop. Pairing quants as
            // char2 changes Metal fast-math code generation and rounding;
            // small projection errors can amplify through recurrent decode.
            // The full GEMV oracle pins this arithmetic, not just reduction.
            FOR_UNROLL (short i = 0; i < NQ; ++i) {
                sumq += qs[i] * yl[i];
            }

            sumf[row] += sumq*ax[row][ib].d;
        }

        yb += NSG*NQ*QK8_0;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_q8_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);
}

// Rope folded into a matvec: the last 64 columns of every `width`-wide head
// rotate at position `start` (ROPE_IN on the activation as it loads, after
// rounding it to bf16; ROPE_OUT on the bf16 outputs before they store).
struct ds4_metal_args_mv_rope {
    uint  width;
    uint  start;
    uint  inverse;
    float frequencies[32];
};

template<short NR0>
static inline void helper_mv_reduce_and_write_rope(
        device float * dst_f32,
        float sumf[NR0],
        const int r0,
        const int ne01,
        ushort tiisg,
        ushort sgitg,
        threadgroup char * shmem,
        constant ds4_metal_args_mv_rope & rope) {
    static_assert(NR0 % 2 == 0, "rope pairs are adjacent output rows");
    constexpr short NW = N_SIMDWIDTH;

    threadgroup float * shmem_f32[NR0];

    for (short row = 0; row < NR0; ++row) {
        shmem_f32[row] = (threadgroup float *) shmem + NW*row;

        if (sgitg == 0) {
            shmem_f32[row][tiisg] = 0.0f;
        }

        sumf[row] = simd_sum(sumf[row]);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short row = 0; row < NR0; ++row) {
        if (tiisg == 0) {
            shmem_f32[row][sgitg] = sumf[row];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot[NR0];
    for (short row = 0; row < NR0; ++row) {
        tot[row] = ds4_bf16_round(simd_sum(shmem_f32[row][tiisg]));
    }

    if (tiisg == 0 && sgitg == 0) {
        for (short p = 0; p < NR0 && r0 + p + 1 < ne01; p += 2) {
            const uint col = (uint)(r0 + p) % rope.width;
            if (col >= rope.width - 64u) {
                const float theta = float(rope.start) * rope.frequencies[(col - (rope.width - 64u)) >> 1u];
                const float c = precise::cos(theta);
                const float s = rope.inverse ? -precise::sin(theta) : precise::sin(theta);
                const float re = tot[p], im = tot[p + 1];
                dst_f32[r0 + p] = ds4_bf16_round(fma(re, c, -(im * s)));
                dst_f32[r0 + p + 1] = ds4_bf16_round(fma(im, c, re * s));
            } else {
                dst_f32[r0 + p] = tot[p];
                dst_f32[r0 + p + 1] = tot[p + 1];
            }
        }
    }
}

// The HC expand (kernel_dsv4_hc_expand4, one token, four streams) applied to
// each bf16 output as it is written: the row joins `add` when has_add and
// spreads into the streams with the same per-stream accumulation order.
struct ds4_metal_args_mv_hc_expand4 {
    uint n_embd;
    uint has_add;
    uint split_stride;   /* floats between the rows' post/comb weights */
};

template<short NR0>
static inline void helper_mv_reduce_and_write_hc_expand4(
        device float * dst_f32,
        float sumf[NR0],
        const int r0,
        const int ne01,
        ushort tiisg,
        ushort sgitg,
        threadgroup char * shmem,
        constant ds4_metal_args_mv_hc_expand4 & hc,
        device const float * add,
        device const float * residual,
        device const float * post,
        device const float * comb) {
    constexpr short NW = N_SIMDWIDTH;

    threadgroup float * shmem_f32[NR0];

    for (short row = 0; row < NR0; ++row) {
        shmem_f32[row] = (threadgroup float *) shmem + NW*row;

        if (sgitg == 0) {
            shmem_f32[row][tiisg] = 0.0f;
        }

        sumf[row] = simd_sum(sumf[row]);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short row = 0; row < NR0; ++row) {
        if (tiisg == 0) {
            shmem_f32[row][sgitg] = sumf[row];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short row = 0; row < NR0 && r0 + row < ne01; ++row) {
        float block_v = ds4_bf16_round(simd_sum(shmem_f32[row][tiisg]));

        if (tiisg == 0 && sgitg == 0) {
            const int d = r0 + row;
            if (hc.has_add) {
                block_v += add[d];
                block_v = ds4_bf16_round(block_v);
            }
            const float r0v = residual[d];
            const float r1v = residual[d + hc.n_embd];
            const float r2v = residual[d + 2*hc.n_embd];
            const float r3v = residual[d + 3*hc.n_embd];

            for (int dst_hc = 0; dst_hc < 4; ++dst_hc) {
                float acc = block_v * post[dst_hc];

                acc += comb[dst_hc + 0*4] * r0v;
                acc += comb[dst_hc + 1*4] * r1v;
                acc += comb[dst_hc + 2*4] * r2v;
                acc += comb[dst_hc + 3*4] * r3v;

                dst_f32[d + dst_hc*hc.n_embd] = ds4_bf16_round(acc);
            }
        }
    }
}

template<short NR0, typename args_t, bool ROUND = false, bool ROUND_IN = false,
         bool ROPE_IN = false, bool ROPE_OUT = false, bool HC_OUT = false>
void kernel_mul_mv_q8_0_f32_rope_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg,
        constant ds4_metal_args_mv_rope * rope,
        constant ds4_metal_args_mv_hc_expand4 * hc = nullptr,
        device const float * hc_add = nullptr,
        device const float * hc_residual = nullptr,
        device const float * hc_post = nullptr,
        device const float * hc_comb = nullptr) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;

    const int nb = args.ne00/QK8_0;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const float * y = (device const float *) (src1 + offset1);

    device const block_q8_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;

        ax[row] = (device const block_q8_0 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NQ);
    const short il = tiisg%(NW/NQ);

    const int ib0 = sgitg*NQ + ix;

    float yl[NQ];

    device const float * yb = y + ib0*QK8_0 + il*NQ;

    for (int ib = ib0; ib < nb; ib += NSG*NQ) {
        if (!ROPE_IN) {
            float4 yl0 = float4(*(device const packed_float4 *)(yb + 0));
            float4 yl1 = float4(*(device const packed_float4 *)(yb + 4));
            if (ROUND_IN) {
                yl0 = float4(ds4_bf16_round(yl0.x), ds4_bf16_round(yl0.y),
                             ds4_bf16_round(yl0.z), ds4_bf16_round(yl0.w));
                yl1 = float4(ds4_bf16_round(yl1.x), ds4_bf16_round(yl1.y),
                             ds4_bf16_round(yl1.z), ds4_bf16_round(yl1.w));
            }
            FOR_UNROLL (short row = 0; row < NR0; row++) {
                device const int8_t * qs = ax[row][ib].qs + il*NQ;
                const packed_char4 qa = *(device const packed_char4 *)(qs + 0);
                const packed_char4 qb = *(device const packed_char4 *)(qs + 4);

                float sumq = 0.f;
                sumq += qa.x * yl0.x; sumq += qa.y * yl0.y; sumq += qa.z * yl0.z; sumq += qa.w * yl0.w;
                sumq += qb.x * yl1.x; sumq += qb.y * yl1.y; sumq += qb.z * yl1.z; sumq += qb.w * yl1.w;

                sumf[row] += sumq*ax[row][ib].d;
            }
        } else {
            for (short i = 0; i < NQ; ++i) {
                yl[i] = ROUND_IN ? ds4_bf16_round(yb[i]) : yb[i];
            }

            const uint col = (uint)(ib*QK8_0 + il*NQ) % rope->width;
            if (col >= rope->width - 64u) {
                const uint pair0 = (col - (rope->width - 64u)) >> 1u;
                FOR_UNROLL (short p = 0; p < NQ/2; ++p) {
                    const float theta = float(rope->start) * rope->frequencies[pair0 + p];
                    float c;
                    const float sn = precise::sincos(theta, c);
                    const float s = rope->inverse ? -sn : sn;
                    const float re = yl[2*p], im = yl[2*p + 1];
                    yl[2*p] = ds4_bf16_round(fma(re, c, -(im * s)));
                    yl[2*p + 1] = ds4_bf16_round(fma(im, c, re * s));
                }
            }

            for (short row = 0; row < NR0; row++) {
                device const int8_t * qs = ax[row][ib].qs + il*NQ;

                float sumq = 0.f;
                FOR_UNROLL (short i = 0; i < NQ; ++i) {
                    sumq += qs[i] * yl[i];
                }

                sumf[row] += sumq*ax[row][ib].d;
            }
        }

        yb += NSG*NQ*QK8_0;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    if (HC_OUT) {
        helper_mv_reduce_and_write_hc_expand4<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem,
                                                   *hc, hc_add, hc_residual, hc_post, hc_comb);
    } else if (ROPE_OUT) {
        helper_mv_reduce_and_write_rope<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem, *rope);
    } else {
        helper_mv_reduce_and_write<NR0, ROUND>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);
    }
}

template<short NR0, typename args_t, bool ROUND = false, bool ROUND_IN = false>
void kernel_mul_mv_q8_0_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    kernel_mul_mv_q8_0_f32_rope_impl<NR0, args_t, ROUND, ROUND_IN>(
        args, src0, src1, dst, shmem, tgpig, tiisg, sgitg, (constant ds4_metal_args_mv_rope *)nullptr);
}

/* Short V4.1 Q8 projections have only five or nine eight-block K tiles.
 * Map a whole output row to one physical SIMD group while retaining the four
 * logical accumulators and both reductions of the NSG=4 reference kernel.
 * All physical groups then execute the last K tile, without a cross-group
 * barrier. */
template<short NB, bool ROUND_IN>
static inline float2 ds4_q8_short_value2(
        constant ds4_metal_args_mul_mv &args,
        device const char *weights, device const char *input,
        uint row0, ushort lane) {
    device const block_q8_0 *w0 = (device const block_q8_0 *)(weights + (uint64_t)row0 * args.nb01);
    device const block_q8_0 *w1 = (device const block_q8_0 *)(weights + (uint64_t)(row0 + 1u) * args.nb01);
    device const float *x = (device const float *)input;
    const short ix = lane / 4, il = lane % 4;
    float p0[4] = {0.f, 0.f, 0.f, 0.f};
    float p1[4] = {0.f, 0.f, 0.f, 0.f};
    FOR_UNROLL (short tile = 0; tile < NB / 8; ++tile) {
        const short ib = tile * 8 + ix;
        const uint x_off = (uint)(ib * 32 + il * 8);
        float4 yl0 = *(device const float4 *)(x + x_off);
        float4 yl1 = *(device const float4 *)(x + x_off + 4u);
        if (ROUND_IN) {
            yl0 = float4(ds4_bf16_round(yl0.x), ds4_bf16_round(yl0.y),
                         ds4_bf16_round(yl0.z), ds4_bf16_round(yl0.w));
            yl1 = float4(ds4_bf16_round(yl1.x), ds4_bf16_round(yl1.y),
                         ds4_bf16_round(yl1.z), ds4_bf16_round(yl1.w));
        }
        const packed_char4 q0a = *(device const packed_char4 *)(w0[ib].qs + il * 8);
        const packed_char4 q0b = *(device const packed_char4 *)(w0[ib].qs + il * 8 + 4);
        const half d0 = w0[ib].d;
        const packed_char4 q1a = *(device const packed_char4 *)(w1[ib].qs + il * 8);
        const packed_char4 q1b = *(device const packed_char4 *)(w1[ib].qs + il * 8 + 4);
        const half d1 = w1[ib].d;
        float s0 = 0.f;
        s0 += q0a.x * yl0.x; s0 += q0a.y * yl0.y; s0 += q0a.z * yl0.z; s0 += q0a.w * yl0.w;
        s0 += q0b.x * yl1.x; s0 += q0b.y * yl1.y; s0 += q0b.z * yl1.z; s0 += q0b.w * yl1.w;
        p0[tile % 4] += s0 * d0;
        float s1 = 0.f;
        s1 += q1a.x * yl0.x; s1 += q1a.y * yl0.y; s1 += q1a.z * yl0.z; s1 += q1a.w * yl0.w;
        s1 += q1b.x * yl1.x; s1 += q1b.y * yl1.y; s1 += q1b.z * yl1.z; s1 += q1b.w * yl1.w;
        p1[tile % 4] += s1 * d1;
    }
    FOR_UNROLL (short i = 0; i < 4; ++i) {
        p0[i] = simd_sum(p0[i]);
        p1[i] = simd_sum(p1[i]);
    }
    const float v0 = simd_sum(lane < 4 ? p0[lane] : 0.f);
    const float v1 = simd_sum(lane < 4 ? p1[lane] : 0.f);
    return float2(ds4_bf16_round(v0), ds4_bf16_round(v1));
}

/* Barrier-free 2-row-per-simdgroup Q8_0 helper for larger K-block counts (NB multiple of 32):
 * retains the exact 4 logical NSG=4 partial accumulators and two-stage simd_sum reduction. */
template<short NB, bool ROUND_IN, bool ROUND_OUT>
static inline float2 ds4_q8_wide_value2(
        uint64_t nb01,
        device const char *weights, device const char *input,
        uint row0, ushort lane) {
    device const block_q8_0 *w0 = (device const block_q8_0 *)(weights + (uint64_t)row0 * nb01);
    device const block_q8_0 *w1 = (device const block_q8_0 *)(weights + (uint64_t)(row0 + 1u) * nb01);
    device const float *x = (device const float *)input;
    const short ix = lane / 4, il = lane % 4;
    float p0[4] = {0.f, 0.f, 0.f, 0.f};
    float p1[4] = {0.f, 0.f, 0.f, 0.f};
    for (short k = 0; k < NB / 32; ++k) {
        FOR_UNROLL (short s = 0; s < 4; ++s) {
            const short ib = (k * 4 + s) * 8 + ix;
            const uint x_off = (uint)(ib * 32 + il * 8);
            float4 yl0 = float4(*(device const packed_float4 *)(x + x_off));
            float4 yl1 = float4(*(device const packed_float4 *)(x + x_off + 4u));
            if (ROUND_IN) {
                yl0 = float4(ds4_bf16_round(yl0.x), ds4_bf16_round(yl0.y),
                             ds4_bf16_round(yl0.z), ds4_bf16_round(yl0.w));
                yl1 = float4(ds4_bf16_round(yl1.x), ds4_bf16_round(yl1.y),
                             ds4_bf16_round(yl1.z), ds4_bf16_round(yl1.w));
            }
            const packed_char4 q0a = *(device const packed_char4 *)(w0[ib].qs + il * 8);
            const packed_char4 q0b = *(device const packed_char4 *)(w0[ib].qs + il * 8 + 4);
            const half d0 = w0[ib].d;
            const packed_char4 q1a = *(device const packed_char4 *)(w1[ib].qs + il * 8);
            const packed_char4 q1b = *(device const packed_char4 *)(w1[ib].qs + il * 8 + 4);
            const half d1 = w1[ib].d;
            float s0 = 0.f;
            s0 += q0a.x * yl0.x; s0 += q0a.y * yl0.y; s0 += q0a.z * yl0.z; s0 += q0a.w * yl0.w;
            s0 += q0b.x * yl1.x; s0 += q0b.y * yl1.y; s0 += q0b.z * yl1.z; s0 += q0b.w * yl1.w;
            p0[s] += s0 * d0;
            float s1 = 0.f;
            s1 += q1a.x * yl0.x; s1 += q1a.y * yl0.y; s1 += q1a.z * yl0.z; s1 += q1a.w * yl0.w;
            s1 += q1b.x * yl1.x; s1 += q1b.y * yl1.y; s1 += q1b.z * yl1.z; s1 += q1b.w * yl1.w;
            p1[s] += s1 * d1;
        }
    }
    FOR_UNROLL (short i = 0; i < 4; ++i) {
        p0[i] = simd_sum(p0[i]);
        p1[i] = simd_sum(p1[i]);
    }
    const float v0 = simd_sum(lane < 4 ? p0[lane] : 0.f);
    const float v1 = simd_sum(lane < 4 ? p1[lane] : 0.f);
    return ROUND_OUT ? float2(ds4_bf16_round(v0), ds4_bf16_round(v1)) : float2(v0, v1);
}

template<short NB, bool ROUND_IN>
static inline float ds4_q8_short_value(
        constant ds4_metal_args_mul_mv &args,
        device const char *weights, device const char *input,
        uint3 group, ushort lane, ushort simd) {
    const uint row = group.x * 4u + simd;
    device const block_q8_0 *w = (device const block_q8_0 *)(weights + row * args.nb01);
    device const float *x = (device const float *)input;
    const short ix = lane / 4, il = lane % 4;
    float partial[4] = {0.f, 0.f, 0.f, 0.f};
    FOR_UNROLL (short tile = 0; tile < NB / 8; ++tile) {
        const short ib = tile * 8 + ix;
        const uint x_off = (uint)(ib * 32 + il * 8);
        float4 yl0 = float4(*(device const packed_float4 *)(x + x_off));
        float4 yl1 = float4(*(device const packed_float4 *)(x + x_off + 4u));
        if (ROUND_IN) {
            yl0 = float4(ds4_bf16_round(yl0.x), ds4_bf16_round(yl0.y),
                         ds4_bf16_round(yl0.z), ds4_bf16_round(yl0.w));
            yl1 = float4(ds4_bf16_round(yl1.x), ds4_bf16_round(yl1.y),
                         ds4_bf16_round(yl1.z), ds4_bf16_round(yl1.w));
        }
        const packed_char4 qa = *(device const packed_char4 *)(w[ib].qs + il * 8);
        const packed_char4 qb = *(device const packed_char4 *)(w[ib].qs + il * 8 + 4);
        float sumq = 0.f;
        sumq += qa.x * yl0.x; sumq += qa.y * yl0.y; sumq += qa.z * yl0.z; sumq += qa.w * yl0.w;
        sumq += qb.x * yl1.x; sumq += qb.y * yl1.y; sumq += qb.z * yl1.z; sumq += qb.w * yl1.w;
        partial[tile % 4] += sumq * w[ib].d;
    }
    FOR_UNROLL (short i = 0; i < 4; ++i) partial[i] = simd_sum(partial[i]);
    const float slot = lane < 4 ? partial[lane] : 0.f;
    const float value = simd_sum(slot);
    return ds4_bf16_round(value);
}

// One simdgroup group per activation row, each running the single-row
// kernel's walk over the same weight blocks: every row's result matches the
// one-row kernel, and the rows share the weight loads through the cache.
template<short NR0, bool ROUND = false>
static inline void helper_mv_reduce_and_write_rows(
        device float * dst_f32,
        float sumf[NR0],
        const int r0,
        const int ne01,
        ushort tiisg,
        ushort sg,
        short r1,
        threadgroup char * shmem) {
    constexpr short NW = N_SIMDWIDTH;

    threadgroup float * shmem_f32[NR0];

    for (short row = 0; row < NR0; ++row) {
        shmem_f32[row] = (threadgroup float *) shmem + NW*(r1*NR0 + row);

        if (sg == 0) {
            shmem_f32[row][tiisg] = 0.0f;
        }

        sumf[row] = simd_sum(sumf[row]);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short row = 0; row < NR0; ++row) {
        if (tiisg == 0) {
            shmem_f32[row][sg] = sumf[row];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short row = 0; row < NR0 && r0 + row < ne01; ++row) {
        float tot = simd_sum(shmem_f32[row][tiisg]);

        if (tiisg == 0 && sg == 0) {
            dst_f32[r0 + row] = ROUND ? ds4_bf16_round(tot) : tot;
        }
    }
}

// A few rows side by side: one simdgroup group per row in the threadgroup,
// each with the single-row K walk and reduction.
template<short NR0, typename args_t, bool ROUND = false, bool ROUND_IN = false>
void kernel_mul_mv_q8_0_f32_rows_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;

    const int nb = args.ne00/QK8_0;

    const int r0 = tgpig.x*NR0;
    const int r1 = sgitg/NSG;
    const ushort sg = sgitg%NSG;
    const int im = tgpig.z;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const float * y = (device const float *) (src1 + offset1);

    device const block_q8_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;

        ax[row] = (device const block_q8_0 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NQ);
    const short il = tiisg%(NW/NQ);

    const int ib0 = sg*NQ + ix;

    float yl[NQ];

    device const float * yb = y + ib0*QK8_0 + il*NQ;

    for (int ib = ib0; ib < nb; ib += NSG*NQ) {
        for (short i = 0; i < NQ; ++i) {
            yl[i] = ROUND_IN ? ds4_bf16_round(yb[i]) : yb[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const int8_t * qs = ax[row][ib].qs + il*NQ;

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NQ; ++i) {
                sumq += qs[i] * yl[i];
            }

            sumf[row] += sumq*ax[row][ib].d;
        }

        yb += NSG*NQ*QK8_0;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write_rows<NR0, ROUND>(dst_f32, sumf, r0, args.ne01, tiisg, sg, (short)r1, shmem);
}

// The rows one after another on the single-row simdgroup layout: the
// threadgroup keeps the weight lines hot across rows and runs at the
// single-row occupancy; every row's result matches the one-row kernel.
template<short NR0, typename args_t, bool ROUND = false, bool ROUND_IN = false, bool HC_OUT = false>
void kernel_mul_mv_q8_0_f32_rows_seq_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg,
        constant ds4_metal_args_mv_hc_expand4 * hc = nullptr,
        device const float * hc_add = nullptr,
        device const float * hc_residual = nullptr,
        device const float * hc_post = nullptr,
        device const float * hc_comb = nullptr) {
    const short NSG = FC_mul_mv_nsg;
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;
    const int nb = args.ne00/QK8_0;
    const int r0 = tgpig.x*NR0;
    const int im = tgpig.z;
    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;
    device const block_q8_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
        ax[row] = (device const block_q8_0 *) ((device char *) src0 + offset0);
    }
    const short ix = tiisg/(NW/NQ);
    const short il = tiisg%(NW/NQ);
    const int ib0 = sgitg*NQ + ix;
    for (int r1 = 0; r1 < args.ne11; ++r1) {
        const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;
        device const float * y = (device const float *) (src1 + offset1);
        float sumf[NR0] = { 0.f };
        float yl[NQ];
        device const float * yb = y + ib0*QK8_0 + il*NQ;
        for (int ib = ib0; ib < nb; ib += NSG*NQ) {
            for (short i = 0; i < NQ; ++i) {
                yl[i] = ROUND_IN ? ds4_bf16_round(yb[i]) : yb[i];
            }
            for (short row = 0; row < NR0; row++) {
                device const int8_t * qs = ax[row][ib].qs + il*NQ;
                float sumq = 0.f;
                FOR_UNROLL (short i = 0; i < NQ; ++i) {
                    sumq += qs[i] * yl[i];
                }
                sumf[row] += sumq*ax[row][ib].d;
            }
            yb += NSG*NQ*QK8_0;
        }
        if (HC_OUT) {
            const uint64_t hc_dim = 4ull * hc->n_embd, stride = hc->split_stride;
            helper_mv_reduce_and_write_hc_expand4<NR0>((device float *) dst + r1*hc_dim, sumf, r0, args.ne01,
                tiisg, sgitg, shmem, *hc, hc_add + r1*hc->n_embd, hc_residual + r1*hc_dim,
                hc_post + r1*stride, hc_comb + r1*stride);
        } else {
            device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;
            helper_mv_reduce_and_write<NR0, ROUND>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);   /* the reduce scratch is reused */
    }
}

// NR0 output rows by NT activation rows per threadgroup. Each lane runs the
// one-row kernel's walk for every activation row, with the weight block
// dequantized once into registers, and each row then takes the one-row
// reduction: every result matches kernel_mul_mv_q8_0_f32_impl<NR0>.
template<short NR0, short NT, bool ROUND = false, bool ROUND_IN = false>
void kernel_mul_mv_q8_0_f32_rows_tok_impl(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;
    const int nb = args.ne00/QK8_0;
    const int r0 = tgpig.x*NR0;
    const int t0 = tgpig.y*NT;
    const int nt = min((int)NT, args.ne11 - t0);
    device const block_q8_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int rr = min(r0 + (int)row, args.ne01 - 1);
        ax[row] = (device const block_q8_0 *) ((device char *) src0 + (uint64_t)rr*args.nb01);
    }
    const short ix = tiisg/(NW/NQ);
    const short il = tiisg%(NW/NQ);
    const int ib0 = sgitg*NQ + ix;
    float sumf[NT][NR0];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        FOR_UNROLL (short row = 0; row < NR0; ++row) sumf[t][row] = 0.f;
    }
    for (int ib = ib0; ib < nb; ib += NSG*NQ) {
        float yl[NT][NQ];
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            device const float * yb = (device const float *) (src1 + (uint64_t)min(t0 + t, args.ne11 - 1)*args.nb11) +
                ib*QK8_0 + il*NQ;
            FOR_UNROLL (short i = 0; i < NQ; ++i) yl[t][i] = ROUND_IN ? ds4_bf16_round(yb[i]) : yb[i];
        }
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            device const int8_t * qs = ax[row][ib].qs + il*NQ;
            const float d = ax[row][ib].d;
            float q[NQ];
            FOR_UNROLL (short i = 0; i < NQ; ++i) q[i] = qs[i];
            FOR_UNROLL (short t = 0; t < NT; ++t) {
                float sumq = 0.f;
                FOR_UNROLL (short i = 0; i < NQ; ++i) {
                    sumq += q[i] * yl[t][i];
                }
                sumf[t][row] += sumq*d;
            }
        }
    }
    for (short t = 0; t < nt; ++t) {
        device float * dst_f32 = (device float *) dst + (uint64_t)(t0 + t)*args.ne0;
        helper_mv_reduce_and_write<NR0, ROUND>(dst_f32, sumf[t], r0, args.ne01, tiisg, sgitg, shmem);
        threadgroup_barrier(mem_flags::mem_threadgroup);   /* the reduce scratch is reused */
    }
}

#define DS4_MUL_MV_Q8_0_ROWS_TOK(NAME, NR0, NT, ...) \
[[host_name(#NAME)]] \
kernel void NAME( \
        constant ds4_metal_args_mul_mv & args, \
        device const char * src0, \
        device const char * src1, \
        device       char * dst, \
        threadgroup  char * shmem [[threadgroup(0)]], \
        uint3  tgpig[[threadgroup_position_in_grid]], \
        ushort tiisg[[thread_index_in_simdgroup]], \
        ushort sgitg[[simdgroup_index_in_threadgroup]]) { \
    kernel_mul_mv_q8_0_f32_rows_tok_impl<NR0, NT, ##__VA_ARGS__>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); \
}
DS4_MUL_MV_Q8_0_ROWS_TOK(kernel_mul_mv_q8_0_f32_rows8_tok2, 8, 2)
DS4_MUL_MV_Q8_0_ROWS_TOK(kernel_mul_mv_q8_0_f32_rows4_tok4, 4, 4)
DS4_MUL_MV_Q8_0_ROWS_TOK(kernel_mul_mv_q8_0_f32_bf16_rows4_tok4, 4, 4, true)
DS4_MUL_MV_Q8_0_ROWS_TOK(kernel_mul_mv_q8_0_f32_bf16io_rows4_tok4, 4, 4, true, true)
DS4_MUL_MV_Q8_0_ROWS_TOK(kernel_mul_mv_q8_0_f32_bf16in_rows4_tok4, 4, 4, false, true)
#undef DS4_MUL_MV_Q8_0_ROWS_TOK

// Flipped-grid L2-friendly multi-token exact Q8_0 matvec:
// tgpig.x = token tile (NT tokens), tgpig.y = row tile (NR0 rows).
// Every access to sumf[t][row] uses compile-time FOR_UNROLL indices so LLVM
// keeps all accumulators in registers with zero stack spills.
template<short NR0, short NT, typename args_t, bool ROUND = false, bool ROUND_IN = false>
void kernel_mul_mv_q8_0_f32_rows_tok_l2_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;
    const int nb = args.ne00 / QK8_0;
    const int t0 = (int)tgpig.x * NT;
    const int r0 = (int)tgpig.y * NR0;
    if (r0 >= args.ne01 || t0 >= args.ne11) return;
    const int nt = min((int)NT, args.ne11 - t0);

    device const block_q8_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int rr = min(r0 + (int)row, args.ne01 - 1);
        ax[row] = (device const block_q8_0 *)((device const char *)src0 + (uint64_t)rr * args.nb01);
    }

    const short ix = tiisg / (NW / NQ);
    const short il = tiisg % (NW / NQ);
    const int ib0 = sgitg * NQ + ix;

    float sumf[NT][NR0];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        FOR_UNROLL (short row = 0; row < NR0; ++row) sumf[t][row] = 0.f;
    }

    device const char * y_base = src1 + (uint64_t)t0 * args.nb11;
    if (nt == NT) {
        for (int ib = ib0; ib < nb; ib += NSG * NQ) {
            half4 ha[NR0], hb[NR0];
            float ds[NR0];
            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                device const int8_t * qs = ax[row][ib].qs + il * NQ;
                ha[row] = half4(*(device const packed_char4 *)(qs + 0));
                hb[row] = half4(*(device const packed_char4 *)(qs + 4));
                ds[row] = (float)ax[row][ib].d;
            }
            const uint64_t x_off = (uint64_t)(ib * QK8_0 + il * NQ) * sizeof(float);
            FOR_UNROLL (short t = 0; t < NT; ++t) {
                device const float * yb = (device const float *)(y_base + (uint64_t)t * args.nb11 + x_off);
                float4 y0 = *(device const float4 *)(yb + 0);
                float4 y1 = *(device const float4 *)(yb + 4);
                if (ROUND_IN) {
                    y0 = float4(ds4_bf16_round(y0.x), ds4_bf16_round(y0.y),
                                ds4_bf16_round(y0.z), ds4_bf16_round(y0.w));
                    y1 = float4(ds4_bf16_round(y1.x), ds4_bf16_round(y1.y),
                                ds4_bf16_round(y1.z), ds4_bf16_round(y1.w));
                }
                FOR_UNROLL (short row = 0; row < NR0; ++row) {
                    float sumq = 0.f;
                    sumq += (float)ha[row].x * y0.x; sumq += (float)ha[row].y * y0.y;
                    sumq += (float)ha[row].z * y0.z; sumq += (float)ha[row].w * y0.w;
                    sumq += (float)hb[row].x * y1.x; sumq += (float)hb[row].y * y1.y;
                    sumq += (float)hb[row].z * y1.z; sumq += (float)hb[row].w * y1.w;
                    sumf[t][row] += sumq * ds[row];
                }
            }
        }
    } else {
        for (int ib = ib0; ib < nb; ib += NSG * NQ) {
            half4 ha[NR0], hb[NR0];
            float ds[NR0];
            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                device const int8_t * qs = ax[row][ib].qs + il * NQ;
                ha[row] = half4(*(device const packed_char4 *)(qs + 0));
                hb[row] = half4(*(device const packed_char4 *)(qs + 4));
                ds[row] = (float)ax[row][ib].d;
            }
            const uint64_t x_off = (uint64_t)(ib * QK8_0 + il * NQ) * sizeof(float);
            FOR_UNROLL (short t = 0; t < NT; ++t) {
                if (t < nt) {
                    device const float * yb = (device const float *)(y_base + (uint64_t)t * args.nb11 + x_off);
                    float4 y0 = *(device const float4 *)(yb + 0);
                    float4 y1 = *(device const float4 *)(yb + 4);
                    if (ROUND_IN) {
                        y0 = float4(ds4_bf16_round(y0.x), ds4_bf16_round(y0.y),
                                    ds4_bf16_round(y0.z), ds4_bf16_round(y0.w));
                        y1 = float4(ds4_bf16_round(y1.x), ds4_bf16_round(y1.y),
                                    ds4_bf16_round(y1.z), ds4_bf16_round(y1.w));
                    }
                    FOR_UNROLL (short row = 0; row < NR0; ++row) {
                        float sumq = 0.f;
                        sumq += (float)ha[row].x * y0.x; sumq += (float)ha[row].y * y0.y;
                        sumq += (float)ha[row].z * y0.z; sumq += (float)ha[row].w * y0.w;
                        sumq += (float)hb[row].x * y1.x; sumq += (float)hb[row].y * y1.y;
                        sumq += (float)hb[row].z * y1.z; sumq += (float)hb[row].w * y1.w;
                        sumf[t][row] += sumq * ds[row];
                    }
                }
            }
        }
    }

    threadgroup float * shmem_f32 = (threadgroup float *)shmem;
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        if (t < nt) {
            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                const float s = simd_sum(sumf[t][row]);
                if (tiisg == 0) {
                    shmem_f32[((uint)t * (uint)NR0 + (uint)row) * (uint)NSG + (uint)sgitg] = s;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short t = (short)sgitg; t < nt; t += NSG) {
        device float * dst_f32 = (device float *)dst + (uint64_t)(t0 + t) * args.ne0;
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            if (r0 + row < args.ne01) {
                const float v = (tiisg < (ushort)NSG)
                    ? shmem_f32[((uint)t * (uint)NR0 + (uint)row) * (uint)NSG + (uint)tiisg]
                    : 0.0f;
                const float tot = simd_sum(v);
                if (tiisg == 0) {
                    dst_f32[r0 + row] = ROUND ? ds4_bf16_round(tot) : tot;
                }
            }
        }
    }
}

// Y-hoisted NR0=8, NT=4 exact Q8_0 matvec: holds 4 tokens of y (32 regs) and streams
// 8 weight rows one at a time (~68 regs, zero spills), halving y loads vs rows4_tok8.
template<short NR0, short NT, typename args_t, bool ROUND = false, bool ROUND_IN = false>
void kernel_mul_mv_q8_0_f32_yhoist_l2_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;
    const int nb = args.ne00 / QK8_0;
    const int t0 = (int)tgpig.x * NT;
    const int r0 = (int)tgpig.y * NR0;
    if (r0 >= args.ne01 || t0 >= args.ne11) return;
    const int nt = min((int)NT, args.ne11 - t0);
    const bool full_rows = (r0 + (int)NR0 <= args.ne01);

    const short ix = tiisg / (NW / NQ);
    const short il = tiisg % (NW / NQ);
    const int ib0 = sgitg * NQ + ix;

    float sumf[NR0][NT];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        FOR_UNROLL (short t = 0; t < NT; ++t) sumf[row][t] = 0.f;
    }

    device const char * ax0 = src0 + (uint64_t)r0 * args.nb01;
    device const char * y_base = src1 + (uint64_t)t0 * args.nb11;
    for (int ib = ib0; ib < nb; ib += NSG * NQ) {
        const uint64_t x_off = (uint64_t)(ib * QK8_0 + il * NQ) * sizeof(float);
        float4 y0[NT], y1[NT];
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            const int tt = min((int)t, nt - 1);
            device const float * yb = (device const float *)(y_base + (uint64_t)tt * args.nb11 + x_off);
            y0[t] = *(device const float4 *)(yb + 0);
            y1[t] = *(device const float4 *)(yb + 4);
            if (ROUND_IN) {
                y0[t] = float4(ds4_bf16_round(y0[t].x), ds4_bf16_round(y0[t].y),
                               ds4_bf16_round(y0[t].z), ds4_bf16_round(y0[t].w));
                y1[t] = float4(ds4_bf16_round(y1[t].x), ds4_bf16_round(y1[t].y),
                               ds4_bf16_round(y1[t].z), ds4_bf16_round(y1[t].w));
            }
        }
        device const block_q8_0 * blk0 = (device const block_q8_0 *)ax0 + ib;
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            const uint64_t r_off = full_rows
                ? ((uint64_t)row * args.nb01)
                : ((uint64_t)min((int)row, args.ne01 - 1 - r0) * args.nb01);
            device const block_q8_0 * blk = (device const block_q8_0 *)((device const char *)blk0 + r_off);
            device const int8_t * qs = blk->qs + il * NQ;
            const float4 wa = float4(*(device const packed_char4 *)(qs + 0));
            const float4 wb = float4(*(device const packed_char4 *)(qs + 4));
            const float d  = (float)blk->d;
            FOR_UNROLL (short t = 0; t < NT; ++t) {
                float sumq = 0.f;
                sumq += wa.x * y0[t].x; sumq += wa.y * y0[t].y;
                sumq += wa.z * y0[t].z; sumq += wa.w * y0[t].w;
                sumq += wb.x * y1[t].x; sumq += wb.y * y1[t].y;
                sumq += wb.z * y1[t].z; sumq += wb.w * y1[t].w;
                sumf[row][t] += sumq * d;
            }
        }
    }

    threadgroup float * shmem_f32 = (threadgroup float *)shmem;
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        if (t < nt) {
            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                const float s = simd_sum(sumf[row][t]);
                if (tiisg == 0) {
                    shmem_f32[((uint)t * (uint)NR0 + (uint)row) * (uint)NSG + (uint)sgitg] = s;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short t = (short)sgitg; t < nt; t += NSG) {
        device float * dst_f32 = (device float *)dst + (uint64_t)(t0 + t) * args.ne0;
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            if (r0 + row < args.ne01) {
                const float v = (tiisg < (ushort)NSG)
                    ? shmem_f32[((uint)t * (uint)NR0 + (uint)row) * (uint)NSG + (uint)tiisg]
                    : 0.0f;
                const float tot = simd_sum(v);
                if (tiisg == 0) {
                    dst_f32[r0 + row] = ROUND ? ds4_bf16_round(tot) : tot;
                }
            }
        }
    }
}

#define DS4_MUL_MV_Q8_0_ROWS_TOK_L2(NAME, NR0, NT, ...) \
[[host_name(#NAME)]] \
kernel void NAME( \
        constant ds4_metal_args_mul_mv & args, \
        device const char * src0, \
        device const char * src1, \
        device       char * dst, \
        threadgroup  char * shmem [[threadgroup(0)]], \
        uint3  tgpig[[threadgroup_position_in_grid]], \
        ushort tiisg[[thread_index_in_simdgroup]], \
        ushort sgitg[[simdgroup_index_in_threadgroup]]) { \
    kernel_mul_mv_q8_0_f32_rows_tok_l2_impl<NR0, NT, constant ds4_metal_args_mul_mv &, ##__VA_ARGS__>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); \
}
#define DS4_MUL_MV_Q8_0_YHOIST_L2(NAME, NR0, NT, ...) \
[[host_name(#NAME)]] \
kernel void NAME( \
        constant ds4_metal_args_mul_mv & args, \
        device const char * src0, \
        device const char * src1, \
        device       char * dst, \
        threadgroup  char * shmem [[threadgroup(0)]], \
        uint3  tgpig[[threadgroup_position_in_grid]], \
        ushort tiisg[[thread_index_in_simdgroup]], \
        ushort sgitg[[simdgroup_index_in_threadgroup]]) { \
    kernel_mul_mv_q8_0_f32_yhoist_l2_impl<NR0, NT, constant ds4_metal_args_mul_mv &, ##__VA_ARGS__>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); \
}
DS4_MUL_MV_Q8_0_ROWS_TOK_L2(kernel_mul_mv_q8_0_f32_rows4_tok8, 4, 8)
DS4_MUL_MV_Q8_0_ROWS_TOK_L2(kernel_mul_mv_q8_0_f32_bf16_rows4_tok8, 4, 8, true)
DS4_MUL_MV_Q8_0_ROWS_TOK_L2(kernel_mul_mv_q8_0_f32_bf16io_rows4_tok8, 4, 8, true, true)
DS4_MUL_MV_Q8_0_ROWS_TOK_L2(kernel_mul_mv_q8_0_f32_bf16in_rows4_tok8, 4, 8, false, true)
DS4_MUL_MV_Q8_0_YHOIST_L2(kernel_mul_mv_q8_0_f32_yhoist_rows8_tok4, 8, 4)
DS4_MUL_MV_Q8_0_YHOIST_L2(kernel_mul_mv_q8_0_f32_bf16_yhoist_rows8_tok4, 8, 4, true)
DS4_MUL_MV_Q8_0_YHOIST_L2(kernel_mul_mv_q8_0_f32_bf16io_yhoist_rows8_tok4, 8, 4, true, true)
DS4_MUL_MV_Q8_0_YHOIST_L2(kernel_mul_mv_q8_0_f32_bf16in_yhoist_rows8_tok4, 8, 4, false, true)
DS4_MUL_MV_Q8_0_YHOIST_L2(kernel_mul_mv_q8_0_f32_yhoist_rows8_tok2, 8, 2)
DS4_MUL_MV_Q8_0_YHOIST_L2(kernel_mul_mv_q8_0_f32_bf16_yhoist_rows8_tok2, 8, 2, true)
DS4_MUL_MV_Q8_0_YHOIST_L2(kernel_mul_mv_q8_0_f32_bf16io_yhoist_rows8_tok2, 8, 2, true, true)
DS4_MUL_MV_Q8_0_YHOIST_L2(kernel_mul_mv_q8_0_f32_bf16in_yhoist_rows8_tok2, 8, 2, false, true)
DS4_MUL_MV_Q8_0_YHOIST_L2(kernel_mul_mv_q8_0_f32_yhoist_rows16_tok2, 16, 2)
DS4_MUL_MV_Q8_0_YHOIST_L2(kernel_mul_mv_q8_0_f32_bf16_yhoist_rows16_tok2, 16, 2, true)
DS4_MUL_MV_Q8_0_YHOIST_L2(kernel_mul_mv_q8_0_f32_bf16io_yhoist_rows16_tok2, 16, 2, true, true)
DS4_MUL_MV_Q8_0_YHOIST_L2(kernel_mul_mv_q8_0_f32_bf16in_yhoist_rows16_tok2, 16, 2, false, true)
#undef DS4_MUL_MV_Q8_0_ROWS_TOK_L2
#undef DS4_MUL_MV_Q8_0_YHOIST_L2

// Barrier-free exact Q8_0 multi-token kernel: each physical SIMDgroup independently runs
// all 4 logical NSG=4 K-stripes (lsg=0..3) in exact bit-identical order with zero barriers
// and zero shmem, eliminating load imbalance on nb=40 (attn_q_b) and nb=72 (shared_down)
// while sharing L1 y loads across all physical SIMDgroups in the threadgroup (NSG=8 -> 32 rows/TG).
template<short NR0, short NT, typename args_t, bool ROUND = false, bool ROUND_IN = false>
void kernel_mul_mv_q8_0_f32_bf_yhoist_l2_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;
    const int nb = args.ne00 / QK8_0;
    const int t0 = (int)tgpig.x * NT;
    const int r0 = ((int)tgpig.y * (int)NSG + (int)sgitg) * NR0;
    if (r0 >= args.ne01 || t0 >= args.ne11) return;
    const int nt = min((int)NT, args.ne11 - t0);
    const bool full_rows = (r0 + (int)NR0 <= args.ne01);

    const short ix = tiisg / (NW / NQ);
    const short il = tiisg % (NW / NQ);

    float part[NR0][NT];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        FOR_UNROLL (short t = 0; t < NT; ++t) part[row][t] = 0.f;
    }

    device const char * ax0 = src0 + (uint64_t)r0 * args.nb01;
    device const char * y_base = src1 + (uint64_t)t0 * args.nb11;

    #pragma clang loop unroll(disable)
    for (int lsg = 0; lsg < 4; ++lsg) {
        float acc[NR0][NT];
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            FOR_UNROLL (short t = 0; t < NT; ++t) acc[row][t] = 0.f;
        }
        for (int ib = lsg * NQ + ix; ib < nb; ib += 4 * NQ) {
            const uint64_t x_off = (uint64_t)(ib * QK8_0 + il * NQ) * sizeof(float);
            float4 y0[NT], y1[NT];
            FOR_UNROLL (short t = 0; t < NT; ++t) {
                const int tt = min((int)t, nt - 1);
                device const float * yb = (device const float *)(y_base + (uint64_t)tt * args.nb11 + x_off);
                y0[t] = *(device const float4 *)(yb + 0);
                y1[t] = *(device const float4 *)(yb + 4);
                if (ROUND_IN) {
                    y0[t] = float4(ds4_bf16_round(y0[t].x), ds4_bf16_round(y0[t].y),
                                   ds4_bf16_round(y0[t].z), ds4_bf16_round(y0[t].w));
                    y1[t] = float4(ds4_bf16_round(y1[t].x), ds4_bf16_round(y1[t].y),
                                   ds4_bf16_round(y1[t].z), ds4_bf16_round(y1[t].w));
                }
            }
            device const char * blk_p = (device const char *)((device const block_q8_0 *)ax0 + ib);
            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                device const block_q8_0 * blk = (device const block_q8_0 *)(
                    full_rows ? (blk_p + (uint64_t)row * args.nb01)
                              : (blk_p + (uint64_t)min((int)row, args.ne01 - 1 - r0) * args.nb01));
                device const int8_t * qs = blk->qs + il * NQ;
                const float4 wa = float4(*(device const packed_char4 *)(qs + 0));
                const float4 wb = float4(*(device const packed_char4 *)(qs + 4));
                const float  d  = (float)blk->d;
                FOR_UNROLL (short t = 0; t < NT; ++t) {
                    float sumq = 0.f;
                    sumq += wa.x * y0[t].x; sumq += wa.y * y0[t].y;
                    sumq += wa.z * y0[t].z; sumq += wa.w * y0[t].w;
                    sumq += wb.x * y1[t].x; sumq += wb.y * y1[t].y;
                    sumq += wb.z * y1[t].z; sumq += wb.w * y1[t].w;
                    acc[row][t] += sumq * d;
                }
            }
        }
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            FOR_UNROLL (short t = 0; t < NT; ++t) {
                const float s = simd_sum(acc[row][t]);
                if ((int)tiisg == lsg) part[row][t] = s;
            }
        }
    }

    FOR_UNROLL (short t = 0; t < NT; ++t) {
        if (t < nt) {
            device float * dst_f32 = (device float *)dst + (uint64_t)(t0 + t) * args.ne0;
            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                const float tot = simd_sum(part[row][t]);
                if (tiisg == 0 && r0 + row < args.ne01) {
                    dst_f32[r0 + row] = ROUND ? ds4_bf16_round(tot) : tot;
                }
            }
        }
    }
}

// Barrier-free weight-hoisted NR0=2, NT=4 exact Q8_0 kernel (halves weight reads vs tok2, ~42 regs).
template<short NR0, short NT, typename args_t, bool ROUND = false, bool ROUND_IN = false>
void kernel_mul_mv_q8_0_f32_bf_whoist_l2_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;
    const int nb = args.ne00 / QK8_0;
    const int t0 = (int)tgpig.x * NT;
    const int r0 = ((int)tgpig.y * (int)NSG + (int)sgitg) * NR0;
    if (r0 >= args.ne01 || t0 >= args.ne11) return;
    const int nt = min((int)NT, args.ne11 - t0);
    const bool full_rows = (r0 + (int)NR0 <= args.ne01);

    const short ix = tiisg / (NW / NQ);
    const short il = tiisg % (NW / NQ);

    float part[NR0][NT];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        FOR_UNROLL (short t = 0; t < NT; ++t) part[row][t] = 0.f;
    }

    device const char * ax0 = src0 + (uint64_t)r0 * args.nb01;
    device const char * y_base = src1 + (uint64_t)t0 * args.nb11;

    #pragma clang loop unroll(disable)
    for (int lsg = 0; lsg < 4; ++lsg) {
        float acc[NR0][NT];
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            FOR_UNROLL (short t = 0; t < NT; ++t) acc[row][t] = 0.f;
        }
        for (int ib = lsg * NQ + ix; ib < nb; ib += 4 * NQ) {
            device const char * blk_p = (device const char *)((device const block_q8_0 *)ax0 + ib);
            float4 wa[NR0], wb[NR0];
            float  ds[NR0];
            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                device const block_q8_0 * blk = (device const block_q8_0 *)(
                    full_rows ? (blk_p + (uint64_t)row * args.nb01)
                              : (blk_p + (uint64_t)min((int)row, args.ne01 - 1 - r0) * args.nb01));
                device const int8_t * qs = blk->qs + il * NQ;
                wa[row] = float4(*(device const packed_char4 *)(qs + 0));
                wb[row] = float4(*(device const packed_char4 *)(qs + 4));
                ds[row] = (float)blk->d;
            }
            const uint64_t x_off = (uint64_t)(ib * QK8_0 + il * NQ) * sizeof(float);
            FOR_UNROLL (short t = 0; t < NT; ++t) {
                const int tt = min((int)t, nt - 1);
                device const float * yb = (device const float *)(y_base + (uint64_t)tt * args.nb11 + x_off);
                float4 y0 = *(device const float4 *)(yb + 0);
                float4 y1 = *(device const float4 *)(yb + 4);
                if (ROUND_IN) {
                    y0 = float4(ds4_bf16_round(y0.x), ds4_bf16_round(y0.y),
                                ds4_bf16_round(y0.z), ds4_bf16_round(y0.w));
                    y1 = float4(ds4_bf16_round(y1.x), ds4_bf16_round(y1.y),
                                ds4_bf16_round(y1.z), ds4_bf16_round(y1.w));
                }
                FOR_UNROLL (short row = 0; row < NR0; ++row) {
                    float sumq = 0.f;
                    sumq += wa[row].x * y0.x; sumq += wa[row].y * y0.y;
                    sumq += wa[row].z * y0.z; sumq += wa[row].w * y0.w;
                    sumq += wb[row].x * y1.x; sumq += wb[row].y * y1.y;
                    sumq += wb[row].z * y1.z; sumq += wb[row].w * y1.w;
                    acc[row][t] += sumq * ds[row];
                }
            }
        }
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            FOR_UNROLL (short t = 0; t < NT; ++t) {
                const float s = simd_sum(acc[row][t]);
                if ((int)tiisg == lsg) part[row][t] = s;
            }
        }
    }

    FOR_UNROLL (short t = 0; t < NT; ++t) {
        if (t < nt) {
            device float * dst_f32 = (device float *)dst + (uint64_t)(t0 + t) * args.ne0;
            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                const float tot = simd_sum(part[row][t]);
                if (tiisg == 0 && r0 + row < args.ne01) {
                    dst_f32[r0 + row] = ROUND ? ds4_bf16_round(tot) : tot;
                }
            }
        }
    }
}

#define DS4_MUL_MV_Q8_0_BF_YHOIST_L2(NAME, NR0, NT, ...) \
[[host_name(#NAME)]] \
kernel void NAME( \
        constant ds4_metal_args_mul_mv & args, \
        device const char * src0, \
        device const char * src1, \
        device       char * dst, \
        uint3  tgpig[[threadgroup_position_in_grid]], \
        ushort tiisg[[thread_index_in_simdgroup]], \
        ushort sgitg[[simdgroup_index_in_threadgroup]]) { \
    kernel_mul_mv_q8_0_f32_bf_yhoist_l2_impl<NR0, NT, constant ds4_metal_args_mul_mv &, ##__VA_ARGS__>(args, src0, src1, dst, tgpig, tiisg, sgitg); \
}
#define DS4_MUL_MV_Q8_0_BF_WHOIST_L2(NAME, NR0, NT, ...) \
[[host_name(#NAME)]] \
kernel void NAME( \
        constant ds4_metal_args_mul_mv & args, \
        device const char * src0, \
        device const char * src1, \
        device       char * dst, \
        uint3  tgpig[[threadgroup_position_in_grid]], \
        ushort tiisg[[thread_index_in_simdgroup]], \
        ushort sgitg[[simdgroup_index_in_threadgroup]]) { \
    kernel_mul_mv_q8_0_f32_bf_whoist_l2_impl<NR0, NT, constant ds4_metal_args_mul_mv &, ##__VA_ARGS__>(args, src0, src1, dst, tgpig, tiisg, sgitg); \
}
DS4_MUL_MV_Q8_0_BF_YHOIST_L2(kernel_mul_mv_q8_0_f32_bf_rows4_tok2, 4, 2)
DS4_MUL_MV_Q8_0_BF_YHOIST_L2(kernel_mul_mv_q8_0_f32_bf16_bf_rows4_tok2, 4, 2, true)
DS4_MUL_MV_Q8_0_BF_YHOIST_L2(kernel_mul_mv_q8_0_f32_bf16io_bf_rows4_tok2, 4, 2, true, true)
DS4_MUL_MV_Q8_0_BF_YHOIST_L2(kernel_mul_mv_q8_0_f32_bf16in_bf_rows4_tok2, 4, 2, false, true)
DS4_MUL_MV_Q8_0_BF_WHOIST_L2(kernel_mul_mv_q8_0_f32_bf_rows2_tok4, 2, 4)
DS4_MUL_MV_Q8_0_BF_WHOIST_L2(kernel_mul_mv_q8_0_f32_bf16_bf_rows2_tok4, 2, 4, true)
DS4_MUL_MV_Q8_0_BF_WHOIST_L2(kernel_mul_mv_q8_0_f32_bf16io_bf_rows2_tok4, 2, 4, true, true)
DS4_MUL_MV_Q8_0_BF_WHOIST_L2(kernel_mul_mv_q8_0_f32_bf16in_bf_rows2_tok4, 2, 4, false, true)
#undef DS4_MUL_MV_Q8_0_BF_YHOIST_L2
#undef DS4_MUL_MV_Q8_0_BF_WHOIST_L2

// Shmem-tiled exact Q8_0 multi-token matvec:
// NSG=8 SIMDgroups (256 threads/TG), NR_SG rows/SG -> (8*NR_SG) rows/TG x NT tokens/TG.
// Supports NT=8 (12KB/10KB shmem, sh_part in shmem) and NT=4 (4KB shmem, part[4][4] in registers).
// For NR_SG=4, hoists all 4 weight rows as compact char4+half (10 regs) so each shmem y load feeds
// 4 interleaved FMA chains (2x less SRAM traffic, full latency hiding), with coalesced float4 stores.
template<short NR_SG, short NT, typename args_t, bool ROUND = false, bool ROUND_IN = false>
void kernel_mul_mv_q8_0_f32_shmem_tile_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    constexpr short NSG = 8;
    constexpr short NW  = N_SIMDWIDTH;
    constexpr short NQ  = 8;
    const int nb = args.ne00 / QK8_0;
    const int t0 = (int)tgpig.x * NT;
    if (t0 >= args.ne11) return;
    const int nt = min((int)NT, args.ne11 - t0);
    const int tg_r0 = (int)tgpig.y * (NSG * NR_SG);
    if (tg_r0 >= args.ne01) return;
    const int r0 = tg_r0 + (int)sgitg * NR_SG;
    const bool sg_valid = (r0 < args.ne01);
    const bool full_rows = (r0 + (int)NR_SG <= args.ne01);

    const short ix = tiisg / (NW / NQ);
    const short il = tiisg % (NW / NQ);

    threadgroup float4 * sh_y0   = (threadgroup float4 *)shmem;
    threadgroup float4 * sh_y1   = sh_y0 + (uint)NT * 32u;
    threadgroup float  * sh_part = (threadgroup float *)(sh_y1 + (uint)NT * 32u);

    device const char * ax0 = src0 + (uint64_t)(sg_valid ? r0 : (args.ne01 - 1)) * args.nb01;
    const int load_t = (NT == 4) ? min((int)(sgitg & 3u), nt - 1) : min((int)sgitg, nt - 1);
    device const char * y_load_row = src1 + (uint64_t)(t0 + load_t) * args.nb11;

    float part_reg[NR_SG][NT];
    if (NT == 4) {
        FOR_UNROLL (short row = 0; row < NR_SG; ++row) {
            FOR_UNROLL (short t = 0; t < NT; ++t) part_reg[row][t] = 0.f;
        }
    }

    #pragma clang loop unroll(disable)
    for (int lsg = 0; lsg < 4; ++lsg) {
        float acc[NR_SG][NT];
        FOR_UNROLL (short row = 0; row < NR_SG; ++row) {
            FOR_UNROLL (short t = 0; t < NT; ++t) acc[row][t] = 0.f;
        }
        for (int ib_base = lsg * NQ; ib_base < nb; ib_base += 4 * NQ) {
            const int ib = ib_base + ix;
            const bool ib_ok = (ib < nb);
            if (ib_ok) {
                const uint64_t x_off = (uint64_t)(ib * QK8_0 + il * NQ) * sizeof(float);
                device const float * yb = (device const float *)(y_load_row + x_off);
                if (NT == 4) {
                    const uint half_idx = (uint)(sgitg >> 2u); // 0 -> y0, 1 -> y1
                    const uint t_slot   = (uint)(sgitg & 3u);
                    float4 v = *(device const float4 *)(yb + half_idx * 4u);
                    if (ROUND_IN) {
                        v = float4(ds4_bf16_round(v.x), ds4_bf16_round(v.y),
                                   ds4_bf16_round(v.z), ds4_bf16_round(v.w));
                    }
                    if (half_idx == 0u) sh_y0[t_slot * 32u + (uint)tiisg] = v;
                    else                sh_y1[t_slot * 32u + (uint)tiisg] = v;
                } else {
                    float4 v0 = *(device const float4 *)(yb + 0);
                    float4 v1 = *(device const float4 *)(yb + 4);
                    if (ROUND_IN) {
                        v0 = float4(ds4_bf16_round(v0.x), ds4_bf16_round(v0.y),
                                    ds4_bf16_round(v0.z), ds4_bf16_round(v0.w));
                        v1 = float4(ds4_bf16_round(v1.x), ds4_bf16_round(v1.y),
                                    ds4_bf16_round(v1.z), ds4_bf16_round(v1.w));
                    }
                    sh_y0[(uint)sgitg * 32u + (uint)tiisg] = v0;
                    sh_y1[(uint)sgitg * 32u + (uint)tiisg] = v1;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (ib_ok && sg_valid) {
                device const char * blk_p = (device const char *)((device const block_q8_0 *)ax0 + ib);
                if (NR_SG == 4) {
                    char4 qa[4], qb[4];
                    half  dh[4];
                    FOR_UNROLL (short r = 0; r < 4; ++r) {
                        device const block_q8_0 * blk = (device const block_q8_0 *)(
                            full_rows ? (blk_p + (uint64_t)r * args.nb01)
                                      : (blk_p + (uint64_t)min((int)r, args.ne01 - 1 - r0) * args.nb01));
                        device const int8_t * qs = blk->qs + il * NQ;
                        qa[r] = char4(*(device const packed_char4 *)(qs + 0));
                        qb[r] = char4(*(device const packed_char4 *)(qs + 4));
                        dh[r] = blk->d;
                    }
                    FOR_UNROLL (short t = 0; t < NT; ++t) {
                        const float4 y0 = sh_y0[(uint)t * 32u + (uint)tiisg];
                        const float4 y1 = sh_y1[(uint)t * 32u + (uint)tiisg];
                        float sq0 = 0.f, sq1 = 0.f, sq2 = 0.f, sq3 = 0.f;
                        sq0 += (float)qa[0].x * y0.x; sq1 += (float)qa[1].x * y0.x; sq2 += (float)qa[2].x * y0.x; sq3 += (float)qa[3].x * y0.x;
                        sq0 += (float)qa[0].y * y0.y; sq1 += (float)qa[1].y * y0.y; sq2 += (float)qa[2].y * y0.y; sq3 += (float)qa[3].y * y0.y;
                        sq0 += (float)qa[0].z * y0.z; sq1 += (float)qa[1].z * y0.z; sq2 += (float)qa[2].z * y0.z; sq3 += (float)qa[3].z * y0.z;
                        sq0 += (float)qa[0].w * y0.w; sq1 += (float)qa[1].w * y0.w; sq2 += (float)qa[2].w * y0.w; sq3 += (float)qa[3].w * y0.w;
                        sq0 += (float)qb[0].x * y1.x; sq1 += (float)qb[1].x * y1.x; sq2 += (float)qb[2].x * y1.x; sq3 += (float)qb[3].x * y1.x;
                        sq0 += (float)qb[0].y * y1.y; sq1 += (float)qb[1].y * y1.y; sq2 += (float)qb[2].y * y1.y; sq3 += (float)qb[3].y * y1.y;
                        sq0 += (float)qb[0].z * y1.z; sq1 += (float)qb[1].z * y1.z; sq2 += (float)qb[2].z * y1.z; sq3 += (float)qb[3].z * y1.z;
                        sq0 += (float)qb[0].w * y1.w; sq1 += (float)qb[1].w * y1.w; sq2 += (float)qb[2].w * y1.w; sq3 += (float)qb[3].w * y1.w;
                        acc[0][t] += sq0 * (float)dh[0];
                        acc[1][t] += sq1 * (float)dh[1];
                        acc[2][t] += sq2 * (float)dh[2];
                        acc[3][t] += sq3 * (float)dh[3];
                    }
                } else {
                    FOR_UNROLL (short rp = 0; rp < NR_SG; rp += 2) {
                        device const block_q8_0 * b0 = (device const block_q8_0 *)(
                            full_rows ? (blk_p + (uint64_t)(rp + 0) * args.nb01)
                                      : (blk_p + (uint64_t)min((int)(rp + 0), args.ne01 - 1 - r0) * args.nb01));
                        device const block_q8_0 * b1 = (device const block_q8_0 *)(
                            full_rows ? (blk_p + (uint64_t)(rp + 1) * args.nb01)
                                      : (blk_p + (uint64_t)min((int)(rp + 1), args.ne01 - 1 - r0) * args.nb01));
                        device const int8_t * qs0 = b0->qs + il * NQ;
                        device const int8_t * qs1 = b1->qs + il * NQ;
                        const float4 wa0 = float4(*(device const packed_char4 *)(qs0 + 0));
                        const float4 wb0 = float4(*(device const packed_char4 *)(qs0 + 4));
                        const float  d0  = (float)b0->d;
                        const float4 wa1 = float4(*(device const packed_char4 *)(qs1 + 0));
                        const float4 wb1 = float4(*(device const packed_char4 *)(qs1 + 4));
                        const float  d1  = (float)b1->d;
                        FOR_UNROLL (short t = 0; t < NT; ++t) {
                            const float4 y0 = sh_y0[(uint)t * 32u + (uint)tiisg];
                            const float4 y1 = sh_y1[(uint)t * 32u + (uint)tiisg];
                            float sq0 = 0.f, sq1 = 0.f;
                            sq0 += wa0.x * y0.x; sq1 += wa1.x * y0.x;
                            sq0 += wa0.y * y0.y; sq1 += wa1.y * y0.y;
                            sq0 += wa0.z * y0.z; sq1 += wa1.z * y0.z;
                            sq0 += wa0.w * y0.w; sq1 += wa1.w * y0.w;
                            sq0 += wb0.x * y1.x; sq1 += wb1.x * y1.x;
                            sq0 += wb0.y * y1.y; sq1 += wb1.y * y1.y;
                            sq0 += wb0.z * y1.z; sq1 += wb1.z * y1.z;
                            sq0 += wb0.w * y1.w; sq1 += wb1.w * y1.w;
                            acc[rp + 0][t] += sq0 * d0;
                            acc[rp + 1][t] += sq1 * d1;
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (sg_valid) {
            FOR_UNROLL (short row = 0; row < NR_SG; ++row) {
                FOR_UNROLL (short t = 0; t < NT; ++t) {
                    const float s = simd_sum(acc[row][t]);
                    if (NT == 4) {
                        if ((int)tiisg == lsg) part_reg[row][t] = s;
                    } else {
                        if (tiisg == 0) {
                            sh_part[(((uint)sgitg * (uint)NR_SG + (uint)row) * (uint)NT + (uint)t) * 4u + (uint)lsg] = s;
                        }
                    }
                }
            }
        }
    }

    if (!sg_valid) return;
    if (NT != 4) simdgroup_barrier(mem_flags::mem_threadgroup);
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        if (t < nt) {
            device float * dst_f32 = (device float *)dst + (uint64_t)(t0 + t) * args.ne0;
            if (NR_SG == 4 && full_rows && ((r0 & 3) == 0)) {
                float out4[4];
                FOR_UNROLL (short row = 0; row < 4; ++row) {
                    const float v = (NT == 4) ? part_reg[row][t]
                        : ((tiisg < 4u) ? sh_part[(((uint)sgitg * 4u + (uint)row) * (uint)NT + (uint)t) * 4u + (uint)tiisg] : 0.0f);
                    const float tot = simd_sum(v);
                    out4[row] = ROUND ? ds4_bf16_round(tot) : tot;
                }
                if (tiisg == 0) {
                    *(device float4 *)(dst_f32 + r0) = float4(out4[0], out4[1], out4[2], out4[3]);
                }
            } else {
                FOR_UNROLL (short row = 0; row < NR_SG; ++row) {
                    if (r0 + row < args.ne01) {
                        const float v = (NT == 4) ? part_reg[row][t]
                            : ((tiisg < 4u) ? sh_part[(((uint)sgitg * (uint)NR_SG + (uint)row) * (uint)NT + (uint)t) * 4u + (uint)tiisg] : 0.0f);
                        const float tot = simd_sum(v);
                        if (tiisg == 0) {
                            dst_f32[r0 + row] = ROUND ? ds4_bf16_round(tot) : tot;
                        }
                    }
                }
            }
        }
    }
}

#define DS4_MUL_MV_Q8_0_SHMEM_TILE(NAME, NR_SG, NT, ...) \
[[host_name(#NAME)]] \
kernel void NAME( \
        constant ds4_metal_args_mul_mv & args, \
        device const char * src0, \
        device const char * src1, \
        device       char * dst, \
        threadgroup  char * shmem [[threadgroup(0)]], \
        uint3  tgpig[[threadgroup_position_in_grid]], \
        ushort tiisg[[thread_index_in_simdgroup]], \
        ushort sgitg[[simdgroup_index_in_threadgroup]]) { \
    kernel_mul_mv_q8_0_f32_shmem_tile_impl<NR_SG, NT, constant ds4_metal_args_mul_mv &, ##__VA_ARGS__>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); \
}
DS4_MUL_MV_Q8_0_SHMEM_TILE(kernel_mul_mv_q8_0_f32_shmem_r32_tok8, 4, 8)
DS4_MUL_MV_Q8_0_SHMEM_TILE(kernel_mul_mv_q8_0_f32_bf16_shmem_r32_tok8, 4, 8, true)
DS4_MUL_MV_Q8_0_SHMEM_TILE(kernel_mul_mv_q8_0_f32_bf16io_shmem_r32_tok8, 4, 8, true, true)
DS4_MUL_MV_Q8_0_SHMEM_TILE(kernel_mul_mv_q8_0_f32_bf16in_shmem_r32_tok8, 4, 8, false, true)
DS4_MUL_MV_Q8_0_SHMEM_TILE(kernel_mul_mv_q8_0_f32_shmem_r16_tok8, 2, 8)
DS4_MUL_MV_Q8_0_SHMEM_TILE(kernel_mul_mv_q8_0_f32_bf16_shmem_r16_tok8, 2, 8, true)
DS4_MUL_MV_Q8_0_SHMEM_TILE(kernel_mul_mv_q8_0_f32_bf16io_shmem_r16_tok8, 2, 8, true, true)
DS4_MUL_MV_Q8_0_SHMEM_TILE(kernel_mul_mv_q8_0_f32_bf16in_shmem_r16_tok8, 2, 8, false, true)
DS4_MUL_MV_Q8_0_SHMEM_TILE(kernel_mul_mv_q8_0_f32_shmem_r32_tok4, 4, 4)
DS4_MUL_MV_Q8_0_SHMEM_TILE(kernel_mul_mv_q8_0_f32_bf16_shmem_r32_tok4, 4, 4, true)
DS4_MUL_MV_Q8_0_SHMEM_TILE(kernel_mul_mv_q8_0_f32_bf16io_shmem_r32_tok4, 4, 4, true, true)
DS4_MUL_MV_Q8_0_SHMEM_TILE(kernel_mul_mv_q8_0_f32_bf16in_shmem_r32_tok4, 4, 4, false, true)
#undef DS4_MUL_MV_Q8_0_SHMEM_TILE

#define DS4_MUL_MV_Q8_0_ROWS_SEQ(NAME, NR0, ...) \
[[host_name(#NAME)]] \
kernel void NAME( \
        constant ds4_metal_args_mul_mv & args, \
        device const char * src0, \
        device const char * src1, \
        device       char * dst, \
        threadgroup  char * shmem [[threadgroup(0)]], \
        uint3  tgpig[[threadgroup_position_in_grid]], \
        ushort tiisg[[thread_index_in_simdgroup]], \
        ushort sgitg[[simdgroup_index_in_threadgroup]]) { \
    kernel_mul_mv_q8_0_f32_rows_seq_impl<NR0, constant ds4_metal_args_mul_mv &, ##__VA_ARGS__>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); \
}
DS4_MUL_MV_Q8_0_ROWS_SEQ(kernel_mul_mv_q8_0_f32_rows_seq4, 4)
DS4_MUL_MV_Q8_0_ROWS_SEQ(kernel_mul_mv_q8_0_f32_bf16_rows_seq4, 4, true)
DS4_MUL_MV_Q8_0_ROWS_SEQ(kernel_mul_mv_q8_0_f32_bf16io_rows_seq4, 4, true, true)
DS4_MUL_MV_Q8_0_ROWS_SEQ(kernel_mul_mv_q8_0_f32_bf16in_rows_seq4, 4, false, true)
#undef DS4_MUL_MV_Q8_0_ROWS_SEQ

#define DS4_MUL_MV_Q8_0_HC_ROWS_SEQ(NAME, NR0) \
[[host_name(#NAME)]] \
kernel void NAME( \
        constant ds4_metal_args_mul_mv & args, \
        device const char * src0, \
        device const char * src1, \
        device       char * dst, \
        constant ds4_metal_args_mv_hc_expand4 & hc, \
        device const float * add, \
        device const float * residual, \
        device const float * post, \
        device const float * comb, \
        threadgroup  char * shmem [[threadgroup(0)]], \
        uint3  tgpig[[threadgroup_position_in_grid]], \
        ushort tiisg[[thread_index_in_simdgroup]], \
        ushort sgitg[[simdgroup_index_in_threadgroup]]) { \
    kernel_mul_mv_q8_0_f32_rows_seq_impl<NR0, constant ds4_metal_args_mul_mv &, true, true, true>( \
        args, src0, src1, dst, shmem, tgpig, tiisg, sgitg, &hc, add, residual, post, comb); \
}
DS4_MUL_MV_Q8_0_HC_ROWS_SEQ(kernel_mul_mv_q8_0_f32_bf16io_hc_expand4_rows_seq4, 4)
#undef DS4_MUL_MV_Q8_0_HC_ROWS_SEQ

// Decode-time Q8_0 matrix-vector multiply. DS4 uses this for Q8_0 dense
// projections such as shared experts and output-side small matvecs.
[[host_name("kernel_mul_mv_q8_0_f32")]]
kernel void kernel_mul_mv_q8_0_f32(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q8_0_f32_plain_impl<N_R0_Q8_0, constant ds4_metal_args_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

// Four output rows reuse each activation load. The K walk, eight-term
// quantized dot and reduction tree are exactly the same as the two-row
// specialization above. Callers must provide complete four-row weight tiles
// (or explicitly padded weights): the shared implementation reads all NR0
// rows before its output bounds check. This needs 4*32*sizeof(float) scratch.
[[host_name("kernel_mul_mv_q8_0_f32_nr4")]]
kernel void kernel_mul_mv_q8_0_f32_nr4(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q8_0_f32_plain_impl<4, constant ds4_metal_args_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q8_0_f32_bf16")]]
kernel void kernel_mul_mv_q8_0_f32_bf16(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q8_0_f32_impl<N_R0_Q8_0, constant ds4_metal_args_mul_mv &, true>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q8_0_f32_rows8")]]
kernel void kernel_mul_mv_q8_0_f32_rows8(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q8_0_f32_impl<8, constant ds4_metal_args_mul_mv &, false>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q8_0_f32_bf16io")]]
kernel void kernel_mul_mv_q8_0_f32_bf16io(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q8_0_f32_impl<N_R0_Q8_0, constant ds4_metal_args_mul_mv &, true, true>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

// BF16-rounded input, F32 output: a TP rank's K slice of a bf16 projection,
// whose partial is rounded only after the peer's half joins it.
[[host_name("kernel_mul_mv_q8_0_f32_bf16in")]]
kernel void kernel_mul_mv_q8_0_f32_bf16in(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q8_0_f32_impl<N_R0_Q8_0, constant ds4_metal_args_mul_mv &, false, true>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

// The q projection with its rope applied to the bf16 outputs.
[[host_name("kernel_mul_mv_q8_0_f32_bf16_rope")]]
kernel void kernel_mul_mv_q8_0_f32_bf16_rope(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        constant ds4_metal_args_mv_rope & rope,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q8_0_f32_rope_impl<N_R0_Q8_0, constant ds4_metal_args_mul_mv &, true, false, false, true>(
        args, src0, src1, dst, shmem, tgpig, tiisg, sgitg, &rope);
}

// A bf16 in/out matvec whose outputs expand straight into the HC streams.
[[host_name("kernel_mul_mv_q8_0_f32_bf16io_hc_expand4")]]
kernel void kernel_mul_mv_q8_0_f32_bf16io_hc_expand4(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        constant ds4_metal_args_mv_hc_expand4 & hc,
        device const float * add,
        device const float * residual,
        device const float * post,
        device const float * comb,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q8_0_f32_rope_impl<N_R0_Q8_0, constant ds4_metal_args_mul_mv &, true, true, false, false, true>(
        args, src0, src1, dst, shmem, tgpig, tiisg, sgitg, nullptr, &hc, add, residual, post, comb);
}

/* A one-row Q8_0 matvec's arguments (nr0 2); called with literals, they fold into the address arithmetic. */
static inline ds4_metal_args_mul_mv ds4_q8_0_static_args(int in, int out) {
    const ulong row = (ulong)(in / 32) * 34;
    return ds4_metal_args_mul_mv{in, out, 1, 34, row, row * out, row * out, in, 1, 1, 4,
                                 (ulong)in * 4, (ulong)in * 4, (ulong)in * 4, out, 1, 2, 1, 1};
}

/* Attention output-B into the HC streams at its V4.1 shape (8192 -> 5120) as literals. */
constant ds4_metal_args_mv_hc_expand4 ds4_hc_static_8192_5120 = { /*.n_embd =*/ 5120, /*.has_add =*/ 0, /*.split_stride =*/ 24 };

[[host_name("kernel_mul_mv_q8_0_f32_bf16io_hc_expand4_static")]]
kernel void kernel_mul_mv_q8_0_f32_bf16io_hc_expand4_static(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        constant ds4_metal_args_mv_hc_expand4 & hc,
        device const float * add,
        device const float * residual,
        device const float * post,
        device const float * comb,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    (void)args; (void)hc;
    ds4_metal_args_mul_mv sa = ds4_q8_0_static_args(8192, 5120);
    kernel_mul_mv_q8_0_f32_rope_impl<N_R0_Q8_0, thread ds4_metal_args_mul_mv &, true, true, false, false, true>(
        sa, src0, src1, dst, shmem, tgpig, tiisg, sgitg, nullptr, &ds4_hc_static_8192_5120, add, residual, post, comb);
}

/* Shared-expert down + routed add + HC expand4 at V4.1 shape (2304 -> 5120, nb=72 = 9*8).
 * One physical simdgroup owns one full output row via ds4_q8_short_value<72, true>,
 * removing the 75% idle SIMD waste on the 9th K-tile and both threadgroup barriers. */
[[host_name("kernel_mul_mv_q8_0_f32_bf16io_hc_expand4_k72_nr2")]]
kernel void kernel_mul_mv_q8_0_f32_bf16io_hc_expand4_k72_nr2(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        constant ds4_metal_args_mv_hc_expand4 & hc,
        device const float * add,
        device const float * residual,
        device const float * post,
        device const float * comb,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    (void)hc;
    const uint d0 = (tgpig.x * 4u + (uint)sgitg) * 2u;
    if (d0 >= 5120u) return;
    const float2 bv = ds4_q8_short_value2<72, true>(args, src0, src1, d0, tiisg);
    if (tiisg == 0) {
        device float * dst_f32 = (device float *) dst;
        for (uint r = 0u; r < 2u; ++r) {
            const uint d = d0 + r;
            const float block_v = ds4_bf16_round(bv[r] + add[d]);
            const float r0v = residual[d];
            const float r1v = residual[d + 5120u];
            const float r2v = residual[d + 10240u];
            const float r3v = residual[d + 15360u];
            for (uint dst_hc = 0u; dst_hc < 4u; ++dst_hc) {
                float acc = block_v * post[dst_hc];
                acc += comb[dst_hc + 0u] * r0v;
                acc += comb[dst_hc + 4u] * r1v;
                acc += comb[dst_hc + 8u] * r2v;
                acc += comb[dst_hc + 12u] * r3v;
                dst_f32[d + dst_hc * 5120u] = ds4_bf16_round(acc);
            }
        }
    }
}

[[host_name("kernel_mul_mv_q8_0_f32_bf16io_k72")]]
kernel void kernel_mul_mv_q8_0_f32_bf16io_k72(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const uint d = tgpig.x * 4u + (uint)sgitg;
    if (d >= (uint)args.ne01) return;
    const float v = ds4_q8_short_value<72, true>(args, src0, src1, tgpig, tiisg, sgitg);
    if (tiisg == 0) {
        ((device float *)dst)[d] = v;
    }
}

[[host_name("kernel_mul_mv_q8_0_f32_bf16io_k72_nr2")]]
kernel void kernel_mul_mv_q8_0_f32_bf16io_k72_nr2(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const uint d0 = (tgpig.x * 4u + (uint)sgitg) * 2u;
    if (d0 >= (uint)args.ne01) return;
    const float2 bv = ds4_q8_short_value2<72, true>(args, src0, src1, d0, tiisg);
    if (tiisg == 0) {
        device float * dst_f32 = (device float *) dst;
        dst_f32[d0] = bv.x;
        if (d0 + 1u < (uint)args.ne01) dst_f32[d0 + 1u] = bv.y;
    }
}

/* Same as kernel_mul_mv_q8_0_f32_bf16io_k72_nr2 when src1 is already BF16-rounded. */
[[host_name("kernel_mul_mv_q8_0_f32_bf16out_k72_nr2")]]
kernel void kernel_mul_mv_q8_0_f32_bf16out_k72_nr2(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const uint d0 = (tgpig.x * 4u + (uint)sgitg) * 2u;
    if (d0 >= (uint)args.ne01) return;
    const float2 bv = ds4_q8_short_value2<72, false>(args, src0, src1, d0, tiisg);
    if (tiisg == 0) {
        device float * dst_f32 = (device float *) dst;
        dst_f32[d0] = bv.x;
        if (d0 + 1u < (uint)args.ne01) dst_f32[d0 + 1u] = bv.y;
    }
}

/* Same as kernel_mul_mv_q8_0_f32_bf16in_k256_nr2 when src1 is already BF16-rounded. */
[[host_name("kernel_mul_mv_q8_0_f32_k256_nr2")]]
kernel void kernel_mul_mv_q8_0_f32_k256_nr2(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    (void)args;
    const uint d0 = (tgpig.x * 4u + (uint)sgitg) * 2u;
    if (d0 >= 5120u) return;
    const float2 bv = ds4_q8_wide_value2<256, false, false>(256ull * 34ull, src0, src1, d0, tiisg);
    if (tiisg == 0) {
        device float * dst_f32 = (device float *) dst;
        dst_f32[d0] = bv.x;
        dst_f32[d0 + 1u] = bv.y;
    }
}

/* Same as kernel_mul_mv_q8_0_f32_bf16io_hc_expand4_k256_nr2 when src1 is already BF16-rounded. */
[[host_name("kernel_mul_mv_q8_0_f32_bf16out_hc_expand4_k256_nr2")]]
kernel void kernel_mul_mv_q8_0_f32_bf16out_hc_expand4_k256_nr2(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        constant ds4_metal_args_mv_hc_expand4 & hc,
        device const float * add,
        device const float * residual,
        device const float * post,
        device const float * comb,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    (void)args; (void)hc; (void)add;
    const uint d0 = (tgpig.x * 4u + (uint)sgitg) * 2u;
    if (d0 >= 5120u) return;
    const float2 bv = ds4_q8_wide_value2<256, false, true>(256ull * 34ull, src0, src1, d0, tiisg);
    if (tiisg == 0) {
        device float * dst_f32 = (device float *) dst;
        const float b0 = bv.x;
        const float b1 = bv.y;
        const float r00 = residual[d0],           r01 = residual[d0 + 5120u],
                    r02 = residual[d0 + 10240u],  r03 = residual[d0 + 15360u];
        const float r10 = residual[d0 + 1u],      r11 = residual[d0 + 5121u],
                    r12 = residual[d0 + 10241u],  r13 = residual[d0 + 15361u];
        FOR_UNROLL (uint dst_hc = 0u; dst_hc < 4u; ++dst_hc) {
            const float p  = post[dst_hc];
            const float c0 = comb[dst_hc + 0u];
            const float c1 = comb[dst_hc + 4u];
            const float c2 = comb[dst_hc + 8u];
            const float c3 = comb[dst_hc + 12u];
            float acc0 = b0 * p;
            acc0 += c0 * r00; acc0 += c1 * r01; acc0 += c2 * r02; acc0 += c3 * r03;
            dst_f32[d0 + dst_hc * 5120u] = ds4_bf16_round(acc0);
            float acc1 = b1 * p;
            acc1 += c0 * r10; acc1 += c1 * r11; acc1 += c2 * r12; acc1 += c3 * r13;
            dst_f32[d0 + 1u + dst_hc * 5120u] = ds4_bf16_round(acc1);
        }
    }
}

[[host_name("kernel_mul_mv_q8_0_f32_bf16in_k256_nr2")]]
kernel void kernel_mul_mv_q8_0_f32_bf16in_k256_nr2(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    (void)args;
    const uint d0 = (tgpig.x * 4u + (uint)sgitg) * 2u;
    if (d0 >= 5120u) return;
    const float2 bv = ds4_q8_wide_value2<256, true, false>(256ull * 34ull, src0, src1, d0, tiisg);
    if (tiisg == 0) {
        device float * dst_f32 = (device float *) dst;
        dst_f32[d0] = bv.x;
        dst_f32[d0 + 1u] = bv.y;
    }
}

[[host_name("kernel_mul_mv_q8_0_f32_bf16io_hc_expand4_k256_nr2")]]
kernel void kernel_mul_mv_q8_0_f32_bf16io_hc_expand4_k256_nr2(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        constant ds4_metal_args_mv_hc_expand4 & hc,
        device const float * add,
        device const float * residual,
        device const float * post,
        device const float * comb,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    (void)args; (void)hc; (void)add;
    const uint d0 = (tgpig.x * 4u + (uint)sgitg) * 2u;
    if (d0 >= 5120u) return;
    const float2 bv = ds4_q8_wide_value2<256, true, true>(256ull * 34ull, src0, src1, d0, tiisg);
    if (tiisg == 0) {
        device float * dst_f32 = (device float *) dst;
        const float b0 = bv.x;
        const float b1 = bv.y;
        const float r00 = residual[d0],           r01 = residual[d0 + 5120u],
                    r02 = residual[d0 + 10240u],  r03 = residual[d0 + 15360u];
        const float r10 = residual[d0 + 1u],      r11 = residual[d0 + 5121u],
                    r12 = residual[d0 + 10241u],  r13 = residual[d0 + 15361u];
        FOR_UNROLL (uint dst_hc = 0u; dst_hc < 4u; ++dst_hc) {
            const float p  = post[dst_hc];
            const float c0 = comb[dst_hc + 0u];
            const float c1 = comb[dst_hc + 4u];
            const float c2 = comb[dst_hc + 8u];
            const float c3 = comb[dst_hc + 12u];
            float acc0 = b0 * p;
            acc0 += c0 * r00; acc0 += c1 * r01; acc0 += c2 * r02; acc0 += c3 * r03;
            dst_f32[d0 + dst_hc * 5120u] = ds4_bf16_round(acc0);
            float acc1 = b1 * p;
            acc1 += c0 * r10; acc1 += c1 * r11; acc1 += c2 * r12; acc1 += c3 * r13;
            dst_f32[d0 + 1u + dst_hc * 5120u] = ds4_bf16_round(acc1);
        }
    }
}

[[host_name("kernel_mul_mv_q8_0_f32_bf16io_hc_expand4_k72")]]
kernel void kernel_mul_mv_q8_0_f32_bf16io_hc_expand4_k72(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        constant ds4_metal_args_mv_hc_expand4 & hc,
        device const float * add,
        device const float * residual,
        device const float * post,
        device const float * comb,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    (void)hc;
    const uint d = tgpig.x * 4u + (uint)sgitg;
    if (d >= 5120u) return;
    float block_v = ds4_q8_short_value<72, true>(args, src0, src1, tgpig, tiisg, sgitg);
    if (tiisg == 0) {
        block_v = ds4_bf16_round(block_v + add[d]);
        const float r0v = residual[d];
        const float r1v = residual[d + 5120u];
        const float r2v = residual[d + 10240u];
        const float r3v = residual[d + 15360u];
        device float * dst_f32 = (device float *) dst;
        for (uint dst_hc = 0u; dst_hc < 4u; ++dst_hc) {
            float acc = block_v * post[dst_hc];
            acc += comb[dst_hc + 0u] * r0v;
            acc += comb[dst_hc + 4u] * r1v;
            acc += comb[dst_hc + 8u] * r2v;
            acc += comb[dst_hc + 12u] * r3v;
            dst_f32[d + dst_hc * 5120u] = ds4_bf16_round(acc);
        }
    }
}

// Two Q8_0 matrices over one activation row in one dispatch: the leading
// threadgroups take the first matrix's row groups, the rest the second's.
[[host_name("kernel_mul_mv_q8_0_f32_bf16_pair")]]
kernel void kernel_mul_mv_q8_0_f32_bf16_pair(
        constant ds4_metal_args_mul_mv & args_a,
        constant ds4_metal_args_mul_mv & args_b,
        device const char * src0_a,
        device const char * src0_b,
        device const char * src1,
        device       char * dst_a,
        device       char * dst_b,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const uint groups_a = ((uint)args_a.ne01 + N_R0_Q8_0 - 1u) / N_R0_Q8_0;
    if (tgpig.x < groups_a) {
        kernel_mul_mv_q8_0_f32_impl<N_R0_Q8_0, constant ds4_metal_args_mul_mv &, true>(args_a, src0_a, src1, dst_a, shmem, tgpig, tiisg, sgitg);
    } else {
        tgpig.x -= groups_a;
        kernel_mul_mv_q8_0_f32_impl<N_R0_Q8_0, constant ds4_metal_args_mul_mv &, true>(args_b, src0_b, src1, dst_b, shmem, tgpig, tiisg, sgitg);
    }
}

/* The q_a/kv pair at its V4.1 decode shape (5120 -> 1280, 5120 -> 512) as literals. */
[[host_name("kernel_mul_mv_q8_0_f32_bf16_pair_qa_kv")]]
kernel void kernel_mul_mv_q8_0_f32_bf16_pair_qa_kv(
        constant ds4_metal_args_mul_mv & args_a,
        constant ds4_metal_args_mul_mv & args_b,
        device const char * src0_a,
        device const char * src0_b,
        device const char * src1,
        device       char * dst_a,
        device       char * dst_b,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    (void)args_a; (void)args_b;
    if (tgpig.x < 640u) {
        ds4_metal_args_mul_mv sa = ds4_q8_0_static_args(5120, 1280);
        kernel_mul_mv_q8_0_f32_impl<N_R0_Q8_0, thread ds4_metal_args_mul_mv &, true>(sa, src0_a, src1, dst_a, shmem, tgpig, tiisg, sgitg);
    } else {
        ds4_metal_args_mul_mv sa = ds4_q8_0_static_args(5120, 512);
        tgpig.x -= 640u;
        kernel_mul_mv_q8_0_f32_impl<N_R0_Q8_0, thread ds4_metal_args_mul_mv &, true>(sa, src0_b, src1, dst_b, shmem, tgpig, tiisg, sgitg);
    }
}

/* Coherent device memory access for cross-TG fusion within a single dispatch. */
static inline float ds4_dense_coherent_load(device const float *p) {
    return as_type<float>(atomic_load_explicit((device atomic_uint *)p, memory_order_relaxed));
}
static inline float4 ds4_dense_coherent_load4(device const float *p) {
    return float4(ds4_dense_coherent_load(p), ds4_dense_coherent_load(p + 1),
                  ds4_dense_coherent_load(p + 2), ds4_dense_coherent_load(p + 3));
}
static inline void ds4_dense_coherent_store(device float *p, float v) {
    atomic_store_explicit((device atomic_uint *)p, as_type<uint>(v), memory_order_relaxed);
}
static inline float4 ds4_dense_mul_exact(float4 a, float b) {
#pragma METAL fp math_mode(safe)
    return a * b;
}
static inline float ds4_dense_sum_dot(float4 x) {
    float s = 0.0f;
    s += dot(x, x);
    return s;
}

/* Barrier-free q_a/kv pair (5120 -> 1280, 5120 -> 512; nb=160 = 5*32) fused with
 * both RMS norms via per-projection last-TG atomic completion (0-ULP identical to
 * kernel_mul_mv_q8_0_f32_bf16_pair_qa_kv_nr2 + kernel_dsv41_norm_pair). */
[[host_name("kernel_mul_mv_q8_0_f32_bf16_pair_qa_kv_nr2_norm")]]
kernel void kernel_mul_mv_q8_0_f32_bf16_pair_qa_kv_nr2_norm(
        constant ds4_metal_args_mul_mv & args_a [[buffer(0)]],
        constant ds4_metal_args_mul_mv & args_b [[buffer(1)]],
        constant float & eps                    [[buffer(2)]],
        device const char * src0_a              [[buffer(3)]],
        device const char * src0_b              [[buffer(4)]],
        device const char * src1                [[buffer(5)]],
        device       char * dst_a               [[buffer(6)]],
        device       char * dst_b               [[buffer(7)]],
        device const float4 * norm_w_a          [[buffer(8)]],
        device const float4 * norm_w_b          [[buffer(9)]],
        device atomic_uint * completion         [[buffer(10)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const uint n0 = (uint)args_a.ne01;
    const uint n1 = (uint)args_b.ne01;
    const bool is_a = tgpig.x < 160u;
    const uint tg = is_a ? tgpig.x : (tgpig.x - 160u);
    const uint d0 = (tg * 4u + (uint)sgitg) * 2u;
    const float2 bv = ds4_q8_wide_value2<160, false, true>(
        160ull * 34ull, is_a ? src0_a : src0_b, src1, d0, tiisg);
    if (tiisg == 0) {
        device float * dst_f32 = (device float *)(is_a ? dst_a : dst_b);
        ds4_dense_coherent_store(dst_f32 + d0, bv.x);
        ds4_dense_coherent_store(dst_f32 + d0 + 1u, bv.y);
    }

    threadgroup uint is_last[1];
    threadgroup float sh[32];
    const uint comp_slot = is_a ? 0u : 16u;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (tiisg == 0 && sgitg == 0) {
        const uint expected = is_a ? 160u : 64u;
        const uint old = atomic_fetch_add_explicit(completion + comp_slot, 1u, memory_order_relaxed);
        is_last[0] = (old + 1u == expected) ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (!is_last[0]) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

    if (sgitg == 0) {
        sh[tiisg] = 0.0f;
    }
    if (is_a) {
        /* n0 = 1280, ne00_t = 320, ntg0 = 320 (10 logical SGs): simulate with 4 physical SGs. */
        const uint i0 = (uint)sgitg * 32u + (uint)tiisg;
        const uint i1 = ((uint)sgitg + 4u) * 32u + (uint)tiisg;
        const uint i2 = ((uint)sgitg + 8u) * 32u + (uint)tiisg;
        device const float * src_f = (device const float *)dst_a;
        const float4 x0 = ds4_dense_coherent_load4(src_f + 4u * i0);
        const float4 x1 = ds4_dense_coherent_load4(src_f + 4u * i1);
        const float4 x2 = (sgitg < 2) ? ds4_dense_coherent_load4(src_f + 4u * i2) : float4(0.0f);
        const float s0 = simd_sum(ds4_dense_sum_dot(x0));
        const float s1 = simd_sum(ds4_dense_sum_dot(x1));
        const float s2 = (sgitg < 2) ? simd_sum(ds4_dense_sum_dot(x2)) : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tiisg == 0) {
            sh[sgitg] = s0;
            sh[sgitg + 4u] = s1;
            if (sgitg < 2) sh[sgitg + 8u] = s2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float sumf = simd_sum(sh[tiisg]);
        const float mean = sumf / (int)n0;
        const float scale = 1.0f / sqrt(mean + eps);
        device float4 * dst4 = (device float4 *)dst_a;
        {
            float4 v = ds4_dense_mul_exact(x0, scale);
            v = v * norm_w_a[i0];
            dst4[i0] = ds4_bf16_round(v);
        }
        {
            float4 v = ds4_dense_mul_exact(x1, scale);
            v = v * norm_w_a[i1];
            dst4[i1] = ds4_bf16_round(v);
        }
        if (sgitg < 2) {
            float4 v = ds4_dense_mul_exact(x2, scale);
            v = v * norm_w_a[i2];
            dst4[i2] = ds4_bf16_round(v);
        }
    } else {
        /* n1 = 512, ne00_t = 128, ntg1 = 128 (4 physical SGs directly). */
        const uint i0 = (uint)sgitg * 32u + (uint)tiisg;
        device const float * src_f = (device const float *)dst_b;
        const float4 x0 = ds4_dense_coherent_load4(src_f + 4u * i0);
        const float s0 = simd_sum(ds4_dense_sum_dot(x0));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tiisg == 0) {
            sh[sgitg] = s0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float sumf = simd_sum(sh[tiisg]);
        const float mean = sumf / (int)n1;
        const float scale = 1.0f / sqrt(mean + eps);
        float4 v = ds4_dense_mul_exact(x0, scale);
        v = v * norm_w_b[i0];
        ((device float4 *)dst_b)[i0] = ds4_bf16_round(v);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg == 0 && sgitg == 0) {
        atomic_store_explicit(completion + comp_slot, 0u, memory_order_relaxed);
    }
}

/* Barrier-free q_a/kv pair (5120 -> 1280, 5120 -> 512; nb=160 = 5*32). */
[[host_name("kernel_mul_mv_q8_0_f32_bf16_pair_qa_kv_nr2")]]
kernel void kernel_mul_mv_q8_0_f32_bf16_pair_qa_kv_nr2(
        constant ds4_metal_args_mul_mv & args_a,
        constant ds4_metal_args_mul_mv & args_b,
        device const char * src0_a,
        device const char * src0_b,
        device const char * src1,
        device       char * dst_a,
        device       char * dst_b,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    (void)args_a; (void)args_b;
    const bool is_a = tgpig.x < 160u;
    const uint tg = is_a ? tgpig.x : (tgpig.x - 160u);
    const uint d0 = (tg * 4u + (uint)sgitg) * 2u;
    const float2 bv = ds4_q8_wide_value2<160, false, true>(
        160ull * 34ull, is_a ? src0_a : src0_b, src1, d0, tiisg);
    if (tiisg == 0) {
        device float * dst_f32 = (device float *)(is_a ? dst_a : dst_b);
        dst_f32[d0] = bv.x;
        dst_f32[d0 + 1u] = bv.y;
    }
}

// Q8_0 matvec whose output is this rank's TP partial in its slab slot: same
// K walk and reduction tree as kernel_mul_mv_q8_0_f32_impl, plus the checked
// poll-gate flag published by the last-arriving threadgroup (see
// kernel_dsv4_add2_f32_tp_flag_checked).  Writes exactly the values the plain
// kernel writes; the checksum is the integer sum of the stored words.
template<short NR0>
void kernel_dsv4_mul_mv_q8_0_f32_tp_flag_impl(
        constant ds4_metal_args_mul_mv & args,
        device atomic_uint & flag,
        device atomic_uint & check,
        constant uint & value,
        device atomic_uint * ctl,
        constant uint & ntg,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        threadgroup uint * ctl_shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;

    const int nb = args.ne00/QK8_0;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const float * y = (device const float *) (src1 + offset1);

    device const block_q8_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;

        ax[row] = (device const block_q8_0 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NQ);
    const short il = tiisg%(NW/NQ);

    const int ib0 = sgitg*NQ + ix;

    float yl[NQ];

    device const float * yb = y + ib0*QK8_0 + il*NQ;

    for (int ib = ib0; ib < nb; ib += NSG*NQ) {
        for (short i = 0; i < NQ; ++i) {
            yl[i] = yb[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const int8_t * qs = ax[row][ib].qs + il*NQ;

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NQ; ++i) {
                sumq += qs[i] * yl[i];
            }

            sumf[row] += sumq*ax[row][ib].d;
        }

        yb += NSG*NQ*QK8_0;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    // Reduce and write exactly as the plain kernel does, keeping the stored
    // words for the checksum.
    {
        constexpr short NWR = N_SIMDWIDTH;
        threadgroup float * shmem_f32[NR0];
        for (short row = 0; row < NR0; ++row) {
            shmem_f32[row] = (threadgroup float *) shmem + NWR*row;
            if (sgitg == 0) {
                shmem_f32[row][tiisg] = 0.0f;
            }
            sumf[row] = simd_sum(sumf[row]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (short row = 0; row < NR0; ++row) {
            if (tiisg == 0) {
                shmem_f32[row][sgitg] = sumf[row];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint words = 0u;
        for (short row = 0; row < NR0 && r0 + row < args.ne01; ++row) {
            float tot = simd_sum(shmem_f32[row][tiisg]);
            if (tiisg == 0 && sgitg == 0) {
                dst_f32[r0 + row] = tot;
                words += as_type<uint>(tot);
            }
        }
        // Publish: accumulate this threadgroup's words, then arrive; the
        // last arriver writes the checksum and the flag.
        if (tiisg == 0 && sgitg == 0) ctl_shmem[0] = words;
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        if (tiisg == 0 && sgitg == 0) {
            atomic_fetch_add_explicit(&ctl[1], ctl_shmem[0], memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_device);
        if (tiisg == 0 && sgitg == 0) {
            const uint old = atomic_fetch_add_explicit(&ctl[0], 1u, memory_order_relaxed);
            if (old + 1u == ntg) {
                const uint total = atomic_exchange_explicit(&ctl[1], 0u, memory_order_relaxed);
                atomic_store_explicit(&ctl[0], 0u, memory_order_relaxed);
                atomic_store_explicit(&check, total ^ (value * 0x9E3779B9u), memory_order_relaxed);
                atomic_store_explicit(&flag, value, memory_order_relaxed);
            }
        }
    }
}

[[host_name("kernel_dsv4_mul_mv_q8_0_f32_tp_flag_checked")]]
kernel void kernel_dsv4_mul_mv_q8_0_f32_tp_flag_checked(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device atomic_uint & flag,
        device atomic_uint & check,
        constant uint & value,
        device atomic_uint * ctl,
        constant uint & ntg,
        threadgroup  char * shmem [[threadgroup(0)]],
        threadgroup  uint * ctl_shmem [[threadgroup(1)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_dsv4_mul_mv_q8_0_f32_tp_flag_impl<N_R0_Q8_0>(
            args, flag, check, value, ctl, ntg, src0, src1, dst, shmem,
            ctl_shmem, tgpig, tiisg, sgitg);
}

// Decode Q-A/KV pair. Both projections consume the same activation row but
// have independent weight ranges and output extents. Keep the standalone Q8_0
// lane/block traversal and two-stage reduction verbatim for each bank; only
// the activation load and threadgroup scheduling are shared.
[[host_name("kernel_mul_mv_q8_0_f32_pair")]]
kernel void kernel_mul_mv_q8_0_f32_pair(
        constant ds4_metal_args_mul_mv & args0,
        constant ds4_metal_args_mul_mv & args1,
        device const char * src0_a,
        device const char * src0_b,
        device const char * src1,
        device       char * dst_a,
        device       char * dst_b,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_nsg;
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;
    constexpr short NR0 = N_R0_Q8_0;

    const int nb = args0.ne00 / QK8_0;
    const int r0 = tgpig.x * NR0;
    const bool active_a = r0 < args0.ne01;
    const bool active_b = r0 < args1.ne01;

    device const float *y = (device const float *)src1;
    device const block_q8_0 *ax_a[NR0];
    device const block_q8_0 *ax_b[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int out_row = r0 + row;
        ax_a[row] = active_a && out_row < args0.ne01
            ? (device const block_q8_0 *)(src0_a + (uint64_t)out_row * args0.nb01)
            : (device const block_q8_0 *)src0_a;
        ax_b[row] = active_b && out_row < args1.ne01
            ? (device const block_q8_0 *)(src0_b + (uint64_t)out_row * args1.nb01)
            : (device const block_q8_0 *)src0_b;
    }

    float suma[NR0] = { 0.f };
    float sumb[NR0] = { 0.f };

    const short ix = tiisg / (NW / NQ);
    const short il = tiisg % (NW / NQ);
    const int ib0 = sgitg * NQ + ix;
    float yl[NQ];
    device const float *yb = y + ib0 * QK8_0 + il * NQ;

    for (int ib = ib0; ib < nb; ib += NSG * NQ) {
        FOR_UNROLL (short i = 0; i < NQ; ++i) {
            yl[i] = yb[i];
        }

        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            const int out_row = r0 + row;
            if (active_a && out_row < args0.ne01) {
                device const int8_t *qs = ax_a[row][ib].qs + il * NQ;
                float sumq = 0.f;
                FOR_UNROLL (short i = 0; i < NQ; ++i) {
                    sumq += qs[i] * yl[i];
                }
                suma[row] += sumq * ax_a[row][ib].d;
            }
            if (active_b && out_row < args1.ne01) {
                device const int8_t *qs = ax_b[row][ib].qs + il * NQ;
                float sumq = 0.f;
                FOR_UNROLL (short i = 0; i < NQ; ++i) {
                    sumq += qs[i] * yl[i];
                }
                sumb[row] += sumq * ax_b[row][ib].d;
            }
        }

        yb += NSG * NQ * QK8_0;
    }

    threadgroup float *shared = (threadgroup float *)shmem;
    threadgroup float *sha[NR0];
    threadgroup float *shb[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        sha[row] = shared + NW * row;
        shb[row] = shared + NW * (NR0 + row);
        if (sgitg == 0) {
            sha[row][tiisg] = 0.0f;
            if (active_b) shb[row][tiisg] = 0.0f;
        }
        suma[row] = simd_sum(suma[row]);
        if (active_b) sumb[row] = simd_sum(sumb[row]);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        if (tiisg == 0) {
            sha[row][sgitg] = suma[row];
            if (active_b) shb[row][sgitg] = sumb[row];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float *out_a = (device float *)dst_a;
    device float *out_b = (device float *)dst_b;
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const float total_a = simd_sum(sha[row][tiisg]);
        if (tiisg == 0 && sgitg == 0) {
            const int out_row = r0 + row;
            if (active_a && out_row < args0.ne01) out_a[out_row] = total_a;
        }
        if (active_b) {
            const float total_b = simd_sum(shb[row][tiisg]);
            if (tiisg == 0 && sgitg == 0) {
                const int out_row = r0 + row;
                if (out_row < args1.ne01) out_b[out_row] = total_b;
            }
        }
    }
}

// Decode shared-expert gate/up projections followed by SwiGLU:
//
//     mid = silu(min(gate, limit)) * clamp(up, -limit, limit)
//
// DS4's shared expert uses two Q8_0 matrices with the same input row.  This
// kernel preserves the exact Q8_0 dot-product reduction shape for both
// projections, still writes gate/up for diagnostics, and derives `mid` in the
// same lane that owns the reduced output row.  The point is not to fuse two
// independent weight streams into one matmul; it is to remove the separate
// activation pass and its reread of the two 2048-wide rows.
template<short NR0, bool STORE_GATE_UP, bool ROUND_GATE_UP = false>
void kernel_dsv4_shared_gate_up_swiglu_q8_0_impl(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst_gate,
        device       char * dst_up,
        device       char * dst_mid,
        constant     float &clamp_value,
        threadgroup  char * shmem,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_nsg;
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;

    const int nb = args.ne00 / QK8_0;
    const int r0 = tgpig.x * NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im % args.ne12;
    const uint i13 = im / args.ne12;
    const uint64_t offset1 = r1 * args.nb11 + i12 * args.nb12 + i13 * args.nb13;
    device const float *y = (device const float *)(src1 + offset1);

    device const block_q8_0 *ag[NR0];
    device const block_q8_0 *au[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row) * args.nb01 +
                                 (i12 / args.r2) * args.nb02 +
                                 (i13 / args.r3) * args.nb03;
        ag[row] = (device const block_q8_0 *)((device const char *)src0_gate + offset0);
        au[row] = (device const block_q8_0 *)((device const char *)src0_up   + offset0);
    }

    float sumg[NR0] = { 0.f };
    float sumu[NR0] = { 0.f };

    const short ix = tiisg / (NW / NQ);
    const short il = tiisg % (NW / NQ);
    const int ib0 = sgitg * NQ + ix;
    float yl[NQ];
    device const float *yb = y + ib0 * QK8_0 + il * NQ;

    for (int ib = ib0; ib < nb; ib += NSG * NQ) {
        const float4 yl0 = float4(*(device const packed_float4 *)(yb + 0));
        const float4 yl1 = float4(*(device const packed_float4 *)(yb + 4));

        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            device const int8_t *qg = ag[row][ib].qs + il * NQ;
            device const int8_t *qu = au[row][ib].qs + il * NQ;
            const packed_char4 qga = *(device const packed_char4 *)(qg + 0);
            const packed_char4 qgb = *(device const packed_char4 *)(qg + 4);
            const packed_char4 qua = *(device const packed_char4 *)(qu + 0);
            const packed_char4 qub = *(device const packed_char4 *)(qu + 4);

            float sg = 0.f;
            float su = 0.f;
            sg += qga.x * yl0.x; sg += qga.y * yl0.y; sg += qga.z * yl0.z; sg += qga.w * yl0.w;
            sg += qgb.x * yl1.x; sg += qgb.y * yl1.y; sg += qgb.z * yl1.z; sg += qgb.w * yl1.w;
            su += qua.x * yl0.x; su += qua.y * yl0.y; su += qua.z * yl0.z; su += qua.w * yl0.w;
            su += qub.x * yl1.x; su += qub.y * yl1.y; su += qub.z * yl1.z; su += qub.w * yl1.w;

            sumg[row] += sg * ag[row][ib].d;
            sumu[row] += su * au[row][ib].d;
        }

        yb += NSG * NQ * QK8_0;
    }

    threadgroup float *shmem_f32 = (threadgroup float *)shmem;
    threadgroup float *sh_gate[NR0];
    threadgroup float *sh_up[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        sh_gate[row] = shmem_f32 + NW * row;
        sh_up[row]   = shmem_f32 + NW * (NR0 + row);
        if (sgitg == 0) {
            sh_gate[row][tiisg] = 0.0f;
            sh_up[row][tiisg] = 0.0f;
        }
        sumg[row] = simd_sum(sumg[row]);
        sumu[row] = simd_sum(sumu[row]);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        if (tiisg == 0) {
            sh_gate[row][sgitg] = sumg[row];
            sh_up[row][sgitg] = sumu[row];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float *gate_f32 = (device float *)dst_gate +
        (uint64_t)im * args.ne0 * args.ne1 + (uint64_t)r1 * args.ne0;
    device float *up_f32 = (device float *)dst_up +
        (uint64_t)im * args.ne0 * args.ne1 + (uint64_t)r1 * args.ne0;
    device float *mid_f32 = (device float *)dst_mid +
        (uint64_t)im * args.ne0 * args.ne1 + (uint64_t)r1 * args.ne0;

    FOR_UNROLL (short row = 0; row < NR0 && r0 + row < args.ne01; ++row) {
        const float gate = simd_sum(sh_gate[row][tiisg]);
        const float up = simd_sum(sh_up[row][tiisg]);
        if (tiisg == 0 && sgitg == 0) {
            const uint out_row = r0 + row;
            if (STORE_GATE_UP) {
                gate_f32[out_row] = gate;
                up_f32[out_row] = up;
            }
            float g = ROUND_GATE_UP ? ds4_bf16_round(gate) : gate;
            float u = ROUND_GATE_UP ? ds4_bf16_round(up) : up;
            if (clamp_value > 1.0e-6f) {
                g = min(g, clamp_value);
                u = clamp(u, -clamp_value, clamp_value);
            }
            const float silu = g / (1.0f + exp(-g));
            mid_f32[out_row] = silu * u;
        }
    }
}

[[host_name("kernel_dsv4_shared_gate_up_swiglu_q8_0")]]
kernel void kernel_dsv4_shared_gate_up_swiglu_q8_0(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst_gate,
        device       char * dst_up,
        device       char * dst_mid,
        constant     float &clamp_value,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_dsv4_shared_gate_up_swiglu_q8_0_impl<N_R0_Q8_0, true>(
            args, src0_gate, src0_up, src1, dst_gate, dst_up, dst_mid,
            clamp_value, shmem, tgpig, tiisg, sgitg);
}

// Same body as kernel_dsv4_shared_gate_up_swiglu_q8_0_impl with the row
// bound taken from a thread value instead of args.ne01 (GPU-decided lane
// count).  Arguments stay in constant memory.
template<short NR0, bool STORE_GATE_UP>
void kernel_dsv4_shared_gate_up_swiglu_q8_0_rows_impl(
        const int row_count,
        constant ds4_metal_args_mul_mv & args,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst_gate,
        device       char * dst_up,
        device       char * dst_mid,
        constant     float &clamp_value,
        threadgroup  char * shmem,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_nsg;
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;

    const int nb = args.ne00 / QK8_0;
    const int r0 = tgpig.x * NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im % args.ne12;
    const uint i13 = im / args.ne12;
    const uint64_t offset1 = r1 * args.nb11 + i12 * args.nb12 + i13 * args.nb13;
    device const float *y = (device const float *)(src1 + offset1);

    device const block_q8_0 *ag[NR0];
    device const block_q8_0 *au[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row) * args.nb01 +
                                 (i12 / args.r2) * args.nb02 +
                                 (i13 / args.r3) * args.nb03;
        ag[row] = (device const block_q8_0 *)((device const char *)src0_gate + offset0);
        au[row] = (device const block_q8_0 *)((device const char *)src0_up   + offset0);
    }

    float sumg[NR0] = { 0.f };
    float sumu[NR0] = { 0.f };

    const short ix = tiisg / (NW / NQ);
    const short il = tiisg % (NW / NQ);
    const int ib0 = sgitg * NQ + ix;
    float yl[NQ];
    device const float *yb = y + ib0 * QK8_0 + il * NQ;

    for (int ib = ib0; ib < nb; ib += NSG * NQ) {
        const float4 yl0 = float4(*(device const packed_float4 *)(yb + 0));
        const float4 yl1 = float4(*(device const packed_float4 *)(yb + 4));

        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            device const int8_t *qg = ag[row][ib].qs + il * NQ;
            device const int8_t *qu = au[row][ib].qs + il * NQ;
            const packed_char4 qga = *(device const packed_char4 *)(qg + 0);
            const packed_char4 qgb = *(device const packed_char4 *)(qg + 4);
            const packed_char4 qua = *(device const packed_char4 *)(qu + 0);
            const packed_char4 qub = *(device const packed_char4 *)(qu + 4);

            float sg = 0.f;
            float su = 0.f;
            sg += qga.x * yl0.x; sg += qga.y * yl0.y; sg += qga.z * yl0.z; sg += qga.w * yl0.w;
            sg += qgb.x * yl1.x; sg += qgb.y * yl1.y; sg += qgb.z * yl1.z; sg += qgb.w * yl1.w;
            su += qua.x * yl0.x; su += qua.y * yl0.y; su += qua.z * yl0.z; su += qua.w * yl0.w;
            su += qub.x * yl1.x; su += qub.y * yl1.y; su += qub.z * yl1.z; su += qub.w * yl1.w;

            sumg[row] += sg * ag[row][ib].d;
            sumu[row] += su * au[row][ib].d;
        }

        yb += NSG * NQ * QK8_0;
    }

    threadgroup float *shmem_f32 = (threadgroup float *)shmem;
    threadgroup float *sh_gate[NR0];
    threadgroup float *sh_up[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        sh_gate[row] = shmem_f32 + NW * row;
        sh_up[row]   = shmem_f32 + NW * (NR0 + row);
        if (sgitg == 0) {
            sh_gate[row][tiisg] = 0.0f;
            sh_up[row][tiisg] = 0.0f;
        }
        sumg[row] = simd_sum(sumg[row]);
        sumu[row] = simd_sum(sumu[row]);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        if (tiisg == 0) {
            sh_gate[row][sgitg] = sumg[row];
            sh_up[row][sgitg] = sumu[row];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float *gate_f32 = (device float *)dst_gate +
        (uint64_t)im * args.ne0 * args.ne1 + (uint64_t)r1 * args.ne0;
    device float *up_f32 = (device float *)dst_up +
        (uint64_t)im * args.ne0 * args.ne1 + (uint64_t)r1 * args.ne0;
    device float *mid_f32 = (device float *)dst_mid +
        (uint64_t)im * args.ne0 * args.ne1 + (uint64_t)r1 * args.ne0;

    FOR_UNROLL (short row = 0; row < NR0 && r0 + row < row_count; ++row) {
        const float gate = simd_sum(sh_gate[row][tiisg]);
        const float up = simd_sum(sh_up[row][tiisg]);
        if (tiisg == 0 && sgitg == 0) {
            const uint out_row = r0 + row;
            if (STORE_GATE_UP) {
                gate_f32[out_row] = gate;
                up_f32[out_row] = up;
            }
            float g = gate;
            float u = up;
            if (clamp_value > 1.0e-6f) {
                g = min(g, clamp_value);
                u = clamp(u, -clamp_value, clamp_value);
            }
            const float silu = g / (1.0f + exp(-g));
            mid_f32[out_row] = silu * u;
        }
    }
}

// Same K walk and reduction tree as kernel_mul_mv_q8_0_f32_impl with the
// K length taken from a thread value (GPU-decided lane count); the caller
// bumps src0 to the lane base inside every row.
template<short NR0>
void kernel_dsv4_shared_down_q8_0_k_impl(
        const int k_count,
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;

    const int nb = k_count/QK8_0;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const float * y = (device const float *) (src1 + offset1);

    device const block_q8_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;

        ax[row] = (device const block_q8_0 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NQ);
    const short il = tiisg%(NW/NQ);

    const int ib0 = sgitg*NQ + ix;

    float yl[NQ];

    device const float * yb = y + ib0*QK8_0 + il*NQ;

    for (int ib = ib0; ib < nb; ib += NSG*NQ) {
        for (short i = 0; i < NQ; ++i) {
            yl[i] = yb[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const int8_t * qs = ax[row][ib].qs + il*NQ;

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NQ; ++i) {
                sumq += qs[i] * yl[i];
            }

            sumf[row] += sumq*ax[row][ib].d;
        }

        yb += NSG*NQ*QK8_0;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);
}

// GPU-decided shared-expert lane split for two-rank TP decode.
//
// Routed experts are owned statically by expert id (ds4_tp_owns_expert), so
// the number of selected experts each rank streams changes per token (0..6
// of 6) while the shared expert used to be split in fixed halves.  The rank
// owning more selected experts is the critical path of the layer and the
// other rank idles at the gate.  Both ranks read the same selected ids, so
// every threadgroup recomputes the same partition without any host round
// trip: rank 0 takes lanes [0, lanes0), rank 1 takes [lanes0, shared_dim),
// lanes0 = shared_dim/2 + (n1 - n0) * shift * shared_dim, where n0/n1 count
// the selected experts owned by rank 0/1 and shift = routed expert bytes /
// (2 * shared expert bytes).  With the MXFP4 routed / Q8 shared mix of the
// V4 Flash file, one extra routed expert moves ~half of the shared expert to
// the other rank; one owning 4 of 6 hands over the whole shared expert and
// both ranks stream the same byte count.  shift_q16 == 0 reproduces the
// static halves bit-exactly.  The union of both ranges is always the full
// shared width, and a rank with zero lanes writes a zero partial.
typedef struct {
    int32_t tp_rank;
    int32_t tp_world;
    int32_t n_expert;
    int32_t n_expert_used;
    int32_t shared_dim;
    int32_t lane_granule;
    int32_t shift_q16;
} ds4_metal_shared_split_args;

static inline void ds4_shared_split_range(
        constant ds4_metal_shared_split_args &sp,
        device const int32_t *ids,
        thread int &base,
        thread int &count) {
    const int per_rank = sp.n_expert / sp.tp_world;
    int n0 = 0;
    for (int i = 0; i < sp.n_expert_used; ++i) {
        n0 += ids[i] < per_rank ? 1 : 0;
    }
    const int n1 = sp.n_expert_used - n0;
    // |n1 - n0| <= 64, shift_q16 <= 65536, shared_dim <= 32768: fits int64.
    const int64_t delta_q16 =
        (int64_t)(n1 - n0) * (int64_t)sp.shift_q16 * (int64_t)sp.shared_dim;
    const int delta = (int)(delta_q16 >= 0 ? (delta_q16 >> 16)
                                          : -((-delta_q16) >> 16));
    int lanes0 = sp.shared_dim / 2 + delta;
    lanes0 = clamp(lanes0, 0, sp.shared_dim);
    const int granule = sp.lane_granule;
    lanes0 = ((lanes0 + granule / 2) / granule) * granule;
    lanes0 = min(lanes0, sp.shared_dim);
    if (sp.tp_rank == 0) {
        base = 0;
        count = (int)lanes0;
    } else {
        base = (int)lanes0;
        count = sp.shared_dim - (int)lanes0;
    }
}

[[host_name("kernel_dsv4_shared_gate_up_swiglu_q8_0_split")]]
kernel void kernel_dsv4_shared_gate_up_swiglu_q8_0_split(
        constant ds4_metal_args_mul_mv & args,
        constant ds4_metal_shared_split_args & sp,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst_gate,
        device       char * dst_up,
        device       char * dst_mid,
        constant     float &clamp_value,
        device const char * ids,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    int base = 0;
    int count = 0;
    ds4_shared_split_range(sp, (device const int32_t *)ids, base, count);
    // Uniform per threadgroup: rows past this rank's lane count exit before
    // any barrier.  The grid always covers the full shared width.
    if ((int)tgpig.x * N_R0_Q8_0 >= count) return;
    const uint64_t lane_bytes = (uint64_t)base * (uint64_t)args.nb01;
    kernel_dsv4_shared_gate_up_swiglu_q8_0_rows_impl<N_R0_Q8_0, true>(
            count, args, src0_gate + lane_bytes, src0_up + lane_bytes, src1,
            dst_gate, dst_up, dst_mid, clamp_value, shmem,
            tgpig, tiisg, sgitg);
}

// Shared-expert down projection over this rank's lane range: the K slice
// starts at the lane base inside every Q8_0 row and runs for the lane
// count; the SwiGLU intermediate is compact at the buffer base.  A rank
// with no lanes runs an empty K loop and writes zeros for every row.
[[host_name("kernel_dsv4_shared_down_q8_0_split")]]
kernel void kernel_dsv4_shared_down_q8_0_split(
        constant ds4_metal_args_mul_mv & args,
        constant ds4_metal_shared_split_args & sp,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const char * ids,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    int base = 0;
    int count = 0;
    ds4_shared_split_range(sp, (device const int32_t *)ids, base, count);
    const uint64_t k_bytes = ((uint64_t)base / QK8_0) * (uint64_t)args.nb00;
    kernel_dsv4_shared_down_q8_0_k_impl<N_R0_Q8_0>(
            count, args, src0 + k_bytes, src1, dst, shmem, tgpig, tiisg, sgitg);
}

// Decode-only fusion of the router logits matvec (F16, embd -> n_expert)
// with the shared-expert gate/up SwiGLU (Q8_0, embd -> shared).  Both read
// the same normalized FFN input back to back; one dispatch removes one
// launch per decode layer.  Router threadgroups replicate
// kernel_mul_mv_f16_f32_4 (nsg=8, nr0=2); shared threadgroups host two
// virtual 4-simdgroup cohorts replicating
// kernel_dsv4_shared_gate_up_swiglu_q8_0 (nsg=4, nr0=2), including its
// per-row simd/shmem reduction trees.  Bit-exact by construction.
kernel void kernel_dsv4_router_shared_gate_up_q8_0(
        constant ds4_metal_args_mul_mv & args,
        constant ds4_metal_args_mul_mv & sargs,
        device const char * src0_router,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst_router,
        device       char * dst_gate,
        device       char * dst_up,
        device       char * dst_mid,
        constant     float &clamp_value,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NW = N_SIMDWIDTH;
    const uint router_tgs = ((uint)args.ne01 + 1u) / 2u;

    if (tgpig.x < router_tgs) {
        // Exact replica of kernel_mul_mv_f16_f32_4 with NSG=8, NR0=2.
        constexpr short NSG = 8;
        constexpr short NR0 = 2;
        constexpr short NB  = 32;
        constexpr short NF  = 16;
        constexpr short NF4 = NF/4;

        const int nb = args.ne00/NB;
        const int r0 = tgpig.x*NR0;

        device const float4 * y4 = (device const float4 *) src1;

        device const half4 * ax4[NR0];
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            ax4[row] = (device const half4 *)
                (src0_router + (uint64_t)(r0 + row)*args.nb01);
        }

        float sumf[NR0] = { 0.f };

        const short ix = tiisg/(NW/NF);
        const short il = tiisg%(NW/NF);
        const int ib0 = sgitg*NF + ix;

        device const float4 * yb4 = y4 + (ib0*NB + il*NF)/4;

        for (int ib = ib0; ib < nb; ib += NSG*NF) {
            float4 yl4[NF4];
            FOR_UNROLL (short i = 0; i < NF4; ++i) {
                yl4[i] = yb4[i];
            }

            FOR_UNROLL (short row = 0; row < NR0; row++) {
                device const half4 * xb4 = ax4[row] + (ib*NB + il*NF)/4;

                float sumq = 0.f;
                FOR_UNROLL (short i = 0; i < NF4; ++i) {
                    sumq += dot(float4(xb4[i]), yl4[i]);
                }

                sumf[row] += sumq;
            }

            yb4 += NSG*NF*NW/4;
        }

        device float * dst_f32 = (device float *) dst_router;
        helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01,
                                        tiisg, sgitg, shmem);
        return;
    }

    // Shared-expert part: two virtual nsg=4 cohorts per threadgroup, each an
    // exact replica of kernel_dsv4_shared_gate_up_swiglu_q8_0 (NR0=2).
    constexpr short NSG = 4;
    constexpr short NR0 = 2;
    constexpr short NQ  = 8;

    const uint   cohort = sgitg >> 2;
    const ushort vsg    = sgitg & 3u;
    const uint   vt     = (tgpig.x - router_tgs) * 2u + cohort;

    const int nb = sargs.ne00 / QK8_0;
    const int r0 = vt * NR0;

    device const float *y = (device const float *) src1;

    device const block_q8_0 *ag[NR0];
    device const block_q8_0 *au[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (uint64_t)(r0 + row) * sargs.nb01;
        ag[row] = (device const block_q8_0 *)(src0_gate + offset0);
        au[row] = (device const block_q8_0 *)(src0_up   + offset0);
    }

    float sumg[NR0] = { 0.f };
    float sumu[NR0] = { 0.f };

    const short ix = tiisg / (NW / NQ);
    const short il = tiisg % (NW / NQ);
    const int ib0 = vsg * NQ + ix;
    float yl[NQ];
    device const float *yb = y + ib0 * QK8_0 + il * NQ;

    for (int ib = ib0; ib < nb; ib += NSG * NQ) {
        const float4 yl0 = float4(*(device const packed_float4 *)(yb + 0));
        const float4 yl1 = float4(*(device const packed_float4 *)(yb + 4));

        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            device const int8_t *qg = ag[row][ib].qs + il * NQ;
            device const int8_t *qu = au[row][ib].qs + il * NQ;
            const packed_char4 qga = *(device const packed_char4 *)(qg + 0);
            const packed_char4 qgb = *(device const packed_char4 *)(qg + 4);
            const packed_char4 qua = *(device const packed_char4 *)(qu + 0);
            const packed_char4 qub = *(device const packed_char4 *)(qu + 4);

            float sg = 0.f;
            float su = 0.f;
            sg += qga.x * yl0.x; sg += qga.y * yl0.y; sg += qga.z * yl0.z; sg += qga.w * yl0.w;
            sg += qgb.x * yl1.x; sg += qgb.y * yl1.y; sg += qgb.z * yl1.z; sg += qgb.w * yl1.w;
            su += qua.x * yl0.x; su += qua.y * yl0.y; su += qua.z * yl0.z; su += qua.w * yl0.w;
            su += qub.x * yl1.x; su += qub.y * yl1.y; su += qub.z * yl1.z; su += qub.w * yl1.w;

            sumg[row] += sg * ag[row][ib].d;
            sumu[row] += su * au[row][ib].d;
        }

        yb += NSG * NQ * QK8_0;
    }

    threadgroup float *shmem_f32 = (threadgroup float *)shmem + cohort * (2*NR0*NW);
    threadgroup float *sh_gate[NR0];
    threadgroup float *sh_up[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        sh_gate[row] = shmem_f32 + NW * row;
        sh_up[row]   = shmem_f32 + NW * (NR0 + row);
        if (vsg == 0) {
            sh_gate[row][tiisg] = 0.0f;
            sh_up[row][tiisg] = 0.0f;
        }
        sumg[row] = simd_sum(sumg[row]);
        sumu[row] = simd_sum(sumu[row]);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        if (tiisg == 0) {
            sh_gate[row][vsg] = sumg[row];
            sh_up[row][vsg] = sumu[row];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float *gate_f32 = (device float *)dst_gate;
    device float *up_f32   = (device float *)dst_up;
    device float *mid_f32  = (device float *)dst_mid;

    FOR_UNROLL (short row = 0; row < NR0 && r0 + row < sargs.ne01; ++row) {
        const float gate = simd_sum(sh_gate[row][tiisg]);
        const float up = simd_sum(sh_up[row][tiisg]);
        if (tiisg == 0 && vsg == 0) {
            const uint out_row = r0 + row;
            gate_f32[out_row] = gate;
            up_f32[out_row] = up;
            float g = gate;
            float u = up;
            if (clamp_value > 1.0e-6f) {
                g = min(g, clamp_value);
                u = clamp(u, -clamp_value, clamp_value);
            }
            const float silu = g / (1.0f + exp(-g));
            mid_f32[out_row] = silu * u;
        }
    }
}


[[host_name("kernel_dsv4_shared_mid_swiglu_q8_0")]]
kernel void kernel_dsv4_shared_mid_swiglu_q8_0(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst_gate,
        device       char * dst_up,
        device       char * dst_mid,
        constant     float &clamp_value,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_dsv4_shared_gate_up_swiglu_q8_0_impl<N_R0_Q8_0, false>(
            args, src0_gate, src0_up, src1, dst_gate, dst_up, dst_mid,
            clamp_value, shmem, tgpig, tiisg, sgitg);
}

// The gate and up sums round to bf16 before the SwiGLU, as the separate
// bf16 matvecs would have stored them.
[[host_name("kernel_dsv4_shared_mid_swiglu_q8_0_bf16")]]
kernel void kernel_dsv4_shared_mid_swiglu_q8_0_bf16(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst_gate,
        device       char * dst_up,
        device       char * dst_mid,
        constant     float &clamp_value,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_dsv4_shared_gate_up_swiglu_q8_0_impl<N_R0_Q8_0, false, true>(
            args, src0_gate, src0_up, src1, dst_gate, dst_up, dst_mid,
            clamp_value, shmem, tgpig, tiisg, sgitg);
}

/* Barrier-free V4.1 shared gate/up + SwiGLU (5120 -> 2304, nb=160 = 5*32).
 * Each physical simdgroup computes 2 rows (gate0, up0, gate1, up1) with 4 logical
 * partial accumulators matching NSG=4, NR0=2 bit-for-bit, zero barriers/shmem. */
[[host_name("kernel_dsv4_shared_mid_swiglu_q8_0_bf16_k160_nr2")]]
kernel void kernel_dsv4_shared_mid_swiglu_q8_0_bf16_k160_nr2(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst_gate,
        device       char * dst_up,
        device       char * dst_mid,
        constant     float &clamp_value,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    (void)dst_gate; (void)dst_up;
    const uint d0 = (tgpig.x * 4u + (uint)sgitg) * 2u;
    if (d0 >= (uint)args.ne01) return;
    constexpr uint64_t nb01 = 160ull * 34ull;
    device const block_q8_0 *ag0 = (device const block_q8_0 *)(src0_gate + (uint64_t)d0 * nb01);
    device const block_q8_0 *au0 = (device const block_q8_0 *)(src0_up   + (uint64_t)d0 * nb01);
    device const block_q8_0 *ag1 = (device const block_q8_0 *)(src0_gate + (uint64_t)(d0 + 1u) * nb01);
    device const block_q8_0 *au1 = (device const block_q8_0 *)(src0_up   + (uint64_t)(d0 + 1u) * nb01);
    device const float *x = (device const float *)src1;
    const short ix = tiisg >> 2;
    const short il = tiisg & 3;
    float pg0[4] = {0.f, 0.f, 0.f, 0.f};
    float pu0[4] = {0.f, 0.f, 0.f, 0.f};
    float pg1[4] = {0.f, 0.f, 0.f, 0.f};
    float pu1[4] = {0.f, 0.f, 0.f, 0.f};
    for (short k = 0; k < 5; ++k) {
        FOR_UNROLL (short s = 0; s < 4; ++s) {
            const short ib = (k * 4 + s) * 8 + ix;
            const uint x_off = (uint)(ib * 32 + il * 8);
            const float4 yl0 = float4(*(device const packed_float4 *)(x + x_off));
            const float4 yl1 = float4(*(device const packed_float4 *)(x + x_off + 4u));

            const packed_char4 g0a = *(device const packed_char4 *)(ag0[ib].qs + il * 8);
            const packed_char4 g0b = *(device const packed_char4 *)(ag0[ib].qs + il * 8 + 4);
            const half dg0 = ag0[ib].d;
            const packed_char4 u0a = *(device const packed_char4 *)(au0[ib].qs + il * 8);
            const packed_char4 u0b = *(device const packed_char4 *)(au0[ib].qs + il * 8 + 4);
            const half du0 = au0[ib].d;

            float sg0 = 0.f, su0 = 0.f;
            sg0 += g0a.x * yl0.x; sg0 += g0a.y * yl0.y; sg0 += g0a.z * yl0.z; sg0 += g0a.w * yl0.w;
            sg0 += g0b.x * yl1.x; sg0 += g0b.y * yl1.y; sg0 += g0b.z * yl1.z; sg0 += g0b.w * yl1.w;
            su0 += u0a.x * yl0.x; su0 += u0a.y * yl0.y; su0 += u0a.z * yl0.z; su0 += u0a.w * yl0.w;
            su0 += u0b.x * yl1.x; su0 += u0b.y * yl1.y; su0 += u0b.z * yl1.z; su0 += u0b.w * yl1.w;
            pg0[s] += sg0 * dg0;
            pu0[s] += su0 * du0;

            const packed_char4 g1a = *(device const packed_char4 *)(ag1[ib].qs + il * 8);
            const packed_char4 g1b = *(device const packed_char4 *)(ag1[ib].qs + il * 8 + 4);
            const half dg1 = ag1[ib].d;
            const packed_char4 u1a = *(device const packed_char4 *)(au1[ib].qs + il * 8);
            const packed_char4 u1b = *(device const packed_char4 *)(au1[ib].qs + il * 8 + 4);
            const half du1 = au1[ib].d;

            float sg1 = 0.f, su1 = 0.f;
            sg1 += g1a.x * yl0.x; sg1 += g1a.y * yl0.y; sg1 += g1a.z * yl0.z; sg1 += g1a.w * yl0.w;
            sg1 += g1b.x * yl1.x; sg1 += g1b.y * yl1.y; sg1 += g1b.z * yl1.z; sg1 += g1b.w * yl1.w;
            su1 += u1a.x * yl0.x; su1 += u1a.y * yl0.y; su1 += u1a.z * yl0.z; su1 += u1a.w * yl0.w;
            su1 += u1b.x * yl1.x; su1 += u1b.y * yl1.y; su1 += u1b.z * yl1.z; su1 += u1b.w * yl1.w;
            pg1[s] += sg1 * dg1;
            pu1[s] += su1 * du1;
        }
    }
    FOR_UNROLL (short i = 0; i < 4; ++i) {
        pg0[i] = simd_sum(pg0[i]);
        pu0[i] = simd_sum(pu0[i]);
        pg1[i] = simd_sum(pg1[i]);
        pu1[i] = simd_sum(pu1[i]);
    }
    const float gate0 = simd_sum(tiisg < 4 ? pg0[tiisg] : 0.f);
    const float up0   = simd_sum(tiisg < 4 ? pu0[tiisg] : 0.f);
    const float gate1 = simd_sum(tiisg < 4 ? pg1[tiisg] : 0.f);
    const float up1   = simd_sum(tiisg < 4 ? pu1[tiisg] : 0.f);
    if (tiisg == 0) {
        device float *mid_f32 = (device float *)dst_mid;
        float g0 = ds4_bf16_round(gate0), u0 = ds4_bf16_round(up0);
        float g1 = ds4_bf16_round(gate1), u1 = ds4_bf16_round(up1);
        if (clamp_value > 1.0e-6f) {
            g0 = min(g0, clamp_value); u0 = clamp(u0, -clamp_value, clamp_value);
            g1 = min(g1, clamp_value); u1 = clamp(u1, -clamp_value, clamp_value);
        }
        mid_f32[d0] = (g0 / (1.0f + exp(-g0))) * u0;
        if (d0 + 1u < (uint)args.ne01) {
            mid_f32[d0 + 1u] = (g1 / (1.0f + exp(-g1))) * u1;
        }
    }
}

/* Same as kernel_dsv4_shared_mid_swiglu_q8_0_bf16_k160_nr2, rounding mid to BF16 once
 * on write so shared_down (k72_nr2) does not redundantly round it 2,560 times. */
[[host_name("kernel_dsv4_shared_mid_swiglu_q8_0_bf16out_k160_nr2")]]
kernel void kernel_dsv4_shared_mid_swiglu_q8_0_bf16out_k160_nr2(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst_gate,
        device       char * dst_up,
        device       char * dst_mid,
        constant     float &clamp_value,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    (void)dst_gate; (void)dst_up;
    const uint d0 = (tgpig.x * 4u + (uint)sgitg) * 2u;
    if (d0 >= (uint)args.ne01) return;
    constexpr uint64_t nb01 = 160ull * 34ull;
    device const block_q8_0 *ag0 = (device const block_q8_0 *)(src0_gate + (uint64_t)d0 * nb01);
    device const block_q8_0 *ag1 = (device const block_q8_0 *)(src0_gate + (uint64_t)(d0 + 1u) * nb01);
    device const block_q8_0 *au0 = (device const block_q8_0 *)(src0_up   + (uint64_t)d0 * nb01);
    device const block_q8_0 *au1 = (device const block_q8_0 *)(src0_up   + (uint64_t)(d0 + 1u) * nb01);
    device const float *x = (device const float *)src1;
    const short ix = tiisg >> 2, il = tiisg & 3;
    float pg0[4] = {0.f, 0.f, 0.f, 0.f}, pu0[4] = {0.f, 0.f, 0.f, 0.f};
    float pg1[4] = {0.f, 0.f, 0.f, 0.f}, pu1[4] = {0.f, 0.f, 0.f, 0.f};
    for (short k = 0; k < 5; ++k) {
        FOR_UNROLL (short s = 0; s < 4; ++s) {
            const short ib = (k * 4 + s) * 8 + ix;
            const uint x_off = (uint)(ib * 32 + il * 8);
            const float4 yl0 = float4(*(device const packed_float4 *)(x + x_off));
            const float4 yl1 = float4(*(device const packed_float4 *)(x + x_off + 4u));

            const packed_char4 g0a = *(device const packed_char4 *)(ag0[ib].qs + il * 8);
            const packed_char4 g0b = *(device const packed_char4 *)(ag0[ib].qs + il * 8 + 4);
            const half dg0 = ag0[ib].d;
            const packed_char4 u0a = *(device const packed_char4 *)(au0[ib].qs + il * 8);
            const packed_char4 u0b = *(device const packed_char4 *)(au0[ib].qs + il * 8 + 4);
            const half du0 = au0[ib].d;

            float sg0 = 0.f, su0 = 0.f;
            sg0 += g0a.x * yl0.x; sg0 += g0a.y * yl0.y; sg0 += g0a.z * yl0.z; sg0 += g0a.w * yl0.w;
            sg0 += g0b.x * yl1.x; sg0 += g0b.y * yl1.y; sg0 += g0b.z * yl1.z; sg0 += g0b.w * yl1.w;
            su0 += u0a.x * yl0.x; su0 += u0a.y * yl0.y; su0 += u0a.z * yl0.z; su0 += u0a.w * yl0.w;
            su0 += u0b.x * yl1.x; su0 += u0b.y * yl1.y; su0 += u0b.z * yl1.z; su0 += u0b.w * yl1.w;
            pg0[s] += sg0 * dg0;
            pu0[s] += su0 * du0;

            const packed_char4 g1a = *(device const packed_char4 *)(ag1[ib].qs + il * 8);
            const packed_char4 g1b = *(device const packed_char4 *)(ag1[ib].qs + il * 8 + 4);
            const half dg1 = ag1[ib].d;
            const packed_char4 u1a = *(device const packed_char4 *)(au1[ib].qs + il * 8);
            const packed_char4 u1b = *(device const packed_char4 *)(au1[ib].qs + il * 8 + 4);
            const half du1 = au1[ib].d;

            float sg1 = 0.f, su1 = 0.f;
            sg1 += g1a.x * yl0.x; sg1 += g1a.y * yl0.y; sg1 += g1a.z * yl0.z; sg1 += g1a.w * yl0.w;
            sg1 += g1b.x * yl1.x; sg1 += g1b.y * yl1.y; sg1 += g1b.z * yl1.z; sg1 += g1b.w * yl1.w;
            su1 += u1a.x * yl0.x; su1 += u1a.y * yl0.y; su1 += u1a.z * yl0.z; su1 += u1a.w * yl0.w;
            su1 += u1b.x * yl1.x; su1 += u1b.y * yl1.y; su1 += u1b.z * yl1.z; su1 += u1b.w * yl1.w;
            pg1[s] += sg1 * dg1;
            pu1[s] += su1 * du1;
        }
    }
    FOR_UNROLL (short i = 0; i < 4; ++i) {
        pg0[i] = simd_sum(pg0[i]);
        pu0[i] = simd_sum(pu0[i]);
        pg1[i] = simd_sum(pg1[i]);
        pu1[i] = simd_sum(pu1[i]);
    }
    const float gate0 = simd_sum(tiisg < 4 ? pg0[tiisg] : 0.f);
    const float up0   = simd_sum(tiisg < 4 ? pu0[tiisg] : 0.f);
    const float gate1 = simd_sum(tiisg < 4 ? pg1[tiisg] : 0.f);
    const float up1   = simd_sum(tiisg < 4 ? pu1[tiisg] : 0.f);
    if (tiisg == 0) {
        device float *mid_f32 = (device float *)dst_mid;
        float g0 = ds4_bf16_round(gate0), u0 = ds4_bf16_round(up0);
        float g1 = ds4_bf16_round(gate1), u1 = ds4_bf16_round(up1);
        if (clamp_value > 1.0e-6f) {
            g0 = min(g0, clamp_value); u0 = clamp(u0, -clamp_value, clamp_value);
            g1 = min(g1, clamp_value); u1 = clamp(u1, -clamp_value, clamp_value);
        }
        mid_f32[d0] = ds4_bf16_round((g0 / (1.0f + exp(-g0))) * u0);
        if (d0 + 1u < (uint)args.ne01) {
            mid_f32[d0 + 1u] = ds4_bf16_round((g1 / (1.0f + exp(-g1))) * u1);
        }
    }
}

// A few rows of the bf16 shared expert: grid x is the row so that the rows'
// threadgroups for the same weight rows run back to back.
[[host_name("kernel_dsv4_shared_mid_swiglu_q8_0_bf16_rows")]]
kernel void kernel_dsv4_shared_mid_swiglu_q8_0_bf16_rows(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst_gate,
        device       char * dst_up,
        device       char * dst_mid,
        constant     float &clamp_value,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_dsv4_shared_gate_up_swiglu_q8_0_impl<N_R0_Q8_0, false, true>(
            args, src0_gate, src0_up, src1, dst_gate, dst_up, dst_mid,
            clamp_value, shmem, uint3(tgpig.y, tgpig.x, tgpig.z), tiisg, sgitg);
}

// Y-hoisted multi-token exact shared-expert gate+up+SwiGLU (bf16 rounded):
// NR0=4 rows (8 weight rows gate+up per y load) x NT=2 tokens (~37 regs -> full occupancy).
[[host_name("kernel_dsv4_shared_mid_swiglu_q8_0_bf16_yhoist_rows4_tok2")]]
kernel void kernel_dsv4_shared_mid_swiglu_q8_0_bf16_yhoist_rows4_tok2(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst_gate,
        device       char * dst_up,
        device       char * dst_mid,
        constant     float &clamp_value,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    (void)dst_gate; (void)dst_up;
    const short NSG = FC_mul_mv_nsg;
    constexpr short NW  = N_SIMDWIDTH;
    constexpr short NQ  = 8;
    constexpr short NR0 = 4;
    constexpr short NT  = 2;

    const int nb = args.ne00 / QK8_0;
    const int t0 = (int)tgpig.x * NT;
    const int r0 = (int)tgpig.y * NR0;
    if (r0 >= args.ne01 || t0 >= args.ne11) return;
    const int nt = min((int)NT, args.ne11 - t0);
    const bool full_rows = (r0 + (int)NR0 <= args.ne01);

    const short ix = tiisg / (NW / NQ);
    const short il = tiisg % (NW / NQ);
    const int ib0 = sgitg * NQ + ix;

    float sumg[NR0][NT];
    float sumu[NR0][NT];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            sumg[row][t] = 0.f;
            sumu[row][t] = 0.f;
        }
    }

    device const char * ag0 = src0_gate + (uint64_t)r0 * args.nb01;
    device const char * au0 = src0_up   + (uint64_t)r0 * args.nb01;
    device const char * y_base = src1 + (uint64_t)t0 * args.nb11;
    for (int ib = ib0; ib < nb; ib += NSG * NQ) {
        const uint64_t x_off = (uint64_t)(ib * QK8_0 + il * NQ) * sizeof(float);
        float4 y0[NT], y1[NT];
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            const int tt = min((int)t, nt - 1);
            device const float * yb = (device const float *)(y_base + (uint64_t)tt * args.nb11 + x_off);
            y0[t] = *(device const float4 *)(yb + 0);
            y1[t] = *(device const float4 *)(yb + 4);
        }
        device const block_q8_0 * bg0 = (device const block_q8_0 *)ag0 + ib;
        device const block_q8_0 * bu0 = (device const block_q8_0 *)au0 + ib;
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            const uint64_t r_off = full_rows
                ? ((uint64_t)row * args.nb01)
                : ((uint64_t)min((int)row, args.ne01 - 1 - r0) * args.nb01);
            device const block_q8_0 * bg = (device const block_q8_0 *)((device const char *)bg0 + r_off);
            device const block_q8_0 * bu = (device const block_q8_0 *)((device const char *)bu0 + r_off);
            device const int8_t * qg = bg->qs + il * NQ;
            device const int8_t * qu = bu->qs + il * NQ;
            const float4 wga = float4(*(device const packed_char4 *)(qg + 0));
            const float4 wgb = float4(*(device const packed_char4 *)(qg + 4));
            const float dg  = (float)bg->d;
            const float4 wua = float4(*(device const packed_char4 *)(qu + 0));
            const float4 wub = float4(*(device const packed_char4 *)(qu + 4));
            const float du  = (float)bu->d;
            FOR_UNROLL (short t = 0; t < NT; ++t) {
                float sg = 0.f, su = 0.f;
                sg += wga.x * y0[t].x; sg += wga.y * y0[t].y; sg += wga.z * y0[t].z; sg += wga.w * y0[t].w;
                sg += wgb.x * y1[t].x; sg += wgb.y * y1[t].y; sg += wgb.z * y1[t].z; sg += wgb.w * y1[t].w;
                su += wua.x * y0[t].x; su += wua.y * y0[t].y; su += wua.z * y0[t].z; su += wua.w * y0[t].w;
                su += wub.x * y1[t].x; su += wub.y * y1[t].y; su += wub.z * y1[t].z; su += wub.w * y1[t].w;
                sumg[row][t] += sg * dg;
                sumu[row][t] += su * du;
            }
        }
    }

    threadgroup float * sh_gate = (threadgroup float *)shmem;
    threadgroup float * sh_up   = sh_gate + NT * NR0 * NSG;
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        if (t < nt) {
            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                const float sg = simd_sum(sumg[row][t]);
                const float su = simd_sum(sumu[row][t]);
                if (tiisg == 0) {
                    const uint idx = ((uint)t * (uint)NR0 + (uint)row) * (uint)NSG + (uint)sgitg;
                    sh_gate[idx] = sg;
                    sh_up  [idx] = su;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float c = clamp_value;
    for (short t = (short)sgitg; t < nt; t += NSG) {
        device float * mid_f32 = (device float *)dst_mid + (uint64_t)(t0 + t) * args.ne0;
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            if (r0 + row < args.ne01) {
                const uint idx = ((uint)t * (uint)NR0 + (uint)row) * (uint)NSG;
                const float vg = (tiisg < (ushort)NSG) ? sh_gate[idx + (uint)tiisg] : 0.0f;
                const float vu = (tiisg < (ushort)NSG) ? sh_up  [idx + (uint)tiisg] : 0.0f;
                const float gate = simd_sum(vg);
                const float up   = simd_sum(vu);
                if (tiisg == 0) {
                    float g = ds4_bf16_round(gate);
                    float u = ds4_bf16_round(up);
                    if (c > 1.0e-6f) {
                        g = min(g, c);
                        u = clamp(u, -c, c);
                    }
                    const float silu = g / (1.0f + exp(-g));
                    mid_f32[r0 + row] = silu * u;
                }
            }
        }
    }
}

// Barrier-free multi-token exact shared-expert gate+up+SwiGLU (bf16 rounded):
// Each physical SG owns NR0=2 output rows (4 weight rows gate+up) x NT=2 tokens, zero shmem/barriers.
[[host_name("kernel_dsv4_shared_mid_swiglu_q8_0_bf16_bf_rows2_tok2")]]
kernel void kernel_dsv4_shared_mid_swiglu_q8_0_bf16_bf_rows2_tok2(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst_gate,
        device       char * dst_up,
        device       char * dst_mid,
        constant     float &clamp_value,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    (void)dst_gate; (void)dst_up;
    const short NSG = FC_mul_mv_nsg;
    constexpr short NW  = N_SIMDWIDTH;
    constexpr short NQ  = 8;
    constexpr short NR0 = 2;
    constexpr short NT  = 2;

    const int nb = args.ne00 / QK8_0;
    const int t0 = (int)tgpig.x * NT;
    const int r0 = ((int)tgpig.y * (int)NSG + (int)sgitg) * NR0;
    if (r0 >= args.ne01 || t0 >= args.ne11) return;
    const int nt = min((int)NT, args.ne11 - t0);
    const bool full_rows = (r0 + (int)NR0 <= args.ne01);

    const short ix = tiisg / (NW / NQ);
    const short il = tiisg % (NW / NQ);

    float partg[NR0][NT];
    float partu[NR0][NT];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            partg[row][t] = 0.f;
            partu[row][t] = 0.f;
        }
    }

    device const char * ag0 = src0_gate + (uint64_t)r0 * args.nb01;
    device const char * au0 = src0_up   + (uint64_t)r0 * args.nb01;
    device const char * y_base = src1 + (uint64_t)t0 * args.nb11;

    #pragma clang loop unroll(disable)
    for (int lsg = 0; lsg < 4; ++lsg) {
        float accg[NR0][NT];
        float accu[NR0][NT];
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            FOR_UNROLL (short t = 0; t < NT; ++t) {
                accg[row][t] = 0.f;
                accu[row][t] = 0.f;
            }
        }
        for (int ib = lsg * NQ + ix; ib < nb; ib += 4 * NQ) {
            const uint64_t x_off = (uint64_t)(ib * QK8_0 + il * NQ) * sizeof(float);
            float4 y0[NT], y1[NT];
            FOR_UNROLL (short t = 0; t < NT; ++t) {
                const int tt = min((int)t, nt - 1);
                device const float * yb = (device const float *)(y_base + (uint64_t)tt * args.nb11 + x_off);
                y0[t] = *(device const float4 *)(yb + 0);
                y1[t] = *(device const float4 *)(yb + 4);
            }
            device const block_q8_0 * bg0 = (device const block_q8_0 *)ag0 + ib;
            device const block_q8_0 * bu0 = (device const block_q8_0 *)au0 + ib;
            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                const uint64_t r_off = full_rows
                    ? ((uint64_t)row * args.nb01)
                    : ((uint64_t)min((int)row, args.ne01 - 1 - r0) * args.nb01);
                device const block_q8_0 * bg = (device const block_q8_0 *)((device const char *)bg0 + r_off);
                device const block_q8_0 * bu = (device const block_q8_0 *)((device const char *)bu0 + r_off);
                device const int8_t * qg = bg->qs + il * NQ;
                device const int8_t * qu = bu->qs + il * NQ;
                const float4 wga = float4(*(device const packed_char4 *)(qg + 0));
                const float4 wgb = float4(*(device const packed_char4 *)(qg + 4));
                const float  dg  = (float)bg->d;
                const float4 wua = float4(*(device const packed_char4 *)(qu + 0));
                const float4 wub = float4(*(device const packed_char4 *)(qu + 4));
                const float  du  = (float)bu->d;
                FOR_UNROLL (short t = 0; t < NT; ++t) {
                    float sg = 0.f, su = 0.f;
                    sg += wga.x * y0[t].x; sg += wga.y * y0[t].y; sg += wga.z * y0[t].z; sg += wga.w * y0[t].w;
                    sg += wgb.x * y1[t].x; sg += wgb.y * y1[t].y; sg += wgb.z * y1[t].z; sg += wgb.w * y1[t].w;
                    su += wua.x * y0[t].x; su += wua.y * y0[t].y; su += wua.z * y0[t].z; su += wua.w * y0[t].w;
                    su += wub.x * y1[t].x; su += wub.y * y1[t].y; su += wub.z * y1[t].z; su += wub.w * y1[t].w;
                    accg[row][t] += sg * dg;
                    accu[row][t] += su * du;
                }
            }
        }
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            FOR_UNROLL (short t = 0; t < NT; ++t) {
                const float sg = simd_sum(accg[row][t]);
                const float su = simd_sum(accu[row][t]);
                if ((int)tiisg == lsg) {
                    partg[row][t] = sg;
                    partu[row][t] = su;
                }
            }
        }
    }

    const float c = clamp_value;
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        if (t < nt) {
            device float * mid_f32 = (device float *)dst_mid + (uint64_t)(t0 + t) * args.ne0;
            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                const float gate = simd_sum(partg[row][t]);
                const float up   = simd_sum(partu[row][t]);
                if (tiisg == 0 && r0 + row < args.ne01) {
                    float g = ds4_bf16_round(gate);
                    float u = ds4_bf16_round(up);
                    if (c > 1.0e-6f) {
                        g = min(g, c);
                        u = clamp(u, -c, c);
                    }
                    const float silu = g / (1.0f + exp(-g));
                    mid_f32[r0 + row] = silu * u;
                }
            }
        }
    }
}

// Multi-token exact shared-expert gate+up+SwiGLU (bf16 rounded):
// NR0=2 output rows x up to NT=8 tokens per threadgroup; tgpig.x = tok_tile, tgpig.y = row_tile.
// Every array index is compile-time constant via FOR_UNROLL -> zero stack spills.
[[host_name("kernel_dsv4_shared_mid_swiglu_q8_0_bf16_rows2_tok8")]]
kernel void kernel_dsv4_shared_mid_swiglu_q8_0_bf16_rows2_tok8(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst_gate,
        device       char * dst_up,
        device       char * dst_mid,
        constant     float &clamp_value,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    (void)dst_gate; (void)dst_up;
    const short NSG = FC_mul_mv_nsg;
    constexpr short NW  = N_SIMDWIDTH;
    constexpr short NQ  = 8;
    constexpr short NR0 = 2;
    constexpr short NT  = 8;

    const int nb = args.ne00 / QK8_0;
    const int t0 = (int)tgpig.x * NT;
    const int r0 = (int)tgpig.y * NR0;
    if (r0 >= args.ne01 || t0 >= args.ne11) return;
    const int nt = min((int)NT, args.ne11 - t0);

    device const block_q8_0 * ag[NR0];
    device const block_q8_0 * au[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int rr = min(r0 + (int)row, args.ne01 - 1);
        ag[row] = (device const block_q8_0 *)(src0_gate + (uint64_t)rr * args.nb01);
        au[row] = (device const block_q8_0 *)(src0_up   + (uint64_t)rr * args.nb01);
    }

    const short ix = tiisg / (NW / NQ);
    const short il = tiisg % (NW / NQ);
    const int ib0 = sgitg * NQ + ix;

    float sumg[NT][NR0];
    float sumu[NT][NR0];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            sumg[t][row] = 0.f;
            sumu[t][row] = 0.f;
        }
    }

    device const char * y_base = src1 + (uint64_t)t0 * args.nb11;
    if (nt == NT) {
        for (int ib = ib0; ib < nb; ib += NSG * NQ) {
            half4 hga[NR0], hgb[NR0], hua[NR0], hub[NR0];
            float dg[NR0], du[NR0];
            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                device const int8_t * qg = ag[row][ib].qs + il * NQ;
                device const int8_t * qu = au[row][ib].qs + il * NQ;
                hga[row] = half4(*(device const packed_char4 *)(qg + 0));
                hgb[row] = half4(*(device const packed_char4 *)(qg + 4));
                dg[row]  = (float)ag[row][ib].d;
                hua[row] = half4(*(device const packed_char4 *)(qu + 0));
                hub[row] = half4(*(device const packed_char4 *)(qu + 4));
                du[row]  = (float)au[row][ib].d;
            }
            const uint64_t x_off = (uint64_t)(ib * QK8_0 + il * NQ) * sizeof(float);
            FOR_UNROLL (short t = 0; t < NT; ++t) {
                device const float * yb = (device const float *)(y_base + (uint64_t)t * args.nb11 + x_off);
                const float4 y0 = *(device const float4 *)(yb + 0);
                const float4 y1 = *(device const float4 *)(yb + 4);
                FOR_UNROLL (short row = 0; row < NR0; ++row) {
                    float sg = 0.f, su = 0.f;
                    sg += (float)hga[row].x * y0.x; sg += (float)hga[row].y * y0.y; sg += (float)hga[row].z * y0.z; sg += (float)hga[row].w * y0.w;
                    sg += (float)hgb[row].x * y1.x; sg += (float)hgb[row].y * y1.y; sg += (float)hgb[row].z * y1.z; sg += (float)hgb[row].w * y1.w;
                    su += (float)hua[row].x * y0.x; su += (float)hua[row].y * y0.y; su += (float)hua[row].z * y0.z; su += (float)hua[row].w * y0.w;
                    su += (float)hub[row].x * y1.x; su += (float)hub[row].y * y1.y; su += (float)hub[row].z * y1.z; su += (float)hub[row].w * y1.w;
                    sumg[t][row] += sg * dg[row];
                    sumu[t][row] += su * du[row];
                }
            }
        }
    } else {
        for (int ib = ib0; ib < nb; ib += NSG * NQ) {
            half4 hga[NR0], hgb[NR0], hua[NR0], hub[NR0];
            float dg[NR0], du[NR0];
            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                device const int8_t * qg = ag[row][ib].qs + il * NQ;
                device const int8_t * qu = au[row][ib].qs + il * NQ;
                hga[row] = half4(*(device const packed_char4 *)(qg + 0));
                hgb[row] = half4(*(device const packed_char4 *)(qg + 4));
                dg[row]  = (float)ag[row][ib].d;
                hua[row] = half4(*(device const packed_char4 *)(qu + 0));
                hub[row] = half4(*(device const packed_char4 *)(qu + 4));
                du[row]  = (float)au[row][ib].d;
            }
            const uint64_t x_off = (uint64_t)(ib * QK8_0 + il * NQ) * sizeof(float);
            FOR_UNROLL (short t = 0; t < NT; ++t) {
                if (t < nt) {
                    device const float * yb = (device const float *)(y_base + (uint64_t)t * args.nb11 + x_off);
                    const float4 y0 = *(device const float4 *)(yb + 0);
                    const float4 y1 = *(device const float4 *)(yb + 4);
                    FOR_UNROLL (short row = 0; row < NR0; ++row) {
                        float sg = 0.f, su = 0.f;
                        sg += (float)hga[row].x * y0.x; sg += (float)hga[row].y * y0.y; sg += (float)hga[row].z * y0.z; sg += (float)hga[row].w * y0.w;
                        sg += (float)hgb[row].x * y1.x; sg += (float)hgb[row].y * y1.y; sg += (float)hgb[row].z * y1.z; sg += (float)hgb[row].w * y1.w;
                        su += (float)hua[row].x * y0.x; su += (float)hua[row].y * y0.y; su += (float)hua[row].z * y0.z; su += (float)hua[row].w * y0.w;
                        su += (float)hub[row].x * y1.x; su += (float)hub[row].y * y1.y; su += (float)hub[row].z * y1.z; su += (float)hub[row].w * y1.w;
                        sumg[t][row] += sg * dg[row];
                        sumu[t][row] += su * du[row];
                    }
                }
            }
        }
    }

    threadgroup float * sh_gate = (threadgroup float *)shmem;
    threadgroup float * sh_up   = sh_gate + NT * NR0 * NSG;
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        if (t < nt) {
            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                const float sg = simd_sum(sumg[t][row]);
                const float su = simd_sum(sumu[t][row]);
                if (tiisg == 0) {
                    const uint idx = ((uint)t * (uint)NR0 + (uint)row) * (uint)NSG + (uint)sgitg;
                    sh_gate[idx] = sg;
                    sh_up  [idx] = su;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float c = clamp_value;
    for (short t = (short)sgitg; t < nt; t += NSG) {
        device float * mid_f32 = (device float *)dst_mid + (uint64_t)(t0 + t) * args.ne0;
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            if (r0 + row < args.ne01) {
                const uint idx = ((uint)t * (uint)NR0 + (uint)row) * (uint)NSG;
                const float vg = (tiisg < (ushort)NSG) ? sh_gate[idx + (uint)tiisg] : 0.0f;
                const float vu = (tiisg < (ushort)NSG) ? sh_up  [idx + (uint)tiisg] : 0.0f;
                const float gate = simd_sum(vg);
                const float up   = simd_sum(vu);
                if (tiisg == 0) {
                    float g = ds4_bf16_round(gate);
                    float u = ds4_bf16_round(up);
                    if (c > 1.0e-6f) {
                        g = min(g, c);
                        u = clamp(u, -c, c);
                    }
                    const float silu = g / (1.0f + exp(-g));
                    mid_f32[r0 + row] = silu * u;
                }
            }
        }
    }
}

template<typename T0, typename T1, short NR0, typename args_t>
void kernel_mul_mv_t_t_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NB = 32;
    constexpr short NF = 8;

    const int nb = args.ne00/NB;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const T1 * y = (device const T1 *) (src1 + offset1);

    device const T0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;

        ax[row] = (device const T0 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);

    const int ib0 = sgitg*NF + ix;

    T1 yl[NF];

    device const T1 * yb = y + (ib0*NB + il*NF);

    for (int ib = ib0; ib < nb; ib += NSG*NF) {
        for (short i = 0; i < NF; ++i) {
            yl[i] = yb[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const T0 * xb = ax[row] + (ib*NB + il*NF);

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NF; ++i) {
                sumq += xb[i] * yl[i];
            }

            sumf[row] += sumq;
        }

        yb += NSG*NF*NW;
    }

    for (int i = nb*NB + sgitg*NW + tiisg; i < args.ne00; i += NW*NSG) {
        for (short row = 0; row < NR0; row++) {
            sumf[row] += ax[row][i] * y[i];
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);
}

template<typename T0, typename T1, typename args_t>
void kernel_mul_mv_t_t_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    switch (args.nr0) {
        case 2: kernel_mul_mv_t_t_impl<T0, T1, 2, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
        case 4: kernel_mul_mv_t_t_impl<T0, T1, 4, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
    }
}

// Decode-time dense F32/F16 matrix-vector multiply. The instantiated kernels
// handle unquantized DS4 weights and activations that are already float rows.
template<typename T0, typename T1>
kernel void kernel_mul_mv_t_t(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_t_t_disp<T0, T1, constant ds4_metal_args_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_t_t<half, half>) mul_mv_t_t;

// Host-visible dense matvec variants used by the graph for F32 and F16 weights.
template [[host_name("kernel_mul_mv_f32_f32")]] kernel mul_mv_t_t kernel_mul_mv_t_t<float, float>;
template [[host_name("kernel_mul_mv_f16_f32")]] kernel mul_mv_t_t kernel_mul_mv_t_t<half,  float>;

template<typename T0, typename T04, typename T1, typename T14, short NR0, typename args_t, bool ROUND = false>
void kernel_mul_mv_t_t_4_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NB  = 32;
    constexpr short NF  = 16;
    constexpr short NF4 = NF/4;

    const int nb = args.ne00/NB;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const T1  * y  = (device const T1  *) (src1 + offset1);
    device const T14 * y4 = (device const T14 *) (src1 + offset1);

    device const T0  * ax [NR0];
    device const T04 * ax4[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;

        ax [row] = (device const T0  *) ((device char *) src0 + offset0);
        ax4[row] = (device const T04 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);

    const int ib0 = sgitg*NF + ix;

    T14 yl4[NF4];

    device const T14 * yb4 = y4 + (ib0*NB + il*NF)/4;

    for (int ib = ib0; ib < nb; ib += NSG*NF) {
        for (short i = 0; i < NF4; ++i) {
            yl4[i] = yb4[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const T04 * xb4 = ax4[row] + (ib*NB + il*NF)/4;

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NF4; ++i) {
                sumq += dot(float4(xb4[i]), float4(yl4[i]));
            }

            sumf[row] += sumq;
        }

        yb4 += NSG*NF*NW/4;
    }

    for (int i = nb*NB + sgitg*NW + tiisg; i < args.ne00; i += NW*NSG) {
        for (short row = 0; row < NR0; row++) {
            sumf[row] += ax[row][i] * y[i];
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write<NR0, ROUND>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);
}

template<typename T0, typename T04, typename T1, typename T14, typename args_t, bool ROUND = false>
void kernel_mul_mv_t_t_4_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    switch (args.nr0) {
        case 1: kernel_mul_mv_t_t_4_impl<T0, T04, T1, T14, 1, args_t, ROUND>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
        case 2: kernel_mul_mv_t_t_4_impl<T0, T04, T1, T14, 2, args_t, ROUND>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
        case 4: kernel_mul_mv_t_t_4_impl<T0, T04, T1, T14, 4, args_t, ROUND>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
    };
}

// Vectorized dense matvec using float4/half4 loads. DS4 uses this where the
// inner dimension and alignment make vector loads cheaper than scalar lanes.
template<typename T0, typename T04, typename T1, typename T14>
kernel void kernel_mul_mv_t_t_4(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_t_t_4_disp<T0, T04, T1, T14, constant ds4_metal_args_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_t_t_4<half, half4, half, half4>) mul_mv_t_t_4;

// Host-visible vectorized dense matvec variants for F32 and F16 weights.
template [[host_name("kernel_mul_mv_f32_f32_4")]] kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<float, float4, float, float4>;
template [[host_name("kernel_mul_mv_f16_f32_4")]] kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<half,  half4,  float, float4>;
// BF16 weights widen exactly to the F32 kernel's values, walk and sums.
template [[host_name("kernel_mul_mv_bf16_f32_4")]] kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<bfloat, bfloat4, float, float4>;

// Multi-token exact F16/F32 vectorized matvec matching kernel_mul_mv_t_t_4_impl
// bit-for-bit. Loads weight vectors once per K-block and streams NT tokens.
// SWAP_GRID=false: tgpig.x = row_tile, tgpig.y = tok_tile (small weights <= 16 MB stay in L2).
// SWAP_GRID=true:  tgpig.x = tok_tile, tgpig.y = row_tile (large weights > 16 MB read once).
template<typename T0, typename T04, short NR0, short NT, bool ROUND = false, bool SWAP_GRID = false>
void kernel_mul_mv_t_t_4_rows_tok_impl(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    constexpr short NW  = N_SIMDWIDTH;
    constexpr short NB  = 32;
    constexpr short NF  = 16;
    constexpr short NF4 = NF / 4;

    const int nb = args.ne00 / NB;
    const int r0 = (int)(SWAP_GRID ? tgpig.y : tgpig.x) * NR0;
    const int t0 = (int)(SWAP_GRID ? tgpig.x : tgpig.y) * NT;
    if (r0 >= args.ne01 || t0 >= args.ne11) return;
    const int nt = min((int)NT, args.ne11 - t0);

    device const T0  * ax [NR0];
    device const T04 * ax4[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int rr = min(r0 + (int)row, args.ne01 - 1);
        const uint64_t offset0 = (uint64_t)rr * args.nb01;
        ax [row] = (device const T0  *)(src0 + offset0);
        ax4[row] = (device const T04 *)(src0 + offset0);
    }

    float sumf[NT][NR0];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        FOR_UNROLL (short row = 0; row < NR0; ++row) sumf[t][row] = 0.f;
    }

    const short ix = tiisg / (NW / NF);
    const short il = tiisg % (NW / NF);
    const int ib0 = sgitg * NF + ix;
    device const char * y_base = src1 + (uint64_t)t0 * args.nb11;

    if (nt == NT) {
        for (int ib = ib0; ib < nb; ib += NSG * NF) {
            const uint64_t vec_off = (uint64_t)(ib * NB + il * NF) / 4u;
            T04 xb[NR0][NF4];
            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                device const T04 * p = ax4[row] + vec_off;
                FOR_UNROLL (short i = 0; i < NF4; ++i) xb[row][i] = p[i];
            }
            const uint64_t y_byte_off = vec_off * sizeof(float4);
            FOR_UNROLL (short t = 0; t < NT; ++t) {
                device const float4 * yb4 = (device const float4 *)(y_base + (uint64_t)t * args.nb11 + y_byte_off);
                float4 yl4[NF4];
                FOR_UNROLL (short i = 0; i < NF4; ++i) yl4[i] = yb4[i];
                FOR_UNROLL (short row = 0; row < NR0; ++row) {
                    float sumq = 0.f;
                    FOR_UNROLL (short i = 0; i < NF4; ++i) {
                        sumq += dot(float4(xb[row][i]), yl4[i]);
                    }
                    sumf[t][row] += sumq;
                }
            }
        }
    } else {
        for (int ib = ib0; ib < nb; ib += NSG * NF) {
            const uint64_t vec_off = (uint64_t)(ib * NB + il * NF) / 4u;
            T04 xb[NR0][NF4];
            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                device const T04 * p = ax4[row] + vec_off;
                FOR_UNROLL (short i = 0; i < NF4; ++i) xb[row][i] = p[i];
            }
            const uint64_t y_byte_off = vec_off * sizeof(float4);
            FOR_UNROLL (short t = 0; t < NT; ++t) {
                if (t < nt) {
                    device const float4 * yb4 = (device const float4 *)(y_base + (uint64_t)t * args.nb11 + y_byte_off);
                    float4 yl4[NF4];
                    FOR_UNROLL (short i = 0; i < NF4; ++i) yl4[i] = yb4[i];
                    FOR_UNROLL (short row = 0; row < NR0; ++row) {
                        float sumq = 0.f;
                        FOR_UNROLL (short i = 0; i < NF4; ++i) {
                            sumq += dot(float4(xb[row][i]), yl4[i]);
                        }
                        sumf[t][row] += sumq;
                    }
                }
            }
        }
    }

    for (int i = nb * NB + sgitg * NW + tiisg; i < args.ne00; i += NW * NSG) {
        T0 xv[NR0];
        FOR_UNROLL (short row = 0; row < NR0; ++row) xv[row] = ax[row][i];
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            if (t < nt) {
                const float yv = ((device const float *)(y_base + (uint64_t)t * args.nb11))[i];
                FOR_UNROLL (short row = 0; row < NR0; ++row) {
                    sumf[t][row] += xv[row] * yv;
                }
            }
        }
    }

    threadgroup float * shmem_f32 = (threadgroup float *)shmem;
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        if (t < nt) {
            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                threadgroup float * slot = shmem_f32 + ((uint)t * (uint)NR0 + (uint)row) * NW;
                if (sgitg == 0) slot[tiisg] = 0.0f;
                sumf[t][row] = simd_sum(sumf[t][row]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg == 0) {
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            if (t < nt) {
                FOR_UNROLL (short row = 0; row < NR0; ++row) {
                    shmem_f32[((uint)t * (uint)NR0 + (uint)row) * NW + sgitg] = sumf[t][row];
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            if (t < nt) {
                device float * dst_f32 = (device float *)dst + (uint64_t)(t0 + t) * args.ne0;
                FOR_UNROLL (short row = 0; row < NR0; ++row) {
                    if (r0 + row < args.ne01) {
                        const float tot = simd_sum(shmem_f32[((uint)t * (uint)NR0 + (uint)row) * NW + tiisg]);
                        if (tiisg == 0) {
                            dst_f32[r0 + row] = ROUND ? ds4_bf16_round(tot) : tot;
                        }
                    }
                }
            }
        }
    }
}

#define DS4_MUL_MV_T_T_4_TOK(NAME, T0, T04, NR0, NT, ROUND, SWAP) \
[[host_name(#NAME)]] \
kernel void NAME( \
        constant ds4_metal_args_mul_mv & args, \
        device const char * src0, \
        device const char * src1, \
        device       char * dst, \
        threadgroup  char * shmem [[threadgroup(0)]], \
        uint3  tgpig[[threadgroup_position_in_grid]], \
        ushort tiisg[[thread_index_in_simdgroup]], \
        ushort sgitg[[simdgroup_index_in_threadgroup]]) { \
    kernel_mul_mv_t_t_4_rows_tok_impl<T0, T04, NR0, NT, ROUND, SWAP>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); \
}
DS4_MUL_MV_T_T_4_TOK(kernel_mul_mv_f16_f32_4_rows2_tok8,       half,  half4,  2, 8, false, false)
DS4_MUL_MV_T_T_4_TOK(kernel_mul_mv_f16_f32_4_rows2_tok8_swap,  half,  half4,  2, 8, false, true)
DS4_MUL_MV_T_T_4_TOK(kernel_mul_mv_f16_f32_4_rows2_tok8_bf16,  half,  half4,  2, 8, true,  false)
DS4_MUL_MV_T_T_4_TOK(kernel_mul_mv_f16_f32_4_rows2_tok8_bf16_swap, half, half4, 2, 8, true, true)
DS4_MUL_MV_T_T_4_TOK(kernel_mul_mv_f32_f32_4_rows2_tok8,       float, float4, 2, 8, false, false)
DS4_MUL_MV_T_T_4_TOK(kernel_mul_mv_f32_f32_4_rows2_tok8_swap,  float, float4, 2, 8, false, true)
#undef DS4_MUL_MV_T_T_4_TOK

// Barrier-free multi-token F16 -> BF16 matvec for ne00 == 6144 (nb = 192, Engram KV),
// matching NSG=8 kernel_mul_mv_f16_f32_4_bf16 bit-for-bit. Each of 4 independent SGs
// owns NR0=2 rows across NT=8 tokens (reading yb4 once per token across both rows!),
// eliminating 2 barriers, shmem, and 4-of-8 SG load imbalance.
kernel void kernel_mul_mv_f16_f32_4_k192_tok8_bf16(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short NR0 = 2;
    constexpr short NT  = 8;
    constexpr short NB  = 32;
    constexpr short NF  = 16;
    constexpr short NF4 = 4;

    const int t0 = (int)tgpig.x * NT;
    const int r0 = ((int)tgpig.y * 4 + (int)sgitg) * NR0;
    if (r0 >= args.ne01 || t0 >= args.ne11) return;
    const int nt = min((int)NT, args.ne11 - t0);

    device const half4 * ax4[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int rr = min(r0 + (int)row, args.ne01 - 1);
        ax4[row] = (device const half4 *)(src0 + (uint64_t)rr * args.nb01);
    }
    device const char * y_base = src1 + (uint64_t)t0 * args.nb11;

    const short ix = tiisg >> 1;
    const short il = tiisg & 1;

    float part[NT][NR0];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        FOR_UNROLL (short row = 0; row < NR0; ++row) part[t][row] = 0.f;
    }

    // 8 logical simdgroups matching NSG=8: sg=0..3 own 2 iters (ib + 128 < 192), sg=4..7 own 1 iter.
    for (int sg = 0; sg < 8; ++sg) {
        float acc[NT][NR0];
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            FOR_UNROLL (short row = 0; row < NR0; ++row) acc[t][row] = 0.f;
        }
        for (int ib = sg * NF + ix; ib < 192; ib += 128) {
            const uint64_t vec_off = (uint64_t)(ib * NB + il * NF) / 4u;
            const uint64_t y_byte_off = vec_off * sizeof(float4);
            half4 xb[NR0][NF4];
            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                device const half4 * p = ax4[row] + vec_off;
                FOR_UNROLL (short i = 0; i < NF4; ++i) xb[row][i] = p[i];
            }
            if (nt == NT) {
                FOR_UNROLL (short t = 0; t < NT; ++t) {
                    device const float4 * yb4 = (device const float4 *)(y_base + (uint64_t)t * args.nb11 + y_byte_off);
                    float4 yl4[NF4];
                    FOR_UNROLL (short i = 0; i < NF4; ++i) yl4[i] = yb4[i];
                    FOR_UNROLL (short row = 0; row < NR0; ++row) {
                        float sumq = 0.f;
                        FOR_UNROLL (short i = 0; i < NF4; ++i) sumq += dot(float4(xb[row][i]), yl4[i]);
                        acc[t][row] += sumq;
                    }
                }
            } else {
                FOR_UNROLL (short t = 0; t < NT; ++t) {
                    if (t < nt) {
                        device const float4 * yb4 = (device const float4 *)(y_base + (uint64_t)t * args.nb11 + y_byte_off);
                        float4 yl4[NF4];
                        FOR_UNROLL (short i = 0; i < NF4; ++i) yl4[i] = yb4[i];
                        FOR_UNROLL (short row = 0; row < NR0; ++row) {
                            float sumq = 0.f;
                            FOR_UNROLL (short i = 0; i < NF4; ++i) sumq += dot(float4(xb[row][i]), yl4[i]);
                            acc[t][row] += sumq;
                        }
                    }
                }
            }
        }
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                const float s = simd_sum(acc[t][row]);
                if ((int)tiisg == sg) part[t][row] = s;
            }
        }
    }

    FOR_UNROLL (short t = 0; t < NT; ++t) {
        if (t < nt) {
            device float * dst_f32 = (device float *)dst + (uint64_t)(t0 + t) * args.ne0;
            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                const float tot = simd_sum(part[t][row]);
                if (tiisg == 0 && r0 + row < args.ne01) {
                    dst_f32[r0 + row] = ds4_bf16_round(tot);
                }
            }
        }
    }
}

// Shmem-tiled multi-token exact F16 -> BF16 matvec for ne00 == 6144 (nb = 192, Engram KV),
// matching NSG=8 kernel_mul_mv_f16_f32_4_bf16 bit-for-bit.
// NSG=8 SIMDgroups x NR_SG=2 rows = 16 rows/TG x NT=8 tokens/TG; each SG cooperatively loads
// one token's 512-float K-stripe into 16 KB shmem (cutting y L2 traffic 8x vs k192_tok8_bf16)
// and widens half4 weights to float4 once across all 8 tokens.
kernel void kernel_mul_mv_f16_f32_4_k192_shmem_r16_tok8_bf16(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short NSG = 8;
    constexpr short NR_SG = 2;
    constexpr short NT  = 8;
    constexpr short NB  = 32;
    constexpr short NF  = 16;

    const int t0 = (int)tgpig.x * NT;
    if (t0 >= args.ne11) return;
    const int nt = min((int)NT, args.ne11 - t0);
    const int tg_r0 = (int)tgpig.y * (NSG * NR_SG);
    if (tg_r0 >= args.ne01) return;
    const int r0 = tg_r0 + (int)sgitg * NR_SG;
    const bool sg_valid = (r0 < args.ne01);

    device const half4 * ax4[NR_SG];
    FOR_UNROLL (short row = 0; row < NR_SG; ++row) {
        const int rr = min(sg_valid ? (r0 + (int)row) : (args.ne01 - 1), args.ne01 - 1);
        ax4[row] = (device const half4 *)(src0 + (uint64_t)rr * args.nb01);
    }
    const int load_t = min((int)sgitg, nt - 1);
    device const char * y_load_row = src1 + (uint64_t)(t0 + load_t) * args.nb11;

    threadgroup float4 * sh_y = (threadgroup float4 *)shmem; // 8 tokens * 4 float4s * 32 lanes = 16 KB

    const short ix = tiisg >> 1;
    const short il = tiisg & 1;

    float part[NR_SG][NT];
    FOR_UNROLL (short row = 0; row < NR_SG; ++row) {
        FOR_UNROLL (short t = 0; t < NT; ++t) part[row][t] = 0.f;
    }

    #pragma clang loop unroll(disable)
    for (int sg = 0; sg < 8; ++sg) {
        float acc[NR_SG][NT];
        FOR_UNROLL (short row = 0; row < NR_SG; ++row) {
            FOR_UNROLL (short t = 0; t < NT; ++t) acc[row][t] = 0.f;
        }
        for (int ib_base = sg * NF; ib_base < 192; ib_base += 128) {
            const int ib = ib_base + ix;
            const uint64_t vec_off = (uint64_t)(ib * NB + il * NF) / 4u;
            device const float4 * yb4 = (device const float4 *)(y_load_row + vec_off * sizeof(float4));
            FOR_UNROLL (short i = 0; i < 4; ++i) {
                sh_y[((uint)sgitg * 4u + (uint)i) * 32u + (uint)tiisg] = yb4[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_valid) {
                device const half4 * p0 = ax4[0] + vec_off;
                device const half4 * p1 = ax4[1] + vec_off;
                const half4 h00 = p0[0], h01 = p0[1], h02 = p0[2], h03 = p0[3];
                const half4 h10 = p1[0], h11 = p1[1], h12 = p1[2], h13 = p1[3];
                FOR_UNROLL (short t = 0; t < NT; ++t) {
                    const float4 y0 = sh_y[((uint)t * 4u + 0u) * 32u + (uint)tiisg];
                    const float4 y1 = sh_y[((uint)t * 4u + 1u) * 32u + (uint)tiisg];
                    const float4 y2 = sh_y[((uint)t * 4u + 2u) * 32u + (uint)tiisg];
                    const float4 y3 = sh_y[((uint)t * 4u + 3u) * 32u + (uint)tiisg];
                    float sq0 = 0.f, sq1 = 0.f;
                    sq0 += dot(float4(h00), y0); sq1 += dot(float4(h10), y0);
                    sq0 += dot(float4(h01), y1); sq1 += dot(float4(h11), y1);
                    sq0 += dot(float4(h02), y2); sq1 += dot(float4(h12), y2);
                    sq0 += dot(float4(h03), y3); sq1 += dot(float4(h13), y3);
                    acc[0][t] += sq0;
                    acc[1][t] += sq1;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (sg_valid) {
            FOR_UNROLL (short row = 0; row < NR_SG; ++row) {
                FOR_UNROLL (short t = 0; t < NT; ++t) {
                    const float s = simd_sum(acc[row][t]);
                    if ((int)tiisg == sg) part[row][t] = s;
                }
            }
        }
    }

    if (!sg_valid) return;
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        if (t < nt) {
            device float * dst_f32 = (device float *)dst + (uint64_t)(t0 + t) * args.ne0;
            FOR_UNROLL (short row = 0; row < NR_SG; ++row) {
                const float tot = simd_sum(part[row][t]);
                if (tiisg == 0 && r0 + row < args.ne01) {
                    dst_f32[r0 + row] = ds4_bf16_round(tot);
                }
            }
        }
    }
}

// 32 rows/TG x 4 tokens/TG exact F16 -> BF16 matvec for ne00 == 6144 (nb = 192, Engram KV):
// Only 8 KB shmem (4 TGs/core!), hoists 4 rows as half4 (2x less SRAM traffic), float4 stores.
kernel void kernel_mul_mv_f16_f32_4_k192_shmem_r32_tok4_bf16(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short NSG = 8;
    constexpr short NR_SG = 4;
    constexpr short NT  = 4;
    constexpr short NB  = 32;
    constexpr short NF  = 16;

    const int t0 = (int)tgpig.x * NT;
    if (t0 >= args.ne11) return;
    const int nt = min((int)NT, args.ne11 - t0);
    const int tg_r0 = (int)tgpig.y * (NSG * NR_SG);
    if (tg_r0 >= args.ne01) return;
    const int r0 = tg_r0 + (int)sgitg * NR_SG;
    const bool sg_valid = (r0 < args.ne01);
    const bool full_rows = (r0 + (int)NR_SG <= args.ne01);

    device const half4 * ax4[NR_SG];
    FOR_UNROLL (short row = 0; row < NR_SG; ++row) {
        const int rr = min(sg_valid ? (r0 + (int)row) : (args.ne01 - 1), args.ne01 - 1);
        ax4[row] = (device const half4 *)(src0 + (uint64_t)rr * args.nb01);
    }
    const uint t_slot   = (uint)(sgitg & 3u);
    const uint half_idx = (uint)(sgitg >> 2u); // 0 -> y[0..1], 1 -> y[2..3]
    const int load_t = min((int)t_slot, nt - 1);
    device const char * y_load_row = src1 + (uint64_t)(t0 + load_t) * args.nb11;

    threadgroup float4 * sh_y = (threadgroup float4 *)shmem; // 4 tokens * 4 float4s * 32 lanes = 8 KB

    const short ix = tiisg >> 1;
    const short il = tiisg & 1;

    float part[NR_SG][NT];
    FOR_UNROLL (short row = 0; row < NR_SG; ++row) {
        FOR_UNROLL (short t = 0; t < NT; ++t) part[row][t] = 0.f;
    }

    #pragma clang loop unroll(disable)
    for (int sg = 0; sg < 8; ++sg) {
        float acc[NR_SG][NT];
        FOR_UNROLL (short row = 0; row < NR_SG; ++row) {
            FOR_UNROLL (short t = 0; t < NT; ++t) acc[row][t] = 0.f;
        }
        for (int ib_base = sg * NF; ib_base < 192; ib_base += 128) {
            const int ib = ib_base + ix;
            const uint64_t vec_off = (uint64_t)(ib * NB + il * NF) / 4u;
            device const float4 * yb4 = (device const float4 *)(y_load_row + vec_off * sizeof(float4));
            sh_y[(t_slot * 4u + half_idx * 2u + 0u) * 32u + (uint)tiisg] = yb4[half_idx * 2u + 0u];
            sh_y[(t_slot * 4u + half_idx * 2u + 1u) * 32u + (uint)tiisg] = yb4[half_idx * 2u + 1u];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_valid) {
                half4 hw[4][4];
                FOR_UNROLL (short r = 0; r < 4; ++r) {
                    device const half4 * p = ax4[r] + vec_off;
                    hw[r][0] = p[0]; hw[r][1] = p[1]; hw[r][2] = p[2]; hw[r][3] = p[3];
                }
                FOR_UNROLL (short t = 0; t < NT; ++t) {
                    const float4 y0 = sh_y[((uint)t * 4u + 0u) * 32u + (uint)tiisg];
                    const float4 y1 = sh_y[((uint)t * 4u + 1u) * 32u + (uint)tiisg];
                    const float4 y2 = sh_y[((uint)t * 4u + 2u) * 32u + (uint)tiisg];
                    const float4 y3 = sh_y[((uint)t * 4u + 3u) * 32u + (uint)tiisg];
                    float sq0 = 0.f, sq1 = 0.f, sq2 = 0.f, sq3 = 0.f;
                    sq0 += dot(float4(hw[0][0]), y0); sq1 += dot(float4(hw[1][0]), y0); sq2 += dot(float4(hw[2][0]), y0); sq3 += dot(float4(hw[3][0]), y0);
                    sq0 += dot(float4(hw[0][1]), y1); sq1 += dot(float4(hw[1][1]), y1); sq2 += dot(float4(hw[2][1]), y1); sq3 += dot(float4(hw[3][1]), y1);
                    sq0 += dot(float4(hw[0][2]), y2); sq1 += dot(float4(hw[1][2]), y2); sq2 += dot(float4(hw[2][2]), y2); sq3 += dot(float4(hw[3][2]), y2);
                    sq0 += dot(float4(hw[0][3]), y3); sq1 += dot(float4(hw[1][3]), y3); sq2 += dot(float4(hw[2][3]), y3); sq3 += dot(float4(hw[3][3]), y3);
                    acc[0][t] += sq0; acc[1][t] += sq1; acc[2][t] += sq2; acc[3][t] += sq3;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (sg_valid) {
            FOR_UNROLL (short row = 0; row < NR_SG; ++row) {
                FOR_UNROLL (short t = 0; t < NT; ++t) {
                    const float s = simd_sum(acc[row][t]);
                    if ((int)tiisg == sg) part[row][t] = s;
                }
            }
        }
    }

    if (!sg_valid) return;
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        if (t < nt) {
            device float * dst_f32 = (device float *)dst + (uint64_t)(t0 + t) * args.ne0;
            if (full_rows && ((r0 & 3) == 0)) {
                const float v0 = ds4_bf16_round(simd_sum(part[0][t]));
                const float v1 = ds4_bf16_round(simd_sum(part[1][t]));
                const float v2 = ds4_bf16_round(simd_sum(part[2][t]));
                const float v3 = ds4_bf16_round(simd_sum(part[3][t]));
                if (tiisg == 0) *(device float4 *)(dst_f32 + r0) = float4(v0, v1, v2, v3);
            } else {
                FOR_UNROLL (short row = 0; row < NR_SG; ++row) {
                    const float tot = simd_sum(part[row][t]);
                    if (tiisg == 0 && r0 + row < args.ne01) {
                        dst_f32[r0 + row] = ds4_bf16_round(tot);
                    }
                }
            }
        }
    }
}

// Low-register (<36 regs -> full occupancy) barrier-free Engram KV (ne00==6144, nb==192) F16->BF16:
// NSG=8 SGs/TG * NR0=2 rows = 16 rows/TG (2x L1 y reuse vs k192_tok8), NT=4 tokens, streams i=0..3.
kernel void kernel_mul_mv_f16_f32_4_k192_tok4_bf16(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short NR0 = 2;
    constexpr short NT  = 4;
    constexpr short NB  = 32;
    constexpr short NF  = 16;
    constexpr short NF4 = 4;

    const int t0 = (int)tgpig.x * NT;
    const int r0 = ((int)tgpig.y * 8 + (int)sgitg) * NR0;
    if (r0 >= args.ne01 || t0 >= args.ne11) return;
    const int nt = min((int)NT, args.ne11 - t0);

    device const half4 * ax4_0 = (device const half4 *)(src0 + (uint64_t)r0 * args.nb01);
    device const half4 * ax4_1 = (device const half4 *)(src0 + (uint64_t)min(r0 + 1, args.ne01 - 1) * args.nb01);
    device const char * y_base = src1 + (uint64_t)t0 * args.nb11;

    const short ix = tiisg >> 1;
    const short il = tiisg & 1;

    float part[NT][NR0];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        part[t][0] = 0.f; part[t][1] = 0.f;
    }

    #pragma clang loop unroll(disable)
    for (int sg = 0; sg < 8; ++sg) {
        float acc[NT][NR0];
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            acc[t][0] = 0.f; acc[t][1] = 0.f;
        }
        for (int ib = sg * NF + ix; ib < 192; ib += 128) {
            const uint64_t vec_off = (uint64_t)(ib * NB + il * NF) / 4u;
            const uint64_t y_byte_off = vec_off * sizeof(float4);
            device const half4 * p0 = ax4_0 + vec_off;
            device const half4 * p1 = ax4_1 + vec_off;
            float4 w0[NF4], w1[NF4];
            FOR_UNROLL (short i = 0; i < NF4; ++i) {
                w0[i] = float4(p0[i]);
                w1[i] = float4(p1[i]);
            }
            FOR_UNROLL (short t = 0; t < NT; ++t) {
                if (nt == NT || t < nt) {
                    device const float4 * yb4 = (device const float4 *)(y_base + (uint64_t)t * args.nb11 + y_byte_off);
                    float s0 = 0.f, s1 = 0.f;
                    FOR_UNROLL (short i = 0; i < NF4; ++i) {
                        const float4 yv = yb4[i];
                        s0 += dot(w0[i], yv);
                        s1 += dot(w1[i], yv);
                    }
                    acc[t][0] += s0;
                    acc[t][1] += s1;
                }
            }
        }
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            const float s0 = simd_sum(acc[t][0]);
            const float s1 = simd_sum(acc[t][1]);
            if ((int)tiisg == sg) {
                part[t][0] = s0;
                part[t][1] = s1;
            }
        }
    }

    FOR_UNROLL (short t = 0; t < NT; ++t) {
        if (t < nt) {
            device float * dst_f32 = (device float *)dst + (uint64_t)(t0 + t) * args.ne0;
            const float tot0 = simd_sum(part[t][0]);
            const float tot1 = simd_sum(part[t][1]);
            if (tiisg == 0) {
                dst_f32[r0] = ds4_bf16_round(tot0);
                if (r0 + 1 < args.ne01) dst_f32[r0 + 1] = ds4_bf16_round(tot1);
            }
        }
    }
}

// The same codes as F16 bit patterns, sign to bit 15 and exponent/mantissa
// shifted under the F16 exponent: exactly the E4M3 value / 256, subnormals
// included (both formats' subnormal steps differ by the same 2^8).
static inline float4 ds4_e4m3x4_div256(uchar4 b) {
    const ushort4 u = ushort4(b);
    return float4(as_type<half4>(((u & 0x80) << 8) | ((u & 0x7f) << 7)));
}

// The vectorized F16 matvec over E4M3 codes with one power-of-two scale per
// 32 x 32 block (V4.1's checkpoint format). Each lane's 16 weights sit in one
// block, so code times scale reproduces the F16 weights exactly when the
// host repack verified them; the K walk and reductions are the F16 kernel's.
template<short NR0, bool ROUND>
void kernel_mul_mv_e4m3_f32_4_impl(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const float * scales,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NB  = 32;
    constexpr short NF  = 16;
    constexpr short NF4 = NF/4;
    const int nb = args.ne00/NB;
    const int r0 = tgpig.x*NR0;

    device const float4 * y4 = (device const float4 *) src1;
    device const uchar4 * ax4[NR0];
    device const float  * sc [NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int r = min(r0 + row, args.ne01 - 1);
        ax4[row] = (device const uchar4 *) (src0 + (uint64_t)r*args.nb01);
        sc [row] = scales + (uint64_t)(r/32)*nb;
    }
    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);
    const int ib0 = sgitg*NF + ix;
    float4 yl4[NF4];
    device const float4 * yb4 = y4 + (ib0*NB + il*NF)/4;

    for (int ib = ib0; ib < nb; ib += NSG*NF) {
        for (short i = 0; i < NF4; ++i) {
            yl4[i] = yb4[i];
        }
        for (short row = 0; row < NR0; row++) {
            device const uchar4 * xb4 = ax4[row] + (ib*NB + il*NF)/4;
            const float s = sc[row][ib];
            float sumq = 0.f;
            const float s256 = s * 256.0f;
            FOR_UNROLL (short i = 0; i < NF4; ++i) {
                sumq += dot(ds4_e4m3x4_div256(xb4[i]) * s256, yl4[i]);
            }
            sumf[row] += sumq;
        }
        yb4 += NSG*NF*NW/4;
    }

    helper_mv_reduce_and_write<NR0, ROUND>((device float *) dst, sumf, r0, args.ne01, tiisg, sgitg, shmem);
}

template<bool ROUND>
kernel void kernel_mul_mv_e4m3_f32_4_t(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const float * scales,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    switch (args.nr0) {
        case 1: kernel_mul_mv_e4m3_f32_4_impl<1, ROUND>(args, src0, src1, dst, scales, shmem, tgpig, tiisg, sgitg); break;
        case 2: kernel_mul_mv_e4m3_f32_4_impl<2, ROUND>(args, src0, src1, dst, scales, shmem, tgpig, tiisg, sgitg); break;
        case 4: kernel_mul_mv_e4m3_f32_4_impl<4, ROUND>(args, src0, src1, dst, scales, shmem, tgpig, tiisg, sgitg); break;
    }
}

template [[host_name("kernel_mul_mv_e4m3_f32_4_bf16")]] kernel void kernel_mul_mv_e4m3_f32_4_t<true>(
        constant ds4_metal_args_mul_mv &, device const char *, device const char *, device char *,
        device const float *, threadgroup char *, uint3, ushort, ushort);

/* The blend readers: the same products and sums as the narrow readers above, with wider loads. */

/* kernel_mul_mv_bf16_f32_4 with each lane's 16 weights loaded as two 16-byte words, one row per threadgroup; the same
 * floats, K walk and reduction. ne00 % 32 == 0, rows 16-byte aligned. */
kernel void kernel_router_blend_r1(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0 [[buffer(1)]],
        device const char * src1 [[buffer(2)]],
        device       char * dst  [[buffer(3)]],
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_nsg;
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NB  = 32;
    constexpr short NF  = 16;
    constexpr short NF4 = NF/4;

    const int nb = args.ne00/NB;
    const int r0 = tgpig.x;

    device const float4 * y4  = (device const float4 *) src1;
    device const uint4  * ax4 = (device const uint4 *) (src0 + (uint64_t)r0*args.nb01);

    float sumf[1] = { 0.f };

    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);
    const int ib0 = sgitg*NF + ix;

    float4 yl4[NF4];
    device const float4 * yb4 = y4 + (ib0*NB + il*NF)/4;

    for (int ib = ib0; ib < nb; ib += NSG*NF) {
        for (short i = 0; i < NF4; ++i) {
            yl4[i] = yb4[i];
        }
        const uint4 a = ax4[ib*4 + il*2];
        const uint4 b = ax4[ib*4 + il*2 + 1];
        float sumq = 0.f;
        sumq += dot(as_type<float4>(uint4(a.x << 16, a.x & 0xffff0000u, a.y << 16, a.y & 0xffff0000u)), yl4[0]);
        sumq += dot(as_type<float4>(uint4(a.z << 16, a.z & 0xffff0000u, a.w << 16, a.w & 0xffff0000u)), yl4[1]);
        sumq += dot(as_type<float4>(uint4(b.x << 16, b.x & 0xffff0000u, b.y << 16, b.y & 0xffff0000u)), yl4[2]);
        sumq += dot(as_type<float4>(uint4(b.z << 16, b.z & 0xffff0000u, b.w << 16, b.w & 0xffff0000u)), yl4[3]);
        sumf[0] += sumq;
        yb4 += NSG*NF*NW/4;
    }

    helper_mv_reduce_and_write<1, false>((device float *) dst, sumf, r0, args.ne01, tiisg, sgitg, shmem);
}

/* Barrier-free BF16 router matvec for ne00 == 5120 (nb = 160), matching NSG=8
 * kernel_router_blend_r1 bit-for-bit: 4 independent SGs/TG = 4 rows/TG (96 TGs for 384 rows),
 * zero threadgroup barriers, zero shmem, and balanced K-loop across all simdgroups. */
kernel void kernel_router_blend_r1_k160(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0 [[buffer(1)]],
        device const char * src1 [[buffer(2)]],
        device       char * dst  [[buffer(3)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short NB  = 32;
    constexpr short NF  = 16;
    const int r0 = (int)tgpig.x * 4 + (int)sgitg;
    if (r0 >= args.ne01) return;

    device const float4 * y4  = (device const float4 *)src1;
    device const uint4  * ax4 = (device const uint4 *)(src0 + (uint64_t)r0 * args.nb01);

    const short ix = tiisg >> 1;
    const short il = tiisg & 1;

    float part = 0.f;
    for (int sg = 0; sg < 8; ++sg) {
        float sumf = 0.f;
        for (int ib = sg * NF + ix; ib < 160; ib += 128) {
            device const float4 * yb4 = y4 + (ib * NB + il * NF) / 4;
            const uint4 a = ax4[ib * 4 + il * 2];
            const uint4 b = ax4[ib * 4 + il * 2 + 1];
            float sumq = 0.f;
            sumq += dot(as_type<float4>(uint4(a.x << 16, a.x & 0xffff0000u, a.y << 16, a.y & 0xffff0000u)), yb4[0]);
            sumq += dot(as_type<float4>(uint4(a.z << 16, a.z & 0xffff0000u, a.w << 16, a.w & 0xffff0000u)), yb4[1]);
            sumq += dot(as_type<float4>(uint4(b.x << 16, b.x & 0xffff0000u, b.y << 16, b.y & 0xffff0000u)), yb4[2]);
            sumq += dot(as_type<float4>(uint4(b.z << 16, b.z & 0xffff0000u, b.w << 16, b.w & 0xffff0000u)), yb4[3]);
            sumf += sumq;
        }
        const float s = simd_sum(sumf);
        if ((int)tiisg == sg) part = s;
    }
    const float tot = simd_sum(part);
    if (tiisg == 0) {
        ((device float *)dst)[r0] = tot;
    }
}

/* 2-SG/TG (192 TGs for 384 rows -> 4.8 waves on 40 cores vs 2.4 waves for 96 TGs)
 * with explicit unrolling of sg=0..1 (2 K-blocks) and sg=2..7 (1 K-block), 0-ULP identical. */
kernel void kernel_router_blend_r1_k160_2sg(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0 [[buffer(1)]],
        device const char * src1 [[buffer(2)]],
        device       char * dst  [[buffer(3)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const int r0 = (int)tgpig.x * 2 + (int)sgitg;
    if (r0 >= args.ne01) return;

    device const float4 * y4  = (device const float4 *)src1;
    device const uint4  * ax4 = (device const uint4 *)(src0 + (uint64_t)r0 * args.nb01);

    const short ix = tiisg >> 1;
    const short il = tiisg & 1;

    float part = 0.f;
    FOR_UNROLL (int sg = 0; sg < 2; ++sg) {
        float sumf = 0.f;
        {
            const int ib = sg * 16 + ix;
            device const float4 * yb4 = y4 + (ib * 32 + il * 16) / 4;
            const uint4 a = ax4[ib * 4 + il * 2];
            const uint4 b = ax4[ib * 4 + il * 2 + 1];
            float sumq = 0.f;
            sumq += dot(as_type<float4>(uint4(a.x << 16, a.x & 0xffff0000u, a.y << 16, a.y & 0xffff0000u)), yb4[0]);
            sumq += dot(as_type<float4>(uint4(a.z << 16, a.z & 0xffff0000u, a.w << 16, a.w & 0xffff0000u)), yb4[1]);
            sumq += dot(as_type<float4>(uint4(b.x << 16, b.x & 0xffff0000u, b.y << 16, b.y & 0xffff0000u)), yb4[2]);
            sumq += dot(as_type<float4>(uint4(b.z << 16, b.z & 0xffff0000u, b.w << 16, b.w & 0xffff0000u)), yb4[3]);
            sumf += sumq;
        }
        {
            const int ib = sg * 16 + 128 + ix;
            device const float4 * yb4 = y4 + (ib * 32 + il * 16) / 4;
            const uint4 a = ax4[ib * 4 + il * 2];
            const uint4 b = ax4[ib * 4 + il * 2 + 1];
            float sumq = 0.f;
            sumq += dot(as_type<float4>(uint4(a.x << 16, a.x & 0xffff0000u, a.y << 16, a.y & 0xffff0000u)), yb4[0]);
            sumq += dot(as_type<float4>(uint4(a.z << 16, a.z & 0xffff0000u, a.w << 16, a.w & 0xffff0000u)), yb4[1]);
            sumq += dot(as_type<float4>(uint4(b.x << 16, b.x & 0xffff0000u, b.y << 16, b.y & 0xffff0000u)), yb4[2]);
            sumq += dot(as_type<float4>(uint4(b.z << 16, b.z & 0xffff0000u, b.w << 16, b.w & 0xffff0000u)), yb4[3]);
            sumf += sumq;
        }
        const float s = simd_sum(sumf);
        if ((int)tiisg == sg) part = s;
    }
    FOR_UNROLL (int sg = 2; sg < 8; ++sg) {
        const int ib = sg * 16 + ix;
        device const float4 * yb4 = y4 + (ib * 32 + il * 16) / 4;
        const uint4 a = ax4[ib * 4 + il * 2];
        const uint4 b = ax4[ib * 4 + il * 2 + 1];
        float sumq = 0.f;
        sumq += dot(as_type<float4>(uint4(a.x << 16, a.x & 0xffff0000u, a.y << 16, a.y & 0xffff0000u)), yb4[0]);
        sumq += dot(as_type<float4>(uint4(a.z << 16, a.z & 0xffff0000u, a.w << 16, a.w & 0xffff0000u)), yb4[1]);
        sumq += dot(as_type<float4>(uint4(b.x << 16, b.x & 0xffff0000u, b.y << 16, b.y & 0xffff0000u)), yb4[2]);
        sumq += dot(as_type<float4>(uint4(b.z << 16, b.z & 0xffff0000u, b.w << 16, b.w & 0xffff0000u)), yb4[3]);
        const float s = simd_sum(sumq);
        if ((int)tiisg == sg) part = s;
    }
    const float tot = simd_sum(part);
    if (tiisg == 0) {
        ((device float *)dst)[r0] = tot;
    }
}

/* E4M3 codes in bytes 0..3 as value / 256, two per half2. */
static inline float4 ds4_blend_dec4(uint w) {
    const half2 a = as_type<half2>(((w << 7) & 0x3f803f80u) | ((w << 8) & 0x80008000u));   /* c0, c2 */
    const half2 b = as_type<half2>(((w >> 1) & 0x3f803f80u) | (w & 0x80008000u));         /* c1, c3 */
    return float4(float(a.x), float(b.x), float(a.y), float(b.y));
}

/* kernel_mul_mv_e4m3_f32_4_bf16 with each lane's 16 codes per row as one 16-byte word and two rows sharing a scale
 * load; the same products, K walk and reduction. Codes 16-byte aligned, ne00 % 32 == 0, ne01 even. */
kernel void kernel_e4m3_blend_r2_bf16(
        constant ds4_metal_args_mul_mv & args,
        device const uchar * codes  [[buffer(1)]],
        device const char  * src1   [[buffer(2)]],
        device       char  * dst    [[buffer(3)]],
        device const float * scales [[buffer(4)]],
        threadgroup  char  * shmem  [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short NR0 = 2;
    const short NSG = FC_mul_mv_nsg;
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NB  = 32;
    constexpr short NF  = 16;
    constexpr short NF4 = NF/4;

    const int nb  = args.ne00/NB;
    const int k16 = args.ne00/16;
    const int r0  = tgpig.x*NR0;

    device const float4 * y4  = (device const float4 *) src1;
    device const uint4  * ax4 = (device const uint4 *) (codes + (uint64_t)r0*args.ne00);
    device const float  * sx  = scales + (uint64_t)(r0/32)*nb;

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);
    const int ib0 = sgitg*NF + ix;

    float4 yl4[NF4];
    device const float4 * yb4 = y4 + (ib0*NB + il*NF)/4;

    for (int ib = ib0; ib < nb; ib += NSG*NF) {
        for (short i = 0; i < NF4; ++i) {
            yl4[i] = yb4[i];
        }
        const float s256 = sx[ib] * 256.0f;
        FOR_UNROLL (short row = 0; row < NR0; row++) {
            const uint4 w = ax4[row*k16 + ib*2 + il];
            float sumq = 0.f;
            sumq += dot(ds4_blend_dec4(w.x) * s256, yl4[0]);
            sumq += dot(ds4_blend_dec4(w.y) * s256, yl4[1]);
            sumq += dot(ds4_blend_dec4(w.z) * s256, yl4[2]);
            sumq += dot(ds4_blend_dec4(w.w) * s256, yl4[3]);
            sumf[row] += sumq;
        }
        yb4 += NSG*NF*NW/4;
    }

    helper_mv_reduce_and_write<NR0, true>((device float *) dst, sumf, r0, args.ne01, tiisg, sgitg, shmem);
}

/* Barrier-free E4M3 -> BF16 matvec for ne00 == 6144 (nb = 192, Engram KV), matching NSG=8
 * kernel_e4m3_blend_r2_bf16 bit-for-bit: 4 independent SGs/TG x 2 rows = 8 rows/TG
 * (3,200 TGs instead of 12,800), zero barriers, zero shmem, balanced work across all 4 SGs. */
kernel void kernel_e4m3_blend_k192_nr2_bf16(
        constant ds4_metal_args_mul_mv & args,
        device const uchar * codes  [[buffer(1)]],
        device const char  * src1   [[buffer(2)]],
        device       char  * dst    [[buffer(3)]],
        device const float * scales [[buffer(4)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short NR0 = 2;
    constexpr short NB  = 32;
    constexpr short NF  = 16;
    constexpr int   NB_K = 192;
    constexpr int   K16  = 384;

    const int r0 = ((int)tgpig.x * 4 + (int)sgitg) * NR0;
    if (r0 >= args.ne01) return;

    device const float4 * y4  = (device const float4 *)src1;
    device const uint4  * ax4 = (device const uint4 *)(codes + (uint64_t)r0 * 6144u);
    device const float  * sx  = scales + (uint64_t)(r0 >> 5) * NB_K;

    const short ix = tiisg >> 1;
    const short il = tiisg & 1;

    float part0 = 0.f, part1 = 0.f;
    for (int sg = 0; sg < 8; ++sg) {
        float sum0 = 0.f, sum1 = 0.f;
        for (int ib = sg * NF + ix; ib < NB_K; ib += 128) {
            device const float4 * yb4 = y4 + (ib * NB + il * NF) / 4;
            const float s256 = sx[ib] * 256.0f;
            const float4 y0 = yb4[0] * s256;
            const float4 y1 = yb4[1] * s256;
            const float4 y2 = yb4[2] * s256;
            const float4 y3 = yb4[3] * s256;

            const uint4 w0 = ax4[ib * 2 + il];
            float q0 = 0.f;
            q0 += dot(ds4_blend_dec4(w0.x), y0);
            q0 += dot(ds4_blend_dec4(w0.y), y1);
            q0 += dot(ds4_blend_dec4(w0.z), y2);
            q0 += dot(ds4_blend_dec4(w0.w), y3);
            sum0 += q0;

            const uint4 w1 = ax4[K16 + ib * 2 + il];
            float q1 = 0.f;
            q1 += dot(ds4_blend_dec4(w1.x), y0);
            q1 += dot(ds4_blend_dec4(w1.y), y1);
            q1 += dot(ds4_blend_dec4(w1.z), y2);
            q1 += dot(ds4_blend_dec4(w1.w), y3);
            sum1 += q1;
        }
        const float s0 = simd_sum(sum0);
        const float s1 = simd_sum(sum1);
        if ((int)tiisg == sg) {
            part0 = s0;
            part1 = s1;
        }
    }
    const float tot0 = simd_sum(part0);
    const float tot1 = simd_sum(part1);
    if (tiisg == 0) {
        device float * out = (device float *)dst;
        out[r0] = ds4_bf16_round(tot0);
        if (r0 + 1 < args.ne01) out[r0 + 1] = ds4_bf16_round(tot1);
    }
}

/* The same where each lane owns at most one 32-column block, dispatched with only the owning simdgroups (the others
 * would add +0); its one partial times a power-of-two scale is exact. */
kernel void kernel_e4m3_blend_owner_r2_bf16(
        constant ds4_metal_args_mul_mv & args [[buffer(0)]],
        device const uchar * codes  [[buffer(1)]],
        device const char  * src1   [[buffer(2)]],
        device       char  * dst    [[buffer(3)]],
        device const float * scales [[buffer(4)]],
        threadgroup  char  * shmem  [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short NR0 = 2;
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NB  = 32;
    constexpr short NF  = 16;

    const int nb  = args.ne00/NB;
    const int k16 = args.ne00/16;
    const int r0  = tgpig.x*NR0;

    device const float4 * y4  = (device const float4 *) src1;
    device const uint4  * ax4 = (device const uint4 *) (codes + (uint64_t)r0*args.ne00);
    device const float  * sx  = scales + (uint64_t)(r0/32)*nb;

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);
    const int ib = sgitg*NF + ix;

    if (ib < nb) {
        device const float4 * yb4 = y4 + (ib*NB + il*NF)/4;
        float4 yl4[4];
        for (short i = 0; i < 4; ++i) {
            yl4[i] = yb4[i];
        }
        const float s256 = sx[ib] * 256.0f;
        FOR_UNROLL (short row = 0; row < NR0; row++) {
            const uint4 w = ax4[row*k16 + ib*2 + il];
            float sumq = 0.f;
            sumq += dot(ds4_blend_dec4(w.x), yl4[0]);
            sumq += dot(ds4_blend_dec4(w.y), yl4[1]);
            sumq += dot(ds4_blend_dec4(w.z), yl4[2]);
            sumq += dot(ds4_blend_dec4(w.w), yl4[3]);
            sumf[row] += sumq * s256;
        }
    }

    helper_mv_reduce_and_write<NR0, true>((device float *) dst, sumf, r0, args.ne01, tiisg, sgitg, shmem);
}

// The same matvec with its output rounded to bf16.
template<typename T0, typename T04, typename T1, typename T14>
kernel void kernel_mul_mv_t_t_4_bf16(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_t_t_4_disp<T0, T04, T1, T14, constant ds4_metal_args_mul_mv &, true>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_t_t_4_bf16<half, half4, half, half4>) mul_mv_t_t_4_bf16;

template [[host_name("kernel_mul_mv_f16_f32_4_bf16")]] kernel mul_mv_t_t_4_bf16 kernel_mul_mv_t_t_4_bf16<half, half4, float, float4>;

// The rows form of the vectorized dense matvec: one simdgroup group per
// activation row, each with the single-row kernel's K walk and reduction.
template<typename T0, typename T04, typename T1, typename T14, short NR0, typename args_t, bool ROUND = false>
void kernel_mul_mv_t_t_4_rows_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NB  = 32;
    constexpr short NF  = 16;
    constexpr short NF4 = NF/4;

    const int nb = args.ne00/NB;

    const int r0 = tgpig.x*NR0;
    const int r1 = sgitg/NSG;
    const ushort sg = sgitg%NSG;
    const int im = tgpig.z;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const T1  * y  = (device const T1  *) (src1 + offset1);
    device const T14 * y4 = (device const T14 *) (src1 + offset1);

    device const T0  * ax [NR0];
    device const T04 * ax4[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;

        ax [row] = (device const T0  *) ((device char *) src0 + offset0);
        ax4[row] = (device const T04 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);

    const int ib0 = sg*NF + ix;

    T14 yl4[NF4];

    device const T14 * yb4 = y4 + (ib0*NB + il*NF)/4;

    for (int ib = ib0; ib < nb; ib += NSG*NF) {
        for (short i = 0; i < NF4; ++i) {
            yl4[i] = yb4[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const T04 * xb4 = ax4[row] + (ib*NB + il*NF)/4;

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NF4; ++i) {
                sumq += dot(float4(xb4[i]), float4(yl4[i]));
            }

            sumf[row] += sumq;
        }

        yb4 += NSG*NF*NW/4;
    }

    for (int i = nb*NB + sg*NW + tiisg; i < args.ne00; i += NW*NSG) {
        for (short row = 0; row < NR0; row++) {
            sumf[row] += ax[row][i] * y[i];
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write_rows<NR0, ROUND>(dst_f32, sumf, r0, args.ne01, tiisg, sg, (short)r1, shmem);
}

template<typename T0, typename T04, typename T1, typename T14>
kernel void kernel_mul_mv_t_t_4_rows(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    switch (args.nr0) {
        case 1: kernel_mul_mv_t_t_4_rows_impl<T0, T04, T1, T14, 1, constant ds4_metal_args_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
        case 2: kernel_mul_mv_t_t_4_rows_impl<T0, T04, T1, T14, 2, constant ds4_metal_args_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
        case 4: kernel_mul_mv_t_t_4_rows_impl<T0, T04, T1, T14, 4, constant ds4_metal_args_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
    };
}

typedef decltype(kernel_mul_mv_t_t_4_rows<half, half4, half, half4>) mul_mv_t_t_4_rows;

template [[host_name("kernel_mul_mv_f16_f32_4_rows")]] kernel mul_mv_t_t_4_rows kernel_mul_mv_t_t_4_rows<half,  half4,  float, float4>;

template<typename T0, typename T04, typename T1, typename T14>
kernel void kernel_mul_mv_t_t_4_rows_bf16(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    switch (args.nr0) {
        case 1: kernel_mul_mv_t_t_4_rows_impl<T0, T04, T1, T14, 1, constant ds4_metal_args_mul_mv &, true>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
        case 2: kernel_mul_mv_t_t_4_rows_impl<T0, T04, T1, T14, 2, constant ds4_metal_args_mul_mv &, true>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
        case 4: kernel_mul_mv_t_t_4_rows_impl<T0, T04, T1, T14, 4, constant ds4_metal_args_mul_mv &, true>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
    };
}

typedef decltype(kernel_mul_mv_t_t_4_rows_bf16<half, half4, half, half4>) mul_mv_t_t_4_rows_bf16;

template [[host_name("kernel_mul_mv_f16_f32_4_rows_bf16")]] kernel mul_mv_t_t_4_rows_bf16 kernel_mul_mv_t_t_4_rows_bf16<half,  half4,  float, float4>;

// DS4 compressor projections always compute two same-shaped F16 matvecs from
// the same normalized activation: one for projected KV and one for pooling
// scores.  This paired variant keeps the exact dense F16 row-reduction shape
// for each matrix, but shares one dispatch and one activation stream.
template<short NR0, typename args_t>
void kernel_mul_mv_f16_f32_pair_4_impl(
        args_t args,
        device const char * src0_a,
        device const char * src0_b,
        device const char * src1,
        device       char * dst_a,
        device       char * dst_b,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NB  = 32;
    constexpr short NF  = 16;
    constexpr short NF4 = NF/4;

    const int nb = args.ne00/NB;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const float  * y  = (device const float  *) (src1 + offset1);
    device const float4 * y4 = (device const float4 *) (src1 + offset1);

    device const half  * ax_a [NR0];
    device const half4 * ax4_a[NR0];
    device const half  * ax_b [NR0];
    device const half4 * ax4_b[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;

        ax_a [row] = (device const half  *) ((device char *) src0_a + offset0);
        ax4_a[row] = (device const half4 *) ((device char *) src0_a + offset0);
        ax_b [row] = (device const half  *) ((device char *) src0_b + offset0);
        ax4_b[row] = (device const half4 *) ((device char *) src0_b + offset0);
    }

    float sum_a[NR0] = { 0.f };
    float sum_b[NR0] = { 0.f };

    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);

    const int ib0 = sgitg*NF + ix;

    float4 yl4[NF4];

    device const float4 * yb4 = y4 + (ib0*NB + il*NF)/4;

    for (int ib = ib0; ib < nb; ib += NSG*NF) {
        for (short i = 0; i < NF4; ++i) {
            yl4[i] = yb4[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const half4 * xb4_a = ax4_a[row] + (ib*NB + il*NF)/4;
            device const half4 * xb4_b = ax4_b[row] + (ib*NB + il*NF)/4;

            float suma = 0.f;
            float sumb = 0.f;
            FOR_UNROLL (short i = 0; i < NF4; ++i) {
                const float4 yv = float4(yl4[i]);
                suma += dot(float4(xb4_a[i]), yv);
                sumb += dot(float4(xb4_b[i]), yv);
            }

            sum_a[row] += suma;
            sum_b[row] += sumb;
        }

        yb4 += NSG*NF*NW/4;
    }

    for (int i = nb*NB + sgitg*NW + tiisg; i < args.ne00; i += NW*NSG) {
        for (short row = 0; row < NR0; row++) {
            const float yi = y[i];
            sum_a[row] += ax_a[row][i] * yi;
            sum_b[row] += ax_b[row][i] * yi;
        }
    }

    device float * dst_a_f32 = (device float *) dst_a + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;
    device float * dst_b_f32 = (device float *) dst_b + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write<NR0>(dst_a_f32, sum_a, r0, args.ne01, tiisg, sgitg, shmem);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    helper_mv_reduce_and_write<NR0>(dst_b_f32, sum_b, r0, args.ne01, tiisg, sgitg, shmem);
}

template<typename args_t>
void kernel_mul_mv_f16_f32_pair_4_disp(
        args_t args,
        device const char * src0_a,
        device const char * src0_b,
        device const char * src1,
        device       char * dst_a,
        device       char * dst_b,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    switch (args.nr0) {
        case 2: kernel_mul_mv_f16_f32_pair_4_impl<2>(args, src0_a, src0_b, src1, dst_a, dst_b, shmem, tgpig, tiisg, sgitg); break;
        case 4: kernel_mul_mv_f16_f32_pair_4_impl<4>(args, src0_a, src0_b, src1, dst_a, dst_b, shmem, tgpig, tiisg, sgitg); break;
    }
}

kernel void kernel_mul_mv_f16_f32_pair_4(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0_a,
        device const char * src0_b,
        device const char * src1,
        device       char * dst_a,
        device       char * dst_b,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_f16_f32_pair_4_disp<constant ds4_metal_args_mul_mv &>(
            args, src0_a, src0_b, src1, dst_a, dst_b, shmem, tgpig, tiisg, sgitg);
}

// Decode compressor projection plus recurrent-state append. The paired
// matvec remains unchanged and still materializes both F32 outputs. After a
// device-memory barrier, the first NR0 threads reload those exact stored bits
// and perform the same state write and score+APE addition as
// kernel_dsv4_compressor_store_one.
kernel void kernel_mul_mv_f16_f32_pair_compressor_store_4(
        constant ds4_metal_args_mul_mv & args,
        constant ds4_metal_args_compressor_pair_store & store,
        device const char * src0_a,
        device const char * src0_b,
        device const char * src1,
        device       char * dst_a,
        device       char * dst_b,
        device const char * ape,
        device       float * state_kv,
        device       float * state_score,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_f16_f32_pair_4_disp<constant ds4_metal_args_mul_mv &>(
            args, src0_a, src0_b, src1, dst_a, dst_b,
            shmem, tgpig, tiisg, sgitg);

    threadgroup_barrier(mem_flags::mem_device);

    if (tiitg >= args.nr0 || store.width == 0u || store.ratio == 0u) {
        return;
    }
    const uint col = tgpig.x * (uint)args.nr0 + tiitg;
    if (col >= store.width) return;

    const uint pos_mod = store.pos % store.ratio;
    const uint dst_row = store.ratio == 4u ? store.ratio + pos_mod : pos_mod;
    const uint dst = dst_row * store.width + col;
    const uint ape_i = pos_mod * store.width + col;

    device volatile const float * projected_kv =
            (device volatile const float *)dst_a;
    device volatile const float * projected_score =
            (device volatile const float *)dst_b;
    float ape_v;
    if (store.ape_type == 1u) {
        ape_v = (float)(((device const half *)ape)[ape_i]);
    } else {
        ape_v = ((device const float *)ape)[ape_i];
    }

    state_kv[dst] = projected_kv[col];
    state_score[dst] = projected_score[col] + ape_v;
}

// Decode compressor + indexer-compressor projection in one dispatch.  Both
// pairs read the same normalized activation with the same F16 matvec shape,
// so one launch covers all four matrices: threadgroups below the first
// range boundary run the exact paired matvec + state store of
// kernel_mul_mv_f16_f32_pair_compressor_store_4 for the attention
// compressor, the rest for the indexer compressor.  Per-row reduction trees
// and the per-threadgroup state stores are unchanged, keeping the fused
// result bit-identical to the two separate dispatches while removing one
// dispatch per decode layer.
kernel void kernel_mul_mv_f16_f32_quad_compressor_store_4(
        constant ds4_metal_args_mul_mv & args,
        constant ds4_metal_args_compressor_pair_store & store0,
        constant ds4_metal_args_compressor_pair_store & store1,
        device const char * src0_a0,
        device const char * src0_b0,
        device const char * src0_a1,
        device const char * src0_b1,
        device const char * src1,
        device       char * dst_a0,
        device       char * dst_b0,
        device       char * dst_a1,
        device       char * dst_b1,
        device const char * ape0,
        device const char * ape1,
        device       float * state0_kv,
        device       float * state0_score,
        device       float * state1_kv,
        device       float * state1_score,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig  [[threadgroup_position_in_grid]],
        ushort tiitg  [[thread_index_in_threadgroup]],
        ushort tiisg  [[thread_index_in_simdgroup]],
        ushort sgitg  [[simdgroup_index_in_threadgroup]]) {
    constexpr short NR0 = 2;
    const uint tgs0 = ((uint)store0.width + NR0 - 1u) / NR0;
    const bool second = tgpig.x >= tgs0;

    uint3 local_tgpig = tgpig;
    if (second) local_tgpig.x = tgpig.x - tgs0;

    ds4_metal_args_mul_mv largs = args;
    largs.nr0 = NR0;
    largs.ne01 = second ? (int32_t)store1.width : (int32_t)store0.width;

    if (!second) {
        kernel_mul_mv_f16_f32_pair_4_impl<NR0>(
                largs, src0_a0, src0_b0, src1, dst_a0, dst_b0,
                shmem, local_tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_f16_f32_pair_4_impl<NR0>(
                largs, src0_a1, src0_b1, src1, dst_a1, dst_b1,
                shmem, local_tgpig, tiisg, sgitg);
    }

    threadgroup_barrier(mem_flags::mem_device);

    // State append: identical to the paired store kernel, scoped to the
    // range this threadgroup just projected (its own outputs only).
    constant ds4_metal_args_compressor_pair_store & store = second ? store1 : store0;
    if (tiitg >= NR0 || store.width == 0u || store.ratio == 0u) {
        return;
    }
    const uint col = local_tgpig.x * (uint)NR0 + tiitg;
    if (col >= store.width) return;

    const uint pos_mod = store.pos % store.ratio;
    const uint dst_row = store.ratio == 4u ? store.ratio + pos_mod : pos_mod;
    const uint dst = dst_row * store.width + col;
    const uint ape_i = pos_mod * store.width + col;

    device volatile const float * projected_kv = second
        ? (device volatile const float *)dst_a1
        : (device volatile const float *)dst_a0;
    device volatile const float * projected_score = second
        ? (device volatile const float *)dst_b1
        : (device volatile const float *)dst_b0;
    device const char * ape = second ? ape1 : ape0;
    device float * state_kv = second ? state1_kv : state0_kv;
    device float * state_score = second ? state1_score : state0_score;

    float ape_v;
    if (store.ape_type == 1u) {
        ape_v = (float)(((device const half *)ape)[ape_i]);
    } else {
        ape_v = ((device const float *)ape)[ape_i];
    }

    state_kv[dst] = projected_kv[col];
    state_score[dst] = projected_score[col] + ape_v;
}

/* Decode-only fusion: one dispatch covers the q_a/kv Q8 pair projection and
 * the four F16 compressor projections (attention + indexer) with their
 * state-store epilogue.  Both stages read the same normalized attention
 * input and write disjoint outputs.  The q_a/kv range hosts two virtual
 * NSG=4 cohorts per threadgroup, each an exact replica of
 * kernel_mul_mv_q8_0_f32_pair (same per-lane K walk and reduction tree, cf.
 * kernel_dsv4_router_shared_gate_up_q8_0); the compressor ranges run
 * kernel_mul_mv_f16_f32_pair_4_impl<2> and the paired store epilogue
 * verbatim, so every output bit matches the two separate dispatches. */
kernel void kernel_dsv4_qkv_pair_quad_compressor_store_q8_0(
        constant ds4_metal_args_mul_mv & args0,
        constant ds4_metal_args_mul_mv & args1,
        constant ds4_metal_args_mul_mv & cargs,
        constant ds4_metal_args_compressor_pair_store & store0,
        constant ds4_metal_args_compressor_pair_store & store1,
        constant uint & pair_vtgs,
        device const char * qw0,
        device const char * qw1,
        device const char * cw0a,
        device const char * cw0b,
        device const char * cw1a,
        device const char * cw1b,
        device const char * src1,
        device       char * dst0,
        device       char * dst1,
        device       char * cdst_a0,
        device       char * cdst_b0,
        device       char * cdst_a1,
        device       char * cdst_b1,
        device const char * ape0,
        device const char * ape1,
        device       float * state0_kv,
        device       float * state0_score,
        device       float * state1_kv,
        device       float * state1_score,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig  [[threadgroup_position_in_grid]],
        ushort tiitg  [[thread_index_in_threadgroup]],
        ushort tiisg  [[thread_index_in_simdgroup]],
        ushort sgitg  [[simdgroup_index_in_threadgroup]]) {
    constexpr short NW = N_SIMDWIDTH;
    const uint pair_ctgs = (pair_vtgs + 1u) / 2u;

    if (tgpig.x < pair_ctgs) {
        /* Q8 pair range: cohort c of threadgroup t runs virtual pair
         * threadgroup 2t+c with the original NSG=4 mapping. */
        constexpr short NSG = 4;
        constexpr short NQ  = 8;
        constexpr short NR0 = 2;
        const uint   cohort = sgitg >> 2;
        const ushort vsg    = sgitg & 3u;
        const uint   vt     = tgpig.x * 2u + cohort;
        const bool   valid  = vt < pair_vtgs;

        const int r0 = vt * NR0;
        const bool active_a = valid && r0 < args0.ne01;
        const bool active_b = valid && r0 < args1.ne01;
        const int nb = args0.ne00 / QK8_0;

        device const float *y = (device const float *)src1;
        device const block_q8_0 *ax_a[NR0];
        device const block_q8_0 *ax_b[NR0];
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            const int out_row = r0 + row;
            ax_a[row] = active_a && out_row < args0.ne01
                ? (device const block_q8_0 *)(qw0 + (uint64_t)out_row * args0.nb01)
                : (device const block_q8_0 *)qw0;
            ax_b[row] = active_b && out_row < args1.ne01
                ? (device const block_q8_0 *)(qw1 + (uint64_t)out_row * args1.nb01)
                : (device const block_q8_0 *)qw1;
        }

        float suma[NR0] = { 0.f };
        float sumb[NR0] = { 0.f };
        const short ix = tiisg / (NW / NQ);
        const short il = tiisg % (NW / NQ);
        const int ib0 = vsg * NQ + ix;
        float yl[NQ];
        device const float *yb = y + ib0 * QK8_0 + il * NQ;

        if (valid) {
            for (int ib = ib0; ib < nb; ib += NSG * NQ) {
                FOR_UNROLL (short i = 0; i < NQ; ++i) {
                    yl[i] = yb[i];
                }
                FOR_UNROLL (short row = 0; row < NR0; ++row) {
                    const int out_row = r0 + row;
                    if (active_a && out_row < args0.ne01) {
                        device const int8_t *qs = ax_a[row][ib].qs + il * NQ;
                        float sumq = 0.f;
                        FOR_UNROLL (short i = 0; i < NQ; ++i) {
                            sumq += qs[i] * yl[i];
                        }
                        suma[row] += sumq * ax_a[row][ib].d;
                    }
                    if (active_b && out_row < args1.ne01) {
                        device const int8_t *qs = ax_b[row][ib].qs + il * NQ;
                        float sumq = 0.f;
                        FOR_UNROLL (short i = 0; i < NQ; ++i) {
                            sumq += qs[i] * yl[i];
                        }
                        sumb[row] += sumq * ax_b[row][ib].d;
                    }
                }
                yb += NSG * NQ * QK8_0;
            }
        }

        threadgroup float *shared =
            (threadgroup float *)shmem + cohort * (2 * NR0 * NW);
        threadgroup float *sha[NR0];
        threadgroup float *shb[NR0];
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            sha[row] = shared + NW * row;
            shb[row] = shared + NW * (NR0 + row);
            if (vsg == 0) {
                sha[row][tiisg] = 0.0f;
                if (active_b) shb[row][tiisg] = 0.0f;
            }
            suma[row] = simd_sum(suma[row]);
            if (active_b) sumb[row] = simd_sum(sumb[row]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            if (tiisg == 0) {
                sha[row][vsg] = suma[row];
                if (active_b) shb[row][vsg] = sumb[row];
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        device float *out_a = (device float *)dst0;
        device float *out_b = (device float *)dst1;
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            const float total_a = simd_sum(sha[row][tiisg]);
            if (tiisg == 0 && vsg == 0) {
                const int out_row = r0 + row;
                if (active_a && out_row < args0.ne01) out_a[out_row] = total_a;
            }
            if (active_b) {
                const float total_b = simd_sum(shb[row][tiisg]);
                if (tiisg == 0 && vsg == 0) {
                    const int out_row = r0 + row;
                    if (out_row < args1.ne01) out_b[out_row] = total_b;
                }
            }
        }
        return;
    }

    /* Compressor quad range: verbatim body of
     * kernel_mul_mv_f16_f32_quad_compressor_store_4 on the shifted grid. */
    constexpr short NR0 = 2;
    const uint lx = tgpig.x - pair_ctgs;
    const uint tgs0 = ((uint)store0.width + NR0 - 1u) / NR0;
    const bool second = lx >= tgs0;

    uint3 local_tgpig = tgpig;
    local_tgpig.x = second ? lx - tgs0 : lx;

    ds4_metal_args_mul_mv largs = cargs;
    largs.nr0 = NR0;
    largs.ne01 = second ? (int32_t)store1.width : (int32_t)store0.width;

    if (!second) {
        kernel_mul_mv_f16_f32_pair_4_impl<NR0>(
                largs, cw0a, cw0b, src1, cdst_a0, cdst_b0,
                shmem, local_tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_f16_f32_pair_4_impl<NR0>(
                largs, cw1a, cw1b, src1, cdst_a1, cdst_b1,
                shmem, local_tgpig, tiisg, sgitg);
    }

    threadgroup_barrier(mem_flags::mem_device);

    // State append: identical to the paired store kernel, scoped to the
    // range this threadgroup just projected (its own outputs only).
    constant ds4_metal_args_compressor_pair_store & store = second ? store1 : store0;
    if (tiitg >= NR0 || store.width == 0u || store.ratio == 0u) {
        return;
    }
    const uint col = local_tgpig.x * (uint)NR0 + tiitg;
    if (col >= store.width) return;

    const uint pos_mod = store.pos % store.ratio;
    const uint dst_row = store.ratio == 4u ? store.ratio + pos_mod : pos_mod;
    const uint dst = dst_row * store.width + col;
    const uint ape_i = pos_mod * store.width + col;

    device volatile const float * projected_kv = second
        ? (device volatile const float *)cdst_a1
        : (device volatile const float *)cdst_a0;
    device volatile const float * projected_score = second
        ? (device volatile const float *)cdst_b1
        : (device volatile const float *)cdst_b0;
    device const char * ape = second ? ape1 : ape0;
    device float * state_kv = second ? state1_kv : state0_kv;
    device float * state_score = second ? state1_score : state0_score;

    float ape_v;
    if (store.ape_type == 1u) {
        ape_v = (float)(((device const half *)ape)[ape_i]);
    } else {
        ape_v = ((device const float *)ape)[ape_i];
    }

    state_kv[dst] = projected_kv[col];
    state_score[dst] = projected_score[col] + ape_v;
}

template<typename T0, typename T1, typename args_t>
void kernel_mul_mv_t_t_short_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig,
        ushort tiisg) {
    const int r0 = tgpig.x*32 + tiisg;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    if (r0 >= args.ne01) {
        return;
    }

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

    const uint64_t offset0 = r0*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;

    device const T0 * x = (device const T0 *) (src0 + offset0);

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const T1 * y = (device const T1 *) (src1 + offset1);

    float res = 0.0f;

    for (int i = 0; i < args.ne00; ++i) {
        res += (float) x[i] * (float) y[i];
    }

    dst_f32[(uint64_t)r1*args.ne0 + r0] = res;
}

// Scalar fallback for short rows. It trades parallelism for lower dispatch and
// reduction overhead when DS4 asks for tiny dense matvecs.
template<typename T0, typename T1>
kernel void kernel_mul_mv_t_t_short(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    kernel_mul_mv_t_t_short_impl<T0, T1, constant ds4_metal_args_mul_mv &>(
        args,
        src0,
        src1,
        dst,
        tgpig,
        tiisg);
}

typedef decltype(kernel_mul_mv_t_t_short<half, half>) mul_mv_t_t_short_t;

// Host-visible short-row dense matvec variants.
template [[host_name("kernel_mul_mv_f32_f32_short")]] kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<float, float>;
template [[host_name("kernel_mul_mv_f16_f32_short")]] kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<half,  float>;

template <typename type4x4>
void dequantize_f32(device const float4x4 * src, short il, thread type4x4 & reg) {
    reg = (type4x4)(*src);
}

template <typename type4x4>
void dequantize_f16(device const half4x4 * src, short il, thread type4x4 & reg) {
    reg = (type4x4)(*src);
}

template <typename type4x4>
void dequantize_q8_0(device const block_q8_0 *xb, short il, thread type4x4 & reg) {
    device const int8_t * qs = ((device const int8_t *)xb->qs);
    const float d = xb->d;

    float4x4 reg_f;

    for (int i = 0; i < 16; i++) {
        reg_f[i/4][i%4] = (qs[i + 16*il] * d);
    }

    reg = (type4x4) reg_f;
}

struct ds4_dense_block_q4_0 {
    half d;
    uchar qs[16];
};

struct ds4_dense_block_q4_K {
    half d;
    half dmin;
    uchar scales[12];
    uchar qs[128];
};

static inline uchar2 ds4_dense_q4_K_scale_min(int j, int k, device const uchar *q) {
    return j < 4 ? uchar2{uchar(q[j + 0 + k] & 63), uchar(q[j + 4 + k] & 63)}
                 : uchar2{uchar((q[j + 4 + k] & 0x0f) | ((q[j - 4 + k] & 0xc0) >> 2)),
                          uchar((q[j + 4 + k] >> 4) | ((q[j - 0 + k] & 0xc0) >> 2))};
}

template <typename type4x4>
void dequantize_dense_q4_0(device const ds4_dense_block_q4_0 *xb, short il, thread type4x4 &reg) {
    float4x4 reg_f;
    const float d = (float)xb->d;
    const int base = 16 * (int)il;
    for (int i = 0; i < 16; i++) {
        const int k = base + i;
        /* ggml Q4_0: elems 0..15 = low nibbles of qs[0..15], 16..31 = high. */
        const uchar packed = xb->qs[(uint)(k & 15)];
        const uchar q = (k < 16) ? (packed & 0x0f) : (packed >> 4);
        reg_f[i / 4][i % 4] = d * ((float)q - 8.0f);
    }
    reg = (type4x4)reg_f;
}

template <typename type4x4>
void dequantize_dense_q4_K(device const ds4_dense_block_q4_K *xb, short il, thread type4x4 &reg) {
    device const uchar *q = xb->qs;
    short is = (il / 4) * 2;
    q = q + (il / 4) * 32 + 16 * (il & 1);
    il = il & 3;
    const uchar2 sc = ds4_dense_q4_K_scale_min(is, il / 2, xb->scales);
    const float d = il < 2 ? (float)xb->d : (float)xb->d * (1.0f / 16.0f);
    const float min = (float)xb->dmin;
    const float dl = d * sc[0];
    const float ml = min * sc[1];
    const ushort mask = il < 2 ? 0x0F : 0xF0;

    float4x4 reg_f;
    for (int i = 0; i < 16; ++i) {
        reg_f[i / 4][i % 4] = dl * (q[i] & mask) - ml;
    }
    reg = (type4x4)reg_f;
}

/*
 * Bit-identical twin of dequantize_q8_0 for the MPP staging loop: same
 * half(float(qs[i]) * d) per element, but the 16 consecutive int8 lanes are
 * fetched as eight aligned 16-bit loads instead of sixteen byte loads.
 * xb->qs is always 2-byte aligned (block_q8_0.d is a half).
 */
void dequantize_q8_0_pairs(device const block_q8_0 *xb, short il, thread half4x4 & reg) {
    device const ushort *qs16 = (device const ushort *)(xb->qs + 16*il);
    const float d = xb->d;

    float4x4 reg_f;

    FOR_UNROLL (short i = 0; i < 8; i++) {
        const ushort u = qs16[i];
        reg_f[i/2][(i%2)*2 + 0] = ((float)(int8_t)(u & 0xFF)) * d;
        reg_f[i/2][(i%2)*2 + 1] = ((float)(int8_t)(u >> 8)) * d;
    }

    reg = (half4x4) reg_f;
}

/* Materialize the same half-rounded Q8 weights used by tiled matmul once
 * per projection. Eight threads cover each block, four adjacent values each. */
kernel void kernel_q8_prefill_unpack(
        constant uint &n_blocks,
        device const block_q8_0 *src,
        device half4 *dst,
        uint gid [[thread_position_in_grid]]) {
    const uint block = gid / 8u;
    if (block >= n_blocks) return;
    const uint i = (gid % 8u) * 4u;
    const float d = (float)src[block].d;
    float4 values;
    for (uint j = 0; j < 4; j++) values[j] = (float)src[block].qs[i+j] * d;
    dst[gid] = half4(values);
}

template <typename type4>
void dequantize_q8_0_t4(device const block_q8_0 *xb, short il, thread type4 & reg) {
    device const int8_t * qs = ((device const int8_t *)xb->qs);
    const float d = xb->d;

    for (int i = 0; i < 4; i++) {
        reg[i] = (qs[4*(il%4) + i + 16*(il/4)] * d);
    }
}

template <typename type4>
void dequantize_dense_q4_0_t4(device const ds4_dense_block_q4_0 *xb, short il, thread type4 &reg) {
    const float d = (float)xb->d;
    const int base = 4 * (int)il;
    for (int i = 0; i < 4; i++) {
        const int k = base + i;
        /* ggml Q4_0: elems 0..15 = low nibbles of qs[0..15], 16..31 = high. */
        const uchar packed = xb->qs[(uint)(k & 15)];
        const uchar q = (k < 16) ? (packed & 0x0f) : (packed >> 4);
        reg[i] = d * ((float)q - 8.0f);
    }
}

template <typename type4>
void dequantize_dense_q4_K_t4(device const ds4_dense_block_q4_K *xb, short il, thread type4 &reg) {
    float4x4 tmp;
    dequantize_dense_q4_K(xb, il / 4, tmp);
    const short row = il & 3;
    for (int i = 0; i < 4; i++) {
        reg[i] = tmp[row][i];
    }
}

// DS4 small-batch mat-vec kernel used for 2..8 prompt tokens.
template<short r1ptg, typename q_t, short chpb, void (*deq_t4)(device const q_t *, short, thread float4 &) >
void kernel_mul_mv_ext_q4_f32_impl(
        constant ds4_metal_args_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG   = FC_mul_mv_nsg;
    const short nxpsg = FC_mul_mv_nxpsg;

    const short chpt = 4; // chunks per thread

    const short nypsg = (32/nxpsg);

    const short tx = tiisg%nxpsg;
    const short ty = tiisg/nxpsg;

    const int i01 = tgpig.x*(nypsg*NSG) + nypsg*sgitg + ty;
    const int i11 = tgpig.y*r1ptg;
    const int i1m = tgpig.z;

    const int i12 = i1m%args.ne12;
    const int i13 = i1m/args.ne12;

    const uint64_t offset0 = i01*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
    const uint64_t offset1 = i11*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const q_t * xq = (i01 < args.ne01) ? (device const q_t *) (src0 + offset0) + tx/chpb : (device const q_t *) src0;

    device const float4 * y4[r1ptg];

    for (int ir1 = 0; ir1 < r1ptg; ++ir1) {
        y4[ir1] = (i11 + ir1 < args.ne11) ? (device const float4 *) (src1 + offset1 + ir1*args.nb11) + tx : (device const float4 *) src1;
    }

    float sumf[r1ptg] = { [ 0 ... r1ptg - 1 ] = 0.0f };

    short cch = tx%chpb; // current chunk index

    for (int ich = tx; 4*ich < args.ne00; ich += chpt*nxpsg) {
        float4 lx[chpt];

#pragma unroll(chpt)
        for (short ch = 0; ch < chpt; ++ch) {
            deq_t4(xq, cch, lx[ch]);

            cch += nxpsg;
            if (cch >= chpb) {
                xq  += cch/chpb;
                cch %= chpb;
            }
        }

#pragma unroll(chpt)
        for (short ch = 0; ch < chpt; ++ch) {
#pragma unroll(r1ptg)
            for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
                sumf[ir1] += dot(lx[ch], y4[ir1][ch*nxpsg]);
            }
        }

#pragma unroll(r1ptg)
        for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
            y4[ir1] += chpt*nxpsg;
        }
    }

    // reduce only the threads in each row
    for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
        if (nxpsg >= 32) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1], 16);
        }
        if (nxpsg >= 16) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  8);
        }
        if (nxpsg >= 8) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  4);
        }
        if (nxpsg >= 4) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  2);
        }
        if (nxpsg >= 2) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  1);
        }
    }

    if (tx == 0) {
        for (short ir1 = 0; ir1 < r1ptg && i11 + ir1 < args.ne11; ++ir1) {
            device float * dst_f32 = (device float *) dst + (uint64_t)i1m*args.ne0*args.ne1 + (uint64_t)(i11 + ir1)*args.ne0;

            if (i01 < args.ne01) {
                dst_f32[i01] = sumf[ir1];
            }
        }
    }
}

// Small-batch prompt matvec for 2..5 tokens. It bridges decode-style matvec and
// full matmul when DS4 prefill chunks are too small to amortize matrix tiles.
template<short r1ptg, typename q_t, short epb, void (*deq_t4)(device const q_t *, short, thread float4 &)>
kernel void kernel_mul_mv_ext_q4_f32_disp(
        constant ds4_metal_args_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_ext_q4_f32_impl<r1ptg, q_t, epb/4, deq_t4>(args, src0, src1, dst, tgpig, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_ext_q4_f32_disp<2, block_q8_0, 32, dequantize_q8_0_t4>) mul_mv_ext_q4_f32_t;

// Host-visible small-batch variants for r1=2..5 during tiny prompt/support
// paths.
template [[host_name("kernel_mul_mv_ext_f32_f32_r1_2")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, float4,     4,  dequantize_f32_t4>;
template [[host_name("kernel_mul_mv_ext_f32_f32_r1_3")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, float4,     4,  dequantize_f32_t4>;
template [[host_name("kernel_mul_mv_ext_f32_f32_r1_4")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, float4,     4,  dequantize_f32_t4>;
template [[host_name("kernel_mul_mv_ext_f32_f32_r1_5")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, float4,     4,  dequantize_f32_t4>;

template<short r1ptg>
void kernel_mul_mv_ext_q8_0_pair_swiglu_f32_impl(
        constant ds4_metal_args_mul_mv_ext & args,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst_gate,
        device       char * dst_up,
        device       char * dst_mid,
        constant     float &clamp_value,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG   = FC_mul_mv_nsg;
    const short nxpsg = FC_mul_mv_nxpsg;

    const short chpt = 4;
    const short chpb = 8;
    const short nypsg = (32/nxpsg);

    const short tx = tiisg%nxpsg;
    const short ty = tiisg/nxpsg;

    const int i01 = tgpig.x*(nypsg*NSG) + nypsg*sgitg + ty;
    const int i11 = tgpig.y*r1ptg;
    const int i1m = tgpig.z;

    const int i12 = i1m%args.ne12;
    const int i13 = i1m/args.ne12;

    const uint64_t offset0 = i01*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
    const uint64_t offset1 = i11*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q8_0 * xq_gate =
        (i01 < args.ne01) ? (device const block_q8_0 *)(src0_gate + offset0) + tx/chpb
                          : (device const block_q8_0 *)src0_gate;
    device const block_q8_0 * xq_up =
        (i01 < args.ne01) ? (device const block_q8_0 *)(src0_up + offset0) + tx/chpb
                          : (device const block_q8_0 *)src0_up;

    device const float4 * y4[r1ptg];
    for (int ir1 = 0; ir1 < r1ptg; ++ir1) {
        y4[ir1] = (i11 + ir1 < args.ne11)
            ? (device const float4 *)(src1 + offset1 + ir1*args.nb11) + tx
            : (device const float4 *)src1;
    }

    float sum_gate[r1ptg] = { [ 0 ... r1ptg - 1 ] = 0.0f };
    float sum_up[r1ptg]   = { [ 0 ... r1ptg - 1 ] = 0.0f };

    short cch = tx%chpb;
    for (int ich = tx; 4*ich < args.ne00; ich += chpt*nxpsg) {
        float4 lg[chpt];
        float4 lu[chpt];

#pragma unroll(chpt)
        for (short ch = 0; ch < chpt; ++ch) {
            dequantize_q8_0_t4(xq_gate, cch, lg[ch]);
            dequantize_q8_0_t4(xq_up,   cch, lu[ch]);

            cch += nxpsg;
            if (cch >= chpb) {
                xq_gate += cch/chpb;
                xq_up   += cch/chpb;
                cch %= chpb;
            }
        }

#pragma unroll(chpt)
        for (short ch = 0; ch < chpt; ++ch) {
#pragma unroll(r1ptg)
            for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
                const float4 y = y4[ir1][ch*nxpsg];
                sum_gate[ir1] += dot(lg[ch], y);
                sum_up[ir1] += dot(lu[ch], y);
            }
        }

#pragma unroll(r1ptg)
        for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
            y4[ir1] += chpt*nxpsg;
        }
    }

    for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
        if (nxpsg >= 32) {
            sum_gate[ir1] += simd_shuffle_down(sum_gate[ir1], 16);
            sum_up[ir1]   += simd_shuffle_down(sum_up[ir1],   16);
        }
        if (nxpsg >= 16) {
            sum_gate[ir1] += simd_shuffle_down(sum_gate[ir1],  8);
            sum_up[ir1]   += simd_shuffle_down(sum_up[ir1],    8);
        }
        if (nxpsg >= 8) {
            sum_gate[ir1] += simd_shuffle_down(sum_gate[ir1],  4);
            sum_up[ir1]   += simd_shuffle_down(sum_up[ir1],    4);
        }
        if (nxpsg >= 4) {
            sum_gate[ir1] += simd_shuffle_down(sum_gate[ir1],  2);
            sum_up[ir1]   += simd_shuffle_down(sum_up[ir1],    2);
        }
        if (nxpsg >= 2) {
            sum_gate[ir1] += simd_shuffle_down(sum_gate[ir1],  1);
            sum_up[ir1]   += simd_shuffle_down(sum_up[ir1],    1);
        }
    }

    if (tx == 0 && i01 < args.ne01) {
        for (short ir1 = 0; ir1 < r1ptg && i11 + ir1 < args.ne11; ++ir1) {
            const uint64_t dst_base =
                (uint64_t)i1m*args.ne0*args.ne1 + (uint64_t)(i11 + ir1)*args.ne0;
            device float * gate_f32 = (device float *)dst_gate + dst_base;
            device float * up_f32   = (device float *)dst_up   + dst_base;
            device float * mid_f32  = (device float *)dst_mid  + dst_base;

            const float gate = sum_gate[ir1];
            const float up = sum_up[ir1];
            gate_f32[i01] = gate;
            up_f32[i01] = up;

            float g = gate;
            float u = up;
            if (clamp_value > 1.0e-6f) {
                g = min(g, clamp_value);
                u = clamp(u, -clamp_value, clamp_value);
            }
            const float silu = g / (1.0f + exp(-g));
            mid_f32[i01] = silu * u;
        }
    }
}

template<short r1ptg>
kernel void kernel_mul_mv_ext_q8_0_pair_swiglu_f32_disp(
        constant ds4_metal_args_mul_mv_ext & args,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst_gate,
        device       char * dst_up,
        device       char * dst_mid,
        constant     float &clamp_value,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_ext_q8_0_pair_swiglu_f32_impl<r1ptg>(
            args, src0_gate, src0_up, src1, dst_gate, dst_up, dst_mid, clamp_value,
            tgpig, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_ext_q8_0_pair_swiglu_f32_disp<2>) mul_mv_ext_q8_0_pair_swiglu_f32_t;

// Host-visible small-batch variants. DS4 currently needs F16 and Q8_0 weights
// for r1=2..5 during the prompt path.
template [[host_name("kernel_mul_mv_ext_f16_f32_r1_2")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, half4,      4,  dequantize_f16_t4>;
template [[host_name("kernel_mul_mv_ext_f16_f32_r1_3")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, half4,      4,  dequantize_f16_t4>;
template [[host_name("kernel_mul_mv_ext_f16_f32_r1_4")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, half4,      4,  dequantize_f16_t4>;
template [[host_name("kernel_mul_mv_ext_f16_f32_r1_5")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, half4,      4,  dequantize_f16_t4>;

template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_2")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q8_0, 32, dequantize_q8_0_t4>;
template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_3")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q8_0, 32, dequantize_q8_0_t4>;
template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_4")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q8_0, 32, dequantize_q8_0_t4>;
template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_5")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q8_0, 32, dequantize_q8_0_t4>;

template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_1")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<1, ds4_dense_block_q4_0, 32,  dequantize_dense_q4_0_t4>;
template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_2")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, ds4_dense_block_q4_0, 32,  dequantize_dense_q4_0_t4>;
template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_3")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, ds4_dense_block_q4_0, 32,  dequantize_dense_q4_0_t4>;
template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_4")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, ds4_dense_block_q4_0, 32,  dequantize_dense_q4_0_t4>;
template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_5")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, ds4_dense_block_q4_0, 32,  dequantize_dense_q4_0_t4>;

template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_1")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<1, ds4_dense_block_q4_K, 256, dequantize_dense_q4_K_t4>;
template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_2")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, ds4_dense_block_q4_K, 256, dequantize_dense_q4_K_t4>;
template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_3")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, ds4_dense_block_q4_K, 256, dequantize_dense_q4_K_t4>;
template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_4")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, ds4_dense_block_q4_K, 256, dequantize_dense_q4_K_t4>;
template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_5")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, ds4_dense_block_q4_K, 256, dequantize_dense_q4_K_t4>;

template [[host_name("kernel_mul_mv_ext_q8_0_pair_swiglu_f32_r1_2")]] kernel mul_mv_ext_q8_0_pair_swiglu_f32_t kernel_mul_mv_ext_q8_0_pair_swiglu_f32_disp<2>;
template [[host_name("kernel_mul_mv_ext_q8_0_pair_swiglu_f32_r1_3")]] kernel mul_mv_ext_q8_0_pair_swiglu_f32_t kernel_mul_mv_ext_q8_0_pair_swiglu_f32_disp<3>;
template [[host_name("kernel_mul_mv_ext_q8_0_pair_swiglu_f32_r1_4")]] kernel mul_mv_ext_q8_0_pair_swiglu_f32_t kernel_mul_mv_ext_q8_0_pair_swiglu_f32_disp<4>;
template [[host_name("kernel_mul_mv_ext_q8_0_pair_swiglu_f32_r1_5")]] kernel mul_mv_ext_q8_0_pair_swiglu_f32_t kernel_mul_mv_ext_q8_0_pair_swiglu_f32_disp<5>;

constant bool FC_mul_mm_bc_inp [[function_constant(FC_MUL_MM + 0)]];
constant bool FC_mul_mm_bc_out [[function_constant(FC_MUL_MM + 1)]];

#ifdef DS4_METAL_HAS_TENSOR
// Retained Metal4/TensorOps dense prefill kernel.  The legacy MPP prototype
// staged both operands in threadgroup memory; this version stages only the
// model weight tile and lets MPP read the dense RHS activation matrix directly
// from device memory.  That direct-RHS shape was the clear win for DS4's large
// aligned F16/Q8_0 prompt matmuls.  The host selects the widest token tile that
// evenly divides the batch, with 128-token tiles retained after the 64-token
// retest was neutral or slower.
//
// The host dispatch guarantees M % NR0 == 0 and K % NK == 0, so the dequant
// stage does no bounds work.  The weight tile is double-buffered: the next
// k-step's dequant overlaps the current cooperative matmul, so the k-loop
// needs one threadgroup barrier per step instead of two.
template<
    short NR1,
    typename SA, typename SA_4x4, typename block_q, short nl,
    void (*dequantize_func)(device const block_q *, short, thread SA_4x4 &),
    typename T0, typename T0_4x4, typename T1>
kernel void kernel_mul_mm_mpp_direct_rhs(
        constant ds4_metal_args_mul_mm & args,
        device const char * srcA,
        device const char * srcB,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    (void) sgitg;

    constexpr int NR0 = 64;
    constexpr int NK  = 32;
    constexpr int NL  = NK/16;
    constexpr int NUM_THREADS = 128;

    const int K = args.ne00;
    const int M = args.ne0;
    const int N = args.ne1;
    const int im = tgpig.z;
    const int i12 = im%args.ne12;
    const int i13 = im/args.ne12;
    const int r0 = tgpig.y*NR0;
    const int r1 = tgpig.x*NR1;

    const uint64_t offset0 = (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;

    threadgroup SA *sa = (threadgroup SA *)shmem;
    auto tA0 = tensor(sa,          dextents<int32_t, 2>(NK, NR0));
    auto tA1 = tensor(sa + NR0*NK, dextents<int32_t, 2>(NK, NR0));

    device T1 *ptrB = (device T1 *)(srcB + args.nb12*i12 + args.nb13*i13);
    const int strideB = args.nb11/sizeof(T1);
    auto tB = tensor(ptrB, dextents<int32_t, 2>(K, N), array<int, 2>({1, strideB}));

    matmul2d<
        matmul2d_descriptor(NR1, NR0, NK, false, true, true,
            matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;

    auto cT = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA0), float>();

    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            cT[i] = 0.0f;
        }
    }

    // NR0*NL/NUM_THREADS 16-value weight chunks per thread (1 at NR0=64).
    auto stage_tile = [&](const int loop_k, threadgroup SA *buf) {
        FOR_UNROLL (int work = tiitg; work < NR0*NL; work += NUM_THREADS) {
            const int row = work / NL;
            const int k_chunk = work % NL;
            const int k_pos = loop_k + k_chunk*16;
            const short k_base = k_chunk*16;
            if (is_same<T0_4x4, block_q>::value && FC_mul_mm_bc_inp) {
                device const T0 *row_ptr_f =
                    (device const T0 *)(srcA + args.nb01*(r0 + row) + offset0);
                FOR_UNROLL (short i = 0; i < 16; i++) {
                    buf[row*NK + k_base + i] = (SA)row_ptr_f[k_pos + i];
                }
            } else {
                device const block_q *row_ptr =
                    (device const block_q *)(srcA + args.nb01*(r0 + row) + offset0);
                SA_4x4 temp_a;
                dequantize_func(row_ptr + k_pos/(16*nl), (k_pos/16)%nl, temp_a);
                typedef vec<SA, 4> SA4;
                threadgroup SA4 *dst4 = (threadgroup SA4 *)(buf + row*NK + k_base);
                dst4[0] = temp_a[0];
                dst4[1] = temp_a[1];
                dst4[2] = temp_a[2];
                dst4[3] = temp_a[3];
            }
        }
    };

    stage_tile(0, sa);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint buf_sel = 0;
    for (int loop_k = 0; loop_k < K; loop_k += NK) {
        auto mA = (buf_sel ? tA1 : tA0).slice(0, 0);
        auto mB = tB.slice(loop_k, r1);
        mm.run(mB, mA, cT);

        const int next_k = loop_k + NK;
        if (next_k < K) {
            buf_sel ^= 1u;
            stage_tile(next_k, buf_sel ? sa + NR0*NK : sa);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float *dst_batch = (device float *)dst + im*N*M;
    auto tD = tensor(dst_batch, dextents<int32_t, 2>(M, N), array<int, 2>({1, M}));
    auto mD = tD.slice(r0, r1);
    cT.store(mD);
}

typedef decltype(kernel_mul_mm_mpp_direct_rhs<32, half, half4x4, float4x4, 1, dequantize_f32, float, float4x4, float>) mul_mm_mpp_direct_rhs_t;

template [[host_name("kernel_mul_mm_f16_f32_mpp_direct_rhs")]]  kernel mul_mm_mpp_direct_rhs_t kernel_mul_mm_mpp_direct_rhs<32, half, half4x4, half4x4, 1, dequantize_f16,  half,  half4x4,  float>;
template [[host_name("kernel_mul_mm_f16_f32_mpp_direct_rhs_n64")]]  kernel mul_mm_mpp_direct_rhs_t kernel_mul_mm_mpp_direct_rhs<64, half, half4x4, half4x4, 1, dequantize_f16,  half,  half4x4,  float>;
template [[host_name("kernel_mul_mm_f16_f32_mpp_direct_rhs_n128")]]  kernel mul_mm_mpp_direct_rhs_t kernel_mul_mm_mpp_direct_rhs<128, half, half4x4, half4x4, 1, dequantize_f16,  half,  half4x4,  float>;
template [[host_name("kernel_mul_mm_q4_0_f32_nax_direct_rhs")]] kernel mul_mm_mpp_direct_rhs_t kernel_mul_mm_mpp_direct_rhs<32, half, half4x4, ds4_dense_block_q4_0, 2, dequantize_dense_q4_0, float, float4x4, float>;
template [[host_name("kernel_mul_mm_q4_0_f32_nax_direct_rhs_n64")]] kernel mul_mm_mpp_direct_rhs_t kernel_mul_mm_mpp_direct_rhs<64, half, half4x4, ds4_dense_block_q4_0, 2, dequantize_dense_q4_0, float, float4x4, float>;
template [[host_name("kernel_mul_mm_q4_0_f32_nax_direct_rhs_n128")]] kernel mul_mm_mpp_direct_rhs_t kernel_mul_mm_mpp_direct_rhs<128, half, half4x4, ds4_dense_block_q4_0, 2, dequantize_dense_q4_0, float, float4x4, float>;
template [[host_name("kernel_mul_mm_q4_K_f32_nax_direct_rhs")]] kernel mul_mm_mpp_direct_rhs_t kernel_mul_mm_mpp_direct_rhs<32, half, half4x4, ds4_dense_block_q4_K, 16, dequantize_dense_q4_K, float, float4x4, float>;
template [[host_name("kernel_mul_mm_q4_K_f32_nax_direct_rhs_n64")]] kernel mul_mm_mpp_direct_rhs_t kernel_mul_mm_mpp_direct_rhs<64, half, half4x4, ds4_dense_block_q4_K, 16, dequantize_dense_q4_K, float, float4x4, float>;
template [[host_name("kernel_mul_mm_q4_K_f32_nax_direct_rhs_n128")]] kernel mul_mm_mpp_direct_rhs_t kernel_mul_mm_mpp_direct_rhs<128, half, half4x4, ds4_dense_block_q4_K, 16, dequantize_dense_q4_K, float, float4x4, float>;

template [[host_name("kernel_mul_mm_q8_0_f32_nax_direct_rhs")]] kernel mul_mm_mpp_direct_rhs_t kernel_mul_mm_mpp_direct_rhs<32, half, half4x4, block_q8_0, 2, dequantize_q8_0_pairs, float, float4x4, float>;
template [[host_name("kernel_mul_mm_q8_0_f32_nax_direct_rhs_n64")]] kernel mul_mm_mpp_direct_rhs_t kernel_mul_mm_mpp_direct_rhs<64, half, half4x4, block_q8_0, 2, dequantize_q8_0_pairs, float, float4x4, float>;
template [[host_name("kernel_mul_mm_q8_0_f32_nax_direct_rhs_n128")]] kernel mul_mm_mpp_direct_rhs_t kernel_mul_mm_mpp_direct_rhs<128, half, half4x4, block_q8_0, 2, dequantize_q8_0_pairs, float, float4x4, float>;
#endif

// Tiled matrix-matrix kernel used for prompt batches larger than 8. DS4 uses
// this to turn prefill into large simdgroup matrix operations; each block_q
// contains 16*nl weights.
template<typename S0, typename S0_4x4, typename S0_8x8, typename S1, typename S1_2x4, typename S1_8x8, typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread S0_4x4 &), typename T0, typename T0_4x4, typename T1, typename T1_2x4>
kernel void kernel_mul_mm(
        constant ds4_metal_args_mul_mm & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    threadgroup S0 * sa = (threadgroup S0 *)(shmem);
    threadgroup S1 * sb = (threadgroup S1 *)(shmem + 64u*32u*sizeof(S0));

    constexpr int NR0 = 64;
    constexpr int NR1 = 32;

    constexpr int NK  = 32;
    constexpr int NL0 = NK/16;
    constexpr int NL1 = NK/8;

    const int im = tgpig.z;
    const int r0 = tgpig.y*NR0;
    const int r1 = tgpig.x*NR1;

    // if this block is of 64x32 shape or smaller
    const short nr0 = (args.ne0 - r0 < NR0) ? (args.ne0 - r0) : NR0;
    const short nr1 = (args.ne1 - r1 < NR1) ? (args.ne1 - r1) : NR1;

    // a thread shouldn't load data outside of the matrix
    const short lr0 = ((short)tiitg/NL0) < nr0 ? ((short)tiitg/NL0) : nr0 - 1; // 0 .. 63
    const short lr1 = ((short)tiitg/NL1) < nr1 ? ((short)tiitg/NL1) : nr1 - 1; // 0 .. 31

    const short il0 = (tiitg % NL0);

    short il = il0;

    const int i12 = im%args.ne12;
    const int i13 = im/args.ne12;

    const uint64_t offset0 = (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
    const short    offset1 = il0/nl;

    device const block_q * x = (device const block_q *)(src0 + args.nb01*(r0 + lr0) + offset0) + offset1;

    const short iy = 8*(tiitg % NL1);

    device const T1 * y = (device const T1 *)(src1
        + args.nb13*i13
        + args.nb12*i12
        + args.nb11*(r1 + lr1)
        + args.nb10*iy);

    S0_8x8 ma[4];
    S1_8x8 mb[2];

    simdgroup_float8x8 mc[8];

    for (short i = 0; i < 8; i++){
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }

    for (int loop_k = 0; loop_k < args.ne00; loop_k += NK) {
        // load data and store to threadgroup memory
        if (is_same<T0_4x4, block_q>::value && FC_mul_mm_bc_inp) {
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // no need for dequantization
            for (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;

                const short lx = (tiitg/NL0)%8;
                const short ly = i%8;

                const short ib = 8*sx + sy;

                *(sa + 64*ib + 8*ly + lx) = loop_k + 16*il + i < args.ne00 ? *((device T0 *) x + i) : 0;
            }
        } else {
            S0_4x4 temp_a;
            dequantize_func(x, il, temp_a);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            FOR_UNROLL (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;

                const short lx = (tiitg/NL0)%8;
                const short ly = i%8;

                const short ib = 8*sx + sy;

                // Pointer-form store avoids a slower address-lowering path in
                // current Apple Metal compilers for this dequantized tile write.
                *(sa + 64*ib + 8*ly + lx) = temp_a[i/4][i%4];
            }
        }

        if (FC_mul_mm_bc_inp) {
            for (short i = 0; i < 8; ++i) {
                const short sx = (tiitg%NL1);
                const short sy = (tiitg/NL1)/8;

                const short lx = i;
                const short ly = (tiitg/NL1)%8;

                const short ib = 4*sx + sy;

                *(sb + 64*ib + 8*ly + lx) = loop_k + iy + i < args.ne00 ? (S1) *((device T1 *) y + i) : 0;
            }
        } else {
            const short sx = (tiitg%NL1);
            const short sy = (tiitg/NL1)/8;

            const short ly = (tiitg/NL1)%8;

            const short ib = 4*sx + sy;

            *(threadgroup S1_2x4 *)(sb + 64*ib + 8*ly) = (S1_2x4)(*((device T1_2x4 *) y));
        }

        il = (il + 2 < nl) ? il + 2 : il % 2;
        x  = (il < 2) ? x + (2 + nl - 1)/nl : x;

        y += NK;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // load matrices from threadgroup memory and conduct outer products
        threadgroup const S0 * lsma = (sa + 4*64*(sgitg%2));
        threadgroup const S1 * lsmb = (sb + 2*64*(sgitg/2));

        FOR_UNROLL (short ik = 0; ik < NK/8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);

            FOR_UNROLL (short i = 0; i < 4; i++) {
                simdgroup_load(ma[i], lsma + 64*i, 8, 0, false);
            }

            simdgroup_barrier(mem_flags::mem_none);

            FOR_UNROLL (short i = 0; i < 2; i++) {
                simdgroup_load(mb[i], lsmb + 64*i, 8, 0, false);
            }

            simdgroup_barrier(mem_flags::mem_none);

            FOR_UNROLL (short i = 0; i < 8; i++){
                simdgroup_multiply_accumulate(mc[i], mb[i/4], ma[i%4], mc[i]);
            }

            lsma += 8*64;
            lsmb += 4*64;
        }
    }

    if (!FC_mul_mm_bc_out || (r0 + NR0 <= args.ne0 && r1 + NR1 <= args.ne1)) {
        // if no bounds checks on the output are needed, we can directly write to device memory
        device float * C = (device float *) dst +
            (r0 + 32*(sgitg &  1)) + \
            (r1 + 16*(sgitg >> 1)) * args.ne0 + im*args.ne1*args.ne0;

        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], C + 8*(i%4) + 8*args.ne0*(i/4), args.ne0, 0, false);
        }
    } else {
        // block is smaller than 64x32, we should avoid writing data outside of the matrix
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup float * temp_str = ((threadgroup float *) shmem) + 32*(sgitg&1) + (16*(sgitg >> 1))*NR0;

        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], temp_str + 8*(i%4) + 8*NR0*(i/4), NR0, 0, false);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgitg == 0) {
            for (int j = tiitg; j < nr1; j += NR1) {
                device float  * D  = (device float  *) dst + r0 + (r1 + j)*args.ne0 + im*args.ne1*args.ne0;
                device float4 * D4 = (device float4 *) D;

                threadgroup float  * C  = temp_str + (j*NR0);
                threadgroup float4 * C4 = (threadgroup float4 *) C;

                int i = 0;
                for (; i < nr0/4; i++) {
                    *(D4 + i) = *(C4 + i);
                }

                i *= 4;
                for (; i < nr0; i++) {
                    *(D + i) = *(C + i);
                }
            }
        }
    }
}

/* Narrow HC-down prefill on M1 Max: a 32-channel x 16-token tile gives
 * four times as many independent threadgroups as the generic 64 x 32 tile.
 * Launch exactly 64 threads and 3072 bytes of shared memory. Keep the same
 * half RHS staging and four K8 MMA updates per K32 step as kernel_mul_mm;
 * no split-K or new reduction is introduced. The host limits this tradeoff
 * to measured HC-down shapes; larger GEMMs retain their wider reuse tile. */
template<typename S0, typename S0_4x4, typename S0_8x8, typename S1, typename S1_2x4, typename S1_8x8, typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread S0_4x4 &), typename T0, typename T0_4x4, typename T1, typename T1_2x4>
kernel void kernel_qwen4_hc_down_mm32x16(
        constant ds4_metal_args_mul_mm & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    threadgroup S0 * sa = (threadgroup S0 *)(shmem);
    threadgroup S1 * sb = (threadgroup S1 *)(shmem + 32u*32u*sizeof(S0));

    constexpr int NR0 = 32;
    constexpr int NR1 = 16;

    constexpr int NK  = 32;
    constexpr int NL0 = NK/16;
    constexpr int NL1 = NK/8;

    const int im = tgpig.z;
    const int r0 = tgpig.y*NR0;
    const int r1 = tgpig.x*NR1;

    // if this block is of 32x16 shape or smaller
    const short nr0 = (args.ne0 - r0 < NR0) ? (args.ne0 - r0) : NR0;
    const short nr1 = (args.ne1 - r1 < NR1) ? (args.ne1 - r1) : NR1;

    // a thread shouldn't load data outside of the matrix
    const short lr0 = ((short)tiitg/NL0) < nr0 ? ((short)tiitg/NL0) : nr0 - 1; // 0 .. 31
    const short lr1 = ((short)tiitg/NL1) < nr1 ? ((short)tiitg/NL1) : nr1 - 1; // 0 .. 15

    const short il0 = (tiitg % NL0);

    short il = il0;

    const int i12 = im%args.ne12;
    const int i13 = im/args.ne12;

    const uint64_t offset0 = (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
    const short    offset1 = il0/nl;

    device const block_q * x = (device const block_q *)(src0 + args.nb01*(r0 + lr0) + offset0) + offset1;

    const short iy = 8*(tiitg % NL1);

    device const T1 * y = (device const T1 *)(src1
        + args.nb13*i13
        + args.nb12*i12
        + args.nb11*(r1 + lr1)
        + args.nb10*iy);

    S0_8x8 ma[2];
    S1_8x8 mb[2];

    simdgroup_float8x8 mc[4];

    for (short i = 0; i < 4; i++){
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }

    for (int loop_k = 0; loop_k < args.ne00; loop_k += NK) {
        // load data and store to threadgroup memory
        if (is_same<T0_4x4, block_q>::value && FC_mul_mm_bc_inp) {
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // no need for dequantization
            for (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;

                const short lx = (tiitg/NL0)%8;
                const short ly = i%8;

                const short ib = 4*sx + sy;

                *(sa + 64*ib + 8*ly + lx) = loop_k + 16*il + i < args.ne00 ? *((device T0 *) x + i) : 0;
            }
        } else {
            S0_4x4 temp_a;
            dequantize_func(x, il, temp_a);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            FOR_UNROLL (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;

                const short lx = (tiitg/NL0)%8;
                const short ly = i%8;

                const short ib = 4*sx + sy;

                // Pointer-form store avoids a slower address-lowering path in
                // current Apple Metal compilers for this dequantized tile write.
                *(sa + 64*ib + 8*ly + lx) = temp_a[i/4][i%4];
            }
        }

        if (FC_mul_mm_bc_inp) {
            for (short i = 0; i < 8; ++i) {
                const short sx = (tiitg%NL1);
                const short sy = (tiitg/NL1)/8;

                const short lx = i;
                const short ly = (tiitg/NL1)%8;

                const short ib = 2*sx + sy;

                *(sb + 64*ib + 8*ly + lx) = loop_k + iy + i < args.ne00 ? (S1) *((device T1 *) y + i) : 0;
            }
        } else {
            const short sx = (tiitg%NL1);
            const short sy = (tiitg/NL1)/8;

            const short ly = (tiitg/NL1)%8;

            const short ib = 2*sx + sy;

            *(threadgroup S1_2x4 *)(sb + 64*ib + 8*ly) = (S1_2x4)(*((device T1_2x4 *) y));
        }

        il = (il + 2 < nl) ? il + 2 : il % 2;
        x  = (il < 2) ? x + (2 + nl - 1)/nl : x;

        y += NK;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // load matrices from threadgroup memory and conduct outer products
        threadgroup const S0 * lsma = (sa + 2*64*(sgitg%2));
        threadgroup const S1 * lsmb = sb;

        FOR_UNROLL (short ik = 0; ik < NK/8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);

            FOR_UNROLL (short i = 0; i < 2; i++) {
                simdgroup_load(ma[i], lsma + 64*i, 8, 0, false);
            }

            simdgroup_barrier(mem_flags::mem_none);

            FOR_UNROLL (short i = 0; i < 2; i++) {
                simdgroup_load(mb[i], lsmb + 64*i, 8, 0, false);
            }

            simdgroup_barrier(mem_flags::mem_none);

            FOR_UNROLL (short i = 0; i < 4; i++){
                simdgroup_multiply_accumulate(mc[i], mb[i/2], ma[i%2], mc[i]);
            }

            lsma += 4*64;
            lsmb += 2*64;
        }
    }

    if (!FC_mul_mm_bc_out || (r0 + NR0 <= args.ne0 && r1 + NR1 <= args.ne1)) {
        // if no bounds checks on the output are needed, we can directly write to device memory
        device float * C = (device float *) dst +
            (r0 + 16*(sgitg &  1)) + \
            r1 * args.ne0 + im*args.ne1*args.ne0;

        for (short i = 0; i < 4; i++) {
            simdgroup_store(mc[i], C + 8*(i%2) + 8*args.ne0*(i/2), args.ne0, 0, false);
        }
    } else {
        // block is smaller than 32x16, we should avoid writing data outside of the matrix
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup float * temp_str = ((threadgroup float *) shmem) + 16*(sgitg&1);

        for (short i = 0; i < 4; i++) {
            simdgroup_store(mc[i], temp_str + 8*(i%2) + 8*NR0*(i/2), NR0, 0, false);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgitg == 0) {
            for (int j = tiitg; j < nr1; j += 32) {
                device float  * D  = (device float  *) dst + r0 + (r1 + j)*args.ne0 + im*args.ne1*args.ne0;
                device float4 * D4 = (device float4 *) D;

                threadgroup float  * C  = temp_str + (j*NR0);
                threadgroup float4 * C4 = (threadgroup float4 *) C;

                int i = 0;
                for (; i < nr0/4; i++) {
                    *(D4 + i) = *(C4 + i);
                }

                i *= 4;
                for (; i < nr0; i++) {
                    *(D + i) = *(C + i);
                }
            }
        }
    }
}

typedef decltype(kernel_qwen4_hc_down_mm32x16<half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, half4x4, 1, dequantize_f16, half, half4x4, float, float2x4>) qwen4_hc_down_mm_t;
template [[host_name("kernel_qwen4_hc_down_mm_f16")]] kernel qwen4_hc_down_mm_t kernel_qwen4_hc_down_mm32x16<half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, half4x4, 1, dequantize_f16, half, half4x4, float, float2x4>;

// Legacy F16-weight/F32-RHS prefill matmul with a per-row RMS scale applied at
// the existing F32-to-F16 RHS staging boundary.  The tile layout, half inputs,
// float accumulators, and output path intentionally mirror kernel_mul_mm so the
// only arithmetic change versus materializing RMSNorm first is where x*scale is
// rounded from F32 to F16.
kernel void kernel_mul_mm_f16_f32_scaled(
        constant ds4_metal_args_mul_mm & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const float * scales,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    threadgroup half * sa = (threadgroup half *)(shmem);
    threadgroup half * sb = (threadgroup half *)(shmem + 4096);

    constexpr int NR0 = 64;
    constexpr int NR1 = 32;

    constexpr int NK  = 32;
    constexpr int NL0 = NK/16;
    constexpr int NL1 = NK/8;

    const int im = tgpig.z;
    const int r0 = tgpig.y*NR0;
    const int r1 = tgpig.x*NR1;

    // if this block is of 64x32 shape or smaller
    const short nr0 = (args.ne0 - r0 < NR0) ? (args.ne0 - r0) : NR0;
    const short nr1 = (args.ne1 - r1 < NR1) ? (args.ne1 - r1) : NR1;

    // a thread shouldn't load data outside of the matrix
    const short lr0 = ((short)tiitg/NL0) < nr0 ? ((short)tiitg/NL0) : nr0 - 1; // 0 .. 63
    const short lr1 = ((short)tiitg/NL1) < nr1 ? ((short)tiitg/NL1) : nr1 - 1; // 0 .. 31

    const short il0 = (tiitg % NL0);

    short il = il0;

    const int i12 = im%args.ne12;
    const int i13 = im/args.ne12;

    const uint64_t offset0 = (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
    const short    offset1 = il0;

    device const half4x4 * x = (device const half4x4 *)(src0 + args.nb01*(r0 + lr0) + offset0) + offset1;

    const short iy = 8*(tiitg % NL1);

    device const float * y = (device const float *)(src1
        + args.nb13*i13
        + args.nb12*i12
        + args.nb11*(r1 + lr1)
        + args.nb10*iy);
    const float row_scale = scales[r1 + lr1];

    simdgroup_half8x8 ma[4];
    simdgroup_half8x8 mb[2];

    simdgroup_float8x8 mc[8];

    for (short i = 0; i < 8; i++){
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }

    for (int loop_k = 0; loop_k < args.ne00; loop_k += NK) {
        // load data and store to threadgroup memory
        if (FC_mul_mm_bc_inp) {
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // no need for dequantization
            for (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;

                const short lx = (tiitg/NL0)%8;
                const short ly = i%8;

                const short ib = 8*sx + sy;

                *(sa + 64*ib + 8*ly + lx) = loop_k + 16*il + i < args.ne00 ? *((device half *) x + i) : 0;
            }
        } else {
            half4x4 temp_a;
            dequantize_f16(x, il, temp_a);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            FOR_UNROLL (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;

                const short lx = (tiitg/NL0)%8;
                const short ly = i%8;

                const short ib = 8*sx + sy;

                // Pointer-form store matches the legacy F16 tile layout.
                *(sa + 64*ib + 8*ly + lx) = temp_a[i/4][i%4];
            }
        }

        if (FC_mul_mm_bc_inp) {
            for (short i = 0; i < 8; ++i) {
                const short sx = (tiitg%NL1);
                const short sy = (tiitg/NL1)/8;

                const short lx = i;
                const short ly = (tiitg/NL1)%8;

                const short ib = 4*sx + sy;
                const float scaled = loop_k + iy + i < args.ne00 ? y[i] * row_scale : 0.0f;

                *(sb + 64*ib + 8*ly + lx) = (half)scaled;
            }
        } else {
            const short sx = (tiitg%NL1);
            const short sy = (tiitg/NL1)/8;

            const short ly = (tiitg/NL1)%8;

            const short ib = 4*sx + sy;

            const float2x4 raw = *((device const float2x4 *) y);
            float2x4 scaled;
            scaled[0] = raw[0] * row_scale;
            scaled[1] = raw[1] * row_scale;
            *(threadgroup half2x4 *)(sb + 64*ib + 8*ly) = (half2x4)scaled;
        }

        il = (il + 2 < 1) ? il + 2 : il % 2;
        x  = (il < 2) ? x + 2 : x;

        y += NK;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // load matrices from threadgroup memory and conduct outer products
        threadgroup const half * lsma = (sa + 4*64*(sgitg%2));
        threadgroup const half * lsmb = (sb + 2*64*(sgitg/2));

        FOR_UNROLL (short ik = 0; ik < NK/8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);

            FOR_UNROLL (short i = 0; i < 4; i++) {
                simdgroup_load(ma[i], lsma + 64*i, 8, 0, false);
            }

            simdgroup_barrier(mem_flags::mem_none);

            FOR_UNROLL (short i = 0; i < 2; i++) {
                simdgroup_load(mb[i], lsmb + 64*i, 8, 0, false);
            }

            simdgroup_barrier(mem_flags::mem_none);

            FOR_UNROLL (short i = 0; i < 8; i++){
                simdgroup_multiply_accumulate(mc[i], mb[i/4], ma[i%4], mc[i]);
            }

            lsma += 8*64;
            lsmb += 4*64;
        }
    }

    if (!FC_mul_mm_bc_out || (r0 + NR0 <= args.ne0 && r1 + NR1 <= args.ne1)) {
        // if no bounds checks on the output are needed, we can directly write to device memory
        device float * C = (device float *) dst +
            (r0 + 32*(sgitg &  1)) + \
            (r1 + 16*(sgitg >> 1)) * args.ne0 + im*args.ne1*args.ne0;

        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], C + 8*(i%4) + 8*args.ne0*(i/4), args.ne0, 0, false);
        }
    } else {
        // block is smaller than 64x32, we should avoid writing data outside of the matrix
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup float * temp_str = ((threadgroup float *) shmem) + 32*(sgitg&1) + (16*(sgitg >> 1))*NR0;

        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], temp_str + 8*(i%4) + 8*NR0*(i/4), NR0, 0, false);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgitg == 0) {
            for (int j = tiitg; j < nr1; j += NR1) {
                device float  * D  = (device float  *) dst + r0 + (r1 + j)*args.ne0 + im*args.ne1*args.ne0;
                device float4 * D4 = (device float4 *) D;

                threadgroup float  * C  = temp_str + (j*NR0);
                threadgroup float4 * C4 = (threadgroup float4 *) C;

                int i = 0;
                for (; i < nr0/4; i++) {
                    *(D4 + i) = *(C4 + i);
                }

                i *= 4;
                for (; i < nr0; i++) {
                    *(D + i) = *(C + i);
                }
            }
        }
    }
}

typedef decltype(kernel_mul_mm<half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, float4x4, 1, dequantize_f32, float, float4x4, float, float2x4>) mul_mm_t;

// Dense prefill variants, including a full-F32 router without half conversion.
template [[host_name("kernel_mul_mm_f32_f32_full")]] kernel mul_mm_t kernel_mul_mm<float, float4x4, simdgroup_float8x8, float, float2x4, simdgroup_float8x8, float4x4, 1, dequantize_f32, float, float4x4, float, float2x4>;
template [[host_name("kernel_mul_mm_f16_f32")]]  kernel mul_mm_t kernel_mul_mm<half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, half4x4, 1, dequantize_f16,  half,  half4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_q8_0_f32")]] kernel mul_mm_t kernel_mul_mm<half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, block_q8_0, 2, dequantize_q8_0, float, float4x4, float, float2x4>;
template [[host_name("kernel_mul_mm_q4_0_f32")]] kernel mul_mm_t kernel_mul_mm<half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, ds4_dense_block_q4_0, 2, dequantize_dense_q4_0, float, float4x4, float, float2x4>;
template [[host_name("kernel_mul_mm_q4_K_f32")]] kernel mul_mm_t kernel_mul_mm<half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, ds4_dense_block_q4_K, 16, dequantize_dense_q4_K, float, float4x4, float, float2x4>;
