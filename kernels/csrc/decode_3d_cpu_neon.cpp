#include <ATen/Parallel.h>
#include <torch/extension.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define LLM_AE_HAS_NEON 1
#else
#define LLM_AE_HAS_NEON 0
#endif

namespace llm_ae {

bool cpu_has_neon() {
    return LLM_AE_HAS_NEON != 0;
}

namespace {

template <typename OutT>
inline void write_pair_to_out(OutT* dst, float v0, float v1) {
    dst[0] = static_cast<OutT>(v0);
    dst[1] = static_cast<OutT>(v1);
}

#if LLM_AE_HAS_NEON
// Decode 4 adjacent quads in parallel for one row `r` across paired slices `(d0, d1)`
// when `tile_w == 8` and `scale_group_size % 8 == 0` (true for g=64 and g=128).
template <bool HasCompander, typename OutT>
inline void decode_row8_int4_neon(
    const uint8_t* __restrict__ b_d0,
    const uint8_t* __restrict__ b_d1,
    float s0,
    float s1,
    const float* __restrict__ c4,
    const float* __restrict__ w4x4,
    const float* __restrict__ b4,
    float inv0,
    float inv1,
    OutT* __restrict__ out_d0,
    OutT* __restrict__ out_d1
) {
    // Load 4 bytes for d0 and 4 bytes for d1 into scalar registers and unpack nibbles [-8, 7].
    const float32x4_t q0 = {
        static_cast<float>(static_cast<int>(b_d0[0] & 0x0F) - 8) * s0,
        static_cast<float>(static_cast<int>(b_d0[1] & 0x0F) - 8) * s0,
        static_cast<float>(static_cast<int>(b_d0[2] & 0x0F) - 8) * s0,
        static_cast<float>(static_cast<int>(b_d0[3] & 0x0F) - 8) * s0,
    };
    const float32x4_t q1 = {
        static_cast<float>(static_cast<int>((b_d0[0] >> 4) & 0x0F) - 8) * s0,
        static_cast<float>(static_cast<int>((b_d0[1] >> 4) & 0x0F) - 8) * s0,
        static_cast<float>(static_cast<int>((b_d0[2] >> 4) & 0x0F) - 8) * s0,
        static_cast<float>(static_cast<int>((b_d0[3] >> 4) & 0x0F) - 8) * s0,
    };
    const float32x4_t q2 = {
        static_cast<float>(static_cast<int>(b_d1[0] & 0x0F) - 8) * s1,
        static_cast<float>(static_cast<int>(b_d1[1] & 0x0F) - 8) * s1,
        static_cast<float>(static_cast<int>(b_d1[2] & 0x0F) - 8) * s1,
        static_cast<float>(static_cast<int>(b_d1[3] & 0x0F) - 8) * s1,
    };
    const float32x4_t q3 = {
        static_cast<float>(static_cast<int>((b_d1[0] >> 4) & 0x0F) - 8) * s1,
        static_cast<float>(static_cast<int>((b_d1[1] >> 4) & 0x0F) - 8) * s1,
        static_cast<float>(static_cast<int>((b_d1[2] >> 4) & 0x0F) - 8) * s1,
        static_cast<float>(static_cast<int>((b_d1[3] >> 4) & 0x0F) - 8) * s1,
    };

    float32x4_t t0 = q0;
    float32x4_t t1 = q1;
    float32x4_t t2 = q2;
    float32x4_t t3 = q3;

    if constexpr (HasCompander) {
        t0 = vfmaq_n_f32(q0, vmulq_f32(q0, vabsq_f32(q0)), c4[0]);
        t1 = vfmaq_n_f32(q1, vmulq_f32(q1, vabsq_f32(q1)), c4[1]);
        t2 = vfmaq_n_f32(q2, vmulq_f32(q2, vabsq_f32(q2)), c4[2]);
        t3 = vfmaq_n_f32(q3, vmulq_f32(q3, vabsq_f32(q3)), c4[3]);
    }

    float32x4_t o0 = vdupq_n_f32(b4[0]);
    o0 = vfmaq_n_f32(o0, t0, w4x4[0]);
    o0 = vfmaq_n_f32(o0, t1, w4x4[1]);
    o0 = vfmaq_n_f32(o0, t2, w4x4[2]);
    o0 = vfmaq_n_f32(o0, t3, w4x4[3]);
    o0 = vmulq_n_f32(o0, inv0);

    float32x4_t o1 = vdupq_n_f32(b4[1]);
    o1 = vfmaq_n_f32(o1, t0, w4x4[4]);
    o1 = vfmaq_n_f32(o1, t1, w4x4[5]);
    o1 = vfmaq_n_f32(o1, t2, w4x4[6]);
    o1 = vfmaq_n_f32(o1, t3, w4x4[7]);
    o1 = vmulq_n_f32(o1, inv0);

    float32x4_t o2 = vdupq_n_f32(b4[2]);
    o2 = vfmaq_n_f32(o2, t0, w4x4[8]);
    o2 = vfmaq_n_f32(o2, t1, w4x4[9]);
    o2 = vfmaq_n_f32(o2, t2, w4x4[10]);
    o2 = vfmaq_n_f32(o2, t3, w4x4[11]);
    o2 = vmulq_n_f32(o2, inv1);

    float32x4_t o3 = vdupq_n_f32(b4[3]);
    o3 = vfmaq_n_f32(o3, t0, w4x4[12]);
    o3 = vfmaq_n_f32(o3, t1, w4x4[13]);
    o3 = vfmaq_n_f32(o3, t2, w4x4[14]);
    o3 = vfmaq_n_f32(o3, t3, w4x4[15]);
    o3 = vmulq_n_f32(o3, inv1);

    if constexpr (std::is_same_v<OutT, float>) {
        float32x4x2_t pair0 = {o0, o1};
        float32x4x2_t pair1 = {o2, o3};
        vst2q_f32(out_d0, pair0);
        vst2q_f32(out_d1, pair1);
    } else {
        alignas(16) float tmp0[4], tmp1[4], tmp2[4], tmp3[4];
        vst1q_f32(tmp0, o0);
        vst1q_f32(tmp1, o1);
        vst1q_f32(tmp2, o2);
        vst1q_f32(tmp3, o3);
        for (int cp = 0; cp < 4; ++cp) {
            out_d0[2 * cp + 0] = static_cast<OutT>(tmp0[cp]);
            out_d0[2 * cp + 1] = static_cast<OutT>(tmp1[cp]);
            out_d1[2 * cp + 0] = static_cast<OutT>(tmp2[cp]);
            out_d1[2 * cp + 1] = static_cast<OutT>(tmp3[cp]);
        }
    }
}

template <bool HasCompander, typename OutT>
inline void decode_row8_int8_neon(
    const int8_t* __restrict__ i_d0,
    const int8_t* __restrict__ i_d1,
    float s0,
    float s1,
    const float* __restrict__ c4,
    const float* __restrict__ w4x4,
    const float* __restrict__ b4,
    float inv0,
    float inv1,
    OutT* __restrict__ out_d0,
    OutT* __restrict__ out_d1
) {
    const float32x4_t q0 = {
        static_cast<float>(i_d0[0]) * s0,
        static_cast<float>(i_d0[2]) * s0,
        static_cast<float>(i_d0[4]) * s0,
        static_cast<float>(i_d0[6]) * s0,
    };
    const float32x4_t q1 = {
        static_cast<float>(i_d0[1]) * s0,
        static_cast<float>(i_d0[3]) * s0,
        static_cast<float>(i_d0[5]) * s0,
        static_cast<float>(i_d0[7]) * s0,
    };
    const float32x4_t q2 = {
        static_cast<float>(i_d1[0]) * s1,
        static_cast<float>(i_d1[2]) * s1,
        static_cast<float>(i_d1[4]) * s1,
        static_cast<float>(i_d1[6]) * s1,
    };
    const float32x4_t q3 = {
        static_cast<float>(i_d1[1]) * s1,
        static_cast<float>(i_d1[3]) * s1,
        static_cast<float>(i_d1[5]) * s1,
        static_cast<float>(i_d1[7]) * s1,
    };

    float32x4_t t0 = q0;
    float32x4_t t1 = q1;
    float32x4_t t2 = q2;
    float32x4_t t3 = q3;

    if constexpr (HasCompander) {
        t0 = vfmaq_n_f32(q0, vmulq_f32(q0, vabsq_f32(q0)), c4[0]);
        t1 = vfmaq_n_f32(q1, vmulq_f32(q1, vabsq_f32(q1)), c4[1]);
        t2 = vfmaq_n_f32(q2, vmulq_f32(q2, vabsq_f32(q2)), c4[2]);
        t3 = vfmaq_n_f32(q3, vmulq_f32(q3, vabsq_f32(q3)), c4[3]);
    }

    float32x4_t o0 = vdupq_n_f32(b4[0]);
    o0 = vfmaq_n_f32(o0, t0, w4x4[0]);
    o0 = vfmaq_n_f32(o0, t1, w4x4[1]);
    o0 = vfmaq_n_f32(o0, t2, w4x4[2]);
    o0 = vfmaq_n_f32(o0, t3, w4x4[3]);
    o0 = vmulq_n_f32(o0, inv0);

    float32x4_t o1 = vdupq_n_f32(b4[1]);
    o1 = vfmaq_n_f32(o1, t0, w4x4[4]);
    o1 = vfmaq_n_f32(o1, t1, w4x4[5]);
    o1 = vfmaq_n_f32(o1, t2, w4x4[6]);
    o1 = vfmaq_n_f32(o1, t3, w4x4[7]);
    o1 = vmulq_n_f32(o1, inv0);

    float32x4_t o2 = vdupq_n_f32(b4[2]);
    o2 = vfmaq_n_f32(o2, t0, w4x4[8]);
    o2 = vfmaq_n_f32(o2, t1, w4x4[9]);
    o2 = vfmaq_n_f32(o2, t2, w4x4[10]);
    o2 = vfmaq_n_f32(o2, t3, w4x4[11]);
    o2 = vmulq_n_f32(o2, inv1);

    float32x4_t o3 = vdupq_n_f32(b4[3]);
    o3 = vfmaq_n_f32(o3, t0, w4x4[12]);
    o3 = vfmaq_n_f32(o3, t1, w4x4[13]);
    o3 = vfmaq_n_f32(o3, t2, w4x4[14]);
    o3 = vfmaq_n_f32(o3, t3, w4x4[15]);
    o3 = vmulq_n_f32(o3, inv1);

    if constexpr (std::is_same_v<OutT, float>) {
        float32x4x2_t pair0 = {o0, o1};
        float32x4x2_t pair1 = {o2, o3};
        vst2q_f32(out_d0, pair0);
        vst2q_f32(out_d1, pair1);
    } else {
        alignas(16) float tmp0[4], tmp1[4], tmp2[4], tmp3[4];
        vst1q_f32(tmp0, o0);
        vst1q_f32(tmp1, o1);
        vst1q_f32(tmp2, o2);
        vst1q_f32(tmp3, o3);
        for (int cp = 0; cp < 4; ++cp) {
            out_d0[2 * cp + 0] = static_cast<OutT>(tmp0[cp]);
            out_d0[2 * cp + 1] = static_cast<OutT>(tmp1[cp]);
            out_d1[2 * cp + 0] = static_cast<OutT>(tmp2[cp]);
            out_d1[2 * cp + 1] = static_cast<OutT>(tmp3[cp]);
        }
    }
}
#endif  // LLM_AE_HAS_NEON

template <bool IsInt4, bool HasCompander, typename OutT>
void run_cpu_decode(
    const uint8_t* codes_ptr,
    const at::Half* scales_ptr,
    int64_t num_scale_groups,
    int64_t scale_group_size,
    const float* c4,
    const float* w4x4,
    const float* b4,
    const float* inv_scale,
    OutT* out_ptr,
    int64_t num_cubes,
    int64_t depth,
    int64_t tile_h,
    int64_t tile_w
) {
    const int64_t slice_elems = tile_h * tile_w;
    const int64_t latent_dim = depth * slice_elems;
    const int64_t depth_pairs = depth / 2;
    const bool fast_row8 = (tile_w == 8) && (scale_group_size % slice_elems == 0);
    const int64_t grain = std::max<int64_t>(1, 16);

    at::parallel_for(0, num_cubes, grain, [&](int64_t begin, int64_t end) {
        for (int64_t b = begin; b < end; ++b) {
            const at::Half* b_scales = scales_ptr + b * num_scale_groups;
            OutT* b_out = out_ptr + b * latent_dim;

            if constexpr (LLM_AE_HAS_NEON) {
                if (fast_row8) {
                    const int64_t slices_per_scale = scale_group_size / slice_elems;
                    for (int64_t dp = 0; dp < depth_pairs; ++dp) {
                        const int64_t d0 = 2 * dp;
                        const int64_t d1 = d0 + 1;
                        const float s0 = static_cast<float>(b_scales[d0 / slices_per_scale]);
                        const float s1 = static_cast<float>(b_scales[d1 / slices_per_scale]);
                        const float inv0 = inv_scale[d0];
                        const float inv1 = inv_scale[d1];
                        const int64_t off0 = b * latent_dim + d0 * slice_elems;
                        const int64_t off1 = b * latent_dim + d1 * slice_elems;
                        OutT* out_d0 = b_out + d0 * slice_elems;
                        OutT* out_d1 = b_out + d1 * slice_elems;

                        for (int64_t r = 0; r < tile_h; ++r) {
                            const int64_t row_off = r * 8;
                            if constexpr (IsInt4) {
                                decode_row8_int4_neon<HasCompander, OutT>(
                                    codes_ptr + ((off0 + row_off) >> 1),
                                    codes_ptr + ((off1 + row_off) >> 1),
                                    s0,
                                    s1,
                                    c4,
                                    w4x4,
                                    b4,
                                    inv0,
                                    inv1,
                                    out_d0 + row_off,
                                    out_d1 + row_off
                                );
                            } else {
                                const int8_t* i8_ptr = reinterpret_cast<const int8_t*>(codes_ptr);
                                decode_row8_int8_neon<HasCompander, OutT>(
                                    i8_ptr + (off0 + row_off),
                                    i8_ptr + (off1 + row_off),
                                    s0,
                                    s1,
                                    c4,
                                    w4x4,
                                    b4,
                                    inv0,
                                    inv1,
                                    out_d0 + row_off,
                                    out_d1 + row_off
                                );
                            }
                        }
                    }
                    continue;
                }
            }

            // General scalar fallback supporting arbitrary tile_w (even) & scale_group_size.
            const int64_t half_w = tile_w / 2;
            for (int64_t dp = 0; dp < depth_pairs; ++dp) {
                const int64_t d0 = 2 * dp;
                const int64_t d1 = d0 + 1;
                const float inv0 = inv_scale[d0];
                const float inv1 = inv_scale[d1];
                for (int64_t r = 0; r < tile_h; ++r) {
                    for (int64_t cp = 0; cp < half_w; ++cp) {
                        const int64_t idx0 = (d0 * tile_h + r) * tile_w + 2 * cp;
                        const int64_t idx2 = (d1 * tile_h + r) * tile_w + 2 * cp;
                        const float s0 = static_cast<float>(b_scales[idx0 / scale_group_size]);
                        const float s1 = static_cast<float>(b_scales[(idx0 + 1) / scale_group_size]);
                        const float s2 = static_cast<float>(b_scales[idx2 / scale_group_size]);
                        const float s3 = static_cast<float>(b_scales[(idx2 + 1) / scale_group_size]);

                        float q0, q1, q2, q3;
                        if constexpr (IsInt4) {
                            const uint8_t byte0 = codes_ptr[(b * latent_dim + idx0) >> 1];
                            const uint8_t byte1 = codes_ptr[(b * latent_dim + idx2) >> 1];
                            q0 = static_cast<float>(static_cast<int>(byte0 & 0x0F) - 8) * s0;
                            q1 = static_cast<float>(static_cast<int>((byte0 >> 4) & 0x0F) - 8) * s1;
                            q2 = static_cast<float>(static_cast<int>(byte1 & 0x0F) - 8) * s2;
                            q3 = static_cast<float>(static_cast<int>((byte1 >> 4) & 0x0F) - 8) * s3;
                        } else {
                            const int8_t* i8_ptr = reinterpret_cast<const int8_t*>(codes_ptr);
                            q0 = static_cast<float>(i8_ptr[b * latent_dim + idx0 + 0]) * s0;
                            q1 = static_cast<float>(i8_ptr[b * latent_dim + idx0 + 1]) * s1;
                            q2 = static_cast<float>(i8_ptr[b * latent_dim + idx2 + 0]) * s2;
                            q3 = static_cast<float>(i8_ptr[b * latent_dim + idx2 + 1]) * s3;
                        }

                        if constexpr (HasCompander) {
                            q0 += c4[0] * q0 * std::fabs(q0);
                            q1 += c4[1] * q1 * std::fabs(q1);
                            q2 += c4[2] * q2 * std::fabs(q2);
                            q3 += c4[3] * q3 * std::fabs(q3);
                        }

                        const float o0 = (b4[0] + w4x4[0] * q0 + w4x4[1] * q1 + w4x4[2] * q2 + w4x4[3] * q3) * inv0;
                        const float o1 = (b4[1] + w4x4[4] * q0 + w4x4[5] * q1 + w4x4[6] * q2 + w4x4[7] * q3) * inv0;
                        const float o2 = (b4[2] + w4x4[8] * q0 + w4x4[9] * q1 + w4x4[10] * q2 + w4x4[11] * q3) * inv1;
                        const float o3 = (b4[3] + w4x4[12] * q0 + w4x4[13] * q1 + w4x4[14] * q2 + w4x4[15] * q3) * inv1;

                        write_pair_to_out(b_out + idx0, o0, o1);
                        write_pair_to_out(b_out + idx2, o2, o3);
                    }
                }
            }
        }
    });
}

}  // namespace

torch::Tensor decode_3d_cubes_cpu(
    torch::Tensor codes,
    torch::Tensor latent_scale,
    c10::optional<torch::Tensor> dec_c,
    torch::Tensor dec_w,
    torch::Tensor dec_b,
    torch::Tensor inv_weight_scale,
    int64_t num_cubes,
    int64_t depth,
    int64_t tile_h,
    int64_t tile_w,
    int64_t latent_bits,
    int64_t scale_group_size,
    torch::ScalarType out_dtype
) {
    TORCH_CHECK(codes.is_cpu() && codes.is_contiguous(), "codes must be contiguous CPU tensor");
    TORCH_CHECK(latent_scale.is_cpu() && latent_scale.is_contiguous(), "latent_scale must be contiguous CPU");
    TORCH_CHECK(latent_bits == 4 || latent_bits == 8, "CPU/NEON kernel supports latent_bits 4 or 8");
    TORCH_CHECK(depth >= 2 && depth % 2 == 0 && tile_w % 2 == 0, "paired quad layout requires even depth and tile_w");

    auto scales_f16 = latent_scale.to(torch::kFloat16).contiguous();
    int64_t num_scale_groups = (scales_f16.dim() == 1) ? 1 : scales_f16.size(1);

    auto w_f32 = dec_w.to(torch::kCPU, torch::kFloat32).contiguous();
    auto b_f32 = dec_b.to(torch::kCPU, torch::kFloat32).contiguous();
    auto inv_f32 = inv_weight_scale.to(torch::kCPU, torch::kFloat32).contiguous();
    torch::Tensor c_f32;
    const bool has_comp = dec_c.has_value() && dec_c.value().defined();
    if (has_comp) {
        c_f32 = dec_c.value().to(torch::kCPU, torch::kFloat32).contiguous();
    }

    auto out = torch::empty({num_cubes, depth, tile_h, tile_w}, codes.options().dtype(out_dtype));
    const uint8_t* codes_ptr = static_cast<const uint8_t*>(codes.data_ptr());
    const at::Half* scales_ptr = scales_f16.data_ptr<at::Half>();
    const float* c4 = has_comp ? c_f32.data_ptr<float>() : nullptr;
    const float* w4x4 = w_f32.data_ptr<float>();
    const float* b4 = b_f32.data_ptr<float>();
    const float* inv_ptr = inv_f32.data_ptr<float>();

    auto dispatch = [&](auto is_int4_tag, auto has_comp_tag) {
        constexpr bool kInt4 = decltype(is_int4_tag)::value;
        constexpr bool kComp = decltype(has_comp_tag)::value;
        if (out_dtype == torch::kFloat32) {
            run_cpu_decode<kInt4, kComp, float>(
                codes_ptr, scales_ptr, num_scale_groups, scale_group_size,
                c4, w4x4, b4, inv_ptr, out.data_ptr<float>(),
                num_cubes, depth, tile_h, tile_w
            );
        } else if (out_dtype == torch::kFloat16) {
            run_cpu_decode<kInt4, kComp, at::Half>(
                codes_ptr, scales_ptr, num_scale_groups, scale_group_size,
                c4, w4x4, b4, inv_ptr, out.data_ptr<at::Half>(),
                num_cubes, depth, tile_h, tile_w
            );
        } else if (out_dtype == torch::kBFloat16) {
            run_cpu_decode<kInt4, kComp, at::BFloat16>(
                codes_ptr, scales_ptr, num_scale_groups, scale_group_size,
                c4, w4x4, b4, inv_ptr, out.data_ptr<at::BFloat16>(),
                num_cubes, depth, tile_h, tile_w
            );
        } else {
            TORCH_CHECK(false, "Unsupported out_dtype for decode_3d_cubes_cpu");
        }
    };

    if (latent_bits == 4) {
        if (has_comp) {
            dispatch(std::true_type{}, std::true_type{});
        } else {
            dispatch(std::true_type{}, std::false_type{});
        }
    } else {
        if (has_comp) {
            dispatch(std::false_type{}, std::true_type{});
        } else {
            dispatch(std::false_type{}, std::false_type{});
        }
    }
    return out;
}

}  // namespace llm_ae
