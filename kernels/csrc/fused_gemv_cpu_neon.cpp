#include <ATen/Parallel.h>
#include <torch/extension.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define LLM_AE_HAS_NEON 1
#else
#define LLM_AE_HAS_NEON 0
#endif

namespace llm_ae {

namespace {

inline float e8m0_to_float(uint8_t u) {
    // IEEE-754 float32 power-of-two scale: E8M0 value 2^(u - 127)
    uint32_t bits = static_cast<uint32_t>(u) << 23;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

// Precomputed 16-entry OCP MXFP4 (E2M1, bias=1) unscaled magnitudes/signs.
// Code = (sign << 3) | (exp << 1) | mant.
alignas(64) constexpr float kMxfp4Table[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

// Precomputed 64-entry OCP MXFP6 (E2M3, bias=1) table for fast LUT reference
// alongside arithmetic subnormal/normal decode helper.
inline float decode_mxfp6_e2m3_alu(uint8_t code6) {
    const uint32_t sign = (code6 >> 5) & 0x1u;
    const uint32_t exp = (code6 >> 3) & 0x3u;
    const uint32_t mant = code6 & 0x7u;
    float mag;
    if (exp == 0u) {
        mag = static_cast<float>(mant) * 0.125f;
    } else {
        mag = (1.0f + static_cast<float>(mant) * 0.125f) * static_cast<float>(1u << (exp - 1u));
    }
    return sign ? -mag : mag;
}

#if LLM_AE_HAS_NEON
template <bool HasCompander>
inline void decode_row8_int4_to_regs(
    const uint8_t* __restrict__ b_d0,
    const uint8_t* __restrict__ b_d1,
    float s0,
    float s1,
    const float* __restrict__ c4,
    const float* __restrict__ w4x4,
    const float* __restrict__ b4,
    float inv0,
    float inv1,
    float32x4_t& o0,
    float32x4_t& o1,
    float32x4_t& o2,
    float32x4_t& o3
) {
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

    float32x4_t t0 = q0, t1 = q1, t2 = q2, t3 = q3;
    if constexpr (HasCompander) {
        t0 = vfmaq_n_f32(q0, vmulq_f32(q0, vabsq_f32(q0)), c4[0]);
        t1 = vfmaq_n_f32(q1, vmulq_f32(q1, vabsq_f32(q1)), c4[1]);
        t2 = vfmaq_n_f32(q2, vmulq_f32(q2, vabsq_f32(q2)), c4[2]);
        t3 = vfmaq_n_f32(q3, vmulq_f32(q3, vabsq_f32(q3)), c4[3]);
    }

    o0 = vdupq_n_f32(b4[0]);
    o0 = vfmaq_n_f32(o0, t0, w4x4[0]);
    o0 = vfmaq_n_f32(o0, t1, w4x4[1]);
    o0 = vfmaq_n_f32(o0, t2, w4x4[2]);
    o0 = vfmaq_n_f32(o0, t3, w4x4[3]);
    o0 = vmulq_n_f32(o0, inv0);

    o1 = vdupq_n_f32(b4[1]);
    o1 = vfmaq_n_f32(o1, t0, w4x4[4]);
    o1 = vfmaq_n_f32(o1, t1, w4x4[5]);
    o1 = vfmaq_n_f32(o1, t2, w4x4[6]);
    o1 = vfmaq_n_f32(o1, t3, w4x4[7]);
    o1 = vmulq_n_f32(o1, inv0);

    o2 = vdupq_n_f32(b4[2]);
    o2 = vfmaq_n_f32(o2, t0, w4x4[8]);
    o2 = vfmaq_n_f32(o2, t1, w4x4[9]);
    o2 = vfmaq_n_f32(o2, t2, w4x4[10]);
    o2 = vfmaq_n_f32(o2, t3, w4x4[11]);
    o2 = vmulq_n_f32(o2, inv1);

    o3 = vdupq_n_f32(b4[3]);
    o3 = vfmaq_n_f32(o3, t0, w4x4[12]);
    o3 = vfmaq_n_f32(o3, t1, w4x4[13]);
    o3 = vfmaq_n_f32(o3, t2, w4x4[14]);
    o3 = vfmaq_n_f32(o3, t3, w4x4[15]);
    o3 = vmulq_n_f32(o3, inv1);
}

// Vectorized 4-token dot reduction: {sum(p0), sum(p1), sum(p2), sum(p3)}.
inline float32x4_t reduce4_f32_neon(float32x4_t p0, float32x4_t p1, float32x4_t p2, float32x4_t p3) {
    const float32x4_t t01 = vpaddq_f32(p0, p1);
    const float32x4_t t23 = vpaddq_f32(p2, p3);
    return vpaddq_f32(t01, t23);
}

inline void load_strip8_even_odd_neon(
    const float* __restrict__ xp,
    int64_t valid_len,
    float32x4_t& x_even,
    float32x4_t& x_odd
) {
    if (valid_len == 8) {
        const float32x4x2_t xv = vld2q_f32(xp);
        x_even = xv.val[0];
        x_odd = xv.val[1];
    } else if (valid_len > 0) {
        alignas(16) float xtmp[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int64_t i = 0; i < valid_len; ++i) {
            xtmp[i] = xp[i];
        }
        const float32x4x2_t xv = vld2q_f32(xtmp);
        x_even = xv.val[0];
        x_odd = xv.val[1];
    } else {
        x_even = vdupq_n_f32(0.0f);
        x_odd = vdupq_n_f32(0.0f);
    }
}
#endif

template <bool HasCompander>
void run_fused_3d_fold_int4_gemv(
    const float* x_ptr,
    int64_t batch_size,
    const uint8_t* codes_ptr,
    const at::Half* scales_ptr,
    int64_t num_scale_groups,
    int64_t scale_group_size,
    const float* c4,
    const float* w4x4,
    const float* b4,
    const float* inv_scale,
    float* y_ptr,
    const float* bias_ptr,
    int64_t depth,
    int64_t tile_h,
    int64_t tile_w,
    int64_t orig_h,
    int64_t orig_w,
    int64_t sub_h,
    int64_t sub_w,
    int64_t gh,
    int64_t gw,
    int64_t fold_axis_int  // 0 = row, 1 = col
) {
    const int64_t slice_elems = tile_h * tile_w;  // 64
    const int64_t latent_dim = depth * slice_elems;
    const int64_t depth_pairs = depth / 2;
    const int64_t slices_per_scale = scale_group_size / slice_elems;
    const bool fast_path = (tile_h == 8 && tile_w == 8 && (scale_group_size % slice_elems == 0));
    constexpr int64_t kBatchTile = 64;

    if (fold_axis_int == 0 && fast_path) {
        // ROW-FOLD: decode each compressed (dp, bh, bw, r) tile ONCE per <=64 tokens
        // so batched forward / prefill never re-decodes weights in steps of 4.
        const int64_t total_tasks = depth_pairs * gh;
        at::parallel_for(0, total_tasks, 1, [&](int64_t begin, int64_t end) {
            for (int64_t task = begin; task < end; ++task) {
                const int64_t dp = task / gh;
                const int64_t bh = task - dp * gh;
                const int64_t d0 = 2 * dp;
                const int64_t d1 = d0 + 1;
                const float inv0 = inv_scale[d0];
                const float inv1 = inv_scale[d1];
                const int64_t row_base0 = d0 * sub_h + bh * 8;
                const int64_t row_base1 = d1 * sub_h + bh * 8;
                const int64_t max_r = std::min<int64_t>(8, sub_h - bh * 8);

                if (batch_size == 1) {
                    alignas(16) float acc[16] = {};
                    for (int64_t r = 0; r < max_r; ++r) {
                        const int64_t or0 = row_base0 + r;
                        const int64_t or1 = row_base1 + r;
                        acc[r] = (bias_ptr && or0 < orig_h) ? bias_ptr[or0] : 0.0f;
                        acc[8 + r] = (bias_ptr && or1 < orig_h) ? bias_ptr[or1] : 0.0f;
                    }
                    for (int64_t bw = 0; bw < gw; ++bw) {
                        const int64_t col_base = bw * 8;
                        const int64_t valid_cols = std::min<int64_t>(8, orig_w - col_base);
                        if (valid_cols <= 0) break;
#if LLM_AE_HAS_NEON
                        float32x4_t xe, xo;
                        load_strip8_even_odd_neon(x_ptr + col_base, valid_cols, xe, xo);
                        const int64_t cube_idx = bh * gw + bw;
                        const at::Half* b_scales = scales_ptr + cube_idx * num_scale_groups;
                        const float s0 = static_cast<float>(b_scales[d0 / slices_per_scale]);
                        const float s1 = static_cast<float>(b_scales[d1 / slices_per_scale]);
                        const int64_t off0 = cube_idx * latent_dim + d0 * 64;
                        const int64_t off1 = cube_idx * latent_dim + d1 * 64;

                        for (int64_t r = 0; r < max_r; ++r) {
                            const bool need0 = (row_base0 + r) < orig_h;
                            const bool need1 = (row_base1 + r) < orig_h;
                            if (!need0 && !need1) continue;
                            const int64_t row_off = r * 8;
                            float32x4_t o0, o1, o2, o3;
                            decode_row8_int4_to_regs<HasCompander>(
                                codes_ptr + ((off0 + row_off) >> 1),
                                codes_ptr + ((off1 + row_off) >> 1),
                                s0, s1, c4, w4x4, b4, inv0, inv1,
                                o0, o1, o2, o3
                            );
                            if (need0) acc[r] += vaddvq_f32(vfmaq_f32(vmulq_f32(xe, o0), xo, o1));
                            if (need1) acc[8 + r] += vaddvq_f32(vfmaq_f32(vmulq_f32(xe, o2), xo, o3));
                        }
#endif
                    }
                    for (int64_t r = 0; r < max_r; ++r) {
                        const int64_t or0 = row_base0 + r;
                        const int64_t or1 = row_base1 + r;
                        if (or0 < orig_h) y_ptr[or0] = acc[r];
                        if (or1 < orig_h) y_ptr[or1] = acc[8 + r];
                    }
                    continue;
                }

                for (int64_t b_start = 0; b_start < batch_size; b_start += kBatchTile) {
                    const int64_t b_cnt = std::min<int64_t>(kBatchTile, batch_size - b_start);
                    const int64_t b_vecs = (b_cnt + 3) / 4;
                    alignas(16) float32x4_t acc0[8][kBatchTile / 4];
                    alignas(16) float32x4_t acc1[8][kBatchTile / 4];
                    for (int64_t r = 0; r < max_r; ++r) {
                        const int64_t or0 = row_base0 + r;
                        const int64_t or1 = row_base1 + r;
                        const float32x4_t b0_v = vdupq_n_f32((bias_ptr && or0 < orig_h) ? bias_ptr[or0] : 0.0f);
                        const float32x4_t b1_v = vdupq_n_f32((bias_ptr && or1 < orig_h) ? bias_ptr[or1] : 0.0f);
                        for (int64_t bv = 0; bv < b_vecs; ++bv) {
                            acc0[r][bv] = b0_v;
                            acc1[r][bv] = b1_v;
                        }
                    }

                    for (int64_t bw = 0; bw < gw; ++bw) {
                        const int64_t col_base = bw * 8;
                        const int64_t valid_cols = std::min<int64_t>(8, orig_w - col_base);
                        if (valid_cols <= 0) break;
                        const int64_t cube_idx = bh * gw + bw;
                        const at::Half* b_scales = scales_ptr + cube_idx * num_scale_groups;
                        const float s0 = static_cast<float>(b_scales[d0 / slices_per_scale]);
                        const float s1 = static_cast<float>(b_scales[d1 / slices_per_scale]);
                        const int64_t off0 = cube_idx * latent_dim + d0 * 64;
                        const int64_t off1 = cube_idx * latent_dim + d1 * 64;

#if LLM_AE_HAS_NEON
                        alignas(16) float32x4_t xe[kBatchTile], xo[kBatchTile];
                        for (int64_t bi = 0; bi < b_cnt; ++bi) {
                            load_strip8_even_odd_neon(x_ptr + (b_start + bi) * orig_w + col_base, valid_cols, xe[bi], xo[bi]);
                        }
                        for (int64_t bi = b_cnt; bi < b_vecs * 4; ++bi) {
                            xe[bi] = vdupq_n_f32(0.0f);
                            xo[bi] = vdupq_n_f32(0.0f);
                        }

                        for (int64_t r = 0; r < max_r; ++r) {
                            const bool need0 = (row_base0 + r) < orig_h;
                            const bool need1 = (row_base1 + r) < orig_h;
                            if (!need0 && !need1) continue;

                            const int64_t row_off = r * 8;
                            float32x4_t o0, o1, o2, o3;
                            decode_row8_int4_to_regs<HasCompander>(
                                codes_ptr + ((off0 + row_off) >> 1),
                                codes_ptr + ((off1 + row_off) >> 1),
                                s0, s1, c4, w4x4, b4, inv0, inv1,
                                o0, o1, o2, o3
                            );
                            for (int64_t bv = 0; bv < b_vecs; ++bv) {
                                const int64_t bi = bv * 4;
                                if (need0) {
                                    const float32x4_t p0 = vfmaq_f32(vmulq_f32(xe[bi + 0], o0), xo[bi + 0], o1);
                                    const float32x4_t p1 = vfmaq_f32(vmulq_f32(xe[bi + 1], o0), xo[bi + 1], o1);
                                    const float32x4_t p2 = vfmaq_f32(vmulq_f32(xe[bi + 2], o0), xo[bi + 2], o1);
                                    const float32x4_t p3 = vfmaq_f32(vmulq_f32(xe[bi + 3], o0), xo[bi + 3], o1);
                                    acc0[r][bv] = vaddq_f32(acc0[r][bv], reduce4_f32_neon(p0, p1, p2, p3));
                                }
                                if (need1) {
                                    const float32x4_t p0 = vfmaq_f32(vmulq_f32(xe[bi + 0], o2), xo[bi + 0], o3);
                                    const float32x4_t p1 = vfmaq_f32(vmulq_f32(xe[bi + 1], o2), xo[bi + 1], o3);
                                    const float32x4_t p2 = vfmaq_f32(vmulq_f32(xe[bi + 2], o2), xo[bi + 2], o3);
                                    const float32x4_t p3 = vfmaq_f32(vmulq_f32(xe[bi + 3], o2), xo[bi + 3], o3);
                                    acc1[r][bv] = vaddq_f32(acc1[r][bv], reduce4_f32_neon(p0, p1, p2, p3));
                                }
                            }
                        }
#endif
                    }

                    for (int64_t r = 0; r < max_r; ++r) {
                        const int64_t or0 = row_base0 + r;
                        const int64_t or1 = row_base1 + r;
                        for (int64_t bv = 0; bv < b_vecs; ++bv) {
                            alignas(16) float tmp0[4], tmp1[4];
                            vst1q_f32(tmp0, acc0[r][bv]);
                            vst1q_f32(tmp1, acc1[r][bv]);
                            const int64_t rem = std::min<int64_t>(4, b_cnt - bv * 4);
                            for (int64_t k = 0; k < rem; ++k) {
                                float* yp = y_ptr + (b_start + bv * 4 + k) * orig_h;
                                if (or0 < orig_h) yp[or0] = tmp0[k];
                                if (or1 < orig_h) yp[or1] = tmp1[k];
                            }
                        }
                    }
                }
            }
        });
        return;
    }

    if (fold_axis_int == 1 && fast_path) {
        // COL-FOLD: decode each compressed (bh, bw, dp, r) tile ONCE per <=64 tokens.
        at::parallel_for(0, gh, 1, [&](int64_t begin, int64_t end) {
            for (int64_t bh = begin; bh < end; ++bh) {
                const int64_t row_base = bh * 8;
                const int64_t max_r = std::min<int64_t>(8, orig_h - row_base);
                if (max_r <= 0) continue;

                if (batch_size == 1) {
                    alignas(16) float acc[8] = {};
                    for (int64_t r = 0; r < max_r; ++r) {
                        acc[r] = bias_ptr ? bias_ptr[row_base + r] : 0.0f;
                    }
                    for (int64_t bw = 0; bw < gw; ++bw) {
                        const int64_t sc_base = bw * 8;
                        const int64_t valid_sc = std::min<int64_t>(8, sub_w - sc_base);
                        if (valid_sc <= 0) break;
                        const int64_t cube_idx = bh * gw + bw;
                        const at::Half* b_scales = scales_ptr + cube_idx * num_scale_groups;

                        for (int64_t dp = 0; dp < depth_pairs; ++dp) {
                            const int64_t d0 = 2 * dp;
                            const int64_t d1 = d0 + 1;
                            const float s0 = static_cast<float>(b_scales[d0 / slices_per_scale]);
                            const float s1 = static_cast<float>(b_scales[d1 / slices_per_scale]);
                            const float inv0 = inv_scale[d0];
                            const float inv1 = inv_scale[d1];
                            const int64_t off0 = cube_idx * latent_dim + d0 * 64;
                            const int64_t off1 = cube_idx * latent_dim + d1 * 64;
                            const int64_t col0 = d0 * sub_w + sc_base;
                            const int64_t col1 = d1 * sub_w + sc_base;
                            const int64_t v0 = std::max<int64_t>(0, std::min<int64_t>(valid_sc, orig_w - col0));
                            const int64_t v1 = std::max<int64_t>(0, std::min<int64_t>(valid_sc, orig_w - col1));
#if LLM_AE_HAS_NEON
                            float32x4_t xe0, xo0, xe1, xo1;
                            load_strip8_even_odd_neon(x_ptr + col0, v0, xe0, xo0);
                            load_strip8_even_odd_neon(x_ptr + col1, v1, xe1, xo1);
                            for (int64_t r = 0; r < max_r; ++r) {
                                const int64_t row_off = r * 8;
                                float32x4_t o0, o1, o2, o3;
                                decode_row8_int4_to_regs<HasCompander>(
                                    codes_ptr + ((off0 + row_off) >> 1),
                                    codes_ptr + ((off1 + row_off) >> 1),
                                    s0, s1, c4, w4x4, b4, inv0, inv1,
                                    o0, o1, o2, o3
                                );
                                float32x4_t dotv = vdupq_n_f32(0.0f);
                                if (v0 > 0) dotv = vfmaq_f32(vmulq_f32(xe0, o0), xo0, o1);
                                if (v1 > 0) dotv = vfmaq_f32(vfmaq_f32(dotv, xe1, o2), xo1, o3);
                                acc[r] += vaddvq_f32(dotv);
                            }
#endif
                        }
                    }
                    for (int64_t r = 0; r < max_r; ++r) {
                        y_ptr[row_base + r] = acc[r];
                    }
                    continue;
                }

                for (int64_t b_start = 0; b_start < batch_size; b_start += kBatchTile) {
                    const int64_t b_cnt = std::min<int64_t>(kBatchTile, batch_size - b_start);
                    const int64_t b_vecs = (b_cnt + 3) / 4;
                    alignas(16) float32x4_t acc4[8][kBatchTile / 4];
                    for (int64_t r = 0; r < max_r; ++r) {
                        const float32x4_t bv_init = vdupq_n_f32(bias_ptr ? bias_ptr[row_base + r] : 0.0f);
                        for (int64_t bv = 0; bv < b_vecs; ++bv) {
                            acc4[r][bv] = bv_init;
                        }
                    }

                    for (int64_t bw = 0; bw < gw; ++bw) {
                        const int64_t sc_base = bw * 8;
                        const int64_t valid_sc = std::min<int64_t>(8, sub_w - sc_base);
                        if (valid_sc <= 0) break;
                        const int64_t cube_idx = bh * gw + bw;
                        const at::Half* b_scales = scales_ptr + cube_idx * num_scale_groups;

                        for (int64_t dp = 0; dp < depth_pairs; ++dp) {
                            const int64_t d0 = 2 * dp;
                            const int64_t d1 = d0 + 1;
                            const float s0 = static_cast<float>(b_scales[d0 / slices_per_scale]);
                            const float s1 = static_cast<float>(b_scales[d1 / slices_per_scale]);
                            const float inv0 = inv_scale[d0];
                            const float inv1 = inv_scale[d1];
                            const int64_t off0 = cube_idx * latent_dim + d0 * 64;
                            const int64_t off1 = cube_idx * latent_dim + d1 * 64;
                            const int64_t col0 = d0 * sub_w + sc_base;
                            const int64_t col1 = d1 * sub_w + sc_base;
                            const int64_t v0 = std::max<int64_t>(0, std::min<int64_t>(valid_sc, orig_w - col0));
                            const int64_t v1 = std::max<int64_t>(0, std::min<int64_t>(valid_sc, orig_w - col1));
                            if (v0 == 0 && v1 == 0) continue;

#if LLM_AE_HAS_NEON
                            alignas(16) float32x4_t xe0[kBatchTile], xo0[kBatchTile], xe1[kBatchTile], xo1[kBatchTile];
                            for (int64_t bi = 0; bi < b_cnt; ++bi) {
                                const float* xb = x_ptr + (b_start + bi) * orig_w;
                                load_strip8_even_odd_neon(xb + col0, v0, xe0[bi], xo0[bi]);
                                load_strip8_even_odd_neon(xb + col1, v1, xe1[bi], xo1[bi]);
                            }
                            for (int64_t bi = b_cnt; bi < b_vecs * 4; ++bi) {
                                xe0[bi] = xo0[bi] = xe1[bi] = xo1[bi] = vdupq_n_f32(0.0f);
                            }

                            for (int64_t r = 0; r < max_r; ++r) {
                                const int64_t row_off = r * 8;
                                float32x4_t o0, o1, o2, o3;
                                decode_row8_int4_to_regs<HasCompander>(
                                    codes_ptr + ((off0 + row_off) >> 1),
                                    codes_ptr + ((off1 + row_off) >> 1),
                                    s0, s1, c4, w4x4, b4, inv0, inv1,
                                    o0, o1, o2, o3
                                );
                                for (int64_t bv = 0; bv < b_vecs; ++bv) {
                                    const int64_t bi = bv * 4;
                                    float32x4_t p0 = vdupq_n_f32(0.0f), p1 = vdupq_n_f32(0.0f);
                                    float32x4_t p2 = vdupq_n_f32(0.0f), p3 = vdupq_n_f32(0.0f);
                                    if (v0 > 0) {
                                        p0 = vfmaq_f32(vmulq_f32(xe0[bi + 0], o0), xo0[bi + 0], o1);
                                        p1 = vfmaq_f32(vmulq_f32(xe0[bi + 1], o0), xo0[bi + 1], o1);
                                        p2 = vfmaq_f32(vmulq_f32(xe0[bi + 2], o0), xo0[bi + 2], o1);
                                        p3 = vfmaq_f32(vmulq_f32(xe0[bi + 3], o0), xo0[bi + 3], o1);
                                    }
                                    if (v1 > 0) {
                                        p0 = vfmaq_f32(vfmaq_f32(p0, xe1[bi + 0], o2), xo1[bi + 0], o3);
                                        p1 = vfmaq_f32(vfmaq_f32(p1, xe1[bi + 1], o2), xo1[bi + 1], o3);
                                        p2 = vfmaq_f32(vfmaq_f32(p2, xe1[bi + 2], o2), xo1[bi + 2], o3);
                                        p3 = vfmaq_f32(vfmaq_f32(p3, xe1[bi + 3], o2), xo1[bi + 3], o3);
                                    }
                                    acc4[r][bv] = vaddq_f32(acc4[r][bv], reduce4_f32_neon(p0, p1, p2, p3));
                                }
                            }
#endif
                        }
                    }

                    for (int64_t r = 0; r < max_r; ++r) {
                        for (int64_t bv = 0; bv < b_vecs; ++bv) {
                            alignas(16) float tmp[4];
                            vst1q_f32(tmp, acc4[r][bv]);
                            const int64_t rem = std::min<int64_t>(4, b_cnt - bv * 4);
                            for (int64_t k = 0; k < rem; ++k) {
                                y_ptr[(b_start + bv * 4 + k) * orig_h + row_base + r] = tmp[k];
                            }
                        }
                    }
                }
            }
        });
        return;
    }

    TORCH_CHECK(false, "fused_3d_fold_gemv_cpu currently requires tile_h=8, tile_w=8, scale_group_size % 64 == 0");
}

}  // namespace

torch::Tensor fused_3d_fold_gemv_cpu(
    torch::Tensor x,
    torch::Tensor codes,
    torch::Tensor latent_scale,
    c10::optional<torch::Tensor> dec_c,
    torch::Tensor dec_w,
    torch::Tensor dec_b,
    torch::Tensor inv_weight_scale,
    int64_t depth,
    int64_t tile_h,
    int64_t tile_w,
    int64_t scale_group_size,
    int64_t orig_h,
    int64_t orig_w,
    int64_t sub_h,
    int64_t sub_w,
    int64_t padded_h,
    int64_t padded_w,
    int64_t fold_axis_int,
    c10::optional<torch::Tensor> bias
) {
    auto x_f = x.contiguous().to(torch::kFloat32);
    const int64_t bsz = x_f.size(0);
    auto codes_c = codes.contiguous();
    auto scales_c = latent_scale.contiguous().to(torch::kFloat16);
    const int64_t num_scale_groups = scales_c.dim() == 1 ? 1 : scales_c.size(1);

    auto dw = dec_w.contiguous().to(torch::kFloat32);
    auto db = dec_b.contiguous().to(torch::kFloat32);
    auto inv = inv_weight_scale.contiguous().to(torch::kFloat32);
    const float* c4_ptr = nullptr;
    torch::Tensor dc;
    if (dec_c.has_value() && dec_c->defined()) {
        dc = dec_c->contiguous().to(torch::kFloat32);
        c4_ptr = dc.data_ptr<float>();
    }
    const float* bias_ptr = nullptr;
    torch::Tensor bias_f;
    if (bias.has_value() && bias->defined()) {
        bias_f = bias->contiguous().to(torch::kFloat32);
        bias_ptr = bias_f.data_ptr<float>();
    }

    auto out = torch::empty({bsz, orig_h}, x_f.options());
    const int64_t gh = padded_h / tile_h;
    const int64_t gw = padded_w / tile_w;

    if (c4_ptr != nullptr) {
        run_fused_3d_fold_int4_gemv<true>(
            x_f.data_ptr<float>(), bsz,
            codes_c.data_ptr<uint8_t>(), scales_c.data_ptr<at::Half>(),
            num_scale_groups, scale_group_size,
            c4_ptr, dw.data_ptr<float>(), db.data_ptr<float>(), inv.data_ptr<float>(),
            out.data_ptr<float>(), bias_ptr,
            depth, tile_h, tile_w, orig_h, orig_w, sub_h, sub_w, gh, gw, fold_axis_int
        );
    } else {
        run_fused_3d_fold_int4_gemv<false>(
            x_f.data_ptr<float>(), bsz,
            codes_c.data_ptr<uint8_t>(), scales_c.data_ptr<at::Half>(),
            num_scale_groups, scale_group_size,
            nullptr, dw.data_ptr<float>(), db.data_ptr<float>(), inv.data_ptr<float>(),
            out.data_ptr<float>(), bias_ptr,
            depth, tile_h, tile_w, orig_h, orig_w, sub_h, sub_w, gh, gw, fold_axis_int
        );
    }
    return x.scalar_type() == torch::kFloat32 ? out : out.to(x.scalar_type());
}

// =========================================================================
// Baseline Native C++ / ARM64-NEON Fused Software-Dequant GEMV Kernels:
//   1) GroupRTN-INT4 (e.g. g=64)
//   2) OCP MXFP4 (E2M1, g=32)
//   3) OCP MXFP6 (E2M3, g=32, unaligned 6-bit 3-bytes/4-elem unpacking)
// =========================================================================

torch::Tensor fused_grouprtn_int4_gemv_cpu(
    torch::Tensor x,
    torch::Tensor packed_codes,
    torch::Tensor scales_fp16,
    int64_t orig_h,
    int64_t orig_w,
    int64_t padded_in,
    int64_t group_size,
    c10::optional<torch::Tensor> bias
) {
    auto x_f = x.contiguous().to(torch::kFloat32);
    const int64_t bsz = x_f.size(0);
    auto codes_c = packed_codes.contiguous();
    auto scales_c = scales_fp16.contiguous().to(torch::kFloat16);
    const uint8_t* code_ptr = codes_c.data_ptr<uint8_t>();
    const at::Half* scale_ptr = scales_c.data_ptr<at::Half>();
    const int64_t groups_per_row = padded_in / group_size;
    const int64_t half_gs = group_size / 2;

    const float* bias_ptr = nullptr;
    torch::Tensor bias_f;
    if (bias.has_value() && bias->defined()) {
        bias_f = bias->contiguous().to(torch::kFloat32);
        bias_ptr = bias_f.data_ptr<float>();
    }

    auto out = torch::empty({bsz, orig_h}, x_f.options());
    float* y_ptr = out.data_ptr<float>();
    const float* x_ptr = x_f.data_ptr<float>();

    at::parallel_for(0, orig_h, 4, [&](int64_t r_begin, int64_t r_end) {
        constexpr int64_t kBatchTile = 64;
        for (int64_t b_start = 0; b_start < bsz; b_start += kBatchTile) {
            const int64_t b_cnt = std::min<int64_t>(kBatchTile, bsz - b_start);
            const int64_t b_vecs = (b_cnt + 3) / 4;
            for (int64_t row = r_begin; row < r_end; ++row) {
                const uint8_t* r_codes = code_ptr + row * (padded_in / 2);
                const at::Half* r_scales = scale_ptr + row * groups_per_row;
                const float b_val = bias_ptr ? bias_ptr[row] : 0.0f;

                if (b_cnt == 1 && b_start == 0) {
                    const float* xp = x_ptr;
#if LLM_AE_HAS_NEON
                    float32x4_t acc_even = vdupq_n_f32(0.0f);
                    float32x4_t acc_odd = vdupq_n_f32(0.0f);
                    for (int64_t g = 0; g < groups_per_row; ++g) {
                        const float sc = static_cast<float>(r_scales[g]);
                        const float32x4_t vsc = vdupq_n_f32(sc);
                        const uint8_t* gc = r_codes + g * half_gs;
                        const int64_t col_start = g * group_size;
                        const int64_t col_end = std::min<int64_t>(col_start + group_size, orig_w);
                        int64_t c = col_start;
                        for (; c + 8 <= col_end; c += 8) {
                            const int64_t loc = (c - col_start) >> 1;
                            const float32x4_t w_e = {
                                static_cast<float>(static_cast<int>(gc[loc + 0] & 0x0F) - 8),
                                static_cast<float>(static_cast<int>(gc[loc + 1] & 0x0F) - 8),
                                static_cast<float>(static_cast<int>(gc[loc + 2] & 0x0F) - 8),
                                static_cast<float>(static_cast<int>(gc[loc + 3] & 0x0F) - 8),
                            };
                            const float32x4_t w_o = {
                                static_cast<float>(static_cast<int>((gc[loc + 0] >> 4) & 0x0F) - 8),
                                static_cast<float>(static_cast<int>((gc[loc + 1] >> 4) & 0x0F) - 8),
                                static_cast<float>(static_cast<int>((gc[loc + 2] >> 4) & 0x0F) - 8),
                                static_cast<float>(static_cast<int>((gc[loc + 3] >> 4) & 0x0F) - 8),
                            };
                            const float32x4x2_t xv = vld2q_f32(xp + c);
                            acc_even = vfmaq_f32(acc_even, xv.val[0], vmulq_f32(w_e, vsc));
                            acc_odd = vfmaq_f32(acc_odd, xv.val[1], vmulq_f32(w_o, vsc));
                        }
                        float tail = 0.0f;
                        for (; c < col_end; ++c) {
                            const int64_t rel = c - col_start;
                            const uint8_t byte_v = gc[rel >> 1];
                            const int q = ((rel & 1) == 0) ? (byte_v & 0x0F) : ((byte_v >> 4) & 0x0F);
                            tail += xp[c] * (static_cast<float>(q - 8) * sc);
                        }
                        if (tail != 0.0f) acc_even[0] += tail;
                    }
                    y_ptr[row] = b_val + vaddvq_f32(vaddq_f32(acc_even, acc_odd));
#endif
                    continue;
                }

#if LLM_AE_HAS_NEON
                alignas(16) float32x4_t acc4[kBatchTile / 4];
                const float32x4_t bv_init = vdupq_n_f32(b_val);
                for (int64_t bv = 0; bv < b_vecs; ++bv) acc4[bv] = bv_init;

                for (int64_t g = 0; g < groups_per_row; ++g) {
                    const float sc = static_cast<float>(r_scales[g]);
                    const float32x4_t vsc = vdupq_n_f32(sc);
                    const uint8_t* gc = r_codes + g * half_gs;
                    const int64_t col_start = g * group_size;
                    const int64_t col_end = std::min<int64_t>(col_start + group_size, orig_w);
                    int64_t c = col_start;
                    for (; c + 8 <= col_end; c += 8) {
                        const int64_t loc = (c - col_start) >> 1;
                        const float32x4_t w_e = vmulq_f32(float32x4_t{
                            static_cast<float>(static_cast<int>(gc[loc + 0] & 0x0F) - 8),
                            static_cast<float>(static_cast<int>(gc[loc + 1] & 0x0F) - 8),
                            static_cast<float>(static_cast<int>(gc[loc + 2] & 0x0F) - 8),
                            static_cast<float>(static_cast<int>(gc[loc + 3] & 0x0F) - 8),
                        }, vsc);
                        const float32x4_t w_o = vmulq_f32(float32x4_t{
                            static_cast<float>(static_cast<int>((gc[loc + 0] >> 4) & 0x0F) - 8),
                            static_cast<float>(static_cast<int>((gc[loc + 1] >> 4) & 0x0F) - 8),
                            static_cast<float>(static_cast<int>((gc[loc + 2] >> 4) & 0x0F) - 8),
                            static_cast<float>(static_cast<int>((gc[loc + 3] >> 4) & 0x0F) - 8),
                        }, vsc);
                        for (int64_t bv = 0; bv < b_vecs; ++bv) {
                            const int64_t bi = bv * 4;
                            const int64_t rem = std::min<int64_t>(4, b_cnt - bi);
                            const float32x4x2_t x0 = vld2q_f32(x_ptr + (b_start + bi + 0) * orig_w + c);
                            const float32x4_t p0 = vfmaq_f32(vmulq_f32(x0.val[0], w_e), x0.val[1], w_o);
                            float32x4_t p1 = vdupq_n_f32(0.0f), p2 = vdupq_n_f32(0.0f), p3 = vdupq_n_f32(0.0f);
                            if (rem > 1) {
                                const float32x4x2_t x1 = vld2q_f32(x_ptr + (b_start + bi + 1) * orig_w + c);
                                p1 = vfmaq_f32(vmulq_f32(x1.val[0], w_e), x1.val[1], w_o);
                            }
                            if (rem > 2) {
                                const float32x4x2_t x2 = vld2q_f32(x_ptr + (b_start + bi + 2) * orig_w + c);
                                p2 = vfmaq_f32(vmulq_f32(x2.val[0], w_e), x2.val[1], w_o);
                            }
                            if (rem > 3) {
                                const float32x4x2_t x3 = vld2q_f32(x_ptr + (b_start + bi + 3) * orig_w + c);
                                p3 = vfmaq_f32(vmulq_f32(x3.val[0], w_e), x3.val[1], w_o);
                            }
                            acc4[bv] = vaddq_f32(acc4[bv], reduce4_f32_neon(p0, p1, p2, p3));
                        }
                    }
                    for (; c < col_end; ++c) {
                        const int64_t rel = c - col_start;
                        const uint8_t byte_v = gc[rel >> 1];
                        const int q = ((rel & 1) == 0) ? (byte_v & 0x0F) : ((byte_v >> 4) & 0x0F);
                        const float wf = static_cast<float>(q - 8) * sc;
                        for (int64_t bi = 0; bi < b_cnt; ++bi) {
                            acc4[bi / 4][bi % 4] += x_ptr[(b_start + bi) * orig_w + c] * wf;
                        }
                    }
                }
                for (int64_t bv = 0; bv < b_vecs; ++bv) {
                    alignas(16) float tmp[4];
                    vst1q_f32(tmp, acc4[bv]);
                    const int64_t rem = std::min<int64_t>(4, b_cnt - bv * 4);
                    for (int64_t k = 0; k < rem; ++k) {
                        y_ptr[(b_start + bv * 4 + k) * orig_h + row] = tmp[k];
                    }
                }
#endif
            }
        }
    });
    return x.scalar_type() == torch::kFloat32 ? out : out.to(x.scalar_type());
}

torch::Tensor fused_mxfp4_gemv_cpu(
    torch::Tensor x,
    torch::Tensor packed_codes,
    torch::Tensor e8m0_scales,
    int64_t orig_h,
    int64_t orig_w,
    int64_t padded_in,
    int64_t group_size,
    c10::optional<torch::Tensor> bias
) {
    auto x_f = x.contiguous().to(torch::kFloat32);
    const int64_t bsz = x_f.size(0);
    auto codes_c = packed_codes.contiguous();
    auto scales_c = e8m0_scales.contiguous();
    const uint8_t* code_ptr = codes_c.data_ptr<uint8_t>();
    const uint8_t* scale_ptr = scales_c.data_ptr<uint8_t>();
    const int64_t groups_per_row = padded_in / group_size;
    const int64_t half_gs = group_size / 2;

    const float* bias_ptr = nullptr;
    torch::Tensor bias_f;
    if (bias.has_value() && bias->defined()) {
        bias_f = bias->contiguous().to(torch::kFloat32);
        bias_ptr = bias_f.data_ptr<float>();
    }

    auto out = torch::empty({bsz, orig_h}, x_f.options());
    float* y_ptr = out.data_ptr<float>();
    const float* x_ptr = x_f.data_ptr<float>();

    at::parallel_for(0, orig_h, 4, [&](int64_t r_begin, int64_t r_end) {
        constexpr int64_t kBatchTile = 64;
        for (int64_t b_start = 0; b_start < bsz; b_start += kBatchTile) {
            const int64_t b_cnt = std::min<int64_t>(kBatchTile, bsz - b_start);
            const int64_t b_vecs = (b_cnt + 3) / 4;
            for (int64_t row = r_begin; row < r_end; ++row) {
                const uint8_t* r_codes = code_ptr + row * (padded_in / 2);
                const uint8_t* r_scales = scale_ptr + row * groups_per_row;
                const float b_val = bias_ptr ? bias_ptr[row] : 0.0f;

                if (b_cnt == 1 && b_start == 0) {
                    const float* xp = x_ptr;
#if LLM_AE_HAS_NEON
                    float32x4_t acc_even = vdupq_n_f32(0.0f);
                    float32x4_t acc_odd = vdupq_n_f32(0.0f);
                    for (int64_t g = 0; g < groups_per_row; ++g) {
                        const float sc = e8m0_to_float(r_scales[g]);
                        const float32x4_t vsc = vdupq_n_f32(sc);
                        const uint8_t* gc = r_codes + g * half_gs;
                        const int64_t col_start = g * group_size;
                        const int64_t col_end = std::min<int64_t>(col_start + group_size, orig_w);
                        int64_t c = col_start;
                        for (; c + 8 <= col_end; c += 8) {
                            const int64_t loc = (c - col_start) >> 1;
                            const uint8_t b0 = gc[loc + 0], b1 = gc[loc + 1], b2 = gc[loc + 2], b3 = gc[loc + 3];
                            const float32x4_t w_e = {
                                kMxfp4Table[b0 & 0x0F], kMxfp4Table[b1 & 0x0F],
                                kMxfp4Table[b2 & 0x0F], kMxfp4Table[b3 & 0x0F],
                            };
                            const float32x4_t w_o = {
                                kMxfp4Table[(b0 >> 4) & 0x0F], kMxfp4Table[(b1 >> 4) & 0x0F],
                                kMxfp4Table[(b2 >> 4) & 0x0F], kMxfp4Table[(b3 >> 4) & 0x0F],
                            };
                            const float32x4x2_t xv = vld2q_f32(xp + c);
                            acc_even = vfmaq_f32(acc_even, xv.val[0], vmulq_f32(w_e, vsc));
                            acc_odd = vfmaq_f32(acc_odd, xv.val[1], vmulq_f32(w_o, vsc));
                        }
                        float tail = 0.0f;
                        for (; c < col_end; ++c) {
                            const int64_t rel = c - col_start;
                            const uint8_t byte_v = gc[rel >> 1];
                            const uint8_t idx = ((rel & 1) == 0) ? (byte_v & 0x0F) : ((byte_v >> 4) & 0x0F);
                            tail += xp[c] * (kMxfp4Table[idx] * sc);
                        }
                        if (tail != 0.0f) acc_even[0] += tail;
                    }
                    y_ptr[row] = b_val + vaddvq_f32(vaddq_f32(acc_even, acc_odd));
#endif
                    continue;
                }

#if LLM_AE_HAS_NEON
                alignas(16) float32x4_t acc4[kBatchTile / 4];
                const float32x4_t bv_init = vdupq_n_f32(b_val);
                for (int64_t bv = 0; bv < b_vecs; ++bv) acc4[bv] = bv_init;

                for (int64_t g = 0; g < groups_per_row; ++g) {
                    const float sc = e8m0_to_float(r_scales[g]);
                    const float32x4_t vsc = vdupq_n_f32(sc);
                    const uint8_t* gc = r_codes + g * half_gs;
                    const int64_t col_start = g * group_size;
                    const int64_t col_end = std::min<int64_t>(col_start + group_size, orig_w);
                    int64_t c = col_start;
                    for (; c + 8 <= col_end; c += 8) {
                        const int64_t loc = (c - col_start) >> 1;
                        const uint8_t b0 = gc[loc + 0], b1 = gc[loc + 1], b2 = gc[loc + 2], b3 = gc[loc + 3];
                        const float32x4_t w_e = vmulq_f32(float32x4_t{
                            kMxfp4Table[b0 & 0x0F], kMxfp4Table[b1 & 0x0F],
                            kMxfp4Table[b2 & 0x0F], kMxfp4Table[b3 & 0x0F],
                        }, vsc);
                        const float32x4_t w_o = vmulq_f32(float32x4_t{
                            kMxfp4Table[(b0 >> 4) & 0x0F], kMxfp4Table[(b1 >> 4) & 0x0F],
                            kMxfp4Table[(b2 >> 4) & 0x0F], kMxfp4Table[(b3 >> 4) & 0x0F],
                        }, vsc);
                        for (int64_t bv = 0; bv < b_vecs; ++bv) {
                            const int64_t bi = bv * 4;
                            const int64_t rem = std::min<int64_t>(4, b_cnt - bi);
                            const float32x4x2_t x0 = vld2q_f32(x_ptr + (b_start + bi + 0) * orig_w + c);
                            const float32x4_t p0 = vfmaq_f32(vmulq_f32(x0.val[0], w_e), x0.val[1], w_o);
                            float32x4_t p1 = vdupq_n_f32(0.0f), p2 = vdupq_n_f32(0.0f), p3 = vdupq_n_f32(0.0f);
                            if (rem > 1) {
                                const float32x4x2_t x1 = vld2q_f32(x_ptr + (b_start + bi + 1) * orig_w + c);
                                p1 = vfmaq_f32(vmulq_f32(x1.val[0], w_e), x1.val[1], w_o);
                            }
                            if (rem > 2) {
                                const float32x4x2_t x2 = vld2q_f32(x_ptr + (b_start + bi + 2) * orig_w + c);
                                p2 = vfmaq_f32(vmulq_f32(x2.val[0], w_e), x2.val[1], w_o);
                            }
                            if (rem > 3) {
                                const float32x4x2_t x3 = vld2q_f32(x_ptr + (b_start + bi + 3) * orig_w + c);
                                p3 = vfmaq_f32(vmulq_f32(x3.val[0], w_e), x3.val[1], w_o);
                            }
                            acc4[bv] = vaddq_f32(acc4[bv], reduce4_f32_neon(p0, p1, p2, p3));
                        }
                    }
                    for (; c < col_end; ++c) {
                        const int64_t rel = c - col_start;
                        const uint8_t byte_v = gc[rel >> 1];
                        const uint8_t idx = ((rel & 1) == 0) ? (byte_v & 0x0F) : ((byte_v >> 4) & 0x0F);
                        const float wf = kMxfp4Table[idx] * sc;
                        for (int64_t bi = 0; bi < b_cnt; ++bi) {
                            acc4[bi / 4][bi % 4] += x_ptr[(b_start + bi) * orig_w + c] * wf;
                        }
                    }
                }
                for (int64_t bv = 0; bv < b_vecs; ++bv) {
                    alignas(16) float tmp[4];
                    vst1q_f32(tmp, acc4[bv]);
                    const int64_t rem = std::min<int64_t>(4, b_cnt - bv * 4);
                    for (int64_t k = 0; k < rem; ++k) {
                        y_ptr[(b_start + bv * 4 + k) * orig_h + row] = tmp[k];
                    }
                }
#endif
            }
        }
    });
    return x.scalar_type() == torch::kFloat32 ? out : out.to(x.scalar_type());
}

torch::Tensor fused_mxfp6_gemv_cpu(
    torch::Tensor x,
    torch::Tensor packed_bytes,  // (orig_h, (padded_in / 4) * 3) uint8
    torch::Tensor e8m0_scales,
    int64_t orig_h,
    int64_t orig_w,
    int64_t padded_in,
    int64_t group_size,
    c10::optional<torch::Tensor> bias
) {
    auto x_f = x.contiguous().to(torch::kFloat32);
    const int64_t bsz = x_f.size(0);
    auto codes_c = packed_bytes.contiguous();
    auto scales_c = e8m0_scales.contiguous();
    const uint8_t* code_ptr = codes_c.data_ptr<uint8_t>();
    const uint8_t* scale_ptr = scales_c.data_ptr<uint8_t>();
    const int64_t groups_per_row = padded_in / group_size;
    const int64_t bytes_per_row = (padded_in / 4) * 3;
    const int64_t bytes_per_group = (group_size / 4) * 3;

    const float* bias_ptr = nullptr;
    torch::Tensor bias_f;
    if (bias.has_value() && bias->defined()) {
        bias_f = bias->contiguous().to(torch::kFloat32);
        bias_ptr = bias_f.data_ptr<float>();
    }

    auto out = torch::empty({bsz, orig_h}, x_f.options());
    float* y_ptr = out.data_ptr<float>();
    const float* x_ptr = x_f.data_ptr<float>();

    at::parallel_for(0, orig_h, 4, [&](int64_t r_begin, int64_t r_end) {
        constexpr int64_t kBatchTile = 64;
        for (int64_t b_start = 0; b_start < bsz; b_start += kBatchTile) {
            const int64_t b_cnt = std::min<int64_t>(kBatchTile, bsz - b_start);
            const int64_t b_vecs = (b_cnt + 3) / 4;
            for (int64_t row = r_begin; row < r_end; ++row) {
                const uint8_t* r_codes = code_ptr + row * bytes_per_row;
                const uint8_t* r_scales = scale_ptr + row * groups_per_row;
                const float b_val = bias_ptr ? bias_ptr[row] : 0.0f;

                if (b_cnt == 1 && b_start == 0) {
                    const float* xp = x_ptr;
#if LLM_AE_HAS_NEON
                    float32x4_t acc = vdupq_n_f32(0.0f);
                    for (int64_t g = 0; g < groups_per_row; ++g) {
                        const float sc = e8m0_to_float(r_scales[g]);
                        const float32x4_t vsc = vdupq_n_f32(sc);
                        const uint8_t* gc = r_codes + g * bytes_per_group;
                        const int64_t col_start = g * group_size;
                        const int64_t col_end = std::min<int64_t>(col_start + group_size, orig_w);
                        int64_t c = col_start;
                        int64_t boff = 0;
                        for (; c + 4 <= col_end; c += 4, boff += 3) {
                            const uint8_t b0 = gc[boff + 0], b1 = gc[boff + 1], b2 = gc[boff + 2];
                            const float32x4_t w4 = {
                                decode_mxfp6_e2m3_alu(b0 & 0x3Fu),
                                decode_mxfp6_e2m3_alu(((b0 >> 6) | (b1 << 2)) & 0x3Fu),
                                decode_mxfp6_e2m3_alu(((b1 >> 4) | (b2 << 4)) & 0x3Fu),
                                decode_mxfp6_e2m3_alu((b2 >> 2) & 0x3Fu),
                            };
                            acc = vfmaq_f32(acc, vld1q_f32(xp + c), vmulq_f32(w4, vsc));
                        }
                        if (c < col_end) {
                            const uint8_t b0 = gc[boff + 0], b1 = gc[boff + 1], b2 = gc[boff + 2];
                            const uint8_t qs[4] = {
                                static_cast<uint8_t>(b0 & 0x3Fu),
                                static_cast<uint8_t>(((b0 >> 6) | (b1 << 2)) & 0x3Fu),
                                static_cast<uint8_t>(((b1 >> 4) | (b2 << 4)) & 0x3Fu),
                                static_cast<uint8_t>((b2 >> 2) & 0x3Fu),
                            };
                            float tail = 0.0f;
                            for (int64_t k = 0; c + k < col_end; ++k) {
                                tail += xp[c + k] * (decode_mxfp6_e2m3_alu(qs[k]) * sc);
                            }
                            acc[0] += tail;
                        }
                    }
                    y_ptr[row] = b_val + vaddvq_f32(acc);
#endif
                    continue;
                }

#if LLM_AE_HAS_NEON
                alignas(16) float32x4_t acc4[kBatchTile / 4];
                const float32x4_t bv_init = vdupq_n_f32(b_val);
                for (int64_t bv = 0; bv < b_vecs; ++bv) acc4[bv] = bv_init;

                for (int64_t g = 0; g < groups_per_row; ++g) {
                    const float sc = e8m0_to_float(r_scales[g]);
                    const float32x4_t vsc = vdupq_n_f32(sc);
                    const uint8_t* gc = r_codes + g * bytes_per_group;
                    const int64_t col_start = g * group_size;
                    const int64_t col_end = std::min<int64_t>(col_start + group_size, orig_w);
                    int64_t c = col_start;
                    int64_t boff = 0;
                    for (; c + 4 <= col_end; c += 4, boff += 3) {
                        const uint8_t b0 = gc[boff + 0], b1 = gc[boff + 1], b2 = gc[boff + 2];
                        const float32x4_t w4 = vmulq_f32(float32x4_t{
                            decode_mxfp6_e2m3_alu(b0 & 0x3Fu),
                            decode_mxfp6_e2m3_alu(((b0 >> 6) | (b1 << 2)) & 0x3Fu),
                            decode_mxfp6_e2m3_alu(((b1 >> 4) | (b2 << 4)) & 0x3Fu),
                            decode_mxfp6_e2m3_alu((b2 >> 2) & 0x3Fu),
                        }, vsc);
                        for (int64_t bv = 0; bv < b_vecs; ++bv) {
                            const int64_t bi = bv * 4;
                            const int64_t rem = std::min<int64_t>(4, b_cnt - bi);
                            const float32x4_t p0 = vmulq_f32(vld1q_f32(x_ptr + (b_start + bi + 0) * orig_w + c), w4);
                            float32x4_t p1 = vdupq_n_f32(0.0f), p2 = vdupq_n_f32(0.0f), p3 = vdupq_n_f32(0.0f);
                            if (rem > 1) p1 = vmulq_f32(vld1q_f32(x_ptr + (b_start + bi + 1) * orig_w + c), w4);
                            if (rem > 2) p2 = vmulq_f32(vld1q_f32(x_ptr + (b_start + bi + 2) * orig_w + c), w4);
                            if (rem > 3) p3 = vmulq_f32(vld1q_f32(x_ptr + (b_start + bi + 3) * orig_w + c), w4);
                            acc4[bv] = vaddq_f32(acc4[bv], reduce4_f32_neon(p0, p1, p2, p3));
                        }
                    }
                    if (c < col_end) {
                        const uint8_t b0 = gc[boff + 0], b1 = gc[boff + 1], b2 = gc[boff + 2];
                        const uint8_t qs[4] = {
                            static_cast<uint8_t>(b0 & 0x3Fu),
                            static_cast<uint8_t>(((b0 >> 6) | (b1 << 2)) & 0x3Fu),
                            static_cast<uint8_t>(((b1 >> 4) | (b2 << 4)) & 0x3Fu),
                            static_cast<uint8_t>((b2 >> 2) & 0x3Fu),
                        };
                        for (int64_t k = 0; c + k < col_end; ++k) {
                            const float wf = decode_mxfp6_e2m3_alu(qs[k]) * sc;
                            for (int64_t bi = 0; bi < b_cnt; ++bi) {
                                acc4[bi / 4][bi % 4] += x_ptr[(b_start + bi) * orig_w + c + k] * wf;
                            }
                        }
                    }
                }
                for (int64_t bv = 0; bv < b_vecs; ++bv) {
                    alignas(16) float tmp[4];
                    vst1q_f32(tmp, acc4[bv]);
                    const int64_t rem = std::min<int64_t>(4, b_cnt - bv * 4);
                    for (int64_t k = 0; k < rem; ++k) {
                        y_ptr[(b_start + bv * 4 + k) * orig_h + row] = tmp[k];
                    }
                }
#endif
            }
        }
    });
    return x.scalar_type() == torch::kFloat32 ? out : out.to(x.scalar_type());
}

}  // namespace llm_ae
