#include <ATen/Parallel.h>
#include <torch/extension.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define LLM_AE_HAS_NEON 1
#else
#define LLM_AE_HAS_NEON 0
#endif

namespace llm_ae {

namespace {

#if LLM_AE_HAS_NEON
template <bool HasCompander>
inline void decode_row8_int4_to_regs_pipe(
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
    uint32_t raw0 = 0, raw1 = 0;
    std::memcpy(&raw0, b_d0, sizeof(uint32_t));
    std::memcpy(&raw1, b_d1, sizeof(uint32_t));

    // Pure vector NEON nibble unpack: zero GPR->SIMD lane-insert stalls.
    const uint8x8_t bytes01 = vreinterpret_u8_u32(vset_lane_u32(raw1, vdup_n_u32(raw0), 1));
    const uint16x8_t u16_all = vmovl_u8(bytes01);
    const uint32x4_t u32_0 = vmovl_u16(vget_low_u16(u16_all));
    const uint32x4_t u32_1 = vmovl_u16(vget_high_u16(u16_all));

    const uint32x4_t mask0f = vdupq_n_u32(0x0Fu);
    const int32x4_t bias8 = vdupq_n_s32(8);
    const float32x4_t q0 = vmulq_n_f32(vcvtq_f32_s32(vsubq_s32(vreinterpretq_s32_u32(vandq_u32(u32_0, mask0f)), bias8)), s0);
    const float32x4_t q1 = vmulq_n_f32(vcvtq_f32_s32(vsubq_s32(vreinterpretq_s32_u32(vshrq_n_u32(u32_0, 4)), bias8)), s0);
    const float32x4_t q2 = vmulq_n_f32(vcvtq_f32_s32(vsubq_s32(vreinterpretq_s32_u32(vandq_u32(u32_1, mask0f)), bias8)), s1);
    const float32x4_t q3 = vmulq_n_f32(vcvtq_f32_s32(vsubq_s32(vreinterpretq_s32_u32(vshrq_n_u32(u32_1, 4)), bias8)), s1);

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

inline void store_row8_tail(float* dst, int64_t valid_len, float32x4_t o_even, float32x4_t o_odd) {
    if (valid_len >= 8) {
        float32x4x2_t pair = {o_even, o_odd};
        vst2q_f32(dst, pair);
    } else if (valid_len > 0) {
        alignas(16) float tmp[8];
        float32x4x2_t pair = {o_even, o_odd};
        vst2q_f32(tmp, pair);
        for (int64_t i = 0; i < valid_len; ++i) {
            dst[i] = tmp[i];
        }
    }
}

inline void store_row8_tail_f16(at::Half* dst, int64_t valid_len, float32x4_t o_even, float32x4_t o_odd) {
    const float16x4_t h0 = vcvt_f16_f32(o_even);
    const float16x4_t h1 = vcvt_f16_f32(o_odd);
    if (valid_len >= 8) {
        float16x4x2_t pair = {h0, h1};
        vst2_f16(reinterpret_cast<__fp16*>(dst), pair);
    } else if (valid_len > 0) {
        alignas(16) __fp16 tmp[8];
        float16x4x2_t pair = {h0, h1};
        vst2_f16(tmp, pair);
        for (int64_t i = 0; i < valid_len; ++i) {
            dst[i] = at::Half(static_cast<float>(tmp[i]));
        }
    }
}

template <typename OutT>
inline void write_row8(OutT* dst, int64_t valid_len, float32x4_t o_even, float32x4_t o_odd) {
    if constexpr (std::is_same_v<OutT, float>) {
        store_row8_tail(dst, valid_len, o_even, o_odd);
    } else {
        store_row8_tail_f16(dst, valid_len, o_even, o_odd);
    }
}
#endif

// Range-based direct 2D decoder supporting a single worker slice [task_begin, task_end)
// cleanly inside C++ without touching OpenMP/Accelerate thread pools.
template <bool HasCompander, typename OutT = float>
void decode_3d_fold_to_2d_slice(
    const uint8_t* codes_ptr,
    const at::Half* scales_ptr,
    int64_t num_scale_groups,
    int64_t scale_group_size,
    const float* c4,
    const float* w4x4,
    const float* b4,
    const float* inv_scale,
    OutT* out_2d,
    int64_t out_stride,
    int64_t depth,
    int64_t orig_h,
    int64_t orig_w,
    int64_t sub_h,
    int64_t sub_w,
    int64_t gh,
    int64_t gw,
    int64_t fold_axis_int,
    int64_t bh_begin,
    int64_t bh_end,
    int64_t bw_begin,
    int64_t bw_end,
    int64_t col_offset_out,  // for row-fold K-tile: bw_begin * 8
    int64_t row_offset_out,  // for col-fold M-tile: bh_begin * 8
    int64_t task_begin,
    int64_t task_end
) {
    const int64_t latent_dim = depth * 64;
    const int64_t depth_pairs = depth / 2;
    const int64_t slices_per_scale = scale_group_size / 64;

    if (fold_axis_int == 0) {
        // Tasks iterate over (dp, bh) inside [0, depth_pairs * gh)
        const int64_t n_bh = bh_end - bh_begin;
        for (int64_t task = task_begin; task < task_end; ++task) {
            const int64_t dp = task / n_bh;
            const int64_t bh = bh_begin + (task - dp * n_bh);
            const int64_t d0 = 2 * dp;
            const int64_t d1 = d0 + 1;
            const float inv0 = inv_scale[d0];
            const float inv1 = inv_scale[d1];
            const int64_t row_base0 = d0 * sub_h + bh * 8;
            const int64_t row_base1 = d1 * sub_h + bh * 8;
            const int64_t max_r = std::min<int64_t>(8, sub_h - bh * 8);

            for (int64_t bw = bw_begin; bw < bw_end; ++bw) {
                const int64_t col_base = bw * 8;
                const int64_t valid_cols = std::min<int64_t>(8, orig_w - col_base);
                if (valid_cols <= 0) break;
                const int64_t out_col = col_base - col_offset_out;
                const int64_t cube_idx = bh * gw + bw;
                const at::Half* b_scales = scales_ptr + cube_idx * num_scale_groups;
                const float s0 = static_cast<float>(b_scales[d0 / slices_per_scale]);
                const float s1 = static_cast<float>(b_scales[d1 / slices_per_scale]);
                const int64_t off0 = cube_idx * latent_dim + d0 * 64;
                const int64_t off1 = cube_idx * latent_dim + d1 * 64;

                for (int64_t r = 0; r < max_r; ++r) {
                    const int64_t or0 = row_base0 + r;
                    const int64_t or1 = row_base1 + r;
                    const bool need0 = or0 < orig_h;
                    const bool need1 = or1 < orig_h;
                    if (!need0 && !need1) continue;
#if LLM_AE_HAS_NEON
                    const int64_t row_off = r * 8;
                    float32x4_t o0, o1, o2, o3;
                    decode_row8_int4_to_regs_pipe<HasCompander>(
                        codes_ptr + ((off0 + row_off) >> 1),
                        codes_ptr + ((off1 + row_off) >> 1),
                        s0, s1, c4, w4x4, b4, inv0, inv1,
                        o0, o1, o2, o3
                    );
                    if (need0) write_row8(out_2d + or0 * out_stride + out_col, valid_cols, o0, o1);
                    if (need1) write_row8(out_2d + or1 * out_stride + out_col, valid_cols, o2, o3);
#endif
                }
            }
        }
        return;
    }

    // Col-fold: tasks iterate over bh inside [bh_begin, bh_end)
    for (int64_t task = task_begin; task < task_end; ++task) {
        const int64_t bh = bh_begin + task;
        const int64_t row_base = bh * 8;
        const int64_t max_r = std::min<int64_t>(8, orig_h - row_base);
        if (max_r <= 0) continue;

        for (int64_t bw = bw_begin; bw < bw_end; ++bw) {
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

                for (int64_t r = 0; r < max_r; ++r) {
                    const int64_t out_row = (row_base + r) - row_offset_out;
#if LLM_AE_HAS_NEON
                    const int64_t row_off = r * 8;
                    float32x4_t o0, o1, o2, o3;
                    decode_row8_int4_to_regs_pipe<HasCompander>(
                        codes_ptr + ((off0 + row_off) >> 1),
                        codes_ptr + ((off1 + row_off) >> 1),
                        s0, s1, c4, w4x4, b4, inv0, inv1,
                        o0, o1, o2, o3
                    );
                    if (v0 > 0) write_row8(out_2d + out_row * out_stride + col0, v0, o0, o1);
                    if (v1 > 0) write_row8(out_2d + out_row * out_stride + col1, v1, o2, o3);
#endif
                }
            }
        }
    }
}

struct DecodeJob {
    torch::Tensor codes;
    torch::Tensor scales_f16;
    torch::Tensor dec_c;
    torch::Tensor dec_w;
    torch::Tensor dec_b;
    torch::Tensor inv_scale;
    torch::Tensor dst_2d;
    int64_t depth;
    int64_t scale_group_size;
    int64_t orig_h;
    int64_t orig_w;
    int64_t sub_h;
    int64_t sub_w;
    int64_t gh;
    int64_t gw;
    int64_t fold_axis_int;
    int64_t bh_begin;
    int64_t bh_end;
    int64_t bw_begin;
    int64_t bw_end;
    int64_t col_offset_out;
    int64_t row_offset_out;
    bool has_compander;
    bool dst_fp16{false};
    std::mutex done_mu;
    std::condition_variable done_cv;
    bool done{false};
};

// Lightweight persistent C++ worker pool for background NEON SIMD decompression
// completely decoupled from PyTorch/Accelerate BLAS on the main thread.
class NeonDecodePool {
public:
    explicit NeonDecodePool(int num_workers = 4) : num_workers_(std::max(1, num_workers)) {
        for (int wid = 0; wid < num_workers_; ++wid) {
            threads_.emplace_back([this, wid]() { this->worker_loop(wid); });
        }
    }

    ~NeonDecodePool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++epoch_;
        }
        cv_.notify_all();
        for (auto& t : threads_) {
            if (t.joinable()) t.join();
        }
    }

    void submit(const std::shared_ptr<DecodeJob>& job) {
        std::unique_lock<std::mutex> lk(mu_);
        busy_cv_.wait(lk, [&]() { return remaining_workers_.load(std::memory_order_acquire) == 0; });
        active_job_ = job;
        remaining_workers_.store(num_workers_, std::memory_order_release);
        ++epoch_;
        lk.unlock();
        cv_.notify_all();
    }

    void wait(const std::shared_ptr<DecodeJob>& job) {
        std::unique_lock<std::mutex> lk(job->done_mu);
        job->done_cv.wait(lk, [&]() { return job->done; });
    }

    int num_workers() const { return num_workers_; }

private:
    void worker_loop(int wid) {
        uint64_t local_epoch = 0;
        while (true) {
            std::shared_ptr<DecodeJob> job;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() { return stop_ || epoch_ != local_epoch; });
                if (stop_) return;
                local_epoch = epoch_;
                job = active_job_;
            }
            if (!job) continue;

            const int64_t n_tasks = (job->fold_axis_int == 0)
                ? (job->depth / 2) * (job->bh_end - job->bh_begin)
                : (job->bh_end - job->bh_begin);
            const int64_t t_beg = (n_tasks * wid) / num_workers_;
            const int64_t t_end = (n_tasks * (wid + 1)) / num_workers_;

            if (t_end > t_beg) {
                const int64_t num_sg = job->scales_f16.dim() == 1 ? 1 : job->scales_f16.size(1);
                const float* c4_ptr = job->has_compander ? job->dec_c.data_ptr<float>() : nullptr;
                auto run_typed = [&](auto* dst_ptr) {
                    using OutT = std::remove_pointer_t<decltype(dst_ptr)>;
                    if (job->has_compander) {
                        decode_3d_fold_to_2d_slice<true, OutT>(
                            job->codes.data_ptr<uint8_t>(),
                            job->scales_f16.data_ptr<at::Half>(),
                            num_sg, job->scale_group_size,
                            c4_ptr, job->dec_w.data_ptr<float>(), job->dec_b.data_ptr<float>(),
                            job->inv_scale.data_ptr<float>(),
                            dst_ptr, job->dst_2d.size(1),
                            job->depth, job->orig_h, job->orig_w, job->sub_h, job->sub_w,
                            job->gh, job->gw, job->fold_axis_int,
                            job->bh_begin, job->bh_end, job->bw_begin, job->bw_end,
                            job->col_offset_out, job->row_offset_out,
                            t_beg, t_end
                        );
                    } else {
                        decode_3d_fold_to_2d_slice<false, OutT>(
                            job->codes.data_ptr<uint8_t>(),
                            job->scales_f16.data_ptr<at::Half>(),
                            num_sg, job->scale_group_size,
                            nullptr, job->dec_w.data_ptr<float>(), job->dec_b.data_ptr<float>(),
                            job->inv_scale.data_ptr<float>(),
                            dst_ptr, job->dst_2d.size(1),
                            job->depth, job->orig_h, job->orig_w, job->sub_h, job->sub_w,
                            job->gh, job->gw, job->fold_axis_int,
                            job->bh_begin, job->bh_end, job->bw_begin, job->bw_end,
                            job->col_offset_out, job->row_offset_out,
                            t_beg, t_end
                        );
                    }
                };
                if (job->dst_fp16) {
                    run_typed(job->dst_2d.data_ptr<at::Half>());
                } else {
                    run_typed(job->dst_2d.data_ptr<float>());
                }
            }

            if (remaining_workers_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                {
                    std::lock_guard<std::mutex> dlk(job->done_mu);
                    job->done = true;
                }
                job->done_cv.notify_all();
                busy_cv_.notify_one();
            }
        }
    }

    int num_workers_;
    std::vector<std::thread> threads_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable busy_cv_;
    uint64_t epoch_{0};
    bool stop_{false};
    std::shared_ptr<DecodeJob> active_job_;
    std::atomic<int> remaining_workers_{0};
};

NeonDecodePool& get_pool(int num_workers) {
    static std::mutex pool_mu;
    static int cur_workers = 0;
    static std::unique_ptr<NeonDecodePool> pool;
    std::lock_guard<std::mutex> lk(pool_mu);
    if (!pool || cur_workers != num_workers) {
        pool = std::make_unique<NeonDecodePool>(num_workers);
        cur_workers = num_workers;
    }
    return *pool;
}

std::mutex g_jobs_mu;
std::vector<std::shared_ptr<DecodeJob>> g_pending_jobs;

struct LookaheadLayerDesc {
    torch::Tensor codes;
    torch::Tensor scales_f16;
    torch::Tensor dec_c;
    torch::Tensor dec_w;
    torch::Tensor dec_b;
    torch::Tensor inv_scale;
    c10::optional<torch::Tensor> bias;
    bool has_compander{false};
    int64_t depth{4};
    int64_t scale_group_size{64};
    int64_t orig_h{0};
    int64_t orig_w{0};
    int64_t sub_h{0};
    int64_t sub_w{0};
    int64_t gh{0};
    int64_t gw{0};
    int64_t fold_axis_int{0};
    torch::Tensor w_views[2];
    std::shared_ptr<DecodeJob> jobs[2];
};

struct LookaheadPipelineCtx {
    int num_workers{6};
    bool use_fp16{false};
    NeonDecodePool* pool{nullptr};
    torch::Tensor ping[2];
    std::vector<LookaheadLayerDesc> layers;
    std::vector<int> next_slot;
    int prev_slot{-1};
    int inflight_slot{-1};
    int inflight_ping{0};
    bool recording{true};
    bool closed{false};
};

std::mutex g_pipe_mu;
std::vector<std::unique_ptr<LookaheadPipelineCtx>> g_pipelines;

}  // namespace

void decode_3d_fold_direct_2d_cpu(
    torch::Tensor codes,
    torch::Tensor latent_scale,
    c10::optional<torch::Tensor> dec_c,
    torch::Tensor dec_w,
    torch::Tensor dec_b,
    torch::Tensor inv_weight_scale,
    torch::Tensor dst_2d,
    int64_t depth,
    int64_t scale_group_size,
    int64_t orig_h,
    int64_t orig_w,
    int64_t sub_h,
    int64_t sub_w,
    int64_t padded_h,
    int64_t padded_w,
    int64_t fold_axis_int,
    int64_t bh_begin,
    int64_t bh_end,
    int64_t bw_begin,
    int64_t bw_end,
    int64_t col_offset_out,
    int64_t row_offset_out
) {
    auto codes_c = codes.contiguous();
    auto scales_c = latent_scale.contiguous().to(torch::kFloat16);
    auto dw = dec_w.contiguous().to(torch::kFloat32);
    auto db = dec_b.contiguous().to(torch::kFloat32);
    auto inv = inv_weight_scale.contiguous().to(torch::kFloat32);
    torch::Tensor dc;
    const bool has_comp = dec_c.has_value() && dec_c->defined();
    if (has_comp) dc = dec_c->contiguous().to(torch::kFloat32);

    const int64_t gh = padded_h / 8;
    const int64_t gw = padded_w / 8;
    const int64_t num_sg = scales_c.dim() == 1 ? 1 : scales_c.size(1);
    const int64_t total_tasks = (fold_axis_int == 0) ? (depth / 2) * (bh_end - bh_begin) : (bh_end - bh_begin);

    at::parallel_for(0, total_tasks, 1, [&](int64_t t_beg, int64_t t_end) {
        if (has_comp) {
            decode_3d_fold_to_2d_slice<true>(
                codes_c.data_ptr<uint8_t>(), scales_c.data_ptr<at::Half>(), num_sg, scale_group_size,
                dc.data_ptr<float>(), dw.data_ptr<float>(), db.data_ptr<float>(), inv.data_ptr<float>(),
                dst_2d.data_ptr<float>(), dst_2d.size(1),
                depth, orig_h, orig_w, sub_h, sub_w, gh, gw, fold_axis_int,
                bh_begin, bh_end, bw_begin, bw_end, col_offset_out, row_offset_out,
                t_beg, t_end
            );
        } else {
            decode_3d_fold_to_2d_slice<false>(
                codes_c.data_ptr<uint8_t>(), scales_c.data_ptr<at::Half>(), num_sg, scale_group_size,
                nullptr, dw.data_ptr<float>(), db.data_ptr<float>(), inv.data_ptr<float>(),
                dst_2d.data_ptr<float>(), dst_2d.size(1),
                depth, orig_h, orig_w, sub_h, sub_w, gh, gw, fold_axis_int,
                bh_begin, bh_end, bw_begin, bw_end, col_offset_out, row_offset_out,
                t_beg, t_end
            );
        }
    });
}

int64_t async_decode_3d_fold_2d_submit(
    int64_t num_workers,
    torch::Tensor codes,
    torch::Tensor scales_f16,
    c10::optional<torch::Tensor> dec_c,
    torch::Tensor dec_w,
    torch::Tensor dec_b,
    torch::Tensor inv_weight_scale,
    torch::Tensor dst_2d,
    int64_t depth,
    int64_t scale_group_size,
    int64_t orig_h,
    int64_t orig_w,
    int64_t sub_h,
    int64_t sub_w,
    int64_t padded_h,
    int64_t padded_w,
    int64_t fold_axis_int,
    int64_t bh_begin,
    int64_t bh_end,
    int64_t bw_begin,
    int64_t bw_end,
    int64_t col_offset_out,
    int64_t row_offset_out
) {
    auto job = std::make_shared<DecodeJob>();
    job->codes = codes;
    job->scales_f16 = scales_f16;
    job->has_compander = dec_c.has_value() && dec_c->defined();
    if (job->has_compander) job->dec_c = *dec_c;
    job->dec_w = dec_w;
    job->dec_b = dec_b;
    job->inv_scale = inv_weight_scale;
    job->dst_2d = dst_2d;
    job->depth = depth;
    job->scale_group_size = scale_group_size;
    job->orig_h = orig_h;
    job->orig_w = orig_w;
    job->sub_h = sub_h;
    job->sub_w = sub_w;
    job->gh = padded_h / 8;
    job->gw = padded_w / 8;
    job->fold_axis_int = fold_axis_int;
    job->bh_begin = bh_begin;
    job->bh_end = bh_end;
    job->bw_begin = bw_begin;
    job->bw_end = bw_end;
    job->col_offset_out = col_offset_out;
    job->row_offset_out = row_offset_out;

    int64_t jid = -1;
    {
        std::lock_guard<std::mutex> lk(g_jobs_mu);
        for (int64_t i = 0; i < static_cast<int64_t>(g_pending_jobs.size()); ++i) {
            if (!g_pending_jobs[i]) {
                g_pending_jobs[i] = job;
                jid = i;
                break;
            }
        }
        if (jid < 0) {
            jid = static_cast<int64_t>(g_pending_jobs.size());
            g_pending_jobs.push_back(job);
        }
    }
    get_pool(static_cast<int>(num_workers)).submit(job);
    return jid;
}

void async_decode_3d_fold_2d_wait(int64_t job_id) {
    std::shared_ptr<DecodeJob> job;
    {
        std::lock_guard<std::mutex> lk(g_jobs_mu);
        if (job_id < 0 || job_id >= static_cast<int64_t>(g_pending_jobs.size())) return;
        job = std::move(g_pending_jobs[job_id]);
        g_pending_jobs[job_id].reset();
    }
    if (job) {
        std::unique_lock<std::mutex> dlk(job->done_mu);
        job->done_cv.wait(dlk, [&]() { return job->done; });
    }
}

int64_t create_lookahead_pipeline_cpu(int64_t num_workers, int64_t max_weight_elems, bool use_fp16) {
    std::lock_guard<std::mutex> lk(g_pipe_mu);
    auto ctx = std::make_unique<LookaheadPipelineCtx>();
    ctx->num_workers = std::max<int>(1, static_cast<int>(num_workers));
    ctx->use_fp16 = use_fp16;
    auto st = use_fp16 ? torch::kFloat16 : torch::kFloat32;
    ctx->ping[0] = torch::empty({max_weight_elems}, torch::TensorOptions().dtype(st));
    ctx->ping[1] = torch::empty({max_weight_elems}, torch::TensorOptions().dtype(st));
    ctx->pool = &get_pool(ctx->num_workers);
    for (int64_t i = 0; i < static_cast<int64_t>(g_pipelines.size()); ++i) {
        if (!g_pipelines[i] || g_pipelines[i]->closed) {
            g_pipelines[i] = std::move(ctx);
            return i;
        }
    }
    g_pipelines.push_back(std::move(ctx));
    return static_cast<int64_t>(g_pipelines.size() - 1);
}

int64_t register_lookahead_layer_cpu(
    int64_t pipe_id,
    torch::Tensor codes,
    torch::Tensor scales_f16,
    c10::optional<torch::Tensor> dec_c,
    torch::Tensor dec_w,
    torch::Tensor dec_b,
    torch::Tensor inv_weight_scale,
    c10::optional<torch::Tensor> bias,
    int64_t depth,
    int64_t scale_group_size,
    int64_t orig_h,
    int64_t orig_w,
    int64_t sub_h,
    int64_t sub_w,
    int64_t padded_h,
    int64_t padded_w,
    int64_t fold_axis_int
) {
    std::lock_guard<std::mutex> lk(g_pipe_mu);
    TORCH_CHECK(pipe_id >= 0 && pipe_id < static_cast<int64_t>(g_pipelines.size()) && g_pipelines[pipe_id], "Invalid pipe_id");
    auto& ctx = *g_pipelines[pipe_id];

    LookaheadLayerDesc desc;
    desc.codes = codes.contiguous();
    desc.scales_f16 = scales_f16.contiguous().to(torch::kFloat16);
    desc.has_compander = dec_c.has_value() && dec_c->defined();
    if (desc.has_compander) desc.dec_c = dec_c->contiguous().to(torch::kFloat32);
    desc.dec_w = dec_w.contiguous().to(torch::kFloat32);
    desc.dec_b = dec_b.contiguous().to(torch::kFloat32);
    desc.inv_scale = inv_weight_scale.contiguous().to(torch::kFloat32);
    if (bias.has_value() && bias->defined()) {
        desc.bias = bias->contiguous().to(ctx.use_fp16 ? torch::kFloat16 : torch::kFloat32);
    }
    desc.depth = depth;
    desc.scale_group_size = scale_group_size;
    desc.orig_h = orig_h;
    desc.orig_w = orig_w;
    desc.sub_h = sub_h;
    desc.sub_w = sub_w;
    desc.gh = padded_h / 8;
    desc.gw = padded_w / 8;
    desc.fold_axis_int = fold_axis_int;

    const int64_t nelems = orig_h * orig_w;
    for (int s = 0; s < 2; ++s) {
        desc.w_views[s] = ctx.ping[s].narrow(0, 0, nelems).view({orig_h, orig_w});
        auto j = std::make_shared<DecodeJob>();
        j->codes = desc.codes;
        j->scales_f16 = desc.scales_f16;
        j->has_compander = desc.has_compander;
        j->dst_fp16 = ctx.use_fp16;
        j->dec_c = desc.dec_c;
        j->dec_w = desc.dec_w;
        j->dec_b = desc.dec_b;
        j->inv_scale = desc.inv_scale;
        j->dst_2d = desc.w_views[s];
        j->depth = desc.depth;
        j->scale_group_size = desc.scale_group_size;
        j->orig_h = desc.orig_h;
        j->orig_w = desc.orig_w;
        j->sub_h = desc.sub_h;
        j->sub_w = desc.sub_w;
        j->gh = desc.gh;
        j->gw = desc.gw;
        j->fold_axis_int = desc.fold_axis_int;
        j->bh_begin = 0;
        j->bh_end = desc.gh;
        j->bw_begin = 0;
        j->bw_end = desc.gw;
        j->col_offset_out = 0;
        j->row_offset_out = 0;
        desc.jobs[s] = std::move(j);
    }

    int64_t slot = static_cast<int64_t>(ctx.layers.size());
    ctx.layers.push_back(std::move(desc));
    ctx.next_slot.push_back(-1);
    return slot;
}

void reset_lookahead_pipeline_cpu(int64_t pipe_id, bool enable_recording) {
    LookaheadPipelineCtx* ctx = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_pipe_mu);
        if (pipe_id >= 0 && pipe_id < static_cast<int64_t>(g_pipelines.size())) {
            ctx = g_pipelines[pipe_id].get();
        }
    }
    if (!ctx) return;
    if (ctx->inflight_slot >= 0) {
        auto& job = ctx->layers[ctx->inflight_slot].jobs[ctx->inflight_ping];
        std::unique_lock<std::mutex> dlk(job->done_mu);
        job->done_cv.wait(dlk, [&]() { return job->done; });
        ctx->inflight_slot = -1;
    }
    ctx->prev_slot = -1;
    ctx->recording = enable_recording;
}

void destroy_lookahead_pipeline_cpu(int64_t pipe_id) {
    reset_lookahead_pipeline_cpu(pipe_id, false);
    std::lock_guard<std::mutex> lk(g_pipe_mu);
    if (pipe_id >= 0 && pipe_id < static_cast<int64_t>(g_pipelines.size()) && g_pipelines[pipe_id]) {
        g_pipelines[pipe_id]->closed = true;
        g_pipelines[pipe_id].reset();
    }
}

torch::Tensor lookahead_forward_layer_cpu(int64_t pipe_id, int64_t layer_slot, torch::Tensor x) {
    auto& ctx = *g_pipelines[pipe_id];
    auto& cur = ctx.layers[layer_slot];
    if (ctx.recording && ctx.prev_slot >= 0 && ctx.next_slot[ctx.prev_slot] < 0) {
        ctx.next_slot[ctx.prev_slot] = static_cast<int>(layer_slot);
    }
    ctx.prev_slot = static_cast<int>(layer_slot);

    int slot_cur = 0;
    if (ctx.inflight_slot >= 0) {
        auto& pjob = ctx.layers[ctx.inflight_slot].jobs[ctx.inflight_ping];
        {
            std::unique_lock<std::mutex> dlk(pjob->done_mu);
            pjob->done_cv.wait(dlk, [&]() { return pjob->done; });
        }
        const int prev_in = ctx.inflight_slot;
        const int prev_ping = ctx.inflight_ping;
        ctx.inflight_slot = -1;
        if (prev_in == layer_slot) {
            slot_cur = prev_ping;
        } else {
            auto& j = cur.jobs[0];
            j->done = false;
            ctx.pool->submit(j);
            std::unique_lock<std::mutex> dlk(j->done_mu);
            j->done_cv.wait(dlk, [&]() { return j->done; });
            slot_cur = 0;
        }
    } else {
        auto& j = cur.jobs[0];
        j->done = false;
        ctx.pool->submit(j);
        std::unique_lock<std::mutex> dlk(j->done_mu);
        j->done_cv.wait(dlk, [&]() { return j->done; });
        slot_cur = 0;
    }

    const int nxt = ctx.next_slot[layer_slot];
    if (nxt >= 0) {
        const int nxt_ping = 1 - slot_cur;
        auto& nj = ctx.layers[nxt].jobs[nxt_ping];
        nj->done = false;
        ctx.inflight_slot = nxt;
        ctx.inflight_ping = nxt_ping;
        ctx.pool->submit(nj);
    }

    if (ctx.use_fp16) {
        auto x16 = (x.scalar_type() == torch::kFloat16) ? x : x.to(torch::kFloat16);
        auto y16 = at::linear(x16, cur.w_views[slot_cur], cur.bias);
        return (x.scalar_type() == torch::kFloat16) ? y16 : y16.to(x.scalar_type());
    }
    auto xf = (x.scalar_type() == torch::kFloat32) ? x : x.to(torch::kFloat32);
    auto y = at::linear(xf, cur.w_views[slot_cur], cur.bias);
    return (x.scalar_type() == torch::kFloat32) ? y : y.to(x.scalar_type());
}

}  // namespace llm_ae
