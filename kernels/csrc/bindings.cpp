#include <torch/extension.h>

namespace llm_ae {

bool cpu_has_neon();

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
);

torch::Tensor fused_grouprtn_int4_gemv_cpu(
    torch::Tensor x,
    torch::Tensor packed_codes,
    torch::Tensor scales_fp16,
    int64_t orig_h,
    int64_t orig_w,
    int64_t padded_in,
    int64_t group_size,
    c10::optional<torch::Tensor> bias
);

torch::Tensor fused_mxfp4_gemv_cpu(
    torch::Tensor x,
    torch::Tensor packed_codes,
    torch::Tensor e8m0_scales,
    int64_t orig_h,
    int64_t orig_w,
    int64_t padded_in,
    int64_t group_size,
    c10::optional<torch::Tensor> bias
);

torch::Tensor fused_mxfp6_gemv_cpu(
    torch::Tensor x,
    torch::Tensor packed_bytes,
    torch::Tensor e8m0_scales,
    int64_t orig_h,
    int64_t orig_w,
    int64_t padded_in,
    int64_t group_size,
    c10::optional<torch::Tensor> bias
);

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
);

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
);

void async_decode_3d_fold_2d_wait(int64_t job_id);
int64_t create_lookahead_pipeline_cpu(int64_t num_workers, int64_t max_weight_elems, bool use_fp16);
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
);
void reset_lookahead_pipeline_cpu(int64_t pipe_id, bool enable_recording);
void destroy_lookahead_pipeline_cpu(int64_t pipe_id);
torch::Tensor lookahead_forward_layer_cpu(int64_t pipe_id, int64_t layer_slot, torch::Tensor x);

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
);

#ifdef WITH_CUDA
torch::Tensor decode_3d_cubes_cuda(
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
);
#endif

torch::Tensor decode_3d_cubes(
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
    if (codes.is_cuda()) {
#ifdef WITH_CUDA
        return decode_3d_cubes_cuda(
            codes, latent_scale, dec_c, dec_w, dec_b, inv_weight_scale,
            num_cubes, depth, tile_h, tile_w, latent_bits, scale_group_size, out_dtype
        );
#else
        TORCH_CHECK(false, "llm_ae kernels compiled without CUDA support");
#endif
    }
    return decode_3d_cubes_cpu(
        codes, latent_scale, dec_c, dec_w, dec_b, inv_weight_scale,
        num_cubes, depth, tile_h, tile_w, latent_bits, scale_group_size, out_dtype
    );
}

bool has_cuda_kernel() {
#ifdef WITH_CUDA
    return true;
#else
    return false;
#endif
}

}  // namespace llm_ae

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("decode_3d_cubes", &llm_ae::decode_3d_cubes, "Decode 3D-AE / 3D-Fold INT4/INT8 cubes (NEON/CUDA)");
    m.def("fused_3d_fold_gemv_cpu", &llm_ae::fused_3d_fold_gemv_cpu, "Fused 3D-Fold INT4 decode+GEMV (NEON/CPU)");
    m.def("fused_grouprtn_int4_gemv_cpu", &llm_ae::fused_grouprtn_int4_gemv_cpu, "Fused GroupRTN-INT4 decode+GEMV (NEON/CPU)");
    m.def("fused_mxfp4_gemv_cpu", &llm_ae::fused_mxfp4_gemv_cpu, "Fused OCP MXFP4 (E2M1) decode+GEMV (NEON/CPU)");
    m.def("fused_mxfp6_gemv_cpu", &llm_ae::fused_mxfp6_gemv_cpu, "Fused OCP MXFP6 (E2M3) decode+GEMV (NEON/CPU)");
    m.def("decode_3d_fold_direct_2d_cpu", &llm_ae::decode_3d_fold_direct_2d_cpu, "Direct NEON 3D-Fold INT4 decode straight to 2D matrix");
    m.def("async_decode_3d_fold_2d_submit", &llm_ae::async_decode_3d_fold_2d_submit, "Submit async NEON 3D-Fold 2D decode job on background SIMD pool");
    m.def("async_decode_3d_fold_2d_wait", &llm_ae::async_decode_3d_fold_2d_wait, "Wait for async NEON 3D-Fold 2D decode job");
    m.def("create_lookahead_pipeline_cpu", &llm_ae::create_lookahead_pipeline_cpu, "Create zero-alloc C++ lookahead SIMD+AMX pipeline");
    m.def("register_lookahead_layer_cpu", &llm_ae::register_lookahead_layer_cpu, "Register compressed layer into C++ lookahead pipeline");
    m.def("reset_lookahead_pipeline_cpu", &llm_ae::reset_lookahead_pipeline_cpu, "Reset lookahead pipeline state");
    m.def("destroy_lookahead_pipeline_cpu", &llm_ae::destroy_lookahead_pipeline_cpu, "Destroy lookahead pipeline state");
    m.def("lookahead_forward_layer_cpu", &llm_ae::lookahead_forward_layer_cpu, "Zero-alloc C++ lookahead SIMD+AMX forward");
    m.def("has_neon", &llm_ae::cpu_has_neon, "Whether ARM NEON fast path was compiled");
    m.def("has_cuda", &llm_ae::has_cuda_kernel, "Whether CUDA SIMT kernel was compiled");
}
