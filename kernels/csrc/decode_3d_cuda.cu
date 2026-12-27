#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cmath>
#include <cstdint>

namespace llm_ae {

namespace {

template <bool IsInt4, bool HasCompander, typename OutT>
__global__ void decode_3d_quads_kernel(
    const uint8_t* __restrict__ codes_ptr,
    const __half* __restrict__ scales_ptr,
    int64_t num_scale_groups,
    int64_t scale_group_size,
    const float* __restrict__ c4,
    const float* __restrict__ w4x4,
    const float* __restrict__ b4,
    const float* __restrict__ inv_scale,
    OutT* __restrict__ out_ptr,
    int64_t num_cubes,
    int64_t depth,
    int64_t tile_h,
    int64_t tile_w
) {
    // Load shared 24-param decoder weights once per threadblock.
    __shared__ float s_w[16];
    __shared__ float s_b[4];
    __shared__ float s_c[4];
    if (threadIdx.x < 16) {
        s_w[threadIdx.x] = w4x4[threadIdx.x];
    }
    if (threadIdx.x < 4) {
        s_b[threadIdx.x] = b4[threadIdx.x];
        s_c[threadIdx.x] = HasCompander ? c4[threadIdx.x] : 0.0f;
    }
    __syncthreads();

    const int64_t slice_elems = tile_h * tile_w;
    const int64_t latent_dim = depth * slice_elems;
    const int64_t depth_pairs = depth / 2;
    const int64_t half_w = tile_w / 2;
    const int64_t quads_per_cube = depth_pairs * tile_h * half_w;
    const int64_t total_quads = num_cubes * quads_per_cube;

    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total_quads) {
        return;
    }

    const int64_t b = tid / quads_per_cube;
    const int64_t rem = tid - b * quads_per_cube;
    const int64_t quads_per_dp = tile_h * half_w;
    const int64_t dp = rem / quads_per_dp;
    const int64_t rem2 = rem - dp * quads_per_dp;
    const int64_t r = rem2 / half_w;
    const int64_t cp = rem2 - r * half_w;

    const int64_t d0 = 2 * dp;
    const int64_t d1 = d0 + 1;
    const int64_t idx0 = (d0 * tile_h + r) * tile_w + 2 * cp;
    const int64_t idx2 = (d1 * tile_h + r) * tile_w + 2 * cp;

    const __half* b_scales = scales_ptr + b * num_scale_groups;
    const float s0 = __half2float(b_scales[idx0 / scale_group_size]);
    const float s1 = __half2float(b_scales[(idx0 + 1) / scale_group_size]);
    const float s2 = __half2float(b_scales[idx2 / scale_group_size]);
    const float s3 = __half2float(b_scales[(idx2 + 1) / scale_group_size]);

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
        q0 = fmaf(s_c[0], q0 * fabsf(q0), q0);
        q1 = fmaf(s_c[1], q1 * fabsf(q1), q1);
        q2 = fmaf(s_c[2], q2 * fabsf(q2), q2);
        q3 = fmaf(s_c[3], q3 * fabsf(q3), q3);
    }

    const float inv0 = inv_scale[d0];
    const float inv1 = inv_scale[d1];
    const float o0 = (s_b[0] + s_w[0] * q0 + s_w[1] * q1 + s_w[2] * q2 + s_w[3] * q3) * inv0;
    const float o1 = (s_b[1] + s_w[4] * q0 + s_w[5] * q1 + s_w[6] * q2 + s_w[7] * q3) * inv0;
    const float o2 = (s_b[2] + s_w[8] * q0 + s_w[9] * q1 + s_w[10] * q2 + s_w[11] * q3) * inv1;
    const float o3 = (s_b[3] + s_w[12] * q0 + s_w[13] * q1 + s_w[14] * q2 + s_w[15] * q3) * inv1;

    OutT* b_out = out_ptr + b * latent_dim;
    if constexpr (std::is_same_v<OutT, float>) {
        reinterpret_cast<float2*>(b_out + idx0)[0] = make_float2(o0, o1);
        reinterpret_cast<float2*>(b_out + idx2)[0] = make_float2(o2, o3);
    } else if constexpr (std::is_same_v<OutT, __half>) {
        reinterpret_cast<__half2*>(b_out + idx0)[0] = __floats2half2_rn(o0, o1);
        reinterpret_cast<__half2*>(b_out + idx2)[0] = __floats2half2_rn(o2, o3);
    } else {
        b_out[idx0 + 0] = static_cast<OutT>(o0);
        b_out[idx0 + 1] = static_cast<OutT>(o1);
        b_out[idx2 + 0] = static_cast<OutT>(o2);
        b_out[idx2 + 1] = static_cast<OutT>(o3);
    }
}

}  // namespace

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
) {
    TORCH_CHECK(codes.is_cuda() && codes.is_contiguous(), "codes must be contiguous CUDA tensor");
    TORCH_CHECK(latent_scale.is_cuda() && latent_scale.is_contiguous(), "latent_scale must be contiguous CUDA");
    TORCH_CHECK(latent_bits == 4 || latent_bits == 8, "CUDA kernel supports latent_bits 4 or 8");
    TORCH_CHECK(depth >= 2 && depth % 2 == 0 && tile_w % 2 == 0, "paired quad layout requires even depth and tile_w");

    auto scales_f16 = latent_scale.to(torch::kFloat16).contiguous();
    int64_t num_scale_groups = (scales_f16.dim() == 1) ? 1 : scales_f16.size(1);

    auto w_f32 = dec_w.to(codes.device(), torch::kFloat32).contiguous();
    auto b_f32 = dec_b.to(codes.device(), torch::kFloat32).contiguous();
    auto inv_f32 = inv_weight_scale.to(codes.device(), torch::kFloat32).contiguous();
    torch::Tensor c_f32;
    const bool has_comp = dec_c.has_value() && dec_c.value().defined();
    if (has_comp) {
        c_f32 = dec_c.value().to(codes.device(), torch::kFloat32).contiguous();
    }

    auto out = torch::empty({num_cubes, depth, tile_h, tile_w}, codes.options().dtype(out_dtype));
    const int64_t quads_per_cube = (depth / 2) * tile_h * (tile_w / 2);
    const int64_t total_quads = num_cubes * quads_per_cube;
    constexpr int threads = 256;
    const int blocks = static_cast<int>((total_quads + threads - 1) / threads);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const uint8_t* codes_ptr = static_cast<const uint8_t*>(codes.data_ptr());
    const __half* scales_ptr = reinterpret_cast<const __half*>(scales_f16.data_ptr<at::Half>());
    const float* c4 = has_comp ? c_f32.data_ptr<float>() : nullptr;
    const float* w4x4 = w_f32.data_ptr<float>();
    const float* b4 = b_f32.data_ptr<float>();
    const float* inv_ptr = inv_f32.data_ptr<float>();

    auto launch = [&](auto is_int4_tag, auto has_comp_tag) {
        constexpr bool kInt4 = decltype(is_int4_tag)::value;
        constexpr bool kComp = decltype(has_comp_tag)::value;
        if (out_dtype == torch::kFloat32) {
            decode_3d_quads_kernel<kInt4, kComp, float><<<blocks, threads, 0, stream>>>(
                codes_ptr, scales_ptr, num_scale_groups, scale_group_size,
                c4, w4x4, b4, inv_ptr, out.data_ptr<float>(),
                num_cubes, depth, tile_h, tile_w
            );
        } else if (out_dtype == torch::kFloat16) {
            decode_3d_quads_kernel<kInt4, kComp, __half><<<blocks, threads, 0, stream>>>(
                codes_ptr, scales_ptr, num_scale_groups, scale_group_size,
                c4, w4x4, b4, inv_ptr, reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
                num_cubes, depth, tile_h, tile_w
            );
        } else if (out_dtype == torch::kBFloat16) {
            decode_3d_quads_kernel<kInt4, kComp, at::BFloat16><<<blocks, threads, 0, stream>>>(
                codes_ptr, scales_ptr, num_scale_groups, scale_group_size,
                c4, w4x4, b4, inv_ptr, out.data_ptr<at::BFloat16>(),
                num_cubes, depth, tile_h, tile_w
            );
        } else {
            TORCH_CHECK(false, "Unsupported out_dtype for decode_3d_cubes_cuda");
        }
    };

    if (latent_bits == 4) {
        if (has_comp) {
            launch(std::true_type{}, std::true_type{});
        } else {
            launch(std::true_type{}, std::false_type{});
        }
    } else {
        if (has_comp) {
            launch(std::false_type{}, std::true_type{});
        } else {
            launch(std::false_type{}, std::false_type{});
        }
    }
    return out;
}

}  // namespace llm_ae
