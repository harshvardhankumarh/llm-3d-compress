#include <metal_stdlib>
using namespace metal;

inline void decode_quad_core(
    uint tid,
    device const uchar* codes_ptr,
    device const half* scales_ptr,
    device const float* c4,
    device const float* w4x4,
    device const float* b4,
    device const float* inv_scale,
    uint num_cubes,
    uint depth,
    uint tile_h,
    uint tile_w,
    uint num_scale_groups,
    uint scale_group_size,
    uint has_compander,
    bool is_int4,
    thread uint& out_idx0,
    thread uint& out_idx2,
    thread uint& out_cube_base,
    thread float4& out_vals
) {
    const uint slice_elems = tile_h * tile_w;
    const uint latent_dim = depth * slice_elems;
    const uint depth_pairs = depth >> 1;
    const uint half_w = tile_w >> 1;
    const uint quads_per_dp = tile_h * half_w;
    const uint quads_per_cube = depth_pairs * quads_per_dp;

    const uint b = tid / quads_per_cube;
    const uint rem = tid - b * quads_per_cube;
    const uint dp = rem / quads_per_dp;
    const uint rem2 = rem - dp * quads_per_dp;
    const uint r = rem2 / half_w;
    const uint cp = rem2 - r * half_w;

    const uint d0 = dp << 1;
    const uint d1 = d0 + 1;
    const uint idx0 = (d0 * tile_h + r) * tile_w + (cp << 1);
    const uint idx2 = (d1 * tile_h + r) * tile_w + (cp << 1);

    device const half* b_scales = scales_ptr + b * num_scale_groups;
    const float s0 = float(b_scales[idx0 / scale_group_size]);
    const float s1 = float(b_scales[(idx0 + 1) / scale_group_size]);
    const float s2 = float(b_scales[idx2 / scale_group_size]);
    const float s3 = float(b_scales[(idx2 + 1) / scale_group_size]);

    float q0, q1, q2, q3;
    if (is_int4) {
        const uchar byte0 = codes_ptr[(b * latent_dim + idx0) >> 1];
        const uchar byte1 = codes_ptr[(b * latent_dim + idx2) >> 1];
        q0 = float(int(byte0 & 0x0Fu) - 8) * s0;
        q1 = float(int((byte0 >> 4) & 0x0Fu) - 8) * s1;
        q2 = float(int(byte1 & 0x0Fu) - 8) * s2;
        q3 = float(int((byte1 >> 4) & 0x0Fu) - 8) * s3;
    } else {
        device const char* i8_ptr = reinterpret_cast<device const char*>(codes_ptr);
        q0 = float(i8_ptr[b * latent_dim + idx0 + 0]) * s0;
        q1 = float(i8_ptr[b * latent_dim + idx0 + 1]) * s1;
        q2 = float(i8_ptr[b * latent_dim + idx2 + 0]) * s2;
        q3 = float(i8_ptr[b * latent_dim + idx2 + 1]) * s3;
    }

    if (has_compander != 0u) {
        q0 = fma(c4[0], q0 * abs(q0), q0);
        q1 = fma(c4[1], q1 * abs(q1), q1);
        q2 = fma(c4[2], q2 * abs(q2), q2);
        q3 = fma(c4[3], q3 * abs(q3), q3);
    }

    const float inv0 = inv_scale[d0];
    const float inv1 = inv_scale[d1];
    const float o0 = (b4[0] + w4x4[0] * q0 + w4x4[1] * q1 + w4x4[2] * q2 + w4x4[3] * q3) * inv0;
    const float o1 = (b4[1] + w4x4[4] * q0 + w4x4[5] * q1 + w4x4[6] * q2 + w4x4[7] * q3) * inv0;
    const float o2 = (b4[2] + w4x4[8] * q0 + w4x4[9] * q1 + w4x4[10] * q2 + w4x4[11] * q3) * inv1;
    const float o3 = (b4[3] + w4x4[12] * q0 + w4x4[13] * q1 + w4x4[14] * q2 + w4x4[15] * q3) * inv1;

    out_idx0 = idx0;
    out_idx2 = idx2;
    out_cube_base = b * latent_dim;
    out_vals = float4(o0, o1, o2, o3);
}

#define DEFINE_DECODE_3D_KERNEL(FN_NAME, IS_INT4, OUT_T, VEC2_T)                                \
kernel void FN_NAME(                                                                            \
    device const uchar* codes_ptr [[buffer(0)]],                                                \
    device const half* scales_ptr [[buffer(1)]],                                                \
    device const float* c4 [[buffer(2)]],                                                       \
    device const float* w4x4 [[buffer(3)]],                                                     \
    device const float* b4 [[buffer(4)]],                                                       \
    device const float* inv_scale [[buffer(5)]],                                                \
    device OUT_T* out_ptr [[buffer(6)]],                                                        \
    constant uint& total_quads [[buffer(7)]],                                                   \
    constant uint& num_cubes [[buffer(8)]],                                                     \
    constant uint& depth [[buffer(9)]],                                                         \
    constant uint& tile_h [[buffer(10)]],                                                       \
    constant uint& tile_w [[buffer(11)]],                                                       \
    constant uint& num_scale_groups [[buffer(12)]],                                             \
    constant uint& scale_group_size [[buffer(13)]],                                             \
    constant uint& has_compander [[buffer(14)]],                                                \
    uint tid [[thread_position_in_grid]]                                                        \
) {                                                                                             \
    if (tid >= total_quads) return;                                                             \
    uint idx0 = 0, idx2 = 0, base = 0;                                                          \
    float4 vals(0.0f);                                                                          \
    decode_quad_core(                                                                           \
        tid, codes_ptr, scales_ptr, c4, w4x4, b4, inv_scale,                                    \
        num_cubes, depth, tile_h, tile_w, num_scale_groups, scale_group_size,                   \
        has_compander, (IS_INT4), idx0, idx2, base, vals                                        \
    );                                                                                          \
    device OUT_T* b_out = out_ptr + base;                                                       \
    *reinterpret_cast<device VEC2_T*>(b_out + idx0) = VEC2_T(vals.x, vals.y);                   \
    *reinterpret_cast<device VEC2_T*>(b_out + idx2) = VEC2_T(vals.z, vals.w);                   \
}

DEFINE_DECODE_3D_KERNEL(decode_3d_int4_fp32, true, float, float2)
DEFINE_DECODE_3D_KERNEL(decode_3d_int4_fp16, true, half, half2)
DEFINE_DECODE_3D_KERNEL(decode_3d_int8_fp32, false, float, float2)
DEFINE_DECODE_3D_KERNEL(decode_3d_int8_fp16, false, half, half2)
