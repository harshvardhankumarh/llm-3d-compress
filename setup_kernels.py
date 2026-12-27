"""Build C++ / ARM NEON / CUDA extension in-place (for Kaggle GPU, Apple M4 Air, or Raspberry Pi)."""

from pathlib import Path
import platform
from setuptools import setup
import torch
from torch.utils.cpp_extension import BuildExtension, CppExtension, CUDAExtension

CSRC = Path(__file__).resolve().parent / "kernels" / "csrc"
MACH = platform.machine().lower()
CXX_FLAGS = ["-O3", "-std=c++17"]
if MACH in ("aarch64", "arm64"):
    CXX_FLAGS.append("-mcpu=apple-m1" if platform.system() == "Darwin" else "-march=armv8-a")

WITH_CUDA = torch.cuda.is_available()
if WITH_CUDA:
    ext = CUDAExtension(
        name="llm_ae_kernels",
        sources=[
            str(CSRC / "bindings.cpp"),
            str(CSRC / "decode_3d_cpu_neon.cpp"),
            str(CSRC / "fused_gemv_cpu_neon.cpp"),
            str(CSRC / "pipelined_3d_neon_amx.cpp"),
            str(CSRC / "decode_3d_cuda.cu"),
        ],
        extra_compile_args={
            "cxx": [*CXX_FLAGS, "-DWITH_CUDA=1"],
            "nvcc": ["-O3", "--use_fast_math", "-DWITH_CUDA=1"],
        },
    )
else:
    ext = CppExtension(
        name="llm_ae_kernels",
        sources=[
            str(CSRC / "bindings.cpp"),
            str(CSRC / "decode_3d_cpu_neon.cpp"),
            str(CSRC / "fused_gemv_cpu_neon.cpp"),
            str(CSRC / "pipelined_3d_neon_amx.cpp"),
        ],
        extra_compile_args={"cxx": CXX_FLAGS},
    )

setup(
    name="llm_ae_kernels",
    ext_modules=[ext],
    cmdclass={"build_ext": BuildExtension},
)
