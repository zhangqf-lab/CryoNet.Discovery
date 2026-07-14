import os
import subprocess

from setuptools import find_packages, setup
from torch.utils.cpp_extension import (
    BuildExtension,
    CppExtension,
    CUDAExtension,
    CUDA_HOME,
)


EXTENSION_NAME = "attn_core_inplace_cuda"
CSRC_DIR = os.path.join("attn_core", "csrc")
INCLUDE_DIR = os.path.abspath(CSRC_DIR)

VERSION_DEPENDENT_MACROS = [
    "-DVERSION_GE_1_1",
    "-DVERSION_GE_1_3",
    "-DVERSION_GE_1_5",
]

BASE_NVCC_FLAGS = [
    "-std=c++17",
    "-maxrregcount=50",
    "-U__CUDA_NO_HALF_OPERATORS__",
    "-U__CUDA_NO_HALF_CONVERSIONS__",
    "--expt-relaxed-constexpr",
    "--expt-extended-lambda",
]

DEFAULT_COMPUTE_CAPABILITIES = {
    # sm_37 and sm_52 are dropped in CUDA 12.x
    (6, 0),
    (6, 1),
    (7, 0),
    (7, 5),
    (8, 0),
    (8, 6),
    (9, 0),
}


def get_cuda_bare_metal_version(cuda_dir):
    if cuda_dir is None:
        print("CUDA not found; building CPU stub for attn_core_inplace_cuda")
        return None, -1, 0

    raw_output = subprocess.check_output(
        [os.path.join(cuda_dir, "bin", "nvcc"), "-V"],
        universal_newlines=True,
    )
    output = raw_output.split()
    release_idx = output.index("release") + 1
    release = output[release_idx].split(".")
    bare_metal_major = int(release[0])
    bare_metal_minor = int(release[1][0])
    return raw_output, bare_metal_major, bare_metal_minor


def get_nvcc_arch_flags():
    _, bare_metal_major, _ = get_cuda_bare_metal_version(CUDA_HOME)
    compute_capabilities = set(DEFAULT_COMPUTE_CAPABILITIES)
    if bare_metal_major >= 11:
        compute_capabilities.add((8, 0))

    cc_flag = []
    for major, minor in sorted(compute_capabilities):
        cc_flag.extend(
            [
                "-gencode",
                f"arch=compute_{major}{minor},code=sm_{major}{minor}",
            ]
        )
    return bare_metal_major, cc_flag


def build_attn_core_extension():
    bare_metal_major, cc_flag = get_nvcc_arch_flags()
    if bare_metal_major != -1:
        return CUDAExtension(
            name=EXTENSION_NAME,
            sources=[
                os.path.join(CSRC_DIR, "softmax_cuda.cpp"),
                os.path.join(CSRC_DIR, "softmax_cuda_kernel.cu"),
            ],
            include_dirs=[INCLUDE_DIR],
            extra_compile_args={
                "cxx": ["-O3"] + VERSION_DEPENDENT_MACROS,
                "nvcc": ["-O3", "--use_fast_math"]
                + VERSION_DEPENDENT_MACROS
                + BASE_NVCC_FLAGS
                + cc_flag,
            },
        )

    return CppExtension(
        name=EXTENSION_NAME,
        sources=[
            os.path.join(CSRC_DIR, "softmax_cuda.cpp"),
            os.path.join(CSRC_DIR, "softmax_cuda_stub.cpp"),
        ],
        include_dirs=[INCLUDE_DIR],
        extra_compile_args={"cxx": ["-O3"]},
    )


setup(
    name="attn_core",
    version="0.1.0",
    description="Minimal build for attn_core_inplace_cuda",
    packages=find_packages(include=["attn_core", "attn_core.*"]),
    include_package_data=True,
    package_data={"attn_core": ["csrc/*"]},
    ext_modules=[build_attn_core_extension()],
    cmdclass={"build_ext": BuildExtension.with_options(use_ninja=False)},
)
