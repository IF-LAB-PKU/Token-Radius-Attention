import os
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

_here = os.path.dirname(os.path.abspath(__file__))

setup(
    name="spatio_entropy_mask",
    ext_modules=[
        CUDAExtension(
            name="spatio_entropy_mask_cuda",
            sources=[
                os.path.join(_here, "bindings.cpp"),
                os.path.join(_here, "spatio_entropy_mask.cu"),
            ],
            extra_compile_args={
                "cxx": ["-O2"],
                "nvcc": ["-O2", "--use_fast_math"],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
