from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension, BuildExtension
import os
os.path.dirname(os.path.abspath(__file__))

setup(
    name="bev_pool_ext",
    packages=['bev_pool'],
    ext_modules=[
        CUDAExtension(
            name='bev_pool.bev_pool_ext',
            sources=[
                "bev_pool/src/bev_pool_cuda.cu",
                "bev_pool/src/bev_pool_cpu.cpp"
            ],
            extra_compile_args={"nvcc": ["-Xcompiler", "-fno-gnu-unique","-I" + os.path.join(os.path.dirname(os.path.abspath(__file__)))]})
        ],
    cmdclass={
        'build_ext': BuildExtension
    }
)