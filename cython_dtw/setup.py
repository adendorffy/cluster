from setuptools import setup, Extension
from Cython.Build import cythonize
import numpy as np

extensions = [
    Extension(
        name="_dtw",
        sources=["_dtw.pyx"],
        include_dirs=[np.get_include()],
    )
]

setup(
    name="cython_dtw",
    ext_modules=cythonize(
        extensions,
        compiler_directives={"language_level": "3"},
    )
)
