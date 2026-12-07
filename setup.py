"""Build script for the C++ sector-counting extension ``atm_contrail_demo._core``.

All project metadata lives in pyproject.toml; this file only declares the
pybind11 extension module.
"""

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

ext_modules = [
    Pybind11Extension(
        "atm_contrail_demo._core",
        ["src/cpp/core.cpp"],
        cxx_std=17,
        extra_compile_args=["-O3"],
    )
]

setup(ext_modules=ext_modules, cmdclass={"build_ext": build_ext})
