import os
import sys
import subprocess

import pybind11

from setuptools import setup, Extension
from setuptools.command.build_ext import build_ext


class BuildExt(build_ext):
    def build_extensions(self):
        compiler_type = self.compiler.compiler_type
        if compiler_type == 'msvc':
            for ext in self.extensions:
                ext.extra_compile_args = ['/O2', '/EHsc', '/std:c++17', '/MD']
                ext.extra_link_args = []
        super().build_extensions()


ext_modules = [
    Extension(
        'tracker.plate_tracker',
        sources=[
            os.path.join('tracker', 'tracker.cpp'),
            os.path.join('tracker', 'bindings.cpp'),
        ],
        include_dirs=[
            os.path.join('tracker'),
            pybind11.get_include(),
        ],
        language='c++',
    ),
]

setup(
    name='tracker',
    version='0.1.0',
    description='C++ license plate tracker',
    ext_modules=ext_modules,
    cmdclass={'build_ext': BuildExt},
    zip_safe=False,
    python_requires='>=3.7',
)