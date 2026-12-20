"""Hatchling build hook for compiling C++ extensions."""

import subprocess
import sys
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class CustomBuildHook(BuildHookInterface):
    """Custom build hook to compile C++ extensions."""

    def initialize(self, version, build_data):
        """Compile C++ extensions before building the wheel."""
        if self.target_name not in ("wheel", "sdist"):
            return

        # Only compile for wheel builds; skip on macOS (C++/OpenMP toolchain issues)
        if self.target_name == "wheel" and sys.platform != "darwin":
            extension_paths = self._build_extensions()
            build_data["pure_python"] = False
            build_data["infer_tag"] = True
            for path in extension_paths:
                build_data["force_include"][path] = Path(path).relative_to(self.root).as_posix()

    def _build_extensions(self):
        """Build C++ extensions using setuptools."""
        import pybind11
        from Cython.Build import cythonize
        from setuptools import Extension
        from setuptools.command.build_ext import build_ext

        class BuildExt(build_ext):
            """Custom build_ext to add compiler-specific options."""

            def build_extensions(self):
                ct = self.compiler.compiler_type
                opts = []
                link_opts = []

                if ct == "unix":
                    opts.append("-std=c++17")
                    opts.append("-fvisibility=hidden")
                    opts.append("-fopenmp")
                    opts.append("-O3")
                    link_opts.append("-fopenmp")
                    # On macOS, ensure clang finds C++ stdlib (fixes 'cstddef' not found)
                    if sys.platform == "darwin":
                        try:
                            sdk = subprocess.run(
                                ["xcrun", "--show-sdk-path"],
                                capture_output=True,
                                text=True,
                                check=True,
                            )
                            if sdk.stdout.strip():
                                opts.append("-isysroot")
                                opts.append(sdk.stdout.strip())
                        except (subprocess.CalledProcessError, FileNotFoundError):
                            pass
                elif ct == "msvc":
                    opts.append("/std:c++17")
                    opts.append("/openmp")

                for ext in self.extensions:
                    if ext.language == "c++":
                        ext.extra_compile_args = opts
                        ext.extra_link_args = link_opts

                build_ext.build_extensions(self)

        # Define extensions
        ext_modules = [
            Extension(
                "data_juicer.ops.deduplicator.minhash",
                sources=["data_juicer/ops/deduplicator/minhash.cpp"],
                include_dirs=[pybind11.get_include()],
                extra_compile_args=["-fopenmp", "-O3"],
                extra_link_args=["-fopenmp"],
                language="c++",
            ),
            Extension(
                "data_juicer.ops.deduplicator.tokenize",
                sources=["data_juicer/ops/deduplicator/tokenize.pyx"],
                extra_compile_args=["-O3"],
            ),
        ]

        # Cythonize
        ext_modules = cythonize(
            ext_modules,
            compiler_directives={
                "language_level": "3",
                "embedsignature": True,
            },
        )

        # Build extensions
        from setuptools.dist import Distribution

        dist = Distribution(attrs={"ext_modules": ext_modules, "cmdclass": {"build_ext": BuildExt}})

        build_ext_cmd = dist.get_command_obj("build_ext")
        build_ext_cmd.ensure_finalized()

        # Set build directory to the package directory
        build_ext_cmd.inplace = 1
        build_ext_cmd.run()

        print("C++ extensions built successfully!")
        return [build_ext_cmd.get_ext_fullpath(ext.name) for ext in ext_modules]
