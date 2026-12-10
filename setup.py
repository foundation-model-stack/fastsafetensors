# SPDX-License-Identifier: Apache-2.0

import os
import platform
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


def MyExtension(name, sources, mod_name, *args, **kwargs):
    import pybind11

    pybind11_path = os.path.dirname(pybind11.__file__)

    # Copy sources so per-platform tweaks (e.g. adding dstorage_reader.cpp)
    # don't mutate the caller's list.
    sources = list(sources)

    kwargs["define_macros"] = [("__MOD_NAME__", mod_name)]
    kwargs["libraries"] = ["stdc++"]
    kwargs["include_dirs"] = kwargs.get("include_dirs", []) + [
        f"{pybind11_path}/include"
    ]
    kwargs["language"] = "c++"
    kwargs["extra_compile_args"] = ["-fvisibility=hidden", "-std=c++17"]

    # Windows-specific configuration for DirectStorage + D3D12/CUDA interop.
    if platform.system() == "Windows":
        sources.append("fastsafetensors/cpp/dstorage_reader.cpp")
        kwargs["libraries"] = []
        # c++20 required for designated initializers at ext.hpp
        kwargs["extra_compile_args"] = ["/std:c++20"]
        # DirectStorage, D3D12, and DXGI DLLs are loaded at runtime so importing
        # the extension does not require GPU/DirectX runtime DLLs to be present.

        # CUDA interop headers: if CUDA_HOME/CUDA_PATH is set, add include path
        # for cudaExternalMemory types used by the interop bridge.
        cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
        if cuda_home:
            cuda_include = os.path.join(cuda_home, "include")
            if os.path.isdir(cuda_include):
                kwargs["include_dirs"].append(cuda_include)

    return Extension(name, sources, *args, **kwargs)


package_data_patterns = ["*.hpp", "*.h", "cpp.pyi"]
packages = [
    "fastsafetensors",
    "fastsafetensors.copier",
    "fastsafetensors.cpp",
    "fastsafetensors.frameworks",
]
build_options: dict[str, dict[str, str]] = {}
if os.environ.get("FASTSAFETENSORS_BUILD_STAGING") == "1":
    staging = Path(__file__).resolve().parent / "fastsafetensors" / "staging"
    if not (staging / "__init__.py").is_file():
        raise SystemExit(
            "FASTSAFETENSORS_BUILD_STAGING=1 requires a source checkout containing "
            "fastsafetensors/staging; the release sdist does not include staging."
        )
    packages += [
        "fastsafetensors.staging",
        "fastsafetensors.staging.copier",
        "fastsafetensors.staging.convert",
        "fastsafetensors.staging.frameworks",
        "fastsafetensors.staging.metadata_ext",
    ]
    # setuptools does not remove stale packages from build_lib between builds.
    build_options = {"build": {"build_base": "build/staging-enabled"}}

setup(
    packages=packages,
    options=build_options,
    include_package_data=True,
    package_data={"fastsafetensors.cpp": package_data_patterns},
    ext_modules=[
        MyExtension(
            name="fastsafetensors.cpp",
            sources=["fastsafetensors/cpp/ext.cpp"],
            include_dirs=["fastsafetensors/cpp"],
            mod_name="cpp",
        ),
    ],
)
