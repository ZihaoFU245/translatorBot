"""Preload pip-installed CUDA/cuDNN shared libraries for CTranslate2 when available."""

from __future__ import annotations

import ctypes
import importlib.util
import os
import sys
from pathlib import Path

_LOADED = False
_DLL_HANDLES: list[object] = []


def ensure_cuda_libs() -> None:
    """Register nvidia-*-cu12 wheel library directories for CTranslate2 on Linux/Windows.

    No-op on macOS (which runs via Apple Accelerate on CPU) or CPU-only installs.
    """
    global _LOADED
    if _LOADED:
        return
    _LOADED = True

    if sys.platform == "linux":
        packages_and_patterns = (
            ("nvidia.cublas.lib", ("libcublasLt.so.12", "libcublas.so.12")),
            ("nvidia.cudnn.lib", ("libcudnn.so.9", "libcudnn_ops.so.9", "libcudnn_cnn.so.9")),
        )
        for pkg_name, lib_names in packages_and_patterns:
            spec = importlib.util.find_spec(pkg_name)
            if spec is None or not spec.submodule_search_locations:
                continue
            for location in spec.submodule_search_locations:
                lib_dir = Path(location)
                for lib_name in lib_names:
                    candidate = lib_dir / lib_name
                    if candidate.is_file():
                        try:
                            ctypes.CDLL(str(candidate), mode=ctypes.RTLD_GLOBAL)
                        except OSError:
                            pass
    elif sys.platform == "win32" and hasattr(os, "add_dll_directory"):
        for pkg_name in ("nvidia.cublas.bin", "nvidia.cudnn.bin"):
            spec = importlib.util.find_spec(pkg_name)
            if spec is None or not spec.submodule_search_locations:
                continue
            for location in spec.submodule_search_locations:
                if Path(location).is_dir():
                    try:
                        _DLL_HANDLES.append(os.add_dll_directory(location))
                    except OSError:
                        pass
