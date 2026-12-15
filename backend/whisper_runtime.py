"""Select the local Faster-Whisper inference device and register CUDA DLL paths."""

from importlib.metadata import PackageNotFoundError, distribution
import os
from pathlib import Path
from typing import Any

DEVICE = os.getenv("WHISPER_DEVICE", "").strip().lower() or "cpu"
if DEVICE not in {"cpu", "cuda"}:
    raise ValueError("WHISPER_DEVICE must be cpu or cuda.")

COMPUTE_TYPE = "int8_float32" if DEVICE == "cuda" else "int8"

_CUDA_WHEEL_PACKAGES = (
    "nvidia-cublas-cu12",
    "nvidia-cudnn-cu12",
    "nvidia-cuda-runtime-cu12",
    "nvidia-cuda-nvrtc-cu12",
)


def _register_cuda_dll_directories() -> list[Any]:
    """Expose Windows NVIDIA CUDA wheel DLL directories to Python and the loader."""
    add_dll_directory = getattr(os, "add_dll_directory", None)
    if add_dll_directory is None:
        return []
    directories: set[Path] = set()
    for library in _CUDA_WHEEL_PACKAGES:
        try:
            package = distribution(library)
        except PackageNotFoundError:
            # System-installed CUDA libraries can already be on PATH.
            continue
        directories.update(
            Path(package.locate_file(file)).parent
            for file in package.files or ()
            if file.suffix.lower() == ".dll"
        )
    dll_paths = [str(directory) for directory in sorted(directories) if directory.is_dir()]
    if not dll_paths:
        return []
    os.environ["PATH"] = os.pathsep.join([*dll_paths, os.environ.get("PATH", "")])
    return [add_dll_directory(directory) for directory in dll_paths]


# Retain handles at module scope so Windows does not unregister the DLL directories.
_dll_handles: list[Any] = (
    _register_cuda_dll_directories() if DEVICE == "cuda" and os.name == "nt" else []
)
