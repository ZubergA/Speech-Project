"""Select the local Faster-Whisper inference device."""

import os
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path


DEVICE = os.getenv("WHISPER_DEVICE", "").strip().lower() or "cpu"
if DEVICE not in {"cpu", "cuda"}:
    raise ValueError("WHISPER_DEVICE must be cpu or cuda.")

COMPUTE_TYPE = "int8_float32" if DEVICE == "cuda" else "int8"

# Python and the native CUDA loader both need to see the wheel DLL directories.
_dll_handles = []
if DEVICE == "cuda" and os.name == "nt":
    libraries = (
        "nvidia-cublas-cu12",
        "nvidia-cudnn-cu12",
        "nvidia-cuda-runtime-cu12",
        "nvidia-cuda-nvrtc-cu12",
    )
    directories: set[Path] = set()
    for library in libraries:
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
    if dll_paths:
        os.environ["PATH"] = os.pathsep.join([*dll_paths, os.environ.get("PATH", "")])
        _dll_handles.extend(os.add_dll_directory(directory) for directory in dll_paths)
