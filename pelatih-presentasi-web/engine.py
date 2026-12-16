"""Whisper lokal lewat faster-whisper. Dipakai kalau terpasang; kalau tidak, browser yang mengenali suara."""

import os
import sys
import threading
import time
from pathlib import Path

CPU_THREADS = max(2, (os.cpu_count() or 4) // 2)
SIZES = ("base", "small")
_lock = threading.Lock()
_models = {}  # "draft" untuk teks sementara, "final" untuk teks akhir
_info = {}


def _add_nvidia_libraries():
    """Windows perlu diberi tahu letak DLL CUDA dari paket pip."""
    if os.name != "nt":
        return
    for folder in Path(sys.prefix, "Lib", "site-packages", "nvidia").glob("*/bin"):
        os.add_dll_directory(str(folder))
        os.environ["PATH"] = f"{folder}{os.pathsep}{os.environ['PATH']}"


_add_nvidia_libraries()
try:
    import ctranslate2
    import numpy as np
    from faster_whisper import WhisperModel

    AVAILABLE = True
except ImportError:
    AVAILABLE = False


def _warm_up(model):
    noise = np.random.default_rng(0).normal(0, 0.01, 16000).astype(np.float32)
    list(model.transcribe(noise, language="en", beam_size=1, max_new_tokens=4)[0])


def load(size, cpu=False):
    """Coba GPU NVIDIA dulu, lalu CPU."""
    global _models, _info
    if size not in SIZES:
        raise ValueError("Ukuran model tidak dikenal.")
    with _lock:
        if _info.get("size") == size and (not cpu or _info["device"] == "cpu"):
            return _info
        _models, _info = {}, {}
        if not cpu and ctranslate2.get_cuda_device_count():
            try:
                model = WhisperModel(size, device="cuda", compute_type="int8_float16")
                _warm_up(model)
                _models, _info = (
                    {"draft": model, "final": model},
                    {"size": size, "draft": size, "device": "cuda"},
                )
                return _info
            except (RuntimeError, ValueError, OSError) as error:
                print(f"GPU tidak bisa dipakai, pindah ke CPU: {error}", flush=True)
        # Di CPU, Small butuh lebih dari satu detik. Base mengisi teks sementara supaya tetap terasa langsung.
        loaded = {}
        for name in {"base", size}:
            loaded[name] = WhisperModel(name, device="cpu", compute_type="int8", cpu_threads=CPU_THREADS)
            _warm_up(loaded[name])
        _models, _info = (
            {"draft": loaded["base"], "final": loaded[size]},
            {"size": size, "draft": "base", "device": "cpu", "threads": CPU_THREADS},
        )
        return _info


def transcribe(pcm, language, final, size=None, device=None):
    audio = np.frombuffer(pcm, dtype="<f4")
    with _lock:
        if not _models or (size and size != _info["size"]) or (device and device != _info["device"]):
            raise RuntimeError("Model belum dimuat.")
        started = time.perf_counter()
        segments, _ = _models["final" if final else "draft"].transcribe(
            audio,
            language=language,
            beam_size=5 if final else 1,
            temperature=(0.0, 0.2, 0.4) if final else 0.0,
            without_timestamps=True,
            condition_on_previous_text=False,
        )
        text = " ".join(segment.text.strip() for segment in segments)
    return {"text": text, "ms": round((time.perf_counter() - started) * 1000)}
