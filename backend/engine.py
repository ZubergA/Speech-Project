"""Whisper Base lokal lewat faster-whisper. Dipakai kalau terpasang; kalau tidak, browser yang mengenali suara."""

import os
import sys
import threading
import time
from pathlib import Path

CPU_THREADS = max(2, (os.cpu_count() or 4) // 2)
MODEL = "base"
_lock = threading.Lock()
_model = None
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


def load(size=MODEL, cpu=True):
    """Utamakan CPU lokal dengan INT8; gunakan CUDA hanya jika diminta eksplisit."""
    global _model, _info
    if size not in (None, "", MODEL):
        raise ValueError("Only Whisper Base is supported.")
    with _lock:
        target = "cuda" if (not cpu and ctranslate2.get_cuda_device_count()) else "cpu"
        if _model is not None and _info.get("device") == target:
            return _info
        _model, _info = None, {}
        if target == "cuda":
            try:
                model = WhisperModel(MODEL, device="cuda", compute_type="int8_float16")
                _warm_up(model)
                _model, _info = model, {"size": MODEL, "draft": MODEL, "device": "cuda"}
                return _info
            except (RuntimeError, ValueError, OSError) as error:
                print(f"GPU tidak bisa dipakai, pindah ke CPU: {error}", flush=True)
        model = WhisperModel(MODEL, device="cpu", compute_type="int8", cpu_threads=CPU_THREADS)
        _warm_up(model)
        _model = model
        _info = {"size": MODEL, "draft": MODEL, "device": "cpu", "threads": CPU_THREADS}
        return _info


def transcribe(pcm, language, final, size=None, device=None):
    if size and size != MODEL:
        raise ValueError("Only Whisper Base is supported.")
    audio = np.frombuffer(pcm, dtype="<f4")
    with _lock:
        if _model is None or (device and device != _info["device"]):
            raise RuntimeError("Model belum dimuat.")
        started = time.perf_counter()
        segments, info = _model.transcribe(
            audio,
            language=None if language in (None, "", "auto") else language,
            beam_size=5 if final else 1,
            temperature=(0.0, 0.2, 0.4) if final else 0.0,
            without_timestamps=True,
            condition_on_previous_text=False,
        )
        text = " ".join(segment.text.strip() for segment in segments)
    return {"text": text, "ms": round((time.perf_counter() - started) * 1000), "language": getattr(info, "language", None)}
