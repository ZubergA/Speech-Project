"""Model loading, DeepFilterNet3 denoising, Silero VAD, and Faster-Whisper inference."""

import os
import threading
import time
from typing import Any, Optional

import numpy as np
import torch
from df.enhance import enhance, init_df
from faster_whisper import WhisperModel
from silero_vad import load_silero_vad

from whisper_runtime import COMPUTE_TYPE, DEVICE

VALID_MODEL_SIZES = ["tiny", "base", "small", "medium", "large-v3"]
DEFAULT_LIVE_MODEL = "base"
DEFAULT_EVAL_MODEL = "base"
CPU_THREADS = min(4, os.cpu_count() or 4)

_whisper_lock = threading.Lock()
_whisper_models: dict[str, WhisperModel] = {}

_df_init_lock = threading.Lock()
_df_run_lock = threading.Lock()
_df_bundle: Optional[tuple[Any, Any]] = None


class SileroVADDetector:
    """Per-session streaming Silero VAD wrapper operating on 512-sample 16 kHz chunks."""

    def __init__(self) -> None:
        self._model = load_silero_vad(onnx=True)
        self._model.reset_states()

    def prob(self, chunk_512_16k: np.ndarray) -> float:
        """Return speech probability in [0, 1] for a 512-sample 16 kHz float32 chunk."""
        if chunk_512_16k.size != 512:
            raise ValueError(f"Silero VAD expects 512 samples at 16 kHz, got {chunk_512_16k.size}.")
        tensor = torch.from_numpy(np.ascontiguousarray(chunk_512_16k, dtype=np.float32))
        return float(self._model(tensor, 16000).item())

    def reset(self) -> None:
        """Reset internal RNN/LSTM state between utterances."""
        self._model.reset_states()


def create_vad_detector() -> SileroVADDetector:
    """Create an isolated Silero VAD ONNX detector for one streaming session."""
    return SileroVADDetector()


def get_whisper_model(size: str) -> WhisperModel:
    """Validate and lazily load a cached Faster-Whisper model for the active device."""
    if size not in VALID_MODEL_SIZES:
        raise ValueError(
            f"Invalid model_size '{size}'. Valid options: {', '.join(VALID_MODEL_SIZES)}."
        )
    with _whisper_lock:
        if size not in _whisper_models:
            kwargs: dict[str, Any] = {"device": DEVICE, "compute_type": COMPUTE_TYPE}
            if DEVICE == "cpu":
                kwargs["cpu_threads"] = CPU_THREADS
            _whisper_models[size] = WhisperModel(size, **kwargs)
        return _whisper_models[size]


def get_loaded_whisper_sizes() -> list[str]:
    """Return currently cached Whisper model size identifiers."""
    with _whisper_lock:
        return list(_whisper_models.keys())


def get_deepfilter() -> tuple[Any, Any]:
    """Lazily initialize and cache the DeepFilterNet3 model and DF state."""
    global _df_bundle
    with _df_init_lock:
        if _df_bundle is None:
            df_model, df_state, *_ = init_df(default_model="DeepFilterNet3")
            _df_bundle = (df_model, df_state)
        return _df_bundle


def is_deepfilter_loaded() -> bool:
    """Return True if DeepFilterNet3 has been initialized in memory."""
    return _df_bundle is not None


def denoise_48k(
    audio_48k: np.ndarray, atten_lim_db: Optional[float] = None
) -> tuple[np.ndarray, float]:
    """Run DeepFilterNet3 on a 48 kHz mono float32 array and return (clean_48k, ms)."""
    if audio_48k.size == 0:
        return audio_48k.copy(), 0.0
    df_model, df_state = get_deepfilter()
    audio_tensor = torch.from_numpy(np.ascontiguousarray(audio_48k, dtype=np.float32)).unsqueeze(0)
    with _df_run_lock:
        start = time.perf_counter()
        clean_48k = enhance(df_model, df_state, audio_tensor, atten_lim_db=atten_lim_db)
        denoise_ms = round((time.perf_counter() - start) * 1000.0, 1)
    clean_np = clean_48k.detach().squeeze(0).cpu().numpy().astype(np.float32, copy=False)
    return clean_np, denoise_ms


def _empty_transcript(transcribe_ms: float) -> dict[str, Any]:
    return {
        "text": "",
        "language": None,
        "language_probability": 0.0,
        "segments": [],
        "transcribe_ms": transcribe_ms,
        "avg_logprob": None,
        "avg_no_speech_prob": None,
        "avg_compression_ratio": None,
        "word_count": 0,
    }


def transcribe_audio(
    model: WhisperModel,
    audio_16k: np.ndarray,
    language: Optional[str],
    streaming: bool = False,
) -> dict[str, Any]:
    """Run Faster-Whisper on 16 kHz mono float32 audio and measure timing."""
    if audio_16k.size == 0:
        return _empty_transcript(0.0)
    start = time.perf_counter()
    segments_iter, info = model.transcribe(
        audio_16k,
        language=language or None,
        beam_size=1 if streaming else 5,
        condition_on_previous_text=False,
        no_speech_threshold=0.6,
        without_timestamps=streaming,
    )
    segments, text_parts, logprobs, no_speech_probs, comp_ratios = [], [], [], [], []
    for seg in segments_iter:
        seg_text = seg.text.strip()
        avg_lp = float(getattr(seg, "avg_logprob", 0.0))
        no_sp = float(getattr(seg, "no_speech_prob", 0.0))
        comp_r = float(getattr(seg, "compression_ratio", 0.0))
        if comp_r > 2.4 or no_sp > 0.85:
            continue
        logprobs.append(avg_lp)
        no_speech_probs.append(no_sp)
        comp_ratios.append(comp_r)
        segments.append({
            "start": round(float(seg.start), 2),
            "end": round(float(seg.end), 2),
            "text": seg_text,
            "avg_logprob": round(avg_lp, 4),
            "no_speech_prob": round(no_sp, 4),
            "compression_ratio": round(comp_r, 3),
        })
        if seg_text:
            text_parts.append(seg_text)
    transcribe_ms = round((time.perf_counter() - start) * 1000.0, 1)
    full_text = " ".join(text_parts).strip()
    return {
        "text": full_text,
        "language": getattr(info, "language", None),
        "language_probability": round(float(getattr(info, "language_probability", 0.0)), 4),
        "segments": segments,
        "transcribe_ms": transcribe_ms,
        "avg_logprob": round(sum(logprobs) / len(logprobs), 4) if logprobs else None,
        "avg_no_speech_prob": round(sum(no_speech_probs) / len(no_speech_probs), 4) if no_speech_probs else None,
        "avg_compression_ratio": round(sum(comp_ratios) / len(comp_ratios), 3) if comp_ratios else None,
        "word_count": len(full_text.split()) if full_text else 0,
    }
