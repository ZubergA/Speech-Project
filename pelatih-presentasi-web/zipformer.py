"""Streaming Zipformer. Silero di browser menentukan batas ujaran."""

import threading
import time
from dataclasses import dataclass
from uuid import UUID

try:
    import numpy as np
    import sherpa_onnx
    from huggingface_hub import hf_hub_download
except (ImportError, OSError):
    AVAILABLE = False
else:
    AVAILABLE = True

MODELS = {
    "id": (
        "spacewave/sherpa-onnx-streaming-zipformer2-id",
        "4e5a13cbe3e9cd4e3775447d86178ef51759096f",
        "iter-100000-avg-15-chunk-32-left-256",
    ),
    "en": (
        "csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26",
        "672fbf1b30579d6585301139bb363f42a0ad4a24",
        "epoch-99-avg-1-chunk-16-left-128",
    ),
}
RATE = 16000


@dataclass
class Segment:
    language: str
    stream: object
    offset: int
    updated: float


_lock = threading.Lock()
_models = {}
_segments: dict[UUID, Segment] = {}


def _recognizer(language: str, threads: int):
    repo, revision, suffix = MODELS[language]

    def download(name: str) -> str:
        return hf_hub_download(repo, name, revision=revision)

    paths = {part: download(f"{part}-{suffix}.int8.onnx") for part in ("encoder", "decoder", "joiner")}
    return sherpa_onnx.OnlineRecognizer.from_transducer(
        **paths,
        tokens=download("tokens.txt"),
        num_threads=threads,
        enable_endpoint_detection=False,
        decoding_method="modified_beam_search" if language == "id" else "greedy_search",
        max_active_paths=4,
    )


def load(language: str, threads: int) -> dict:
    if not AVAILABLE:
        raise RuntimeError("Install sherpa-onnx to run Zipformer.")
    if language not in MODELS:
        raise ValueError("Unknown Zipformer language.")
    with _lock:
        if language not in _models:
            model = _recognizer(language, threads)
            _decode(model, model.create_stream(), np.zeros(RATE, dtype=np.float32), True)
            _models[language] = model
    return {"device": "cpu", "threads": threads, "checkpoint": MODELS[language][0]}


def _decode(model, stream, audio, final: bool) -> str:
    if audio.size:
        stream.accept_waveform(RATE, audio)
    if final:
        # Flush the encoder's right context even when Stop cuts off the last word.
        stream.accept_waveform(RATE, np.zeros(RATE * 4 // 5, dtype=np.float32))
        stream.input_finished()
    while model.is_ready(stream):
        model.decode_stream(stream)
    return " ".join(model.get_result(stream).split()).capitalize()


def cancel(session: str) -> dict:
    with _lock:
        _segments.pop(UUID(session), None)
    return {}


def feed(session: str, language: str, offset: int, pcm: bytes, final: bool) -> dict:
    key = UUID(session)
    audio = np.frombuffer(pcm, dtype="<f4")
    if offset < 0 or offset + audio.size > RATE * 13 or not np.isfinite(audio).all():
        raise ValueError("Invalid segment audio.")
    with _lock:
        now = time.monotonic()
        for stale in [k for k, seg in _segments.items() if now - seg.updated > 1800]:
            del _segments[stale]
        model = _models.get(language)
        if model is None:
            raise RuntimeError("Load Zipformer first.")
        seg = _segments.get(key)
        if seg is None:
            if offset or not audio.size or len(_segments) >= 16:
                raise ValueError("Missing or expired stream, or too many streams.")
            seg = Segment(language, model.create_stream(), 0, now)
        if seg.language != language or seg.offset != offset:
            raise ValueError("Unexpected stream language or offset.")
        _segments.pop(key, None)
        text = _decode(model, seg.stream, audio, final)
        if not final:
            seg.offset += audio.size
            seg.updated = now
            _segments[key] = seg
    return {"text": text}
