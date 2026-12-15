"""Native low-latency streaming ASR adapters for EN, JA, and ID."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import threading
import time
from typing import Any, Literal, Optional

from huggingface_hub import snapshot_download
import moonshine_voice
import numpy as np
import sherpa_onnx

from models import CPU_THREADS, get_deepfilter

DEFAULT_STREAMING_ENGINE = "moonshine_small_en"
ENGINE_BY_LANGUAGE = {
    "en": "moonshine_small_en",
    "ja": "moonshine_tiny_ja",
    "id": "zipformer_id",
}
ENGINE_ALIASES = {
    "moonshine_small": "moonshine_small_en",
    "moonshine_medium": "moonshine_medium_en",
    "zipformer": "zipformer_en",
}
NATIVE_STREAMING_ENGINES = (
    "moonshine_small_en",
    "moonshine_medium_en",
    "moonshine_tiny_ja",
    "moonshine_small_ja",
    "zipformer_id",
    "zipformer_en",
)
WHISPER_ENGINES = ("whisper_tiny", "whisper_base", "whisper_small")
ALL_ENGINES = ("auto",) + NATIVE_STREAMING_ENGINES + WHISPER_ENGINES + tuple(ENGINE_ALIASES.keys())

MOONSHINE_UPDATE_INTERVAL = 0.18
MOONSHINE_OPTIONS = {
    "identify_speakers": "false",
    "return_audio_data": "false",
    "vad_threshold": "0.35",
    "vad_window_duration": "0.28",
}
_MOONSHINE_SPECS: dict[str, tuple[str, moonshine_voice.ModelArch]] = {
    "moonshine_small_en": ("en", moonshine_voice.ModelArch.SMALL_STREAMING),
    "moonshine_medium_en": ("en", moonshine_voice.ModelArch.MEDIUM_STREAMING),
    "moonshine_tiny_ja": ("ja", moonshine_voice.ModelArch.TINY_STREAMING),
    "moonshine_small_ja": ("ja", moonshine_voice.ModelArch.SMALL_STREAMING),
}

_SHERPA_CACHE = Path.home() / ".cache" / "livecaption" / "sherpa-onnx"
_ZIPFORMER_SPECS: dict[str, dict[str, Any]] = {
    "zipformer_en": {
        "dir": _SHERPA_CACHE / "sherpa-onnx-streaming-zipformer-en-2023-06-26",
        "repo": "csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26",
        "patterns": ["tokens.txt", "*int8.onnx", "decoder-epoch-99-avg-1-chunk-16-left-128.onnx"],
        "decoding_method": "greedy_search",
        "max_active_paths": 4,
        "rule2": 0.55,
        "is_indonesian": False,
    },
    "zipformer_id": {
        "dir": _SHERPA_CACHE / "sherpa-onnx-streaming-zipformer2-id",
        "repo": "spacewave/sherpa-onnx-streaming-zipformer2-id",
        "patterns": ["tokens.txt", "*.int8.onnx"],
        "decoding_method": "modified_beam_search",
        "max_active_paths": 4,
        "rule2": 1.5,
        "is_indonesian": True,
    },
}

_moonshine_lock = threading.Lock()
_moonshine_transcribers: dict[str, moonshine_voice.Transcriber] = {}
_zipformer_lock = threading.Lock()
_zipformer_recognizers: dict[str, sherpa_onnx.OnlineRecognizer] = {}


@dataclass
class StreamDelta:
    """Single incremental transcription update emitted by a streaming ASR engine."""

    kind: Literal["partial", "final"]
    line_id: int
    text: str
    decode_ms: float


def canonical_engine_name(engine: str) -> str:
    """Resolve legacy engine aliases to canonical engine identifiers."""
    return ENGINE_ALIASES.get(engine, engine)


def _get_moonshine_transcriber(variant: str) -> moonshine_voice.Transcriber:
    canonical = canonical_engine_name(variant)
    lang, arch = _MOONSHINE_SPECS[canonical]
    with _moonshine_lock:
        if canonical not in _moonshine_transcribers:
            model_path, resolved_arch = moonshine_voice.get_model_for_language(lang, arch)
            _moonshine_transcribers[canonical] = moonshine_voice.Transcriber(
                model_path=model_path,
                model_arch=resolved_arch,
                update_interval=MOONSHINE_UPDATE_INTERVAL,
                options=MOONSHINE_OPTIONS,
            )
        return _moonshine_transcribers[canonical]


def _pick_onnx(model_dir: Path, prefix: str) -> Path:
    int8_matches = sorted(model_dir.glob(f"{prefix}*.int8.onnx"))
    if int8_matches:
        return int8_matches[0]
    plain_matches = [
        p for p in sorted(model_dir.glob(f"{prefix}*.onnx")) if ".fp16." not in p.name
    ]
    if plain_matches:
        return plain_matches[0]
    raise FileNotFoundError(f"Missing {prefix}*.onnx inside {model_dir}")


def _ensure_zipformer_dir(spec: dict[str, Any]) -> Path:
    model_dir: Path = spec["dir"]
    if not (model_dir / "tokens.txt").is_file():
        model_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=spec["repo"],
            local_dir=str(model_dir),
            allow_patterns=spec["patterns"],
        )
    return model_dir


def _get_zipformer_recognizer(variant: str) -> sherpa_onnx.OnlineRecognizer:
    spec = _ZIPFORMER_SPECS[variant]
    with _zipformer_lock:
        if variant not in _zipformer_recognizers:
            model_dir = _ensure_zipformer_dir(spec)
            _zipformer_recognizers[variant] = sherpa_onnx.OnlineRecognizer.from_transducer(
                tokens=str(model_dir / "tokens.txt"),
                encoder=str(_pick_onnx(model_dir, "encoder-")),
                decoder=str(_pick_onnx(model_dir, "decoder-")),
                joiner=str(_pick_onnx(model_dir, "joiner-")),
                num_threads=CPU_THREADS,
                sample_rate=16000,
                feature_dim=80,
                enable_endpoint_detection=True,
                rule1_min_trailing_silence=2.4,
                rule2_min_trailing_silence=float(spec["rule2"]),
                rule3_min_utterance_length=20.0,
                decoding_method=spec["decoding_method"],
                max_active_paths=int(spec["max_active_paths"]),
            )
        return _zipformer_recognizers[variant]


class _MoonshineCollector(moonshine_voice.TranscriptEventListener):
    """Collects synchronous Moonshine stream callbacks during a feed/flush call."""

    def __init__(self) -> None:
        self.events: list[tuple[Literal["partial", "final"], int, str]] = []
        self.completed_ids: set[int] = set()
        self.active_text: dict[int, str] = {}

    def on_line_text_changed(self, event: Any) -> None:
        line = event.line
        text = (line.text or "").strip()
        self.active_text[line.line_id] = text
        if not line.is_complete:
            self.events.append(("partial", line.line_id, text))

    def on_line_completed(self, event: Any) -> None:
        line = event.line
        text = (line.text or "").strip()
        self.completed_ids.add(line.line_id)
        self.active_text.pop(line.line_id, None)
        if text:
            self.events.append(("final", line.line_id, text))

    def drain_events(self, decode_ms: float) -> list[StreamDelta]:
        out = [StreamDelta(kind=k, line_id=lid, text=t, decode_ms=decode_ms) for k, lid, t in self.events]
        self.events.clear()
        return out


class MoonshineStreamAdapter:
    """Thread-safe streaming adapter wrapping moonshine_voice.Stream."""

    def __init__(self, variant: str = DEFAULT_STREAMING_ENGINE) -> None:
        self.variant = canonical_engine_name(variant)
        self._transcriber = _get_moonshine_transcriber(self.variant)
        self._collector = _MoonshineCollector()
        self._stream = self._transcriber.create_stream(update_interval=MOONSHINE_UPDATE_INTERVAL)
        self._stream.add_listener(self._collector)
        self._stream.start()
        self._stopped = False

    def feed(self, audio_16k: np.ndarray) -> tuple[list[StreamDelta], float]:
        """Push 16 kHz mono float32 audio and collect any incremental deltas."""
        if audio_16k.size == 0 or self._stopped:
            return [], 0.0
        start = time.perf_counter()
        self._stream.add_audio(audio_16k.tolist(), 16000)
        decode_ms = round((time.perf_counter() - start) * 1000.0, 1)
        return self._collector.drain_events(decode_ms), decode_ms

    def flush(self) -> tuple[list[StreamDelta], float]:
        """Stop the stream and emit any pending line as finalized text."""
        if self._stopped:
            return [], 0.0
        start = time.perf_counter()
        self._stream.stop()
        self._stopped = True
        decode_ms = round((time.perf_counter() - start) * 1000.0, 1)
        deltas = self._collector.drain_events(decode_ms)
        for lid, txt in sorted(self._collector.active_text.items()):
            if txt and lid not in self._collector.completed_ids:
                deltas.append(StreamDelta(kind="final", line_id=lid, text=txt, decode_ms=decode_ms))
        self._collector.active_text.clear()
        return deltas, decode_ms

    def reset(self) -> None:
        """Close the current Moonshine stream and open a fresh one."""
        self.close()
        self._collector = _MoonshineCollector()
        self._stream = self._transcriber.create_stream(update_interval=MOONSHINE_UPDATE_INTERVAL)
        self._stream.add_listener(self._collector)
        self._stream.start()
        self._stopped = False

    def close(self) -> None:
        """Release the underlying Moonshine stream handle."""
        if getattr(self, "_stream", None) is not None:
            self._stream.close()
            self._stream = None


def _format_zipformer_text(raw_text: str, is_indonesian: bool = False) -> str:
    cleaned = " ".join(raw_text.strip().split())
    if not cleaned:
        return ""
    lowered = cleaned.lower()
    formatted = lowered[0].upper() + lowered[1:]
    if not is_indonesian:
        formatted = formatted.replace(" i ", " I ").replace(" i'", " I'")
    return formatted


class ZipformerStreamAdapter:
    """Streaming adapter wrapping sherpa-onnx OnlineRecognizer Zipformer."""

    def __init__(self, variant: str = "zipformer_en") -> None:
        self.variant = canonical_engine_name(variant)
        self._is_indonesian = bool(_ZIPFORMER_SPECS[self.variant]["is_indonesian"])
        self._rec = _get_zipformer_recognizer(self.variant)
        self._stream = self._rec.create_stream()
        self._line_id = 1
        self._last_text = ""

    def feed(self, audio_16k: np.ndarray) -> tuple[list[StreamDelta], float]:
        """Feed 16 kHz float32 audio into Zipformer and emit partial/final deltas."""
        if audio_16k.size == 0:
            return [], 0.0
        start = time.perf_counter()
        self._stream.accept_waveform(16000, np.ascontiguousarray(audio_16k, dtype=np.float32))
        while self._rec.is_ready(self._stream):
            self._rec.decode_stream(self._stream)
        text = _format_zipformer_text(self._rec.get_result(self._stream), self._is_indonesian)
        deltas: list[StreamDelta] = []
        decode_ms = round((time.perf_counter() - start) * 1000.0, 1)
        if self._rec.is_endpoint(self._stream):
            if text:
                deltas.append(StreamDelta(kind="final", line_id=self._line_id, text=text, decode_ms=decode_ms))
            self._rec.reset(self._stream)
            self._line_id += 1
            self._last_text = ""
        elif text != self._last_text:
            self._last_text = text
            deltas.append(StreamDelta(kind="partial", line_id=self._line_id, text=text, decode_ms=decode_ms))
        return deltas, decode_ms

    def flush(self) -> tuple[list[StreamDelta], float]:
        """Pad right-context tail, flush buffered frames, and recreate a clean stream."""
        start = time.perf_counter()
        tail_silence = np.zeros(int(16000 * 0.45), dtype=np.float32)
        self._stream.accept_waveform(16000, tail_silence)
        self._stream.input_finished()
        while self._rec.is_ready(self._stream):
            self._rec.decode_stream(self._stream)
        text = _format_zipformer_text(self._rec.get_result(self._stream), self._is_indonesian)
        decode_ms = round((time.perf_counter() - start) * 1000.0, 1)
        deltas = [StreamDelta(kind="final", line_id=self._line_id, text=text, decode_ms=decode_ms)] if text else []
        self._stream = self._rec.create_stream()
        self._line_id += 1
        self._last_text = ""
        return deltas, decode_ms

    def reset(self) -> None:
        """Reset Zipformer decoder state."""
        self._stream = self._rec.create_stream()
        self._line_id += 1
        self._last_text = ""

    def close(self) -> None:
        """Release stream reference."""
        self._last_text = ""


def create_stream_adapter(engine: str) -> MoonshineStreamAdapter | ZipformerStreamAdapter:
    """Instantiate a native streaming ASR adapter for the selected engine."""
    canonical = canonical_engine_name(engine)
    if canonical in _MOONSHINE_SPECS:
        return MoonshineStreamAdapter(canonical)
    if canonical in _ZIPFORMER_SPECS:
        return ZipformerStreamAdapter(canonical)
    raise ValueError(f"Unsupported native streaming engine '{engine}'.")


def preload_default_engine() -> None:
    """Concurrently warm up EN, JA, and ID native streaming engines and DFNet3."""
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [
            pool.submit(_get_moonshine_transcriber, "moonshine_small_en"),
            pool.submit(_get_moonshine_transcriber, "moonshine_tiny_ja"),
            pool.submit(_get_zipformer_recognizer, "zipformer_id"),
            pool.submit(get_deepfilter),
        ]
        for fut in futures:
            fut.result()


def get_loaded_streaming_engines() -> list[str]:
    """Return all native streaming engines currently cached in memory."""
    with _moonshine_lock:
        loaded = list(_moonshine_transcribers.keys())
    with _zipformer_lock:
        loaded.extend(_zipformer_recognizers.keys())
    return loaded


def is_default_streaming_loaded() -> bool:
    """Return True if EN, JA, and ID default native engines are loaded in memory."""
    loaded = set(get_loaded_streaming_engines())
    return set(ENGINE_BY_LANGUAGE.values()).issubset(loaded)
