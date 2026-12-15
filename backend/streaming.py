"""Real-time VAD + native streaming ASR & Faster-Whisper session orchestrator."""

import asyncio
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
import time
from typing import Any, Awaitable, Callable, Optional

import numpy as np

from audio_utils import (
    StreamingDenoiser,
    dc_block_and_soft_gain,
    pcm16_bytes_to_float32,
    resample_audio,
)
from metrics import LatencyStats, longest_common_word_prefix
from models import (
    DEFAULT_LIVE_MODEL,
    VALID_MODEL_SIZES,
    create_vad_detector,
    denoise_48k,
    get_deepfilter,
    get_whisper_model,
    transcribe_audio,
)
from streaming_asr import (
    ALL_ENGINES,
    DEFAULT_STREAMING_ENGINE,
    ENGINE_BY_LANGUAGE,
    NATIVE_STREAMING_ENGINES,
    WHISPER_ENGINES,
    StreamDelta,
    ZipformerStreamAdapter,
    canonical_engine_name,
    create_stream_adapter,
    preload_default_engine,
)

VALID_DENOISE_MODES = ("adaptive", "always", "off")
SAMPLE_RATE_48K = 48000
SAMPLE_RATE_16K = 16000
VAD_FRAME_SAMPLES = 512
NATIVE_HOP_SAMPLES = 4096
PRE_ROLL_SECONDS = 0.32
OVERLAP_SECONDS = 0.40


@dataclass
class StreamConfig:
    """Mutable configuration for a live caption WebSocket session."""

    sample_rate: int = SAMPLE_RATE_48K
    engine: str = "auto"
    model_size: str = DEFAULT_LIVE_MODEL
    language: str = "en"
    denoise_mode: str = "adaptive"
    snr_threshold_db: float = 12.0
    vad_threshold: float = 0.45
    silence_ms: int = 500
    partial_interval_ms: int = 650
    max_utterance_s: float = 12.0

    def resolved_engine(self) -> str:
        """Select native streaming for EN/JA/ID or Faster-Whisper for multilingual/fallback."""
        canonical = canonical_engine_name(self.engine)
        if canonical == "auto":
            return ENGINE_BY_LANGUAGE.get(self.language, "whisper_base")
        if canonical in WHISPER_ENGINES:
            return canonical
        if self.language not in ENGINE_BY_LANGUAGE:
            return "whisper_base"
        expected_suffix = f"_{self.language}"
        if not canonical.endswith(expected_suffix):
            return ENGINE_BY_LANGUAGE[self.language]
        return canonical

    def whisper_size(self) -> str:
        """Return Faster-Whisper model size for the active configuration."""
        eng = self.resolved_engine()
        if eng.startswith("whisper_"):
            return eng.split("_", 1)[1]
        return self.model_size

    def update(self, data: dict[str, Any]) -> None:
        """Apply validated config fields from a client JSON message."""
        if data.get("sample_rate"):
            sr = int(data["sample_rate"])
            if 8000 <= sr <= 96000:
                self.sample_rate = sr
        if data.get("engine") in ALL_ENGINES:
            self.engine = str(data["engine"])
        elif data.get("model_size") in VALID_MODEL_SIZES:
            self.model_size = str(data["model_size"])
            candidate = f"whisper_{self.model_size}"
            if candidate in ALL_ENGINES:
                self.engine = candidate
        if "language" in data:
            self.language = str(data["language"] or "").strip()
        if data.get("denoise_mode") in VALID_DENOISE_MODES:
            self.denoise_mode = str(data["denoise_mode"])
        if "snr_threshold_db" in data:
            self.snr_threshold_db = float(data["snr_threshold_db"])


class NoiseFloorTracker:
    """Rolling EMA tracker for background noise floor, speech level, and live SNR."""

    def __init__(self) -> None:
        self._recent_db: deque[float] = deque(maxlen=150)
        self._noise_ema_db: Optional[float] = None
        self._speech_ema_db: Optional[float] = None
        self.last_level_db: float = -60.0

    def reset(self) -> None:
        """Reset noise and speech statistics for a new streaming session."""
        self._recent_db.clear()
        self._noise_ema_db = None
        self._speech_ema_db = None
        self.last_level_db = -60.0

    def observe(self, chunk_48k: np.ndarray, vad_state: str) -> None:
        """Update RMS, noise floor, and speech level estimates from a 48 kHz chunk."""
        if chunk_48k.size == 0:
            return
        rms = float(np.sqrt(np.mean(chunk_48k**2))) + 1e-12
        level_db = max(-75.0, float(20.0 * np.log10(rms)))
        self.last_level_db = level_db
        self._recent_db.append(level_db)
        if vad_state == "noise":
            alpha = 0.25 if (self._noise_ema_db is None or level_db > self._noise_ema_db) else 0.08
            self._noise_ema_db = (
                level_db if self._noise_ema_db is None else ((1.0 - alpha) * self._noise_ema_db + alpha * level_db)
            )
        elif vad_state == "speech":
            self._speech_ema_db = (
                level_db if self._speech_ema_db is None else (0.85 * self._speech_ema_db + 0.15 * level_db)
            )

    def noise_floor_db(self) -> float:
        """Return current noise floor estimate in dBFS."""
        if self._noise_ema_db is not None:
            return round(self._noise_ema_db, 2)
        if self._recent_db:
            return round(float(np.percentile(list(self._recent_db), 15)), 2)
        return -60.0

    def snr_db(self) -> float:
        """Return current estimated SNR (dB) based on active speech vs. noise floor."""
        noise = self.noise_floor_db()
        if self._speech_ema_db is not None:
            speech = self._speech_ema_db
        elif self._recent_db:
            speech = float(np.percentile(list(self._recent_db), 90))
        else:
            speech = noise
        return round(max(0.0, speech - noise), 2)


def _run_whisper_sync(
    audio_48k: np.ndarray,
    model_size: str,
    language: Optional[str],
    use_df: bool,
    streaming: bool,
) -> dict[str, Any]:
    """Synchronously run optional DeepFilterNet3 denoising + Faster-Whisper on CPU."""
    processed_48k, denoise_ms = denoise_48k(audio_48k, atten_lim_db=18.0) if use_df else (audio_48k, 0.0)
    audio_16k = resample_audio(processed_48k, SAMPLE_RATE_48K, SAMPLE_RATE_16K)
    out = transcribe_audio(get_whisper_model(model_size), audio_16k, language or None, streaming=streaming)
    out["denoise_ms"] = denoise_ms
    out["total_ms"] = round(denoise_ms + out["transcribe_ms"], 1)
    duration_s = len(audio_48k) / float(SAMPLE_RATE_48K)
    out["audio_duration_s"] = round(duration_s, 2)
    out["rtf"] = round((out["total_ms"] / 1000.0) / duration_s, 3) if duration_s > 0 else None
    out["df_applied"] = use_df
    return out


class StreamingSession:
    """Manages audio buffering, Silero VAD, adaptive DFNet3, and live ASR engines."""

    def __init__(self, emit_fn: Callable[[dict[str, Any]], Awaitable[None]]) -> None:
        self.config = StreamConfig()
        self._emit = emit_fn
        self._vad = create_vad_detector()
        self._noise_tracker = NoiseFloorTracker()
        self._denoiser = StreamingDenoiser(sample_rate=SAMPLE_RATE_48K, context_ms=200, atten_lim_db=18.0)
        self.stats = LatencyStats()
        self._executor = ThreadPoolExecutor(max_workers=1)

        self._adapter: Any = None
        self._adapter_engine: Optional[str] = None
        self._hop_queue: asyncio.Queue[Optional[tuple[np.ndarray, float, bool, bool, bool]]] = asyncio.Queue()
        self._consumer_task: Optional[asyncio.Task[None]] = None
        self._native_hop_buf = np.zeros(0, dtype=np.float32)
        self._vad_silence_flush_pending = False

        self._pre_roll_chunks: deque[np.ndarray] = deque()
        self._pre_roll_samples = 0
        self._pending_16k = np.zeros(0, dtype=np.float32)

        self._is_speaking = False
        self._speech_streak = 0
        self._silence_ms_acc = 0.0
        self._utterance_id = 0
        self._utt_chunks_48k: list[np.ndarray] = []
        self._utt_samples_48k = 0
        self._speech_onset_ts = 0.0
        self._last_partial_launch_ts = 0.0
        self._last_telemetry_ts = 0.0
        self._last_vad_prob = 0.0
        self._prev_hyp = ""
        self._first_partial_ms: Optional[float] = None
        self._last_effective_snr_db: Optional[float] = None

        self._native_speech_onset_ts: Optional[float] = None
        self._native_silence_onset_ts: Optional[float] = None
        self._line_audio_samples = 0
        self._line_df_applied = False
        self._last_denoise_ms = 0.0

        self._partial_task: Optional[asyncio.Task[None]] = None
        self._pending_final_tasks: set[asyncio.Task[None]] = set()
        self._closed = False

    def _should_use_df(self, snr_db: float) -> bool:
        if self.config.denoise_mode == "always":
            return True
        if self.config.denoise_mode == "off":
            return False
        return snr_db < self.config.snr_threshold_db

    async def prepare_models(self) -> None:
        """Warm up the selected ASR engine (and DFNet3 if enabled) off the event loop."""
        active = self.config.resolved_engine()
        await self._emit({
            "type": "status",
            "state": "loading",
            "message": f"Preparing {active}...",
            "engine": active,
            "denoise_mode": self.config.denoise_mode,
        })
        loop = asyncio.get_running_loop()
        if active in NATIVE_STREAMING_ENGINES:
            if self._adapter is None or self._adapter_engine != active:
                if self._adapter is not None:
                    await loop.run_in_executor(self._executor, self._adapter.close)
                self._adapter = await loop.run_in_executor(self._executor, create_stream_adapter, active)
                self._adapter_engine = active
            if self._consumer_task is None or self._consumer_task.done():
                self._hop_queue = asyncio.Queue()
                self._consumer_task = asyncio.create_task(self._native_consumer_loop())
        else:
            if self._adapter is not None:
                await self._stop_native_consumer(flush=False)
                await loop.run_in_executor(self._executor, self._adapter.close)
                self._adapter = None
                self._adapter_engine = None
            await loop.run_in_executor(self._executor, get_whisper_model, self.config.whisper_size())
        if self.config.denoise_mode in ("always", "adaptive"):
            await loop.run_in_executor(self._executor, get_deepfilter)
        await self._emit({
            "type": "status",
            "state": "ready",
            "message": f"Ready ({active}). Listening...",
            "engine": active,
            "denoise_mode": self.config.denoise_mode,
        })

    def _feed_vad_frames(self, now: float, native_mode: bool) -> str:
        saw_speech = False
        all_noise = True
        low_thresh = max(0.25, self.config.vad_threshold - 0.15)
        offset = 0
        frames_checked = 0
        while offset + VAD_FRAME_SAMPLES <= self._pending_16k.size:
            prob = self._vad.prob(self._pending_16k[offset : offset + VAD_FRAME_SAMPLES])
            offset += VAD_FRAME_SAMPLES
            frames_checked += 1
            self._last_vad_prob = prob
            if prob >= self.config.vad_threshold:
                saw_speech, all_noise = True, False
                self._speech_streak += 1
                self._silence_ms_acc = 0.0
                if native_mode:
                    self._native_silence_onset_ts = None
                    self._vad_silence_flush_pending = False
                    if not self._is_speaking and (self._speech_streak >= 2 or prob >= 0.7):
                        self._is_speaking = True
                        if self._native_speech_onset_ts is None:
                            self._native_speech_onset_ts = now
                elif not self._is_speaking and (self._speech_streak >= 2 or prob >= 0.7):
                    self._begin_utterance(now)
            elif prob < low_thresh:
                self._speech_streak = 0
                if self._is_speaking:
                    self._silence_ms_acc += (VAD_FRAME_SAMPLES / float(SAMPLE_RATE_16K)) * 1000.0
                    if native_mode:
                        if self._native_silence_onset_ts is None:
                            self._native_silence_onset_ts = now
                        if self._silence_ms_acc >= self.config.silence_ms:
                            self._is_speaking = False
                            self._vad_silence_flush_pending = True
            else:
                all_noise = False
        self._pending_16k = self._pending_16k[offset:].copy()
        if saw_speech:
            return "speech"
        if frames_checked > 0 and all_noise:
            return "noise"
        return "uncertain"

    async def _emit_native_delta(
        self,
        delta: StreamDelta,
        snr_db: float,
        denoise_ms: float,
        hop_s: float,
        flush_ts: Optional[float],
    ) -> None:
        if not delta.text:
            return
        active_eng = self.config.resolved_engine()
        total_ms = round(denoise_ms + delta.decode_ms, 1)
        if delta.kind == "partial":
            if self._native_speech_onset_ts is None:
                self._native_speech_onset_ts = time.perf_counter()
            if self._first_partial_ms is None:
                self._first_partial_ms = round(
                    max(0.0, (time.perf_counter() - self._native_speech_onset_ts) * 1000.0), 1
                )
            confirmed, provisional = longest_common_word_prefix(self._prev_hyp, delta.text)
            self._prev_hyp = delta.text
            self.stats.record_partial(total_ms, denoise_ms)
            rtf = round((total_ms / 1000.0) / max(0.085, hop_s), 3)
            await self._emit({
                "type": "partial",
                "utterance_id": delta.line_id,
                "engine": active_eng,
                "confirmed_text": confirmed,
                "partial_text": provisional,
                "full_text": delta.text,
                "language": self.config.language or "en",
                "df_applied": self._line_df_applied,
                "snr_db": snr_db,
                "denoise_ms": denoise_ms,
                "transcribe_ms": delta.decode_ms,
                "total_ms": total_ms,
                "first_partial_ms": self._first_partial_ms,
                "rtf": rtf,
                "audio_duration_s": round(self._line_audio_samples / float(SAMPLE_RATE_48K), 2),
            })
            return

        if flush_ts is not None:
            end_ms = round((time.perf_counter() - flush_ts) * 1000.0, 1)
        elif self._native_silence_onset_ts is not None:
            end_ms = max(delta.decode_ms, round((time.perf_counter() - self._native_silence_onset_ts) * 1000.0, 1))
        else:
            end_ms = delta.decode_ms
        dur_s = round(max(0.2, self._line_audio_samples / float(SAMPLE_RATE_48K)), 2)
        rtf = round((total_ms / 1000.0) / dur_s, 3)
        self.stats.record_utterance(
            first_partial_ms=self._first_partial_ms,
            endpoint_to_final_ms=end_ms,
            denoise_ms=denoise_ms,
            rtf=rtf,
            df_applied=self._line_df_applied,
        )
        await self._emit({
            "type": "final",
            "utterance_id": delta.line_id,
            "engine": active_eng,
            "text": delta.text,
            "timestamp_iso": datetime.now(timezone.utc).isoformat(),
            "language": self.config.language or "en",
            "df_applied": self._line_df_applied,
            "snr_db": snr_db,
            "denoise_ms": denoise_ms,
            "transcribe_ms": delta.decode_ms,
            "total_ms": total_ms,
            "first_partial_ms": self._first_partial_ms,
            "endpoint_to_final_ms": end_ms,
            "rtf": rtf,
            "audio_duration_s": dur_s,
            "stats": self.stats.summary(),
        })
        self._reset_native_line_state()

    def _reset_native_line_state(self) -> None:
        self._prev_hyp = ""
        self._first_partial_ms = None
        self._native_speech_onset_ts = None
        self._native_silence_onset_ts = None
        self._line_audio_samples = 0
        self._line_df_applied = False

    def _process_native_hop_sync(
        self, hop_48k: np.ndarray, use_df: bool, vad_flush: bool
    ) -> tuple[list[StreamDelta], float]:
        if self._adapter is None:
            return [], 0.0
        if use_df:
            proc_48k, denoise_ms = self._denoiser.process_chunk(hop_48k)
        else:
            proc_48k, denoise_ms = hop_48k, 0.0
        hop_16k = resample_audio(proc_48k, SAMPLE_RATE_48K, SAMPLE_RATE_16K)
        deltas, _ = self._adapter.feed(hop_16k)
        if vad_flush and isinstance(self._adapter, ZipformerStreamAdapter):
            if not any(d.kind == "final" for d in deltas):
                flush_deltas, _ = self._adapter.flush()
                deltas.extend(flush_deltas)
        return deltas, denoise_ms

    async def _native_consumer_loop(self) -> None:
        loop = asyncio.get_running_loop()
        while not self._closed:
            first = await self._hop_queue.get()
            if first is None:
                break
            hops, snr_db, use_df, any_speech, vad_flush = (
                [first[0]],
                first[1],
                first[2],
                first[3],
                first[4],
            )
            stop_after = False
            while not self._hop_queue.empty():
                nxt = self._hop_queue.get_nowait()
                if nxt is None:
                    stop_after = True
                    break
                hops.append(nxt[0])
                snr_db = nxt[1]
                use_df = use_df or nxt[2]
                any_speech = any_speech or nxt[3]
                vad_flush = vad_flush or nxt[4]
            merged = np.concatenate(hops) if len(hops) > 1 else hops[0]
            if any_speech or self._prev_hyp:
                self._line_audio_samples += merged.size
            if use_df and (any_speech or self._prev_hyp):
                self._line_df_applied = True
            deltas, denoise_ms = await loop.run_in_executor(
                self._executor, self._process_native_hop_sync, merged, use_df, vad_flush
            )
            self._last_denoise_ms = denoise_ms
            hop_s = merged.size / float(SAMPLE_RATE_48K)
            for delta in deltas:
                await self._emit_native_delta(delta, snr_db, denoise_ms, hop_s, None)
            if stop_after:
                break

    async def _stop_native_consumer(self, flush: bool) -> None:
        if self._consumer_task is not None and not self._consumer_task.done():
            await self._hop_queue.put(None)
            await asyncio.gather(self._consumer_task, return_exceptions=True)
        self._consumer_task = None
        if flush and self._adapter is not None:
            flush_ts = time.perf_counter()
            loop = asyncio.get_running_loop()
            deltas, _ = await loop.run_in_executor(self._executor, self._adapter.flush)
            snr_db = self._noise_tracker.snr_db()
            for delta in deltas:
                await self._emit_native_delta(delta, snr_db, self._last_denoise_ms, 0.2, flush_ts)

    def _push_pre_roll(self, chunk_48k: np.ndarray) -> None:
        max_samples = int(PRE_ROLL_SECONDS * SAMPLE_RATE_48K)
        self._pre_roll_chunks.append(chunk_48k)
        self._pre_roll_samples += chunk_48k.size
        while self._pre_roll_samples > max_samples and self._pre_roll_chunks:
            self._pre_roll_samples -= self._pre_roll_chunks.popleft().size

    def _begin_utterance(self, now: float) -> None:
        self._is_speaking = True
        self._silence_ms_acc = 0.0
        self._utterance_id += 1
        self._utt_chunks_48k = list(self._pre_roll_chunks)
        self._utt_samples_48k = self._pre_roll_samples
        self._pre_roll_chunks.clear()
        self._pre_roll_samples = 0
        self._speech_onset_ts = now
        self._last_partial_launch_ts = now
        self._prev_hyp = ""
        self._first_partial_ms = None

    def _take_utterance_audio(self, keep_overlap: bool = False) -> tuple[int, np.ndarray, Optional[float]]:
        utt_id = self._utterance_id
        audio = np.concatenate(self._utt_chunks_48k) if self._utt_chunks_48k else np.zeros(0, dtype=np.float32)
        first_partial = self._first_partial_ms
        overlap_len = int(OVERLAP_SECONDS * SAMPLE_RATE_48K)
        if keep_overlap and audio.size > overlap_len:
            tail = audio[-overlap_len:].copy()
            self._utterance_id += 1
            self._utt_chunks_48k, self._utt_samples_48k = [tail], tail.size
            self._speech_onset_ts = self._last_partial_launch_ts = time.perf_counter()
        else:
            self._is_speaking, self._speech_streak = False, 0
            self._utt_chunks_48k, self._utt_samples_48k = [], 0
            self._vad.reset()
        self._silence_ms_acc = 0.0
        self._prev_hyp = ""
        self._first_partial_ms = None
        self._last_effective_snr_db = None
        return utt_id, audio, first_partial

    def _effective_snr_db(self, audio_48k: np.ndarray) -> float:
        tracker_snr = self._noise_tracker.snr_db()
        frame_len = int(SAMPLE_RATE_48K * 0.02)
        n_frames = len(audio_48k) // frame_len
        if n_frames < 20:
            return tracker_snr
        frames = audio_48k[: n_frames * frame_len].reshape(n_frames, frame_len)
        frame_db = np.maximum(20.0 * np.log10(np.sqrt(np.mean(frames**2, axis=1)) + 1e-12), -75.0)
        utt_snr = round(max(0.0, float(np.percentile(frame_db, 90) - np.percentile(frame_db, 15))), 2)
        combined = utt_snr if self._noise_tracker._noise_ema_db is None else round(min(tracker_snr, utt_snr), 2)
        self._last_effective_snr_db = combined
        return combined

    async def _run_whisper_partial(
        self, utt_id: int, audio: np.ndarray, snr_db: float, use_df: bool, onset_ts: float
    ) -> None:
        loop = asyncio.get_running_loop()
        res = await loop.run_in_executor(
            self._executor,
            _run_whisper_sync,
            audio,
            self.config.whisper_size(),
            self.config.language or None,
            use_df,
            True,
        )
        if self._closed or not self._is_speaking or utt_id != self._utterance_id:
            return
        curr_text = res["text"]
        confirmed, provisional = longest_common_word_prefix(self._prev_hyp, curr_text)
        self._prev_hyp = curr_text
        if curr_text and self._first_partial_ms is None:
            self._first_partial_ms = round((time.perf_counter() - onset_ts) * 1000.0, 1)
        self.stats.record_partial(res["total_ms"], res["denoise_ms"])
        await self._emit({
            "type": "partial",
            "utterance_id": utt_id,
            "engine": self.config.resolved_engine(),
            "confirmed_text": confirmed,
            "partial_text": provisional,
            "full_text": curr_text,
            "language": res["language"],
            "df_applied": res["df_applied"],
            "snr_db": snr_db,
            "denoise_ms": res["denoise_ms"],
            "transcribe_ms": res["transcribe_ms"],
            "total_ms": res["total_ms"],
            "first_partial_ms": self._first_partial_ms,
            "rtf": res["rtf"],
            "audio_duration_s": res["audio_duration_s"],
        })

    async def _run_whisper_final(
        self,
        utt_id: int,
        audio: np.ndarray,
        snr_db: float,
        use_df: bool,
        first_partial_ms: Optional[float],
        endpoint_ts: float,
    ) -> None:
        loop = asyncio.get_running_loop()
        res = await loop.run_in_executor(
            self._executor,
            _run_whisper_sync,
            audio,
            self.config.whisper_size(),
            self.config.language or None,
            use_df,
            True,
        )
        if self._closed or not res["text"]:
            return
        end_ms = round((time.perf_counter() - endpoint_ts) * 1000.0, 1)
        self.stats.record_utterance(
            first_partial_ms=first_partial_ms,
            endpoint_to_final_ms=end_ms,
            denoise_ms=res["denoise_ms"],
            rtf=res["rtf"],
            df_applied=res["df_applied"],
        )
        await self._emit({
            "type": "final",
            "utterance_id": utt_id,
            "engine": self.config.resolved_engine(),
            "text": res["text"],
            "timestamp_iso": datetime.now(timezone.utc).isoformat(),
            "language": res["language"],
            "df_applied": res["df_applied"],
            "snr_db": snr_db,
            "denoise_ms": res["denoise_ms"],
            "transcribe_ms": res["transcribe_ms"],
            "total_ms": res["total_ms"],
            "first_partial_ms": first_partial_ms,
            "endpoint_to_final_ms": end_ms,
            "rtf": res["rtf"],
            "audio_duration_s": res["audio_duration_s"],
            "stats": self.stats.summary(),
        })

    def _launch_whisper_partial(self, now: float) -> None:
        if self._partial_task is not None and not self._partial_task.done():
            return
        audio = np.concatenate(self._utt_chunks_48k)
        snr_db = self._effective_snr_db(audio)
        self._last_partial_launch_ts = now
        self._partial_task = asyncio.create_task(
            self._run_whisper_partial(
                self._utterance_id, audio, snr_db, self._should_use_df(snr_db), self._speech_onset_ts
            )
        )

    def _launch_whisper_finalize(self, keep_overlap: bool = False) -> None:
        if not self._utt_chunks_48k or self._utt_samples_48k < int(0.25 * SAMPLE_RATE_48K):
            self._take_utterance_audio(keep_overlap=False)
            return
        endpoint_ts = time.perf_counter()
        utt_id, audio, first_partial_ms = self._take_utterance_audio(keep_overlap=keep_overlap)
        snr_db = self._effective_snr_db(audio)
        task = asyncio.create_task(
            self._run_whisper_final(
                utt_id, audio, snr_db, self._should_use_df(snr_db), first_partial_ms, endpoint_ts
            )
        )
        self._pending_final_tasks.add(task)
        task.add_done_callback(self._pending_final_tasks.discard)

    async def _maybe_emit_telemetry(self, now: float) -> None:
        if (now - self._last_telemetry_ts) < 0.2:
            return
        self._last_telemetry_ts = now
        snr_db = self._noise_tracker.snr_db()
        if self._is_speaking and self._last_effective_snr_db is not None:
            snr_db = min(snr_db, self._last_effective_snr_db)
        await self._emit({
            "type": "telemetry",
            "engine": self.config.resolved_engine(),
            "level_db": round(self._noise_tracker.last_level_db, 2),
            "noise_floor_db": self._noise_tracker.noise_floor_db(),
            "snr_db": snr_db,
            "vad_prob": round(self._last_vad_prob, 3),
            "is_speaking": self._is_speaking,
            "df_will_apply": self._should_use_df(snr_db),
            "state": "speaking" if self._is_speaking else "listening",
        })

    async def _process_native_audio(self, chunk_48k: np.ndarray, now: float) -> None:
        self._native_hop_buf = np.concatenate([self._native_hop_buf, chunk_48k])
        if self._native_hop_buf.size < NATIVE_HOP_SAMPLES:
            return
        hop_48k = self._native_hop_buf
        self._native_hop_buf = np.zeros(0, dtype=np.float32)
        self._pending_16k = np.concatenate([self._pending_16k, resample_audio(hop_48k, SAMPLE_RATE_48K, SAMPLE_RATE_16K)])
        vad_state = self._feed_vad_frames(now, native_mode=True)
        self._noise_tracker.observe(hop_48k, vad_state=vad_state)
        snr_db = self._noise_tracker.snr_db()
        use_df = self._should_use_df(snr_db)
        cleaned_48k = dc_block_and_soft_gain(hop_48k, is_speech=(vad_state == "speech"))
        vad_flush = self._vad_silence_flush_pending
        self._vad_silence_flush_pending = False
        await self._hop_queue.put((cleaned_48k, snr_db, use_df, vad_state == "speech", vad_flush))

    async def process_audio(self, pcm16_bytes: bytes) -> None:
        """Ingest raw PCM16 audio chunk, run Silero VAD, and stream to active ASR engine."""
        samples = pcm16_bytes_to_float32(pcm16_bytes)
        if samples.size == 0:
            return
        chunk_48k = resample_audio(samples, self.config.sample_rate, SAMPLE_RATE_48K)
        now = time.perf_counter()
        if self.config.resolved_engine() in NATIVE_STREAMING_ENGINES:
            await self._process_native_audio(chunk_48k, now)
        else:
            self._pending_16k = np.concatenate(
                [self._pending_16k, resample_audio(chunk_48k, SAMPLE_RATE_48K, SAMPLE_RATE_16K)]
            )
            if self._is_speaking:
                self._utt_chunks_48k.append(chunk_48k)
                self._utt_samples_48k += chunk_48k.size
            else:
                self._push_pre_roll(chunk_48k)
            vad_state = self._feed_vad_frames(now, native_mode=False)
            self._noise_tracker.observe(chunk_48k, vad_state=vad_state)
            if self._is_speaking:
                utt_s = self._utt_samples_48k / float(SAMPLE_RATE_48K)
                if self._silence_ms_acc >= self.config.silence_ms:
                    self._launch_whisper_finalize(keep_overlap=False)
                elif utt_s >= self.config.max_utterance_s:
                    self._launch_whisper_finalize(keep_overlap=True)
                elif utt_s >= 0.6 and (now - self._last_partial_launch_ts) * 1000.0 >= self.config.partial_interval_ms:
                    self._launch_whisper_partial(now)
        await self._maybe_emit_telemetry(now)

    async def flush_and_stop(self) -> None:
        """Flush buffered audio, emit final lines, and emit session summary."""
        if self.config.resolved_engine() in NATIVE_STREAMING_ENGINES:
            if self._native_hop_buf.size > 0:
                snr_db = self._noise_tracker.snr_db()
                await self._hop_queue.put((self._native_hop_buf, snr_db, self._should_use_df(snr_db), False, False))
                self._native_hop_buf = np.zeros(0, dtype=np.float32)
            await self._stop_native_consumer(flush=True)
        else:
            if self._is_speaking:
                self._launch_whisper_finalize(keep_overlap=False)
            if self._pending_final_tasks:
                await asyncio.gather(*list(self._pending_final_tasks), return_exceptions=True)
        await self._emit({"type": "session_summary", "stats": self.stats.summary()})

    async def reset_session(self) -> None:
        """Clear pending speech buffers without closing the WebSocket."""
        self._take_utterance_audio(keep_overlap=False)
        self._noise_tracker.reset()
        self._denoiser.reset()
        self._reset_native_line_state()
        self._vad_silence_flush_pending = False
        self._native_hop_buf = np.zeros(0, dtype=np.float32)
        self._pre_roll_chunks.clear()
        self._pre_roll_samples = 0
        self._pending_16k = np.zeros(0, dtype=np.float32)
        if self._adapter is not None:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(self._executor, self._adapter.reset)

    async def close(self) -> None:
        """Release stream adapters and worker executor on disconnect."""
        self._closed = True
        if self._partial_task and not self._partial_task.done():
            self._partial_task.cancel()
        for task in list(self._pending_final_tasks):
            if not task.done():
                task.cancel()
        await self._stop_native_consumer(flush=False)
        if self._adapter is not None:
            self._adapter.close()
            self._adapter = None
        self._executor.shutdown(wait=False)
