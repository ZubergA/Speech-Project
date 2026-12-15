"""Local FastAPI server to test Faster-Whisper and Faster-Whisper + DeepFilterNet3."""

import asyncio
import base64
import io
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torchaudio
from df.enhance import enhance, init_df
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from faster_whisper import WhisperModel
from pydantic import BaseModel, Field

from .whisper_runtime import COMPUTE_TYPE, DEVICE

VALID_MODEL_SIZES = ["tiny", "base", "small", "medium", "large-v3"]
VALID_MODES = {"both", "faster_whisper", "faster_whisper_df"}
DEFAULT_MODEL_SIZE = "tiny"

FRONTEND_DIR = Path(__file__).resolve().parents[1] / "frontend"

app = FastAPI(title="The Talking Page")

_lock = threading.Lock()
_whisper_models: dict[str, WhisperModel] = {}
_df_bundle: Optional[tuple[Any, Any]] = None


def resolve_ffmpeg_executable() -> Optional[str]:
    """Find an ffmpeg binary via env var, PATH, or imageio-ffmpeg if installed."""
    env_path = os.environ.get("FFMPEG_PATH", "").strip()
    if env_path and Path(env_path).is_file():
        return env_path

    which_path = shutil.which("ffmpeg")
    if which_path:
        return which_path

    try:
        import imageio_ffmpeg  # type: ignore

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).is_file():
            return exe
    except Exception:
        pass

    return None


def get_whisper_model(size: str) -> WhisperModel:
    """Validate and lazily load a cached Faster-Whisper model."""
    if size not in VALID_MODEL_SIZES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid model_size '{size}'. Valid options: {', '.join(VALID_MODEL_SIZES)}.",
        )
    if size not in _whisper_models:
        _whisper_models[size] = WhisperModel(size, device=DEVICE, compute_type=COMPUTE_TYPE)
    return _whisper_models[size]


def get_deepfilter() -> tuple[Any, Any]:
    """Lazily initialize and cache the DeepFilterNet3 model and state."""
    global _df_bundle
    if _df_bundle is None:
        df_model, df_state, *_ = init_df(default_model="DeepFilterNet3")
        _df_bundle = (df_model, df_state)
    return _df_bundle


def resample_1d(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample a 1D float32 numpy array from orig_sr to target_sr."""
    samples = audio.astype(np.float32, copy=False)
    if orig_sr == target_sr or samples.size == 0:
        return samples
    tensor = torch.from_numpy(samples.copy()).unsqueeze(0)
    resampled = torchaudio.functional.resample(tensor, orig_sr, target_sr)
    return resampled.squeeze(0).detach().cpu().numpy().astype(np.float32)


def decode_audio_to_48k_mono(raw_bytes: bytes, suffix: str) -> np.ndarray:
    """Decode arbitrary input audio bytes into 48 kHz mono float32 samples via ffmpeg."""
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

    ffmpeg_exe = resolve_ffmpeg_executable()
    if not ffmpeg_exe:
        raise HTTPException(
            status_code=500,
            detail=(
                "ffmpeg executable was not found on PATH. Install ffmpeg, restart your terminal/server, "
                "or set FFMPEG_PATH to the ffmpeg binary."
            ),
        )

    safe_suffix = suffix if suffix and suffix.startswith(".") else ".webm"
    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=safe_suffix) as tmp:
            tmp.write(raw_bytes)
            tmp_path = tmp.name

        proc = subprocess.run(
            [
                ffmpeg_exe,
                "-y",
                "-i",
                tmp_path,
                "-f",
                "f32le",
                "-acodec",
                "pcm_f32le",
                "-ac",
                "1",
                "-ar",
                "48000",
                "pipe:1",
            ],
            capture_output=True,
            check=False,
        )
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=500,
            detail=f"ffmpeg executable '{ffmpeg_exe}' could not be launched.",
        ) from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass

    if proc.returncode != 0:
        err_text = proc.stderr.decode("utf-8", errors="replace").strip()
        tail = " | ".join(err_text.splitlines()[-3:]) if err_text else "Unknown ffmpeg error"
        raise HTTPException(status_code=400, detail=f"Failed to decode audio: {tail}")

    audio = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    if audio.size == 0:
        raise HTTPException(status_code=400, detail="Decoded audio contains 0 samples.")
    return audio


def float32_to_wav_data_url(audio_1d: np.ndarray, sample_rate: int) -> str:
    """Convert a 1D float32 waveform into a base64-encoded PCM16 WAV data URL."""
    clipped = np.clip(audio_1d, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())

    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:audio/wav;base64,{encoded}"


def normalize_text(text: str) -> str:
    """Lowercase text, strip punctuation, and collapse whitespace for ASR metrics."""
    cleaned = re.sub(r"[^\w\s]", " ", text.lower())
    return " ".join(cleaned.split())


def _levenshtein_align(
    ref_items: list[str], hyp_items: list[str]
) -> tuple[int, int, int, int, list[dict[str, str]]]:
    """Compute Levenshtein edit counts (S, D, I, H) and token-level alignment."""
    n, m = len(ref_items), len(hyp_items)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    bp = [[""] * (m + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        dp[i][0] = i
        bp[i][0] = "del"
    for j in range(1, m + 1):
        dp[0][j] = j
        bp[0][j] = "ins"

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref_items[i - 1] == hyp_items[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
                bp[i][j] = "ok"
            else:
                sub_cost = dp[i - 1][j - 1] + 1
                del_cost = dp[i - 1][j] + 1
                ins_cost = dp[i][j - 1] + 1
                best = min(sub_cost, del_cost, ins_cost)
                dp[i][j] = best
                if best == sub_cost:
                    bp[i][j] = "sub"
                elif best == del_cost:
                    bp[i][j] = "del"
                else:
                    bp[i][j] = "ins"

    alignment: list[dict[str, str]] = []
    subs = dels = ins = hits = 0
    i, j = n, m
    while i > 0 or j > 0:
        op = bp[i][j]
        if op == "ok":
            hits += 1
            alignment.append({"op": "ok", "ref": ref_items[i - 1], "hyp": hyp_items[j - 1]})
            i -= 1
            j -= 1
        elif op == "sub":
            subs += 1
            alignment.append({"op": "sub", "ref": ref_items[i - 1], "hyp": hyp_items[j - 1]})
            i -= 1
            j -= 1
        elif op == "del":
            dels += 1
            alignment.append({"op": "del", "ref": ref_items[i - 1], "hyp": ""})
            i -= 1
        else:
            ins += 1
            alignment.append({"op": "ins", "ref": "", "hyp": hyp_items[j - 1]})
            j -= 1

    alignment.reverse()
    return subs, dels, ins, hits, alignment


def compute_text_metrics(reference: str, hypothesis: str) -> Optional[dict[str, Any]]:
    """Compute WER, CER, MER, Word Accuracy, and word alignment against reference."""
    norm_ref = normalize_text(reference)
    if not norm_ref:
        return None
    norm_hyp = normalize_text(hypothesis)

    ref_words = norm_ref.split()
    hyp_words = norm_hyp.split()
    subs, dels, ins, hits, word_alignment = _levenshtein_align(ref_words, hyp_words)

    ref_word_count = len(ref_words)
    wer = (subs + dels + ins) / ref_word_count
    mer_denom = hits + subs + dels + ins
    mer = ((subs + dels + ins) / mer_denom) if mer_denom > 0 else 0.0

    ref_chars = list(norm_ref)
    hyp_chars = list(norm_hyp)
    c_subs, c_dels, c_ins, _, _ = _levenshtein_align(ref_chars, hyp_chars)
    cer = (c_subs + c_dels + c_ins) / len(ref_chars)

    return {
        "normalized_ref": norm_ref,
        "normalized_hyp": norm_hyp,
        "wer_pct": round(wer * 100.0, 2),
        "cer_pct": round(cer * 100.0, 2),
        "mer_pct": round(mer * 100.0, 2),
        "word_accuracy_pct": round(max(0.0, 1.0 - wer) * 100.0, 2),
        "substitutions": subs,
        "deletions": dels,
        "insertions": ins,
        "hits": hits,
        "ref_words": ref_word_count,
        "hyp_words": len(hyp_words),
        "word_alignment": word_alignment,
    }


def compute_audio_metrics(audio_48k: np.ndarray, sample_rate: int = 48000) -> dict[str, float]:
    """Estimate global RMS, noise floor, speech level, and SNR (dB) on 48 kHz audio."""
    rms_dbfs = round(float(20.0 * np.log10(np.sqrt(np.mean(audio_48k**2)) + 1e-12)), 2)
    frame_len = int(sample_rate * 0.02)
    n_frames = len(audio_48k) // frame_len if frame_len > 0 else 0

    if n_frames >= 1:
        frames = audio_48k[: n_frames * frame_len].reshape(n_frames, frame_len)
        frame_rms = np.sqrt(np.mean(frames**2, axis=1)) + 1e-12
        frame_dbfs = 20.0 * np.log10(frame_rms)
        noise_floor_dbfs = round(float(np.percentile(frame_dbfs, 15)), 2)
        speech_level_dbfs = round(float(np.percentile(frame_dbfs, 90)), 2)
        est_snr_db = round(speech_level_dbfs - noise_floor_dbfs, 2)
    else:
        noise_floor_dbfs = rms_dbfs
        speech_level_dbfs = rms_dbfs
        est_snr_db = 0.0

    return {
        "rms_dbfs": rms_dbfs,
        "noise_floor_dbfs": noise_floor_dbfs,
        "speech_level_dbfs": speech_level_dbfs,
        "est_snr_db": est_snr_db,
    }


def _attach_run_metrics(
    result: dict[str, Any],
    duration_s: float,
    reference_text: str,
    audio_metrics: dict[str, float],
) -> None:
    """Attach efficiency, signal, and optional reference-text metrics to a model result."""
    total_s = result["total_ms"] / 1000.0
    result["rtf"] = round(total_s / duration_s, 3) if duration_s > 0 else None
    result["speedup_x"] = round(duration_s / total_s, 2) if total_s > 0 else None
    result["speech_rate_wpm"] = (
        round(result["word_count"] / (duration_s / 60.0), 1) if duration_s > 0 else 0.0
    )
    result["audio_metrics"] = audio_metrics
    result["text_metrics"] = compute_text_metrics(reference_text, result["text"])


def transcribe_audio(
    model: WhisperModel, audio_16k: np.ndarray, language: Optional[str], *, draft: bool = False
) -> dict[str, Any]:
    """Run Faster-Whisper transcription on 16 kHz mono float32 audio and measure timing."""
    start = time.perf_counter()
    segments_iter, info = model.transcribe(
        audio_16k,
        language=language or None,
        beam_size=1 if draft else 5,
        without_timestamps=draft,
        max_new_tokens=max(12, (audio_16k.size + 1599) // 1600) if draft else None,
        vad_filter=True,
    )
    segments = []
    text_parts = []
    logprobs = []
    no_speech_probs = []
    comp_ratios = []

    for seg in segments_iter:
        seg_text = re.sub(r"\[BLANK[_ ]AUDIO\]", "", seg.text, flags=re.IGNORECASE).strip()
        avg_lp = float(getattr(seg, "avg_logprob", 0.0))
        no_sp = float(getattr(seg, "no_speech_prob", 0.0))
        comp_r = float(getattr(seg, "compression_ratio", 0.0))
        logprobs.append(avg_lp)
        no_speech_probs.append(no_sp)
        comp_ratios.append(comp_r)
        segments.append(
            {
                "start": round(float(seg.start), 2),
                "end": round(float(seg.end), 2),
                "text": seg_text,
                "avg_logprob": round(avg_lp, 4),
                "no_speech_prob": round(no_sp, 4),
                "compression_ratio": round(comp_r, 3),
            }
        )
        if seg_text:
            text_parts.append(seg_text)
    transcribe_ms = round((time.perf_counter() - start) * 1000.0, 1)

    full_text = " ".join(text_parts).strip()
    norm_full = normalize_text(full_text)
    word_count = len(norm_full.split()) if norm_full else 0

    return {
        "text": full_text,
        "language": getattr(info, "language", None),
        "language_probability": round(float(getattr(info, "language_probability", 0.0)), 4),
        "segments": segments,
        "transcribe_ms": transcribe_ms,
        "avg_logprob": round(sum(logprobs) / len(logprobs), 4) if logprobs else None,
        "avg_no_speech_prob": (
            round(sum(no_speech_probs) / len(no_speech_probs), 4)
            if no_speech_probs
            else None
        ),
        "avg_compression_ratio": (
            round(sum(comp_ratios) / len(comp_ratios), 3) if comp_ratios else None
        ),
        "word_count": word_count,
    }


def _run_stream_window(
    audio_samples: np.ndarray,
    sample_rate: int,
    model_size: str,
    language: Optional[str],
    use_df: bool,
    *,
    is_preview: bool = False,
) -> dict[str, Any]:
    """Transcribe a rolling real-time audio buffer at `sample_rate`."""
    denoise_ms = 0.0
    with _lock:
        if use_df:
            audio_48k = resample_1d(audio_samples, sample_rate, 48000)
            df_model, df_state = get_deepfilter()
            t0 = time.perf_counter()
            clean_48k = enhance(df_model, df_state, torch.from_numpy(audio_48k.copy()).unsqueeze(0))
            denoise_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            clean_48k_np = clean_48k.detach().squeeze(0).cpu().numpy().astype(np.float32)
            audio_16k = resample_1d(clean_48k_np, 48000, 16000)
        else:
            audio_16k = resample_1d(audio_samples, sample_rate, 16000)

        out = transcribe_audio(
            get_whisper_model(model_size), audio_16k, language, draft=is_preview,
        )
    out["denoise_ms"] = denoise_ms
    out["total_ms"] = round(denoise_ms + out["transcribe_ms"], 1)
    return out


def prepare_stream_models(model_size: str, use_df: bool) -> None:
    with _lock:
        get_whisper_model(model_size)
        if use_df:
            get_deepfilter()


class LiveSessionSettings(BaseModel):
    sample_rate: int = Field(ge=8000, le=96000)
    model_size: str = DEFAULT_MODEL_SIZE
    language: str = Field(default="", max_length=8)
    use_df: bool = False


SPEECH_FLOOR = 0.000004
QUIET_FLOOR = 0.00004


def leading_silence(samples: np.ndarray, frame: int) -> int:
    count = samples.size // frame
    levels = np.mean(samples[:count * frame].reshape(count, frame) ** 2, axis=1, dtype=np.float64)
    speech = np.flatnonzero(levels >= SPEECH_FLOOR)
    quiet_frames = int(speech[0]) if speech.size else count
    return max(0, quiet_frames - 5) * frame


def live_window_end(samples: np.ndarray, frame: int) -> int:
    first_pause = 29
    pause_frames = 9
    max_frames = 100
    count = min(samples.size // frame, max_frames)
    if count < first_pause + pause_frames:
        return 0
    levels = np.mean(samples[:count * frame].reshape(count, frame) ** 2, axis=1, dtype=np.float64)
    sums = np.concatenate(([0.0], np.cumsum(levels)))
    floors = np.concatenate(([np.inf], np.minimum.accumulate(levels)))
    # Search the buffered frames as well as the latest audio for a natural pause.
    for start in range(first_pause, count - pause_frames + 1):
        quiet = (sums[start + pause_frames] - sums[start]) / pause_frames
        speech = sums[start] / start
        threshold = max(QUIET_FLOOR, min(0.0015, floors[start] * 2.2, speech * 0.22))
        if quiet <= threshold:
            return (start + 3) * frame
    if count < max_frames:
        return 0
    tail = levels[-16:]
    quietest = int(np.argmin(tail[::-1]))
    if tail[-1 - quietest] <= QUIET_FLOOR:
        return (count - 1 - quietest) * frame + frame // 2
    return max_frames * frame


@app.websocket("/ws/session")
async def stream_session(websocket: WebSocket) -> None:
    """Emit a preview and committed timestamped segments for successive live windows."""
    await websocket.accept()
    disconnected = asyncio.Event()
    packets: asyncio.Queue[np.ndarray | None] = asyncio.Queue(maxsize=600)

    async def receive_audio() -> None:
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                disconnected.set()
                break
            if message.get("text") == "stop":
                break
            data = message.get("bytes")
            if data:
                if len(data) % 4 or len(data) > sample_rate * 4:
                    disconnected.set()
                    await websocket.close(code=1003)
                    break
                await packets.put(np.frombuffer(data, dtype="<f4"))
        await packets.put(None)

    async def emit(samples: np.ndarray, offset: int, kind: str) -> float:
        # Measure preprocessing and inference together for the chosen audio window.
        started = time.perf_counter()
        if samples.size >= sample_rate // 5 and np.mean(samples ** 2, dtype=np.float64) >= SPEECH_FLOOR:
            result = await asyncio.to_thread(
                _run_stream_window, samples.copy(), sample_rate, settings.model_size,
                settings.language or None, settings.use_df, is_preview=kind == "partial",
            )
            segments = [
                {
                    "start": round(offset / sample_rate + segment["start"], 2),
                    "end": round(min(
                        (offset + samples.size) / sample_rate,
                        offset / sample_rate + segment["end"],
                    ), 2),
                    "text": segment["text"],
                }
                for segment in result["segments"] if segment["text"]
            ]
        else:
            segments = []
        processing_ms = (time.perf_counter() - started) * 1000
        if not disconnected.is_set() and (segments or kind == "commit"):
            await websocket.send_json({
                "type": kind,
                "segments": segments,
                "audio_end": (offset + samples.size) / sample_rate,
                "processing_ms": round(processing_ms, 1),
            })
        return processing_ms

    receiver = None
    try:
        settings = LiveSessionSettings.model_validate(await websocket.receive_json())
        sample_rate = settings.sample_rate
        await asyncio.to_thread(prepare_stream_models, settings.model_size, settings.use_df)
        await websocket.send_json({"type": "ready"})
        receiver = asyncio.create_task(receive_audio())
        pending = np.empty(sample_rate * 6, dtype=np.float32)
        length = 0
        offset = 0
        frame = sample_rate // 20
        first_preview = frame * 17
        preview_interval = frame * 13
        next_preview = first_preview

        def consume(count: int) -> None:
            nonlocal length, offset
            if not count:
                return
            remaining = length - count
            pending[:remaining] = pending[count:length]
            length = remaining
            offset += count

        while not disconnected.is_set():
            packet = await packets.get()
            if disconnected.is_set():
                return
            stopping = packet is None
            if packet is not None:
                pending[length:length + packet.size] = packet
                length += packet.size
            while length and not disconnected.is_set():
                if next_preview == first_preview and length > first_preview:
                    consume(leading_silence(pending[:length], frame))
                cut = live_window_end(pending[:length], frame)
                if cut or stopping:
                    count = cut or length
                    await emit(pending[:count], offset, "commit")
                    consume(count)
                    next_preview = first_preview
                else:
                    if length >= next_preview and packets.empty():
                        processing_ms = await emit(pending[:length], offset, "partial")
                        next_preview = length + max(preview_interval, int(processing_ms * sample_rate / 1000))
                    break
            if stopping and not disconnected.is_set():
                await websocket.send_json({"type": "done"})
                return
    except (WebSocketDisconnect, OSError):
        pass
    except Exception as exc:
        if not disconnected.is_set():
            detail = exc.detail if isinstance(exc, HTTPException) else str(exc)
            await websocket.send_json({"type": "error", "detail": detail})
    finally:
        if receiver is not None:
            receiver.cancel()
            await asyncio.gather(receiver, return_exceptions=True)


@app.get("/")
def serve_index() -> FileResponse:
    """Serve the HTML testing page."""
    return FileResponse(FRONTEND_DIR / "index.html", media_type="text/html")


@app.get("/styles.css")
def serve_styles() -> FileResponse:
    """Serve the frontend stylesheet."""
    return FileResponse(FRONTEND_DIR / "styles.css", media_type="text/css")


@app.get("/script.js")
def serve_script() -> FileResponse:
    """Serve the frontend JavaScript bundle."""
    return FileResponse(FRONTEND_DIR / "script.js", media_type="application/javascript")


@app.get("/runtime.js")
def serve_runtime() -> Response:
    return Response("window.talkingPageBackend = true;", media_type="application/javascript")


@app.get("/capture-worklet.js")
def serve_capture_worklet() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "capture-worklet.js", media_type="application/javascript")


class TranscriptEvaluation(BaseModel):
    reference: str = Field(max_length=80_000)
    transcript: str = Field(max_length=80_000)


@app.post("/api/evaluate")
def evaluate_transcript(input_text: TranscriptEvaluation) -> dict[str, Any]:
    reference = normalize_text(input_text.reference)
    transcript = normalize_text(input_text.transcript)
    # Both word and character alignment take time proportional to the input product.
    if len(reference) * len(transcript) > 4_000_000:
        raise HTTPException(400, "Use a shorter excerpt to calculate WER and CER.")
    metrics = compute_text_metrics(reference, transcript)
    if metrics is None:
        raise HTTPException(400, "The reference transcript must contain at least one word.")
    return metrics


@app.get("/api/status")
def get_status() -> dict[str, Any]:
    """Return available Whisper sizes, ffmpeg availability, and loaded model status."""
    ffmpeg_path = resolve_ffmpeg_executable()
    return {
        "default_model_size": DEFAULT_MODEL_SIZE,
        "available_model_sizes": VALID_MODEL_SIZES,
        "loaded_whisper_models": list(_whisper_models.keys()),
        "deepfilter_loaded": _df_bundle is not None,
        "ffmpeg_available": ffmpeg_path is not None,
        "ffmpeg_path": ffmpeg_path,
        "device": DEVICE,
        "compute_type": COMPUTE_TYPE,
    }


@app.post("/api/transcribe")
async def transcribe_endpoint(
    audio: UploadFile = File(...),
    mode: str = Form("both"),
    model_size: str = Form(DEFAULT_MODEL_SIZE),
    language: str = Form(""),
    reference_text: str = Form(""),
) -> dict[str, Any]:
    """Run Faster-Whisper and/or Faster-Whisper + DeepFilterNet3 on uploaded audio."""
    if mode not in VALID_MODES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid mode '{mode}'. Valid options: {', '.join(sorted(VALID_MODES))}.",
        )

    raw_bytes = await audio.read()
    suffix = Path(audio.filename or "recording.webm").suffix
    lang_arg = language.strip() or None
    ref_clean = reference_text.strip()
    return await asyncio.to_thread(transcribe_upload, raw_bytes, suffix, mode, model_size, lang_arg, ref_clean)


def transcribe_upload(
    raw_bytes: bytes,
    suffix: str,
    mode: str,
    model_size: str,
    lang_arg: str | None,
    ref_clean: str,
) -> dict[str, Any]:
    with _lock:
        audio_48k = decode_audio_to_48k_mono(raw_bytes, suffix)
        duration_s = round(len(audio_48k) / 48000.0, 2)
        raw_audio_url = float32_to_wav_data_url(audio_48k, 48000)
        raw_audio_metrics = compute_audio_metrics(audio_48k, 48000)

        whisper_model = get_whisper_model(model_size)

        faster_whisper_res: Optional[dict[str, Any]] = None
        faster_whisper_df_res: Optional[dict[str, Any]] = None

        if mode in ("both", "faster_whisper"):
            audio_16k = resample_1d(audio_48k, 48000, 16000)
            fw_out = transcribe_audio(whisper_model, audio_16k, lang_arg)
            fw_out["total_ms"] = fw_out["transcribe_ms"]
            _attach_run_metrics(fw_out, duration_s, ref_clean, dict(raw_audio_metrics))
            faster_whisper_res = fw_out

        if mode in ("both", "faster_whisper_df"):
            df_model, df_state = get_deepfilter()
            audio_tensor = torch.from_numpy(audio_48k.copy()).contiguous().unsqueeze(0)

            df_start = time.perf_counter()
            clean_48k = enhance(df_model, df_state, audio_tensor)
            denoise_ms = round((time.perf_counter() - df_start) * 1000.0, 1)

            clean_48k_np = clean_48k.detach().squeeze(0).cpu().numpy()
            denoised_audio_url = float32_to_wav_data_url(clean_48k_np, 48000)
            denoised_audio_metrics = compute_audio_metrics(clean_48k_np, 48000)
            denoised_audio_metrics["noise_reduction_db"] = round(
                raw_audio_metrics["noise_floor_dbfs"]
                - denoised_audio_metrics["noise_floor_dbfs"],
                2,
            )
            denoised_audio_metrics["snr_gain_db"] = round(
                denoised_audio_metrics["est_snr_db"] - raw_audio_metrics["est_snr_db"],
                2,
            )

            clean_16k_np = resample_1d(clean_48k_np, 48000, 16000)
            df_out = transcribe_audio(whisper_model, clean_16k_np, lang_arg)
            df_out["denoise_ms"] = denoise_ms
            df_out["total_ms"] = round(denoise_ms + df_out["transcribe_ms"], 1)
            df_out["denoised_audio_url"] = denoised_audio_url
            _attach_run_metrics(df_out, duration_s, ref_clean, denoised_audio_metrics)
            faster_whisper_df_res = df_out

        return {
            "duration_s": duration_s,
            "model_size": model_size,
            "mode": mode,
            "reference_text": ref_clean,
            "raw_audio_url": raw_audio_url,
            "raw_audio_metrics": raw_audio_metrics,
            "faster_whisper": faster_whisper_res,
            "faster_whisper_df": faster_whisper_df_res,
        }
