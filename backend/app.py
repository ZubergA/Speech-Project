"""FastAPI server for real-time LiveCaption streaming, OBS overlay, and A/B eval."""

import asyncio
from contextlib import asynccontextmanager
import json
import logging
from pathlib import Path
import sys
import threading
from typing import Any, AsyncIterator, Optional

import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
FRONTEND_DIR = BACKEND_DIR.parent / "frontend"

from audio_utils import (  # noqa: E402
    VALID_NOISE_TYPES,
    add_synthetic_noise,
    compute_audio_metrics,
    decode_audio_to_48k_mono,
    find_ffmpeg,
    float32_to_wav_data_url,
    resample_audio,
)
from metrics import compute_text_metrics  # noqa: E402
from models import (  # noqa: E402
    CPU_THREADS,
    DEFAULT_EVAL_MODEL,
    DEFAULT_LIVE_MODEL,
    VALID_MODEL_SIZES,
    denoise_48k,
    get_loaded_whisper_sizes,
    get_whisper_model,
    is_deepfilter_loaded,
    transcribe_audio,
)
from streaming import StreamingSession  # noqa: E402
from streaming_asr import (  # noqa: E402
    ALL_ENGINES,
    ENGINE_BY_LANGUAGE,
    get_loaded_streaming_engines,
    is_default_streaming_loaded,
    preload_default_engine,
)

VALID_MODES = {"both", "faster_whisper", "faster_whisper_df"}
FAVICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
    '<rect width="64" height="64" rx="14" fill="#0b0f14"/>'
    '<rect x="12" y="20" width="40" height="24" rx="6" fill="#38bdf8"/>'
    '<rect x="18" y="28" width="18" height="4" rx="2" fill="#0b0f14"/>'
    '<rect x="18" y="35" width="28" height="4" rx="2" fill="#0b0f14"/></svg>'
)
logger = logging.getLogger("livecaption")


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Pre-warm default streaming ASR engine and DeepFilterNet3 on server startup."""
    try:
        await asyncio.to_thread(preload_default_engine)
    except Exception as exc:
        logger.warning("Startup model preload failed (will lazy-load on connect): %s", exc)
    yield


app = FastAPI(title="LiveCaption — Local Noise-Robust Real-Time ASR", lifespan=lifespan)
_eval_lock = threading.Lock()


class OverlayHub:
    """Broadcasts live partial, final, and clear caption events to /ws/overlay clients."""

    def __init__(self) -> None:
        self._clients: set[WebSocket] = set()
        self._last_event: Optional[dict[str, Any]] = None

    async def connect(self, ws: WebSocket) -> None:
        """Accept an overlay client and push the latest caption state if available."""
        await ws.accept()
        self._clients.add(ws)
        if self._last_event is not None:
            try:
                await ws.send_json(self._last_event)
            except Exception as exc:
                logger.debug("Overlay initial send failed: %s", exc)
                self._clients.discard(ws)

    def disconnect(self, ws: WebSocket) -> None:
        """Remove a disconnected overlay client."""
        self._clients.discard(ws)

    async def broadcast(self, event: dict[str, Any]) -> None:
        """Broadcast caption updates to all connected overlay sockets."""
        if event.get("type") not in ("partial", "final", "clear"):
            return
        self._last_event = event
        stale: list[WebSocket] = []
        for client in list(self._clients):
            try:
                await client.send_json(event)
            except Exception as exc:
                logger.debug("Removing stale overlay client: %s", exc)
                stale.append(client)
        for client in stale:
            self._clients.discard(client)

    def client_count(self) -> int:
        """Return active overlay WebSocket connection count."""
        return len(self._clients)


overlay_hub = OverlayHub()


def _attach_run_metrics(
    result: dict[str, Any],
    duration_s: float,
    reference_text: str,
    audio_metrics: dict[str, float],
) -> None:
    """Attach efficiency, signal, and optional reference-text metrics to an eval result."""
    total_s = result["total_ms"] / 1000.0
    result["rtf"] = round(total_s / duration_s, 3) if duration_s > 0 else None
    result["speedup_x"] = round(duration_s / total_s, 2) if total_s > 0 else None
    result["speech_rate_wpm"] = (
        round(result["word_count"] / (duration_s / 60.0), 1) if duration_s > 0 else 0.0
    )
    result["audio_metrics"] = audio_metrics
    result["text_metrics"] = compute_text_metrics(reference_text, result["text"])


def _run_df_eval(
    whisper_model: Any,
    audio_48k: np.ndarray,
    raw_metrics: dict[str, float],
    lang_arg: Optional[str],
    duration_s: float,
    ref_clean: str,
) -> dict[str, Any]:
    """Run DeepFilterNet3 + Faster-Whisper evaluation branch."""
    clean_48k_np, denoise_ms = denoise_48k(audio_48k)
    df_metrics = compute_audio_metrics(clean_48k_np, 48000)
    df_metrics["noise_reduction_db"] = round(
        raw_metrics["noise_floor_dbfs"] - df_metrics["noise_floor_dbfs"], 2
    )
    df_metrics["snr_gain_db"] = round(
        df_metrics["est_snr_db"] - raw_metrics["est_snr_db"], 2
    )
    clean_16k = resample_audio(clean_48k_np, 48000, 16000)
    df_out = transcribe_audio(whisper_model, clean_16k, lang_arg, streaming=False)
    df_out["denoise_ms"] = denoise_ms
    df_out["total_ms"] = round(denoise_ms + df_out["transcribe_ms"], 1)
    df_out["denoised_audio_url"] = float32_to_wav_data_url(clean_48k_np, 48000)
    _attach_run_metrics(df_out, duration_s, ref_clean, df_metrics)
    return df_out


@app.get("/")
def serve_live_caption() -> FileResponse:
    """Serve the primary real-time LiveCaption web application."""
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/overlay")
def serve_overlay() -> FileResponse:
    """Serve the frameless OBS / floating live caption overlay."""
    return FileResponse(FRONTEND_DIR / "overlay.html")


@app.get("/eval")
def serve_eval() -> FileResponse:
    """Serve the A/B WER/CER/SNR evaluation lab page."""
    return FileResponse(FRONTEND_DIR / "eval.html")


@app.get("/favicon.ico")
def serve_favicon() -> Response:
    """Serve an inline SVG favicon to prevent browser 404 noise."""
    return Response(content=FAVICON_SVG, media_type="image/svg+xml")


@app.get("/api/status")
def get_status() -> dict[str, Any]:
    """Return runtime status, loaded engines, and live streaming defaults."""
    try:
        find_ffmpeg()
        ffmpeg_ok = True
    except FileNotFoundError:
        ffmpeg_ok = False
    return {
        "device": "cpu",
        "cpu_threads": CPU_THREADS,
        "default_engine": "auto",
        "engine_by_language": ENGINE_BY_LANGUAGE,
        "available_engines": list(ALL_ENGINES),
        "streaming_engines_loaded": get_loaded_streaming_engines(),
        "streaming_engine_loaded": is_default_streaming_loaded(),
        "default_live_model": DEFAULT_LIVE_MODEL,
        "default_eval_model": DEFAULT_EVAL_MODEL,
        "available_model_sizes": VALID_MODEL_SIZES,
        "loaded_whisper_models": get_loaded_whisper_sizes(),
        "deepfilter_loaded": is_deepfilter_loaded(),
        "vad_engine": "silero-vad",
        "ffmpeg_available": ffmpeg_ok,
        "active_overlay_clients": overlay_hub.client_count(),
    }


@app.post("/api/transcribe")
async def transcribe_endpoint(
    audio: UploadFile = File(...),
    mode: str = Form("both"),
    model_size: str = Form(DEFAULT_EVAL_MODEL),
    language: str = Form(""),
    reference_text: str = Form(""),
    synthetic_noise_snr: str = Form(""),
    noise_type: str = Form("pink"),
) -> dict[str, Any]:
    """Run batch Faster-Whisper and/or DeepFilterNet3 evaluation on uploaded audio."""
    if mode not in VALID_MODES:
        raise HTTPException(status_code=400, detail=f"Invalid mode '{mode}'.")
    if model_size not in VALID_MODEL_SIZES:
        raise HTTPException(status_code=400, detail=f"Invalid model_size '{model_size}'.")
    if noise_type not in VALID_NOISE_TYPES:
        raise HTTPException(status_code=400, detail=f"Invalid noise_type '{noise_type}'.")

    raw_bytes = await audio.read()
    suffix = Path(audio.filename or "recording.webm").suffix
    lang_arg = language.strip() or None
    ref_clean = reference_text.strip()
    snr_arg: Optional[float] = None
    if synthetic_noise_snr.strip() and synthetic_noise_snr.strip().lower() != "none":
        try:
            snr_arg = float(synthetic_noise_snr)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Invalid synthetic_noise_snr.") from exc

    try:
        audio_48k = decode_audio_to_48k_mono(raw_bytes, suffix)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (FileNotFoundError, RuntimeError) as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    if snr_arg is not None:
        audio_48k = add_synthetic_noise(audio_48k, snr_arg, noise_type=noise_type)

    with _eval_lock:
        duration_s = round(len(audio_48k) / 48000.0, 2)
        raw_url = float32_to_wav_data_url(audio_48k, 48000)
        raw_metrics = compute_audio_metrics(audio_48k, 48000)
        whisper_model = get_whisper_model(model_size)

        fw_res: Optional[dict[str, Any]] = None
        df_res: Optional[dict[str, Any]] = None
        if mode in ("both", "faster_whisper"):
            fw_res = transcribe_audio(whisper_model, resample_audio(audio_48k, 48000, 16000), lang_arg)
            fw_res["total_ms"] = fw_res["transcribe_ms"]
            _attach_run_metrics(fw_res, duration_s, ref_clean, dict(raw_metrics))
        if mode in ("both", "faster_whisper_df"):
            df_res = _run_df_eval(whisper_model, audio_48k, raw_metrics, lang_arg, duration_s, ref_clean)

    return {
        "duration_s": duration_s,
        "model_size": model_size,
        "mode": mode,
        "reference_text": ref_clean,
        "synthetic_noise_snr": snr_arg,
        "noise_type": noise_type if snr_arg is not None else None,
        "raw_audio_url": raw_url,
        "raw_audio_metrics": raw_metrics,
        "faster_whisper": fw_res,
        "faster_whisper_df": df_res,
    }


async def _handle_control_message(
    session: StreamingSession, payload: dict[str, Any], emit_event: Any
) -> None:
    """Process a JSON control message received over /ws/caption."""
    msg_type = payload.get("type")
    if msg_type == "start":
        session.config.update(payload)
        await session.reset_session()
        await session.prepare_models()
    elif msg_type == "config":
        prev_eng = session.config.resolved_engine()
        prev_mode = session.config.denoise_mode
        session.config.update(payload)
        new_eng = session.config.resolved_engine()
        needs_load = (new_eng != prev_eng) or (
            prev_mode == "off" and session.config.denoise_mode != "off" and not is_deepfilter_loaded()
        )
        if needs_load:
            await session.prepare_models()
        else:
            await emit_event({
                "type": "status",
                "state": "ready",
                "message": f"Updated ({new_eng}).",
                "engine": new_eng,
                "denoise_mode": session.config.denoise_mode,
            })
    elif msg_type == "stop":
        await session.flush_and_stop()
        await emit_event({"type": "status", "state": "stopped", "message": "Stopped."})
    elif msg_type == "clear":
        await session.reset_session()
        await overlay_hub.broadcast({"type": "clear"})


@app.websocket("/ws/caption")
async def caption_websocket(websocket: WebSocket) -> None:
    """Real-time audio streaming WebSocket endpoint for LiveCaption."""
    await websocket.accept()
    send_lock = asyncio.Lock()
    client_open = True

    async def emit_event(event: dict[str, Any]) -> None:
        if not client_open:
            return
        try:
            async with send_lock:
                await websocket.send_json(event)
        except Exception as exc:
            logger.debug("Caption WebSocket send failed: %s", exc)
        await overlay_hub.broadcast(event)

    session = StreamingSession(emit_event)
    try:
        while True:
            msg = await websocket.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if msg.get("bytes") is not None:
                await session.process_audio(msg["bytes"])
            elif msg.get("text") is not None:
                payload = json.loads(msg["text"])
                await _handle_control_message(session, payload, emit_event)
    except WebSocketDisconnect:
        logger.debug("Caption WebSocket disconnected.")
    except Exception as exc:
        logger.exception("Caption WebSocket error")
        await emit_event({"type": "error", "message": str(exc)})
    finally:
        client_open = False
        await session.close()


@app.websocket("/ws/overlay")
async def overlay_websocket(websocket: WebSocket) -> None:
    """Read-only WebSocket feed mirroring live captions to OBS / floating overlays."""
    await overlay_hub.connect(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        logger.debug("Overlay WebSocket disconnected.")
    finally:
        overlay_hub.disconnect(websocket)


if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)
