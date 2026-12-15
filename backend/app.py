"""FastAPI server for Pelatih Presentasi real-time coaching."""

import asyncio
from contextlib import asynccontextmanager
import json
import logging
import os
from pathlib import Path
import sys
from typing import Any, AsyncIterator, Optional

import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
FRONTEND_DIR = BACKEND_DIR.parent / "frontend"

from audio_utils import find_ffmpeg  # noqa: E402
from coaching import PACE_BANDS, evaluate_coaching  # noqa: E402
from metrics import compute_text_metrics, normalize_text  # noqa: E402
from models import (  # noqa: E402
    CPU_THREADS,
    DEFAULT_LIVE_MODEL,
    VALID_MODEL_SIZES,
    get_loaded_whisper_sizes,
    is_deepfilter_loaded,
)
from streaming import StreamingSession  # noqa: E402
from streaming_asr import (  # noqa: E402
    ALL_ENGINES,
    ENGINE_BY_LANGUAGE,
    get_loaded_streaming_engines,
    is_default_streaming_loaded,
    preload_default_engine,
)
from whisper_runtime import COMPUTE_TYPE, DEVICE  # noqa: E402

FAVICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
    '<rect width="64" height="64" rx="14" fill="#185b47"/>'
    '<rect x="14" y="20" width="36" height="24" rx="6" fill="#a5e6bd"/>'
    '<rect x="20" y="27" width="16" height="4" rx="2" fill="#185b47"/>'
    '<rect x="20" y="34" width="24" height="4" rx="2" fill="#185b47"/></svg>'
)
logger = logging.getLogger("pelatih_presentasi")


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Pre-warm default streaming ASR engines and DeepFilterNet3 unless disabled."""
    if os.getenv("DISABLE_STARTUP_PRELOAD", "").strip().lower() not in ("1", "true", "yes"):
        try:
            await asyncio.to_thread(preload_default_engine)
        except Exception as exc:
            logger.warning("Startup model preload failed (will lazy-load on connect): %s", exc)
    yield


app = FastAPI(title="Pelatih Presentasi — Local Real-Time Presentation Coach", lifespan=lifespan)


@app.get("/")
def serve_app() -> FileResponse:
    """Serve the primary Pelatih Presentasi web application."""
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/styles.css")
def serve_styles() -> FileResponse:
    """Serve the frontend stylesheet."""
    return FileResponse(FRONTEND_DIR / "styles.css", media_type="text/css")


@app.get("/app.js")
def serve_app_js() -> FileResponse:
    """Serve the frontend application script."""
    return FileResponse(FRONTEND_DIR / "app.js", media_type="application/javascript")


@app.get("/coaching.js")
def serve_coaching_js() -> FileResponse:
    """Serve the frontend presentation coaching analytics module."""
    return FileResponse(FRONTEND_DIR / "coaching.js", media_type="application/javascript")


@app.get("/capture-worklet.js")
def serve_capture_worklet() -> FileResponse:
    """Serve the AudioWorklet PCM capture processor."""
    return FileResponse(FRONTEND_DIR / "capture-worklet.js", media_type="application/javascript")


@app.get("/favicon.ico")
def serve_favicon() -> Response:
    """Serve an inline SVG favicon to prevent browser 404 noise."""
    return Response(content=FAVICON_SVG, media_type="image/svg+xml")


class TranscriptEvaluation(BaseModel):
    """Request payload for standalone reference vs. transcript accuracy evaluation."""

    reference: str = Field(max_length=80_000)
    transcript: str = Field(max_length=80_000)


class CoachingPoint(BaseModel):
    """Single presentation point with comma-separated keywords."""

    name: str = Field(default="", max_length=200)
    words: str = Field(default="", max_length=1000)


class CoachingEvaluationRequest(BaseModel):
    """Request payload for combined accuracy, keyword F1, and pace evaluation."""

    reference: str = Field(max_length=80_000)
    transcript: str = Field(max_length=80_000)
    language: str = Field(default="id", max_length=16)
    duration_s: Optional[float] = Field(default=None, ge=0.0)
    pace_min: Optional[int] = Field(default=None, ge=50, le=240)
    pace_max: Optional[int] = Field(default=None, ge=65, le=260)
    points: list[CoachingPoint] = Field(default_factory=list, max_length=100)


@app.get("/api/status")
def get_status() -> dict[str, Any]:
    """Return runtime status, loaded engines, pace bands, and live streaming defaults."""
    try:
        find_ffmpeg()
        ffmpeg_ok = True
    except FileNotFoundError:
        ffmpeg_ok = False
    return {
        "device": DEVICE,
        "compute_type": COMPUTE_TYPE,
        "cpu_threads": CPU_THREADS,
        "default_engine": "auto",
        "default_language": "id",
        "engine_by_language": ENGINE_BY_LANGUAGE,
        "available_engines": list(ALL_ENGINES),
        "streaming_engines_loaded": get_loaded_streaming_engines(),
        "streaming_engine_loaded": is_default_streaming_loaded(),
        "default_live_model": DEFAULT_LIVE_MODEL,
        "available_model_sizes": VALID_MODEL_SIZES,
        "loaded_whisper_models": get_loaded_whisper_sizes(),
        "deepfilter_loaded": is_deepfilter_loaded(),
        "vad_engine": "silero-vad",
        "ffmpeg_available": ffmpeg_ok,
        "pace_bands": PACE_BANDS,
    }


def _validate_alignment_budget(reference: str, transcript: str) -> None:
    """Validate non-empty reference and Levenshtein alignment size budget."""
    norm_ref = normalize_text(reference)
    norm_hyp = normalize_text(transcript)
    # Word and character Levenshtein alignment scale with the product of lengths.
    if len(norm_ref) * len(norm_hyp) > 4_000_000:
        raise HTTPException(400, "Use a shorter excerpt to calculate WER and CER.")
    if not norm_ref:
        raise HTTPException(400, "The reference transcript must contain at least one word.")


@app.post("/api/evaluate")
def evaluate_transcript(input_text: TranscriptEvaluation) -> dict[str, Any]:
    """Compute WER, CER, MER, accuracy, and word alignment for two transcripts."""
    _validate_alignment_budget(input_text.reference, input_text.transcript)
    result = compute_text_metrics(input_text.reference, input_text.transcript)
    if result is None:
        raise HTTPException(400, "The reference transcript must contain at least one word.")
    return result


@app.post("/api/evaluate_coaching")
def evaluate_coaching_endpoint(payload: CoachingEvaluationRequest) -> dict[str, Any]:
    """Evaluate ASR accuracy, keyword P/R/F1, and speaking pace against reference."""
    _validate_alignment_budget(payload.reference, payload.transcript)
    if payload.pace_min is not None or payload.pace_max is not None:
        if payload.pace_min is None or payload.pace_max is None or (payload.pace_max - payload.pace_min) < 15:
            raise HTTPException(400, "Rentang tempo kustom harus valid (selisih minimal 15 kata/menit).")
    points = [p.model_dump() for p in payload.points]
    return evaluate_coaching(
        payload.reference,
        payload.transcript,
        language=payload.language,
        duration_s=payload.duration_s,
        points=points,
        pace_min=payload.pace_min,
        pace_max=payload.pace_max,
    )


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


@app.websocket("/ws/caption")
async def caption_websocket(websocket: WebSocket) -> None:
    """Real-time audio streaming WebSocket endpoint for Pelatih Presentasi."""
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


if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)
