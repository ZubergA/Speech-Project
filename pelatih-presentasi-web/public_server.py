"""Loopback-only ASGI entry point for Tailscale Funnel. Run with one Uvicorn worker."""

import asyncio
import json
import logging
import re
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from uuid import UUID

import numpy as np
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect, Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Route

import serve

ROOT = Path(__file__).resolve().parent
HEADERS = {
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Embedder-Policy": "credentialless",
    "X-Content-Type-Options": "nosniff",
    "Content-Security-Policy": "frame-ancestors 'none'; base-uri 'none'; object-src 'none'",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
}
LIMITS = {"base": 1}
IDLE_SECONDS = 45
MAX_BYTES = 13 * 16000 * 4
AUDIO_PATHS = {"/engine/transcribe": "base"}


def funnel_host() -> str:
    status = subprocess.check_output(["/usr/bin/tailscale", "status", "--json", "--self"], timeout=8)
    host = json.loads(status)["Self"]["DNSName"].rstrip(".").lower()
    if not re.fullmatch(r"[a-z0-9-]+\.[a-z0-9-]+\.ts\.net", host):
        raise RuntimeError("Missing Tailscale DNS name")
    return host


@dataclass
class Budget:
    rate: float
    burst: float
    updated: float = field(default_factory=time.monotonic)
    tokens: float = field(init=False)

    def __post_init__(self):
        self.tokens = self.burst

    def take(self, cost: float = 1) -> bool:
        now = time.monotonic()
        self.tokens = min(self.burst, self.tokens + (now - self.updated) * self.rate)
        self.updated = now
        if self.tokens < cost:
            return False
        self.tokens -= cost
        return True


@dataclass
class Practice:
    model: str
    last: float = field(default_factory=time.monotonic)
    busy: bool = False
    packets: Budget = field(default_factory=lambda: Budget(16, 24))


def error(status: int) -> JSONResponse:
    headers = HEADERS
    if status == 429:
        headers = {**HEADERS, "Retry-After": "2"}
    return JSONResponse({"error": "server-busy" if status == 429 else "invalid-request"}, status, headers)


async def read_audio(request: Request) -> bytes:
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > MAX_BYTES:
            raise OverflowError("Audio too large")
        body.extend(chunk)
    return bytes(body)


def validate(path: str, query: dict[str, str], body: bytes) -> str:
    session = query.get("session", "")
    if str(UUID(session)) != session or query.get("language") not in ("auto", "id", "en"):
        raise ValueError("Invalid session or language")
    model = AUDIO_PATHS.get(path, query.get("size", ""))
    if model not in LIMITS or query.get("size", model) != model:
        raise ValueError("Invalid model")
    if query.get("device") not in ("auto", "cpu", None) or query.get("final", "0") not in ("0", "1"):
        raise ValueError("Invalid inference options")
    if path in AUDIO_PATHS:
        samples = np.frombuffer(body, dtype="<f4")
        if not samples.size or not np.isfinite(samples).all() or (np.abs(samples) > 16).any():
            raise ValueError("Invalid samples")
    elif body:
        raise ValueError("Unexpected audio")
    return model


class PublicAPI:
    def __init__(self, host: str):
        self.hosts = {host, "localhost:8020", "127.0.0.1:8020"}
        self.origins = serve.ORIGINS | {"https://" + host}
        self.sessions: dict[str, Practice] = {}
        self.requests = Budget(60, 120)
        self.starts = Budget(1, 6)
        self.whisper = Budget(2, 4)

    async def page(self, request: Request) -> Response:
        if request.headers.get("host") not in self.hosts:
            return error(403)
        path = request.scope["path"]
        if path == "/engine":
            return JSONResponse({"available": True, "public": True}, headers=HEADERS)
        if path not in serve.PAGES or path.endswith(".pdf"):
            return error(404)
        file = ROOT / (path[1:] or "index.html")
        return FileResponse(file, headers=HEADERS)

    async def post(self, request: Request) -> Response:
        if request.headers.get("host") not in self.hosts or request.headers.get("origin") not in self.origins:
            return error(403)
        if not self.requests.take():
            return error(429)
        path = request.scope["path"]
        length = request.headers.get("content-length", "0")
        if not re.fullmatch(r"[0-9]{1,7}", length) or int(length) > MAX_BYTES:
            return error(413)
        try:
            body = await asyncio.wait_for(read_audio(request), 10)
            if "content-length" in request.headers and len(body) != int(length):
                return error(400)
            return await self.process(path, dict(request.query_params), body)
        except OverflowError:
            return error(413)
        except (ValueError, ClientDisconnect):
            return error(400)
        except TimeoutError:
            return error(408)
        except RuntimeError:
            logging.getLogger(__name__).exception("Recognition failed on %s", path)
            return error(503)

    def claim(self, key: str, model: str, path: str) -> Practice | None:
        session = self.sessions.get(key)
        if (path == "/engine/load" or not session) and not self.starts.take():
            return None
        if session is None:
            if sum(s.model == model for s in self.sessions.values()) >= LIMITS[model]:
                return None
            session = Practice(model)
        if session.model != model or session.busy or not session.packets.take():
            return None
        if path == "/engine/transcribe" and not self.whisper.take():
            return None
        self.sessions[key] = session
        session.busy = True
        return session

    async def process(self, path: str, query: dict[str, str], body: bytes) -> Response:
        key = query.get("session", "")
        now = time.monotonic()
        stale = [k for k, s in self.sessions.items() if not s.busy and now - s.last > IDLE_SECONDS]
        for expired in stale:
            del self.sessions[expired]
        if path == "/engine/cancel":
            if key in self.sessions and not self.sessions[key].busy:
                del self.sessions[key]
            return JSONResponse({}, headers=HEADERS)
        model = validate(path, query, body)
        session = self.claim(key, model, path)
        if session is None:
            return error(429)
        try:
            result = await run_in_threadpool(serve.inference, path, query, body)
            return JSONResponse(result, headers=HEADERS)
        except Exception:
            self.sessions.pop(key, None)
            raise
        finally:
            session.busy = False
            session.last = time.monotonic()


def create_app() -> Starlette:
    api = PublicAPI(funnel_host())
    serve.engine.load("base", cpu=True)
    paths = [*AUDIO_PATHS, "/engine/load", "/engine/cancel"]
    routes = [Route(path, api.post, methods=["POST"]) for path in paths]
    return Starlette(routes=[*routes, Route("/{path:path}", api.page, methods=["GET"])])
