"""Server lokal untuk Pelatih Presentasi. Jalankan: python serve.py --buka"""

import json
import logging
import sys
import threading
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar
from urllib.parse import parse_qs, urlsplit

import engine
import zipformer

PORT = 8020
ORIGINS = {f"http://localhost:{PORT}", f"http://127.0.0.1:{PORT}"}
PAGES = {"/", "/index.html", "/styles.css", "/app.js", "/metrics.js", "/worker.js", "/capture.js"}
PAGES.update({"/PRESENTASI.pdf", "/bukti/id-original-base.json", "/bukti/id-original-zipformer.json"})
MAX_AUDIO = 16000 * 4 * 30  # 30 detik


def inference(path: str, query: dict[str, str], body: bytes) -> dict | None:
    language = query.get("language", "id")
    size = query.get("size")
    final = query.get("final") == "1"
    session = query.get("session", "")
    if language not in ("id", "en"):
        raise ValueError("Invalid language.")
    if path == "/engine/cancel":
        return zipformer.cancel(session)
    if path == "/engine/stream" and zipformer.AVAILABLE:
        return zipformer.feed(session, language, int(query.get("offset", "-1")), body, final)
    if path == "/engine/load" and size == "zipformer":
        return zipformer.load(language, engine.CPU_THREADS)
    if not engine.AVAILABLE:
        raise RuntimeError("Whisper unavailable.")
    if path == "/engine/load":
        return engine.load(size, query.get("device") == "cpu")
    if path == "/engine/transcribe":
        return engine.transcribe(body, language, final, size, query.get("device"))
    return None


class Handler(SimpleHTTPRequestHandler):
    # Windows kadang mendaftarkan .js sebagai text/plain, dan browser menolak worker seperti itu.
    extensions_map: ClassVar[dict[str, str]] = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".js": "text/javascript",
        ".css": "text/css",
        ".html": "text/html; charset=utf-8",
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(Path(__file__).resolve().parent), **kwargs)

    def end_headers(self):
        # Dua header pertama membuka multi-thread, supaya Whisper di CPU lebih cepat.
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "credentialless")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def reply(self, status, data):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/engine":
            self.reply(200, {"available": engine.AVAILABLE, "zipformer": zipformer.AVAILABLE})
        elif path in PAGES:
            super().do_GET()
        else:
            self.send_error(404)

    def do_POST(self):
        url = urlsplit(self.path)
        query = {key: values[0] for key, values in parse_qs(url.query).items()}
        raw = self.headers.get("Content-Length", "0")
        length = int(raw) if raw.isascii() and raw.isdigit() and len(raw) <= 8 else MAX_AUDIO + 1
        # Situs lain yang terbuka di browser tidak boleh memakai mesin ini.
        if self.headers.get("Origin") not in ORIGINS or length > MAX_AUDIO:
            self.close_connection = True
            return self.reply(403, {"error": "Permintaan ditolak."})
        body = self.rfile.read(length)
        try:
            result = inference(url.path, query, body)
            if result is None:
                return self.reply(404, {"error": "Tidak ditemukan."})
            self.reply(200, result)
        except ValueError as error:
            self.reply(400, {"error": str(error)})
        except (BrokenPipeError, ConnectionResetError):
            return  # latihan dibatalkan dari browser
        except Exception as error:
            logging.getLogger(__name__).exception("Inference failed on %s", url.path)
            self.reply(500, {"error": str(error)})

    def log_message(self, *args):
        pass


class Server(ThreadingHTTPServer):
    allow_reuse_address = sys.platform != "win32"


if __name__ == "__main__":
    url = f"http://localhost:{PORT}"
    open_browser = "--buka" in sys.argv
    try:
        server = Server(("127.0.0.1", PORT), Handler)
    except OSError:
        print(f"Port {PORT} sudah dipakai. Mungkin aplikasinya sudah jalan di {url}")
        if open_browser:
            webbrowser.open(url)
        sys.exit(1)
    print(
        f"Pelatih Presentasi jalan di {url}\nBuka di Chrome atau Edge. Tutup jendela ini untuk berhenti.",
        flush=True,
    )
    if open_browser:
        threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
