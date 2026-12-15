"""Server lokal untuk Pelatih Presentasi. Jalankan: python serve.py --buka"""

import json
import sys
import threading
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import engine

PORT = 8020
ORIGINS = {f"http://localhost:{PORT}", f"http://127.0.0.1:{PORT}"}
PAGES = {"/", "/index.html", "/styles.css", "/app.js", "/worker.js", "/capture.js"}
MAX_AUDIO = 16000 * 4 * 30  # 30 detik


class Handler(SimpleHTTPRequestHandler):
    # Windows kadang mendaftarkan .js sebagai text/plain, dan browser menolak worker seperti itu.
    extensions_map = {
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
            self.reply(200, {"available": engine.AVAILABLE})
        elif path in PAGES:
            super().do_GET()
        else:
            self.send_error(404)

    def do_POST(self):
        url = urlsplit(self.path)
        query = {key: values[0] for key, values in parse_qs(url.query).items()}
        length = int(self.headers.get("Content-Length") or 0)
        # Situs lain yang terbuka di browser tidak boleh memakai mesin ini.
        if self.headers.get("Origin") not in ORIGINS or length > MAX_AUDIO or not engine.AVAILABLE:
            self.close_connection = True
            return self.reply(403, {"error": "Permintaan ditolak."})
        body = self.rfile.read(length)
        try:
            if url.path == "/engine/load":
                self.reply(200, engine.load(query.get("size")))
            elif url.path == "/engine/transcribe":
                language = "en" if query.get("language") == "en" else "id"
                self.reply(200, engine.transcribe(body, language, query.get("final") == "1"))
            else:
                self.reply(404, {"error": "Tidak ditemukan."})
        except ConnectionError:
            pass  # latihan dibatalkan dari browser
        except Exception as error:
            self.reply(500, {"error": str(error)})

    def log_message(self, *args):
        pass


class Server(ThreadingHTTPServer):
    allow_reuse_address = False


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
    print(f"Pelatih Presentasi jalan di {url}\nBuka di Chrome atau Edge. Tutup jendela ini untuk berhenti.", flush=True)
    if open_browser:
        threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
