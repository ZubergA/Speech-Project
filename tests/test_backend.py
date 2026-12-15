"""Unit and live Uvicorn integration tests for the Pelatih Presentasi backend."""

import asyncio
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from typing import Any
import unittest
import urllib.error
import urllib.request

import numpy as np
import websockets

ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from audio_utils import time_stretch_48k  # noqa: E402
import benchmark  # noqa: E402
from coaching import (  # noqa: E402
    PACE_BANDS,
    compute_keyword_metrics,
    compute_pace_profile,
    distribute_word_timings,
    estimate_syllables,
    evaluate_coaching,
    evaluate_points,
    find_keyword_hits,
    get_pace_band,
    match_word,
    normalize_text_tokens,
    parse_point_keys,
    stem_candidates,
)
from streaming import StreamConfig, StreamingSession  # noqa: E402
from streaming_asr import StreamDelta  # noqa: E402


def _free_port() -> int:
    """Bind an ephemeral localhost TCP port and return its number."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _http_request(
    url: str, method: str = "GET", json_body: dict[str, Any] | None = None
) -> tuple[int, str]:
    """Perform an HTTP request using urllib.request and return (status, body)."""
    data = json.dumps(json_body).encode("utf-8") if json_body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", errors="replace")


def _wait_for_server(base_url: str, proc: subprocess.Popen[str]) -> None:
    """Wait until GET /api/status returns HTTP 200 or raise if server exits."""
    deadline = time.monotonic() + 20.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            stderr = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"Uvicorn exited early ({proc.returncode}): {stderr}")
        try:
            status, _ = _http_request(f"{base_url}/api/status")
            if status == 200:
                return
        except (urllib.error.URLError, OSError):
            time.sleep(0.2)
    raise TimeoutError("Timed out waiting for Uvicorn /api/status.")


def _generate_pcm16_speech_like(duration_s: float = 1.2, sample_rate: int = 48000) -> bytes:
    """Generate a modulated 48 kHz PCM16 test tone with onset and silence tail."""
    n = int(duration_s * sample_rate)
    t = np.arange(n, dtype=np.float32) / float(sample_rate)
    env = np.where((t >= 0.1) & (t <= duration_s - 0.25), 0.35, 0.01).astype(np.float32)
    wave = env * (0.6 * np.sin(2.0 * np.pi * 220.0 * t) + 0.4 * np.sin(2.0 * np.pi * 440.0 * t))
    pcm16 = (np.clip(wave, -1.0, 1.0) * 32767.0).astype("<i2")
    return pcm16.tobytes()


class CoachingUnitTests(unittest.TestCase):
    """Unit tests covering Indonesian/English morphology, WPM math, keyword F1, and timings."""

    def test_normalize_and_syllables(self) -> None:
        self.assertEqual(normalize_text_tokens("  Halo, AI—Bubble! 2026? "), "halo ai bubble 2026")
        self.assertEqual(estimate_syllables("subsidi energi"), 6)
        self.assertEqual(estimate_syllables("ai 2026"), 2)

    def test_indonesian_morphology_and_nasal_restoration(self) -> None:
        self.assertIn("subsidi", stem_candidates("disubsidi"))
        self.assertIn("subsidi", stem_candidates("menyubsidi"))
        self.assertIn("rugi", stem_candidates("merugi"))
        self.assertIn("rugi", stem_candidates("kerugian"))
        self.assertIn("naik", stem_candidates("kenaikan"))
        self.assertIn("naik", stem_candidates("menaikkan"))
        self.assertEqual(match_word("disubsidi", "subsidi"), 2)
        self.assertEqual(match_word("menyubsidi", "subsidi"), 2)
        self.assertEqual(match_word("merugi", "rugi"), 2)
        self.assertEqual(match_word("kerugian", "rugi"), 2)
        self.assertEqual(match_word("kenaikan", "naik"), 2)
        self.assertEqual(match_word("menaikkan", "naik"), 2)
        self.assertEqual(match_word("menulis", "tulis"), 2)
        self.assertEqual(match_word("memakai", "pakai"), 2)
        self.assertEqual(match_word("mengirim", "kirim"), 2)
        self.assertEqual(match_word("studied", "study"), 2)
        self.assertEqual(match_word("training", "train"), 2)
        self.assertEqual(stem_candidates("ai"), {"ai"})
        self.assertTrue(all(len(s) >= 3 for s in stem_candidates("diakanlah")))

    def test_fuzzy_length_guard(self) -> None:
        self.assertEqual(match_word("subsidy", "subsidi"), 1)
        self.assertEqual(match_word("buble", "bubble"), 1)
        self.assertEqual(match_word("riset", "reset"), 1)
        self.assertEqual(match_word("naik", "baik"), 0)
        self.assertEqual(match_word("rugi", "lagi"), 0)
        self.assertEqual(match_word("data", "kata"), 0)
        self.assertEqual(match_word("bisa", "biasa"), 0)

    def test_keyword_metrics_and_evaluate_points(self) -> None:
        points = [
            {"name": "Subsidi", "words": "bubble, subsidi"},
            {"name": "Rugi", "words": "rugi, company"},
            {"name": "Resource", "words": "resource, lemah, naik"},
        ]
        self.assertEqual(parse_point_keys(points[0]), [["bubble"], ["subsidi"]])
        ref = "AI sekarang disubsidi besar namun resource makin naik"
        hyp = "AI sekarang menyubsidi besar sehingga company rugi terus"
        metrics = compute_keyword_metrics(points, ref, hyp)
        self.assertEqual((metrics["tp"], metrics["fp"], metrics["fn"]), (1, 1, 1))
        self.assertAlmostEqual(metrics["precision_pct"], 50.0)
        self.assertAlmostEqual(metrics["recall_pct"], 50.0)
        self.assertAlmostEqual(metrics["f1_pct"], 50.0)

        timed_words = [{"text": w, "t": i * 0.5} for i, w in enumerate(hyp.split())]
        hits = find_keyword_hits(timed_words, parse_point_keys(points[0]))
        self.assertTrue(hits and hits[0]["exact"])
        eval_pts = evaluate_points(points, timed_words)
        self.assertTrue(eval_pts[0]["detected"] and eval_pts[1]["detected"])
        self.assertFalse(eval_pts[2]["detected"])

    def test_pace_profile_bands_and_pause_trimming(self) -> None:
        self.assertEqual(PACE_BANDS["id"], {"min": 100, "max": 145})
        self.assertEqual(PACE_BANDS["en"], {"min": 115, "max": 155})
        first_half = [{"text": f"kata{i}", "t": 0.5 + i * 0.5} for i in range(10)]
        second_half = [{"text": f"lagi{i}", "t": 11.0 + i * 0.5} for i in range(10)]
        profile = compute_pace_profile(first_half + second_half, duration_s=16.5, language="id")
        self.assertIsNotNone(profile["average_wpm"])
        self.assertIsNotNone(profile["raw_wpm"])
        self.assertGreater(profile["average_wpm"], profile["raw_wpm"])
        self.assertGreater(profile["pause_ratio_pct"], 20.0)
        self.assertGreater(profile["articulation_sps"], 1.0)
        self.assertEqual(profile["comfort_band"], PACE_BANDS["id"])

        mid_fast = [{"text": "cepat", "t": 0.4 * i + 0.4} for i in range(28)]  # ~150 WPM
        id_prof = compute_pace_profile(mid_fast, duration_s=12.0, language="id")
        en_prof = compute_pace_profile(mid_fast, duration_s=12.0, language="en")
        self.assertTrue(len(id_prof["fast_ranges"]) >= 1)
        self.assertEqual(en_prof["fast_ranges"], [])

        self.assertEqual(get_pace_band("id", 120, 150), {"min": 120, "max": 150})
        with self.assertRaises(ValueError):
            get_pace_band("id", 120, 130)
        with self.assertRaises(ValueError):
            get_pace_band("id", 120, None)
        custom_prof = compute_pace_profile(mid_fast, duration_s=12.0, language="id", pace_min=160, pace_max=190)
        self.assertEqual(custom_prof["comfort_band"], {"min": 160, "max": 190})
        self.assertEqual(custom_prof["fast_ranges"], [])

    def test_python_js_pace_parity_and_benchmark_language_filter(self) -> None:
        words = [
            *[{"text": "presentasi", "t": 1.1 + i * 0.43} for i in range(11)],
            *[{"text": "subsidi", "t": 9.2 + i * 0.47} for i in range(11)],
        ]
        duration_s = 16.3
        custom = (118, 152)
        py_prof = compute_pace_profile(words, duration_s, language="id", pace_min=custom[0], pace_max=custom[1])
        node_script = (
            'import { computePaceSeries } from "./frontend/coaching.js";'
            'const input = JSON.parse(process.argv[1]);'
            'console.log(JSON.stringify(computePaceSeries(input.words, input.dur, "id", input.band)));'
        )
        proc = subprocess.run(
            ["node", "-e", node_script, json.dumps({"words": words, "dur": duration_s, "band": {"min": custom[0], "max": custom[1]}})],
            cwd=str(ROOT_DIR),
            capture_output=True,
            text=True,
            check=True,
        )
        js_prof = json.loads(proc.stdout)
        self.assertEqual(py_prof["series"], js_prof["pace"])
        self.assertEqual(py_prof["fast_ranges"], js_prof["fast"])
        self.assertEqual(py_prof["average_wpm"], js_prof["average_wpm"])
        self.assertEqual(py_prof["raw_wpm"], js_prof["raw_wpm"])
        self.assertEqual(py_prof["pause_ratio_pct"], js_prof["pause_ratio_pct"])
        self.assertEqual(py_prof["articulation_sps"], js_prof["articulation_sps"])
        self.assertEqual(py_prof["comfort_band"], js_prof["comfort_band"])

        self.assertEqual(benchmark._engines_for_case("all", "base", "id"), ["zipformer_id", "whisper_base"])
        self.assertEqual(
            benchmark._engines_for_case("all", "base", "en"),
            ["moonshine_small_en", "moonshine_medium_en", "zipformer_en", "whisper_base"],
        )
        self.assertEqual(benchmark._engines_for_case("whisper", "small", "id"), ["whisper_small"])

    def test_distribute_word_timings_and_evaluate_coaching(self) -> None:
        voiced = [(1.0, 2.0), (5.0, 6.0)]
        words = distribute_word_timings("satu presentasi singkat selesai", 0.0, 7.0, voiced)
        self.assertEqual(len(words), 4)
        for item in words:
            in_first = 1.0 <= item["t"] <= 2.0
            in_second = 5.0 <= item["t"] <= 6.0
            self.assertTrue(in_first or in_second, f"Timestamp {item} fell inside silence gap")
        self.assertEqual([w["t"] for w in words], sorted(w["t"] for w in words))

        fallback = distribute_word_timings("dua kata", 2.0, 4.0, [])
        self.assertTrue(all(2.0 <= w["t"] <= 4.0 for w in fallback))

        ev = evaluate_coaching(
            "AI sekarang disubsidi",
            "AI sekarang menyubsidi cepat",
            language="id",
            duration_s=6.0,
            points=[{"name": "Subsidi", "words": "subsidi"}],
        )
        self.assertEqual(ev["keyword_metrics"]["f1_pct"], 100.0)
        self.assertAlmostEqual(ev["pace_metrics"]["ref_wpm"], 30.0)
        self.assertAlmostEqual(ev["pace_metrics"]["hyp_wpm"], 40.0)
        self.assertAlmostEqual(ev["pace_metrics"]["wpm_error"], 10.0)
        self.assertAlmostEqual(ev["pace_metrics"]["wpm_abs_error"], 10.0)
        self.assertEqual(StreamConfig().language, "id")

    def test_streaming_session_emits_word_timings_and_voiced_s(self) -> None:
        events: list[dict[str, Any]] = []

        async def _emit(ev: dict[str, Any]) -> None:
            events.append(ev)

        async def _run() -> None:
            sess = StreamingSession(_emit)
            try:
                sess._session_samples_48k = 96000  # 2.0s
                sess._native_voiced_spans = [(0.2, 0.8), (1.1, 1.8)]
                sess._native_line_start_sample = 0
                sess._native_line_end_sample = 96000
                await sess._emit_native_delta(
                    StreamDelta(kind="partial", line_id=1, text="subsidi energi", decode_ms=12.0),
                    snr_db=18.0, denoise_ms=0.0, hop_s=0.1, flush_ts=None,
                    batch_start_sample=0, batch_end_sample=96000,
                )
                await sess._emit_native_delta(
                    StreamDelta(kind="partial", line_id=1, text="subsidi energi bersih", decode_ms=11.0),
                    snr_db=18.0, denoise_ms=0.0, hop_s=0.1, flush_ts=None,
                    batch_start_sample=0, batch_end_sample=96000,
                )
                await sess._emit_native_delta(
                    StreamDelta(kind="final", line_id=1, text="subsidi energi bersih", decode_ms=10.0),
                    snr_db=18.0, denoise_ms=0.0, hop_s=0.1, flush_ts=None,
                    batch_start_sample=0, batch_end_sample=96000,
                )
            finally:
                await sess.close()

        asyncio.run(_run())
        partials = [e for e in events if e.get("type") == "partial"]
        finals = [e for e in events if e.get("type") == "final"]
        self.assertEqual(len(partials), 2)
        self.assertIn("audio_start_s", partials[1])
        self.assertIn("audio_end_s", partials[1])
        self.assertEqual([w["text"] for w in partials[1]["confirmed_words"]], ["subsidi", "energi"])
        self.assertEqual([w["text"] for w in partials[1]["provisional_words"]], ["bersih"])
        self.assertEqual(len(finals), 1)
        self.assertAlmostEqual(finals[0]["voiced_s"], 1.3, places=2)
        self.assertEqual([w["text"] for w in finals[0]["words"]], ["subsidi", "energi", "bersih"])
        for w in finals[0]["words"]:
            self.assertTrue((0.2 <= w["t"] <= 0.8) or (1.1 <= w["t"] <= 1.8))


class AudioUtilsTests(unittest.TestCase):
    """Tests for pitch-preserving ffmpeg atempo stretching."""

    def test_time_stretch_48k_normal_and_chained(self) -> None:
        sr = 48000
        dur = 2.0
        t = np.arange(int(sr * dur), dtype=np.float32) / float(sr)
        sine = (0.4 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
        for speed in (1.25, 0.4, 2.5):
            stretched = time_stretch_48k(sine, speed, sample_rate=sr)
            expected = len(sine) / speed
            self.assertLess(abs(len(stretched) - expected) / expected, 0.08)
        with self.assertRaises(ValueError):
            time_stretch_48k(sine, 0.0)


class LiveServerIntegrationTests(unittest.TestCase):
    """Live Uvicorn HTTP + WebSocket integration tests on an ephemeral port."""

    def test_http_routes_and_ws_caption_session(self) -> None:
        port = _free_port()
        base_http = f"http://127.0.0.1:{port}"
        ws_url = f"ws://127.0.0.1:{port}/ws/caption"
        env = {**os.environ, "DISABLE_STARTUP_PRELOAD": "1"}
        proc = subprocess.Popen(
            [
                sys.executable, "-m", "uvicorn", "app:app",
                "--app-dir", str(BACKEND_DIR),
                "--host", "127.0.0.1", "--port", str(port),
                "--log-level", "warning",
            ],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            _wait_for_server(base_http, proc)
            code_root, html_root = _http_request(f"{base_http}/")
            self.assertEqual(code_root, 200)
            self.assertIn("Pelatih Presentasi", html_root)

            code_eval_page, _ = _http_request(f"{base_http}/eval")
            self.assertEqual(code_eval_page, 404)
            code_transcribe, _ = _http_request(f"{base_http}/api/transcribe", method="POST")
            self.assertEqual(code_transcribe, 404)

            code_overlay, _ = _http_request(f"{base_http}/overlay")
            self.assertEqual(code_overlay, 404)
            code_script, _ = _http_request(f"{base_http}/script.js")
            self.assertEqual(code_script, 404)

            code_status, body_status = _http_request(f"{base_http}/api/status")
            self.assertEqual(code_status, 200)
            status_json = json.loads(body_status)
            self.assertEqual(status_json["pace_bands"], PACE_BANDS)
            self.assertNotIn("active_overlay_clients", status_json)

            code_eval, body_eval = _http_request(
                f"{base_http}/api/evaluate",
                method="POST",
                json_body={"reference": "selamat pagi semua", "transcript": "selamat pagi"},
            )
            self.assertEqual(code_eval, 200)
            self.assertIn("wer_pct", json.loads(body_eval))

            code_coach, body_coach = _http_request(
                f"{base_http}/api/evaluate_coaching",
                method="POST",
                json_body={
                    "reference": "AI sekarang disubsidi besar",
                    "transcript": "AI sekarang menyubsidi besar",
                    "language": "id",
                    "duration_s": 4.0,
                    "points": [{"name": "Subsidi", "words": "subsidi"}],
                },
            )
            self.assertEqual(code_coach, 200)
            coach_json = json.loads(body_coach)
            self.assertEqual(coach_json["keyword_metrics"]["f1_pct"], 100.0)
            self.assertEqual(coach_json["pace_metrics"]["comfort_band"], PACE_BANDS["id"])

            code_custom, body_custom = _http_request(
                f"{base_http}/api/evaluate_coaching",
                method="POST",
                json_body={
                    "reference": "AI sekarang disubsidi besar",
                    "transcript": "AI sekarang menyubsidi besar",
                    "language": "id",
                    "duration_s": 4.0,
                    "pace_min": 120,
                    "pace_max": 150,
                    "points": [{"name": "Subsidi", "words": "subsidi"}],
                },
            )
            self.assertEqual(code_custom, 200)
            self.assertEqual(json.loads(body_custom)["pace_metrics"]["comfort_band"], {"min": 120, "max": 150})

            code_bad_pace, _ = _http_request(
                f"{base_http}/api/evaluate_coaching",
                method="POST",
                json_body={
                    "reference": "AI sekarang disubsidi besar",
                    "transcript": "AI sekarang menyubsidi besar",
                    "pace_min": 120,
                    "pace_max": 125,
                },
            )
            self.assertEqual(code_bad_pace, 400)

            events = asyncio.run(self._run_ws_session(ws_url))
            has_ready = any(e.get("type") == "status" and e.get("state") == "ready" for e in events)
            has_telemetry = any(e.get("type") == "telemetry" for e in events)
            has_summary = any(e.get("type") == "session_summary" for e in events)
            self.assertTrue(has_ready, f"Missing status:ready in {events}")
            self.assertTrue(has_telemetry, f"Missing telemetry in {events}")
            self.assertTrue(has_summary, f"Missing session_summary in {events}")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
            if proc.stdout:
                proc.stdout.close()
            if proc.stderr:
                proc.stderr.close()

    async def _run_ws_session(self, ws_url: str) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        pcm_bytes = _generate_pcm16_speech_like(duration_s=1.0, sample_rate=48000)
        chunk_bytes = 4096  # 2048 PCM16 samples
        async with websockets.connect(ws_url, open_timeout=15) as ws:
            await ws.send(json.dumps({
                "type": "start",
                "language": "id",
                "engine": "auto",
                "denoise_mode": "off",
                "sample_rate": 48000,
            }))
            while True:
                msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=30))
                events.append(msg)
                if msg.get("type") == "status" and msg.get("state") == "ready":
                    break
                if msg.get("type") == "error":
                    raise RuntimeError(f"Server WS error: {msg}")
            for i in range(0, len(pcm_bytes), chunk_bytes):
                await ws.send(pcm_bytes[i : i + chunk_bytes])
                await asyncio.sleep(0.025)
            await ws.send(json.dumps({"type": "stop"}))
            deadline = time.monotonic() + 20.0
            while time.monotonic() < deadline:
                msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=15))
                events.append(msg)
                if msg.get("type") == "status" and msg.get("state") == "stopped":
                    break
        return events


if __name__ == "__main__":
    unittest.main(verbosity=2)
