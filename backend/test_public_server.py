"""Public deployment checks with inference mocked. No network or model downloads."""

import unittest
from unittest.mock import patch
from uuid import uuid4

from starlette.testclient import TestClient

import public_server as server

HOST = "coach.example.ts.net"
ORIGIN = "https://" + HOST


class DeploymentTests(unittest.TestCase):
    def setUp(self):
        for name in ("funnel_host", "serve.engine.load", "serve.inference"):
            mock = patch("public_server." + name, return_value=HOST if name == "funnel_host" else {})
            mock.start()
            self.addCleanup(mock.stop)
        self.client = TestClient(server.create_app(), base_url=ORIGIN, headers={"origin": ORIGIN})
        self.addCleanup(self.client.close)

    def post(self, path="load", key=None, model="base", language="auto", audio=b"", **kwargs):
        params = {"session": key or str(uuid4()), "size": model, "language": language, "device": "cpu"}
        return self.client.post("/engine/" + path, params=params, content=audio, **kwargs)

    def test_allowlist(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(self.client.get("/engine").json(), {"available": True, "public": True})
        for blocked in ("/serve.py", "/PRESENTASI.pdf", "/.env", "/bukti/", "/bukti/id-original-base.json"):
            self.assertEqual(self.client.get(blocked).status_code, 404)
            self.assertEqual(self.client.head(blocked).status_code, 404)
        self.assertEqual(self.client.get("/engine", headers={"host": "other.example"}).status_code, 403)
        for origin in ("null", ORIGIN + ".example", "http://" + HOST):
            self.assertEqual(self.post(headers={"origin": origin}).status_code, 403)
        first = str(uuid4())
        self.assertEqual(self.post(key=first).status_code, 200)
        self.assertEqual(self.post("cancel", key=first).status_code, 200)
        self.assertEqual(self.post(language="id").status_code, 200)

    def test_request_validation(self):
        self.assertEqual(self.post(key="invalid").status_code, 400)
        self.assertEqual(self.post(language="xx").status_code, 400)
        self.assertEqual(self.post(model="small").status_code, 400)
        self.assertEqual(self.post(model="zipformer").status_code, 400)
        self.assertEqual(self.post("transcribe", audio=b"").status_code, 400)
        self.assertEqual(self.post("transcribe", audio=b"bad").status_code, 400)
        self.assertEqual(self.post("transcribe", audio=bytes(server.MAX_BYTES + 1)).status_code, 413)
        self.assertEqual(self.post("transcribe", audio=b"\xff" * 4).status_code, 400)
        server.serve.inference.assert_not_called()

    def test_slot_capacity_cancel_and_idle_release(self):
        first = str(uuid4())
        self.assertEqual(self.post(key=first).status_code, 200)
        self.assertEqual(self.post().status_code, 429)
        self.assertEqual(self.post("cancel", first).status_code, 200)
        self.assertEqual(self.post().status_code, 200)
        with patch.object(server, "IDLE_SECONDS", 0):
            self.assertEqual(self.post().status_code, 200)

    def test_load_rate_limit(self):
        first = str(uuid4())
        for _ in range(6):
            self.assertEqual(self.post(key=first).status_code, 200)
        response = self.post(key=first)
        self.assertEqual(response.status_code, 429)
        self.assertEqual(response.headers["retry-after"], "2")
        self.assertEqual(self.post("cancel", first).status_code, 200)

    def test_single_inflight_and_whisper_budget(self):
        api = server.PublicAPI(HOST)
        path = "/engine/transcribe"
        slot = api.claim("one", "base", path)
        self.assertIsNotNone(slot)
        self.assertIsNone(api.claim("one", "base", path))
        for _ in range(3):
            slot.busy = False
            self.assertIsNotNone(api.claim("one", "base", path))
        slot.busy = False
        self.assertIsNone(api.claim("one", "base", path))
