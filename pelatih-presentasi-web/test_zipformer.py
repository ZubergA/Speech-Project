"""Exercise the streaming protocol without downloading model weights."""

import unittest
from unittest.mock import patch
from uuid import uuid4

import zipformer


class Recognizer:
    def create_stream(self):
        return Stream()

    def is_ready(self, stream):
        return False

    def get_result(self, stream):
        return str(stream.samples)


class Stream:
    samples = 0

    def accept_waveform(self, rate, audio):
        assert rate == 16000
        self.samples += len(audio)

    def input_finished(self):
        self.samples -= 12800  # Ignore the right-context padding.


@unittest.skipUnless(zipformer.AVAILABLE, "Install requirements.txt to test streaming")
class StreamingTests(unittest.TestCase):
    def setUp(self):
        self.session = str(uuid4())
        self.audio = bytes(1600 * 4)

        for name, values in [("_models", {"en": Recognizer(), "id": Recognizer()}), ("_segments", {})]:
            mapping = patch.object(zipformer, name, values)
            mapping.start()
            self.addCleanup(mapping.stop)

    def test_isolated_sessions_flush_and_reset(self):
        other = str(uuid4())
        for session in (self.session, other):
            result = zipformer.feed(session, "id", 0, self.audio, False)
            self.assertEqual(result["text"], "1600")
        result = zipformer.feed(self.session, "id", 1600, self.audio, True)
        self.assertEqual(result["text"], "3200")
        result = zipformer.feed(other, "id", 1600, b"", True)
        self.assertEqual(result["text"], "1600")
        self.assertFalse(zipformer._segments)
        result = zipformer.feed(self.session, "id", 0, self.audio, True)
        self.assertEqual(result["text"], "1600")

    def test_invalid_continuations_and_cancellation(self):
        zipformer.feed(self.session, "en", 0, self.audio, False)
        for language, offset in [("en", 0), ("en", 1601), ("id", 1600)]:
            with self.assertRaises(ValueError):
                zipformer.feed(self.session, language, offset, self.audio, False)
        zipformer.cancel(self.session)
        with self.assertRaises(ValueError):
            zipformer.feed(self.session, "en", 1600, self.audio, True)
        self.assertFalse(zipformer._segments)
