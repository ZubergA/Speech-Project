"""Audio decoding, resampling, signal metrics, and synthetic noise helpers."""

import base64
from contextlib import suppress
import io
import logging
import os
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torchaudio

VALID_NOISE_TYPES = ("pink", "white", "fan")
logger = logging.getLogger("pelatih_presentasi")


def find_ffmpeg() -> str:
    """Locate ffmpeg via FFMPEG_PATH, PATH, ~/.local/bin, or imageio-ffmpeg."""
    env_path = os.environ.get("FFMPEG_PATH", "").strip()
    if env_path and Path(env_path).is_file():
        return env_path

    found = shutil.which("ffmpeg")
    if found:
        return found

    local_bin = Path.home() / ".local" / "bin" / "ffmpeg"
    if local_bin.is_file() and os.access(local_bin, os.X_OK):
        return str(local_bin)

    try:
        import imageio_ffmpeg  # type: ignore[import-not-found]
    except ImportError:
        exe = ""
    else:
        try:
            exe = imageio_ffmpeg.get_ffmpeg_exe() or ""
        except (OSError, RuntimeError) as exc:
            logger.debug("imageio_ffmpeg fallback failed: %s", exc)
            exe = ""
    if exe and Path(exe).is_file():
        return exe

    raise FileNotFoundError(
        "ffmpeg executable was not found via FFMPEG_PATH, PATH, ~/.local/bin, or imageio-ffmpeg."
    )


def _run_ffmpeg_decode(ffmpeg_bin: str, input_path: str) -> bytes:
    """Invoke ffmpeg to decode an audio file to 48 kHz mono float32 PCM bytes."""
    proc = subprocess.run(
        [
            ffmpeg_bin, "-y", "-i", input_path,
            "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "1", "-ar", "48000", "pipe:1",
        ],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        err_text = proc.stderr.decode("utf-8", errors="replace").strip()
        last_line = err_text.splitlines()[-1] if err_text else "Unknown ffmpeg error"
        raise RuntimeError(f"Failed to decode audio: {last_line}")
    return proc.stdout


def decode_audio_to_48k_mono(raw_bytes: bytes, suffix: str = ".audio") -> np.ndarray:
    """Decode arbitrary input audio bytes into 48 kHz mono float32 samples via ffmpeg."""
    if not raw_bytes:
        raise ValueError("Uploaded audio file is empty.")
    ffmpeg_bin = find_ffmpeg()
    safe_suffix = suffix if suffix and suffix.startswith(".") else ".audio"
    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=safe_suffix) as tmp:
            tmp.write(raw_bytes)
            tmp_path = tmp.name
        stdout = _run_ffmpeg_decode(ffmpeg_bin, tmp_path)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            with suppress(OSError):
                os.remove(tmp_path)
    audio = np.frombuffer(stdout, dtype=np.float32).copy()
    if audio.size == 0:
        raise ValueError("Decoded audio contains 0 samples.")
    return audio


def pcm16_bytes_to_float32(raw_bytes: bytes) -> np.ndarray:
    """Convert little-endian PCM16 bytes into a 1D float32 array in [-1.0, 1.0]."""
    usable = len(raw_bytes) - (len(raw_bytes) % 2)
    if usable <= 0:
        return np.zeros(0, dtype=np.float32)
    pcm16 = np.frombuffer(raw_bytes[:usable], dtype="<i2")
    return (pcm16.astype(np.float32) / 32768.0).copy()


def resample_audio(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Resample a 1D float32 waveform from src_sr to dst_sr using torchaudio."""
    if audio.size == 0 or src_sr == dst_sr:
        return audio.astype(np.float32, copy=False)
    tensor = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)).unsqueeze(0)
    resampled = torchaudio.functional.resample(tensor, src_sr, dst_sr)
    return resampled.squeeze(0).cpu().numpy().astype(np.float32, copy=False)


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


def compute_audio_metrics(audio_48k: np.ndarray, sample_rate: int = 48000) -> dict[str, float]:
    """Estimate global RMS, noise floor, speech level, and SNR (dB) on 48 kHz audio."""
    if audio_48k.size == 0:
        return {"rms_dbfs": -120.0, "noise_floor_dbfs": -120.0, "speech_level_dbfs": -120.0, "est_snr_db": 0.0}
    rms_dbfs = round(float(20.0 * np.log10(np.sqrt(np.mean(audio_48k**2)) + 1e-12)), 2)
    frame_len = int(sample_rate * 0.02)
    n_frames = len(audio_48k) // frame_len if frame_len > 0 else 0
    if n_frames >= 1:
        frames = audio_48k[: n_frames * frame_len].reshape(n_frames, frame_len)
        frame_dbfs = 20.0 * np.log10(np.sqrt(np.mean(frames**2, axis=1)) + 1e-12)
        noise_floor_dbfs = round(float(np.percentile(frame_dbfs, 15)), 2)
        speech_level_dbfs = round(float(np.percentile(frame_dbfs, 90)), 2)
        est_snr_db = round(max(0.0, speech_level_dbfs - noise_floor_dbfs), 2)
    else:
        noise_floor_dbfs, speech_level_dbfs, est_snr_db = rms_dbfs, rms_dbfs, 0.0
    return {
        "rms_dbfs": rms_dbfs,
        "noise_floor_dbfs": noise_floor_dbfs,
        "speech_level_dbfs": speech_level_dbfs,
        "est_snr_db": est_snr_db,
    }


def _generate_noise(length: int, sample_rate: int, noise_type: str, rng: np.random.Generator) -> np.ndarray:
    """Generate unit-RMS synthetic noise (white, pink, or fan low-frequency hum)."""
    white = rng.standard_normal(length).astype(np.float32)
    if noise_type == "white":
        noise = white
    elif noise_type == "pink":
        freqs = np.fft.rfftfreq(length, d=1.0 / sample_rate)
        scale = 1.0 / np.sqrt(np.maximum(freqs, 20.0))
        scale[0] = 0.0
        noise = np.fft.irfft(np.fft.rfft(white) * scale, n=length).astype(np.float32)
    elif noise_type == "fan":
        freqs = np.fft.rfftfreq(length, d=1.0 / sample_rate)
        rumble = np.fft.irfft(np.fft.rfft(white) / (1.0 + (freqs / 320.0) ** 2), n=length)
        t = np.arange(length, dtype=np.float32) / float(sample_rate)
        hum = 0.25 * np.sin(2.0 * np.pi * 120.0 * t) + 0.12 * np.sin(2.0 * np.pi * 240.0 * t)
        noise = (rumble + hum * np.std(rumble)).astype(np.float32)
    else:
        raise ValueError(f"Invalid noise_type '{noise_type}'. Valid: {', '.join(VALID_NOISE_TYPES)}.")
    rms = float(np.sqrt(np.mean(noise**2))) + 1e-12
    return (noise / rms).astype(np.float32)


def add_synthetic_noise(
    audio_48k: np.ndarray,
    target_snr_db: float,
    noise_type: str = "pink",
    seed: int = 42,
    sample_rate: int = 48000,
) -> np.ndarray:
    """Mix deterministic synthetic noise into 48 kHz speech at a target active SNR (dB)."""
    if audio_48k.size == 0:
        return audio_48k.copy()
    frame_len = max(1, int(sample_rate * 0.02))
    n_frames = len(audio_48k) // frame_len
    if n_frames >= 2:
        frames = audio_48k[: n_frames * frame_len].reshape(n_frames, frame_len)
        frame_rms = np.sqrt(np.mean(frames**2, axis=1))
        active = frame_rms[frame_rms >= np.percentile(frame_rms, 50)]
        signal_rms = float(np.sqrt(np.mean(active**2))) if active.size else float(np.sqrt(np.mean(audio_48k**2)))
    else:
        signal_rms = float(np.sqrt(np.mean(audio_48k**2)))
    signal_rms = max(signal_rms, 1e-6)
    noise_rms = signal_rms / (10.0 ** (target_snr_db / 20.0))
    rng = np.random.default_rng(seed)
    noise = _generate_noise(len(audio_48k), sample_rate, noise_type, rng) * noise_rms
    return np.clip(audio_48k + noise, -1.0, 1.0).astype(np.float32)


def dc_block_and_soft_gain(audio_48k: np.ndarray, is_speech: bool = True) -> np.ndarray:
    """Remove DC offset and gently boost very quiet active speech (< -30 dBFS)."""
    if audio_48k.size == 0:
        return audio_48k
    centered = (audio_48k - float(np.mean(audio_48k))).astype(np.float32, copy=False)
    if not is_speech:
        return centered
    rms = float(np.sqrt(np.mean(centered**2))) + 1e-12
    rms_db = 20.0 * np.log10(rms)
    if rms_db >= -30.0 or rms_db < -65.0:
        return centered
    target_gain = min(4.0, 10.0 ** ((-24.0 - rms_db) / 20.0))
    peak = float(np.max(np.abs(centered))) + 1e-12
    safe_gain = min(target_gain, 0.92 / peak)
    return np.clip(centered * safe_gain, -1.0, 1.0).astype(np.float32)


class StreamingDenoiser:
    """Incremental sliding-context DeepFilterNet3 denoiser for 48 kHz audio hops."""

    def __init__(
        self,
        sample_rate: int = 48000,
        context_ms: int = 300,
        fade_ms: int = 10,
        atten_lim_db: float = 18.0,
    ) -> None:
        self._context_len = int(sample_rate * context_ms / 1000)
        self._fade_len = int(sample_rate * fade_ms / 1000)
        self._atten_lim_db = atten_lim_db
        self._context = np.zeros(0, dtype=np.float32)
        self._last_sample: Optional[float] = None

    def reset(self) -> None:
        """Reset sliding context between streaming sessions."""
        self._context = np.zeros(0, dtype=np.float32)
        self._last_sample = None

    def process_chunk(self, chunk_48k: np.ndarray) -> tuple[np.ndarray, float]:
        """Denoise chunk_48k using a 300 ms history context and smooth boundary fade."""
        if chunk_48k.size == 0:
            return chunk_48k.copy(), 0.0
        from models import denoise_48k

        window = np.concatenate([self._context, chunk_48k]) if self._context.size else chunk_48k
        enhanced, denoise_ms = denoise_48k(window, atten_lim_db=self._atten_lim_db)
        out = enhanced[-chunk_48k.size :].copy()
        if self._last_sample is not None and out.size > 0:
            fade_n = min(self._fade_len, out.size)
            diff = self._last_sample - float(out[0])
            out[:fade_n] = np.clip(
                out[:fade_n] + diff * np.linspace(1.0, 0.0, fade_n, dtype=np.float32),
                -1.0,
                1.0,
            )
        self._context = window[-self._context_len :].copy()
        if out.size > 0:
            self._last_sample = float(out[-1])
        return out, denoise_ms


def _build_atempo_filter(speed: float) -> str:
    """Build chained ffmpeg atempo filters when speed falls outside [0.5, 2.0]."""
    factors: list[float] = []
    rem = float(speed)
    while rem < 0.5:
        factors.append(0.5)
        rem /= 0.5
    while rem > 2.0:
        factors.append(2.0)
        rem /= 2.0
    factors.append(rem)
    return ",".join(f"atempo={factor:.6f}" for factor in factors)


def time_stretch_48k(audio_48k: np.ndarray, speed: float, sample_rate: int = 48000) -> np.ndarray:
    """Pitch-preserving time stretch via ffmpeg atempo for speaking-speed experiments."""
    if speed <= 0.0:
        raise ValueError(f"speed must be positive, got {speed}.")
    if audio_48k.size == 0 or abs(speed - 1.0) < 1e-4:
        return audio_48k.astype(np.float32, copy=True)
    ffmpeg_bin = find_ffmpeg()
    pcm_in = np.ascontiguousarray(audio_48k, dtype="<f4").tobytes()
    proc = subprocess.run(
        [
            ffmpeg_bin, "-y",
            "-f", "f32le", "-ar", str(sample_rate), "-ac", "1", "-i", "pipe:0",
            "-filter:a", _build_atempo_filter(speed),
            "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "1", "-ar", str(sample_rate), "pipe:1",
        ],
        input=pcm_in,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        err_text = proc.stderr.decode("utf-8", errors="replace").strip()
        last_line = err_text.splitlines()[-1] if err_text else "Unknown ffmpeg error"
        raise RuntimeError(f"Failed to time-stretch audio: {last_line}")
    return np.frombuffer(proc.stdout, dtype="<f4").copy()

