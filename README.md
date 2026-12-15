# LiveCaption — Local Noise-Robust Real-Time Captions

Local, real-time speech captioning powered by a **tri-lingual native streaming ASR architecture** (`auto` mode routes `EN` to **Moonshine Small Streaming**, `JA` to **Moonshine Tiny Streaming**, and `ID` to **Zipformer2 Streaming ID**, with selectable **Moonshine Medium Streaming (EN)**, **Moonshine Small Streaming (JA)**, and **Zipformer Streaming (EN)**) plus **Faster-Whisper (`int8` CPU)** for auto-detected multilingual speech and batch A/B evaluation — paired with incremental **DeepFilterNet3 (`48 kHz`)** noise suppression (`StreamingDenoiser`) and **Silero VAD (`16 kHz`)**. Runs 100% locally on CPU with zero external Speech Recognition API calls.

## Architecture

```text
Browser Mic / File Stream (48 kHz PCM16 over WS /ws/caption, 2048-sample / ~42.7 ms chunks)
   │
   ├─► 16 kHz resample ─► Silero VAD (512-sample frames)
   ├─► NoiseFloorTracker ─► Live RMS, Noise Floor (dBFS), Est. SNR (dB)
   │
   ├─► Adaptive Gate (or Always / Off): SNR < 12 dB
   │     └─► StreamingDenoiser: Incremental DeepFilterNet3 (48 kHz, sliding context + 10 ms fade, atten_lim_db=18.0)
   │
   └─► Tri-Lingual Native Streaming ASR & Multilingual Fallback (16 kHz)
         ├─► EN (en): Moonshine Small Streaming (`moonshine_small_en`, also selectable `moonshine_medium_en` / `zipformer_en`)
         ├─► JA (ja): Moonshine Tiny Streaming (`moonshine_tiny_ja`, also selectable `moonshine_small_ja`)
         ├─► ID (id): Zipformer2 Streaming ID (`zipformer_id` via sherpa-onnx)
         └─► Auto-detect ("") / Whisper Override: Faster-Whisper (`whisper_tiny` / `whisper_base`, CPU int8)
               ├─► WS /ws/caption ─► Main Studio UI (/)
               └─► WS /ws/overlay ─► OBS / Floating Overlay (/overlay)

Batch A/B Evaluation (/eval & POST /api/transcribe)
   └─► Raw Audio vs DeepFilterNet3 (48 kHz) ─► Faster-Whisper (CPU int8) ─► WER / CER / MER / SNR Gain
```

## Setup (Python 3.11 + uv)

`deepfilternet==0.5.6` requires Python 3.11 and pinned `torch==2.1.2+cpu` / `numpy>=1.22,<2.0`.

```bash
uv venv --python 3.11 .venv
uv pip install --index-strategy unsafe-best-match --python .venv/bin/python -r requirements.txt
```

## Running Locally

```bash
.venv/bin/uvicorn app:app --app-dir backend --host 0.0.0.0 --port 8000
```

### Routes

- **`http://localhost:8000/`** — **LiveCaption**: real-time microphone or live audio-file streaming captions with `auto` tri-lingual routing (`EN`: `moonshine_small_en`, `JA`: `moonshine_tiny_ja`, `ID`: `zipformer_id`), selectable native streaming engines (`moonshine_medium_en`, `moonshine_small_ja`, `zipformer_en`) and `Faster-Whisper` (`whisper_tiny`, `whisper_base`) for auto-detected multilingual speech, adaptive `StreamingDenoiser` (`DeepFilterNet3`, `adaptive` / `always` / `off`), live `#engineBadge` updates, CJK space-free caption joining, First-Word & Update latency, RTF, SNR/VAD telemetry, bookmarks, `.txt`/`.srt`/JSON export, and p50/p95 session metrics.
- **`http://localhost:8000/overlay`** — **OBS / Floating Overlay**: frameless live caption feed mirrored over `/ws/overlay` with CJK-aware caption joining. Supports `?bg=transparent|dark|chroma&size=32&lines=2&align=bottom|center`.
- **`http://localhost:8000/eval`** — **Eval Lab**: side-by-side batch A/B comparison (`Faster-Whisper Raw` vs `Faster-Whisper + DeepFilterNet3`) across `en`, `ja`, `id`, and auto-detect with WER, CER, MER, RTF, word alignment diff, and synthetic noise injection.

> **Microphone note**: Browsers allow microphone capture only on `http://localhost:8000`, `127.0.0.1:8000`, or HTTPS. If running on a remote Linux host, forward port `8000` to your local PC (`ssh -L 8000:127.0.0.1:8000 ...`) or use **Stream Audio File** directly in the UI.

## Controlled SNR & Latency Benchmark

Evaluate streaming and batch ASR engines across clean and noisy SNR levels (`--engine` accepts `moonshine_small`, `moonshine_medium`, `zipformer`, `whisper`, `all`; `--model` selects the Faster-Whisper size):

```bash
.venv/bin/python backend/benchmark.py \
  --audio path/to/clean_speech.wav \
  --ref "exact reference transcript" \
  --engine moonshine_small \
  --snrs clean,20,10,5,0 \
  --noise pink
```
