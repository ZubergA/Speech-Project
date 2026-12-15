# Pelatih Presentasi: Local Real-Time Presentation Coach

**Pelatih Presentasi** is a **100% local**, real-time presentation coaching web application built for Indonesian Computer Science and university students rehearsing project demos, seminars, and thesis defenses (*sidang*) in Indonesian (`id`) and English (`en`)—with zero external Speech Recognition APIs.

> **Scope & Acoustic Boundary**: Lightweight local ASR does not replace normal human hearing on completely muffled or far-field speech. Under normal laptop microphone capture or recorded audio replay, Pelatih Presentasi helps through: (1) **real-time pace & anti-flicker talking-point coaching** (language-aware pause-trimmed EMA WPM + morphological keyword latching), (2) **adaptive DeepFilterNet3 (`SNR < 12 dB`)** to suppress stationary fan/AC noise without wasting CPU in quiet rooms, and (3) **IndexedDB multi-take rehearsal history** (`Take 1` vs `Take 2` comparison, manual point overrides, click-to-seek audio playback, and self-evaluation).

- Indonesian academic proposal (Bab 1–3): [`docs/PROPOSAL_BAB_1_3.md`](docs/PROPOSAL_BAB_1_3.md) ([PDF](docs/PROPOSAL_BAB_1_3.pdf))
- Standardized 1-minute ID/EN test scripts & benchmark manifest: [`docs/naskah-uji.md`](docs/naskah-uji.md)

---

## Architecture

```text
Browser Audio Capture (48 kHz PCM16 Mono via frontend/capture-worklet.js)
  ├─ Microphone (noiseSuppression: false, echoCancellation: true, autoGainControl: true)
  └─ Audio File Simulation (paced 48 kHz OfflineAudioContext decoding + playback)
       │
       ├──► Client PCM16 Buffer ──► WAV Blob + IndexedDB (pelatih-presentasi-db: runs + audio)
       │
       └──► WS /ws/caption ──► StreamingSession (backend/streaming.py)
              ├─► 16 kHz resample ──► Silero VAD ONNX (512 samples / 32 ms + voiced spans)
              ├─► NoiseFloorTracker ──► Live RMS (dBFS), Noise Floor, Est. SNR (dB)
              ├─► Adaptive Gate (SNR < 12.0 dB or Always)
              │     └─► StreamingDenoiser: DeepFilterNet3 (48 kHz, 200 ms context, 10 ms fade, atten_lim_db=18.0)
              └─► Local ASR Router + LocalAgreement + VAD Word Timings
                    ├─► id (auto): zipformer_id (sherpa-onnx Zipformer2 Streaming RNN-T)
                    ├─► en (auto): moonshine_small_en (also: moonshine_medium_en, zipformer_en)
                    ├─► ja (lazy): moonshine_tiny_ja, moonshine_small_ja
                    └─► Whisper fallback: Faster-Whisper (CPU int8 / optional CUDA int8_float32)
                          └─► Pelatih Presentasi UI (/): Siapkan → Latihan → Hasil + Riwayat
                                ├─► frontend/coaching.js (PACE_BANDS, custom pace target, stemming, compareTakes)
                                └─► Self-Eval (POST /api/evaluate_coaching) & CLI Benchmark (backend/benchmark.py)
```

---

## 3-Step UX & Key Features

1. **Siapkan (Setup)**:
   - **Presentation Basics**: Title (`#talkTitle`), target duration (`1–15 menit`), and language (`id` default, `en`).
   - **Red-Ruled Index Cards**: 3 editable talking-point cards (`Penyebab banjir`, `Dampak`, `Solusi` by default) with comma-separated keywords, `Hapus`, and `Tambah poin`.
   - **Target Tempo Bicara (KPM)**: Choose language defaults (`id`: `100–145` WPM, `en`: `115–155` WPM), presets (`Santai / Jelas` `90–125`, `Standar` `110–145`, `Cepat / Pitching` `135–175`), or enter custom `Minimum` / `Maksimum` WPM bounds (`50–260`, spread `>= 15`) persisted in `localStorage`.
   - **Pengenal Suara Drawer**: Select ASR engine (`auto` default, `zipformer_id`, `moonshine_small_en`, `moonshine_medium_en`, `zipformer_en`, `whisper_tiny`, `whisper_base`, `whisper_small`), denoising mode (`adaptive` `< 12 dB`, `always`, `off`), audio source (`mic` or `file` simulation), one-click sample preset (`Muat contoh: AI Bubble` from [`docs/naskah-uji.md`](docs/naskah-uji.md)), and live runtime status from `GET /api/status`.
2. **Latihan (Dark Rehearsal Stage)**:
   - Target countdown clock, custom/language-aware pace meter (`PACE_BANDS` or custom min–max; 10 s sliding window capping pauses `> 1.5 s`, evaluated at 1 Hz / word updates with EMA smoothing), and anti-flicker latched point cards (checked only from finalized segments and `LocalAgreement` `confirmed_words`).
   - Microphone level bar with quiet `#acousticStatus` (`SNR`, `DFNet3`, and live update latency in ms), live caption with `.provisional` italic suffix and highlighted `<mark>` keywords, and synchronized `Jeda` (pause) / `Selesai` (finish) controls.
3. **Hasil & Riwayat (Review & Multi-Take Comparison)**:
   - Per-second SVG pace chart + collapsible pace table, `articulation_sps` (syllables/s via `[aiueo]+` heuristic), `pause_ratio_pct`, and fast-segment detection (`>= 2 s` above target max).
   - Synchronized `<audio>` playback with clickable word/utterance transcript (`click-to-seek` aligned via Silero VAD voiced spans), persistent **manual point overrides**, and **same-presentation take-to-take delta** (matching normalized title + language in IndexedDB `pelatih-presentasi-db`: delta WPM, delta points covered, delta fast seconds).
   - **Evaluasi Akurasi (`POST /api/evaluate_coaching`)**: Compute WER, CER, MER, `S/D/I/H`, **Keyword Precision/Recall/F1**, **WPM Error**, color-coded word-alignment diff, and downloadable evaluation JSON.
   - **Data Teknis & Export (`latihan.json`)**: Displays and exports `First-Word Latency` (`p50`/`p95`), draft/final latency `p50`/`p95`, mean RTF, `DFNet3` engagement %, average SNR, articulation rate, pause ratio, and comfort band.

---

## Setup (Python 3.11)

`deepfilternet==0.5.6` requires Python 3.11 with pinned `torch==2.1.2+cpu`, `torchaudio==2.1.2+cpu`, and `numpy>=1.22,<2.0`.

### Windows (One-Click `mulai.bat`)

Double-click [`mulai.bat`](mulai.bat) from the repository root (or run it from Command Prompt). It automatically:
1. Checks for `.venv\Scripts\python.exe` and creates a Python 3.11 `.venv` if missing.
2. Installs `requirements.txt` if packages are missing.
3. Launches `uvicorn app:app --app-dir backend --host 127.0.0.1 --port 8000` and opens `http://127.0.0.1:8000` in your browser.

### Windows (Manual PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app:app --app-dir backend --host 127.0.0.1 --port 8000
```

### Linux / macOS (`uv`)

```bash
uv venv --python 3.11 .venv
uv pip install --index-strategy unsafe-best-match --python .venv/bin/python -r requirements.txt
.venv/bin/uvicorn app:app --app-dir backend --host 127.0.0.1 --port 8000
```

> **FFmpeg lookup**: `backend/audio_utils.py` checks `FFMPEG_PATH`, system `PATH`, `~/.local/bin/ffmpeg`, and optional `imageio-ffmpeg` in that order. FFmpeg is required for compressed audio-file decoding and `time_stretch_48k` speed benchmarks.
>
> **Browser origin note**: Browsers allow microphone capture (`getUserMedia`) only on `http://127.0.0.1:8000`, `http://localhost:8000`, or HTTPS. On a remote Linux host, forward port `8000` (`ssh -L 8000:127.0.0.1:8000 user@host`) or use **Simulasi berkas audio**.

### Optional: NVIDIA CUDA for Faster-Whisper (Windows)

Pelatih Presentasi runs on CPU (`int8`) by default. To accelerate **Faster-Whisper** (`whisper_*` engines) on a Windows NVIDIA GPU (`compute_type="int8_float32"` via `backend/whisper_runtime.py`), install the CUDA 12 wheel packages into `.venv` and set `WHISPER_DEVICE=cuda`:

```powershell
.\.venv\Scripts\python.exe -m pip install nvidia-cublas-cu12 nvidia-cudnn-cu12 nvidia-cuda-runtime-cu12 nvidia-cuda-nvrtc-cu12
$env:WHISPER_DEVICE = "cuda"
.\.venv\Scripts\python.exe -m uvicorn app:app --app-dir backend --host 127.0.0.1 --port 8000
```

Verify `"device"` and `"compute_type"` at `GET /api/status`.

---

## Routes & Endpoints

| Path | Description |
| :--- | :--- |
| `GET /` | **Pelatih Presentasi**: 3-step presentation coach (`Siapkan` → `Latihan` → `Hasil`), IndexedDB rehearsal history (`Riwayat`), custom target WPM, and coaching accuracy evaluation |
| `GET /styles.css`, `/app.js`, `/coaching.js`, `/capture-worklet.js` | Frontend stylesheet, application controller, symmetric coaching analytics module, and `AudioWorkletProcessor` (`session-capture`) |
| `GET /api/status` | Runtime status (`device`, `compute_type`, `cpu_threads`, `default_language`, `engine_by_language`, `available_engines`, `streaming_engines_loaded`, `deepfilter_loaded`, `vad_engine`, `ffmpeg_available`, `pace_bands`) |
| `POST /api/evaluate` | Standalone WER, CER, MER, accuracy, and `word_alignment` calculation for `{"reference": str, "transcript": str}` |
| `POST /api/evaluate_coaching` | Combined WER/CER/MER, **Keyword Precision/Recall/F1**, and **WPM Error** evaluation for `{"reference", "transcript", "language", "duration_s", "pace_min", "pace_max", "points"}` |
| `WS /ws/caption` | Bidirectional real-time streaming WebSocket (JSON control + 48 kHz PCM16 mono binary chunks emitting `partial` with `confirmed_words`/`provisional_words` and `final` with `words`/`voiced_s`/`stats`) |

*(Set `DISABLE_STARTUP_PRELOAD=1` when booting Uvicorn for fast automated API/UI tests without preloading ASR weights.)*

---

## Controlled Benchmark CLI (`backend/benchmark.py`)

Evaluate native streaming and Faster-Whisper engines across clean audio, synthetic noise (`pink`, `white`, `fan`), DFNet3 modes (`raw`, `adaptive`, `df3`), speaking speeds (`time_stretch_48k` via FFmpeg `atempo`), keyword F1, and WPM error:

```bash
.venv/bin/python backend/benchmark.py \
  --manifest data/naskah_manifest.json \
  --engine all \
  --model base \
  --pipelines raw,adaptive,df3 \
  --speeds 0.85,1.0,1.25 \
  --snrs clean,10,5 \
  --noise pink \
  --snr-threshold 12.0 \
  --out-json data/benchmark_results.json
```

Supported CLI options:
- `--audio` & `--ref` (with optional `--points <json_path>` of `[{"name": ..., "words": ...}]`), or `--manifest <path.json>` (list of `{"audio", "ref", "label?", "language?", "points?"}`)
- `--engine`: `zipformer_id`, `zipformer_en`, `moonshine_small_en`, `moonshine_medium_en`, `moonshine_tiny_ja`, `moonshine_small_ja`, `whisper_tiny`, `whisper_base`, `whisper_small`, `whisper`, `all` (`all` runs language-matched native engines for each clip plus `whisper_<model>`; aliases: `moonshine_small`, `moonshine_medium`, `zipformer`)
- `--model`: `tiny`, `base`, `small`, `medium`, `large-v3` (Faster-Whisper size when `whisper` or `all` is selected)
- `--language`: `id` (default), `en`, or `""` (auto-detect for Whisper)
- `--snrs`: Comma-separated SNR conditions (e.g., `clean,20,10,5,0`)
- `--speeds`: Comma-separated pitch-preserved speaking speeds (e.g., `0.85,1.0,1.25`)
- `--pipelines`: Comma-separated DFNet3 modes (`raw,adaptive,df3`, default `raw,adaptive`)
- `--noise`: `pink`, `white`, `fan`
- `--snr-threshold`: Adaptive DeepFilterNet3 gate threshold in dB (default: `12.0`)
- `--out-json`: Optional output file path for structured JSON benchmark results

---

## Verification Tests

```bash
.venv/bin/python -m py_compile backend/*.py docs/build_proposal_pdf.py
node --check frontend/coaching.js frontend/app.js frontend/capture-worklet.js
.venv/bin/python tests/test_backend.py
node tests/test_coaching_js.mjs
PYTHONPATH=/tmp/pdfdeps python3 docs/build_proposal_pdf.py
```
