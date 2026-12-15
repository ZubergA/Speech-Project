# The Talking Page

The Talking Page transcribes speech from a microphone, a Chrome tab, both sources together, or an uploaded recording. It displays timestamped segments in the timeline and a continuous transcript in a separate panel. Sessions support transcript search, audio playback, and accuracy evaluation.

## Run modes

| | Local FastAPI | Hugging Face Static Space |
| --- | --- | --- |
| Start or open | Run `python app_pt2.py`, then open [the local server](http://127.0.0.1:8000) | Open [The Talking Page](https://zuberg-the-talking-page.static.hf.space/) |
| Interface | FastAPI serves the shared HTML, CSS, and JavaScript from `frontend/` | Hugging Face serves the shared frontend as static files |
| Transcription | Faster-Whisper Tiny runs on the machine hosting FastAPI, using CPU or NVIDIA CUDA | Whisper Tiny ONNX runs on the visitor's device using WebAssembly or WebGPU |
| Audio processing | The browser sends live audio to `/ws/session` and files to `/api/transcribe`. DeepFilterNet3 is available for noise reduction. | A browser worker transcribes audio on the device. Noise reduction uses the browser's microphone processing. |

## Repository layout

| Path | Purpose | Included in the Static Space release |
| --- | --- | --- |
| `frontend/index.html`, `frontend/styles.css`, `frontend/script.js` | Shared web interface and session logic | Yes |
| `frontend/capture-worklet.js` | Collects audio from browser sources in both modes | Yes |
| `frontend/runtime.js` | Selects browser transcription on a static host. FastAPI serves its own runtime flag at the same URL. | Yes |
| `frontend/browser-worker.js` | Runs Whisper Tiny ONNX and calculates evaluation metrics in the browser | Yes |
| `backend/realtime.py`, `backend/whisper_runtime.py` | FastAPI routes, streaming and file transcription, and CPU or CUDA configuration | No |
| `app_pt2.py`, `requirements.txt` | Local FastAPI launcher and Python dependencies | No |
| `scripts/deploy_static_space.py` | Packages the six frontend assets and generates a Space-specific `README.md` with Hugging Face metadata | Generated README only |
| `notebooks/`, `Final project form.docx` | Report experiments and original course requirements | No |

The GitHub repository contains the source for both run modes. The deployment script publishes the six listed frontend assets and the generated README to the Space repository root. It writes the deployment folder and ZIP to `dist/`. Git excludes generated releases, the local virtual environment, and Python caches.

## Deploy to a Hugging Face Static Space

The Static Space runs Whisper Tiny ONNX in a web worker. **CPU (WebAssembly)** uses Q8 by default. Under **Transcription Settings**, select **GPU (WebGPU, if available)** to use your device's GPU with FP16. The application falls back to the CPU if WebGPU is unavailable or GPU inference fails. The settings and evaluation export show the inference device used during the session.

Microphone input, tab audio, combined audio, and file uploads are processed in the browser. The browser also handles timestamps, search, and evaluation metrics. Noise reduction uses the browser's microphone processing. The local FastAPI server offers DeepFilterNet3.

During live transcription, the application displays draft text while it captures audio. It finalizes timestamped segments during pauses in speech and limits the finalization window to about five seconds during continuous speech.

The browser downloads the model and runtime on first use. Wait for the **Recording** status before speaking or playing tab audio. Open the application at its direct `*.hf.space` address in desktop Chrome to grant microphone access or share tab audio.

To preview the browser version locally, run this command from the project root and open <http://127.0.0.1:8003>.

```powershell
.\.venv\Scripts\python.exe -m http.server 8003 --bind 127.0.0.1 --directory frontend
```

To publish from the terminal, create a Hugging Face token with **Write** access. From the project root, install the Hugging Face client in the virtual environment, sign in, and run the deployment script.

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade huggingface_hub
.\.venv\Scripts\hf.exe auth login
.\.venv\Scripts\python.exe scripts/deploy_static_space.py --publish --repo Zuberg/the-talking-page
```

The script verifies that the published page is available. To publish your own copy, omit `--repo` to use `<account>/the-talking-page`, or supply `--repo <account>/<space-name>`.

For a manual deployment, run `python scripts/deploy_static_space.py` to produce `dist/the-talking-page-space.zip`. Create a Space with the **Static** SDK, extract the archive, and upload all seven extracted files to the Space repository root. Open the application URL after the Space finishes building.

## Run the local server

Use Python 3.11 and make FFmpeg available on `PATH`. If FFmpeg is installed elsewhere, set `FFMPEG_PATH` to the executable's path. Run these commands from the project root on Windows.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app_pt2.py
```

Open <http://127.0.0.1:8000>. The API documentation is available at <http://127.0.0.1:8000/docs>. To use a different port, run `.\.venv\Scripts\python.exe -m uvicorn app_pt2:app --host 127.0.0.1 --port 8002`. The server handles file uploads at `POST /api/transcribe` and live transcription at `/ws/session`.

The local server uses Faster-Whisper Tiny with INT8 on the CPU by default. It downloads the model on first use and caches it locally. Live transcription displays draft text during capture and assigns timestamps to finalized segments. Enable **Reduce Noise (DeepFilterNet3)** in the settings to filter audio before transcription.

### NVIDIA GPU on Windows

Install the NVIDIA libraries into the project's virtual environment, then set the transcription device in the same PowerShell session that starts the server.

```powershell
.\.venv\Scripts\python.exe -m pip install nvidia-cublas-cu12 nvidia-cudnn-cu12 nvidia-cuda-runtime-cu12 nvidia-cuda-nvrtc-cu12
$env:WHISPER_DEVICE = 'cuda'
.\.venv\Scripts\python.exe -m uvicorn app_pt2:app --host 127.0.0.1 --port 8002
```

Check `/api/status` for the device and precision in use. CUDA uses `int8_float32` for Whisper. Set `WHISPER_DEVICE=cpu` or leave it unset to select the CPU. DeepFilterNet3 and FFmpeg run on the CPU.

## Use a session

1. Create or select a session in the left sidebar. Choose **Microphone**, **Chrome Tab**, **Microphone and Chrome Tab**, or **Upload a File**. When sharing a tab, select it in Chrome's sharing dialog and enable tab audio sharing.
2. Start transcription. Draft text appears in **Timeline** and **Full Transcript** while audio is being captured. Final segments are timestamped relative to the start of the session.
3. After transcription, search for a word or phrase to jump to its timestamp and seek to that point in the recording. The browser stores session history and audio for the current application address.

## Evaluate transcription for the final project

- Select **Evaluate Current Session** in the sidebar. Enter a reference transcript to calculate WER, CER, and MER and review substitutions, deletions, and insertions. Download the evaluation and timestamps as JSON.
- In live mode, **Time to first result** includes the time until the first draft or final result appears, including any delay before the speaker begins. Final segment delay measures the time from the end of each audio window to the arrival of its finalized segment.
- For repeatable experiments, use the same speech material in clean and noisy conditions. Record the model, device, settings, WER, response times, and examples of transcription errors.
- Recruit at least five representative users unless the instructor approves a different sample size. Record their task outcomes, observations, and feedback, and relate the findings to measured recognition accuracy and response times.
