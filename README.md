# PaceCheck

Aplikasi latihan presentasi real-time lokal dengan umpan balik langsung: tempo bicara, waktu, dan cakupan poin kata kunci. Pengenalan ucapan memakai **Whisper Base** tanpa API speech recognition eksternal dan memprioritaskan **CPU Python** (`faster-whisper` INT8), dengan cadangan langsung di browser (WebGPU/WASM).

## Jalankan di komputer sendiri

Gunakan Git dan Python 3.10–3.13 dengan `venv` dan `pip` (disarankan Python 3.11).

```sh
git clone --branch yet-another-one --single-branch https://github.com/ZubergA/Speech-Project.git
cd Speech-Project
python dev.py
```

Jika perintah Python berbeda, gunakan `py -3.11 dev.py` di Windows atau `python3.11 dev.py` di Linux dan macOS. `python dev.py` menyiapkan `.venv`, memasang dependensi di `backend/requirements.txt`, lalu membuka <http://localhost:8020>. Tanpa pemasangan `faster-whisper`, jalankan `python backend/serve.py --buka` (Whisper Base berjalan di browser).

## Fitur & alur

- **Tampilan & bahasa ucapan:** tombol `ID | EN` di header hanya mengganti bahasa tampilan dan contoh kartu; bahasa ucapan dideteksi otomatis oleh Whisper Base.
- **Target tempo bicara:** slider rata-rata `80–220 WPM` (bawaan `130 WPM`) membentuk rentang latihan ±20 WPM (misalnya `110–150 WPM`).
- **Cakupan poin anti-kedip:** pencocokan morfologis (imbuhan dan asimilasi nasal Indonesia/Inggris), ambang cakupan multi-kata-kunci, dan penguncian hasil segmen final.
- **Mode eksekusi:** `Otomatis (utamakan CPU Python)` dan `Python, CPU` memakai `backend/engine.py`; `Browser, GPU` dan `Browser, CPU` menjalankan ONNX di perangkat pengguna.

## Struktur folder

```text
frontend/                  UI statis, Web Worker, AudioWorklet, metrik & uji JS
backend/                   Server lokal/publik & inferensi Whisper Base Python
dev.py                     Peluncur lintas platform (.venv di akar repo)
```

## Pengujian lokal

```sh
node --test frontend/metrics.test.mjs
.venv/bin/python -m unittest discover -s backend -p "test_*.py"
```
