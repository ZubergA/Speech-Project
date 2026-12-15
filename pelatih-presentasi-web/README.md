# Pelatih Presentasi

Latihan presentasi dengan umpan balik langsung: tempo bicara, waktu, dan poin yang sudah disebut. Suara dikenali di perangkat sendiri, tanpa API speech recognition eksternal.

## Menjalankan

Klik dua kali `mulai.bat`, lalu izinkan mikrofon di Chrome atau Edge. Alamatnya <http://localhost:8020>.

Pertama kali, Whisper dipasang ke `%USERPROFILE%\.pelatih-presentasi` (sekitar 300 MB) dan modelnya diunduh saat latihan pertama (sekitar 650 MB). Perlu Python 3.10 sampai 3.13.

Tanpa pemasangan, `python serve.py --buka` juga bisa: Whisper Base jalan di browser.

## Alur

Mikrofon (16 kHz) → Silero VAD mencari bagian yang ada ucapannya → Whisper Base membuat teks sementara → Whisper Small membuat teks final → tempo dan kata kunci dihitung.

| Berkas | Isi |
| --- | --- |
| `capture.js` | Mengambil audio mikrofon per 100 ms |
| `worker.js` | VAD, pemotongan kalimat, Whisper di browser |
| `engine.py` | Whisper di Python (faster-whisper) |
| `serve.py` | Server lokal, hanya bisa dibuka dari komputer ini |
| `app.js` | Halaman, tempo, pencocokan kata kunci, hasil |

## Batasan

- Waktu tiap kata adalah perkiraan: kata dibagi rata di bagian yang terdengar ucapannya.
- Batas tempo 110–160 kata/menit masih perkiraan awal (`PACE_MIN` dan `PACE_MAX` di `app.js`).
- Aplikasi hanya mengecek apakah kata kunci disebut, bukan apakah penjelasannya benar.
