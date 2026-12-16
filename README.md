# Pelatih Presentasi

Aplikasi latihan presentasi untuk mahasiswa yang ingin menjaga tempo bicara dan memeriksa apakah poin utama sudah disebut. Pengenalan ucapan berjalan di perangkat pengguna.

## Jalankan di komputer sendiri

Gunakan Git dan Python 3.10–3.13 dengan `venv` dan `pip`. Kami menyarankan Python 3.11.

```sh
git clone --branch yet-another-one --single-branch https://github.com/ZubergA/Speech-Project.git
cd Speech-Project
python dev.py
```

Jika perintah Python di komputer Anda berbeda, gunakan `py -3.11 dev.py` di Windows atau `python3.11 dev.py` di Linux dan macOS.

Perintah `python dev.py` menyiapkan lingkungan Python di `pelatih-presentasi-web/.venv`, memasang dependensi (`faster-whisper`), lalu membuka <http://localhost:8020>. Izinkan mikrofon di Chrome atau Edge. Aplikasi menggunakan **Whisper Base** dan memprioritaskan **CPU Python** secara bawaan (**Jalankan di → Otomatis** atau **Python, CPU**), dengan cadangan browser. Koneksi internet diperlukan untuk mengunduh pustaka dan model saat pertama digunakan.

Tekan Ctrl+C di terminal untuk berhenti. Untuk menjalankan kembali, cukup ketik `python dev.py` dari akar repositori.

[Panduan aplikasi dan pengujian WER serta latensi](pelatih-presentasi-web/README.md)
