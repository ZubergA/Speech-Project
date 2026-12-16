# Pelatih Presentasi

Latihan presentasi dengan umpan balik langsung: tempo bicara, waktu, dan poin yang sudah disebut. Suara dikenali di perangkat sendiri, tanpa API speech recognition eksternal.

## Menjalankan

Dari akar repositori, jalankan `python dev.py` sesuai [panduan instalasi](../README.md). Dari direktori ini, gunakan `python ../dev.py`. Izinkan mikrofon di Chrome atau Edge saat <http://localhost:8020> terbuka.

Di Windows, `mulai.bat` tetap tersedia sebagai pilihan untuk membuka aplikasi dengan klik ganda. Peluncur ini memasang `faster-whisper` di `%USERPROFILE%\.pelatih-presentasi` dengan Python 3.10–3.13. Pilih salah satu cara agar dependensi hanya terpasang sekali. Saat pertama digunakan, model Whisper Base diunduh ke cache Hugging Face. Untuk koneksi ke server Linux yang sudah berjalan, gunakan `buka-server.bat` tanpa memasang Python di PC.

Tanpa pemasangan, `python serve.py --buka` juga bisa: Whisper Base jalan di browser.

## Mengatur latihan

- Tombol **ID | EN** di bagian atas mengganti bahasa tampilan aplikasi, judul contoh, dan poin contoh yang belum diedit. Bahasa ucapan dideteksi otomatis oleh Whisper Base.
- **Target tempo bicara** memakai slider rata-rata `80–220 WPM` (bawaan `130 WPM`) dengan rentang ±20 WPM di sekitarnya (misalnya target `130` memakai rentang `110–150 WPM`). Pengukur langsung, peringatan, grafik dan ekspor JSON memakai rentang yang sama.
- **Buat poin dari judul** mengisi tiga kartu contoh. Judul seperti *Apakah AI Sedang Jadi Bubble?* memakai kata kunci dari [naskah uji](naskah-uji.md). Pilihan lain mencakup banjir, pengenalan ucapan, AI, dan demo proyek. Judul lain mendapat kerangka umum. Pencocokan dilakukan di browser tanpa model tambahan.
- Gunakan panah di bawah kartu untuk memindahkan poin beserta kata kuncinya. Browser menyimpan urutan dan pengaturan untuk latihan berikutnya.

## Model dan mode eksekusi

Aplikasi menggunakan **Whisper Base** (multibahasa Indonesia dan Inggris) dan memprioritaskan **CPU Python** (`faster-whisper` INT8) bila tersedia.

Buka **Pengenal suara dan uji rekaman → Jalankan di** untuk memilih lokasi pemrosesan:

| Pilihan | Cara bekerja |
| --- | --- |
| Otomatis (bawaan) | Memprioritaskan **CPU Python** (`faster-whisper` INT8) jika server menyediakan, dan berpindah ke browser jika tidak tersedia. |
| Python, CPU | Memaksa inferensi di **CPU Python** (berguna untuk uji berulang yang konsisten). |
| Browser, GPU / Browser, CPU | Menjalankan Whisper Base langsung di perangkat pengguna lewat WebGPU atau WebAssembly. |

## Alur

Mikrofon atau berkas → PCM mono 16 kHz → Silero VAD → Whisper Base → teks, tempo, cakupan poin dan latensi.

| Berkas | Isi |
| --- | --- |
| `capture.js` | Mengambil audio mikrofon per 100 ms |
| `worker.js` | VAD, pemotongan kalimat, Whisper Base di browser atau via server Python |
| `engine.py` | Whisper Base di Python (`faster-whisper`, memprioritaskan CPU INT8) |
| `metrics.js` | Pencocokan morfologis & cakupan poin, rentang tempo, WER, CER, tempo, recall dan latensi |
| `serve.py` | Server lokal, hanya bisa dibuka dari komputer ini |
| `app.js` | Halaman, tempo, pencocokan & cakupan kata kunci anti-kedip, hasil |

## Batasan

- Waktu tiap kata adalah perkiraan: kata dibagi rata di bagian yang terdengar ucapannya.
- Rentang tempo adalah panduan latihan. Sesuaikan dengan audiens dan tujuan presentasi.
- Pencocokan poin mengecek bentuk kata berimbuhan Indonesia/Inggris (termasuk asimilasi nasal) dan batas cakupan kata kunci per kartu (misalnya 2 dari 3 kata kunci), lalu mengunci poin yang sudah terkonfirmasi di segmen final agar tidak berkedip. Aplikasi tetap tidak menilai apakah isi penjelasan benar secara semantik.

## Menjalankan di Linux

Dari direktori ini, gunakan Python 3.10–3.13. Jika lingkungan Python sudah berisi dependensi proyek, cukup jalankan perintah terakhir.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python serve.py
```

Buka <http://localhost:8020> pada komputer yang menjalankan server. Pustaka browser, font dan bobot model perlu diunduh.

## Membuka server Linux dari Windows

Jika server sudah berjalan dan Windows memiliki OpenSSH Client, buka `buka-server.bat` dari folder bersama. Untuk jalur `\\server\pengguna\...`, peluncur memakai `pengguna@server` sebagai tujuan SSH. Jika nama folder bersama berbeda dari nama pengguna, tentukan variabel lingkungan `PELATIH_SSH` atau jalankan perintah berikut di PowerShell dengan alamat SSH yang sesuai.

```powershell
ssh.exe -NT -o ExitOnForwardFailure=yes -L 127.0.0.1:8020:127.0.0.1:8020 pengguna@server
```

Biarkan jendela SSH terbuka, buka <http://127.0.0.1:8020> di Chrome atau Edge dan izinkan mikrofon. Dalam mode Python, audio dikirim lewat SSH ke komputer server untuk dikenali. Pilih mode browser untuk menjalankan pengenalan di PC.

## Melihat latensi saat latihan

**Ucapan terdeteksi** muncul saat Silero mendeteksi suara, sebelum teks pertama tersedia. Angka **Perkiraan awal** memakai kata yang sudah dikenali setelah transkrip mencakup dua detik sejak awal ucapan. Lama tunggu juga dipengaruhi kecepatan pengenalan. Saran tempo dimulai setelah empat detik. Jendela pengukuran bertambah sampai sepuluh detik, lalu bergeser mengikuti transkrip.

Pada halaman **Latihan**, angka di samping indikator mikrofon mengikuti teks terakhir yang tampil. Tanda “–” berarti belum ada teks. Draf dihitung dari ujung potongan audio yang diproses, sedangkan teks final dihitung dari akhir suara yang terdeteksi. Keduanya berakhir saat aplikasi memperbarui teks di halaman.

Pada **Hasil → Latensi dan data teknis**, periksa p50, p95 dan jumlah sampel. Waktu ke draf pertama dihitung sejak awal suara per segmen. Pengukuran ini terpisah dari waktu pembaruan draf. Segmen pendek bisa langsung menghasilkan teks final.

## Membandingkan dua kondisi

1. Rekam presentasi lewat mikrofon lalu pilih **Unduh rekaman**. Dengarkan dan tulis ucapan persis seperti yang terdengar. Perbaiki perbedaan dari [naskah uji](naskah-uji.md) sebelum menggunakan teks sebagai acuan.
2. Di **Siapkan → Pengenal suara dan uji rekaman**, pilih **Rekaman uji**. Gunakan WAV dan mode eksekusi yang sama untuk kedua kondisi; bahasa ucapan dideteksi otomatis oleh Whisper Base.
3. Jalankan **Asli (baseline)** sampai selesai. Rekaman diumpankan per 100 ms tanpa memutar suara atau meminta izin mikrofon.
4. Di **Hasil → Uji akurasi transkrip**, tempel teks acuan dan pilih **Hitung WER**. Periksa kata yang diganti, hilang atau ditambahkan. Pilih **Unduh data latihan** untuk menyimpan JSON sebelum memulai sesi baru.
5. Pilih **Ubah persiapan**, gunakan berkas yang sama dengan **Derau putih (SNR 10 dB)** dan ulangi langkah 3–4. Jangan gunakan WAV hasil penambahan derau sebagai masukan kondisi asli.
6. Bandingkan `evaluation.wer_pct`, `latency_ms`, `samples_ms` dan `real_time_factor`. Berkas juga memuat kondisi uji, model, transkrip, penyelarasan kata, dan masukan peserta jika diisi. Nilai `evaluation` kosong hingga WER dihitung, termasuk setelah teks acuan disunting.

Saat uji pengguna, buka **Umpan balik peserta uji** sebelum mengunduh JSON. Gunakan kode peserta dan hindari identitas pribadi dalam judul maupun nama berkas. Simpan rekaman hanya dengan izin peserta. Aplikasi tidak menyimpan riwayat latihan setelah halaman ditutup.

Uji perhitungan dan pencocokan kata kunci dengan `node --test metrics.test.mjs` (Node.js 22.12+) dan pengujian server publik dengan `python -m unittest discover -s . -p "test_*.py"` setelah dependensi terpasang. Keduanya berjalan tanpa mengunduh bobot.

Lihat [naskah demo](naskah-uji.md).

## Demo publik di server Ubuntu

Server ini memakai `presentrain.service` dengan satu proses Uvicorn di `127.0.0.1:8020`. Layanan memuat Whisper Base (CPU INT8) dari cache `.venv/rel-runtime`. Nama host HTTPS mengikuti nama DNS komputer dari Tailscale. Layanan tidak membuka Funnel secara otomatis.

Periksa layanan di terminal Ubuntu.

```sh
systemctl --user status presentrain --no-pager
curl -fsS http://127.0.0.1:8020/engine
```

Jika respons memuat `"available":true`, jalankan perintah ini untuk membuka akses publik. Ikuti tautan persetujuan Tailscale jika muncul. Bagikan alamat HTTPS yang dicetak oleh Funnel.

```sh
sudo tailscale funnel --bg 8020
tailscale funnel status
```

Uji dari ponsel melalui jaringan seluler. Izinkan mikrofon dan periksa transkrip, tempo serta latensi. Siapa pun yang dapat menjangkau alamat tersebut bisa memakai CPU server. Mode Otomatis dan Python mengirim suara ke server. Pilih opsi Browser untuk memproses suara di perangkat sendiri.

Funnel dengan `--bg` tetap aktif setelah reboot. Untuk menutup akses publik sambil mempertahankan akses lokal, jalankan perintah berikut.

```sh
sudo tailscale funnel --bg 8020 off
tailscale funnel status
```

Layanan membatasi penggunaan server ke satu sesi aktif Whisper Base pada satu waktu untuk mengendalikan antrean CPU. Setelah 45 detik tanpa permintaan, sesi lain dapat mengambil tempat yang kosong. Klien yang melampaui batas menerima HTTP 429 dan dapat langsung beralih ke **Browser, CPU** atau **Browser, GPU**. Pembatasan berlaku untuk seluruh server dan per sesi. Layanan ini tidak memerlukan akun.

### Pemeliharaan

Unit systemd menggunakan direktori `%h/agy/Speech-Project`. Pertahankan berkas unit, kode aplikasi dan cache model di direktori itu. Jika berpindah cabang tanpa berkas tersebut, layanan tidak dapat berjalan kembali. Periksa log jika layanan gagal.

```sh
journalctl --user -u presentrain -n 30 --no-pager
```

Untuk memasang ulang layanan pada tata letak yang sama, gunakan Python 3.11, Tailscale yang sudah terhubung, dan port 8020 yang kosong. Jalankan dari akar repositori. Langkah pemuatan awal memerlukan jaringan jika cache kosong.

```sh
uv pip install --python .venv/bin/python -r pelatih-presentasi-web/requirements-server.txt
export HF_HOME="$PWD/.venv/rel-runtime"
cd pelatih-presentasi-web
../.venv/bin/python -c 'from public_server import create_app; create_app()'
systemctl --user enable --now "$PWD/presentrain.service"
loginctl show-user "$USER" -p Linger
```

Akun server saat ini sudah memakai `Linger=yes` sehingga layanan berjalan saat komputer menyala. Setelah memperbarui kode, jalankan `systemctl --user daemon-reload` dan `systemctl --user restart presentrain`. Proses baru memuat ulang Whisper Base.
