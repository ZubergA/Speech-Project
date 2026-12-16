# Pelatih Presentasi

Latihan presentasi dengan umpan balik langsung: tempo bicara, waktu, dan poin yang sudah disebut. Suara dikenali di perangkat sendiri, tanpa API speech recognition eksternal.

## Menjalankan

Klik dua kali `mulai.bat`, lalu izinkan mikrofon di Chrome atau Edge. Alamatnya <http://localhost:8020>.

Peluncur memasang Faster-Whisper dan sherpa-onnx di `%USERPROFILE%\.pelatih-presentasi` dengan Python 3.10–3.13. Jalankan kembali peluncur setelah memperbarui aplikasi. Saat pertama dipilih, model diunduh ke cache Hugging Face. Zipformer membutuhkan sekitar 72 MB per bahasa. Untuk koneksi ke server Linux yang sudah berjalan, gunakan `buka-server.bat` tanpa memasang Python di PC.

Tanpa pemasangan, `python serve.py --buka` juga bisa: Whisper Base jalan di browser.

## Mengatur latihan

- **Bahasa presentasi** mengubah bahasa pengenalan ucapan dan tampilan aplikasi. Judul dan kartu contoh yang belum diedit ikut berganti bahasa. Teks yang kamu tulis tetap sama.
- **Target tempo (WPM)** menerima angka bulat 50–300. Misalnya, target 140 memakai rentang 130–150 kata per menit. Kosongkan untuk memakai rentang bawaan 110–160. Pengukur langsung, peringatan, grafik dan ekspor JSON memakai rentang yang sama.
- **Buat poin dari judul** mengisi tiga kartu contoh. Judul seperti *Apakah AI Sedang Jadi Bubble?* memakai kata kunci dari [naskah uji](naskah-uji.md). Pilihan lain mencakup banjir, pengenalan ucapan, AI, dan demo proyek. Judul lain mendapat kerangka umum. Pencocokan dilakukan di browser tanpa model tambahan.
- Gunakan panah di bawah kartu untuk memindahkan poin beserta kata kuncinya. Browser menyimpan urutan dan pengaturan untuk latihan berikutnya.

## Memilih model

Buka **Pengenal suara dan uji rekaman**. Pilih satu model sebelum memulai latihan. Aplikasi menyimpan pilihan model untuk setiap bahasa. Jika server tidak menyediakan Zipformer, bahasa Indonesia juga memakai Whisper Base secara bawaan.

| Pilihan | Cara bekerja |
| --- | --- |
| Whisper Base (bawaan Inggris) | Memproses ulang segmen untuk draf dan teks final. |
| Zipformer Streaming (bawaan Indonesia) | Memakai CPU Python dan model terpisah untuk Indonesia atau Inggris. Hanya sampel baru diteruskan ke dekoder selama segmen berlangsung. |
| Whisper Small | Eksperimental. Pada CPU Python, Base membuat draf dan Small memproses hasil final. Antrean dapat tumbuh pada CPU lambat. |

**Jalankan di → Otomatis** mengutamakan Python untuk Whisper dan memakai browser jika pustaka Python tidak tersedia. Mode browser hanya mendukung Whisper. Jika instalasi Zipformer bermasalah, aplikasi melaporkan kegagalan dan pengguna bisa memilih Base.

## Alur

Mikrofon atau berkas → PCM mono 16 kHz → Silero VAD → model terpilih → teks, tempo, poin dan latensi.

| Berkas | Isi |
| --- | --- |
| `capture.js` | Mengambil audio mikrofon per 100 ms |
| `worker.js` | VAD, pemotongan kalimat, Whisper di browser |
| `engine.py` | Whisper di Python (faster-whisper) |
| `zipformer.py` | Pengenalan streaming, satu status dekoder per sesi dan segmen |
| `metrics.js` | WER, CER, tempo, recall, latensi dan validasi perbandingan |
| `serve.py` | Server lokal, hanya bisa dibuka dari komputer ini |
| `app.js` | Halaman, tempo, pencocokan kata kunci, hasil |

## Batasan

- Waktu tiap kata adalah perkiraan: kata dibagi rata di bagian yang terdengar ucapannya.
- Rentang tempo adalah panduan latihan. Sesuaikan dengan audiens dan tujuan presentasi.
- Aplikasi hanya mengecek apakah kata kunci disebut, bukan apakah penjelasannya benar.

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

## Membandingkan dua model

1. Siapkan **satu WAV** dengan transkrip yang sudah diperiksa. Pilih **Rekaman uji**, **Whisper Base** dan **Python, CPU**. Pilih bahasa, kondisi, poin serta kata kunci.
2. Jalankan sampai selesai tanpa menjeda atau berpindah tab. Tempel acuan, pilih **Hitung WER**, lalu **Unduh data latihan**.
3. Pilih **Ubah persiapan**, ganti model ke **Zipformer Streaming** dan ulangi langkah kedua dengan acuan yang sama.
4. Di **Siapkan → Bandingkan hasil dua model**, pilih kedua JSON sekaligus (Ctrl + klik di Windows). Perbandingan berlangsung di browser. Untuk contoh, klik **Lihat contoh hasil uji bahasa Indonesia** atau pilih [Base](bukti/id-original-base.json) dan [Zipformer](bukti/id-original-zipformer.json).
5. Ulangi pada perangkat dan koneksi yang sama, dengan beban latar serupa. Tukar urutan model untuk ulangan berikutnya. Aplikasi memeriksa jumlah thread dan jenis perangkat. Kesamaan perangkat fisik dan kondisi jaringan perlu dipastikan oleh penguji.

SHA-256 dihitung dari PCM mono hasil dekode sebelum penambahan derau. Perbandingan memeriksa identitas audio, durasi, kondisi, konfigurasi derau, bahasa, batas ujaran, perangkat, kata acuan dan kartu. JSON lama, sesi mikrofon, sesi yang dipotong, atau hasil tanpa WER tidak bisa dipasangkan. Label bicara cepat, istilah teknis dan ucapan panjang mengharuskan rekaman yang sesuai. Hanya opsi derau yang mengubah audio.

Recall mengukur persentase frasa kunci unik dalam acuan yang muncul persis setelah normalisasi di transkrip. Nilai kosong berarti tidak ada kata kunci acuan. Kartu latihan menerima variasi akhiran dan ejaan. Galat tempo memakai selisih absolut jumlah kata ternormalisasi per menit untuk **seluruh durasi rekaman**, termasuk jeda. Pengukur langsung tetap memakai jendela 10 detik.

## Membandingkan dua kondisi

1. Rekam presentasi lewat mikrofon lalu pilih **Unduh rekaman**. Dengarkan dan tulis ucapan persis seperti yang terdengar. Perbaiki perbedaan dari [naskah uji](naskah-uji.md) sebelum menggunakan teks sebagai acuan.
2. Di **Siapkan → Pengenal suara dan uji rekaman**, pilih **Rekaman uji**. Gunakan WAV, bahasa yang sesuai, dan model yang sama untuk kedua kondisi.
3. Jalankan **Asli (baseline)** sampai selesai. Rekaman diumpankan per 100 ms tanpa memutar suara atau meminta izin mikrofon.
4. Di **Hasil → Uji akurasi transkrip**, tempel teks acuan dan pilih **Hitung WER**. Periksa kata yang diganti, hilang atau ditambahkan. Pilih **Unduh data latihan** untuk menyimpan JSON sebelum memulai sesi baru.
5. Pilih **Ubah persiapan**, gunakan berkas yang sama dengan **Derau putih (SNR 10 dB)** dan ulangi langkah 3–4. Jangan gunakan WAV hasil penambahan derau sebagai masukan kondisi asli.
6. Bandingkan `evaluation.wer_pct`, `latency_ms`, `samples_ms` dan `real_time_factor`. Berkas juga memuat kondisi uji, model, transkrip, penyelarasan kata, dan masukan peserta jika diisi. Nilai `evaluation` kosong hingga WER dihitung, termasuk setelah teks acuan disunting.

Saat uji pengguna, buka **Umpan balik peserta uji** sebelum mengunduh JSON. Gunakan kode peserta dan hindari identitas pribadi dalam judul maupun nama berkas. Simpan rekaman hanya dengan izin peserta. Aplikasi tidak menyimpan riwayat latihan setelah halaman ditutup.

Uji perhitungan dengan `node --test metrics.test.mjs` (Node.js 22.12+) dan protokol streaming dengan `python -m unittest test_zipformer` setelah dependensi terpasang. Keduanya berjalan tanpa mengunduh bobot.

Lihat [laporan dan hasil uji](LAPORAN.md), [materi presentasi](PRESENTASI.pdf) dan [naskah demo](naskah-uji.md).
