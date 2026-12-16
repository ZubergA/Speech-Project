# Pelatih Presentasi untuk latihan demo proyek mahasiswa

**Draf laporan teknis COMP6822001.** Uji teknis awal membandingkan Whisper Base dan Zipformer pada CPU yang sama. Pengujian bersama mahasiswa, analisis umpan balik dan kesimpulan tentang manfaat aplikasi masih terbuka.

## 1. Pendahuluan

Mahasiswa ilmu komputer yang menyiapkan demo proyek atau sidang perlu menyampaikan gagasan dalam waktu terbatas. Saat berlatih sendiri, mahasiswa harus mengawasi waktu, tempo bicara dan kelengkapan isi sekaligus. Pertanyaan yang akan diuji adalah apakah transkrip langsung, pengukur tempo dan kartu poin membantu mereka menemukan bagian yang perlu dilatih ulang.

Aplikasi mendukung satu pembicara dalam bahasa Indonesia atau Inggris. Pengguna menentukan judul, waktu dan kata kunci. Aplikasi menandai kata yang dikenali. Pengguna tetap menilai apakah penjelasannya sudah memadai dan dapat mengoreksi hasil deteksi.

**Pertanyaan teknis.** Pada CPU laptop, apakah pemrosesan streaming dapat mempercepat kemunculan teks sambil mempertahankan pengenalan kata kunci dan estimasi tempo pada presentasi Indonesia dan Inggris? Fokus utama ialah bahasa Indonesia dengan istilah teknis, disertai uji silang dalam bahasa Inggris.

## 2. Dasar pengenalan ucapan

Silero VAD memperkirakan peluang adanya suara manusia dalam bingkai 512 sampel pada 16 kHz. Deteksi dimulai ketika peluang melewati 0,5 dan berlanjut di atas 0,35. Perbedaan ambang ini membantu menghindari pemotongan ketika suara melemah sebentar.

[Whisper (Radford dkk., 2022)](https://arxiv.org/abs/2212.04356) memakai arsitektur Transformer encoder–decoder. Encoder memproses fitur log-Mel dari sinyal, lalu decoder memperkirakan token teks berikutnya dengan mempertimbangkan representasi audio dan token sebelumnya. Bahasa dipilih di awal. Model pralatih melakukan inferensi lokal selama latihan. Tidak ada pembaruan bobot model.

Untuk Whisper, aplikasi mengirim ulang bagian ujaran yang terus bertambah untuk memperbarui draf. Semakin sering draf diminta, semakin banyak audio yang diproses ulang. Transkrip final bisa memperbaiki atau mengubah draf. Salah satu konsekuensinya adalah tanda centang pada kartu dapat berubah.

Kedua checkpoint dengan encoder [Zipformer (Yao dkk., 2023)](https://arxiv.org/abs/2310.11230) memakai transduser. Encoder memproses audio secara bertahap, jaringan prediksi merangkum riwayat token dan joiner menggabungkan keduanya untuk memilih token atau simbol kosong. Status dekoder disimpan di antara paket sehingga audio sebelumnya tidak perlu dikirim ulang. Model tetap membutuhkan konteks sebelum mengeluarkan kata pertama. Interval paket 100 ms tidak menjamin latensi 100 ms.

## 3. Desain sistem

### Mengapa arsitektur berubah

Prototipe di cabang `origin/W8W8W8W8W8` (commit `8909d06`) mengeksplorasi WebSocket, Silero VAD, pengurangan derau adaptif dengan DeepFilterNet, beberapa varian Whisper, Zipformer dan Moonshine, serta stabilisasi teks. Kode menunjukkan ruang desain yang pernah dicoba. Bukti yang tersimpan belum cukup untuk menyatakan bahwa semua komponen tersebut gagal atau tidak bermanfaat.

Kami memilih alur `rel` yang lebih kecil agar kondisi audio dan batas ujaran dapat dikendalikan. Menambahkan peredaman adaptif saat mengganti model akan menyulitkan penelusuran penyebab perubahan WER. Eksperimen membandingkan dua **sistem pengenalan**. Arsitektur, data pralatih, cara dekode dan frekuensi pembaruan ikut berbeda. Hasilnya tidak mengisolasi efek satu komponen jaringan.

### Antrean pada versi awal rel

[Log diagnostik](bukti/latency-check.txt) berasal dari pemutaran dua kali klip JFK dalam satu sesi 22 detik, dengan delapan segmen final. Pada CPU, pengaturan Otomatis lama menjalankan Base untuk draf dan Small untuk final. Permintaan final menghabiskan sekitar 3,7–4,3 detik per segmen. Karena permintaan diproses bergiliran, latensi final tumbuh dari 4.416 menjadi 12.960 ms. Median 8.683 ms dan RTF 1,462 menjelaskan mengapa teks makin tertinggal. Pada pemutaran Base saja, median final 1.788 ms dan RTF 0,807. Diagnostik ini mengukur konfigurasi lama di cabang rel, terpisah dari prototipe dan uji berpasangan di bawah.

```text
Mikrofon / pemutaran berkas sesuai waktu asli
                      ↓
      PCM mono 16 kHz per 100 ms → Silero VAD di Web Worker
                      ↓
               Satu pilihan per sesi
       ┌──────────────┴────────────────┐
       ↓                               ↓
Whisper Base                     Zipformer ID / EN
Segmen yang bertambah            Sampel baru + status dekoder
Faster-Whisper / browser         sherpa-onnx di CPU Python
       └──────────────┬────────────────┘
                      ↓
         Draf → teks final → tempo, poin dan latensi
                      ↓
            Tinjauan → metrik dan umpan balik → JSON
```

Mikrofon meminta peredaman derau dan pengaturan gain dari browser. Pemutaran berkas melewati tahap tersebut. Kedua model menerima segmen dengan awal hingga 300 ms sebelum suara dan akhir hingga 200 ms setelahnya saat VAD menemukan jeda 550 ms. Untuk ucapan panjang, keduanya memotong maju pada batas bingkai pertama setelah 12 detik. Aturan lama yang memotong mundur dapat mengirim ulang audio yang sudah diterima Zipformer. Batas tetap bisa membelah kata dan perlu diperiksa pada uji panjang.

Lihat [draf Zipformer saat latihan](bukti/id-zipformer-live.png) dan [perbandingan hasil dengan Whisper](bukti/id-original-compare.png).

## 4. Implementasi

- `capture.js` menangkap audio. `worker.js` menjalankan VAD dan menjadwalkan draf Whisper paling cepat setiap 600 ms jika sudah ada sedikitnya 10 bingkai bersuara. Setelah 160 ms hening, aplikasi menunggu suara berikutnya atau finalisasi. Saat uji awal, jarak antardraf lanjutan minimal 1,5 kali waktu inferensi draf terakhir. Setelah uji, kami menghapus pengali tersebut agar teks lebih sering diperbarui. Worker meneruskan VAD selama menunggu jawaban server, memprioritaskan final dan mengambil audio terbaru saat siap membuat draf berikutnya. Worker melewati draf Whisper bila durasi permintaan sebelumnya melebihi sisa waktu menuju batas 12 detik.
- `serve.py` melayani halaman dan permintaan inferensi di localhost. `engine.py` memakai beam 1 untuk draf dan 5 untuk hasil final. Base menjadi bawaan bahasa Inggris dan pilihan cadangan jika server tidak menyediakan Zipformer. Bahasa Indonesia memakai Zipformer secara bawaan jika tersedia. Small tetap tersedia sebagai opsi eksperimental. Whisper dapat berjalan di browser, tetapi seluruh perbandingan di sini memakai CPU Python.
- `zipformer.py` memuat satu checkpoint sesuai bahasa dari [Zipformer2 Indonesia](https://huggingface.co/spacewave/sherpa-onnx-streaming-zipformer2-id) atau [Zipformer Inggris](https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26). Model Indonesia memakai modified beam search dengan empat jalur dan model Inggris memakai greedy search. Tiap sesi memiliki ID dan posisi sampel. Setelah enam bingkai bersuara, worker mengirim sampel baru secara bertahap. Saat final, dekoder mendapatkan 800 ms sampel nol untuk mengeluarkan token terakhir tanpa menunggu waktu nyata, lalu status segmen dibuang. Teks draf identik tidak dihitung sebagai pembaruan.
- `app.js` memperkirakan waktu kata dari bingkai bersuara dan panjang kata. Tempo langsung memakai jendela hingga 10 detik. Versi terbaru menampilkan perkiraan awal setelah transkrip mencakup dua detik dan memberikan saran mulai detik keempat. Jika pengguna menentukan target, rentang latihan mencakup 10 kata/menit di bawah dan di atas target. Uji awal memakai rentang bawaan 110–160 kata/menit. Kedua aturan ini perlu divalidasi dengan pengguna.
- `metrics.js` menghitung jarak edit, statistik latensi dan derau sintetis di browser. Ekspor JSON memuat kondisi, model, sampel waktu, kata acuan dan hasil. Pengunduhan pustaka serta bobot memerlukan jaringan saat aset belum tersedia.

## 5. Eksperimen teknis

### Prosedur dan data

Pada 16 Desember 2026, pengujian melalui Chromium 156 headless memakai Intel Core i7-4510U, Ubuntu, Python 3.11.18, Faster-Whisper 1.2.1 dan Whisper Base INT8 pada CPU. Audio berasal dari [klip uji JFK dalam repositori Whisper](https://github.com/openai/whisper/blob/main/tests/jfk.flac). SHA-256 berkas FLAC adalah `63a4b1e4c1dc655ac70961ffbf518acd249df237e5a0152faae9a4a836949715`. Perintah konversi memakai FFmpeg 7.0.2.

```sh
ffmpeg -i jfk.flac -ar 16000 -ac 1 jfk.wav
```

Klip berdurasi 11 detik dengan 22 kata acuan. Bahasa diatur ke Inggris. Setiap kondisi dijalankan sekali pada uji awal Whisper dengan [prosedur uji berpasangan](README.md#membandingkan-dua-kondisi). Baseline memakai rekaman asli. E1 menambahkan derau putih pseudorandom dengan seed 6822001. Energi derau diskalakan agar SNR seluruh berkas mencapai 10 dB, termasuk bagian hening. Kedua kondisi memakai acuan yang sama.

### Metrik

- WER = 100 × (substitusi + penghapusan + penyisipan) / jumlah kata acuan. Teks dinormalisasi ke huruf kecil dan tanda baca menjadi pemisah kata. CER memakai operasi serupa pada karakter termasuk spasi tunggal. Demi membatasi beban browser, WER menolak perbandingan di atas 16 juta pasangan kata dan CER dilewati di atas 64 juta pasangan karakter.
- Latensi pertama diukur dari awal suara menurut VAD ke draf pertama yang berisi teks per segmen. Segmen tanpa draf dikecualikan dari metrik ini. Latensi draf dihitung dari ujung audio yang dikenali ke pembaruan teks. Latensi final dimulai di akhir bingkai bersuara terakhir dan mencakup penantian hening jika ada.
- Titik akhir adalah pembaruan DOM. Waktu audio diestimasi dari penerimaan paket mikrofon atau jadwal paket rekaman, menggunakan jam monoton dengan jeda manual dikeluarkan. Waktu perangkat keras mikrofon dan pengecatan piksel layar tidak diukur. Persentil memakai interpolasi linear.
- RTF adalah total waktu permintaan pengenalan, termasuk semua paket streaming yang belum menghasilkan teks, dibagi durasi audio. RTF mencakup komunikasi localhost saat memakai Python. Pemuatan awal model dan pemrosesan VAD terpisah dari RTF.

- Recall kata kunci = jumlah frasa unik acuan yang juga muncul di transkrip dibagi jumlah frasa unik dari kartu yang ada di acuan. Pencocokan persis setelah normalisasi. Kartu langsung lebih toleran terhadap akhiran atau satu huruf yang keliru pada kata panjang.
- Galat absolut tempo = 60 × |jumlah kata hipotesis − jumlah kata acuan| / durasi rekaman dalam detik. Metrik ini memakai durasi yang sama termasuk hening dan mengukur galat akibat perbedaan jumlah kata. Metrik ini belum menguji ketepatan waktu kata pada grafik tempo.

### Uji awal Whisper Base

Kolom waktu menyatakan p50 / p95 dalam milidetik. Angka dalam tanda kurung menunjukkan jumlah sampel per metrik.

| Kondisi dan data | WER | CER | Draf pertama | Pembaruan draf | Final | RTF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Asli](bukti/original.json) | 0% | 0% | 2408 / 2513 (3) | 1224 / 1598 (3) | 1772 / 1801 (4) | 0,786 |
| [Derau 10 dB](bukti/noise.json) | 9,09% | 3,85% | 2344 / 2834 (4) | 1192 / 1235 (4) | 2014 / 2659 (4) | 0,928 |

| Kata acuan | Hasil E1 | Jenis | Dampak pada latihan |
| --- | --- | --- | --- |
| americans | america | Substitusi | Poin dengan kata kunci *americans* terlewat. |
| ask | and | Substitusi | Poin *ask* baru terdeteksi pada kemunculan kedua, sekitar detik 8,45 dibanding 3,71 pada baseline. |

Dua substitusi dari 22 kata menghasilkan WER 9,09%. Tidak ada penyisipan atau penghapusan. Teks muncul sebelum klip selesai pada kedua kondisi. Walau RTF kurang dari satu, median waktu hingga draf pertama masih lebih dari dua detik. Waktu komputasi total dan waktu menunggu teks menjawab pertanyaan berbeda.

Satu klip pendek berbahasa Inggris tidak cukup untuk menyimpulkan keandalan pada presentasi mahasiswa. Jumlah sampel juga terlalu kecil untuk menafsirkan p95 sebagai batas umum. Ulangi pada beberapa pembicara dengan [naskah bahasa Indonesia](naskah-uji.md), termasuk istilah teknis. Untuk setiap kondisi, jumlahkan seluruh operasi edit dan bagi dengan total kata acuan. Gabungkan sampel waktu mentah sebelum menghitung persentil.

### Perbandingan berpasangan pada versi dua model

Tabel ini merekam hasil sebelum perubahan jadwal draf dan tampilan tempo. Kami menjalankan setiap pasangan sekali secara bergiliran di Chromium 156 pada mesin yang sama, dua thread CPU per model, INT8, sherpa-onnx 2.0.4 dan Faster-Whisper 1.2.1. Waktu pemuatan dan pemanasan model dikeluarkan. Rekaman masuk sesuai waktu asli melalui pekerja yang sama seperti mikrofon. Aplikasi mencocokkan SHA-256 PCM, kondisi, bahasa, batas VAD, acuan, kartu, jenis perangkat dan jumlah thread sebelum [menampilkan perbandingan](README.md#membandingkan-dua-model). Uji asli, cepat dan panjang diawali Zipformer. Uji derau dan istilah diawali Base.

- **ID asli** menggabungkan dua berkas uji [Google FLEURS](https://huggingface.co/datasets/google/fleurs) (Conneau dkk., 2022, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), `id_id/test`, berurutan `10000183170391984234.wav` dan `11625620854961261500.wav`. FFmpeg 7.0.2 menggabungkannya ke PCM 16-bit mono 16 kHz, 18,54 detik. Acuan 28 kata dari kolom ketiga [test.tsv](https://huggingface.co/datasets/google/fleurs/blob/main/data/id_id/test.tsv). Kartu model Indonesia mencantumkan FLEURS sebagai sumber pelatihan. Tidak ada verifikasi independen tentang kemungkinan tumpang tindih rekaman.
- **EN asli** memakai klip JFK dan acuan uji awal. **Derau** memakai masing-masing berkas asli dengan pengaturan 10 dB di atas.
- **Cepat** memakai berkas ID dengan filter FFmpeg `atempo=1.25`. **Panjang** menyambung rentang 0,40–7,10 dan 9,90–17,10 detik dari ID asli, lalu mengulang hasilnya lima kali menjadi 69,5 detik. Pengulangan menguji beban berkelanjutan dengan ujaran yang sama.
- **Istilah** memakai suara sintetis eSpeak NG 1.52.0 dengan `-v id -s 145`, diubah ke mono 16 kHz. Kalimat Indonesia memuat istilah *training*, *machine learning* dan *accuracy*. Acuan berasal dari teks masukan. Lafal sintetis bisa menyimpang. Uji ini hanya menguji alur dan potensi kesalahan. Presentasi campuran alami dengan acuan yang diperiksa manusia masih diperlukan.

Persentase untuk WER, CER dan recall. Waktu dalam ms sebagai p50 / p95 (jumlah sampel). Galat tempo dalam kata per menit. Setiap tautan membuka ekspor sesi lengkap.

| Kondisi | Model | WER | CER | Recall | Galat tempo | Draf pertama | Final | RTF |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ID asli | [Base](bukti/id-original-base.json) | 3,57 | 0,51 | 83,33 | 0 | 1872 / 2190 (2) | 2513 / 2649 (2) | 0,693 |
| ID asli | [Zipformer](bukti/id-original-zipformer.json) | 0 | 0 | 100 | 0 | 643 / 672 (2) | 701 / 703 (2) | 0,111 |
| ID 10 dB | [Base](bukti/id-noise-base.json) | 7,14 | 1,52 | 83,33 | 0 | 1900 / 2238 (2) | 2576 / 2770 (2) | 0,701 |
| ID 10 dB | [Zipformer](bukti/id-noise-zipformer.json) | 0 | 0 | 100 | 0 | 630 / 643 (2) | 683 / 687 (2) | 0,096 |
| ID cepat | [Base](bukti/id-fast-base.json) | 7,14 | 1,02 | 83,33 | 0 | 1817 / 2087 (2) | 2057 / 2113 (2) | 0,668 |
| ID cepat | [Zipformer](bukti/id-fast-zipformer.json) | 0 | 0 | 100 | 0 | 642 / 653 (2) | 718 / 731 (2) | 0,097 |
| ID panjang | [Base](bukti/id-long-base.json) | 8,57 | 3,44 | 100 | 1,7 | 3190 / 3755 (6) | 1944 / 2544 (6) | 0,741 |
| ID panjang | [Zipformer](bukti/id-long-zipformer.json) | 2,14 | 0,91 | 100 | 1,7 | 868 / 887 (6) | 69 / 170 (6) | 0,134 |
| ID istilah¹ | [Base](bukti/id-technical-base.json) | 45,83 | 24,22 | 50 | 9,2 | 2075 / 2075 (1) | 3204 / 4396 (2) | 0,99 |
| ID istilah¹ | [Zipformer](bukti/id-technical-zipformer.json) | 33,33 | 19,88 | 16,67 | 9,2 | 834 / 856 (2) | 252 / 419 (2) | 0,136 |
| EN asli | [Base](bukti/en-original-base.json) | 0 | 0 | 100 | 0 | 2260 / 2421 (4) | 1796 / 2261 (4) | 0,855 |
| EN asli | [Zipformer](bukti/en-original-zipformer.json) | 13,64 | 7,69 | 100 | 0 | 933 / 951 (3) | 700 / 708 (4) | 0,147 |
| EN 10 dB | [Base](bukti/en-noise-base.json) | 9,09 | 3,85 | 66,67 | 0 | 2333 / 2964 (4) | 1975 / 2750 (4) | 0,914 |
| EN 10 dB | [Zipformer](bukti/en-noise-zipformer.json) | 22,73 | 11,54 | 33,33 | 5,5 | 1079 / 1251 (4) | 722 / 769 (4) | 0,146 |

¹ Suara sintetis. Satu draf pertama dari dua segmen untuk Base pada uji ini. Persentil dengan sampel kecil menggambarkan sesi itu saja. Pada uji panjang, batas paksa menutup segmen tanpa menunggu jeda 550 ms sehingga angka final tidak sebanding langsung dengan final setelah jeda alami.

## 6. Pengujian pengguna

**Status saat ini — belum ada data peserta.** Rekrut minimal lima mahasiswa yang sedang menyiapkan presentasi proyek, seminar atau sidang. Catat konteks presentasi, bahasa dan pengalaman latihan yang relevan dengan kode anonim. Minta izin sebelum menyimpan rekaman atau kutipan.

1. Selang-selingkan urutan model antarpeserta. Untuk tiap model, minta peserta menyiapkan tiga poin, memilih bahasa, lalu menyampaikan demo satu menit sambil melihat tempo dan kartu.
2. Minta peserta meninjau bagian yang terlalu cepat, memutar satu bagian transkrip, dan mengoreksi kartu bila perlu. Catat tugas yang selesai, bantuan yang dibutuhkan, jeda yang mengganggu dan kesalahan yang memengaruhi tindakan peserta.
3. Minta peserta mengisi empat nilai 1–5 dan komentar melalui **Umpan balik peserta uji**. Pengamat mengisi catatan tugas dan kendala. Unduh JSON sebelum latihan berikutnya.
4. Laporkan jumlah peserta, distribusi penilaian, kutipan dengan izin dan contoh hasil tugas. Pisahkan sesi dengan masalah teknis. Bandingkan kedua penilaian setiap peserta dan catat model yang dipilih beserta alasannya. Gunakan pemutaran WAV yang sama untuk perbandingan teknis. Pertahankan komentar yang berbeda dari kecenderungan umum.

## 7. Pembahasan

Pada ID asli, median draf pertama Zipformer muncul 1.229 ms lebih awal. Base menulis *konfensional* untuk *konvensional*. Karena jumlah kata tetap 28, galat tempo nol meskipun satu frasa kunci hilang dalam penilaian persis. Pada EN asli, Base mengenali seluruh kata. Zipformer mengganti *so* dengan *saw*, *what* dengan *like* dan *ask* dengan *and*. Kemunculan *ask* lainnya tetap benar. Ketiga frasa kunci masih terdeteksi.

Pada uji 69,5 detik, keenam segmen menghasilkan draf di kedua model. RTF Base 0,741 dan Zipformer 0,134. Median waktu hingga draf pertama mencapai 3.190 ms pada Base dan 868 ms pada Zipformer. Angka 69 ms pada kolom final Zipformer hanya mengukur penyelesaian sejak batas suara. Angka ini tidak mewakili waktu tunggu sejak kalimat dimulai. Recall mencapai 100% pada keduanya karena frasa yang sempat salah dikenali masih muncul dengan benar di pengulangan lain.

Pada uji sintetis, WER Zipformer lebih rendah tetapi hanya satu dari enam frasa cocok. Base mengenali tiga. Salah satu pasangan yang hilang pada Zipformer ialah *training model* yang muncul sebagai *trailing mobil*. WER, recall dan galat tempo mengukur aspek yang berbeda. Penting untuk memeriksa contoh secara langsung.

Pada uji teknis awal, satu kesalahan kata cukup untuk menghilangkan satu dari tiga tanda centang. Koreksi manual membantu peserta meninjau hasil, tetapi belum ada bukti bahwa mereka menemukan atau memahami kontrol tersebut. Saat data tersedia, hubungkan komentar soal keterlambatan dengan latensi sesi yang sama. Cocokkan keluhan kata kunci dengan penyelarasan kata dan bedakan kesalahan ASR dari masalah aturan pencocokan. Catat juga kasus saat skor dan pengalaman peserta berbeda.

## 8. Kesimpulan sementara

Pada klip Indonesia asli, Zipformer menghasilkan draf dan final lebih cepat dengan semua frasa kunci terdeteksi. Pada kedua kondisi Inggris, Base menghasilkan WER lebih rendah. Kami memilih Zipformer untuk latihan bahasa Indonesia dan Base untuk bahasa Inggris. Dalam uji pengguna, periksa apakah RTF tetap di bawah satu dan apakah perbaikan latensi p95 disertai recall kata kunci serta galat tempo yang dapat diterima pada rekaman mahasiswa. Kesimpulan tentang kepuasan dan manfaat menunggu data peserta.

## Catatan penggunaan AI dan verifikasi

Codex membantu membaca persyaratan, mengubah kode, menjalankan pengujian dan menulis draf laporan ini. Pengujian otomatis memeriksa rumus WER, persentil, waktu setelah perekaman berhenti, derau deterministik, keluaran antarmuka dan ekspor. Pengujian jalur mikrofon memakai masukan audio simulasi di Chromium. Peserta manusia belum dilibatkan. Tim perlu memeriksa hasil, menambahkan catatan penggunaan AI lainnya dan menulis refleksi pribadi sesuai pengalaman masing-masing.
