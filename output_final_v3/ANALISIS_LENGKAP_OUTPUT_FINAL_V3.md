# Analisis Lengkap `output_final_v3`

## Kesimpulan utama

- Folder berisi manifest split untuk **2.490 citra**, semuanya memiliki hash unik. Distribusi manifest: train **1.223**, validation **240**, test **1.027**.
- Tidak ada irisan hash antar train, validation, dan test.
- **Split ini tidak memenuhi aturan jeda validation awal.** Kode v3 memakai fallback ke kandidat dengan jeda berapa pun jika tidak tersedia jeda `>2` detik. Empat kelas akhirnya terpotong pada jeda **0,233–0,267 detik**. Ini bukan split yang lolos aturan awal dan tidak boleh disebut bebas kebocoran.
- Artefak training dan evaluasi sudah ada di folder. Analisis ini hanya membaca artefak dan metadata, serta memperbaiki tata letak legend grafik; **tidak menjalankan training, evaluasi, atau ekstraksi landmark**.
- `LAPORAN_SPLIT_V3.md` adalah snapshot lama saat split masih berhenti di gate validation kelas A. Laporan ini menggunakan artefak folder yang lebih baru.

## 1. Cohort dan distribusi split

Jumlah cohort diperiksa kembali dari `DateTimeOriginal` dan `SubsecTimeOriginal` EXIF:

| Kelas | Dini hari 27 Nov | Pagi 27 Nov | E, 28 Nov | Di luar cohort | Total |
|---|---:|---:|---:|---:|---:|
| A | 274 | 219 | 0 | 0 | 493 |
| E | 134 | 115 | 254 | 0 | 503 |
| I | 274 | 224 | 0 | 0 | 498 |
| O | 260 | 231 | 0 | 0 | 491 |
| U | 267 | 238 | 0 | 0 | 505 |
| **Total** | **1.209** | **1.027** | **254** | **0** | **2.490** |

Semua citra pagi masuk test dan seluruh citra kelas E tanggal 28 November masuk train. Validation diambil dari bagian akhir sesi dini hari; sisa data dini hari masuk train.

| Kelas | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| A | 219 | 55 | 219 | 493 |
| E | 363 | 25 | 115 | 503 |
| I | 219 | 55 | 224 | 498 |
| O | 208 | 52 | 231 | 491 |
| U | 214 | 53 | 238 | 505 |
| **Total** | **1.223** | **240** | **1.027** | **2.490** |

Untuk setiap kelas, jumlah ketiga split sama dengan total kelas. Angka cohort sesuai dengan hasil pemindaian EXIF; tidak ada file yang berada di luar cohort.

## 2. Batas validation dan kepatuhan terhadap aturan

Tabel berikut dihitung ulang dari EXIF dan aturan pemilihan yang tertulis pada cell split v3. Untuk E, tersedia kandidat jeda `>2` detik dalam rentang proporsi yang diizinkan. Untuk empat kelas lain, kode v3 jatuh kembali ke kandidat dalam rentang 10–30% walaupun jedanya tidak lebih dari 2 detik.

| Kelas | Data dini hari | Validation | Proporsi validation | Jeda batas terpilih | Jeda `>2` detik tersedia? |
|---|---:|---:|---:|---:|---|
| A | 274 | 55 | 20,073% | 0,233 detik | Tidak |
| E | 134 | 25 | 18,657% | 1.312,833 detik | Ya |
| I | 274 | 55 | 20,073% | 0,233 detik | Tidak |
| O | 260 | 52 | 20,000% | 0,267 detik | Tidak |
| U | 267 | 53 | 19,850% | 0,233 detik | Tidak |

Rasio validation memang berada di 10–30% untuk semua kelas, tetapi aturan meminta titik potong pada jeda **lebih dari 2 detik** dan meminta proses dihentikan jika titik itu tidak tersedia. Kode v3 justru mengizinkan fallback. Karena itu, hasil split v3 **tidak sesuai spesifikasi tersebut**. Kedekatan waktu validation-train dan nilai kemiripan di bawah merupakan risiko yang perlu dipertimbangkan; hasil model tidak membatalkan masalah ini.

Selain itu, pemeriksaan source `code_final_v3.ipynb` menunjukkan cell split memakai `df_clean["cohort"]`, tetapi tidak ada cell source tersimpan yang membuat kolom `cohort`. Jadi notebook tersimpan saat ini tidak dapat mereproduksi split dari kernel bersih tanpa state/kode tambahan. Manifest tetap dapat diaudit sebagai artefak hasil, tetapi reproduksibilitas notebook belum terbukti.

## 3. Hash dan duplikasi

`manifest_dataset.csv` berisi **2.490 baris dan 2.490 hash unik**. Irisan hash yang dihitung:

| Perbandingan | Hash sama |
|---|---:|
| Train ∩ validation | 0 |
| Train ∩ test | 0 |
| Validation ∩ test | 0 |

Ini memastikan tidak ada duplikat byte-identik yang tersebar antar-split dalam manifest. Pemeriksaan hash tidak mendeteksi foto berbeda dari burst yang sama atau foto dengan pose/latar serupa.

## 4. Deteksi landmark

| Split | Total | Terdeteksi | Gagal | Cakupan |
|---|---:|---:|---:|---:|
| Train | 1.223 | 1.212 | 11 | 99,10% |
| Validation | 240 | 238 | 2 | 99,17% |
| Test | 1.027 | 1.024 | 3 | 99,71% |
| **Total** | **2.490** | **2.474** | **16** | **99,36%** |

Kegagalan train: A=5, E=1, I=2, O=3, U=0. Kegagalan validation: I=2. Kegagalan test: O=3. Tidak ada kegagalan pada kelas U.

`landmarks_extracted.npz` memuat fitur 63 koordinat untuk 21 landmark; matriks terdeteksi yang digunakan training tercatat berukuran train `(1212, 63)`, validation `(238, 63)`, dan test `(1024, 63)`. Grafik deteksi ada di [deteksi_landmark.png](deteksi_landmark.png), sedangkan rincian per kelas/split ada di [deteksi_landmark_per_kelas_split.csv](deteksi_landmark_per_kelas_split.csv).

## 5. Pemeriksaan kemiripan lintas split

Kedua ukuran memeriksa semua kelas tanpa menyaring berdasarkan label. Fitur citra adalah korelasi thumbnail grayscale 64×48; fitur landmark memakai normalisasi wrist/skala yang ada di notebook lalu jarak L2. Jumlah kandidat dan rentang skor untuk 30 pasangan teratas:

| Ukuran | Perbandingan | Pasangan diperiksa | Rentang nilai top-30 |
|---|---|---:|---:|
| Korelasi citra | Test vs train+validation | 1.502.501 | 0,838104–0,876782 |
| Korelasi citra | Validation vs train | 293.520 | 0,868042–0,985018 |
| Jarak landmark L2 | Test vs train+validation | 1.484.800 | 0,106217–0,140896 |
| Jarak landmark L2 | Validation vs train | 288.456 | 0,085971–0,153553 |

### Pemeriksaan visual

Keempat lembar top-30 diperiksa berdampingan. Temuan visual:

- **Citra test vs train+validation:** 30 skor korelasi tertinggi berasal dari pasangan I–E (23) atau I–A (7), bukan pasangan kelas sama. Tidak ada yang dapat dipastikan sebagai foto hampir identik dari thumbnail; karena thumbnail tidak cukup memastikan apakah kemiripan latar terang itu latar yang sama, semua 30 ditandai **tidak pasti**.
- **Citra validation vs train:** pasangan peringkat 1, 2, 8, dan 27 tampak seperti foto beruntun/hampir identik: gestur dan komposisi sangat dekat, dengan jarak EXIF masing-masing sekitar 0,233; 0,267; 0,500; dan 0,500 detik. Pasangan-pasangan itu juga memperlihatkan latar yang sama. Lima pasangan lain ditandai hanya mirip pose, dan 21 tidak pasti. Latar ditandai sama pada 9 pasangan dan tidak pasti pada 21 lainnya.
- **Landmark test vs train+validation:** pasangan teratas terdiri dari U–U (27) dan I–I (3). Semua 30 ditandai hanya mirip pose; gambar berasal dari sesi pagi dan dini hari dengan latar/komposisi yang berbeda, bukan duplikat foto.
- **Landmark validation vs train:** seluruh pasangan top-30 adalah A–A (20) atau U–U (10). Dua pasangan U teratas berasal dari pengambilan berurutan dengan latar yang sama dan ditandai foto beruntun/hampir identik; 28 pasangan lainnya ditandai hanya mirip pose. Latar dinilai sama pada seluruh lembar ini karena pasangan berasal dari lingkungan pengambilan yang sama.

File gambar dan CSV perbandingan:

| Perbandingan | CSV | Gambar top-30 |
|---|---|---|
| Citra, test vs train+validation | [pasangan30_image_test_vs_train_validation.csv](pasangan30_image_test_vs_train_validation.csv) | [pasangan30_image_test_vs_train_validation.png](pasangan30_image_test_vs_train_validation.png) |
| Citra, validation vs train | [pasangan30_image_validation_vs_train.csv](pasangan30_image_validation_vs_train.csv) | [pasangan30_image_validation_vs_train.png](pasangan30_image_validation_vs_train.png) |
| Landmark, test vs train+validation | [pasangan30_landmark_test_vs_train_validation.csv](pasangan30_landmark_test_vs_train_validation.csv) | [pasangan30_landmark_test_vs_train_validation.png](pasangan30_landmark_test_vs_train_validation.png) |
| Landmark, validation vs train | [pasangan30_landmark_validation_vs_train.csv](pasangan30_landmark_validation_vs_train.csv) | [pasangan30_landmark_validation_vs_train.png](pasangan30_landmark_validation_vs_train.png) |

Kolom `penilaian_visual`, `latar_sama`, dan `catatan_visual` sudah diisi untuk 120 baris top-30. Penilaian dibuat dari pemeriksaan visual lembar pasangan; kategori “tidak pasti” dipakai bila thumbnail tidak cukup untuk menyimpulkan. Pemeriksaan hanya mencakup 30 pasangan teratas per ukuran/perbandingan dan **tidak menjamin seluruh pasangan** bebas kemiripan atau kebocoran.

## 6. Artefak training dan evaluasi yang sudah ada

Artefak berikut sudah tersimpan sebelum analisis ini; angkanya dibaca dari CSV/JSON, bukan dihasilkan dengan menjalankan training saat ini.

| Metrik | E0 | E1 |
|---|---:|---:|
| Validation accuracy | 1,0000 | 1,0000 |
| Validation macro-F1 | 1,0000 | 1,0000 |
| Validation loss | 0,0000231612 | 0,0000000516 |
| Akurasi pada test terdeteksi (1.024 citra) | 1,0000 | 1,0000 |
| Macro-F1 pada test terdeteksi | 1,0000 | 1,0000 |
| Salah klasifikasi pada test terdeteksi | 0 | 0 |
| Akurasi end-to-end dari 1.027 test | 0,997079 | 0,997079 |

Precision, recall, dan F1 untuk semua lima kelas pada kedua model tercatat 1,0000. Tiga citra test yang tidak menghasilkan prediksi adalah kelas O karena deteksi landmark gagal; itulah sebabnya akurasi end-to-end lebih rendah daripada akurasi pada citra yang terdeteksi. Konfigurasi menyatakan E1 sebagai model terpilih. Kedua history masing-masing berisi 80 epoch; file model, confusion matrix, kurva training, dan analisis kesalahan juga berada di folder.

Angka sempurna tersebut **tidak membuktikan generalisasi bebas kebocoran**: validation berasal dari sesi dini hari yang sama dengan train, empat batas melanggar aturan jeda, dan sejumlah pasangan validation-train berdekatan waktunya/berpose sangat mirip.

## 7. Grafik dan inventaris

Folder berisi **34 file**: 14 PNG, 11 CSV, 3 JSON, 3 model Keras, 1 NPZ, dan 2 Markdown. Artefak utamanya:

- Split dan cohort: [manifest_dataset.csv](manifest_dataset.csv), [distribusi_cohort.csv](distribusi_cohort.csv), [distribusi_kelas_awal_dan_split.png](distribusi_kelas_awal_dan_split.png).
- Landmark: [landmarks_extracted.npz](landmarks_extracted.npz), [deteksi_landmark_per_kelas_split.csv](deteksi_landmark_per_kelas_split.csv), [deteksi_landmark.png](deteksi_landmark.png).
- Training dan evaluasi: `training_history.json`, `perbandingan_validasi.csv`, `perbandingan_test_e0_e1.csv`, `metrik_per_kelas_test.csv`, `model_e0.keras`, `model_e1.keras`, dan `model_terpilih.keras`.

Legend pada [distribusi_kelas_awal_dan_split.png](distribusi_kelas_awal_dan_split.png) berada di luar area plot. Legend [deteksi_landmark.png](deteksi_landmark.png) sebelumnya juga muncul di dalam kedua subplot karena plot Pandas membuat legend per-axis. Source cell grafik diperbaiki agar menghapus legend per-axis sebelum membuat legend global; gambar kemudian diregenerasi hanya dari CSV deteksi yang sudah ada. Tidak ada ekstraksi landmark atau training saat memperbaiki gambar.

## Kesimpulan

Artefak v3 konsisten secara jumlah kelas, jumlah split, dan hash; pemeriksaan top-30 juga mengungkap pasangan validation-train yang berdekatan waktunya dan beberapa pasangan berpose sangat mirip. Namun, karena fallback validation memilih jeda kurang dari 2 detik untuk empat kelas, hasil v3 **tidak memenuhi aturan split yang diminta semula**. Perlakukan metrik model sebagai hasil artefak yang ada, bukan bukti performa generalisasi yang telah lolos audit split.
