# Penjelasan Hasil Eksperimen Klasifikasi Vokal SIBI (`code_final.ipynb`)

## 1. Pemeriksaan Awal Keabsahan Hasil

Sebelum membahas angka performa, ada dua catatan penting terkait kelengkapan berkas di workspace:

1. Berkas `code_final.ipynb` di disk belum menyimpan output cell (`execution_count` masih kosong pada seluruh 40 cell, waktu modifikasi 15.15.59). Namun seluruh berkas artefak di `output_final/` dan `requirements.txt` tercatat selesai dibuat pada 16.28.16 sampai 16.43.12. Ini menunjukkan kode berjalan sampai cell terakhir (cell 40 menulis `requirements.txt`), tetapi output teks per cell (seperti log `assert` reload model pada cell 38 dan output contoh inference pada cell 39) tidak tersimpan di dalam berkas `.ipynb`.
2. Berkas `LAPORAN_PERBAIKAN.md` tidak ditemukan di workspace, sehingga perbandingan dengan eksperimen lama merujuk langsung ke `LAPORAN_ANALISIS.md` dan arsip `hasil_eksperimen/ringkasan_eksperimen_e0_e1.npz`.

Pemeriksaan silang pada `output_final/manifest_dataset.csv`, seluruh berkas CSV/JSON, dan 10 gambar PNG di `output_final/` menunjukkan hasil berikut:

- Tidak ada hash atau group yang muncul di lebih dari satu split (`train`, `val`, `test` semuanya memiliki 0 irisan hash dan 0 irisan group).
- Kelima kelas (`A`, `E`, `I`, `O`, `U`) terwakili di setiap split.
- Model dipilih dari validation set (`perbandingan_validasi.csv` dan `preprocessing_config.json`), bukan dari test set.
- Seluruh angka di tabel CSV, berkas JSON, dan grafik PNG konsisten satu sama lain.

## 2. Data, Pembersihan, Group, dan Split

Dari pemindaian `dataset/` (`manifest_dataset.csv`), total data awal berjumlah 2.496 citra dengan rincian per kelas dari `distribusi_kelas_awal_dan_split.png`: A = 493, E = 503, I = 498, O = 497, dan U = 505. Seluruh citra berdimensi 4000x3000 piksel dan berasal dari kamera Samsung Galaxy S24 (cell 8 `code_final.ipynb`), tanpa informasi ID subjek maupun sesi eksplisit.

Pemeriksaan hash SHA-256 mengeluarkan 12 berkas (6 pasangan O dan U yang byte-identik) dengan alasan `duplikat_identik_label_berbeda` (`manifest_dataset.csv`). Tidak ada duplikat identik dengan label sama. Sisa data bersih berjumlah `2.496 - 12 = 2.484` citra: A = 493, E = 503, I = 498, O = 491, dan U = 499 (`distribusi_split.csv`).

Untuk mencegah foto beruntun yang hampir sama tersebar ke split berbeda, cell 10 `code_final.ipynb` mengelompokkan citra per kelas berdasarkan urutan timestamp nama file. Dua foto berurutan masuk ke group yang sama jika selisih waktunya paling lama 1 detik, korelasi thumbnail grayscale 64x48 dengan foto sebelumnya minimal 0,85, MAE maksimal 20,0, dan korelasi terhadap foto pertama group minimal 0,75. Dari `manifest_dataset.csv`, terbentuk 1.455 group: A = 313, E = 278, I = 261, O = 247, dan U = 356 group. Karena hanya menggunakan jeda 1 detik dan kemiripan piksel, foto dari sesi atau latar ruangan yang sama dengan jeda lebih dari 1 detik tetap bisa masuk ke group dan split yang berbeda.

Data bersih dibagi dengan `StratifiedGroupKFold` (cell 14) menjadi `train` = 1.589 (63,97%, dari `1589/2484`), `val` = 397 (15,98%, dari `397/2484`), dan `test` = 498 (20,05%, dari `498/2484`).

| Kelas | Data Awal | Dikeluarkan | Train (Terdeteksi / Total) | Val (Terdeteksi / Total) | Test (Terdeteksi / Total) |
|---|---:|---:|---|---|---|
| A | 493 | 0 | 312 / 315 (gagal 3) | 79 / 79 (gagal 0) | 97 / 99 (gagal 2) |
| E | 503 | 0 | 322 / 323 (gagal 1) | 80 / 80 (gagal 0) | 100 / 100 (gagal 0) |
| I | 498 | 0 | 317 / 319 (gagal 2) | 77 / 79 (gagal 2) | 100 / 100 (gagal 0) |
| O | 497 | 6 | 310 / 313 (gagal 3) | 78 / 79 (gagal 1) | 97 / 99 (gagal 2) |
| U | 505 | 6 | 319 / 319 (gagal 0) | 80 / 80 (gagal 0) | 100 / 100 (gagal 0) |
| Total | 2.496 | 12 | 1.580 / 1.589 (gagal 9) | 394 / 397 (gagal 3) | 494 / 498 (gagal 4) |

Sumber: `distribusi_split.csv`, `deteksi_landmark_per_kelas_split.csv`, dan `manifest_dataset.csv`.

Dari 2.484 citra bersih, MediaPipe berhasil mendeteksi tangan pada 2.468 citra dan gagal pada 16 citra (`9 + 3 + 4`): 9 di train, 3 di val, dan 4 di test (`deteksi_landmark_per_kelas_split.csv`).

## 3. Penjelasan Visualisasi dan Tabel

1. `eda_distribusi_dan_kecerahan.png`: Panel kiri menampilkan jumlah citra bersih tiap kelas yang seimbang di kisaran 491–503. Panel kanan menampilkan boxplot rata-rata kecerahan piksel grayscale (0–255); median kelima kelas berada di sekitar 120–135, dengan sebaran lebih lebar pada U dan beberapa pencilan gelap (< 70) serta terang (> 180) pada A, E, dan I. Grafik ini hanya menggambarkan kecerahan global citra, bukan kualitas kontras pada area tangan.
2. `distribusi_kelas_awal_dan_split.png` dan `distribusi_split.csv`: Menampilkan jumlah citra pada data awal (493–505), train (313–323), validation (79–80), dan test (99–100). Terlihat proporsi kelas terjaga seimbang di semua split. Catatan visual: kotak legenda di kanan atas sedikit menyentuh angka `505` di atas batang biru kelas U.
3. `deteksi_landmark.png` dan `deteksi_landmark_per_kelas_split.csv`: Panel kiri menunjukkan cakupan deteksi per kelas dan split (97,47% sampai 100,00%, dengan rentang sumbu Y 90–102%); kotak legenda di kiri atas sedikit menutupi puncak batang train/val kelas A. Panel kanan menunjukkan jumlah gagal deteksi terbanyak ada pada kelas O (total 6) dan A (total 5), sedangkan U tidak pernah gagal (0).
4. `contoh_citra_landmark_per_kelas.png`: Menampilkan masing-masing 1 contoh citra asli kelas A, E, I, O, U beserta 21 titik merah dan garis koneksi hijau dari MediaPipe. Seluruh sampel foto diambil di dalam ruangan dengan latar dinding, tempat tidur, meja, atau laptop, dan titik landmark tampak menempel pada sendi jari tangan. Lima contoh ini tidak mewakili variasi seluruh dataset.
5. `landmark_normalisasi_dan_augmentasi.png`: Menampilkan kerangka 2D satu sampel kelas A sebelum normalisasi (koordinat X sekitar 0,35–0,75, Y sekitar 0,31–0,80), sesudah normalisasi (wrist berada tepat di 0,0; rentang X hingga ~0,64 dan Y hingga ~-0,77), dan sesudah augmentasi (skala acak 0,92–1,08 dan noise Gaussian std 0,015 menggeser sedikit posisi titik termasuk wrist di sekitar 0,0, namun bentuk kepalan tangan tetap terjaga).
6. `kurva_training_e0.png` dan `kurva_training_e1.png`: Menampilkan kurva loss dan akurasi train serta validation dengan skala sumbu Y yang disamakan.
7. `confusion_matrix_test_e0_e1.png`: Menampilkan matriks kebingungan pada 494 sampel test yang terdeteksi. E0 tepat memprediksi semua 494 sampel (diagonal 97, 100, 100, 97, 100), sedangkan E1 memiliki 1 kesalahan yaitu kelas O diprediksi sebagai A (diagonal O menjadi 96).
8. `metrik_per_kelas_test.png` dan `metrik_per_kelas_test.csv`: Menampilkan precision, recall, dan F1-score tiap kelas pada test set. Semua nilai E0 adalah 1,0000; pada E1 hanya precision kelas A (0,9898), recall kelas O (0,9897), F1 kelas A (0,9949), dan F1 kelas O (0,9948) yang sedikit di bawah 1,0.
9. `analisis_kesalahan_test.png` dan `daftar_kesalahan_test.csv`: Menampilkan 5 gambar bermasalah pada test set, yaitu 1 gambar salah klasifikasi oleh E1 (kelas O di depan keyboard dan layar laptop) dan 4 gambar gagal deteksi MediaPipe (2 kelas A dengan kepalan tangan sangat dekat ke kamera, 2 kelas O dengan pencahayaan redup atau posisi tangan di pojok dengan latar ramai).

## 4. Perilaku Training E0 dan E1

Dari `training_history.json` dan `perbandingan_validasi.csv`:

- E0 (Baseline) berjalan penuh selama 80 epoch dan mencapai `val_loss` terendah pada epoch 80 (`3,78e-6`) dengan `val_accuracy = 1,0000` dan `val_macro_f1 = 1,0000`. Early stopping (`patience=12`) tidak terpicu karena `val_loss` terus membaik hingga epoch akhir. Pada epoch 1, `val_loss` (0,7190) lebih rendah daripada `train_loss` (1,1986), dan `val_accuracy` (0,8985) lebih tinggi daripada `train_accuracy` (0,5608). Ini wajar terjadi saat memakai Dropout (0,3 dan 0,2): saat training, sebagian neuron dimatikan dan metrik dirata-rata sepanjang epoch ketika bobot baru mulai belajar, sedangkan saat validasi Dropout dimatikan dan evaluasi dilakukan memakai bobot akhir epoch.
- E1 (Augmentasi + Batch Normalization) berjalan selama 32 epoch. `val_loss` terendah tercapai pada epoch 20 (`0,002539`) dengan `val_accuracy = 0,9975` dan `val_macro_f1 = 0,9975`, lalu berhenti pada epoch 32 (`20 + 12`) dan mengembalikan bobot epoch 20. Pada epoch 1, `val_loss` (0,5167) sedikit lebih tinggi daripada `train_loss` (0,2587), kemungkinan karena statistik rata-rata dan varians Batch Normalization masih beradaptasi pada awal training sementara data train juga berisi 3x lipat sampel hasil augmentasi.

Pada kedua kurva (`kurva_training_e0.png` dan `kurva_training_e1.png`), loss train dan validation sama-sama turun cepat di 10 epoch pertama dan tetap rendah beriringan tanpa melebar, sehingga tidak terlihat tanda overfitting maupun underfitting pada split validation ini.

## 5. Evaluasi Test dan Arti Metrik

Evaluasi akhir pada test set (498 citra total, 494 terdeteksi, 4 gagal deteksi) menghasilkan angka berikut dari `perbandingan_test_e0_e1.csv`:

| Model | Coverage | Akurasi Terdeteksi | Macro-F1 Terdeteksi | Loss Terdeteksi | Salah Klasifikasi | Akurasi End-to-End |
|---|---|---:|---:|---:|---:|---:|
| E0 (Terpilih) | 99,20% (494/498) | 1,0000 (494/494) | 1,0000 | 0,000014 | 0 | 99,20% (494/498) |
| E1 (Aug + BN) | 99,20% (494/498) | 0,9980 (493/494) | 0,9979 | 0,002315 | 1 | 99,00% (493/498) |

Arti sederhana tiap metrik:

- Detection coverage: persentase foto test yang tangannya berhasil dideteksi MediaPipe (`494 / 498 = 99,20%`).
- Akurasi terdeteksi: persentase tebakan benar khusus pada foto yang tangannya berhasil terdeteksi.
- Precision per kelas: dari semua foto yang ditebak sebagai kelas X, berapa persen yang benar-benar kelas X.
- Recall per kelas: dari semua foto asli kelas X yang terdeteksi, berapa persen yang berhasil ditebak sebagai kelas X.
- F1 per kelas dan Macro-F1: rata-rata harmonik precision dan recall; Macro-F1 merata-rata nilai F1 kelima kelas secara setara.
- Loss: ukuran seberapa besar kesalahan probabilitas prediksi model terhadap label asli (makin kecil makin yakin dan tepat).
- Akurasi end-to-end: persentase tebakan benar terhadap seluruh 498 foto test, di mana 4 foto yang gagal dideteksi MediaPipe langsung dihitung salah (`494 / 498 = 99,20%` untuk E0 dan `493 / 498 = 99,00%` untuk E1).

## 6. Confusion Matrix, Kesalahan, dan Perbandingan E0 vs E1

Pada `confusion_matrix_test_e0_e1.png`, E0 tidak membuat satu pun kesalahan klasifikasi pada 494 sampel terdeteksi, sedangkan E1 hanya salah pada 1 sampel (`dataset/O/20261127_011031.jpg`, kelas asli O ditebak sebagai A dengan keyakinan 0,5148, sementara E0 menebak O dengan keyakinan 0,9999 pada `daftar_kesalahan_test.csv`). Pada gambar `analisis_kesalahan_test.png`, pose O tersebut diambil dari sudut belakang/samping tangan di depan layar laptop dan keyboard RGB yang ramai; secara kemungkinan visual, sudut pandang seperti ini dapat membuat proyeksi 2D jari yang melingkar tampak rapat menyerupai kepalan A, atau posisi landmark MediaPipe sedikit bergeser.

Empat kegagalan di test set berasal dari tahap deteksi MediaPipe, bukan dari MLP: dua gambar kelas A (`20261127_003355.jpg` dan `20261127_003412(2).jpg`) dan dua gambar kelas O (`20261127_011059(0).jpg` dan `20261127_084558(2).jpg`). Secara visual, gambar A tersebut diambil sangat dekat sehingga kepalan mengisi sebagian besar frame, sedangkan gambar O tersebut tampak agak redup atau berada di pojok frame dengan latar ruangan yang ramai; hal ini mungkin menyulitkan detektor tangan MediaPipe pada ambang kepercayaan 0,3.

Dalam perbandingan E0 dan E1, selisih keduanya di validation maupun test hanya 1 sampel (`394/394` vs `393/394` di val; `494/494` vs `493/494` di test, selisih akurasi terdeteksi 0,20 poin persen) dan hanya dijalankan pada satu seed (`SEED=42`). Karena selisihnya sangat kecil dan hanya satu percobaan, tidak dapat disimpulkan bahwa E0 secara umum jauh lebih unggul daripada E1. Selain itu, E1 mengubah augmentasi dan Batch Normalization sekaligus, sehingga pengaruh masing-masing tidak bisa dipisahkan. Sesuai aturan pemilihan sebelum test, E0 dipilih sebagai `model_terpilih.keras` karena unggul pada `val_macro_f1` (1,0000 vs 0,9975), dan kebetulan pada test set E0 juga lebih tinggi 1 sampel.

## 7. Perbandingan Hasil Lama dan Baru

Pada eksperimen lama (`LAPORAN_ANALISIS.md` dan `ringkasan_eksperimen_e0_e1.npz`), baik E0 maupun E1 mencatat akurasi test terdeteksi 0,9960 (494/496, 2 kesalahan O menjadi U) dan macro-F1 0,9960, dengan akurasi end-to-end hitung manual 98,80% (`494/500`). Namun pada eksperimen lama terdapat kebocoran 2 pasangan byte-identik O/U lintas train-test, tidak ada deduplikasi, split dilakukan acak tanpa group, dan validation set E0 seluruhnya berisi kelas U.

Pada eksperimen baru, 12 berkas duplikat O/U dibuang, split menggunakan group berbasis timestamp dan kemiripan visual (menghasilkan 498 data test baru), dan validation set E0 terstratifikasi berisi lima kelas. Karena komposisi data, jumlah sampel test (500 vs 498), dan aturan split berbeda, angka hasil lama dan baru tidak dapat dibandingkan secara langsung.

## 8. Keterbatasan Proyek

1. Data berasal dari satu jenis perangkat kamera (`samsung Galaxy S24`, cell 8) tanpa informasi jumlah subjek atau sesi, dan contoh gambar yang terlihat berlatar dalam ruangan yang mirip; variasi subjek, latar belakang, dan pencahayaan luar ruangan belum teruji.
2. Pengelompokan hanya membatasi jeda 1 detik, sehingga foto lain dari sesi yang sama masih berpeluang muncul di train dan test.
3. Klasifikasi terbatas pada 5 huruf vokal statis (A, E, I, O, U), belum mencakup konsonan maupun isyarat dinamis SIBI.
4. Pipeline bergantung penuh pada MediaPipe Hand Landmarker; jika tangan tidak terdeteksi (16 dari 2.484 citra bersih, termasuk 4 di test), model klasifikasi tidak menerima input.
5. Dataset ini pernah digunakan pada eksperimen sebelumnya (`code.ipynb`), sehingga test set baru tidak dapat dianggap sebagai data lapangan yang benar-benar belum pernah dilihat sebelumnya.

Dengan akurasi terdeteksi mencapai 100% pada E0, hasil tersebut hanya berlaku pada pembagian data saat ini dan belum membuktikan model siap dipakai di dunia nyata dengan pengguna, kamera, dan lingkungan berbeda.

---

## Ringkasan Hasil

Setelah membuang 12 berkas duplikat O/U berlabel konflik, mengelompokkan 2.484 citra bersih menjadi 1.455 group foto beruntun, dan membagi data 64/16/20 secara terstratifikasi per group tanpa kebocoran hash maupun group, model baseline E0 memperoleh `val_macro_f1 = 1,0000` (dipilih sebelum evaluasi test) dan model E1 memperoleh `0,9975`. Pada evaluasi akhir terhadap 498 citra test, MediaPipe mendeteksi 494 citra (`coverage = 99,20%`) dengan 4 gagal deteksi (2 A, 2 O). E0 menebak benar 494/494 citra terdeteksi (akurasi terdeteksi 100%, akurasi end-to-end 99,20%), sedangkan E1 menebak benar 493/494 (akurasi terdeteksi 99,80%, akurasi end-to-end 99,00%, 1 kesalahan O menjadi A). Karena seluruh data berasal dari satu perangkat dengan variasi sesi yang belum terisolasi penuh dan test berasal dari koleksi data lama, performa tinggi ini belum dapat digeneralisasikan ke penggunaan dunia nyata.

## 10 Pertanyaan yang Mungkin Ditanyakan Dosen

1. **Mengapa 12 gambar O/U dibuang seluruhnya, bukan diperbaiki labelnya?**
   Karena keenam pasangan tersebut memiliki hash SHA-256 yang identik persis (byte sama) namun berada di folder O dan U sekaligus tanpa catatan sumber asli, sehingga membuang keduanya lebih aman daripada menebak label yang benar.
2. **Bagaimana memastikan tidak ada foto beruntun yang bocor antara train dan test?**
   Foto berurutan digabung ke group yang sama jika jeda waktunya maksimal 1 detik dan kemiripan thumbnail-nya memenuhi ambang korelasi dan MAE, lalu `StratifiedGroupKFold` memastikan satu group hanya masuk ke satu split.
3. **Mengapa pada epoch 1 E0, validation accuracy (89,85%) lebih tinggi daripada train accuracy (56,08%)?**
   Karena saat training lapisan Dropout (0,3 dan 0,2) aktif mematikan sebagian neuron dan skor dihitung sepanjang iterasi epoch, sedangkan saat validasi Dropout dimatikan dan dievaluasi di akhir epoch.
4. **Mengapa E0 dipilih padahal E1 memiliki Batch Normalization dan augmentasi?**
   Sesuai aturan seleksi sebelum melihat hasil test, pemilihan didasarkan pada `val_macro_f1`; E0 mendapat 1,0000 (loss 3,78e-6) sedangkan E1 mendapat 0,9975 (loss 0,002539).
5. **Apakah E0 terbukti jauh lebih baik daripada E1?**
   Belum bisa disimpulkan demikian karena selisihnya hanya 1 sampel di validation dan 1 sampel di test pada satu seed (`42`), serta E1 mengubah augmentasi dan Batch Normalization secara bersamaan.
6. **Apa bedanya akurasi terdeteksi (100%) dengan akurasi end-to-end (99,20%) pada E0?**
   Akurasi terdeteksi hanya menghitung 494 gambar test yang berhasil diekstrak landmark-nya oleh MediaPipe, sedangkan akurasi end-to-end menghitung seluruh 498 gambar test dengan menganggap 4 gambar yang gagal dideteksi sebagai salah.
7. **Mengapa 4 gambar test tersebut gagal dideteksi MediaPipe?**
   Secara visual dari `analisis_kesalahan_test.png`, kemungkinan karena jarak tangan terlalu dekat ke kamera sehingga jari terpotong/rapat (kelas A) atau pencahayaan agak redup dan latar belakang ramai (kelas O).
8. **Apakah akurasi 100% pada E0 berarti model sudah siap dipakai di aplikasi nyata?**
   Belum, karena seluruh gambar berasal dari satu model kamera (`Galaxy S24`), tidak ada jaminan perbedaan subjek, dan pemisahan group belum memisahkan seluruh sesi pengambilan yang berjeda lebih dari 1 detik.
9. **Apakah angka hasil baru ini bisa dibandingkan langsung dengan akurasi 99,60% di `code.ipynb` lama?**
   Tidak bisa dibandingkan langsung, karena jumlah data bersih berbeda (12 duplikat dibuang), test set berbeda (498 vs 500), dan split lama bocor serta tidak menggunakan group.
10. **Bagaimana jika saat inference satu gambar, tangan tidak terdeteksi?**
    Fungsi `predict_single_image` (cell 39) mengembalikan status `gagal_deteksi_tangan` dengan prediksi `None` dan confidence `0.0` tanpa memaksa model MLP memberi tebakan.

## Daftar Hal yang Belum Bisa Diverifikasi

- Output teks eksekusi per cell di dalam `code_final.ipynb` (termasuk nilai `max_diff` verifikasi reload model pada cell 38 dan output contoh inference pada cell 39), karena berkas `code_final.ipynb` tersimpan tanpa output cell.
- Isi `LAPORAN_PERBAIKAN.md`, karena berkas tersebut belum ada di workspace.
- Jumlah subjek/pemeran tangan dan pengelompokan sesi pengambilan yang sesungguhnya, karena tidak tercatat pada nama file maupun metadata EXIF.
- Stabilitas perbedaan performa E0 dan E1 terhadap variasi seed acak, karena eksperimen hanya dijalankan satu kali dengan `SEED=42`.
- Performa model pada kamera lain, kondisi pencahayaan luar ruangan, atau pengguna baru di luar dataset saat ini.

