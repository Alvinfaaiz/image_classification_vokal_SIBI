# Laporan analisis proyek model

Analisis statis atas berkas dan output yang sudah tersimpan. Notebook tidak dijalankan ulang dan model tidak dilatih.

## 1. Ringkasan kondisi proyek

Proyek mengklasifikasikan lima vokal SIBI (`A/E/I/O/U`) dari **citra statis**: MediaPipe mengekstrak 21 landmark tangan `(x,y,z)` menjadi 63 fitur, lalu dua MLP (E0 baseline dan E1 dengan augmentasi landmark + Batch Normalization) memprediksi kelas. Ini bukan CNN yang belajar langsung dari piksel.

Dataset memuat 2.496 file (A 493, E 503, I 498, O 497, U 505); folder split memuat 1.996 train dan 500 test. Ekstraksi landmark gagal pada 12 train dan 4 test, sehingga metrik tersimpan dihitung hanya atas 1.984/496 sampel yang terdeteksi. Kedua eksperimen mencatat akurasi test 0,9960, macro-F1 0,9960 dan 2 kesalahan/496. Namun temuan **duplikasi byte-identik lintas kelas dan lintas split** membuat evaluasi test tidak independen. E0 juga memiliki validation set yang hanya berisi kelas U.

Tidak ditemukan proposal, artikel, ketentuan tugas, README, requirements, kode `.py`, atau model klasifikasi tersimpan. Karena itu tidak ada daftar kebutuhan visualisasi yang dapat dinyatakan wajib berdasarkan dokumen.

## 2. File yang dianalisis dan yang tidak terbaca

| File/lokasi | Isi dan batas pemeriksaan |
|---|---|
| `code.ipynb` | Satu-satunya notebook; 10 cell (9 berisi kode, 1 kosong), seluruh sumber dibaca dan output teks tersimpan diperiksa. Log epoch disarikan; payload gambar PNG tertanam tidak diperiksa secara visual/piksel. Metadata notebook menyebut Python 3.11.18; cell 1 mencetak TensorFlow 2.19.1. |
| `dataset\A`, `dataset\E`, `dataset\I`, `dataset\O`, `dataset\U` | Struktur, ekstensi, nama dan jumlah file diperiksa; isi gambar tidak diperiksa satu per satu. Enam pasangan nama ganda diperiksa dengan SHA-256 terarah. |
| `split\train`, `split\test` | Struktur dan jumlah file diperiksa. `split\val` tidak ada. |
| `hasil_eksperimen\sibi_landmarks_raw.npz` | Nama array, bentuk, tipe, dan jumlah label diperiksa; nilai fitur individual tidak ditelaah. |
| `hasil_eksperimen\ringkasan_eksperimen_e0_e1.npz` | Metrik, label dan prediksi tersimpan diperiksa; kedua prediksi dibandingkan. |
| `hasil_eksperimen\hand_landmarker.task` | Berkas model MediaPipe biner; tidak dibongkar. Ini bukan model klasifikasi hasil training. |
| `.gitignore` | Dibaca; pola `*.md` mengabaikan laporan Markdown dari Git. |

Hanya satu notebook ditemukan (`code.ipynb`, waktu modifikasi 2026-11-28 14:33), sehingga tidak ada versi notebook lain untuk dibandingkan; status “terbaru” hanya berdasarkan inventaris workspace dan waktu berkas, bukan riwayat versi. Tidak ada dokumen kebutuhan yang ditemukan. Laporan ini adalah satu-satunya berkas baru; karena `.gitignore` berisi `*.md`, Git kemungkinan tidak menampilkan laporan ini sebagai berkas baru.

## 3. Alur kode dan tabel per cell

| Cell | Fungsi | Input | Output tersimpan | Ketergantungan | Status |
|---:|---|---|---|---|---|
| 1 | Import, seed NumPy/TensorFlow, cetak versi TF | Environment | TensorFlow 2.19.1 | Semua cell berikutnya | Bermasalah: import campuran/tidak terpakai; versi dependensi tidak dicatat lengkap |
| 2 | Validasi gambar dan hitung distribusi | `dataset\*` | 2.496 citra valid; nama unik 2.490 | Cell 1, path, kelas | Bermasalah: nama ganda terdeteksi tetapi tidak ditindaklanjuti |
| 3 | EDA jumlah citra dan brightness grayscale | Gambar mentah | Bar chart dan boxplot brightness | Cell 1–2, dataset | Oke |
| 4 | Split per kelas 80/20 dan salin file | Dataset mentah | 1.996 train, 500 test | Cell 1–2, `SEED` | Bermasalah: tidak membuat folder val; salinan lama tidak dibersihkan |
| 5 | Inisialisasi MediaPipe Hand Landmarker | Berkas `hand_landmarker.task` | Fungsi ekstraksi 63 fitur | Cell 1, path | Oke; unduh bergantung jaringan bila berkas belum ada |
| 6 | Ekstrak landmark train/test dan simpan cache | Folder train/test | Train `(1984,63)`, test `(496,63)`; 12 dan 4 gagal | Cell 4–5 | Bermasalah: sampel gagal tidak masuk evaluasi klasifikasi |
| 7 | Normalisasi, MLP E0, early stopping, evaluasi test | Fitur train/test | Akurasi 0,9960, loss 0,0434, laporan kelas | Cell 1, 6 | **Bermasalah kritis:** validation split tidak distratifikasi dan hanya kelas U |
| 8 | Plot confusion matrix dan kurva loss E0 | Prediksi E0, history | Grafik inline | Cell 7 | Bermasalah: visualisasi training merujuk E0 dengan validasi yang cacat |
| 9 | Split stratified, augmentasi landmark, MLP E1, evaluasi dan simpan ringkasan | Fitur train/test, label | Akurasi 0,9960, loss 0,0166, macro-F1 0,9960; arsip prediksi | Cell 1, 6–7 | Sebagian oke (validasi stratified); bermasalah karena test dipakai lagi dan ada duplikasi data |
| 10 | Kosong | — | Tidak ada | — | Tidak terpakai |

**Alur aktual:** load/inspeksi data (2) → EDA (3) → split train/test (4) → ekstraksi landmark (5–6) → normalisasi dan training E0 (7) → visualisasi E0 (8) → validasi stratified, augmentasi, training E1, evaluasi test dan simpan metrik/prediksi (9). Tidak ada augmentasi citra; augmentasi hanya pada landmark sub-train E1. Tidak ada inference terpisah, penyimpanan model klasifikasi, atau loading ulang model untuk prediksi.

## 4. Temuan kerapian

- Tidak ada cell Markdown atau heading; narasi tujuan, konfigurasi, dan penjelasan eksperimen tidak dipisahkan dari kode. Cell 10 kosong.
- Import utama ada di cell 1, tetapi `urllib.request`, `compute_class_weight`, serta metrik/utility lain diimpor ulang atau baru pada cell penggunaan. Import yang tampak tidak dipakai: `pandas`, `train_test_split` impor awal, `accuracy_score`, `StratifiedKFold`, `precision_score`, `recall_score`. Tidak perlu mengimpor `train_test_split` dua kali.
- Beberapa fungsi membantu mengurangi duplikasi (`extract_hand_landmarks`, `extract_split_features`, normalisasi, augmentasi); tidak terlihat blok fungsi besar identik yang perlu segera digabung.
- Path proyek absolut di-hardcode pada cell 2; kelas/ekstensi didefinisikan ulang di cell 4. Ambang MediaPipe, proporsi split, arsitektur, learning rate, batch size, epoch, patience dan augmentasi juga tersebar di cell.
- Seed 42 digunakan untuk NumPy/TensorFlow; `random.seed` baru dipanggil di cell 4, sedangkan E1 memberi `random_state` dan seed augmentasi. Tidak ada konfigurasi determinisme TensorFlow.
- Notebook bergantung pada state kernel dari cell sebelumnya. Execution count tersimpan `9, 11, 12, 14, 16–20` (cell 10 kosong), sehingga ada celah riwayat eksekusi; ini tidak membuktikan output usang, tetapi kesegaran setiap output tidak dapat dipastikan dari notebook saja.
- Tidak ada perintah instalasi atau manifest dependensi. Python dan TensorFlow terlihat; versi OpenCV, MediaPipe, NumPy, scikit-learn, perangkat, serta versi OS tidak dicatat.
- Cell 4 menyalin ke folder split tanpa menghapus isi lama. Output folder saat ini sesuai jumlah yang dicetak, tetapi eksekusi ulang setelah perubahan dataset berpotensi meninggalkan file lama.

## 5. Temuan kebenaran dan reproducibility

### Terbukti

1. **Duplikasi data berlabel berbeda, termasuk lintas split.** Enam pasangan berkas O/U memiliki SHA-256 identik per pasangan. Dua pasang berada pada train dan test yang berbeda:

   | Nama berkas sumber (identik byte) | Lokasi split kelas O | Lokasi split kelas U |
   |---|---|---|
   | `20261127_014051(0).jpg` | test | train |
   | `20261127_014051(1).jpg` | train | test |
   | `20261127_014051(2).jpg` | train | train |
   | `20261127_014052.jpg` | test | test |
   | `20261127_014052(0).jpg` | train | train |
   | `20261127_014052(1).jpg` | train | train |

   Semua pasangan menyimpan byte gambar identik, tetapi label foldernya berbeda (`O` vs `U`). Jadi ada kebocoran lintas split pada dua pasangan dan inkonsistensi label pada keenamnya. Bukti lokasi: `dataset\O\...`, `dataset\U\...`, `split\train\O`, `split\test\O`, `split\train\U`, `split\test\U`; cell 4 menyalin file per kelas secara terpisah.

2. **Validasi E0 seluruhnya kelas U.** Cell 6 membangun array menurut urutan kelas A, E, I, O, U dan arsip fitur berisi urutan label yang sama: 391 A, 401 E, 394 I, 394 O, 404 U. Pada cell 7, `validation_split=0.2` mengambil 397 sampel terakhir sebelum shuffle; dengan urutan tersebut, seluruh validation set adalah U dan hanya 7 sampel U tersisa di bagian training. Akibatnya early stopping dan kurva validasi E0 tidak mengukur performa lintas kelas.

3. **Skor mengabaikan gambar tanpa landmark.** Cell 6 mencatat 12/1.996 train dan 4/500 test gagal diekstrak; cell 7/9 mengevaluasi 496 citra test yang berhasil saja. Akurasi 494/496 = 99,60% bersyarat pada deteksi berhasil. Jika empat penolakan dianggap gagal klasifikasi, hasil end-to-end menjadi 494/500 = 98,8%; angka ini adalah hitungan bersyarat, bukan metrik yang dicetak notebook.

4. **Dua eksperimen menghasilkan prediksi identik.** Arsip `ringkasan_eksperimen_e0_e1.npz` menunjukkan 496/496 prediksi E0 dan E1 sama persis, dengan 2 kesalahan pada kelas O yang diprediksi U. Akurasi dan macro-F1 keduanya 0,9960; loss berbeda (E0 0,0434, E1 0,0166). Angka ini cocok dengan output cell 7/9.

5. Loss categorical cross-entropy dengan softmax dan target one-hot sesuai klasifikasi multikelas. Kelas cukup seimbang (jumlah sumber 493–505; support test 97–101); accuracy dan macro-F1 sama-sama informatif. Cell 7 memberi laporan per kelas. Class weighting dipakai di kedua eksperimen.

### Belum terbukti / perlu kehati-hatian

- Test set dievaluasi untuk E0 dan E1, lalu hasilnya dibandingkan di cell 9. Penggunaan berulang terbukti; apakah hasil test dipakai untuk memilih arsitektur/tuning tidak dapat diverifikasi. Jika ya, angka test bukan lagi estimasi independen.
- Tidak ada pesan error pada output yang tersimpan, tetapi output tersimpan tidak menjamin semua output berasal dari versi kode saat ini. Tidak ada bukti eksplisit output stale; kesegarannya tidak dapat diverifikasi penuh.
- Tidak ada model klasifikasi tersimpan. `hand_landmarker.task` adalah model landmark MediaPipe; NPZ berisi fitur/prediksi/metrik, bukan bobot MLP. Inference terintegrasi tidak dapat diverifikasi karena tidak ada cell inference.
- Data leakage lain selain enam pasangan yang diperiksa tidak dapat dipastikan: pemeriksaan checksum terarah hanya mencakup nama sumber yang berulang, bukan semua kemungkinan duplikasi dengan nama berbeda.

## 6. Matriks visualisasi

Tidak ditemukan proposal, artikel, atau ketentuan tugas, sehingga **tidak ada visualisasi/metrik yang dapat ditetapkan sebagai wajib**. Tidak diasumsikan bahwa daftar rekomendasi berikut diwajibkan.

### (a) Wajib menurut dokumen

| Kebutuhan | Sumber dokumen | Status | Cell terkait | Data yang diperlukan | Bisa tanpa training ulang |
|---|---|---|---|---|---|
| Tidak ada kebutuhan yang dapat diekstrak | Dokumen kebutuhan tidak ditemukan | Tidak dapat ditentukan | — | Proposal/ketentuan tugas | Tidak dapat diverifikasi |

### (b) Rekomendasi khusus klasifikasi vokal SIBI

| Rekomendasi | Sumber | Status saat ini | Cell terkait | Data yang diperlukan | Bisa dibuat tanpa training ulang |
|---|---|---|---|---|---|
| Confusion matrix untuk kedua eksperimen setelah data bersih | Rekomendasi; tidak diwajibkan dokumen | E0 ada; prediksi E1 tersimpan di NPZ, tetapi dataset bermasalah | 8–9 | `y_test`, `pred_e0`, `pred_e1` | Ya untuk visualisasi prediksi tersimpan; hasil baru yang valid memerlukan evaluasi ulang |
| Tabel metrik per kelas, macro-F1, akurasi, loss, dan cakupan deteksi | Rekomendasi | Laporan per kelas ada; kegagalan deteksi belum dimasukkan ke metrik | 6–7, 9 | Laporan klasifikasi + jumlah gagal deteksi | Ya untuk hasil tersimpan dan cakupan; evaluasi baru setelah bersih tetap diperlukan |
| Kurva loss/akurasi train dan validation E1 | Rekomendasi | Log epoch tersimpan; grafik yang ada hanya E0 | 9 | Log/history E1 | Mungkin; log tersimpan dapat diparse, tetapi hasil validasi E1 belum bebas isu duplikasi |
| Visualisasi distribusi kelas dan contoh landmark/citra per label | Rekomendasi | Distribusi jumlah dan brightness ada; contoh landmark tidak ada | 3, 5–6 | Label, citra sampel, landmark | Ya, tanpa training |

**Kelayakan grafik yang ada:** cell 3 memberi judul, sumbu kelas/jumlah, satuan brightness 0–255, grid, dan angka di atas bar; legenda tidak diperlukan untuk dua panel tersebut. Cell 8 memberi judul confusion matrix, label true/predicted, ticks kelas, serta judul/sumbu/legenda kurva loss. Label grafik cell 8 berbahasa Inggris sedangkan konteks notebook sebagian besar Indonesia. Secara sumber kode, informasi dasar tersedia; keterbacaan raster dan kesiapan cetak tidak dapat diverifikasi karena gambar output tertanam tidak ditinjau visual.

## 7. Ketidaksesuaian dokumen dan kode

Tidak ada proposal/artikel/ketentuan yang ditemukan, sehingga tidak ada dasar untuk membandingkan rencana penelitian terhadap implementasi atau menyatakan suatu versi sebagai benar. Pemeriksaan internal kode dan artefak:

| Aspek | Bukti kode/output/arsip | Status |
|---|---|---|
| Dataset dan jumlah | Cell 2: 2.496; folder dataset: A493/E503/I498/O497/U505 | Konsisten |
| Split | Cell 4 dan folder: train 1.996, test 500; val tidak ada di disk | Konsisten dengan split yang dibuat cell 4; E1 membuat validation internal |
| Ekstraksi | Cell 6 dan NPZ: train 1.984/test 496; gagal 12/4 | Konsisten; jumlah gagal tidak ikut skor test |
| Preprocessing | Cell 5–7: landmark 63 dimensi, translasi ke wrist dan skala per sampel | Tercatat di kode; tidak ada spesifikasi dokumen untuk dibandingkan |
| Model/hyperparameter | Cell 7 E0 dense 128/64, dropout, Adam 1e-3; cell 9 E1 menambahkan BN dan augmentasi | Kode menjelaskan dua eksperimen; tidak ada catatan eksternal |
| Metrik/hasil | Cell 7/9 dan NPZ: accuracy/macro-F1 0,9960; E0/E1 prediksi identik | Konsisten antar-output dan arsip |
| Artefak inference | Hanya task MediaPipe, fitur dan ringkasan prediksi tersimpan | Bobot MLP dan pipeline inference tidak ditemukan |

## 8. Daftar prioritas

| ID / prioritas | Bukti | Dampak | Saran singkat | Perlu training ulang |
|---|---|---|---|---|
| **K-01 — Kritis: duplikat berlabel konflik dan lintas split** | Enam pasangan O/U byte-identik; dua pasang menyebrang train/test (tabel §5), cell 4 membagi per kelas | Label kontradiktif dan estimasi generalisasi terkontaminasi; angka test tidak layak dianggap independen | Tetapkan label benar berdasarkan sumber, deduplikasi berdasarkan konten, lalu buat ulang split grup sebelum evaluasi | **Ya**, setelah dataset/split dibetulkan |
| **K-02 — Kritis: validation E0 hanya kelas U** | Cell 6 urutan per kelas; cell 7 `validation_split=0.2`; cache memberi 404 U pada ujung data | Early stopping dan kurva validasi E0 tidak valid sebagai validasi lima kelas; training E0 hanya melihat 7 U | Gunakan split stratified sebelum training dan hitung class weight dari sub-train saja | **Ya** untuk E0 |
| **P-01 — Penting: coverage deteksi tidak tercermin pada skor** | Cell 6: 4 gagal dari 500 test; cell 7/9 menilai 496 | Skor 99,6% adalah conditional, bukan performa seluruh input | Laporkan detection coverage/penolakan bersama akurasi; definisikan perlakuan no-hand | **Tidak** untuk melaporkan coverage tersimpan; **ya** jika mengubah/menilai ulang pipeline |
| **P-02 — Penting: test digunakan untuk dua eksperimen** | Cell 7 dan 9 menghitung metrik test; seleksi berbasis test tidak diketahui | Jika hasil dipakai memilih model, test menjadi data tuning | Kunci test hanya untuk evaluasi final; gunakan validation untuk pemilihan model | **Belum pasti**; perlu model baru dan test independen bila tuning test terbukti |
| **P-03 — Penting: model klasifikasi tidak disimpan** | Cell 7/9 tidak memanggil `model.save`; artefak hanya `.task` dan `.npz` | Model tidak bisa direload untuk inference/reproduksi prediksi | Simpan model dan metadata preprocessing/label mapping pada eksperimen final | **Ya** untuk membuat artefak model dari training yang valid |
| **P-04 — Penting: reproduksibilitas environment/path terbatas** | Cell 1–2; metadata notebook; tidak ada requirements | Sulit menjalankan ulang di mesin lain atau memastikan dependensi setara | Pindahkan path ke konfigurasi relatif, catat versi paket, seed, perangkat, dan konfigurasi lengkap | Tidak untuk dokumentasi; ya hanya jika perubahan memengaruhi eksperimen |
| **O-01 — Opsional: notebook sulit dinavigasi** | 9 cell kode tanpa Markdown, cell 10 kosong; import tak terpakai | Alur eksperimen dan status hasil kurang jelas | Tambah heading/narasi, konsolidasikan import, hapus cell kosong pada revisi berikutnya | Tidak |
| **O-02 — Opsional: grafik hasil E1 belum disajikan** | Cell 8 hanya memplot E0; cell 9 menyimpan prediksi dan log | Perbandingan visual training dan kelas kurang lengkap | Buat plot E1 dan tabel perbandingan yang menyertakan coverage serta split | Ya untuk hasil baru yang valid; tidak untuk plot dari output/arsip yang ada |

## 9. Usulan struktur notebook baru (outline saja)

1. Tujuan, ruang lingkup klasifikasi, dan definisi kelas.
2. Konfigurasi path relatif, seed, versi library, dan perangkat.
3. Inventaris dataset, integritas/label, checksum duplikasi, dan distribusi kelas.
4. Deduplikasi serta split grup yang dikunci (train/validation/test) sebelum eksperimen.
5. EDA dan contoh data/landmark.
6. Ekstraksi MediaPipe; catat coverage dan kegagalan per kelas, simpan mapping sampel.
7. Preprocessing/normalisasi dan pemeriksaan konsistensi inference.
8. Definisi baseline dan eksperimen pembanding dalam fungsi/konfigurasi yang konsisten.
9. Training dengan validation stratified, callbacks, dan log lengkap.
10. Evaluasi final sekali pada test: confusion matrix, laporan per kelas, macro-F1, accuracy, loss, serta detection coverage.
11. Analisis kesalahan dan perbandingan eksperimen.
12. Simpan model klasifikasi, label map, preprocessing/config, serta hasil evaluasi.
13. Inference contoh dan ringkasan keterbatasan.

## 10. Pertanyaan yang perlu dikonfirmasi

1. Untuk enam pasangan gambar O/U yang byte-identik, kelas mana yang benar, atau apakah data perlu dikeluarkan seluruhnya?
2. Apakah ada proposal/ketentuan tugas atau artikel rujukan yang belum berada di workspace? Jika ada, diperlukan untuk menetapkan visualisasi dan angka yang wajib.
3. Apakah model dimaksudkan hanya untuk eksperimen notebook, atau perlu artefak yang bisa dipakai inference?
4. Apakah gambar tanpa tangan terdeteksi harus dihitung sebagai gagal prediksi atau dilaporkan sebagai penolakan terpisah?
5. Apakah E0/E1 dipilih berdasarkan hasil test? Jika ya, evaluasi final perlu test set baru yang belum pernah dipakai untuk pemilihan.
