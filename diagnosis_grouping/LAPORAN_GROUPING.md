# Diagnosis Penyebab Kebocoran Group dan Simulasi Grouping Baru

## 1. Diagnosis Penyebab Kebocoran

### Telusur Dua Pasangan Contoh

Urutan sorting pada `code_final.ipynb` cell 10 adalah `(label, ts, sub_idx, nama_file)`, di mana file tanpa akhiran `(n)` mendapat `sub_idx = -1` dan `(0), (1), (2)` mendapat `0, 1, 2`. Pemeriksaan EXIF (`DateTimeOriginal` dan `SubsecTimeOriginal` pada IFD `0x8769`) membuktikan urutan kronologisnya sudah benar:

- `dataset/I/20261127_083000.jpg` (`SubsecTimeOriginal = 377`) lebih dulu 0,266 detik daripada `dataset/I/20261127_083000(0).jpg` (`SubsecTimeOriginal = 643`).
- `dataset/A/20261127_081754.jpg` (`SubsecTimeOriginal = 279`) lebih dulu 0,233 detik daripada `dataset/A/20261127_081754(0).jpg` (`SubsecTimeOriginal = 512`).

Jadi penyebab kebocoran **bukan** kesalahan urutan nama file maupun bug sintaks, melainkan **aturan pemotongan terhadap foto pertama group (`corr_anchor >= 0,75`)** yang dikombinasikan dengan pengelompokan sekuensial:

1. **Pasangan Kelas I (`I_G0211` vs `I_G0212`)**:
   - `curr = 20261127_083000(0).jpg` (`val`, `I_G0212`) dibandingkan dengan `prev = 20261127_083000.jpg` (`train`, `I_G0211`) dan `anchor = 20261127_082957.jpg` (3 detik sebelumnya).
   - `gap = 0s` (lolos `<= 1s`), `corr_prev = 0,9709` (lolos `>= 0,85`), `mae_prev = 5,27` (lolos `<= 20,0`).
   - **Syarat yang gagal**: `corr_anchor = 0,7363 < 0,75`. Akibatnya, kode memotong tepat di tengah burst berjeda 0,266 detik dan memisahkan kedua foto yang hampir identik ke group berbeda.
2. **Pasangan Kelas A (`A_G0304` vs `A_G0305`)**:
   - `curr = 20261127_081754(0).jpg` (`test`, `A_G0305`) dibandingkan dengan `prev = 20261127_081754.jpg` (`val`, `A_G0304`) dan `anchor = 20261127_081752(2).jpg` (2 detik sebelumnya).
   - `gap = 0s`, `corr_prev = 0,9528`, `mae_prev = 9,15` (semua lolos).
   - **Syarat yang gagal**: `corr_anchor = 0,7334 < 0,75`. Kedua foto yang berjarak 0,233 detik ini pun terpisah ke group dan split berbeda.

### Pemeriksaan Visual 30 Pasangan Teratas

Dari inspeksi visual langsung pada gambar berdampingan:

- `top30_img_corr.png` (30 pasangan dengan korelasi citra 0,93–0,97, jeda 0–19 detik): seluruh **30 pasangan** tampak **hampir sama** (foto beruntun pada latar dan posisi tangan yang nyaris identik).
- `top30_lm_l2.png` (30 pasangan dengan jarak landmark L2 0,055–0,089): **23 pasangan** tampak **hampir sama** (latar sama dan posisi tangan nyaris identik), **5 pasangan** (`#18, #20, #23, #27, #28`) tampak **mirip pose dengan pergeseran bingkai dalam sesi yang sama**, dan **2 pasangan** (`#7` dan `#17`, korelasi citra `0,07` dan `-0,04`) **hanya mirip pose** dengan latar/sudut yang jelas berbeda.

Angka dari 30 pasangan teratas ini hanya menggambarkan kasus ekstrem teratas dan tidak mewakili seluruh dataset.

## 2. Sesi Pengambilan dan Timeline

Berdasarkan jeda > 300 detik (5 menit), data bersih 2.484 citra terbagi menjadi **13 sesi pengambilan** (`timeline_sesi_per_kelas.csv`):

| Kelas | Jumlah Sesi | Rincian Waktu Sesi (Jumlah Citra) |
|---|---:|---|
| A | 2 | S1: `2026-11-27 00:32:01–00:34:35` (274); S2: `08:12:25–08:18:09` (219) |
| E | 5 | S1: `2026-11-27 00:39–00:41` (109); S2: `01:03–01:04` (25); S3: `08:22–08:25` (115); S4: `2026-11-28 10:52–10:53` (127); S5: `11:25–11:26` (127) |
| I | 2 | S1: `2026-11-27 01:05:33–01:07:39` (274); S2: `08:29:07–08:30:39` (224) |
| O | 2 | S1: `2026-11-27 01:10:27–01:11:43` (260); S2: `08:45:33–08:47:43` (231) |
| U | 2 | S1: `2026-11-27 01:39:33–01:40:51` (261); S2: `08:51:52–08:53:08` (238) |

Pada `contoh_jeda_besar.png`, setiap jeda besar (21,9 menit hingga 1.586,8 menit) memperlihatkan perubahan latar belakang, sudut kamera, atau pencahayaan (misalnya dari laci merah ke meja laptop, atau dari tirai ke dinding putih). Tidak ada bukti perubahan subjek, namun identitas subjek tidak dapat dipastikan dari citra tangan saja.

## 3. Simulasi Grouping (Seed 42)

Pemeriksaan sambungan lintas kelas menunjukkan **0 pasangan lintas kelas** pada batas jeda 2, 5, 10, 30, dan 60 detik, serta 5 sambungan pada batas 300 detik. Simulasi `StratifiedGroupKFold(n_splits=5, random_state=42)` menghasilkan ringkasan berikut (`simulasi_grouping.csv`):

| Opsi Grouping | Group (A/E/I/O/U) | Max Size | 5 Kelas di Semua Split | Proporsi Train/Val/Test (%) | Max Corr Lintas Split | Query Corr >= 0,90 | Query dt<=2s & Corr>=0,85 |
|---|---|---:|:---:|---|---:|---:|---:|
| Baseline (`code_final`) | 313/278/261/247/356 | 28 | Ya | 64,0 / 16,0 / 20,0 | 0,9709 | 78 | 123 |
| Opsi (a) Window 2s, corr>=0,85 | 296/257/241/226/337 | 70 | Ya | 64,0 / 16,0 / 20,0 | 0,9671 | 76 | 15 |
| Opsi (a) Window 5s, corr>=0,85 | 293/250/224/217/330 | 89 | Ya | 64,0 / 15,9 / 20,0 | 0,9671 | 32 | 14 |
| Opsi (a) Window 10s, corr>=0,85 | 292/247/219/211/320 | 93 | Ya | 63,5 / 16,5 / 20,0 | 0,9562 | 22 | 20 |
| Opsi (b) Waktu saja <= 2s | 27/23/9/8/7 | 208 | Ya | 61,8 / 15,5 / 22,7 | 0,9506 | 16 | 0 |
| Opsi (b) Waktu saja <= 5s | 11/16/4/6/3 | 261 | **Tidak** | 62,5 / 16,5 / 21,0 | 0,9224 | 4 | 0 |
| Opsi (b) Waktu saja <= 10s | 8/14/3/4/2 | 261 | **Tidak** | 59,5 / 16,8 / 23,7 | 0,9224 | 6 | 0 |
| Opsi (b) Waktu saja <= 30s | 4/8/3/3/2 | 274 | **Tidak** | 63,0 / 15,1 / 21,9 | 0,9224 | 5 | 0 |
| Opsi (b) Waktu saja <= 60s | 3/5/2/2/2 | 274 | **Tidak** | 69,0 / 14,9 / 16,1 | 0,9224 | 4 | 0 |
| Opsi (b/c) Waktu <= 300s / Sesi | 2/5/2/2/2 | 274 | **Tidak** | 68,4 / 15,4 / 16,1 | 0,9224 | 5 | 0 |

## 4. Rekomendasi dan Kebutuhan Data Tambahan

Data saat ini **belum cukup untuk membuat split train/validation/test berbasis sesi yang benar-benar independen dan meyakinkan**, karena empat dari lima kelas (A, I, O, U) hanya memiliki **2 sesi pengambilan** sehingga tidak mungkin dibagi ke 3 split (`train`, `val`, `test`) tanpa ada kelas yang kosong di salah satu split.

Jika tetap harus memilih satu aturan grouping pada data yang ada saat ini, opsi yang paling dapat dipertanggungjawabkan adalah **Opsi (b) grouping berdasarkan waktu dengan batas jeda `2 detik`**, karena:

- Menghilangkan seluruh kebocoran foto beruntun berjeda `<= 2 detik` (`0` pasangan dengan `dt <= 2s` & `corr >= 0,85`, turun dari 123 pada baseline).
- Tidak memotong paksa burst pada detik yang sama seperti aturan `corr_anchor >= 0,75`.
- Masih memungkinkan kelima kelas terwakili di `train`, `val`, dan `test` (proporsi `61,8% / 15,5% / 22,7%`).

**Kelemahan utama Opsi (b) 2 detik**: ukuran group terbesar mencapai 208 citra sehingga proporsi split bergeser dari 64/16/20, dan masih menyisakan 16 citra query lintas split dengan korelasi `>= 0,90` (maks `0,9506`) yang berasal dari sesi dan latar belakang yang sama tetapi jedanya > 2 detik.

**Data tambahan yang diperlukan**: minimal **5 hingga 10 sesi pengambilan terpisah per kelas** (idealnya dari **beberapa subjek berbeda**, dengan variasi latar belakang, jarak kamera, dan pencahayaan) agar `train`, `val`, dan `test` dapat dipisahkan murni per sesi/subjek tanpa kebocoran latar maupun individu.

