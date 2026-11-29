# Laporan Pemeriksaan Split V2

## Status: dihentikan sebelum pembentukan split

Pembuatan split tidak dilanjutkan karena jumlah data aktual tidak sama dengan pembanding yang ditentukan. Cell split di [code_final_v2.ipynb](../code_final_v2.ipynb) menghentikan proses sebelum memberi label `train`, `val`, atau `test`. Tidak ada aturan yang diubah untuk mengakomodasi selisih tersebut.

## Pemeriksaan yang dijalankan

Notebook v2 dijalankan hanya sampai pemeriksaan jumlah cohort, setelah membaca EXIF dan menerapkan deduplikasi SHA-256. Hasil runtime:

- Berkas terbaca: **2.490**; citra valid: **2.490**.
- Hash unik: **2.490**.
- `SubsecTimeOriginal` kosong: **0**.
- Duplikat identik berlabel sama yang dikeluarkan: **0**.
- Duplikat identik berlabel berbeda yang dikeluarkan: **0**.
- Data bersih yang tersisa: **2.490**.

Jumlah cohort aktual dari EXIF:

| Kelas | Dini hari 27 Nov | Pagi 27 Nov | E 28 Nov | Di luar cohort | Total |
|---|---:|---:|---:|---:|---:|
| A | 274 | 219 | 0 | 0 | 493 |
| E | 134 | 115 | 254 | 0 | 503 |
| I | 274 | 224 | 0 | 0 | 498 |
| O | 260 | 231 | 0 | 0 | 491 |
| U | 267 | 238 | 0 | 0 | 505 |
| **Total** | **1.209** | **1.027** | **254** | **0** | **2.490** |

Angka pembanding yang diberikan: dini hari **1.203**, pagi **1.027**, E 28 November **254**, total **2.484**. Aktual berbeda sebanyak **6** citra, semuanya berada pada cohort dini hari kelas U. Karena semua hash aktual unik, enam citra tersebut tidak dapat dikeluarkan sebagai duplikat identik berdasarkan aturan yang ditetapkan.

## Pemeriksaan yang belum dijalankan

Karena gate jumlah tidak lolos, split per kelas, validasi batas 10–30%, tabel jumlah per kelas dan split, irisan hash antar-split, ekstraksi landmark, serta perbandingan kemiripan citra/landmark dan inspeksi visual 30 pasangan **belum dilakukan**. Tidak ada CSV atau gambar bukti pasangan top-30, dan tidak ada klaim bahwa split lolos. Pemeriksaan 30 pasangan juga belum dijalankan; bila kelak dilakukan, pemeriksaan tersebut tidak menjamin seluruh pasangan.

Tidak ada cell training atau evaluasi yang dijalankan. `code_final.ipynb`, dataset, output lama, laporan lama, dan folder backup tidak diubah. Layout legenda pada kode grafik v2 telah diatur di luar area plot, tetapi grafik belum dibuat atau diperiksa secara visual karena proses berhenti pada gate jumlah.
