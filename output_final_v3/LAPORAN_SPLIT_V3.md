# Snapshot pemeriksaan awal — sudah tidak mutakhir

Laporan ini merekam keadaan saat notebook berhenti pada pemeriksaan validation kelas A. Artefak yang kini ada di folder `output_final_v3` dibuat setelah snapshot ini. Untuk analisis berdasarkan artefak terkini, lihat [ANALISIS_LENGKAP_OUTPUT_FINAL_V3.md](ANALISIS_LENGKAP_OUTPUT_FINAL_V3.md).

# Laporan Pemeriksaan Split V3

## Status: dihentikan pada batas validation kelas A

Notebook v3 memakai jumlah cohort aktual yang sudah diperiksa, tanpa mengubah batas sesi atau aturan pemilihan jeda. Pemeriksaan jumlah cohort lolos, tetapi pembentukan split berhenti karena bagian validation kelas A melampaui rentang yang diizinkan.

## Hasil runtime

- Data bersih: **2.490** citra valid; **2.490** hash unik; tidak ada duplikat identik yang dikeluarkan.
- Cohort dini hari 27 November: **1.209**; pagi 27 November: **1.027**; data E tanggal 28 November: **254**.
- Untuk kelas A, jumlah dini hari **274**. Titik jeda `>2` detik yang terpilih karena paling dekat ke posisi 80% menghasilkan validation **179** citra atau **65,3285%**.
- Batas yang ditetapkan adalah **10–30%**. Cell menghentikan proses dengan `RuntimeError` sebelum memberi label train/validation/test.

`df_clean` tetap ada di kernel karena dataframe itu dibuat pada cell deduplikasi sebelum cell split. Exception tidak membatalkan variabel yang sudah dibuat; ini normal pada kernel notebook. Cell v3 menghapus kolom `cohort` dan `split` dari eksekusi sebelumnya sebelum menghitung ulang, tetapi mempertahankan `df_clean` agar data tetap bisa diperiksa. Setelah gate gagal, `df_clean` berisi data bersih dan cohort, bukan split valid yang sudah selesai.

## Belum dilakukan

Karena gate validation gagal, tabel jumlah per kelas dan split, irisan hash antar-split, ekstraksi landmark, perbandingan kemiripan citra/landmark, dan inspeksi visual pasangan belum dilakukan. Tidak ada klaim split lolos. Tidak ada cell training atau evaluasi yang dijalankan.

Untuk melanjutkan, perlu keputusan baru tentang aturan validation kelas A atau data tambahan. Mengubah batas 10–30%, memilih jeda lain, atau memindahkan foto akan mengubah spesifikasi awal, sehingga tidak dilakukan otomatis.
