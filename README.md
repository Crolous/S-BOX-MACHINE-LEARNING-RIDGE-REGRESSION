# Konstruksi S-Box Tanpa Polinomial dengan Pencarian Lokal Berpandu Machine Learning (Ridge Regression)

Proyek mata kuliah Kriptografi. Acuan: Alamsyah dkk. (2024), *AES S-box modification uses affine matrices
exploration for increased S-box strength*, Nonlinear Dynamics 113, 3869–3890.
https://doi.org/10.1007/s11071-024-10414-3

Jurnal acuan membangun S-box dengan invers GF(2⁸) (polinomial irredusibel x⁸+x⁴+x³+x+1). Proyek ini
**tidak memakai polinomial maupun GF(2⁸)**. S-box dibangun dari permutasi acak dan diperbaiki dengan
pencarian lokal yang dipandu model machine learning. Ukuran kekuatan mengikuti jurnal.

## Hasil

| S-box | NL | NL komponen | SAC | BIC-NL | BIC-SAC | LAP | DAP | FP / OFP |
|---|---|---|---|---|---|---|---|---|
| **Usulan (tanpa polinomial)** | 104 | 104 | 0,50000 | 104 | 0,49909 | 0,09375 | 0,03125 | 0 / 0 |
| AES standar (pembanding) | 112 | 112 | 0,50488 | 112 | 0,50460 | 0,06250 | 0,01563 | 0 / 0 |
| S-box44 jurnal (pembanding) | 112 | 112 | 0,50073 | 112 | 0,50237 | 0,06250 | 0,01563 | 1 / 2 |

AES dan S-box44 dibangun dengan GF(2⁸), sehingga NL-nya 112. Keduanya hanya disimpan sebagai tabel pembanding
(`referensi.py`) dan tidak dihitung ulang di proyek ini.

**Peran ML** (anggaran sama: 256 pasangan dihitung sungguhan per langkah, maksimum 300 langkah):

| Pemandu pencarian | Berhasil mencapai NL komponen 104 | Rata-rata langkah |
|---|---|---|
| Ridge (ML) | 10 / 10 | ≈ 123 |
| Bobot manual | 9 / 10 | ≈ 160 |
| Acak (tanpa panduan) | 0 / 10 | – |
| KNN (ML) | 0 / 3 | – |
| Random Forest (ML) | 0 / 3 | – |

Angka lengkap ada di `RESULT/hasil_eksperimen.json`.

## Isi proyek

| File | Isi |
|---|---|
| `app.py` | Aplikasi Streamlit: ringkasan, konstruksi, analisis (termasuk inverse S-box dan ekspor laporan Excel/CSV), enkripsi teks, enkripsi gambar (termasuk sebaran korelasi piksel), metodologi |
| `konstruksi.py` | Konstruksi S-box tanpa polinomial: fitur, biaya Walsh/DDT, pencarian, pelatihan model |
| `sbox_metrics.py` | Uji NL, NL komponen, SAC, BIC-NL, BIC-SAC, LAP, DAP, DU, FP/OFP |
| `spn_cipher.py` | Cipher demo SPN-128 (CBC) tanpa polinomial: difusi hanya XOR dan rotasi bit |
| `citra.py` | Enkripsi gambar RGB/grayscale dan uji statistik (entropi, chi-square, korelasi, NPCR/UACI, MSE/PSNR) |
| `referensi.py` | Tabel S-box AES dan S-box44 sebagai pembanding |
| `tampilan.py` | Gaya visual aplikasi |
| `eksperimen.py` | Menjalankan semua eksperimen dan menulis `RESULT/` |
| `RESULT/` | Hasil eksperimen dan S-box usulan (`RESULT/sbox_usulan.csv`) |

## Menjalankan

```bash
pip install -r requirements.txt
streamlit run app.py
python eksperimen.py        # opsional: membuat ulang RESULT/ (sekitar 15-20 menit)
python eksperimen.py cepat  # tanpa KNN dan Random Forest (sekitar 5 menit)
```

## Ringkasan metode

1. Mulai dari permutasi acak 0–255.
2. Setiap langkah menukar dua nilai keluaran. Untuk semua 32.640 pasangan dihitung 3 fitur murah
   (perkiraan linear perubahan spektrum Walsh di level |W| ≥ 52, 48, dan 44).
3. Model regresi Ridge (dilatih dari 64.000 contoh pertukaran) meranking semua pasangan; 256 teratas dihitung
   dampak sebenarnya pada spektrum Walsh dan tabel diferensial, lalu yang terbaik dipakai.
4. Setelah NL komponen 104 tercapai, pencarian diteruskan dengan syarat NL tidak turun.
5. Keluaran di-XOR dengan konstanta agar FP = OFP = 0 (tidak mengubah ukuran kekuatan lain).

## Keterbatasan

- Tanpa struktur aljabar GF(2⁸), NL 112 milik AES tidak tercapai; hasil terbaik di sini NL komponen 104, DU 8.
- Cipher SPN-128 dibuat untuk menguji S-box, bukan untuk melindungi data sungguhan.
- Uji statistik citra memakai α = 0,05, sehingga sesekali tidak lulus walau cipher-nya baik.
