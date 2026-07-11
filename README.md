# diskalkulia-model

Pipeline pembangkitan data sintetis dan pelatihan model klasifikasi untuk **DYTEC** — aplikasi skrining indikatif risiko diskalkulia pada anak (GEMASTIK, Pengembangan Perangkat Lunak).

Repositori ini berisi sisi *machine learning* dari DYTEC: rekonstruksi norma dari instrumen skrining terpublikasi, pembangkitan dataset individual sintetis, rekayasa fitur, dan pelatihan model tiga kelas yang siap diintegrasikan ke aplikasi Android.

---

## ⚠️ Catatan Penting: Sifat Data

**Dataset dalam repo ini sintetis, bukan data klinis nyata.**

Label dibangkitkan secara deterministik dari aturan kapasitas Butterworth, lalu model dilatih untuk memetakan fitur ke label tersebut. Konsekuensinya:

- Model **tidak menemukan pola baru** — ia *mengoperasionalkan* aturan skrining ke dalam ruang fitur kontinu.
- Performa mendekati sempurna pada data uji tanpa gangguan adalah **konsekuensi sirkularitas pelabelan**, bukan bukti generalisasi klinis.
- Validasi yang bermakna adalah **analisis ketahanan terhadap galat pengukuran** (lihat bagian Evaluasi).

Norma sumber berasal dari sampel anak di Inggris (Butterworth, 2003) dan **belum dikalibrasi untuk populasi Indonesia**. Hasil model bersifat indikatif dan **bukan alat diagnosis klinis**.

---

## Struktur Repositori

| Berkas | Keterangan |
|---|---|
| `extract.py` | Pembangkit dataset sintetis (Fase 1–4). Membaca tabel norma hasil digitisasi, menghasilkan `dyscalculia_synthetic.csv`. |
| `train_model.py` | Pelatihan model: demonstrator sirkularitas, model deployable, analisis ketahanan noise. Menghasilkan `model.joblib`. |
| `dyscalculia_synthetic.csv` | Dataset sintetis (18.000 baris, usia 6–14). Keluaran `extract.py`. |
| `model.joblib` | Model Random Forest terlatih. Keluaran `train_model.py`. |

---

## Metodologi

### Fase 1 — Digitisasi Norma

Norma waktu reaksi (RT) agregat dari *Dyscalculia Screener* (Butterworth, 2003) didigitisasi untuk usia 6–14 tahun. Tiap subtes memiliki tiga kuantil per pita usia: `q_fast` (persentil ke-25), `median`, dan `q_slow` (persentil ke-75). Tabel hasil digitisasi tertanam di `extract.py` (`RT_CHARTS`, `ACC_RAW`).

Subtes: **SRT** (baseline), **Dot Enumeration**, **Numerical Stroop**, **Addition**, **Multiplication** (usia ≥10 saja).

### Fase 2 — Parameter Distribusi

RT dimodelkan sebagai **log-normal**, dengan parameter diturunkan langsung dari kuartil:

```
μ = ln(median)
σ = ln(q_slow / q_fast) / (2 · z₀.₇₅),    z₀.₇₅ ≈ 0.674
```

Akurasi dimodelkan sebagai **Beta**, diparameterisasi dari mean + konsentrasi (`ACC_KAPPA`).

### Fase 3 — Pembangkitan Data Sintetis

Individu disampling via **Gaussian copula**: struktur korelasi antar-subtes dipertahankan, sementara marginal tiap dimensi tetap log-normal (RT) dan Beta (akurasi). Matriks korelasi diperbaiki ke *positive semi-definite* bila perlu (clipping eigenvalue).

Dibangkitkan 2.000 individu per pita usia → **18.000 rekaman** total.

### Fase 4 — Fitur, Stanin, dan Pelabelan

**Efficiency measure** (menggabungkan kecepatan dan akurasi dalam satu metrik):

```
eff = max(RT_subtes − RT_srt, 1) / akurasi
```

Pengurangan `RT_srt` membuat skor bersifat **relatif terhadap baseline motorik individu** — inilah yang membuat pengukuran tahan terhadap perbedaan perangkat saat di-deploy ke mobile.

Efficiency (yang right-skewed) distandarisasi secara **rank-based (van der Waerden)** per pita usia ke skala N(100, 15), lalu dipetakan ke **stanin** (1–9) dengan batas baku Dyscalculia Screener.

**Aturan pelabelan (kapasitas Butterworth):**

| Label | Kondisi |
|---|---|
| `dyscalculia` | Stanin ≤ 2 pada **kedua** tes kapasitas (Dot Enumeration **dan** Numerical Stroop) |
| `low_achievement` | Kapasitas normal, tetapi stanin ≤ 2 pada tes pencapaian |
| `typical` | Selain kondisi di atas |

---

## Asumsi Model

Parameter berikut **tidak tersedia** di grafik sumber dan merupakan asumsi pemodelan. Semuanya ditandai `[ASUMSI]` di `extract.py` dan dapat diubah untuk analisis sensitivitas:

| Parameter | Nilai | Keterangan |
|---|---|---|
| Interpretasi kuartil | Q1/Q3 | `q_fast`/`q_slow` dianggap persentil ke-25/75 |
| `ACC_KAPPA` | 45.0 | Konsentrasi Beta akurasi (sebaran antar-individu) |
| `RHO_CAPACITY` | 0.55 | Korelasi antar dua tes kapasitas |
| `RHO_CROSS` | 0.30 | Korelasi kapasitas ↔ pencapaian |
| `RHO_RT_ACC` | −0.25 | Korelasi RT ↔ akurasi dalam individu |

---

## Validasi Generator

`extract.py` memvalidasi diri terhadap norma publikasi:

- **Distribusi stanin** cocok dengan acuan Figure 1 (4, 7, 12, 17, 20, 17, 12, 7, 4 persen).
- **Prevalensi diskalkulia** ≈ 4%, konsisten dengan literatur (3–6%).

---

## Model & Evaluasi

**Fitur (6):** `age`, `std_dot_enum`, `std_stroop`, `std_addition`, `std_multiplication`, `has_mult`

**Model:** Random Forest (300 pohon, `class_weight='balanced'` untuk menangani ketidakseimbangan kelas).

Random Forest dipilih karena aturan diskalkulia adalah **interaksi AND** (butuh *kedua* stanin kapasitas rendah) yang tidak *linearly separable* — regresi logistik hanya mencapai macro-F1 ≈ 0.76 pada tugas yang sama.

### Analisis Ketahanan terhadap Galat Pengukuran

Gangguan Gaussian ditambahkan ke fitur skor standar saat pengujian, menyimulasikan variasi pengukuran RT pada perangkat mobile. SD populasi skor standar = 15.

| Gangguan (poin std) | Macro-F1 | Recall `dyscalculia` | Recall `low_achievement` |
|---|---|---|---|
| 0 | 1.000 | 1.000 | 1.000 |
| 3 | 0.880 | 0.807 | 0.881 |
| 6 | 0.779 | 0.691 | 0.817 |
| 9 | 0.699 | 0.669 | 0.739 |
| 12 | 0.609 | 0.552 | 0.712 |
| 15 | 0.561 | 0.525 | 0.696 |

Pada tingkat gangguan realistis (3–6 poin), model mempertahankan recall kelas `dyscalculia` di kisaran 0.69–0.81. Ini menunjukkan batas keputusan memiliki margin memadai, bukan sekadar menghafal ambang tajam.

---

## Cara Menjalankan

**Kebutuhan:** Python 3.10+

```bash
pip install numpy scipy pandas scikit-learn joblib
```

**1. Bangkitkan dataset sintetis:**

```bash
python extract.py
# -> dyscalculia_synthetic.csv (18.000 baris)
```

**2. Latih model:**

```bash
python train_model.py
# -> model.joblib
```

Seed acak ditetapkan (`RNG = 42`), sehingga hasil dapat direproduksi.

---

## Integrasi ke Aplikasi

Model dijalankan **sepenuhnya luring** di perangkat Android. Alurnya:

1. Aplikasi mengukur **SRT baseline di perangkat yang sama** dengan subtes lain (krusial — inilah yang menormalkan perbedaan latensi *touchscreen* terhadap norma berbasis komputer).
2. RT mentah + akurasi ditransformasi menjadi `efficiency` → skor standar → stanin.
3. Vektor fitur dimasukkan ke model.

> **Peringatan *training-serving skew*.** Transformasi fitur di perangkat **harus identik** dengan yang dipakai saat pelatihan. Perbedaan halus tidak menimbulkan galat, tetapi diam-diam menurunkan akurasi. Mitigasi: bekukan tabel referensi normalisasi per pita usia sebagai aset aplikasi, dan verifikasi paritas (input mentah sama → vektor fitur identik di Python maupun di perangkat).

---

## Keterbatasan

- Data sintetis; label deterministik dari aturan (sirkular) — lihat Catatan Penting di atas.
- Norma dari sampel anak Inggris (2003), belum dikalibrasi untuk populasi Indonesia.
- Norma diadministrasikan berbasis komputer, sementara aplikasi berbasis *touchscreen* — dimitigasi lewat baseline SRT *device-relative*, namun *measurement invariance* residual tetap menjadi keterbatasan.
- **Bukan alat diagnosis klinis.** Hasil bersifat indikatif dan tidak menggantikan asesmen oleh psikolog/neuropsikolog.

---

## Referensi

- Butterworth, B. (2003). *Dyscalculia Screener*. London: nferNelson.
- Butterworth, B., Varma, S., & Laurillard, D. (2011). Dyscalculia: From Brain to Education. *Science*, 332(6033), 1049–1053.
- Kucian, K., & von Aster, M. (2015). Developmental dyscalculia. *European Journal of Pediatrics*, 174(1), 1–13.

---

## Lisensi

Kode dalam repositori ini dirilis untuk keperluan kompetisi dan penelitian.

Norma yang direkonstruksi berasal dari instrumen berhak cipta (*Dyscalculia Screener*, © nferNelson/GL Assessment). Repositori ini hanya memuat **parameter agregat hasil digitisasi**, bukan salinan instrumen aslinya.
