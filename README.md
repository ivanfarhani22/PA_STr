# Proyek Akhir: Sistem Prediksi Kesiapan Pelari Menghadapi Lomba Road dan Trail Running Menggunakan Machine Learning

Repositori ini berisi kode refactor dari proyek akhir Machine Learning untuk memprediksi waktu finis pelari berdasarkan riwayat latihan 4 minggu serta karakteristik lomba, lalu menghitung persentase dan kategori kesiapan terhadap *Cut-Off Time* (COT).

## Struktur Direktori
```
proyek-akhir/
├─ pyproject.toml            # Paket "runready" (install: pip install -e .)
├─ README.md
├─ requirements.txt
├─ src/runready/             # Paket utama Python (Clean Code + Design Patterns)
│  ├─ config.py              # Konfigurasi terpusat & dataclass frozen
│  ├─ data/                  # Repository loader & cleaning pipeline
│  ├─ models/                # Registry model, trainer, & baselines
│  ├─ evaluation/            # Metrik regresi & kalibrasi Brier score
│  ├─ readiness.py           # Kalkulator kesiapan runner & kategori
│  ├─ service.py             # PredictionService (Facade untuk web/API)
│  └─ pipelines/             # Entry-point tipis pemanggil modul
├─ notebooks/                # Jupyter Notebooks (01 s/d 07)
├─ tests/                    # Unit test pytest
├─ reports/                  # Laporan tabel CSV & grafik figures/
├─ data/                     # raw/ dan processed/
│  └─ external/              # dataset pembanding eksternal; tidak masuk training
├─ models/                   # final_model.pkl & residuals_rel.npy
└─ app/                      # FastAPI dan dashboard RunReady
   ├─ main.py                # Aplikasi API dan penyajian frontend
   └─ static/
      ├─ index.html          # Struktur tiga menu dashboard
      ├─ style.css           # Seluruh gaya dashboard dalam satu stylesheet
      ├─ app.js              # Entry point, navigasi, dan penghubung modul
      └─ modules/
         ├─ api.js           # Komunikasi dengan endpoint FastAPI
         ├─ form.js          # Form latihan, fitur, contoh, dan CSV
         ├─ results.js       # Hasil prediksi, model pembanding, dan aktual
         ├─ dataset.js       # Simulasi sampel penelitian
         ├─ reports.js       # Laporan eksperimen dan evaluasi
         └─ utils.js         # Format angka, label model, dan tabel bersama
```

## Cara Menjalankan Pipeline & Pengujian
1. **Instalasi Paket (Editable Mode):**
   ```bash
   pip install -e .
   ```
2. **Menjalankan Unit Test (pytest):**
   ```bash
   python -m pytest tests/test_runready.py
   ```
3. **Menjalankan Pipeline (dari nol secara idempoten):**
   ```bash
   python -m runready.pipelines.run_clean
   python -m runready.pipelines.run_train
   ```

## Isi Notebook 01-07
Notebook disusun berurutan dari pemeriksaan data sampai evaluasi bukti trail:

- `01_eda_dataset.ipynb`: profil data mentah, missing value, distribusi pace/jarak/elevasi, dan cakupan waktu.
- `02_cleaning_dan_label.ipynb`: dampak cleaning, perbandingan sebelum/sesudah, serta sensitivitas ambang label proxy.
- `03_feature_engineering.ipynb`: rekonstruksi tabel fitur, perbandingan jendela latihan, dan audit batas waktu fitur.
- `04_modeling_dan_evaluasi.ipynb`: GroupKFold per atlet, test holdout, pembanding baseline, aktual-vs-prediksi, residual, MAE per kategori, dan learning curve.
- `05_validasi_eksternal_maraton.ipynb`: benchmark transfer ke data maraton eksternal dengan fitur yang tersedia dan sepadan.
- `06_kesiapan_dan_kalibrasi.ipynb`: kalibrasi probabilitas kesiapan terhadap COT dan contoh `PredictionService`.
- `07_utmb_trail_evidence.ipynb`: evaluasi event-level trail serta ringkasan finisher/DNF UTMB 2017.

Target internal merupakan label proxy, bukan hasil lomba terverifikasi. Dataset Boston/NBK tidak memiliki riwayat latihan 4 minggu yang diperlukan untuk prediksi individual; gunakan hanya sebagai bukti pembanding, bukan validasi setara.

Jalankan notebook dari atas ke bawah; grafik PNG tersimpan di `reports/figures/`.
Contoh menjalankan notebook modeling dari terminal:
```bash
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/04_modeling_dan_evaluasi.ipynb
```

## Menjalankan MVP Web
1. Pasang dependensi:
   ```bash
   python -m pip install -e .
   ```
2. Latih dan simpan bundel model (GroupKFold per atlet, ensemble dipilih dari MAE CV):
   ```bash
   python -m runready.pipelines.train_model_bundle
   ```
   Perintah ini membuat `artifacts/model_bundle.joblib` dan
   `reports/model_metrics.json`. Model memprediksi pace lalu mengubahnya menjadi
   waktu finis; metrik target Kaggle adalah performa terhadap label proxy.
3. Pasang dependensi frontend dan kompilasi CSS Tailwind:
   ```bash
   npm install
   npm run build:css
   ```
   Jalankan `npm run watch:css` saat mengembangkan CSS agar perubahan
   dikompilasi otomatis.
4. Jalankan aplikasi:
   ```bash
   python -m uvicorn app.main:app --reload
   ```
5. Buka `http://127.0.0.1:8000`. Dashboard menyediakan prediksi uji lapangan,
   simulasi sampel atlet dari `data/processed/features_split.csv`, dan laporan
   eksperimen dari `reports/`.
6. API dokumentasi tersedia di `http://127.0.0.1:8000/docs`.

Prediksi shadow lima model dan waktu finis aktual tersimpan di tabel
`prediction_logs` pada `data/field_predictions.sqlite3`. Waktu aktual dicatat
melalui `PATCH /api/actual/{log_id}`. Tabel lama `predictions` dipertahankan dan
disalin secara idempoten ke log baru saat inisialisasi. Setelah bundel model
tersedia, hitung ulang prediksi historis yang belum lengkap dengan:

```bash
python -m runready.pipelines.backfill_prediction_logs
```

Database alternatif dapat dipakai untuk pengujian dengan mengatur
`RUNREADY_DB_PATH` atau memberikan argumen `--db` pada perintah backfill.

### Struktur dan alur frontend

Frontend memakai HTML, CSS, dan JavaScript ES modules bawaan browser; tidak ada
framework atau proses build tambahan. `app.js` mengatur navigasi tiga menu dan
menghubungkan modul sesuai tanggung jawabnya. `form.js` mengumpulkan latihan
serta target menjadi payload yang dikirim lewat `api.js`; `results.js`
menampilkan hasil dan menyimpan waktu aktual. Menu dataset menggunakan
`dataset.js`, sedangkan laporan eksperimen dimuat oleh `reports.js`. Fungsi
format dan tabel bersama berada di `utils.js`.

Untuk menjalankan frontend, ikuti langkah **Menjalankan MVP Web** di atas:
jalankan FastAPI melalui Uvicorn lalu buka alamat lokalnya di browser. FastAPI
menyajikan `app/static/index.html` dan aset statis; modul JavaScript dimuat
langsung oleh browser dari `app/static/modules/`.

## Data Eksternal
Data Boston, NBK, dan UTMB berada di `data/external/` dan diperlakukan sebagai
data validasi/pembanding, bukan data pelatihan. Ketiganya tidak memiliki fitur
riwayat aktivitas 4 minggu yang digunakan model utama, sehingga metrik MAE,
RMSE, MAPE, dan R-Squared tidak boleh dihitung pada fitur yang tidak setara.
Protocol dan status validasinya dihasilkan di:
- `data/external/external_protocol.csv`
- `reports/external_validation_status.csv`

## Import Data Strava
Ekspor Strava diproses dengan pipeline terpisah agar pembersihan Kaggle dan
label yang sudah ada tidak berubah:

```bash
python -m runready.pipelines.run_strava
```

Pipeline menerima `data/strava/dataset_aktivitas_kilian_jornet.csv` secara
default. Untuk ekspor lain, berikan `--input` dan ID atlet anonim, misalnya:

```bash
python -m runready.pipelines.run_strava --input data/strava/aktivitas.csv --athlete-id ATH001
```

Jika aktivitas lomba sudah diverifikasi, tambahkan kolom anotasi
`race_verified`, `race_framework`, dan `race_class_original` ke CSV sebelum
menjalankan pipeline. Untuk label waktu resmi, tambahkan juga
`official_finish_time_min`; jika kolom itu kosong, waktu label tetap moving time
Strava dan diberi sumber `strava_moving_time`. Kategori asli seperti `UTMB 20K`
dipertahankan, lalu dipetakan ke kelas jarak bersama `HM`; aktivitas tersebut
menggantikan proxy dengan kategori/permukaan yang sama.

Hasil normalisasi disimpan di `data/processed/strava_activities_clean.csv`,
sedangkan kandidat label terbaik per atlet, permukaan, dan kategori jarak
disimpan di `data/processed/strava_race_proxy_labels.csv`. Label ini diberi
`proxy_best_activity`, bukan hasil lomba terverifikasi. Trail dipilih dengan
pace effort (`jarak + elevasi/100`), road dengan moving pace; treadmill tidak
dijadikan kandidat race. Pace laporan asli dan kolom `quality_flags` tetap
tersedia untuk audit. Kategori jarak dicocokkan ke 10K, HM, Marathon, 50K,
50M, 100K, dan 100M dengan toleransi awal 12% dari jarak standar; UTMB 20K
masuk kelas jarak bersama HM. `Endurance` tidak disimpulkan dari jarak dan
perlu anotasi manual. Ambang ini adalah aturan awal yang perlu ditinjau
bersama pembimbing, bukan standar resmi iTRA/UTMB.

Ekspor aktivitas bukan bukti hasil lomba. Data proxy Strava juga belum
digabungkan ke model utama: fitur latihan harus lebih dulu memisahkan lari
dari aktivitas cross-training dan mengevaluasi hasil trail secara terpisah.

## Keterbatasan
- **Label Proxy**: Menggunakan aturan heuristik (jarak standar + speedup 8%) karena ketiadaan label lomba langsung pada dataset utama Kaggle.
- **Belum Ada Data Trail Individu**: Model dilatih terutama pada data road running datar; untuk trail running (UTMB), digunakan analisis event-level terpisah dengan flag peringatan `out_of_training_range`.
- **DNF (Did Not Finish)**: Tidak dimodelkan secara eksplisit; diasumsikan pelari berhasil finis sesuai COT.
