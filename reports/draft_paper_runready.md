# Draf Manuskrip Kerja — RunReady

> **Status dokumen: draf kerja Progress 1, belum siap disubmit.** Alur sementara mengikuti buku panduan: Bab 1 Pendahuluan, Bab 2 Kajian Pustaka, Bab 3 Deskripsi Sistem, Bab 4 Eksperimen dan Analisis, dan Bab 5 Kesimpulan. Draf ini belum memakai template IES/IEEE Conference; pemindahan ke template dilakukan setelah isi Progress 1 disetujui. Hasil eksploratif berlabel proxy tidak boleh diklaim sebagai akurasi terhadap hasil lomba resmi.

## Judul kerja

**Prediksi Waktu Finis Pra-Lomba Berdasarkan Kesenjangan Elevasi antara Latihan dan Rute pada Pelari Road dan Trail**

**English working title:** *Pre-Race Finish-Time Prediction Using Training–Course Elevation Mismatch in Road and Trail Runners*

> Judul harus dipersempit bila data hasil lomba terverifikasi hanya tersedia untuk road. Jangan mencantumkan trail sebagai lingkup validasi sebelum tersedia data latihan dan hasil lomba trail pada atlet yang sama.

**Penulis:** [Nama penulis], [Nama penulis lain]  
**Afiliasi:** [Institusi, program studi, kota, negara]  
**Corresponding author:** [email institusi]

## Abstrak

**Latar belakang:** Prediksi waktu finis pra-lomba membutuhkan representasi kemampuan latihan pelari dan tuntutan rute. Penggunaan fitur elevasi lomba saja belum tentu menggambarkan apakah latihan pelari telah mempersiapkannya untuk tuntutan tersebut.

**Tujuan:** Penelitian ini menguji apakah fitur kesenjangan elevasi antara latihan pra-lomba dan profil rute meningkatkan prediksi waktu finis serta estimasi peluang finis sebelum cut-off time (COT).

**Metode:** [Jelaskan sumber data multi-atlet, kriteria hasil lomba terverifikasi, periode aktivitas pra-lomba, jumlah atlet/lomba final, dan fitur rute.] Kesenjangan elevasi didefinisikan sebagai selisih positif antara elevasi per kilometer rute dan elevasi per kilometer latihan selama empat minggu sebelum lomba. Model pembanding meliputi pace × jarak, Riegel, Linear Regression, Random Forest, XGBoost, dan CatBoost. Evaluasi memakai GroupKFold per atlet pada data train dan test holdout yang terpisah. Metrik meliputi MAE dan RMSE; hasil saat ini bersifat eksploratif karena targetnya label proxy.

**Hasil:** [PLACEHOLDER — isi hanya dari eksperimen final pada label lomba terverifikasi. Laporkan jumlah atlet/lomba, hasil baseline, hasil model usulan, selisih metrik, dan interval kepercayaan.]

**Kesimpulan:** [PLACEHOLDER — simpulkan berdasarkan hasil aktual, termasuk bila fitur/metode usulan tidak meningkatkan performa.]

**Kata kunci:** prediksi waktu finis; aktivitas lari; elevasi rute; trail running; validasi berkelompok; kesiapan COT

## Abstract

**Background:** Pre-race finish-time prediction requires representations of both an athlete's recent training and the demands of the race course. Race elevation alone may not indicate whether recent training has prepared the athlete for those demands.

**Objective:** This study evaluates whether a training–course elevation mismatch feature improves finish-time prediction and the estimated probability of finishing within a cut-off time (COT).

**Methods:** [PLACEHOLDER — translate the finalized, reproducible methods after the Indonesian version is approved.]

**Results:** [PLACEHOLDER — do not translate or invent results before the final experiment.]

**Conclusion:** [PLACEHOLDER — write after interpreting the final results.]

**Keywords:** finish-time prediction; running activities; course elevation; trail running; grouped validation; cut-off time

## 1. Pendahuluan

Aktivitas lari yang direkam oleh perangkat digital menyediakan informasi seperti jarak, durasi, kecepatan, elevasi, dan denyut jantung. Informasi tersebut berpotensi digunakan untuk mempelajari hubungan antara latihan dan performa. Penelitian tentang rekomendasi bagi pelari maraton juga menunjukkan bahwa riwayat latihan dapat dimanfaatkan untuk membangun sistem pendukung berbasis data [1]. Studi tentang prediksi smartwatch melaporkan hubungan yang kuat antara estimasi perangkat dan performa pada jarak 5 km, 10 km, dan half marathon; hasil itu tetap bergantung pada konteks perangkat dan populasi yang diuji [2].

Prediksi waktu finis menjadi lebih kompleks ketika jarak dan profil rute berubah. Pada trail running, jarak, elevasi, karakteristik medan, dan variasi pacing dapat berhubungan dengan waktu lomba. Penelitian terdahulu telah menguji model prediksi trail berbasis segmen dan tingkat kesulitan medan [3], serta pengaruh variabel cuaca pada waktu finis event trail [4]. Penelitian terkini juga menguji model pra-lomba berbasis simulasi fisika dan koreksi machine learning menggunakan rekam GPS lomba historis [5]. Karena itu, klaim bahwa penggunaan machine learning, elevasi, personalisasi, atau pemisahan atlet saja merupakan kebaruan tidak dapat diasumsikan.

**Masalah penelitian.** Model yang memakai volume/pace latihan dan elevasi rute secara terpisah belum tentu secara eksplisit mengukur kesesuaian antara elevasi yang biasa dilatih dan elevasi yang akan dihadapi. Penelitian ini mengusulkan untuk menguji representasi kesenjangan tersebut. Rumusan gap ini masih **sementara** dan harus diperiksa melalui tinjauan pustaka sistematis, termasuk pencarian penelitian tentang training-load specificity, grade-adjusted pace, vertical training load, dan prediksi waktu finis pra-lomba.

**Tujuan penelitian** adalah menguji kontribusi fitur kesenjangan elevasi latihan–rute terhadap prediksi pace/waktu finis dan, bila data COT tersedia, terhadap kalibrasi peluang finis dalam batas COT.

**Pertanyaan penelitian:**

- **RQ1:** Apakah penambahan fitur kesenjangan elevasi latihan–rute menurunkan galat prediksi pada atlet yang tidak digunakan untuk pelatihan?
- **RQ2:** Apakah perubahan performa konsisten pada kategori jarak dan permukaan yang memiliki jumlah sampel memadai?
- **RQ3 (opsional):** Apakah probabilitas finis sebelum COT terkalibrasi pada data atlet/event yang independen?

**Kontribusi yang diusulkan, bukan hasil yang telah dibuktikan:** (1) definisi dan evaluasi fitur kesenjangan elevasi latihan–rute; (2) evaluasi terkontrol melalui ablation terhadap fitur tersebut; dan (3) protokol evaluasi yang memisahkan atlet antara pelatihan, kalibrasi, dan pengujian. Klaim kebaruan akhir bergantung pada hasil tinjauan pustaka dan eksperimen.

## 2. Tinjauan Literatur dan Posisi Penelitian

Studi terdahulu mencakup pemanfaatan riwayat latihan dan sistem rekomendasi bagi pelari [1], evaluasi prediksi performa lari berbasis wearable [2], prediksi trail berbasis karakteristik segmen [3], penggunaan cuaca untuk prediksi waktu finis event trail [4], serta model trail pra-lomba berbasis simulasi fisika dan koreksi machine learning [5]. Tinjauan sistematis terbaru merangkum penggunaan model linear, ensemble, dan deep learning untuk prediksi performa lari [6].

**Tabel 1. Matriks tinjauan literatur — lengkapi dari telaah penuh sebelum mengajukan novelty**

| Studi | Jenis target | Fitur latihan pra-lomba | Profil rute/elevasi | Unit evaluasi/split | Keterbatasan yang relevan |
|---|---|---|---|---|---|
| [1] | [verifikasi dari artikel] | [isi] | [isi] | [isi] | [isi] |
| [2] | Prediksi performa 5 km/10 km/half marathon | Data wearable | [verifikasi] | [isi] | Populasi/perangkat yang diuji |
| [3] | Prediksi real-time per segmen | Data saat lomba | Kesulitan segmen/pacing | [isi] | Bukan prediksi pra-lomba dari log latihan |
| [4] | Rerata waktu finis event trail | Bukan pasangan latihan individu | Cuaca dan karakteristik event | [isi] | Unit event, bukan prediksi individual |
| [5] | Prediksi pra-lomba trail | Riwayat GPS lomba | Profil lomba | Leave-one-athlete-out | Memakai performa lomba historis; berbeda dari aktivitas latihan harian |
| Penelitian ini | Waktu finis individual dan/atau peluang sebelum COT | Aktivitas sebelum lomba | Profil rute yang dipasangkan ke atlet | Athlete-disjoint; [event/time holdout] | [isi setelah hasil tersedia] |

> Tabel ini belum cukup sebagai tinjauan sistematis. Isi kriteria pencarian, basis data, rentang tahun, kata kunci, jumlah artikel yang ditemukan/disaring, dan alasan eksklusi sebelum menyimpulkan gap.

## 3. Deskripsi Sistem

### 3.1 Desain penelitian

Penelitian dirancang sebagai studi pemodelan prediktif retrospektif. Unit analisis utama adalah satu pasangan atlet–lomba. Fitur hanya boleh menggunakan informasi yang tersedia sebelum waktu prediksi; waktu finis resmi tidak boleh dipakai untuk membentuk fitur.

### 3.2 Data dan kriteria inklusi

Data utama yang dibutuhkan adalah aktivitas lari selama [periode yang ditetapkan] sebelum tanggal lomba, hasil finis resmi yang dapat ditelusuri sumbernya, serta profil rute lomba. Setiap baris harus menyimpan `athlete_id` anonim, `race_id`, tanggal batas fitur, jenis permukaan, jarak, elevasi rute, waktu finis, sumber label, dan penanda verifikasi.

**Data yang saat ini tersedia dalam repositori bersifat eksploratif:** 40.830 aktivitas bersih dari 116 atlet dan 2.122 label proxy; tabel fitur memiliki 1.730 baris train dan 392 baris test. Label tersebut bukan hasil lomba resmi dan **tidak digunakan sebagai bukti utama akurasi lomba**. Dataset maraton eksternal berisi 87 baris dapat dipertimbangkan sebagai pilot road setelah asal data dan kesetaraan definisi fitur diverifikasi. Data Boston/NBK/UTMB tanpa riwayat latihan individual tidak digunakan sebagai test individual yang setara.

**Tabel 2. Audit data akhir**

| Sumber/kelompok | Atlet | Lomba | Label terverifikasi | Dipakai untuk |
|---|---:|---:|---:|---|
| Aktivitas utama, eksploratif | 116 | — | Tidak | Audit pipeline/eksplorasi proxy |
| Dataset label proxy saat ini | [audit ulang] | 2.122 aktivitas proxy | 0 | Tidak untuk klaim akurasi lomba |
| Kohort hasil lomba resmi pada tabel fitur | Belum tersedia | Belum tersedia | Belum tersedia | Belum dapat dipakai untuk klaim akurasi resmi |
| Data trail individual berpasangan | Belum memadai (Strava: 1 atlet eksploratif) | 2 label proxy, bukan hasil lomba terverifikasi | Tidak ada metadata `surface_verified` pada fitur train/test | Belum dapat dievaluasi |

Jumlah akhir harus dihitung ulang setelah pembersihan dan pencocokan data; jangan menganggap jumlah aktivitas sebagai jumlah lomba atau jumlah atlet independen.

### 3.3 Definisi fitur kesenjangan elevasi

Misalkan \(E^{train}_{i,4w}\) adalah total kenaikan elevasi aktivitas lari atlet \(i\) selama empat minggu sebelum tanggal batas fitur, dan \(D^{train}_{i,4w}\) adalah total jarak lari pada periode yang sama. Definisikan kepadatan elevasi latihan:

\[
V^{train}_{i,4w} =
\frac{E^{train}_{i,4w}}{D^{train}_{i,4w}}
\quad \text{(m/km)}
\]

Untuk lomba \(j\), dengan kenaikan elevasi rute \(E^{race}_j\) dan jarak \(D^{race}_j\):

\[
V^{race}_{j} =
\frac{E^{race}_{j}}{D^{race}_{j}}
\quad \text{(m/km)}
\]

Fitur calon kesenjangan elevasi:

\[
G_{ij} =
\max\left(0,\; V^{race}_{j}-V^{train}_{i,4w}\right)
\]

Nilai elevasi dan jarak harus menggunakan definisi yang konsisten, sumber yang dapat diperiksa, dan aktivitas lari saja. Penanganan nilai nol, elevasi hilang, GPS noise, serta rute dengan elevasi/descent yang tidak tersedia harus ditetapkan sebelum analisis. Fitur ini adalah **hipotesis operasional**; manfaat dan kebaruannya belum diketahui sebelum dibandingkan dengan penelitian terdahulu dan diuji.

### 3.4 Model dan pembanding

Target utama adalah pace lomba \(y_{ij}=T_{ij}/D^{race}_j\), dengan \(T_{ij}\) waktu finis resmi. Waktu finis dipulihkan sebagai \(\hat T_{ij}=\hat y_{ij}D^{race}_j\).

Pembanding yang direncanakan:

1. pace latihan \(\times\) jarak dan formula Riegel;
2. Linear Regression, Random Forest, XGBoost, dan CatBoost dengan fitur dasar;
3. model yang sama dengan fitur \(G_{ij}\), untuk mengisolasi dampak fitur;
4. [opsional, setelah disetujui dan data mencukupi] regresi Huber berpenalti Ridge dengan bobot kelas jarak/permukaan.

Jika model opsional digunakan, satu bentuk objektif yang dapat diuji adalah:

\[
\min_{\beta}
\sum_i w_i\,\rho_{\delta}\!\left(y_i-\phi_i^\top\beta\right)
+\lambda\|\beta_{-0}\|_2^2
\]

di mana \(\rho_\delta\) adalah Huber loss, \(\phi_i\) memuat fitur dasar dan interaksi yang ditetapkan sebelumnya, dan \(w_i\) menyeimbangkan kelas jarak/permukaan berdasarkan **data train saja**. Komponen Huber, Ridge, dan pembobotan sudah dikenal; jangan mengklaim algoritma ini sebagai metode baru secara umum. Kontribusi yang mungkin diuji adalah adaptasi objektif dan fitur domain pada tugas/data ini.

### 3.5 Pembagian data dan pencegahan kebocoran

Seluruh lomba dari atlet yang sama harus berada dalam kelompok yang sama pada evaluasi athlete-disjoint. Pemilihan fitur, hyperparameter, ambang, normalisasi, pembobotan kelas, dan kalibrasi hanya dilakukan pada data train/calibration. Test independen tidak boleh digunakan untuk memilih model.

Implementasi Progress 1 memakai GroupKFold lima-fold dengan `athlete_id` sebagai grup pada data train dan mengevaluasi holdout atlet yang terpisah. Model dipilih hanya berdasarkan MAE CV. Jika beberapa snapshot dibuat untuk satu lomba, seluruh snapshot tersebut tetap harus dikelompokkan bersama dan hasil utama dihitung pada unit lomba, bukan menganggap snapshot sebagai lomba independen.

### 3.6 Metrik dan analisis

Metrik waktu finis: MAE, RMSE, median absolute error, serta macro-MAE per jarak/permukaan jika jumlah sampel memadai. Laporkan selisih terhadap baseline beserta interval kepercayaan berbasis bootstrap atlet. Jika probabilitas COT dilaporkan, gunakan Brier score dan kurva kalibrasi. Jika interval prediksi digunakan, laporkan coverage dan lebar interval.

## 4. Eksperimen dan Analisis

> **Jangan mengisi hasil model pada bagian ini sebelum pipeline final dijalankan pada label lomba terverifikasi.** Angka model lama pada label proxy tidak menjawab akurasi waktu finis resmi.

### 4.1 Karakteristik data

Gunakan Tabel 2 setelah audit akhir. Laporkan jumlah aktivitas, atlet, lomba, sumber label, permukaan, jarak, data hilang, serta jumlah yang gugur pada setiap tahap.

### 4.2 Perbandingan model

**Status hasil utama:** belum dapat diisi karena `features_split.csv` memakai label proxy, bukan pasangan waktu finis resmi terverifikasi. Hasil eksploratif Progress 1 terhadap label proxy dilaporkan terpisah pada Tabel P1-1 dan P1-2; hasil tersebut bukan pengganti evaluasi utama.

### 4.3 Ablation fitur dan analisis kelompok

**Status ablation fitur kesenjangan elevasi:** belum dijalankan pada eksperimen Progress 1; fitur \(G_{ij}\) belum menjadi bagian dari tabel fitur model saat ini.

Laporkan ablation dan hasil per jarak/permukaan hanya bila fitur serta ukuran kelompok mendukung estimasi yang masuk akal. Jangan menyimpulkan performa trail dari kelompok dengan sampel sangat kecil.

### 4.4 Kalibrasi COT/interval

[PLACEHOLDER — masukkan Brier score, calibration plot, coverage dan interval width bila eksperimen ini benar-benar dilakukan.]

### Hasil sementara Progress 1 (eksploratif; label proxy)

Eksekusi terbaru `notebooks/04_modeling_dan_evaluasi.ipynb` memisahkan skor Training in-sample, evaluasi lima-fold GroupKFold pada data train, dan evaluasi holdout. Data train berisi 1.730 sampel dari 86 atlet; data Testing berisi 392 sampel dari 21 atlet. Seluruh angka berikut mengukur performa terhadap **label proxy**, bukan waktu finis lomba terverifikasi. Skor Training hanya diagnostik in-sample; pemilihan model tetap berdasarkan MAE CV saja.

**Tabel P1-1. Hasil Training (in-sample; menit)**

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 3,981 | 5,419 | 0,977 |
| Random Forest | 1,873 | 2,760 | 0,994 |
| XGBoost | 3,023 | 4,215 | 0,986 |
| CatBoost | 1,852 | 2,547 | 0,995 |

Skor Training in-sample tidak dipakai untuk memilih atau menyetel model.

**Tabel P1-2. Hasil Cross-Validation (OOF) dan Testing holdout (menit)**

| Model | CV MAE | CV RMSE | CV R² | Testing MAE | Testing RMSE | Testing R² |
|---|---:|---:|---:|---:|---:|---:|
| Linear Regression | 4,078 | 5,580 | 0,976 | 4,240 | 5,448 | 0,954 |
| Random Forest | 4,055 | 5,629 | 0,976 | 3,831 | 4,961 | 0,962 |
| XGBoost | **3,953** | 5,448 | 0,977 | 3,824 | 4,935 | 0,962 |
| CatBoost | 4,127 | 5,727 | 0,975 | 3,873 | 4,952 | 0,962 |

XGBoost dipilih berdasarkan MAE CV terendah saja. Training dan Testing tidak digunakan untuk pemilihan atau penyetelan model.

**Rincian Testing pada Tabel P1-2 menurut kategori jarak (`race_type_std`)**

| Model | Kategori | n | MAE (menit) | RMSE (menit) | R² |
|---|---|---:|---:|---:|---:|
| Linear Regression | 10K | 263 | 4,481 | 5,427 | 0,602 |
| Linear Regression | 5K | 66 | 2,301 | 2,829 | 0,648 |
| Linear Regression | HM | 60 | 4,791 | 6,648 | 0,591 |
| Linear Regression | M | 3 | 14,854 | 15,372 | -1,854 |
| Random Forest | 10K | 263 | 4,091 | 5,045 | 0,656 |
| Random Forest | 5K | 66 | 2,063 | 2,492 | 0,727 |
| Random Forest | HM | 60 | 4,724 | 6,487 | 0,611 |
| Random Forest | M | 3 | 2,121 | 2,662 | 0,914 |
| XGBoost | 10K | 263 | 4,077 | 5,027 | 0,659 |
| XGBoost | 5K | 66 | 2,018 | 2,498 | 0,725 |
| XGBoost | HM | 60 | 4,628 | 6,238 | 0,640 |
| XGBoost | M | 3 | 5,296 | 7,198 | 0,374 |
| CatBoost | 10K | 263 | 4,005 | 4,933 | 0,671 |
| CatBoost | 5K | 66 | 2,071 | 2,501 | 0,725 |
| CatBoost | HM | 60 | 5,228 | 6,585 | 0,599 |
| CatBoost | M | 3 | 4,911 | 8,101 | 0,207 |

Kategori Marathon (`M`) hanya memiliki tiga sampel Testing. Nilai metriknya sangat tidak stabil dan tidak cukup untuk menyimpulkan keunggulan model pada kategori tersebut.

### 4.4 Evaluasi kategori trail vs road (Progress 1)

Notebook telah menyiapkan evaluasi OOF dan Testing terpisah menurut `surface`, dengan syarat label `surface` terverifikasi, sedikitnya lima atlet unik per permukaan pada data train dan holdout, serta kedua permukaan terwakili pada setiap fold GroupKFold per `athlete_id`. Status eksekusi saat ini **“Belum dapat dievaluasi”**: `features_split.csv` tidak memiliki kolom `surface` maupun `surface_verified`. Label aktivitas trail Strava yang tersedia hanya dua baris proxy dari satu atlet, sehingga tidak cukup untuk CV dan Testing independen. Permukaan tidak disimpulkan dari jarak/elevasi, dan data UTMB agregat tingkat event tidak digabungkan dengan prediksi individual.

### 4.5 Pembahasan

Bagian ini harus menjawab RQ berdasarkan hasil Progress 1 dan eksperimen final setelah tersedia, bukan mengulang definisi algoritma.

- Apakah \(G_{ij}\) memperbaiki generalisasi pada atlet yang tidak terlihat? Laporkan besaran efek dan ketidakpastian, bukan hanya “lebih baik”.
- Apakah peningkatan juga terlihat pada jarak/permukaan yang berbeda, atau hanya pada kelompok dominan?
- Jika model usulan tidak unggul, jelaskan apakah fitur tidak informatif, data terlalu kecil/noisy, label tidak konsisten, atau desain model tidak sesuai. Hasil negatif tetap perlu dilaporkan.
- Bandingkan dengan literatur [1]–[6] secara hati-hati. Perbedaan jenis target (waktu individu vs rerata event), data (latihan pra-lomba vs rekam lomba), dan protokol split harus dinyatakan.
- Jangan menafsirkan kepentingan fitur sebagai sebab-akibat tanpa desain yang mendukungnya.

**Keterbatasan yang wajib dilaporkan:** [jumlah dan representativitas atlet], [ketidaklengkapan hasil lomba], [akurasi elevasi GPS], [ketidakseimbangan jarak/permukaan], [perbedaan definisi fitur antar sumber], dan [validitas eksternal].

## 5. Kesimpulan dan Saran

[PLACEHOLDER — isi setelah hasil final. Nyatakan apakah fitur/metode usulan membantu pada data yang diuji, populasi/lingkup mana yang didukung, dan apa yang belum dapat disimpulkan. Jangan mengklaim validasi road dan trail bila salah satunya belum memiliki data individual terverifikasi.]

## Pernyataan tambahan

- **Ketersediaan data dan kode:** [tautan repositori/data atau alasan pembatasan akses].
- **Etik dan privasi:** [persetujuan peserta, anonimisasi, izin penggunaan data, dan persetujuan etik bila diwajibkan].
- **Konflik kepentingan:** [pernyataan].
- **Pendanaan:** [pernyataan].
- **Kontribusi penulis:** [pernyataan].
- **Penggunaan AI generatif:** [ikuti kebijakan jurnal dan institusi; penulis bertanggung jawab memverifikasi seluruh teks, analisis, dan referensi].

## Daftar Pustaka Awal

> Verifikasi metadata dan format setiap referensi, lalu tambah literatur primer yang ditemukan dalam tinjauan sistematis. Jangan mengandalkan sitasi sekunder tanpa memeriksa artikel asli.

[1] B. Smyth, A. Lawlor, J. Berndsen, and C. Feely, “Recommendations for marathon runners: on the application of recommender systems and machine learning to support recreational marathon runners,” *User Modeling and User-Adapted Interaction*, vol. 32, pp. 787–838, 2022. doi: [10.1007/s11257-021-09299-3](https://doi.org/10.1007/s11257-021-09299-3).

[2] J. Dai, G. Chen, Z. Gu, Y. Qi, and K. Xu, “Accuracy of smartwatches in predicting distance running performance,” *Frontiers in Sports and Active Living*, vol. 7, 2025. doi: [10.3389/fspor.2025.1517632](https://doi.org/10.3389/fspor.2025.1517632).

[3] H. Gutiérrez, E. Piedrafita, P. J. Bascuas, I. Arbonés, C. Berzosa, and A. V. Bataller-Cervero, “Real-Time Performance Prediction in Long-Distance Trail Running: A Practical Model Based on Terrain Difficulty and Pacing Variability,” *Sports*, vol. 13, no. 11, 2025. doi: [10.3390/sports13110385](https://doi.org/10.3390/sports13110385).

[4] M. A. Darunnaja, M. A. Hariyadi, O. Q. Aziz, J. E. W. Prakasa, and A. T. W. Almais, “Weather-Aware Prediction of Trail Running Finish Times Using Machine Learning,” *International Journal of Advances in Data and Information Systems*, vol. 7, no. 2, pp. 738–746, 2026. doi: [10.59395/ijadis.v7i2.1610](https://doi.org/10.59395/ijadis.v7i2.1610).

[5] D. Jaén-Carrillo, A. Margarit-Boscà, and S. J. de Waal, “A laboratory-free digital twin for trail running: Population-level validation of GPS-calibrated performance prediction across athletes and race formats,” *International Journal of Sports Science & Coaching*, 2026, in press. doi: [10.1177/17479541261492262](https://doi.org/10.1177/17479541261492262).

[6] E. W. Solang, L. Linawati, I. B. G. Manuaba, and I. N. Setiawan, “A Systematic Literature Review of Machine Learning for Endurance Running Performance Prediction,” *Sinkron*, vol. 10, no. 1, pp. 512–524, 2026. doi: [10.33395/sinkron.v10i1.15743](https://doi.org/10.33395/sinkron.v10i1.15743).

[7] A. M. Coates, J. A. Berard, T. J. King, and J. F. Burr, “Physiological determinants of ultramarathon trail-running performance,” *International Journal of Sports Physiology and Performance*, vol. 16, no. 10, pp. 1454–1461, 2021. doi: [10.1123/ijspp.2020-0766](https://doi.org/10.1123/ijspp.2020-0766).

## Checklist sebelum mengirim ke jurnal

- [ ] Tentukan jurnal target dan gunakan template/instruksi penulis jurnal itu; draf ini bukan template resmi jurnal tertentu.
- [ ] Lengkapi tinjauan pustaka sistematis dan verifikasi posisi kebaruan.
- [ ] Gunakan label lomba resmi untuk klaim hasil utama; pisahkan hasil proxy sebagai eksplorasi.
- [ ] Jalankan ulang semua baseline dan model usulan dari pipeline yang terdokumentasi.
- [ ] Isi seluruh placeholder hasil, pembahasan, kesimpulan, deklarasi, dan metadata.
- [ ] Pastikan tidak ada kebocoran atlet, waktu, preprocessing, pemilihan model, atau kalibrasi.
- [ ] Periksa kesesuaian naskah dengan etik, privasi, hak penggunaan dataset, dan kebijakan AI jurnal.
