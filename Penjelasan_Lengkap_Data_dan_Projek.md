# Panduan & Penjelasan Lengkap Data dan Projek (Diabetes - BPNN)
Dokumen ini merangkum penjelasan seluruh data, tahapan *preprocessing*, cara kerja *Backpropagation*, hasil eksperimen, fungsi tiap file, serta kunci tanya-jawab presentasi.
*(Versi lengkap dengan tabel terformat juga tersedia di file Word `Penjelasan_Lengkap_Data_dan_Projek_Diabetes_BPNN.docx`)*.
## 1. Inti Projek
- **Tujuan:** Klasifikasi biner risiko Diabetes Mellitus (`0` = Tidak Diabetes, `1` = Terindikasi Diabetes) menggunakan **Backpropagation Neural Network (BPNN)**.
- **Dataset:** *Pima Indians Diabetes Database* (NIDDK / UCI / Kaggle) — **768 pasien**, **8 fitur klinis**, **1 target (`Outcome`)** (500 kelas 0 [65,1%] & 268 kelas 1 [34,9%]).
- **Model Terbaik:** **Model 1 (`8 → 8 → 1`, Sigmoid, SGD, LR=0,01, Epoch=100, Batch=16, 81 parameter)**.
- **Hasil Data Testing (n = 116):** **Accuracy 79,31%**, **Precision 70,73%**, **Recall 70,73%**, **F1-Score 0,7073**, **ROC-AUC 0,8585** (Confusion Matrix: `TN=63, FP=12, FN=12, TP=29`).
## 2. Makna 8 Fitur & Referensi Ilmiahnya
1. **Pregnancies** (kali): Jumlah kehamilan — memicu resistensi insulin gestasional *(ADA, 2024; Bellamy et al., 2009)*.
2. **Glucose** (mg/dL): Glukosa plasma 2 jam OGTT — indikator utama hiperglikemia, korelasi tertinggi `r = 0,495` *(WHO, 2019; ADA, 2024)*.
3. **BloodPressure** (mm Hg): Tekanan darah diastolik — terkait sindrom metabolik *(Ferrannini & Cushman, 2012)*.
4. **SkinThickness** (mm): Tebal lipatan kulit triseps — cadangan lemak subkutan pemicu resistensi insulin *(Smith et al., 1988)*.
5. **Insulin** (mu U/ml): Insulin serum 2 jam — indikator respons sel beta pankreas *(Kahn, 2003)*.
6. **BMI** (kg/m²): Indeks massa tubuh — faktor obesitas, korelasi tertinggi ke-2 `r = 0,314` *(WHO; Knowler et al., 1991)*.
7. **DiabetesPedigreeFunction** (skor): Skor riwayat genetik keluarga *(Smith et al., 1988)*.
8. **Age** (tahun): Usia pasien — penurunan fungsi sel beta seiring penuaan *(ADA, 2024)*.
## 3. Urutan Preprocessing (Bebas Data Leakage)
1. **Split Stratified 70:15:15** → Training 537 baris, Validation 115 baris, Testing 116 baris.
2. **Ubah 652 Nilai 0 Tidak Valid → NaN → Imputasi Median Training** (`Glucose=117`, `BloodPressure=72`, `SkinThickness=29`, `Insulin=126`, `BMI=32,4`).
3. **Capping Outlier Metode IQR** (batas dihitung sebelum imputasi agar sebaran *Insulin* tetap utuh).
4. **Standardisasi Z-Score (`StandardScaler`)** berdasarkan *mean* & *std* data training.
5. **Random Oversampling** khusus pada data training (537 → 700 baris, seimbang 350 : 350).
## 4. Ringkasan 4 Eksperimen BPNN + Baseline (Data Testing)
| Model | Arsitektur | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|---|
| **Model 1 (Terbaik)** | `8 → 8 → 1` (Sigmoid, SGD) | **79,31%** | 70,73% | **70,73%** | **0,7073** | 0,8585 |
| Model 2 | `8 → 16 → 8 → 1` (ReLU, Adam) | 69,83% | 59,38% | 46,34% | 0,5205 | 0,7548 |
| Model 3 | `8 → 32 → 16 → 8 → 1` (ReLU, Adam) | 72,41% | 62,16% | 56,10% | 0,5897 | 0,7659 |
| Model 4 (NumPy Manual) | `8 → 16 → 8 → 1` (ReLU, MBGD) | 75,86% | 67,57% | 60,98% | 0,6410 | 0,8407 |
| Logistic Regression | Linear Baseline | 79,31% | 71,79% | 68,29% | 0,7000 | 0,8628 |

**Kenapa Model 1 menang?** Karena dataset hanya 768 baris; jaringan besar (Model 2 & 3 dengan 289–961 parameter) mengalami *overfitting*, sedangkan Model 1 (81 parameter) paling stabil di 5 *seed* acak.
## 5. Daftar File Penting
- `diabetes.csv` : Data mentah asli.
- `data/diabetes_clean.csv` : Data bersih 768 baris dalam satuan asli.
- `01_eda_preprocessing.py` & `src/preprocessing.py` : Kode pembersihan data & grafik EDA.
- `02_modeling.py` & `src/bpnn_numpy.py` : Kode eksperimen BPNN & BPNN manual NumPy.
- `app.py` & `run_app.bat` : Aplikasi web prediksi Streamlit.
- `Laporan_Project_3_Data_Sains_Diabetes_BPNN.docx` : Laporan resmi BAB I – BAB V.
- `Dokumentasi_Hasil_Pengujian_Project_3.docx` : Dokumen bukti pengujian model & aplikasi.
