# Tugas Project 3 — Mata Kuliah Data Sains
## Pengembangan Aplikasi Klasifikasi Risiko Diabetes Mellitus Menggunakan Backpropagation Neural Network (BPNN)

Folder ini berisi seluruh luaran (**Produk Akhir**) Tugas Project 3 Mata Kuliah Data Sains menggunakan **Pima Indians Diabetes Database (NIDDK / UCI / Kaggle)**.

---

## Daftar Produk Akhir & Lokasi Berkas

| No | Produk Akhir (Sesuai Panduan) | Nama Berkas / Folder |
|---|---|---|
| 1 | **Dataset** | `diabetes.csv` (asli, 768 baris), `data/diabetes_clean.csv` (hasil cleaning nilai asli), `data/processed/*.csv` (data siap latih Z-score) |
| 2 | **Source Code / Program** | `01_eda_preprocessing.py`, `02_modeling.py`, `03_generate_report.py`, `src/preprocessing.py`, `src/bpnn_numpy.py`, `models/best_model.joblib` |
| 3 | **Aplikasi yang Dapat Dijalankan** | `web_app.py`, `web/index.html`, `run_app.bat` (Web App Custom Starlette + Tailwind + Chart.js), serta `app.py` (opsi Streamlit) |
| 4 | **Laporan Project (BAB I – BAB V)** | `Laporan_Project_3_Data_Sains_Diabetes_BPNN.docx` |
| 5 | **Slide Presentasi** | `Presentasi_Project_3_Diabetes_BPNN.pptx` |
| 6 | **Dokumentasi Hasil Pengujian** | `Dokumentasi_Hasil_Pengujian_Project_3.docx`, `outputs/figures/*.png`, `outputs/tables/*.csv`, `outputs/screenshots/*.png` |

---

## Cara Menjalankan Aplikasi

### Opsi 1: Klik Dua Kali (Windows)
Klik dua kali berkas **`run_app.bat`**. Server web custom akan aktif dan peramban otomatis membuka `http://localhost:8501`.

### Opsi 2: Melalui Terminal / PowerShell (Web App Utama)
```powershell
.\.venv\Scripts\python.exe web_app.py
```
Lalu buka `http://localhost:8501` di browser.

### Opsi 3: Versi Streamlit (Alternatif)
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

---

## Cara Menjalankan Ulang Pipeline Kode (Opsional)
Apabila ingin menjalankan ulang seluruh proses dari awal:
```powershell
# 1. EDA dan Preprocessing
.\.venv\Scripts\python.exe 01_eda_preprocessing.py

# 2. Pelatihan & Evaluasi 4 Eksperimen BPNN + Baseline
.\.venv\Scripts\python.exe 02_modeling.py

# 3. Pembuatan Dokumen Laporan & Dokumentasi Pengujian (.docx)
.\.venv\Scripts\python.exe 03_generate_report.py
```

---

## Ringkasan Model Terbaik
- **Model Terpilih:** Model 1 (`scikit-learn MLPClassifier` — Backpropagation Neural Network)
- **Arsitektur:** `8 Input → 8 Hidden Neuron (Sigmoid) → 1 Output Neuron (Sigmoid)` (81 parameter)
- **Parameter Pelatihan:** Optimizer SGD, Learning Rate `0,01`, Epoch `100`, Batch Size `16`, Loss `Binary Cross-Entropy`
- **Hasil Pengujian (Data Testing, n = 116):**
  - **Accuracy:** `79,31%`
  - **Precision:** `70,73%`
  - **Recall:** `70,73%`
  - **F1-Score:** `0,7073`
  - **ROC-AUC:** `0,8585`
