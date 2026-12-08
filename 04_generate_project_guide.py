"""
Pembuat Dokumen Penjelasan Lengkap Data & Projek (Panduan Belajar & Presentasi Kelompok)
Output:
  - Penjelasan_Lengkap_Data_dan_Projek_Diabetes_BPNN.docx
  - Penjelasan_Lengkap_Data_dan_Projek.md
Jalankan: .venv\\Scripts\\python.exe 04_generate_project_guide.py
"""
from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls
from docx.shared import Cm, Pt, RGBColor

BASE_DIR = Path(__file__).resolve().parent
NAVY = RGBColor(15, 76, 129)
DARK = RGBColor(20, 24, 31)


def set_cell_shading(cell, hex_color: str):
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def add_heading_box(doc: Document, title: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(title)
    r.bold = True
    r.font.name = "Calibri"
    r.font.size = Pt(14)
    r.font.color.rgb = NAVY


def add_subheading(doc: Document, title: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(9)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(title)
    r.bold = True
    r.font.name = "Calibri"
    r.font.size = Pt(11.5)
    r.font.color.rgb = RGBColor(27, 108, 168)


def add_p(doc: Document, text: str, bold_prefix: str = ""):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.line_spacing = 1.3
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.bold = True
        rb.font.name = "Calibri"
        rb.font.size = Pt(11)
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(11)
    return p


def add_b(doc: Document, text: str, bold_prefix: str = ""):
    p = doc.add_paragraph(style="List Bullet")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.25
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.bold = True
        rb.font.name = "Calibri"
        rb.font.size = Pt(11)
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(11)
    return p


def add_table(doc: Document, headers: list[str], rows: list[list[str]], font_pt: float = 9.5):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    for j, h in enumerate(headers):
        c = table.rows[0].cells[j]
        c.text = ""
        set_cell_shading(c, "0F4C81")
        c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(h)
        r.bold = True
        r.font.name = "Calibri"
        r.font.size = Pt(font_pt)
        r.font.color.rgb = RGBColor(255, 255, 255)

    for i, row in enumerate(rows):
        bg = "F8FAFC" if i % 2 == 1 else "FFFFFF"
        for j, val in enumerate(row):
            c = table.rows[i + 1].cells[j]
            c.text = ""
            set_cell_shading(c, bg)
            c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = c.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if len(str(val)) > 20 or j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(str(val))
            r.font.name = "Calibri"
            r.font.size = Pt(font_pt)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)


def build_guide():
    doc = Document()
    for s in doc.sections:
        s.top_margin = Cm(2.3)
        s.bottom_margin = Cm(2.3)
        s.left_margin = Cm(2.5)
        s.right_margin = Cm(2.3)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)
    normal.font.color.rgb = DARK

    # Judul Utama
    tp = doc.add_paragraph()
    tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    tp.paragraph_format.space_after = Pt(12)
    r1 = tp.add_run("PANDUAN & PENJELASAN LENGKAP DATA DAN PROJEK\n")
    r1.bold = True
    r1.font.name = "Calibri"
    r1.font.size = Pt(16)
    r1.font.color.rgb = NAVY
    r2 = tp.add_run(
        "Tugas Project 3 Mata Kuliah Data Sains:\n"
        "Aplikasi Klasifikasi Risiko Diabetes Mellitus Menggunakan Backpropagation Neural Network (BPNN)"
    )
    r2.bold = True
    r2.font.name = "Calibri"
    r2.font.size = Pt(12)

    # 1. RINGKASAN INTI PROJEK
    add_heading_box(doc, "1. Ringkasan Inti Projek (Gambaran 1 Menit)")
    add_p(
        doc,
        "Projek ini membangun sistem berbasis Data Sains dan Jaringan Saraf Tiruan (Backpropagation Neural Network / BPNN) "
        "untuk membantu deteksi dini (skrining awal) apakah seorang pasien berisiko mengidap Diabetes Mellitus atau tidak "
        "berdasarkan 8 hasil pemeriksaan klinis dasar.",
    )
    add_b(doc, "Klasifikasi Biner (0 = Tidak Diabetes, 1 = Terindikasi Diabetes).", bold_prefix="Jenis Tugas: ")
    add_b(doc, "Pima Indians Diabetes Database dari NIDDK / UCI Machine Learning Repository / Kaggle (768 baris data pasien).", bold_prefix="Dataset: ")
    add_b(doc, "Backpropagation Neural Network (diuji 4 skenario konfigurasi, termasuk 1 kode BPNN manual dari nol memakai NumPy, ditambah pembanding Logistic Regression).", bold_prefix="Metode: ")
    add_b(doc, "Model 1 (Arsitektur 8 Input → 8 Hidden Neuron Sigmoid → 1 Output Sigmoid) dengan Akurasi Testing 79,31%, Recall 70,73%, F1-Score 0,7073, dan ROC-AUC 0,8585.", bold_prefix="Model Terbaik: ")
    add_b(doc, "Web App interaktif berbasis Streamlit (app.py) yang memiliki 4 menu tab dan bisa dijalankan cukup dengan klik dua kali run_app.bat.", bold_prefix="Aplikasi: ")

    # 2. PENJELASAN LENGKAP DATASET & 8 FITUR
    add_heading_box(doc, "2. Penjelasan Lengkap Dataset & Makna Ke-8 Fitur")
    add_subheading(doc, "A. Identitas Dataset")
    add_p(
        doc,
        "Dataset berasal dari penelitian longitudinal National Institute of Diabetes and Digestive and Kidney Diseases (NIDDK) "
        "terhadap pasien perempuan keturunan suku Pima Indian di Arizona berusia minimal 21 tahun (dipublikasikan oleh Smith et al., 1988). "
        "Dari total 768 pasien, terdapat 500 orang Tidak Diabetes (65,10%) dan 268 orang Diabetes (34,90%).",
    )

    add_subheading(doc, "B. Arti Medis, Statistik Rata-rata, dan Referensi Ilmiah Tiap Fitur")
    feat_rows = [
        [
            "1. Pregnancies",
            "kali",
            "Jumlah kehamilan yang pernah dialami pasien.",
            "Non-DM: 3,30 | DM: 4,87 (r = 0,222)",
            "Kehamilan memicu resistensi insulin & risiko diabetes gestasional → meningkatkan risiko DM Tipe 2 (ADA, 2024; Bellamy et al., 2009).",
        ],
        [
            "2. Glucose",
            "mg/dL",
            "Kadar gula darah plasma 2 jam setelah minum larutan glukosa (tes OGTT).",
            "Non-DM: 110,64 | DM: 142,32 (r = 0,495 — tertinggi)",
            "Indikator diagnostik utama diabetes menurut standar resmi WHO (2019) dan ADA (2024).",
        ],
        [
            "3. BloodPressure",
            "mm Hg",
            "Tekanan darah diastolik (angka bawah saat jantung relaksasi).",
            "Non-DM: 70,88 | DM: 75,32 (r = 0,171)",
            "Hipertensi dan resistensi insulin saling terkait dalam sindrom metabolik (Ferrannini & Cushman, 2012).",
        ],
        [
            "4. SkinThickness",
            "mm",
            "Ketebalan lipatan kulit lengan atas belakang (triseps).",
            "Non-DM: 27,24 | DM: 33,00 (r = 0,259)",
            "Mengukur cadangan lemak bawah kulit; lemak berlebih menurunkan sensitivitas insulin (Smith et al., 1988).",
        ],
        [
            "5. Insulin",
            "mu U/ml",
            "Kadar hormon insulin serum 2 jam setelah beban glukosa.",
            "Non-DM: 130,29 | DM: 206,85 (r = 0,303)",
            "Menunjukkan fungsi sel beta pankreas & kompensasi resistensi insulin (Kahn, 2003).",
        ],
        [
            "6. BMI",
            "kg/m²",
            "Indeks Massa Tubuh = berat (kg) / tinggi (m)².",
            "Non-DM: 30,86 | DM: 35,41 (r = 0,314 — tertinggi ke-2)",
            "Obesitas adalah pemicu utama resistensi insulin pada DM Tipe 2 (WHO; Knowler et al., 1991).",
        ],
        [
            "7. DiabetesPedigreeFunction",
            "skor",
            "Skor kuantitatif riwayat diabetes di silsilah keluarga biologis.",
            "Non-DM: 0,43 | DM: 0,55 (r = 0,174)",
            "Mengukur besarnya faktor keturunan/genetik diabetes (dirumuskan Smith et al., 1988).",
        ],
        [
            "8. Age",
            "tahun",
            "Usia pasien (rentang di data: 21 – 81 tahun).",
            "Non-DM: 31,19 | DM: 37,07 (r = 0,238)",
            "Bertambahnya usia menurunkan fungsi pankreas & sensitivitas reseptor insulin (ADA, 2024).",
        ],
        [
            "Target: Outcome",
            "0 / 1",
            "Status diagnosis diabetes dalam 5 tahun pengamatan.",
            "0 = 500 data (65,1%) | 1 = 268 data (34,9%)",
            "Label output yang diprediksi model (kriteria diagnostik WHO).",
        ],
    ]
    add_table(
        doc,
        ["Variabel", "Satuan", "Penjelasan Sederhana", "Rata-rata per Kelas & Korelasi", "Alasan & Referensi Ilmiah"],
        feat_rows,
        font_pt=8.8,
    )

    add_subheading(doc, "C. Perbedaan 3 Versi File Data di Folder Projek")
    data_files = [
        ["diabetes.csv", "768 baris", "Data mentah asli (belum diubah sama sekali, masih ada angka 0 pada Insulin, BMI, dll.)."],
        ["data/diabetes_clean.csv", "768 baris", "Data bersih dalam satuan asli (angka 0 tidak valid sudah diisi median, outlier sudah dipotong IQR, ditambah penanda kolom Subset). Mudah dibaca manusia & untuk lampiran laporan."],
        ["data/processed/*.csv", "700 train, 115 val, 116 test", "Data siap masuk ke Neural Network (sudah dinormalisasi menjadi angka Z-score sekitar -2 s.d. +3, dan data training sudah di-oversampling agar seimbang)."],
    ]
    add_table(doc, ["Nama File", "Ukuran", "Isi & Kegunaan"], data_files)

    # 3. PENJELASAN TAHAPAN PREPROCESSING
    add_heading_box(doc, "3. Penjelasan Tahapan Data Preprocessing (Mengapa & Bagaimana)")
    add_b(
        doc,
        "Setelah dicek, tidak ada sel kosong (NaN) dan tidak ada baris kembar (0 duplikat). Namun, ada 652 angka 0 "
        "tersembunyi pada kolom medis yang tidak mungkin nol pada manusia hidup: Insulin (374 baris / 48,7%), "
        "SkinThickness (227 baris / 29,6%), BloodPressure (35 baris), BMI (11 baris), dan Glucose (5 baris). "
        "Kalau barisnya dihapus, separuh dataset hilang! Maka angka 0 diubah menjadi NaN lalu diisi dengan nilai "
        "MEDIAN data training (Glucose=117, BloodPressure=72, SkinThickness=29, Insulin=126, BMI=32,4). Dipilih median "
        "(bukan rata-rata/mean) karena median tidak rusak oleh angka ekstrem.",
        bold_prefix="Langkah 1 — Pembersihan & Imputasi Nilai 0 (Missing Value): ",
    )
    add_b(
        doc,
        "Data dibagi lebih dulu secara Stratified menjadi 70% Training (537 baris), 15% Validation (115 baris), dan "
        "15% Testing (116 baris). Semua rumus median, batas outlier, dan rata-rata normalisasi dihitung HANYA dari "
        "data Training supaya model tidak 'menyontek' data ujian (mencegah data leakage).",
        bold_prefix="Langkah 2 — Pembagian Data (70% : 15% : 15%) Bebas Data Leakage: ",
    )
    add_b(
        doc,
        "Terdapat 92 nilai ekstrem (misalnya Insulin sampai 846). Nilai ekstrem ini tidak dibuang, melainkan dipotong "
        "(capping/winsorizing) ke batas wajar [Q1 - 1,5×IQR, Q3 + 1,5×IQR]. Penting: batas IQR dihitung sebelum "
        "imputasi median agar rentang fitur Insulin tidak menyempit secara palsu.",
        bold_prefix="Langkah 3 — Penanganan Outlier dengan Capping IQR: ",
    )
    add_b(
        doc,
        "Skala tiap fitur sangat jauh berbeda (DPF sekitar 0,4 sedangkan Glukosa/Insulin ratusan). Dengan StandardScaler "
        "(z = (x - mean) / std), semua 8 fitur disetarakan ke rata-rata 0 dan simpangan baku 1 agar bobot BPNN belajar secara adil.",
        bold_prefix="Langkah 4 — Standardisasi Z-Score (StandardScaler): ",
    )
    add_b(
        doc,
        "Di data asli, jumlah orang sehat (65,1%) hampir dua kali lipat penderita diabetes (34,9%). Agar model tidak "
        "condong menebak 'sehat' terus, kelas Diabetes di data Training digandakan secara acak (Random Oversampling) "
        "dari 187 menjadi 350 sehingga seimbang 350 : 350 (total 700 data latih). Data Validation dan Testing tetap murni.",
        bold_prefix="Langkah 5 — Penyeimbangan Kelas (Random Oversampling di Training): ",
    )

    # 4. PENJELASAN METODE BPNN
    add_heading_box(doc, "4. Cara Kerja Backpropagation Neural Network (BPNN) di Projek Ini")
    add_p(
        doc,
        "Backpropagation melatih jaringan saraf tiruan melalui perulangan (epoch) yang terdiri dari 4 tahap:",
    )
    add_b(doc, "8 nilai Z-score pasien masuk ke Input Layer, dikalikan bobot W dan ditambah bias b menuju Hidden Layer, lalu dilewatkan ke fungsi aktivasi (Sigmoid / ReLU) hingga menghasilkan 1 nilai probabilitas ŷ (0 sampai 1) di Output Layer Sigmoid. Jika ŷ ≥ 0,5 maka diprediksi Diabetes (1), jika < 0,5 diprediksi Tidak Diabetes (0).", bold_prefix="1. Forward Propagation (Maju): ")
    add_b(doc, "Menghitung seberapa meleset prediksi ŷ dibanding kunci jawaban asli y memakai rumus Binary Cross-Entropy Loss.", bold_prefix="2. Hitung Error (Loss): ")
    add_b(doc, "Selisih error (ŷ - y) dirambatkan mundur dari Output Layer kembali ke Hidden Layer menggunakan aturan rantai turunan (chain rule) untuk mengetahui bobot mana yang paling bertanggung jawab atas kesalahan tersebut.", bold_prefix="3. Backward Propagation (Mundur): ")
    add_b(doc, "Bobot dan bias dikoreksi sedikit demi sedikit sebesar Learning Rate (W_baru = W_lama - lr × gradien) pada setiap kelompok 16 data (batch_size = 16).", bold_prefix="4. Update Bobot: ")
    add_p(
        doc,
        "Catatan Penting Kode: Di projek ini ada DUA implementasi BPNN—yaitu pustaka industri scikit-learn (MLPClassifier) "
        "pada 02_modeling.py DAN kode manual dari nol memakai matriks NumPy di src/bpnn_numpy.py (fungsi _forward, _backward, _update) "
        "agar kalian bisa menunjukkan rumus aslinya jika ditanya dosen.",
        bold_prefix="",
    )

    # 5. PENJELASAN HASIL EKSPERIMEN & MODEL TERBAIK
    add_heading_box(doc, "5. Hasil 4 Eksperimen Model & Mengapa Model 1 Menjadi Pemenang")
    exp_summary = [
        ["Model 1 (TERBAIK)", "8 → 8 → 1 (81 param)", "Sigmoid + SGD (LR 0,01, 100 ep)", "0,6650 ± 0,0140", "79,31%", "70,73%", "0,7073", "0,8585"],
        ["Model 2", "8 → 16 → 8 → 1 (289 param)", "ReLU + Adam (LR 0,01, 100 ep)", "0,6172 ± 0,0713", "69,83%", "46,34%", "0,5205", "0,7548"],
        ["Model 3", "8 → 32 → 16 → 8 → 1 (961 param)", "ReLU + Adam (LR 0,001, 200 ep)", "0,6056 ± 0,0410", "72,41%", "56,10%", "0,5897", "0,7659"],
        ["Model 4 (NumPy Manual)", "8 → 16 → 8 → 1 (289 param)", "ReLU + Mini-batch GD (200 ep)", "0,6546 ± 0,0340", "75,86%", "60,98%", "0,6410", "0,8407"],
        ["Logistic Regression", "Linear 8 → 1 (9 param)", "Pembanding Non-NN", "-", "79,31%", "68,29%", "0,7000", "0,8628"],
    ]
    add_table(
        doc,
        ["Model", "Arsitektur", " Pengaturan", "F1 Val (5 Seed)", "Acc Test", "Recall Test", "F1 Test", "AUC Test"],
        exp_summary,
        font_pt=8.8,
    )

    add_subheading(doc, "Mengapa Jaringan Sederhana (Model 1) Mengalahkan Jaringan Dalam (Model 2 & 3)?")
    add_p(
        doc,
        "Karena jumlah data hanya 768 baris! Model 2 (289 parameter) dan Model 3 (961 parameter) terlalu besar untuk dataset "
        "sekecil ini, sehingga bukannya memahami pola umum, jaringan malah 'menghafal' data training sampai akurasi training-nya "
        "98%–100%, tetapi saat diberi data baru (validation/testing) nilainya anjlok. Fenomena ini disebut OVERFITTING (terlihat jelas "
        "di grafik 09_kurva_training.png di mana garis oranye validation loss naik tajam). Sebaliknya, Model 1 hanya punya 81 parameter "
        "sehingga pas, stabil di 5 percobaan seed acak, dan meraih hasil terbaik di data testing.",
    )

    add_subheading(doc, "Cara Membaca Confusion Matrix Model 1 di Data Testing (Total 116 Pasien Uji)")
    add_b(doc, "63 pasien yang memang sehat berhasil ditebak Tidak Diabetes dengan tepat (Spesifisitas 84%).", bold_prefix="True Negative (TN = 63): ")
    add_b(doc, "29 dari 41 pasien penderita diabetes berhasil terdeteksi positif Diabetes (Recall / Sensitivitas 70,73%).", bold_prefix="True Positive (TP = 29): ")
    add_b(doc, "12 pasien sehat terprediksi berisiko diabetes (alarm palsu, pada skrining klinis masih aman karena pasien hanya diminta cek lab lanjutan).", bold_prefix="False Positive (FP = 12): ")
    add_b(doc, "12 pasien diabetes gejala awal yang belum tertangkap model (jauh lebih sedikit dibanding jurnal pembanding Syahputra & Harahap 2025 yang memiliki 23 False Negative / Recall hanya 58,18%).", bold_prefix="False Negative (FN = 12): ")

    # 6. PETA SELURUH FILE DI FOLDER PROJEK
    add_heading_box(doc, "6. Fungsi Setiap File & Folder di Dalam Projek")
    file_rows = [
        ["diabetes.csv", "Dataset asli Pima Indians Diabetes (768 baris, 8 fitur + Outcome)."],
        ["data/diabetes_clean.csv", "Dataset bersih 768 baris dalam nilai klinis asli (untuk lampiran laporan)."],
        ["data/processed/", "Tiga file CSV (train, val, test) hasil standardisasi Z-score siap latih."],
        ["src/preprocessing.py", "Kode class DiabetesPreprocessor (imputasi median + capping IQR + StandardScaler + oversampling)."],
        ["src/bpnn_numpy.py", "Kode algoritma Backpropagation manual dari nol memakai NumPy."],
        ["01_eda_preprocessing.py", "Program Tahap 1: mengecek data, membersihkan data, dan menghasilkan grafik EDA 01–08."],
        ["02_modeling.py", "Program Tahap 2: melatih 4 model BPNN × 5 seed + Logistic Regression, memilih pemenang, dan menyimpan model."],
        ["models/best_model.joblib", "File model terbaik (Model 1) + preprocessor yang sudah dilatih, dipakai langsung oleh aplikasi."],
        ["app.py & run_app.bat", "Aplikasi web prediksi berbasis Streamlit + tombol klik dua kali untuk menjalankannya di Windows."],
        ["outputs/figures/ & tables/", "16 grafik PNG resolusi tinggi dan 16 tabel CSV hasil seluruh perhitungan."],
        ["outputs/screenshots/", "4 tangkapan layar asli tampilan aplikasi saat dijalankan."],
        ["Laporan_Project_3_...docx", "Dokumen Laporan Resmi lengkap BAB I – BAB V + Daftar Pustaka."],
        ["Dokumentasi_Hasil_...docx", "Dokumen Produk Akhir #6 berisi bukti pengujian preprocessing, model, dan black-box aplikasi."],
    ]
    add_table(doc, ["Nama File / Folder", "Fungsi & Penjelasan"], file_rows)

    # 7. CONTEKAN TANYA JAWAB PRESENTASI DOSEN
    add_heading_box(doc, "7. Kemungkinan Pertanyaan Dosen Saat Presentasi & Kunci Jawabannya")
    qa_list = [
        (
            "Q1: Kenapa fitur X (misal SkinThickness atau DPF) dipakai? Jangan cuma bilang karena berpengaruh!",
            "Seluruh 8 fitur punya landasan medis: Glucose & Insulin mengukur langsung regulasi gula darah & fungsi pankreas (WHO, 2019; Kahn, 2003); BMI & SkinThickness mengukur jaringan lemak pemicu resistensi insulin (Knowler et al., 1991; Smith et al., 1988); BloodPressure terkait sindrom metabolik (Ferrannini & Cushman, 2012); Pregnancies terkait riwayat resistensi insulin kehamilan (ADA, 2024); DPF mengukur faktor genetik keluarga (Smith et al., 1988); dan Age mengukur penurunan fungsi pankreas karena usia (ADA, 2024).",
        ),
        (
            "Q2: Kenapa angka 0 pada Insulin dan Glucose diubah, sedangkan angka 0 pada Pregnancies dibiarkan?",
            "Karena secara medis perempuan yang belum pernah hamil memang memiliki Pregnancies = 0 (valid). Sebaliknya, manusia hidup tidak mungkin memiliki kadar gula darah 0, tekanan darah 0, tebal kulit 0, atau BMI 0—angka 0 di lima kolom itu adalah kode data kosong (missing value) saat pencatatan medis.",
        ),
        (
            "Q3: Kenapa missing value diisi pakai Median, bukan Mean (rata-rata)? Dan kenapa dihitung dari data Training saja?",
            "Distribusi fitur medis seperti Insulin sangat miring (skewed) dan punya outlier tinggi sampai 846, sehingga Mean akan tertarik menjadi tidak wajar, sedangkan Median jauh lebih stabil. Median wajib dihitung dari data Training saja supaya informasi dari data Testing tidak bocor ke proses latihan (mencegah data leakage).",
        ),
        (
            "Q4: Kenapa metrik utama memilih model terbaik memakai F1-Score, bukan Accuracy saja?",
            "Karena distribusi kelas dataset timpang (65,1% sehat vs 34,9% diabetes). Kalau hanya mengejar Accuracy, model yang malas menebak 'sehat' terus pun bisa terlihat cukup tinggi akurasinya padahal gagal mendeteksi orang sakit. F1-Score menyeimbangkan Precision dan Recall pada kelas positif diabetes.",
        ),
        (
            "Q5: Kenapa Model 1 (1 hidden layer, 8 neuron) justru menang lawan Model 3 (3 hidden layer, 32-16-8 neuron)?",
            "Karena dataset berukuran 768 baris tergolong kecil-menengah. Model 3 memiliki 961 parameter bobot sehingga terlalu kompleks dan mengalami overfitting (menghafal data training hingga ~100%, tapi loss validasinya melonjak). Model 1 hanya memiliki 81 parameter sehingga generalisasinya ke data baru paling stabil.",
        ),
        (
            "Q6: Bagaimana kalau saat demo aplikasi ada pasien yang belum tes laboratorium Insulin?",
            "Pengguna cukup membiarkan input Insulin bernilai 0 di aplikasi. Aplikasi otomatis mendeteksi nilai 0 tersebut sebagai data belum diukur, menampilkan notifikasi, dan mengisinya dengan median data training sebelum diproses oleh jaringan BPNN.",
        ),
    ]
    for q, a in qa_list:
        add_subheading(doc, q)
        add_p(doc, a, bold_prefix="Jawaban: ")

    docx_path = BASE_DIR / "Penjelasan_Lengkap_Data_dan_Projek_Diabetes_BPNN.docx"
    doc.save(docx_path)

    # Buat juga versi Markdown (.md) yang ringkas dan mudah dibaca di teks editor
    md_lines = [
        "# Panduan & Penjelasan Lengkap Data dan Projek (Diabetes - BPNN)\n",
        "Dokumen ini merangkum penjelasan seluruh data, tahapan *preprocessing*, cara kerja *Backpropagation*, hasil eksperimen, fungsi tiap file, serta kunci tanya-jawab presentasi.\n",
        "*(Versi lengkap dengan tabel terformat juga tersedia di file Word `Penjelasan_Lengkap_Data_dan_Projek_Diabetes_BPNN.docx`)*.\n",
        "## 1. Inti Projek\n",
        "- **Tujuan:** Klasifikasi biner risiko Diabetes Mellitus (`0` = Tidak Diabetes, `1` = Terindikasi Diabetes) menggunakan **Backpropagation Neural Network (BPNN)**.\n",
        "- **Dataset:** *Pima Indians Diabetes Database* (NIDDK / UCI / Kaggle) — **768 pasien**, **8 fitur klinis**, **1 target (`Outcome`)** (500 kelas 0 [65,1%] & 268 kelas 1 [34,9%]).\n",
        "- **Model Terbaik:** **Model 1 (`8 → 8 → 1`, Sigmoid, SGD, LR=0,01, Epoch=100, Batch=16, 81 parameter)**.\n",
        "- **Hasil Data Testing (n = 116):** **Accuracy 79,31%**, **Precision 70,73%**, **Recall 70,73%**, **F1-Score 0,7073**, **ROC-AUC 0,8585** (Confusion Matrix: `TN=63, FP=12, FN=12, TP=29`).\n",
        "## 2. Makna 8 Fitur & Referensi Ilmiahnya\n",
        "1. **Pregnancies** (kali): Jumlah kehamilan — memicu resistensi insulin gestasional *(ADA, 2024; Bellamy et al., 2009)*.\n",
        "2. **Glucose** (mg/dL): Glukosa plasma 2 jam OGTT — indikator utama hiperglikemia, korelasi tertinggi `r = 0,495` *(WHO, 2019; ADA, 2024)*.\n",
        "3. **BloodPressure** (mm Hg): Tekanan darah diastolik — terkait sindrom metabolik *(Ferrannini & Cushman, 2012)*.\n",
        "4. **SkinThickness** (mm): Tebal lipatan kulit triseps — cadangan lemak subkutan pemicu resistensi insulin *(Smith et al., 1988)*.\n",
        "5. **Insulin** (mu U/ml): Insulin serum 2 jam — indikator respons sel beta pankreas *(Kahn, 2003)*.\n",
        "6. **BMI** (kg/m²): Indeks massa tubuh — faktor obesitas, korelasi tertinggi ke-2 `r = 0,314` *(WHO; Knowler et al., 1991)*.\n",
        "7. **DiabetesPedigreeFunction** (skor): Skor riwayat genetik keluarga *(Smith et al., 1988)*.\n",
        "8. **Age** (tahun): Usia pasien — penurunan fungsi sel beta seiring penuaan *(ADA, 2024)*.\n",
        "## 3. Urutan Preprocessing (Bebas Data Leakage)\n",
        "1. **Split Stratified 70:15:15** → Training 537 baris, Validation 115 baris, Testing 116 baris.\n",
        "2. **Ubah 652 Nilai 0 Tidak Valid → NaN → Imputasi Median Training** (`Glucose=117`, `BloodPressure=72`, `SkinThickness=29`, `Insulin=126`, `BMI=32,4`).\n",
        "3. **Capping Outlier Metode IQR** (batas dihitung sebelum imputasi agar sebaran *Insulin* tetap utuh).\n",
        "4. **Standardisasi Z-Score (`StandardScaler`)** berdasarkan *mean* & *std* data training.\n",
        "5. **Random Oversampling** khusus pada data training (537 → 700 baris, seimbang 350 : 350).\n",
        "## 4. Ringkasan 4 Eksperimen BPNN + Baseline (Data Testing)\n",
        "| Model | Arsitektur | Accuracy | Precision | Recall | F1-Score | ROC-AUC |\n",
        "|---|---|---|---|---|---|---|\n",
        "| **Model 1 (Terbaik)** | `8 → 8 → 1` (Sigmoid, SGD) | **79,31%** | 70,73% | **70,73%** | **0,7073** | 0,8585 |\n",
        "| Model 2 | `8 → 16 → 8 → 1` (ReLU, Adam) | 69,83% | 59,38% | 46,34% | 0,5205 | 0,7548 |\n",
        "| Model 3 | `8 → 32 → 16 → 8 → 1` (ReLU, Adam) | 72,41% | 62,16% | 56,10% | 0,5897 | 0,7659 |\n",
        "| Model 4 (NumPy Manual) | `8 → 16 → 8 → 1` (ReLU, MBGD) | 75,86% | 67,57% | 60,98% | 0,6410 | 0,8407 |\n",
        "| Logistic Regression | Linear Baseline | 79,31% | 71,79% | 68,29% | 0,7000 | 0,8628 |\n\n",
        "**Kenapa Model 1 menang?** Karena dataset hanya 768 baris; jaringan besar (Model 2 & 3 dengan 289–961 parameter) mengalami *overfitting*, sedangkan Model 1 (81 parameter) paling stabil di 5 *seed* acak.\n",
        "## 5. Daftar File Penting\n",
        "- `diabetes.csv` : Data mentah asli.\n",
        "- `data/diabetes_clean.csv` : Data bersih 768 baris dalam satuan asli.\n",
        "- `01_eda_preprocessing.py` & `src/preprocessing.py` : Kode pembersihan data & grafik EDA.\n",
        "- `02_modeling.py` & `src/bpnn_numpy.py` : Kode eksperimen BPNN & BPNN manual NumPy.\n",
        "- `app.py` & `run_app.bat` : Aplikasi web prediksi Streamlit.\n",
        "- `Laporan_Project_3_Data_Sains_Diabetes_BPNN.docx` : Laporan resmi BAB I – BAB V.\n",
        "- `Dokumentasi_Hasil_Pengujian_Project_3.docx` : Dokumen bukti pengujian model & aplikasi.\n",
    ]
    md_path = BASE_DIR / "Penjelasan_Lengkap_Data_dan_Projek.md"
    md_path.write_text("".join(md_lines), encoding="utf-8")
    print(f"Berhasil dibuat:\n  1) {docx_path}\n  2) {md_path}")


if __name__ == "__main__":
    build_guide()
