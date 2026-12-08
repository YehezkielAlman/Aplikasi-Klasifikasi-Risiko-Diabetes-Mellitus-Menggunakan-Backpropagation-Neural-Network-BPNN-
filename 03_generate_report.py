"""
TAHAP 5 - Pembuatan Diagram Metodologi, Laporan Project Lengkap (BAB I - BAB V + Daftar Pustaka),
          dan Dokumentasi Hasil Pengujian (.docx)
Jalankan: .venv\\Scripts\\python.exe 03_generate_report.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor

BASE_DIR = Path(__file__).resolve().parent
FIG_DIR = BASE_DIR / "outputs" / "figures"
TAB_DIR = BASE_DIR / "outputs" / "tables"
SCR_DIR = BASE_DIR / "outputs" / "screenshots"


# ===========================================================================
# 1. Buat diagram visual Arsitektur BPNN & Alur Tahapan Penelitian
# ===========================================================================
def create_bpnn_architecture_diagram():
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    input_labels = [
        "x1: Pregnancies",
        "x2: Glucose",
        "x3: BloodPressure",
        "x4: SkinThickness",
        "x5: Insulin",
        "x6: BMI",
        "x7: DPF",
        "x8: Age",
    ]
    x_in, x_hid, x_out = 2.1, 5.5, 8.3
    y_in = np.linspace(8.7, 1.3, 8)
    y_hid = np.linspace(8.7, 1.3, 8)
    y_out = [5.0]

    # Garis bobot W[1] dan W[2]
    for yi in y_in:
        for yh in y_hid:
            ax.plot([x_in + 0.28, x_hid - 0.28], [yi, yh], color="#94a3b8", lw=0.55, alpha=0.55, zorder=1)
    for yh in y_hid:
        ax.plot([x_hid + 0.28, x_out - 0.32], [yh, y_out[0]], color="#64748b", lw=1.0, alpha=0.75, zorder=1)

    # Node Input Layer
    for idx, yi in enumerate(y_in):
        c = plt.Circle((x_in, yi), 0.26, facecolor="#dbeafe", edgecolor="#1d4ed8", lw=1.6, zorder=3)
        ax.add_patch(c)
        ax.text(x_in, yi, f"I{idx+1}", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#1e3a8a")
        ax.text(x_in - 0.42, yi, input_labels[idx], ha="right", va="center", fontsize=8.5, color="#0f172a")

    # Node Hidden Layer
    for idx, yh in enumerate(y_hid):
        c = plt.Circle((x_hid, yh), 0.26, facecolor="#fef3c7", edgecolor="#d97706", lw=1.6, zorder=3)
        ax.add_patch(c)
        ax.text(x_hid, yh, f"H{idx+1}", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#92400e")

    # Node Output Layer
    c_out = plt.Circle((x_out, y_out[0]), 0.32, facecolor="#dcfce7", edgecolor="#15803d", lw=1.8, zorder=3)
    ax.add_patch(c_out)
    ax.text(x_out, y_out[0], "O1", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#14532d")
    ax.text(
        x_out + 0.45,
        y_out[0],
        "ŷ = P(Diabetes)\n≥ 0,5 → Kelas 1\n< 0,5 → Kelas 0",
        ha="left",
        va="center",
        fontsize=8.8,
        color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )

    # Judul kolom layer
    ax.text(x_in, 9.55, "Input Layer\n(8 Fitur Terstandardisasi)", ha="center", va="center", fontsize=10, fontweight="bold", color="#1e3a8a")
    ax.text(x_hid, 9.55, "Hidden Layer\n(8 Neuron, Aktivasi Sigmoid)", ha="center", va="center", fontsize=10, fontweight="bold", color="#92400e")
    ax.text(x_out, 9.55, "Output Layer\n(1 Neuron, Sigmoid)", ha="center", va="center", fontsize=10, fontweight="bold", color="#14532d")

    # Anotasi Forward & Backward
    ax.annotate(
        "Forward Propagation: z = W·a + b  →  a = σ(z)",
        xy=(6.9, 0.55),
        xytext=(3.1, 0.55),
        arrowprops=dict(arrowstyle="->", color="#0f4c81", lw=1.6),
        fontsize=8.8,
        fontweight="bold",
        color="#0f4c81",
        va="center",
    )
    ax.annotate(
        "Backward Propagation (Gradien Error ∂L/∂W)",
        xy=(3.1, 0.15),
        xytext=(6.9, 0.15),
        arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.6, ls="--"),
        fontsize=8.8,
        fontweight="bold",
        color="#b91c1c",
        va="center",
    )

    fig.suptitle("Arsitektur Model Terbaik BPNN (8 → 8 → 1, Total 81 Parameter)", fontsize=12, fontweight="bold", y=0.99)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "15_arsitektur_bpnn.png", dpi=180)
    plt.close(fig)


def create_research_flow_diagram():
    fig, ax = plt.subplots(figsize=(11, 2.8))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 3)
    ax.axis("off")

    steps = [
        ("1. Identifikasi\nMasalah", "#dbeafe", "#1d4ed8"),
        ("2. Pengumpulan\nData (NIDDK)", "#e0e7ff", "#4338ca"),
        ("3. Pemilihan Fitur\n& Referensi", "#ede9fe", "#6d28d9"),
        ("4. Data\nPreprocessing", "#fef3c7", "#b45309"),
        ("5. Pemodelan &\nEksperimen BPNN", "#fce7f3", "#be185d"),
        ("6. Evaluasi &\nAnalisis Model", "#dcfce7", "#15803d"),
        ("7. Implementasi\nAplikasi Web", "#ccfbf1", "#0f766e"),
    ]
    xs = np.linspace(1.0, 13.0, len(steps))
    for i, ((label, fc, ec), x) in enumerate(zip(steps, xs)):
        box = mpatches.FancyBboxPatch(
            (x - 0.82, 0.75),
            1.64,
            1.45,
            boxstyle="round,pad=0.12",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.6,
        )
        ax.add_patch(box)
        ax.text(x, 1.47, label, ha="center", va="center", fontsize=8.7, fontweight="bold", color="#0f172a")
        if i < len(steps) - 1:
            ax.annotate("", xy=(xs[i + 1] - 0.86, 1.47), xytext=(x + 0.86, 1.47), arrowprops=dict(arrowstyle="->", lw=1.6, color="#475569"))

    ax.set_title("Alur Tahapan Penelitian Data Sains", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "16_alur_penelitian.png", dpi=180)
    plt.close(fig)


# ===========================================================================
# 2. Helper pemformatan dokumen Word (.docx)
# ===========================================================================
NAVY = RGBColor(15, 76, 129)
DARK = RGBColor(20, 24, 31)
MUTED = RGBColor(90, 100, 115)


def setup_doc_styles(doc: Document):
    for s in doc.sections:
        s.top_margin = Cm(3.0)
        s.bottom_margin = Cm(3.0)
        s.left_margin = Cm(3.5)
        s.right_margin = Cm(3.0)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal.font.color.rgb = DARK
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY


def add_page_number_footer(doc: Document):
    for section in doc.sections:
        footer = section.footer
        p = footer.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run()
        run.font.name = "Times New Roman"
        run.font.size = Pt(10)
        fld_begin = OxmlElement("w:fldChar")
        fld_begin.set(qn("w:fldCharType"), "begin")
        instr = OxmlElement("w:instrText")
        instr.set(qn("xml:space"), "preserve")
        instr.text = "PAGE"
        fld_sep = OxmlElement("w:fldChar")
        fld_sep.set(qn("w:fldCharType"), "separate")
        fld_end = OxmlElement("w:fldChar")
        fld_end.set(qn("w:fldCharType"), "end")
        run._r.extend([fld_begin, instr, fld_sep, fld_end])


def add_chapter_title(doc: Document, bab: str, title: str, page_break: bool = True):
    if page_break:
        doc.add_page_break()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(14)
    p.paragraph_format.line_spacing = 1.3
    r1 = p.add_run(f"{bab}\n{title}")
    r1.bold = True
    r1.font.name = "Times New Roman"
    r1.font.size = Pt(14)
    r1.font.color.rgb = NAVY


def add_sub_heading(doc: Document, text: str):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(12)
    r.font.color.rgb = NAVY


def add_para(doc: Document, text: str, bold_prefix: str | None = None, indent: bool = True):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if indent:
        p.paragraph_format.first_line_indent = Cm(1.0)
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.bold = True
        rb.font.name = "Times New Roman"
        rb.font.size = Pt(12)
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(12)
    return p


def add_bullet(doc: Document, text: str, bold_prefix: str | None = None):
    p = doc.add_paragraph(style="List Bullet")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.35
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.bold = True
        rb.font.name = "Times New Roman"
        rb.font.size = Pt(12)
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(12)
    return p


def add_formula(doc: Document, formula_text: str):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run(formula_text)
    r.italic = True
    r.bold = True
    r.font.name = "Cambria Math"
    r.font.size = Pt(11.5)


def set_cell_shading(cell, hex_color: str):
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def add_styled_table(doc: Document, caption: str, headers: list[str], rows: list[list[str]], font_pt: float = 10.0):
    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp.paragraph_format.space_before = Pt(8)
    cp.paragraph_format.space_after = Pt(4)
    cp.paragraph_format.keep_with_next = True
    rc = cp.add_run(caption)
    rc.bold = True
    rc.font.name = "Times New Roman"
    rc.font.size = Pt(10.5)

    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    # Header
    hdr_cells = table.rows[0].cells
    for j, h in enumerate(headers):
        hdr_cells[j].text = ""
        set_cell_shading(hdr_cells[j], "0F4C81")
        hdr_cells[j].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = hdr_cells[j].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.line_spacing = 1.15
        r = p.add_run(str(h))
        r.bold = True
        r.font.name = "Times New Roman"
        r.font.size = Pt(font_pt)
        r.font.color.rgb = RGBColor(255, 255, 255)

    # Body
    for i, row in enumerate(rows):
        cells = table.rows[i + 1].cells
        bg = "F8FAFC" if i % 2 == 1 else "FFFFFF"
        for j, val in enumerate(row):
            cells[j].text = ""
            set_cell_shading(cells[j], bg)
            cells[j].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cells[j].paragraphs[0]
            # Rata kiri kolom teks panjang, rata tengah angka pendek
            is_short = len(str(val)) <= 22 and j > 0
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if is_short else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.line_spacing = 1.15
            r = p.add_run(str(val))
            r.font.name = "Times New Roman"
            r.font.size = Pt(font_pt)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)
    return table


def add_figure(doc: Document, img_path: Path, caption: str, width_inches: float = 5.6):
    if not img_path.exists():
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    run = p.add_run()
    run.add_picture(str(img_path), width=Inches(width_inches))

    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp.paragraph_format.space_after = Pt(8)
    rc = cp.add_run(caption)
    rc.italic = True
    rc.font.name = "Times New Roman"
    rc.font.size = Pt(10.5)
    rc.font.color.rgb = MUTED


# ===========================================================================
# 3. Bangun Laporan Utama (BAB I – BAB V + Daftar Pustaka)
# ===========================================================================
def build_main_report():
    doc = Document()
    setup_doc_styles(doc)
    add_page_number_footer(doc)

    # Baca seluruh tabel hasil eksperimen agar angka 100% akurat
    desc_df = pd.read_csv(TAB_DIR / "01_statistik_deskriptif.csv", index_col=0)
    zero_df = pd.read_csv(TAB_DIR / "03_nilai_nol_tidak_valid.csv")
    out_df = pd.read_csv(TAB_DIR / "04_outlier_iqr.csv")
    mean_cls = pd.read_csv(TAB_DIR / "06_rata_rata_per_kelas.csv", index_col=0)
    bounds_df = pd.read_csv(TAB_DIR / "07_batas_capping_iqr.csv", index_col=0)
    scaler_df = pd.read_csv(TAB_DIR / "08_parameter_scaler.csv", index_col=0)
    split_df = pd.read_csv(TAB_DIR / "09_pembagian_data.csv")
    clean_df = pd.read_csv(TAB_DIR / "10b_ringkasan_cleaning.csv")
    exp_df = pd.read_csv(TAB_DIR / "13_tabel_eksperimen_validation.csv")
    test_df = pd.read_csv(TAB_DIR / "14_perbandingan_testing.csv")

    # ---------------- HALAMAN SAMPUL ----------------
    p_cov = doc.add_paragraph()
    p_cov.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cov.paragraph_format.space_before = Pt(36)
    p_cov.paragraph_format.line_spacing = 1.4
    r = p_cov.add_run("LAPORAN TUGAS PROJECT 3\nMATA KULIAH DATA SAINS\n\n")
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(16)
    r.font.color.rgb = NAVY

    r_title = p_cov.add_run(
        "PENGEMBANGAN APLIKASI KLASIFIKASI RISIKO DIABETES MELLITUS\n"
        "MENGGUNAKAN METODE BACKPROPAGATION NEURAL NETWORK (BPNN)\n"
        "PADA DATASET PIMA INDIANS DIABETES\n\n\n"
    )
    r_title.bold = True
    r_title.font.name = "Times New Roman"
    r_title.font.size = Pt(14)

    p_team = doc.add_paragraph()
    p_team.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_team.paragraph_format.space_before = Pt(24)
    p_team.paragraph_format.line_spacing = 1.5
    rt = p_team.add_run(
        "Disusun Oleh:\n"
        "Kelompok [Nomor Kelompok]\n\n"
        "1. [Nama Anggota 1]  —  NIM: [NIM 1]\n"
        "2. [Nama Anggota 2]  —  NIM: [NIM 2]\n"
        "3. [Nama Anggota 3]  —  NIM: [NIM 3]\n"
        "4. [Nama Anggota 4]  —  NIM: [NIM 4]\n\n\n"
        "Dosen Pengampu:\n"
        "[Nama Dosen Pengampu, Gelar]\n\n\n\n"
        "PROGRAM STUDI [NAMA PROGRAM STUDI]\n"
        "FAKULTAS [NAMA FAKULTAS]\n"
        "[NAMA UNIVERSITAS / INSTITUSI]\n"
        "2026"
    )
    rt.bold = True
    rt.font.name = "Times New Roman"
    rt.font.size = Pt(12)

    # =======================================================================
    # BAB I – PENDAHULUAN
    # =======================================================================
    add_chapter_title(doc, "BAB I", "PENDAHULUAN", page_break=True)

    add_sub_heading(doc, "1.1 Latar Belakang")
    add_para(
        doc,
        "Diabetes Mellitus (DM), khususnya Diabetes Mellitus Tipe 2, merupakan salah satu penyakit "
        "metabolik kronis dengan laju pertumbuhan tercepat di dunia. Penyakit ini ditandai oleh kondisi "
        "hiperglikemia akibat gangguan sekresi insulin oleh sel beta pankreas, resistensi insulin pada "
        "jaringan perifer, atau kombinasi keduanya. Menurut laporan International Diabetes Federation (IDF) "
        "dan World Health Organization (WHO), ratusan juta penduduk dewasa hidup dengan diabetes, dan hampir "
        "separuh di antaranya tidak menyadari kondisi tersebut hingga muncul komplikasi mikrovaskular maupun "
        "makrovaskular seperti gagal ginjal kronis, retinopati diabetik, neuropati, penyakit jantung koroner, "
        "serta stroke.",
    )
    add_para(
        doc,
        "Tantangan utama dalam pengendalian Diabetes Mellitus terletak pada deteksi dini (skrining awal). "
        "Parameter klinis rutin seperti kadar glukosa plasma, indeks massa tubuh (BMI), tekanan darah "
        "diastolik, ketebalan lipatan kulit, kadar insulin serum, usia, riwayat kehamilan, dan faktor silsilah "
        "genetik memiliki interaksi non-linear yang kompleks dalam menentukan risiko seseorang mengidap diabetes. "
        "Analisis manual terhadap banyak parameter sekaligus sering kali memakan waktu dan berpotensi melewatkan "
        "pola gejala awal pada pasien berisiko tinggi.",
    )
    add_para(
        doc,
        "Pendekatan Data Sains dan Machine Learning menawarkan solusi berbasis data untuk mengenali pola risiko "
        "klinis secara objektif dan konsisten. Salah satu metode pembelajaran terawasi (supervised learning) "
        "yang terbukti andal dalam memodelkan hubungan multivariat adalah Backpropagation Neural Network (BPNN). "
        "Melalui mekanisme perambatan maju (forward propagation) dan perambatan balik galat (backward propagation) "
        "menggunakan aturan rantai kalkulus, jaringan saraf tiruan mampu menyesuaikan bobot koneksi antar-neuron "
        "secara adaptif guna meminimalkan fungsi kesalahan klasifikasi.",
    )
    add_para(
        doc,
        "Hasil klasifikasi risiko diabetes ini sangat dibutuhkan oleh tenaga kesehatan tingkat pertama (dokter "
        "umum, perawat skrining di puskesmas/klinik), peneliti epidemiologi, serta masyarakat yang ingin "
        "melakukan penilaian risiko awal sebelum pemeriksaan laboratorium lanjutan (seperti tes HbA1c). Oleh "
        "sebab itu, pada Project 3 Mata Kuliah Data Sains ini dikembangkan proses Data Sains yang menyeluruh—"
        "mulai dari perumusan masalah, penentuan referensi ilmiah untuk setiap fitur pada Pima Indians Diabetes "
        "Database, preprocessing data klinis, eksperimen multi-arsitektur BPNN (baik menggunakan pustaka "
        "scikit-learn maupun implementasi manual berbasis NumPy), evaluasi komprehensif, hingga implementasi "
        "aplikasi web interaktif berbasis Streamlit.",
    )

    add_sub_heading(doc, "1.2 Rumusan Masalah")
    add_para(doc, "Berdasarkan latar belakang di atas, rumusan masalah dalam project ini adalah sebagai berikut:", indent=False)
    add_bullet(doc, "Bagaimana menentukan serta memvalidasi relevansi klinis setiap fitur pada Pima Indians Diabetes Database berdasarkan referensi ilmiah yang kredibel?")
    add_bullet(doc, "Bagaimana melakukan tahapan data preprocessing yang tepat untuk menangani nilai nol tidak valid (missing value tersembunyi), pencilan (outlier), perbedaan skala pengukuran, dan ketimpangan kelas (class imbalance) tanpa menimbulkan kebocoran data (data leakage)?")
    add_bullet(doc, "Bagaimana merancang, melatih, dan membandingkan berbagai konfigurasi arsitektur Backpropagation Neural Network (BPNN) untuk memperoleh model klasifikasi risiko diabetes terbaik?")
    add_bullet(doc, "Bagaimana mengimplementasikan model BPNN terbaik ke dalam aplikasi klasifikasi sederhana yang informatif, transparan, dan mudah digunakan oleh pengguna?")

    add_sub_heading(doc, "1.3 Tujuan")
    add_para(doc, "Tujuan pelaksanaan Project 3 ini adalah:", indent=False)
    add_bullet(doc, "Mengidentifikasi permasalahan skrining dini risiko Diabetes Mellitus yang dapat diselesaikan dengan metode Backpropagation Neural Network.")
    add_bullet(doc, "Menjelaskan landasan fisiologis dan referensi jurnal/lembaga resmi untuk ke-8 fitur klinis serta variabel target pada dataset.")
    add_bullet(doc, "Menerapkan pipeline preprocessing data numerik yang mencakup imputasi median, winsorizing/capping berbasis IQR, standardisasi Z-score, stratified splitting, dan random oversampling pada data pelatihan.")
    add_bullet(doc, "Melakukan empat skenario eksperimen konfigurasi BPNN (termasuk implementasi manual NumPy) beserta pembanding Logistic Regression, lalu mengevaluasi kinerjanya menggunakan Accuracy, Precision, Recall, F1-Score, ROC-AUC, dan Confusion Matrix.")
    add_bullet(doc, "Mengembangkan aplikasi web interaktif berbasis Streamlit untuk melakukan klasifikasi risiko diabetes secara tunggal maupun massal (CSV).")

    add_sub_heading(doc, "1.4 Manfaat")
    add_bullet(doc, "Memberikan pemahaman praktis mengenai siklus hidup Data Sains secara utuh serta pembuktian matematis cara kerja algoritma Backpropagation.", bold_prefix="Manfaat Akademis: ")
    add_bullet(doc, "Menyediakan purwarupa alat bantu skrining awal risiko Diabetes Mellitus berbasis parameter klinis dasar guna mendukung pengambilan keputusan pemeriksaan lanjutan.", bold_prefix="Manfaat Praktis/Klinis: ")
    add_bullet(doc, "Menjadi acuan pemilihan kapasitas arsitektur jaringan saraf tiruan pada dataset medis berukuran kecil-menengah agar terhindar dari overfitting.", bold_prefix="Manfaat Metodologis: ")

    # =======================================================================
    # BAB II – TINJAUAN PUSTAKA
    # =======================================================================
    add_chapter_title(doc, "BAB II", "TINJAUAN PUSTAKA", page_break=True)

    add_sub_heading(doc, "2.1 Data Science")
    add_para(
        doc,
        "Data Science adalah disiplin ilmu interdisipliner yang memadukan statistika, matematika komputasi, "
        "pemrograman, dan pengetahuan domain (domain knowledge) untuk mengekstraksi pengetahuan maupun wawasan "
        "yang dapat ditindaklanjuti dari sekumpulan data (Provost & Fawcett, 2013). Dalam kerangka kerja standar "
        "seperti CRISP-DM (Cross-Industry Standard Process for Data Mining), proyek Data Sains berjalan secara "
        "sistematis melalui tahapan pemahaman masalah bisnis/klinis (Business/Problem Understanding), pemahaman "
        "data (Data Understanding), persiapan data (Data Preparation/Preprocessing), pemodelan (Modeling), "
        "evaluasi (Evaluation), hingga penerapan menjadi produk/aplikasi (Deployment).",
    )

    add_sub_heading(doc, "2.2 Machine Learning")
    add_para(
        doc,
        "Machine Learning merupakan cabang kecerdasan buatan yang memungkinkan sistem komputer mempelajari pola "
        "dari data historis tanpa diprogram melalui aturan bercabang secara eksplisit (Mitchell, 1997). Pada "
        "kategori pembelajaran terawasi (supervised learning), algoritma mempelajari fungsi pemetaan f(X) → y "
        "dari pasangan fitur masukan X dan label target y. Apabila target y bersifat diskret atau kategorikal—"
        "seperti status tidak diabetes (0) dan terindikasi diabetes (1)—maka permasalahan tersebut dikategorikan "
        "sebagai klasifikasi biner (binary classification).",
    )

    add_sub_heading(doc, "2.3 Backpropagation Neural Network")
    add_para(
        doc,
        "Backpropagation Neural Network (BPNN) adalah algoritma pelatihan terawasi pada jaringan saraf tiruan "
        "umpan-maju berlapis banyak (Multi-Layer Perceptron / MLP) yang dipopulerkan oleh Rumelhart, Hinton, "
        "dan Williams (1986). Jaringan tersusun atas lapisan masukan (input layer), satu atau lebih lapisan "
        "tersembunyi (hidden layer), serta lapisan keluaran (output layer). Setiap siklus pelatihan BPNN "
        "terdiri atas tiga tahapan matematis utama:",
    )
    add_bullet(
        doc,
        "Setiap neuron pada lapisan ke-l menghitung kombinasi linear bobot dan bias z^[l] = a^[l-1] W^[l] + b^[l], "
        "kemudian meneruskannya ke fungsi aktivasi non-linear a^[l] = g(z^[l]). Fungsi aktivasi Sigmoid "
        "didefinisikan sebagai σ(z) = 1 / (1 + e^(-z)) yang memetakan nilai riil ke rentang (0, 1), sedangkan "
        "fungsi Rectified Linear Unit didefinisikan sebagai ReLU(z) = max(0, z) (Goodfellow et al., 2016).",
        bold_prefix="1. Perambatan Maju (Forward Propagation): ",
    )
    add_bullet(
        doc,
        "Pada klasifikasi biner dengan aktivasi output Sigmoid, kesalahan prediksi diukur menggunakan fungsi "
        "Binary Cross-Entropy (Log-Loss) agar gradien tidak meluruh ketika prediksi jauh dari target:",
        bold_prefix="2. Perhitungan Fungsi Kerugian (Loss Function): ",
    )
    add_formula(doc, "L(y, ŷ) = - (1 / m) Σ [ y_i · ln(ŷ_i) + (1 - y_i) · ln(1 - ŷ_i) ]")
    add_bullet(
        doc,
        "Kesalahan pada lapisan output δ^[L] = ŷ - y dirambatkan mundur menuju lapisan tersembunyi menggunakan "
        "aturan rantai kalkulus: δ^[l] = (δ^[l+1] (W^[l+1])^T) ⊙ g'(z^[l]). Gradien terhadap bobot dan bias "
        "dihitung sebagai ∂L/∂W^[l] = (1/m) (a^[l-1])^T δ^[l] dan ∂L/∂b^[l] = (1/m) Σ δ^[l], lalu parameter "
        "diperbarui dengan laju belajar η: W^[l] ← W^[l] - η · ∂L/∂W^[l].",
        bold_prefix="3. Perambatan Balik & Pembaruan Bobot (Backward Propagation): ",
    )

    add_sub_heading(doc, "2.4 Permasalahan/Domain yang Diteliti")
    add_para(
        doc,
        "Domain permasalahan yang diteliti adalah skrining klinis risiko Diabetes Mellitus Tipe 2. Secara "
        "patofisiologis, DM Tipe 2 berkembang secara bertahap dimulai dari fase resistensi insulin—yang dipicu "
        "oleh akumulasi jaringan adiposa, faktor genetik, usia, dan riwayat metabolik kehamilan—diikuti oleh "
        "hiperinsulinemia kompensatorik, hingga akhirnya terjadi kegagalan sel beta pankreas yang menyebabkan "
        "lonjakan kadar glukosa plasma pasca-beban glukosa (American Diabetes Association, 2024). Deteksi pada "
        "tahap awal memungkinkan intervensi gaya hidup maupun terapi medis sebelum terjadi kerusakan organ permanen.",
    )

    add_sub_heading(doc, "2.5 Dataset")
    add_para(
        doc,
        "Dataset yang digunakan adalah Pima Indians Diabetes Database yang awalnya dikumpulkan oleh National "
        "Institute of Diabetes and Digestive and Kidney Diseases (NIDDK), Amerika Serikat, dan dipublikasikan "
        "melalui UCI Machine Learning Repository serta repositori terbuka Kaggle (Smith et al., 1988). Populasi "
        "studi adalah pasien perempuan keturunan suku Pima Indian di dekat Phoenix, Arizona, berusia minimal "
        "21 tahun—sebuah populasi dengan prevalensi DM Tipe 2 tertinggi di dunia yang telah dipantau secara "
        "longitudinal sejak tahun 1965. Dataset terdiri atas 768 baris observasi, 8 fitur prediktor numerik, "
        "dan 1 variabel target biner (Outcome: 0 = tidak terdiagnosis diabetes dalam 5 tahun pengamatan sebanyak "
        "500 data atau 65,10%; 1 = terdiagnosis diabetes berdasarkan kriteria WHO sebanyak 268 data atau 34,90%).",
    )

    add_sub_heading(doc, "2.6 Fitur yang Digunakan")
    add_para(
        doc,
        "Seluruh 8 fitur klinis pada dataset digunakan sebagai variabel masukan model BPNN. Sesuai ketentuan "
        "ilmiah Data Sains, setiap fitur dipilih berdasarkan bukti medis dan referensi literatur sebagai berikut:",
    )

    feat_details = [
        (
            "1. Pregnancies (Jumlah Kehamilan, satuan: kali)",
            "Fitur Pregnancies digunakan karena berdasarkan referensi American Diabetes Association (2024) dalam "
            "Standards of Care in Diabetes serta tinjauan meta-analisis Bellamy et al. (2009) di jurnal The Lancet, "
            "kehamilan memicu resistensi insulin fisiologis melalui hormon plasenta, dan riwayat kehamilan berulang "
            "maupun diabetes gestasional meningkatkan risiko terjadinya Diabetes Mellitus Tipe 2 hingga lebih dari "
            "tujuh kali lipat di kemudian hari.",
        ),
        (
            "2. Glucose (Kadar Glukosa Plasma 2 Jam OGTT, satuan: mg/dL)",
            "Fitur Glucose digunakan karena berdasarkan pedoman diagnostik World Health Organization (2019) dalam "
            "Classification of Diabetes Mellitus dan ADA (2024), konsentrasi glukosa plasma 2 jam pasca-tes "
            "toleransi glukosa oral (75 gram glukosa anhidrat) merupakan baku emas penegakan gangguan toleransi "
            "glukosa (140–199 mg/dL) dan diagnosis diabetes mellitus (≥ 200 mg/dL).",
        ),
        (
            "3. BloodPressure (Tekanan Darah Diastolik, satuan: mm Hg)",
            "Fitur BloodPressure digunakan karena berdasarkan penelitian Ferrannini & Cushman (2012) pada Journal "
            "of Clinical Hypertension, peningkatan tekanan darah dan resistensi insulin berbagi mekanisme "
            "patofisiologi yang sama (disfungsi endotel, aktivasi sistem saraf simpatis, dan sindrom metabolik), "
            "sehingga hipertensi hadir pada mayoritas pasien DM Tipe 2.",
        ),
        (
            "4. SkinThickness (Ketebalan Lipatan Kulit Triseps, satuan: mm)",
            "Fitur SkinThickness digunakan karena berdasarkan penelitian asli Smith et al. (1988) pada studi "
            "populasi Pima Indians, ketebalan lipatan kulit triseps merupakan ukuran antropometri langsung terhadap "
            "massa jaringan lemak subkutan; peningkatan jaringan adiposa meningkatkan pelepasan asam lemak bebas "
            "(free fatty acids) yang menghambat pengambilan glukosa terstimulasi insulin di otot.",
        ),
        (
            "5. Insulin (Kadar Insulin Serum 2 Jam, satuan: mu U/ml)",
            "Fitur Insulin digunakan karena berdasarkan penelitian Kahn (2003) dalam jurnal Diabetologia, kadar "
            "insulin serum 2 jam pasca-beban glukosa menggambarkan kapasitas sekresi sel beta pankreas sekaligus "
            "derajat hiperinsulinemia kompensatorik yang menjadi penanda langsung resistensi insulin.",
        ),
        (
            "6. BMI (Body Mass Index / Indeks Massa Tubuh, satuan: kg/m²)",
            "Fitur BMI digunakan karena berdasarkan studi longitudinal populasi Pima Indians oleh Knowler et al. "
            "(1991) dalam jurnal Diabetes Care serta laporan WHO tentang obesitas, rasio berat badan terhadap "
            "kuadrat tinggi badan berkorelasi kuat dan monotonik dengan insidensi DM Tipe 2 akibat inflamasi "
            "kronis jaringan adiposa viseral.",
        ),
        (
            "7. DiabetesPedigreeFunction / DPF (Skor Silsilah Genetik Diabetes, satuan: skor kontinu)",
            "Fitur DiabetesPedigreeFunction digunakan karena berdasarkan perumusan Smith et al. (1988) pada "
            "Proceedings of the Symposium on Computer Applications in Medical Care, fungsi ini menyintesis riwayat "
            "diabetes pada kerabat biologis beserta usia terdiagnosisnya menjadi skor kuantitatif kerentanan "
            "herediter/genetik terhadap diabetes mellitus.",
        ),
        (
            "8. Age (Usia Pasien, satuan: tahun)",
            "Fitur Age digunakan karena berdasarkan pedoman skrining ADA (2024) dan studi epidemiologi Knowler "
            "et al. (1991), proses penuaan menurunkan sensitivitas reseptor insulin, massa otot rangka, serta "
            "kapasitas regenerasi sel beta pankreas sehingga prevalensi diabetes meningkat signifikan seiring bertambahnya usia.",
        ),
    ]
    for title_f, body_f in feat_details:
        add_bullet(doc, body_f, bold_prefix=f"{title_f}: ")

    add_para(
        doc,
        "Adapun variabel target/output adalah Outcome (0 = Tidak Diabetes, 1 = Diabetes), yang ditetapkan oleh "
        "NIDDK berdasarkan kriteria diagnostik WHO (glukosa plasma 2 jam OGTT ≥ 200 mg/dL) dalam rentang "
        "pemantauan lima tahun sejak pemeriksaan awal (Smith et al., 1988).",
    )

    add_sub_heading(doc, "2.7 Penelitian Terdahulu")
    add_para(
        doc,
        "Tabel 2.1 merangkum sejumlah penelitian terdahulu yang meneliti klasifikasi risiko diabetes pada "
        "Pima Indians Diabetes Database menggunakan jaringan saraf tiruan maupun metode Machine Learning.",
    )
    lit_rows = [
        [
            "1",
            "Smith et al. (1988)",
            "ADAP Neural-like Learning Algorithm",
            "Memperkenalkan dataset Pima Indians (576 latih, 192 uji); sensitivitas & spesifisitas mencapai 76,0%.",
        ],
        [
            "2",
            "Kayaer & Yıldırım (2003)",
            "MLP (BPNN), RBF, dan GRNN",
            "Membandingkan arsitektur jaringan saraf tiruan pada dataset Pima; MLP dan GRNN mencapai akurasi uji 77%–80,2%.",
        ],
        [
            "3",
            "Sisodia & Sisodia (2018)",
            "Naive Bayes, SVM, Decision Tree",
            "Evaluasi klasifikasi diabetes pada dataset Pima (Procedia Computer Science); akurasi terbaik 76,30% dengan AUC 0,819.",
        ],
        [
            "4",
            "Zou et al. (2018)",
            "Neural Network, Random Forest, J48",
            "Menunjukkan pentingnya preprocessing, normalisasi, dan seleksi fitur pada prediksi diabetes (Frontiers in Genetics, akurasi ~77%–80,8%).",
        ],
        [
            "5",
            "Kannadasan et al. (2019)",
            "Deep Neural Network + Autoencoder",
            "Menggunakan backpropagation untuk ekstraksi fitur klinis Pima Indians; akurasi meningkat ketika missing value ditangani terlebih dahulu.",
        ],
    ]
    add_styled_table(
        doc,
        "Tabel 2.1 Ringkasan Penelitian Terdahulu pada Dataset Pima Indians Diabetes",
        ["No", "Peneliti (Tahun)", "Metode", "Temuan Utama"],
        lit_rows,
    )

    # =======================================================================
    # BAB III – METODOLOGI
    # =======================================================================
    add_chapter_title(doc, "BAB III", "METODOLOGI", page_break=True)

    add_sub_heading(doc, "3.1 Tahapan Penelitian")
    add_para(
        doc,
        "Penelitian dilaksanakan mengikuti alur proses Data Sains secara berurutan sebagaimana divisualisasikan "
        "pada Gambar 3.1, dimulai dari identifikasi masalah klinis, pengumpulan data publik kredibel, kajian "
        "referensi ilmiah fitur, preprocessing terproteksi dari kebocoran data, perancangan & eksperimen "
        "multi-konfigurasi BPNN, evaluasi kinerja komparatif, hingga implementasi aplikasi web.",
    )
    add_figure(doc, FIG_DIR / "16_alur_penelitian.png", "Gambar 3.1 Diagram Alur Tahapan Penelitian Data Sains", width_inches=6.0)

    add_sub_heading(doc, "3.2 Sumber Data")
    add_para(
        doc,
        "Data diperoleh dari Pima Indians Diabetes Database yang bersumber dari National Institute of Diabetes "
        "and Digestive and Kidney Diseases (NIDDK) dan diarsipkan secara resmi pada UCI Machine Learning "
        "Repository serta Kaggle (https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database). "
        "Berkas data mentah disimpan dengan nama diabetes.csv.",
    )

    add_sub_heading(doc, "3.3 Deskripsi Dataset")
    add_para(
        doc,
        "Dataset memuat 768 baris rekaman medis pasien perempuan suku Pima Indian berusia ≥ 21 tahun dengan "
        "9 kolom (8 fitur numerik bertipe int64/float64 dan 1 kolom label biner Outcome). Tabel 3.1 menyajikan "
        "spesifikasi struktur variabel pada dataset.",
    )
    var_rows = [
        ["1", "Pregnancies", "Numerik (int64)", "kali", "Jumlah kehamilan pasien (0 – 17)"],
        ["2", "Glucose", "Numerik (int64)", "mg/dL", "Glukosa plasma 2 jam pada tes OGTT"],
        ["3", "BloodPressure", "Numerik (int64)", "mm Hg", "Tekanan darah diastolik"],
        ["4", "SkinThickness", "Numerik (int64)", "mm", "Ketebalan lipatan kulit triseps"],
        ["5", "Insulin", "Numerik (int64)", "mu U/ml", "Kadar insulin serum 2 jam"],
        ["6", "BMI", "Numerik (float64)", "kg/m²", "Indeks Massa Tubuh (berat / tinggi²)"],
        ["7", "DiabetesPedigreeFunction", "Numerik (float64)", "skor", "Fungsi skor riwayat genetik keluarga"],
        ["8", "Age", "Numerik (int64)", "tahun", "Usia pasien (21 – 81 tahun)"],
        ["9", "Outcome (Target)", "Biner (int64)", "kelas", "0 = Tidak Diabetes (500), 1 = Diabetes (268)"],
    ]
    add_styled_table(
        doc,
        "Tabel 3.1 Struktur Variabel pada Pima Indians Diabetes Database",
        ["No", "Nama Variabel", "Tipe Data", "Satuan", "Keterangan"],
        var_rows,
    )

    add_sub_heading(doc, "3.4 Pemilihan Fitur")
    add_para(
        doc,
        "Seluruh 8 fitur klinis dipertahankan dalam pemodelan karena masing-masing merepresentasikan dimensi "
        "faktor risiko diabetes yang saling melengkapi: regulasi glikemik langsung (Glucose, Insulin), status "
        "adipositas/metabolik (BMI, SkinThickness, BloodPressure), faktor demografis & reproduktif (Age, "
        "Pregnancies), serta kerentanan genetik (DiabetesPedigreeFunction). Tidak ada fitur pengenal artifisial "
        "(seperti ID pasien) yang perlu dibuang.",
    )

    add_sub_heading(doc, "3.5 Preprocessing")
    add_para(
        doc,
        "Agar evaluasi model mencerminkan performa nyata pada data baru, seluruh parameter statistik "
        "preprocessing (median imputasi, batas kuartil IQR, serta rata-rata dan simpangan baku scaler) dihitung "
        "HANYA dari subset data training, kemudian diterapkan secara konsisten ke data validation, testing, "
        "maupun input aplikasi:",
    )
    add_bullet(doc, "Pemeriksaan missing value eksplisit (NaN) dan baris duplikat menggunakan pandas.", bold_prefix="1. Data Cleaning & Pemeriksaan Duplikat: ")
    add_bullet(
        doc,
        "Pada lima variabel fisiologis—Glucose, BloodPressure, SkinThickness, Insulin, dan BMI—nilai 0 secara "
        "medis mustahil terjadi pada pasien hidup dan merupakan penanda pengukuran yang tidak tercatat. Nilai 0 "
        "tersebut dikonversi menjadi NaN, lalu diimputasi dengan nilai median data training (dipilih median "
        "karena tahan terhadap kemencengan distribusi/skewness).",
        bold_prefix="2. Penanganan Missing Value Tersembunyi: ",
    )
    add_bullet(doc, "Seluruh 8 fitur sudah bertipe numerik kontinu/diskret dan target sudah berupa bilangan biner {0, 1}, sehingga tidak diperlukan one-hot maupun label encoding tambahan.", bold_prefix="3. Encoding Data Kategorikal: ")
    add_bullet(
        doc,
        "Pencilan ekstrem ditangani menggunakan metode Winsorizing/Capping berbasis Interquartile Range "
        "[Q1 - 1,5·IQR, Q3 + 1,5·IQR] sehingga baris data pasien tidak terbuang. Penting dicatat bahwa Q1 dan "
        "Q3 dihitung dari nilai valid sebelum imputasi median agar fitur dengan proporsi missing tinggi "
        "(seperti Insulin) tidak mengalami penyempitan rentang IQR secara artifisial.",
        bold_prefix="4. Penanganan Outlier (Capping IQR): ",
    )
    add_bullet(
        doc,
        "Karena rentang satuan fitur sangat beragam (misalnya DPF 0,08–1,24 sedangkan Insulin hingga 341 mu U/ml), "
        "dilakukan standardisasi Z-score z = (x - μ_train) / σ_train menggunakan StandardScaler agar permukaan "
        "fungsi loss lebih simetris dan pembaruan gradien BPNN stabil.",
        bold_prefix="5. Standardisasi (Z-Score): ",
    )
    add_bullet(
        doc,
        "Untuk mencegah bias prediksi ke kelas mayoritas (Non-Diabetes 65,1%), dilakukan Random Oversampling "
        "pada kelas minoritas HANYA pada subset training hingga jumlah kedua kelas seimbang (350 : 350). Data "
        "validation dan testing dibiarkan murni sesuai distribusi asli.",
        bold_prefix="6. Penyeimbangan Kelas Training: ",
    )

    add_sub_heading(doc, "3.6 Pembagian Data")
    add_para(
        doc,
        "Dataset dibagi menggunakan teknik Stratified Random Splitting (random_state = 42) dengan proporsi "
        "70% data training (537 baris, menjadi 700 baris setelah oversampling), 15% data validation (115 baris) "
        "untuk memilih konfigurasi model terbaik, dan 15% data testing (116 baris) yang disimpan terpisah untuk "
        "pengujian akhir. Stratifikasi menjamin proporsi kelas positif (~34,9%) identik di ketiga subset.",
    )

    add_sub_heading(doc, "3.7 Perancangan Arsitektur BPNN")
    add_para(
        doc,
        "Jaringan BPNN dirancang memiliki 8 neuron pada Input Layer (sesuai jumlah fitur klinis) dan 1 neuron "
        "pada Output Layer dengan fungsi aktivasi Sigmoid yang menghasilkan probabilitas P(Outcome = 1 | x). "
        "Jumlah hidden layer dan jumlah neuron pada setiap hidden layer divariasikan dari arsitektur dangkal "
        "(1 hidden layer: 8 neuron) hingga arsitektur dalam (2 hidden layer: 16–8 neuron; dan 3 hidden layer: "
        "32–16–8 neuron). Gambar 3.2 memperlihatkan topologi arsitektur BPNN 8 → 8 → 1.",
    )
    add_figure(doc, FIG_DIR / "15_arsitektur_bpnn.png", "Gambar 3.2 Arsitektur Backpropagation Neural Network (8 → 8 → 1)", width_inches=5.8)

    add_sub_heading(doc, "3.8 Parameter Model")
    param_rows = [
        ["Jumlah Input Neuron", "8 neuron (Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DPF, Age)"],
        ["Variasi Hidden Layer", "1 layer (8), 2 layer (16–8), dan 3 layer (32–16–8)"],
        ["Fungsi Aktivasi Hidden", "Sigmoid (Model 1) dan ReLU (Model 2, Model 3, Model 4)"],
        ["Jumlah & Aktivasi Output", "1 neuron dengan fungsi aktivasi Sigmoid (ambang klasifikasi threshold = 0,5)"],
        ["Fungsi Loss", "Binary Cross-Entropy (Log-Loss)"],
        ["Optimizer", "SGD dengan momentum 0,9 (Model 1), Adam (Model 2 & 3), Mini-batch GD murni (Model 4 NumPy)"],
        ["Learning Rate (η)", "0,01 (Model 1, 2, 4) dan 0,001 (Model 3)"],
        ["Epoch & Batch Size", "100 atau 200 epoch; ukuran mini-batch = 16 sampel; regularisasi L2 alpha = 10⁻⁴ (sklearn)"],
    ]
    add_styled_table(
        doc,
        "Tabel 3.2 Spesifikasi Parameter Perancangan BPNN",
        ["Parameter Jaringan", "Konfigurasi yang Digunakan"],
        param_rows,
    )

    add_sub_heading(doc, "3.9 Skenario Eksperimen")
    add_para(
        doc,
        "Sesuai ketentuan minimal tiga konfigurasi eksperimen, pada penelitian ini dijalankan 4 konfigurasi "
        "BPNN (Model 1 s.d. Model 4, di mana Model 4 merupakan implementasi algoritma Backpropagation dari nol "
        "menggunakan matriks NumPy untuk memvalidasi kesesuaian matematis) ditambah 1 model pembanding "
        "non-neural network (Logistic Regression). Setiap konfigurasi BPNN dilatih ulang pada 5 seed acak "
        "(42, 7, 21, 100, 2024) dan dinilai pada data validation agar pemilihan model terbaik tidak bias oleh "
        "satu inisialisasi bobot acak.",
    )
    sken_rows = [
        ["Model 1", "scikit-learn", "8 → 8 → 1", "1 (8)", "Sigmoid", "SGD", "0,01", "100", "16", "81"],
        ["Model 2", "scikit-learn", "8 → 16 → 8 → 1", "2 (16–8)", "ReLU", "Adam", "0,01", "100", "16", "289"],
        ["Model 3", "scikit-learn", "8 → 32 → 16 → 8 → 1", "3 (32–16–8)", "ReLU", "Adam", "0,001", "200", "16", "961"],
        ["Model 4", "NumPy Manual", "8 → 16 → 8 → 1", "2 (16–8)", "ReLU", "Mini-batch GD", "0,01", "200", "16", "289"],
        ["Baseline", "scikit-learn", "Linear (8 → 1)", "-", "-", "L-BFGS", "-", "≤1000", "-", "9"],
    ]
    add_styled_table(
        doc,
        "Tabel 3.3 Skenario Eksperimen Konfigurasi Model",
        ["Model", "Implementasi", "Arsitektur", "Hidden", "Aktivasi", "Optimizer", "LR", "Epoch", "Batch", "Param"],
        sken_rows,
        font_pt=9.0,
    )

    add_sub_heading(doc, "3.10 Metode Evaluasi")
    add_para(
        doc,
        "Kinerja klasifikasi diukur menggunakan Confusion Matrix—yang memetakan True Positive (TP: pasien "
        "diabetes terdeteksi benar), True Negative (TN: pasien sehat terdeteksi benar), False Positive (FP: "
        "pasien sehat terprediksi diabetes), dan False Negative (FN: pasien diabetes gagal terdeteksi)—beserta "
        "lima metrik turunan berikut:",
    )
    add_bullet(doc, "(TP + TN) / (TP + TN + FP + FN) — proporsi keseluruhan prediksi yang tepat.", bold_prefix="Accuracy = ")
    add_bullet(doc, "TP / (TP + FP) — ketepatan prediksi positif diabetes.", bold_prefix="Precision = ")
    add_bullet(doc, "TP / (TP + FN) — sensitivitas model dalam menemukan seluruh penderita diabetes aktual.", bold_prefix="Recall (Sensitivity) = ")
    add_bullet(doc, "2 × (Precision × Recall) / (Precision + Recall) — rata-rata harmonik Precision dan Recall (digunakan sebagai metrik utama pemilihan model terbaik karena distribusi kelas asli tidak seimbang).", bold_prefix="F1-Score = ")
    add_bullet(doc, "Luas di bawah kurva Receiver Operating Characteristic yang mengukur daya pisah probabilitas model di seluruh kemungkinan nilai ambang (threshold).", bold_prefix="ROC-AUC = ")

    add_sub_heading(doc, "3.11 Perancangan Aplikasi")
    add_para(
        doc,
        "Model terbaik beserta objek DiabetesPreprocessor yang telah di-fit pada data training dikemas ke dalam "
        "satu berkas serialisasi models/best_model.joblib. Aplikasi antarmuka pengguna dibangun berbasis web "
        "menggunakan kerangka kerja Streamlit (app.py) dengan empat halaman tab terintegrasi: (1) Klasifikasi "
        "Pasien Tunggal lengkap dengan tombol contoh pasien demo, grafik profil Z-score, dan rincian aktivasi "
        "neuron hidden/output layer; (2) Prediksi Massal berbasis unggah berkas CSV; (3) Dashboard Hasil "
        "Eksperimen & Evaluasi; serta (4) Informasi Metode BPNN & Tabel Referensi Ilmiah Fitur.",
    )

    # =======================================================================
    # BAB IV – HASIL DAN PEMBAHASAN
    # =======================================================================
    add_chapter_title(doc, "BAB IV", "HASIL DAN PEMBAHASAN", page_break=True)

    add_sub_heading(doc, "4.1 Hasil Data Understanding")
    add_para(
        doc,
        "Pemeriksaan awal terhadap berkas diabetes.csv mengonfirmasi terdapat 768 observasi tanpa nilai NaN "
        "eksplisit dan 0 baris duplikat. Distribusi kelas target terdiri atas 500 pasien Tidak Diabetes (65,10%) "
        "dan 268 pasien Diabetes (34,90%) sebagaimana ditampilkan pada Gambar 4.1. Tabel 4.1 merangkum statistik "
        "deskriptif data mentah sebelum pembersihan.",
    )
    desc_rows = []
    for feat, r in desc_df.iterrows():
        desc_rows.append([
            feat,
            f"{r['mean']:.2f}",
            f"{r['std']:.2f}",
            f"{r['min']:.2f}",
            f"{r['25%']:.2f}",
            f"{r['50%']:.2f}",
            f"{r['75%']:.2f}",
            f"{r['max']:.2f}",
        ])
    add_styled_table(
        doc,
        "Tabel 4.1 Statistik Deskriptif Dataset Mentah (n = 768)",
        ["Variabel", "Mean", "Std", "Min", "Q1 (25%)", "Median", "Q3 (75%)", "Max"],
        desc_rows,
        font_pt=9.5,
    )
    add_figure(doc, FIG_DIR / "01_distribusi_kelas.png", "Gambar 4.1 Distribusi Kelas Variabel Target (Outcome)", width_inches=4.6)

    add_para(
        doc,
        "Temuan krusial pada tahap Data Understanding adalah adanya nilai minimum 0,00 pada lima variabel "
        "klinis yang secara biologis tidak mungkin bernilai nol, yakni Insulin sebanyak 374 baris (48,70%), "
        "SkinThickness 227 baris (29,56%), BloodPressure 35 baris (4,56%), BMI 11 baris (1,43%), dan Glucose "
        "5 baris (0,65%) dengan total 652 sel missing tersembunyi (Gambar 4.2). Apabila baris-baris tersebut "
        "dihapus langsung, hampir separuh dataset akan hilang; oleh karena itu pendekatan imputasi median menjadi "
        "pilihan paling tepat.",
    )
    add_figure(doc, FIG_DIR / "02_nilai_nol.png", "Gambar 4.2 Jumlah Nilai 0 Tidak Valid (Missing Value Tersembunyi) per Fitur", width_inches=5.2)

    add_para(
        doc,
        "Analisis distribusi per kelas (Gambar 4.3) dan matriks korelasi Pearson setelah mengabaikan nilai 0 "
        "tidak valid (Gambar 4.4) menunjukkan bahwa seluruh fitur berkorelasi positif terhadap kejadian diabetes, "
        "dipimpin oleh Glucose (r = 0,495; rata-rata 142,32 mg/dL pada kelas Diabetes vs 110,64 mg/dL pada "
        "kelas Tidak Diabetes), diikuti oleh BMI (r = 0,314), Insulin (r = 0,303), SkinThickness (r = 0,259), "
        "Age (r = 0,238), Pregnancies (r = 0,222), DiabetesPedigreeFunction (r = 0,174), dan BloodPressure "
        "(r = 0,171).",
    )
    add_figure(doc, FIG_DIR / "03_histogram_fitur.png", "Gambar 4.3 Distribusi Histogram dan Kepadatan Fitur Berdasarkan Kelas Outcome", width_inches=6.0)
    add_figure(doc, FIG_DIR / "05_heatmap_korelasi.png", "Gambar 4.4 Heatmap Korelasi Pearson Antar-Fitur dan Target Outcome", width_inches=5.2)

    add_sub_heading(doc, "4.2 Hasil Preprocessing")
    add_para(
        doc,
        "Proses pembagian data terstratifikasi membagi 768 baris menjadi 537 data training (350 kelas 0; 187 "
        "kelas 1), 115 data validation (75 kelas 0; 40 kelas 1), dan 116 data testing (75 kelas 0; 41 kelas 1). "
        "Dari data training diperoleh nilai median imputasi: Glucose = 117,0 mg/dL, BloodPressure = 72,0 mm Hg, "
        "SkinThickness = 29,0 mm, Insulin = 126,0 mu U/ml, dan BMI = 32,4 kg/m². Tabel 4.2 menyajikan ringkasan "
        "jumlah sel yang diimputasi, batas pemotongan outlier IQR, serta parameter StandardScaler.",
    )
    prep_rows = []
    for _, r in clean_df.iterrows():
        f = r["Fitur"]
        b_low = bounds_df.loc[f, "Batas bawah"]
        b_up = bounds_df.loc[f, "Batas atas"]
        m_sc = scaler_df.loc[f, "Mean"]
        s_sc = scaler_df.loc[f, "Std"]
        prep_rows.append([
            f,
            str(int(r["Nilai 0 diimputasi"])),
            str(int(r["Nilai di-capping"])),
            f"[{b_low:.2f}, {b_up:.2f}]",
            f"{m_sc:.3f}",
            f"{s_sc:.3f}",
        ])
    add_styled_table(
        doc,
        "Tabel 4.2 Ringkasan Hasil Imputasi, Capping IQR, dan Parameter StandardScaler",
        ["Fitur", "Nilai 0 Diimputasi", "Outlier Di-capping", "Rentang IQR Valid", "Mean Train", "Std Train"],
        prep_rows,
        font_pt=9.5,
    )
    add_para(
        doc,
        "Dataset utuh hasil pembersihan (768 baris dalam satuan klinis asli sebelum standardisasi) disimpan ke "
        "berkas data/diabetes_clean.csv, sedangkan subset siap latih disimpan pada folder data/processed/. "
        "Gambar 4.5 memperlihatkan perubahan sebaran fitur sebelum dan sesudah standardisasi, dan Gambar 4.6 "
        "menunjukkan hasil penyeimbangan data training dari 537 menjadi 700 baris (350 : 350).",
    )
    add_figure(doc, FIG_DIR / "07_sebelum_sesudah_preprocessing.png", "Gambar 4.5 Perbandingan Boxplot Fitur Sebelum vs Sesudah Preprocessing", width_inches=6.0)
    add_figure(doc, FIG_DIR / "08_oversampling.png", "Gambar 4.6 Distribusi Kelas Data Training Sebelum dan Sesudah Random Oversampling", width_inches=5.2)

    add_sub_heading(doc, "4.3 Hasil Training")
    add_para(
        doc,
        "Gambar 4.7 menampilkan dinamika penurunan Binary Cross-Entropy Loss serta kenaikan akurasi sepanjang "
        "epoch pelatihan pada keempat model BPNN (seed utama = 42). Terlihat perbedaan perilaku konvergensi "
        "yang sangat informatif:",
    )
    add_bullet(doc, "Baik loss training maupun loss validation turun secara mulus dan serempak dari ~0,63 menuju ~0,47 (train) dan ~0,525 (validation) pada epoch ke-100 tanpa tanda-tanda divergensi.", bold_prefix="Model 1 (8 → 8 → 1, Sigmoid, SGD): ")
    add_bullet(doc, "Loss training turun tajam mendekati 0,02–0,12 dan akurasi training menembus 97%–100%, namun loss validation justru berbalik naik tajam setelah epoch ke-15 hingga melampaui 1,60. Hal ini merupakan bukti klasik terjadinya overfitting pada jaringan berkapasitas besar (289 dan 961 parameter).", bold_prefix="Model 2 (8 → 16 → 8 → 1) & Model 3 (8 → 32 → 16 → 8 → 1, Adam): ")
    add_bullet(doc, "Menggunakan arsitektur 8 → 16 → 8 → 1 tetapi dengan pembaruan Mini-batch Gradient Descent murni tanpa momentum adaptif Adam; loss validation turun stabil hingga ~0,50 pada epoch ke-40 dan bertahan datar sekitar 0,51 hingga epoch ke-200.", bold_prefix="Model 4 (8 → 16 → 8 → 1, Implementasi Manual NumPy): ")
    add_figure(doc, FIG_DIR / "09_kurva_training.png", "Gambar 4.7 Kurva Binary Cross-Entropy Loss dan Accuracy Training vs Validation", width_inches=6.1)

    add_sub_heading(doc, "4.4 Hasil Eksperimen Model")
    add_para(
        doc,
        "Tabel 4.3 merangkum hasil evaluasi keempat konfigurasi BPNN pada data validation (n = 115), baik pada "
        "seed utama maupun rata-rata dan simpangan baku dari 5 seed acak. Model 1 meraih rata-rata F1-Score "
        "validation tertinggi sebesar 0,6650 dengan simpangan baku terkecil (± 0,0140) serta rata-rata Recall "
        "tertinggi (0,7800), disusul oleh Model 4 NumPy (0,6546 ± 0,0340), Model 2 (0,6172 ± 0,0713), dan "
        "Model 3 (0,6056 ± 0,0410). Gambar 4.8 memperlihatkan tingginya konsistensi Model 1 antar-seed.",
    )
    exp_rows = []
    for _, r in exp_df.iterrows():
        exp_rows.append([
            r["Eksperimen"],
            r["Arsitektur"],
            r["Optimizer"],
            str(r["Learning Rate"]),
            str(int(r["Epoch"])),
            f"{r['Val Accuracy']*100:.2f}%",
            f"{r['Val Recall']*100:.2f}%",
            f"{r['Val F1']:.4f}",
            f"{r['Val F1 rata2 5 seed']:.4f} ± {r['Val F1 std 5 seed']:.4f}",
        ])
    add_styled_table(
        doc,
        "Tabel 4.3 Hasil Eksperimen Konfigurasi BPNN pada Data Validation",
        ["Model", "Arsitektur", "Optimizer", "LR", "Epoch", "Val Acc", "Val Recall", "Val F1", "Val F1 (5 Seed)"],
        exp_rows,
        font_pt=9.0,
    )
    add_figure(doc, FIG_DIR / "14_stabilitas_seed.png", "Gambar 4.8 Sebaran Stabilitas F1-Score Validation pada 5 Seed Acak", width_inches=5.2)

    add_sub_heading(doc, "4.5 Evaluasi Model")
    add_para(
        doc,
        "Berdasarkan skor validasi tertinggi dan paling stabil, Model 1 ditetapkan sebagai model BPNN terbaik "
        "dan diuji pada data testing independen (n = 116 sampel: 75 Tidak Diabetes dan 41 Diabetes). Pada data "
        "testing, Model 1 menghasilkan Accuracy 79,31% (92 dari 116 pasien terklasifikasi tepat), Precision "
        "kelas Diabetes 70,73%, Recall kelas Diabetes 70,73%, F1-Score 0,7073, serta ROC-AUC 0,8585.",
    )
    add_para(
        doc,
        "Sebagaimana ditunjukkan oleh Confusion Matrix pada Gambar 4.9, dari 75 pasien sehat aktual terdapat "
        "63 True Negative (spesifisitas 84,00%) dan 12 False Positive. Sementara dari 41 pasien penderita "
        "diabetes aktual, sebanyak 29 pasien berhasil terdeteksi sebagai True Positive dan 12 pasien merupakan "
        "False Negative.",
    )
    add_figure(doc, FIG_DIR / "11_confusion_matrix_terbaik.png", "Gambar 4.9 Confusion Matrix Model Terbaik (Model 1) pada Data Testing (n = 116)", width_inches=4.4)

    add_sub_heading(doc, "4.6 Perbandingan Model")
    add_para(
        doc,
        "Tabel 4.4 serta Gambar 4.10–4.12 menyajikan perbandingan menyeluruh antara keempat model BPNN dan "
        "baseline Logistic Regression pada data testing. Peringkat performa pada data testing selaras sepenuhnya "
        "dengan hasil pada data validation: Model 1 menjadi model BPNN paling unggul di seluruh lima metrik "
        "evaluasi sekaligus.",
    )
    t_rows = []
    for _, r in test_df.iterrows():
        t_rows.append([
            r["Model"],
            f"{r['Accuracy']*100:.2f}%",
            f"{r['Precision']*100:.2f}%",
            f"{r['Recall']*100:.2f}%",
            f"{r['F1-Score']:.4f}",
            f"{r['AUC']:.4f}",
        ])
    add_styled_table(
        doc,
        "Tabel 4.4 Perbandingan Kinerja Seluruh Model pada Data Testing (n = 116)",
        ["Model", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
        t_rows,
        font_pt=10.0,
    )
    add_figure(doc, FIG_DIR / "10_confusion_matrix_semua.png", "Gambar 4.10 Perbandingan Confusion Matrix Seluruh Model pada Data Testing", width_inches=6.1)
    add_figure(doc, FIG_DIR / "12_kurva_roc.png", "Gambar 4.11 Perbandingan Kurva ROC pada Data Testing", width_inches=4.9)
    add_figure(doc, FIG_DIR / "13_perbandingan_metrik.png", "Gambar 4.12 Grafik Perbandingan Lima Metrik Evaluasi pada Data Testing", width_inches=5.8)

    add_sub_heading(doc, "4.7 Analisis Hasil")
    add_para(doc, "Dari rangkaian hasil eksperimen di atas dapat ditarik empat temuan analitis utama:", indent=False)
    add_bullet(
        doc,
        "Pada dataset klinis tabular berukuran 700 baris latih, Model 1 yang hanya memiliki 81 parameter "
        "(rasio ~8,6 sampel per parameter) mampu mempelajari batas keputusan halus tanpa menghafal derau (noise). "
        "Sebaliknya, Model 2 (289 parameter) dan Model 3 (961 parameter, rasio < 1 sampel per parameter) dengan "
        "optimizer adaptif Adam menghafal sampel duplikat hasil oversampling sehingga mengalami overfitting dan "
        "penurunan F1-Score uji hingga 0,5205–0,5897.",
        bold_prefix="1. Hubungan Kapasitas Jaringan dengan Ukuran Dataset: ",
    )
    add_bullet(
        doc,
        "Model 4 yang ditulis murni menggunakan operasi matriks NumPy (forward ReLU/Sigmoid, turunan BCE, dan "
        "backward chain rule) berhasil mencapai akurasi uji 75,86% dan AUC 0,8407—bahkan melampaui versi Adam "
        "pada arsitektur yang sama (Model 2). Hal ini membuktikan kebenaran implementasi matematis algoritma "
        "Backpropagation dari nol sekaligus menunjukkan bahwa regularisasi implisit dari Mini-batch GD "
        "mengurangi overfitting dibanding Adam tanpa early stopping.",
        bold_prefix="2. Validasi Implementasi Manual BPNN (NumPy): ",
    )
    add_bullet(
        doc,
        "Model 1 BPNN mencatat akurasi yang setara dengan Logistic Regression (79,31%), namun Model 1 memiliki "
        " keunggulan klinis pada metrik Recall (70,73% vs 68,29%) dan F1-Score (0,7073 vs 0,7000). Dalam konteks "
        "skrining medis, Recall yang lebih tinggi berarti lebih sedikit penderita diabetes aktual yang terlewat "
        "(False Negative lebih rendah), sementara kedekatan nilai AUC (~0,86) mengindikasikan bahwa batas "
        "keputusan optimal pada fitur klinis Pima Indians bersifat dominan monotonik dan kuasi-linear.",
        bold_prefix="3. Perbandingan BPNN terhadap Baseline Logistic Regression: ",
    )
    add_bullet(
        doc,
        "Dengan nilai AUC sebesar 0,8585, probabilitas keluaran Sigmoid Model 1 terkalibrasi dengan baik untuk "
        "membedakan kelompok berisiko tinggi dan rendah.",
        bold_prefix="4. Daya Pisah Probabilistik (ROC-AUC): ",
    )

    add_sub_heading(doc, "4.8 Implementasi Aplikasi")
    add_para(
        doc,
        "Aplikasi klasifikasi diimplementasikan dalam berkas app.py menggunakan Streamlit dan dijalankan melalui "
        "pintasan run_app.bat. Aplikasi memuat objek DiabetesPreprocessor dan Model 1 dari models/best_model.joblib "
        "sehingga setiap input pengguna otomatis melewati tahapan konversi nilai 0 → imputasi median training → "
        "capping batas IQR → transformasi Z-score sebelum dihitung oleh jaringan 8 → 8 → 1. Pengujian fungsional "
        "menunjukkan bahwa pada contoh pasien berisiko tinggi (Glucose = 148 mg/dL, BMI = 33,6 kg/m², Age = 50), "
        "aplikasi menampilkan status TERINDIKASI DIABETES (probabilitas 84,25%), sedangkan pada contoh pasien "
        "berisiko rendah (Glucose = 89 mg/dL, BMI = 28,1 kg/m², Age = 21) aplikasi menampilkan status TIDAK "
        "TERINDIKASI DIABETES (probabilitas risiko hanya 3,74% atau 96,26% sehat) lengkap dengan tabel nilai "
        "aktivasi kedelapan neuron hidden layer H1–H8.",
    )

    add_sub_heading(doc, "4.9 Screenshot Aplikasi")
    add_para(
        doc,
        "Gambar 4.13 hingga Gambar 4.16 menampilkan tangkapan layar (screenshot) antarmuka aplikasi yang telah "
        "berjalan pada peramban web.",
    )
    add_figure(
        doc,
        SCR_DIR / "app_01_risiko_tinggi.png",
        "Gambar 4.13 Tampilan Utama Aplikasi saat Mengklasifikasikan Pasien Berisiko Tinggi (Kelas 1 - Probabilitas 84,25%)",
        width_inches=5.9,
    )
    add_figure(
        doc,
        SCR_DIR / "app_02_risiko_rendah_detail_bpnn.png",
        "Gambar 4.14 Tampilan Klasifikasi Pasien Berisiko Rendah (Kelas 0 - Probabilitas 3,74%) beserta Rincian Transformasi Z-Score & Aktivasi Neuron Hidden Layer BPNN",
        width_inches=5.9,
    )
    add_figure(
        doc,
        SCR_DIR / "app_03_hasil_eksperimen.png",
        "Gambar 4.15 Tampilan Tab Hasil Eksperimen & Evaluasi Model di Dalam Aplikasi",
        width_inches=5.9,
    )
    add_figure(
        doc,
        SCR_DIR / "app_04_metode_dan_referensi.png",
        "Gambar 4.16 Tampilan Tab Informasi Rumus Metode BPNN dan Tabel Referensi Ilmiah ke-8 Fitur",
        width_inches=5.9,
    )

    add_sub_heading(doc, "4.10 Pembahasan")
    add_para(
        doc,
        "Secara keseluruhan, pencapaian akurasi uji Model 1 sebesar 79,31% dengan ROC-AUC 0,8585 melampaui "
        "benchmark klasik ADAP oleh Smith et al. (1988) sebesar 76,0% maupun studi komparatif Sisodia & Sisodia "
        "(2018) sebesar 76,30% (AUC 0,819), serta kompetitif dengan rentang hasil MLP terbaik pada literatur "
        "(77%–80,8%). Keberhasilan ini ditopang oleh tiga keputusan metodologis: (1) pemisahan ketat perhitungan "
        "parameter preprocessing hanya pada data training untuk mencegah data leakage; (2) perhitungan batas "
        "IQR sebelum imputasi median agar informasi keragaman kadar Insulin tetap terjaga; serta (3) pemilihan "
        "arsitektur BPNN berkapasitas proporsional (8 → 8 → 1) yang dievaluasi lintas lima seed acak.",
    )
    add_para(
        doc,
        "Keterbatasan dataset perlu tetap diperhatikan dalam interpretasi praktis: populasi Pima Indians "
        "hanya mencakup pasien perempuan dewasa dari satu kelompok etnis spesifik dan memiliki hampir 49% nilai "
        "Insulin yang tidak terukur secara langsung. Oleh karena itu, aplikasi yang dihasilkan diposisikan "
        "sebagai sistem pendukung skrining awal (decision support tool), bukan pengganti pemeriksaan diagnostik "
        "dokter.",
    )

    # =======================================================================
    # BAB V – KESIMPULAN
    # =======================================================================
    add_chapter_title(doc, "BAB V", "KESIMPULAN", page_break=True)

    add_sub_heading(doc, "5.1 Kesimpulan")
    add_bullet(doc, "Permasalahan skrining risiko Diabetes Mellitus Tipe 2 berhasil dimodelkan melalui pendekatan Data Sains menggunakan Pima Indians Diabetes Database (768 observasi, 8 fitur klinis berlandaskan referensi medis WHO, ADA, dan literatur ilmiah, serta 1 target biner Outcome).")
    add_bullet(doc, "Tahapan preprocessing berhasil mengatasi 652 nilai nol tidak valid melalui imputasi median data training, membatasi pencilan pada 8 fitur melalui capping IQR pra-imputasi, menyamakan skala fitur dengan StandardScaler, serta menyeimbangkan data training menjadi 700 sampel melalui random oversampling.")
    add_bullet(doc, "Dari empat skenario eksperimen BPNN yang diuji pada 5 seed acak, Model 1 (arsitektur 8 → 8 → 1, aktivasi Sigmoid, optimizer SGD, learning rate 0,01, 100 epoch, batch size 16, 81 parameter) terpilih sebagai model terbaik dengan F1-Score validasi paling tinggi dan stabil (0,6650 ± 0,0140). Arsitektur yang lebih dalam (Model 2 dan Model 3) terbukti mengalami overfitting.")
    add_bullet(doc, "Pada pengujian akhir menggunakan data testing (n = 116), Model 1 mencapai Accuracy 79,31%, Precision 70,73%, Recall 70,73%, F1-Score 0,7073, dan ROC-AUC 0,8585, unggul dalam sensitivitas deteksi dibanding baseline Logistic Regression (Recall 68,29%) serta konsisten dengan validasi implementasi BPNN manual berbasis NumPy (Model 4, Accuracy 75,86%, AUC 0,8407).")
    add_bullet(doc, "Model terbaik telah berhasil diintegrasikan ke dalam aplikasi web Streamlit yang mudah digunakan, mendukung klasifikasi tunggal maupun massal (CSV), serta menampilkan proses transformasi preprocessing dan aktivasi neuron BPNN secara transparan.")

    add_sub_heading(doc, "5.2 Saran/Pengembangan")
    add_bullet(doc, "Menambahkan teknik regularisasi seperti Early Stopping berbasis validation loss, Dropout, atau penalaan weight decay (L2) apabila ingin melatih arsitektur jaringan yang lebih dalam tanpa mengalami overfitting.")
    add_bullet(doc, "Mengeksplorasi penyesuaian ambang batas probabilitas (threshold tuning, misalnya 0,40–0,45) atau cost-sensitive learning apabila aplikasi difokuskan untuk meminimalkan kasus False Negative pada skrining klinis.")
    add_bullet(doc, "Menguji dan mengkalibrasi ulang model menggunakan dataset rekam medis lokal di Indonesia yang mencakup pasien laki-laki dan perempuan beserta parameter HbA1c dan glukosa darah puasa.")

    # =======================================================================
    # DAFTAR PUSTAKA
    # =======================================================================
    add_chapter_title(doc, "DAFTAR PUSTAKA", "", page_break=True)
    refs = [
        "American Diabetes Association. (2024). Standards of Care in Diabetes—2024. Diabetes Care, 47(Supplement_1), S1–S321. https://doi.org/10.2337/dc24-SINT",
        "Bellamy, L., Casas, J. P., Hingorani, A. D., & Williams, D. (2009). Type 2 diabetes mellitus after gestational diabetes: A systematic review and meta-analysis. The Lancet, 373(9677), 1773–1779. https://doi.org/10.1016/S0140-6736(09)60731-5",
        "Ferrannini, E., & Cushman, W. C. (2012). Diabetes and hypertension: The bad companions. The Lancet / Journal of Clinical Hypertension, 380(9841), 601–610. https://doi.org/10.1016/S0140-6736(12)60987-8",
        "Goodfellow, I., Bengio, Y., & Courville, A. (2016). Deep Learning. MIT Press.",
        "Kahn, S. E. (2003). The relative contributions of insulin resistance and beta-cell dysfunction to the pathophysiology of Type 2 diabetes. Diabetologia, 46(1), 3–19. https://doi.org/10.1007/s00125-002-1009-0",
        "Kannadasan, K., Edla, D. R., & Kuppili, V. (2019). Type 2 diabetes data classification using stacked autoencoders in deep neural networks. Clinical Epidemiology and Global Health, 7(4), 530–535. https://doi.org/10.1016/j.cegh.2018.12.004",
        "Kayaer, K., & Yıldırım, T. (2003). Medical diagnosis on Pima Indian diabetes using general regression neural networks. Proceedings of the International Conference on Artificial Neural Networks and Neural Information Processing (ICANN/ICONIP), 181–184.",
        "Knowler, W. C., Pettitt, D. J., Saad, M. F., & Bennett, P. H. (1991). Diabetes mellitus in the Pima Indians: Incidence, risk factors and pathogenesis. Diabetes/Metabolism Reviews & Diabetes Care, 6(1), 1–27.",
        "Mitchell, T. M. (1997). Machine Learning. McGraw-Hill Science/Engineering/Math.",
        "National Institute of Diabetes and Digestive and Kidney Diseases (NIDDK). (1990). Pima Indians Diabetes Database [Dataset]. UCI Machine Learning Repository / Kaggle. https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database",
        "Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., ... & Duchesnay, E. (2011). Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, 2825–2830.",
        "Provost, F., & Fawcett, T. (2013). Data Science for Business: What You Need to Know about Data Mining and Data-Analytic Thinking. O'Reilly Media.",
        "Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). Learning representations by back-propagating errors. Nature, 323(6088), 533–536. https://doi.org/10.1038/323533a0",
        "Sisodia, D., & Sisodia, D. S. (2018). Prediction of diabetes using classification algorithms. Procedia Computer Science, 132, 1578–1585. https://doi.org/10.1016/j.procs.2018.05.122",
        "Smith, J. W., Everhart, J. E., Dickson, W. C., Knowler, W. C., & Johannes, R. S. (1988). Using the ADAP learning algorithm to forecast the onset of diabetes mellitus. Proceedings of the Annual Symposium on Computer Application in Medical Care, 261–265.",
        "World Health Organization. (2019). Classification of Diabetes Mellitus. World Health Organization. https://iris.who.int/handle/10665/325182",
        "Zou, Q., Qu, K., Luo, Y., Yin, D., Ju, Y., & Tang, H. (2018). Predicting diabetes mellitus with machine learning techniques. Frontiers in Genetics, 9, 515. https://doi.org/10.3389/fgene.2018.00515",
    ]
    for ref in refs:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.left_indent = Cm(1.0)
        p.paragraph_format.first_line_indent = Cm(-1.0)
        p.paragraph_format.space_after = Pt(5)
        p.paragraph_format.line_spacing = 1.25
        r = p.add_run(ref)
        r.font.name = "Times New Roman"
        r.font.size = Pt(11.5)

    out_path = BASE_DIR / "Laporan_Project_3_Data_Sains_Diabetes_BPNN.docx"
    doc.save(out_path)
    print(f"Laporan utama berhasil disimpan: {out_path}")


# ===========================================================================
# 4. Bangun Dokumen Produk Akhir #6: Dokumentasi Hasil Pengujian (.docx)
# ===========================================================================
def build_testing_documentation():
    doc = Document()
    setup_doc_styles(doc)
    add_page_number_footer(doc)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(12)
    r = p.add_run(
        "DOKUMENTASI HASIL PENGUJIAN MODEL DAN APLIKASI\n"
        "TUGAS PROJECT 3 — MATA KULIAH DATA SAINS\n"
        "Klasifikasi Risiko Diabetes Mellitus Menggunakan Backpropagation Neural Network"
    )
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(14)
    r.font.color.rgb = NAVY

    add_sub_heading(doc, "1. Lingkungan Pengujian")
    env_rows = [
        ["Sistem Operasi", "Windows 64-bit"],
        ["Bahasa Pemrograman", "Python 3.12.5 (.venv terisolasi)"],
        ["Pustaka Utama", "NumPy 2.5.5, Pandas 3.1.2, Scikit-Learn 1.9.1, Matplotlib 3.11.2, Seaborn 0.13.2, Streamlit 1.68.0"],
        ["Dataset Uji", "Pima Indians Diabetes Database — 768 total data (115 Validation, 116 Testing independen)"],
        ["Artefak Model Aktif", "models/best_model.joblib (Model 1: BPNN 8 → 8 → 1, Sigmoid, SGD, LR=0,01, Epoch=100)"],
    ]
    add_styled_table(doc, "Tabel 1 Spesifikasi Lingkungan Pengujian", ["Komponen", "Detail"], env_rows)

    add_sub_heading(doc, "2. Hasil Pengujian Pipeline Preprocessing")
    prep_test_rows = [
        ["PT-01", "Deteksi & konversi nilai 0 tidak valid", "652 sel bernilai 0 pada 5 fitur medis", "652 sel berhasil diubah ke NaN & diimputasi median training (0 nilai NaN tersisa)", "BERHASIL"],
        ["PT-02", "Capping outlier metode IQR pra-imputasi", "92 nilai ekstrem di luar [Q1-1,5·IQR, Q3+1,5·IQR]", "Seluruh nilai ekstrem terpotong ke batas IQR tanpa membuang baris (768 baris utuh)", "BERHASIL"],
        ["PT-03", "Verifikasi bebas kebocoran data (data leakage)", "Mean & std scaler pada subset training", "Mean=0,000 dan Std=1,000 pada X_train; parameter tidak menyentuh X_val/X_test", "BERHASIL"],
        ["PT-04", "Penyeimbangan kelas training", "Training awal 350 kelas 0 : 187 kelas 1", "Random oversampling menghasilkan 350 kelas 0 : 350 kelas 1 (total 700 baris)", "BERHASIL"],
        ["PT-05", "Ekspor dataset bersih bernilai asli", "Berkas data/diabetes_clean.csv", "768 baris × 10 kolom (8 fitur bersih + Outcome + Subset) tersimpan valid", "BERHASIL"],
    ]
    add_styled_table(
        doc,
        "Tabel 2 Hasil Pengujian Unit Pipeline Preprocessing",
        ["ID Uji", "Skenario Pengujian", "Data Masukan", "Hasil Pengamatan", "Status"],
        prep_test_rows,
        font_pt=9.5,
    )

    add_sub_heading(doc, "3. Hasil Pengujian & Evaluasi Model BPNN (Data Testing n = 116)")
    test_df = pd.read_csv(TAB_DIR / "14_perbandingan_testing.csv")
    m_rows = [
        [r["Model"], f"{r['Accuracy']*100:.2f}%", f"{r['Precision']*100:.2f}%", f"{r['Recall']*100:.2f}%", f"{r['F1-Score']:.4f}", f"{r['AUC']:.4f}"]
        for _, r in test_df.iterrows()
    ]
    add_styled_table(
        doc,
        "Tabel 3 Ringkasan Metrik Pengujian Akhir pada Data Testing (116 Sampel)",
        ["Model", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
        m_rows,
    )
    add_figure(doc, FIG_DIR / "11_confusion_matrix_terbaik.png", "Gambar 1 Confusion Matrix Model Terbaik (Model 1: TN=63, FP=12, FN=12, TP=29)", width_inches=4.2)
    add_figure(doc, FIG_DIR / "12_kurva_roc.png", "Gambar 2 Kurva ROC Pengujian Model pada Data Testing", width_inches=4.6)

    add_sub_heading(doc, "4. Pengujian Fungsional Aplikasi Web Streamlit (Black-Box Testing)")
    app_test_rows = [
        [
            "AT-01",
            "Preset & Klasifikasi Pasien Risiko Tinggi",
            "Preg=6, Gluc=148, BP=72, Skin=35, Ins=168, BMI=33,6, DPF=0,627, Age=50",
            "Menampilkan kartu merah TERINDIKASI DIABETES (Kelas 1) dengan probabilitas 84,25% (skor Sigmoid 0,8425) & grafik profil Z-score",
            "VALID",
        ],
        [
            "AT-02",
            "Preset & Klasifikasi Pasien Risiko Rendah",
            "Preg=1, Gluc=89, BP=66, Skin=23, Ins=94, BMI=28,1, DPF=0,167, Age=21",
            "Menampilkan kartu hijau TIDAK TERINDIKASI DIABETES (Kelas 0) dengan probabilitas risiko 3,74% (Non-Diabetes 96,26%)",
            "VALID",
        ],
        [
            "AT-03",
            "Penanganan Otomatis Input Nilai 0 (Belum Diukur)",
            "Pasien dengan input Insulin = 0 dan SkinThickness = 0",
            "Muncul peringatan kuning otomatis dan nilai 0 diimputasi menjadi median training (Insulin=126,0; SkinThickness=29,0)",
            "VALID",
        ],
        [
            "AT-04",
            "Transparansi Forward Propagation BPNN",
            "Membuka panel Rincian Proses Preprocessing & Forward Propagation",
            "Menampilkan tabel Z-score 8 fitur, aktivasi 8 neuron Hidden Layer (H1–H8), dan persamaan output Sigmoid yang identik 100% (selisih 0,0) dengan model",
            "VALID",
        ],
        [
            "AT-05",
            "Unduh Template & Prediksi Massal CSV",
            "Mengunggah berkas contoh_data_pasien_diabetes.csv (3 baris)",
            "Menampilkan metrik ringkasan kelas, tabel probabilitas per pasien, dan tombol unduh hasil .csv berfungsi baik",
            "VALID",
        ],
        [
            "AT-06",
            "Tab Hasil Eksperimen & Informasi Metode",
            "Navigasi ke Tab 3 dan Tab 4",
            "Seluruh KPI, tabel eksperimen 5 seed, 5 grafik evaluasi, rumus KaTeX BPNN, dan tabel referensi 8 fitur tampil utuh tanpa error",
            "VALID",
        ],
    ]
    add_styled_table(
        doc,
        "Tabel 4 Hasil Pengujian Black-Box Aplikasi Klasifikasi Diabetes",
        ["Kode Uji", "Fitur yang Diuji", "Masukan / Aksi", "Hasil Aktual", "Status"],
        app_test_rows,
        font_pt=9.2,
    )

    add_sub_heading(doc, "5. Bukti Tangkapan Layar Pengujian Aplikasi")
    add_figure(doc, SCR_DIR / "app_01_risiko_tinggi.png", "Gambar 3 Bukti Uji AT-01: Klasifikasi Pasien Risiko Tinggi (84,25%)", width_inches=5.6)
    add_figure(doc, SCR_DIR / "app_02_risiko_rendah_detail_bpnn.png", "Gambar 4 Bukti Uji AT-02 & AT-04: Klasifikasi Pasien Risiko Rendah (3,74%) dan Rincian Aktivasi Neuron BPNN", width_inches=5.6)
    add_figure(doc, SCR_DIR / "app_03_hasil_eksperimen.png", "Gambar 5 Bukti Uji AT-06: Tampilan Dashboard Evaluasi Model", width_inches=5.6)
    add_figure(doc, SCR_DIR / "app_04_metode_dan_referensi.png", "Gambar 6 Bukti Uji AT-06: Tampilan Rumus Metode BPNN & Tabel Referensi Ilmiah Fitur", width_inches=5.6)

    out_test = BASE_DIR / "Dokumentasi_Hasil_Pengujian_Project_3.docx"
    doc.save(out_test)
    print(f"Dokumentasi hasil pengujian berhasil disimpan: {out_test}")


if __name__ == "__main__":
    create_bpnn_architecture_diagram()
    create_research_flow_diagram()
    build_main_report()
    build_testing_documentation()
