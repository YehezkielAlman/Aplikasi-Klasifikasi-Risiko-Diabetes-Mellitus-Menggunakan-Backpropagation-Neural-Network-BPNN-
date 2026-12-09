"""
Aplikasi Klasifikasi Risiko Diabetes Mellitus Menggunakan Backpropagation Neural Network (BPNN)
Tugas Project 3 - Mata Kuliah Data Sains

Menjalankan aplikasi:
    .venv\\Scripts\\streamlit.exe run app.py
atau klik dua kali file run_app.bat
"""
from __future__ import annotations

import sys
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.preprocessing import FEATURES, ZERO_INVALID  # noqa: E402

st.set_page_config(
    page_title="Klasifikasi Diabetes - BPNN",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Styling antarmuka (Clinical Teal, bersih dan minimalis)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .stApp {
        background-color: #F6F8FA;
        color: #111827;
    }

    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 2rem;
        max-width: 1360px;
    }

    header[data-testid="stHeader"] {
        background-color: transparent;
    }

    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #EAEEF3;
    }
    section[data-testid="stSidebar"] .block-container {
        padding-top: 1.2rem;
    }

    .brand-header {
        display: flex;
        align-items: center;
        gap: 10px;
        padding: 0.2rem 0.2rem 0.9rem 0.2rem;
        border-bottom: 1px solid #F1F5F9;
        margin-bottom: 0.9rem;
    }
    .brand-title {
        font-size: 1.1rem;
        font-weight: 700;
        color: #1D8A73;
        line-height: 1.15;
    }
    .brand-sub {
        font-size: 0.72rem;
        color: #6B7280;
        font-weight: 500;
    }

    section[data-testid="stSidebar"] .stButton > button {
        justify-content: flex-start;
        border-radius: 9px;
        padding: 0.5rem 0.85rem;
        font-weight: 500;
        font-size: 0.88rem;
        border: 1px solid transparent;
    }
    section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
        background-color: #1D8A73;
        color: #FFFFFF;
        border-color: #1D8A73;
    }
    section[data-testid="stSidebar"] .stButton > button[kind="secondary"] {
        background-color: transparent;
        color: #475569;
    }
    section[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {
        background-color: #F1F5F9;
        color: #111827;
    }

    .stButton > button[kind="primary"] {
        background-color: #1D8A73;
        border-color: #1D8A73;
        color: #FFFFFF;
        border-radius: 9px;
        font-weight: 600;
    }
    .stButton > button[kind="primary"]:hover {
        background-color: #166E5B;
        border-color: #166E5B;
    }
    .stButton > button[kind="secondary"] {
        background-color: #FFFFFF;
        border: 1px solid #DCE3EB;
        color: #1E293B;
        border-radius: 9px;
        font-weight: 500;
    }
    .stButton > button[kind="secondary"]:hover {
        border-color: #1D8A73;
        color: #1D8A73;
        background-color: #F8FCFB;
    }

    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #EAEEF3;
        border-radius: 12px;
        padding: 0.95rem 1.1rem;
        height: 100%;
    }
    .kpi-label {
        color: #6B7280;
        font-size: 0.8rem;
        font-weight: 500;
        margin-bottom: 0.45rem;
    }
    .kpi-mid {
        display: flex;
        align-items: baseline;
        justify-content: space-between;
        gap: 8px;
        margin-bottom: 0.3rem;
    }
    .kpi-value {
        font-size: 1.32rem;
        font-weight: 700;
        color: #111827;
        line-height: 1.15;
        white-space: nowrap;
    }
    .kpi-badge {
        background-color: #E7F5F1;
        color: #1D8A73;
        font-size: 0.72rem;
        font-weight: 600;
        padding: 2px 8px;
        border-radius: 999px;
        white-space: nowrap;
    }
    .kpi-foot {
        font-size: 0.73rem;
        color: #6B7280;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }

    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #EAEEF3;
        border-radius: 12px;
        padding: 0.8rem 1rem;
    }

    .card-header {
        font-size: 1rem;
        font-weight: 600;
        color: #111827;
        margin-bottom: 0.15rem;
    }
    .card-sub {
        font-size: 0.81rem;
        color: #6B7280;
        margin-bottom: 0.85rem;
    }

    .result-card-low {
        background-color: #F6FBF9;
        border: 1px solid #CBEAE0;
        padding: 1.05rem 1.25rem;
        border-radius: 10px;
        color: #0F3D32;
        margin-bottom: 0.85rem;
    }
    .result-card-high {
        background-color: #FEF7F7;
        border: 1px solid #F6D0D0;
        padding: 1.05rem 1.25rem;
        border-radius: 10px;
        color: #6E1B1B;
        margin-bottom: 0.85rem;
    }
    .status-pill-low {
        display: inline-block;
        background-color: #DCFCE7;
        color: #15803D;
        font-size: 0.73rem;
        font-weight: 600;
        padding: 2px 9px;
        border-radius: 999px;
        margin-bottom: 0.45rem;
    }
    .status-pill-high {
        display: inline-block;
        background-color: #FEE2E2;
        color: #B91C1C;
        font-size: 0.73rem;
        font-weight: 600;
        padding: 2px 9px;
        border-radius: 999px;
        margin-bottom: 0.45rem;
    }

    .sidebar-model-box {
        background-color: #F8FAFC;
        border: 1px solid #EAEEF3;
        border-radius: 10px;
        padding: 0.85rem 0.9rem;
        font-size: 0.79rem;
        color: #334155;
    }
    .sidebar-user-box {
        display: flex;
        align-items: center;
        gap: 10px;
        background-color: #FFFFFF;
        border: 1px solid #EAEEF3;
        border-radius: 10px;
        padding: 0.6rem 0.75rem;
        margin-top: 0.75rem;
    }
    .avatar-circle {
        width: 32px;
        height: 32px;
        border-radius: 8px;
        background-color: #1D8A73;
        color: #FFFFFF;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-weight: 700;
        font-size: 0.78rem;
        flex-shrink: 0;
    }

    /* Styling input field dan label agar selalu kontras terang */
    div[data-testid="stNumberInput"] label p {
        color: #374151 !important;
        font-size: 0.82rem !important;
        font-weight: 500 !important;
    }
    div[data-testid="stNumberInput"] input {
        background-color: #F8FAFC !important;
        color: #111827 !important;
    }
    code {
        background-color: #E7F5F1 !important;
        color: #1D8A73 !important;
        padding: 2px 6px;
        border-radius: 5px;
    }

    .impact-wrap {
        display: flex;
        flex-wrap: wrap;
        gap: 6px;
        margin: 0.45rem 0 0.85rem 0;
    }
    .impact-up {
        background-color: #FEF2F2;
        border: 1px solid #FECACA;
        color: #991B1B;
        font-size: 0.75rem;
        font-weight: 500;
        padding: 4px 10px;
        border-radius: 8px;
    }
    .impact-down {
        background-color: #ECFDF5;
        border: 1px solid #A7F3D0;
        color: #065F46;
        font-size: 0.75rem;
        font-weight: 500;
        padding: 4px 10px;
        border-radius: 8px;
    }

    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #FFFFFF;
        border: 1px solid #EAEEF3 !important;
        border-radius: 12px !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Metadata & referensi ilmiah fitur (sesuai ketentuan panduan)
# ---------------------------------------------------------------------------
FEATURE_META = {
    "Pregnancies": {
        "short_label": "Kehamilan (kali)",
        "label": "Jumlah Kehamilan (Pregnancies)",
        "unit": "kali",
        "is_int": True,
        "min": 0,
        "max": 20,
        "step": 1,
        "normal": "0 – 4 kali",
        "desc": "Frekuensi kehamilan yang pernah dialami pasien.",
        "reason": "Riwayat kehamilan berulang berkaitan dengan perubahan sensitivitas insulin dan risiko diabetes gestasional yang meningkatkan peluang Diabetes Mellitus Tipe 2.",
        "ref": "American Diabetes Association (2024), Standards of Care in Diabetes; Bellamy et al. (2009), The Lancet.",
    },
    "Glucose": {
        "short_label": "Glukosa 2 Jam (mg/dL)",
        "label": "Glukosa Plasma 2 Jam (Glucose)",
        "unit": "mg/dL",
        "is_int": False,
        "min": 0.0,
        "max": 300.0,
        "step": 1.0,
        "normal": "< 140 mg/dL (normal OGTT 2 jam)",
        "desc": "Konsentrasi glukosa plasma 2 jam setelah tes toleransi glukosa oral (OGTT). Isi 0 bila tidak diukur.",
        "reason": "Indikator diagnostik utama hiperglikemia dan gangguan toleransi glukosa; memiliki korelasi tertinggi terhadap kejadian diabetes (r = 0,495).",
        "ref": "World Health Organization (2019), Classification of Diabetes Mellitus; ADA (2024).",
    },
    "BloodPressure": {
        "short_label": "Tekanan Darah (mm Hg)",
        "label": "Tekanan Darah Diastolik (BloodPressure)",
        "unit": "mm Hg",
        "is_int": False,
        "min": 0.0,
        "max": 160.0,
        "step": 1.0,
        "normal": "60 – 80 mm Hg",
        "desc": "Tekanan darah diastolik pada arteri saat jantung berelaksasi. Isi 0 bila tidak diukur.",
        "reason": "Hipertensi dan resistensi insulin saling terkait dalam sindrom metabolik dan sering ditemukan bersama pada penderita diabetes.",
        "ref": "Ferrannini & Cushman (2012), Hypertension and Diabetes, Journal of Clinical Hypertension.",
    },
    "SkinThickness": {
        "short_label": "Lipatan Kulit (mm)",
        "label": "Tebal Lipatan Kulit Triseps (SkinThickness)",
        "unit": "mm",
        "is_int": False,
        "min": 0.0,
        "max": 100.0,
        "step": 1.0,
        "normal": "15 – 30 mm",
        "desc": "Ketebalan lipatan kulit pada lengan atas bagian belakang (triseps). Isi 0 bila tidak diukur.",
        "reason": "Mengukur cadangan lemak subkutan; kelebihan jaringan adiposa memicu pelepasan asam lemak bebas yang menurunkan sensitivitas insulin.",
        "ref": "Smith et al. (1988), Using the ADAP Learning Algorithm to Forecast the Onset of Diabetes Mellitus.",
    },
    "Insulin": {
        "short_label": "Insulin Serum (mu U/ml)",
        "label": "Insulin Serum 2 Jam (Insulin)",
        "unit": "mu U/ml",
        "is_int": False,
        "min": 0.0,
        "max": 900.0,
        "step": 1.0,
        "normal": "16 – 166 mu U/ml (2 jam pasca-glukosa)",
        "desc": "Kadar hormon insulin serum 2 jam setelah pemberian beban glukosa. Isi 0 bila tidak diukur.",
        "reason": "Mencerminkan respons sel beta pankreas dan tingkat kompensasi hiperinsulinemia akibat resistensi insulin.",
        "ref": "Kahn (2003), Diabetologia — interaksi disfungsi sel beta dan resistensi insulin pada DM Tipe 2.",
    },
    "BMI": {
        "short_label": "BMI (kg/m²)",
        "label": "Indeks Massa Tubuh (BMI)",
        "unit": "kg/m²",
        "is_int": False,
        "min": 0.0,
        "max": 70.0,
        "step": 0.1,
        "normal": "18,5 – 24,9 kg/m² (obesitas ≥ 30 kg/m²)",
        "desc": "Rasio berat badan (kg) terhadap kuadrat tinggi badan (m²). Isi 0 bila tidak diukur.",
        "reason": "Obesitas merupakan faktor risiko yang dapat dimodifikasi paling kuat terhadap resistensi insulin dan DM Tipe 2 (r = 0,314).",
        "ref": "WHO Obesity and Overweight Fact Sheet; Knowler et al. (1991), Diabetes Care (studi populasi Pima).",
    },
    "DiabetesPedigreeFunction": {
        "short_label": "Riwayat Genetik (DPF)",
        "label": "Skor Riwayat Genetik (DPF)",
        "unit": "skor",
        "is_int": False,
        "min": 0.05,
        "max": 2.50,
        "step": 0.001,
        "normal": "0,08 – 0,50 (semakin tinggi = riwayat keluarga semakin kuat)",
        "desc": "Fungsi silsilah keluarga yang menghitung bobot riwayat genetik diabetes pada kerabat pasien.",
        "reason": "Faktor herediter berkontribusi besar terhadap kerentanan genetik DM Tipe 2; dirumuskan khusus pada studi Pima Indians.",
        "ref": "Smith et al. (1988), Proc. Symposium on Computer Applications in Medical Care.",
    },
    "Age": {
        "short_label": "Usia Pasien (tahun)",
        "label": "Usia Pasien (Age)",
        "unit": "tahun",
        "is_int": True,
        "min": 18,
        "max": 100,
        "step": 1,
        "normal": "≥ 21 tahun pada dataset Pima",
        "desc": "Usia pasien dalam satuan tahun.",
        "reason": "Penambahan usia menurunkan fungsi sel beta pankreas serta massa otot rangka sehingga risiko intoleransi glukosa meningkat.",
        "ref": "ADA (2024), Standards of Care in Diabetes — rekomendasi skrining risiko berdasarkan usia.",
    },
}

PRESETS = {
    "median": {
        "Pregnancies": 3,
        "Glucose": 117.0,
        "BloodPressure": 72.0,
        "SkinThickness": 29.0,
        "Insulin": 126.0,
        "BMI": 32.4,
        "DiabetesPedigreeFunction": 0.372,
        "Age": 29,
    },
    "low_risk": {
        "Pregnancies": 1,
        "Glucose": 89.0,
        "BloodPressure": 66.0,
        "SkinThickness": 23.0,
        "Insulin": 94.0,
        "BMI": 28.1,
        "DiabetesPedigreeFunction": 0.167,
        "Age": 21,
    },
    "high_risk": {
        "Pregnancies": 6,
        "Glucose": 148.0,
        "BloodPressure": 72.0,
        "SkinThickness": 35.0,
        "Insulin": 168.0,
        "BMI": 33.6,
        "DiabetesPedigreeFunction": 0.627,
        "Age": 50,
    },
}


@st.cache_resource
def load_artifact():
    model_path = BASE_DIR / "models" / "best_model.joblib"
    return joblib.load(model_path)


@st.cache_data
def load_tables():
    tab_dir = BASE_DIR / "outputs" / "tables"
    exp_df = pd.read_csv(tab_dir / "13_tabel_eksperimen_validation.csv")
    test_df = pd.read_csv(tab_dir / "14_perbandingan_testing.csv")
    mean_cls = pd.read_csv(tab_dir / "06_rata_rata_per_kelas.csv", index_col=0)
    return exp_df, test_df, mean_cls


artifact = load_artifact()
prep = artifact["preprocessor"]
model = artifact["model"]
info = artifact["info"]
exp_df, test_df, mean_cls = load_tables()

for feat, val in PRESETS["median"].items():
    st.session_state.setdefault(f"inp_{feat}", val)
st.session_state.setdefault("has_predicted", True)
st.session_state.setdefault("active_page", "dashboard")


def apply_preset(preset_key: str):
    for feat, val in PRESETS[preset_key].items():
        st.session_state[f"inp_{feat}"] = val
    st.session_state["has_predicted"] = True


def set_page(page_key: str):
    st.session_state["active_page"] = page_key


def forward_details(x_scaled: np.ndarray):
    """Ambil nilai aktivasi hidden layer dan output layer BPNN."""
    if hasattr(model, "coefs_"):
        z1 = x_scaled @ model.coefs_[0] + model.intercepts_[0]
        if info["activation_hidden"].lower() == "sigmoid":
            a1 = 1.0 / (1.0 + np.exp(-np.clip(z1, -500, 500)))
        else:
            a1 = np.maximum(0.0, z1)
        z2 = a1 @ model.coefs_[1] + model.intercepts_[1]
        a2 = 1.0 / (1.0 + np.exp(-np.clip(z2, -500, 500)))
        return z1.ravel(), a1.ravel(), float(z2.ravel()[0]), float(a2.ravel()[0])
    prob = float(model.predict_proba(x_scaled)[0, 1])
    return None, None, None, prob


def top_feature_impacts(x_scaled: np.ndarray, df_clean: pd.DataFrame, base_prob: float, top_k: int = 3):
    """Hitung kontribusi tiap fitur terhadap probabilitas BPNN dibanding rata-rata populasi (Z=0)."""
    impacts = []
    for idx, feat in enumerate(FEATURES):
        x_cf = x_scaled.copy()
        x_cf[0, idx] = 0.0
        prob_cf = float(model.predict_proba(x_cf)[0, 1])
        delta_pp = (base_prob - prob_cf) * 100.0
        val_clean = float(df_clean[feat].iloc[0])
        impacts.append(
            {
                "feat": feat,
                "val": val_clean,
                "unit": FEATURE_META[feat]["unit"],
                "z": float(x_scaled[0, idx]),
                "delta_pp": delta_pp,
            }
        )
    impacts.sort(key=lambda d: abs(d["delta_pp"]), reverse=True)
    return impacts[:top_k]


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="brand-header">
            <svg width="32" height="32" viewBox="0 0 36 36" fill="none" xmlns="http://www.w3.org/2000/svg">
                <rect width="36" height="36" rx="9" fill="#1D8A73"/>
                <path d="M11 10V26M25 10V26M11 18H25" stroke="white" stroke-width="3.4" stroke-linecap="round"/>
            </svg>
            <div>
                <div class="brand-title">BPNN Diabetes</div>
                <div class="brand-sub">Klasifikasi Risiko Klinis</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    nav_items = [
        ("dashboard", "Dashboard"),
        ("batch", "Prediksi Massal (CSV)"),
        ("eval", "Hasil Eksperimen"),
        ("info", "Metode & Referensi"),
    ]

    for key, label in nav_items:
        is_active = st.session_state["active_page"] == key
        st.button(
            label,
            key=f"nav_{key}",
            type="primary" if is_active else "secondary",
            on_click=set_page,
            args=(key,),
            width="stretch",
        )

    st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

    st.markdown(
        f"""
        <div class="sidebar-model-box">
            <div style="font-weight:600; color:#111827; margin-bottom:6px;">Model Aktif: {info['best_model']}</div>
            <div style="line-height:1.55;">
                Arsitektur: <code>{info['architecture']}</code><br>
                Aktivasi: {info['activation_hidden']} / {info['activation_output']}<br>
                Optimizer: {info['optimizer'].upper()} (LR {info['learning_rate']})<br>
                Epoch / Batch: {info['epochs']} / {info['batch_size']}<br>
                Akurasi Test: <b>{info['test_metrics']['Accuracy']*100:.2f}%</b>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="sidebar-user-box">
            <div class="avatar-circle">DS</div>
            <div>
                <div style="font-size:0.82rem; font-weight:600; color:#111827;">Data Sains TI24</div>
                <div style="font-size:0.72rem; color:#6B7280;">Project 3 • Pima Diabetes</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Header Halaman
# ---------------------------------------------------------------------------
page = st.session_state["active_page"]

page_titles = {
    "dashboard": (
        "Dashboard Klasifikasi Diabetes",
        "Skrining risiko Diabetes Mellitus menggunakan Backpropagation Neural Network (BPNN).",
    ),
    "batch": (
        "Prediksi Massal Pasien (CSV)",
        "Klasifikasi data pasien secara massal menggunakan model BPNN terlatih.",
    ),
    "eval": (
        "Hasil Eksperimen & Evaluasi Model",
        "Perbandingan 4 skenario konfigurasi BPNN, validasi 5-seed, kurva ROC, dan Confusion Matrix.",
    ),
    "info": (
        "Informasi Metode & Referensi Fitur",
        "Arsitektur Backpropagation, alur preprocessing data, dan referensi ilmiah 8 fitur klinis.",
    ),
}

h_left, h_right1, h_right2, h_right3 = st.columns([2.7, 0.95, 0.95, 0.7], vertical_alignment="center")
with h_left:
    t_main, t_sub = page_titles[page]
    st.markdown(
        f"""
        <div style="margin-bottom:0.3rem;">
            <div style="font-size:1.5rem; font-weight:700; color:#111827; line-height:1.2;">{t_main}</div>
            <div style="font-size:0.85rem; color:#6B7280; margin-top:2px;">{t_sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with h_right1:
    st.button(
        "Risiko Rendah",
        on_click=apply_preset,
        args=("low_risk",),
        type="secondary",
        width="stretch",
    )
with h_right2:
    st.button(
        "Risiko Tinggi",
        on_click=apply_preset,
        args=("high_risk",),
        type="primary",
        width="stretch",
    )
with h_right3:
    st.button(
        "Reset",
        on_click=apply_preset,
        args=("median",),
        type="secondary",
        width="stretch",
    )

st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

# ===========================================================================
# HALAMAN 1: DASHBOARD & KLASIFIKASI PASIEN TUNGGAL
# ===========================================================================
if page == "dashboard":
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            """
            <div class="kpi-card">
                <div class="kpi-label">Total Dataset</div>
                <div class="kpi-mid">
                    <span class="kpi-value">768</span>
                    <span class="kpi-badge">700 train OS</span>
                </div>
                <div class="kpi-foot">Pima Indians Diabetes (8 fitur)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Akurasi Testing</div>
                <div class="kpi-mid">
                    <span class="kpi-value">{info['test_metrics']['Accuracy']*100:.2f}%</span>
                    <span class="kpi-badge">{info['best_model']}</span>
                </div>
                <div class="kpi-foot">Data uji n = {info['n_test']} sampel</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">ROC-AUC Score</div>
                <div class="kpi-mid">
                    <span class="kpi-value">{info['test_metrics']['AUC']:.4f}</span>
                    <span class="kpi-badge">F1: {info['test_metrics']['F1-Score']:.4f}</span>
                </div>
                <div class="kpi-foot">Recall {info['test_metrics']['Recall']*100:.1f}% • Prec {info['test_metrics']['Precision']*100:.1f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Arsitektur BPNN</div>
                <div class="kpi-mid">
                    <span class="kpi-value">{info['architecture']}</span>
                    <span class="kpi-badge">81 param</span>
                </div>
                <div class="kpi-foot">{info['activation_hidden']} | {info['optimizer'].upper()} | LR {info['learning_rate']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

    col_in, col_out = st.columns([1.05, 1.05], gap="large")

    with col_in:
        with st.container(border=True):
            st.markdown(
                """
                <div class="card-header">Parameter Klinis Pasien</div>
                <div class="card-sub">
                    Masukkan 8 fitur klinis. Nilai <b>0</b> pada fitur laboratorium yang belum diukur
                    akan diimputasi otomatis menggunakan median data training.
                </div>
                """,
                unsafe_allow_html=True,
            )

            fcol1, fcol2 = st.columns(2)
            raw_input = {}
            for idx, feat in enumerate(FEATURES):
                meta = FEATURE_META[feat]
                target_col = fcol1 if idx % 2 == 0 else fcol2
                with target_col:
                    val = st.number_input(
                        label=meta["short_label"],
                        min_value=meta["min"],
                        max_value=meta["max"],
                        step=meta["step"],
                        format="%d" if meta["is_int"] else ("%.3f" if feat == "DiabetesPedigreeFunction" else "%.1f"),
                        help=f"{meta['label']}: {meta['desc']} | Acuan normal: {meta['normal']}",
                        key=f"inp_{feat}",
                    )
                    raw_input[feat] = val

            clicked = st.button("Proses Klasifikasi", type="primary", width="stretch")
            if clicked:
                st.session_state["has_predicted"] = True

    with col_out:
        with st.container(border=True):
            st.markdown(
                """
                <div class="card-header">Hasil Klasifikasi</div>
                <div class="card-sub">
                    Probabilitas output Sigmoid dan perbandingan profil pasien terhadap rata-rata populasi.
                </div>
                """,
                unsafe_allow_html=True,
            )

            if st.session_state.get("has_predicted", True):
                df_in = pd.DataFrame([raw_input])[FEATURES]
                df_clean_in = prep.transform_unscaled(df_in)
                x_scaled = prep.transform(df_in)

                prob_diabetes = float(model.predict_proba(x_scaled)[0, 1])
                threshold = float(info.get("threshold", 0.5))
                pred_class = int(prob_diabetes >= threshold)

                imputed_cols = [c for c in ZERO_INVALID if float(raw_input[c]) == 0.0]
                if imputed_cols:
                    st.warning(
                        f"Nilai 0 pada `{', '.join(imputed_cols)}` terdeteksi sebagai data belum diukur "
                        "dan diimputasi otomatis menggunakan median data training."
                    )

                if pred_class == 1:
                    st.markdown(
                        f"""
                        <div class="result-card-high">
                            <span class="status-pill-high">Risiko Tinggi (Kelas 1)</span>
                            <h3 style="margin:0 0 0.25rem 0; font-size:1.12rem;">Terindikasi Diabetes</h3>
                            <p style="margin:0; font-size:0.95rem;">
                                Probabilitas Risiko Diabetes: <b>{prob_diabetes*100:.2f}%</b>
                                (ambang batas {threshold*100:.0f}%)
                            </p>
                            <p style="margin:0.4rem 0 0 0; font-size:0.83rem; opacity:0.9;">
                                Disarankan pemeriksaan klinis lanjutan (tes HbA1c / glukosa darah puasa) oleh tenaga medis.
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f"""
                        <div class="result-card-low">
                            <span class="status-pill-low">Risiko Rendah (Kelas 0)</span>
                            <h3 style="margin:0 0 0.25rem 0; font-size:1.12rem;">Tidak Terindikasi Diabetes</h3>
                            <p style="margin:0; font-size:0.95rem;">
                                Probabilitas Risiko Diabetes: <b>{prob_diabetes*100:.2f}%</b>
                                (Non-Diabetes: <b>{(1-prob_diabetes)*100:.2f}%</b>)
                            </p>
                            <p style="margin:0.4rem 0 0 0; font-size:0.83rem; opacity:0.9;">
                                Profil pasien berada di bawah ambang batas klasifikasi ({threshold*100:.0f}%).
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                st.progress(
                    min(max(prob_diabetes, 0.0), 1.0),
                    text=f"Skor Output Sigmoid: {prob_diabetes:.4f}",
                )

                impacts = top_feature_impacts(x_scaled, df_clean_in, prob_diabetes, top_k=3)
                pills_html = []
                for imp in impacts:
                    sign = "+" if imp["delta_pp"] >= 0 else ""
                    cls = "impact-up" if imp["delta_pp"] >= 0 else "impact-down"
                    direction = "menaikkan risiko" if imp["delta_pp"] >= 0 else "menurunkan risiko"
                    val_str = f"{imp['val']:.3f}" if imp["feat"] == "DiabetesPedigreeFunction" else f"{imp['val']:.1f}"
                    disp_name = "DPF" if imp["feat"] == "DiabetesPedigreeFunction" else imp["feat"]
                    pills_html.append(
                        f"<span class='{cls}'><b>{disp_name}</b> ({val_str} {imp['unit']}): "
                        f"{sign}{imp['delta_pp']:.1f}% ({direction})</span>"
                    )
                st.markdown(
                    "<div style='font-size:0.79rem; font-weight:600; color:#374151; margin-top:0.35rem;'>"
                    "Faktor Pendorong Utama Pasien:</div>"
                    f"<div class='impact-wrap'>{''.join(pills_html)}</div>",
                    unsafe_allow_html=True,
                )

                norm_non = prep.scaler_.transform(
                    mean_cls[["Rata-rata Tidak Diabetes"]].T[FEATURES]
                ).ravel()
                norm_diab = prep.scaler_.transform(
                    mean_cls[["Rata-rata Diabetes"]].T[FEATURES]
                ).ravel()
                raw_non = mean_cls["Rata-rata Tidak Diabetes"][FEATURES].values
                raw_diab = mean_cls["Rata-rata Diabetes"][FEATURES].values
                raw_pat = df_clean_in[FEATURES].iloc[0].values

                short_map = {
                    "Pregnancies": "Pregnancies",
                    "Glucose": "Glucose",
                    "BloodPressure": "BloodPressure",
                    "SkinThickness": "SkinThickness",
                    "Insulin": "Insulin",
                    "BMI": "BMI",
                    "DiabetesPedigreeFunction": "DPF",
                    "Age": "Age",
                }
                chart_rows = []
                for idx, feat in enumerate(FEATURES):
                    unit = FEATURE_META[feat]["unit"]
                    s_feat = short_map[feat]
                    chart_rows.extend([
                        {"Fitur": s_feat, "Kategori": "Non-Diabetes", "Z-Score": round(float(norm_non[idx]), 3), "Nilai": f"{raw_non[idx]:.2f} {unit}"},
                        {"Fitur": s_feat, "Kategori": "Diabetes", "Z-Score": round(float(norm_diab[idx]), 3), "Nilai": f"{raw_diab[idx]:.2f} {unit}"},
                        {"Fitur": s_feat, "Kategori": "Pasien Ini", "Z-Score": round(float(x_scaled[0, idx]), 3), "Nilai": f"{raw_pat[idx]:.2f} {unit}"},
                    ])
                chart_df = pd.DataFrame(chart_rows)
                feat_order = [short_map[f] for f in FEATURES]
                cat_order = ["Non-Diabetes", "Diabetes", "Pasien Ini"]

                bars = (
                    alt.Chart(chart_df)
                    .mark_bar(cornerRadiusEnd=3, height=6)
                    .encode(
                        y=alt.Y("Fitur:N", sort=feat_order, title=None, axis=alt.Axis(labelColor="#334155", labelFontSize=11)),
                        yOffset=alt.YOffset("Kategori:N", sort=cat_order),
                        x=alt.X("Z-Score:Q", title="Nilai Terstandardisasi (Z-Score)", axis=alt.Axis(labelColor="#475569", titleColor="#475569", titleFontSize=11)),
                        color=alt.Color(
                            "Kategori:N",
                            sort=cat_order,
                            scale=alt.Scale(domain=cat_order, range=["#7ED6C2", "#1D8A73", "#111827"]),
                            legend=alt.Legend(orient="top", direction="horizontal", title=None, labelColor="#334155", symbolType="square"),
                        ),
                        tooltip=[
                            alt.Tooltip("Fitur:N", title="Fitur"),
                            alt.Tooltip("Kategori:N", title="Kelompok"),
                            alt.Tooltip("Nilai:N", title="Nilai Klinis"),
                            alt.Tooltip("Z-Score:Q", title="Z-Score", format=".3f"),
                        ],
                    )
                )
                zero_rule = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#94A3B8", strokeDash=[4, 4]).encode(x="x:Q")
                chart = (
                    (bars + zero_rule)
                    .properties(
                        height=285,
                        title=alt.TitleParams("Profil Pasien vs Rata-rata Populasi", fontSize=13, color="#111827", anchor="start"),
                    )
                    .configure_view(strokeWidth=0)
                    .configure_axis(gridColor="#E2E8F0", gridDash=[2, 2], domainColor="#E2E8F0")
                )
                st.altair_chart(chart, width="stretch")

                with st.expander("Rincian Preprocessing & Forward Propagation BPNN", expanded=False):
                    proc_df = pd.DataFrame(
                        {
                            "Fitur": FEATURES,
                            "Input Mentah": [raw_input[f] for f in FEATURES],
                            "Setelah Imputasi & Capping": df_clean_in.iloc[0].round(3).values,
                            "Input Neuron (Z-Score)": x_scaled.ravel().round(4),
                        }
                    )
                    st.markdown("**Preprocessing Input Layer (8 Neuron):**")
                    st.dataframe(proc_df, hide_index=True, width="stretch")

                    z1, a1, z2, a2 = forward_details(x_scaled)
                    if a1 is not None:
                        st.markdown(
                            f"**Aktivasi Hidden Layer ({len(a1)} Neuron, fungsi {info['activation_hidden']}):**"
                        )
                        hid_df = pd.DataFrame(
                            {
                                "Neuron": [f"H{i+1}" for i in range(len(a1))],
                                "Net Input (z)": np.round(z1, 4),
                                "Output Aktivasi a = σ(z)": np.round(a1, 4),
                            }
                        )
                        st.dataframe(hid_df, hide_index=True, width="stretch")
                        st.markdown(
                            f"**Output Layer (1 Neuron Sigmoid):**  \n"
                            f"`z_out = {z2:.4f}`  ->  `y_hat = σ(z_out) = {a2:.4f}`  ->  "
                            f"Kelas Prediksi = **{pred_class}** (`{'Diabetes' if pred_class == 1 else 'Tidak Diabetes'}`)"
                        )

# ===========================================================================
# HALAMAN 2: PREDIKSI MASSAL (BATCH CSV)
# ===========================================================================
elif page == "batch":
    with st.container(border=True):
        st.markdown(
            """
            <div class="card-header">Prediksi Massal Menggunakan File CSV</div>
            <div class="card-sub">
                Unggah file <code>.csv</code> yang memuat 8 kolom fitur:
                <code>Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age</code>.
            </div>
            """,
            unsafe_allow_html=True,
        )

        sample_csv = pd.DataFrame([PRESETS["low_risk"], PRESETS["median"], PRESETS["high_risk"]]).to_csv(index=False)
        st.download_button(
            "Unduh Template CSV (3 Pasien)",
            data=sample_csv.encode("utf-8"),
            file_name="contoh_data_pasien_diabetes.csv",
            mime="text/csv",
        )

        uploaded = st.file_uploader("Pilih file CSV data pasien", type=["csv"])
        if uploaded is not None:
            df_up = pd.read_csv(uploaded)
            missing_cols = [c for c in FEATURES if c not in df_up.columns]
            if missing_cols:
                st.error(f"Kolom berikut belum ada pada file CSV: {', '.join(missing_cols)}")
            else:
                x_up = prep.transform(df_up[FEATURES])
                probs_up = model.predict_proba(x_up)[:, 1]
                preds_up = (probs_up >= float(info.get("threshold", 0.5))).astype(int)

                out_df = df_up.copy()
                out_df["Probabilitas_Diabetes"] = np.round(probs_up, 4)
                out_df["Prediksi_Outcome"] = preds_up
                out_df["Label_Klasifikasi"] = np.where(preds_up == 1, "Terindikasi Diabetes", "Tidak Diabetes")

                c1, c2, c3 = st.columns(3)
                c1.metric("Total Data Pasien", len(out_df))
                c2.metric("Tidak Diabetes (Kelas 0)", int((preds_up == 0).sum()))
                c3.metric("Terindikasi Diabetes (Kelas 1)", int((preds_up == 1).sum()))

                st.dataframe(out_df, hide_index=True, width="stretch")
                st.download_button(
                    "Unduh Hasil Klasifikasi (.csv)",
                    data=out_df.to_csv(index=False).encode("utf-8"),
                    file_name="hasil_prediksi_diabetes_bpnn.csv",
                    mime="text/csv",
                    type="primary",
                )

# ===========================================================================
# HALAMAN 3: HASIL EKSPERIMEN & EVALUASI MODEL
# ===========================================================================
elif page == "eval":
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Accuracy (Test)", f"{info['test_metrics']['Accuracy']*100:.2f}%")
    m2.metric("Precision (Test)", f"{info['test_metrics']['Precision']*100:.2f}%")
    m3.metric("Recall (Test)", f"{info['test_metrics']['Recall']*100:.2f}%")
    m4.metric("F1-Score (Test)", f"{info['test_metrics']['F1-Score']:.4f}")
    m5.metric("ROC-AUC (Test)", f"{info['test_metrics']['AUC']:.4f}")

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown("#### A. Tabel Eksperimen Konfigurasi BPNN (Data Validation — 5 Seed Acak)")
        show_cols = [
            "Eksperimen",
            "Implementasi",
            "Arsitektur",
            "Aktivasi Hidden",
            "Optimizer",
            "Learning Rate",
            "Epoch",
            "Batch Size",
            "Jumlah Parameter",
            "Val Accuracy",
            "Val F1",
            "Val F1 rata2 5 seed",
            "Val F1 std 5 seed",
        ]
        st.dataframe(exp_df[show_cols].round(4), hide_index=True, width="stretch")

        st.markdown("#### B. Evaluasi Akhir pada Data Testing (n = 116 sampel)")
        st.dataframe(test_df.round(4), hide_index=True, width="stretch")

        st.success(
            "Model terbaik adalah Model 1 (Arsitektur 8 -> 8 -> 1, Sigmoid, SGD, LR=0,01, Epoch=100) "
            "dengan rata-rata F1-Score validasi 0,6650 ± 0,0140 serta Akurasi 79,31%, F1-Score 0,7073, "
            "dan AUC 0,8585 pada data testing."
        )

    fig_dir = BASE_DIR / "outputs" / "figures"
    with st.container(border=True):
        gcol1, gcol2 = st.columns(2)
        with gcol1:
            if (fig_dir / "11_confusion_matrix_terbaik.png").exists():
                st.image(
                    str(fig_dir / "11_confusion_matrix_terbaik.png"),
                    caption="Confusion Matrix Model Terbaik (Model 1) pada Data Testing",
                    width="stretch",
                )
        with gcol2:
            if (fig_dir / "12_kurva_roc.png").exists():
                st.image(
                    str(fig_dir / "12_kurva_roc.png"),
                    caption="Perbandingan Kurva ROC seluruh Model pada Data Testing",
                    width="stretch",
                )

        if (fig_dir / "09_kurva_training.png").exists():
            st.image(
                str(fig_dir / "09_kurva_training.png"),
                caption="Kurva Loss dan Akurasi Pelatihan vs Validasi pada Keempat Eksperimen BPNN",
                width="stretch",
            )

        gcol3, gcol4 = st.columns(2)
        with gcol3:
            if (fig_dir / "13_perbandingan_metrik.png").exists():
                st.image(
                    str(fig_dir / "13_perbandingan_metrik.png"),
                    caption="Perbandingan Metrik Evaluasi pada Data Testing",
                    width="stretch",
                )
        with gcol4:
            if (fig_dir / "14_stabilitas_seed.png").exists():
                st.image(
                    str(fig_dir / "14_stabilitas_seed.png"),
                    caption="Stabilitas F1-Score Validation pada 5 Seed Acak",
                    width="stretch",
                )

# ===========================================================================
# HALAMAN 4: INFORMASI METODE BPNN & REFERENSI FITUR
# ===========================================================================
elif page == "info":
    with st.container(border=True):
        icol1, icol2 = st.columns(2, gap="large")
        with icol1:
            st.markdown(
                """
                **Alur Kerja Algoritma Backpropagation:**
                1. **Inisialisasi Bobot:** Bobot $W^{[l]}$ dan bias $b^{[l]}$ diinisialisasi secara acak terkontrol.
                2. **Forward Propagation:** Sinyal dari 8 neuron input diteruskan ke *hidden layer* (8 neuron) dan *output layer* (1 neuron) menggunakan fungsi aktivasi Sigmoid $\\sigma(z) = \\frac{1}{1+e^{-z}}$.
                3. **Perhitungan Error (Loss):** Selisih prediksi $\\hat{y}$ terhadap label aktual $y$ dihitung menggunakan *Binary Cross-Entropy Loss*:
                   $$\\mathcal{L}(y, \\hat{y}) = -\\frac{1}{m}\\sum_{i=1}^{m}\\left[y_i\\ln(\\hat{y}_i) + (1-y_i)\\ln(1-\\hat{y}_i)\\right]$$
                4. **Backward Propagation:** Gradien error dirambatkan mundur dari *output layer* ke *hidden layer* menggunakan aturan rantai (*chain rule*).
                5. **Pembaruan Bobot:** Bobot dan bias diperbarui pada setiap *mini-batch* (16 data) dengan *Stochastic Gradient Descent* ($W \\leftarrow W - \\eta \\cdot \\nabla W$, $\\eta = 0{,}01$) selama 100 *epoch*.
                """
            )
        with icol2:
            st.markdown(
                """
                **Alur Data Preprocessing:**
                - **Sumber Dataset:** *Pima Indians Diabetes Database* — National Institute of Diabetes and Digestive and Kidney Diseases (NIDDK), tersedia melalui UCI Machine Learning Repository & Kaggle (768 baris, 8 fitur input, 1 target biner `Outcome`).
                - **Penanganan Nilai 0 Tidak Valid:** Nilai `0` pada `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, dan `BMI` diubah menjadi `NaN` lalu diimputasi menggunakan **median data training**.
                - **Penanganan Outlier:** *Winsorizing / Capping* berbasis *Interquartile Range* ($Q_1 - 1{,}5\\text{ IQR}$ s.d. $Q_3 + 1{,}5\\text{ IQR}$) yang dihitung sebelum imputasi.
                - **Standardisasi:** Transformasi *Z-score* (`StandardScaler`) berdasarkan rata-rata dan simpangan baku data training.
                - **Pembagian & Penyeimbangan Data:** *Stratified split* 70% training (537 data -> 700 data setelah *random oversampling*), 15% validation (115 data), dan 15% testing (116 data).
                """
            )

    with st.container(border=True):
        st.markdown("#### Penjelasan & Referensi Ilmiah Setiap Fitur Input")
        ref_rows = []
        for feat in FEATURES:
            m = FEATURE_META[feat]
            ref_rows.append(
                {
                    "Fitur": feat,
                    "Satuan": m["unit"],
                    "Penjelasan Variabel": m["desc"],
                    "Alasan Pemilihan Fitur": m["reason"],
                    "Referensi Pendukung": m["ref"],
                }
            )
        st.dataframe(pd.DataFrame(ref_rows), hide_index=True, width="stretch")
