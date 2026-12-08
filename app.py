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

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.preprocessing import FEATURES, ZERO_INVALID  # noqa: E402

st.set_page_config(
    page_title="Klasifikasi Diabetes - BPNN",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Styling antarmuka
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .hero-box {
        background: linear-gradient(135deg, #0f4c81 0%, #1b6ca8 100%);
        color: #ffffff;
        padding: 1.4rem 1.8rem;
        border-radius: 14px;
        margin-bottom: 1.2rem;
    }
    .hero-box h1 {
        margin: 0 0 0.35rem 0;
        font-size: 1.75rem;
        color: #ffffff;
    }
    .hero-box p {
        margin: 0;
        opacity: 0.93;
        font-size: 0.98rem;
    }
    .result-card-low {
        background-color: #ecfdf5;
        border-left: 6px solid #10b981;
        padding: 1.25rem 1.5rem;
        border-radius: 10px;
        color: #064e3b;
        margin-bottom: 1rem;
    }
    .result-card-high {
        background-color: #fef2f2;
        border-left: 6px solid #ef4444;
        padding: 1.25rem 1.5rem;
        border-radius: 10px;
        color: #7f1d1d;
        margin-bottom: 1rem;
    }
    .metric-pill {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 0.75rem 1rem;
        text-align: center;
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
        "label": "Kadar Glukosa Plasma 2 Jam (Glucose)",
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
        "label": "Ketebalan Lipatan Kulit Triseps (SkinThickness)",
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
        "label": "Kadar Insulin Serum 2 Jam (Insulin)",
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
        "label": "Indeks Massa Tubuh / Body Mass Index (BMI)",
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
        "label": "Skor Riwayat Genetik (DiabetesPedigreeFunction)",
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

# Inisialisasi nilai awal session state
for feat, val in PRESETS["median"].items():
    st.session_state.setdefault(f"inp_{feat}", val)
st.session_state.setdefault("has_predicted", True)


def apply_preset(preset_key: str):
    for feat, val in PRESETS[preset_key].items():
        st.session_state[f"inp_{feat}"] = val
    st.session_state["has_predicted"] = True


def forward_details(x_scaled: np.ndarray):
    """Ambil nilai aktivasi hidden layer dan output layer BPNN untuk transparansi proses."""
    if hasattr(model, "coefs_"):
        z1 = x_scaled @ model.coefs_[0] + model.intercepts_[0]
        if info["activation_hidden"].lower() == "sigmoid":
            a1 = 1.0 / (1.0 + np.exp(-np.clip(z1, -500, 500)))
        else:
            a1 = np.maximum(0.0, z1)
        z2 = a1 @ model.coefs_[1] + model.intercepts_[1]
        a2 = 1.0 / (1.0 + np.exp(-np.clip(z2, -500, 500)))
        return z1.ravel(), a1.ravel(), float(z2.ravel()[0]), float(a2.ravel()[0])
    # Fallback untuk BPNNNumpy
    prob = float(model.predict_proba(x_scaled)[0, 1])
    return None, None, None, prob


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🧠 Ringkasan Model Aktif")
    st.info(
        f"**Model Terbaik:** {info['best_model']}\n\n"
        f"- **Metode:** Backpropagation Neural Network\n"
        f"- **Arsitektur:** `{info['architecture']}`\n"
        f"- **Aktivasi:** {info['activation_hidden']} → {info['activation_output']}\n"
        f"- **Optimizer:** {info['optimizer'].upper()} (LR = {info['learning_rate']})\n"
        f"- **Epoch / Batch:** {info['epochs']} / {info['batch_size']}\n"
        f"- **Akurasi Testing:** {info['test_metrics']['Accuracy']*100:.2f}%\n"
        f"- **F1-Score / AUC:** {info['test_metrics']['F1-Score']:.4f} / {info['test_metrics']['AUC']:.4f}"
    )

    st.markdown("### ⚡ Contoh Data Pasien (Demo)")
    st.caption("Klik salah satu tombol di bawah untuk mengisi form secara otomatis saat demo:")
    st.button(
        "🟢 Contoh Pasien Risiko Rendah",
        on_click=apply_preset,
        args=("low_risk",),
        width="stretch",
    )
    st.button(
        "🔴 Contoh Pasien Risiko Tinggi",
        on_click=apply_preset,
        args=("high_risk",),
        width="stretch",
    )
    st.button(
        "🔄 Reset ke Nilai Median",
        on_click=apply_preset,
        args=("median",),
        width="stretch",
    )

    st.divider()
    st.caption(
        "**Catatan Akademik:** Aplikasi ini dikembangkan untuk Tugas Project 3 Mata Kuliah "
        "Data Sains sebagai alat bantu skrining berbasis data *Pima Indians Diabetes*, "
        "bukan pengganti diagnosis medis dokter."
    )

# ---------------------------------------------------------------------------
# Header Utama
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-box">
        <h1>🩺 Aplikasi Klasifikasi Risiko Diabetes Mellitus</h1>
        <p>Implementasi <b>Backpropagation Neural Network (BPNN)</b> pada Dataset Pima Indians Diabetes (UCI / NIDDK)</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_pred, tab_batch, tab_eval, tab_info = st.tabs(
    [
        "🔍 Klasifikasi Pasien",
        "📂 Prediksi Massal (CSV)",
        "📊 Hasil Eksperimen & Evaluasi",
        "📖 Informasi Metode & Referensi Fitur",
    ]
)

# ===========================================================================
# TAB 1: KLASIFIKASI PASIEN TUNGGAL
# ===========================================================================
with tab_pred:
    col_in, col_out = st.columns([1.08, 1.0], gap="large")

    with col_in:
        st.subheader("1. Input Parameter Klinis Pasien")
        st.caption(
            "Masukkan 8 fitur klinis pasien. Apabila pemeriksaan laboratorium tertentu belum tersedia "
            "(misalnya Insulin atau SkinThickness), biarkan bernilai **0** — sistem akan otomatis "
            "mengimputasinya menggunakan median data pelatihan."
        )

        fcol1, fcol2 = st.columns(2)
        raw_input = {}
        for idx, feat in enumerate(FEATURES):
            meta = FEATURE_META[feat]
            target_col = fcol1 if idx % 2 == 0 else fcol2
            with target_col:
                val = st.number_input(
                    label=f"{meta['label']} [{meta['unit']}]",
                    min_value=meta["min"],
                    max_value=meta["max"],
                    step=meta["step"],
                    format="%d" if meta["is_int"] else ("%.3f" if feat == "DiabetesPedigreeFunction" else "%.1f"),
                    help=f"{meta['desc']} | Rentang acuan: {meta['normal']}",
                    key=f"inp_{feat}",
                )
                raw_input[feat] = val

        clicked = st.button("🚀 Proses Klasifikasi BPNN", type="primary", width="stretch")
        if clicked:
            st.session_state["has_predicted"] = True

    with col_out:
        st.subheader("2. Hasil Klasifikasi & Proses BPNN")
        if st.session_state.get("has_predicted", True):
            df_in = pd.DataFrame([raw_input])[FEATURES]
            df_clean_in = prep.transform_unscaled(df_in)
            x_scaled = prep.transform(df_in)

            prob_diabetes = float(model.predict_proba(x_scaled)[0, 1])
            threshold = float(info.get("threshold", 0.5))
            pred_class = int(prob_diabetes >= threshold)

            # Deteksi fitur bernilai 0 yang otomatis diimputasi
            imputed_cols = [c for c in ZERO_INVALID if float(raw_input[c]) == 0.0]
            if imputed_cols:
                st.warning(
                    f"Nilai **0** pada `{', '.join(imputed_cols)}` terdeteksi sebagai data belum diukur "
                    "(*missing value*) dan otomatis diimputasi dengan nilai median data training."
                )

            if pred_class == 1:
                st.markdown(
                    f"""
                    <div class="result-card-high">
                        <h3 style="margin:0 0 0.3rem 0;">⚠️ TERINDIKASI DIABETES (Kelas 1)</h3>
                        <p style="margin:0;font-size:1.05rem;">
                            Probabilitas Risiko Diabetes: <b>{prob_diabetes*100:.2f}%</b>
                            (melewati ambang batas {threshold*100:.0f}%)
                        </p>
                        <p style="margin:0.45rem 0 0 0;font-size:0.9rem;">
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
                        <h3 style="margin:0 0 0.3rem 0;">✅ TIDAK TERINDIKASI DIABETES (Kelas 0)</h3>
                        <p style="margin:0;font-size:1.05rem;">
                            Probabilitas Risiko Diabetes: <b>{prob_diabetes*100:.2f}%</b>
                            (Probabilitas Non-Diabetes: <b>{(1-prob_diabetes)*100:.2f}%</b>)
                        </p>
                        <p style="margin:0.45rem 0 0 0;font-size:0.9rem;">
                            Profil pasien berada di bawah ambang batas klasifikasi ({threshold*100:.0f}%). Tetap jaga pola hidup sehat.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.progress(min(max(prob_diabetes, 0.0), 1.0), text=f"Skor Probabilitas Output Sigmoid: {prob_diabetes:.4f}")

            # Grafik perbandingan profil pasien vs rata-rata kelas
            fig, ax = plt.subplots(figsize=(6.4, 3.3))
            norm_non = prep.scaler_.transform(
                mean_cls[["Rata-rata Tidak Diabetes"]].T[FEATURES]
            ).ravel()
            norm_diab = prep.scaler_.transform(
                mean_cls[["Rata-rata Diabetes"]].T[FEATURES]
            ).ravel()
            y_pos = np.arange(len(FEATURES))
            h = 0.26
            ax.barh(y_pos - h, norm_non, height=h, label="Rata-rata Non-Diabetes", color="#4C9BE8", alpha=0.85)
            ax.barh(y_pos, norm_diab, height=h, label="Rata-rata Diabetes", color="#E8684C", alpha=0.85)
            ax.barh(y_pos + h, x_scaled.ravel(), height=h, label="Pasien Ini", color="#111827")
            ax.axvline(0, color="#64748b", lw=0.8, ls="--")
            ax.set_yticks(y_pos)
            ax.set_yticklabels(FEATURES, fontsize=8.5)
            ax.set_xlabel("Nilai Terstandardisasi (Z-Score)", fontsize=8.5)
            ax.set_title("Perbandingan Profil Pasien terhadap Rata-rata Populasi", fontsize=9.5)
            ax.legend(fontsize=7.5, loc="lower right")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            # Detail proses internal preprocessing & forward propagation BPNN
            with st.expander("🔬 Lihat Rincian Proses Preprocessing & Forward Propagation BPNN", expanded=False):
                proc_df = pd.DataFrame(
                    {
                        "Fitur": FEATURES,
                        "Input Mentah": [raw_input[f] for f in FEATURES],
                        "Setelah Imputasi & Capping": df_clean_in.iloc[0].round(3).values,
                        "Input Neuron (Z-Score)": x_scaled.ravel().round(4),
                    }
                )
                st.markdown("**Tahap A — Transformasi Preprocessing Input Layer (8 Neuron):**")
                st.dataframe(proc_df, hide_index=True, width="stretch")

                z1, a1, z2, a2 = forward_details(x_scaled)
                if a1 is not None:
                    st.markdown(
                        f"**Tahap B — Aktivasi Hidden Layer ({len(a1)} Neuron, fungsi {info['activation_hidden']}):**"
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
                        f"**Tahap C — Output Layer (1 Neuron Sigmoid):**  \n"
                        f"`z_out = {z2:.4f}`  →  `ŷ = σ(z_out) = {a2:.4f}`  →  "
                        f"Kelas Prediksi = **{pred_class}** (`{'Diabetes' if pred_class == 1 else 'Tidak Diabetes'}`)"
                    )

# ===========================================================================
# TAB 2: PREDIKSI MASSAL (BATCH CSV)
# ===========================================================================
with tab_batch:
    st.subheader("Prediksi Massal Menggunakan File CSV")
    st.write(
        "Unggah file `.csv` yang memuat 8 kolom fitur: "
        "`Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age`."
    )

    sample_csv = pd.DataFrame([PRESETS["low_risk"], PRESETS["median"], PRESETS["high_risk"]]).to_csv(index=False)
    st.download_button(
        "⬇️ Unduh Contoh Template CSV (3 Pasien)",
        data=sample_csv.encode("utf-8"),
        file_name="contoh_data_pasien_diabetes.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Pilih file CSV data pasien", type=["csv"])
    if uploaded is not None:
        df_up = pd.read_csv(uploaded)
        missing_cols = [c for c in FEATURES if c not in df_up.columns]
        if missing_cols:
            st.error(f"Kolom berikut belum ada pada file CSV Anda: {', '.join(missing_cols)}")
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
                "💾 Unduh Hasil Klasifikasi (.csv)",
                data=out_df.to_csv(index=False).encode("utf-8"),
                file_name="hasil_prediksi_diabetes_bpnn.csv",
                mime="text/csv",
                type="primary",
            )

# ===========================================================================
# TAB 3: HASIL EKSPERIMEN & EVALUASI MODEL
# ===========================================================================
with tab_eval:
    st.subheader("Perbandingan Skenario Eksperimen & Evaluasi Model")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Accuracy (Test)", f"{info['test_metrics']['Accuracy']*100:.2f}%")
    m2.metric("Precision (Test)", f"{info['test_metrics']['Precision']*100:.2f}%")
    m3.metric("Recall (Test)", f"{info['test_metrics']['Recall']*100:.2f}%")
    m4.metric("F1-Score (Test)", f"{info['test_metrics']['F1-Score']:.4f}")
    m5.metric("ROC-AUC (Test)", f"{info['test_metrics']['AUC']:.4f}")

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
        "**Kesimpulan Pemilihan Model Terbaik:** **Model 1 (Arsitektur 8 → 8 → 1, Sigmoid, SGD, LR=0,01, Epoch=100)** "
        "terpilih sebagai model terbaik karena menghasilkan rata-rata F1-Score validasi paling tinggi dan paling stabil "
        "(0,6650 ± 0,0140) serta mencapai **Akurasi 79,31%**, **F1-Score 0,7073**, dan **AUC 0,8585** pada data testing. "
        "Arsitektur yang ringkas (81 parameter) mencegah *overfitting* pada dataset berukuran 768 baris."
    )

    fig_dir = BASE_DIR / "outputs" / "figures"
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
# TAB 4: INFORMASI METODE BPNN & REFERENSI FITUR
# ===========================================================================
with tab_info:
    st.subheader("Informasi Metode Backpropagation Neural Network (BPNN)")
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
            - **Pembagian & Penyeimbangan Data:** *Stratified split* 70% training (537 data → 700 data setelah *random oversampling*), 15% validation (115 data), dan 15% testing (116 data).
            """
        )

    st.divider()
    st.subheader("Penjelasan & Referensi Ilmiah Setiap Fitur Input")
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
