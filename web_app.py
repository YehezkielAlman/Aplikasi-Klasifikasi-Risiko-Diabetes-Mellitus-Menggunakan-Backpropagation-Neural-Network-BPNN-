"""
Custom Web Application — Klasifikasi Risiko Diabetes Mellitus (BPNN)
Backend API berbasis Starlette + Uvicorn, menggunakan model & pipeline preprocessing
dari `models/best_model.joblib` dan `src/preprocessing.py`.

Menjalankan aplikasi:
    python web_app.py
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from starlette.applications import Starlette
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

DEFAULT_FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
DEFAULT_ZERO_INVALID = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

try:
    from src.preprocessing import FEATURES, ZERO_INVALID  # noqa: E402
except ImportError:
    FEATURES = DEFAULT_FEATURES
    ZERO_INVALID = DEFAULT_ZERO_INVALID


class _BundleScaler:
    def __init__(self, mean: list[float], scale: list[float]):
        self.mean_ = np.asarray(mean, dtype=float)
        self.scale_ = np.asarray(scale, dtype=float)

    def transform(self, X) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        return (arr - self.mean_) / self.scale_


class _BundlePreprocessor:
    def __init__(self, bundle: dict):
        self.medians_ = pd.Series(bundle["medians"])[FEATURES]
        self.lower_ = pd.Series(bundle["lower"])[FEATURES]
        self.upper_ = pd.Series(bundle["upper"])[FEATURES]
        self.scaler_ = _BundleScaler(bundle["scaler_mean"], bundle["scaler_scale"])

    @staticmethod
    def zero_to_nan(X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X[ZERO_INVALID] = X[ZERO_INVALID].replace(0, np.nan)
        return X

    def transform_unscaled(self, X: pd.DataFrame) -> pd.DataFrame:
        X = self.zero_to_nan(X[FEATURES])
        X = X.fillna(self.medians_)
        return X.clip(lower=self.lower_, upper=self.upper_, axis=1)

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return self.scaler_.transform(self.transform_unscaled(X))


class _BundleBPNN:
    def __init__(self, bundle: dict):
        self.coefs_ = [np.asarray(c, dtype=float) for c in bundle["coefs"]]
        self.intercepts_ = [np.asarray(b, dtype=float) for b in bundle["intercepts"]]
        self.act_hidden = bundle["info"].get("activation_hidden", "Sigmoid").lower()

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        a = np.asarray(X, dtype=float)
        for idx, (w, b) in enumerate(zip(self.coefs_, self.intercepts_)):
            z = a @ w + b
            if idx == len(self.coefs_) - 1 or self.act_hidden == "sigmoid":
                a = self._sigmoid(z)
            else:
                a = np.maximum(0.0, z)
        p = a.ravel()
        return np.column_stack([1.0 - p, p])


def _load_artifacts():
    joblib_path = BASE_DIR / "models" / "best_model.joblib"
    if joblib_path.exists():
        try:
            import joblib

            art = joblib.load(joblib_path)
            return art["preprocessor"], art["model"], art["info"]
        except Exception:
            pass
    bundle = json.loads((BASE_DIR / "models" / "model_bundle.json").read_text(encoding="utf-8"))
    return _BundlePreprocessor(bundle), _BundleBPNN(bundle), bundle["info"]


# ---------------------------------------------------------------------------
# Muat artefak model & tabel evaluasi saat startup
# ---------------------------------------------------------------------------
PREP, MODEL, INFO = _load_artifacts()

TAB_DIR = BASE_DIR / "outputs" / "tables"
EXP_DF = pd.read_csv(TAB_DIR / "13_tabel_eksperimen_validation.csv")
TEST_DF = pd.read_csv(TAB_DIR / "14_perbandingan_testing.csv")
MEAN_CLS = pd.read_csv(TAB_DIR / "06_rata_rata_per_kelas.csv", index_col=0)
CLEAN_SUMMARY = pd.read_csv(TAB_DIR / "10b_ringkasan_cleaning.csv")
SPLIT_SUMMARY = pd.read_csv(TAB_DIR / "09_pembagian_data.csv")

FEATURE_META = [
    {
        "key": "Pregnancies",
        "short": "Pregnancies",
        "label": "Jumlah Kehamilan",
        "unit": "kali",
        "step": "1",
        "min": 0,
        "max": 20,
        "normal": "0 - 4 kali",
        "desc": "Frekuensi kehamilan yang pernah dialami pasien.",
        "reason": "Riwayat kehamilan berulang berkaitan dengan perubahan sensitivitas insulin dan risiko diabetes gestasional yang meningkatkan peluang Diabetes Mellitus Tipe 2.",
        "ref": "Rahayu & Rodiani (2021); PERKENI (2021).",
    },
    {
        "key": "Glucose",
        "short": "Glucose",
        "label": "Glukosa Plasma 2 Jam",
        "unit": "mg/dL",
        "step": "1",
        "min": 0,
        "max": 300,
        "normal": "< 140 mg/dL",
        "desc": "Konsentrasi glukosa plasma 2 jam setelah tes toleransi glukosa oral (OGTT). Isi 0 bila tidak diukur.",
        "reason": "Indikator diagnostik utama hiperglikemia dan gangguan toleransi glukosa; memiliki korelasi tertinggi terhadap kejadian diabetes (r = 0,495).",
        "ref": "PERKENI (2021); Syahputra & Harahap (2025), Jurnal Mars.",
    },
    {
        "key": "BloodPressure",
        "short": "BloodPressure",
        "label": "Tekanan Darah Diastolik",
        "unit": "mm Hg",
        "step": "1",
        "min": 0,
        "max": 160,
        "normal": "60 - 80 mm Hg",
        "desc": "Tekanan darah diastolik pada arteri saat jantung berelaksasi. Isi 0 bila tidak diukur.",
        "reason": "Hipertensi dan resistensi insulin saling terkait dalam sindrom metabolik dan sering ditemukan bersama pada penderita diabetes.",
        "ref": "Lestari, Zulkarnain, & Sijid (2021).",
    },
    {
        "key": "SkinThickness",
        "short": "SkinThickness",
        "label": "Tebal Lipatan Kulit",
        "unit": "mm",
        "step": "1",
        "min": 0,
        "max": 100,
        "normal": "15 - 30 mm",
        "desc": "Ketebalan lipatan kulit pada lengan atas bagian belakang (triseps). Isi 0 bila tidak diukur.",
        "reason": "Mengukur cadangan lemak subkutan; kelebihan jaringan adiposa memicu pelepasan asam lemak bebas yang menurunkan sensitivitas insulin.",
        "ref": "Wardhana et al. (2024), SEMNASA; Inonu et al. (2025), Jurnal EXPERT.",
    },
    {
        "key": "Insulin",
        "short": "Insulin",
        "label": "Insulin Serum 2 Jam",
        "unit": "mu U/ml",
        "step": "1",
        "min": 0,
        "max": 900,
        "normal": "16 - 166 mu U/ml",
        "desc": "Kadar hormon insulin serum 2 jam setelah pemberian beban glukosa. Isi 0 bila tidak diukur.",
        "reason": "Mencerminkan respons sel beta pankreas dan tingkat kompensasi hiperinsulinemia akibat resistensi insulin.",
        "ref": "Kemenkes RI (2022), PNPK DM Tipe 2; Lestari et al. (2021).",
    },
    {
        "key": "BMI",
        "short": "BMI",
        "label": "Indeks Massa Tubuh (BMI)",
        "unit": "kg/m2",
        "step": "0.1",
        "min": 0,
        "max": 70,
        "normal": "18.5 - 24.9 kg/m2",
        "desc": "Rasio berat badan (kg) terhadap kuadrat tinggi badan (m2). Isi 0 bila tidak diukur.",
        "reason": "Obesitas merupakan faktor risiko yang dapat dimodifikasi paling kuat terhadap resistensi insulin dan DM Tipe 2 (r = 0,314).",
        "ref": "Tandra (2021); Jejak Digital (2025).",
    },
    {
        "key": "DiabetesPedigreeFunction",
        "short": "DPF",
        "label": "Riwayat Genetik (DPF)",
        "unit": "skor",
        "step": "0.001",
        "min": 0.05,
        "max": 2.5,
        "normal": "0.08 - 0.50",
        "desc": "Fungsi silsilah keluarga yang menghitung bobot riwayat genetik diabetes pada kerabat pasien.",
        "reason": "Faktor herediter berkontribusi besar terhadap kerentanan genetik DM Tipe 2; dirumuskan khusus pada studi Pima Indians.",
        "ref": "Susilawati & Rahmawati (2021).",
    },
    {
        "key": "Age",
        "short": "Age",
        "label": "Usia Pasien",
        "unit": "tahun",
        "step": "1",
        "min": 18,
        "max": 100,
        "normal": ">= 21 tahun",
        "desc": "Usia pasien dalam satuan tahun.",
        "reason": "Penambahan usia menurunkan fungsi sel beta pankreas serta massa otot rangka sehingga risiko intoleransi glukosa meningkat.",
        "ref": "Milita, Handayani, & Setiaji (2021), JKK; PERKENI (2021).",
    },
]

META_BY_KEY = {m["key"]: m for m in FEATURE_META}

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

NORM_NON = PREP.scaler_.transform(MEAN_CLS[["Rata-rata Tidak Diabetes"]].T[FEATURES]).ravel()
NORM_DIAB = PREP.scaler_.transform(MEAN_CLS[["Rata-rata Diabetes"]].T[FEATURES]).ravel()
RAW_NON = MEAN_CLS["Rata-rata Tidak Diabetes"][FEATURES].values
RAW_DIAB = MEAN_CLS["Rata-rata Diabetes"][FEATURES].values


def compute_forward_details(x_scaled: np.ndarray) -> dict:
    if hasattr(MODEL, "coefs_"):
        z1 = x_scaled @ MODEL.coefs_[0] + MODEL.intercepts_[0]
        if INFO["activation_hidden"].lower() == "sigmoid":
            a1 = 1.0 / (1.0 + np.exp(-np.clip(z1, -500, 500)))
        else:
            a1 = np.maximum(0.0, z1)
        z2 = a1 @ MODEL.coefs_[1] + MODEL.intercepts_[1]
        a2 = 1.0 / (1.0 + np.exp(-np.clip(z2, -500, 500)))
        return {
            "hidden_neurons": [
                {"neuron": f"H{i+1}", "z": round(float(z1.ravel()[i]), 4), "a": round(float(a1.ravel()[i]), 4)}
                for i in range(len(a1.ravel()))
            ],
            "z_out": round(float(z2.ravel()[0]), 4),
            "y_hat": round(float(a2.ravel()[0]), 4),
        }
    return {"hidden_neurons": [], "z_out": None, "y_hat": round(float(MODEL.predict_proba(x_scaled)[0, 1]), 4)}


def compute_impacts(x_scaled: np.ndarray, df_clean: pd.DataFrame, base_prob: float) -> list[dict]:
    impacts = []
    for idx, feat in enumerate(FEATURES):
        x_cf = x_scaled.copy()
        x_cf[0, idx] = 0.0
        prob_cf = float(MODEL.predict_proba(x_cf)[0, 1])
        delta_pp = (base_prob - prob_cf) * 100.0
        impacts.append(
            {
                "key": feat,
                "short": META_BY_KEY[feat]["short"],
                "unit": META_BY_KEY[feat]["unit"],
                "value": round(float(df_clean[feat].iloc[0]), 3),
                "z_score": round(float(x_scaled[0, idx]), 3),
                "delta_pp": round(delta_pp, 2),
            }
        )
    impacts.sort(key=lambda d: abs(d["delta_pp"]), reverse=True)
    return impacts[:3]


# ---------------------------------------------------------------------------
# Route Handlers
# ---------------------------------------------------------------------------
GITHUB_RAW_BASE = (
    "https://raw.githubusercontent.com/YehezkielAlman/"
    "Aplikasi-Klasifikasi-Risiko-Diabetes-Mellitus-Menggunakan-Backpropagation-Neural-Network-BPNN-/main"
)
_CACHED_INDEX_HTML: str | None = None


async def index(request):
    global _CACHED_INDEX_HTML
    local_html = BASE_DIR / "web" / "index.html"
    if local_html.is_file():
        return FileResponse(local_html)
    if _CACHED_INDEX_HTML is None:
        import urllib.request

        with urllib.request.urlopen(f"{GITHUB_RAW_BASE}/web/index.html", timeout=15) as resp:
            _CACHED_INDEX_HTML = resp.read().decode("utf-8")
    return HTMLResponse(_CACHED_INDEX_HTML)


async def api_overview(request):
    weights_payload = None
    if hasattr(MODEL, "coefs_"):
        weights_payload = {
            "W1": np.round(MODEL.coefs_[0], 4).tolist(),
            "b1": np.round(MODEL.intercepts_[0], 4).tolist(),
            "W2": np.round(MODEL.coefs_[1], 4).tolist(),
            "b2": np.round(MODEL.intercepts_[1], 4).tolist(),
        }
    return JSONResponse(
        {
            "info": INFO,
            "features": FEATURE_META,
            "presets": PRESETS,
            "experiments": EXP_DF.round(4).to_dict(orient="records"),
            "testing": TEST_DF.round(4).to_dict(orient="records"),
            "cleaning_summary": CLEAN_SUMMARY.to_dict(orient="records"),
            "split_summary": SPLIT_SUMMARY.to_dict(orient="records"),
            "network_weights": weights_payload,
        }
    )


async def api_predict(request):
    try:
        payload = await request.json()
        raw_row = {feat: float(payload[feat]) for feat in FEATURES}
        default_thr = float(INFO.get("threshold", 0.5))
        thr_val = float(payload.get("threshold", default_thr))
        threshold = max(0.10, min(0.90, thr_val))
    except Exception as exc:
        return JSONResponse({"error": f"Input tidak valid: {exc}"}, status_code=400)

    df_in = pd.DataFrame([raw_row])[FEATURES]
    df_clean = PREP.transform_unscaled(df_in)
    x_scaled = PREP.transform(df_in)

    prob = float(MODEL.predict_proba(x_scaled)[0, 1])
    pred_class = int(prob >= threshold)
    imputed_cols = [c for c in ZERO_INVALID if float(raw_row[c]) == 0.0]

    profile = []
    for idx, feat in enumerate(FEATURES):
        profile.append(
            {
                "key": feat,
                "short": META_BY_KEY[feat]["short"],
                "unit": META_BY_KEY[feat]["unit"],
                "raw": round(float(raw_row[feat]), 3),
                "clean": round(float(df_clean[feat].iloc[0]), 3),
                "z_patient": round(float(x_scaled[0, idx]), 3),
                "z_non_diabetes": round(float(NORM_NON[idx]), 3),
                "z_diabetes": round(float(NORM_DIAB[idx]), 3),
                "raw_non_diabetes": round(float(RAW_NON[idx]), 2),
                "raw_diabetes": round(float(RAW_DIAB[idx]), 2),
            }
        )

    return JSONResponse(
        {
            "probability": round(prob, 6),
            "probability_pct": round(prob * 100.0, 2),
            "non_diabetes_pct": round((1.0 - prob) * 100.0, 2),
            "threshold": threshold,
            "pred_class": pred_class,
            "label": "Terindikasi Diabetes" if pred_class == 1 else "Tidak Terindikasi Diabetes",
            "imputed_cols": imputed_cols,
            "impacts": compute_impacts(x_scaled, df_clean, prob),
            "profile": profile,
            "forward": compute_forward_details(x_scaled),
        }
    )


async def api_predict_batch(request):
    form = await request.form()
    upload = form.get("file")
    if upload is None:
        return JSONResponse({"error": "File CSV tidak ditemukan."}, status_code=400)
    raw_bytes = await upload.read()
    try:
        df_up = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        return JSONResponse({"error": f"Gagal membaca CSV: {exc}"}, status_code=400)

    missing_cols = [c for c in FEATURES if c not in df_up.columns]
    if missing_cols:
        return JSONResponse(
            {"error": f"Kolom berikut belum ada pada file CSV: {', '.join(missing_cols)}"},
            status_code=400,
        )

    x_up = PREP.transform(df_up[FEATURES])
    probs_up = MODEL.predict_proba(x_up)[:, 1]
    try:
        thr_form = float(form.get("threshold", INFO.get("threshold", 0.5)))
    except Exception:
        thr_form = float(INFO.get("threshold", 0.5))
    thr_form = max(0.10, min(0.90, thr_form))
    preds_up = (probs_up >= thr_form).astype(int)

    out_df = df_up.copy()
    out_df["Probabilitas_Diabetes"] = np.round(probs_up, 4)
    out_df["Prediksi_Outcome"] = preds_up
    out_df["Label_Klasifikasi"] = np.where(preds_up == 1, "Terindikasi Diabetes", "Tidak Diabetes")

    return JSONResponse(
        {
            "total": int(len(out_df)),
            "negative": int((preds_up == 0).sum()),
            "positive": int((preds_up == 1).sum()),
            "columns": list(out_df.columns),
            "rows": out_df.head(200).to_dict(orient="records"),
            "csv_text": out_df.to_csv(index=False),
        }
    )


async def api_template_csv(request):
    sample_csv = pd.DataFrame([PRESETS["low_risk"], PRESETS["median"], PRESETS["high_risk"]]).to_csv(index=False)
    return Response(
        content=sample_csv,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="contoh_data_pasien_diabetes.csv"'},
    )


FIG_DIR = BASE_DIR / "outputs" / "figures"
GITHUB_FIG_BASE = f"{GITHUB_RAW_BASE}/outputs/figures"


async def github_figure_redirect(request):
    file_path = request.path_params["file_path"].lstrip("/")
    return RedirectResponse(f"{GITHUB_FIG_BASE}/{file_path}", status_code=307)


routes = [
    Route("/", index),
    Route("/api/overview", api_overview),
    Route("/api/predict", api_predict, methods=["POST"]),
    Route("/api/predict-batch", api_predict_batch, methods=["POST"]),
    Route("/api/template-csv", api_template_csv),
    Mount("/figures", StaticFiles(directory=str(FIG_DIR)), name="figures")
    if FIG_DIR.is_dir()
    else Route("/figures/{file_path:path}", github_figure_redirect),
]

app = Starlette(routes=routes)

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8501, log_level="info")
