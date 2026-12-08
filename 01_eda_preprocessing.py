"""
TAHAP 2 - Data Understanding (EDA) & Preprocessing
Dataset : Pima Indians Diabetes Database (diabetes.csv)
Output  : outputs/figures/*.png, outputs/tables/*.csv, data/processed/*.csv
Jalankan: .venv\\Scripts\\python.exe 01_eda_preprocessing.py
"""
import os
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.preprocessing import (
    FEATURES,
    TARGET,
    ZERO_INVALID,
    DiabetesPreprocessor,
    random_oversample,
    split_data,
)

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

DATA_PATH = "diabetes.csv"
FIG = "outputs/figures"
TAB = "outputs/tables"
PROC = "data/processed"
for d in (FIG, TAB, PROC):
    os.makedirs(d, exist_ok=True)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name), dpi=150)
    plt.close(fig)


print("=" * 70)
print("1. DATA UNDERSTANDING")
print("=" * 70)
df = pd.read_csv(DATA_PATH)
print(f"Jumlah baris : {df.shape[0]}")
print(f"Jumlah kolom : {df.shape[1]}  (8 fitur + 1 target)")
print("\nTipe data:")
print(df.dtypes.to_string())

# Statistik deskriptif
desc = df.describe().T
desc.to_csv(os.path.join(TAB, "01_statistik_deskriptif.csv"))
print("\nStatistik deskriptif:")
print(desc.round(3).to_string())

# Distribusi kelas
cls = df[TARGET].value_counts().sort_index()
cls_tab = pd.DataFrame(
    {"Kelas": ["0 - Tidak Diabetes", "1 - Diabetes"], "Jumlah": cls.values,
     "Persentase (%)": (cls.values / len(df) * 100).round(2)}
)
cls_tab.to_csv(os.path.join(TAB, "02_distribusi_kelas.csv"), index=False)
print("\nDistribusi kelas:")
print(cls_tab.to_string(index=False))

fig, ax = plt.subplots(figsize=(6, 4))
bars = ax.bar(["Tidak Diabetes (0)", "Diabetes (1)"], cls.values, color=["#4C9BE8", "#E8684C"])
for b, v in zip(bars, cls.values):
    ax.text(b.get_x() + b.get_width() / 2, v + 5, f"{v} ({v/len(df)*100:.1f}%)", ha="center")
ax.set_title("Distribusi Kelas Target (Outcome)")
ax.set_ylabel("Jumlah data")
save(fig, "01_distribusi_kelas.png")

print("\n" + "=" * 70)
print("2. PEMERIKSAAN KUALITAS DATA")
print("=" * 70)
na = df.isna().sum()
print(f"Missing value eksplisit (NaN): {int(na.sum())}")
n_dup = int(df.duplicated().sum())
print(f"Data duplikat               : {n_dup}")

zero_tab = pd.DataFrame(
    {"Fitur": ZERO_INVALID,
     "Jumlah nilai 0": [int((df[c] == 0).sum()) for c in ZERO_INVALID]}
)
zero_tab["Persentase (%)"] = (zero_tab["Jumlah nilai 0"] / len(df) * 100).round(2)
zero_tab.to_csv(os.path.join(TAB, "03_nilai_nol_tidak_valid.csv"), index=False)
print("\nNilai 0 yang tidak valid secara medis (dianggap missing value):")
print(zero_tab.to_string(index=False))

fig, ax = plt.subplots(figsize=(7, 4))
ax.barh(zero_tab["Fitur"], zero_tab["Jumlah nilai 0"], color="#E8A44C")
for i, (v, p) in enumerate(zip(zero_tab["Jumlah nilai 0"], zero_tab["Persentase (%)"])):
    ax.text(v + 3, i, f"{v} ({p}%)", va="center")
ax.set_title("Jumlah Nilai 0 Tidak Valid per Fitur")
ax.set_xlabel("Jumlah data")
ax.set_xlim(0, zero_tab["Jumlah nilai 0"].max() * 1.25)
save(fig, "02_nilai_nol.png")

# Outlier (IQR) pada data mentah setelah 0 -> NaN
tmp = DiabetesPreprocessor.zero_to_nan(df[FEATURES])
q1, q3 = tmp.quantile(0.25), tmp.quantile(0.75)
iqr = q3 - q1
out_cnt = ((tmp < q1 - 1.5 * iqr) | (tmp > q3 + 1.5 * iqr)).sum()
out_tab = pd.DataFrame({"Fitur": FEATURES, "Jumlah outlier (IQR)": out_cnt.values.astype(int)})
out_tab.to_csv(os.path.join(TAB, "04_outlier_iqr.csv"), index=False)
print("\nJumlah outlier per fitur (metode IQR 1.5x):")
print(out_tab.to_string(index=False))

print("\n" + "=" * 70)
print("3. VISUALISASI EDA")
print("=" * 70)
# Histogram per fitur berdasarkan kelas
fig, axes = plt.subplots(2, 4, figsize=(16, 7))
for ax, col in zip(axes.ravel(), FEATURES):
    sns.histplot(data=df, x=col, hue=TARGET, kde=True, ax=ax, palette=["#4C9BE8", "#E8684C"],
                 element="step", stat="density", common_norm=False)
    ax.set_title(col)
save(fig, "03_histogram_fitur.png")

# Boxplot (data mentah)
fig, axes = plt.subplots(2, 4, figsize=(16, 7))
for ax, col in zip(axes.ravel(), FEATURES):
    sns.boxplot(data=df, x=TARGET, y=col, ax=ax, palette=["#4C9BE8", "#E8684C"])
    ax.set_title(col)
save(fig, "04_boxplot_fitur.png")

# Korelasi
corr = tmp.assign(Outcome=df[TARGET]).corr()
corr.to_csv(os.path.join(TAB, "05_korelasi.csv"))
fig, ax = plt.subplots(figsize=(9, 7))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
ax.set_title("Matriks Korelasi Pearson (nilai 0 tidak valid diabaikan)")
save(fig, "05_heatmap_korelasi.png")

corr_target = corr[TARGET].drop(TARGET).sort_values(ascending=False)
print("Korelasi tiap fitur terhadap Outcome:")
print(corr_target.round(3).to_string())
fig, ax = plt.subplots(figsize=(7, 4))
ax.barh(corr_target.index[::-1], corr_target.values[::-1], color="#6A5ACD")
ax.set_title("Korelasi Fitur terhadap Outcome")
ax.set_xlabel("Koefisien korelasi Pearson")
save(fig, "06_korelasi_target.png")

# Rata-rata fitur per kelas
mean_cls = tmp.assign(Outcome=df[TARGET]).groupby(TARGET).mean().T
mean_cls.columns = ["Rata-rata Tidak Diabetes", "Rata-rata Diabetes"]
mean_cls.to_csv(os.path.join(TAB, "06_rata_rata_per_kelas.csv"))
print("\nRata-rata fitur per kelas:")
print(mean_cls.round(2).to_string())

print("\n" + "=" * 70)
print("4. PREPROCESSING")
print("=" * 70)
df_clean = df.drop_duplicates()
print(f"[a] Hapus duplikat      : {len(df) - len(df_clean)} baris dihapus -> {len(df_clean)} baris")

X_train, X_val, X_test, y_train, y_val, y_test = split_data(df_clean)
split_tab = pd.DataFrame({
    "Subset": ["Training", "Validation", "Testing"],
    "Jumlah": [len(y_train), len(y_val), len(y_test)],
    "Persentase (%)": [round(len(s) / len(df_clean) * 100, 1) for s in (y_train, y_val, y_test)],
    "Kelas 0": [int((s == 0).sum()) for s in (y_train, y_val, y_test)],
    "Kelas 1": [int((s == 1).sum()) for s in (y_train, y_val, y_test)],
})
print("[b] Pembagian data (stratified, random_state=42):")
print(split_tab.to_string(index=False))

prep = DiabetesPreprocessor().fit(X_train)
print("\n[c] Nilai 0 tidak valid -> NaN, diimputasi median data TRAINING:")
print(prep.medians_[ZERO_INVALID].round(3).to_string())
print("\n[d] Batas capping IQR (dari data training):")
bounds = pd.DataFrame({"Batas bawah": prep.lower_, "Batas atas": prep.upper_})
bounds.to_csv(os.path.join(TAB, "07_batas_capping_iqr.csv"))
print(bounds.round(3).to_string())
print("\n[e] StandardScaler: mean & std dari data training")
scaler_tab = pd.DataFrame({"Mean": prep.scaler_.mean_, "Std": prep.scaler_.scale_}, index=FEATURES)
scaler_tab.to_csv(os.path.join(TAB, "08_parameter_scaler.csv"))
print(scaler_tab.round(3).to_string())

Xtr = prep.transform(X_train)
Xva = prep.transform(X_val)
Xte = prep.transform(X_test)
Xtr_os, ytr_os = random_oversample(Xtr, y_train.values)
print(f"\n[f] Random oversampling (training saja): {len(y_train)} -> {len(ytr_os)} baris "
      f"(kelas 0 = {(ytr_os == 0).sum()}, kelas 1 = {(ytr_os == 1).sum()})")
split_tab.loc[len(split_tab)] = ["Training (setelah oversampling)", len(ytr_os), "-",
                                 int((ytr_os == 0).sum()), int((ytr_os == 1).sum())]
split_tab.to_csv(os.path.join(TAB, "09_pembagian_data.csv"), index=False)

# Simpan data hasil preprocessing
pd.DataFrame(Xtr_os, columns=FEATURES).assign(Outcome=ytr_os).to_csv(
    os.path.join(PROC, "train_preprocessed.csv"), index=False)
pd.DataFrame(Xva, columns=FEATURES).assign(Outcome=y_val.values).to_csv(
    os.path.join(PROC, "val_preprocessed.csv"), index=False)
pd.DataFrame(Xte, columns=FEATURES).assign(Outcome=y_test.values).to_csv(
    os.path.join(PROC, "test_preprocessed.csv"), index=False)

# Perbandingan sebelum - sesudah (training)
before = X_train.describe().T[["mean", "std", "min", "max"]]
after_unscaled = prep.transform_unscaled(X_train).describe().T[["mean", "std", "min", "max"]]
after_scaled = pd.DataFrame(Xtr, columns=FEATURES).describe().T[["mean", "std", "min", "max"]]
cmp = pd.concat({"Sebelum": before, "Setelah imputasi+capping": after_unscaled,
                 "Setelah standardisasi": after_scaled}, axis=1)
cmp.to_csv(os.path.join(TAB, "10_perbandingan_sebelum_sesudah.csv"))

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
sns.boxplot(data=X_train, ax=axes[0])
axes[0].set_title("Sebelum Preprocessing (data training mentah)")
axes[0].tick_params(axis="x", rotation=45)
sns.boxplot(data=pd.DataFrame(Xtr, columns=FEATURES), ax=axes[1])
axes[1].set_title("Setelah Imputasi + Capping IQR + Standardisasi")
axes[1].tick_params(axis="x", rotation=45)
save(fig, "07_sebelum_sesudah_preprocessing.png")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].bar(["0", "1"], [(y_train == 0).sum(), (y_train == 1).sum()], color=["#4C9BE8", "#E8684C"])
axes[0].set_title("Training sebelum oversampling")
axes[1].bar(["0", "1"], [(ytr_os == 0).sum(), (ytr_os == 1).sum()], color=["#4C9BE8", "#E8684C"])
axes[1].set_title("Training setelah oversampling")
for ax in axes:
    ax.set_xlabel("Outcome"); ax.set_ylabel("Jumlah")
    for p in ax.patches:
        ax.text(p.get_x() + p.get_width() / 2, p.get_height() + 3, int(p.get_height()), ha="center")
save(fig, "08_oversampling.png")

# Dataset utuh hasil cleaning (nilai asli, belum dinormalisasi) untuk lampiran laporan.
# Menggunakan median & batas IQR yang sama dengan pipeline model (di-fit pada data training).
clean = prep.transform_unscaled(df_clean)
clean[TARGET] = df_clean[TARGET]
subset = pd.Series("Training", index=df_clean.index)
subset[X_val.index] = "Validation"
subset[X_test.index] = "Testing"
clean["Subset"] = subset
clean.to_csv("data/diabetes_clean.csv", index=False)

changes = pd.DataFrame({
    "Fitur": FEATURES,
    "Nilai 0 diimputasi": [int((df_clean[c] == 0).sum()) if c in ZERO_INVALID else 0
                           for c in FEATURES],
    "Nilai di-capping": [int(((DiabetesPreprocessor.zero_to_nan(df_clean[FEATURES])[c]
                               .fillna(prep.medians_[c])) != clean[c]).sum()) for c in FEATURES],
})
changes.to_csv(os.path.join(TAB, "10b_ringkasan_cleaning.csv"), index=False)
print(f"\n[g] Dataset utuh hasil cleaning disimpan: data/diabetes_clean.csv "
      f"({len(clean)} baris, nilai asli belum dinormalisasi)")
print(changes.to_string(index=False))

print("\nSelesai. Gambar disimpan di outputs/figures, tabel di outputs/tables, "
      "data hasil preprocessing di data/processed.")
