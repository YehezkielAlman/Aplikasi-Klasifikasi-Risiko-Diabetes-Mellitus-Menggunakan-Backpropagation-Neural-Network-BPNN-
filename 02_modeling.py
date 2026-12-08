"""
TAHAP 3 - Perancangan, Eksperimen, dan Evaluasi Backpropagation Neural Network
Jalankan: .venv\\Scripts\\python.exe 02_modeling.py

Skenario:
  Model 1 : 8-8-1         Sigmoid  SGD   lr=0.01   epoch=100  batch=16 (scikit-learn)
  Model 2 : 8-16-8-1      ReLU     Adam  lr=0.01   epoch=100  batch=16 (scikit-learn)
  Model 3 : 8-32-16-8-1   ReLU     Adam  lr=0.001  epoch=200  batch=16 (scikit-learn)
  Model 4 : 8-16-8-1      ReLU     MBGD  lr=0.01   epoch=200  batch=16 (NumPy manual)
  Baseline: Logistic Regression (pembanding non-neural network)

Pemilihan model terbaik: rata-rata F1-score pada data VALIDATION dari 5 seed acak
(tie-breaker: recall). Model terbaik lalu diuji pada data TESTING.
"""
import json
import os
import time
import warnings

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.neural_network import MLPClassifier

from src.bpnn_numpy import BPNNNumpy
from src.preprocessing import FEATURES, prepare_all

warnings.filterwarnings("ignore", category=ConvergenceWarning)
sns.set_theme(style="whitegrid")

FIG, TAB, MOD = "outputs/figures", "outputs/tables", "models"
for d in (FIG, TAB, MOD):
    os.makedirs(d, exist_ok=True)

MAIN_SEED = 42
SEEDS = [42, 7, 21, 100, 2024]

EXPERIMENTS = [
    {"name": "Model 1", "impl": "sklearn", "hidden": (8,), "activation": "logistic",
     "solver": "sgd", "lr": 0.01, "epochs": 100, "batch": 16},
    {"name": "Model 2", "impl": "sklearn", "hidden": (16, 8), "activation": "relu",
     "solver": "adam", "lr": 0.01, "epochs": 100, "batch": 16},
    {"name": "Model 3", "impl": "sklearn", "hidden": (32, 16, 8), "activation": "relu",
     "solver": "adam", "lr": 0.001, "epochs": 200, "batch": 16},
    {"name": "Model 4", "impl": "numpy", "hidden": (16, 8), "activation": "relu",
     "solver": "mini-batch GD", "lr": 0.01, "epochs": 200, "batch": 16},
]

ACT_LABEL = {"logistic": "Sigmoid", "relu": "ReLU"}


def metrics(y_true, y_prob, thr=0.5):
    y_pred = (y_prob >= thr).astype(int)
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1-Score": f1_score(y_true, y_pred, zero_division=0),
        "AUC": roc_auc_score(y_true, y_prob),
    }


def train_sklearn(cfg, D, seed):
    """Latih MLPClassifier epoch demi epoch (partial_fit) agar kurva loss train & val tercatat."""
    clf = MLPClassifier(
        hidden_layer_sizes=cfg["hidden"], activation=cfg["activation"], solver=cfg["solver"],
        learning_rate_init=cfg["lr"], batch_size=cfg["batch"], alpha=1e-4,
        momentum=0.9, shuffle=True, random_state=seed,
    )
    hist = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    for ep in range(cfg["epochs"]):
        if ep == 0:
            clf.partial_fit(D["X_train"], D["y_train"], classes=np.array([0, 1]))
        else:
            clf.partial_fit(D["X_train"], D["y_train"])
        ptr = clf.predict_proba(D["X_train"])[:, 1]
        pva = clf.predict_proba(D["X_val"])[:, 1]
        hist["train_loss"].append(log_loss(D["y_train"], ptr, labels=[0, 1]))
        hist["val_loss"].append(log_loss(D["y_val"], pva, labels=[0, 1]))
        hist["train_acc"].append(accuracy_score(D["y_train"], (ptr >= 0.5).astype(int)))
        hist["val_acc"].append(accuracy_score(D["y_val"], (pva >= 0.5).astype(int)))
    return clf, hist


def train_numpy(cfg, D, seed):
    layers = (len(FEATURES), *cfg["hidden"], 1)
    net = BPNNNumpy(layer_sizes=layers, learning_rate=cfg["lr"], epochs=cfg["epochs"],
                    batch_size=cfg["batch"], random_state=seed)
    net.fit(D["X_train"], D["y_train"], D["X_val"], D["y_val"])
    return net, net.history


def train(cfg, D, seed):
    return train_sklearn(cfg, D, seed) if cfg["impl"] == "sklearn" else train_numpy(cfg, D, seed)


def n_params(cfg):
    sizes = [len(FEATURES), *cfg["hidden"], 1]
    return sum(a * b + b for a, b in zip(sizes[:-1], sizes[1:]))


def arch_str(cfg):
    return " → ".join(str(s) for s in [len(FEATURES), *cfg["hidden"], 1])


# ======================================================================
D = prepare_all("diabetes.csv")
print(f"Data training (oversampled): {D['X_train'].shape}, validation: {D['X_val'].shape}, "
      f"testing: {D['X_test'].shape}")

results_main, results_seeds, trained = [], [], {}

for cfg in EXPERIMENTS:
    print("\n" + "=" * 70)
    print(f"{cfg['name']}  | arsitektur {arch_str(cfg)} | {ACT_LABEL[cfg['activation']]} | "
          f"{cfg['solver']} | lr={cfg['lr']} | epoch={cfg['epochs']} | batch={cfg['batch']}")
    print("=" * 70)
    for seed in SEEDS:
        t0 = time.time()
        model, hist = train(cfg, D, seed)
        dur = time.time() - t0
        mv = metrics(D["y_val"], model.predict_proba(D["X_val"])[:, 1])
        results_seeds.append({"Eksperimen": cfg["name"], "Seed": seed, **mv})
        print(f"  seed={seed:<5} val F1={mv['F1-Score']:.4f}  val Acc={mv['Accuracy']:.4f}  "
              f"({dur:.1f} s)")
        if seed == MAIN_SEED:
            trained[cfg["name"]] = (model, hist, dur)

# Baseline Logistic Regression
lr_model = LogisticRegression(max_iter=1000, random_state=MAIN_SEED).fit(D["X_train"], D["y_train"])
trained["Logistic Regression"] = (lr_model, None, 0.0)

seeds_df = pd.DataFrame(results_seeds)
seeds_df.to_csv(os.path.join(TAB, "11_hasil_per_seed_validation.csv"), index=False)
stab = seeds_df.groupby("Eksperimen")[["Accuracy", "Precision", "Recall", "F1-Score", "AUC"]].agg(
    ["mean", "std"])
stab.to_csv(os.path.join(TAB, "12_stabilitas_5_seed_validation.csv"))

# ---------------- Tabel eksperimen (format panduan) ----------------
rows = []
for cfg in EXPERIMENTS:
    model, hist, dur = trained[cfg["name"]]
    mv = metrics(D["y_val"], model.predict_proba(D["X_val"])[:, 1])
    s = seeds_df[seeds_df["Eksperimen"] == cfg["name"]]
    rows.append({
        "Eksperimen": cfg["name"],
        "Implementasi": "scikit-learn" if cfg["impl"] == "sklearn" else "NumPy (manual)",
        "Arsitektur": arch_str(cfg),
        "Jumlah Hidden Layer": len(cfg["hidden"]),
        "Hidden Node": "–".join(map(str, cfg["hidden"])),
        "Aktivasi Hidden": ACT_LABEL[cfg["activation"]],
        "Aktivasi Output": "Sigmoid",
        "Optimizer": cfg["solver"].upper() if cfg["solver"] != "mini-batch GD" else "Mini-batch GD",
        "Learning Rate": cfg["lr"],
        "Epoch": cfg["epochs"],
        "Batch Size": cfg["batch"],
        "Jumlah Parameter": n_params(cfg),
        "Waktu Latih (s)": round(dur, 2),
        "Val Accuracy": mv["Accuracy"],
        "Val Precision": mv["Precision"],
        "Val Recall": mv["Recall"],
        "Val F1": mv["F1-Score"],
        "Val AUC": mv["AUC"],
        "Val F1 rata2 5 seed": s["F1-Score"].mean(),
        "Val F1 std 5 seed": s["F1-Score"].std(),
        "Val Recall rata2 5 seed": s["Recall"].mean(),
    })
exp_df = pd.DataFrame(rows)
exp_df.to_csv(os.path.join(TAB, "13_tabel_eksperimen_validation.csv"), index=False)

print("\n" + "=" * 70)
print("RINGKASAN EKSPERIMEN (data VALIDATION)")
print("=" * 70)
print(exp_df[["Eksperimen", "Arsitektur", "Learning Rate", "Epoch", "Val Accuracy", "Val F1",
              "Val F1 rata2 5 seed", "Val F1 std 5 seed"]].round(4).to_string(index=False))

# ---------------- Pemilihan model terbaik ----------------
best_row = exp_df.sort_values(["Val F1 rata2 5 seed", "Val Recall rata2 5 seed"],
                              ascending=False).iloc[0]
BEST = best_row["Eksperimen"]
best_cfg = next(c for c in EXPERIMENTS if c["name"] == BEST)
print(f"\n>>> MODEL TERBAIK (rata-rata F1 validation tertinggi): {BEST} "
      f"(F1 = {best_row['Val F1 rata2 5 seed']:.4f} ± {best_row['Val F1 std 5 seed']:.4f})")

# ---------------- Evaluasi pada data TESTING ----------------
test_rows = []
probs_test = {}
for name, (model, _, _) in trained.items():
    p = model.predict_proba(D["X_test"])[:, 1]
    probs_test[name] = p
    test_rows.append({"Model": name, **metrics(D["y_test"], p)})
test_df = pd.DataFrame(test_rows)
test_df.to_csv(os.path.join(TAB, "14_perbandingan_testing.csv"), index=False)
print("\n" + "=" * 70)
print("PERBANDINGAN SEMUA MODEL PADA DATA TESTING (n = %d)" % len(D["y_test"]))
print("=" * 70)
print(test_df.round(4).to_string(index=False))

best_model = trained[BEST][0]
y_pred_best = (probs_test[BEST] >= 0.5).astype(int)
cm = confusion_matrix(D["y_test"], y_pred_best)
report = classification_report(D["y_test"], y_pred_best,
                               target_names=["Tidak Diabetes", "Diabetes"], digits=4)
print(f"\nClassification report {BEST} (testing):\n{report}")
print(f"Confusion matrix {BEST} (testing):\n{cm}")
with open(os.path.join(TAB, "15_classification_report_terbaik.txt"), "w", encoding="utf-8") as f:
    f.write(f"Model terbaik: {BEST}\n\n{report}\nConfusion matrix:\n{cm}\n")

# ---------------- Visualisasi ----------------
# Kurva loss & akurasi tiap eksperimen
fig, axes = plt.subplots(2, 4, figsize=(20, 8))
for i, cfg in enumerate(EXPERIMENTS):
    _, h, _ = trained[cfg["name"]]
    ep = np.arange(1, len(h["train_loss"]) + 1)
    axes[0, i].plot(ep, h["train_loss"], label="Train")
    axes[0, i].plot(ep, h["val_loss"], label="Validation")
    axes[0, i].set_title(f"{cfg['name']} ({arch_str(cfg)}) - Loss")
    axes[0, i].set_xlabel("Epoch"); axes[0, i].set_ylabel("Binary Cross-Entropy"); axes[0, i].legend()
    axes[1, i].plot(ep, h["train_acc"], label="Train")
    axes[1, i].plot(ep, h["val_acc"], label="Validation")
    axes[1, i].set_title(f"{cfg['name']} - Accuracy")
    axes[1, i].set_xlabel("Epoch"); axes[1, i].set_ylabel("Accuracy"); axes[1, i].legend()
fig.tight_layout(); fig.savefig(os.path.join(FIG, "09_kurva_training.png"), dpi=150); plt.close(fig)

# Confusion matrix semua model (testing)
names = list(trained.keys())
fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 4))
for ax, name in zip(axes, names):
    c = confusion_matrix(D["y_test"], (probs_test[name] >= 0.5).astype(int))
    sns.heatmap(c, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["Pred 0", "Pred 1"], yticklabels=["Aktual 0", "Aktual 1"])
    ax.set_title(name + (" (terbaik)" if name == BEST else ""))
fig.suptitle("Confusion Matrix pada Data Testing")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "10_confusion_matrix_semua.png"), dpi=150)
plt.close(fig)

# Confusion matrix model terbaik (besar)
fig, ax = plt.subplots(figsize=(5.5, 4.5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax, annot_kws={"size": 16},
            xticklabels=["Tidak Diabetes", "Diabetes"], yticklabels=["Tidak Diabetes", "Diabetes"])
ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual")
ax.set_title(f"Confusion Matrix {BEST} (Testing)")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "11_confusion_matrix_terbaik.png"), dpi=150)
plt.close(fig)

# ROC curve
fig, ax = plt.subplots(figsize=(6.5, 5.5))
for name in names:
    fpr, tpr, _ = roc_curve(D["y_test"], probs_test[name])
    ax.plot(fpr, tpr, lw=2.5 if name == BEST else 1.3,
            label=f"{name} (AUC={roc_auc_score(D['y_test'], probs_test[name]):.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=1)
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
ax.set_title("Kurva ROC pada Data Testing"); ax.legend(loc="lower right")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "12_kurva_roc.png"), dpi=150); plt.close(fig)

# Bar chart perbandingan metrik (testing)
melt = test_df.melt(id_vars="Model", var_name="Metrik", value_name="Nilai")
fig, ax = plt.subplots(figsize=(12, 5))
sns.barplot(data=melt, x="Metrik", y="Nilai", hue="Model", ax=ax)
ax.set_ylim(0, 1); ax.set_title("Perbandingan Metrik Evaluasi pada Data Testing")
ax.legend(loc="lower right", fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "13_perbandingan_metrik.png"), dpi=150)
plt.close(fig)

# Stabilitas antar seed (boxplot F1 validation)
fig, ax = plt.subplots(figsize=(8, 4.5))
sns.boxplot(data=seeds_df, x="Eksperimen", y="F1-Score", ax=ax, color="#9ecae1")
sns.stripplot(data=seeds_df, x="Eksperimen", y="F1-Score", ax=ax, color="k", size=5)
ax.set_title("Sebaran F1-Score Validation pada 5 Seed Acak")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "14_stabilitas_seed.png"), dpi=150); plt.close(fig)

# ---------------- Simpan model terbaik ----------------
best_test = test_df[test_df["Model"] == BEST].iloc[0].to_dict()
info = {
    "best_model": BEST,
    "implementation": "scikit-learn MLPClassifier" if best_cfg["impl"] == "sklearn"
    else "NumPy (implementasi manual)",
    "architecture": arch_str(best_cfg),
    "hidden_layers": list(best_cfg["hidden"]),
    "activation_hidden": ACT_LABEL[best_cfg["activation"]],
    "activation_output": "Sigmoid",
    "optimizer": best_cfg["solver"],
    "learning_rate": best_cfg["lr"],
    "epochs": best_cfg["epochs"],
    "batch_size": best_cfg["batch"],
    "loss": "Binary Cross-Entropy",
    "threshold": 0.5,
    "features": FEATURES,
    "test_metrics": {k: round(float(v), 4) for k, v in best_test.items() if k != "Model"},
    "confusion_matrix_test": cm.tolist(),
    "n_test": int(len(D["y_test"])),
    "dataset": "Pima Indians Diabetes Database (UCI / Kaggle)",
}
joblib.dump({"preprocessor": D["prep"], "model": best_model, "info": info},
            os.path.join(MOD, "best_model.joblib"))
with open(os.path.join(MOD, "model_info.json"), "w", encoding="utf-8") as f:
    json.dump(info, f, indent=2, ensure_ascii=False)
print(f"\nModel terbaik disimpan ke {MOD}/best_model.joblib")
