"""
Modul preprocessing dataset Pima Indians Diabetes.

Urutan pipeline (semua parameter di-fit HANYA pada data training):
1. Nilai 0 tidak valid pada Glucose, BloodPressure, SkinThickness, Insulin, BMI -> NaN
2. Batas IQR dihitung dari nilai valid (sebelum imputasi)
3. Imputasi NaN dengan median data training
4. Capping outlier dengan metode IQR (batas Q1 - 1.5*IQR dan Q3 + 1.5*IQR)
5. Standardisasi z-score (StandardScaler)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
TARGET = "Outcome"

# Kolom yang secara fisiologis tidak mungkin bernilai 0
ZERO_INVALID = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

RANDOM_STATE = 42


class DiabetesPreprocessor:
    """Imputasi median + capping IQR + StandardScaler, di-fit pada data training."""

    def __init__(self, iqr_factor: float = 1.5):
        self.iqr_factor = iqr_factor
        self.medians_: pd.Series | None = None
        self.lower_: pd.Series | None = None
        self.upper_: pd.Series | None = None
        self.scaler_ = StandardScaler()

    @staticmethod
    def zero_to_nan(X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X[ZERO_INVALID] = X[ZERO_INVALID].replace(0, np.nan)
        return X

    def fit(self, X: pd.DataFrame) -> "DiabetesPreprocessor":
        X = self.zero_to_nan(X[FEATURES])
        self.medians_ = X.median()
        # Batas IQR dihitung dari nilai asli yang valid (sebelum imputasi), karena
        # imputasi median pada fitur dengan banyak missing (Insulin ~49%) akan
        # mempersempit IQR secara artifisial.
        q1, q3 = X.quantile(0.25), X.quantile(0.75)
        iqr = q3 - q1
        X = X.fillna(self.medians_)
        self.lower_ = q1 - self.iqr_factor * iqr
        self.upper_ = q3 + self.iqr_factor * iqr
        X = X.clip(lower=self.lower_, upper=self.upper_, axis=1)
        self.scaler_.fit(X)
        return self

    def transform_unscaled(self, X: pd.DataFrame) -> pd.DataFrame:
        """Imputasi + capping (tanpa scaling), berguna untuk analisis."""
        X = self.zero_to_nan(X[FEATURES])
        X = X.fillna(self.medians_)
        return X.clip(lower=self.lower_, upper=self.upper_, axis=1)

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return self.scaler_.transform(self.transform_unscaled(X))

    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        return self.fit(X).transform(X)


def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def split_data(df: pd.DataFrame, random_state: int = RANDOM_STATE):
    """Stratified split 70% train, 15% validation, 15% test."""
    X, y = df[FEATURES], df[TARGET]
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=random_state
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=random_state
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def random_oversample(X: np.ndarray, y: np.ndarray, random_state: int = RANDOM_STATE):
    """Duplikasi acak sampel kelas minoritas hingga jumlah kelas seimbang (hanya untuk training)."""
    rng = np.random.default_rng(random_state)
    y = np.asarray(y)
    classes, counts = np.unique(y, return_counts=True)
    n_max = counts.max()
    idx_all = [np.arange(len(y))]
    for c, n in zip(classes, counts):
        if n < n_max:
            idx_c = np.where(y == c)[0]
            idx_all.append(rng.choice(idx_c, size=n_max - n, replace=True))
    idx = np.concatenate(idx_all)
    rng.shuffle(idx)
    return X[idx], y[idx]


def prepare_all(path: str):
    """Jalankan seluruh pipeline dan kembalikan data siap latih."""
    df = load_data(path).drop_duplicates()
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    prep = DiabetesPreprocessor().fit(X_train)
    Xtr = prep.transform(X_train)
    Xva = prep.transform(X_val)
    Xte = prep.transform(X_test)
    Xtr_os, ytr_os = random_oversample(Xtr, y_train.values)
    return {
        "prep": prep,
        "X_train": Xtr_os,
        "y_train": ytr_os,
        "X_train_raw": X_train,
        "y_train_raw": y_train.values,
        "X_val": Xva,
        "y_val": y_val.values,
        "X_test": Xte,
        "y_test": y_test.values,
    }
