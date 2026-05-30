"""
train_naivebayes.py
===================
Melatih model Naive Bayes (GaussianNB) untuk klasifikasi penyakit jantung.
Alur:
  1. Preprocessing data
  2. Split data train/test (80/20, stratified)
  3. Tangani ketidakseimbangan kelas dengan SMOTE
  4. Latih GaussianNB baseline
  5. Tuning hyperparameter var_smoothing dengan GridSearchCV (scoring=recall)
  6. Visualisasi confusion matrix
"""

import os
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, classification_report,
                              confusion_matrix, ConfusionMatrixDisplay)
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt

# ─────────────────────────────────────────────
# 1. PREPROCESSING
# ─────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, '..', 'dataset', 'Heart_Disease.csv')

df = pd.read_csv(DATA_PATH, encoding='latin1', sep=';')
df['oldpeak'] = df['oldpeak'].str.replace(',', '.', regex=True).astype(float)

df['cholesterol'] = df['cholesterol'].replace(0, np.nan)
df['resting bp s'] = df['resting bp s'].replace(0, np.nan)
df.fillna(df.median(numeric_only=True), inplace=True)

df = df.drop_duplicates()

numeric_cols = ['age', 'resting bp s', 'cholesterol', 'max heart rate', 'oldpeak']

def cap_outliers_iqr(df_col):
    Q1 = df_col.quantile(0.25)
    Q3 = df_col.quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    return df_col.clip(lower=lower_bound, upper=upper_bound)

for col in numeric_cols:
    df[col] = cap_outliers_iqr(df[col])

categorical_cols = ['sex', 'chest pain type', 'fasting blood sugar',
                    'resting ecg', 'exercise angina', 'ST slope']
df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True, dtype=int)

scaler = StandardScaler()
features_to_scale = ['age', 'resting bp s', 'cholesterol', 'max heart rate', 'oldpeak']
df_encoded[features_to_scale] = scaler.fit_transform(df_encoded[features_to_scale])

# ─────────────────────────────────────────────
# 2. SPLIT DATA
# ─────────────────────────────────────────────
X = df_encoded.drop('target', axis=1)
y = df_encoded['target']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("[OK] Pembagian data berhasil!")
print(f"   Jumlah data latih (X_train): {X_train.shape[0]}")
print(f"   Jumlah data uji  (X_test) : {X_test.shape[0]}")

# ─────────────────────────────────────────────
# 3. SMOTE
# ─────────────────────────────────────────────
print("\nDistribusi kelas sebelum penanganan ketidakseimbangan:")
print(y_train.value_counts())

smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

print("\n[OK] SMOTE berhasil diterapkan!")
print("\nDistribusi kelas setelah penanganan:")
print(y_train_res.value_counts())

# ─────────────────────────────────────────────
# 4. FUNGSI EVALUASI
# ─────────────────────────────────────────────
def evaluasi_model(nama, model, X_train, X_test, y_train, y_test):
    model.fit(X_train_res, y_train_res)

    y_pred_train = model.predict(X_train)
    y_pred_test  = model.predict(X_test)
    y_prob_test  = (model.predict_proba(X_test)[:, 1]
                    if hasattr(model, "predict_proba") else None)

    acc_train = accuracy_score(y_train, y_pred_train)
    acc_test  = accuracy_score(y_test,  y_pred_test)
    prec_test = precision_score(y_test, y_pred_test)
    rec_test  = recall_score(y_test,  y_pred_test)
    f1_test   = f1_score(y_test,  y_pred_test)
    auc_test  = (roc_auc_score(y_test, y_prob_test)
                 if y_prob_test is not None else 0.0)

    gap    = acc_train - acc_test
    status = "OVERFIT" if gap > 0.05 else "OK"

    print(f"\n{'='*55}")
    print(f"  MODEL : {nama}")
    print(f"{'='*55}")
    print(f"  Akurasi  Train : {acc_train:.4f}")
    print(f"  Akurasi  Test  : {acc_test:.4f}   [{status}] (gap={gap:.4f})")
    print(f"  Precision Test : {prec_test:.4f}")
    print(f"  Recall    Test : {rec_test:.4f}   <- prioritas utama (medis)")
    print(f"  F1-Score  Test : {f1_test:.4f}")
    print(f"  AUC-ROC   Test : {auc_test:.4f}")
    print(f"\n  Classification Report (Test):")
    print(classification_report(y_test, y_pred_test,
                                target_names=["Sehat (0)", "Sakit (1)"]))
    return {
        "Nama"       : nama,
        "Acc Train"  : round(acc_train, 4),
        "Acc Test"   : round(acc_test,  4),
        "Gap"        : round(gap, 4),
        "Precision"  : round(prec_test, 4),
        "Recall"     : round(rec_test, 4),
        "F1-Score"   : round(f1_test, 4),
        "AUC-ROC"    : round(auc_test, 4),
        "Overfitting": "Ya" if gap > 0.05 else "Tidak",
        "model_obj"  : model,
        "y_pred"     : y_pred_test,
    }

# ─────────────────────────────────────────────
# 5. NAIVE BAYES BASELINE (GaussianNB)
# ─────────────────────────────────────────────
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
hasil_semua = {}

nb_gauss = GaussianNB()
hasil_semua["NB Gaussian"] = evaluasi_model(
    "Naive Bayes (GaussianNB)", nb_gauss,
    X_train, X_test, y_train, y_test
)

# ─────────────────────────────────────────────
# 6. TUNING NAIVE BAYES DENGAN GRIDSEARCHCV
# ─────────────────────────────────────────────
param_grid_nb = {
    "var_smoothing": np.logspace(-11, -7, 20)
}

gs_nb = GridSearchCV(
    GaussianNB(), param_grid_nb,
    cv=cv, scoring="recall", n_jobs=-1, verbose=0
)
gs_nb.fit(X_train, y_train)

best_vs = gs_nb.best_params_['var_smoothing']
print(f"Parameter terbaik Naive Bayes : var_smoothing = {best_vs:.2e}")
print(f"Recall CV terbaik             : {gs_nb.best_score_:.4f}")

nb_tuned = gs_nb.best_estimator_
hasil_semua["NB Tuned"] = evaluasi_model(
    f"NB Tuned (var_smoothing={best_vs:.2e})", nb_tuned,
    X_train, X_test, y_train, y_test
)

# ─────────────────────────────────────────────
# 7. CONFUSION MATRIX NAIVE BAYES TUNED
# ─────────────────────────────────────────────
y_pred_nb = nb_tuned.predict(X_test)
cm_nb = confusion_matrix(y_test, y_pred_nb)
disp_nb = ConfusionMatrixDisplay(confusion_matrix=cm_nb,
                                  display_labels=['Sehat (0)', 'Sakit (1)'])
fig, ax = plt.subplots(figsize=(6, 5))
disp_nb.plot(ax=ax, cmap='Oranges')
ax.set_title('Confusion Matrix: Naive Bayes Tuned')
plt.show()

print("\n[OK] Training Naive Bayes selesai.")
print(f"   Model terbaik disimpan di variabel: nb_tuned")
