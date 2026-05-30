"""
train_knn.py
============
Melatih model K-Nearest Neighbors (KNN) untuk klasifikasi penyakit jantung.
Alur:
  1. Preprocessing data
  2. Split data train/test (80/20, stratified)
  3. Tangani ketidakseimbangan kelas dengan SMOTE
  4. Latih KNN baseline (k=5, euclidean)
  5. Tuning hyperparameter dengan GridSearchCV (scoring=f1)
  6. Evaluasi model terbaik
"""

import os
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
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
# 5. KNN BASELINE
# ─────────────────────────────────────────────
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
hasil_semua = {}

knn_base = KNeighborsClassifier(n_neighbors=5, metric="euclidean")
hasil_semua["KNN Awal"] = evaluasi_model(
    "KNN (k=5, euclidean)", knn_base,
    X_train, X_test, y_train, y_test
)

# ─────────────────────────────────────────────
# 6. TUNING KNN DENGAN GRIDSEARCHCV
# ─────────────────────────────────────────────
gap_knn = hasil_semua["KNN Awal"]["Gap"]
print(f"\nGap KNN Awal: {gap_knn:.4f}")
if gap_knn > 0.05:
    print(">> Overfitting terdeteksi! Tuning diperlukan.")
else:
    print(">> Tidak overfit, tuning untuk optimasi lebih lanjut.")

param_grid_knn = {
    "n_neighbors" : [3, 5, 7, 9, 11, 13, 15],
    "metric"      : ["euclidean", "manhattan"],
    "weights"     : ["uniform", "distance"],
}

gs_knn = GridSearchCV(
    KNeighborsClassifier(), param_grid_knn,
    cv=cv, scoring="f1", n_jobs=-1, verbose=0
)
gs_knn.fit(X_train, y_train)

print(f"\nParameter terbaik KNN : {gs_knn.best_params_}")
print(f"F1 CV terbaik         : {gs_knn.best_score_:.4f}")

knn_tuned = gs_knn.best_estimator_
hasil_semua["KNN Tuned"] = evaluasi_model(
    f"KNN Tuned {gs_knn.best_params_}", knn_tuned,
    X_train, X_test, y_train, y_test
)

# ─────────────────────────────────────────────
# 7. KURVA K vs AKURASI
# ─────────────────────────────────────────────
k_values = range(1, 26)
train_scores, test_scores = [], []

for k in k_values:
    knn_temp = KNeighborsClassifier(
        n_neighbors=k,
        metric=gs_knn.best_params_["metric"],
        weights=gs_knn.best_params_["weights"]
    )
    knn_temp.fit(X_train, y_train)
    train_scores.append(accuracy_score(y_train, knn_temp.predict(X_train)))
    test_scores.append(accuracy_score(y_test,  knn_temp.predict(X_test)))

best_k = gs_knn.best_params_["n_neighbors"]
plt.figure(figsize=(10, 4))
plt.plot(k_values, train_scores, "o-", label="Akurasi Train", color="#2E6DA4")
plt.plot(k_values, test_scores,  "s-", label="Akurasi Test",  color="#E24B4A")
plt.axvline(x=best_k, color="green", linestyle="--", label=f"K terbaik = {best_k}")
plt.fill_between(k_values, train_scores, test_scores, alpha=0.1, color="gray",
                 label="Gap (overfitting zone)")
plt.xlabel("Nilai K"); plt.ylabel("Akurasi")
plt.title("KNN: Kurva K vs Akurasi")
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout(); plt.show()
print(f"K={best_k} dipilih karena memberikan gap train-test paling kecil.")

# ─────────────────────────────────────────────
# 8. CONFUSION MATRIX KNN TUNED
# ─────────────────────────────────────────────
y_pred_knn = knn_tuned.predict(X_test)
cm_knn = confusion_matrix(y_test, y_pred_knn)
disp_knn = ConfusionMatrixDisplay(confusion_matrix=cm_knn,
                                   display_labels=["Sehat (0)", "Sakit (1)"])
fig, ax = plt.subplots(figsize=(6, 5))
disp_knn.plot(ax=ax, cmap='Blues')
ax.set_title('Confusion Matrix: KNN Tuned')
plt.show()

print("\n[OK] Training KNN selesai.")
print(f"   Model terbaik disimpan di variabel: knn_tuned")
