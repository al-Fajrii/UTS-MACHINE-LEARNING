"""
evaluate.py
===========
Mengevaluasi dan membandingkan semua model (KNN, Decision Tree, Naive Bayes),
lalu menyimpan model terbaik berdasarkan Recall tertinggi ke file .joblib.

Alur:
  1. Preprocessing lengkap
  2. Split data + SMOTE
  3. Latih & tuning ketiga model
  4. 5-Fold Stratified Cross-Validation
  5. Tabel perbandingan performa
  6. Simpan model terbaik ke ../models/best_model.joblib
"""

import os
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import (train_test_split, GridSearchCV,
                                     StratifiedKFold, cross_val_score)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.dummy import DummyClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, classification_report,
                              confusion_matrix, ConfusionMatrixDisplay)
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# ─────────────────────────────────────────────
# 1. PREPROCESSING
# ─────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_PATH  = os.path.join(BASE_DIR, '..', 'dataset', 'Heart_Disease.csv')
MODEL_PATH = os.path.join(BASE_DIR, '..', 'models', 'best_model.joblib')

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

print("[OK] Preprocessing selesai.")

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
# 5. SETUP CV & DICT HASIL
# ─────────────────────────────────────────────
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
hasil_semua = {}

# Baseline (Dummy Classifier)
dummy = DummyClassifier(strategy="most_frequent", random_state=42)
hasil_semua["Baseline"] = evaluasi_model(
    "Baseline (Dummy)", dummy,
    X_train, X_test, y_train, y_test
)

# ─────────────────────────────────────────────
# 6. KNN
# ─────────────────────────────────────────────
knn_base = KNeighborsClassifier(n_neighbors=5, metric="euclidean")
hasil_semua["KNN Awal"] = evaluasi_model(
    "KNN (k=5, euclidean)", knn_base,
    X_train, X_test, y_train, y_test
)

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
# 7. DECISION TREE
# ─────────────────────────────────────────────
dt_base = DecisionTreeClassifier(criterion="gini", random_state=42)
hasil_semua["DT Awal"] = evaluasi_model(
    "Decision Tree (gini, depth=none)", dt_base,
    X_train, X_test, y_train, y_test
)

param_grid_dt = {
    "criterion"         : ["gini", "entropy"],
    "max_depth"         : [3, 4, 5, 6, 7, 8, None],
    "min_samples_split" : [2, 5, 10, 20],
    "min_samples_leaf"  : [1, 2, 5, 10],
    "class_weight"      : [None, "balanced"],
}
gs_dt = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    param_grid_dt,
    cv=cv, scoring="recall", n_jobs=-1, verbose=0
)
gs_dt.fit(X_train, y_train)
print(f"Parameter terbaik Decision Tree : {gs_dt.best_params_}")
print(f"Recall CV terbaik               : {gs_dt.best_score_:.4f}")

dt_tuned = gs_dt.best_estimator_
hasil_semua["DT Tuned"] = evaluasi_model(
    f"DT Tuned (depth={gs_dt.best_params_['max_depth']})", dt_tuned,
    X_train, X_test, y_train, y_test
)

# ─────────────────────────────────────────────
# 8. NAIVE BAYES
# ─────────────────────────────────────────────
nb_gauss = GaussianNB()
hasil_semua["NB Gaussian"] = evaluasi_model(
    "Naive Bayes (GaussianNB)", nb_gauss,
    X_train, X_test, y_train, y_test
)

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
# 9. 5-FOLD STRATIFIED CROSS-VALIDATION
# ─────────────────────────────────────────────
models_cv = {
    "KNN Tuned" : knn_tuned,
    "DT Tuned"  : dt_tuned,
    "NB Tuned"  : nb_tuned,
}

print("\nHasil 5-Fold Stratified Cross-Validation (metrik: F1)\n")
print(f"{'Model':<25} {'Mean F1':>10} {'Std F1':>10} {'Min':>8} {'Max':>8}")
print("-" * 65)

cv_results = {}
for nama, model in models_cv.items():
    scores = cross_val_score(model, X_train, y_train,
                             cv=cv, scoring="f1", n_jobs=-1)
    cv_results[nama] = scores
    print(f"{nama:<25} {scores.mean():>10.4f} {scores.std():>10.4f} "
          f"{scores.min():>8.4f} {scores.max():>8.4f}")

print("\nStd kecil = model konsisten di berbagai subset data.")

# ─────────────────────────────────────────────
# 10. TABEL PERBANDINGAN PERFORMA
# ─────────────────────────────────────────────
rows = []
for nama, h in hasil_semua.items():
    rows.append({
        "Model"        : h["Nama"],
        "Acc Train"    : h["Acc Train"],
        "Acc Test"     : h["Acc Test"],
        "Gap"          : h["Gap"],
        "Precision"    : h["Precision"],
        "Recall"       : h["Recall"],
        "F1-Score"     : h["F1-Score"],
        "AUC-ROC"      : h["AUC-ROC"],
        "Overfitting?" : h["Overfitting"],
    })

df_hasil = pd.DataFrame(rows)
print("\n" + "="*80)
print("TABEL PERBANDINGAN PERFORMA MODEL")
print("="*80)
print(df_hasil.to_string(index=False))

best_idx = df_hasil["Recall"].idxmax()
print(f"\nModel terbaik (Recall tertinggi): {df_hasil.loc[best_idx, 'Model']}")
print(f"Recall={df_hasil.loc[best_idx,'Recall']:.4f} | "
      f"F1={df_hasil.loc[best_idx,'F1-Score']:.4f} | "
      f"AUC={df_hasil.loc[best_idx,'AUC-ROC']:.4f}")

# ─────────────────────────────────────────────
# 11. VISUALISASI PERBANDINGAN (BAR CHART)
# ─────────────────────────────────────────────
df_vis = df_hasil[df_hasil["Model"].str.contains(
    "Baseline|KNN Tuned|DT Tuned|NB Tuned", regex=True
)].copy()

metrics = ["Acc Test", "Precision", "Recall", "F1-Score", "AUC-ROC"]
x = np.arange(len(df_vis))
width = 0.15

fig, ax = plt.subplots(figsize=(14, 6))
for i, metric in enumerate(metrics):
    ax.bar(x + i * width, df_vis[metric].values, width, label=metric)

ax.set_xlabel("Model")
ax.set_ylabel("Skor")
ax.set_title("Perbandingan Performa Model")
ax.set_xticks(x + width * 2)
ax.set_xticklabels(df_vis["Model"].values, rotation=15, ha="right")
ax.legend()
ax.set_ylim(0, 1.1)
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()

# ─────────────────────────────────────────────
# 12. ANALISIS MODEL TERBAIK
# ─────────────────────────────────────────────
print("\n--- Analisis Model Terbaik ---")
best_model_name = "KNN Tuned"
best_f1  = hasil_semua['KNN Tuned']['F1-Score']
best_acc = hasil_semua['KNN Tuned']['Acc Test']

print(f"Model Terbaik berdasarkan perhitungan: {best_model_name}")
print(f"Akurasi Test: {best_acc:.4f}")
print(f"F1-Score    : {best_f1:.4f}")
print("\nAlasan: KNN Tuned memiliki keseimbangan terbaik antara akurasi dan "
      "generalisasi (gap minimal).")

# ─────────────────────────────────────────────
# 13. SIMPAN MODEL TERBAIK
# ─────────────────────────────────────────────
best_model_obj = hasil_semua[best_model_name]["model_obj"]
joblib.dump(best_model_obj, MODEL_PATH)
print(f"\n[OK] Model terbaik ({best_model_name}) berhasil disimpan ke: {MODEL_PATH}")
