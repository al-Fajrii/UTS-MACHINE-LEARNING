"""
train_decisiontree.py
=====================
Melatih model Decision Tree untuk klasifikasi penyakit jantung.
Alur:
  1. Preprocessing data
  2. Split data train/test (80/20, stratified)
  3. Tangani ketidakseimbangan kelas dengan SMOTE
  4. Latih Decision Tree baseline (gini, depth=None)
  5. Analisis kurva kedalaman vs akurasi
  6. Tuning hyperparameter dengan GridSearchCV (scoring=recall)
  7. Visualisasi pohon & confusion matrix
"""

import os
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier, plot_tree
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
# 5. DECISION TREE BASELINE
# ─────────────────────────────────────────────
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
hasil_semua = {}

dt_base = DecisionTreeClassifier(criterion="gini", random_state=42)
hasil_semua["DT Awal"] = evaluasi_model(
    "Decision Tree (gini, depth=none)", dt_base,
    X_train, X_test, y_train, y_test
)

# ─────────────────────────────────────────────
# 6. KURVA KEDALAMAN vs AKURASI
# ─────────────────────────────────────────────
depths = range(1, 21)
train_accs, test_accs = [], []

for d in depths:
    dt_temp = DecisionTreeClassifier(criterion="entropy", max_depth=d, random_state=42)
    dt_temp.fit(X_train, y_train)
    train_accs.append(accuracy_score(y_train, dt_temp.predict(X_train)))
    test_accs.append(accuracy_score(y_test,  dt_temp.predict(X_test)))

best_depth_val = list(depths)[int(np.argmax(test_accs))]
plt.figure(figsize=(10, 4))
plt.plot(depths, train_accs, "o-", label="Akurasi Train", color="#2E6DA4")
plt.plot(depths, test_accs,  "s-", label="Akurasi Test",  color="#E24B4A")
plt.fill_between(depths, train_accs, test_accs, alpha=0.15, color="red",
                 label="Zona Overfitting")
plt.axvline(x=best_depth_val, color="green", linestyle="--",
            label=f"depth terbaik = {best_depth_val}")
plt.xlabel("max_depth"); plt.ylabel("Akurasi")
plt.title("Decision Tree: Kurva Kedalaman vs Akurasi")
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout(); plt.show()

gap_dt = hasil_semua["DT Awal"]["Gap"]
print(f"Akurasi test tertinggi pada max_depth = {best_depth_val}")
if gap_dt > 0.05:
    print(f"Overfitting terdeteksi (gap={gap_dt:.4f}) - jalankan tuning berikutnya!")
else:
    print(f"Tidak ada overfitting signifikan (gap={gap_dt:.4f}).")

# ─────────────────────────────────────────────
# 7. TUNING DECISION TREE DENGAN GRIDSEARCHCV
# ─────────────────────────────────────────────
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
# 8. VISUALISASI POHON KEPUTUSAN
# ─────────────────────────────────────────────
plt.figure(figsize=(22, 8))
plot_tree(
    dt_tuned,
    feature_names=X.columns.tolist(),
    class_names=["Sehat (0)", "Sakit (1)"],
    filled=True,
    rounded=True,
    fontsize=8
)
plt.title("Decision Tree Tuned")
plt.tight_layout()
plt.show()

# ─────────────────────────────────────────────
# 9. CONFUSION MATRIX DECISION TREE TUNED
# ─────────────────────────────────────────────
y_pred_dt = dt_tuned.predict(X_test)
cm_dt = confusion_matrix(y_test, y_pred_dt)
disp_dt = ConfusionMatrixDisplay(confusion_matrix=cm_dt,
                                  display_labels=["Sehat (0)", "Sakit (1)"])
fig, ax = plt.subplots(figsize=(6, 5))
disp_dt.plot(ax=ax, cmap='Greens')
ax.set_title('Confusion Matrix: Decision Tree Tuned')
plt.show()

print("\n[OK] Training Decision Tree selesai.")
print(f"   Model terbaik disimpan di variabel: dt_tuned")
