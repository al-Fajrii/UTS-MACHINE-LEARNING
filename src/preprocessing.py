"""
Langkah-langkah:
1. Import data dari CSV
2. Konversi tipe data kolom 'oldpeak' (object -> float)
3. Cek missing value
4. Cek data duplikat
5. Imputasi nilai 0 pada 'cholesterol' dan 'resting bp s' dengan median
6. Hapus data duplikat
7. Deteksi & penanganan outlier pada kolom numerik murni (boxplot + IQR capping)
8. One-Hot Encoding
9. StandardScaler
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ─────────────────────────────────────────────
# 1. IMPORT DATA
# ─────────────────────────────────────────────
# Path dataset relatif terhadap lokasi file ini (bukan working directory)
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, '..', 'dataset', 'Heart_Disease.csv')

df = pd.read_csv(DATA_PATH, encoding='latin1', sep=';')
print("[OK] Data berhasil dimuat!")
print(df.info())

# ─────────────────────────────────────────────
# 2. KONVERSI TIPE DATA 'oldpeak' (object -> float)
#    Kolom ini menggunakan koma sebagai desimal,
#    sehingga perlu diganti titik sebelum dikonversi.
# ─────────────────────────────────────────────
print("\nDikarenakan ada kesalahan pada Dtype oldpeak, maka kita ubah dahulu ke dalam Dtype float")
df['oldpeak'] = df['oldpeak'].str.replace(',', '.', regex=True).astype(float)
print("[OK] Kolom 'oldpeak' berhasil dikonversi ke tipe float.")
print(df.info())

# ─────────────────────────────────────────────
# 3. CEK MISSING VALUE
# ─────────────────────────────────────────────
missing_data = df.isnull().sum()
print(f"\n[OK] Total data hilang: {missing_data.sum()}")
if missing_data.sum() == 0:
    print("[OK] Sempurna! Tidak ada data yang hilang!")

# ─────────────────────────────────────────────
# 4. CEK DATA DUPLIKAT
# ─────────────────────────────────────────────
print(f"\n   Jumlah data duplikat: {df.duplicated().sum()}")

# ─────────────────────────────────────────────
# PREVIEW 5 BARIS PERTAMA
# ─────────────────────────────────────────────
print(f"\n   Jumlah baris  : {df.shape[0]}")
print(f"   Jumlah fitur  : {df.shape[1]}")
print("\nPreview 5 data pertama:")
print(df.head())

# ─────────────────────────────────────────────
# 5. IMPUTASI
#    Nilai 0 pada 'cholesterol' dan 'resting bp s'
#    tidak mungkin secara medis, sehingga diganti NaN
#    lalu diisi dengan median masing-masing kolom.
# ─────────────────────────────────────────────
df['cholesterol'] = df['cholesterol'].replace(0, np.nan)
df['resting bp s'] = df['resting bp s'].replace(0, np.nan)
df.fillna(df.median(numeric_only=True), inplace=True)
print("\nPenanganan Imputasi telah dilakukan")

# ─────────────────────────────────────────────
# 6. HAPUS DATA DUPLIKAT
# ─────────────────────────────────────────────
df = df.drop_duplicates()
print("[OK] Data duplikat berhasil dihapus!")
print(f"   Jumlah data duplikat: {df.duplicated().sum()}")

# ─────────────────────────────────────────────
# 7. DETEKSI OUTLIER (boxplot pada kolom numerik murni)
#    Kolom kategoris (sex, chest pain type, dst.) TIDAK
#    dicek outlier meskipun bertipe int64.
# ─────────────────────────────────────────────
numeric_cols = ['age', 'resting bp s', 'cholesterol', 'max heart rate', 'oldpeak']
categorical_cols = ['sex', 'chest pain type', 'fasting blood sugar',
                    'resting ecg', 'exercise angina', 'ST slope']

print(f"\nKolom yang akan dicek outlier: {numeric_cols}")

plt.figure(figsize=(15, 10))
for i, col in enumerate(numeric_cols, 1):
    plt.subplot(3, 4, i)
    sns.boxplot(y=df[col])
    plt.title(f'Boxplot of {col}')
    plt.ylabel('')
plt.tight_layout()
plt.show()

# ─────────────────────────────────────────────
# 8. Penanganan OUTLIER menggunakan capping IQR
# ─────────────────────────────────────────────

def cap_outliers_iqr(df_col):
    Q1 = df_col.quantile(0.25)
    Q3 = df_col.quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    return df_col.clip(lower=lower_bound, upper=upper_bound)

print("Menerapkan capping outlier pada kolom numerik...")
for col in numeric_cols:
    if col == 'target':
        continue
    df[col] = cap_outliers_iqr(df[col])
    print(f"   [OK] Outlier pada kolom '{col}' telah ditangani.")

print("\nOutlier berhasil ditangani untuk semua fitur numerik (kecuali 'target').")

# Verifikasi ulang setelah capping
plt.figure(figsize=(15, 10))
for i, col in enumerate(numeric_cols, 1):
    plt.subplot(3, 4, i)
    sns.boxplot(y=df[col])
    plt.title(f'Boxplot of {col} (After)')
    plt.ylabel('')
plt.tight_layout()
plt.show()

# ─────────────────────────────────────────────
# 9. Encoding menggunakan One-Hot Encoding
# ─────────────────────────────────────────────
categorical_cols = ['sex', 'chest pain type', 'fasting blood sugar',
                    'resting ecg', 'exercise angina', 'ST slope']

df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True, dtype=int)

print("[OK] One-Hot Encoding berhasil diterapkan.")
print("\nPreview 5 baris pertama setelah One-Hot Encoding:")
print(df_encoded.head())

print("\nInformasi DataFrame setelah One-Hot Encoding:")
df_encoded.info()

# ─────────────────────────────────────────────
# 10. Pengecekan distribusi class target
# ─────────────────────────────────────────────
target_counts = df_encoded['target'].value_counts()

num_target_classes = df_encoded['target'].nunique()
print(f"Jumlah kelas target adalah: {num_target_classes}")
print(f"Nilai-nilai unik dalam kolom 'target' adalah: {df_encoded['target'].unique()}")
print("Distribusi Kelas Target:")
print(target_counts)

plt.figure(figsize=(6, 4))
sns.countplot(x='target', data=df_encoded)
plt.title('Distribusi Kelas Target (0: Sehat, 1: Penyakit Jantung)')
plt.show()

# ─────────────────────────────────────────────
# 11. Scaling menggunakan StandardScaler
# ─────────────────────────────────────────────
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
features_to_scale = ['age', 'resting bp s', 'cholesterol', 'max heart rate', 'oldpeak']
df_encoded[features_to_scale] = scaler.fit_transform(df_encoded[features_to_scale])

print("[OK] Standarisasi (Scaling) berhasil dilakukan.")

print("\n[OK] Preprocessing selesai.")
print(f"   Jumlah data setelah preprocessing: {df_encoded.shape[0]} baris, {df_encoded.shape[1]} kolom")
