# Klasifikasi Penyakit Jantung — Machine Learning UTS

**Nama :** Muhammad Syafiq Al Fajri  
**NIM :** A112415698
**VIDIO PENJELASAN LAPORAN:** https://youtu.be/YKqKfA6-PaQ

---

## Deskripsi Proyek

Proyek ini membangun model klasifikasi biner untuk memprediksi apakah seseorang menderita penyakit jantung (`target = 1`) atau tidak (`target = 0`) berdasarkan data klinis. Tiga algoritma dibandingkan: **K-Nearest Neighbors (KNN)**, **Decision Tree**, dan **Naive Bayes (GaussianNB)**.

**Sumber Dataset:**  
- URL: https://data.mendeley.com/datasets/jtwbww4z9k/1  
- Kontributor: Sherko MURAD  
- DOI: 10.17632/jtwbww4z9k.1  
- Lisensi: CC BY 4.0

---

## Struktur Folder

```
ml-uts-a112415698-muhammadsyafiqalfajri/
├── dataset/
│   ├── Heart_Disease.csv
│   └── Heart_Disease_clean.csv
├── models/
│   └── best_model.joblib
├── notebooks/
│   └── UTS_ML_a112415698.ipynb
├── PREPROCESSING/
│   └── notebooks/
├── reports/
│   └── README.md
├── src/
│   ├── evaluate.py
│   ├── preprocessing.py
│   ├── train_decisiontree.py
│   ├── train_knn.py
│   └── train_naivebayes.py
└── requirements.txt
```

---

## Alur Pipeline

```
Dataset CSV
    │
    ▼
preprocessing.py
  ├── Konversi tipe data (oldpeak: object → float)
  ├── Cek missing value
  ├── Imputasi nilai 0 pada cholesterol & resting bp s → median
  ├── Hapus duplikat
  ├── Deteksi & capping outlier (IQR) pada kolom numerik murni
  ├── One-Hot Encoding kolom kategorikal
  └── StandardScaler pada kolom numerik murni
    │
    ▼
train_test_split (80% train / 20% test, stratified)
    │
    ▼
SMOTE (oversampling pada data train saja)
    │
    ├──► train_knn.py           → KNN baseline + GridSearchCV (scoring: F1)
    ├──► train_decisiontree.py  → DT baseline + GridSearchCV (scoring: Recall)
    └──► train_naivebayes.py    → GaussianNB baseline + GridSearchCV (scoring: Recall)
    │
    ▼
evaluate.py
  ├── Latih & evaluasi semua model (Baseline, KNN, DT, NB)
  ├── 5-Fold Stratified Cross-Validation
  ├── Tabel perbandingan performa
  ├── Visualisasi bar chart metrik
  └── Simpan model terbaik → models/best_model.joblib
```

---

## Kolom Dataset

| Kolom               | Tipe    | Keterangan                                      |
|---------------------|---------|-------------------------------------------------|
| age                 | int     | Usia pasien                                     |
| sex                 | int     | Jenis kelamin (0=Perempuan, 1=Laki-laki)        |
| chest pain type     | int     | Tipe nyeri dada (1–4)                           |
| resting bp s        | int     | Tekanan darah istirahat (mmHg)                  |
| cholesterol         | int     | Kolesterol serum (mg/dl)                        |
| fasting blood sugar | int     | Gula darah puasa > 120 mg/dl (0=Tidak, 1=Ya)   |
| resting ecg         | int     | Hasil EKG istirahat (0–2)                       |
| max heart rate      | int     | Detak jantung maksimum                          |
| exercise angina     | int     | Angina akibat olahraga (0=Tidak, 1=Ya)          |
| oldpeak             | float   | Depresi ST akibat olahraga                      |
| ST slope            | int     | Kemiringan segmen ST puncak (1–3)               |
| **target**          | **int** | **0 = Sehat, 1 = Penyakit Jantung**             |

---

## Langkah Preprocessing

1. **Konversi tipe data** — kolom `oldpeak` menggunakan koma sebagai desimal, dikonversi ke `float`.
2. **Imputasi** — nilai `0` pada `cholesterol` dan `resting bp s` tidak mungkin secara medis; diganti `NaN` lalu diisi dengan median.
3. **Hapus duplikat** — 272 baris duplikat ditemukan dan dihapus.
4. **Capping outlier (IQR)** — diterapkan pada kolom numerik murni: `age`, `resting bp s`, `cholesterol`, `max heart rate`, `oldpeak`.
5. **One-Hot Encoding** — kolom: `sex`, `chest pain type`, `fasting blood sugar`, `resting ecg`, `exercise angina`, `ST slope` (dengan `drop_first=True`).
6. **StandardScaler** — normalisasi kolom numerik murni.
7. **SMOTE** — diterapkan hanya pada data train untuk menghindari data leakage.

---

## Model & Hyperparameter Tuning

### KNN
- Baseline: `k=5`, `metric=euclidean`
- Tuning via `GridSearchCV` (scoring: **F1**)
  - `n_neighbors`: [3, 5, 7, 9, 11, 13, 15]
  - `metric`: [euclidean, manhattan]
  - `weights`: [uniform, distance]

### Decision Tree
- Baseline: `criterion=gini`, `max_depth=None`
- Tuning via `GridSearchCV` (scoring: **Recall**)
  - `criterion`: [gini, entropy]
  - `max_depth`: [3, 4, 5, 6, 7, 8, None]
  - `min_samples_split`: [2, 5, 10, 20]
  - `min_samples_leaf`: [1, 2, 5, 10]
  - `class_weight`: [None, balanced]

### Naive Bayes (GaussianNB)
- Baseline: default `GaussianNB`
- Tuning via `GridSearchCV` (scoring: **Recall**)
  - `var_smoothing`: `np.logspace(-11, -7, 20)`

---

## Metrik Evaluasi

| Metrik    | Keterangan                                                      |
|-----------|-----------------------------------------------------------------|
| Accuracy  | Proporsi prediksi benar secara keseluruhan                      |
| Precision | Dari yang diprediksi sakit, berapa yang benar-benar sakit       |
| Recall    | Dari yang benar-benar sakit, berapa yang berhasil terdeteksi (**prioritas utama** — konteks medis) |
| F1-Score  | Harmonic mean antara Precision dan Recall                       |
| AUC-ROC   | Kemampuan model membedakan kelas positif dan negatif            |
| Gap       | Selisih Acc Train − Acc Test (indikator overfitting, > 0.05 = overfit) |

---

## Cara Menjalankan

Pastikan dependensi sudah terinstal:

```bash
pip install pandas numpy scikit-learn imbalanced-learn matplotlib seaborn joblib
```

Jalankan dari folder `src/`:

```bash
# Preprocessing saja
python src/preprocessing.py

# Training per model
python src/train_knn.py
python src/train_decisiontree.py
python src/train_naivebayes.py

# Evaluasi & perbandingan semua model (+ simpan best model)
python src/evaluate.py
```

> **Catatan:** Setiap file `train_*.py` dan `evaluate.py` sudah menyertakan pipeline preprocessing secara mandiri, sehingga bisa dijalankan langsung tanpa menjalankan `preprocessing.py` terlebih dahulu.

---

## Hasil

Model terbaik berdasarkan **Recall tertinggi** adalah **KNN Tuned**, karena dalam konteks medis meminimalkan *false negative* (pasien sakit yang tidak terdeteksi) lebih penting daripada meminimalkan *false positive*.

Model terbaik disimpan di:
```
models/best_model.joblib
```

Untuk memuat model:
```python
import joblib
model = joblib.load('models/best_model.joblib')
predictions = model.predict(X_test)
```
