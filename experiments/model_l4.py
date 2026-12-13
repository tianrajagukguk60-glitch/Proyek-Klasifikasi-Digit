import os
import glob
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score, classification_report

# 1. Memuat dataset standar load_digits
digits = load_digits()
X, y = digits.data, digits.target
print(f"Total citra load_digits: {len(X)} | Jumlah per kelas: {np.bincount(y)}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# 2. Definisi 4 Model sesuai Panduan Kelompok 4
models = {
    'Baseline': DummyClassifier(strategy='most_frequent'),
    'LogReg': make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    'MLP': make_pipeline(StandardScaler(), MLPClassifier(
        hidden_layer_sizes=(32,), max_iter=2000, random_state=42)),
    'RandomForest': RandomForestClassifier(n_estimators=200, random_state=42),
}

# 3. Evaluasi 5-Fold Cross Validation
print("\n=== TABEL 5-FOLD CV PADA LOAD_DIGITS (TRAIN) ===")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for nama, m in models.items():
    h = cross_validate(m, X_train, y_train, cv=cv, scoring=['accuracy', 'f1_macro'])
    print(f"{nama:13s} | Accuracy = {h['test_accuracy'].mean():.3f} | Macro F1 = {h['test_f1_macro'].mean():.3f}")

# 4. Latih MLP dan evaluasi pada Data Uji load_digits
mlp = models['MLP'].fit(X_train, y_train)
pred_test = mlp.predict(X_test)
f1_test = f1_score(y_test, pred_test, average='macro')
salah_test = np.where(pred_test != y_test)[0]

print(f"\n=== EVALUASI DATA UJI LOAD_DIGITS (MLP) ===")
print(f"Macro F1 Uji : {f1_test:.3f}")
print(f"Salah tebak  : {len(salah_test)} dari {len(y_test)} citra")

# Simpan gambar Confusion Matrix & contoh salah pada load_digits
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
ConfusionMatrixDisplay.from_predictions(y_test, pred_test, ax=ax[0], colorbar=False)
ax[0].set_title('Confusion Matrix MLP (load_digits)')
if len(salah_test) > 0:
    grid = np.hstack([X_test[i].reshape(8, 8) for i in salah_test[:8]])
    ax[1].imshow(grid, cmap='gray_r')
    ax[1].set_title('Salah: ' + ', '.join(f'{y_test[i]}->{pred_test[i]}' for i in salah_test[:8]))
else:
    ax[1].text(0.5, 0.5, 'Tidak ada kesalahan klasifikasi', ha='center', va='center')
ax[1].axis('off')
plt.tight_layout()
plt.savefig('L4_analisis_load_digits.png', dpi=150)

# 5. Uji Pertama pada 100 Dataset Tulisan Tangan Kelompok (dataset/processed)
X_own, y_own, penulis_list = [], [], []
npy_files = sorted(glob.glob(os.path.join('dataset', 'processed', 'P*', '*.npy')))

for file_path in npy_files:
    fitur = np.load(file_path).reshape(-1)  # Pastikan bentuknya 1D (64,)
    label = int(os.path.splitext(os.path.basename(file_path))[0])  # Ambil nama file '0'-'9'
    penulis = os.path.basename(os.path.dirname(file_path))  # Ambil folder 'P01'-'P10'
    X_own.append(fitur)
    y_own.append(label)
    penulis_list.append(penulis)

X_own = np.array(X_own)
y_own = np.array(y_own)

pred_own = mlp.predict(X_own)
acc_own = accuracy_score(y_own, pred_own)
f1_own = f1_score(y_own, pred_own, average='macro')
salah_own = np.where(pred_own != y_own)[0]

print(f"\n=== UJI PERTAMA PADA TULISAN SENDIRI ({len(X_own)} CITRA) ===")
print(f"Akurasi Tulisan Sendiri : {acc_own:.3f} ({len(X_own) - len(salah_own)}/{len(X_own)} benar)")
print(f"Macro F1 Tulisan Sendiri: {f1_own:.3f}")
print("\nLaporan per Digit:")
print(classification_report(y_own, pred_own, zero_division=0))

# Simpan gambar Confusion Matrix & contoh salah pada tulisan sendiri
fig2, ax2 = plt.subplots(1, 2, figsize=(13, 5))
ConfusionMatrixDisplay.from_predictions(y_own, pred_own, ax=ax2[0], colorbar=False)
ax2[0].set_title(f'Confusion Matrix Tulisan Sendiri (Acc: {acc_own:.2f})')

if len(salah_own) > 0:
    grid_own = np.hstack([X_own[i].reshape(8, 8) for i in salah_own[:8]])
    ax2[1].imshow(grid_own, cmap='gray_r')
    baris1 = ', '.join(f'{y_own[i]}->{pred_own[i]}({penulis_list[i]})' for i in salah_own[:4])
    baris2 = ', '.join(f'{y_own[i]}->{pred_own[i]}({penulis_list[i]})' for i in salah_own[4:8])
    ax2[1].set_title(f'Contoh Salah:\n{baris1}\n{baris2}', fontsize=10)

ax2[1].axis('off')
plt.tight_layout()
plt.savefig('L4_analisis_tulisan_sendiri.png', dpi=150, bbox_inches='tight')
print("\nGrafik berhasil disimpan: L4_analisis_load_digits.png & L4_analisis_tulisan_sendiri.png")