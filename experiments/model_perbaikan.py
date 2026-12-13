"""
Pelatihan dan evaluasi model digit Kelompok 4.
Jalankan dari folder proyek: python model_perbaikan.py
"""
import os
import glob
import json
import pickle
import numpy as np
import matplotlib.pyplot as plt

from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score, ConfusionMatrixDisplay, classification_report

from preprocessing_final import gambar_ke_fitur_final
from PIL import Image, ImageOps


def gambar_ke_fitur_lama(path):
    """Implementasi preprocessing lama dari praproses_k4.py untuk pembanding."""
    img = ImageOps.grayscale(Image.open(path))
    arr = np.asarray(ImageOps.invert(img)).copy()
    arr[arr < 60] = 0
    ys, xs = np.nonzero(arr)
    if len(ys) == 0:
        raise ValueError(f"Tidak ada digit terdeteksi: {path}")
    arr = arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    side = max(arr.shape) + 8
    canvas = np.zeros((side, side), dtype=np.uint8)
    y0 = (side - arr.shape[0]) // 2
    x0 = (side - arr.shape[1]) // 2
    canvas[y0:y0 + arr.shape[0], x0:x0 + arr.shape[1]] = arr
    small = Image.fromarray(canvas).resize((8, 8), Image.Resampling.LANCZOS)
    return (np.asarray(small, dtype=np.float32) / 255.0 * 16.0).reshape(64)


def augmentasi_geser(X_data, y_data):
    """Geser 1 piksel tanpa wrap-around; augmentasi hanya pada fold training."""
    images = X_data.reshape(-1, 8, 8)
    X_aug, y_aug = [X_data], [y_data]
    for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        shifted = np.zeros_like(images)
        src_y = slice(max(0, -dy), min(8, 8 - dy))
        dst_y = slice(max(0, dy), min(8, 8 + dy))
        src_x = slice(max(0, -dx), min(8, 8 - dx))
        dst_x = slice(max(0, dx), min(8, 8 + dx))
        shifted[:, dst_y, dst_x] = images[:, src_y, src_x]
        X_aug.append(shifted.reshape(-1, 64))
        y_aug.append(y_data)
    return np.vstack(X_aug), np.concatenate(y_aug)


class AugmentedClassifier(ClassifierMixin, BaseEstimator):
    """Estimator sklearn yang mengaugmentasi hanya data fit setiap fold."""
    def __init__(self, estimator=None, use_aug=True):
        self.estimator = estimator
        self.use_aug = use_aug

    def fit(self, X, y):
        self.model_ = clone(self.estimator)
        if self.use_aug:
            X_fit, y_fit = augmentasi_geser(np.asarray(X), np.asarray(y))
        else:
            X_fit, y_fit = X, y
        self.model_.fit(X_fit, y_fit)
        self.classes_ = self.model_.classes_
        return self

    def predict(self, X):
        return self.model_.predict(X)

    def predict_proba(self, X):
        return self.model_.predict_proba(X)


def muat_data_tulisan():
    X_old, X_new, y, writers = [], [], [], []
    paths = sorted(glob.glob(os.path.join("dataset", "raw", "P*", "*")))
    for path in paths:
        ext = os.path.splitext(path)[1].lower()
        if ext not in {".jpg", ".jpeg", ".png"}:
            continue
        writer = os.path.basename(os.path.dirname(path))
        label_text = os.path.splitext(os.path.basename(path))[0]
        if not label_text.isdigit() or not 0 <= int(label_text) <= 9:
            continue
        proc_path = os.path.join("dataset", "processed", writer, label_text + ".npy")
        if not os.path.exists(proc_path):
            raise FileNotFoundError(f"Fitur belum dibuat: {proc_path}. Jalankan python main.py")
        X_old.append(gambar_ke_fitur_lama(path))
        X_new.append(gambar_ke_fitur_final(path).reshape(64))
        y.append(int(label_text))
        writers.append(writer)
    if len(y) < 30 or len(set(writers)) < 5:
        raise ValueError("Data tulisan tangan belum cukup. Butuh minimal 30 gambar dari 5 penulis.")
    return np.asarray(X_old), np.asarray(X_new), np.asarray(y), np.asarray(writers)


def split_penulis(y, writers):
    """Pisahkan berdasarkan penulis agar tulisan satu orang tidak bocor ke set lain."""
    indices = np.arange(len(y))
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_val_idx, test_idx = next(gss1.split(indices, y, groups=writers))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=43)
    train_rel, val_rel = next(gss2.split(train_val_idx, y[train_val_idx],
                                         groups=writers[train_val_idx]))
    return train_val_idx[train_rel], train_val_idx[val_rel], test_idx


def main():
    digits = load_digits()
    X_train, X_test, y_train, y_test = train_test_split(
        digits.data, digits.target, test_size=0.2, stratify=digits.target, random_state=42
    )

    print("=== TUNING MLP: 5-FOLD CV ===")
    base_pipe = make_pipeline(
        StandardScaler(),
        MLPClassifier(max_iter=2000, early_stopping=True, random_state=42)
    )
    wrapped = AugmentedClassifier(estimator=base_pipe, use_aug=True)
    params = {
        "estimator__mlpclassifier__hidden_layer_sizes": [(32,), (64,), (64, 32)],
        "estimator__mlpclassifier__alpha": [0.001, 0.01]
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    search = GridSearchCV(wrapped, params, cv=cv, scoring="f1_macro",
                          n_jobs=-1, refit=True, error_score="raise")
    search.fit(X_train, y_train)
    # Simpan pipeline sklearn biasa agar bisa dibuka app tanpa class custom.
    model = search.best_estimator_.model_
    pred_std = model.predict(X_test)
    print("Parameter terbaik:", search.best_params_)
    print(f"Macro F1 load_digits (test): {f1_score(y_test, pred_std, average='macro'):.3f}")
    print(f"Akurasi load_digits (test): {accuracy_score(y_test, pred_std):.3f}")

    X_old, X_own, y_own, writers = muat_data_tulisan()
    tr_idx, val_idx, test_idx = split_penulis(y_own, writers)
    print(f"\nData tulisan tangan: {len(y_own)} gambar, {len(set(writers))} penulis")
    print("Penulis pelatihan :", sorted(set(writers[tr_idx])))
    print("Penulis validasi  :", sorted(set(writers[val_idx])))
    print("Penulis uji       :", sorted(set(writers[test_idx])))

    # PENTING: model final harus belajar dari foto tulisan tangan proyek.
    # Sebelumnya model hanya dilatih pada load_digits; foto proyek hanya dipakai
    # untuk evaluasi. Sekarang foto dari penulis TRAIN saja digabung dengan
    # load_digits. Penulis validasi dan uji tetap tidak disentuh saat fit.
    X_final_train = np.vstack([digits.data.astype(np.float32), X_own[tr_idx]])
    y_final_train = np.concatenate([digits.target, y_own[tr_idx]])
    X_final_aug, y_final_aug = augmentasi_geser(X_final_train, y_final_train)
    final_model = clone(search.best_estimator_.estimator)
    final_model.fit(X_final_aug, y_final_aug)
    model = final_model
    print(f"Model final dilatih dengan {len(digits.data)} contoh load_digits + "
          f"{len(tr_idx)} foto tulisan tangan training (setelah augmentasi: {len(y_final_aug)}).")

    # Bandingkan preprocessing lama dan baru pada penulis uji yang sama.
    old_acc = accuracy_score(y_own[test_idx], model.predict(X_old[test_idx]))
    new_acc = accuracy_score(y_own[test_idx], model.predict(X_own[test_idx]))
    print(f"Akurasi preprocessing lama (set penulis uji): {old_acc:.3f}")
    print(f"Akurasi preprocessing baru (set penulis uji): {new_acc:.3f}")

    # Pilih threshold dari penulis validasi, bukan dari data uji.
    prob_val = model.predict_proba(X_own[val_idx])
    conf_val = prob_val.max(axis=1)
    pred_val = model.classes_[prob_val.argmax(axis=1)]
    y_val = y_own[val_idx]
    rows = []
    for th in np.arange(0.50, 0.96, 0.05):
        auto = conf_val >= th
        coverage = float(auto.mean())
        acc_auto = float(accuracy_score(y_val[auto], pred_val[auto])) if auto.any() else 0.0
        rows.append((float(th), coverage, acc_auto))
        print(f"Threshold {th:.2f} | coverage {coverage:.1%} | akurasi otomatis {acc_auto:.1%}")
    eligible = [r for r in rows if r[2] >= 0.90 and r[1] > 0]
    if eligible:
        threshold = max(eligible, key=lambda r: (r[1], r[2]))[0]
    else:
        # Jika validasi kecil belum mencapai 90%, pilih akurasi tertinggi
        # dan gunakan ambang lebih konservatif bila seri.
        threshold = max(rows, key=lambda r: (r[2], r[0]))[0]
    print(f"\nThreshold terpilih dari validasi: {threshold:.2f}")

    # Evaluasi satu kali pada penulis uji yang belum pernah dipakai untuk memilih threshold.
    prob_test = model.predict_proba(X_own[test_idx])
    conf_test = prob_test.max(axis=1)
    pred_test = model.classes_[prob_test.argmax(axis=1)]
    y_test_own = y_own[test_idx]
    auto = conf_test >= threshold
    coverage = float(auto.mean())
    auto_acc = float(accuracy_score(y_test_own[auto], pred_test[auto])) if auto.any() else 0.0
    print("\n=== EVALUASI AKHIR TULISAN TANGAN (PENULIS TERPISAH) ===")
    print(f"Akurasi keseluruhan: {accuracy_score(y_test_own, pred_test):.3f}")
    print(f"Coverage otomatis : {coverage:.1%} ({auto.sum()}/{len(auto)})")
    print(f"Akurasi otomatis   : {auto_acc:.3f}")
    print(f"Perlu cek manual  : {(1-coverage):.1%}")
    print(classification_report(y_test_own, pred_test, labels=np.arange(10), zero_division=0))

    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(y_test_own, pred_test, labels=np.arange(10),
                                             ax=ax, colorbar=False)
    ax.set_title("Confusion Matrix - Penulis Uji")
    plt.tight_layout()
    plt.savefig("Perbaikan_analisis_tulisan_sendiri.png", dpi=160)
    plt.close(fig)

    with open("model_mlp_final.pkl", "wb") as f:
        pickle.dump(model, f)
    with open("model_metadata.json", "w", encoding="utf-8") as f:
        json.dump({"threshold": threshold, "input_shape": [1, 64],
                   "feature_range": [0, 16]}, f, indent=2)
    print("\nModel tersimpan: model_mlp_final.pkl")
    print("Metadata threshold tersimpan: model_metadata.json")


if __name__ == "__main__":
    main()
