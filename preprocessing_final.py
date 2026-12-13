"""
Praproses foto digit untuk model sklearn load_digits.
Output: array (1, 64), grayscale digit terang di latar gelap, rentang 0..16.
"""
from io import BytesIO
import numpy as np
from PIL import Image, ImageOps, ImageFilter
from scipy.ndimage import label, center_of_mass, shift


def _baca_gambar(source):
    if isinstance(source, Image.Image):
        return ImageOps.exif_transpose(source).convert("L")
    if isinstance(source, (bytes, bytearray)):
        source = BytesIO(source)
    try:
        return ImageOps.exif_transpose(Image.open(source)).convert("L")
    except Exception as exc:
        raise ValueError("File bukan gambar yang valid atau gambar rusak.") from exc


def _otsu_threshold(values):
    """Ambang Otsu sederhana untuk nilai foreground positif."""
    v = np.asarray(values, dtype=np.uint8)
    hist = np.bincount(v.ravel(), minlength=256).astype(float)
    total = v.size
    sum_total = np.dot(np.arange(256), hist)
    sum_bg = 0.0
    weight_bg = 0.0
    best_var = -1.0
    threshold = 0
    for t in range(256):
        weight_bg += hist[t]
        if weight_bg == 0:
            continue
        weight_fg = total - weight_bg
        if weight_fg == 0:
            break
        sum_bg += t * hist[t]
        mean_bg = sum_bg / weight_bg
        mean_fg = (sum_total - sum_bg) / weight_fg
        between = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
        if between > best_var:
            best_var, threshold = between, t
    return threshold


def gambar_ke_fitur_final(source):
    """
    Menangani foto JPG/PNG, pencahayaan tidak rata, latar terang/gelap.
    Tidak menebalkan goresan secara agresif agar bentuk digit tidak berubah.
    """
    gray = _baca_gambar(source)
    w, h = gray.size
    if min(w, h) < 12:
        raise ValueError("Resolusi gambar terlalu kecil.")

    # Kurangi bayangan dengan estimasi latar skala besar.
    radius = max(5, int(min(w, h) * 0.04))
    background = gray.filter(ImageFilter.GaussianBlur(radius=radius))
    a = np.asarray(gray, dtype=np.float32)
    b = np.asarray(background, dtype=np.float32)

    # Tentukan polaritas dari tepi: tulisan biasanya kontras terhadap kertas.
    border = np.concatenate((a[0, :], a[-1, :], a[:, 0], a[:, -1]))
    center = a[h // 4: 3 * h // 4, w // 4: 3 * w // 4]
    dark_ink = np.mean(border) >= np.mean(center)
    residual = (b - a) if dark_ink else (a - b)
    residual = np.clip(residual, 0, 255)

    # Hilangkan variasi sangat kecil akibat tekstur kertas, lalu ambang adaptif.
    positive = residual[residual > 0]
    if positive.size < 8 or float(np.percentile(positive, 99)) < 8:
        raise ValueError("Digit tidak terdeteksi. Pastikan angka terlihat jelas.")
    scaled = np.clip(residual, 0, 255).astype(np.uint8)
    otsu = _otsu_threshold(scaled)
    threshold = max(8, min(otsu, int(np.percentile(positive, 65))))
    mask = scaled >= threshold

    # Buang komponen noise sangat kecil; komponen utama tetap dipertahankan.
    labels, count = label(mask)
    if count == 0:
        raise ValueError("Digit tidak terdeteksi.")
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    largest = int(sizes.max())
    # Pertahankan komponen cukup besar, termasuk titik/garis kecil yang dekat.
    keep = sizes >= max(2, int(largest * 0.015))
    mask = keep[labels]
    if not mask.any():
        raise ValueError("Digit tidak terdeteksi.")

    # Gunakan intensitas residual hanya pada mask agar antialiasing tetap halus.
    ink = np.where(mask, residual, 0).astype(np.float32)
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    ink = ink[y0:y1, x0:x1]

    # Normalisasi kontras robust; jangan membiarkan satu noise menentukan skala.
    peak = float(ink.max())
    if peak <= 0:
        raise ValueError("Kontras digit terlalu rendah.")
    ink = np.clip(ink / peak * 255.0, 0, 255).astype(np.uint8)

    # Persegi dengan margin, lalu resize ke 8x8 sesuai load_digits.
    hh, ww = ink.shape
    side = max(hh, ww)
    margin = max(2, int(round(side * 0.18)))
    canvas_side = side + 2 * margin
    canvas = np.zeros((canvas_side, canvas_side), dtype=np.uint8)
    top = (canvas_side - hh) // 2
    left = (canvas_side - ww) // 2
    canvas[top:top + hh, left:left + ww] = ink

    small = Image.fromarray(canvas).resize((8, 8), Image.Resampling.LANCZOS)
    features = np.asarray(small, dtype=np.float32)

    # Pusatkan massa tinta; pergeseran dibatasi agar tidak memotong digit.
    if features.sum() > 1e-6:
        cy, cx = center_of_mass(features)
        dy = float(np.clip(3.5 - cy, -1.5, 1.5))
        dx = float(np.clip(3.5 - cx, -1.5, 1.5))
        features = shift(features, (dy, dx), order=1, mode="constant", cval=0.0)

    # Skala 0..16 (format load_digits), bukan membagi dengan maksimum noise.
    if features.max() > 0:
        features = features / features.max() * 16.0
    features = np.clip(features, 0.0, 16.0)
    if features.max() < 0.5:
        raise ValueError("Digit terlalu tipis atau terlalu redup untuk dibaca.")
    return features.reshape(1, 64)


def gambar_ke_fitur(source):
    """Alias agar kode lama tetap kompatibel."""
    return gambar_ke_fitur_final(source)
