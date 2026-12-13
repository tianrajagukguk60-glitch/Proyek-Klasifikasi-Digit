"""Periksa praproses terbaru untuk satu foto digit."""
import sys
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from preprocessing_final import gambar_ke_fitur_final

path = sys.argv[1] if len(sys.argv) > 1 else "dataset/raw/P01/1.jpeg"
fitur = gambar_ke_fitur_final(path).reshape(8, 8)
print("File:", path)
print("Ukuran fitur:", fitur.shape)
print("Rentang nilai:", float(fitur.min()), "s.d.", float(fitur.max()))

fig, ax = plt.subplots(1, 2, figsize=(6, 3))
ax[0].imshow(Image.open(path).convert("L"), cmap="gray")
ax[0].set_title("Foto asli")
ax[1].imshow(fitur, cmap="gray_r", vmin=0, vmax=16, interpolation="nearest")
ax[1].set_title("Hasil 8×8")
for a in ax:
    a.axis("off")
plt.tight_layout()
plt.show()
