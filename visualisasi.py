import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Kode penulis
penulis = "P10"

# Lokasi hasil preprocessing
folder = Path("dataset/processed") / penulis

# Membuat tampilan 2 baris dan 5 kolom
fig, axes = plt.subplots(2, 5, figsize=(12, 6))

for angka, ax in enumerate(axes.flat):

    lokasi = folder / f"{angka}.npy"

    if lokasi.exists():

        data = np.load(lokasi)
        gambar = data.reshape(8, 8)

        ax.imshow(
            gambar,
            cmap="gray",
            interpolation="nearest",
            vmin=0,
            vmax=16
        )

        ax.set_title(f"Angka {angka}")

    else:
        ax.set_title(f"Angka {angka}\nBelum diproses")

    ax.set_xticks([])
    ax.set_yticks([])

plt.suptitle(f"Visualisasi Preprocessing {penulis}")
plt.tight_layout()
plt.show()