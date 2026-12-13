from praproses_k4 import gambar_ke_fitur
import numpy as np
from pathlib import Path

# Lokasi folder dataset
folder_raw = Path("dataset/raw")
folder_processed = Path("dataset/processed")

# Format gambar yang didukung
format_gambar = [".jpg", ".jpeg", ".png"]

# Menghitung jumlah proses
berhasil = 0
gagal = 0

print("=== MULAI PREPROCESSING DATASET ===\n")

# Memeriksa folder raw
if not folder_raw.exists():
    print("Folder dataset/raw tidak ditemukan!")

else:
    # Membaca seluruh folder penulis
    for folder_penulis in sorted(folder_raw.iterdir()):

        if not folder_penulis.is_dir():
            continue

        kode_penulis = folder_penulis.name

        # Membuat folder hasil sesuai kode penulis
        folder_hasil = folder_processed / kode_penulis
        folder_hasil.mkdir(parents=True, exist_ok=True)

        print(f"\nMemproses data {kode_penulis}:")

        # Membaca seluruh gambar dalam folder penulis
        for gambar in sorted(folder_penulis.iterdir()):

            if gambar.suffix.lower() not in format_gambar:
                continue

            try:
                # Mengubah gambar menjadi 64 fitur
                hasil = gambar_ke_fitur(str(gambar))

                # Menyimpan hasil preprocessing
                nama_output = gambar.stem + ".npy"
                lokasi_output = folder_hasil / nama_output

                np.save(lokasi_output, hasil)

                berhasil += 1

                print(f"  {gambar.name} -> {nama_output} [BERHASIL]")

            except Exception as e:
                gagal += 1
                print(f"  {gambar.name} [GAGAL]: {e}")

# Menampilkan laporan akhir
print("\n=== HASIL PREPROCESSING ===")
print("Jumlah gambar berhasil:", berhasil)
print("Jumlah gambar gagal:", gagal)
print("Lokasi hasil:", folder_processed)
print("\nPreprocessing selesai!")