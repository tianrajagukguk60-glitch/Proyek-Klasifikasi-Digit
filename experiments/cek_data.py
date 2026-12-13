import numpy as np

data = np.load("dataset/processed/P01/5.npy")

print("Isi data:")
print(data)

print("Ukuran data:", data.shape)
print("Nilai minimum:", data.min())
print("Nilai maksimum:", data.max())