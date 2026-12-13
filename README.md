# Proyek Klasifikasi Citra Digit Tulisan Tangan — Kelompok 4

## Perbaikan yang diterapkan
- Satu fungsi preprocessing dipakai untuk data latihan foto dan endpoint Flask.
- Deteksi polaritas otomatis untuk tulisan gelap pada kertas terang maupun tulisan terang pada latar gelap.
- Pengurangan bayangan, pemotongan area digit, penghapusan komponen noise kecil, padding persegi, resize 8×8, dan pemusatan digit.
- Pemeriksaan gambar kosong/rusak agar aplikasi mengembalikan pesan yang jelas.
- MLP dituning dengan 5-fold CV; augmentasi geser dilakukan hanya pada bagian training tiap fold. Model final kemudian dilatih ulang menggunakan seluruh `load_digits` ditambah foto tulisan tangan dari penulis pada kelompok training saja.
- Validasi dan pengujian foto dipisah berdasarkan penulis untuk mengurangi kebocoran data.
- Threshold disimpan di `model_metadata.json` dan dibaca otomatis oleh Flask.
- Model disimpan sebagai pipeline sklearn biasa sehingga tidak bergantung pada class custom saat dibuka aplikasi.

## Instalasi
Disarankan Python 3.10–3.12.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## Urutan menjalankan
Jalankan perintah dari folder `Proyek-Klasifikasi-Digit`:

```bash
python main.py
python model_perbaikan.py
python app.py
```

Buka `http://127.0.0.1:5000` pada browser.

`main.py` memproses foto dalam `dataset/raw/P01` sampai `P10` dan menyimpan fitur 8×8 ke `dataset/processed`.
`model_perbaikan.py` melakukan tuning, evaluasi, lalu menghasilkan `model_mlp_final.pkl` dan `model_metadata.json`.
`app.py` menjalankan aplikasi Flask dan mencatat prediksi ke SQLite.

## Catatan evaluasi
Perbaikan penting pada versi ini: model yang disimpan tidak lagi hanya belajar dari `load_digits`. Model final juga belajar dari foto tulisan tangan milik proyek pada kelompok penulis training. Penulis validasi dan uji tetap dipisahkan agar tidak ikut dilatih.

Hasil eksperimen pada paket data ini:
- Macro F1 `load_digits` pada test split saat tuning: 0,969.
- Akurasi preprocessing baru pada 20 foto dari penulis uji: 0,650.
- Threshold yang dipilih dari penulis validasi: 0,55.
- Pada penulis uji: coverage otomatis 85% dan akurasi prediksi pada bagian otomatis sekitar 70,6%.
- Contoh foto angka 7 yang sebelumnya diprediksi 2, setelah model final dilatih dengan foto tulisan tangan proyek, diprediksi sebagai 7 dengan probabilitas sekitar 96,2%.

Angka tersebut adalah hasil eksperimen pada pembagian data ini, bukan jaminan untuk semua foto. Set uji penulis hanya berisi 20 foto dari 2 penulis, sehingga estimasinya masih memiliki ketidakpastian. Tambahkan lebih banyak penulis dan variasi kondisi foto sebelum digunakan untuk rekap nilai sungguhan.

## Tips mengambil foto
- Foto satu digit per gambar, jangan ada angka lain atau garis tabel yang menyentuh digit.
- Letakkan kertas rata, cahaya merata, hindari bayangan dan pantulan.
- Ambil gambar tegak lurus dari atas, fokus tajam, dan sisakan ruang di sekitar digit.
- Pastikan label file sesuai angka sebenarnya (`0.jpeg` sampai `9.jpeg`).
- Verifikasi semua hasil otomatis; status "perlu dicek manual" wajib diperiksa manusia.
