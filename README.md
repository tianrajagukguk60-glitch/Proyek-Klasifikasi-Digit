
# Klasifikasi Citra Digit Tulisan Tangan untuk Digitalisasi Formulir

**Proyek Artificial Intelligence – Kelompok 4**

## 👥 1. Identitas Kelompok

| Jabatan | Nama |
|---|---|
| Ketua | Christian Andrico R. |
| Data Engineer | Fakta Rastra B. |
| Model Engineer | Mauzha Hasanah |
| App/Integration Engineer | Rilvia Sherenina |
| QA & Ethics Officer | Hilman Fahmi |

---

## 2. Dokumentasi dan Hasil Proyek

Bagian ini berisi dokumentasi dan hasil pengerjaan proyek Kelompok 4.

### PPT Presentasi

Materi presentasi yang menjelaskan proses pengembangan, metode, dan hasil proyek.

[**Lihat PPT Presentasi →**](LINK_PPT)

### Laporan Kelompok

Dokumen laporan lengkap yang berisi pembahasan proyek mulai dari latar belakang, rumusan masalah, metode, proses pengerjaan, pengujian, hingga hasil.

[**Baca Laporan Kelompok →**](LINK_LAPORAN)

### Video Demo

Video demonstrasi penggunaan aplikasi klasifikasi digit tulisan tangan.

[**Tonton Video Demo →**](LINK_VIDEO_DEMO)

---

## 3. Deskripsi Proyek

Proyek ini merupakan pengembangan sistem Artificial Intelligence (AI) untuk mengenali angka tulisan tangan dari gambar. Sistem dibuat untuk mengklasifikasikan angka 0 sampai 9 dan membantu proses digitalisasi formulir, khususnya dalam kegiatan administrasi.

Sistem menggunakan metode Machine Learning dengan model Multi-Layer Perceptron (MLP). Sebelum gambar diproses oleh model, dilakukan preprocessing untuk mengubah citra menjadi fitur berukuran 8×8 piksel.

## 4. Rumusan Masalah dan Jawaban

### 4.1 Bagaimana membandingkan performa baseline, Logistic Regression, MLP, dan Random Forest pada dataset `load_digits`?

**Jawaban:**

Pengujian dilakukan menggunakan Dummy Classifier, Logistic Regression, MLP, dan Random Forest. Berdasarkan hasil eksperimen, MLP memperoleh nilai Macro F1 sebesar 0,969 pada dataset `load_digits`.

### 4.2 Bagaimana performa model ketika diuji menggunakan citra digit tulisan tangan yang dikumpulkan sendiri?

**Jawaban:**

Pengujian menggunakan 100 gambar tulisan tangan dari 10 penulis. Setelah perbaikan preprocessing dan model, akurasi pada 20 gambar dari penulis yang dipisahkan untuk pengujian mencapai 65%.

### 4.3 Bagaimana preprocessing dan augmentasi dapat membantu model mengenali variasi tulisan tangan?

**Jawaban:**

Preprocessing digunakan untuk memperbaiki gambar sebelum diproses model, sedangkan augmentasi dilakukan dengan menggeser posisi gambar satu piksel. Akurasi pengujian meningkat dari sekitar 22% menjadi 65% setelah perbaikan yang dilakukan.

### 4.4 Bagaimana menerapkan ambang keyakinan agar prediksi yang meragukan dapat diarahkan untuk pemeriksaan manual?

**Jawaban:**

Sistem menggunakan ambang keyakinan sebesar 55%. Prediksi di bawah nilai tersebut diberi status *perlu dicek manual*, sedangkan prediksi yang mencapai atau melebihi nilai tersebut diberi status *otomatis*. Coverage prediksi otomatis mencapai 85% dengan akurasi sekitar 70,6% pada prediksi otomatis.

---

## 5. Tujuan Proyek

- Membangun sistem klasifikasi digit tulisan tangan angka 0–9.
- Mengolah gambar menjadi fitur berukuran 8×8 piksel.
- Mengevaluasi model menggunakan dataset standar dan data tulisan tangan kelompok.
- Menerapkan ambang keyakinan untuk menentukan prediksi otomatis atau pemeriksaan manual.
- Mengembangkan aplikasi web untuk melakukan prediksi digit.

## 6. Dataset

Proyek menggunakan dua sumber data:

| Dataset | Jumlah | Keterangan |
|---|---:|---|
| `load_digits` | 1.797 citra | Dataset digit dari Scikit-learn dengan ukuran 8×8 piksel. |
| Tulisan tangan kelompok | 100 citra | Terdiri dari 10 penulis, masing-masing menulis angka 0–9. |

Data tulisan tangan kelompok menggunakan kode anonim P01 sampai P10.

## 7. Alur Kerja Sistem

1. **Pengumpulan Data:** Mengumpulkan gambar tulisan tangan angka 0–9.
2. **Preprocessing:** Mengubah gambar menjadi grayscale, mengurangi noise, memotong area digit, dan mengubah ukuran menjadi 8×8 piksel.
3. **Pelatihan Model:** Melatih model Machine Learning menggunakan data pelatihan.
4. **Evaluasi Model:** Mengukur performa model menggunakan metrik evaluasi.
5. **Perbaikan Model:** Melakukan tuning MLP, augmentasi data, dan perbaikan preprocessing.
6. **Implementasi Aplikasi:** Mengintegrasikan model ke aplikasi web menggunakan Flask.
7. **Pengujian:** Menguji prediksi gambar, tingkat keyakinan, dan penyimpanan riwayat.

## 8. Struktur Proyek

```text
Proyek-Klasifikasi-Digit/
│
├── dataset/
│   ├── raw/
│   └── processed/
│
├── templates/
│   └── index.html
│
├── app.py
├── main.py
├── praproses_k4.py
├── preprocessing_final.py
├── model_l4.py
├── model_perbaikan.py
├── visualisasi.py
├── cek_data.py
├── cek_gambar.py
├── model_mlp_final.pkl
├── model_metadata.json
├── log_prediksi.db
├── requirements.txt
└── README.md
```

## 9. Fungsi File Utama

| File | Fungsi |
|---|---|
| `main.py` | Menjalankan preprocessing data tulisan tangan. |
| `praproses_k4.py` | Berisi fungsi preprocessing tahap awal. |
| `preprocessing_final.py` | Mengolah gambar menjadi fitur 8×8 piksel. |
| `model_l4.py` | Melakukan eksperimen dan evaluasi awal model. |
| `model_perbaikan.py` | Melakukan tuning MLP, augmentasi, evaluasi, dan menyimpan model final. |
| `app.py` | Menjalankan aplikasi web untuk prediksi digit. |
| `visualisasi.py` | Menampilkan visualisasi data dan hasil eksperimen. |
| `cek_data.py` | Memeriksa data yang digunakan. |
| `cek_gambar.py` | Memeriksa gambar yang digunakan. |
| `model_mlp_final.pkl` | Menyimpan model MLP final. |
| `model_metadata.json` | Menyimpan informasi model dan ambang keyakinan. |
| `log_prediksi.db` | Menyimpan riwayat prediksi menggunakan SQLite. |
| `requirements.txt` | Berisi daftar library yang diperlukan. |

## 10. Instalasi

Pastikan Python versi 3.10–3.12 sudah terpasang.

Buka terminal pada folder proyek, kemudian jalankan:

**Membuat virtual environment:**

```bash
python -m venv .venv
```

**Mengaktifkan virtual environment pada Windows:**

```bash
.venv\Scripts\activate
```

**Menginstal library:**

```bash
pip install -r requirements.txt
```

## 11. Cara Menjalankan Proyek

Jalankan perintah berikut secara berurutan dari folder utama proyek.

**1. Preprocessing data**

```bash
python main.py
```

**2. Pelatihan dan evaluasi model**

```bash
python model_perbaikan.py
```

**3. Menjalankan aplikasi web**

```bash
python app.py
```

Setelah aplikasi berjalan, buka browser dan akses:

```text
http://127.0.0.1:5000
```

## 12. Hasil Evaluasi

| Indikator | Hasil |
|---|---:|
| Jumlah data `load_digits` | 1.797 citra |
| Jumlah data tulisan tangan | 100 citra |
| Macro F1 pada `load_digits` | 0,969 |
| Akurasi tulisan tangan setelah perbaikan | 65% |
| Ambang keyakinan | 55% |
| Coverage prediksi otomatis | 85% |
| Akurasi prediksi otomatis | Sekitar 70,6% |

Hasil pengujian menunjukkan bahwa model memiliki performa baik pada dataset standar, tetapi pengenalan tulisan tangan nyata masih menghadapi tantangan karena adanya perbedaan bentuk dan posisi angka dari setiap penulis.

## 13. Fitur Aplikasi

- Mengunggah gambar digit untuk diprediksi.
- Menggambar angka melalui kanvas.
- Menampilkan hasil prediksi angka.
- Menampilkan tingkat keyakinan prediksi.
- Memberikan status otomatis atau perlu dicek manual.
- Menyimpan riwayat prediksi menggunakan SQLite.
- Menangani gambar kosong atau gambar yang tidak dapat diproses.

## 14. Etika dan Keterbatasan

Data tulisan tangan menggunakan kode anonim P01 sampai P10 untuk menjaga identitas penulis.

Sistem masih memiliki keterbatasan dalam mengenali variasi tulisan tangan, pencahayaan, ketebalan garis, dan kualitas gambar.

Hasil prediksi tidak selalu benar. Oleh karena itu, prediksi yang berstatus perlu dicek manual wajib diperiksa kembali oleh manusia. Prediksi otomatis juga tetap perlu diverifikasi sebelum digunakan untuk keperluan administrasi.

## 15. Pengembangan Selanjutnya

- Menambah jumlah data dan variasi tulisan tangan.
- Menguji model menggunakan lebih banyak penulis.
- Meningkatkan preprocessing untuk menangani gambar dengan kondisi berbeda.
- Mengevaluasi kembali ambang keyakinan.
- Melengkapi dokumentasi hasil pengujian model dan aplikasi.

---

