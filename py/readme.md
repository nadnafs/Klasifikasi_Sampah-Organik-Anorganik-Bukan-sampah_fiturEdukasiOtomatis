
---

#  Sistem Deteksi Sampah Menggunakan Pengolahan Citra & Machine Learning

Project ini merupakan aplikasi **klasifikasi sampah** berbasis **Pengolahan Citra Digital** dan **Machine Learning (SVM)** yang mampu mendeteksi jenis sampah **organik dan anorganik** melalui **upload gambar** maupun **kamera real-time** menggunakan **Flask**.

---

##  Fitur Utama

* Upload gambar sampah untuk diklasifikasikan
* Deteksi sampah **real-time melalui kamera**
* Ekstraksi fitur menggunakan **HOG + Histogram Warna**
* Klasifikasi menggunakan **Support Vector Machine (SVM)**
* Output kategori: **Organik / Anorganik**
* Tampilan web sederhana (Flask + HTML)

---

##  Struktur Folder

```
PENGOLAHAN CITRA/
│
├── py/
│   ├── .venv/                 # Virtual environment
│   ├── garbage_classification/# Dataset sampah
│   ├── static/
│   │   └── uploads/           # Hasil upload gambar
│   ├── templates/
│   │   ├── index.html         # Halaman upload
│   │   └── camera.html        # Halaman kamera real-time
│   ├── app.py                 # Program utama Flask
│   ├── model_sampah.pkl       # Model SVM terlatih
│   ├── requirements.txt       # Daftar library
│   └── readme.md              # Dokumentasi project
```

---

##  Versi Python yang DIDUKUNG (WAJIB)

Project ini **TIDAK kompatibel** dengan Python versi terbaru.

 **Gunakan Python 3.10.x (REKOMENDASI)**
 Jangan gunakan Python 3.12 / 3.13 / 3.14

###  Download Python 3.10

 [https://www.python.org/downloads/release/python-31013/](https://www.python.org/downloads/release/python-31013/)

Saat install:

* ✔ Centang **Add Python to PATH**
* ✔ Pilih **Install for all users**

---

##  Langkah Setup Project (Step-by-Step)

### 1️ Clone / Salin Project

Masuk ke folder project:

```bash
cd "PENGOLAHAN CITRA/py"
```

---

### 2️ Buat Virtual Environment

```bash
py -3.10 -m venv .venv
```

Aktifkan:

```bash
.venv\Scripts\activate
```

Cek versi Python:

```bash
python --version
```

Harus muncul:

```
Python 3.10.x
```

---

### 3️ Install Semua Library

```bash
pip install -r requirements.txt
```

---

### 4️ Jalankan Aplikasi

```bash
python app.py
```

Jika berhasil, akan muncul:

```
Running on http://127.0.0.1:5000
```

---

## Cara Menggunakan Aplikasi

###  Upload Gambar

Buka browser:

```
http://127.0.0.1:5000
```

* Upload gambar sampah
* Sistem menampilkan hasil klasifikasi & tingkat kepercayaan

---

###  Kamera Real-Time

Buka:

```
http://127.0.0.1:5000/camera
```

* Deteksi sampah langsung dari kamera
* Tampilan **tidak mirror (kamera asli)**

---

##  Teknologi yang Digunakan

* Python 3.10
* OpenCV
* scikit-image (HOG)
* scikit-learn (SVM)
* Flask
* NumPy
* Joblib

---

##  Catatan Penting

* Pastikan kamera **tidak digunakan aplikasi lain**
* Dataset harus berada di folder `garbage_classification`
* File `model_sampah.pkl` otomatis dibuat saat training pertama

---
