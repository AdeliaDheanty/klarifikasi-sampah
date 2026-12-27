# ♻️ Purwarupa Klasifikasi Sampah Organik vs Nonorganik (CNN)

Purwarupa untuk **Proposal Penelitian UTS AI — Kelompok 5**:
*"Pengembangan Model Klasifikasi Sampah Organik dan Nonorganik Menggunakan Convolutional Neural Network (CNN) Berbasis Computer Vision"*.

- **Organik** = sisa sayuran & buah-buahan
- **Nonorganik** = botol plastik
- Model: **CNN usulan** (Tabel 3.4 proposal) + **MobileNetV2** sebagai pembanding (*baseline*)
- Evaluasi: *confusion matrix*, *accuracy*, *precision*, *recall*, *F1-score* (+ opsional 5-fold CV)

> Model di folder `model/` sudah dilatih dengan **data primer kelompok**.

---

## 📁 Isi folder

| File / folder | Fungsi |
|---|---|
| `dataset/organik/`, `dataset/nonorganik/` | Tempat foto. **Ganti isinya dengan data asli kelompok.** |
| `config.py` | Semua pengaturan (ukuran citra, epoch, learning rate, augmentasi, dll.) |
| `train.py` | Melatih + mengevaluasi model, menyimpan grafik & laporan |
| `app.py` | Purwarupa aplikasi (Streamlit): unggah foto / kamera → hasil klasifikasi |
| `Latih_Model_Colab.ipynb` | Notebook Google Colab (pakai GPU gratis, jauh lebih cepat) |
| `export_web.py` | (Opsional) ubah model ke TensorFlow.js untuk demo di browser |
| `model/` | Model hasil latih (`.keras`) |
| `hasil/` | Grafik akurasi/loss, confusion matrix, laporan metrik, `ringkasan.json` |

---

## 🔁 Cara mengganti dengan dataset asli kelompok

1. **Hapus** foto contoh di `dataset/organik/` dan `dataset/nonorganik/`.
2. **Masukkan** foto kalian:
   - foto sisa sayur/buah → `dataset/organik/`
   - foto botol plastik → `dataset/nonorganik/`
   - Format: `.jpg`, `.jpeg`, `.png`, `.webp`. Ukuran bebas (otomatis di-*resize* ke 224×224).
3. **Penamaan file (disarankan, sesuai Subbab 3.7 proposal):**

   ```
   org_kulitpisang_0012_a.jpg   org_kulitpisang_0012_b.jpg   ← 2 foto dari objek yang sama (no. 0012)
   non_botolaqua_0005_a.jpg     non_botolaqua_0005_b.jpg
   ```

   Pola `kelas_subkategori_NOMOROBJEK_sudut`. Dengan pola ini, semua foto dari **objek yang sama**
   otomatis masuk ke subset yang sama (latih/validasi/uji) → mencegah kebocoran data.
   Kalau nama file bebas, tetap bisa jalan, tapi setiap foto dianggap objek berbeda.
4. **Latih ulang** (lihat bagian berikut). Folder `model/` dan `hasil/` akan diperbarui otomatis.

---

## ▶️ Cara menjalankan

### Opsi A — Google Colab (disarankan, pakai GPU)
1. Upload seluruh folder `prototipe-klasifikasi-sampah` ke Google Drive.
2. Buka `Latih_Model_Colab.ipynb` di Colab → `Runtime → Change runtime type → T4 GPU`.
3. Jalankan sel satu per satu. Pelatihan ±5–15 menit untuk ±1.000 foto.

### Opsi B — Laptop sendiri
```bash
pip install -r requirements.txt
python train.py                 # latih CNN usulan + MobileNetV2
python train.py --kfold 5       # + 5-fold cross validation (opsional)
streamlit run app.py            # buka purwarupa aplikasi di browser
```
Tanpa GPU, pelatihan bisa makan waktu lama (beberapa menit per epoch).

### Pilihan perintah `train.py`
| Perintah | Keterangan |
|---|---|
| `--model cnn_usulan` / `--model mobilenetv2` | latih satu model saja |
| `--epochs 30` | ubah batas epoch (default 50, ada *early stopping*) |
| `--kfold 5` | tambah 5-fold cross validation untuk CNN usulan |
| `--dataset folder_lain` | pakai folder dataset lain |

---

## 📊 Keluaran yang bisa dipakai di laporan UAS

- `hasil/ringkasan.json` — semua angka metrik (accuracy, precision, recall, F1, TP/FN/FP/TN, jumlah parameter, waktu inferensi)
- `hasil/<model>_confusion_matrix.png` — untuk menjawab Rumusan Masalah 2
- `hasil/<model>_kurva.png` — grafik accuracy & loss tiap epoch (Rumusan Masalah 1)
- `hasil/<model>_salah_klasifikasi.png` — bahan analisis kesalahan
- `hasil/perbandingan_model.png` — perbandingan CNN usulan vs MobileNetV2
- `hasil/pembagian_data.csv` — daftar file di subset latih/validasi/uji

---

## 🧠 Ringkasan arsitektur CNN usulan

| No | Lapisan | Konfigurasi | Keluaran |
|---|---|---|---|
| 1 | Input | RGB 224×224×3, nilai piksel 0–1 | 224×224×3 |
| 2–4 | 3 blok konvolusi | Conv2D (32/64/128, 3×3) + BatchNorm + ReLU + MaxPool 2×2 | 28×28×128 |
| 5 | Global Average Pooling | — | 128 |
| 6 | Dense | 128, ReLU, Dropout 0,5 | 128 |
| 7 | Output | 1 neuron, sigmoid → P(nonorganik) | 1 |

Optimizer Adam (lr 0,001), *binary cross-entropy*, batch 32, EarlyStopping (patience 15),
ReduceLROnPlateau. Augmentasi (hanya data latih): flip horizontal, rotasi ±20°, geser 10%, zoom 20%, kecerahan ±20%.

---

## 🧪 Hasil dengan data primer kelompok

109 foto (organik 65, nonorganik 44) → latih 77, validasi 16, uji 16. Precision, recall, F1 = rata-rata makro.

| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| CNN Usulan (patience 15) | 75,00% | 74,60% | 74,60% | 74,60% |
| MobileNetV2 (baseline) | 93,75% | 95,00% | 92,86% | 93,52% |

Dengan patience 7, CNN Usulan hanya 56,25% (semua foto ditebak organik). Patience dinaikkan setelah
melihat hasil uji itu, jadi angka 75% cenderung optimistis. MobileNetV2 dilatih dengan patience 7
(berjalan penuh 50 epoch). Data uji hanya 16 foto.

Foto dari benda yang sama dicatat di `dataset/grup_objek.csv` (hasil pengamatan visual, perlu dicek).
