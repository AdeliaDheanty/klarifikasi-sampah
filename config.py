"""
Konfigurasi utama purwarupa klasifikasi sampah organik vs nonorganik.
Nilai default mengikuti rancangan di proposal (Bab III, Subbab 3.10).
Ubah di sini kalau kelompok ingin bereksperimen.
"""

# ---- Lokasi data & keluaran ----
DATASET_DIR = "dataset"          # berisi subfolder: organik/ dan nonorganik/
MODEL_DIR = "model"              # model hasil latih disimpan di sini
HASIL_DIR = "hasil"              # grafik, confusion matrix, laporan metrik

# Urutan kelas: indeks 0 = organik (negatif), 1 = nonorganik (positif)
# (sesuai Tabel 2.1 dan Tabel 3.3 di proposal)
KELAS = ["organik", "nonorganik"]
LABEL_TAMPIL = {
    "organik": "Organik (sisa sayur/buah)",
    "nonorganik": "Nonorganik (botol plastik)",
}

# ---- Prapemrosesan ----
IMG_SIZE = 224                   # citra diubah menjadi 224 x 224 piksel
EKSTENSI = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# ---- Pembagian data (70 : 15 : 15, berbasis objek fisik) ----
PORSI_VAL = 0.15
PORSI_UJI = 0.15
SEED = 42

# ---- Pelatihan ----
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 1e-4                 # 1e-3 terbukti tidak stabil untuk CNN usulan (BatchNorm); 1e-4 stabil
PATIENCE_EARLY_STOP = 15
AMBANG = 0.5                     # probabilitas >= 0.5 -> nonorganik

# ---- Augmentasi (hanya untuk data latih) ----
AUG_ROTASI = 20 / 360            # +-20 derajat
AUG_GESER = 0.10                 # pergeseran 10%
AUG_ZOOM = 0.20                  # zoom 20%
AUG_KECERAHAN = 0.20             # kecerahan 0.8 - 1.2

# Bobot ImageNet MobileNetV2 (untuk model pembanding / baseline).
# Kalau internet normal, biarkan None -> Keras mengunduh otomatis.
# Kalau tidak bisa unduh, isi path file .h5 bobot "no_top".
import os as _os
MOBILENET_WEIGHTS = _os.environ.get("MOBILENET_WEIGHTS")  # opsional: path file .h5
