"""Fungsi bantu: membaca dataset, membagi data per objek fisik, dan membuat tf.data pipeline."""
import csv
import os
import re
import numpy as np
import tensorflow as tf
from sklearn.model_selection import StratifiedGroupKFold

import config as C


def kunci_objek(nama_file: str) -> str:
    """
    Menentukan ID objek fisik dari nama file agar semua foto dari objek yang sama
    masuk ke subset yang sama (mencegah kebocoran data / data leakage).

    Format yang disarankan di proposal (Subbab 3.7):
        org_kulitpisang_0012_a.jpg  -> objek "org_kulitpisang_0012"
        non_botolaqua_0005_c.jpg    -> objek "non_botolaqua_0005"
    Jika nama file tidak mengikuti format itu, setiap file dianggap objek sendiri.
    """
    stem = os.path.splitext(os.path.basename(nama_file))[0]
    m = re.match(r"^(.+_\d+)_[A-Za-z0-9]+$", stem)
    return m.group(1) if m else stem


def baca_dataset(folder=C.DATASET_DIR):
    paths, labels, groups = [], [], []
    peta = {}
    csv_grup = os.path.join(folder, "grup_objek.csv")    # foto dari benda yang sama
    if os.path.exists(csv_grup):
        with open(csv_grup, newline="") as fh:
            peta = {r["file"]: r["objek"] for r in csv.DictReader(fh)}
    for idx, kelas in enumerate(C.KELAS):
        d = os.path.join(folder, kelas)
        if not os.path.isdir(d):
            raise FileNotFoundError(f"Folder '{d}' tidak ditemukan. Buat folder {C.KELAS} di dalam '{folder}/'.")
        for root, _, files in os.walk(d):
            for f in sorted(files):
                if f.lower().endswith(C.EKSTENSI):
                    p = os.path.join(root, f)
                    paths.append(p); labels.append(idx); groups.append(f"{kelas}/{peta.get(f) or kunci_objek(f)}")
    if not paths:
        raise ValueError("Dataset kosong. Masukkan foto ke dataset/organik dan dataset/nonorganik.")
    return np.array(paths), np.array(labels), np.array(groups)


def bagi_data(paths, labels, groups, seed=C.SEED):
    """Membagi 70:15:15 secara berstrata dan berbasis objek fisik."""
    n_fold = max(2, round(1 / C.PORSI_UJI))           # 15% -> ~7 fold, ambil 1 fold untuk uji
    sgkf = StratifiedGroupKFold(n_splits=n_fold, shuffle=True, random_state=seed)
    sisa_idx, uji_idx = next(sgkf.split(paths, labels, groups))
    porsi_val_dari_sisa = C.PORSI_VAL / (1 - C.PORSI_UJI)
    n_fold2 = max(2, round(1 / porsi_val_dari_sisa))
    sgkf2 = StratifiedGroupKFold(n_splits=n_fold2, shuffle=True, random_state=seed)
    lat_rel, val_rel = next(sgkf2.split(paths[sisa_idx], labels[sisa_idx], groups[sisa_idx]))
    lat_idx, val_idx = sisa_idx[lat_rel], sisa_idx[val_rel]
    # verifikasi tidak ada objek yang bocor antar subset
    g = lambda ix: set(groups[ix])
    assert not (g(lat_idx) & g(uji_idx)) and not (g(val_idx) & g(uji_idx)) and not (g(lat_idx) & g(val_idx))
    return lat_idx, val_idx, uji_idx


def _muat(path, label):
    img = tf.io.read_file(path)
    img = tf.io.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, (C.IMG_SIZE, C.IMG_SIZE), antialias=True)
    img = tf.cast(img, tf.float32) / 255.0          # normalisasi 0-1
    return img, tf.cast(label, tf.float32)


def lapisan_augmentasi():
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(C.AUG_ROTASI),
        tf.keras.layers.RandomTranslation(C.AUG_GESER, C.AUG_GESER),
        tf.keras.layers.RandomZoom(C.AUG_ZOOM),
        tf.keras.layers.RandomBrightness(C.AUG_KECERAHAN, value_range=(0.0, 1.0)),
    ], name="augmentasi")


def buat_tfdata(paths, labels, latih=False):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if latih:
        ds = ds.shuffle(len(paths), seed=C.SEED, reshuffle_each_iteration=True)
    ds = ds.map(_muat, num_parallel_calls=tf.data.AUTOTUNE)
    if latih:
        ds = ds.cache()
        aug = lapisan_augmentasi()
        ds = ds.batch(C.BATCH_SIZE).map(lambda x, y: (tf.clip_by_value(aug(x, training=True), 0.0, 1.0), y),
                                        num_parallel_calls=tf.data.AUTOTUNE)
    else:
        ds = ds.cache().batch(C.BATCH_SIZE)
    return ds.prefetch(tf.data.AUTOTUNE)
