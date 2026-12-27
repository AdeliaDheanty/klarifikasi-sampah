"""
Melatih dan mengevaluasi model klasifikasi sampah organik vs nonorganik.

Contoh pemakaian:
    python train.py                        # latih CNN usulan + MobileNetV2, lalu bandingkan
    python train.py --model cnn_usulan     # latih CNN usulan saja
    python train.py --epochs 20            # ubah jumlah epoch maksimal
    python train.py --kfold 5              # tambahan: 5-fold cross validation untuk CNN usulan

Keluaran:
    model/<nama>.keras                  model terbaik
    hasil/<nama>_kurva.png              grafik accuracy & loss (latih vs validasi)
    hasil/<nama>_confusion_matrix.png   confusion matrix pada data uji
    hasil/<nama>_salah_klasifikasi.png  contoh citra yang salah diprediksi
    hasil/<nama>_laporan.txt            classification report
    hasil/ringkasan.json                ringkasan metrik semua model (dipakai app.py)
    hasil/perbandingan_model.png        grafik perbandingan metrik
    hasil/pembagian_data.csv            daftar file per subset (latih/validasi/uji)
"""
import os, json, time, argparse, csv
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (confusion_matrix, classification_report, accuracy_score,
                             precision_recall_fscore_support)
from sklearn.model_selection import StratifiedGroupKFold

import config as C
from data_utils import baca_dataset, bagi_data, buat_tfdata
from models import MODEL

NAMA_TAMPIL = {"cnn_usulan": "CNN Usulan", "mobilenetv2": "MobileNetV2 (baseline)"}


def latih(nama, ds_lat, ds_val, epochs, simpan=True):
    tf.keras.utils.set_random_seed(C.SEED)
    model = MODEL[nama]()
    model.compile(optimizer=tf.keras.optimizers.Adam(C.LEARNING_RATE),
                  loss="binary_crossentropy", metrics=["accuracy"])
    path = os.path.join(C.MODEL_DIR, f"{nama}.keras")
    cbs = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=C.PATIENCE_EARLY_STOP,
                                            restore_best_weights=True),
           tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6)]
    if simpan:
        cbs.append(tf.keras.callbacks.ModelCheckpoint(path, monitor="val_loss", save_best_only=True))
    t0 = time.time()
    hist = model.fit(ds_lat, validation_data=ds_val, epochs=epochs, callbacks=cbs, verbose=2)
    return model, hist.history, time.time() - t0


def prediksi(model, ds):
    prob = model.predict(ds, verbose=0).ravel()
    return prob, (prob >= C.AMBANG).astype(int)


def metrik(y, yhat):
    p, r, f, _ = precision_recall_fscore_support(y, yhat, labels=[0, 1], zero_division=0)
    pm, rm, fm, _ = precision_recall_fscore_support(y, yhat, average="macro", zero_division=0)
    return {"accuracy": float(accuracy_score(y, yhat)),
            "precision_nonorganik": float(p[1]), "recall_nonorganik": float(r[1]), "f1_nonorganik": float(f[1]),
            "precision_organik": float(p[0]), "recall_organik": float(r[0]), "f1_organik": float(f[0]),
            "precision_macro": float(pm), "recall_macro": float(rm), "f1_macro": float(fm)}


def plot_kurva(nama, h):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ep = range(1, len(h["accuracy"]) + 1)
    ax[0].plot(ep, h["accuracy"], label="Latih"); ax[0].plot(ep, h["val_accuracy"], label="Validasi")
    ax[0].set_title(f"Accuracy - {NAMA_TAMPIL[nama]}"); ax[0].set_xlabel("Epoch"); ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].plot(ep, h["loss"], label="Latih"); ax[1].plot(ep, h["val_loss"], label="Validasi")
    ax[1].set_title(f"Loss - {NAMA_TAMPIL[nama]}"); ax[1].set_xlabel("Epoch"); ax[1].legend(); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(C.HASIL_DIR, f"{nama}_kurva.png"), dpi=150); plt.close(fig)


def plot_cm(nama, y, yhat):
    cm = confusion_matrix(y, yhat, labels=[1, 0])          # urutan: positif (nonorganik) dulu, seperti Tabel 2.1
    fig, ax = plt.subplots(figsize=(5, 4.2))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Nonorganik", "Organik"], yticklabels=["Nonorganik", "Organik"], ax=ax,
                annot_kws={"size": 14})
    ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual"); ax.set_title(f"Confusion Matrix - {NAMA_TAMPIL[nama]}")
    fig.tight_layout(); fig.savefig(os.path.join(C.HASIL_DIR, f"{nama}_confusion_matrix.png"), dpi=150); plt.close(fig)
    tp, fn, fp, tn = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    return {"TP": tp, "FN": fn, "FP": fp, "TN": tn}


def plot_salah(nama, paths, y, yhat, prob, maks=12):
    idx = np.where(y != yhat)[0][:maks]
    if len(idx) == 0:
        return
    kol = 4; bar = int(np.ceil(len(idx) / kol))
    fig, axes = plt.subplots(bar, kol, figsize=(kol * 3, bar * 3.2))
    axes = np.array(axes).reshape(-1)
    for a in axes: a.axis("off")
    for a, i in zip(axes, idx):
        img = tf.image.resize(tf.io.decode_image(tf.io.read_file(paths[i]), channels=3, expand_animations=False), (200, 200))
        a.imshow(img.numpy().astype("uint8"))
        a.set_title(f"Aktual: {C.KELAS[y[i]]}\nPrediksi: {C.KELAS[yhat[i]]} ({prob[i]:.2f})", fontsize=9)
    fig.suptitle(f"Contoh salah klasifikasi - {NAMA_TAMPIL[nama]}"); fig.tight_layout()
    fig.savefig(os.path.join(C.HASIL_DIR, f"{nama}_salah_klasifikasi.png"), dpi=120); plt.close(fig)


def waktu_inferensi(model, n=30):
    x = tf.random.uniform((1, C.IMG_SIZE, C.IMG_SIZE, 3))
    model(x, training=False)                                # pemanasan
    t0 = time.time()
    for _ in range(n): model(x, training=False)
    return (time.time() - t0) / n * 1000


def kfold_cv(paths, labels, groups, epochs, k):
    print(f"\n=== {k}-fold cross validation (CNN usulan, gabungan data latih+validasi) ===")
    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=C.SEED)
    hasil = []
    for i, (a, b) in enumerate(sgkf.split(paths, labels, groups), 1):
        model, _, _ = latih("cnn_usulan", buat_tfdata(paths[a], labels[a], True),
                            buat_tfdata(paths[b], labels[b]), epochs, simpan=False)
        _, yhat = prediksi(model, buat_tfdata(paths[b], labels[b]))
        m = metrik(labels[b], yhat); hasil.append(m)
        print(f"Fold {i}: accuracy={m['accuracy']:.4f}  f1_macro={m['f1_macro']:.4f}")
    ringkas = {key: {"rata2": float(np.mean([h[key] for h in hasil])), "std": float(np.std([h[key] for h in hasil]))}
               for key in ["accuracy", "f1_macro", "precision_macro", "recall_macro"]}
    return {"per_fold": hasil, "ringkas": ringkas}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="semua", choices=["semua", "cnn_usulan", "mobilenetv2"])
    ap.add_argument("--epochs", type=int, default=C.EPOCHS)
    ap.add_argument("--kfold", type=int, default=0, help="0 = tidak; mis. 5 untuk 5-fold CV CNN usulan")
    ap.add_argument("--dataset", default=C.DATASET_DIR)
    a = ap.parse_args()
    os.makedirs(C.MODEL_DIR, exist_ok=True); os.makedirs(C.HASIL_DIR, exist_ok=True)

    paths, labels, groups = baca_dataset(a.dataset)
    lat, val, uji = bagi_data(paths, labels, groups)
    print(f"Total citra: {len(paths)} | organik={int((labels==0).sum())} nonorganik={int((labels==1).sum())}")
    print(f"Latih={len(lat)}  Validasi={len(val)}  Uji={len(uji)}  (objek unik: {len(set(groups))})")
    with open(os.path.join(C.HASIL_DIR, "pembagian_data.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(["subset", "kelas", "file"])
        for nm, ix in [("latih", lat), ("validasi", val), ("uji", uji)]:
            for i in ix: w.writerow([nm, C.KELAS[labels[i]], paths[i]])

    ds_lat = buat_tfdata(paths[lat], labels[lat], latih=True)
    ds_val = buat_tfdata(paths[val], labels[val])
    ds_uji = buat_tfdata(paths[uji], labels[uji])

    ring_path = os.path.join(C.HASIL_DIR, "ringkasan.json")
    ringkasan = json.load(open(ring_path)) if os.path.exists(ring_path) else {}
    ringkasan["dataset"] = {"total": int(len(paths)), "organik": int((labels == 0).sum()),
                            "nonorganik": int((labels == 1).sum()), "latih": int(len(lat)),
                            "validasi": int(len(val)), "uji": int(len(uji))}
    ringkasan.setdefault("model", {})

    daftar = ["cnn_usulan", "mobilenetv2"] if a.model == "semua" else [a.model]
    for nama in daftar:
        print(f"\n=== Melatih {NAMA_TAMPIL[nama]} ===")
        try:
            model, hist, durasi = latih(nama, ds_lat, ds_val, a.epochs)
        except Exception as e:   # mis. gagal unduh bobot ImageNet
            print(f"[!] {nama} dilewati: {e}"); continue
        model = tf.keras.models.load_model(os.path.join(C.MODEL_DIR, f"{nama}.keras"))
        prob, yhat = prediksi(model, ds_uji)
        y = labels[uji]
        m = metrik(y, yhat)
        m["confusion_matrix"] = plot_cm(nama, y, yhat)
        m["epoch_dijalankan"] = len(hist["loss"])
        m["learning_rate"] = C.LEARNING_RATE
        m["durasi_latih_detik"] = round(durasi, 1)
        m["jumlah_parameter"] = int(model.count_params())
        m["waktu_inferensi_ms"] = round(waktu_inferensi(model), 2)
        m["val_accuracy_terbaik"] = float(max(hist["val_accuracy"]))
        plot_kurva(nama, hist); plot_salah(nama, paths[uji], y, yhat, prob)
        lap = classification_report(y, yhat, labels=[0, 1], target_names=["organik", "nonorganik"], digits=4, zero_division=0)
        with open(os.path.join(C.HASIL_DIR, f"{nama}_laporan.txt"), "w") as f:
            f.write(f"{NAMA_TAMPIL[nama]}\n\n{lap}\nConfusion matrix: {m['confusion_matrix']}\n")
        print(lap)
        ringkasan["model"][nama] = m

    if a.kfold and a.kfold > 1:
        tv = np.concatenate([lat, val])
        ringkasan["kfold_cnn_usulan"] = kfold_cv(paths[tv], labels[tv], groups[tv], a.epochs, a.kfold)

    json.dump(ringkasan, open(ring_path, "w"), indent=2)

    # grafik perbandingan
    ms = ringkasan["model"]
    if ms:
        keys = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
        lab = ["Accuracy", "Precision", "Recall", "F1-score"]
        fig, ax = plt.subplots(figsize=(8, 4.2)); w = 0.8 / len(ms)
        for j, (nm, mm) in enumerate(ms.items()):
            vals = [mm[k] * 100 for k in keys]
            bars = ax.bar(np.arange(4) + j * w - 0.4 + w / 2, vals, w, label=NAMA_TAMPIL.get(nm, nm))
            ax.bar_label(bars, fmt="%.1f", fontsize=8)
        ax.set_xticks(range(4)); ax.set_xticklabels(lab); ax.set_ylim(0, 105); ax.set_ylabel("%")
        ax.set_title("Perbandingan kinerja model pada data uji"); ax.legend(); ax.grid(axis="y", alpha=.3)
        fig.tight_layout(); fig.savefig(os.path.join(C.HASIL_DIR, "perbandingan_model.png"), dpi=150); plt.close(fig)
    print("\nSelesai. Lihat folder 'hasil/' dan 'model/'.")


if __name__ == "__main__":
    main()
