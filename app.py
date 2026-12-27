"""
Purwarupa aplikasi klasifikasi sampah (Streamlit).
Jalankan:  streamlit run app.py
"""
import os, json
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

import config as C

st.set_page_config(page_title="Klasifikasi Sampah CNN", page_icon="♻️", layout="centered")

NAMA_TAMPIL = {"cnn_usulan": "CNN Usulan", "mobilenetv2": "MobileNetV2 (baseline)"}


@st.cache_resource
def muat_model(nama):
    return tf.keras.models.load_model(os.path.join(C.MODEL_DIR, f"{nama}.keras"))


def prapemrosesan(img: Image.Image):
    img = ImageOps.exif_transpose(img).convert("RGB").resize((C.IMG_SIZE, C.IMG_SIZE), Image.BILINEAR)
    return np.expand_dims(np.asarray(img, dtype=np.float32) / 255.0, 0)


tersedia = [n for n in NAMA_TAMPIL if os.path.exists(os.path.join(C.MODEL_DIR, f"{n}.keras"))]
ringkasan = {}
rp = os.path.join(C.HASIL_DIR, "ringkasan.json")
if os.path.exists(rp):
    ringkasan = json.load(open(rp))

st.title("♻️ Klasifikasi Sampah Organik vs Nonorganik")
st.caption("Purwarupa *Convolutional Neural Network* (CNN) berbasis *Computer Vision* — Proposal Penelitian UTS AI Kelompok 5")

if not tersedia:
    st.error("Belum ada model di folder `model/`. Jalankan dulu `python train.py`.")
    st.stop()

with st.sidebar:
    st.header("Pengaturan")
    pilihan = st.selectbox("Model", tersedia, format_func=lambda n: NAMA_TAMPIL[n])
    ambang = st.slider("Ambang keputusan (nonorganik)", 0.05, 0.95, float(C.AMBANG), 0.05)
    if pilihan in ringkasan.get("model", {}):
        m = ringkasan["model"][pilihan]
        st.metric("Accuracy data uji", f"{m['accuracy']*100:.2f}%")
        st.metric("F1-score (macro)", f"{m['f1_macro']*100:.2f}%")
        st.caption(f"Waktu inferensi ±{m['waktu_inferensi_ms']} ms/citra · {m['jumlah_parameter']:,} parameter")

tab1, tab2, tab3 = st.tabs(["📷 Klasifikasi", "📊 Hasil Evaluasi", "ℹ️ Tentang"])

with tab1:
    sumber = st.radio("Sumber gambar", ["Unggah foto", "Kamera"], horizontal=True)
    berkas = st.file_uploader("Pilih foto sampah", type=["jpg", "jpeg", "png", "webp"]) if sumber == "Unggah foto" \
        else st.camera_input("Arahkan kamera ke sampah")
    if berkas:
        img = Image.open(berkas)
        model = muat_model(pilihan)
        prob = float(model.predict(prapemrosesan(img), verbose=0)[0][0])     # probabilitas nonorganik
        kelas = "nonorganik" if prob >= ambang else "organik"
        yakin = prob if kelas == "nonorganik" else 1 - prob
        c1, c2 = st.columns([1, 1])
        c1.image(img, caption="Citra masukan", use_container_width=True)
        with c2:
            if kelas == "organik":
                st.success(f"### 🍌 {C.LABEL_TAMPIL['organik']}")
                st.write("Masukkan ke **tempat sampah organik** (bisa dikomposkan).")
            else:
                st.info(f"### 🧴 {C.LABEL_TAMPIL['nonorganik']}")
                st.write("Masukkan ke **tempat sampah nonorganik** (bisa didaur ulang).")
            st.metric("Tingkat keyakinan", f"{yakin*100:.1f}%")
            st.progress(min(max(prob, 0.0), 1.0), text=f"P(nonorganik) = {prob:.3f}")
            if yakin < 0.7:
                st.warning("Keyakinan rendah. Coba foto ulang dengan satu objek dan pencahayaan cukup.")

with tab2:
    if not ringkasan:
        st.info("Belum ada hasil evaluasi.")
    else:
        d = ringkasan.get("dataset", {})
        st.subheader("Dataset")
        st.write(f"Total **{d.get('total')}** citra (organik {d.get('organik')}, nonorganik {d.get('nonorganik')}) — "
                 f"latih {d.get('latih')} · validasi {d.get('validasi')} · uji {d.get('uji')}")
        rows = []
        for n, m in ringkasan.get("model", {}).items():
            rows.append({"Model": NAMA_TAMPIL.get(n, n), "Accuracy": f"{m['accuracy']*100:.2f}%",
                         "Precision": f"{m['precision_macro']*100:.2f}%", "Recall": f"{m['recall_macro']*100:.2f}%",
                         "F1-score": f"{m['f1_macro']*100:.2f}%", "Parameter": f"{m['jumlah_parameter']:,}",
                         "Inferensi (ms)": m["waktu_inferensi_ms"]})
        st.subheader("Kinerja pada data uji")
        st.table(rows)
        p = os.path.join(C.HASIL_DIR, "perbandingan_model.png")
        if os.path.exists(p): st.image(p)
        for n in ringkasan.get("model", {}):
            with st.expander(f"Detail {NAMA_TAMPIL.get(n, n)}"):
                for suf, cap in [("confusion_matrix", "Confusion matrix"), ("kurva", "Kurva pelatihan"),
                                 ("salah_klasifikasi", "Contoh salah klasifikasi")]:
                    f = os.path.join(C.HASIL_DIR, f"{n}_{suf}.png")
                    if os.path.exists(f): st.image(f, caption=cap)

with tab3:
    st.markdown("""
**Alur kerja:** foto → diubah ke 224×224 piksel → nilai piksel dinormalisasi 0–1 → CNN → probabilitas *sigmoid*
→ jika P(nonorganik) ≥ ambang, hasilnya **nonorganik**; jika tidak, **organik**.

**Kelas:** organik = sisa sayuran & buah-buahan · nonorganik = botol plastik.

**Catatan:** model dilatih dengan data primer kelompok (109 foto: organik 65, nonorganik 44). Data uji hanya 16 foto.
""")
