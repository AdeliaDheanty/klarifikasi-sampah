"""
(Opsional) Mengubah model .keras menjadi format TensorFlow.js agar bisa dijalankan di browser
(folder web/ — demo kamera di HP tanpa server Python).

    pip install tensorflowjs
    python export_web.py --model cnn_usulan
"""
import argparse, os, shutil, json
import tensorflow as tf
import config as C

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="cnn_usulan")
a = ap.parse_args()

import numpy as np

if not hasattr(np, "object"):
    np.object = object
if not hasattr(np, "bool"):
    np.bool = bool

import sys
import types

est = types.ModuleType("tensorflow.compat.v1.estimator")
sys.modules["tensorflow.compat.v1.estimator"] = est
sys.modules["tensorflow_estimator"] = est

import tensorflow as tf
tf.compat.v1.estimator = est

from tensorflowjs.converters import tf_saved_model_conversion_v2 as conv

m = tf.keras.models.load_model(os.path.join(C.MODEL_DIR, f"{a.model}.keras"))
sm = os.path.join(C.MODEL_DIR, f"{a.model}_savedmodel")
m.export(sm)
out = os.path.join("web", "model")
shutil.rmtree(out, ignore_errors=True)
conv.convert_tf_saved_model(sm, out, signature_def="serving_default", saved_model_tags="serve")
json.dump({"model": a.model, "img_size": C.IMG_SIZE, "kelas": C.KELAS, "ambang": C.AMBANG},
          open(os.path.join("web", "model", "info.json"), "w"))
print("Model web tersimpan di", out)
