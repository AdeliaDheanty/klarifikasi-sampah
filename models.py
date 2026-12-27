"""Definisi model: CNN usulan (Tabel 3.4 proposal) dan baseline MobileNetV2 (transfer learning)."""
import tensorflow as tf
from tensorflow.keras import layers, models

import config as C


def cnn_usulan():
    """CNN 3 blok konvolusi (32-64-128) + BatchNorm + GAP + Dense 128 + Dropout 0.5 + sigmoid."""
    m = models.Sequential(name="CNN_Usulan")
    m.add(layers.Input((C.IMG_SIZE, C.IMG_SIZE, 3)))
    for i, f in enumerate([32, 64, 128], start=1):
        m.add(layers.Conv2D(f, 3, padding="same", name=f"conv{i}"))
        m.add(layers.BatchNormalization(momentum=0.9, name=f"bn{i}"))
        m.add(layers.ReLU(name=f"relu{i}"))
        m.add(layers.MaxPooling2D(2, name=f"pool{i}"))
    m.add(layers.GlobalAveragePooling2D(name="gap"))
    m.add(layers.Dense(128, activation="relu", name="dense"))
    m.add(layers.Dropout(0.5, name="dropout"))
    m.add(layers.Dense(1, activation="sigmoid", name="output"))
    return m


def mobilenetv2_baseline():
    """MobileNetV2 praterlatih ImageNet (dibekukan) sebagai ekstraktor fitur."""
    weights = C.MOBILENET_WEIGHTS or "imagenet"
    base = tf.keras.applications.MobileNetV2(input_shape=(C.IMG_SIZE, C.IMG_SIZE, 3),
                                             include_top=False, weights=weights)
    base.trainable = False
    inp = layers.Input((C.IMG_SIZE, C.IMG_SIZE, 3))
    x = layers.Rescaling(2.0, offset=-1.0, name="ke_rentang_-1_1")(inp)   # 0..1 -> -1..1
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(128, activation="relu", name="dense")(x)
    x = layers.Dropout(0.3, name="dropout")(x)
    out = layers.Dense(1, activation="sigmoid", name="output")(x)
    return models.Model(inp, out, name="MobileNetV2_Baseline")


MODEL = {"cnn_usulan": cnn_usulan, "mobilenetv2": mobilenetv2_baseline}
