# =============================================================================
# int8 version of the published model, and float32 vs int8 on the same holdout
#
# Takes the published gesture_model.keras (no retraining), calibrates int8
# post-training quantization on the training windows of the published random
# split (random_state=42, the same split as train.py) and writes:
#   - gesture_model_int8.tflite              (full-integer: int8 in, int8 out)
#   - ../esp32s3_inference/gesture_model_int8.h  (C array for the firmware)
#   - results/int8_holdout.json              (float32 vs int8 on the 201 test windows)
#
# Usage (from this folder):
#   python quantize.py
#
# The block-split comparison (5 seeds, retrained) is
#   python train.py --split block --seed N --int8
# =============================================================================

import json
import os

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from quant import c_header, tflite_probs, to_int8_tflite

WINDOW_SIZE, NUM_AXES = 100, 6
LABELS = ["arriba", "abajo", "izquierda", "derecha", "reposo"]  # same as train.py

X, labels = [], []
for label in LABELS:
    v = pd.read_csv(f"data_{label}.csv").values.astype(np.float32)
    X.append(v)
    labels += [label] * len(v)
X = np.concatenate(X).reshape(-1, WINDOW_SIZE, NUM_AXES)
le = LabelEncoder().fit(LABELS)
y = le.transform(labels)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)
p = np.load("norm_params.npz")
mean, std = p["mean"], p["std"]
norm = lambda a: (a - mean) / (std + 1e-8)

model = tf.keras.models.load_model("gesture_model.keras")
int8_bytes = to_int8_tflite(model, norm(X_train))
float_bytes = open("gesture_model_float32.tflite", "rb").read()

with open("gesture_model_int8.tflite", "wb") as f:
    f.write(int8_bytes)
with open("../esp32s3_inference/gesture_model_int8.h", "w") as f:
    f.write(c_header(int8_bytes, "gesture_model_int8_quant", "quantize.py",
                     "int8 model: firmware quantizes input with input->params (build with GR_MODEL_INT8=1)"))

result = {"split": "random, random_state=42", "test": int(len(y_test))}
for name, b in (("float32", float_bytes), ("int8", int8_bytes)):
    probs = tflite_probs(b, norm(X_test))
    pred = probs.argmax(axis=1)
    result[name] = {
        "bytes": len(b),
        "correct": int((pred == y_test).sum()),
        "confusion": pd.crosstab(pd.Series(y_test), pd.Series(pred))
                       .reindex(index=range(5), columns=range(5), fill_value=0).values.tolist(),
        "above_0.90": int((probs.max(axis=1) >= 0.90).sum()),
    }
both = tflite_probs(float_bytes, norm(X_test)).argmax(1) == tflite_probs(int8_bytes, norm(X_test)).argmax(1)
result["same_prediction"] = int(both.sum())
result["classes"] = list(le.classes_)

os.makedirs("results", exist_ok=True)
with open("results/int8_holdout.json", "w") as f:
    json.dump(result, f, indent=2)
print(json.dumps({k: v for k, v in result.items() if k != "classes"}, indent=2))
