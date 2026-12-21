# =============================================================================
# Training pipeline: MPU6050 gesture recognition
#
# Classes (dataset labels): arriba (up), abajo (down), izquierda (left), derecha (right), reposo (rest)
# Input: 5 CSV files (one per label) in the same directory
# Output:
#   - gesture_model.keras           (full Keras model)
#   - gesture_model_float32.tflite  (float32 model for EloquentTinyML)
#   - gesture_model.h               (C array to include in the firmware)
#   - norm_params.npz               (mean and std to hardcode in the firmware)
#
# Dependencies:
#   pip install tensorflow scikit-learn numpy pandas matplotlib
#
# Usage:
#   python train.py                          # random split, reproduces the published model
#   python train.py --split block --seed 1   # time-block split, evaluation only:
#                                            # appends to results/block_split_runs.jsonl
#                                            # and leaves the published artifacts untouched
#   python train.py --split block --seed 1 --int8
#                                            # same training, then float32 vs int8 TFLite
#                                            # on the block test set; appends to
#                                            # results/int8_block_runs.jsonl instead
# =============================================================================

import argparse
import json
import os
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix, classification_report
import itertools
from splits import block_split

parser = argparse.ArgumentParser()
parser.add_argument("--split", choices=["random", "block"], default="random")
parser.add_argument("--seed", type=int, default=None, help="seeds weight init and shuffling")
parser.add_argument("--int8", action="store_true",
                    help="block split only: compare float32 and int8 TFLite on the test set")
args = parser.parse_args()
if args.int8 and args.split != "block":
    parser.error("--int8 needs --split block (the published int8 model comes from quantize.py)")
if args.seed is not None:
    tf.keras.utils.set_random_seed(args.seed)

# ── Configuration ─────────────────────────────────────────────────────────────
WINDOW_SIZE  = 100
NUM_AXES     = 6
NUM_CLASSES  = 5
BATCH_SIZE   = 32
EPOCHS       = 100
TEST_SIZE    = 0.20
VAL_SIZE     = 0.15

LABELS = ["arriba", "abajo", "izquierda", "derecha", "reposo"]

CSV_FILES = {label: f"data_{label}.csv" for label in LABELS}

# ── 1. Data loading ─────────────────────────────────────────────────────────
print("=" * 60)
print("  STEP 1: data loading")
print("=" * 60)

frames = []
for label, filepath in CSV_FILES.items():
    if not os.path.isfile(filepath):
        raise FileNotFoundError(
            f"'{filepath}' not found. "
            f"Run this script from the folder that contains the CSV files."
        )
    df = pd.read_csv(filepath)
    df["label"] = label
    frames.append(df)
    print(f"  {label:<12} : {len(df):>4} samples  ({filepath})")

df_all = pd.concat(frames, ignore_index=True)
print(f"\n  Total: {len(df_all)} samples | {df_all['label'].value_counts().to_dict()}")

counts = df_all["label"].value_counts()
min_count = counts.min()
max_count = counts.max()
if max_count / min_count > 1.5:
    print(f"\n  [WARN] Class imbalance detected (ratio {max_count/min_count:.2f}x). "
          f"Consider collecting more samples of: {counts.idxmin()}")

# ── 2. Preprocessing ───────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  STEP 2: preprocessing")
print("=" * 60)

feature_cols = [c for c in df_all.columns if c != "label"]
X_raw = df_all[feature_cols].values.astype(np.float32)
y_raw = df_all["label"].values

X = X_raw.reshape(-1, WINDOW_SIZE, NUM_AXES)

le = LabelEncoder()
le.fit(LABELS)
y  = le.transform(y_raw)
print(f"  Encoded classes: {dict(zip(le.classes_, le.transform(le.classes_)))}")

if args.split == "random":
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=42
    )
else:
    i_train, i_val, i_test = block_split(X, y, TEST_SIZE, VAL_SIZE)
    X_train, X_val, X_test = X[i_train], X[i_val], X[i_test]
    y_train, y_val, y_test = y[i_train], y[i_val], y[i_test]

mean = X_train.mean(axis=(0, 1), keepdims=True)
std  = X_train.std(axis=(0, 1), keepdims=True)

X_train_norm = (X_train - mean) / (std + 1e-8)
X_test_norm  = (X_test  - mean) / (std + 1e-8)

if args.split == "random":
    np.savez("norm_params.npz", mean=mean, std=std)
    print(f"\n  Normalization parameters saved to norm_params.npz")
print(f"  mean (per axis): {mean.flatten().tolist()}")
print(f"  std  (per axis): {std.flatten().tolist()}")
print(f"\n  Train: {X_train_norm.shape} | Test: {X_test_norm.shape}")

# ── 3. Model definition ──────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  STEP 3: model")
print("=" * 60)

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(WINDOW_SIZE, NUM_AXES)),

    tf.keras.layers.Conv1D(32, kernel_size=5, activation="relu", padding="same"),
    tf.keras.layers.MaxPooling1D(pool_size=2),
    tf.keras.layers.Dropout(0.3),

    tf.keras.layers.Conv1D(64, kernel_size=3, activation="relu", padding="same"),
    tf.keras.layers.MaxPooling1D(pool_size=2),
    tf.keras.layers.Dropout(0.3),

    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dropout(0.3),

    tf.keras.layers.Dense(NUM_CLASSES, activation="softmax"),
], name="gesture_classifier")

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
model.summary()

# ── 4. Training ──────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  STEP 4: training")
print("=" * 60)

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=12, restore_best_weights=True, verbose=1
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", patience=6, factor=0.5, min_lr=1e-6, verbose=1
    ),
]

val = ({"validation_split": VAL_SIZE} if args.split == "random"
       else {"validation_data": ((X_val - mean) / (std + 1e-8), y_val)})
history = model.fit(
    X_train_norm, y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    **val,
    callbacks=callbacks,
    verbose=1,
)

# ── 5. Evaluation ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  STEP 5: evaluation")
print("=" * 60)

loss, acc = model.evaluate(X_test_norm, y_test, verbose=0)
print(f"\n  Test loss    : {loss:.4f}")
print(f"  Test accuracy: {acc:.4f}  ({acc*100:.1f}%)")

y_pred = np.argmax(model.predict(X_test_norm, verbose=0), axis=1)
print("\n  Per-class report:")
print(classification_report(y_test, y_pred, target_names=le.classes_))

cm = confusion_matrix(y_test, y_pred)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(history.history["accuracy"],     label="train acc")
axes[0].plot(history.history["val_accuracy"], label="val acc")
axes[0].set_title("Accuracy")
axes[0].set_xlabel("Epoch")
axes[0].legend()

im = axes[1].imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
axes[1].set_title("Confusion matrix")
axes[1].set_xticks(range(NUM_CLASSES))
axes[1].set_yticks(range(NUM_CLASSES))
axes[1].set_xticklabels(le.classes_, rotation=45, ha="right")
axes[1].set_yticklabels(le.classes_)
axes[1].set_ylabel("Real")
axes[1].set_xlabel("Predicho")
for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
    axes[1].text(j, i, str(cm[i, j]),
                 ha="center", va="center",
                 color="white" if cm[i, j] > cm.max() / 2 else "black")

plt.tight_layout()
if args.int8:
    from quant import tflite_probs, to_float32_tflite, to_int8_tflite
    run = {"seed": args.seed, "test": len(y_test), "keras_correct": int((y_pred == y_test).sum()),
           "classes": list(le.classes_)}
    for name, b in (("float32", to_float32_tflite(model)),
                    ("int8", to_int8_tflite(model, X_train_norm))):
        pred = tflite_probs(b, X_test_norm).argmax(axis=1)
        run[name] = {"bytes": len(b), "correct": int((pred == y_test).sum()),
                     "confusion": confusion_matrix(y_test, pred, labels=range(NUM_CLASSES)).tolist()}
        print(f"  {name:<8}: {len(b):>7} bytes | {run[name]['correct']}/{len(y_test)} correct")
    os.makedirs("results", exist_ok=True)
    with open("results/int8_block_runs.jsonl", "a") as f:
        f.write(json.dumps(run) + "\n")
    print("\n  Run appended to results/int8_block_runs.jsonl (published artifacts untouched)")
    raise SystemExit
if args.split == "block":
    os.makedirs("results", exist_ok=True)
    with open("results/block_split_runs.jsonl", "a") as f:
        f.write(json.dumps({"seed": args.seed, "train": len(y_train), "val": len(y_val),
                            "test": len(y_test), "correct": int((y_pred == y_test).sum()),
                            "accuracy": float(acc), "classes": list(le.classes_),
                            "confusion": cm.tolist()}) + "\n")
    print("\n  Run appended to results/block_split_runs.jsonl (published artifacts untouched)")
    raise SystemExit
plt.savefig("training_results.png", dpi=150)
print("\n  Plots saved to training_results.png")

# ── 6. Save the Keras model ───────────────────────────────────────────────────
model.save("gesture_model.keras")
print("\n  Keras model saved: gesture_model.keras")

# ── 7. Conversion to TFLite float32 ───────────────────────────────────────────
# Plain float32 (no quantization) because EloquentTinyML predict(float*)
# writes straight into in->data.f[], which needs a float32 tensor, not int8.
print("\n" + "=" * 60)
print("  STEP 6: TFLite float32 conversion")
print("=" * 60)

converter = tf.lite.TFLiteConverter.from_keras_model(model)
# No quantization: native float32
tflite_model = converter.convert()

with open("gesture_model_float32.tflite", "wb") as f:
    f.write(tflite_model)

size_kb = len(tflite_model) / 1024
print(f"  float32 model saved: gesture_model_float32.tflite ({size_kb:.1f} KB)")

# ── 8. Generate the C array for the firmware ─────────────────────────────────────────
print("\n" + "=" * 60)
print("  STEP 7: generating gesture_model.h")
print("=" * 60)

hex_array = ", ".join(f"0x{b:02x}" for b in tflite_model)
var_name  = "gesture_model_int8_tflite"   # name kept for firmware compatibility

header_content = f"""\
// Generated by train.py; do not edit by hand
// Model: gesture_model_float32.tflite
// Size: {size_kb:.1f} KB  ({len(tflite_model)} bytes)
// NOTE: float32 model, compatible with EloquentTinyML predict(float*)

#ifndef GESTURE_MODEL_H
#define GESTURE_MODEL_H

#include <stdint.h>

alignas(8) const uint8_t {var_name}[] = {{
  {hex_array}
}};

const unsigned int {var_name}_len = {len(tflite_model)};

#endif // GESTURE_MODEL_H
"""

with open("gesture_model.h", "w") as f:
    f.write(header_content)

print(f"  C array saved: gesture_model.h")

# ── 9. Summary ──────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  SUMMARY")
print("=" * 60)
print(f"  Test accuracy           : {acc*100:.1f}%")
print(f"  float32 model size      : {size_kb:.1f} KB")
print(f"  Generated files:")
print(f"    gesture_model.keras")
print(f"    gesture_model_float32.tflite")
print(f"    gesture_model.h           <- copy into the firmware folder")
print(f"    norm_params.npz           <- values to hardcode in the firmware")
print(f"    training_results.png")
print()
print("  Normalization parameters for the firmware:")
mean_flat = mean.flatten()
std_flat  = std.flatten()
axes_names = ["ax", "ay", "az", "gx", "gy", "gz"]
for i, name in enumerate(axes_names):
    print(f"    {name}: mean={mean_flat[i]:.6f}  std={std_flat[i]:.6f}")
print()
print("  IMPORTANT: set TENSOR_ARENA_SIZE in the firmware to 300 * 1024")
print("=" * 60)