"""Host checks for the published model, dataset and inference firmware.

They run on a PC without the board:
  - the exported float32 TFLite model reproduces the published holdout score (198/201);
  - the C array in the inference firmware is byte-for-byte the published .tflite;
  - the normalization constants and class names hardcoded in the firmware match training;
  - the int8 model, run with the firmware's quantize/dequantize math, keeps the same holdout
    score, and its C array is byte-for-byte the published gesture_model_int8.tflite;
  - the firmware registers every op that either model uses.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:  # full TensorFlow installed instead
    from tensorflow.lite.python.interpreter import Interpreter

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "server_python_capture_data"
FW = ROOT / "esp32s3_inference"
LABELS = ["arriba", "abajo", "izquierda", "derecha", "reposo"]  # same list as train.py
WINDOW, AXES = 100, 6


@pytest.fixture(scope="module")
def dataset():
    X, labels = [], []
    for label in LABELS:
        values = pd.read_csv(DATA / f"data_{label}.csv").values.astype(np.float32)
        X.append(values)
        labels += [label] * len(values)
    X = np.concatenate(X).reshape(-1, WINDOW, AXES)
    le = LabelEncoder().fit(LABELS)
    return X, le.transform(labels), le


@pytest.fixture(scope="module")
def norm():
    p = np.load(DATA / "norm_params.npz")
    return p["mean"].reshape(AXES), p["std"].reshape(AXES)


def predict(X, mean, std):
    interp = Interpreter(model_path=str(DATA / "gesture_model_float32.tflite"))
    interp.allocate_tensors()
    inp, out = interp.get_input_details()[0], interp.get_output_details()[0]
    assert inp["dtype"] == np.float32, "the firmware writes input->data.f[]: the model must stay float32"
    probs = []
    for x in (X - mean) / (std + 1e-8):
        interp.set_tensor(inp["index"], x[None].astype(np.float32))
        interp.invoke()
        probs.append(interp.get_tensor(out["index"])[0])
    return np.array(probs)


def predict_firmware_math(model_path, X, mean, std):
    """Run a .tflite the way the firmware does, including int8 input/output scaling."""
    interp = Interpreter(model_path=str(model_path))
    interp.allocate_tensors()
    inp, out = interp.get_input_details()[0], interp.get_output_details()[0]
    probs = []
    for x in (X - mean) / (std + 1e-8):
        x = x[None].astype(np.float32)
        if inp["dtype"] == np.int8:
            scale, zp = inp["quantization"]
            x = np.clip(np.round(x / scale) + zp, -128, 127).astype(np.int8)
        interp.set_tensor(inp["index"], x)
        interp.invoke()
        y = interp.get_tensor(out["index"])[0]
        if out["dtype"] == np.int8:
            scale, zp = out["quantization"]
            y = (y.astype(np.float32) - zp) * scale
        probs.append(y)
    return np.array(probs)


def c_array(header_path):
    header = header_path.read_text(encoding="utf-8")
    body = header[header.index("{") + 1 : header.rindex("}")]
    return bytes(int(h, 16) for h in re.findall(r"0x([0-9a-fA-F]{2})", body))


def test_csv_layout_is_timestep_major():
    header = (DATA / "data_abajo.csv").open(encoding="utf-8").readline().strip().split(",")
    assert len(header) == WINDOW * AXES
    assert header[:7] == ["ax_0", "ay_0", "az_0", "gx_0", "gy_0", "gz_0", "ax_1"]


def test_holdout_accuracy_matches_readme(dataset, norm):
    X, y, _ = dataset
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)
    pred = predict(X_test, *norm).argmax(axis=1)
    assert len(y_test) == 201
    assert int((pred == y_test).sum()) == 198  # 98.5 % in the README


def test_firmware_array_is_the_published_model():
    tflite = (DATA / "gesture_model_float32.tflite").read_bytes()
    header = (FW / "gesture_model.h").read_text(encoding="utf-8")
    body = header[header.index("{") + 1 : header.rindex("}")]
    arr = bytes(int(h, 16) for h in re.findall(r"0x([0-9a-fA-F]{2})", body))
    assert arr == tflite


def test_firmware_constants_match_training(dataset, norm):
    src = (FW / "esp32s3_inference.ino").read_text(encoding="utf-8")

    def floats(name):
        m = re.search(name + r"\[[^\]]*\]\s*=\s*\{([^}]*)\}", src)
        return np.array([float(v.strip().rstrip("f")) for v in m.group(1).split(",") if v.strip()])

    mean, std = norm
    np.testing.assert_allclose(floats("NORM_MEAN"), mean, rtol=0, atol=5e-6)
    np.testing.assert_allclose(floats("NORM_STD"), std, rtol=0, atol=5e-6)

    names = re.search(r"GESTURE_NAMES\[[^\]]*\]\s*=\s*\{([^}]*)\}", src).group(1)
    names = [n.strip().strip('"').lower() for n in names.split(",") if n.strip()]
    assert names == list(dataset[2].classes_)


def test_block_split_shares_no_samples(dataset):
    import sys
    sys.path.insert(0, str(DATA))
    from splits import block_split

    X, y, _ = dataset
    train, val, test = block_split(X, y)
    assert len(set(train) | set(val) | set(test)) == len(train) + len(val) + len(test)
    for a, b in ((train, test), (val, test), (train, val)):
        rows_a = {r.tobytes() for r in X[a].reshape(-1, AXES)}
        assert not any(r.tobytes() in rows_a for r in X[b].reshape(-1, AXES))
    for c in np.unique(y):  # test block is the latest capture of each class
        assert test[y[test] == c].min() > max(train[y[train] == c].max(), val[y[val] == c].max())


def test_int8_holdout_matches_float32(dataset, norm):
    X, y, _ = dataset
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)
    model = DATA / "gesture_model_int8.tflite"
    interp = Interpreter(model_path=str(model))
    assert interp.get_input_details()[0]["dtype"] == np.int8
    assert interp.get_output_details()[0]["dtype"] == np.int8
    pred = predict_firmware_math(model, X_test, *norm).argmax(axis=1)
    assert int((pred == y_test).sum()) == 198  # same as float32 (results/int8.md)
    assert model.stat().st_size < 130 * 1024


def test_int8_firmware_array_is_the_published_model():
    assert c_array(FW / "gesture_model_int8.h") == (DATA / "gesture_model_int8.tflite").read_bytes()


@pytest.mark.parametrize("model", ["gesture_model_float32.tflite", "gesture_model_int8.tflite"])
def test_firmware_registers_every_model_op(model):
    interp = Interpreter(model_path=str(DATA / model))
    interp.allocate_tensors()
    ops = {d["op_name"] for d in interp._get_ops_details()} - {"DELEGATE"}

    def add_call(op):  # CONV_2D -> AddConv2D, STRIDED_SLICE -> AddStridedSlice
        return "Add" + "".join(p if p[0].isdigit() else p.capitalize() for p in op.split("_"))

    src = (FW / "esp32s3_inference.ino").read_text(encoding="utf-8")
    registered = set(re.findall(r"->(Add\w+)\(\)", src))
    assert {add_call(op) for op in ops} <= registered
    capacity = int(re.search(r"MicroMutableOpResolver<(\d+)>", src).group(1))
    assert len(registered) <= capacity
