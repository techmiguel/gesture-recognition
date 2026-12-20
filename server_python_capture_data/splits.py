"""Time-block split for the gesture dataset (imported by train.py and tests/).

Rows of every data_<label>.csv are in capture order. For each class the last
20 % of windows go to test, the 15 % before them to validation and the rest to
training. Then any validation window that shares a sample with training, and any
test window that shares a sample with training or validation, is dropped, so no
IMU sample is on both sides of the split. The check spans classes: the capture
buffer is shared, so two keys pressed < 1 s apart save overlapping windows
under different labels.
"""
import numpy as np


def block_split(X, y, test_size=0.20, val_size=0.15):
    """Return index arrays (train, val, test) over X, y, block by block per class."""
    blocks = [[], [], []]
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)  # capture order
        n = len(idx)
        n_test, n_val = round(n * test_size), round(n * val_size)
        blocks[0] += list(idx[: n - n_test - n_val])
        blocks[1] += list(idx[n - n_test - n_val : n - n_test])
        blocks[2] += list(idx[n - n_test :])
    seen = {r.tobytes() for i in blocks[0] for r in X[i]}
    for b in (1, 2):
        blocks[b] = [i for i in blocks[b] if not any(r.tobytes() in seen for r in X[i])]
        seen |= {r.tobytes() for i in blocks[b] for r in X[i]}
    return tuple(np.array(b, dtype=int) for b in blocks)
