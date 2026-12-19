# Time-block split: test accuracy without shared samples

## Why

The published 98.5 % (198/201) comes from a random stratified split of 1-second
windows. Consecutive windows can share IMU samples (the capture buffer keeps the
last 50 samples after each save), so with a random split some test windows have
samples that were also seen in training. This run removes that.

## Split (`--split block`, `splits.py`)

Rows of each `data_<label>.csv` are in capture order. Per class: last 20 % of
windows to test, the 15 % before them to validation, the rest to training. Then
every validation window that shares a sample with training, and every test window
that shares a sample with training or validation, is dropped. The check spans
classes: two `arriba` windows shared samples with `abajo` windows (keys pressed
less than 1 s apart; the buffer is shared by all labels).

| | arriba | abajo | izquierda | derecha | reposo | total |
|---|---|---|---|---|---|---|
| train | 131 | 130 | 130 | 130 | 130 | 651 |
| val   | 29  | 30  | 30  | 30  | 29  | 148 |
| test  | 40  | 39  | 40  | 40  | 39  | 198 |

Dropped: 4 of 1001 windows (`reposo`: first val and first test window, which
overlap their predecessor; `arriba` val and `abajo` test: one window each that
shares samples with the other class).
`tests/test_model.py::test_block_split_shares_no_samples` checks that no sample
is in two sets.

## Result

Same model, same training settings as the published one; 5 seeds.

```bash
cd server_python_capture_data
for s in 1 2 3 4 5; do python train.py --split block --seed $s; done
```

Raw runs: `block_split_runs.jsonl` (one line per seed, with the confusion matrix).

| seed | correct / 198 | accuracy |
|---|---|---|
| 1 | 195 | 98.5 % |
| 2 | 193 | 97.5 % |
| 3 | 194 | 98.0 % |
| 4 | 194 | 98.0 % |
| 5 | 194 | 98.0 % |
| **mean ± std** | | **98.0 % ± 0.4 %** |

Confusion matrix, summed over the 5 seeds (990 test predictions):

```
              Predicted →
              abajo  arriba  derecha  izquierda  reposo
Actual abajo    186       6        3          0       0
       arriba    10     189        1          0       0
      derecha     0       0      200          0       0
    izquierda     0       0        0        200       0
       reposo     0       0        0          0     195
```

## Reading

- The honest offline figure is **98.0 % ± 0.4 %**, half a point below the
  published 98.5 %, which sits at the top of the block-split range.
- Errors stay where they were: `abajo` ↔ `arriba`, plus 4 of 990 into `derecha`.
  `reposo` stays at 100 % even with every overlapping window kept out of test,
  so its random-split score was not inflated in practice.
- Both figures are offline, with the IMU in the capture mount and one person's
  gestures. They say nothing yet about other people or on-device accuracy.
