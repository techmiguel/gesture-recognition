"""Turn protocol.py sessions into the on-device accuracy report (GR-T1).

Reads one JSON Lines file per person, decides each trial's prediction with the
rule in protocol.decide() (the board's own [G] decision with the current
firmware) and writes a Markdown report with the confusion matrix
(true gesture against prediction, plus "no decision"), accuracy per person, the
no-decision rate and the per-trial data, and a CSV with one row per trial.
Practice trials and trials cut off by Ctrl+C are left out. Sessions run with the
float32 and the int8 firmware are reported separately.

    python tools/on_device_eval.py server_python_capture_data/results/on_device_20270110 \\
        --out server_python_capture_data/results/on_device_20270110.md

A directory stands for every .jsonl file in it (Windows shells do not expand *.jsonl).
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from protocol import LABELS, THRESHOLD, read_session, trial_prediction  # noqa: E402

NONE = "no decision"


def score_sessions(sessions, threshold=THRESHOLD):
    """One row per scored trial."""
    rows = []
    for s in sessions:
        for t in s["trials"]:
            if t["practice"] or not t["complete"]:
                continue
            pred, score, distinct = trial_prediction(s, t, threshold)
            rows.append({
                "model": s["model"], "person": s["person"], "seed": s["seed"],
                "trial": t["trial"] + 1, "label": t["label"],
                "prediction": pred or NONE,
                "score": "" if score is None else f"{score:.4f}",
                "correct": int(pred == t["label"]),
                "windows": len(t["inferences"]),
                "confident_gestures": distinct,
                "decided_on_board": int(bool(s.get("decides_on_board"))),
                "decisions": " ".join(f"{c}:{sc:.4f}" for c, sc in t["decisions"]),
                "inferences": " ".join(f"{c}:{sc:.4f}" for c, sc in t["inferences"]),
            })
    return rows


def wilson(k, n, z=1.96):
    """95% Wilson interval for k successes in n trials, in percent."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * (centre - half), 100 * (centre + half)


def metrics(rows):
    n = len(rows)
    correct = sum(r["correct"] for r in rows)
    none = sum(r["prediction"] == NONE for r in rows)
    decided = n - none
    return {
        "n": n, "correct": correct, "none": none,
        "acc": 100 * correct / n if n else float("nan"),
        "none_rate": 100 * none / n if n else float("nan"),
        "acc_decided": 100 * correct / decided if decided else float("nan"),
        "ci": wilson(correct, n),
    }


def confusion(rows):
    cols = list(LABELS) + [NONE]
    counts = Counter((r["label"], r["prediction"]) for r in rows)
    lines = ["| True \\ Predicted | " + " | ".join(cols) + " | Recall |",
             "|---" * (len(cols) + 2) + "|"]
    for label in LABELS:
        cells = [counts[(label, c)] for c in cols]
        total = sum(cells)
        recall = f"{100 * counts[(label, label)] / total:.1f}%" if total else "–"
        lines.append(f"| {label} | " + " | ".join(str(c) for c in cells) + f" | {recall} |")
    return "\n".join(lines)


def report(sessions, rows, threshold, csv_name, base=None):
    out = ["# On-device accuracy (GR-T1)", ""]
    started = sorted({s["header"].get("started", "")[:10] for s in sessions})
    timing = sessions[0]["header"]["timing"]
    out += [
        f"Sessions: {len(sessions)} ({', '.join(started)}). "
        f"Each person was asked for each gesture in a seeded random order "
        f"({timing['prep']} s announcement, {timing['act']} s to do it, "
        f"{timing['still']} s holding still). Practice trials are not counted.",
        "",
    ]
    if any(s.get("decides_on_board") for s in sessions):
        out += [
            "With the current firmware (sliding window, one decision per gesture), a trial's "
            "prediction is the board's first `[G]` decision during the trial (or before the next "
            "one starts); a trial without one is rest, since the board reported no gesture. "
            "A trial that received no inference at all is **no decision**.",
            "",
        ]
    if not all(s.get("decides_on_board") for s in sessions):
        out += [
            f"With the old firmware (back-to-back 1 s windows), a trial's prediction comes from "
            f"the `[T]` lines that arrived while it ran: "
            f"inferences below {threshold:.2f} are ignored; the confident gesture with the highest "
            f"score wins over rest; a trial with only confident rest is rest; a trial with nothing "
            f"confident is **no decision**.",
            "",
        ]
    out += [
        "No decision counts as an error in the accuracy.",
        "",
        f"Raw data: the session files below (every serial line with a PC timestamp) and "
        f"[`{csv_name}`]({csv_name}) (one row per trial).",
        "",
    ]
    for s in sessions:
        rel = Path(os.path.relpath(s["path"], base)).as_posix() if base else Path(s["path"]).name
        out.append(f"- {s['person']} ({s['model']}, seed {s['seed']}): [`{rel}`]({rel})")
    out.append("")

    warnings = []
    for s in sessions:
        counts = Counter(t["label"] for t in s["trials"] if not t["practice"] and t["complete"])
        if len(set(counts.values())) > 1 or set(counts) != set(LABELS):
            warnings.append(f"{s['person']}: unbalanced or incomplete session "
                            f"({', '.join(f'{k} {v}' for k, v in sorted(counts.items()))})")
        if s["resets"]:
            warnings.append(f"{s['person']}: the board reset {s['resets']} time(s) during the session")
        if s["aborted"]:
            warnings.append(f"{s['person']}: session stopped before the end")
    empty = sum(r["windows"] == 0 for r in rows)
    if empty:
        warnings.append(f"{empty} trial(s) received no inference at all (serial or timing problem)")
    multi = sum(r["confident_gestures"] > 1 for r in rows)
    if multi:
        warnings.append(f"{multi} trial(s) had more than one gesture decided or predicted with "
                        f"confidence (the first decision, or with the old firmware the highest "
                        f"score, was kept)")
    if warnings:
        out += ["**Check before quoting:**", ""] + [f"- {w}" for w in warnings] + [""]

    by_model = defaultdict(list)
    for r in rows:
        by_model[r["model"]].append(r)
    for model, mrows in sorted(by_model.items()):
        m = metrics(mrows)
        out += [
            f"## Model: {model}", "",
            f"**Accuracy {m['acc']:.1f}%** ({m['correct']}/{m['n']} trials, "
            f"95% CI {m['ci'][0]:.1f}–{m['ci'][1]:.1f}%). "
            f"No decision: {m['none_rate']:.1f}% ({m['none']}). "
            f"Accuracy on the decided trials: {m['acc_decided']:.1f}%.",
            "",
            "| Person | Seed | Trials | Correct | Accuracy | No decision | Accuracy when decided |",
            "|---|---|---|---|---|---|---|",
        ]
        persons = defaultdict(list)
        for r in mrows:
            persons[(r["person"], r["seed"])].append(r)
        for (person, seed), prows in sorted(persons.items()):
            p = metrics(prows)
            out.append(f"| {person} | {seed} | {p['n']} | {p['correct']} | {p['acc']:.1f}% "
                       f"| {p['none_rate']:.1f}% ({p['none']}) | {p['acc_decided']:.1f}% |")
        out += ["", "Confusion matrix (all persons):", "", confusion(mrows), ""]

    out += ["<details><summary>Every trial</summary>", "",
            "| Model | Person | Trial | True | Predicted | Score | Board decisions | Inferences (class:score) |",
            "|---|---|---|---|---|---|---|---|"]
    out += [f"| {r['model']} | {r['person']} | {r['trial']} | {r['label']} | {r['prediction']} "
            f"| {r['score']} | {r['decisions']} | {r['inferences']} |" for r in rows]
    out += ["", "</details>", ""]
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("sessions", nargs="+", type=Path,
                    help="protocol.py .jsonl files, or directories that hold them")
    ap.add_argument("--out", type=Path, help="Markdown report (default: print only)")
    ap.add_argument("--csv", type=Path, help="per-trial CSV (default: next to --out, *_trials.csv)")
    ap.add_argument("--threshold", type=float, default=THRESHOLD)
    args = ap.parse_args(argv)

    paths = [f for p in args.sessions for f in (sorted(p.glob("*.jsonl")) if p.is_dir() else [p])]
    sessions = [read_session(p.resolve()) for p in paths]
    rows = score_sessions(sessions, args.threshold)
    if not rows:
        raise SystemExit("No scored trials in these files.")

    csv_path = args.csv or (args.out.with_name(args.out.stem + "_trials.csv") if args.out else None)
    if csv_path:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    csv_name = csv_path.name if csv_path else "trials.csv"
    text = report(sessions, rows, args.threshold, csv_name,
                  base=args.out.resolve().parent if args.out else None)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
        print(f"Wrote {args.out} and {csv_path}")
    else:
        print(text)
    return text


if __name__ == "__main__":
    main(sys.argv[1:])
