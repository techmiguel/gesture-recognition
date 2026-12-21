"""Every figure the documentation quotes comes from a file in the repository.

The README, the model card, the dataset card and the release notes quote results.
These tests recompute each figure from the files in server_python_capture_data/
results/ (or from the data itself) and fail if a document says something else, so
a number cannot drift from its evidence.

Figures that only the bench can give are written as "TBD (<test ID>)". Each ID
has an evidence file; once that file is committed, every TBD with its ID has to
be replaced, so the documentation cannot keep saying "not measured" about
something that has been measured either.
"""

import json
import re
import statistics
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "server_python_capture_data"
RESULTS = DATA / "results"
sys.path.insert(0, str(ROOT / "tools"))
import dataset_stats  # noqa: E402

DOCS = [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md"))]

# Bench test ID -> files that, once committed, hold its figures
PENDING = {
    "GR-C4": lambda: [RESULTS / "on_device_bench.md"],
    "GR-T1": lambda: sorted(RESULTS.glob("on_device_[0-9]*.md")),
    "GR-D1": lambda: [ROOT / "docs" / "img" / "demo.gif", ROOT / "docs" / "img" / "setup.jpg"],
}
TBD = re.compile(r"(?<!`)\bTBD\b(?: \((GR-[A-Z]\d+)\))?")  # `TBD` in backticks is prose about the marker


def text(path: Path) -> str:
    """The document, with "98.0 %" and "98.0%" written the same way."""
    return re.sub(r"(\d)\s+%", r"\1%", path.read_text(encoding="utf-8"))


def prose(path: Path) -> str:
    """The document without its fenced code blocks (commands may mention the marker)."""
    return re.sub(r"```.*?```", "", path.read_text(encoding="utf-8"), flags=re.S)


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def evidence_present(test_id: str) -> bool:
    files = PENDING[test_id]()
    return bool(files) and all(f.exists() for f in files)


# ── Pending bench figures ────────────────────────────────────────────────────

def test_every_tbd_names_a_known_bench_test():
    bad = [f"{rel(p)}: {m.group(0)}" for p in DOCS for m in TBD.finditer(prose(p))
           if m.group(1) not in PENDING]
    assert not bad, "write pending figures as TBD (GR-C4), TBD (GR-T1) or TBD (GR-D1):\n" + "\n".join(bad)


@pytest.mark.parametrize("test_id", sorted(PENDING))
def test_no_tbd_left_once_the_evidence_is_in(test_id):
    if not evidence_present(test_id):
        pytest.skip(f"{test_id} not measured yet")
    left = [rel(p) for p in DOCS if f"TBD ({test_id})" in p.read_text(encoding="utf-8")]
    assert not left, f"{test_id} results are committed; replace its TBDs in: {', '.join(left)}"


def test_one_placeholder_convention():
    old = [rel(p) for p in DOCS if "not yet measured" in p.read_text(encoding="utf-8").lower()]
    assert not old, "use TBD (<test ID>) instead of 'not yet measured' in: " + ", ".join(old)


# ── Figures with evidence ────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def holdout():
    return json.loads((RESULTS / "int8_holdout.json").read_text())


def test_model_sizes(holdout):
    for name in ("float32", "int8"):
        size = (DATA / f"gesture_model_{name}.tflite").stat().st_size
        assert size == holdout[name]["bytes"]
        kb = f"{round(size / 1024)} KB"
        for doc in ("README.md", "docs/MODEL_CARD.md"):
            assert kb in text(ROOT / doc), f"{doc} should give the {name} model as {kb}"
        for doc in ("docs/MODEL_CARD.md", "docs/release-notes/v1.0.0.md"):
            assert f"{size:,} B" in text(ROOT / doc), f"{doc} should give the {name} model as {size:,} B"


def test_random_holdout(holdout):
    for name in ("float32", "int8"):
        r = holdout[name]
        claim = f"{r['correct']}/{holdout['test']}"
        pct = f"{100 * r['correct'] / holdout['test']:.1f}%"
        for doc in ("README.md", "docs/MODEL_CARD.md"):
            t = text(ROOT / doc)
            assert claim in t and pct in t, f"{doc}: holdout should read {claim} ({pct})"


def test_block_split():
    runs = [json.loads(line) for line in (RESULTS / "block_split_runs.jsonl").read_text().splitlines() if line]
    acc = [100 * r["correct"] / r["test"] for r in runs]
    claim = f"{statistics.mean(acc):.1f}% ± {statistics.stdev(acc):.1f}%"
    for doc in ("README.md", "docs/MODEL_CARD.md", "docs/release-notes/v1.0.0.md"):
        assert claim in text(ROOT / doc), f"{doc} should quote the block split as {claim}"


def test_int8_block_split():
    runs = [json.loads(line) for line in (RESULTS / "int8_block_runs.jsonl").read_text().splitlines() if line]
    total = sum(r["test"] for r in runs)
    readme = text(ROOT / "README.md")
    for name in ("float32", "int8"):
        correct = sum(r[name]["correct"] for r in runs)
        assert f"{correct} correct" in readme, f"README should give {correct} of {total} for {name}"
        acc = [100 * r[name]["correct"] / r["test"] for r in runs]
        spread = f"{statistics.mean(acc):.1f}% ± {statistics.stdev(acc):.1f}%"
        assert spread in readme, f"README should give {name} on the retrained block runs as {spread}"
        assert f"{correct} correct" in text(ROOT / "docs/MODEL_CARD.md")


def test_streaming_table_is_the_committed_report():
    report = (RESULTS / "streaming_sim.md").read_text(encoding="utf-8")
    rows = [line for line in report.splitlines() if re.match(r"\| (captured|isolated) \|", line)]
    assert len(rows) == 4
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for row in rows:
        assert row in readme, f"README streaming table differs from results/streaming_sim.md:\n{row}"
    card = (ROOT / "docs/MODEL_CARD.md").read_text(encoding="utf-8")
    for row in rows:
        sliding = re.search(r"\*\*(\d+/201 \(\d+\.\d%\))\*\*", row).group(1)
        assert sliding in card, f"model card should quote {sliding}"


def test_dataset_facts():
    s = dataset_stats.stats(dataset_stats.load())
    committed = (RESULTS / "dataset_stats.md").read_text(encoding="utf-8")
    assert dataset_stats.report(s).strip() == committed.strip(), (
        "results/dataset_stats.md is out of date: python tools/dataset_stats.py "
        "--out server_python_capture_data/results/dataset_stats.md")
    d = s["directional"]
    for key in ("moving_end", "moving_start"):
        pct = f"{100 * d[key] / d['windows']:.1f}%"
        for doc in ("docs/DATASET.md", "docs/ARCHITECTURE.md"):
            assert pct in text(ROOT / doc), f"{doc} should quote {pct} ({key})"
    overlaps = [s["classes"][c]["overlap_prev"] for c in dataset_stats.CLASSES]
    sentence = (f"{overlaps[4]} of the {s['classes']['reposo']['windows']} `reposo` windows share samples "
                f"with their neighbour (the space bar was pressed in quick succession), against "
                f"{overlaps[0]}, {overlaps[1]}, {overlaps[2]} and {overlaps[3]}")
    assert sentence in (ROOT / "docs/DATASET.md").read_text(encoding="utf-8")
