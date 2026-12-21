"""Collect the release files and write the final release notes.

Copies the two TFLite models and norm_params.npz next to the packaged firmware
in --dist, writes SHA256SUMS, and writes --notes-out: the hand-written notes
(--notes, without its HTML comments) followed by a generated "Files" section with sizes, SHA-256 and the
esptool commands, taken from the <name>.json files package_firmware.py wrote.

Prints a warning line for every "TBD (GR-...)" or "Not yet measured" left in the notes, so a
draft with empty result cells is easy to spot in the job log and summary.

    python .github/release/assemble_release.py --dist dist \
        --notes docs/release-notes/v1.0.0.md --notes-out dist-notes.md
"""

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

DATA_DIR = Path("server_python_capture_data")
MODEL_FILES = ("gesture_model_float32.tflite", "gesture_model_int8.tflite", "norm_params.npz")
PLACEHOLDER = re.compile(r"not yet measured|\bTBD\b", re.I)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dist", type=Path, required=True)
    ap.add_argument("--notes", type=Path, required=True)
    ap.add_argument("--notes-out", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = ap.parse_args()

    for name in MODEL_FILES:
        shutil.copyfile(args.data_dir / name, args.dist / name)

    infos = sorted(args.dist.glob("*.json"))
    if not infos:
        raise SystemExit(f"no packaged firmware (*.json) in {args.dist}")

    release_files = sorted(p for p in args.dist.iterdir() if p.suffix != ".json" and p.name != "SHA256SUMS")
    sums = "".join(f"{sha256(p)}  {p.name}\n" for p in release_files)
    (args.dist / "SHA256SUMS").write_text(sums)

    lines = ["", "## Files", "",
             "| File | Bytes | SHA-256 |", "|---|---|---|"]
    lines += [f"| `{p.name}` | {p.stat().st_size:,} | `{sha256(p)[:16]}…` |" for p in release_files]
    lines += ["", "Full hashes in `SHA256SUMS` (`sha256sum -c SHA256SUMS`).", "",
              "Flashing (esptool 4.x, `pip install esptool`; add `--port` if it is not found):", "",
              "```bash"]
    for info_path in infos:
        info = json.loads(info_path.read_text())
        lines += [f"# {info['env']}: whole flash, {info['flash_size']} or larger module",
                  info["flash_factory"],
                  "# or only the application, over a board flashed with this release",
                  info["flash_app"]]
    lines += ["```", ""]

    # HTML comments are notes to the person cutting the release, not release text
    notes = re.sub(r"<!--.*?-->\s*", "", args.notes.read_text(), flags=re.S)
    args.notes_out.write_text(notes.rstrip("\n") + "\n" + "\n".join(lines))

    left = [line.strip() for line in notes.splitlines() if PLACEHOLDER.search(line)]
    for line in left:
        print(f"::warning title=Release notes not final::{line}")
    print(f"{len(release_files)} release files, {len(left)} placeholder line(s) left in the notes")


if __name__ == "__main__":
    main()
