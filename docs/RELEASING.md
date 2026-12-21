# Releasing

Releases are built by `.github/workflows/release.yml` when a `v*` tag is pushed. The workflow creates a **draft** release; nothing is public until the draft is published by hand.

## Steps

1. Fill in `docs/release-notes/vX.Y.Z.md`: every `TBD (<test ID>)` cell, from the bench logs and the test sessions ([BENCH_DAY.md](BENCH_DAY.md)). `pytest tests/test_claims.py` fails while a `TBD` is left for a test whose results are committed; the workflow also warns about each one left but does not stop.
2. Merge everything into `main`. The tag must point to a commit in `main`, or the release job stops.
3. Optional: run the **Release** workflow by hand (Actions → Release → Run workflow) and read the `release-preview` artifact and the job summary: the files, the assembled notes and the warnings.
4. Tag and push:

   ```bash
   git checkout main && git pull
   git tag -a v1.0.0 -m "v1.0.0"
   git push origin v1.0.0
   ```

5. When the workflow finishes, open the draft under Releases, check the notes and the files, and publish it.

Re-running the workflow for the same tag, while the release is still a draft, replaces its files and text. Once published, the workflow refuses to change it: fix forward with a new tag.

## What the workflow does

- `tests`: the host tests (`pytest tests`), the same as CI.
- `firmware`: builds `esp32s3_inference` and `esp32s3_inference_int8` with PlatformIO, then `.github/release/package_firmware.py` writes per model a factory image (bootloader, partition table, `boot_app0` and app merged, flashed at 0x0), the app image (flashed at 0x10000) and the ELF. Offsets come from PlatformIO's own metadata, and the script checks that the app inside the factory image is the app image and that esptool can parse both.
- `release`: `.github/release/assemble_release.py` adds both `.tflite` models and `norm_params.npz`, writes `SHA256SUMS`, and appends a generated **Files** section (sizes, hashes, esptool commands) to the notes. On a tag it creates or refreshes the draft release; otherwise it keeps everything as the `release-preview` artifact.

A branch push that changes the workflow or `.github/release/` runs everything except the release, so changes to the release build are checked before they reach `main`.
