"""Package one PlatformIO build of the inference firmware for a GitHub release.

Run after `pio run -e <env>` in the project folder. Takes the flash images and
their offsets from PlatformIO itself (`pio project metadata`), so the offsets are
the ones `pio run -t upload` would use, and writes to --out:

  <name>-factory.bin  bootloader + partition table + boot_app0 + app, one image
                      to flash at 0x0 on a blank or unknown board
  <name>-app.bin      the application alone, to flash at the app offset (0x10000)
                      on a board that already has this bootloader and partitions
  <name>.elf          symbols, to decode a backtrace from the serial monitor
  <name>.json         offsets, sizes and SHA-256 of the above

The factory image header gets the flash mode and frequency PlatformIO passes to
esptool when uploading (dio, 80 MHz: the ESP32-S3 boots in dio and the
bootloader switches to qio) and the smallest flash size that holds the whole
partition table, so it boots on any module with at least that much flash.

Checks before it exits: the app image inside the factory image is byte-for-byte
the app, and esptool can parse both images (header, checksum, SHA-256).

    python .github/release/package_firmware.py --project esp32s3_inference \
        --env esp32s3_inference --name gesture-recognition-v1.0.0-float32 --out dist
"""

import argparse
import hashlib
import json
import shutil
import struct
import subprocess
import sys
from pathlib import Path

CHIP = "esp32s3"
FLASH_MODE = "dio"
FLASH_FREQ = "80m"
FLASH_SIZES_MB = (2, 4, 8, 16, 32)


def pio_metadata(project: Path, env: str) -> dict:
    out = subprocess.run(
        ["pio", "project", "metadata", "-d", str(project), "-e", env, "--json-output"],
        check=True, capture_output=True, text=True,
    ).stdout
    # pio may print progress lines before the JSON object
    return json.loads(out[out.index("{"):])[env]


def partition_table_end(partitions_bin: Path) -> int:
    """Highest byte used by any partition in an ESP-IDF binary partition table."""
    data = partitions_bin.read_bytes()
    end = 0
    for i in range(0, len(data), 32):
        entry = data[i:i + 32]
        if len(entry) < 32 or entry[:2] != b"\xaa\x50":
            break  # 0xEBEB (MD5 entry) or 0xFFFF (end of table)
        offset, size = struct.unpack_from("<II", entry, 4)
        end = max(end, offset + size)
    if end == 0:
        sys.exit(f"no partitions found in {partitions_bin}")
    return end


def flash_size_for(end: int) -> str:
    for mb in FLASH_SIZES_MB:
        if end <= mb * 1024 * 1024:
            return f"{mb}MB"
    sys.exit(f"partition table ends at {end:#x}, larger than {FLASH_SIZES_MB[-1]} MB")


def esptool(*args: str) -> str:
    return subprocess.run(
        [sys.executable, "-m", "esptool", "--chip", CHIP, *args],
        check=True, capture_output=True, text=True,
    ).stdout


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--project", type=Path, required=True, help="folder with platformio.ini")
    ap.add_argument("--env", required=True, help="PlatformIO environment, already built")
    ap.add_argument("--name", required=True, help="base name of the output files")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--metadata", type=Path,
                    help="read `pio project metadata` JSON from this file instead of running pio")
    args = ap.parse_args()

    if args.metadata:
        meta = json.loads(args.metadata.read_text())[args.env]
    else:
        meta = pio_metadata(args.project, args.env)

    extra = meta.get("extra", {})
    if "application_offset" not in extra:
        sys.exit("PlatformIO metadata has no application_offset; refusing to guess it")
    elf = Path(meta["prog_path"])
    app = elf.with_suffix(".bin")
    images = [(int(img["offset"], 0), Path(img["path"])) for img in extra.get("flash_images", [])]
    images.append((int(extra["application_offset"], 0), app))
    images.sort()

    # `pio run` builds the app but not always the bootloader image, which the
    # platform otherwise makes only on upload: ask SCons for it by file name.
    missing = [p for _, p in images if not p.is_file()]
    if missing and not args.metadata:
        subprocess.run(["pio", "run", "-d", str(args.project), "-e", args.env,
                        *[a for p in missing for a in ("-t", str(p.resolve()))]], check=True)
    for offset, path in images:
        if not path.is_file():
            sys.exit(f"missing flash image {path} (offset {offset:#x}); build the env first")
    if images[0][0] != 0:
        sys.exit(f"first image is at {images[0][0]:#x}; expected the bootloader at 0x0")
    partitions = next((p for _, p in images if p.name == "partitions.bin"), None)
    if partitions is None:
        sys.exit("no partitions.bin among the flash images")
    flash_size = flash_size_for(partition_table_end(partitions))

    args.out.mkdir(parents=True, exist_ok=True)
    factory = args.out / f"{args.name}-factory.bin"
    app_out = args.out / f"{args.name}-app.bin"
    elf_out = args.out / f"{args.name}.elf"

    merge_args = []
    for offset, path in images:
        merge_args += [hex(offset), str(path)]
    esptool("merge_bin", "-o", str(factory), "--flash_mode", FLASH_MODE,
            "--flash_freq", FLASH_FREQ, "--flash_size", flash_size, *merge_args)
    shutil.copyfile(app, app_out)
    shutil.copyfile(elf, elf_out)

    app_offset = int(extra["application_offset"], 0)
    app_bytes = app_out.read_bytes()
    if factory.read_bytes()[app_offset:app_offset + len(app_bytes)] != app_bytes:
        sys.exit("the app inside the factory image differs from the app image")
    print(esptool("image_info", "--version", "2", str(app_out)))
    print(esptool("image_info", "--version", "2", str(factory)))

    info = {
        "env": args.env,
        "chip": CHIP,
        "flash_mode": FLASH_MODE,
        "flash_freq": FLASH_FREQ,
        "flash_size": flash_size,
        "images": [{"offset": hex(o), "file": p.name, "bytes": p.stat().st_size} for o, p in images],
        "files": {
            f.name: {"bytes": f.stat().st_size, "sha256": sha256(f)}
            for f in (factory, app_out, elf_out)
        },
        "flash_factory": f"esptool.py --chip {CHIP} write_flash 0x0 {factory.name}",
        "flash_app": f"esptool.py --chip {CHIP} write_flash {app_offset:#x} {app_out.name}",
    }
    (args.out / f"{args.name}.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
