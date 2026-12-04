"""Check the snapshot inventory and archive members without extracting them."""
from hashlib import file_digest
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
import argparse
import json
import re

ROOT = Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-cache-crc", action="store_true")
    args = parser.parse_args()
    entries = (ROOT / "FILE_MANIFEST.sha256").read_text(encoding="utf-8").splitlines()
    for line in entries:
        wanted, name = line.split("  ", 1)
        assert (ROOT / name).is_file() and digest(ROOT / name) == wanted, name
    raw = ROOT / "data/toro_flex_verified"
    receipt = json.loads((raw / "receipt.json").read_text(encoding="utf-8"))
    assert len(receipt["entries"]) == len(list(raw.glob("*.txt"))) == 60
    for original, proof in receipt["entries"].items():
        assert digest(raw / PurePosixPath(original).name) == proof["sha256"], original
    seen = set()
    for path in sorted((ROOT / "data/cache_archives").glob("*.zip")):
        assert path.stat().st_size < 100 * 1024**2
        with ZipFile(path) as archive:
            for name in archive.namelist():
                assert re.fullmatch(r"work/semg_elbow_(factorial|validation|kci_final)/cache/[\w.-]+\.npy", name)
                assert name not in seen, name
                seen.add(name)
            if not args.skip_cache_crc:
                assert archive.testzip() is None, path
    assert seen
    print(f"Verified {len(entries)} files, 60 raw records, and {len(seen)} cached arrays.")


if __name__ == "__main__":
    main()
