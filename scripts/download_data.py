"""Download the H&M Kaggle competition data into data/raw and extract it.

Needs Kaggle credentials (`kaggle auth login`, or a token in ~/.kaggle/access_token)
and the competition rules accepted on the competition page.

    python scripts/download_data.py --list       # show files and sizes, download nothing
    python scripts/download_data.py --csv-only   # just the three CSVs (start Phase 1 early)
    python scripts/download_data.py              # everything, images included (~30 GB)
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.load import REQUIRED_FILES, missing_raw_files  # noqa: E402
from src.utils import load_config, resolve_path  # noqa: E402

COMPETITION = "h-and-m-personalized-fashion-recommendations"
RULES_URL = f"https://www.kaggle.com/competitions/{COMPETITION}/rules"


def kaggle_exe() -> str:
    exe = shutil.which("kaggle", path=str(Path(sys.executable).parent))
    if exe is None:
        raise SystemExit("kaggle CLI not found next to this Python. Run: pip install kaggle six")
    return exe


def run_kaggle(*args: str) -> None:
    result = subprocess.run([kaggle_exe(), "competitions", *args])
    if result.returncode != 0:
        raise SystemExit(
            "\nKaggle command failed. Usual causes:\n"
            "  1. No credentials: run `.venv\\Scripts\\kaggle.exe auth login`, or save a token from\n"
            "     https://www.kaggle.com/settings/api to ~/.kaggle/access_token\n"
            f"  2. Competition rules not accepted yet: open {RULES_URL} and accept them\n"
        )


def extract(zip_path: Path, dest: Path) -> None:
    """Extract, skipping members already on disk with the right size, so a rerun resumes."""
    with zipfile.ZipFile(zip_path) as zf:
        members = [m for m in zf.infolist() if not m.is_dir()]
        todo = [
            m for m in members
            if not ((dest / m.filename).is_file() and (dest / m.filename).stat().st_size == m.file_size)
        ]
        print(f"{zip_path.name}: {len(members):,} files, {len(members) - len(todo):,} already extracted")
        for m in tqdm(todo, desc=f"extract {zip_path.name}", unit="file", mininterval=2):
            zf.extract(m, dest)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="base.yaml")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--list", action="store_true", help="list competition files and exit")
    group.add_argument("--csv-only", action="store_true", help="download only the three CSVs")
    ap.add_argument("--keep-zip", action="store_true", help="keep downloaded zips after extracting")
    args = ap.parse_args()

    if args.list:
        run_kaggle("files", COMPETITION, "--page-size", "200")
        return

    raw = resolve_path(load_config(args.config), "raw")
    staging = raw / "_download"
    staging.mkdir(parents=True, exist_ok=True)

    if args.csv_only:
        for name in REQUIRED_FILES:
            if (raw / name).is_file():
                print(f"{name}: already present, skipping")
                continue
            run_kaggle("download", COMPETITION, "-f", name, "-p", str(staging))
            if (staging / name).is_file():  # small files may arrive unzipped
                shutil.move(str(staging / name), raw / name)
    else:
        run_kaggle("download", COMPETITION, "-p", str(staging))

    for zip_path in sorted(staging.glob("*.zip")):
        extract(zip_path, raw)
        if not args.keep_zip:
            zip_path.unlink()
    if not any(staging.iterdir()):
        staging.rmdir()

    missing = missing_raw_files(raw)
    if args.csv_only:
        missing = [m for m in missing if m.endswith(".csv")]
    print(f"\nData in {raw}")
    print("All expected files present." if not missing else f"Still missing: {', '.join(missing)}")


if __name__ == "__main__":
    main()
