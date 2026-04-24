"""Download the WSDM Cup multilingual Chatbot Arena dataset.

Requires a Kaggle API token: place `kaggle.json` in `~/.kaggle/` (Linux/Mac) or
`%USERPROFILE%\\.kaggle\\kaggle.json` (Windows) with chmod 600 permissions.

Usage:
    python data/download.py --out ./artifacts/data
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


COMPETITION = "wsdm-cup-multilingual-chatbot-arena"


def download(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # Prefer the Python API if available; fall back to the CLI.
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()
        print(f"[download] Kaggle API authenticated, pulling {COMPETITION}...")
        api.competition_download_files(COMPETITION, path=str(out_dir), quiet=False)
    except Exception as exc:  # pragma: no cover
        print(f"[download] Python API failed ({exc}); falling back to CLI.")
        subprocess.run(
            ["kaggle", "competitions", "download", "-c", COMPETITION, "-p", str(out_dir)],
            check=True,
        )

    # Unzip whatever we got.
    for zf in out_dir.glob("*.zip"):
        print(f"[download] unpacking {zf.name}")
        shutil.unpack_archive(str(zf), str(out_dir))
        zf.unlink()

    # Sanity check.
    for name in ("train.parquet", "test.parquet"):
        p = out_dir / name
        print(f"[download] {name}: {'OK' if p.exists() else 'MISSING'} ({p})")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="./artifacts/data", type=Path)
    args = parser.parse_args()

    download(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
