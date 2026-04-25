"""Verify (and optionally copy) the WSDM Multilingual Chatbot Arena parquet files.

The public release provides `train.parquet` and `test.parquet`. Place them in the
project `data/` directory before running `prepare.py`, or copy from a local
folder you already have with `--source`.

Usage:
    python data/download.py --out ../data
    python data/download.py --out ../data --source /path/to/folder_with_parquets
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

NAMES = ("train.parquet", "test.parquet")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check that official train/test parquets are present; optionally copy from --source."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("../data"),
        help="Directory that should contain train.parquet and test.parquet.",
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=None,
        help="If set, copy each parquet from this directory into --out (overwrites if present).",
    )
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    if args.source is not None:
        src = args.source.resolve()
        if not src.is_dir():
            print(f"[download] --source is not a directory: {src}", file=sys.stderr)
            return 1
        for name in NAMES:
            sp, dp = src / name, out / name
            if not sp.is_file():
                print(f"[download] missing in --source: {sp}", file=sys.stderr)
            else:
                shutil.copy2(sp, dp)
                print(f"[download] copied {name} -> {out}")

    all_ok = True
    for name in NAMES:
        p = out / name
        ok = p.is_file()
        if not ok:
            all_ok = False
        status = "OK" if ok else "MISSING"
        print(f"[download] {name}: {status} ({p})")

    if not all_ok:
        print(
            "\n[download] Obtain the official `train.parquet` and `test.parquet` release, "
            "place them in the directory above, or use --source to copy from a local path.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
