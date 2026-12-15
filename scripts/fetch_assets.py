"""Copy the challenge assets into ./assets and verify their checksums.

The challenge wall and logo come from the TypeSafe Jev logo challenge post; this
repo already ships both. Use this script to restore them from a local copy:

    uv run python scripts/fetch_assets.py --from ../assets
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {
    "challenge.jpg": "2b374ae7a68eebcf6bbe798e197581b2d5b959a2c551b59e192a7306f60dc56b",
    "typesafe_logo.png": "7d09b5ea66393d036f39d2a2533bc8d8214717f18cb025fd67f7fdb0e9df07bb",
}


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="src", type=Path, default=ROOT.parent / "assets", help="directory holding the original files")
    args = ap.parse_args()
    dest = ROOT / "assets"
    dest.mkdir(exist_ok=True)
    ok = True
    for name, digest in EXPECTED.items():
        target = dest / name
        if not (target.exists() and sha256(target) == digest):
            src = args.src / name
            if not src.exists():
                print(f"missing {name}: not in {dest} and not in {args.src}; pass --from <dir with the challenge files>")
                ok = False
                continue
            shutil.copy2(src, target)
        good = sha256(target) == digest
        ok &= good
        print(f"{'ok ' if good else 'BAD'} {name} {sha256(target)[:16]}…")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
