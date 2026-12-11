"""Step 0 - Download the 45 ENAHO archives from INEI and verify every Stata file against the manifest.

The URLs, sizes and SHA-256 checksums are read from data/DATA_MANIFEST.csv. Each archive is downloaded once
into <zips> (default data/zips/), the Stata file named in the manifest is extracted to
<raw>/<year>/ (default data/raw/, or the ENAHO_RAW environment variable) and its SHA-256 is compared with
the manifest. Nothing is overwritten when the checksum already matches.

    python scripts/00_download_enaho.py                 # download, extract and verify
    python scripts/00_download_enaho.py --offline       # only extract/verify zips already in data/zips/

INEI occasionally republishes files. A different checksum means the file changed after the date recorded
in data/README_DATA.md; the script then stops and reports the file instead of using it silently.
If the portal refuses scripted downloads, download the zips listed in the manifest with a browser into
data/zips/ (keeping their names, e.g. 603-Modulo01.zip) and run the script with --offline.
"""
import argparse
import csv
import hashlib
import os
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(2 ** 20):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zips", type=Path, default=ROOT / "data" / "zips")
    ap.add_argument("--raw", type=Path, default=Path(os.environ.get("ENAHO_RAW", ROOT / "data" / "raw")))
    ap.add_argument("--offline", action="store_true", help="do not download; use the zips already present")
    args = ap.parse_args()
    rows = list(csv.DictReader((ROOT / "data" / "DATA_MANIFEST.csv").open(encoding="utf-8")))
    args.zips.mkdir(parents=True, exist_ok=True)
    problems = []
    for r in rows:
        target = args.raw / r["year"] / r["stata_file"]
        if target.exists() and target.stat().st_size == int(r["stata_bytes"]) and sha256(target) == r["stata_sha256"]:
            print(f"ok      {target.relative_to(args.raw)}")
            continue
        zpath = args.zips / PurePosixPath(r["url"]).name
        if not zpath.exists():
            if args.offline:
                problems.append(f"missing zip {zpath.name} ({r['url']})")
                continue
            print(f"get     {r['url']}", flush=True)
            req = urllib.request.Request(r["url"], headers={"User-Agent": "Mozilla/5.0 (research reproduction script)"})
            with urllib.request.urlopen(req, timeout=300) as src, open(zpath.with_suffix(".part"), "wb") as dst:
                shutil.copyfileobj(src, dst)
            zpath.with_suffix(".part").replace(zpath)
        if sha256(zpath) != r["zip_sha256"]:
            print(f"note    {zpath.name}: archive checksum differs from the manifest; checking the Stata file itself")
        with zipfile.ZipFile(zpath) as z:
            names = [n for n in z.namelist() if PurePosixPath(n).name.lower() == r["stata_file"].lower()]
            if len(names) != 1:
                problems.append(f"{zpath.name}: expected one {r['stata_file']}, found {names}")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(names[0]) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
        if target.stat().st_size != int(r["stata_bytes"]) or sha256(target) != r["stata_sha256"]:
            problems.append(f"{target}: size or SHA-256 differs from data/DATA_MANIFEST.csv")
        else:
            print(f"ok      {target.relative_to(args.raw)}")
    if problems:
        print("\nNot verified:\n  " + "\n  ".join(problems))
        return 1
    print(f"\n{len(rows)}/{len(rows)} Stata files match data/DATA_MANIFEST.csv (size and SHA-256).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
