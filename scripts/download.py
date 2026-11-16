"""Download and extract the MVTec AD categories listed in the config, then check them.

    python scripts/download.py                       # download the categories in the config
    python scripts/download.py --archive file.tar.xz # use an archive you downloaded yourself
    python scripts/download.py --verify-only         # only check what is already on disk

Licence: MVTec AD is CC BY-NC-SA 4.0 (non-commercial). The data is never committed.
"""
from __future__ import annotations

import argparse
import sys
import tarfile
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anomaly.config import load_config  # noqa: E402
from anomaly.data.mvtec import list_category  # noqa: E402

# Image counts from the official dataset, used only as a sanity check.
EXPECTED = {
    "metal_nut": (220, 115),
    "screw": (320, 160),
    "transistor": (213, 100),
}


def download(url: str, dst: Path) -> None:
    if dst.exists():
        print(f"  {dst.name} already downloaded, skipping")
        return
    tmp = dst.with_suffix(dst.suffix + ".part")
    print(f"  downloading {url}")

    def hook(blocks, bsize, total):
        if total > 0:
            pct = min(100, blocks * bsize * 100 // total)
            print(f"\r  {pct:3d}% of {total / 1e6:.0f} MB", end="", flush=True)

    urllib.request.urlretrieve(url, tmp, reporthook=hook)
    print()
    tmp.rename(dst)  # rename only after it finishes, so a broken download is never used


def extract(archive: Path, data_root: Path, categories: list[str]) -> None:
    """Extract only the requested categories. Works for the full archive and for
    single-category archives, because both put <category>/... at the top level."""
    print(f"  extracting {archive.name} -> {data_root}")
    with tarfile.open(archive, "r:*") as tar:
        members = [m for m in tar.getmembers() if m.name.split("/")[0] in categories]
        if not members:
            raise SystemExit(f"No members for {categories} in {archive}")
        try:
            # The 'data' filter blocks absolute paths and '..' (path traversal).
            tar.extractall(data_root, members=members, filter="data")
        except TypeError:  # Python < 3.10.12 has no filter argument
            for m in members:
                if m.name.startswith("/") or ".." in Path(m.name).parts:
                    raise SystemExit(f"Unsafe path in archive: {m.name}")
            tar.extractall(data_root, members=members)


def verify(data_root: Path, categories: list[str]) -> bool:
    ok = True
    print(f"\n{'category':<12}{'train':>7}{'test':>7}  defect types")
    for cat in categories:
        try:
            train, test = list_category(data_root, cat)
        except (FileNotFoundError, RuntimeError) as e:
            print(f"{cat:<12}  MISSING ({e})")
            ok = False
            continue
        types = sorted({s.defect_type for s in test})
        print(f"{cat:<12}{len(train):>7}{len(test):>7}  {', '.join(types)}")
        if cat in EXPECTED and (len(train), len(test)) != EXPECTED[cat]:
            print(f"  WARNING: expected train/test = {EXPECTED[cat]}")
            ok = False
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--archive", type=Path, help="a .tar.xz you downloaded yourself")
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--keep-archives", action="store_true", help="do not delete downloaded archives")
    args = ap.parse_args()

    cfg = load_config(args.config)
    root = Path(cfg["data_root"])
    cats = cfg["categories"]
    root.mkdir(parents=True, exist_ok=True)
    print(f"data_root = {root}")

    if not args.verify_only:
        if args.archive:
            extract(args.archive, root, cats)
        else:
            for cat in cats:
                if (root / cat / "train").is_dir():
                    print(f"[{cat}] already extracted")
                    continue
                print(f"[{cat}]")
                arch = root / f"{cat}.tar.xz"
                download(cfg["download_urls"][cat], arch)
                extract(arch, root, [cat])
                if not args.keep_archives:
                    arch.unlink()

    sys.exit(0 if verify(root, cats) else 1)


if __name__ == "__main__":
    main()
