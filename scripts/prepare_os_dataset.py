import argparse
import csv
import re
import shutil
from pathlib import Path

import cv2

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def natural_sort_key(text: str) -> list[int | str]:
    """Sort strings containing numbers in natural numeric order (e.g., 1, 2, 10)."""
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", text)]


def extract_id(stem: str) -> str | None:
    """Extract core ID from filenames like opt1, sar1, opt_0012, sar_0012."""
    m = re.match(r"^(?:optical|opt|sar|radar)[_\-]?(.+)$", stem.lower())
    return m.group(1) if m else None


def find_os_pairs(split_dir: Path) -> list[tuple[str, Path, Path]]:
    """Find all paired optical and SAR images (flat folder or opt/ and sar/ subfolders)."""
    all_imgs = sorted(
        p for p in split_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )

    opt_map: dict[str, Path] = {}
    sar_map: dict[str, Path] = {}

    for p in all_imgs:
        stem_low = p.stem.lower()
        parent_low = p.parent.name.lower()

        if stem_low.startswith(("opt", "optical")):
            key = extract_id(stem_low) or stem_low
            opt_map[key] = p
        elif stem_low.startswith(("sar", "radar")):
            key = extract_id(stem_low) or stem_low
            sar_map[key] = p
        elif parent_low in ("opt", "optical", "rgb"):
            opt_map[p.stem] = p
        elif parent_low in ("sar", "radar"):
            sar_map[p.stem] = p

    common_keys = sorted(set(opt_map.keys()) & set(sar_map.keys()), key=natural_sort_key)
    return [(k, opt_map[k], sar_map[k]) for k in common_keys]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare all aligned Optical-SAR pairs from a split folder and generate manifest.csv."
    )
    parser.add_argument(
        "--split-dir",
        type=str,
        required=True,
        help="Path to OSdataset split folder (e.g., .../OSdataset/512/test).",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="data/os_512_test",
        help="Output directory for prepared pairs and manifest.csv.",
    )
    parser.add_argument(
        "--min-std",
        type=float,
        default=1.0,
        help="Minimum pixel std-dev to filter out completely blank/corrupt patches.",
    )
    args = parser.parse_args()

    split_dir = Path(args.split_dir)
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Directory not found: {split_dir}")

    raw_pairs = find_os_pairs(split_dir)
    if not raw_pairs:
        raise RuntimeError(f"No matching optical/SAR pairs found in: {split_dir}")

    out_dir = Path(args.out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)

    pairs_dir = out_dir / "pairs"
    pairs_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    skipped = 0

    for key, opt_path, sar_path in raw_pairs:
        opt = cv2.imread(str(opt_path), cv2.IMREAD_COLOR)
        sar = cv2.imread(str(sar_path), cv2.IMREAD_COLOR)

        if opt is None or sar is None:
            skipped += 1
            continue
        if opt.std() < args.min_std or sar.std() < args.min_std:
            skipped += 1
            continue

        if opt.shape[:2] != sar.shape[:2]:
            sar = cv2.resize(sar, (opt.shape[1], opt.shape[0]), interpolation=cv2.INTER_LINEAR)

        pair_id = f"os_{len(manifest_rows):04d}"
        out_opt = pairs_dir / f"{pair_id}_opt.png"
        out_sar = pairs_dir / f"{pair_id}_sar.png"

        cv2.imwrite(str(out_opt), opt)
        cv2.imwrite(str(out_sar), sar)

        manifest_rows.append(
            {
                "pair_id": pair_id,
                "orig_key": key,
                "height": opt.shape[0],
                "width": opt.shape[1],
                "img0_path": out_opt.as_posix(),
                "img1_path": out_sar.as_posix(),
            }
        )

    manifest_path = out_dir / "manifest.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["pair_id", "orig_key", "height", "width", "img0_path", "img1_path"],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(f"[OK] Found {len(raw_pairs)} pairs | Saved: {len(manifest_rows)} | Skipped: {skipped}")
    print(f"[OK] Pairs folder: {pairs_dir}")
    print(f"[OK] Manifest: {manifest_path}")


if __name__ == "__main__":
    main()