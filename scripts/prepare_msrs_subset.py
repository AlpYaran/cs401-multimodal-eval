import argparse
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Select a balanced Day/Night RGB-TIR subset from MSRS vi/ and ir/ folders."
    )
    parser.add_argument(
        "--msrs-dir",
        type=str,
        required=True,
        help="Path to MSRS split folder containing 'vi' and 'ir' subdirectories (e.g., .../MSRS-main/test).",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="data/sample_pairs",
        help="Output directory for renamed <id>_rgb and <id>_tir pairs.",
    )
    parser.add_argument(
        "--num-pairs",
        type=int,
        default=10,
        help="Total number of aligned pairs to copy (balanced between Day and Night if available).",
    )
    args = parser.parse_args()

    msrs_dir = Path(args.msrs_dir)
    vi_dir = msrs_dir / "vi"
    ir_dir = msrs_dir / "ir"
    out_dir = Path(args.out_dir)

    if not vi_dir.is_dir() or not ir_dir.is_dir():
        raise FileNotFoundError(f"Expected 'vi' and 'ir' folders inside: {msrs_dir}")

    # Find matching filenames present in both vi/ and ir/
    vi_files = {p.name: p for p in sorted(vi_dir.iterdir()) if p.is_file()}
    ir_files = {p.name: p for p in sorted(ir_dir.iterdir()) if p.is_file()}
    common_names = sorted(set(vi_files.keys()) & set(ir_files.keys()))

    if not common_names:
        raise RuntimeError("No matching filenames found between 'vi' and 'ir'.")

    # Balance Day (*D.*) and Night (*N.*) scenes if MSRS naming is present
    day_names = [n for n in common_names if Path(n).stem.endswith("D")]
    night_names = [n for n in common_names if Path(n).stem.endswith("N")]

    def pick_evenly(items: list[str], k: int) -> list[str]:
        if k <= 0 or not items:
            return []
        if len(items) <= k:
            return items
        step = len(items) / k
        return [items[int(i * step)] for i in range(k)]

    if day_names and night_names:
        n_day = args.num_pairs // 2
        n_night = args.num_pairs - n_day
        selected = pick_evenly(day_names, n_day) + pick_evenly(night_names, n_night)
    else:
        selected = pick_evenly(common_names, args.num_pairs)

    out_dir.mkdir(parents=True, exist_ok=True)
    for name in selected:
        src_vi = vi_files[name]
        src_ir = ir_files[name]
        stem = src_vi.stem
        ext = src_vi.suffix.lower()

        shutil.copy2(src_vi, out_dir / f"{stem}_rgb{ext}")
        shutil.copy2(src_ir, out_dir / f"{stem}_tir{ext}")

    print(f"[OK] Copied {len(selected)} aligned RGB-TIR pairs into: {out_dir}")
    print("[INFO] Selected pairs:", ", ".join(Path(n).stem for n in selected))


if __name__ == "__main__":
    main()