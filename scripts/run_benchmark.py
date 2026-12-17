import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from evaluate import compute_corner_auc, evaluate_matches
from matchers import AVAILABLE_MATCHERS, release_active_model, run_matcher
from stress_test import apply_perturbation, build_condition_list

CSV_COLUMNS = [
    "matcher",
    "modality",
    "pair_id",
    "orig_key",
    "cond_id",
    "sweep",
    "param_label",
    "angle_deg",
    "scale",
    "perspective_shift_px",
    "blur_sigma",
    "speckle_looks",
    "contrast_gamma",
    "latency_ms",
    "peak_vram_mb",
    "num_matches",
    "num_inliers",
    "inlier_ratio",
    "corner_err_px",
    "sr_5px",
    "sr_10px",
    "sr_20px",
]


def save_match_visualization(
    img0: np.ndarray,
    img1: np.ndarray,
    pts0: np.ndarray,
    pts1: np.ndarray,
    inlier_mask: np.ndarray | None,
    H_gt: np.ndarray,
    H_est: np.ndarray | None,
    title: str,
    out_path: Path,
    max_draw: int = 100,
) -> None:
    """Render side-by-side matches with a clean gap and polygons clipped strictly to the SAR panel."""
    h0, w0 = img0.shape[:2]
    h1, w1 = img1.shape[:2]
    gap = 12
    x_off = w0 + gap

    canvas = np.full((max(h0, h1), x_off + w1, 3), 255, dtype=np.uint8)
    canvas[:h0, :w0] = img0
    canvas[:h1, x_off : x_off + w1] = img1

    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    ax.imshow(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))

    if len(pts0) > 0:
        if inlier_mask is not None and inlier_mask.any():
            d0, d1 = pts0[inlier_mask], pts1[inlier_mask]
            line_color = "#00e676"
        else:
            d0, d1 = pts0, pts1
            line_color = "#ff5252"

        step = max(1, len(d0) // max_draw)
        for p0, p1 in zip(d0[::step], d1[::step]):
            ax.plot([p0[0], p1[0] + x_off], [p0[1], p1[1]], color=line_color, linewidth=0.75, alpha=0.78)
            ax.scatter([p0[0], p1[0] + x_off], [p0[1], p1[1]], s=6, color="#ffeb3b", alpha=0.85)

    sar_clip = Rectangle((x_off, 0), w1, h1, transform=ax.transData)
    corners = np.array([[0, 0], [w0 - 1, 0], [w0 - 1, h0 - 1], [0, h0 - 1]], dtype=np.float32).reshape(-1, 1, 2)

    gt_poly = cv2.perspectiveTransform(corners, H_gt).reshape(-1, 2)
    gt_closed = np.vstack([gt_poly, gt_poly[0]])
    (gt_line,) = ax.plot(
        gt_closed[:, 0] + x_off, gt_closed[:, 1], color="#00e5ff", linestyle="--", linewidth=2.0, label="GT box"
    )
    gt_line.set_clip_path(sar_clip)

    if H_est is not None and np.isfinite(H_est).all():
        est_poly = cv2.perspectiveTransform(corners, H_est).reshape(-1, 2)
        if np.isfinite(est_poly).all() and np.max(np.abs(est_poly)) < max(w0, h0) * 4:
            est_err = float(np.mean(np.linalg.norm(gt_poly - est_poly, axis=1)))
            est_closed = np.vstack([est_poly, est_poly[0]])
            is_fail = est_err > 100.0
            (est_line,) = ax.plot(
                est_closed[:, 0] + x_off,
                est_closed[:, 1],
                color="#ff5252" if is_fail else "#ffea00",
                linestyle=":" if is_fail else "-",
                linewidth=1.9,
                label="Est box (failed)" if is_fail else "Est box",
            )
            est_line.set_clip_path(sar_clip)

    ax.set_xlim(0, x_off + w1)
    ax.set_ylim(max(h0, h1), 0)
    ax.set_title(title, fontsize=10.5)
    ax.legend(loc="lower right", fontsize=8, framealpha=0.8)
    ax.axis("off")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def load_manifest_pairs(manifest_path: Path, max_pairs: int | None = None) -> list[dict]:
    df_m = pd.read_csv(manifest_path)
    if max_pairs is not None and max_pairs > 0:
        df_m = df_m.head(max_pairs)

    pairs = []
    for rec in df_m.to_dict(orient="records"):
        p0 = Path(rec["img0_path"])
        p1 = Path(rec["img1_path"])
        if not p0.is_absolute():
            p0 = ROOT_DIR / p0
        if not p1.is_absolute():
            p1 = ROOT_DIR / p1
        img0 = cv2.imread(str(p0), cv2.IMREAD_COLOR)
        img1 = cv2.imread(str(p1), cv2.IMREAD_COLOR)
        if img0 is None or img1 is None:
            continue
        pairs.append(
            {
                "pair_id": str(rec["pair_id"]),
                "orig_key": str(rec.get("orig_key", rec["pair_id"])),
                "img0": img0,
                "img1": img1,
            }
        )
    return pairs


def print_model_summary(matcher_name: str, df_m: pd.DataFrame) -> None:
    auc_all = compute_corner_auc(df_m["corner_err_px"].to_numpy())
    id_df = df_m[df_m["cond_id"] == "identity"]
    auc_id = compute_corner_auc(id_df["corner_err_px"].to_numpy()) if not id_df.empty else {}

    print(
        f"  -> [{matcher_name}] ALL ({len(df_m)} runs): "
        f"MedErr={df_m['corner_err_px'].median():.2f}px | "
        f"AUC@5/10/20={auc_all['auc_5px']:.1f}/{auc_all['auc_10px']:.1f}/{auc_all['auc_20px']:.1f} | "
        f"SR@10={df_m['sr_10px'].mean()*100:.1f}% | "
        f"MedLat={df_m['latency_ms'].median():.1f}ms | PeakVRAM={df_m['peak_vram_mb'].max():.0f}MB"
    )
    if auc_id:
        print(
            f"     [{matcher_name}] IDENTITY ({len(id_df)} pairs): "
            f"MedErr={id_df['corner_err_px'].median():.2f}px | "
            f"AUC@5/10/20={auc_id['auc_5px']:.1f}/{auc_id['auc_10px']:.1f}/{auc_id['auc_20px']:.1f} | "
            f"SR@5/10={id_df['sr_5px'].mean()*100:.1f}%/{id_df['sr_10px'].mean()*100:.1f}%"
        )


def merge_per_model_csvs(per_model_dir: Path, out_dir: Path) -> None:
    all_csvs = sorted(per_model_dir.glob("*.csv"))
    if not all_csvs:
        return
    frames = []
    for p in all_csvs:
        if p.stat().st_size == 0:
            continue
        df_part = pd.read_csv(p)
        df_part = df_part.drop_duplicates(subset=["matcher", "pair_id", "cond_id"], keep="last")
        frames.append(df_part)
    if not frames:
        return
    merged = pd.concat(frames, ignore_index=True)
    merged_path = out_dir / "metrics.csv"
    merged.to_csv(merged_path, index=False)
    print(f"\n[OK] Merged {len(frames)} model CSV(s) ({len(merged)} total rows) -> {merged_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="CS 401 Optical-SAR Zero-Shot Stress-Test Runner")
    parser.add_argument("--config", type=str, default=str(ROOT_DIR / "configs" / "stress_test.yaml"))
    parser.add_argument(
        "--matchers",
        nargs="+",
        default=[
            "sift",
            "lightglue_superpoint",
            "eloftr",
            "matchanything_eloftr",
            "xoftr",
            "roma",
            "matchanything_roma",
        ],
        choices=AVAILABLE_MATCHERS,
        help="Matchers to evaluate.",
    )
    parser.add_argument("--max-pairs", type=int, default=0, help="Limit number of pairs (0 = all pairs in manifest).")
    parser.add_argument("--conditions", nargs="+", default=None, help="Optional subset of cond_ids.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from per-pair checkpoints in results/per_model/<matcher>.csv.",
    )
    parser.add_argument("--out-dir", type=str, default="results", help="Results directory.")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    manifest_path = Path(cfg["experiment"]["dataset_manifest"])
    if not manifest_path.is_absolute():
        manifest_path = ROOT_DIR / manifest_path

    pairs = load_manifest_pairs(manifest_path, max_pairs=args.max_pairs if args.max_pairs > 0 else None)
    if not pairs:
        raise RuntimeError(f"No valid image pairs loaded from {manifest_path}")

    conditions = build_condition_list(cfg)
    if args.conditions:
        wanted = set(args.conditions)
        conditions = [c for c in conditions if c["cond_id"] in wanted]
        if not conditions:
            raise ValueError(f"None of requested conditions matched: {args.conditions}")

    base_seed = int(cfg["experiment"]["seed"])
    ransac_thresh = float(cfg["evaluation"]["ransac_reproj_threshold"])
    border_margin = int(cfg["evaluation"].get("border_margin_px", 16))
    modality = str(cfg["experiment"].get("modality", "optical_sar"))

    vis_cfg = cfg.get("visualization", {})
    vis_pair_ids = set(vis_cfg.get("sample_pair_ids", [pairs[0]["pair_id"]]))
    vis_conds = set(vis_cfg.get("conditions", ["identity"]))

    out_dir = ROOT_DIR / args.out_dir
    per_model_dir = out_dir / "per_model"
    vis_dir = out_dir / "figures" / "qualitative"
    per_model_dir.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(parents=True, exist_ok=True)

    expected_keys = {(p["pair_id"], c["cond_id"]) for p in pairs for c in conditions}
    expected_rows = len(expected_keys)
    print(
        f"[INFO] Loaded {len(pairs)} {modality} pairs x {len(conditions)} conditions = {expected_rows} runs/matcher."
    )

    try:
        for matcher_name in args.matchers:
            model_csv = per_model_dir / f"{matcher_name}.csv"
            done_keys: set[tuple[str, str]] = set()

            if args.resume and model_csv.exists() and model_csv.stat().st_size > 0:
                existing = pd.read_csv(model_csv)
                existing = existing.drop_duplicates(subset=["pair_id", "cond_id"], keep="last")
                existing.to_csv(model_csv, index=False)
                done_keys = set(zip(existing["pair_id"].astype(str), existing["cond_id"].astype(str)))
                remaining_count = len(expected_keys - done_keys)
                if remaining_count == 0:
                    print(f"[SKIP] {matcher_name} already completed ({len(done_keys)}/{expected_rows} runs).")
                    print_model_summary(matcher_name, existing)
                    continue
                print(
                    f"\n[RESUME] {matcher_name}: {len(done_keys)}/{expected_rows} runs already saved; "
                    f"continuing remaining {remaining_count} runs..."
                )
            else:
                if model_csv.exists():
                    model_csv.unlink()
                print(f"\n[RUN] Starting matcher: {matcher_name}")

            t_start = time.perf_counter()
            new_runs_done = 0
            total_new_runs = len(expected_keys - done_keys)

            for p_idx, pair in enumerate(pairs, start=1):
                pair_id = pair["pair_id"]
                img0 = pair["img0"]
                img1_base = pair["img1"]
                pair_rows = []

                for cond in conditions:
                    if (pair_id, cond["cond_id"]) in done_keys:
                        continue

                    img1_warped, H_gt, valid_mask = apply_perturbation(
                        img1_base,
                        angle_deg=cond["angle_deg"],
                        scale=cond["scale"],
                        perspective_shift_px=cond["perspective_shift_px"],
                        blur_sigma=cond["blur_sigma"],
                        speckle_looks=cond["speckle_looks"],
                        contrast_gamma=cond["contrast_gamma"],
                        border_margin=border_margin,
                        base_seed=base_seed,
                        pair_key=pair_id,
                    )

                    pts0, pts1, latency_ms, peak_vram_mb = run_matcher(matcher_name, img0, img1_warped)

                    if len(pts1) > 0:
                        h_m, w_m = valid_mask.shape
                        xi = np.clip(np.round(pts1[:, 0]).astype(int), 0, w_m - 1)
                        yi = np.clip(np.round(pts1[:, 1]).astype(int), 0, h_m - 1)
                        keep = valid_mask[yi, xi]
                        pts0, pts1 = pts0[keep], pts1[keep]

                    need_vis = (pair_id in vis_pair_ids) and (cond["cond_id"] in vis_conds)
                    if need_vis:
                        metrics, H_est, inlier_mask = evaluate_matches(
                            pts0, pts1, H_gt, img0.shape[:2], ransac_thresh=ransac_thresh, return_details=True
                        )
                        err_str = "inf" if np.isinf(metrics["corner_err_px"]) else f"{metrics['corner_err_px']:.2f}px"
                        title = (
                            f"{matcher_name} | {pair_id} ({cond['cond_id']}) | "
                            f"inliers={metrics['num_inliers']}/{metrics['num_matches']} | "
                            f"err={err_str} | {latency_ms:.1f}ms"
                        )
                        save_match_visualization(
                            img0,
                            img1_warped,
                            pts0,
                            pts1,
                            inlier_mask,
                            H_gt,
                            H_est,
                            title,
                            vis_dir / f"{pair_id}_{cond['cond_id']}_{matcher_name}.png",
                        )
                    else:
                        metrics = evaluate_matches(
                            pts0, pts1, H_gt, img0.shape[:2], ransac_thresh=ransac_thresh, return_details=False
                        )

                    pair_rows.append(
                        {
                            "matcher": matcher_name,
                            "modality": modality,
                            "pair_id": pair_id,
                            "orig_key": pair["orig_key"],
                            "cond_id": cond["cond_id"],
                            "sweep": cond["sweep"],
                            "param_label": cond["param_label"],
                            "angle_deg": cond["angle_deg"],
                            "scale": cond["scale"],
                            "perspective_shift_px": cond["perspective_shift_px"],
                            "blur_sigma": cond["blur_sigma"],
                            "speckle_looks": cond["speckle_looks"],
                            "contrast_gamma": cond["contrast_gamma"],
                            "latency_ms": latency_ms,
                            "peak_vram_mb": peak_vram_mb,
                            **metrics,
                        }
                    )
                    done_keys.add((pair_id, cond["cond_id"]))
                    new_runs_done += 1

                # Flush to disk after every single pair so crashes never lose progress
                if pair_rows:
                    df_chunk = pd.DataFrame(pair_rows)[CSV_COLUMNS]
                    write_header = (not model_csv.exists()) or (model_csv.stat().st_size == 0)
                    df_chunk.to_csv(model_csv, mode="a", header=write_header, index=False)

                if p_idx % 25 == 0 or p_idx == len(pairs):
                    elapsed = time.perf_counter() - t_start
                    rate = new_runs_done / max(elapsed, 1e-6)
                    rem_runs = max(0, total_new_runs - new_runs_done)
                    eta_min = (rem_runs / max(rate, 1e-6)) / 60.0 if rate > 0 else 0.0
                    print(
                        f"  [{matcher_name}] {p_idx}/{len(pairs)} pairs "
                        f"({len(done_keys)}/{expected_rows} runs saved | "
                        f"{elapsed/60.0:.1f} min elapsed | ETA {eta_min:.1f} min)"
                    )

            df_m = pd.read_csv(model_csv).drop_duplicates(subset=["pair_id", "cond_id"], keep="last")
            df_m.to_csv(model_csv, index=False)
            print_model_summary(matcher_name, df_m)
            release_active_model()

    except KeyboardInterrupt:
        print("\n[INTERRUPTED] Stopped by user. All completed pairs are safely checkpointed.")
        print("[INFO] Re-run the exact same command with --resume to continue from where it stopped.")
        release_active_model()

    merge_per_model_csvs(per_model_dir, out_dir)


if __name__ == "__main__":
    main()