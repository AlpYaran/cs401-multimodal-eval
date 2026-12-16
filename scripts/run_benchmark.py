import argparse
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

# Add scripts/ directory to module search path
SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from evaluate import evaluate_matches, run_sift_baseline
from stress_test import apply_perturbation


def _run_sift_with_vram(img0: np.ndarray, img1: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    pts0, pts1, latency_ms = run_sift_baseline(img0, img1)
    return pts0, pts1, latency_ms, 0.0


def _lazy_matchanything_eloftr(img0: np.ndarray, img1: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    from matchanything_wrapper import run_matchanything_eloftr
    return run_matchanything_eloftr(img0, img1)


def _lazy_eloftr(img0: np.ndarray, img1: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    from matchanything_wrapper import run_eloftr
    return run_eloftr(img0, img1)


def _lazy_lightglue_superpoint(img0: np.ndarray, img1: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    from matchanything_wrapper import run_lightglue_superpoint
    return run_lightglue_superpoint(img0, img1)


MATCHER_REGISTRY = {
    "sift": _run_sift_with_vram,
    "lightglue_superpoint": _lazy_lightglue_superpoint,
    "eloftr": _lazy_eloftr,
    "matchanything_eloftr": _lazy_matchanything_eloftr,
}


def make_synthetic_smoke_pair(
    height: int = 480, width: int = 640, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate a controlled visible-like image (img0) and a contrast-inverted
    cross-modality proxy image (img1) for end-to-end pipeline verification.
    """
    rng = np.random.default_rng(seed)
    img0 = np.full((height, width, 3), 25, dtype=np.uint8)

    for _ in range(18):
        x1, y1 = int(rng.integers(30, width - 120)), int(rng.integers(30, height - 120))
        x2, y2 = x1 + int(rng.integers(40, 110)), y1 + int(rng.integers(40, 110))
        color = tuple(int(c) for c in rng.integers(70, 235, size=3))
        cv2.rectangle(img0, (x1, y1), (x2, y2), color, thickness=-1)
        cv2.rectangle(img0, (x1, y1), (x2, y2), (245, 245, 245), thickness=2)

    for _ in range(12):
        cx, cy = int(rng.integers(50, width - 50)), int(rng.integers(50, height - 50))
        rad = int(rng.integers(15, 45))
        color = tuple(int(c) for c in rng.integers(60, 240, size=3))
        cv2.circle(img0, (cx, cy), rad, color, thickness=-1)

    noise = rng.normal(0, 8, size=img0.shape)
    img0 = np.clip(img0.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    gray = cv2.cvtColor(img0, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    inv = np.power(1.0 - gray, 1.4)
    thermal_proxy = np.clip(inv * 255.0, 0, 255).astype(np.uint8)
    thermal_proxy = cv2.GaussianBlur(thermal_proxy, (5, 5), 1.2)
    img1 = cv2.cvtColor(thermal_proxy, cv2.COLOR_GRAY2BGR)

    return img0, img1


def load_real_pairs(pair_dir: Path) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """
    Load aligned real RGB-TIR pairs named '<id>_rgb.(png|jpg)' and '<id>_tir.(png|jpg)'
    from data/sample_pairs/.
    """
    pairs = []
    for rgb_path in sorted(pair_dir.glob("*_rgb.*")):
        stem = rgb_path.stem[:-4]  # Strip '_rgb' suffix
        tir_candidates = list(pair_dir.glob(f"{stem}_tir.*"))
        if not tir_candidates:
            continue
        img0 = cv2.imread(str(rgb_path))
        img1 = cv2.imread(str(tir_candidates[0]))
        if img0 is not None and img1 is not None:
            if img0.shape[:2] != img1.shape[:2]:
                img1 = cv2.resize(img1, (img0.shape[1], img0.shape[0]))
            pairs.append((stem, img0, img1))
    return pairs


def save_match_visualization(
    img0: np.ndarray,
    img1: np.ndarray,
    pts0: np.ndarray,
    pts1: np.ndarray,
    title: str,
    out_path: Path,
    max_draw: int = 120,
) -> None:
    """Render side-by-side keypoint correspondences and save as PNG."""
    h0, w0 = img0.shape[:2]
    h1, w1 = img1.shape[:2]
    canvas = np.zeros((max(h0, h1), w0 + w1, 3), dtype=np.uint8)
    canvas[:h0, :w0] = img0
    canvas[:h1, w0 : w0 + w1] = img1

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.imshow(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))

    if len(pts0) > 0:
        step = max(1, len(pts0) // max_draw)
        for p0, p1 in zip(pts0[::step], pts1[::step]):
            ax.plot([p0[0], p1[0] + w0], [p0[1], p1[1]], color="#00e676", linewidth=0.7, alpha=0.8)
            ax.scatter([p0[0], p1[0] + w0], [p0[1], p1[1]], s=6, color="#ffeb3b")

    ax.set_title(title, fontsize=11)
    ax.axis("off")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_rotation_stress_curve(df: pd.DataFrame, out_path: Path) -> None:
    """Plot RANSAC inlier ratio and median corner reprojection error vs. rotation angle."""
    rot_df = df[df["sweep"] == "rotation"].copy()
    if rot_df.empty:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for (matcher, modality_case), grp in rot_df.groupby(["matcher", "modality_case"]):
        summary = (
            grp.groupby("angle_deg")
            .agg(
                inlier_ratio=("inlier_ratio", "mean"),
                corner_err_px=("corner_err_px", lambda s: np.median(np.minimum(s, 150.0))),
            )
            .reset_index()
        )
        label = matcher if df["modality_case"].nunique() == 1 else f"{matcher} ({modality_case})"
        axes[0].plot(summary["angle_deg"], summary["inlier_ratio"], marker="o", linewidth=2, label=label)
        axes[1].plot(summary["angle_deg"], summary["corner_err_px"], marker="s", linewidth=2, label=label)

    axes[0].set_title("Mean RANSAC Inlier Ratio vs. Rotation")
    axes[0].set_xlabel("Rotation Angle (deg)")
    axes[0].set_ylabel("Inlier Ratio")
    axes[0].set_ylim(-0.05, 1.05)
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Median Corner Error vs. Rotation (capped at 150 px)")
    axes[1].set_xlabel("Rotation Angle (deg)")
    axes[1].set_ylabel("Corner Reprojection Error (px)")
    axes[1].axhline(10.0, color="red", linestyle=":", linewidth=1.2, label="SR@10px threshold")
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="CS 401 Cross-Modality Matching Stress-Test Runner")
    parser.add_argument("--config", type=str, default=str(ROOT_DIR / "configs" / "stress_test.yaml"))
    parser.add_argument(
        "--matchers",
        nargs="+",
        default=["sift"],
        choices=list(MATCHER_REGISTRY.keys()),
        help="One or more matchers to evaluate (e.g., --matchers sift lightglue_superpoint eloftr matchanything_eloftr).",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run pipeline verification using a synthetic visible/cross-modality proxy pair.",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    ransac_thresh = float(cfg["evaluation"]["ransac_reproj_threshold"])
    pair_dir = ROOT_DIR / "data" / "sample_pairs"
    results_dir = ROOT_DIR / "results"
    figures_dir = results_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    pairs = [] if args.smoke_test else load_real_pairs(pair_dir)
    using_smoke = len(pairs) == 0

    if using_smoke:
        print("[INFO] Running in --smoke-test mode (synthetic same-modality vs. cross-modality proxy).")
        rgb_sim, tir_sim = make_synthetic_smoke_pair(seed=int(cfg["experiment"]["seed"]))
        test_cases = [
            ("synthetic_same_modality", "pair_00", rgb_sim, rgb_sim.copy()),
            ("synthetic_cross_modality_proxy", "pair_00", rgb_sim, tir_sim),
        ]
    else:
        print(f"[INFO] Loaded {len(pairs)} aligned real RGB-TIR pair(s) from {pair_dir}.")
        test_cases = [("real_rgb_tir", pid, im0, im1) for pid, im0, im1 in pairs]

    vis_pair_id = test_cases[min(1, len(test_cases) - 1)][1]
    rows = []
    p_cfg = cfg["perturbations"]

    for matcher_name in args.matchers:
        matcher_fn = MATCHER_REGISTRY[matcher_name]
        for modality_case, pair_id, img0, img1_base in test_cases:
            sweeps = (
                [("rotation", ang, 1.0, 0.0) for ang in p_cfg["rotations_deg"]]
                + [("scale", 0.0, sc, 0.0) for sc in p_cfg["scales"] if sc != 1.0]
                + [("blur", 0.0, 1.0, sig) for sig in p_cfg["blur_sigmas"] if sig != 0.0]
            )

            for sweep_name, angle, scale, blur in sweeps:
                img1_warped, H_gt, valid_mask = apply_perturbation(
                    img1_base, angle_deg=angle, scale=scale, blur_sigma=blur
                )
                pts0, pts1, latency_ms, peak_vram_mb = matcher_fn(img0, img1_warped)

                # Filter out keypoints landing in padded/warped border regions
                if len(pts1) > 0:
                    h_m, w_m = valid_mask.shape
                    xi = np.clip(np.round(pts1[:, 0]).astype(int), 0, w_m - 1)
                    yi = np.clip(np.round(pts1[:, 1]).astype(int), 0, h_m - 1)
                    keep = valid_mask[yi, xi]
                    pts0, pts1 = pts0[keep], pts1[keep]

                metrics = evaluate_matches(
                    pts0, pts1, H_gt, img0.shape[:2], ransac_thresh=ransac_thresh
                )

                rows.append(
                    {
                        "matcher": matcher_name,
                        "modality_case": modality_case,
                        "pair_id": pair_id,
                        "sweep": sweep_name,
                        "angle_deg": angle,
                        "scale": scale,
                        "blur_sigma": blur,
                        "latency_ms": latency_ms,
                        "peak_vram_mb": peak_vram_mb,
                        **metrics,
                    }
                )

                # Save qualitative match visualizations for a representative daytime pair
                if sweep_name == "rotation" and angle in (0, 15) and pair_id == vis_pair_id:
                    fig_name = f"matches_{matcher_name}_{pair_id}_rot{int(angle)}.png"
                    title = (
                        f"{matcher_name.upper()} | {pair_id} | rot={int(angle)} deg | "
                        f"matches={metrics['num_matches']}, inliers={metrics['num_inliers']}, "
                        f"err={metrics['corner_err_px']} px, {latency_ms} ms"
                    )
                    save_match_visualization(img0, img1_warped, pts0, pts1, title, figures_dir / fig_name)

    df = pd.DataFrame(rows)
    csv_path = results_dir / "metrics.csv"
    df.to_csv(csv_path, index=False)

    plot_name = (
        f"{args.matchers[0]}_rotation_stress.png"
        if len(args.matchers) == 1
        else "comparison_rotation_stress.png"
    )
    plot_rotation_stress_curve(df, figures_dir / plot_name)

    # Print aggregated summary by matcher and perturbation condition
    agg = (
        df.groupby(["matcher", "sweep", "angle_deg", "scale", "blur_sigma"])
        .agg(
            mean_matches=("num_matches", "mean"),
            mean_inliers=("num_inliers", "mean"),
            median_err_px=("corner_err_px", "median"),
            sr_10px=("sr_10px", "mean"),
            mean_ms=("latency_ms", "mean"),
            vram_mb=("peak_vram_mb", "max"),
        )
        .reset_index()
    )
    print("\n=== Aggregated Benchmark Summary (across all pairs) ===")
    print(agg.to_string(index=False))
    print(f"\n[OK] Full per-pair metrics saved to: {csv_path}")
    print(f"[OK] Comparison figure saved to: {figures_dir / plot_name}")


if __name__ == "__main__":
    main()