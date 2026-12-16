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


def make_synthetic_smoke_pair(
    height: int = 480, width: int = 640, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate a controlled visible-like image (img0) and a contrast-inverted
    cross-modality proxy image (img1) for end-to-end pipeline verification.
    Note: Full experiments use aligned real RGB-TIR pairs under data/sample_pairs/.
    """
    rng = np.random.default_rng(seed)
    img0 = np.full((height, width, 3), 25, dtype=np.uint8)

    # Draw structural shapes to simulate building/object edges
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

    # Add mild sensor texture noise
    noise = rng.normal(0, 8, size=img0.shape)
    img0 = np.clip(img0.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    # Cross-modality proxy: grayscale + inverted contrast + gamma shift + thermal-like smoothing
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
    """Plot RANSAC inlier ratio and mean corner reprojection error vs. rotation angle."""
    rot_df = df[df["sweep"] == "rotation"].copy()
    if rot_df.empty:
        return

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for modality_case, grp in rot_df.groupby("modality_case"):
        summary = (
            grp.groupby("angle_deg")
            .agg(
                inlier_ratio=("inlier_ratio", "mean"),
                corner_err_px=("corner_err_px", lambda s: np.mean(np.minimum(s, 150.0))),
            )
            .reset_index()
        )

        axes[0].plot(summary["angle_deg"], summary["inlier_ratio"], marker="o", linewidth=2, label=modality_case)
        axes[1].plot(summary["angle_deg"], summary["corner_err_px"], marker="s", linewidth=2, label=modality_case)

    axes[0].set_title("RANSAC Inlier Ratio vs. Rotation (SIFT)")
    axes[0].set_xlabel("Rotation Angle (deg)")
    axes[0].set_ylabel("Inlier Ratio")
    axes[0].set_ylim(-0.05, 1.05)
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend()

    axes[1].set_title("Mean Corner Error vs. Rotation (capped at 150 px)")
    axes[1].set_xlabel("Rotation Angle (deg)")
    axes[1].set_ylabel("Corner Reprojection Error (px)")
    axes[1].axhline(10.0, color="red", linestyle=":", linewidth=1.2, label="SR@10px threshold")
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# Model registry: MatchAnything and XoFTR++ wrappers will plug in here
MATCHER_REGISTRY = {
    "sift": run_sift_baseline,
    # "matchanything_eloftr": run_matchanything_eloftr,
    # "matchanything_roma": run_matchanything_roma,
    # "xoftr": run_xoftr,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="CS 401 Cross-Modality Matching Stress-Test Runner")
    parser.add_argument("--config", type=str, default=str(ROOT_DIR / "configs" / "stress_test.yaml"))
    parser.add_argument("--matcher", type=str, default="sift", choices=list(MATCHER_REGISTRY.keys()))
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run pipeline verification using a synthetic visible/cross-modality proxy pair.",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    matcher_fn = MATCHER_REGISTRY[args.matcher]
    ransac_thresh = float(cfg["evaluation"]["ransac_reproj_threshold"])
    pair_dir = ROOT_DIR / "data" / "sample_pairs"
    results_dir = ROOT_DIR / "results"
    figures_dir = results_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    pairs = [] if args.smoke_test else load_real_pairs(pair_dir)
    using_smoke = len(pairs) == 0

    if using_smoke:
        print("[INFO] No real pairs found in data/sample_pairs/ or --smoke-test enabled.")
        print("[INFO] Generating synthetic same-modality and cross-modality proxy pairs for pipeline verification...")
        rgb_sim, tir_sim = make_synthetic_smoke_pair(seed=int(cfg["experiment"]["seed"]))
        # Same-modality control vs. cross-modality proxy to verify failure detection
        test_cases = [
            ("synthetic_same_modality", "pair_00", rgb_sim, rgb_sim.copy()),
            ("synthetic_cross_modality_proxy", "pair_00", rgb_sim, tir_sim),
        ]
    else:
        test_cases = [("real_rgb_tir", pid, im0, im1) for pid, im0, im1 in pairs]

    rows = []
    p_cfg = cfg["perturbations"]

    for modality_case, pair_id, img0, img1_base in test_cases:
        sweeps = (
            [("rotation", ang, 1.0, 0.0) for ang in p_cfg["rotations_deg"]]
            + [("scale", 0.0, sc, 0.0) for sc in p_cfg["scales"] if sc != 1.0]
            + [("blur", 0.0, 1.0, sig) for sig in p_cfg["blur_sigmas"] if sig != 0.0]
        )

        for sweep_name, angle, scale, blur in sweeps:
            img1_warped, H_gt = apply_perturbation(img1_base, angle_deg=angle, scale=scale, blur_sigma=blur)
            pts0, pts1, latency_ms = matcher_fn(img0, img1_warped)
            metrics = evaluate_matches(pts0, pts1, H_gt, img0.shape[:2], ransac_thresh=ransac_thresh)

            rows.append(
                {
                    "matcher": args.matcher,
                    "modality_case": modality_case,
                    "pair_id": pair_id,
                    "sweep": sweep_name,
                    "angle_deg": angle,
                    "scale": scale,
                    "blur_sigma": blur,
                    "latency_ms": latency_ms,
                    **metrics,
                }
            )

            # Save qualitative match visualization at 30-degree rotation
            if sweep_name == "rotation" and angle == 30 and pair_id == test_cases[0][1]:
                fig_name = f"matches_{args.matcher}_{modality_case}_rot30.png"
                title = (
                    f"{args.matcher.upper()} | {modality_case} | rot=30 deg | "
                    f"matches={metrics['num_matches']}, inliers={metrics['num_inliers']}, "
                    f"err={metrics['corner_err_px']} px"
                )
                save_match_visualization(img0, img1_warped, pts0, pts1, title, figures_dir / fig_name)

    df = pd.DataFrame(rows)
    csv_path = results_dir / "metrics.csv"
    df.to_csv(csv_path, index=False)

    plot_rotation_stress_curve(df, figures_dir / f"{args.matcher}_rotation_stress.png")

    print("\n=== Benchmark Summary ===")
    print(
        df[
            [
                "modality_case",
                "sweep",
                "angle_deg",
                "scale",
                "blur_sigma",
                "num_matches",
                "num_inliers",
                "corner_err_px",
                "sr_10px",
                "latency_ms",
            ]
        ].to_string(index=False)
    )
    print(f"\n[OK] Metrics saved to: {csv_path}")
    print(f"[OK] Figures saved to: {figures_dir}")


if __name__ == "__main__":
    main()