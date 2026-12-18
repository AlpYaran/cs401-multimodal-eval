import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from evaluate import compute_corner_auc

MATCHER_ORDER = [
    "sift",
    "lightglue_superpoint",
    "eloftr",
    "matchanything_eloftr",
    "xoftr",
    "roma",
    "matchanything_roma",
]

LABELS = {
    "sift": "SIFT",
    "lightglue_superpoint": "LightGlue+SP",
    "eloftr": "EfficientLoFTR",
    "matchanything_eloftr": "MatchAnything-ELoFTR",
    "xoftr": "XoFTR",
    "roma": "RoMa",
    "matchanything_roma": "MatchAnything-RoMa",
}

COLORS = {
    "sift": "#7f7f7f",
    "lightglue_superpoint": "#ff7f0e",
    "eloftr": "#1f77b4",
    "matchanything_eloftr": "#17becf",
    "xoftr": "#9467bd",
    "roma": "#d62728",
    "matchanything_roma": "#2ca02c",
}


def summarize_block(df_sub: pd.DataFrame, matchers: list[str]) -> pd.DataFrame:
    rows = []
    for m in matchers:
        g = df_sub[df_sub["matcher"] == m]
        if g.empty:
            continue
        errs = g["corner_err_px"].to_numpy(dtype=np.float64)
        finite_errs = errs[np.isfinite(errs)]
        aucs = compute_corner_auc(errs)
        rows.append(
            {
                "Matcher": LABELS.get(m, m),
                "Runs": len(g),
                "Med. Err (px)": round(float(np.median(errs)), 2),
                "Mean Finite Err (px)": round(float(np.mean(finite_errs)), 2) if len(finite_errs) else float("inf"),
                "AUC@5": aucs["auc_5px"],
                "AUC@10": aucs["auc_10px"],
                "AUC@20": aucs["auc_20px"],
                "SR@5px (%)": round(float(g["sr_5px"].mean() * 100.0), 1),
                "SR@10px (%)": round(float(g["sr_10px"].mean() * 100.0), 1),
                "SR@20px (%)": round(float(g["sr_20px"].mean() * 100.0), 1),
                "Mean Inliers": round(float(g["num_inliers"].mean()), 1),
                "Inlier Ratio (%)": round(float(g["inlier_ratio"].mean() * 100.0), 1),
                "Med. Lat (ms)": round(float(g["latency_ms"].median()), 1),
                "Peak VRAM (MB)": round(float(g["peak_vram_mb"].max()), 0),
                "Failed (inf)": int(np.isinf(errs).sum()),
            }
        )
    return pd.DataFrame(rows)


def build_condition_pivot(df: pd.DataFrame, matchers: list[str], metric: str) -> pd.DataFrame:
    cond_order = list(dict.fromkeys(df["cond_id"].tolist()))
    rows = []
    for cid in cond_order:
        sub = df[df["cond_id"] == cid]
        row = {"Condition": cid, "Sweep": sub["sweep"].iloc[0], "Setting": sub["param_label"].iloc[0]}
        for m in matchers:
            g = sub[sub["matcher"] == m]
            if g.empty:
                row[LABELS.get(m, m)] = np.nan
            elif metric == "auc_10":
                row[LABELS.get(m, m)] = compute_corner_auc(g["corner_err_px"].to_numpy())["auc_10px"]
            elif metric == "med_err":
                val = float(np.median(g["corner_err_px"].to_numpy()))
                row[LABELS.get(m, m)] = round(val, 2) if np.isfinite(val) else float("inf")
            elif metric == "sr_10":
                row[LABELS.get(m, m)] = round(float(g["sr_10px"].mean() * 100.0), 1)
        rows.append(row)
    return pd.DataFrame(rows)


def plot_overall_and_pareto(df: pd.DataFrame, matchers: list[str], out_path: Path) -> None:
    id_df = df[df["cond_id"] == "identity"]
    auc_all = [compute_corner_auc(df[df["matcher"] == m]["corner_err_px"].to_numpy())["auc_10px"] for m in matchers]
    auc_id = [compute_corner_auc(id_df[id_df["matcher"] == m]["corner_err_px"].to_numpy())["auc_10px"] for m in matchers]
    lats = [float(df[df["matcher"] == m]["latency_ms"].median()) for m in matchers]
    names = [LABELS.get(m, m) for m in matchers]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=200)
    x = np.arange(len(matchers))
    w = 0.36

    b1 = axes[0].bar(x - w / 2, auc_id, width=w, label="Identity (0 deg, 1.0x)", color="#2ca02c")
    b2 = axes[0].bar(x + w / 2, auc_all, width=w, label="All 14 Conditions", color="#1f77b4")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)

    axes[0].set_title("Optical-SAR Homography Accuracy (AUC@10px)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=20, ha="right", fontsize=8.5)
    axes[0].set_ylabel("AUC@10px (%)")
    axes[0].set_ylim(0, max(max(auc_id + auc_all) * 1.18, 20))
    axes[0].grid(True, axis="y", linestyle="--", alpha=0.45)
    axes[0].legend()

    offsets = {
        "sift": (-8, 12, "right"),
        "lightglue_superpoint": (8, 8, "left"),
        "eloftr": (12, 22, "left"),
        "matchanything_eloftr": (8, 4, "left"),
        "xoftr": (8, 6, "left"),
        "roma": (8, 6, "left"),
        "matchanything_roma": (-8, 6, "right"),
    }

    for m, lat, score in zip(matchers, lats, auc_all):
        axes[1].scatter(lat, score, s=110, color=COLORS.get(m, "#333333"), edgecolors="black", zorder=3)
        dx, dy, ha = offsets.get(m, (6, 5, "left"))
        arrow = dict(arrowstyle="-", color="gray", lw=0.7) if m in ("sift", "eloftr") else None
        axes[1].annotate(
            LABELS.get(m, m),
            (lat, score),
            textcoords="offset points",
            xytext=(dx, dy),
            ha=ha,
            fontsize=8.5,
            arrowprops=arrow,
        )

    axes[1].set_xscale("log")
    axes[1].set_xlim(38, 3600)
    axes[1].set_ylim(-2.5, 42)
    axes[1].set_title("Accuracy vs. Speed Trade-off (All Conditions)")
    axes[1].set_xlabel("Median Inference Latency (ms / pair, log scale)")
    axes[1].set_ylabel("Overall AUC@10px (%)")
    axes[1].grid(True, which="both", linestyle="--", alpha=0.45)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_rotation_stress(df: pd.DataFrame, matchers: list[str], out_path: Path) -> None:
    rot_df = df[df["sweep"].isin(["identity", "rotation"])]
    angles = sorted(rot_df["angle_deg"].unique())
    if len(angles) < 2:
        return

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=200)
    for m in matchers:
        sub = rot_df[rot_df["matcher"] == m]
        aucs = []
        errs = []
        for ang in angles:
            g = sub[sub["angle_deg"] == ang]
            aucs.append(compute_corner_auc(g["corner_err_px"].to_numpy())["auc_10px"])
            med = float(np.median(g["corner_err_px"].to_numpy()))
            errs.append(min(150.0, 150.0 if not np.isfinite(med) else med))

        axes[0].plot(angles, aucs, marker="o", lw=2.0, color=COLORS.get(m), label=LABELS.get(m, m))
        axes[1].plot(angles, errs, marker="s", lw=2.0, color=COLORS.get(m), label=LABELS.get(m, m))

    axes[0].set_title("Rotation Stress: AUC@10px vs. Angle")
    axes[0].set_xlabel("Rotation Angle (deg)")
    axes[0].set_ylabel("AUC@10px (%)")
    axes[0].set_xticks(angles)
    axes[0].grid(True, linestyle="--", alpha=0.45)
    axes[0].legend(fontsize=8, framealpha=0.9)

    axes[1].axhline(10.0, color="red", linestyle=":", lw=1.2, label="10 px threshold")
    axes[1].set_title("Rotation Stress: Median Corner Error (capped at 150 px)")
    axes[1].set_xlabel("Rotation Angle (deg)")
    axes[1].set_ylabel("Median Corner Error (px)")
    axes[1].set_xticks(angles)
    axes[1].set_ylim(0, 158)
    axes[1].grid(True, linestyle="--", alpha=0.45)
    axes[1].legend(fontsize=8, framealpha=0.9)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_scale_and_perspective(df: pd.DataFrame, matchers: list[str], out_path: Path) -> None:
    scale_df = df[df["sweep"].isin(["identity", "scale"])]
    scales = sorted(scale_df["scale"].unique())

    persp_df = df[df["sweep"].isin(["identity", "perspective"])]
    shifts = sorted(persp_df["perspective_shift_px"].unique())

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=200)

    for m in matchers:
        s_vals = [
            compute_corner_auc(scale_df[(scale_df["matcher"] == m) & (scale_df["scale"] == sc)]["corner_err_px"].to_numpy())["auc_10px"]
            for sc in scales
        ]
        axes[0].plot(scales, s_vals, marker="o", lw=2.0, color=COLORS.get(m), label=LABELS.get(m, m))

    axes[0].set_title("Scale Stress: AUC@10px vs. Scale Factor")
    axes[0].set_xlabel("Scale Factor")
    axes[0].set_ylabel("AUC@10px (%)")
    axes[0].set_xticks(scales)
    axes[0].set_xticklabels([f"{s:.2f}x" for s in scales])
    axes[0].grid(True, linestyle="--", alpha=0.45)
    axes[0].legend(fontsize=8, framealpha=0.9)

    x_p = np.arange(len(shifts))
    w = 0.8 / max(len(matchers), 1)
    for idx, m in enumerate(matchers):
        p_vals = [
            compute_corner_auc(
                persp_df[(persp_df["matcher"] == m) & (persp_df["perspective_shift_px"] == sh)]["corner_err_px"].to_numpy()
            )["auc_10px"]
            for sh in shifts
        ]
        offset = (idx - (len(matchers) - 1) / 2.0) * w
        axes[1].bar(x_p + offset, p_vals, width=w, color=COLORS.get(m), label=LABELS.get(m, m))

    axes[1].set_title("4-Corner Perspective Stress: AUC@10px")
    axes[1].set_xticks(x_p)
    axes[1].set_xticklabels(["Identity (0 px)" if sh == 0 else f"+/-{int(sh)} px" for sh in shifts])
    axes[1].set_ylabel("AUC@10px (%)")
    axes[1].set_ylim(0, 62)
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.45)
    axes[1].legend(loc="upper center", ncol=3, fontsize=7.5, framealpha=0.9)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_degradations(df: pd.DataFrame, matchers: list[str], out_path: Path) -> None:
    deg_conds = ["identity"] + [c for c in dict.fromkeys(df[df["sweep"] == "degradation"]["cond_id"].tolist())]
    deg_labels = []
    for cid in deg_conds:
        sub = df[df["cond_id"] == cid]
        deg_labels.append("Identity" if cid == "identity" else str(sub["param_label"].iloc[0]))

    fig, ax = plt.subplots(figsize=(11.5, 4.8), dpi=200)
    x = np.arange(len(deg_conds))
    w = 0.8 / max(len(matchers), 1)

    for idx, m in enumerate(matchers):
        vals = [
            compute_corner_auc(df[(df["matcher"] == m) & (df["cond_id"] == cid)]["corner_err_px"].to_numpy())["auc_10px"]
            for cid in deg_conds
        ]
        offset = (idx - (len(matchers) - 1) / 2.0) * w
        ax.bar(x + offset, vals, width=w, color=COLORS.get(m), label=LABELS.get(m, m))

    ax.set_title("Radiometric & SAR Degradation Stress: AUC@10px")
    ax.set_xticks(x)
    ax.set_xticklabels(deg_labels)
    ax.set_ylabel("AUC@10px (%)")
    ax.set_ylim(0, 60)
    ax.grid(True, axis="y", linestyle="--", alpha=0.45)
    ax.legend(loc="upper center", ncol=4, fontsize=8, framealpha=0.9)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_error_cdf(df: pd.DataFrame, matchers: list[str], out_path: Path) -> None:
    thresholds = np.linspace(0.0, 50.0, 200)
    id_df = df[df["cond_id"] == "identity"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=200)
    for ax, sub, title in [
        (axes[0], id_df, "Cumulative Accuracy Curve (Identity Baseline)"),
        (axes[1], df, "Cumulative Accuracy Curve (All 14 Conditions)"),
    ]:
        for m in matchers:
            errs = sub[sub["matcher"] == m]["corner_err_px"].to_numpy(dtype=np.float64)
            cdf = [(errs < t).mean() * 100.0 for t in thresholds]
            ax.plot(thresholds, cdf, lw=2.0, color=COLORS.get(m), label=LABELS.get(m, m))
        ax.axvline(5.0, color="gray", linestyle=":", lw=1.0)
        ax.axvline(10.0, color="red", linestyle="--", lw=1.0)
        ax.axvline(20.0, color="gray", linestyle=":", lw=1.0)
        ax.set_title(title)
        ax.set_xlabel("Corner Reprojection Error Threshold (px)")
        ax.set_ylabel("Success Rate (%)")
        ax.set_xlim(0, 50)
        ax.set_ylim(0, 102)
        ax.grid(True, linestyle="--", alpha=0.45)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=4, fontsize=8, framealpha=0.9)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Optical-SAR benchmark results and generate report figures.")
    parser.add_argument("--metrics", type=str, default=str(ROOT_DIR / "results" / "metrics.csv"))
    parser.add_argument("--out-dir", type=str, default=str(ROOT_DIR / "results"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.metrics)
    present = [m for m in MATCHER_ORDER if m in df["matcher"].unique()]
    extra = [m for m in df["matcher"].unique() if m not in present]
    matchers = present + extra

    tbl_all = summarize_block(df, matchers)
    tbl_id = summarize_block(df[df["cond_id"] == "identity"], matchers)
    tbl_auc10 = build_condition_pivot(df, matchers, metric="auc_10")
    tbl_mederr = build_condition_pivot(df, matchers, metric="med_err")
    tbl_sr10 = build_condition_pivot(df, matchers, metric="sr_10")

    summary_md = out_dir / "summary_tables.md"
    with open(summary_md, "w", encoding="utf-8") as f:
        f.write("# Optical-SAR Zero-Shot Benchmark Summary\n\n")
        f.write(f"- **Pairs evaluated:** {df['pair_id'].nunique()}\n")
        f.write(f"- **Conditions:** {df['cond_id'].nunique()}\n")
        f.write(f"- **Models:** {', '.join(LABELS.get(m, m) for m in matchers)}\n\n")

        f.write("## 1. Overall Performance (All Conditions)\n\n")
        f.write(tbl_all.to_markdown(index=False) + "\n\n")

        f.write("## 2. Identity Baseline (Unperturbed Optical-SAR Pairs)\n\n")
        f.write(tbl_id.to_markdown(index=False) + "\n\n")

        f.write("## 3. Per-Condition AUC@10px (%)\n\n")
        f.write(tbl_auc10.to_markdown(index=False) + "\n\n")

        f.write("## 4. Per-Condition Median Corner Error (px)\n\n")
        f.write(tbl_mederr.to_markdown(index=False) + "\n\n")

        f.write("## 5. Per-Condition Success Rate SR@10px (%)\n\n")
        f.write(tbl_sr10.to_markdown(index=False) + "\n")

    tbl_all.to_csv(out_dir / "table_overall.csv", index=False)
    tbl_id.to_csv(out_dir / "table_identity.csv", index=False)
    tbl_auc10.to_csv(out_dir / "table_per_condition_auc10.csv", index=False)
    tbl_mederr.to_csv(out_dir / "table_per_condition_mederr.csv", index=False)

    plot_overall_and_pareto(df, matchers, fig_dir / "fig1_overall_accuracy_vs_latency.png")
    plot_rotation_stress(df, matchers, fig_dir / "fig2_rotation_stress.png")
    plot_scale_and_perspective(df, matchers, fig_dir / "fig3_scale_perspective_stress.png")
    plot_degradations(df, matchers, fig_dir / "fig4_radiometric_degradation.png")
    plot_error_cdf(df, matchers, fig_dir / "fig5_error_cdf.png")

    print(f"[OK] Summary tables saved to: {summary_md}")
    print(f"[OK] 5 report figures saved to: {fig_dir}")


if __name__ == "__main__":
    main()