import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

METRICS_PATH = "results/metrics.csv"
FIG_DIR = "results/figures"
SUMMARY_MD_PATH = "results/summary_tables.md"

os.makedirs(FIG_DIR, exist_ok=True)

df = pd.read_csv(METRICS_PATH)
df["scene_type"] = df["pair_id"].str[-1].map({"D": "Day", "N": "Night"})
df["sr_25px"] = df["corner_err_px"] < 25.0
df["sr_50px"] = df["corner_err_px"] < 50.0
df["is_inf"] = np.isinf(df["corner_err_px"])

MATCHER_ORDER = ["sift", "lightglue_superpoint", "eloftr", "matchanything_eloftr"]
LABELS = {
    "sift": "SIFT",
    "lightglue_superpoint": "LightGlue+SP",
    "eloftr": "EfficientLoFTR",
    "matchanything_eloftr": "MatchAnything-ELoFTR",
}
COLORS = {
    "sift": "#d62728",
    "lightglue_superpoint": "#ff7f0e",
    "eloftr": "#1f77b4",
    "matchanything_eloftr": "#2ca02c",
}

unp = df[
    (df["sweep"] == "rotation")
    & (df["angle_deg"] == 0.0)
    & (df["scale"] == 1.0)
    & (df["blur_sigma"] == 0.0)
].copy()


def summarize(sub_df):
    rows = []
    for m in MATCHER_ORDER:
        g = sub_df[sub_df["matcher"] == m]
        rows.append({
            "Matcher": LABELS[m],
            "Runs": len(g),
            "Med. Latency (ms)": round(g["latency_ms"].median(), 1),
            "Mean Inliers": round(g["num_inliers"].mean(), 1),
            "Mean Inlier Ratio": f"{g['inlier_ratio'].mean()*100:.1f}%",
            "Med. Corner Err (px)": round(g["corner_err_px"].median(), 1),
            "Failed (inf)": int(g["is_inf"].sum()),
            "SR@10px": f"{g['sr_10px'].mean()*100:.1f}%",
            "SR@25px": f"{g['sr_25px'].mean()*100:.1f}%",
            "SR@50px": f"{g['sr_50px'].mean()*100:.1f}%",
        })
    return pd.DataFrame(rows)


tbl_all = summarize(df)
tbl_unp = summarize(unp)
tbl_day_night = (
    unp.pivot_table(
        index="matcher", columns="scene_type", values="corner_err_px", aggfunc="median"
    )
    .reindex(MATCHER_ORDER)
    .rename(index=LABELS)
    .round(1)
    .reset_index()
    .rename(columns={"matcher": "Matcher", "Day": "Day Med. Err (px)", "Night": "Night Med. Err (px)"})
)

with open(SUMMARY_MD_PATH, "w", encoding="utf-8") as f:
    f.write("# Benchmark Summary Tables\n\n")
    f.write("## 1. Overall Performance (All 8 Conditions, 80 Runs / Matcher)\n\n")
    f.write(tbl_all.to_markdown(index=False) + "\n\n")
    f.write("## 2. Unperturbed RGB-TIR Pairs (0 deg, 1.0x, blur=0; 10 Pairs)\n\n")
    f.write(tbl_unp.to_markdown(index=False) + "\n\n")
    f.write("## 3. Day vs. Night Breakdown (Unperturbed, 5 Day / 5 Night)\n\n")
    f.write(tbl_day_night.to_markdown(index=False) + "\n")

print(f"Saved tables to {SUMMARY_MD_PATH}")

# --- Figure 1: Rotation Stress (Updated) ---
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=200)
rot = df[df["sweep"] == "rotation"]
angles = sorted(rot["angle_deg"].unique())

for m in MATCHER_ORDER:
    g = rot[rot["matcher"] == m].groupby("angle_deg")
    ir = g["inlier_ratio"].mean().reindex(angles)
    err = g["corner_err_px"].median().reindex(angles)
    err_capped = err.replace(np.inf, 150.0).clip(upper=150.0)

    axes[0].plot(angles, ir, marker="o", lw=2, color=COLORS[m], label=LABELS[m])
    axes[1].plot(angles, err_capped, marker="s", lw=2, color=COLORS[m], label=LABELS[m])

axes[0].set_title("Mean RANSAC Inlier Ratio vs. Rotation")
axes[0].set_xlabel("Rotation Angle (deg)")
axes[0].set_ylabel("Inlier Ratio")
axes[0].set_ylim(-0.02, 1.02)
axes[0].grid(True, linestyle="--", alpha=0.5)
axes[0].legend()

axes[1].axhline(10, color="red", linestyle=":", lw=1.2, label="10 px threshold")
axes[1].axhline(25, color="gray", linestyle="--", lw=1.0, label="25 px threshold")
axes[1].set_title("Median Corner Error vs. Rotation (capped at 150 px; inf=150)")
axes[1].set_xlabel("Rotation Angle (deg)")
axes[1].set_ylabel("Median Corner Error (px)")
axes[1].set_ylim(0, 158)
axes[1].grid(True, linestyle="--", alpha=0.5)
axes[1].legend(fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "comparison_rotation_stress.png"))
plt.close()

# --- Figure 2: Scale & Blur Stress ---
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=200)
scale_conds = [(0.85, "0.85x"), (1.0, "1.0x"), (1.15, "1.15x")]
blur_conds = [(0.0, "σ=0.0"), (1.5, "σ=1.5"), (3.0, "σ=3.0")]

x_s = np.arange(len(scale_conds))
x_b = np.arange(len(blur_conds))
w = 0.19

for idx, m in enumerate(MATCHER_ORDER):
    s_vals = []
    for sc, _ in scale_conds:
        sub = unp if sc == 1.0 else df[(df["sweep"] == "scale") & (df["scale"] == sc)]
        val = sub[sub["matcher"] == m]["corner_err_px"].median()
        s_vals.append(min(150.0, 150.0 if np.isinf(val) else val))

    b_vals = []
    for bl, _ in blur_conds:
        sub = unp if bl == 0.0 else df[(df["sweep"] == "blur") & (df["blur_sigma"] == bl)]
        val = sub[sub["matcher"] == m]["corner_err_px"].median()
        b_vals.append(min(150.0, 150.0 if np.isinf(val) else val))

    offset = (idx - 1.5) * w
    axes[0].bar(x_s + offset, s_vals, width=w, color=COLORS[m], label=LABELS[m])
    axes[1].bar(x_b + offset, b_vals, width=w, color=COLORS[m], label=LABELS[m])

axes[0].set_title("Median Corner Error vs. Scale (capped at 150 px)")
axes[0].set_xticks(x_s)
axes[0].set_xticklabels([lbl for _, lbl in scale_conds])
axes[0].set_ylabel("Median Corner Error (px)")
axes[0].set_ylim(0, 160)
axes[0].grid(True, axis="y", linestyle="--", alpha=0.5)
axes[0].legend(fontsize=8)

axes[1].set_title("Median Corner Error vs. Gaussian Blur (capped at 150 px)")
axes[1].set_xticks(x_b)
axes[1].set_xticklabels([lbl for _, lbl in blur_conds])
axes[1].set_ylabel("Median Corner Error (px)")
axes[1].set_ylim(0, 160)
axes[1].grid(True, axis="y", linestyle="--", alpha=0.5)
axes[1].legend(fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "comparison_scale_blur_stress.png"))
plt.close()

# --- Figure 3: Day vs. Night & Multi-Threshold SR ---
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=200)
x_m = np.arange(len(MATCHER_ORDER))
w2 = 0.35

day_errs = [min(150.0, unp[(unp["matcher"] == m) & (unp["scene_type"] == "Day")]["corner_err_px"].median()) for m in MATCHER_ORDER]
night_errs = [min(150.0, unp[(unp["matcher"] == m) & (unp["scene_type"] == "Night")]["corner_err_px"].median()) for m in MATCHER_ORDER]

axes[0].bar(x_m - w2/2, day_errs, width=w2, label="Day (5 pairs)", color="#4c78a8")
axes[0].bar(x_m + w2/2, night_errs, width=w2, label="Night (5 pairs)", color="#f58518")
axes[0].set_title("Unperturbed Median Corner Error: Day vs. Night (capped at 150 px)")
axes[0].set_xticks(x_m)
axes[0].set_xticklabels([LABELS[m] for m in MATCHER_ORDER], rotation=12)
axes[0].set_ylabel("Median Corner Error (px)")
axes[0].set_ylim(0, 160)
axes[0].grid(True, axis="y", linestyle="--", alpha=0.5)
axes[0].legend()

sr10 = [unp[unp["matcher"] == m]["sr_10px"].mean() * 100 for m in MATCHER_ORDER]
sr25 = [unp[unp["matcher"] == m]["sr_25px"].mean() * 100 for m in MATCHER_ORDER]
sr50 = [unp[unp["matcher"] == m]["sr_50px"].mean() * 100 for m in MATCHER_ORDER]
w3 = 0.25

axes[1].bar(x_m - w3, sr10, width=w3, label="SR@10px", color="#e45756")
axes[1].bar(x_m, sr25, width=w3, label="SR@25px", color="#72b7b2")
axes[1].bar(x_m + w3, sr50, width=w3, label="SR@50px", color="#54a24b")
axes[1].set_title("Unperturbed Success Rate Across Pixel Thresholds")
axes[1].set_xticks(x_m)
axes[1].set_xticklabels([LABELS[m] for m in MATCHER_ORDER], rotation=12)
axes[1].set_ylabel("Success Rate (%)")
axes[1].set_ylim(0, 100)
axes[1].grid(True, axis="y", linestyle="--", alpha=0.5)
axes[1].legend()

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "comparison_day_night.png"))
plt.close()

print("Saved all 3 figures to", FIG_DIR)