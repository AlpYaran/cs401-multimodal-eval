# CS 401 — Deep Learning-Based Optical–SAR Image Matching for Remote Sensing

This repository contains a reproducible zero-shot evaluation prototype and benchmark comparing seven classical and deep learning-based image matchers on aligned **Optical (RGB)–SAR** remote sensing image pairs from the **OSdataset** (`512×512` official test split, 424 pairs).

## Models Evaluated
- **Classical:** `SIFT` + Lowe ratio test (`0.75`)
- **Learned Sparse:** `SuperPoint + LightGlue`
- **Detector-Free Transformer:** `EfficientLoFTR`, `MatchAnything-ELoFTR`, `XoFTR`
- **Dense:** `RoMa`, `MatchAnything-RoMa`

## Evaluation Protocol
- **Dataset:** 424 co-registered Optical–SAR test pairs (`512×512`) from OSdataset (training/validation splits kept untouched for CS 402).
- **14 Controlled Stress Conditions (5,936 runs/matcher):**
  - **Identity:** `0°`, `1.0x`
  - **Rotation:** `15°`, `30°`, `45°`, `90°`
  - **Scale:** `0.75x`, `0.85x`, `1.15x`, `1.30x`
  - **Perspective:** 4-corner random homography jitter (`±24 px`, `±48 px`)
  - **Radiometric & SAR Degradation:** Gaussian blur (`σ=2.0`), multiplicative SAR speckle (`L=4`), gamma contrast shift (`γ=1.6`)
- **Metrics:** Median/mean finite corner reprojection error (`px`), `AUC@5/10/20px`, `SR@5/10/20px`, `USAC_MAGSAC` inlier count & ratio, median latency (`ms/pair`), peak GPU VRAM (`MB`), and failed homographies (`inf`).

## Quick Start

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    python scripts/run_benchmark.py --resume
    python scripts/analyze_results.py

## Overall Benchmark Results (424 Pairs × 14 Conditions = 5,936 Runs/Matcher)

| Matcher | Med. Err (px) | AUC@10 (%) | SR@10 (%) | SR@20 (%) | Identity SR@10 (%) | Med. Lat (ms) | Peak VRAM (MB) | Failed (`inf`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SIFT | 889.58 | 0.00 | 0.0 | 0.0 | 0.0 | 76.8 | 0 | 2548 |
| EfficientLoFTR | 388.91 | 0.56 | 1.1 | 2.8 | 4.7 | 85.8 | 986 | 1 |
| MatchAnything-ELoFTR | 151.45 | 2.52 | 6.2 | 12.7 | 16.5 | 208.9 | 2126 | 5 |
| LightGlue+SP | 379.79 | 6.93 | 15.9 | 23.2 | 27.6 | **51.3** | **669** | 1241 |
| RoMa | 333.64 | 7.83 | 16.1 | 21.9 | 22.4 | 1160.5 | 4367 | 3 |
| XoFTR | 26.15 | 18.83 | 37.7 | 47.1 | 62.0 | 70.8 | 1462 | 220 |
| **MatchAnything-RoMa** | **5.78** | **36.91** | **71.6** | **88.8** | **84.2** | 2384.4 | 4393 | **0** |

*(Full per-condition tables are in [`results/summary_tables.md`](results/summary_tables.md).)*

## Visual Comparisons

![Overall Accuracy vs Latency](results/figures/fig1_overall_accuracy_vs_latency.png)
![Rotation Stress](results/figures/fig2_rotation_stress.png)
![Scale and Perspective Stress](results/figures/fig3_scale_perspective_stress.png)
![Radiometric and SAR Degradation](results/figures/fig4_radiometric_degradation.png)
![Cumulative Accuracy Curve](results/figures/fig5_error_cdf.png)

## Key Findings
- **Cross-modal dense pretraining dominates:** `MatchAnything-RoMa` achieves `71.6%` overall `SR@10` (`84.2%` on identity) with **0 failed homographies** and is the only model resilient to large rotations (`59.7%` at `45°`, `73.6%` at `90°`).
- **Accuracy vs. speed trade-off:** `XoFTR` offers the best lightweight balance (`70.8 ms/pair`, `62.0%` identity `SR@10`), running ~34× faster than `MatchAnything-RoMa` (`2384.4 ms/pair`).
- **Despeckling & scale limits:** Moderate blur (`σ=2.0`) and gamma adjustment (`γ=1.6`) suppress SAR speckle and improve accuracy across multiple models, while strong upscaling (`1.30x`) remains challenging for all matchers.