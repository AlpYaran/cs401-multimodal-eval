# CS 401 — Cross-Modality Image Matching Benchmark & Failure-Mode Analysis

This repository contains an independent empirical evaluation of feature matching methods (**SIFT**, **LightGlue+SuperPoint**, **EfficientLoFTR**, and **MatchAnything-ELoFTR**) on aligned Visible–Thermal (RGB–TIR) image pairs from the **MSRS** dataset.

## Scope & Motivation
Cross-modality feature matching suffers from severe appearance gaps between RGB and TIR sensors where classical detector-based methods degrade. This study evaluates accuracy, robustness under controlled geometric and photometric perturbations, Day vs. Night performance, inference latency, and GPU memory trade-offs.

## Evaluation Protocol
- **Models:**
  - Classical detector-based baseline: **SIFT** + Lowe ratio test (`0.75`)
  - Deep sparse matcher: **LightGlue+SuperPoint** (`ETH-CVG/lightglue_superpoint`)
  - Detector-free baseline: **EfficientLoFTR** (`zju-community/efficientloftr`)
  - Cross-modal fine-tuned matcher: **MatchAnything-ELoFTR** (`zju-community/matchanything_eloftr`)
- **Controlled Stress Tests:** Synthetic ground-truth homographies applied with `BORDER_REFLECT_101` and an eroded `valid_mask` (16 px border margin) to prevent artificial border artifacts from biasing RANSAC (`USAC_MAGSAC`, `3.0 px` threshold):
  - **Rotation:** 0°, 15°, 30°, 45°
  - **Scale:** 0.85x, 1.15x
  - **Blur:** Gaussian blur with σ ∈ {1.5, 3.0}
- **Metrics:** Tentative match count, RANSAC/MAGSAC inlier count & ratio, median corner reprojection error (px), failed homography count (`inf`), multi-threshold success rates (`SR@10px`, `SR@25px`, `SR@50px`), median inference latency (`ms/pair`), and peak GPU VRAM (`MB`).

## Repository Structure
- `configs/` — Experiment configuration (`stress_test.yaml`)
- `data/sample_pairs/` — Balanced Day/Night RGB–TIR subset (5 Day, 5 Night) sampled from MSRS (`prepare_msrs_subset.py`)
- `scripts/` — Homography stress-test generator (`stress_test.py`), RANSAC/MAGSAC evaluator (`evaluate.py`), Hugging Face inference wrapper (`matchanything_wrapper.py`), benchmark runner (`run_benchmark.py`), and summary/figure generator (`analyze_results.py`)
- `results/` — Per-pair benchmark log (`metrics.csv`), auto-generated summary tables (`summary_tables.md`), and comparison plots (`figures/`)
- `proposal_independent.md` — Independent study proposal and milestone plan

## Quick Start

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    python scripts/prepare_msrs_subset.py --msrs-dir "<path_to_MSRS_test>" --num-pairs 10
    python scripts/run_benchmark.py --matchers sift lightglue_superpoint eloftr matchanything_eloftr
    python scripts/analyze_results.py

## Benchmark Results (10 Real MSRS RGB–TIR Pairs, 320 Runs Total)

### 1. Stress-Test & Efficiency Summary

| Matcher | Unperturbed (`0°`, `1.0x`) Med. Err | `15°` Rot. Med. Err | `0.85x` Scale Med. Err | `Blur σ=1.5` Med. Err | Med. Latency (ms)* | Peak VRAM (MB) | Failed (`inf` / 80) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `sift` | `433.0 px` | `432.4 px` | `369.4 px` | `418.6 px` | `61.6 ms` | `0.0` (CPU) | `11` |
| `lightglue_superpoint` | **`19.7 px`** | **`44.2 px`** | **`28.1 px`** | **`17.0 px`** | **`52.5 ms`** | `668.7` | `14` |
| `eloftr` | `41.2 px` | `472.1 px` | `308.1 px` | `253.3 px` | `87.0 ms` | `1036.5` | **`0`** |
| `matchanything_eloftr` | `30.6 px` | `422.8 px` | `32.2 px` | `71.3 px` | `223.7 ms` | `2238.7` | `9` |

*\*Median latency is reported to exclude first-pair GPU cold-start warmup overhead (e.g., `lightglue_superpoint` 1st run: `1093.6 ms` vs. `52.5 ms` median).*

### 2. Multi-Threshold Success Rate & Day vs. Night Breakdown (Unperturbed, 5 Day / 5 Night)

| Matcher | Day Med. Err (px) | Night Med. Err (px) | SR@10px | SR@25px | SR@50px | Overall SR@50px (80 runs) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `sift` | `440.4` | `425.6` | `0.0%` | `0.0%` | `0.0%` | `0.0%` |
| `lightglue_superpoint` | `15.3` | `70.2` | `10.0%` | **`60.0%`** | `60.0%` | **`53.8%`** |
| `eloftr` | **`8.0`** | `97.1` | **`40.0%`** | `50.0%` | `50.0%` | `21.2%` |
| `matchanything_eloftr` | `38.9` | **`23.2`** | `10.0%` | `50.0%` | **`70.0%`** | `25.0%` |

*(Full auto-generated tables are available in [`results/summary_tables.md`](results/summary_tables.md).)*

### Visual Comparisons

![Rotation Stress Comparison](results/figures/comparison_rotation_stress.png)
![Scale and Blur Stress Comparison](results/figures/comparison_scale_blur_stress.png)
![Day vs Night and Multi-Threshold SR](results/figures/comparison_day_night.png)

### Key Findings & Failure Modes
- **Nighttime cross-modal advantage:** While `eloftr` (`8.0 px`) and `lightglue_superpoint` (`15.3 px`) lead in daytime scenes, **`matchanything_eloftr` achieves the lowest error in low-light nighttime scenes (`23.2 px` vs. `70.2 px` and `97.1 px`)**, demonstrating the benefit of cross-modal pretraining when RGB texture degrades.
- **Cross-modality fine-tuning gain:** On real MSRS RGB–TIR pairs, `matchanything_eloftr` improves unperturbed median corner error over `eloftr` (`30.6 px` vs. `41.2 px`), doubles mean inlier ratio (`20.8%` vs. `9.8%`), and substantially reduces error under `Blur σ=1.5` (`71.3 px` vs. `253.3 px`) and `0.85x` scale (`32.2 px` vs. `308.1 px`).
- **In-plane rotation sensitivity:** Detector-free transformer matchers (`eloftr` and `matchanything_eloftr`) degrade sharply under in-plane rotations (`15°–45°`), whereas `lightglue_superpoint` maintains lower error up to `30°` (`55.0 px`) before dropping to ~8.5 matches at `45°`.
- **Heavy blur collapse & threshold strictness:** At `Blur σ=3.0`, detector-free matchers lose most high-frequency correspondences (`median_err = inf` for `matchanything_eloftr`, `482.3 px` for `eloftr`). Across real RGB–TIR scenes, standard `5 px` / `10 px` thresholds are overly strict; pairing median corner error with `SR@25px` and `SR@50px` reveals the true utility gap over `sift` (`0%` across all thresholds).

## Current Status
- [x] Repository setup, YAML configuration, and independent proposal (`proposal_independent.md`)
- [x] Stress-test homography generator with border valid-mask filtering (`scripts/stress_test.py`) and MAGSAC evaluation (`scripts/evaluate.py`)
- [x] MSRS subset preparation script (`scripts/prepare_msrs_subset.py`) and multi-model GPU benchmark (`scripts/run_benchmark.py`)
- [x] Day/Night breakdown, multi-threshold (`SR@25px` / `SR@50px`) analysis, and full stress-test figures (`scripts/analyze_results.py`)
- [ ] Add dense matcher (RoMa) / cross-modal transformer (XoFTR) comparison and IEEE report