# CS 401 — Cross-Modality Image Matching Benchmark & Failure-Mode Analysis

This repository contains an independent empirical evaluation of feature matching methods (**SIFT**, **LightGlue+SuperPoint**, **EfficientLoFTR**, and **MatchAnything-ELoFTR**) on aligned Visible–Thermal (RGB–TIR) image pairs from the **MSRS** dataset.

## Scope & Motivation
Cross-modality feature matching suffers from severe appearance gaps between RGB and TIR sensors where classical detector-based methods degrade. This study evaluates accuracy, robustness under controlled geometric and photometric perturbations, inference latency, and GPU memory trade-offs.

## Evaluation Protocol
- **Models:**
  - Classical detector-based baseline: **SIFT** + Lowe ratio test (`0.75`)
  - Deep sparse matcher: **LightGlue+SuperPoint** (`ETH-CVG/lightglue_superpoint`)
  - Detector-free baseline: **EfficientLoFTR** (`zju-community/efficientloftr`)
  - Cross-modal fine-tuned matcher: **MatchAnything-ELoFTR** (`zju-community/matchanything_eloftr`)
- **Controlled Stress Tests:** Synthetic ground-truth homographies applied with `BORDER_REFLECT_101` and an eroded `valid_mask` (16 px border margin) to prevent artificial border artifacts from biasing RANSAC (`USAC_MAGSAC`, `3.0 px` threshold):
  - **Rotation:** $0^\circ, 15^\circ, 30^\circ, 45^\circ$
  - **Scale:** $0.85\times, 1.15\times$
  - **Blur:** Gaussian blur with $\sigma \in \{1.5, 3.0\}$
- **Metrics:** Tentative match count, RANSAC/MAGSAC inlier count, median corner reprojection error (px), `SR@10px`, mean inference latency (`ms/pair`), and peak GPU VRAM (`MB`).

## Repository Structure
- `configs/` — Experiment configuration (`stress_test.yaml`)
- `data/sample_pairs/` — Balanced Day/Night RGB–TIR subset sampled from MSRS (`prepare_msrs_subset.py`)
- `scripts/` — Homography stress-test generator (`stress_test.py`), RANSAC/MAGSAC evaluator (`evaluate.py`), Hugging Face inference wrapper (`matchanything_wrapper.py`), and benchmark runner (`run_benchmark.py`)
- `results/` — Per-pair benchmark log (`metrics.csv`) and comparison plots (`figures/`)
- `proposal_independent.md` — Independent study proposal and milestone plan

## Quick Start

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    python scripts/prepare_msrs_subset.py --msrs-dir "<path_to_MSRS_test>" --num-pairs 10
    python scripts/run_benchmark.py --matchers sift lightglue_superpoint eloftr matchanything_eloftr

## Benchmark Results (10 Real MSRS RGB-TIR Pairs)

| Matcher | Unperturbed (`0°`, `1.0x`) Median Err | `15°` Rot. Median Err | `0.85x` Scale Median Err | `Blur σ=1.5` Median Err | Avg. Latency (ms) | Peak VRAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `sift` | `433.0 px` | `432.4 px` | `369.4 px` | `418.6 px` | `~61 ms` | `0.0` (CPU) |
| `lightglue_superpoint` | **`19.7 px`** | **`44.2 px`** | **`28.1 px`** | **`17.0 px`** | `~50 ms` *(1st pair cold start)* | `668.7` |
| `eloftr` | `41.2 px` | `472.1 px` | `308.1 px` | `253.3 px` | `~88 ms` | `1036.5` |
| `matchanything_eloftr` | `30.6 px` | `422.8 px` | `32.2 px` | **`71.3 px`** | `~224 ms` | `2238.7` |

![Rotation Stress Comparison](results/figures/comparison_rotation_stress.png)

### Key Findings & Failure Modes
- **Cross-modality fine-tuning gain:** On real MSRS RGB-TIR pairs, `matchanything_eloftr` improves unperturbed median corner error over `eloftr` (`30.6 px` vs. `41.2 px`) and substantially reduces error under `Blur σ=1.5` (`71.3 px` vs. `253.3 px`) and `0.85x` scale (`32.2 px` vs. `308.1 px`).
- **In-plane rotation sensitivity:** Detector-free transformer matchers (`eloftr` and `matchanything_eloftr`) degrade sharply under in-plane rotations (`15°–45°`), whereas `lightglue_superpoint` maintains lower error up to `30°` (`55.0 px`) before dropping to ~8.5 matches at `45°`.
- **Heavy blur collapse:** At `Blur σ=3.0`, detector-free matchers lose most high-frequency correspondences (`median_err = inf` for `matchanything_eloftr`, `482.3 px` for `eloftr`).

## Current Status
- [x] Repository setup, YAML configuration, and independent proposal (`proposal_independent.md`)
- [x] Stress-test homography generator with border valid-mask filtering (`scripts/stress_test.py`) and MAGSAC evaluation (`scripts/evaluate.py`)
- [x] MSRS subset preparation script (`scripts/prepare_msrs_subset.py`) and multi-model GPU benchmark (`scripts/run_benchmark.py`)
- [ ] Add dense matcher (RoMa) / cross-modal transformer (XoFTR) comparison and IEEE report