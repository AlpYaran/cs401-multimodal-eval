# CS 401 — Independent Study Proposal
**Title:** Empirical Benchmark and Failure-Mode Analysis of Detector-Free Cross-Modality Image Matchers (RGB–Thermal)

## 1. Objective & Independence
This document outlines a self-contained, independent evaluation study for CS 401. It is designed to be executed and evaluated entirely separately from my former teammates' completed deliverables, avoiding any disruption to their work while demonstrating technical mastery of multimodal feature matching.

## 2. Motivation
Detector-based methods (e.g., SIFT) rely on local intensity gradients and degrade severely across modalities such as Visible (RGB) and Thermal Infrared (TIR). Recent detector-free models—specifically **MatchAnything** (ELoFTR and RoMa backbones) and **XoFTR / XoFTR++**—address this appearance gap through large-scale cross-modality training and transformer-based coarse-to-fine matching. However, their relative robustness under controlled geometric/photometric degradations and their computational trade-offs remain critical for real-world deployment.

## 3. Experimental Protocol
Using aligned RGB–TIR image pairs (from public benchmarks such as LLVIP / MSRS / METU-VisTIR), controlled synthetic ground-truth homographies ($H_{gt}$) and photometric perturbations are applied to the target modality:

- **Geometric Stress Tests:** In-plane rotations ($0^\circ, 15^\circ, 30^\circ, 45^\circ$) and scale shifts ($0.85\times, 1.0\times, 1.15\times$).
- **Photometric Stress Tests:** Gaussian blur ($\sigma \in \{0.0, 1.5, 3.0\}$) simulating optical defocus / sensor noise.
- **Models Evaluated:**
  1. Classical detector-based baseline (**SIFT + Lowe Ratio Test**)
  2. **MatchAnything-ELoFTR** (semi-dense, efficiency-oriented)
  3. **MatchAnything-RoMa** (dense, accuracy-oriented)
  4. **XoFTR / XoFTR++** (cross-modal transformer matcher)
- **Quantitative Metrics:** Tentative match count, RANSAC inlier ratio, Mean Corner Reprojection Error (px), Success Rates (`SR@5px`, `SR@10px`), mean inference latency (`ms/pair`), and peak GPU VRAM (`MB`).

## 4. Current Progress (Implemented in Repository)
- [x] Reproducible repository structure and YAML-driven experiment configuration (`configs/stress_test.yaml`).
- [x] Ground-truth homography and perturbation generator (`scripts/stress_test.py`).
- [x] Unified RANSAC evaluation engine and SIFT baseline (`scripts/evaluate.py`).
- [x] End-to-end automated benchmark runner generating structured CSV metrics and diagnostic plots (`scripts/run_benchmark.py`).

## 5. Completion Plan (December 16–25)
- **Dec 16–17:** Finalize evaluation harness, verify baseline pipeline, and ingest 20–30 aligned RGB–TIR test pairs.
- **Dec 18–20:** Integrate MatchAnything (ELoFTR & RoMa) and XoFTR / XoFTR++ inference wrappers; log accuracy, latency, and VRAM across all stress conditions.
- **Dec 21–23:** Conduct quantitative and visual failure-mode analysis (checkerboard overlays, error curves, trade-off tables).
- **Dec 24–25:** Finalize reproducible GitHub repository and submit the independent technical report (IEEE format).