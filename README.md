\# CS 401 — Cross-Modality Image Matching Benchmark \& Failure-Mode Analysis



This repository contains an independent empirical evaluation of detector-free cross-modality image matching models (\*\*MatchAnything-ELoFTR\*\*, \*\*MatchAnything-RoMa\*\*, and \*\*XoFTR / XoFTR++\*\*) on Visible–Thermal (RGB–TIR) image pairs.



\## Scope \& Motivation

Cross-modality feature matching suffers from severe appearance gaps where classical detector-based methods fail. This study provides a reproducible comparison across accuracy, robustness under geometric/photometric stress tests, and hardware efficiency.



\## Planned Evaluation Protocol

\- \*\*Models:\*\* MatchAnything (ELoFTR \& RoMa backbones), XoFTR / XoFTR++, and a detector-based baseline.

\- \*\*Controlled Stress Tests:\*\* Synthetic ground-truth homographies (rotations at 15°, 30°, 45°, scale shifts, Gaussian blur, and contrast reduction) applied to aligned RGB–TIR pairs.

\- \*\*Metrics:\*\*

&#x20; - Number of tentative matches \& RANSAC inlier ratio

&#x20; - Corner reprojection success rate (`SR@5px`, `SR@10px`)

&#x20; - Mean inference latency (`ms/pair`) \& peak GPU VRAM (`MB`)



\## Repository Structure

\- `configs/` — Experiment and stress-test configuration files

\- `data/sample\_pairs/` — Subset of aligned RGB–TIR evaluation pairs

\- `scripts/` — Inference wrappers, perturbation generator, and evaluation metrics

\- `results/` — Quantitative tables (`metrics.csv`) and visual comparisons (`figures/`)



\## Current Status

\- \[x] Repository setup and evaluation protocol design

\- \[ ] Environment \& MatchAnything-ELoFTR inference pipeline

\- \[ ] MatchAnything-RoMa \& XoFTR integration

\- \[ ] Controlled stress-test benchmark and error analysis report

