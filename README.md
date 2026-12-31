# CARNet

Official repository for **"CARNet: content-adaptive path routing and dual-context scale aggregation for RGB-D and RGB-T salient object detection"**.

## Overview

CARNet is a unified content-adaptive framework for RGB-D and RGB-T salient object detection (SOD). It extends adaptivity from static feature weighting to three synergistic dimensions:
- **Spatially Adaptive Cross-Modal Path Routing (SACPR):** Constructs an eight-path heterogeneous candidate bank and performs content-conditioned, position-wise soft routing to handle locally unreliable depth or thermal cues.
- **Dual-Context Prototype Modeling (DCPM):** Integrates global channel-context relationships with compact region-level spatial prototypes to model cross-level dependencies.
- **Scale-Selective Large-Kernel Context Aggregation (SLCA):** Couples multi-scale large-kernel convolutions with channel-wise scale selection to adapt receptive fields during progressive decoding.

## Status

This manuscript is currently under review at the *Journal of Electronic Imaging* (JEI). A simplified PyTorch reference implementation of the three core modules (`SACPR`, `DCPM`, and `SLCA`) is provided in `carnet_modules.py`. The full training/evaluation pipeline and pretrained weights will be released publicly upon acceptance and publication.

## Datasets

All experiments are conducted on publicly available benchmarks:
- **RGB-D SOD:** SIP, SSD, STERE, DUT-RGBD, NLPR, NJUD
- **RGB-T SOD:** VT5000, VT1000, VT821

## Main Results

- **RGB-D SOD:** Best or tied-best performance in 16/24 dataset-metric evaluations across six benchmarks.
- **RGB-T SOD:** Best or tied-best performance in 10/12 dataset-metric evaluations across three benchmarks.
- **Efficiency:** 39.8 FPS on a single NVIDIA GeForce RTX 3080 GPU (128.25 M parameters, ~71.7% fewer than LAFB with the same Res2Net-50 backbone).

## Contact

For questions, please contact the corresponding author: **Ziyang Hou** (`houziyang2026@163.com`).
