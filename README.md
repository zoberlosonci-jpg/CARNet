# CARNet

Code repository for **"CARNet: content-adaptive path routing and dual-context scale aggregation for RGB-D and RGB-T salient object detection"**.

## Status

This paper is currently under review at the *Journal of Electronic Imaging* (JEI). `carnet_modules.py` provides the pre-publication architecture skeleton for the framework and its core modules (`SACPR`, `DCPM`, and `SLCA`). Full candidate operators, training/evaluation scripts, and pretrained weights will be released after publication.

## Datasets

All experiments use publicly available benchmarks:
- RGB-D SOD: SIP, SSD, STERE, DUT-RGBD, NLPR, NJUD
- RGB-T SOD: VT5000, VT1000, VT821

## Main Results

- RGB-D SOD: best or tied-best in 16/24 dataset-metric evaluations across six benchmarks.
- RGB-T SOD: best or tied-best in 10/12 dataset-metric evaluations across three benchmarks.
- Efficiency: 39.8 FPS on a single NVIDIA GeForce RTX 3080 GPU with 128.25M parameters.

## Contact

Ziyang Hou (`houziyang2026@163.com`)
