# HAE-Net

Official implementation of **HAE-Net: A Hierarchy-Aware Enhanced Method for 3D Panoptic Segmentation in Orchard Scenes**.

![alt text](figure/method.jpg)

HAE-Net performs three related point-cloud segmentation tasks jointly:

- semantic segmentation of orchard components;
- instance segmentation of fruits and trunks; and
- tree-level instance segmentation that groups the components belonging to each tree.

The network extends a sparse 3D MinkUNet with Hierarchical Feature Enhancement (HFE), Cross-Decoder Attention Gating (CDAG), and Hierarchical Consistency Loss (HCL).

## Environment

The experiments were developed with the following environment:

- Ubuntu 18.04
- Python 3.9
- CUDA 11.3
- PyTorch 1.12.1
- PyTorch Lightning 1.9.0
- MinkowskiEngine

A CUDA-capable GPU is required by the current training and evaluation pipeline.

```bash
git clone https://github.com/PlantPhenotyping/HAE-Net.git
cd HAE-Net

conda create -n hae-net python=3.9
conda activate hae-net

pip install torch==1.12.1+cu113 \
  --extra-index-url https://download.pytorch.org/whl/cu113
pip install numpy==1.24.2 setuptools==60.0 ninja
pip install -U git+https://github.com/NVIDIA/MinkowskiEngine -v --no-deps
pip install pytorch-lightning==1.9.0 --no-deps
pip install -r requirements.txt
```

MinkowskiEngine must be compiled against a CUDA and compiler toolchain compatible with the installed PyTorch build. See the [MinkowskiEngine installation guide](https://github.com/NVIDIA/MinkowskiEngine#installation) if compilation fails.

## Dataset

Download the [HOPS dataset](https://www.ipb.uni-bonn.de/data/hops/index.html) and arrange it as follows:

```text
HOPS/
├── train/
│   └── TLS/
│       └── *.ply
├── val/
│   └── TLS/
│       └── *.ply
└── test/
    ├── TLS/
    ├── UAV/
    ├── UGV/
    └── SfM/
```

Labeled training and validation point clouds are expected to contain the following PLY attributes:

- `positions`: XYZ coordinates;
- `colors`: RGB features;
- `semantic`: semantic labels;
- `instance`: fruit/trunk instance labels;
- `semantic_h`: tree-level foreground labels; and
- `instance_h`: tree instance labels.

The public HOPS test point clouds do not include ground-truth labels. Use the validation split for quantitative evaluation. Set `data.path` in `config/hae_net.yaml` to the local HOPS directory, or override it from the command line during evaluation.

## Training

Train HAE-Net with the default configuration:

```bash
python train.py --config config/hae_net.yaml
```

Load pretrained weights while starting a new training run:

```bash
python train.py \
  --config config/hae_net.yaml \
  --weights /path/to/model.ckpt
```

Resume an interrupted run, including optimizer and scheduler state:

```bash
python train.py \
  --config config/hae_net.yaml \
  --checkpoint /path/to/last.ckpt
```

Useful command-line overrides include `--learning-rate`, `--max-epochs`, `--batch-size`, `--devices`, and `--seed`. Checkpoints and TensorBoard logs are written under `experiments/<experiment-id>/`.

## Evaluation

Evaluate a checkpoint on the labeled validation split:

```bash
python test.py \
  --config config/hae_net.yaml \
  --weights /path/to/model.ckpt \
  --data-path /path/to/HOPS \
  --split val \
  --sensor TLS
```
You can use our model weights for test which can be downloaded from [BaiduYun](https://pan.baidu.com/s/1Abzv3ZBhnidD7Ucr0YlW6A?pwd=3141).

Evaluation logs and metric files are written under `evaluations/<experiment-id>/`. The evaluation entry point requires a labeled split because all reported metrics depend on ground truth; it therefore rejects the public unlabeled test split.

## Repository structure

```text
HAE-Net/
├── config/hae_net.yaml     # Public training and evaluation configuration
├── datasets/               # HOPS loading and augmentation
├── models/                 # HAE-Net, HFE, CDAG, and sparse backbone
├── utils/                  # Losses, metrics, and training utilities
├── train.py                # Training entry point
├── test.py                 # Evaluation entry point
└── requirements.txt
```

## Acknowledgments

This implementation was developed from the official [HAPT3D](https://github.com/PRBonn/hapt3D) codebase, and we thank its authors for making their implementation available. We also gratefully acknowledge the open-source projects that support this work, particularly [PyTorch](https://pytorch.org/), [PyTorch Lightning](https://lightning.ai/docs/pytorch/), [MinkowskiEngine](https://github.com/NVIDIA/MinkowskiEngine), and [Open3D](https://www.open3d.org/).

## Citation

```latex
@article{ZHANG2026100273,
title = {HAE-Net: A Hierarchy-Aware Enhanced Method for 3D Panoptic Segmentation in Orchard Scenes},
journal = {Plant Phenomics},
pages = {100273},
year = {2026},
issn = {2643-6515},
doi = {https://doi.org/10.1016/j.plaphe.2026.100273},
}
```
