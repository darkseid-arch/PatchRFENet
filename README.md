# RFENet: Robust Feature Extraction

Official PyTorch implementation of **RFENet** for aerial image semantic segmentation against adversarial patch attacks.

> Zhen Wang, Buhong Wang, Chuanlei Zhang and Yaohui Liu. **Defense against Adversarial Patch Attacks for Aerial Image Semantic Segmentation by Robust Feature Extraction**. Remote Sensing, 15(6), 1690, 2023.

[Overview](#overview) | [Demo](#interactive-demo) | [Method](#method) | [Installation](#installation) | [Data Preparation](#data-preparation) | [Training](#training) | [Evaluation](#evaluation) | [Inference](#inference) | [Repository Structure](#repository-structure) | [Validation](#validation) | [Reported Results](#reported-results) | [Citation](#citation) | [License](#license)

## Overview

RFENet enhances robust local, structural, frequency and global features for aerial semantic segmentation.

### Interactive demo

Run a synthetic demonstration without datasets or pretrained weights:

```bash
python demo.py
```

Open `outputs/demo/index.html` for interactive controls. See [DEMO.md](DEMO.md) for installation, configuration and output details. A ready-made [offline report](demo.html) can be downloaded and opened locally.

![RFENet synthetic demo preview](demo_preview.png)

This example runs the repository model with synthetic demo settings; it does not report real-data accuracy or robustness.

## Method

1. **Memory**: full spatial self-attention and the N×N relation matrix are quadratic in the number of spatial nodes. SSEM computes spatial attention on a downsampled map (`model.ssem_max_side`) and GCEM uses a fixed relation grid (`model.gcem_size`, default 32×32), then upsamples the attention. Increasing these values increases spatial attention resolution and memory use.
2. **BFPM**: the Gabor bank uses learnable orientation/scale parameters, with a 1×1 fusion over all orientation/scale responses. `gabor_orientations`/`gabor_scales` can be passed in the config.
3. **Attacks**: all six attacks share the paper's paste-and-optimise protocol; IAP is a GAN-free colour-consistency variant, Patch-Wise updates pixel blocks, DiAP uses sign-momentum, and ImageNet-Patch uses a natural image (optionally `--image-path`). These attack variants and their configuration are included for controlled robustness experiments.
4. **Numbers**: the paper trains for 2000 epochs and repeats each experiment 20 times on a GTX 3090. This repository provides the training/evaluation pipeline; exact table values depend on your splits, preprocessing and hardware.

### Configuration

- `model.output_stride`: `8` (default) or `16`, controls ResNet dilation.
- `model.pretrained`: set `true` or pass `--pretrained` to initialise the ResNet backbone with ImageNet weights.
- `loss.ce_weight`: `0` gives exactly `L = α·Dice + β·Boundary` from Eq. (20). The default `1` adds cross-entropy for more stable optimisation; set it to `0` if you want the paper's loss verbatim.
- `data.eval_size`: images are resized to this resolution before evaluation. Patch size is defined in the same resolution.

## GPU training and validation

See [GPU.md](GPU.md) for CUDA wheel installation, device diagnostics, dataset requirements, smaller-batch starting profiles, training/validation commands and memory troubleshooting. The shared entry points are `python gpu.py doctor`, `python gpu.py train ...` and `python gpu.py validate ...`. This GPU update was statically reviewed; no local model training or GPU execution was performed.

## Installation

```bash
git clone https://github.com/darkseid-arch/PatchRFENet.git
cd PatchRFENet
python -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

The maintained GPU entry points target Python 3.10+ and PyTorch 2.4+. See GPU.md for the explicit software profile and validation status.

## Data Preparation

The loaders expect this directory structure (image and mask share the same file stem):

```text
<data.root>/
├── images/
│   ├── train/  0001.jpg ...
│   ├── val/    0001.jpg ...
│   └── test/   0001.jpg ...
└── masks/
    ├── train/  0001.png ...
    ├── val/    0001.png ...
    └── test/   0001.png ...
```

- RGB masks require an explicit `data.palette` list of `{rgb: [R,G,B], id: class_id}` entries; `rfenet/data.py` rejects unknown colors. No implicit dataset palette or luminance conversion is assumed.
- If masks already contain class indices, set `data.palette: null`.
- `ignore_index` (default `255`) pixels are excluded from the loss and metrics.
- Alternatively, `data.list_file` can point to a `.txt` file of image paths relative to `data.root` (one per line); the mask path is derived by replacing the `images` folder with `masks`.

## Training

Edit `data.root` in one of the YAML configs, then:

```bash
python scripts/train.py --config configs/uavid.yaml --data-root /data/UAVid
```

The script saves `runs/uavid/last.pth`, `runs/uavid/best.pth` and `train_log.csv`.

## Evaluation

Clean test set and two patch attacks:

```bash
python scripts/evaluate.py \
  --config configs/uavid.yaml \
  --checkpoint runs/uavid/best.pth \
  --split test \
  --attacks lavan qr_patch \
  --patch-size 64 64 --patch-steps 200
```

Available attack names: `lavan`, `qr_patch` (`qr`), `iap`, `patchwise`, `diap`, `imagenet_patch` (`imagenet`). Add `--targeted --target-class N` for a targeted attack. Results and visualised patches are written to `runs/uavid/eval/`.



### Patch generation



```bash
python scripts/generate_patch.py --config configs/uavid.yaml \
  --checkpoint runs/uavid/best.pth --attack lavan --out patches
```

## Inference

Use the clean evaluation mode in `scripts/evaluate.py` to obtain semantic segmentation predictions on the configured split.

## Repository Structure

```text
PatchRFENet/
├── configs/                  # UAVid / Semantic Drone / AeroScapes configs
├── rfenet/
│   ├── attacks/              # adversarial patch generation & application
│   ├── data.py               # explicit mask palettes and synchronized transforms
│   ├── models/               # LRFM, SSEM, BFPM, GCEM, ASPP, RFENet
│   └── utils/                # losses, metrics, config/seed helpers
├── scripts/
│   ├── train.py              # train on clean aerial images
│   ├── evaluate.py           # clean + patch-attack evaluation
│   └── generate_patch.py     # generate/ save patches only
├── tests/test_smoke.py       # CPU smoke tests
├── requirements.txt
├── LICENSE
└── CITATION.cff
```

## Validation

```bash
python -m unittest discover -s tests -v
```

## Reported Results

No new benchmark experiments were run for this documentation update. See the paper for reported experimental results.

## Citation

```bibtex
@article{wang2023defense,
  title   = {Defense against Adversarial Patch Attacks for Aerial Image Semantic Segmentation by Robust Feature Extraction},
  author  = {Wang, Zhen and Wang, Buhong and Zhang, Chuanlei and Liu, Yaohui},
  journal = {Remote Sensing},
  volume  = {15},
  number  = {6},
  pages   = {1690},
  year    = {2023},
  doi     = {10.3390/rs15061690}
}
```

## License

Code: [MIT](LICENSE). Paper: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
