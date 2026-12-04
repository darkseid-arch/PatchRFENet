# RFENet — Defense against Adversarial Patch Attacks for Aerial Image Semantic Segmentation

PyTorch implementation of **RFENet**, a robust feature extraction network for UAV aerial image semantic segmentation under adversarial patch attacks.

> Paper: Zhen Wang, Buhong Wang, Chuanlei Zhang, Yaohui Liu. *Defense against Adversarial Patch Attacks for Aerial Image Semantic Segmentation by Robust Feature Extraction*. **Remote Sensing**, 2023, 15, 1690. <https://doi.org/10.3390/rs15061690>

## Repository layout

```text
RFENet-Aerial-Patch-Defense/
├── configs/                  # UAVid / Semantic Drone / AeroScapes configs
├── rfenet/
│   ├── attacks/              # adversarial patch generation & application
│   ├── data/                 # dataset, palettes, synchronized transforms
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

## Installation

```bash
git clone https://github.com/<your-name>/<your-repo>.git
cd <your-repo>
python -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Tested with Python 3.7 / PyTorch 1.10 / torchvision 0.11. PyTorch 1.13–2.x should also work.

## Data preparation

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

- Colour masks are converted with `data.name`'s palette in `rfenet/data/datasets_info.py`. Override `data.palette` in a YAML config if your colours differ.
- If masks already contain class indices, set `data.palette: null`.
- `ignore_index` (default `255`) pixels are excluded from the loss and metrics.
- Alternatively, `data.list_file` can point to a `.txt` file of image paths relative to `data.root` (one per line); the mask path is derived by replacing the `images` folder with `masks`.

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

Generate one patch without evaluating:

```bash
python scripts/generate_patch.py --config configs/uavid.yaml \
  --checkpoint runs/uavid/best.pth --attack lavan --out patches
```

Run the smoke tests:

```bash
python -m unittest discover -s tests -v
```

## Configuration notes

- `model.output_stride`: `8` (default) or `16`, controls ResNet dilation.
- `model.pretrained`: set `true` or pass `--pretrained` to initialise the ResNet backbone with ImageNet weights.
- `loss.ce_weight`: `0` gives exactly `L = α·Dice + β·Boundary` from Eq. (20). The default `1` adds cross-entropy for more stable optimisation; set it to `0` if you want the paper's loss verbatim.
- `data.eval_size`: images are resized to this resolution before evaluation. Patch size is defined in the same resolution.

## Implementation notes / practical adaptations

1. **Memory**: full spatial self-attention and the N×N relation matrix are quadratic in the number of spatial nodes. SSEM computes spatial attention on a downsampled map (`model.ssem_max_side`) and GCEM uses a fixed relation grid (`model.gcem_size`, default 32×32), then upsamples the attention. Set these larger for closer adherence to the paper at the cost of memory.
2. **BFPM**: the Gabor bank uses learnable orientation/scale parameters, with a 1×1 fusion over all orientation/scale responses. `gabor_orientations`/`gabor_scales` can be passed in the config.
3. **Attacks**: all six attacks share the paper's paste-and-optimise protocol; IAP is a GAN-free colour-consistency variant, Patch-Wise updates pixel blocks, DiAP uses sign-momentum, and ImageNet-Patch uses a natural image (optionally `--image-path`). They are research-grade re-implementations, not bit-exact copies of the original attack code.
4. **Numbers**: the paper trains for 2000 epochs and repeats each experiment 20 times on a GTX 3090. This repository provides the training/evaluation pipeline; exact table values depend on your splits, preprocessing and hardware.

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
