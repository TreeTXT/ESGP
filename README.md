# ESGP: Efficient Sampling-based Gaussian Processes for Few-Shot Semantic Segmentation

This repository contains the official source code of the following paper, published in *Pattern Recognition* (2025):

> **Efficient Sampling-based Gaussian Processes for few-shot semantic segmentation**
> Xin-Yi Zhang, Xian-Kai Lu, Yi-Long Yin, Han-Jia Ye, De-Chuan Zhan
> *Pattern Recognition*, 164 (2025) 111542. [[paper]](https://doi.org/10.1016/j.patcog.2025.111542)

If you use this code, please cite the paper (see [Citation](#citation)).

ESGP treats few-shot segmentation as pixel-level Gaussian Process regression from image features to
mask encodings. The GP posterior is decoupled into

* a **weight-space prior approximation** with Random Fourier Features, `y_weight = Φ(X_q) ω`, and
* a **function-space posterior update** (Matheron's rule) computed on a small set of inducing points
  `X_m ⊂ X_s` sampled from the support features, `y_func = K_qm (K_mm + σ²I)⁻¹ (y_m − Φ(X_m) ω)`,

and all GP parameters (RFF projection, weights, kernel length/scale and noise) are learned jointly with the
network via **Deep Kernel Learning**, using `L = L_CE + β L_DKL`.

### Relation to prior work

* **GPCIS.** Inspired by [GPCIS](https://github.com/zmhhmz/GPCIS_CVPR2023) (Zhou et al., *Interactive Segmentation
  as Gaussian Process Classification*, CVPR 2023), which integrates decoupled Gaussian process sampling with deep
  kernel learning in both the weight and function spaces for interactive segmentation, we adapt this framework to
  cross-image mask feature regression for few-shot semantic segmentation.
* **DGPNet.** Our implementation is built on the code base of [DGPNet](https://github.com/joakimjohnander/DGPNet)
  (Johnander et al., *Dense Gaussian Processes for Few-Shot Segmentation*, ECCV 2022), which formulates few-shot
  segmentation as dense GP regression from image features to learned mask encodings. We keep its image encoder,
  mask encoder and DFN decoder, and replace its exact GP layer, which has fixed kernel parameters, with the ESGP
  layer. DGPNet is also included as a baseline (`--gp dgp`).

## Code layout

```
main.py                     training / evaluation entry point
local_config.py             dataset, checkpoint and visualization paths
fss/models/esgp.py          ESGPLayer (ours) and DGPLayer (DGPNet baseline)
fss/models/modules.py       image / mask encoders, DFN decoder, episode wrapper
fss/models/kernels.py       RBF, Laplace and linear kernels
fss/models/build.py         builds the full network
fss/datasets/               PASCAL-5i and COCO-20i episodic datasets
fss/trainers/, evaluation/  training loop and mIoU evaluation
data_splits/                PASCAL-5i and COCO-20i fold definitions
scripts/                    commands for all experiments in the paper
```

Where the paper maps to the code (`fss/models/esgp.py`):

| Paper | Code |
| --- | --- |
| RFF bases Φ(x), Eq. (9) | `ESGPLayer.features` (`theta` = θ and τ, `num_bases` = l) |
| Weights ω | `ESGPLayer.omega`, sampled in `sample_weights` during training |
| Inducing point sampling (NN downsampling) | `_nn_downsample`, `stride` (s32: 1, s16: 2) |
| Posterior, Eq. (11) / Algorithm 1 | `ESGPLayer.learn` + `ESGPLayer.forward` |
| Posterior covariance fed to the decoder | `forward`, `covariance_output_mode='concatenate variance'` |
| Kernel parameters ρ, noise σ² (DKL-F) | `length`, `scale`, `eps2` |
| L_DKL, Eq. (14), β = 0.001 | `log_marginal_likelihood`, `dkl_weight` |

## Installation

Tested with Python 3.8 / 3.10, PyTorch 2.0, CUDA 11.7.

```bash
pip install -r requirements.txt
```

## Data

1. **PASCAL-5i**: download PASCAL VOC 2012 and the SBD augmented masks `SegmentationClassAug`
   (as in [HSNet](https://github.com/juhongm999/hsnet)). The folder must contain `JPEGImages/` and `SegmentationClassAug/`.
2. **COCO-20i**: download COCO 2014 train/val images and the semantic masks from HSNet. The folder must
   contain `images/{train2014,val2014}` and `annotations/{train2014,val2014}`.
3. Set the paths in `local_config.py` (or use the env variables `ESGP_PASCAL`, `ESGP_COCO`, `ESGP_CKPT`, `ESGP_VIS`).

The fold definitions are already included in `data_splits/`.

## Training and evaluation

```bash
# 1-shot PASCAL-5i, ResNet-50, fold 0: train then evaluate
python main.py --dataset pascal --shot 1 --backbone resnet50 --fold 0 --train --test

# 5-shot COCO-20i, ResNet-101, fold 2
python main.py --dataset coco --shot 5 --backbone resnet101 --fold 2 --train --test

# evaluate a trained model (e.g. a 5-shot model with 1..10 support images, Fig. 5)
python main.py --dataset pascal --shot 5 --test_shot 10 --test --checkpoint checkpoints/<name>_ep0020.pth.tar
```

Default settings match the paper: AdamW (lr 5e-5, backbone lr 1e-6, weight decay 1e-3), batch of 8 episodes,
8000 episodes per epoch, 20 epochs on PASCAL-5i / 40 epochs on COCO-20i with a 10x lr decay at the end,
CE weights 1:4 (background : foreground), β = 0.001, l = 128 RFF bases, RBF kernel.
Training images are resized to 384 (PASCAL) / 512 (COCO). Evaluation uses 5000 (PASCAL) / 20000 (COCO) episodes,
with mIoU computed at the original image resolution. See `scripts/` for all runs.

### Ablations

| Experiment | Flags |
| --- | --- |
| DGPNet baseline | `--gp dgp` |
| ESGP w/o sampling (Table 5) | `--no_sampling` |
| No DKL-W / DKL-F / L_DKL (Table 6) | `--fix_weight_space` / `--fix_function_space` / `--dkl_weight 0` |
| Weight space only / function space only (Table 7) | `--no_function_space` / `--no_weight_space` |
| Single-level GP (Table 8) | `--levels s16` or `--levels s32` |
| Kernel (Table 9) | `--kernel {rbf,laplace,linear}` |
| Number of RFF bases (Fig. 6) | `--num_bases {2,4,...,1024}` |

## Results (mIoU, mean over 4 folds)

| Backbone | PASCAL-5i 1-shot | PASCAL-5i 5-shot | COCO-20i 1-shot | COCO-20i 5-shot |
| --- | --- | --- | --- | --- |
| ResNet-50 | 63.8 | 74.5 | 45.4 | 57.2 |
| ResNet-101 | 65.3 | 75.8 | 45.3 | 57.5 |

## Citation

```bibtex
@article{zhang2025esgp,
  title   = {Efficient Sampling-based Gaussian Processes for few-shot semantic segmentation},
  author  = {Zhang, Xin-Yi and Lu, Xian-Kai and Yin, Yi-Long and Ye, Han-Jia and Zhan, De-Chuan},
  journal = {Pattern Recognition},
  volume  = {164},
  pages   = {111542},
  year    = {2025},
  doi     = {10.1016/j.patcog.2025.111542}
}
```

## Acknowledgements

This repository is built on [DGPNet](https://github.com/joakimjohnander/DGPNet), and the method is inspired by [GPCIS](https://github.com/zmhhmz/GPCIS_CVPR2023). The dataset code is adapted
from [HSNet](https://github.com/juhongm999/hsnet), the decoder from [DFN](https://github.com/lxtGH/dfn_seg) and
the evaluation from [PFENet](https://github.com/dvlab-research/PFENet).
