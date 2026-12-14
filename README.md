# AsymVIE

**Asymmetric Low-Light Image Enhancement with Vehicle-Region Reconstruction**

AsymVIE enhances low-light RGB images with an asymmetric HVI-CIDNet backbone. The HVI branch retains greater capacity than the intensity branch. During training, verified vehicle boxes supervise paired RGB reconstruction. Inference takes an RGB image as its only model input.

## Installation

Create a Python 3.10 or later environment and install the inference dependencies from this directory.

```sh
python -m pip install -r requirements.txt
```

## Single-image inference

Run the command with an RGB image you may use and a local copy of the paper's C10 checkpoint. The default device is CPU. Use `--device cuda` with a CUDA-enabled PyTorch installation.

```sh
python infer.py --input night.png --checkpoint checkpoints/AsymVIE_C10_FINAL.safetensors --output outputs/enhanced.png
```

The command directly resizes the input to `512 × 512` using Pillow bicubic interpolation and saves the enhanced RGB image as a PNG at that size.

| Checkpoint properties | C10 |
| --- | --- |
| Model parameters | 1,546,025 |
| HVI branch widths | `[36, 36, 72, 144]` |
| Intensity and exchange widths | `[28, 28, 56, 112]` |
| Attention heads | `[1, 2, 4, 8]` |
| Normalization | `False` |
| Selected continuation epoch | 8, selected on development validation |
| SHA-256 | `7843b734ec576b2d96d77c0341b500cd7f4332918057e53e4870f48fd7da7e21` |

## Code and availability

- [`models/asymmetric_hvi/`](models/asymmetric_hvi/) contains the asymmetric backbone and its attention modules.
- [`roi_losses.py`](roi_losses.py) contains the training-time vehicle reconstruction loss. It averages the absolute RGB error within each verified box, then across boxes in each image, then across eligible images. C10 uses a regional loss weight of `0.05`.
- [`infer.py`](infer.py) provides single-image inference with a verified local C10 checkpoint. This repository covers the method implementation and this inference entry point. Training orchestration, dataset split generation, benchmark evaluation and checkpoint downloads are outside this release's scope.
- Obtain DarkDriving through the [official dataset repository](https://github.com/DriveMindLab/DarkDriving-ICRA-2026), subject to the [dataset license](https://github.com/DriveMindLab/DarkDriving-ICRA-2026/blob/main/LICENSE). Cite the [DarkDriving paper](https://arxiv.org/abs/2603.18067) if using the data.

The paper experiments used Python 3.10, PyTorch 1.13.1 with CUDA 11.7, and an RTX 3090. This single-image command was verified with Python 3.13 and PyTorch 2.8 on CPU.

## Attribution

AsymVIE builds on *HVI: A New Color Space for Low-light Image Enhancement* (CVPR 2025). The bundled `net/` utilities come from [HVI-CIDNet](https://github.com/Fediory/HVI-CIDNet/tree/eb43d7d91e9a336c66856824ff9e4603ae41f408) and retain the [upstream MIT license](third_party/HVI-CIDNet-LICENSE.txt).
