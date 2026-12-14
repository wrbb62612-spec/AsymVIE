"""Enhance an RGB image using the AsymVIE paper checkpoint (C10)."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file

from models.asymmetric_hvi import AsymCIDNet


CHECKPOINT_SHA256 = "7843b734ec576b2d96d77c0341b500cd7f4332918057e53e4870f48fd7da7e21"
IMAGE_SIZE = (512, 512)


def load_model(checkpoint: Path, device: torch.device) -> AsymCIDNet:
    digest = hashlib.sha256()
    with checkpoint.open("rb") as weights:
        for block in iter(lambda: weights.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != CHECKPOINT_SHA256:
        raise ValueError("Checkpoint SHA-256 does not match the paper's C10 weights.")

    model = AsymCIDNet(
        hv_channels=(36, 36, 72, 144),
        i_channels=(28, 28, 56, 112),
        exchange_channels=(28, 28, 56, 112),
        heads=(1, 2, 4, 8),
        norm=False,
    )
    model.trans.alpha_s = 1.3
    model.trans.alpha = 1.0
    model.trans.gated = False
    model.trans.gated2 = False
    model.load_state_dict(load_file(str(checkpoint), device="cpu"), strict=True)
    return model.to(device=device, dtype=torch.float32).eval()


@torch.inference_mode()
def enhance(model: AsymCIDNet, image: Image.Image, device: torch.device) -> Image.Image:
    rgb = image.convert("RGB").resize(IMAGE_SIZE, resample=Image.Resampling.BICUBIC)
    pixels = np.asarray(rgb, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0).to(device)
    enhanced = model(tensor)[0].permute(1, 2, 0).cpu()
    if not torch.isfinite(enhanced).all().item():
        raise ValueError("The model produced non-finite pixel values.")
    pixels = enhanced.clamp(0, 1).mul(255).round().to(torch.uint8).numpy()
    return Image.fromarray(pixels)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Path to an input image.")
    parser.add_argument("--output", type=Path, required=True, help="Path to the output PNG.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to the C10 safetensors file.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()

    if args.output.suffix.lower() != ".png":
        parser.error("--output must have a .png extension")
    if args.output.resolve() in {args.input.resolve(), args.checkpoint.resolve()}:
        parser.error("--output must differ from the input image and checkpoint")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment. Use --device cpu.")

    device = torch.device(args.device)
    try:
        model = load_model(args.checkpoint, device)
        with Image.open(args.input) as image:
            result = enhance(model, image, device)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result.save(args.output, format="PNG")
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
