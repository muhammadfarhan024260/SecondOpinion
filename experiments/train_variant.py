"""Train one variant of a model without touching the submitted code or results.

    python experiments/train_variant.py --name shape --height 192 --width 160 --model 1 --seed 0

Same split, loss, sampling and schedule as alzheimer.py. Only the input size and the
number of epochs can change. Results go to experiments/runs/<name>/seed<n>/.
Compare variants on VALIDATION macro-F1, never on the test score.
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import alzheimer as az  # noqa: E402


def use_size(height, width):
    def read_image(path):
        img = Image.open(path).convert('L').resize((width, height), Image.BILINEAR)
        return np.asarray(img, dtype='float32') / 255.0

    def augment(x):
        # the same ranges as alzheimer.augment, but rotation stays a true rotation when the
        # image is not square (affine_grid works in coordinates scaled to each side)
        n = x.size(0)
        angle = (torch.rand(n) - 0.5) * math.radians(20)
        scale = 1.0 + (torch.rand(n) - 0.5) * 0.2
        flip = torch.randint(0, 2, (n,)).float() * 2 - 1
        theta = torch.zeros(n, 2, 3)
        theta[:, 0, 0] = angle.cos() * scale * flip
        theta[:, 0, 1] = -angle.sin() * scale * height / width
        theta[:, 1, 0] = angle.sin() * scale * flip * width / height
        theta[:, 1, 1] = angle.cos() * scale
        theta[:, :, 2] = (torch.rand(n, 2) - 0.5) * 0.12
        grid = F.affine_grid(theta, x.shape, align_corners=False)
        x = F.grid_sample(x, grid, padding_mode='zeros', align_corners=False)
        gain = 1.0 + (torch.rand(n, 1, 1, 1) - 0.5) * 0.3
        bias = (torch.rand(n, 1, 1, 1) - 0.5) * 0.1
        return (x * gain + bias).clamp(0, 1)

    az.read_image, az.augment = read_image, augment


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', required=True)
    parser.add_argument('--height', type=int, default=128)
    parser.add_argument('--width', type=int, default=128)
    parser.add_argument('--model', type=int, default=1, choices=list(az.MODELS))
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--lr', type=float, default=1e-3)
    args = parser.parse_args()

    use_size(args.height, args.width)
    az.OUT_DIR = ROOT / 'experiments' / 'runs' / args.name / f'seed{args.seed}'
    az.OUT_DIR.mkdir(parents=True, exist_ok=True)
    az.train(args)


if __name__ == '__main__':
    main()
