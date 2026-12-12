"""Converts the three trained models to ONNX so that a browser can run them.

    python web/export.py

Each file takes scans as values 0 to 1, shape (n, 1, 128, 128), and returns the
probabilities plus one Grad-CAM map for every class, so the hosted site can draw
the same heatmaps as the laptop server without computing gradients itself.
"""
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import onnxruntime
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / 'app')]
import alzheimer as az  # noqa: E402

OUT = ROOT / 'web' / 'models'
LAYER = 13                      # the same layer as app/server.py


def norm_back(g, v, layer, dim):
    """Gradient through layer normalisation of v along dimension dim."""
    eps = getattr(layer, 'eps', 1e-6)
    mean = v.mean(dim, keepdim=True)
    std = torch.sqrt((v - mean).pow(2).mean(dim, keepdim=True) + eps)
    z = (v - mean) / std
    weight = layer.weight if dim == -1 else layer.weight[:, None, None]
    g = g * weight
    return (g - g.mean(dim, keepdim=True) - z * (g * z).mean(dim, keepdim=True)) / std


def convnext_back(block, x, g):
    """x is the block's input, g the gradient at its output; returns the gradient at its input."""
    d = block.depthwise(x)
    n = block.norm(d)
    e = block.expand(n)
    a = torch.nn.functional.gelu(e)
    energy = a.pow(2).sum(dim=(2, 3), keepdim=True).sqrt()
    level = energy.mean(dim=1, keepdim=True) + 1e-6
    back = torch.nn.functional.conv_transpose2d(g, block.reduce.weight)
    # global response normalisation: the direct path, then the path through the channel energies
    carried = (back * block.grn.gamma * a).sum(dim=(2, 3), keepdim=True)
    by_energy = carried / level - (carried * energy).sum(dim=1, keepdim=True) / (level * level * a.size(1))
    back = back * (block.grn.gamma * energy / level + 1) + by_energy * a / (energy + 1e-12)
    back = back * (0.5 * (1 + torch.erf(e / math.sqrt(2))) + e * torch.exp(-0.5 * e * e) / math.sqrt(2 * math.pi))
    back = torch.nn.functional.conv_transpose2d(back, block.expand.weight)
    back = norm_back(back, d, block.norm, 1)
    back = torch.nn.functional.conv_transpose2d(back, block.depthwise.weight, padding=3, groups=x.size(1))
    return g + back


def resnet_back(block, x, g):
    conv1, bn1, _, conv2, bn2 = block.body
    scale = lambda bn: (bn.weight / torch.sqrt(bn.running_var + bn.eps))[:, None, None]
    first = bn1(conv1(x))
    total = x + bn2(conv2(torch.relu(first)))
    g = g * (total > 0)
    back = torch.nn.functional.conv_transpose2d(g * scale(bn2), conv2.weight, padding=1)
    back = torch.nn.functional.conv_transpose2d(back * (first > 0) * scale(bn1), conv1.weight, padding=1)
    return g + back


class Explain(torch.nn.Module):
    """The model plus Grad-CAM for all four classes, with the backward pass written out."""

    def __init__(self, model, mean, std):
        super().__init__()
        self.early = model.features[:LAYER + 1]
        self.down = model.features[LAYER + 1]
        self.blocks = model.features[LAYER + 2:]
        self.head = model.head
        self.mean, self.std = float(mean), float(std)

    def forward(self, x):                                  # one scan at a time
        a = self.early((x - self.mean) / self.std)
        steps = [self.down(a)]
        for block in self.blocks:
            steps.append(block(steps[-1]))
        pooled = steps[-1].mean(dim=(2, 3))
        logits = self.head(pooled)

        # one gradient per class, computed together as a batch of four
        each = len(az.CLASSES)
        g = norm_back(self.head[2].weight, pooled.expand(each, -1), self.head[0], -1)
        height, width = steps[-1].shape[2], steps[-1].shape[3]
        g = (g / (height * width))[:, :, None, None].expand(-1, -1, height, width)
        for block, before in zip(reversed(list(self.blocks)), reversed(steps[:-1])):
            back = convnext_back if isinstance(block, az.ConvNeXtV2Block) else resnet_back
            g = back(block, before.expand(each, -1, -1, -1), g)
        norm, conv = self.down
        g = torch.nn.functional.conv_transpose2d(g, conv.weight, stride=2)
        g = norm_back(g, a.expand(each, -1, -1, -1), norm, 1)
        cams = (g.mean(dim=(2, 3), keepdim=True) * a).sum(1).relu()
        return logits.softmax(1), cams[None]


# in eval mode a ConvNeXt block is simply x + y; the training-only random drop is left out
# of the exported graph (alzheimer.py itself is not changed)
az.ConvNeXtV2Block.forward = lambda self, x: x + self.reduce(
    self.grn(self.act(self.expand(self.norm(self.depthwise(x))))))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    az.OUT_DIR = ROOT / 'results' / 'seed0'
    x, y, tr, va, te, *_ = az.load_split()
    test = x[te]
    for number in az.MODELS:
        model, mean, std = az.load_model(number)
        wrapped = Explain(model, mean, std).eval().requires_grad_(False)
        file = OUT / f'model{number}.onnx'
        torch.onnx.export(wrapped, (test[:1],), str(file), input_names=['scan'],
                          output_names=['probabilities', 'cams'], dynamo=True, external_data=False, verbose=False)
        session = onnxruntime.InferenceSession(str(file), providers=['CPUExecutionProvider'])
        got = np.concatenate([session.run(None, {'scan': one.numpy()})[0] for one in test.split(1)])
        want = az.probabilities(model, test, mean, std)

        # heatmaps against PyTorch's own gradients, for every class of a few scans
        model.requires_grad_(True)
        worst = 0.0
        for one in test[::80].split(1):
            maps = session.run(None, {'scan': one.numpy()})[1][0]
            kept = {}
            hook = model.features[LAYER].register_forward_hook(lambda m, i, o: kept.update(a=o))
            score = model((one - mean) / std)
            hook.remove()
            for index in range(len(az.CLASSES)):
                grad = torch.autograd.grad(score[0, index], kept['a'], retain_graph=True)[0]
                cam = (grad.mean(dim=(2, 3), keepdim=True) * kept['a']).sum(1).relu()[0].detach().numpy()
                worst = max(worst, float(np.abs(maps[index] - cam).max() / max(cam.max(), 1e-3)))
        print(f'model {number}: {file.stat().st_size / 1e6:.1f} MB | same answer on '
              f'{int((got.argmax(1) == want.argmax(1)).sum())} of {len(test)} test scans | '
              f'largest probability difference {np.abs(got - want).max():.2e} | '
              f'largest heatmap difference {worst:.2e}', flush=True)


if __name__ == '__main__':
    main()
