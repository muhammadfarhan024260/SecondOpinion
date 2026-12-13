# =====================================================================
# Alzheimer MRI classification into 4 classes (original dataset only)
#   Model 0 : plain ResNet baseline (traditional architecture, for comparison)
#   Model 1 : ConvNeXt V2 (Woo et al., CVPR 2023), written from scratch
#   Model 2 : Hybrid = ResNet blocks (He et al., 2016) + ConvNeXt V2 blocks
# No pretrained weights. No if/else: predictions use argmax + a list lookup.
#
# Run:
#   python alzheimer.py prepare --zip path/to/archive.zip
#   python alzheimer.py train --model 1
#   python alzheimer.py train --model 2
#   python alzheimer.py predict --model 1 --image path/to/scan.jpg
#   python alzheimer.py demo
# =====================================================================

# ---------- 1. Imports and settings ----------
import argparse
import copy
import hashlib
import json
import math
import random
import time
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import (accuracy_score, auc, classification_report,
                             confusion_matrix, f1_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import train_test_split
from torch import nn

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / 'data' / 'OriginalDataset'
OUT_DIR = ROOT / 'outputs'
CLASSES = ['MildDemented', 'ModerateDemented', 'NonDemented', 'VeryMildDemented']
IMG = 128                       # every scan is resized to 128 x 128, grayscale
BATCH = 32
# uses the GPU when there is one (Google Colab), otherwise the CPU
DEVICE = ['cpu', 'cuda'][torch.cuda.is_available()]


# ---------- 2. Prepare: extract only the ORIGINAL images from the zip ----------
def prepare(args):
    with zipfile.ZipFile(args.zip) as z:
        members = list(filter(lambda n: n.startswith('OriginalDataset/')
                              and n.lower().endswith('.jpg'), z.namelist()))
        for name in members:
            folder, file = Path(name).parts[-2], Path(name).name
            target = DATA_DIR / CLASSES[CLASSES.index(folder)]
            target.mkdir(parents=True, exist_ok=True)
            (target / file).write_bytes(z.read(name))
    print('images per class:',
          {c: len(list((DATA_DIR / c).glob('*.jpg'))) for c in CLASSES})


# ---------- 3. Load, remove duplicates, split 70 / 15 / 15 ----------
def read_image(path):
    img = Image.open(path).convert('L').resize((IMG, IMG), Image.BILINEAR)
    return np.asarray(img, dtype='float32') / 255.0


def load_split():
    seen, paths, images, labels, repeats = {}, [], [], [], []
    for label, name in enumerate(CLASSES):
        for path in sorted((DATA_DIR / name).glob('*.jpg')):
            pixels = read_image(path)
            key = hashlib.md5(np.asarray(Image.open(path).convert('L')).tobytes()).hexdigest()
            first = seen.setdefault(key, path)        # first file with these pixels
            keep = first == path
            paths += [path] * keep
            images += [pixels] * keep
            labels += [label] * keep
            repeats += [(str(path), str(first))] * (not keep)
    x = torch.from_numpy(np.stack(images)).unsqueeze(1)
    y = torch.tensor(labels)
    index = np.arange(len(labels))
    # stratified: every class keeps the same share in train, validation and test
    train, rest = train_test_split(index, test_size=0.30, stratify=labels, random_state=42)
    val, test = train_test_split(rest, test_size=0.50, stratify=y[rest], random_state=42)

    # leakage checks: no file and no identical picture is shared between the sets
    hashes = [{hashlib.md5(x[i].numpy().tobytes()).hexdigest() for i in part}
              for part in (train, val, test)]
    assert not set(train) & set(val) and not set(train) & set(test) and not set(val) & set(test)
    assert not hashes[0] & hashes[1] and not hashes[0] & hashes[2] and not hashes[1] & hashes[2]

    # normalisation numbers come from the TRAINING images only
    mean, std = x[train].mean().item(), x[train].std().item()
    info = {
        'exact_duplicates_removed': len(repeats),
        'duplicates': repeats,
        'counts': {s: {c: int((y[part] == i).sum()) for i, c in enumerate(CLASSES)}
                   for s, part in (('train', train), ('val', val), ('test', test))},
        'train_mean': mean, 'train_std': std,
        'test_files': [str(paths[i].relative_to(ROOT)) for i in test],
    }
    return x, y, train, val, test, mean, std, info


# ---------- 4. Augmentation (applied to training batches only) ----------
def augment(x):
    n = x.size(0)
    angle = (torch.rand(n) - 0.5) * math.radians(20)            # up to +-10 degrees
    scale = 1.0 + (torch.rand(n) - 0.5) * 0.2                   # zoom +-10 %
    flip = torch.randint(0, 2, (n,)).float() * 2 - 1            # horizontal flip
    theta = torch.zeros(n, 2, 3)
    theta[:, 0, 0] = angle.cos() * scale * flip
    theta[:, 0, 1] = -angle.sin() * scale
    theta[:, 1, 0] = angle.sin() * scale * flip
    theta[:, 1, 1] = angle.cos() * scale
    theta[:, :, 2] = (torch.rand(n, 2) - 0.5) * 0.12            # small shift
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode='zeros', align_corners=False)
    gain = 1.0 + (torch.rand(n, 1, 1, 1) - 0.5) * 0.3           # contrast
    bias = (torch.rand(n, 1, 1, 1) - 0.5) * 0.1                 # brightness
    return (x * gain + bias).clamp(0, 1)


# ---------- 5. Building blocks, written from scratch ----------
class LayerNorm2d(nn.Module):
    """Layer normalisation over the channel dimension of an image tensor."""

    def __init__(self, channels):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        mean = x.mean(1, keepdim=True)
        var = (x - mean).pow(2).mean(1, keepdim=True)
        x = (x - mean) / torch.sqrt(var + 1e-6)
        return x * self.weight[:, None, None] + self.bias[:, None, None]


class GRN(nn.Module):
    """Global Response Normalisation, the new layer introduced by ConvNeXt V2."""

    def __init__(self, channels):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x):
        energy = torch.norm(x, p=2, dim=(2, 3), keepdim=True)       # strength of each channel
        relative = energy / (energy.mean(dim=1, keepdim=True) + 1e-6)
        return self.gamma * (x * relative) + self.beta + x


class ConvNeXtV2Block(nn.Module):
    """7x7 depthwise conv -> LayerNorm -> 1x1 expand -> GELU -> GRN -> 1x1 reduce."""

    def __init__(self, channels, drop_path=0.0):
        super().__init__()
        self.depthwise = nn.Conv2d(channels, channels, 7, padding=3, groups=channels)
        self.norm = LayerNorm2d(channels)
        self.expand = nn.Conv2d(channels, 4 * channels, 1)
        self.act = nn.GELU()
        self.grn = GRN(4 * channels)
        self.reduce = nn.Conv2d(4 * channels, channels, 1)
        self.drop_path = drop_path

    def forward(self, x):
        y = self.reduce(self.grn(self.act(self.expand(self.norm(self.depthwise(x))))))
        keep = 1.0 - self.drop_path * self.training               # stochastic depth
        mask = torch.bernoulli(torch.full((x.size(0), 1, 1, 1), keep, device=x.device))
        return x + y * mask / keep


class ResidualBlock(nn.Module):
    """Classic ResNet basic block: two 3x3 convolutions and a skip connection."""

    def __init__(self, channels):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels), nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels))

    def forward(self, x):
        return F.relu(x + self.body(x))


class Network(nn.Module):
    """Four stages. `kinds` says which block each stage uses."""

    def __init__(self, kinds, dims=(40, 80, 160, 320), depths=(2, 2, 6, 2)):
        super().__init__()
        rates = iter(np.linspace(0, 0.1, sum(depths)).tolist())
        layers = [nn.Conv2d(1, dims[0], 4, stride=4), LayerNorm2d(dims[0])]     # stem: 128 -> 32
        for stage, (kind, dim, depth) in enumerate(zip(kinds, dims, depths)):
            down = [nn.Sequential(LayerNorm2d(dims[stage - 1]),
                                  nn.Conv2d(dims[stage - 1], dim, 2, stride=2))]
            layers += down * (stage > 0)
            make = {'convnext': lambda r: ConvNeXtV2Block(dim, r),
                    'resnet': lambda r: ResidualBlock(dim)}[kind]
            layers += [make(next(rates)) for _ in range(depth)]
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.LayerNorm(dims[-1]), nn.Dropout(0.2),
                                  nn.Linear(dims[-1], len(CLASSES)))

    def forward(self, x):
        return self.head(self.features(x).mean(dim=(2, 3)))       # global average pooling


MODELS = {
    0: ['resnet', 'resnet', 'resnet', 'resnet'],                  # traditional baseline
    1: ['convnext', 'convnext', 'convnext', 'convnext'],          # ConvNeXt V2
    2: ['resnet', 'resnet', 'convnext', 'convnext'],              # hybrid
}


# ---------- 6. Training ----------
@torch.no_grad()
def probabilities(model, x, mean, std):
    model.eval()
    return torch.cat([model((b.to(DEVICE) - mean) / std).softmax(1).cpu()
                      for b in x.split(64)]).numpy()


def scores(y, p):
    pred = p.argmax(1)
    return {
        'accuracy': accuracy_score(y, pred),
        'macro_f1': f1_score(y, pred, average='macro'),
        'macro_auc': roc_auc_score(y, p, multi_class='ovr', average='macro'),
    }


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    OUT_DIR.mkdir(exist_ok=True)
    x, y, tr, va, te, mean, std, info = load_split()
    (OUT_DIR / 'split.json').write_text(json.dumps(info, indent=2))
    model = Network(MODELS[args.model]).to(DEVICE)
    params = sum(p.numel() for p in model.parameters())
    print(f'model {args.model}: {params:,} parameters')
    print(json.dumps(info['counts']), '| duplicates removed:', info['exact_duplicates_removed'])

    # class imbalance: rare classes are drawn more often (square-root weighting)
    counts = torch.bincount(y[tr], minlength=len(CLASSES)).float()
    weight = (1.0 / counts.sqrt())[y[tr]]
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    steps = len(tr) // BATCH
    warm, total = 5 * steps, args.epochs * steps
    schedule = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda s: min(
        (s + 1) / warm,
        0.5 * (1 + math.cos(math.pi * max(0, s - warm) / max(1, total - warm)))))

    history, best = [], (-1.0, -1.0, 0, None)
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        model.train()
        drawn = tr[torch.multinomial(weight, len(tr), replacement=True).numpy()]
        loss_sum, correct = 0.0, 0
        for step in range(steps):
            batch = drawn[step * BATCH:(step + 1) * BATCH]
            out = model((augment(x[batch]).to(DEVICE) - mean) / std)
            target = y[batch].to(DEVICE)
            loss = F.cross_entropy(out, target, label_smoothing=0.05)
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            schedule.step()
            loss_sum += loss.item()
            correct += (out.argmax(1) == target).sum().item()
        p_val = probabilities(model, x[va], mean, std)
        val = scores(y[va].numpy(), p_val)
        val_loss = F.nll_loss(torch.from_numpy(p_val).clamp_min(1e-9).log(), y[va]).item()
        history.append({'epoch': epoch, 'train_loss': loss_sum / steps,
                        'train_acc': correct / (steps * BATCH), 'val_loss': val_loss,
                        'val_acc': val['accuracy'], 'val_f1': val['macro_f1']})
        # keep the weights of the epoch with the best VALIDATION macro-F1
        current = (val['macro_f1'], -val_loss, epoch, copy.deepcopy(model.state_dict()))
        best = max(best, current, key=lambda b: b[:2])
        torch.save({'state': best[3], 'mean': mean, 'std': std, 'epoch': best[2],
                    'kinds': MODELS[args.model]}, OUT_DIR / f'model{args.model}.pt')
        (OUT_DIR / f'history{args.model}.json').write_text(json.dumps(history, indent=1))
        print(f"epoch {epoch:3d}/{args.epochs}  loss {history[-1]['train_loss']:.3f}  "
              f"acc {history[-1]['train_acc']:.3f} | val loss {val_loss:.3f}  "
              f"acc {val['accuracy']:.3f}  f1 {val['macro_f1']:.3f} | {time.time() - start:.0f}s",
              flush=True)
    model.load_state_dict(best[3])
    evaluate(args.model, model, x, y, tr, va, te, mean, std, params, best[2], history)


# ---------- 7. Evaluation on the unseen test set ----------
def corrupt(x):
    """Harder versions of the test scans, to measure robustness."""
    torch.manual_seed(123)
    turn = math.radians(10)
    theta = torch.tensor([[math.cos(turn), -math.sin(turn), 0.0],
                          [math.sin(turn), math.cos(turn), 0.0]]).repeat(x.size(0), 1, 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return {
        'clean': x,
        'gaussian noise (sd 0.05)': (x + 0.05 * torch.randn_like(x)).clamp(0, 1),
        'brighter (+0.1)': (x + 0.1).clamp(0, 1),
        'darker (x0.8)': x * 0.8,
        'rotated 10 degrees': F.grid_sample(x, grid, align_corners=False),
        'blurred (3x3 mean)': F.avg_pool2d(x, 3, stride=1, padding=1),
    }


def confusion_three(number, model, x, y, tr, va, te, mean, std, path):
    """One figure with the confusion matrix for training, validation and test images."""
    short = [c.replace('Demented', '') for c in CLASSES]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    for ax, part, title in zip(axes, (tr, va, te), ('Training', 'Validation', 'Testing')):
        pred = probabilities(model, x[part], mean, std).argmax(1)
        cm = confusion_matrix(y[part].numpy(), pred, labels=range(len(CLASSES)))
        ax.imshow(cm, cmap='Blues')
        ax.set_xticks(range(4), short, rotation=25)
        ax.set_yticks(range(4), short)
        ax.set_xlabel('predicted')
        ax.set_ylabel('actual')
        ax.set_title(f'{title} ({len(part)} images)')
        for i in range(4):
            for j in range(4):
                ax.text(j, i, cm[i, j], ha='center', va='center',
                        color=['black', 'white'][int(cm[i, j] > cm.max() / 2)])
    fig.suptitle(f'Model {number}: confusion matrices')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def evaluate(number, model, x, y, tr, va, te, mean, std, params, best_epoch, history):
    y_test = y[te].numpy()
    start = time.time()
    p = probabilities(model, x[te], mean, std)
    seconds = (time.time() - start) / len(te)
    pred = p.argmax(1)
    result = scores(y_test, p)
    result.update({
        'parameters': params, 'best_epoch': best_epoch,
        'inference_ms_per_image': 1000 * seconds,
        'train': scores(y[tr].numpy(), probabilities(model, x[tr], mean, std)),
        'val': scores(y[va].numpy(), probabilities(model, x[va], mean, std)),
        'report': classification_report(y_test, pred, target_names=CLASSES,
                                        output_dict=True, zero_division=0),
        'confusion_matrix': confusion_matrix(y_test, pred).tolist(),
        'robustness': {name: scores(y_test, probabilities(model, data, mean, std))
                       for name, data in corrupt(x[te]).items()},
    })
    (OUT_DIR / f'metrics{number}.json').write_text(json.dumps(result, indent=2))
    np.savez(OUT_DIR / f'test_probabilities{number}.npz', y=y_test, p=p)
    text = classification_report(y_test, pred, target_names=CLASSES, digits=4, zero_division=0)
    print(f"\nTEST accuracy {result['accuracy']:.4f}  macro-F1 {result['macro_f1']:.4f}  "
          f"macro-AUC {result['macro_auc']:.4f}\n{text}")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for a, keys, title in ((ax[0], ('train_loss', 'val_loss'), 'Loss'),
                           (ax[1], ('train_acc', 'val_acc'), 'Accuracy')):
        for key in keys:
            a.plot([h[key] for h in history], label=key)
        a.set_title(title)
        a.set_xlabel('epoch')
        a.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / f'curves{number}.png', dpi=150)

    short = [c.replace('Demented', '') for c in CLASSES]
    cm = np.array(result['confusion_matrix'])
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.imshow(cm, cmap='Blues')
    ax.set_xticks(range(4), short, rotation=20)
    ax.set_yticks(range(4), short)
    ax.set_xlabel('predicted')
    ax.set_ylabel('actual')
    ax.set_title(f'Model {number}: test confusion matrix')
    for i in range(4):
        for j in range(4):
            ax.text(j, i, cm[i, j], ha='center', va='center',
                    color=['black', 'white'][int(cm[i, j] > cm.max() / 2)])
    fig.tight_layout()
    fig.savefig(OUT_DIR / f'confusion{number}.png', dpi=150)
    confusion_three(number, model, x, y, tr, va, te, mean, std, OUT_DIR / f'confusion_all{number}.png')

    fig, ax = plt.subplots(figsize=(5.5, 5))
    for i, name in enumerate(short):
        fpr, tpr, _ = roc_curve(y_test == i, p[:, i])
        ax.plot(fpr, tpr, label=f'{name} (AUC {auc(fpr, tpr):.4f})')
    ax.plot([0, 1], [0, 1], 'k--', linewidth=0.8)
    ax.set_xlabel('false positive rate')
    ax.set_ylabel('true positive rate')
    ax.set_title(f'Model {number}: ROC curves')
    ax.legend(loc='lower right')
    fig.tight_layout()
    fig.savefig(OUT_DIR / f'roc{number}.png', dpi=150)
    plt.close('all')


# ---------- 8. Predict one scan / live demo (no if/else) ----------
def load_model(number):
    saved = torch.load(OUT_DIR / f'model{number}.pt', map_location=DEVICE, weights_only=True)
    model = Network(saved['kinds']).to(DEVICE)
    model.load_state_dict(saved['state'])
    return model.eval(), saved['mean'], saved['std']


def predict_scan(model, mean, std, path):
    x = torch.from_numpy(read_image(path))[None, None]
    p = probabilities(model, x, mean, std)[0]
    return CLASSES[int(p.argmax())], p


def predict(args):
    label, p = predict_scan(*load_model(args.model), args.image)
    print('predicted class:', label)
    print({c: round(float(v), 4) for c, v in zip(CLASSES, p)})


def demo(args):
    files = json.loads((OUT_DIR / 'split.json').read_text())['test_files']
    picks = [next(filter(lambda f: Path(f).parent.name == c, files)) for c in CLASSES]
    fig, ax = plt.subplots(len(MODELS), 4, figsize=(13, 3.5 * len(MODELS)))
    for row, number in enumerate(MODELS):
        loaded = load_model(number)
        for col, file in enumerate(picks):
            start = time.time()
            label, p = predict_scan(*loaded, ROOT / file)
            ms = 1000 * (time.time() - start)
            actual = Path(file).parent.name
            print(f'model {number}: actual {actual:18s} predicted {label:18s} '
                  f'({p.max():.3f}, {ms:.0f} ms)')
            ax[row, col].imshow(Image.open(ROOT / file), cmap='gray')
            ax[row, col].set_title(f'Model {number}\nactual {actual}\npredicted {label}', fontsize=9)
            ax[row, col].axis('off')
    fig.tight_layout()
    fig.savefig(OUT_DIR / 'demo.png', dpi=150)


# ---------- 9. Command line ----------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['prepare', 'train', 'predict', 'demo'])
    parser.add_argument('--zip')
    parser.add_argument('--image')
    parser.add_argument('--model', type=int, default=1, choices=list(MODELS))
    parser.add_argument('--epochs', type=int, default=120)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    {'prepare': prepare, 'train': train, 'predict': predict, 'demo': demo}[args.command](args)


# run only when started from the command line, not when the app imports this file
{'__main__': main}.get(__name__, lambda: None)()
