"""Experiment 1: does combining the trained models help? No training involved.

The choice between the options is made on the VALIDATION images only. Test scores are
printed beside them for the record, and must not be used to pick.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import alzheimer as az  # noqa: E402

x, y, tr, va, te, mean, std, info = az.load_split()
parts = {'val': va, 'test': te}
probs = {}
SEEDS = sorted(int(p.name[4:]) for p in (ROOT / 'results').glob('seed*') if p.is_dir())
for seed in SEEDS:
    for number in range(3):
        az.OUT_DIR = ROOT / 'results' / f'seed{seed}'
        model, m, s = az.load_model(number)
        for part, index in parts.items():
            images = x[index]
            plain = az.probabilities(model, images, m, s)
            mirrored = az.probabilities(model, torch.flip(images, [3]), m, s)
            probs[seed, number, part, False] = plain
            probs[seed, number, part, True] = (plain + mirrored) / 2
        print('done seed', seed, 'model', number, flush=True)

SINGLE = {'ResNet alone': [0], 'ConvNeXt V2 alone': [1], 'Hybrid alone': [2],
          'ConvNeXt V2 + Hybrid': [1, 2], 'All three': [0, 1, 2]}


def score(p, part):
    truth = y[parts[part]].numpy()
    return (100 * accuracy_score(truth, p.argmax(1)),
            100 * f1_score(truth, p.argmax(1), average='macro'))


rows = []
for mirror in (False, True):
    note = ', with mirrored copy' if mirror else ''
    for name, members in SINGLE.items():
        row = {'option': name + note}
        for part in parts:
            got = [score(np.mean([probs[seed, n, part, mirror] for n in members], axis=0), part)
                   for seed in SEEDS]
            row[part] = np.mean(got, axis=0).round(2).tolist()
        rows.append(row)
    row = {'option': 'All nine models' + note}
    for part in parts:
        row[part] = [round(v, 2) for v in score(
            np.mean([probs[seed, n, part, mirror] for seed in SEEDS for n in range(3)], axis=0), part)]
    rows.append(row)

rows.sort(key=lambda r: -r['val'][1])
print(f"\n{'option (sorted by validation macro-F1)':45s} val acc  val F1 | test acc test F1")
for r in rows:
    print(f"{r['option']:45s} {r['val'][0]:7.2f} {r['val'][1]:7.2f} | {r['test'][0]:8.2f} {r['test'][1]:7.2f}")
(ROOT / 'experiments' / 'combine_models.json').write_text(json.dumps(rows, indent=1))
