"""How much damage can each model take? Test accuracy at rising levels of each Stress lab slider.

The robustness table in the report checks ONE level of each. This walks further.
    python experiments/robustness_sweep.py
"""
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / 'app')]
import alzheimer as az  # noqa: E402
from server import damage  # noqa: E402  (the same damage the Stress lab applies)

LEVELS = {'noise': [0, 0.02, 0.05, 0.1, 0.15], 'brightness': [-0.2, -0.1, 0, 0.1, 0.2],
          'rotation': [0, 5, 10, 20, 35], 'blur': [0, 1, 2, 3]}

az.OUT_DIR = ROOT / 'results' / 'seed0'
x, y, tr, va, te, *_ = az.load_split()
table = {}
for number in az.MODELS:
    model, mean, std = az.load_model(number)
    for kind, levels in LEVELS.items():
        for level in levels:
            values = dict(noise=0, brightness=0, rotation=0, blur=0)
            values[kind] = level
            damaged = torch.cat([damage(one[None], seed=i, **values) for i, one in enumerate(x[te])])
            right = (az.probabilities(model, damaged, mean, std).argmax(1) == y[te].numpy()).mean()
            table.setdefault(kind, {}).setdefault(str(level), {})[number] = round(100 * float(right), 1)
            print(f'model {number} {kind} {level}: {100 * right:.1f}', flush=True)
for number in az.MODELS:
    saved = json.loads((az.OUT_DIR / f'metrics{number}.json').read_text())['robustness']
    print('saved', number, {k: round(100 * v['accuracy'], 1) for k, v in saved.items()})
(ROOT / 'experiments' / 'robustness_sweep.json').write_text(json.dumps(table, indent=1))
print('DONE')
