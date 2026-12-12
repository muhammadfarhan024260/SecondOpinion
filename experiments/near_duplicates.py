"""How close is each test scan to its most similar training scan?

The split is by image, so neighbouring slices of one person can land on both sides.
Exact copies were already ruled out; this looks for NEAR copies, using the correlation
of small thumbnails, and compares model accuracy with and without a close twin.

    python experiments/near_duplicates.py [results_folder]
"""
import sys
from pathlib import Path

import numpy as np
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import alzheimer as az  # noqa: E402

results = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'results'
x, y, tr, va, te, mean, std, info = az.load_split()
small = F.interpolate(x, size=(64, 64), mode='area').flatten(1)
small = small - small.mean(1, keepdim=True)
small = small / small.norm(dim=1, keepdim=True)
similar = small[te] @ small[tr].T
best, where = similar.max(1)
best, twin = best.numpy(), y[tr][where].numpy()
truth = y[te].numpy()

print(f'test scans: {len(truth)}')
print('similarity to the closest training scan: median %.3f, lowest %.3f, highest %.3f'
      % (np.median(best), best.min(), best.max()))
for limit in (0.99, 0.97, 0.95, 0.90):
    near = best >= limit
    print(f'  closest >= {limit:.2f}: {near.sum():4d} test scans, '
          f'same class for {100 * (twin[near] == truth[near]).mean() if near.any() else 0:.1f}%')
print('answering with the closest training scan\'s label: %.1f%% correct'
      % (100 * (twin == truth).mean()))

groups = {'closest < 0.90': best < 0.90, '0.90 to 0.95': (best >= 0.90) & (best < 0.95),
          '0.95 and above': best >= 0.95}
for number in az.MODELS:
    for file in sorted(results.glob(f'seed*/test_probabilities{number}.npz')):
        saved = np.load(file)
        assert (saved['y'] == truth).all()
        right = saved['p'].argmax(1) == truth
        print(f'model {number} {file.parent.name}: ' + ' | '.join(
            f'{name}: {100 * right[mask].mean():.1f}% of {mask.sum()}'
            for name, mask in groups.items() if mask.any()))
