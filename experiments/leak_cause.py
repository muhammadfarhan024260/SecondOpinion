"""Why does the closest training scan always have the right label? Looks at file names."""
import collections, re, sys
from pathlib import Path
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import alzheimer as az  # noqa: E402

x, y, tr, va, te, mean, std, info = az.load_split()
# rebuild the path list in the same order load_split uses
paths = [p for name in az.CLASSES for p in sorted((az.DATA_DIR / name).glob('*.jpg'))]
assert len(paths) == len(y)
group = [(p.parent.name, re.sub(r'\s*\(\d+\)', '', p.stem)) for p in paths]
for name in az.CLASSES:
    g = collections.Counter(k for c, k in group if c == name)
    print(f'{name}: {sum(g.values())} files, {len(g)} name groups, examples {list(g.items())[:4]}')

small = F.interpolate(x, size=(64, 64), mode='area').flatten(1)
small = small - small.mean(1, keepdim=True)
small = small / small.norm(dim=1, keepdim=True)
sim = small[te] @ small[tr].T
near = sim.argmax(1).tolist()
same = sum(group[te[i]] == group[tr[j]] for i, j in enumerate(near))
print(f'closest training scan is from the same name group: {same} of {len(te)}')
for i, t in enumerate(te):
    for j, r in enumerate(tr):
        if group[t] == group[r]:
            sim[i, j] = -2
best = sim.argmax(1)
print('closest scan from ANOTHER name group gives the right label: %.1f%%'
      % (100 * (y[tr][best] == y[te]).float().mean()))
