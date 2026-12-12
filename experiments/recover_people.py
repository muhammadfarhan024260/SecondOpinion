"""Choice B: can the person behind each renamed file be worked out?

Numbered files "S (P).jpg" show the person. Starting from them, people are grown one
picture at a time: the unassigned picture most similar to an assigned one joins that
person, up to 32 pictures each. To test this without the answers, it is done twice from
DIFFERENT starting slices; renamed files that land with the same person both times are
believable, the rest are not.
"""
import re
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image

data = Path(__file__).resolve().parent.parent / 'data' / 'OriginalDataset'


def vector(path):
    v = np.asarray(Image.open(path).convert('L').resize((64, 64), Image.BOX), dtype='float32').ravel()
    v -= v.mean()
    return v / np.linalg.norm(v)


def grow(sim, seeds, capacity=32):
    """seeds: {index: person}. Returns a person for every picture."""
    n = len(sim)
    owner = np.full(n, -1)
    size = defaultdict(int)
    for i, p in seeds.items():
        owner[i] = p
        size[p] += 1
    best = np.full(n, -2.0)
    who = np.full(n, -1)

    def offer(i):
        p = owner[i]
        better = (sim[i] > best) & (owner < 0)
        best[better] = sim[i][better]
        who[better] = p

    for i in seeds:
        offer(i)
    while (owner < 0).any():
        u = int(np.where(owner < 0, best, -3.0).argmax())
        p = who[u]
        if p < 0:
            break
        owner[u] = p
        size[p] += 1
        if size[p] < capacity:
            offer(u)
        else:                                   # this person is full: find new owners
            stale = np.where((owner < 0) & (who == p))[0]
            open_nodes = np.array([i for i in range(n) if owner[i] >= 0 and size[owner[i]] < capacity])
            best[stale], who[stale] = -2.0, -1
            for s in stale:
                if len(open_nodes):
                    j = open_nodes[sim[s, open_nodes].argmax()]
                    best[s], who[s] = sim[s, j], owner[j]
    return owner


def check():
    total = agree = known_total = known_right = 0
    for folder in sorted(data.iterdir()):
        files = sorted(folder.glob('*.jpg'))
        x = np.stack([vector(p) for p in files])
        sim = x @ x.T
        np.fill_diagonal(sim, -2)
        named = {}
        for i, p in enumerate(files):
            m = re.match(r'^(\d+)(?: \((\d+)\))?\.jpg$', p.name)
            if m:
                named[i] = (int(m[1]), int(m[2] or 1))
        low = {i: person for i, (s, person) in named.items() if s <= 28}
        high = {i: person for i, (s, person) in named.items() if s >= 30}
        a, b = grow(sim, low), grow(sim, high)
        renamed = [i for i in range(len(files)) if i not in named]
        same = sum(a[i] == b[i] for i in renamed)
        # slices the second start did not see (26 to 28) have known answers
        hidden = [i for i in low]
        right = sum(b[i] == low[i] for i in hidden)
        print(f'{folder.name:18s} renamed files agreeing: {100 * same / len(renamed):5.1f}%   '
              f'hidden known files placed correctly: {100 * right / len(hidden):5.1f}%')
        total += len(renamed)
        agree += same
        known_total += len(hidden)
        known_right += right
    print(f'ALL: agreement {100 * agree / total:.1f}% of {total} renamed files; '
          f'known files placed correctly {100 * known_right / known_total:.1f}%')


if __name__ == '__main__':
    check()
