"""Can similarity alone tell which scans belong to one person? Checked on the files whose
name shows the person: "S (P).jpg" = slice S of person P, plain "S.jpg" = person 1."""
import re
from pathlib import Path
import numpy as np
from PIL import Image

data = Path(__file__).resolve().parent.parent / 'data' / 'OriginalDataset'
rows, person, slice_ = [], [], []
for folder in sorted(data.iterdir()):
    for p in sorted(folder.glob('*.jpg')):
        m = re.match(r'^(\d+)(?: \((\d+)\))?\.jpg$', p.name)
        if m:
            v = np.asarray(Image.open(p).convert('L').resize((64, 64), Image.BOX), dtype='float32').ravel()
            v -= v.mean()
            rows.append(v / np.linalg.norm(v))
            person.append((folder.name, int(m[2] or 1)))
            slice_.append(int(m[1]))
x = np.stack(rows)
sim = x @ x.T
np.fill_diagonal(sim, -2)
near = sim.argmax(1)
print('files with a known person:', len(person), '| people:', len(set(person)))
print('most similar picture is the same person: %.1f%%'
      % (100 * np.mean([person[i] == person[j] for i, j in enumerate(near)])))

# give every renamed file the person of its most similar numbered file, within its class folder
count = {p: n for p, n in __import__('collections').Counter(person).items()}
unsure = total = 0
for folder in sorted(data.iterdir()):
    known = [i for i, p in enumerate(person) if p[0] == folder.name]
    for p in sorted(folder.glob('*.jpg')):
        if not re.match(r'^(\d+)(?: \((\d+)\))?\.jpg$', p.name):
            v = np.asarray(Image.open(p).convert('L').resize((64, 64), Image.BOX), dtype='float32').ravel()
            v -= v.mean()
            s = x[known] @ (v / np.linalg.norm(v))
            order = np.argsort(s)[::-1]
            first = person[known[order[0]]]
            count[first] += 1
            unsure += sum(person[known[i]] == first for i in order[:3]) < 3
            total += 1
    n = [c for k, c in count.items() if k[0] == folder.name]
    print(f'{folder.name}: {len(n)} people, pictures per person min {min(n)} median {int(np.median(n))} max {max(n)}')
print('renamed files: %d, of which the 3 closest matches disagree: %.1f%%' % (total, 100 * unsure / total))
