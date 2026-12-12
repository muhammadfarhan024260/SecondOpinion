"""Choice A: the same pictures, split two ways, to measure what leakage adds.

Two sets of pictures:
  full : all 6,400; the person behind a renamed file is recovered (recover_people.grow)
  small: only the 1,279 files whose name shows the person ("S (P).jpg", "S.jpg" = person 1)
The image-split control for "full" is the set of 120-epoch runs of alzheimer.py.

  person: all pictures of one person go into ONE of train / validation / test
  image : the usual split by picture, on the same files (the control)

Moderate has only 2 people: one is used for training, one for testing, none for
validation, so its score says very little.

    python experiments/person_split.py
"""
import json
import re
import sys
import types
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import alzheimer as az  # noqa: E402
from recover_people import grow, vector  # noqa: E402

OUT = az.ROOT / 'experiments' / 'runs' / 'person'


def named_files():
    paths, labels, people = [], [], []
    for label, name in enumerate(az.CLASSES):
        for p in sorted((az.DATA_DIR / name).glob('*.jpg')):
            m = re.match(r'^(\d+)(?: \((\d+)\))?\.jpg$', p.name)
            if m:
                paths.append(p)
                labels.append(label)
                people.append((label, int(m[2] or 1)))
    return paths, np.array(labels), people


def all_files():
    """Every picture with its person: numbered files are the seeds, the rest are grown."""
    paths, labels, people = [], [], []
    for label, name in enumerate(az.CLASSES):
        files = sorted((az.DATA_DIR / name).glob('*.jpg'))
        x = np.stack([vector(f) for f in files])
        sim = x @ x.T
        np.fill_diagonal(sim, -2)
        named = {}
        for i, f in enumerate(files):
            m = re.match(r'^(\d+)(?: \((\d+)\))?\.jpg$', f.name)
            if m:
                named[i] = int(m[2] or 1)
        owner = grow(sim, named)
        sizes = np.unique(owner, return_counts=True)[1]
        print(f'{name}: {len(sizes)} people, {sizes.min()} to {sizes.max()} pictures each', flush=True)
        paths += files
        labels += [label] * len(files)
        people += [(label, int(p)) for p in owner]
    return paths, np.array(labels), people


def split_by_person(labels, people, seed):
    rng = np.random.default_rng(seed)
    part = {}
    for label in range(len(az.CLASSES)):
        ids = sorted({p for p in people if p[0] == label})
        rng.shuffle(ids)
        n_test = max(1, round(0.15 * len(ids)))
        n_val = round(0.15 * len(ids))
        for k, person in enumerate(ids):
            part[person] = 'test' if k < n_test else 'val' if k < n_test + n_val else 'train'
    where = np.array([part[p] for p in people])
    return [np.where(where == s)[0] for s in ('train', 'val', 'test')]


def split_by_image(labels, people, seed):
    index = np.arange(len(labels))
    train, rest = train_test_split(index, test_size=0.30, stratify=labels, random_state=seed)
    val, test = train_test_split(rest, test_size=0.50, stratify=labels[rest], random_state=seed)
    return train, val, test


def make_loader(files, how, seed):
    def load_split():
        paths, labels, people = files
        x = torch.from_numpy(np.stack([az.read_image(p) for p in paths])).unsqueeze(1)
        y = torch.from_numpy(labels)
        tr, va, te = {'person': split_by_person, 'image': split_by_image}[how](labels, people, seed)
        shared = {people[i] for i in tr} & {people[i] for i in te}
        assert how != 'person' or not shared
        mean, std = x[tr].mean().item(), x[tr].std().item()
        # baseline with no learning: copy the label of the most similar training picture
        v = x.flatten(1) - x.flatten(1).mean(1, keepdim=True)
        v = v / v.norm(dim=1, keepdim=True)
        copied = y[tr][(v[te] @ v[tr].T).argmax(1)]
        info = {
            'exact_duplicates_removed': 0, 'split': how, 'seed': seed,
            'people_in_both_train_and_test': len(shared),
            'copy_nearest_accuracy': float((copied == y[te]).float().mean()),
            'counts': {s: {c: int((y[i] == k).sum()) for k, c in enumerate(az.CLASSES)}
                       for s, i in (('train', tr), ('val', va), ('test', te))},
            'train_mean': mean, 'train_std': std,
            'test_files': [str(paths[i].relative_to(az.ROOT)) for i in te],
        }
        return x, y, tr, va, te, mean, std, info
    return load_split


def scores(y, p):
    pred = p.argmax(1)
    present = np.unique(y)          # validation has no Moderate person
    return {
        'accuracy': accuracy_score(y, pred),
        'macro_f1': f1_score(y, pred, labels=present, average='macro'),
        'macro_auc': float(roc_auc_score(y, p, multi_class='ovr', average='macro'))
        if len(present) == p.shape[1] else 0.0,
    }


def main():
    az.scores = scores
    table = []
    everything, named = all_files(), named_files()
    plans = [('full', everything, 'person')] + [('small', named, h) for h in ('person', 'image')]
    for data, files, how in plans:
        for seed in (0, 1, 2):
            az.load_split = make_loader(files, how, seed)
            for model in (0, 1, 2):
                az.OUT_DIR = OUT / f'{data}-{how}' / f'seed{seed}'
                az.OUT_DIR.mkdir(parents=True, exist_ok=True)
                print('=====', data, how, 'split, seed', seed, 'model', model, flush=True)
                az.train(types.SimpleNamespace(model=model, seed=seed, epochs=120, lr=1e-3))
                r = json.loads((az.OUT_DIR / f'metrics{model}.json').read_text())
                copy = json.loads((az.OUT_DIR / 'split.json').read_text())['copy_nearest_accuracy']
                table.append((data, how, seed, model, r['accuracy'], r['macro_f1'], copy))
                print('FAIR', data, how, 'seed', seed, 'model', model,
                      'test acc %.4f macro-F1 %.4f copy-nearest %.4f' % table[-1][4:], flush=True)
    for data, _, how in plans:
        for model in (0, 1, 2):
            rows = np.array([r[4:] for r in table if r[:2] == (data, how) and r[3] == model])
            print('MEAN', data, how, 'model', model, 'acc %.4f f1 %.4f copy-nearest %.4f' % tuple(rows.mean(0)),
                  'acc sd %.4f' % rows[:, 0].std(ddof=1))
    print('FAIR TEST DONE')


if __name__ == '__main__':
    main()
