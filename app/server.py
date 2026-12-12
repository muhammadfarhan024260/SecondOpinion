"""Second Opinion: a local web app for the three trained models.

Run from the project folder:   python app/server.py
Then open                      http://127.0.0.1:8000
Nothing leaves this computer and no internet is needed.
"""
import argparse
import base64
import io
import json
import math
import re
import statistics
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlparse

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / 'app')]
import alzheimer as az  # noqa: E402
import signing  # noqa: E402

NAMES = {0: 'ResNet baseline', 1: 'ConvNeXt V2', 2: 'Hybrid'}
UNSURE_BELOW = 0.70          # a warning only; the predicted class never changes
HEATMAP_LAYER = 13           # last block of stage 3 (8 x 8 feature map)
MAX_BYTES = 10 * 1024 * 1024
LOCK = Lock()                # one prediction at a time: Grad-CAM uses hooks


class State:
    results = ROOT / 'results'
    models = {}
    samples = []


def seeds():
    return sorted(p for p in State.results.glob('seed*') if p.is_dir())


def load_everything():
    """Models come from seed0. Sample scans are unseen TEST images only."""
    first = State.results / 'seed0'
    az.OUT_DIR = first
    State.models = {n: az.load_model(n) for n in NAMES if (first / f'model{n}.pt').exists()}
    split = first / 'split.json'
    files = json.loads(split.read_text())['test_files'] if split.exists() else []
    picked = []
    for cls in az.CLASSES:
        mine = [ROOT / f.replace('\\', '/') for f in files if Path(f.replace('\\', '/')).parent.name == cls]
        picked += [p for p in mine[:6] if p.exists()]
    State.samples = picked


def data_url(image, fmt='PNG'):
    buffer = io.BytesIO()
    image.save(buffer, fmt)
    return 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode()


def heatmap(model, x, index, scan):
    """Grad-CAM: which areas pushed the score of the chosen class up."""
    kept = {}
    hook = model.features[HEATMAP_LAYER].register_forward_hook(
        lambda module, inputs, output: kept.update(a=output))
    try:
        score = model(x.requires_grad_(True))[0, index]
        grad = torch.autograd.grad(score, kept['a'])[0]
    finally:
        hook.remove()
    cam = (grad.mean(dim=(2, 3), keepdim=True) * kept['a']).sum(1, keepdim=True).relu()
    cam = torch.nn.functional.interpolate(cam, size=scan.size[::-1], mode='bilinear', align_corners=False)
    cam = (cam / cam.max().clamp_min(1e-9))[0, 0].detach().numpy()
    base = np.asarray(scan.convert('RGB'), dtype='float32')
    colour = np.array([75, 85, 184], dtype='float32')      # NavCorp chart blue, #4B55B8
    # tint the head only (holes such as the ventricles included), not the empty black background
    head = ndimage.binary_fill_holes(np.asarray(scan) > 20)
    alpha = (0.75 * cam * head)[..., None]
    return data_url(Image.fromarray((base * (1 - alpha) + colour * alpha).astype('uint8')))


def judge(source, with_heatmaps):
    scan = Image.open(source).convert('L')
    raw = io.BytesIO()
    scan.save(raw, 'PNG')
    answers = []
    with LOCK:
        for number, (model, mean, std) in State.models.items():
            raw.seek(0)
            x = torch.from_numpy(az.read_image(raw))[None, None]
            start = time.perf_counter()
            p = az.probabilities(model, x, mean, std)[0]
            ms = 1000 * (time.perf_counter() - start)
            index = int(p.argmax())
            answer = {'model': NAMES[number], 'label': az.CLASSES[index], 'ms': round(ms),
                      'confidence': float(p[index]),
                      'probabilities': {c: float(v) for c, v in zip(az.CLASSES, p)}}
            if with_heatmaps:
                answer['heatmap'] = heatmap(model, (x - mean) / std, index, scan)
            answers.append(answer)
    reasons = []
    if len({a['label'] for a in answers}) > 1:
        reasons.append('the models disagree')
    if any(a['confidence'] < UNSURE_BELOW for a in answers):
        reasons.append(f'a model is less than {UNSURE_BELOW:.0%} confident')
    return {'scan': data_url(scan), 'answers': answers, 'unsure': reasons}


# how far each slider may go: the same kinds of damage the robustness tests use
LIMITS = {'noise': (0.0, 0.25), 'brightness': (-0.35, 0.35), 'rotation': (-60.0, 60.0), 'blur': (0, 6)}


def damage(x, noise, brightness, rotation, blur, seed=123):
    """x is one scan as the models see it, shape (1, 1, 128, 128), values 0 to 1."""
    turn = math.radians(rotation)
    theta = torch.tensor([[[math.cos(turn), -math.sin(turn), 0.0], [math.sin(turn), math.cos(turn), 0.0]]])
    grid = torch.nn.functional.affine_grid(theta, x.shape, align_corners=False)
    x = torch.nn.functional.grid_sample(x, grid, align_corners=False)
    for _ in range(int(blur)):
        x = torch.nn.functional.avg_pool2d(x, 3, stride=1, padding=1)
    x = x + brightness
    # the same noise pattern every time, so only its strength changes as the slider moves
    x = x + noise * torch.randn(x.shape, generator=torch.Generator().manual_seed(seed))
    return x.clamp(0, 1)


def stress(source, settings):
    scan = Image.open(source).convert('L')
    raw = io.BytesIO()
    scan.save(raw, 'PNG')
    raw.seek(0)
    values = {k: min(max(float(settings.get(k, 0)), low), high) for k, (low, high) in LIMITS.items()}
    x = damage(torch.from_numpy(az.read_image(raw))[None, None], **values)
    answers = []
    with LOCK:
        for number, (model, mean, std) in State.models.items():
            p = az.probabilities(model, x, mean, std)[0]
            index = int(p.argmax())
            answers.append({'model': NAMES[number], 'label': az.CLASSES[index], 'confidence': float(p[index])})
    shown = Image.fromarray((x[0, 0].numpy() * 255).round().astype('uint8')).resize(scan.size, Image.BILINEAR)
    return {'scan': data_url(shown), 'answers': answers}


def summary():
    """Mean and spread over every seed, read from the saved metrics files."""
    table = {}
    for number, name in NAMES.items():
        runs = [json.loads((s / f'metrics{number}.json').read_text())
                for s in seeds() if (s / f'metrics{number}.json').exists()]
        if not runs:
            continue

        def spread(get):
            values = [get(r) for r in runs]
            return [statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0]

        table[name] = {
            'number': number, 'runs': len(runs), 'parameters': runs[0]['parameters'],
            'metrics': {k: spread(lambda r: r[k]) for k in ('accuracy', 'macro_f1', 'macro_auc')},
            'per_class': {c: {k: spread(lambda r: r['report'][c][k])
                              for k in ('precision', 'recall', 'f1-score')} for c in az.CLASSES},
            'robustness': {t: spread(lambda r: r['robustness'][t]['accuracy'])
                           for t in runs[0]['robustness']},
        }
    split = State.results / 'seed0' / 'split.json'
    info = json.loads(split.read_text()) if split.exists() else {}
    return {'classes': az.CLASSES, 'models': table, 'counts': info.get('counts', {}),
            'duplicates': info.get('exact_duplicates_removed'),
            'samples': [{'id': i, 'truth': p.parent.name} for i, p in enumerate(State.samples)]}


class Handler(BaseHTTPRequestHandler):
    def send(self, body, kind='application/json', status=200):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        self.send_response(status)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass

    def do_GET(self):
        url = urlparse(self.path)
        query = parse_qs(url.query)
        try:
            # some PDF readers send the # of a report link as %23
            broken = re.fullmatch(r'/app%23verify(?:=|%3D)([\w.-]+)', self.path)
            if broken:
                self.send_response(302)
                self.send_header('Location', '/app#verify=' + broken[1])
                self.send_header('Content-Length', '0')
                self.end_headers()
            elif url.path in ('/', '/app'):
                page = {'/': 'landing.html', '/app': 'index.html'}[url.path]
                self.send((ROOT / 'app' / page).read_bytes(), 'text/html; charset=utf-8')
            elif url.path in ('/fonts/Geist.woff2', '/fonts/BigShouldersDisplay.woff2'):
                self.send((ROOT / 'app' / url.path[1:]).read_bytes(), 'font/woff2')
            elif url.path == '/vendor/qrcode.js':
                self.send((ROOT / 'app' / url.path[1:]).read_bytes(), 'text/javascript')
            elif url.path == '/api/info':
                self.send(summary())
            elif url.path == '/api/sample':
                image = Image.open(State.samples[int(query['id'][0])]).convert('L')
                buffer = io.BytesIO()
                image.save(buffer, 'PNG')
                self.send(buffer.getvalue(), 'image/png')
            elif url.path == '/api/figure':
                kind = {'confusion': 'confusion', 'roc': 'roc', 'curves': 'curves'}[query['kind'][0]]
                file = State.results / 'seed0' / f"{kind}{int(query['model'][0])}.png"
                self.send(file.read_bytes(), 'image/png')
            else:
                self.send({'error': 'not found'}, status=404)
        except (KeyError, IndexError, ValueError, FileNotFoundError):
            self.send({'error': 'not found'}, status=404)

    def do_POST(self):
        length = int(self.headers.get('Content-Length', 0))
        # only this page may ask, and only for reasonably small images
        local = self.headers.get('Content-Type', '').startswith('application/json')
        if self.path not in ('/api/judge', '/api/stress', '/api/sign', '/api/verify') or not local or not 0 < length <= MAX_BYTES:
            self.send({'error': 'Send one image smaller than 7 MB.'}, status=400)
            return
        try:
            body = json.loads(self.rfile.read(length))
            if self.path == '/api/sign':
                self.send({'token': signing.sign(body)})
                return
            if self.path == '/api/verify':
                found = signing.lookup(body['code']) if body.get('code') else signing.check(body['token'])
                self.send({'record': found})
                return
            truth = None
            if body.get('sample') is not None:
                source = State.samples[int(body['sample'])]
                truth = source.parent.name
            else:
                source = io.BytesIO(base64.b64decode(body['image'].split(',', 1)[-1]))
            if self.path == '/api/stress':
                result = stress(source, body)
            else:
                result = judge(source, bool(body.get('heatmaps', True)))
            result['truth'] = truth
            self.send(result)
        except Exception as problem:  # a broken file must not stop the demo
            self.send({'error': f'Could not read that image ({type(problem).__name__}).'}, status=400)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', default=str(ROOT / 'results'))
    parser.add_argument('--port', type=int, default=8000)
    # 127.0.0.1 keeps it private; a hosting service needs 0.0.0.0
    parser.add_argument('--host', default='127.0.0.1')
    args = parser.parse_args()
    State.results = Path(args.results).resolve()
    load_everything()
    if not State.models:
        sys.exit(f'No trained models found in {State.results / "seed0"}')
    print(f'{len(State.models)} models, {len(State.samples)} sample scans')
    print(f'Open http://127.0.0.1:{args.port}   (Ctrl+C to stop)', flush=True)
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == '__main__':
    main()
