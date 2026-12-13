"""Puts the hosted version of the website together in web/dist.

    python web/export.py      first, to make web/models
    python web/build.py

app/index.html stays the only copy of the page. The few places that asked the Python
server for a file are pointed at a ready-made file instead.
The runtime files in web/vendor/ort come from the npm package onnxruntime-web 1.31.1 (dist folder).
"""
import json
import shutil
import sys
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / 'web'
DIST = WEB / 'dist'
sys.path[:0] = [str(ROOT), str(ROOT / 'app')]
import server  # noqa: E402


def change(text, old, new):
    assert text.count(old) == 1, f'page changed, update build.py: {old[:60]}'
    return text.replace(old, new)


def copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def main():
    DIST.mkdir(exist_ok=True)
    for old in DIST.iterdir():          # start clean, but keep the link to the Vercel project
        if old.name != '.vercel':
            shutil.rmtree(old) if old.is_dir() else old.unlink()
    server.load_everything()

    page = (ROOT / 'app' / 'index.html').read_text(encoding='utf-8')
    page = change(page, "fetch('/api/info')", "fetch('/info.json')")
    page = change(page, "i.src='/api/sample?id='+s.id;", "i.src='/samples/'+s.id+'.png';")
    page = change(page, "i.src='/api/figure?kind='+kind+'&model='+m[name].number;", "i.src='/figures/'+kind+m[name].number+'.png';")
    page = change(page, 'placeholder="Type the report number, for example SO-SC-261212-1A2B-3C4D, or paste the report link"',
                  'placeholder="Paste the report link, or scan its code with your phone"')
    page = change(page, '<script src="/vendor/qrcode.js"></script>',
                  '<script src="/vendor/qrcode.js"></script>\n<script src="/vendor/ort/ort.wasm.min.js"></script>\n<script src="/static-api.js"></script>')
    (DIST / 'app.html').write_text(page, encoding='utf-8')
    landing = (ROOT / 'app' / 'landing.html').read_text(encoding='utf-8')
    landing = change(landing, 'src="/api/sample?id=0"', 'src="/samples/0.png"')
    landing = change(landing, "fetch('/api/info')", "fetch('/info.json')")
    (DIST / 'index.html').write_text(landing, encoding='utf-8')

    for font in ('Geist.woff2', 'BigShouldersDisplay.woff2'):
        copy(ROOT / 'app' / 'fonts' / font, DIST / 'fonts' / font)
    copy(ROOT / 'app' / 'vendor' / 'qrcode.js', DIST / 'vendor' / 'qrcode.js')
    for name in ('ort.wasm.min.js', 'ort-wasm-simd-threaded.mjs', 'ort-wasm-simd-threaded.wasm'):
        copy(WEB / 'vendor' / 'ort' / name, DIST / 'vendor' / 'ort' / name)
    for number in server.NAMES:
        copy(WEB / 'models' / f'model{number}.onnx', DIST / 'models' / f'model{number}.onnx')
        for kind in ('confusion', 'roc', 'curves'):
            copy(ROOT / 'results' / 'seed0' / f'{kind}{number}.png', DIST / 'figures' / f'{kind}{number}.png')
    (DIST / 'samples').mkdir()
    for index, path in enumerate(server.State.samples):
        Image.open(path).convert('L').save(DIST / 'samples' / f'{index}.png')
    (DIST / 'info.json').write_text(json.dumps(server.summary()), encoding='utf-8')
    noise = torch.randn((1, 1, 128, 128), generator=torch.Generator().manual_seed(123))
    (DIST / 'noise.bin').write_bytes(noise.numpy().astype('<f4').tobytes())
    copy(WEB / 'static-api.js', DIST / 'static-api.js')
    for name in ('_signing.js', 'sign.js', 'verify.js'):
        copy(WEB / 'api' / name, DIST / 'api' / name)
    copy(WEB / 'vercel.json', DIST / 'vercel.json')
    for name in ('og.png', 'apple-touch-icon.png', 'favicon.ico', 'robots.txt', 'sitemap.xml'):
        copy(WEB / 'seo' / name, DIST / name)

    size = sum(p.stat().st_size for p in DIST.rglob('*') if p.is_file())
    biggest = max((p for p in DIST.rglob('*') if p.is_file()), key=lambda p: p.stat().st_size)
    print(f'{len(server.State.samples)} sample scans | site is {size / 1e6:.0f} MB | '
          f'largest file {biggest.name} {biggest.stat().st_size / 1e6:.1f} MB')


if __name__ == '__main__':
    main()
