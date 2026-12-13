"""Draws the link-preview picture (og.png) and the icons. Run after web/build.py:  python web/seo/make_card.py"""
import base64
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent


def data(path, kind):
    return f'data:{kind};base64,' + base64.b64encode(path.read_bytes()).decode()


FONTS = ''.join(f"@font-face{{font-family:{n};src:url({data(ROOT / 'app' / 'fonts' / f, 'font/woff2')})}}"
                for n, f in (('Display', 'BigShouldersDisplay.woff2'), ('Sans', 'Geist.woff2')))
MARK = '<div class="mark"><i></i><i></i><i></i><i></i></div>'
CSS = FONTS + """
body{margin:0;width:1200px;height:630px;background:#000055;color:#fff;font-family:Sans;display:flex;align-items:center;justify-content:space-between;padding:0 72px;box-sizing:border-box}
.mark{display:grid;grid-template-columns:repeat(2,20px);gap:5px}.mark i{width:20px;height:20px;border-radius:5px;background:#fff}.mark i:nth-child(2),.mark i:nth-child(3){opacity:.45}
.brand{display:flex;align-items:center;gap:18px;font:800 40px Display;letter-spacing:.08em;text-transform:uppercase}
h1{font:800 102px/.95 Display;text-transform:uppercase;margin:44px 0 28px}
p{margin:0;font-size:29px;line-height:1.45;color:#D6D9F2}small{display:block;margin-top:34px;font-size:21px;color:#9DA3D0}
.film{background:#000;border:1px solid rgba(255,255,255,.22);border-radius:20px;padding:26px}.film img{display:block;width:352px;height:416px}
"""

if __name__ == '__main__':
    scan = data(ROOT / 'web' / 'dist' / 'samples' / '0.png', 'image/png')
    with sync_playwright() as p:
        browser = p.chromium.launch(channel='chrome')
        page = browser.new_page(viewport={'width': 1200, 'height': 630})
        page.set_content(f'<style>{CSS}</style><div><div class="brand">{MARK}Second Opinion</div>'
                         '<h1>One scan.<br>Three opinions.</h1><p>Alzheimer MRI classification:<br>three deep learning models compared</p>'
                         f'<small>Student project. Not for medical use.</small></div><div class="film"><img src="{scan}"></div>')
        page.evaluate('document.fonts.ready')
        page.wait_for_timeout(300)
        page.screenshot(path=HERE / 'og.png')
        page.set_viewport_size({'width': 180, 'height': 180})
        page.set_content('<style>body{margin:0;width:180px;height:180px;background:#000055;display:grid;place-items:center}'
                         'div{display:grid;grid-template-columns:repeat(2,50px);gap:12px}i{width:50px;height:50px;border-radius:12px;background:#fff}'
                         'i:nth-child(2),i:nth-child(3){opacity:.45}</style><div><i></i><i></i><i></i><i></i></div>')
        page.screenshot(path=HERE / 'apple-touch-icon.png')
        browser.close()
    Image.open(HERE / 'apple-touch-icon.png').save(HERE / 'favicon.ico', sizes=[(16, 16), (32, 32), (48, 48)])
    for name in ('og.png', 'apple-touch-icon.png', 'favicon.ico'):
        print(name, (HERE / name).stat().st_size // 1024, 'KB')
