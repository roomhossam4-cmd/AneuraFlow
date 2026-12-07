from PIL import Image, ImageDraw
import os

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "assets", "siteimg") + os.sep
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "figures") + os.sep
os.makedirs(OUT, exist_ok=True)


def load(n):
    return Image.open(SRC + n).convert("RGB")


def fit(im, w):
    r = w / im.width
    return im.resize((w, max(1, int(round(im.height * r)))), Image.LANCZOS)


def one(name, src, crop=None, w=1700):
    im = load(src)
    if crop:
        im = im.crop(crop)
    im = fit(im, w)
    im.save(OUT + name, optimize=True)
    print(name, im.size)


def pair(name, items, w=1700, gap=18, labels=("(a)", "(b)")):
    ims = []
    for src, crop in items:
        im = load(src)
        if crop:
            im = im.crop(crop)
        ims.append(im)
    hh = min(i.height for i in ims)
    ims = [i.crop((0, 0, i.width, hh)) for i in ims]
    cw = (w - gap * (len(ims) - 1)) // len(ims)
    ims = [fit(i, cw) for i in ims]
    H = max(i.height for i in ims) + 26
    sh = Image.new("RGB", (w, H), "white")
    d = ImageDraw.Draw(sh)
    x = 0
    for k, i in enumerate(ims):
        d.text((x + 6, 6), labels[k], fill=(30, 30, 30))
        sh.paste(i, (x, 24))
        x += cw + gap
    sh.save(OUT + name, optimize=True)
    print(name, sh.size)


def trio(name, items, w=1700, gap=14):
    ims = []
    for src, crop in items:
        im = load(src)
        if crop:
            im = im.crop(crop)
        ims.append(im)
    hh = min(i.height for i in ims)
    ims = [i.crop((0, 0, i.width, hh)) for i in ims]
    cw = (w - gap * 2) // 3
    ims = [fit(i, cw) for i in ims]
    H = max(i.height for i in ims) + 26
    sh = Image.new("RGB", (w, H), "white")
    d = ImageDraw.Draw(sh)
    x = 0
    for k, i in enumerate(ims):
        d.text((x + 6, 6), "(%s)" % "abc"[k], fill=(30, 30, 30))
        sh.paste(i, (x, 24))
        x += cw + gap
    sh.save(OUT + name, optimize=True)
    print(name, sh.size)


one("s01_home.png", "web-000.png", (0, 0, 2880, 1980))
one("s02_velocity.png", "web-001.png")
pair("s03_wss_views.png", [("web-002.png", None), ("web-003.png", None)])
one("s04_computed_wss.png", "web-004.png", (0, 0, 2880, 2560))
one("s05_verify.png", "web-005.png")
one("s06_vr_page.png", "web-006.png")
one("s07_vr_stereo.png", "web-016.png")
pair("s08_vr_views.png", [("web-014.png", (950, 520, 1950, 1060)), ("web-015.png", (950, 520, 1950, 1060))])
pair("s09_model1.png", [("web-011.png", None), ("web-012.png", (0, 0, 2000, 2100))])
pair("s10_uploads.png", [("web-007.png", None), ("web-008.png", None)])
