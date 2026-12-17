#!/usr/bin/env python3
"""Build a vCard 3.0 (.vcf) and a black-and-white QR SVG for laser engraving.

Usage:   python build_card.py [config.toml]

Needs Python 3.11+ and:   pip install segno pillow potracer numpy
Recommended (face-aware photo crop + QR self-check):
                          pip install opencv-python-headless cairosvg
"""
from __future__ import annotations

import base64
import sys
import tomllib
from io import BytesIO
from pathlib import Path

import numpy as np
import potrace
import segno
from PIL import Image, ImageOps, ImageStat


# ---------------------------------------------------------------- helpers
def resolve(base: Path, p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else base / q


def need_file(base: Path, p: str, key: str) -> Path:
    """Resolve a config path and stop with a clear message if it does not exist."""
    path = resolve(base, p)
    if not path.is_file():
        sys.exit(f"Config key '{key}' points to a file that does not exist: {path}")
    return path


def esc(v: str) -> str:
    """Escape a vCard 3.0 text value."""
    return (v.replace("\\", "\\\\").replace("\n", "\\n")
             .replace(",", "\\,").replace(";", "\\;"))


def fold(line: str, max_octets: int = 75) -> str:
    """Fold a line to <=75 UTF-8 octets; continuations start with one space."""
    if len(line.encode("utf-8")) <= max_octets:
        return line
    parts, cur, cur_b, limit = [], [], 0, max_octets
    for ch in line:
        b = len(ch.encode("utf-8"))
        if cur and cur_b + b > limit:
            parts.append("".join(cur))
            cur, cur_b, limit = [ch], b, max_octets - 1
        else:
            cur.append(ch)
            cur_b += b
    if cur:
        parts.append("".join(cur))
    return "\r\n ".join(parts)


# ---------------------------------------------------------------- photo
def face_square(im: Image.Image, scale: float, down: float):
    """Return a square crop box (l, t, r, b) around the largest face, or None.

    scale: square side as a multiple of the face width (bigger = more shoulders).
    down:  shift of the square centre below the face centre, in face heights.
    Needs opencv; returns None if it is missing or no face is found.
    """
    try:
        import cv2
    except ImportError:
        return None
    xml = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    if not xml.is_file():
        return None
    cascade = cv2.CascadeClassifier(str(xml))
    if cascade.empty():
        return None
    gray = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2GRAY)
    m = min(im.size)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5,
                                     minSize=(m // 12, m // 12))
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    side = min(int(round(w * scale)), im.width, im.height)
    cx, cy = x + w / 2, y + h / 2 + h * down
    left = int(round(min(max(cx - side / 2, 0), im.width - side)))
    top = int(round(min(max(cy - side / 2, 0), im.height - side)))
    return left, top, left + side, top + side


def subject_square(im: Image.Image, margin: float = 0.08):
    """Square crop box around the subject when the background is a plain colour.

    Works without opencv (e.g. cut-out portraits, studio backdrops). Returns None
    for busy backgrounds, where the subject cannot be told apart from the scene.
    """
    a = np.asarray(im).astype(int)
    h, w = a.shape[:2]
    k = max(4, min(h, w) // 50)
    corners = np.concatenate([a[:k, :k].reshape(-1, 3), a[:k, -k:].reshape(-1, 3),
                              a[-k:, :k].reshape(-1, 3), a[-k:, -k:].reshape(-1, 3)])
    if corners.std(axis=0).max() > 12:
        return None  # background is not uniform
    diff = np.abs(a - np.median(corners, axis=0)).sum(axis=2) > 60
    cols = np.where(diff.sum(axis=0) >= 3)[0]
    rows = np.where(diff.sum(axis=1) >= 3)[0]
    if len(cols) == 0 or len(rows) == 0:
        return None
    l, r, t, b = cols[0], cols[-1] + 1, rows[0], rows[-1] + 1
    if (r - l) > 0.9 * w and (b - t) > 0.9 * h:
        return None  # subject fills the frame, nothing to crop away
    side = int(min(max(r - l, b - t) * (1 + 2 * margin), w, h))
    left = int(round(min(max((l + r) / 2 - side / 2, 0), w - side)))
    top = int(round(min(max(t - margin * side, 0), h - side)))
    return left, top, left + side, top + side


def make_photo_b64(path: Path, ph: dict) -> str:
    """Crop (auto or manual), resize to a square JPEG and return it as base64.

    photo.crop = "auto" (default)  -> 1) around the face (opencv), else 2) around
                                      the subject on a plain background, else
                                      3) centred crop using photo.focus
    photo.crop = [l, t, r, b]       -> manual pixel box (checked against the image)
    """
    size = int(ph.get("size", 300))
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im).convert("RGB")

    box = None
    crop = ph.get("crop", "auto")
    if isinstance(crop, (list, tuple)):
        l, t, r, b = crop
        if 0 <= l < r <= im.width and 0 <= t < b <= im.height:
            box = (l, t, r, b)
        else:
            print(f"WARNING: photo.crop {list(crop)} is outside the image "
                  f"({im.width}x{im.height}); using automatic crop instead.")
    if box is None:
        box = face_square(im, float(ph.get("face_scale", 2.8)),
                          float(ph.get("face_down", 0.35)))
        if box is None:
            box = subject_square(im)
        if box is None:
            print("Photo: no face or plain-background subject found; using a centred "
                  "crop. Set photo.crop = [l, t, r, b] or tune photo.focus.")
    if box is not None:
        im = im.crop(box)

    # Square crop -> plain resize; otherwise cover-fit around the focus point.
    im = ImageOps.fit(im, (size, size), Image.Resampling.LANCZOS,
                      centering=tuple(ph.get("focus", [0.5, 0.3])))

    if ImageStat.Stat(im.convert("L")).mean[0] < 8:
        print("WARNING: the processed photo is almost completely black. "
              "Check photo.path and photo.crop.")

    buf = BytesIO()
    im.save(buf, "JPEG", quality=int(ph.get("quality", 85)),
            optimize=True, progressive=False)
    return base64.b64encode(buf.getvalue()).decode("ascii")


# ---------------------------------------------------------------- vCard
def build_vcard(cfg: dict, base: Path) -> bytes:
    p, c = cfg["person"], cfg["company"]
    first, last = p["first_name"], p["last_name"]
    L = ["BEGIN:VCARD", "VERSION:3.0",
         f"N:{esc(last)};{esc(first)};;;",
         f"FN:{esc(first)} {esc(last)}",
         f"ORG:{esc(c['name'])}"]
    if p.get("title"):
        L.append(f"TITLE:{esc(p['title'])}")
    if p.get("mobile"):
        L.append(f"TEL;TYPE=CELL,VOICE:{p['mobile']}")
    if p.get("office"):
        L.append(f"TEL;TYPE=WORK,VOICE:{p['office']}")
    if p.get("email"):
        L.append(f"EMAIL;TYPE=INTERNET,WORK:{p['email']}")
    if any(c.get(k) for k in ("street", "city", "zip", "country")):
        L.append("ADR;TYPE=WORK:;;" + ";".join(
            esc(c.get(k, "")) for k in ("street", "city")) +
            ";;" + ";".join(esc(c.get(k, "")) for k in ("zip", "country")))
    if c.get("website"):
        L.append(f"URL;TYPE=WORK:{c['website']}")
    if p.get("linkedin"):
        L += [f"item1.URL:{p['linkedin']}", "item1.X-ABLabel:LinkedIn"]
    if cfg.get("photo", {}).get("path"):
        photo = need_file(base, cfg["photo"]["path"], "photo.path")
        L.append(f"PHOTO;ENCODING=b;TYPE=JPEG:{make_photo_b64(photo, cfg['photo'])}")
    L.append("END:VCARD")
    return ("\r\n".join(fold(x) for x in L) + "\r\n").encode("utf-8")


# ---------------------------------------------------------------- QR + logo
def trace_logo(path: Path, style: str, threshold: int):
    """Vectorise the light lettering of the logo. Returns (svg path d, width, height)."""
    up = 4
    im = Image.open(path).convert("RGB")
    im = im.resize((im.width * up, im.height * up), Image.Resampling.LANCZOS)
    w, h = im.size
    light = (np.asarray(im).astype(int) > threshold).all(axis=2)
    curves = potrace.Bitmap(light).trace(turdsize=20, alphamax=1.0,
                                         opttolerance=0.4)

    def pt(q):
        return f"{q.x:.1f} {q.y:.1f}"

    d = []
    for c in curves:
        xs = [c.start_point.x] + [s.end_point.x for s in c.segments]
        ys = [c.start_point.y] + [s.end_point.y for s in c.segments]
        if max(xs) - min(xs) > 0.9 * w and max(ys) - min(ys) > 0.9 * h:
            continue  # full-frame contour, not lettering
        d.append(f"M{pt(c.start_point)}")
        for s in c.segments:
            if s.is_corner:
                d.append(f"L{pt(s.c)}L{pt(s.end_point)}")
            else:
                d.append(f"C{pt(s.c1)} {pt(s.c2)} {pt(s.end_point)}")
        d.append("Z")
    if not d:
        sys.exit("No lettering found in the logo: adjust qr.logo_threshold.")
    if style == "block":
        d.insert(0, f"M0 0H{w}V{h}H0Z")  # black square; lettering becomes holes
    elif style != "text":
        sys.exit('qr.logo_style must be "block" or "text".')
    return " ".join(d), w, h


def build_qr_svg(cfg: dict, base: Path, url: str) -> str:
    q = cfg.get("qr", {})
    border = int(q.get("quiet_zone", 4))
    logo_m = int(q.get("logo_modules", 9))
    pad = int(q.get("logo_padding", 1))
    size_mm = q.get("size_mm", 50)

    qr = segno.make(url, error="h", micro=False)
    m = [list(r) for r in qr.matrix]
    n = len(m)
    if logo_m % 2 == 0:
        sys.exit("qr.logo_modules must be odd so the logo sits exactly in the centre.")
    c0 = (n - logo_m) // 2
    lo, hi = c0 - pad, c0 + logo_m + pad
    if lo < 9:
        sys.exit("Logo would touch the finder patterns: reduce logo_modules/logo_padding "
                 "or use a longer URL.")
    frac = (hi - lo) ** 2 / n ** 2
    if frac > 0.15:
        print(f"WARNING: logo clears {frac:.0%} of the code, scanning may be unreliable.")

    mods = "".join(f"M{x + border} {y + border}h1v1h-1z"
                   for y in range(n) for x in range(n)
                   if m[y][x] and not (lo <= x < hi and lo <= y < hi))

    logo = need_file(base, cfg["company"]["logo"], "company.logo")
    d, w, h = trace_logo(logo, q.get("logo_style", "block"),
                         int(q.get("logo_threshold", 200)))
    s = logo_m / max(w, h)
    tx = c0 + border + (logo_m - w * s) / 2
    ty = c0 + border + (logo_m - h * s) / 2
    total = n + 2 * border
    title = f"{cfg['person']['first_name']} {cfg['person']['last_name']} vCard QR"
    return f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{size_mm}mm" height="{size_mm}mm" viewBox="0 0 {total} {total}">
  <title>{title}</title>
  <rect width="{total}" height="{total}" fill="#fff"/>
  <path fill="#000" shape-rendering="crispEdges" d="{mods}"/>
  <path fill="#000" fill-rule="evenodd" transform="translate({tx:.4f} {ty:.4f}) scale({s:.8f})" d="{d}"/>
</svg>
'''


def verify(svg_path: Path, url: str) -> None:
    try:
        import cairosvg
        import cv2
    except ImportError:
        print("Self-check skipped (pip install cairosvg opencv-python-headless to enable).")
        return
    png = svg_path.with_suffix(".check.png")
    cairosvg.svg2png(url=str(svg_path), write_to=str(png), output_width=1000,
                     output_height=1000, background_color="white")
    got, _, _ = cv2.QRCodeDetector().detectAndDecode(cv2.imread(str(png)))
    png.unlink()
    print("Self-check:", "OK, QR decodes to the URL." if got == url
          else f"FAILED, decoded {got!r}")


# ---------------------------------------------------------------- main
def main() -> None:
    cfg_path = Path(sys.argv[1] if len(sys.argv) > 1 else "config.toml").resolve()
    if not cfg_path.is_file():
        sys.exit(f"Config file not found: {cfg_path}")
    with open(cfg_path, "rb") as fh:
        cfg = tomllib.load(fh)
    base = cfg_path.parent

    out = resolve(base, cfg.get("output", {}).get("dir", "out"))
    out.mkdir(parents=True, exist_ok=True)
    name = cfg["output"]["basename"]
    url = cfg["hosting"]["base_url"].rstrip("/") + f"/{name}.vcf"

    vcf = out / f"{name}.vcf"
    vcf.write_bytes(build_vcard(cfg, base))
    svg = out / f"{name}_qr.svg"
    svg.write_text(build_qr_svg(cfg, base, url), encoding="utf-8")

    print(f"vCard : {vcf}\nQR SVG: {svg}\nQR URL: {url}")
    verify(svg, url)


if __name__ == "__main__":
    main()
