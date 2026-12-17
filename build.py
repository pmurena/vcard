#!/usr/bin/env python3
"""Build a vCard 3.0 (.vcf) and a black-and-white QR SVG for laser engraving.

Usage:   python build_card.py [config.toml]

Needs Python 3.11+ and:   pip install segno pillow potracer numpy
Optional self-check:      pip install cairosvg opencv-python-headless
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
from PIL import Image, ImageOps


# ---------------------------------------------------------------- helpers
def resolve(base: Path, p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else base / q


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


# ---------------------------------------------------------------- vCard
def make_photo_b64(path: Path, ph: dict) -> str:
    size = int(ph.get("size", 300))
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im).convert("RGB")
    if ph.get("crop"):
        im = im.crop(tuple(ph["crop"]))
    im = ImageOps.fit(im, (size, size), Image.Resampling.LANCZOS,
                      centering=tuple(ph.get("focus", [0.5, 0.5])))
    buf = BytesIO()
    im.save(buf, "JPEG", quality=int(ph.get("quality", 85)),
            optimize=True, progressive=False)
    return base64.b64encode(buf.getvalue()).decode("ascii")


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
        b64 = make_photo_b64(resolve(base, cfg["photo"]["path"]), cfg["photo"])
        L.append(f"PHOTO;ENCODING=b;TYPE=JPEG:{b64}")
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

    d, w, h = trace_logo(resolve(base, cfg["company"]["logo"]),
                         q.get("logo_style", "block"),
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
