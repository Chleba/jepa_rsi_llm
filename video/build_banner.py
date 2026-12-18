#!/usr/bin/env python3
"""Build the iconic 1920x768 Breadwen-35B-A3B Hugging Face & GitHub Header Banner.

Inspired by the warm editorial 1-bit Bayer-dithered poster aesthetic:
- Warm sourdough-gold canvas (#FAD97F) that pops on both light and dark HF/GitHub themes
- Crisp geometric bread-circuit emblem + Noto Sans editorial typography on the left
- Authentic 5px-grid 1-bit Bayer-dithered pixel-art rendering of our 3D faceted
  Breadwen sourdough-neural mascot on the right, framed by dithered white pixel clouds
  and golden-ochre wheat stalks along the bottom edge.
"""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageEnhance, ImageFilter

REPO = Path("/home/chleba/Documents/jepa_rsi_llm")
FONT_REG = "/usr/share/fonts/noto/NotoSans-Regular.ttf"
FONT_MED = "/usr/share/fonts/noto/NotoSans-Medium.ttf"
FONT_BOLD = "/usr/share/fonts/noto/NotoSans-Bold.ttf"
FONT_MONO = "/usr/share/fonts/TTF/JetBrainsMonoNerdFont-Medium.ttf"

# 4x4 Bayer matrix normalized to [0, 1)
BAYER4 = (
    np.array(
        [
            [0, 8, 2, 10],
            [12, 4, 14, 6],
            [3, 11, 1, 9],
            [15, 7, 13, 5],
        ],
        dtype=np.float32,
    )
    + 0.5
) / 16.0


def bayer_dither_mask(intensity_01: np.ndarray, scale: int = 5) -> np.ndarray:
    """Convert a [0..1] darkness map (1=ink, 0=empty) to crisp blocky 1-bit Bayer pixels."""
    h, w = intensity_01.shape
    gh, gw = max(1, h // scale), max(1, w // scale)
    pil_g = Image.fromarray((np.clip(intensity_01, 0, 1) * 255).astype(np.uint8), mode="L")
    small = np.asarray(pil_g.resize((gw, gh), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    yy, xx = np.indices((gh, gw))
    thresh = BAYER4[yy % 4, xx % 4]
    bits = (small > thresh).astype(np.uint8)
    # Upsample with nearest-neighbor for crisp pixel blocks
    up = np.repeat(np.repeat(bits, scale, axis=0), scale, axis=1)
    out = np.zeros((h, w), dtype=np.uint8)
    oh, ow = min(h, up.shape[0]), min(w, up.shape[1])
    out[:oh, :ow] = up[:oh, :ow]
    return out


def draw_pixel_cloud(canvas: np.ndarray, cx: int, cy: int, rx: int, ry: int, scale: int = 6) -> None:
    """Draw a soft Bayer-dithered white pixel cloud like retro editorial illustrations."""
    h, w, _ = canvas.shape
    y0, y1 = max(0, cy - ry - 20), min(h, cy + ry + 20)
    x0, x1 = max(0, cx - rx - 20), min(w, cx + rx + 20)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    # Multi-lobe cloud silhouette
    lobes = [
        (cx, cy, rx * 0.62, ry * 0.72),
        (cx - rx * 0.42, cy + ry * 0.16, rx * 0.48, ry * 0.52),
        (cx + rx * 0.44, cy + ry * 0.18, rx * 0.46, ry * 0.48),
        (cx - rx * 0.14, cy - ry * 0.28, rx * 0.44, ry * 0.56),
        (cx + rx * 0.18, cy - ry * 0.18, rx * 0.40, ry * 0.50),
    ]
    field = np.zeros_like(yy, dtype=np.float32)
    for lx, ly, lrx, lry in lobes:
        d = ((xx - lx) / lrx) ** 2 + ((yy - ly) / lry) ** 2
        field = np.maximum(field, np.clip(1.18 - d, 0.0, 1.0))
    # Flat cloud underside
    under = np.clip((cy + ry * 0.42 - yy) / (ry * 0.25), 0.0, 1.0)
    field *= under
    mask = bayer_dither_mask(field * 0.92, scale=scale)
    white = np.array([255, 252, 240], dtype=np.uint8)
    region = canvas[y0:y1, x0:x1]
    region[mask == 1] = white
    canvas[y0:y1, x0:x1] = region


def draw_pixel_wheat_field(canvas: np.ndarray, scale: int = 5) -> None:
    """Draw warm golden-ochre pixel grass/wheat stalks across the bottom edge."""
    h, w, _ = canvas.shape
    rng = np.random.default_rng(2026)
    ochre_dark = np.array([218, 173, 72], dtype=np.uint8)
    ochre_mid = np.array([232, 190, 92], dtype=np.uint8)

    # Fine bottom horizon grass
    for gx in range(0, w, scale):
        # Denser & taller on the right behind the mascot, subtle on the left
        right_boost = 1.0 if gx > int(w * 0.50) else 0.22
        if rng.random() > 0.36 * (1.0 + right_boost):
            continue
        gh = int(rng.integers(2, 12 if gx < w * 0.50 else 44)) * scale
        col = ochre_dark if rng.random() < 0.55 else ochre_mid
        lean = int(rng.choice([-1, 0, 0, 1]))
        for step in range(0, gh, scale):
            py = h - scale - step
            px = gx + lean * (step // (scale * 5)) * scale
            if 0 <= py < h - scale + 1 and 0 <= px < w - scale + 1:
                canvas[py:py + scale, px:px + scale] = col
        # Add wheat ear head on taller right-side stalks
        if gx > int(w * 0.52) and gh > 24 * scale and rng.random() < 0.55:
            top_y = max(0, h - gh)
            top_x = gx + lean * (gh // (scale * 5)) * scale
            for k in range(5):
                wy = top_y + k * scale
                for dx in (-scale, scale):
                    wx = top_x + dx
                    if 0 <= wy < h - scale and 0 <= wx < w - scale and (k % 2 == 0 or dx > 0):
                        canvas[wy:wy + scale, wx:wx + scale] = ochre_dark


def extract_mascot_dither_layer(hero_path: Path, target_w: int = 860, target_h: int = 680, scale: int = 5) -> np.ndarray:
    """Isolate the iconic faceted Breadwen loaf + orbital neural ring from hero_mascot.jpg
    and transform it into a razor-sharp 1-bit Bayer pixel-art ink mask."""
    src = Image.open(hero_path).convert("RGB")
    sw, sh = src.size
    # Crop generously around the floating loaf & complete orbital ring (zero edge clipping!)
    crop_box = (int(sw * 0.37), int(sh * 0.08), int(sw * 0.94), int(sh * 0.80))
    cropped = src.crop(crop_box)
    cropped = cropped.resize((target_w, target_h), Image.Resampling.LANCZOS)
    arr = np.asarray(cropped, dtype=np.float32) / 255.0

    # Separate the warm golden-bronze loaf from the cool cyan/violet orbital ring & dark background
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    warmth = np.clip((r - b) * 2.2, 0.0, 1.0)
    cool_ring = np.clip((b - r * 0.72) * 2.4, 0.0, 1.0)

    # Mask out lower glass plinth cleanly using a smooth diagonal/elliptical fade
    yy, xx = np.mgrid[0:target_h, 0:target_w]
    ny = (yy - target_h * 0.45) / (target_h * 0.47)
    nx = (xx - target_w * 0.50) / (target_w * 0.47)
    ellipse = np.clip(1.12 - (nx ** 2 + ny ** 2), 0.0, 1.0)
    # Trim faint table reflection at the very bottom
    table_cut = np.clip((target_h * 0.84 - yy) / (target_h * 0.16), 0.0, 1.0)
    fg_window = ellipse * table_cut

    # Edge detector on luminance for crisp crust facets, slash ridges, and circuit traces
    gray_img = Image.fromarray((np.clip(lum, 0, 1) * 255).astype(np.uint8), mode="L")
    edges = np.asarray(gray_img.filter(ImageFilter.FIND_EDGES), dtype=np.float32) / 255.0
    edges = np.clip(edges * 2.8, 0.0, 1.0)

    # Presence mask (loaf body OR glowing ring)
    is_loaf = np.clip((warmth * 1.4 + np.clip(lum - 0.12, 0, 1) * 1.8) * fg_window, 0.0, 1.0)
    is_ring = np.clip(cool_ring * 1.6 * fg_window, 0.0, 1.0)
    fg_mask = np.maximum(is_loaf, is_ring)

    # Airy editorial 1-bit ink shading (like woodcut/Quokka):
    # - Bright golden loaf top & bread slashes stay LIGHT (open yellow dots, 0.18–0.38 ink)
    # - Shaded crust facets go medium-dark checkerboard (0.50–0.75 ink)
    # - Sharp facet outlines, slash grooves & neural ring nodes go crisp deep ink (0.88–1.0)
    loaf_ink = (0.14 + 0.62 * np.clip(1.0 - lum * 1.15, 0.0, 1.0) + 0.58 * edges) * (is_loaf > 0.22)
    # Keep bright crust highlights and glowing cyan circuits open so facets read razor-sharp!
    loaf_ink = np.where((lum > 0.58) & (edges < 0.28), loaf_ink * 0.35, loaf_ink)

    # Delicate dotted orbital ring (lighter than solid black so it frames the loaf without overwhelming!)
    ring_ink = np.clip(cool_ring * 0.78 + edges * 0.45 * (cool_ring > 0.15), 0.0, 0.86) * fg_window

    ink_density = np.maximum(loaf_ink, ring_ink)
    ink_density = np.where(fg_mask > 0.18, np.clip(ink_density, 0.0, 0.96), 0.0)
    return bayer_dither_mask(ink_density, scale=scale)


def draw_emblem(draw: ImageDraw.ImageDraw, x: int, y: int, size: int = 34, color=(15, 18, 24)) -> None:
    """Minimalist geometric Breadwen loaf-circuit icon mark (top-left, like Maincode's mark)."""
    w, h = int(size * 1.25), int(size * 0.88)
    # Outer rounded frame
    draw.rounded_rectangle([x, y, x + w, y + h], radius=5, outline=color, width=3)
    # Three diagonal sourdough score / neural vector slashes inside
    for i in range(3):
        sx = x + int(w * (0.24 + i * 0.22))
        draw.line([(sx - 4, y + h - 7), (sx + 7, y + 7)], fill=color, width=3)


def build_banner(out_paths: list[Path]) -> None:
    W, H = 1920, 768
    bg_color = np.array([250, 217, 127], dtype=np.uint8)  # Warm sourdough-honey gold (#FAD97F)
    canvas = np.zeros((H, W, 3), dtype=np.uint8)
    canvas[:, :] = bg_color

    # 1. Soft dithered pixel clouds on upper-right sky
    draw_pixel_cloud(canvas, cx=1260, cy=105, rx=95, ry=34, scale=6)
    draw_pixel_cloud(canvas, cx=1120, cy=245, rx=165, ry=52, scale=6)
    draw_pixel_cloud(canvas, cx=1770, cy=285, rx=140, ry=44, scale=6)

    # 2. Pixel wheat stalks along bottom horizon
    draw_pixel_wheat_field(canvas, scale=5)

    # 3. 1-bit Bayer-dithered Breadwen 3D neural sourdough loaf + orbital ring on the right
    mascot_mask = extract_mascot_dither_layer(REPO / "video/assets/hero_mascot.jpg", target_w=880, target_h=680, scale=5)
    mx0, my0 = 1005, 52
    mh, mw = mascot_mask.shape
    ink_color = np.array([14, 17, 23], dtype=np.uint8)
    sub_region = canvas[my0:my0 + mh, mx0:mx0 + mw]
    sub_region[mascot_mask == 1] = ink_color
    canvas[my0:my0 + mh, mx0:mx0 + mw] = sub_region

    # 4. Crisp editorial typography on the left (matching Matilda's clean visual hierarchy!)
    img = Image.fromarray(canvas, mode="RGB")
    draw = ImageDraw.Draw(img)
    ink = (14, 17, 23)
    ink_soft = (42, 38, 28)

    # Top-left brand mark
    draw_emblem(draw, x=74, y=72, size=34, color=ink)
    f_brand = ImageFont.truetype(FONT_MED, 30)
    draw.text((130, 68), "Chleba Research", font=f_brand, fill=ink)

    # Perfectly measured release pill badge right next to brand
    f_pill = ImageFont.truetype(FONT_MONO if Path(FONT_MONO).exists() else FONT_MED, 18)
    pill_txt = "v5.1 · OPEN WEIGHTS"
    tb = draw.textbbox((0, 0), pill_txt, font=f_pill)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    px0, py0 = 398, 71
    px1, py1 = px0 + tw + 34, py0 + 36
    draw.rounded_rectangle([px0, py0, px1, py1], radius=18, outline=ink, width=2)
    draw.text((px0 + 17, py0 + (36 - th) // 2 - tb[1]), pill_txt, font=f_pill, fill=ink)

    # Hero model name
    f_title = ImageFont.truetype(FONT_MED, 104)
    draw.text((70, 365), "Breadwen-35B-A3B", font=f_title, fill=ink)

    # 2-line clean editorial subtitle
    f_sub = ImageFont.truetype(FONT_REG, 36)
    draw.text((74, 502), "An open-weights 35B-A3B reasoning model,", font=f_sub, fill=ink)
    draw.text((74, 548), "post-trained with Latent JEPA & Verifiable RSI", font=f_sub, fill=ink)

    # 2-line origin & craft footer
    f_foot = ImageFont.truetype(FONT_REG, 24)
    draw.text((74, 622), "Trained 100% on-policy on 1× RTX 5090 in Czechia,", font=f_foot, fill=ink_soft)
    draw.text((74, 656), "built on Qwen4-35B-A3B · 160/160 bit-exact · Apache-2.0", font=f_foot, fill=ink_soft)

    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        img.save(p, format="PNG", optimize=True)
        print(f"[banner] Saved 1920x768 banner -> {p} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build_banner([
        REPO / "assets/breadwen_banner.png",
        REPO / "hf/breadwen_banner.png",
    ])
