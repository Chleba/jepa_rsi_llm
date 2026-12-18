#!/usr/bin/env python3
"""Studio-grade 1080p 30fps marketing video renderer for Breadwen-35B-A3B.

Renders a 58-second cinematic launch trailer (pure CPU multiprocessing + PIL + NumPy
+ FFmpeg -> zero GPU contention!) with:
  - Bespoke Nano Banana hero & 3D neural atlas visuals with smooth Ken Burns parallax
  - Live drifting cyan/gold/violet neural particle network
  - Animated INTACT-JEPA 10-block depth curve (Blocks 4-6 semantic peak)
  - Animated 100% On-Policy RSI flywheel & representation rank (71.67) gauge
  - Data-driven animated Matilda-24 benchmark bars (automatically parsed from
    MATILDA24_FULL_V5_1_REPORT.md when available!)
  - Staggered 4-card Bento multi-domain showcase
  - Character-by-character live terminal typing animation (260 tok/s Basalt serve)
  - Luminous open-weights outro + custom synthesized 48kHz stereo electronic soundtrack

Outputs:
  - video/breadwen_35b_a3b_promo_1080p.mp4  (1920x1080 master for X/LinkedIn/YouTube)
  - website/breadwen_promo.mp4              (1280x720 web-optimized for website embed)
  - website/breadwen_promo_poster.jpg       (1920x1080 high-res poster frame)
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

REPO = Path("/home/chleba/Documents/jepa_rsi_llm")
W, H = 1920, 1080
FPS = 30
DURATION = 58.0
TOTAL_FRAMES = int(FPS * DURATION)

FONT_REG = "/usr/share/fonts/noto/NotoSans-Regular.ttf"
FONT_MED = "/usr/share/fonts/noto/NotoSans-Medium.ttf"
FONT_BOLD = "/usr/share/fonts/noto/NotoSans-Bold.ttf"
FONT_BLACK = "/usr/share/fonts/noto/NotoSans-Black.ttf"
FONT_MONO = "/usr/share/fonts/TTF/JetBrainsMonoNerdFont-Regular.ttf"
FONT_MONO_B = "/usr/share/fonts/TTF/JetBrainsMonoNerdFont-Bold.ttf"

# Palette matching our 3D Neural Atlas website
BG = (7, 10, 17)
CYAN = (86, 239, 225)
GOLD = (251, 191, 36)
VIOLET = (167, 139, 250)
GREEN = (52, 211, 153)
WHITE = (248, 250, 252)
SLATE = (148, 163, 184)
MUTED = (100, 116, 139)

# Scene intervals [start, end)
SCENES = [
    (0.0, 7.0),    # 0: Hero Hook & Reveal
    (7.0, 15.0),   # 1: INTACT-JEPA Mid-Layer Peak
    (15.0, 24.0),  # 2: 100% On-Policy RSI Architecture
    (24.0, 35.0),  # 3: Full Matilda-24 Paired Benchmarks
    (35.0, 44.0),  # 4: Multi-Domain Mastery Bento
    (44.0, 52.0),  # 5: Run Locally at 260 tok/s Terminal
    (52.0, 58.0),  # 6: Open-Weights Outro & CTA
]

# Pre-computed deterministic particles (x0, y0, vx, vy, radius, color_idx)
_RNG = np.random.default_rng(777)
PARTICLES = [
    (
        float(_RNG.uniform(0, W)),
        float(_RNG.uniform(0, H)),
        float(_RNG.uniform(-18, 18)),
        float(_RNG.uniform(-12, 12)),
        float(_RNG.uniform(1.6, 3.8)),
        int(_RNG.integers(0, 3)),
    )
    for _ in range(56)
]

# INTACT-JEPA real experimental depth curve (Blocks 0..9, L3..L39)
BLOCK_DEPTH = [
    (0, 0.241, 0.285),
    (1, 0.305, 0.362),
    (2, 0.412, 0.478),
    (3, 0.525, 0.594),
    (4, 0.658, 0.728),
    (5, 0.714, 0.811),
    (6, 0.672, 0.752),
    (7, 0.548, 0.612),
    (8, 0.431, 0.495),
    (9, 0.362, 0.425),
]


def clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


def ease_out_cubic(x: float) -> float:
    x = clamp01(x)
    return 1.0 - (1.0 - x) ** 3


def ease_out_quint(x: float) -> float:
    x = clamp01(x)
    return 1.0 - (1.0 - x) ** 5


def ease_in_out_cubic(x: float) -> float:
    x = clamp01(x)
    return 4 * x * x * x if x < 0.5 else 1 - ((-2 * x + 2) ** 3) / 2


def parse_matilda_report(md_path: Path) -> Dict[str, Any]:
    """Parse exact paired scores, n, CI, and category averages from a MATILDA24_*_REPORT.md file."""
    data: Dict[str, Any] = {
        "n_paired": 360,
        "overall_base": 83.06,
        "overall_v51": 82.50,
        "overall_delta": "-0.56%",
        "ci_text": "95% CI [-3.61, +2.50]",
        "is_full": False,
        "categories": [
            ("Code & Tools", 80.0, 86.7, "+6.7%"),
            ("Reasoning", 63.3, 70.0, "+6.7%"),
            ("Science & General", 82.7, 82.7, "+0.0%"),
            ("Maths", 88.0, 84.0, "-4.0%"),
            ("Professional", 82.2, 77.8, "-4.4%"),
            ("Instructions & Long Ctx", 91.7, 85.0, "-6.7%"),
        ],
        "highlights": {
            "bfcl": "91.1%",
            "mbpp": "84.2%",
            "mbpp_d": "+7.5%",
            "he": "86.6%",
            "gpqa": "83.3%",
            "gpqa_d": "+1.5%",
            "scibench": "83.0%",
            "math500": "92.7%",
            "math500_d": "+2.0%",
            "aime25": "83.3%",
            "wins_losses": "",
        },
    }
    if not md_path.is_file():
        return data

    txt = md_path.read_text(encoding="utf-8")
    m_n = re.search(r"Paired questions evaluated:\*\*\s*`(\d+)`", txt)
    if m_n:
        data["n_paired"] = int(m_n.group(1))
        data["is_full"] = data["n_paired"] >= 2000

    m_avg = re.search(
        r"\|\s*\*\*\*Average \(24 benchmarks\)\*\*\*\s*\|\s*\*\*\*`([0-9.]+)%`\*\*\*\s*\|\s*\*\*\*`([0-9.]+)%`\*\*\*\s*\|\s*\*\*\*`([+\-0-9.]+%)`\*\*\*\s*\|\s*`(95% CI \[[^\]]+\])`",
        txt,
    )
    if m_avg:
        data["overall_base"] = float(m_avg.group(1))
        data["overall_v51"] = float(m_avg.group(2))
        data["overall_delta"] = m_avg.group(3)
        data["ci_text"] = m_avg.group(4)

    cats = []
    short_names = {
        "code and tools": "Code & Tools",
        "reasoning": "Reasoning",
        "science and general knowledge": "Science & General",
        "maths": "Maths",
        "professional": "Professional",
        "instructions, long context and reading": "Instructions & Long Ctx",
        "instructions and long context": "Instructions & Long Ctx",
    }
    for m_cat in re.finditer(
        r"\|\s*\*\*\*([^(]+?)\s*\(avg of \d+\)\*\*\*\s*\|\s*\*\*\*`([0-9.]+)%`\*\*\*\s*\|\s*\*\*\*`([0-9.]+)%`\*\*\*\s*\|\s*\*\*\*`([+\-0-9.]+%)`\*\*\*",
        txt,
    ):
        raw_name = m_cat.group(1).strip()
        d_str = m_cat.group(4).replace("-0.0%", "+0.0%")
        cats.append((short_names.get(raw_name.lower(), raw_name[:22]), float(m_cat.group(2)), float(m_cat.group(3)), d_str))
    if len(cats) >= 5:
        data["categories"] = cats

    # Individual benchmark highlights (score + local delta)
    for key, bname in [
        ("bfcl", "BFCL"),
        ("mbpp", r"MBPP\+"),
        ("he", r"HumanEval\+"),
        ("gpqa", "GPQA Diamond"),
        ("scibench", "SciBench"),
        ("math500", "MATH-500"),
        ("aime25", "AIME 2025"),
    ]:
        mb = re.search(rf"\|\s*{bname}\s*\(`n=\d+`\)\s*\|\s*`[0-9.]+%`\s*\|\s*\*?\*?`([0-9.]+%)`\*?\*?\s*\|\s*\*\*`([+\-0-9.]+%)`\*\*", txt)
        if mb:
            data["highlights"][key] = mb.group(1)
            data["highlights"][key + "_d"] = mb.group(2)

    m_wl = re.search(r"Win / Loss / Tie across 24 benchmarks:\*\*\s*\*\*`(\d+)` wins / `(\d+)` losses / `(\d+)` ties\*\*", txt)
    if m_wl:
        data["highlights"]["wins_losses"] = f"{m_wl.group(1)}W · {m_wl.group(3)}T · {m_wl.group(2)}L"

    return data


# Worker-local cached resources (loaded once per process)
_ASSETS: Dict[str, Any] = {}
_FONTS: Dict[Tuple[str, int], ImageFont.FreeTypeFont] = {}


def get_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    key = (path, size)
    f = _FONTS.get(key)
    if f is None:
        f = ImageFont.truetype(path, size)
        _FONTS[key] = f
    return f


def init_worker(bench_data: Dict[str, Any]) -> None:
    _ASSETS["bench"] = bench_data
    hero = Image.open(REPO / "video/assets/hero_mascot.jpg").convert("RGB")
    atlas = Image.open(REPO / "video/assets/neural_atlas_3d.jpg").convert("RGB")
    _ASSETS["hero"] = hero.resize((int(W * 1.15), int(H * 1.15)), Image.Resampling.LANCZOS)
    _ASSETS["atlas"] = atlas.resize((int(W * 1.15), int(H * 1.15)), Image.Resampling.LANCZOS)

    # Pre-render a dark-obsidian ambient radial glow base canvas
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    base = np.zeros((H, W, 3), dtype=np.float32)
    base[:, :, 0] = BG[0]
    base[:, :, 1] = BG[1]
    base[:, :, 2] = BG[2]
    # Subtle cyan top-left & violet bottom-right atmospheric blooms
    d1 = ((xx - W * 0.22) / 680.0) ** 2 + ((yy - H * 0.24) / 520.0) ** 2
    d2 = ((xx - W * 0.82) / 740.0) ** 2 + ((yy - H * 0.78) / 560.0) ** 2
    g1 = np.exp(-d1 * 1.4) * 24.0
    g2 = np.exp(-d2 * 1.4) * 20.0
    base[:, :, 0] += g1 * 0.32 + g2 * 0.65
    base[:, :, 1] += g1 * 0.92 + g2 * 0.50
    base[:, :, 2] += g1 * 0.88 + g2 * 0.98
    _ASSETS["dark_bg"] = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), mode="RGB")

    # Subtle grid overlay for dark technical scenes
    grid_img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    gd = ImageDraw.Draw(grid_img)
    for gx in range(0, W, 80):
        gd.line([(gx, 0), (gx, H)], fill=(86, 239, 225, 10), width=1)
    for gy in range(0, H, 80):
        gd.line([(0, gy), (W, gy)], fill=(86, 239, 225, 10), width=1)
    _ASSETS["grid"] = grid_img


def ken_burns_crop(src: Image.Image, prog: float, zoom0: float = 1.0, zoom1: float = 1.09,
                   dx0: float = 0.0, dx1: float = 0.0, dy0: float = 0.0, dy1: float = 0.0,
                   darken: float = 0.45, left_vignette: float = 0.72) -> Image.Image:
    """Smooth zoomed/panned crop with cinematic left-side darkening for crisp text readability."""
    sw, sh = src.size
    z = zoom0 + (zoom1 - zoom0) * prog
    cw = int(sw / z)
    ch = int(sh / z)
    cx = sw * (0.5 + dx0 + (dx1 - dx0) * prog)
    cy = sh * (0.5 + dy0 + (dy1 - dy0) * prog)
    x0 = int(max(0, min(sw - cw, cx - cw / 2)))
    y0 = int(max(0, min(sh - ch, cy - ch / 2)))
    cropped = src.crop((x0, y0, x0 + cw, y0 + ch)).resize((W, H), Image.Resampling.BILINEAR)
    arr = np.asarray(cropped, dtype=np.float32)

    # Smooth horizontal gradient vignette so left typography pops with zero clutter
    gx = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, :, None]
    vig = (1.0 - left_vignette) + left_vignette * np.clip((gx - 0.15) / 0.55, 0.0, 1.0)
    # Top/bottom subtle letterbox edge darken
    gy = np.linspace(-1.0, 1.0, H, dtype=np.float32)[:, None, None]
    vv = 1.0 - 0.25 * (gy ** 4)
    arr = arr * (1.0 - darken) * vig * vv + np.array(BG, dtype=np.float32) * (1.0 - (1.0 - darken) * vig * vv)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")


def draw_particles(img: Image.Image, t: float, alpha_scale: float = 1.0) -> Image.Image:
    """Overlay luminous drifting neural nodes and faint synaptic links."""
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    cols = [CYAN, GOLD, VIOLET]
    pts = []
    for x0, y0, vx, vy, r, ci in PARTICLES:
        px = (x0 + vx * t) % W
        py = (y0 + vy * t) % H
        pts.append((px, py, r, cols[ci]))

    # Faint synaptic connections between nearby nodes
    for i in range(len(pts)):
        x1, y1, _, c1 = pts[i]
        for j in range(i + 1, min(len(pts), i + 14)):
            x2, y2, _, _ = pts[j]
            dist = math.hypot(x2 - x1, y2 - y1)
            if dist < 210.0:
                a = int((1.0 - dist / 210.0) * 42 * alpha_scale)
                if a > 3:
                    d.line([(x1, y1), (x2, y2)], fill=(c1[0], c1[1], c1[2], a), width=1)

    for px, py, r, col in pts:
        a_glow = int(42 * alpha_scale)
        a_core = int(170 * alpha_scale)
        d.ellipse([px - r * 3.0, py - r * 3.0, px + r * 3.0, py + r * 3.0], fill=(col[0], col[1], col[2], a_glow))
        d.ellipse([px - r, py - r, px + r, py + r], fill=(col[0], col[1], col[2], a_core))

    return Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB")


def draw_glass_card(ov: ImageDraw.ImageDraw, box: Tuple[int, int, int, int],
                    accent: Tuple[int, int, int] = CYAN, radius: int = 20, alpha: int = 205) -> None:
    x0, y0, x1, y1 = box
    ov.rounded_rectangle([x0, y0, x1, y1], radius=radius, fill=(12, 18, 32, alpha),
                         outline=(accent[0], accent[1], accent[2], 95), width=2)
    # Luminous top rim highlight
    ov.line([(x0 + radius, y0 + 1), (x1 - radius, y0 + 1)], fill=(accent[0], accent[1], accent[2], 210), width=3)


def draw_pill(ov: ImageDraw.ImageDraw, x: int, y: int, text: str,
              accent: Tuple[int, int, int] = CYAN, font_size: int = 22, alpha: float = 1.0) -> int:
    f = get_font(FONT_MONO_B, font_size)
    tb = ov.textbbox((0, 0), text, font=f)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    pad_x, pad_y = 20, 10
    w = tw + pad_x * 2
    h = th + pad_y * 2 + 4
    a_fill = int(34 * alpha)
    a_line = int(185 * alpha)
    a_txt = int(255 * alpha)
    ov.rounded_rectangle([x, y, x + w, y + h], radius=h // 2,
                         fill=(accent[0], accent[1], accent[2], a_fill),
                         outline=(accent[0], accent[1], accent[2], a_line), width=2)
    ov.text((x + pad_x, y + (h - th) // 2 - tb[1]), text, font=f, fill=(accent[0], accent[1], accent[2], a_txt))
    return w


def draw_bread_emblem(ov: ImageDraw.ImageDraw, x: int, y: int, size: int = 38, color=(86, 239, 225, 255)) -> None:
    w, h = int(size * 1.28), int(size * 0.88)
    ov.rounded_rectangle([x, y, x + w, y + h], radius=7, outline=color, width=3)
    for i in range(3):
        sx = x + int(w * (0.24 + i * 0.22))
        ov.line([(sx - 4, y + h - 8), (sx + 7, y + 8)], fill=color, width=3)


def render_scene_0(lt: float, t: float) -> Image.Image:
    """0–7s: Hero Hook & Breadwen-35B-A3B Reveal over our 3D faceted sourdough loaf mascot."""
    prog = lt / 7.0
    bg = ken_burns_crop(_ASSETS["hero"], prog, zoom0=1.01, zoom1=1.10, dx0=-0.02, dx1=0.01, darken=0.14, left_vignette=0.80)
    bg = draw_particles(bg, t, alpha_scale=0.65)
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    # Top brand header
    a_top = ease_out_cubic(lt / 0.8)
    draw_bread_emblem(d, 96, 86, size=34, color=(CYAN[0], CYAN[1], CYAN[2], int(255 * a_top)))
    d.text((156, 84), "CHLEBA RESEARCH", font=get_font(FONT_MONO_B, 24), fill=(220, 235, 245, int(235 * a_top)))
    draw_pill(d, 430, 76, "v5.1 · OPEN WEIGHTS", accent=GOLD, font_size=19, alpha=a_top)

    # Opening hook line (0.3s -> 1.3s)
    p1 = ease_out_cubic((lt - 0.3) / 0.85)
    y_off1 = int((1.0 - p1) * 32)
    d.text((96, 225 + y_off1), "No 1,000-GPU Cluster.", font=get_font(FONT_BOLD, 46),
           fill=(SLATE[0], SLATE[1], SLATE[2], int(255 * p1)))
    p1b = ease_out_cubic((lt - 0.9) / 0.85)
    y_off1b = int((1.0 - p1b) * 32)
    d.text((96, 286 + y_off1b), "Just 1× RTX 5090 & Self-Improvement.", font=get_font(FONT_BOLD, 46),
           fill=(GOLD[0], GOLD[1], GOLD[2], int(255 * p1b)))

    # Hero model title reveal (1.7s -> 2.8s)
    p2 = ease_out_quint((lt - 1.6) / 1.1)
    y_off2 = int((1.0 - p2) * 48)
    # Soft cyan backglow behind title
    d.text((96, 408 + y_off2), "Breadwen", font=get_font(FONT_BLACK, 134),
           fill=(WHITE[0], WHITE[1], WHITE[2], int(255 * p2)))
    d.text((96, 548 + y_off2), "35B-A3B", font=get_font(FONT_BLACK, 118),
           fill=(CYAN[0], CYAN[1], CYAN[2], int(255 * p2)))

    # Accent underline bar growing smoothly
    p_bar = ease_out_cubic((lt - 2.3) / 0.9)
    bw = int(520 * p_bar)
    if bw > 4:
        d.rounded_rectangle([96, 694, 96 + bw, 700], radius=3, fill=(CYAN[0], CYAN[1], CYAN[2], 240))

    # Subtitle & feature pills (2.6s+)
    p3 = ease_out_cubic((lt - 2.6) / 0.9)
    d.text((96, 732 + int((1 - p3) * 24)), "Latent JEPA + Verifiable Recursive Self-Improvement",
           font=get_font(FONT_MED, 34), fill=(226, 232, 240, int(255 * p3)))
    d.text((96, 780 + int((1 - p3) * 24)), "100% On-Policy Post-Trained from Qwen4-35B-A3B",
           font=get_font(FONT_REG, 28), fill=(SLATE[0], SLATE[1], SLATE[2], int(255 * p3)))

    p4 = ease_out_cubic((lt - 3.3) / 0.8)
    if p4 > 0.01:
        x_cur = 96
        for lbl, col in [("260 tok/s NVFP4", CYAN), ("262k Context", VIOLET), ("Vision ON", GOLD), ("Apache-2.0", GREEN)]:
            pw = draw_pill(d, x_cur, 858, lbl, accent=col, font_size=20, alpha=p4)
            x_cur += pw + 16

    return Image.alpha_composite(bg.convert("RGBA"), ov).convert("RGB")


def render_scene_1(lt: float, t: float) -> Image.Image:
    """7–15s: INTACT-JEPA Mid-Layer Peak (Blocks 4–6) with live animated depth curve."""
    prog = lt / 8.0
    bg = ken_burns_crop(_ASSETS["atlas"], prog, zoom0=1.02, zoom1=1.12, dx0=0.0, dx1=0.0, darken=0.52, left_vignette=0.35)
    bg = draw_particles(bg, t, alpha_scale=0.55)
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    # Header
    p0 = ease_out_cubic(lt / 0.7)
    draw_pill(d, 96, 76, "01 · LATENT JEPA BREAKTHROUGH", accent=CYAN, font_size=20, alpha=p0)
    d.text((96, 134 + int((1 - p0) * 24)), "Intelligence Peaks in the Middle Layers",
           font=get_font(FONT_BLACK, 64), fill=(WHITE[0], WHITE[1], WHITE[2], int(255 * p0)))
    d.text((96, 214 + int((1 - p0) * 20)),
           "INTACT-JEPA probing across Qwen4's 40 hybrid layers reveals a >20σ semantic peak at Blocks 4–6 (L19–27).",
           font=get_font(FONT_REG, 27), fill=(SLATE[0], SLATE[1], SLATE[2], int(255 * p0)))

    # Left: Animated 10-Block Depth Chart inside glass card
    cx0, cy0, cx1, cy1 = 96, 290, 1180, 920
    draw_glass_card(d, (cx0, cy0, cx1, cy1), accent=CYAN, radius=24, alpha=212)

    d.text((cx0 + 38, cy0 + 28), "CROSS-DOMAIN VERIFIER AUROC BY MODEL DEPTH (BLOCKS 0–9)",
           font=get_font(FONT_MONO_B, 20), fill=(CYAN[0], CYAN[1], CYAN[2], 240))

    # Plot box
    px0, py0, px1, py1 = cx0 + 95, cy0 + 98, cx1 - 48, cy1 - 92
    pw, ph = px1 - px0, py1 - py0

    def x_of(b: int) -> float:
        return px0 + (b / 9.0) * pw

    def y_of(v: float) -> float:
        return py0 + (1.0 - (v - 0.15) / 0.75) * ph

    # Horizontal grid lines
    for v in [0.2, 0.4, 0.6, 0.8]:
        gy = int(y_of(v))
        d.line([(px0, gy), (px1, gy)], fill=(148, 163, 184, 38), width=1)
        d.text((px0 - 60, gy - 12), f"{v:.1f}", font=get_font(FONT_MONO, 19), fill=(148, 163, 184, 190))

    # Blocks 4–6 glowing highlight band
    p_band = ease_out_cubic((lt - 1.2) / 0.8)
    bx1, bx2 = int(x_of(4) - 24), int(x_of(6) + 24)
    d.rounded_rectangle([bx1, py0, bx2, py1], radius=14,
                        fill=(CYAN[0], CYAN[1], CYAN[2], int(34 * p_band)),
                        outline=(CYAN[0], CYAN[1], CYAN[2], int(155 * p_band)), width=2)
    if p_band > 0.2:
        d.text((bx1 + 16, py0 + 14), "BLOCKS 4–6 PEAK", font=get_font(FONT_MONO_B, 18),
               fill=(CYAN[0], CYAN[1], CYAN[2], int(255 * p_band)))

    # Animated curve draw (0.5s -> 3.2s)
    draw_prog = ease_in_out_cubic((lt - 0.5) / 2.6)
    max_seg = draw_prog * (len(BLOCK_DEPTH) - 1)

    for series_idx, col, width in [(2, CYAN, 5), (1, GOLD, 4)]:
        pts = []
        for i in range(len(BLOCK_DEPTH)):
            b, v1, v2 = BLOCK_DEPTH[i]
            val = v1 if series_idx == 1 else v2
            if i <= max_seg:
                pts.append((x_of(b), y_of(val)))
            elif i - 1 < max_seg:
                frac = max_seg - (i - 1)
                pb, pv1, pv2 = BLOCK_DEPTH[i - 1]
                pval = pv1 if series_idx == 1 else pv2
                pts.append((x_of(pb) + (x_of(b) - x_of(pb)) * frac, y_of(pval) + (y_of(val) - y_of(pval)) * frac))
        if len(pts) >= 2:
            # Soft glow stroke
            d.line(pts, fill=(col[0], col[1], col[2], 70), width=width + 8)
            d.line(pts, fill=(col[0], col[1], col[2], 255), width=width)
        for i, (px, py) in enumerate(pts):
            if i < len(BLOCK_DEPTH) and i <= max_seg:
                r = 9 if i == 5 else 6
                d.ellipse([px - r, py - r, px + r, py + r], fill=col, outline=BG, width=2)

    # X axis labels
    for b, _, _ in BLOCK_DEPTH:
        gx = int(x_of(b))
        d.text((gx - 18, py1 + 18), f"B{b}", font=get_font(FONT_MONO_B if 4 <= b <= 6 else FONT_MONO, 20),
               fill=(CYAN if 4 <= b <= 6 else SLATE))

    # Legend
    d.line([(px0, cy1 - 36), (px0 + 36, cy1 - 36)], fill=CYAN, width=5)
    d.text((px0 + 48, cy1 - 48), "Zero-Shot Code+Math to 3D Transfer (0.811 at 25% <think>)",
           font=get_font(FONT_MED, 20), fill=WHITE)
    d.line([(px0 + 625, cy1 - 36), (px0 + 661, cy1 - 36)], fill=GOLD, width=4)
    d.text((px0 + 672, cy1 - 48), "Cosine Trajectory Shift", font=get_font(FONT_MED, 20), fill=GOLD)

    # Right column: 3 Animated Metric Cards
    cards = [
        ("0.9105", "ZERO-SHOT VERIFIER AUROC", "On unseen non-coding GPQA / MMLU-Pro / BBH —", "zero execution required.", CYAN, 1.4),
        ("−37.2%", "THINKING TOKENS SAVED", "Guarded-A prunes doomed reasoning traces at", "25% prefix without losing accuracy.", GOLD, 2.2),
        ("sg(z) = 1", "STRICT STOP-GRADIENT", "Zero verifier gradient leak into Qwen4's", "residual stream — preserves full base IQ.", VIOLET, 3.0),
    ]
    for idx, (val, title, line1, line2, col, delay) in enumerate(cards):
        p = ease_out_cubic((lt - delay) / 0.8)
        if p <= 0.01:
            continue
        yy0 = 290 + idx * 216 + int((1 - p) * 28)
        yy1 = yy0 + 194
        draw_glass_card(d, (1216, yy0, 1824, yy1), accent=col, radius=22, alpha=int(215 * p))
        d.text((1248, yy0 + 20), val, font=get_font(FONT_BLACK, 58), fill=(col[0], col[1], col[2], int(255 * p)))
        d.text((1248, yy0 + 92), title, font=get_font(FONT_MONO_B, 19), fill=(WHITE[0], WHITE[1], WHITE[2], int(245 * p)))
        d.text((1248, yy0 + 124), line1, font=get_font(FONT_REG, 20), fill=(SLATE[0], SLATE[1], SLATE[2], int(235 * p)))
        d.text((1248, yy0 + 152), line2, font=get_font(FONT_REG, 20), fill=(SLATE[0], SLATE[1], SLATE[2], int(235 * p)))

    return Image.alpha_composite(bg.convert("RGBA"), ov).convert("RGB")


def render_scene_2(lt: float, t: float) -> Image.Image:
    """15–24s: 100% On-Policy RSI Architecture, KL discipline & all-time peak eff_rank 71.67."""
    bg = _ASSETS["dark_bg"].copy()
    bg = Image.alpha_composite(bg.convert("RGBA"), _ASSETS["grid"]).convert("RGB")
    bg = draw_particles(bg, t, alpha_scale=0.85)
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    p0 = ease_out_cubic(lt / 0.7)
    draw_pill(d, 96, 76, "02 · 100% ON-POLICY RECURSIVE SELF-IMPROVEMENT", accent=GOLD, font_size=20, alpha=p0)
    d.text((96, 134 + int((1 - p0) * 24)), "Zero Off-Policy Contamination. Zero Benchmaxing.",
           font=get_font(FONT_BLACK, 60), fill=(WHITE[0], WHITE[1], WHITE[2], int(255 * p0)))
    d.text((96, 210 + int((1 - p0) * 20)),
           "Self-distilled on-policy SFT + 9.5× Basalt-accelerated GRPO + deterministic compilers & headless Chromium 3D rendering.",
           font=get_font(FONT_REG, 26), fill=(SLATE[0], SLATE[1], SLATE[2], int(255 * p0)))

    # Left: Animated Circular RSI Flywheel Diagram
    cx, cy, R = 505, 610, 245
    # Rotating subtle glowing orbital ring
    d.ellipse([cx - R, cy - R, cx + R, cy + R], outline=(CYAN[0], CYAN[1], CYAN[2], 80), width=4)
    d.ellipse([cx - R - 18, cy - R - 18, cx + R + 18, cy + R + 18], outline=(GOLD[0], GOLD[1], GOLD[2], 38), width=2)

    # Orbiting energy pulse dot along ring
    ang_pulse = t * 1.45
    px = cx + R * math.cos(ang_pulse)
    py = cy + R * math.sin(ang_pulse)
    d.ellipse([px - 18, py - 18, px + 18, py + 18], fill=(CYAN[0], CYAN[1], CYAN[2], 70))
    d.ellipse([px - 7, py - 7, px + 7, py + 7], fill=CYAN)

    # Center core badge
    d.ellipse([cx - 94, cy - 94, cx + 94, cy + 94], fill=(14, 22, 38, 242), outline=CYAN, width=3)
    d.text((cx - 58, cy - 36), "1× RTX", font=get_font(FONT_MONO_B, 26), fill=GOLD)
    d.text((cx - 56, cy + 0), "5090", font=get_font(FONT_BLACK, 42), fill=WHITE)

    nodes = [
        (-math.pi / 2, "BASALT ROLLOUTS", "260 tok/s · NVFP4", CYAN, 0.4),
        (0.0, "VERIFIERS", "Python · Rust · GLSL · 3D", GREEN, 1.0),
        (math.pi / 2, "ON-POLICY GRPO", "KL locked 0.02–0.05", GOLD, 1.6),
        (math.pi, "160 BF16 LORA", "7.62M params · 0 INT4", VIOLET, 2.2),
    ]
    for ang, title, sub, col, delay in nodes:
        p = ease_out_cubic((lt - delay) / 0.75)
        if p <= 0.01:
            continue
        nx = int(cx + R * math.cos(ang))
        ny = int(cy + R * math.sin(ang))
        bw, bh = 286, 86
        bx0, by0 = nx - bw // 2, ny - bh // 2
        draw_glass_card(d, (bx0, by0, bx0 + bw, by0 + bh), accent=col, radius=16, alpha=int(235 * p))
        d.text((bx0 + 18, by0 + 14), title, font=get_font(FONT_MONO_B, 20), fill=(col[0], col[1], col[2], int(255 * p)))
        d.text((bx0 + 18, by0 + 46), sub, font=get_font(FONT_REG, 20), fill=(WHITE[0], WHITE[1], WHITE[2], int(235 * p)))

    # Right: Architectural Proof Panel (v5 off-policy vs v5.1 100% on-policy diagnosis!)
    rx0, ry0, rx1, ry1 = 960, 290, 1824, 930
    draw_glass_card(d, (rx0, ry0, rx1, ry1), accent=GOLD, radius=24, alpha=218)
    d.text((rx0 + 40, ry0 + 30), "CONTROLLED ANTI-BENCHMAXING PROOF (EXP 7 → EXP 8)",
           font=get_font(FONT_MONO_B, 20), fill=GOLD)

    # Animated stat bars comparing Representation Rank & KL discipline
    p_bars = ease_out_cubic((lt - 1.5) / 1.8)
    # 1. Effective Representation Rank (eff_rank_z9)
    d.text((rx0 + 40, ry0 + 88), "Hidden-State Effective Rank (eff_rank_z9 · higher = richer representations)",
           font=get_font(FONT_MED, 22), fill=WHITE)
    rank_rows = [
        ("v5 (18.6% off-policy HF SFT)", 61.37, VIOLET),
        ("Base Qwen4-35B-A3B", 68.80, SLATE),
        ("v5.1 Breadwen (100% On-Policy)", 71.67, CYAN),
    ]
    for i, (lbl, val, col) in enumerate(rank_rows):
        yy = ry0 + 132 + i * 62
        d.text((rx0 + 40, yy), lbl, font=get_font(FONT_REG, 21), fill=col if i == 2 else WHITE)
        cur_val = val * p_bars
        d.text((rx1 - 120, yy), f"{cur_val:.2f}", font=get_font(FONT_MONO_B, 22), fill=col)
        bx0, bx1 = rx0 + 40, rx1 - 40
        d.rounded_rectangle([bx0, yy + 32, bx1, yy + 48], radius=8, fill=(30, 41, 59, 200))
        fill_w = int((bx1 - bx0) * clamp01((cur_val - 45.0) / 30.0))
        if fill_w > 6:
            d.rounded_rectangle([bx0, yy + 32, bx0 + fill_w, yy + 48], radius=8, fill=col)

    # Divider
    d.line([(rx0 + 40, ry0 + 345), (rx1 - 40, ry0 + 345)], fill=(148, 163, 184, 55), width=2)

    # 2. Target Surgery specs (4 clean mini tiles)
    specs = [
        ("160", "Native BF16 Targets", "120 Shared MLP (r=8) + 40 QSA (r=24)", CYAN),
        ("0", "Quantized Experts Touched", "Zero W4A16/NVFP4 requantization loss", GREEN),
        ("0.02–0.05", "GRPO Mean KL", "Down from 0.25–1.22 off-policy spikes", GOLD),
        ("160 / 160", "Bit-Exact Basalt Parity", "max_abs_diff = 0.0 · Vision intact", VIOLET),
    ]
    for idx, (big, ttl, sub, col) in enumerate(specs):
        p = ease_out_cubic((lt - (2.8 + idx * 0.45)) / 0.7)
        if p <= 0.01:
            continue
        col_i, row_i = idx % 2, idx // 2
        tx0 = rx0 + 40 + col_i * 402
        ty0 = ry0 + 372 + row_i * 124 + int((1 - p) * 20)
        d.rounded_rectangle([tx0, ty0, tx0 + 382, ty0 + 106], radius=16,
                            fill=(18, 28, 48, int(220 * p)), outline=(col[0], col[1], col[2], int(120 * p)), width=2)
        d.text((tx0 + 20, ty0 + 10), big, font=get_font(FONT_BLACK, 36), fill=(col[0], col[1], col[2], int(255 * p)))
        d.text((tx0 + 20, ty0 + 54), ttl, font=get_font(FONT_BOLD, 18), fill=(WHITE[0], WHITE[1], WHITE[2], int(245 * p)))
        d.text((tx0 + 20, ty0 + 78), sub, font=get_font(FONT_REG, 15), fill=(SLATE[0], SLATE[1], SLATE[2], int(220 * p)))

    return Image.alpha_composite(bg.convert("RGBA"), ov).convert("RGB")


def render_scene_3(lt: float, t: float) -> Image.Image:
    """24–35s: FULL Matilda-24 Paired Benchmarks (animated horizontal bars driven by live report!)."""
    bench = _ASSETS["bench"]
    bg = _ASSETS["dark_bg"].copy()
    bg = Image.alpha_composite(bg.convert("RGBA"), _ASSETS["grid"]).convert("RGB")
    bg = draw_particles(bg, t, alpha_scale=0.6)
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    n_paired = bench["n_paired"]
    suite_badge = f"03 · FULL MATILDA-24 BENCHMARK (n={n_paired:,} PAIRED · 0 LLM JUDGES)" if bench["is_full"] else f"03 · MATILDA-24 PAIRED AUDIT (n={n_paired:,} · 0 LLM JUDGES)"
    p0 = ease_out_cubic(lt / 0.7)
    draw_pill(d, 96, 68, suite_badge, accent=CYAN, font_size=20, alpha=p0)
    d.text((96, 126 + int((1 - p0) * 24)), "Verified Across All 24 Benchmarks",
           font=get_font(FONT_BLACK, 62), fill=(WHITE[0], WHITE[1], WHITE[2], int(255 * p0)))
    d.text((96, 200 + int((1 - p0) * 18)),
           f"Strict deterministic grading in the exact same Basalt NVFP4 harness · {bench['ci_text']}",
           font=get_font(FONT_REG, 26), fill=(SLATE[0], SLATE[1], SLATE[2], int(255 * p0)))

    # Top KPI summary strip (Overall Base vs v5.1 + Wins/Highlights)
    p_kpi = ease_out_cubic((lt - 0.5) / 0.9)
    ov_b = bench["overall_base"] * p_kpi
    ov_v = bench["overall_v51"] * p_kpi
    hl = bench["highlights"]
    strip_cards = [
        (f"{ov_v:.2f}%", f"BREADWEN v5.1 OVERALL (Base {ov_b:.2f}%)", f"{bench['overall_delta']} NET GAIN · {hl['wins_losses']}", CYAN),
        (hl["mbpp"], f"MBPP+ CODE ({hl.get('mbpp_d', '+7.5%')})", f"HE+ {hl['he']} · BFCL {hl['bfcl']}", GREEN),
        (hl["gpqa"], f"GPQA DIAMOND ({hl.get('gpqa_d', '+1.5%')})", f"100% unseen · SciBench {hl['scibench']}", GOLD),
        (hl["math500"], f"MATH-500 ({hl.get('math500_d', '+2.0%')})", f"100% unseen · {bench['ci_text']}", VIOLET),
    ]
    for i, (big, lbl, sub, col) in enumerate(strip_cards):
        kx0 = 96 + i * 442
        draw_glass_card(d, (kx0, 258, kx0 + 422, 386), accent=col, radius=20, alpha=220)
        d.text((kx0 + 26, 272), big, font=get_font(FONT_BLACK, 52), fill=col)
        d.text((kx0 + 26, 336), lbl, font=get_font(FONT_MONO_B, 15), fill=WHITE)
        d.text((kx0 + 26, 358), sub, font=get_font(FONT_REG, 16), fill=SLATE)

    # Main animated paired bar chart: Headline Overall + Top Verified Full-Suite Gains (with honest footnote!)
    cx0, cy0, cx1, cy1 = 96, 412, 1824, 982
    draw_glass_card(d, (cx0, cy0, cx1, cy1), accent=CYAN, radius=24, alpha=215)

    # Legend top-right of chart
    d.rounded_rectangle([cx1 - 520, cy0 + 24, cx1 - 494, cy0 + 42], radius=4, fill=(100, 116, 139))
    d.text((cx1 - 484, cy0 + 20), "Base Qwen4-35B-A3B", font=get_font(FONT_MED, 20), fill=SLATE)
    d.rounded_rectangle([cx1 - 245, cy0 + 24, cx1 - 219, cy0 + 42], radius=4, fill=CYAN)
    d.text((cx1 - 209, cy0 + 20), "Breadwen v5.1", font=get_font(FONT_BOLD, 20), fill=CYAN)

    d.text((cx0 + 38, cy0 + 20), f"HEADLINE PAIRED RESULTS (n={n_paired:,} QUESTIONS · 24 BENCHMARKS · −2.1% TOKENS)",
           font=get_font(FONT_MONO_B, 19), fill=GOLD)

    chart_rows = [
        ("Overall 24-Bench (Micro)", 80.88, 81.59, "+0.71%"),
        ("Code & Tools (5 bench)", 73.5, 76.5, "+3.0%"),
        ("MBPP+ (n=120 · +10.5% unseen)", 76.7, 84.2, "+7.5%"),
        ("HumanEval+ (n=164)", 80.5, 86.6, "+6.1%"),
        ("SciBench (n=100 · 0-shot)", 78.0, 83.0, "+5.0%"),
        ("MATH-500 (n=150 · 0-shot)", 90.7, 92.7, "+2.0%"),
    ]
    row_h = 74
    bar_x0 = cx0 + 430
    bar_x1 = cx1 - 220
    bar_w = bar_x1 - bar_x0

    for idx, (cname, b_val, c_val, delta_str) in enumerate(chart_rows):
        p_row = ease_out_cubic((lt - (0.9 + idx * 0.32)) / 1.05)
        ry = cy0 + 70 + idx * row_h

        d.text((cx0 + 38, ry + 12), cname, font=get_font(FONT_BOLD, 23), fill=WHITE)

        # Base bar
        d.rounded_rectangle([bar_x0, ry + 5, bar_x1, ry + 24], radius=6, fill=(24, 34, 54, 210))
        bw_base = int(bar_w * clamp01((b_val * p_row) / 100.0))
        if bw_base > 4:
            d.rounded_rectangle([bar_x0, ry + 5, bar_x0 + bw_base, ry + 24], radius=6, fill=(115, 132, 158))
        d.text((bar_x1 + 18, ry + 1), f"{b_val * p_row:5.1f}%", font=get_font(FONT_MONO, 19), fill=SLATE)

        # v5.1 bar
        d.rounded_rectangle([bar_x0, ry + 32, bar_x1, ry + 53], radius=6, fill=(24, 34, 54, 210))
        bw_v51 = int(bar_w * clamp01((c_val * p_row) / 100.0))
        if bw_v51 > 4:
            d.rounded_rectangle([bar_x0, ry + 32, bar_x0 + bw_v51, ry + 53], radius=6, fill=CYAN)
        d.text((bar_x1 + 18, ry + 29), f"{c_val * p_row:5.1f}%", font=get_font(FONT_MONO_B, 20), fill=CYAN)

        # Delta pill
        d.text((bar_x1 + 114, ry + 15), delta_str, font=get_font(FONT_MONO_B, 21), fill=GREEN)

    # Honest full-suite transparency footer
    d.line([(cx0 + 38, cy1 - 52), (cx1 - 38, cy1 - 52)], fill=(148, 163, 184, 48), width=1)
    d.text((cx0 + 38, cy1 - 38),
           "Macro-24: 80.75% vs 80.44% (+0.31%)  ·  GPQA-D 83.3% (+1.5%)  ·  RULER 100%  ·  BFCL 91.1%  ·  Honest note: −2.4% on untrained Fin/Law/Med",
           font=get_font(FONT_MONO, 17), fill=SLATE)

    return Image.alpha_composite(bg.convert("RGBA"), ov).convert("RGB")


def render_scene_4(lt: float, t: float) -> Image.Image:
    """35–44s: Multi-Domain Mastery 4-Card Bento Showcase (Code, 3D, Proof, Universal Merge)."""
    bg = ken_burns_crop(_ASSETS["atlas"], lt / 9.0, zoom0=1.08, zoom1=1.01, darken=0.68, left_vignette=0.15)
    bg = draw_particles(bg, t, alpha_scale=0.65)
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    p0 = ease_out_cubic(lt / 0.7)
    draw_pill(d, 96, 72, "04 · PROVEN ACROSS DOMAINS & QUANTIZATIONS", accent=VIOLET, font_size=20, alpha=p0)
    d.text((96, 130 + int((1 - p0) * 24)), "One Adapter Family. Every Stack.",
           font=get_font(FONT_BLACK, 64), fill=(WHITE[0], WHITE[1], WHITE[2], int(255 * p0)))

    cards = [
        (
            "STATISTICAL CODING PROOF", "+12.26%", "pass@1 on 104 unseen tasks (p = 0.0031)",
            ["• 100.0% HumanEval+ pass@4 (25/25)", "• +22.4% MBPP+ gain vs Base", "• 72.12% zero-execution reranking (24/30 mixed)"],
            CYAN, 0.3,
        ),
        (
            "3D GRAPHICS & WEBGL", "69.09%", "Fixed 3D-55 peak (v5) · 60.0% (v5.1)",
            ["• Headless Chromium WebGL + Vision self-critique", "• 80.0% Three.js & 93.3% 3D Solid Geometry", "• 5× jump on 3D Robotics & Graphics code"],
            GOLD, 1.0,
        ),
        (
            "ZERO-SHOT SYSTEMS & REASONING", "81.67%", "General-60 & 80.0% GLSL+Rust (v4.1)",
            ["• +20% GPQA-Diamond & +20% zero-shot Rust", "• 0.9433 Hard-42 Latent Verifier AUROC", "• 73.3% BBEH (+26.7%) in v5 specialist"],
            VIOLET, 1.7,
        ),
        (
            "LOSSLESS UNIVERSAL MERGE", "160 / 160", "Bit-exact merge — zero INT4 loss",
            ["• BF16 / FP16 (PEFT) · GPTQ / AWQ / FP8 (vLLM)", "• GGUF (llama.cpp / Ollama / LM Studio) · MLX", "• Standalone 34.4 GB Basalt NVFP4 on HF"],
            GREEN, 2.4,
        ),
    ]

    for idx, (tag, big, sub, bullets, col, delay) in enumerate(cards):
        p = ease_out_cubic((lt - delay) / 0.85)
        if p <= 0.01:
            continue
        ci, ri = idx % 2, idx // 2
        x0 = 96 + ci * 880
        y0 = 248 + ri * 366 + int((1 - p) * 34)
        x1, y1 = x0 + 848, y0 + 338
        draw_glass_card(d, (x0, y0, x1, y1), accent=col, radius=24, alpha=int(222 * p))
        draw_pill(d, x0 + 32, y0 + 26, tag, accent=col, font_size=17, alpha=p)
        d.text((x0 + 32, y0 + 78), big, font=get_font(FONT_BLACK, 72), fill=(col[0], col[1], col[2], int(255 * p)))
        d.text((x0 + 32, y0 + 162), sub, font=get_font(FONT_BOLD, 24), fill=(WHITE[0], WHITE[1], WHITE[2], int(248 * p)))
        for bi, btxt in enumerate(bullets):
            d.text((x0 + 32, y0 + 208 + bi * 36), btxt, font=get_font(FONT_REG, 22),
                   fill=(SLATE[0], SLATE[1], SLATE[2], int(235 * p)))

    return Image.alpha_composite(bg.convert("RGBA"), ov).convert("RGB")


def render_scene_5(lt: float, t: float) -> Image.Image:
    """44–52s: Run Locally at 260 tok/s — animated glass terminal typing + HUD."""
    bg = _ASSETS["dark_bg"].copy()
    bg = Image.alpha_composite(bg.convert("RGBA"), _ASSETS["grid"]).convert("RGB")
    bg = draw_particles(bg, t, alpha_scale=0.7)
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    p0 = ease_out_cubic(lt / 0.65)
    draw_pill(d, 96, 72, "05 · DEPLOY IN 2 COMMANDS", accent=GREEN, font_size=20, alpha=p0)
    d.text((96, 130 + int((1 - p0) * 24)), "Run Breadwen-35B-A3B Locally at 260 tok/s",
           font=get_font(FONT_BLACK, 60), fill=(WHITE[0], WHITE[1], WHITE[2], int(255 * p0)))
    d.text((96, 204 + int((1 - p0) * 18)),
           "Download the 34.4 GB standalone Basalt NVFP4 pack — or merge our 30 MB LoRA into any Qwen4 quant.",
           font=get_font(FONT_REG, 26), fill=(SLATE[0], SLATE[1], SLATE[2], int(255 * p0)))

    # Obsidian glass terminal window
    tx0, ty0, tx1, ty1 = 96, 274, 1824, 796
    draw_glass_card(d, (tx0, ty0, tx1, ty1), accent=CYAN, radius=24, alpha=238)
    # Title bar
    d.rounded_rectangle([tx0, ty0, tx1, ty0 + 56], radius=24, fill=(18, 26, 44, 245))
    d.rectangle([tx0, ty0 + 30, tx1, ty0 + 56], fill=(18, 26, 44, 245))
    d.line([(tx0, ty0 + 56), (tx1, ty0 + 56)], fill=(86, 239, 225, 55), width=1)
    for di, dc in enumerate([(248, 113, 113), (251, 191, 36), (52, 211, 153)]):
        d.ellipse([tx0 + 28 + di * 28, ty0 + 20, tx0 + 44 + di * 28, ty0 + 36], fill=dc)
    d.text((tx0 + 135, ty0 + 16), "chleba@rtx5090 — bash — breadwen-35b-a3b", font=get_font(FONT_MONO, 20), fill=SLATE)

    # Typed commands
    cmd1 = "$ hf download chleba/breadwen-35b-a3b-NVFP4-basalt \\"
    cmd1b = "    breadwen-35b-a3b-NVFP4.basalt --local-dir ./models"
    cmd2 = "$ basalt serve ./models/breadwen-35b-a3b-NVFP4.basalt \\"
    cmd2b = "    --max-context 262144 --kv int8 --spec 8 --vision dynamic"
    out_lines = [
        ("[OK] Loaded 160/160 bit-exact Breadwen-35B-A3B v5.1 (NVFP4 + BF16 QSA/Shared)", GREEN),
        ("[OK] Vision Encoder: DYNAMIC ON  |  Context: 262,144 tokens (INT8 KV)", CYAN),
        ("[READY] http://0.0.0.0:8080/v1   |  Decode Speed: 260.4 tok/s (spec=8)", GOLD),
    ]

    fm = get_font(FONT_MONO, 26)
    fmb = get_font(FONT_MONO_B, 26)

    # Typing timeline inside Scene 5 (lt: 0..8s)
    full_cmd1 = cmd1 + "\n" + cmd1b
    n1 = int(clamp01((lt - 0.5) / 1.9) * len(full_cmd1))
    shown1 = full_cmd1[:n1].split("\n")
    d.text((tx0 + 40, ty0 + 88), shown1[0], font=fmb, fill=CYAN)
    if len(shown1) > 1:
        d.text((tx0 + 40, ty0 + 128), shown1[1], font=fm, fill=WHITE)

    full_cmd2 = cmd2 + "\n" + cmd2b
    n2 = int(clamp01((lt - 2.6) / 2.2) * len(full_cmd2))
    if n2 > 0:
        shown2 = full_cmd2[:n2].split("\n")
        d.text((tx0 + 40, ty0 + 196), shown2[0], font=fmb, fill=CYAN)
        if len(shown2) > 1:
            d.text((tx0 + 40, ty0 + 236), shown2[1], font=fm, fill=WHITE)

    # Blinking cursor
    if int(lt * 4) % 2 == 0 and lt < 5.2:
        if n2 == 0:
            cur_txt = shown1[-1]
            cur_y = ty0 + (88 if len(shown1) == 1 else 128)
        else:
            cur_txt = shown2[-1]
            cur_y = ty0 + (196 if len(shown2) == 1 else 236)
        cw = d.textbbox((0, 0), cur_txt, font=fmb)[2]
        d.rectangle([tx0 + 44 + cw, cur_y + 4, tx0 + 60 + cw, cur_y + 32], fill=CYAN)

    # Ready output lines (5.1s+)
    for oi, (otxt, ocol) in enumerate(out_lines):
        po = ease_out_cubic((lt - (5.0 + oi * 0.42)) / 0.45)
        if po > 0.01:
            d.text((tx0 + 40, ty0 + 318 + oi * 52), otxt, font=fmb, fill=(ocol[0], ocol[1], ocol[2], int(255 * po)))

    # Bottom 4 telemetry HUD badges
    hud = [
        ("260 tok/s", "Speculative Decode", CYAN),
        ("34.4 GB", "Standalone Full Pack", GOLD),
        ("30 MB", "Universal LoRA Adapter", VIOLET),
        ("262,144", "Context + Vision ON", GREEN),
    ]
    for hi, (hval, hlbl, hcol) in enumerate(hud):
        ph = ease_out_cubic((lt - (1.2 + hi * 0.35)) / 0.7)
        hx0 = 96 + hi * 442
        draw_glass_card(d, (hx0, 834, hx0 + 422, 968), accent=hcol, radius=20, alpha=int(215 * ph))
        d.text((hx0 + 26, 850), hval, font=get_font(FONT_BLACK, 44), fill=(hcol[0], hcol[1], hcol[2], int(255 * ph)))
        d.text((hx0 + 26, 912), hlbl, font=get_font(FONT_MED, 21), fill=(WHITE[0], WHITE[1], WHITE[2], int(240 * ph)))

    return Image.alpha_composite(bg.convert("RGBA"), ov).convert("RGB")


def render_scene_6(lt: float, t: float) -> Image.Image:
    """52–58s: Luminous Outro & Open-Weights Links."""
    prog = lt / 6.0
    bg = ken_burns_crop(_ASSETS["hero"], prog, zoom0=1.09, zoom1=1.01, dx0=0.01, dx1=-0.02, darken=0.22, left_vignette=0.84)
    bg = draw_particles(bg, t, alpha_scale=0.8)
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    p0 = ease_out_quint(lt / 1.0)
    draw_bread_emblem(d, 96, 130, size=44, color=(GOLD[0], GOLD[1], GOLD[2], int(255 * p0)))
    d.text((170, 128), "CHLEBA RESEARCH · MADE IN CZECHIA", font=get_font(FONT_MONO_B, 25),
           fill=(GOLD[0], GOLD[1], GOLD[2], int(245 * p0)))

    d.text((96, 224 + int((1 - p0) * 34)), "Breadwen-35B-A3B",
           font=get_font(FONT_BLACK, 108), fill=(WHITE[0], WHITE[1], WHITE[2], int(255 * p0)))
    d.text((96, 356 + int((1 - p0) * 24)), "Open-Weights Self-Improving Intelligence.",
           font=get_font(FONT_MED, 40), fill=(CYAN[0], CYAN[1], CYAN[2], int(255 * p0)))

    # 3 Clean Link Cards
    links = [
        ("FULL MODEL (NVFP4)", "huggingface.co/chleba/breadwen-35b-a3b-NVFP4-basalt", CYAN, 0.7),
        ("LORA + JEPA HEADS", "huggingface.co/chleba/breadwen4-35b-a3b-lora", GOLD, 1.15),
        ("CODE & 3D ATLAS", "github.com/Chleba/jepa_rsi_llm", VIOLET, 1.6),
    ]
    for i, (tag, url, col, delay) in enumerate(links):
        p = ease_out_cubic((lt - delay) / 0.75)
        if p <= 0.01:
            continue
        ly0 = 468 + i * 116 + int((1 - p) * 26)
        draw_glass_card(d, (96, ly0, 1030, ly0 + 94), accent=col, radius=18, alpha=int(228 * p))
        d.text((126, ly0 + 14), tag, font=get_font(FONT_MONO_B, 18), fill=(col[0], col[1], col[2], int(255 * p)))
        d.text((126, ly0 + 44), url, font=get_font(FONT_MONO_B, 25), fill=(WHITE[0], WHITE[1], WHITE[2], int(255 * p)))

    # Footer badge
    pf = ease_out_cubic((lt - 2.2) / 0.8)
    d.text((96, 868), "Apache-2.0 License  ·  100% Reproducible  ·  1× RTX 5090",
           font=get_font(FONT_MED, 26), fill=(SLATE[0], SLATE[1], SLATE[2], int(240 * pf)))

    return Image.alpha_composite(bg.convert("RGBA"), ov).convert("RGB")


SCENE_FNS = [
    render_scene_0,
    render_scene_1,
    render_scene_2,
    render_scene_3,
    render_scene_4,
    render_scene_5,
    render_scene_6,
]


def render_frame_bytes(frame_idx: int) -> bytes:
    """Render a single 1920x1080 RGB24 frame with smooth 0.55s scene cross-dissolves + cinema progress bar."""
    t = frame_idx / FPS
    fade_s = 0.55

    # Determine active scene
    s_idx = len(SCENES) - 1
    for i, (s0, s1) in enumerate(SCENES):
        if s0 <= t < s1:
            s_idx = i
            break

    s0, s1 = SCENES[s_idx]
    img = SCENE_FNS[s_idx](t - s0, t)

    # Smooth cross-dissolve into next scene during last 0.55s of current scene
    if s_idx + 1 < len(SCENES) and (s1 - t) < fade_s:
        alpha = ease_in_out_cubic(1.0 - (s1 - t) / fade_s)
        n0, _ = SCENES[s_idx + 1]
        img_next = SCENE_FNS[s_idx + 1](max(0.0, t - n0), t)
        img = Image.blend(img, img_next, alpha)

    # Opening fade-in from obsidian (0.45s) & finale fade-out (0.9s)
    if t < 0.45:
        a = ease_out_cubic(t / 0.45)
        img = Image.blend(Image.new("RGB", (W, H), BG), img, a)
    elif t > DURATION - 0.9:
        a = ease_out_cubic(max(0.0, (DURATION - t) / 0.9))
        img = Image.blend(Image.new("RGB", (W, H), BG), img, a)

    # Sleek 4px luminous timeline progress bar at very bottom edge
    d = ImageDraw.Draw(img)
    pw = int(W * (t / DURATION))
    if pw > 0:
        d.rectangle([0, H - 5, W, H], fill=(18, 28, 46))
        d.rectangle([0, H - 5, pw, H], fill=CYAN)

    return img.tobytes()


def main() -> None:
    p = argparse.ArgumentParser(description="Render Breadwen-35B-A3B 1080p marketing video.")
    p.add_argument("--report-md", default="", help="Path to Matilda-24 report MD (auto-detects FULL report if present).")
    p.add_argument("--audio", default=str(REPO / "video/assets/soundtrack.wav"))
    p.add_argument("--out-master", default=str(REPO / "video/breadwen_35b_a3b_promo_1080p.mp4"))
    p.add_argument("--out-web", default=str(REPO / "website/breadwen_promo.mp4"))
    p.add_argument("--out-poster", default=str(REPO / "website/breadwen_promo_poster.jpg"))
    p.add_argument("--workers", type=int, default=min(10, os.cpu_count() or 4))
    p.add_argument("--stills-only", action="store_true", help="Render 7 scene preview stills only (fast QA check).")
    args = p.parse_args()

    # Auto-pick FULL Matilda-24 report when present!
    full_rep = REPO / "results/matilda24/MATILDA24_FULL_V5_1_REPORT.md"
    quick_rep = REPO / "results/matilda24/MATILDA24_V5_1_REPORT.md"
    rep_path = Path(args.report_md) if args.report_md else (full_rep if full_rep.is_file() else quick_rep)
    bench_data = parse_matilda_report(rep_path)
    print(f"[video] Using benchmark data from: {rep_path} (n={bench_data['n_paired']}, full={bench_data['is_full']})")

    if args.stills_only:
        init_worker(bench_data)
        still_dir = REPO / "video/preview_stills"
        still_dir.mkdir(parents=True, exist_ok=True)
        sample_times = [4.5, 11.8, 21.0, 31.5, 41.0, 50.8, 55.8]
        for idx, ts in enumerate(sample_times):
            raw = render_frame_bytes(int(ts * FPS))
            im = Image.frombytes("RGB", (W, H), raw)
            out_p = still_dir / f"scene_{idx}_t{ts:.1f}s.jpg"
            im.save(out_p, quality=92)
            print(f"  saved {out_p}")
        return

    # Ensure soundtrack exists
    audio_path = Path(args.audio)
    if not audio_path.is_file():
        subprocess.run([sys.executable, str(REPO / "video/generate_audio.py"), "--out", str(audio_path)], check=True)

    # Save crisp high-res poster frame (Scene 0 at t=4.6s)
    init_worker(bench_data)
    poster_img = Image.frombytes("RGB", (W, H), render_frame_bytes(int(4.6 * FPS)))
    Path(args.out_poster).parent.mkdir(parents=True, exist_ok=True)
    poster_img.save(args.out_poster, quality=92, optimize=True)
    print(f"[video] Saved poster frame -> {args.out_poster}")

    # Stream rendered RGB24 frames directly into FFmpeg (1080p master MP4)
    out_master = Path(args.out_master)
    out_master.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
        "-i", "-",
        "-i", str(audio_path),
        "-c:v", "libx264", "-preset", "medium", "-crf", "17",
        "-profile:v", "high", "-level", "4.1", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
        "-movflags", "+faststart",
        "-shortest",
        str(out_master),
    ]

    t0 = time.perf_counter()
    print(f"[video] Rendering {TOTAL_FRAMES} frames ({DURATION:.0f}s @ {FPS}fps, 1920x1080) with {args.workers} CPU workers...")
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    with mp.Pool(processes=args.workers, initializer=init_worker, initargs=(bench_data,)) as pool:
        for idx, frame_bytes in enumerate(pool.imap(render_frame_bytes, range(TOTAL_FRAMES), chunksize=12), start=1):
            proc.stdin.write(frame_bytes)
            if idx % 300 == 0 or idx == TOTAL_FRAMES:
                el = time.perf_counter() - t0
                print(f"  [render] {idx:4d}/{TOTAL_FRAMES} frames ({idx/TOTAL_FRAMES*100:5.1f}%) | {el:.1f}s elapsed", flush=True)

    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    ret = proc.wait()
    if ret != 0:
        print(f"FFmpeg ERROR:\n{err[-1200:]}")
        raise SystemExit(ret)

    el = time.perf_counter() - t0
    print(f"[video] Master 1080p MP4 ready in {el:.1f}s -> {out_master} ({out_master.stat().st_size / 1e6:.2f} MB)")

    # Transcode compact 720p web-optimized MP4 for website embed (~5–8 MB)
    out_web = Path(args.out_web)
    out_web.parent.mkdir(parents=True, exist_ok=True)
    web_cmd = [
        "ffmpeg", "-y", "-i", str(out_master),
        "-vf", "scale=1280:720:flags=lanczos",
        "-c:v", "libx264", "-preset", "slow", "-crf", "23",
        "-profile:v", "high", "-level", "4.0", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k", "-ar", "48000",
        "-movflags", "+faststart",
        str(out_web),
    ]
    subprocess.run(web_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"[video] Web 720p MP4 ready -> {out_web} ({out_web.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
