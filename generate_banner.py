#!/usr/bin/env python3
"""Generate assets/creation-of-adam.gif — a hi-tech futuristic pixel-art banner.

Everything is drawn on a logical 300x75 pixel-art canvas using a curated
32-colour palette, then upscaled 4x with nearest-neighbour sampling to
1200x300 so every logical pixel is a crisp 4x4 screen pixel.

Scene
-----
* ordered-dithered night sky with animated Bayer-dithered pixel aurora
* twinkling stars, plus-shaped sparkles and an occasional shooting star
* a shaded ringed pixel planet with an orbiting moon (top-right)
* dim vertical pixel data-rain in the sky
* concentric dotted radar arcs with a rotating dithered radar sweep
* twin neon skyline clusters with rim lights, blinking windows, antennas
* a perspective neon grid floor with travelling energy pulses
* a horizon data bus carrying light packets between the clusters
* rotating dashed orbit rings with glowing comet nodes around the core
* a custom block-pixel "SNSX" wordmark: dithered white -> ice -> cyan ->
  emerald gradient, animated pixel shimmer sweep, gentle per-letter bob,
  brief digital glitch slices and a dithered pixel halo
* drifting pixel motes and compact 3x5 pixel-font HUD readouts

Every animated quantity is periodic over the loop (integer multiples of
phase = 2*pi*frame/frames, or modulo-1 travel), so the loop is seamless.

Usage:
    python3 generate_banner.py
    python3 generate_banner.py --preview preview.png --preview-frame 12
    python3 generate_banner.py --frames 60 --fps 24 --width 1200 --height 300

Requires Python 3.10+ (3.9 also works), Pillow, numpy and scipy.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

# ---------------------------------------------------------------------------
# Curated 32-colour palette (index -> colour)
# ---------------------------------------------------------------------------
PALETTE_HEX = [
    "04060d", "070b18", "0b1124", "101a36", "16244a", "1d3060", "27437f", "31589f",
    "0d3b4d", "0e6070", "149aa3", "22cfd6", "63f0ef", "c6fbff",
    "0a3328", "0e5a3d", "149152", "22cf73", "74f7a4",
    "1e1036", "35195c", "52288c", "7739c9", "a568f2", "d48cff", "ff5ec4", "ff9be0",
    "ff3b6b", "ff8a3d", "ffe066",
    "9fb4d6", "f2fbff",
]
PALETTE_RGB = [tuple(int(h[i:i + 2], 16) for i in (0, 2, 4)) for h in PALETTE_HEX]
assert len(PALETTE_RGB) == 32

# Semantic names for palette indices used throughout the scene.
C_VOID, C_NIGHT0, C_NIGHT1, C_NIGHT2, C_NAVY, C_INDIGO, C_STEEL_D, C_STEEL = range(8)
C_TEAL_D, C_TEAL, C_TURQ, C_CYAN, C_ICE, C_PALE = range(8, 14)
C_GRN_D, C_GRN, C_EMER_D, C_EMER, C_MINT = range(14, 19)
C_VIOLET_D, C_VIOLET0, C_VIOLET1, C_VIOLET2, C_VIOLET3, C_ORCHID, C_PINK, C_PINK_L = range(19, 27)
C_RED, C_ORANGE, C_YELLOW = 27, 28, 29
C_STEEL_L, C_WHITE = 30, 31

# 8x8 ordered Bayer matrix, normalised to (0, 1).
BAYER8 = (np.array([
    [0, 32, 8, 40, 2, 34, 10, 42],
    [48, 16, 56, 24, 50, 18, 58, 26],
    [12, 44, 4, 36, 14, 46, 6, 38],
    [60, 28, 52, 20, 62, 30, 54, 22],
    [3, 35, 11, 43, 1, 33, 9, 41],
    [51, 19, 59, 27, 49, 17, 57, 25],
    [15, 47, 7, 39, 13, 45, 5, 37],
    [63, 31, 55, 23, 61, 29, 53, 21],
], dtype=np.float32) + 0.5) / 64.0


def table_height(seed: int, count: int, spread: float = 1.0) -> np.ndarray:
    """Deterministic pseudo-random float table in [0, 1)."""
    return np.random.default_rng(seed).random(count).astype(np.float32)


# ---------------------------------------------------------------------------
# Pixel drawing primitives (clip safely to the logical canvas)
# ---------------------------------------------------------------------------
def put(cv: np.ndarray, x: int, y: int, c: int) -> None:
    h, w = cv.shape
    if 0 <= x < w and 0 <= y < h:
        cv[y, x] = c


def hline(cv: np.ndarray, x0: int, x1: int, y: int, c: int) -> None:
    h, w = cv.shape
    if 0 <= y < h:
        xa, xb = max(0, min(x0, x1)), min(w - 1, max(x0, x1))
        if xa <= xb:
            cv[y, xa:xb + 1] = c


def vline(cv: np.ndarray, x: int, y0: int, y1: int, c: int) -> None:
    h, w = cv.shape
    if 0 <= x < w:
        ya, yb = max(0, min(y0, y1)), min(h - 1, max(y0, y1))
        if ya <= yb:
            cv[ya:yb + 1, x] = c


def rect_fill(cv: np.ndarray, x0: int, y0: int, x1: int, y1: int, c: int) -> None:
    h, w = cv.shape
    xa, xb = max(0, min(x0, x1)), min(w - 1, max(x0, x1))
    ya, yb = max(0, min(y0, y1)), min(h - 1, max(y0, y1))
    if xa <= xb and ya <= yb:
        cv[ya:yb + 1, xa:xb + 1] = c


def line_px(cv: np.ndarray, x0: int, y0: int, x1: int, y1: int, c: int) -> None:
    """Bresenham pixel line."""
    x0, y0, x1, y1 = int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))
    dx, sx = abs(x1 - x0), 1 if x0 < x1 else -1
    dy, sy = -abs(y1 - y0), 1 if y0 < y1 else -1
    err = dx + dy
    while True:
        put(cv, x0, y0, c)
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x0 += sx
        if e2 <= dx:
            err += dx
            y0 += sy


def dither_pick(threshold: float, frac: float, lo: int, hi: int) -> int:
    """Ordered-dither between two palette indices."""
    return hi if frac > threshold else lo


# ---------------------------------------------------------------------------
# 3x5 pixel font for the compact HUD readouts
# ---------------------------------------------------------------------------
FONT: dict[str, tuple[str, ...]] = {
    "A": ("010", "101", "111", "101", "101"), "B": ("110", "101", "110", "101", "110"),
    "C": ("011", "100", "100", "100", "011"), "D": ("110", "101", "101", "101", "110"),
    "E": ("111", "100", "110", "100", "111"), "F": ("111", "100", "110", "100", "100"),
    "G": ("011", "100", "101", "101", "011"), "H": ("101", "101", "111", "101", "101"),
    "I": ("111", "010", "010", "010", "111"), "J": ("001", "001", "001", "101", "010"),
    "K": ("101", "101", "110", "101", "101"), "L": ("100", "100", "100", "100", "111"),
    "M": ("10001", "11011", "10101", "10001", "10001"), "N": ("101", "111", "111", "101", "101"),
    "O": ("010", "101", "101", "101", "010"), "P": ("110", "101", "110", "100", "100"),
    "Q": ("010", "101", "101", "110", "011"), "R": ("110", "101", "110", "101", "101"),
    "S": ("011", "100", "010", "001", "110"), "T": ("111", "010", "010", "010", "010"),
    "U": ("101", "101", "101", "101", "111"), "V": ("101", "101", "101", "101", "010"),
    "W": ("101", "101", "111", "111", "101"), "X": ("101", "101", "010", "101", "101"),
    "Y": ("101", "101", "010", "010", "010"), "Z": ("111", "001", "010", "100", "111"),
    "0": ("111", "101", "101", "101", "111"), "1": ("010", "110", "010", "010", "111"),
    "2": ("110", "001", "010", "100", "111"), "3": ("110", "001", "010", "001", "110"),
    "4": ("101", "101", "111", "001", "001"), "5": ("111", "100", "110", "001", "110"),
    "6": ("011", "100", "111", "101", "111"), "7": ("111", "001", "010", "010", "010"),
    "8": ("111", "101", "111", "101", "111"), "9": ("111", "101", "111", "001", "110"),
    "&": ("010", "101", "010", "101", "011"), ".": ("000", "000", "000", "000", "010"),
    " ": ("000", "000", "000", "000", "000"),
}


def char_width(ch: str) -> int:
    glyph = FONT.get(ch)
    return len(glyph[0]) if glyph is not None else 3


def text_width(text: str, spacing: int = 1) -> int:
    text = text.upper()
    return max(0, sum(char_width(c) for c in text) + spacing * max(0, len(text) - 1))


def draw_text(cv: np.ndarray, text: str, x: int, y: int, color: int, spacing: int = 1) -> None:
    cx = x
    for ch in text.upper():
        glyph = FONT.get(ch)
        if glyph is not None:
            for ry, row in enumerate(glyph):
                for rx, bit in enumerate(row):
                    if bit == "1":
                        put(cv, cx + rx, y + ry, color)
            cx += len(glyph[0]) + spacing
        else:
            cx += 3 + spacing


def draw_text_right(cv: np.ndarray, text: str, right_x: int, y: int, color: int,
                    spacing: int = 1) -> int:
    x = right_x - text_width(text, spacing) + 1
    draw_text(cv, text, x, y, color, spacing)
    return x


# ---------------------------------------------------------------------------
# Static sprite specifications (stars, data-rain, motes, skyline)
# ---------------------------------------------------------------------------
def make_stars(w: int, h: int, count: int = 118, seed: int = 11) -> list[tuple]:
    rng = np.random.default_rng(seed)
    colors = [C_STEEL_L, C_ICE, C_CYAN, C_YELLOW, C_PALE, C_ICE, C_WHITE]
    stars: list[tuple] = []
    for _ in range(count):
        x = int(rng.integers(1, w - 1))
        y = int(rng.integers(1, int(h * 0.78)))
        freq = int(rng.integers(1, 4))
        off = float(rng.uniform(0.0, 2.0 * math.pi))
        color = int(colors[int(rng.integers(0, len(colors)))])
        big = bool(rng.random() < 0.075) and y < h * 0.62
        stars.append((x, y, freq, off, color, big))
    return stars


def make_rain(w: int, h: int, count: int = 30, seed: int = 31) -> list[tuple]:
    rng = np.random.default_rng(seed)
    cols: list[tuple] = []
    for _ in range(count):
        x = int(rng.integers(1, w - 1))
        start = int(rng.integers(0, h))
        cycles = int(rng.choice([1, 1, 2]))
        length = int(rng.integers(4, 11))
        family = int(rng.choice([0, 0, 1, 2]))  # cyan / emerald / violet
        cols.append((x, start, cycles, length, family))
    return cols


def make_motes(w: int, h: int, count: int = 26, seed: int = 57) -> list[tuple]:
    rng = np.random.default_rng(seed)
    palette = [C_ICE, C_CYAN, C_EMER, C_MINT, C_VIOLET3, C_PINK, C_STEEL_L, C_WHITE]
    motes: list[tuple] = []
    for _ in range(count):
        x0 = float(rng.uniform(2, w - 2))
        y0 = float(rng.uniform(4, h * 0.86))
        ax = float(rng.uniform(3, 14))
        ay = float(rng.uniform(2, 7))
        f1 = int(rng.integers(1, 3))
        f2 = int(rng.integers(1, 4))
        off = float(rng.uniform(0, 2 * math.pi))
        color = int(palette[int(rng.integers(0, len(palette)))])
        motes.append((x0, y0, ax, ay, f1, f2, off, color))
    return motes


SKYLINE_LAYOUT = [
    # left cluster: (x0, x1, height, accent, setback_w, antenna_h)
    (4, 12, 9, C_CYAN, 0, 0),
    (13, 21, 14, C_VIOLET3, 2, 0),
    (22, 30, 10, C_EMER, 0, 0),
    (31, 42, 20, C_CYAN, 4, 4),
    (43, 49, 12, C_PINK, 0, 0),
    (50, 60, 24, C_EMER, 3, 5),
    (61, 67, 15, C_TURQ, 0, 0),
    (68, 80, 29, C_CYAN, 5, 7),
    (81, 88, 18, C_VIOLET3, 2, 0),
    (89, 94, 8, C_PINK, 0, 0),
    # right cluster
    (206, 212, 7, C_TURQ, 0, 0),
    (213, 224, 18, C_EMER, 3, 4),
    (225, 238, 32, C_CYAN, 5, 8),
    (239, 247, 16, C_PINK, 0, 0),
    (248, 259, 25, C_VIOLET3, 4, 5),
    (260, 266, 12, C_TURQ, 0, 0),
    (267, 277, 20, C_EMER, 2, 3),
    (278, 285, 11, C_ORANGE, 0, 0),
    (286, 295, 15, C_CYAN, 0, 0),
]

ACCENT_TONES = {
    C_CYAN: (C_TEAL_D, C_TEAL, C_CYAN),
    C_EMER: (C_GRN_D, C_GRN, C_EMER),
    C_VIOLET3: (C_VIOLET_D, C_VIOLET1, C_VIOLET3),
    C_PINK: (C_VIOLET0, C_VIOLET2, C_PINK),
    C_TURQ: (C_TEAL_D, C_TEAL, C_TURQ),
    C_ORANGE: (C_VIOLET_D, C_RED, C_ORANGE),
}


def make_skyline(h: int, seed: int = 21) -> dict:
    rng = np.random.default_rng(seed)
    base = 63
    bodies = [C_NIGHT1, C_NIGHT2, C_NAVY, C_NIGHT2, C_INDIGO]
    buildings: list[dict] = []
    windows: list[tuple] = []
    antennas: list[dict] = []
    win_colors = [C_ICE, C_CYAN, C_TURQ, C_EMER, C_MINT, C_VIOLET3, C_PINK,
                  C_YELLOW, C_ORANGE, C_CYAN, C_EMER, C_ICE]
    for idx, (x0, x1, height, accent, setback, ant_h) in enumerate(SKYLINE_LAYOUT):
        top = base - height + 1
        body = bodies[idx % len(bodies)]
        b = dict(x0=x0, x1=x1, top=top, base=base, body=body, accent=accent,
                 setback=setback, tier_top=top - 2 if setback else top,
                 ant_h=ant_h, index=idx)
        buildings.append(b)
        # Windows: sparse 2-px grid, each with its own life pattern.
        for wy in range(top + 3, base - 1, 2):
            for wx in range(x0 + 2, x1 - 1, 2):
                if rng.random() < 0.42:
                    continue
                color = int(win_colors[int(rng.integers(0, len(win_colors)))])
                mode = int(rng.choice([0, 1, 1, 2, 2, 3]))
                cycles = int(rng.choice([1, 2, 3]))
                off = float(rng.uniform(0.0, 1.0))
                windows.append((wx, wy, color, mode, cycles, off))
        if ant_h > 0:
            cx = (x0 + x1) // 2
            warm = bool(rng.random() < 0.55)
            antennas.append(dict(x=cx, top=b["tier_top"] - ant_h, base=b["tier_top"],
                                 color=C_RED if warm else accent, offset=float(rng.uniform(0, 6.28))))
    return dict(buildings=buildings, windows=windows, antennas=antennas)


# ---------------------------------------------------------------------------
# Custom block-pixel "SNSX" wordmark (4 letters, each 22x40, stroke 3, gap 5)
# ---------------------------------------------------------------------------
WORD_X0, WORD_Y0 = 98, 10
LETTER_W, LETTER_H = 22, 40
LETTER_STEP = 27          # 22 px glyph + 5 px gap
WORD_W = LETTER_STEP * 3 + LETTER_W   # 103 px (x = 98..200)
LETTER_Y0, LETTER_Y1 = WORD_Y0, WORD_Y0 + LETTER_H - 1

GRAD_LADDER = np.array([C_WHITE, C_PALE, C_ICE, C_CYAN, C_TURQ, C_TEAL,
                        C_EMER, C_MINT], dtype=np.int16)
GLITCH_WINDOWS = [(0.155, 0.192), (0.452, 0.484), (0.762, 0.802)]


def _fill_mask(mask: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> None:
    mask[max(0, y0):min(mask.shape[0], y1 + 1), max(0, x0):min(mask.shape[1], x1 + 1)] = True


def build_letter_masks() -> list[np.ndarray]:
    """Return 40x22 boolean masks for the block-pixel letters S, N, S, X."""
    # --- S ---
    s = np.zeros((LETTER_H, LETTER_W), dtype=bool)
    _fill_mask(s, 4, 0, 18, 2)       # top bar
    _fill_mask(s, 2, 2, 4, 18)       # upper-left stem
    _fill_mask(s, 2, 18, 19, 20)     # middle bar
    _fill_mask(s, 17, 20, 19, 37)    # lower-right stem
    _fill_mask(s, 3, 37, 18, 39)     # bottom bar
    _fill_mask(s, 3, 3, 3, 3)        # tiny corner steps for a hand-pixelled feel
    _fill_mask(s, 18, 36, 18, 36)
    _fill_mask(s, 5, 1, 5, 1)
    _fill_mask(s, 16, 38, 16, 38)

    # --- N ---
    n = np.zeros((LETTER_H, LETTER_W), dtype=bool)
    _fill_mask(n, 2, 0, 4, 39)
    _fill_mask(n, 17, 0, 19, 39)
    for y in range(LETTER_H):
        xs = 2 + int(round((y // 2) * 15.0 / 19.0))
        _fill_mask(n, xs, y, xs + 2, y)
    # knock out two accent pixels so the staircase reads cleaner
    n[1, 5] = False
    n[38, 16] = False

    # --- X ---
    x = np.zeros((LETTER_H, LETTER_W), dtype=bool)
    for y in range(LETTER_H):
        stepx = int(round((y // 2) * 15.0 / 19.0))
        xl = 2 + stepx
        xr = 17 - stepx
        _fill_mask(x, xl, y, xl + 2, y)
        _fill_mask(x, xr, y, xr + 2, y)
    return [s, n, s, x]


LETTER_MASKS = build_letter_masks()
LETTER_BITS = [np.argwhere(m) for m in LETTER_MASKS]  # (ly, lx) coordinates


def get_glitch(u: float) -> list[tuple[int, int, int, int]]:
    """Return active glitch slices [(y0, y1, dx, kind), ...] for loop position u."""
    for wi, (a, b) in enumerate(GLITCH_WINDOWS):
        if a <= u < b:
            p = (u - a) / (b - a)
            sub = min(3, int(p * 4))
            rng = random.Random(9001 + wi * 37 + sub * 13)
            slices: list[tuple[int, int, int, int]] = []
            for _ in range(int(rng.choice([2, 3]))):
                y0 = rng.randint(LETTER_Y0 + 3, LETTER_Y1 - 5)
                y1 = min(LETTER_Y1 - 1, y0 + rng.randint(2, 5))
                dx = int(rng.choice([-4, -3, -2, 2, 3, 4]))
                kind = int(rng.choice([0, 1, 2, 2]))
                slices.append((y0, y1, dx, kind))
            return slices
    return []


# ---------------------------------------------------------------------------
# Scene renderer
# ---------------------------------------------------------------------------
class BannerRenderer:
    def __init__(self, w: int, h: int) -> None:
        self.w, self.h = w, h
        self.yy, self.xx = np.mgrid[0:h, 0:w].astype(np.float32)
        self.xi = self.xx.astype(np.int32)
        self.yi = self.yy.astype(np.int32)
        self.TH = np.tile(BAYER8, (h // 8 + 2, w // 8 + 2))[:h, :w]
        self.stars = make_stars(w, h)
        self.rain = make_rain(w, h)
        self.motes = make_motes(w, h)
        self.skyline = make_skyline(h)
        self.rings = [
            dict(rx=70.0, ry=28.0, rot=math.radians(-8.0), dash=14, duty=0.56,
                 spin=1.0, bright=C_CYAN, mid=C_TEAL, alpha=0.95),
            dict(rx=54.0, ry=21.5, rot=math.radians(10.0), dash=10, duty=0.50,
                 spin=-1.0, bright=C_VIOLET3, mid=C_VIOLET1, alpha=0.88),
        ]
        # (ring index, initial theta, direction, tail radians, head colour)
        self.comets = [
            (0, 0.55, 1.0, 0.62, C_CYAN),
            (0, 0.55 + math.pi, -1.0, 0.50, C_ICE),
            (1, 2.25, 1.0, 0.72, C_PINK_L),
        ]
        self.aurora = [
            dict(cy=26.0, a1=5.5, k1=0.042, s1=1.0, o1=0.3, a2=2.6, k2=0.085,
                 s2=-1.0, o2=1.6, thk=5.0, kc=0.21, sc=-1.0, oc=0.2, strength=1.08,
                 wc=62.0, wr=96.0, cols=(C_GRN_D, C_GRN, C_EMER_D)),
            dict(cy=13.0, a1=4.5, k1=0.050, s1=-1.0, o1=2.1, a2=2.0, k2=0.10,
                 s2=1.0, o2=0.5, thk=4.2, kc=0.26, sc=1.0, oc=1.1, strength=1.02,
                 wc=152.0, wr=100.0, cols=(C_TEAL_D, C_TEAL, C_TURQ)),
            dict(cy=32.0, a1=5.0, k1=0.048, s1=1.0, o1=0.9, a2=2.5, k2=0.08,
                 s2=-1.0, o2=2.1, thk=4.8, kc=0.23, sc=-1.0, oc=0.6, strength=1.05,
                 wc=260.0, wr=78.0, cols=(C_VIOLET_D, C_VIOLET1, C_VIOLET2)),
        ]

    # -- sky, rain, aurora, stars, motes -----------------------------------

    def draw_sky(self, cv: np.ndarray, phase: float, u: float) -> None:
        yy, xx, th = self.yy, self.xx, self.TH
        ys = np.array([0.0, 20.0, 38.0, 50.0, 59.0, 63.0], dtype=np.float32)
        vs = np.array([0.0, 0.9, 1.85, 2.95, 3.8, 4.7], dtype=np.float32)
        col = np.interp(yy[:, 0], ys, vs).astype(np.float32)
        base = np.repeat(col[:, None], self.w, axis=1)
        lo = np.floor(base).astype(np.int32)
        frac = base - lo
        idx = np.where(frac > th, np.minimum(lo + 1, 5), lo)
        cv[...] = idx.astype(np.uint8)

        # Dim data-rain falling through the clean sky (before aurora paints over it).
        for x, start, cycles, length, family in self.rain:
            head = (start + u * cycles * self.h) % self.h
            for k in range(length):
                y = int(head) - k
                if 0 <= y <= 62:
                    if k == 0:
                        c = (C_CYAN, C_EMER, C_VIOLET3)[family]
                    elif k < length * 0.45:
                        c = (C_TEAL, C_GRN, C_VIOLET1)[family]
                    else:
                        c = (C_TEAL_D, C_GRN_D, C_VIOLET_D)[family]
                    cv[y, x] = c

        # Ordered-dithered pixel aurora ribbons.
        for b in self.aurora:
            yc = (b["cy"]
                  + b["a1"] * np.sin(xx * b["k1"] + phase * b["s1"] + b["o1"])
                  + b["a2"] * np.sin(xx * b["k2"] + phase * b["s2"] + b["o2"]))
            prof = np.exp(-((yy - yc) / b["thk"]) ** 2)
            curtain = 0.66 + 0.34 * np.sin(xx * b["kc"] + phase * b["sc"] + b["oc"])
            env = np.exp(-((xx - b["wc"]) / b["wr"]) ** 2)
            r = prof * curtain * env * b["strength"]
            paint = (r > th) & (yy < 63.5)
            tier = np.where(r > 0.72, 2, np.where(r > 0.42, 1, 0))
            lut = np.array(b["cols"], dtype=np.uint8)
            cv[paint] = lut[tier[paint]]

        # City-light haze hugging the horizon behind each skyline cluster.
        glow_l = np.exp(-((xx - 44.0) / 46.0) ** 2 - ((yy - 63.0) / 6.0) ** 2)
        glow_r = np.exp(-((xx - 258.0) / 46.0) ** 2 - ((yy - 63.0) / 6.0) ** 2)
        cv[(glow_l * 0.85 > th) & (yy < 64.0)] = C_VIOLET_D
        cv[(glow_r * 0.85 > th) & (yy < 64.0)] = C_TEAL_D

    def draw_stars(self, cv: np.ndarray, phase: float, u: float) -> None:
        dim_map = {C_STEEL_L: C_STEEL_D, C_ICE: C_TEAL, C_CYAN: C_TEAL_D,
                   C_YELLOW: C_ORANGE, C_PALE: C_TURQ, C_WHITE: C_ICE}
        for x, y, freq, off, color, big in self.stars:
            tw = 0.5 + 0.5 * math.sin(phase * freq + off)
            if big:
                if tw > 0.30:
                    arm = 2 if tw > 0.80 else 1
                    arm_c = C_PALE if tw > 0.70 else C_ICE
                    put(cv, x, y, C_WHITE)
                    for d in range(1, arm + 1):
                        c = arm_c if d == 1 else C_CYAN
                        put(cv, x + d, y, c)
                        put(cv, x - d, y, c)
                        put(cv, x, y + d, c)
                        put(cv, x, y - d, c)
                elif tw > 0.15:
                    put(cv, x, y, C_CYAN)
            else:
                if tw > 0.66:
                    put(cv, x, y, color)
                elif tw > 0.30:
                    put(cv, x, y, dim_map.get(color, C_STEEL_D))
        # Occasional shooting star in the upper-left sky.
        if 0.155 <= u <= 0.265:
            tt = (u - 0.155) / 0.11
            env = math.sin(math.pi * tt)
            hx, hy = 16.0 + tt * 60.0, 4.0 + tt * 14.0
            trail = [C_WHITE, C_PALE, C_ICE, C_ICE, C_CYAN, C_CYAN, C_TURQ, C_TURQ, C_TEAL]
            for k, c in enumerate(trail):
                if k / len(trail) < env * 1.1:
                    put(cv, int(round(hx - k * 1.65)), int(round(hy - k * 0.4)), c)

    def draw_motes(self, cv: np.ndarray, phase: float) -> None:
        for x0, y0, ax, ay, f1, f2, off, color in self.motes:
            x = int(round(x0 + ax * math.sin(phase * f1 + off)))
            y = int(round(y0 + ay * math.sin(phase * f2 + off * 1.7)))
            blink = 0.5 + 0.5 * math.sin(phase * (f1 + 1) + off * 2.3)
            if blink > 0.30 and 0 <= y <= 62:
                put(cv, x, y, color if blink > 0.55 else C_STEEL_D)

    # -- radar, horizon bus, orbit rings -----------------------------------

    @staticmethod
    def ellipse_point(cx: float, cy: float, rx: float, ry: float,
                      rot: float, theta: float) -> tuple[float, float]:
        ex = rx * math.cos(theta)
        ey = ry * math.sin(theta)
        cr, sr = math.cos(rot), math.sin(rot)
        return cx + ex * cr - ey * sr, cy + ex * sr + ey * cr

    def draw_radar(self, cv: np.ndarray, phase: float) -> None:
        xx, yy, th = self.xx, self.yy, self.TH
        dx, dy = xx - 150.0, yy - 58.0
        dist = np.sqrt(dx * dx + dy * dy)
        ang = np.arctan2(dy, dx)
        rdist = np.rint(dist).astype(np.int32)
        y_ok = yy <= 62.5
        rings = [(9, C_TURQ, 4, 0.0), (14, C_TEAL, 5, 1.2),
                 (19, C_CYAN, 4, 2.1), (24, C_TEAL, 5, 0.4)]
        for idx, (r, base, mod, off) in enumerate(rings):
            ring = (rdist == r) & y_ok & (dist > 0.5)
            dash = 0.52 + 0.48 * np.sin(mod * ang + phase * (1.0 if idx % 2 == 0 else -1.0) + off)
            strength = dash * (0.92 - 0.06 * idx)
            paint = ring & (strength > th)
            if paint.any():
                cols = np.where(strength[paint] > 0.76,
                                C_CYAN if idx < 3 else C_TURQ, base).astype(np.uint8)
                cv[paint] = cols

        # Rotating dithered radar sweep with a bright leading edge.
        theta_s = phase
        dth = np.arctan2(np.sin(ang - theta_s), np.cos(ang - theta_s))
        radial_ok = (dist >= 4.0) & (dist <= 27.0) & y_ok
        wedge = (dth <= 0.05) & (dth >= -1.05) & radial_ok
        trail = np.clip(1.0 + dth / 1.05, 0.0, 1.0)
        radial = np.clip(1.12 - dist / 29.0, 0.12, 1.0)
        s = trail * radial
        edge = radial_ok & (dth > -0.085) & (dth <= 0.05)
        paint = (wedge & (s * 0.96 > th)) | edge
        if paint.any():
            col = np.full(paint.shape, C_TEAL_D, dtype=np.uint8)
            col[s > 0.40] = C_TEAL
            col[s > 0.66] = C_TURQ
            col[edge] = C_ICE
            cv[paint] = col[paint]

    def draw_bus(self, cv: np.ndarray, u: float) -> None:
        w, y = self.w, 61
        for x in range(0, w, 4):
            put(cv, x, y, C_TEAL_D)
            put(cv, x + 1, y, C_TEAL_D)
        for x in range(12, w, 36):
            put(cv, x, y - 1, C_STEEL_D)
            put(cv, x, y, C_TEAL)
        ramps = [
            [C_TEAL_D, C_TEAL, C_TURQ, C_CYAN, C_ICE],
            [C_GRN_D, C_GRN, C_EMER, C_MINT, C_PALE],
            [C_VIOLET_D, C_VIOLET1, C_VIOLET3, C_ORCHID, C_PINK_L],
        ]
        for i in range(10):
            direction = 1 if i % 2 == 0 else -1
            cycles = 1 + (i % 2)
            start = (i * 31 + 7) % w
            hx = (start + direction * u * cycles * w) % w
            length = 9 + (i % 4)
            ramp = ramps[i % 3]
            for k in range(length):
                x = int(round(hx - direction * k)) % w
                frac = 1.0 - k / float(length)
                ci = min(4, int(frac * 5.0))
                c = ramp[ci]
                if k == 0:
                    c = C_WHITE if (i % 2 == 0) else ramp[4]
                put(cv, x, y, c)

    def draw_rings(self, cv: np.ndarray, phase: float, u: float) -> None:
        cx, cy = 150.0, 30.0
        t = np.linspace(0.0, 2.0 * math.pi, 1000, endpoint=False)
        for ring in self.rings:
            rx, ry, rot = ring["rx"], ring["ry"], ring["rot"]
            cr, sr = math.cos(rot), math.sin(rot)
            ex, ey = rx * np.cos(t), ry * np.sin(t)
            xr = cx + ex * cr - ey * sr
            yr = cy + ex * sr + ey * cr
            xi = np.rint(xr).astype(np.int32)
            yi = np.rint(yr).astype(np.int32)
            valid = (xi >= 0) & (xi < self.w) & (yi >= 0) & (yi < self.h)
            frac = ((t / (2.0 * math.pi)) * ring["dash"] * ring["spin"] + u) % 1.0
            active = valid & (frac < ring["duty"])
            k = np.where(active, np.sin(math.pi * np.minimum(frac / ring["duty"], 1.0)), 0.0)
            strength = k * ring["alpha"]
            paint = active & (strength > self.TH[np.clip(yi, 0, self.h - 1),
                                                np.clip(xi, 0, self.w - 1)] * 0.85)
            cols = np.where(strength > 0.62, ring["bright"], ring["mid"]).astype(np.uint8)
            cv[yi[paint], xi[paint]] = cols[paint]

        # Comet nodes with smooth fading tails riding the rings.
        for ridx, theta0, direction, tail, color in self.comets:
            ring = self.rings[ridx]
            rx, ry, rot = ring["rx"], ring["ry"], ring["rot"]
            theta = theta0 + direction * phase
            steps = 26
            for j in range(steps, 0, -1):
                f = j / float(steps)
                th = theta - direction * tail * f
                x, y = self.ellipse_point(cx, cy, rx, ry, rot, th)
                if f > 0.74:
                    c = C_STEEL_D
                elif f > 0.46:
                    c = ring["mid"]
                elif f > 0.22:
                    c = ring["bright"]
                else:
                    c = C_PALE if color in (C_CYAN, C_ICE) else color
                put(cv, int(round(x)), int(round(y)), c)
            hx, hy = self.ellipse_point(cx, cy, rx, ry, rot, theta)
            ix, iy = int(round(hx)), int(round(hy))
            put(cv, ix, iy, C_WHITE)
            put(cv, ix + 1, iy, color)
            put(cv, ix, iy + 1, color)
            put(cv, ix + 1, iy + 1, C_PALE if color != C_ICE else C_WHITE)

    # -- ringed pixel planet and orbiting moon ------------------------------

    def draw_planet(self, cv: np.ndarray, phase: float) -> None:
        px, py, r = 264, 30, 8
        rx, ry, rot = 15.0, 4.6, math.radians(-12.0)
        cr, sr = math.cos(rot), math.sin(rot)

        # Moon position on a tilted orbit.
        mrx, mry = 13.0, 4.8
        mth = phase + 0.8
        mex, mey = mrx * math.cos(mth), mry * math.sin(mth)
        mx = px + mex * cr - mey * sr
        my = py + mex * sr + mey * cr
        moon_front = mey > 0

        def draw_moon() -> None:
            ix, iy = int(round(mx)), int(round(my))
            put(cv, ix, iy, C_WHITE)
            put(cv, ix + 1, iy, C_PALE)
            put(cv, ix, iy + 1, C_ICE)
            put(cv, ix + 1, iy + 1, C_STEEL)

        def draw_ring_half(front: bool) -> None:
            samples = 240
            for k in range(samples):
                th = 2.0 * math.pi * k / samples
                ex, ey = rx * math.cos(th), ry * math.sin(th)
                if (ey > 0.0) != front:
                    continue
                seg = (th / (2.0 * math.pi)) % 1.0
                if 0.56 < seg < 0.65:      # Cassini-style gap
                    continue
                x = px + ex * cr - ey * sr
                y = py + ex * sr + ey * cr
                dx, dy = x - px, y - py
                if not front and dx * dx + dy * dy <= (r + 0.4) ** 2:
                    continue
                inten = (0.76 if front else 0.48) + 0.22 * math.sin(th * 2.0 + phase * 2.0 + 0.6)
                if inten > 0.82:
                    c = C_ICE
                elif inten > 0.66:
                    c = C_CYAN
                elif inten > 0.50:
                    c = C_TURQ
                elif inten > 0.34:
                    c = C_TEAL
                else:
                    c = C_TEAL_D
                put(cv, int(round(x)), int(round(y)), c)

        if not moon_front:
            draw_moon()
        draw_ring_half(False)

        # Shaded gas-giant body with dithered palette banding.
        lx, ly, lz = -0.55, -0.62, 0.56
        norm = math.sqrt(lx * lx + ly * ly + lz * lz)
        lx, ly, lz = lx / norm, ly / norm, lz / norm
        ramp = np.array([C_VIOLET_D, C_VIOLET0, C_VIOLET1, C_VIOLET2,
                         C_VIOLET3, C_ORCHID], dtype=np.uint8)
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                d2 = dx * dx + dy * dy
                if d2 > r * r:
                    continue
                nx, ny = dx / float(r), dy / float(r)
                nz = math.sqrt(max(0.0, 1.0 - d2 / float(r * r)))
                lam = max(0.0, nx * lx + ny * ly + nz * lz)
                stripe = 0.5 + 0.5 * math.sin(dy * 0.95 + dx * 0.25 + 0.6)
                v = 0.10 + 0.78 * (lam ** 0.9) + 0.16 * (stripe - 0.5)
                v = min(1.0, max(0.0, v))
                pos = v * (len(ramp) - 1)
                base = min(len(ramp) - 2, int(pos))
                frac = pos - base
                th = self.TH[(py + dy) % 8, (px + dx) % 8]
                c = ramp[base + (1 if frac > th else 0)]
                put(cv, px + dx, py + dy, int(c))
        put(cv, px - 3, py - 3, C_PALE)
        put(cv, px - 2, py - 3, C_ICE)
        put(cv, px - 3, py - 2, C_ICE)

        draw_ring_half(True)
        if moon_front:
            draw_moon()

    # -- neon skyline -------------------------------------------------------

    def draw_skyline(self, cv: np.ndarray, phase: float, u: float) -> None:
        sk = self.skyline
        tones = ACCENT_TONES
        # Bodies, rims, roofs and stepped crowns.
        for b in sk["buildings"]:
            x0, x1, top, base = b["x0"], b["x1"], b["top"], b["base"]
            body, accent = b["body"], b["accent"]
            dark, mid, bright = tones[accent]
            rect_fill(cv, x0, top, x1, base, body)
            if x1 - x0 >= 7:
                vline(cv, x1, top + 1, base, C_NIGHT1 if body != C_NIGHT1 else C_NIGHT0)
            vline(cv, x0, top + 1, base, dark)
            hline(cv, x0, x1, top, accent)
            if b["setback"]:
                sw = b["setback"]
                tx0 = x0 + (x1 - x0 + 1 - sw) // 2
                tx1 = tx0 + sw - 1
                rect_fill(cv, tx0, b["tier_top"], tx1, top - 1, body)
                hline(cv, tx0, tx1, b["tier_top"], bright)
                vline(cv, tx0, b["tier_top"] + 1, top - 1, dark)
                if tx1 - tx0 >= 4:
                    vline(cv, tx1, b["tier_top"] + 1, top - 1,
                          C_NIGHT1 if body != C_NIGHT1 else C_NIGHT0)

        # Blinking / steady windows.
        for wx, wy, color, mode, cycles, off in sk["windows"]:
            if mode == 0:
                lit = True
            elif mode == 1:
                lit = ((u * cycles + off) % 1.0) < 0.60
            elif mode == 2:
                lit = ((u * cycles + off) % 1.0) < 0.34
            else:
                lit = ((u * cycles + off) % 1.0) < 0.16
            if lit:
                put(cv, wx, wy, color)

        # Antenna masts and beacons.
        for ant in sk["antennas"]:
            x, top_y, base_y = ant["x"], ant["top"], ant["base"]
            color, off = ant["color"], ant["offset"]
            vline(cv, x, top_y, base_y - 1, C_STEEL_D)
            if base_y - top_y >= 4:
                put(cv, x - 1, top_y + 2, C_STEEL_D)
                put(cv, x + 1, top_y + 2, C_STEEL_D)
            on = math.sin(phase * 2.0 + off) > 0.15
            if on:
                put(cv, x, top_y, color)
                side = tones[color][1] if color in tones else C_VIOLET_D
                put(cv, x - 1, top_y, side)
                put(cv, x + 1, top_y, side)
            else:
                dim = tones[color][0] if color in tones else C_VIOLET_D
                put(cv, x, top_y, dim)

    # -- perspective neon grid floor ---------------------------------------

    def draw_floor(self, cv: np.ndarray, phase: float, u: float) -> None:
        w, h = self.w, self.h
        horizon, bottom = 63, h - 1
        span = bottom - horizon  # 11 rows at 300x75

        # Dark base floor, slightly lighter right at the horizon.
        for y in range(horizon + 1, h):
            t = (y - (horizon + 1)) / max(1.0, float(h - horizon - 2))
            if t < 0.45:
                hi, lo, frac = C_NIGHT1, C_NIGHT0, 1.0 - t / 0.45
            else:
                hi, lo, frac = C_NIGHT0, C_VOID, 1.0 - (t - 0.45) / 0.55
            row_th = BAYER8[y % 8]
            for x in range(w):
                cv[y, x] = hi if frac > row_th[x % 8] else lo

        vx, vy = 150.0, 63.0
        o = u
        # Radiating neon lines (all state is a function of the sliding slot s = k + u).
        for k in range(-9, 10):
            s = k + o
            xb = vx + s * 24.0
            if abs(xb - vx) > 176.0:
                continue
            for y in range(horizon + 2, h):
                f = (y - vy) / span
                x = int(round(vx + (xb - vx) * f))
                if (f - 0.12) * 2.1 < BAYER8[y % 8, x % 8]:
                    continue
                if f < 0.34:
                    c = C_STEEL_D
                elif f < 0.56:
                    c = C_TEAL
                elif f < 0.80:
                    c = C_TURQ
                else:
                    c = C_CYAN
                put(cv, x, y, c)
            # Energy pulse riding each line from the horizon toward the viewer.
            pu = (s * 0.37 + 0.5) % 1.0
            f = 0.24 + pu * 0.76
            for df, col in ((0.0, C_WHITE), (-0.07, C_ICE), (-0.14, C_CYAN)):
                ff = f + df
                if ff < 0.22 or ff > 1.0:
                    continue
                y = int(round(vy + ff * span))
                x = int(round(vx + (xb - vx) * ff))
                put(cv, x, y, col)

        # Horizontal horizon-parallel neon lines sliding toward the viewer.
        n_lines = 6
        for i in range(n_lines):
            s = ((i + u) % n_lines) / n_lines
            y = int(round(vy + (bottom - vy + 0.45) * (s ** 1.55)))
            if y <= horizon or y >= h:
                continue
            if s < 0.25:
                c = C_VIOLET_D
            elif s < 0.42:
                c = C_VIOLET1
            elif s < 0.62:
                c = C_VIOLET2
            elif s < 0.82:
                c = C_PINK
            else:
                c = C_PINK_L
            hline(cv, 0, w - 1, y, c)

    # -- HUD readouts -------------------------------------------------------

    def draw_hud(self, cv: np.ndarray, phase: float, u: float) -> None:
        w, h = self.w, self.h
        m = 3
        for x, y, dx, dy in ((m, m, 1, 1), (w - 1 - m, m, -1, 1),
                             (m, h - 1 - m, 1, -1), (w - 1 - m, h - 1 - m, -1, -1)):
            hline(cv, x, x + dx * 4, y, C_STEEL_D)
            vline(cv, x, y, y + dy * 4, C_STEEL_D)

        draw_text(cv, "SNSX SPACE", 9, 5, C_ICE)
        draw_text(cv, "EST. 2020", 9, 12, C_STEEL_L)

        x = draw_text_right(cv, "SYSTEM CORE ONLINE", w - 10, 5, C_CYAN)
        draw_text_right(cv, "FOUNDER & CEO", w - 10, 12, C_STEEL_L)

        # Blinking online status pip.
        px, py = x - 6, 6
        if (phase / (2.0 * math.pi)) % 1.0 < 0.56:
            rect_fill(cv, px, py, px + 1, py + 1, C_EMER)
            put(cv, px, py, C_MINT)
        else:
            rect_fill(cv, px, py, px + 1, py + 1, C_GRN_D)

    # -- block-pixel SNSX wordmark, halo, bob, shimmer, glitch --------------

    def _word_color(self, xr: float, yr: float, px: int, py: int, u: float) -> int:
        gx = xr / float(WORD_W - 1)
        gy = yr / float(LETTER_H - 1)
        g = 0.84 * gy + 0.16 * gx
        pos = min(max(g, 0.0), 1.0) * (len(GRAD_LADDER) - 1)
        base = int(pos)
        frac = pos - base
        if base >= len(GRAD_LADDER) - 1:
            c = int(GRAD_LADDER[-1])
        else:
            t = self.TH[py % 8, px % 8]
            c = int(GRAD_LADDER[base + (1 if frac > t else 0)])
        # Specular shimmer sweep travelling once per loop across the wordmark.
        sc = xr + 0.35 * yr
        sw = -8.0 + u * ((WORD_W - 1) + 0.35 * (LETTER_H - 1) + 16.0)
        d = sc - sw
        if -1.0 <= d <= 1.0:
            c = C_WHITE
        elif -2.4 <= d < -1.0:
            c = C_PALE
        elif 1.0 < d <= 2.4:
            c = C_ICE
        return c

    def draw_wordmark(self, cv: np.ndarray, phase: float, u: float) -> None:
        h, w = self.h, self.w
        slices = get_glitch(u)
        row_cfg: dict[int, tuple[int, int]] = {}
        for y0, y1, dx, kind in slices:
            for yy in range(y0, y1 + 1):
                row_cfg[yy] = (dx, kind)

        wmask = np.zeros((h, w), dtype=bool)
        wcol = np.zeros((h, w), dtype=np.int16)
        ghosts: list[tuple[int, int, int]] = []

        for li, bits in enumerate(LETTER_BITS):
            dy = int(round(math.sin(phase + li * 1.45) * 1.05))
            bx = WORD_X0 + li * LETTER_STEP
            by = WORD_Y0 + dy
            for ly, lx in bits:
                px = bx + int(lx)
                py = by + int(ly)
                if px < 0 or px >= w or py < 0 or py >= h:
                    continue
                dx, kind = row_cfg.get(py, (0, -1))
                x_draw = px + dx
                yr = int(ly)
                xr = int(lx) + li * LETTER_STEP
                color = self._word_color(xr + dx, yr, px, py, u)
                if kind == 0:
                    g = 0.84 * (yr / 39.0) + 0.16 * ((xr + dx) / 102.0)
                    ci = max(0, min(7, int(g * 7.999)))
                    color = (C_WHITE, C_PALE, C_PALE, C_ICE, C_CYAN, C_CYAN, C_ICE, C_PALE)[ci]
                elif kind == 1:
                    g = 0.84 * (yr / 39.0) + 0.16 * ((xr + dx) / 102.0)
                    ci = max(0, min(7, int(g * 7.999)))
                    color = (C_WHITE, C_PINK_L, C_PINK, C_ORCHID, C_PINK, C_ORCHID, C_PINK_L, C_WHITE)[ci]
                elif kind == 2:
                    ghosts.append((x_draw - 2, py, C_CYAN))
                    ghosts.append((x_draw + 2, py, C_PINK))
                if 0 <= x_draw < w:
                    wmask[py, x_draw] = True
                    wcol[py, x_draw] = color

        # Dithered pixel halo from the Euclidean distance to the wordmark.
        dist = distance_transform_edt(~wmask)
        halo = (~wmask) & (dist <= 4.6) & (self.yy < 63.0)
        hh = 1.0 - dist / 4.9
        r2 = hh * hh * 1.12
        glow = halo & (r2 > self.TH)
        if glow.any():
            d = dist[glow]
            rv = r2[glow]
            hc = np.where(d <= 1.45, C_CYAN,
                          np.where(d <= 2.55, C_TURQ,
                                   np.where(d <= 3.55, C_TEAL, C_STEEL_D))).astype(np.uint8)
            hc = np.where(rv > 0.45, hc, np.where(rv > 0.16, C_TEAL, C_STEEL_D)).astype(np.uint8)
            cv[glow] = hc

        # RGB-split ghost fringes for glitch slices, then the main glyphs.
        for gx, gy, gc in ghosts:
            if 0 <= gx < w and 0 <= gy < h and not wmask[gy, gx]:
                if self.TH[gy, gx] < 0.62:
                    cv[gy, gx] = gc
        ys, xs = np.nonzero(wmask)
        cv[ys, xs] = wcol[ys, xs].astype(np.uint8)

    # -- full frame ---------------------------------------------------------

    def render(self, frame: int, frames: int) -> np.ndarray:
        t = frame / float(frames)
        phase = 2.0 * math.pi * t
        cv = np.zeros((self.h, self.w), dtype=np.uint8)
        self.draw_sky(cv, phase, t)
        self.draw_stars(cv, phase, t)
        self.draw_motes(cv, phase)
        self.draw_radar(cv, phase)
        self.draw_bus(cv, t)
        self.draw_rings(cv, phase, t)
        self.draw_wordmark(cv, phase, t)
        self.draw_planet(cv, phase)
        self.draw_skyline(cv, phase, t)
        self.draw_floor(cv, phase, t)
        self.draw_hud(cv, phase, t)
        return cv


# ---------------------------------------------------------------------------
# Upscaling and GIF export (exact 32-colour indexed palette, no dithering)
# ---------------------------------------------------------------------------
def upscale(cv: np.ndarray, scale: int) -> np.ndarray:
    return np.repeat(np.repeat(cv, scale, axis=0), scale, axis=1)


def build_durations(frames: int, fps: int) -> list[int]:
    """Frame delays in ms; GIF centisecond rounding is spread so average FPS is exact."""
    durations: list[int] = []
    prev = 0
    for i in range(1, frames + 1):
        cur = int(round(i * 100.0 / fps))
        durations.append((cur - prev) * 10)
        prev = cur
    return durations


def save_gif(frames: list[np.ndarray], path: Path, fps: int, scale: int) -> tuple[int, list[int]]:
    palette = [v for rgb in PALETTE_RGB for v in rgb]
    palette += [0] * (768 - len(palette))
    images: list[Image.Image] = []
    for arr in frames:
        up = upscale(arr, scale)
        h, w = up.shape
        im = Image.frombytes("P", (w, h), up.tobytes())
        im.putpalette(palette)
        images.append(im)
    durations = build_durations(len(images), fps)
    images[0].save(
        path, save_all=True, append_images=images[1:], duration=durations,
        loop=0, optimize=True, disposal=1,
    )
    return path.stat().st_size, durations


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description="Generate the hi-tech pixel-art SNSX banner GIF")
    parser.add_argument("--output", default="assets/creation-of-adam.gif", help="Output GIF path")
    parser.add_argument("--width", type=int, default=1200, help="Output width in pixels")
    parser.add_argument("--height", type=int, default=300, help="Output height in pixels")
    parser.add_argument("--scale", type=int, default=4, help="Nearest-neighbour upscale factor")
    parser.add_argument("--frames", type=int, default=60, help="Frames in the seamless loop")
    parser.add_argument("--fps", type=int, default=24, help="Target average frame rate")
    parser.add_argument("--preview", default=None, help="Optional PNG path for a single preview frame")
    parser.add_argument("--preview-frame", type=int, default=12, help="Frame index for --preview")
    args = parser.parse_args()

    if args.scale < 1 or args.width % args.scale or args.height % args.scale:
        parser.error("--width and --height must be divisible by --scale")
    lw, lh = args.width // args.scale, args.height // args.scale
    renderer = BannerRenderer(lw, lh)

    if args.preview:
        frame = args.preview_frame % args.frames
        cv = renderer.render(frame, args.frames)
        up = upscale(cv, args.scale)
        rgb = np.array(PALETTE_RGB, dtype=np.uint8)[up]
        p = Path(args.preview).expanduser().resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgb, "RGB").save(p)
        print(f"Wrote preview {p} (frame {frame}, {args.width}x{args.height})")
        return 0

    out = Path(args.output).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    frames: list[np.ndarray] = []
    for i in range(args.frames):
        frames.append(renderer.render(i, args.frames))
        if (i + 1) % 10 == 0 or i + 1 == args.frames:
            print(f"  frame {i + 1}/{args.frames}  ({time.time() - t0:.1f}s)")
    size, durations = save_gif(frames, out, args.fps, args.scale)
    print(f"Wrote {out} ({size / 1048576:.2f} MB, {args.width}x{args.height}, "
          f"{args.frames} frames, {sum(durations) / 1000:.2f}s loop, "
          f"~{args.fps} FPS, 32 colours)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
