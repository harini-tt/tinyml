#!/usr/bin/env python3
"""Render the "Speculate Twice, Verify Once" demo video from one timeline JSON.

  uv run --no-project --with pillow --with numpy python demo/render/render.py \
      --timeline demo/data/captures/HumanEval__124.json --out demo/out/speculate-twice-demo.mp4 [--preview]

  --preview         10 fps instead of 30 (same layout, ~3x faster)
  --still T[,T...]  write PNG frames at those global times instead of a video
                    (--out is then a path prefix, e.g. demo/out/still)

Scenes: title -> method intro (DFlash vs ours, side by side) -> prompt typed
-> three-column race (BF16 | +DFlash | +Ours) -> end card. The race plays at 0.25x
until all but the slowest arm finish, then ramps to 2x for the slowest; the
on-screen "Playback" note follows the rate and every timer shows real seconds.

The look follows a dark terminal screen recording: near-black background, SF Mono
text, dark-grey prompt panels with a blue left bar, and big outlined bold-italic
overlay labels. All colors below were sampled from the reference recording.

Every number on screen comes from the timeline JSON, except the pooled project
facts in the constants below (method-intro rates and the end card's exact-match count).
"""
import argparse
import bisect
import math
import json
import random
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

# ----------------------------------------------------------------------------- output
W, H, FPS = 1920, 1080, 30
FFMPEG = "/opt/homebrew/bin/ffmpeg"
CRF = 18

# ----------------------------------------------------------------------------- fonts
MONO_DIR = "/System/Applications/Utilities/Terminal.app/Contents/Resources/Fonts/"
SANS = "/System/Library/Fonts/SFNS.ttf"  # axes: Width, Optical Size, GRAD, Weight
SANS_ITALIC = "/System/Library/Fonts/SFNSItalic.ttf"  # axes: Optical Size, YAXS, Weight

# ----------------------------------------------------------------------------- colors (sampled from the reference)
BG = (6, 6, 6)  # screen background
PANEL = (27, 27, 27)  # prompt / input panel
CODE_PANEL = (17, 17, 17)  # tool-output panel, used for diagram boxes
BAR_BLUE = (76, 131, 203)  # left bar of the prompt panel
UI_BLUE = (88, 152, 240)  # "Build" word, status squares, spinner head
SPIN_DIM = (41, 61, 99)  # spinner tail
TEXT = (233, 233, 233)  # primary terminal text
GREY = (124, 124, 124)  # secondary UI text
PROSE = (140, 140, 140)  # dim prose
DIM = (64, 64, 64)  # finished/disabled UI
LABEL_BLUE = (94, 164, 251)  # "Qwen3.8-27B" overlay label
LABEL_GREEN = (58, 219, 130)  # "+DFlash 2" overlay label
AMBER = (242, 164, 60)  # "Tip" dot / thought accents -> ours
AMBER_DIM = (150, 112, 62)
PURPLE = (146, 122, 200)  # table headers -> math
CAPTION = (226, 226, 230)  # "Running on ..." caption
PLAYBACK = (193, 193, 195)  # "Playback 2x" note
REJECT = (48, 48, 48)
DRAFT_C = LABEL_GREEN  # DFlash drafter tokens (green = DFlash, so blue stays the BF16 baseline)
SOFT = (184, 184, 184)  # end-card fine print, brighter than GREY so it can be read

# ----------------------------------------------------------------------------- pooled project facts
# Standard panel, 464 prompts, Qwen3-8B, L40S, delta = 1.
#   table_standard_12arms.csv: tau direct_d1 4.797, hier_d1 45.88
#   .results/exp3_delta_c/summary.json traces.hier_k64_d1.all: 1692 checks, 20527 replica rounds (12.1/check),
#     85051 drafted (50.3/check, 4.14/round), 4.38 discarded/check
#   experiments/LOG.md row 55: BF16 weights 16.4 GB, NVFP4 replica 6.4 GB, replica alone 2.57x BF16 on L40S at 8B
DFLASH_TOK_PER_BF16_PASS = 4.8  # tuned DFlash: tokens kept per BF16 verify of a 16-token block
REPLICA_TOK_PER_ROUND = 4.1  # ours: tokens the 4-bit replica keeps per drafted block
REPLICA_ROUNDS_PER_PASS = 12  # ours: replica rounds between two BF16 verifies
BUFFER_FILL = 50  # ours: tokens in the buffer when BF16 checks it (of 64 slots)
OURS_TOK_PER_BF16_PASS = 46  # ours: tokens kept per BF16 verify of the buffer
REPLICA_SPEEDUP = 2.57  # one replica pass vs one BF16 pass, L40S, Qwen3-8B
BF16_GB, REPLICA_GB = 16.4, 6.4
# .results/exp3_delta_c/summary.json divergence_summary.hier_k64_d1: identical 236 of 464
OURS_EXACT_MATCH = (236, 464)
DRAFT_BLOCK = 16
INTRO_CYCLES = 2  # buffer flushes shown in the intro

# ----------------------------------------------------------------------------- scene timing (seconds)
TITLE_S = 2.6
METHOD_S = 14.0
PROMPT_S = 3.0
RACE_PRE = 0.7  # columns visible before the request is sent
RACE_HOLD = 3.0  # after the slowest arm finishes; the video ends on this hold
END_S = 8.0
END_FADE = 0.6
FADE = 0.3
# race playback: slow motion until all but the slowest arm are done, then ramp up for the slowest
PLAY_SLOW, PLAY_FAST = 0.25, 2.0
PLAY_RAMP = 0.5  # video seconds to go from the slow rate to the fast one
SLOW_TAIL = 0.6  # video seconds of slow motion after the second-slowest arm finishes
SCROLL_TAU = 0.12  # transcript scroll smoothing, video seconds
PROMPT_MAX_LINES = 8  # race columns show at most this many prompt lines, then "... N more lines"

# ----------------------------------------------------------------------------- race layout
COL_MARGIN, COL_GAP = 40, 40
COL_W = (W - 2 * COL_MARGIN - 2 * COL_GAP) // 3
COL_X = [COL_MARGIN + i * (COL_W + COL_GAP) for i in range(3)]
VIEW_H = 846  # transcript viewport height (top of frame to just above the input panel)
TXT_SIZE, LH = 20, 27  # transcript font size / line height
TXT_PAD = 34  # text inset from the column's left edge (after the 4 px bar)
INPUT_Y0, INPUT_Y1 = 868, 993
STATUS_Y = 1021
FOOT_Y = 1056


# ============================================================================= small helpers
def clamp(x, lo=0.0, hi=1.0):
    return lo if x < lo else hi if x > hi else x


def ease(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)


def ease_out(x):
    x = clamp(x)
    return 1 - (1 - x) ** 3


def mix(a, b, f):
    f = clamp(f)
    return tuple(int(round(a[i] + (b[i] - a[i]) * f)) for i in range(3))


def warp(t, keys):
    """Piecewise-linear map from scene time to animation units; keys = [(t, u), ...]."""
    if t <= keys[0][0]:
        return keys[0][1]
    for (t0, u0), (t1, u1) in zip(keys, keys[1:]):
        if t <= t1:
            return u0 + (u1 - u0) * (t - t0) / (t1 - t0)
    return keys[-1][1]


@lru_cache(None)
def mono(size, bold=False):
    return ImageFont.truetype(MONO_DIR + ("SF-Mono-Bold.otf" if bold else "SF-Mono-Regular.otf"), size)


@lru_cache(None)
def sans(size, weight=600, width=112):
    f = ImageFont.truetype(SANS, size)
    f.set_variation_by_axes([width, 28, 400, weight])
    return f


@lru_cache(None)
def sans_italic(size, weight=500):
    f = ImageFont.truetype(SANS_ITALIC, size)
    f.set_variation_by_axes([28, 400, weight])
    return f


def put(img, sprite, x, y):
    img.paste(sprite, (int(round(x)), int(round(y))), sprite)


def put_center(img, sprite, cx, cy, scale=1.0):
    bx = gbox(sprite)
    if scale != 1.0:
        sprite = sprite.resize((max(1, int(sprite.width * scale)), max(1, int(sprite.height * scale))), Image.LANCZOS)
        bx = tuple(v * scale for v in bx)
    put(img, sprite, cx - (bx[0] + bx[2]) / 2, cy - (bx[1] + bx[3]) / 2)


def with_alpha(sprite, a):
    if a >= 0.999:
        return sprite
    s = sprite.copy()
    s.putalpha(s.getchannel("A").point(lambda v: int(v * a)))
    s.info = dict(sprite.info)
    return s


def text(d, xy, s, font, color, alpha=1.0, bg=BG, anchor="ls"):
    if alpha > 0.01 and s:
        d.text(xy, s, font=font, fill=mix(bg, color, alpha), anchor=anchor)


def runs(d, x, y, parts, alpha=1.0, bg=BG, anchor_center=False):
    """Draw [(text, color, font), ...] left to right on one baseline; returns end x."""
    if anchor_center:
        x -= sum(f.getlength(s) for s, _, f in parts) / 2
    for s, c, f in parts:
        text(d, (x, y), s, f, c, alpha, bg)
        x += f.getlength(s)
    return x


# ============================================================================= sprites
@lru_cache(maxsize=512)
def label_sprite(s, size, color, weight=600, width=112, slant=0.2, stroke=None, shadow=0.6):
    """Big bold-italic overlay label with a black outline, like the reference's model labels."""
    f = sans(size, weight, width)
    stroke = stroke if stroke is not None else max(2, round(size * 0.065))
    bb = f.getbbox(s, stroke_width=stroke)
    pad = int(size * 0.45)
    h = bb[3] - bb[1] + 2 * pad
    w = bb[2] - bb[0] + 2 * pad + int(slant * h)
    lay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(lay).text(
        (pad - bb[0], pad - bb[1]), s, font=f, fill=color + (255,), stroke_width=stroke, stroke_fill=(0, 0, 0, 255)
    )
    lay = lay.transform(lay.size, Image.AFFINE, (1, slant, -slant * h, 0, 1, 0), resample=Image.BICUBIC)
    gbox = lay.getbbox()
    if shadow:
        sh = lay.getchannel("A").filter(ImageFilter.GaussianBlur(size * 0.12)).point(lambda v: int(v * shadow))
        base = Image.new("RGBA", lay.size, (0, 0, 0, 0))
        base.putalpha(sh)
        base.alpha_composite(lay)
        lay = base
    lay.info["gbox"] = gbox  # glyph box without the shadow, for alignment
    return lay


@lru_cache(maxsize=256)
def label_runs_sprite(parts, color, weight=600, width=112, slant=0.2, shadow=0.6):
    """Like label_sprite, but parts = ((text, size), ...) share one baseline (e.g. a smaller suffix)."""
    big = max(sz for _, sz in parts)
    fonts = [sans(sz, weight, width) for _, sz in parts]
    pad = int(big * 0.45)
    tw = sum(f.getlength(s) for (s, _), f in zip(parts, fonts))
    h = int(big * 1.5) + 2 * pad
    w = int(tw + 2 * pad + slant * h) + 8
    lay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    dr = ImageDraw.Draw(lay)
    x, base = pad, pad + big * 1.05
    for (s, sz), f in zip(parts, fonts):
        dr.text((x, base), s, font=f, fill=color + (255,), stroke_width=max(2, round(sz * 0.065)),
                stroke_fill=(0, 0, 0, 255), anchor="ls")
        x += f.getlength(s)
    lay = lay.transform(lay.size, Image.AFFINE, (1, slant, -slant * h, 0, 1, 0), resample=Image.BICUBIC)
    gb = lay.getbbox()
    if shadow:
        sh = lay.getchannel("A").filter(ImageFilter.GaussianBlur(big * 0.12)).point(lambda v: int(v * shadow))
        base_l = Image.new("RGBA", lay.size, (0, 0, 0, 0))
        base_l.putalpha(sh)
        base_l.alpha_composite(lay)
        lay = base_l
    lay.info["gbox"] = gb
    return lay


def gbox(sprite):
    return sprite.info.get("gbox") or sprite.getbbox()


@lru_cache(maxsize=256)
def caption_sprite(s, size, color=CAPTION, weight=860, shadow=0.85):
    """Heavy italic caption with a soft dark glow ("Running on ..." in the reference)."""
    f = sans_italic(size, weight)
    bb = f.getbbox(s)
    pad = int(size * 0.6)
    lay = Image.new("RGBA", (bb[2] - bb[0] + 2 * pad, bb[3] - bb[1] + 2 * pad), (0, 0, 0, 0))
    ImageDraw.Draw(lay).text((pad - bb[0], pad - bb[1]), s, font=f, fill=color + (255,))
    gb = lay.getbbox()
    if shadow:
        sh = lay.getchannel("A").filter(ImageFilter.GaussianBlur(size * 0.18)).point(lambda v: int(v * shadow))
        base = Image.new("RGBA", lay.size, (0, 0, 0, 0))
        base.putalpha(sh)
        base.alpha_composite(lay)
        lay = base
    lay.info["gbox"] = gb
    return lay


@lru_cache(maxsize=1024)
def rrect_sprite(w, h, r, fill=None, outline=None, ow=0, ss=4):
    """Anti-aliased rounded rectangle (drawn 4x and downsampled)."""
    big = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
    ImageDraw.Draw(big).rounded_rectangle(
        [0, 0, w * ss - 1, h * ss - 1],
        r * ss,
        fill=(fill + (255,)) if fill else None,
        outline=(outline + (255,)) if outline else None,
        width=ow * ss,
    )
    return big.resize((w, h), Image.LANCZOS)


@lru_cache(maxsize=256)
def glow_sprite(w, h, r, color, spread, level):
    """Blurred rounded rect used as a flash behind boxes; level is quantized 1..16."""
    pw, ph = w + 4 * spread, h + 4 * spread
    m = Image.new("L", (pw, ph), 0)
    ImageDraw.Draw(m).rounded_rectangle([2 * spread, 2 * spread, 2 * spread + w, 2 * spread + h], r, fill=255)
    m = m.filter(ImageFilter.GaussianBlur(spread * 0.8)).point(lambda v: int(v * 0.75 * level / 16))
    g = Image.new("RGBA", (pw, ph), color + (0,))
    g.putalpha(m)
    return g


def glow(img, x, y, w, h, r, color, level, spread=16):
    q = int(round(clamp(level) * 16))
    if q > 0:
        put(img, glow_sprite(w, h, r, color, spread, q), x - 2 * spread, y - 2 * spread)


@lru_cache(maxsize=512)
def tile_mask(size, aq):
    big = Image.new("L", (size * 4, size * 4), 0)
    ImageDraw.Draw(big).rounded_rectangle([0, 0, size * 4 - 1, size * 4 - 1], max(1, size // 5) * 4, fill=255)
    m = big.resize((size, size), Image.LANCZOS)
    return m if aq >= 16 else m.point(lambda v: v * aq // 16)


def tile(img, cx, cy, size, color, alpha=1.0):
    size = max(2, int(round(size)))
    aq = int(round(clamp(alpha) * 16))
    if aq <= 0:
        return
    x, y = int(round(cx - size / 2)), int(round(cy - size / 2))
    img.paste(color, (x, y, x + size, y + size), tile_mask(size, aq))


def arrow(d, x, y0, y1, color, width=2, head=7, dashed=False):
    if dashed:
        y = y0
        while y < y1 - head:
            d.line([(x, y), (x, min(y + 6, y1 - head))], fill=color, width=width)
            y += 12
    else:
        d.line([(x, y0), (x, y1 - head)], fill=color, width=width)
    d.polygon([(x - head, y1 - head - 2), (x + head, y1 - head - 2), (x, y1)], fill=color)


# ============================================================================= markdown -> styled characters
SYMBOLS = {
    r"\times": "×", r"\div": "÷", r"\cdot": "·", r"\approx": "≈", r"\leq": "≤", r"\le": "≤",
    r"\geq": "≥", r"\ge": "≥", r"\neq": "≠", r"\pm": "±", r"\Rightarrow": "→", r"\implies": "→",
    r"\rightarrow": "→", r"\to": "→", r"\%": "%", r"\$": "$", r"\quad": "  ", r"\qquad": "   ",
    r"\,": " ", r"\;": " ", r"\!": "", r"\left": "", r"\right": "", r"\{": "{", r"\}": "}",
}


def _group(s, i):
    """s[i] == '{' -> (content, index after the matching '}')."""
    depth, j = 0, i
    while j < len(s):
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1 : j], j + 1
        j += 1
    return s[i + 1 :], len(s)


def latex_to_text(s):
    s = s.strip()
    out, i = [], 0
    while i < len(s):
        m = re.match(r"\\(d?frac|tfrac)\s*", s[i:])
        if m and i + m.end() < len(s) and s[i + m.end()] == "{":
            a, j = _group(s, i + m.end())
            b, j = _group(s, j) if j < len(s) and s[j] == "{" else ("", j)
            a, b = latex_to_text(a), latex_to_text(b)
            wrap_ = lambda x: f"({x})" if re.search(r"[ +\-×÷]", x) else x
            out.append(f"{wrap_(a)}/{wrap_(b)}")
            i = j
            continue
        m = re.match(r"\\(text|mathrm|textbf|mathbf|boxed|operatorname)\s*", s[i:])
        if m and i + m.end() < len(s) and s[i + m.end()] == "{":
            a, j = _group(s, i + m.end())
            out.append(latex_to_text(a) if m.group(1) != "text" else a)
            i = j
            continue
        m = re.match(r"\\[A-Za-z]+|\\.", s[i:])
        if m:
            out.append(SYMBOLS.get(m.group(0), ""))
            i += m.end()
            continue
        if s[i] not in "{}":
            out.append(" " if s[i] == "\n" else s[i])
        i += 1
    return re.sub(r" {2,}", " ", "".join(out)).strip()


GLYPH_SUBS = {"✅": "✓", "✔": "✓", "❌": "✗", "✖": "✗", "→": "→", "⇒": "→", "\t": "  "}


@lru_cache(None)
def has_glyph(ch):
    return ch == " " or len(ch) != 1 or ord(ch) < 128 or mono(TXT_SIZE).getmask(ch).getbbox() is not None


def parse_markdown(raw):
    """Turn streamed markdown into display characters.

    Returns (segs, chars): chars = [(ch, style)], style in text|bold|math|rule|think, and
    segs = [(raw_a, raw_b, disp_start, disp_len)] covering raw in order, so a raw
    prefix maps to a display prefix (math is revealed proportionally)."""
    chars, segs = [], []
    bold = heading = think = False

    def emit(a, b, s, style):
        style = "think" if think and style in ("text", "bold") else style
        segs.append((a, b, len(chars), len(s)))
        chars.extend((c, style) for c in s)

    i, n = 0, len(raw)
    while i < n:
        line_start = i == 0 or raw[i - 1] == "\n"
        for op, cl, display in (("$$", "$$", True), ("\\[", "\\]", True), ("\\(", "\\)", False), ("$", "$", False)):
            if raw.startswith(op, i):
                j = raw.find(cl, i + len(op))
                body = raw[i + len(op) : j]
                if j != -1 and (display or ("\n" not in body and re.search(r"[\\=^_{]", body))):
                    emit(i, j + len(cl), ("  " if display else "") + latex_to_text(body), "math")
                    i = j + len(cl)
                    break
        else:
            m = re.match(r"</?think>\n*", raw[i:])
            if m:
                emit(i, i + m.end(), "", "text")
                think = not m.group(0).startswith("</")
                i += m.end()
                continue
            if raw.startswith("\\$", i):
                emit(i, i + 2, "$", "bold" if bold or heading else "text")
                i += 2
                continue
            if raw.startswith("**", i):
                emit(i, i + 2, "", "text")
                bold = not bold
                i += 2
                continue
            if line_start:
                m = re.match(r"(-{3,}|\*{3,}|_{3,}) *(?=\n|$)", raw[i:])
                if m:
                    emit(i, i + m.end(), "─" * 12, "rule")
                    i += m.end()
                    continue
                m = re.match(r"#{1,6} ", raw[i:])
                if m:
                    emit(i, i + m.end(), "", "text")
                    heading = True
                    i += m.end()
                    continue
                m = re.match(r"( *)[-*] ", raw[i:])
                if m:
                    emit(i, i + m.end(), m.group(1) + "• ", "text")
                    i += m.end()
                    continue
            ch = GLYPH_SUBS.get(raw[i], raw[i])
            if raw[i] == "\n":
                heading = bold = False
            elif not has_glyph(ch):
                ch = ""  # emoji etc. that SF Mono cannot draw
            emit(i, i + 1, ch, "bold" if bold or heading else "text")
            i += 1
    return segs, chars


def wrap(chars, ncols):
    """Greedy word wrap with hanging indent for bullets.
    Returns lines = [[(col, ch, style, idx), ...]] and pos[idx] = (line, col)."""
    lines, pos, n, i = [], [None] * len(chars), len(chars), 0
    while True:
        j = i
        while j < n and chars[j][0] != "\n":
            j += 1
        k = i
        while k < j and chars[k][0] == " ":
            k += 1
        bullet = k + 1 < j and chars[k][0] == "•" and chars[k + 1][0] == " "
        # hanging indent: bullets align under their text; code (4+ leading spaces) continues 8 columns deeper,
        # so a wrapped condition does not line up with the block body under it
        indent = k - i + (2 if bullet else 8 if k - i >= 4 and k < j else 0)
        indent = min(indent, ncols // 3)
        line, col, p = [], 0, i
        while p < j:
            if chars[p][0] == " ":
                pos[p] = (len(lines), min(col, ncols))
                if col < ncols:
                    line.append((col, " ", chars[p][1], p))
                col += 1
                p += 1
                continue
            q = p
            while q < j and chars[q][0] != " ":
                q += 1
            if col + (q - p) > ncols and col > indent:
                lines.append(line)
                line, col = [], indent
            for r in range(p, q):
                if col >= ncols:
                    lines.append(line)
                    line, col = [], indent
                line.append((col, chars[r][0], chars[r][1], r))
                pos[r] = (len(lines), col)
                col += 1
            p = q
        lines.append(line)
        if j >= n:
            break
        pos[j] = (len(lines) - 1, col)
        i = j + 1
    return lines, pos


def draw_lines(d, lines, x0, y0, k, styles, cw, lh, y_min=-100, y_max=10_000, bg=BG):
    """Draw the first k display chars of wrapped lines; styles = {style: (font, color)}."""
    for ln, line in enumerate(lines):
        y = y0 + ln * lh
        if y < y_min - lh or y > y_max + lh:
            continue
        run, run_col, run_style = [], None, None
        for col, ch, st, idx in line + [(None, None, None, None)]:
            stop = idx is None or idx >= k
            if run and (stop or st != run_style or col != run_col + len(run)):
                f, c = styles[run_style]
                d.text((x0 + run_col * cw, y), "".join(run), font=f, fill=c, anchor="ls")
                run = []
            if stop:
                break
            if not run:
                run_col, run_style = col, st
            run.append(ch)


# ============================================================================= scene: title
def scene_title(img, d, t, dur, tl):
    a = ease_out((t - 0.15) / 0.6)
    s = label_sprite("Speculate Twice, Verify Once", 104, (240, 240, 240), weight=640)
    put_center(img, with_alpha(s, a), W / 2, 470 + 18 * (1 - a))
    a2 = ease_out((t - 0.55) / 0.6)
    s2 = caption_sprite("Bandwidth-Aware Lossy Speculative Decoding", 44, PLAYBACK, weight=520, shadow=0)
    put_center(img, with_alpha(s2, a2), W / 2, 585 + 12 * (1 - a2))
    a3 = ease_out((t - 0.95) / 0.6)
    runs(
        d, W / 2, 668,
        [(tl["model"], TEXT, mono(22)), ("  ·  ", GREY, mono(22)), ("draft", DRAFT_C, mono(22)),
         (" → ", GREY, mono(22)), ("4-bit replica", AMBER, mono(22)), (" → ", GREY, mono(22)),
         ("BF16 verify", TEXT, mono(22))],
        alpha=a3, anchor_center=True,
    )


# ============================================================================= scene: method intro
def spread(total, n, lo, hi, seed, first=None):
    """n deterministic integers in [lo, hi] summing to total (first one fixed if given)."""
    rng = random.Random(seed)
    v = [rng.randint(lo, hi) for _ in range(n)]
    if first is not None:
        v[0] = first
    free = list(range(1 if first is not None else 0, n))
    while sum(v) != total:
        i = rng.choice(free)
        if sum(v) > total and v[i] > lo:
            v[i] -= 1
        elif sum(v) < total and v[i] < hi:
            v[i] += 1
    return v


class Method:
    """Side-by-side schematic. The first round runs in slow motion on both sides; after it, each lane runs at
    the pooled pace, so ours finishes (T_END - T_FIRST) / pooled_vs_dflash after the first round."""
    T0, T_FIRST, T_END = 0.5, 3.1, 11.0  # DFlash lane keyframes
    BOX_W, BOX_H = 240, 70
    TILE, PITCH = 22, 28
    OUT_TILE, OUT_PITCH = 14, 17
    ROW_TITLE, ROW_CAP = 82, 148
    ROW_DRAFT, ROW_REPLICA, ROW_BUF, ROW_BF16, ROW_OUT = 252, 372, 514, 662, 800
    VERIFY_UNITS = REPLICA_SPEEDUP  # one BF16 pass lasts as long as ~2.6 replica rounds

    def __init__(self, tl):
        self.buffer = int(tl.get("buffer", 64))
        self.fill = min(BUFFER_FILL, self.buffer)
        self.keep_n = min(OURS_TOK_PER_BF16_PASS, self.fill)
        self.total = INTRO_CYCLES * self.keep_n
        n_l = round(self.total / DFLASH_TOK_PER_BF16_PASS)
        self.acc = spread(self.total, n_l, 2, 8, seed=3, first=5)
        self.cum = [0]
        for a in self.acc:
            self.cum.append(self.cum[-1] + a)
        n_r = REPLICA_ROUNDS_PER_PASS
        self.keep = [spread(self.fill, n_r, 2, 6, seed=11 + c, first=4) for c in range(INTRO_CYCLES)]
        self.kcum = []
        for ks in self.keep:
            c = [0]
            for k in ks:
                c.append(c[-1] + k)
            self.kcum.append(c)
        self.n_l, self.n_r = n_l, n_r
        self.cyc_units = n_r + self.VERIFY_UNITS
        ratio = float((tl.get("pooled") or {}).get("vs_dflash") or 1.0)
        self.t_end_r = self.T_FIRST + (self.T_END - self.T_FIRST) / ratio
        self.keys_l = [(self.T0, 0), (self.T_FIRST, 1), (self.T_END, n_l)]
        self.keys_r = [(self.T0, 0), (self.T_FIRST, 1), (self.t_end_r, INTRO_CYCLES * self.cyc_units)]

    # --- geometry
    def lane(self, hx, i):
        return hx + 280 + self.TILE / 2 + i * self.PITCH

    def buf_pos(self, hx, s):
        r, c = divmod(s, DRAFT_BLOCK)
        return self.lane(hx, c), self.ROW_BUF - 1.5 * self.PITCH + r * self.PITCH

    def out_pos(self, hx, s):
        r, c = divmod(s, self.keep_n)
        return hx + self.OUT_TILE / 2 + c * self.OUT_PITCH, self.ROW_OUT + r * (self.OUT_PITCH + 3)

    def box(self, img, d, hx, cy, title, sub, color, h=None, glow_level=0.0, glow_color=None, title_color=None):
        h = h or self.BOX_H
        y = int(cy - h / 2)
        glow(img, hx, y, self.BOX_W, h, 12, glow_color or color, glow_level)
        put(img, rrect_sprite(self.BOX_W, h, 12, CODE_PANEL, color, 2), hx, y)
        ty = cy - 4 if sub else (cy + 7 if h <= self.BOX_H else y + 36)
        text(d, (hx + 18, ty), title, mono(21), title_color or color, bg=CODE_PANEL)
        if sub:
            text(d, (hx + 18, cy + 21), sub, mono(16), GREY, bg=CODE_PANEL)

    def spawn_block(self, img, hx, phi, row_from, color=DRAFT_C):
        """Tiles slide out of the drafter box into its lane (phi 0..0.3)."""
        for i in range(DRAFT_BLOCK):
            p = ease_out((phi - 0.011 * i) / 0.1)
            if p <= 0:
                continue
            x = hx + self.BOX_W + (self.lane(hx, i) - hx - self.BOX_W) * p
            tile(img, x, row_from, self.TILE, color, p)

    def verdict_round(self, img, d, hx, phi, row_to, kept, keep_color, dest, dest_size):
        """phi 0.3-0.5 move down; 0.5-0.62 verdict; 0.62-1 kept tiles fly to dest(i)."""
        if phi < 0.3:
            self.spawn_block(img, hx, phi, self.ROW_DRAFT)
            return
        y = self.ROW_DRAFT + (row_to - self.ROW_DRAFT) * ease((phi - 0.3) / 0.2)
        q = clamp((phi - 0.5) / 0.1)
        for i in range(DRAFT_BLOCK):
            x = self.lane(hx, i)
            if i < kept:
                c = mix(DRAFT_C, keep_color, q)
                f = ease((phi - 0.62 - 0.012 * i) / 0.25)
                tx, ty = dest(i)
                tile(img, x + (tx - x) * f, y + (ty - y) * f, self.TILE + (dest_size - self.TILE) * f, c)
            else:
                c = mix(DRAFT_C, REJECT, q)
                fade = 1 - clamp((phi - 0.66) / 0.18)
                tile(img, x, y + 10 * clamp((phi - 0.62) / 0.3), self.TILE * (0.85 + 0.15 * fade), c, fade)

    def plus_label(self, d, hx, row, n, color, a):
        """'+N' beside a lane; fades out while the kept tiles fly away."""
        text(d, (self.lane(hx, DRAFT_BLOCK - 1) + 26, row + 8), f"+{n}", mono(22, True), color, alpha=a)

    def counter(self, img, d, cx, n, pop):
        text(d, (cx - 20, 914), "BF16 passes", mono(24), GREY, anchor="rs")
        s = label_sprite(str(n), 84, (245, 245, 245), weight=640)
        put_center(img, s, cx + 50, 892, scale=1 + 0.25 * pop)

    def draw(self, img, d, t, dur, tl):
        L, R = 80, 1040
        a_in = ease_out((t - 0.05) / 0.5)
        # divider
        d.line([(960, 40), (960, 860)], fill=(24, 24, 24), width=2)
        text(d, (W / 2, 24), "schematic · rates and pace are pooled averages (Standard panel, L40S, δ = 1)",
             mono(15), DIM if a_in < 1 else (90, 90, 90), alpha=a_in, anchor="ms")
        # titles + one-line summaries
        put_center(img, with_alpha(label_sprite("DFlash", 76, LABEL_GREEN), a_in), L + 400, self.ROW_TITLE)
        put_center(img, with_alpha(label_sprite("Ours", 76, AMBER), a_in), R + 400, self.ROW_TITLE)
        f = mono(22)
        runs(d, L + 400, self.ROW_CAP, [("BF16 verifies ", TEXT, f), ("every", TEXT, mono(22, True)),
                                        (" 16-token draft", TEXT, f)], a_in, anchor_center=True)
        runs(d, R + 400, self.ROW_CAP, [("4-bit replica", AMBER, f), (" filters drafts, ", TEXT, f),
                                        ("BF16", TEXT, f), (" checks the buffer ", TEXT, f), ("once", TEXT, mono(22, True))],
             a_in, anchor_center=True)
        cx_box = lambda hx: hx + self.BOX_W // 2

        # ---------------- left: DFlash
        u = warp(t, self.keys_l)
        k = min(int(u), self.n_l)
        done_l = k >= self.n_l
        phi = u - k if not done_l else 1.0
        passes = k + (1 if not done_l and phi >= 0.5 else 0)
        flash = clamp(1 - abs(phi - 0.55) / 0.12) if not done_l else 0
        self.box(img, d, L, self.ROW_DRAFT, "DFlash drafter", f"drafts {DRAFT_BLOCK} tokens", DRAFT_C,
                 glow_level=0.5 * clamp(1 - phi / 0.3) if not done_l else 0)
        self.box(img, d, L, self.ROW_BF16, "BF16 model", f"keeps ~{DFLASH_TOK_PER_BF16_PASS:g} per pass", TEXT,
                 glow_level=flash, glow_color=(255, 255, 255))
        arrow(d, cx_box(L), self.ROW_DRAFT + 40, self.ROW_BF16 - 41, (70, 70, 70), dashed=True)
        text(d, (cx_box(L) + 16, (self.ROW_DRAFT + self.ROW_BF16) / 2 + 6), "every draft block", mono(18), GREY)
        arrow(d, cx_box(L), self.ROW_BF16 + 40, self.ROW_OUT - 38, (70, 70, 70))
        self.output(img, d, L, self.cum[k], LABEL_GREEN if done_l else None)
        if not done_l:
            base = self.cum[k]
            self.verdict_round(img, d, L, phi, self.ROW_BF16, self.acc[k], TEXT,
                               lambda i: self.out_pos(L, base + i), self.OUT_TILE)
            if 0.5 <= phi:
                self.plus_label(d, L, self.ROW_BF16, self.acc[k], TEXT,
                                clamp((phi - 0.5) / 0.08) * clamp((0.78 - phi) / 0.1))
        pop_l = clamp(1 - (phi - 0.5) / 0.2) if not done_l and phi >= 0.5 else 0
        self.counter(img, d, L + 400, passes, pop_l)

        # ---------------- right: ours
        u = warp(t, self.keys_r)
        cyc = min(int(u // self.cyc_units), INTRO_CYCLES)
        v = u - cyc * self.cyc_units
        done = cyc >= INTRO_CYCLES
        in_verify = not done and v >= self.n_r
        j = min(int(v), self.n_r) if not done else self.n_r
        phi = v - j if not done and not in_verify else 0
        fv = (v - self.n_r) / self.VERIFY_UNITS if in_verify else 0
        passes = cyc + (1 if in_verify and fv >= 0.12 else 0)
        rpasses = INTRO_CYCLES * self.n_r if done else cyc * self.n_r + (
            self.n_r if in_verify else j + (1 if phi >= 0.5 else 0))
        filled = 0 if done else self.kcum[cyc][j]
        self.box(img, d, R, self.ROW_DRAFT, "DFlash drafter", f"drafts {DRAFT_BLOCK} tokens", DRAFT_C,
                 glow_level=0.5 * clamp(1 - phi / 0.3) if not done and not in_verify else 0)
        self.box(img, d, R, self.ROW_REPLICA, "4-bit replica", f"keeps ~{REPLICA_TOK_PER_ROUND:g} per round", AMBER,
                 glow_level=clamp(1 - abs(phi - 0.55) / 0.12) if not done and not in_verify else 0)
        shown = filled if not in_verify else self.fill
        if in_verify and fv > 0.4:
            shown = 0
        self.box(img, d, R, self.ROW_BUF, f"{self.buffer}-token buffer", None, AMBER_DIM, h=118,
                 glow_level=0.6 * clamp(1 - abs(fv - 0.08) / 0.1) if in_verify else 0, glow_color=AMBER,
                 title_color=AMBER)
        runs(d, R + 18, self.ROW_BUF + 36, [(f"{shown}", AMBER if shown else GREY, mono(34, True)),
                                            (f" / {self.buffer}", GREY, mono(24))], bg=CODE_PANEL)
        vflash = clamp(1 - abs(fv - 0.16) / 0.12) if in_verify else 0
        self.box(img, d, R, self.ROW_BF16, "BF16 model", f"keeps ~{self.keep_n} per pass", TEXT,
                 glow_level=vflash, glow_color=(255, 255, 255))
        grey = (70, 70, 70)
        arrow(d, cx_box(R), self.ROW_DRAFT + 40, self.ROW_REPLICA - 41, grey)
        arrow(d, cx_box(R), self.ROW_REPLICA + 40, self.ROW_BUF - 64, grey)
        arrow(d, cx_box(R), self.ROW_BUF + 64, self.ROW_BF16 - 41, TEXT if vflash > 0.05 else grey)
        arrow(d, cx_box(R), self.ROW_BF16 + 40, self.ROW_OUT - 38, grey)
        committed = min(cyc, INTRO_CYCLES) * self.keep_n
        # empty buffer slots
        for s in range(self.buffer):
            x, y = self.buf_pos(R, s)
            tile(img, x, y, self.TILE, (20, 20, 20))
        if not done and not in_verify:
            for s in range(filled):
                tile(img, *self.buf_pos(R, s), self.TILE, AMBER)
            kept = self.keep[cyc][j]
            self.verdict_round(img, d, R, phi, self.ROW_REPLICA, kept, AMBER,
                               lambda i: self.buf_pos(R, filled + i), self.TILE)
            if phi >= 0.5:
                self.plus_label(d, R, self.ROW_REPLICA, kept, AMBER,
                                clamp((phi - 0.5) / 0.08) * clamp((0.78 - phi) / 0.1))
        self.output(img, d, R, committed, AMBER if done else None)
        if in_verify:
            for s in range(self.fill):
                x, y = self.buf_pos(R, s)
                q = clamp((fv - 0.14 - 0.0025 * s) / 0.06)
                if s < self.keep_n:
                    c = mix(AMBER, TEXT, q)
                    fl = ease((fv - 0.42 - 0.004 * s) / 0.22)
                    tx, ty = self.out_pos(R, committed + s)
                    tile(img, x + (tx - x) * fl, y + (ty - y) * fl, self.TILE + (self.OUT_TILE - self.TILE) * fl, c)
                else:
                    tile(img, x, y, self.TILE, mix(AMBER, REJECT, q), 1 - clamp((fv - 0.45) / 0.2))
            if fv >= 0.14:
                self.plus_label(d, R, self.ROW_BUF, self.keep_n, TEXT,
                                clamp((fv - 0.14) / 0.05) * clamp((0.72 - fv) / 0.1))
        pop_r = clamp(1 - (fv - 0.12) / 0.12) if in_verify and fv >= 0.12 else 0
        self.counter(img, d, R + 400, passes, pop_r)
        f20 = mono(20)
        text(d, (R + 400 - 20, 956), "4-bit replica passes", f20, GREY, anchor="rs")
        text(d, (R + 400 + 30, 958), str(rpasses), mono(30, True), AMBER, anchor="ls")

        # ---------------- closing callout
        a = ease_out((t - self.T_END - 0.2) / 0.5)
        if a > 0:
            s = caption_sprite(f"{self.total} tokens each: {self.n_l} BF16 passes vs {INTRO_CYCLES}", 44, weight=860)
            put_center(img, with_alpha(s, a), W / 2, 1004 + 10 * (1 - a))
        a2 = ease_out((t - self.T_END - 0.7) / 0.5)
        if a2 > 0:
            f = mono(21)
            runs(d, W / 2, 1056,
                 [("A BF16 pass reads all ", GREY, f), (f"{BF16_GB:g} GB", TEXT, f), (" of weights. The ", GREY, f),
                  ("4-bit replica", AMBER, f), (f" is {REPLICA_GB:g} GB and runs ", GREY, f),
                  (f"{REPLICA_SPEEDUP:.1f}x", TEXT, f), (" faster on the L40S.", GREY, f)],
                 alpha=a2, anchor_center=True)

    def output(self, img, d, hx, committed, done_color=None):
        text(d, (hx, self.ROW_OUT - 22), "verified text", mono(17), GREY)
        right = hx + self.keep_n * self.OUT_PITCH - 3
        label = f"{committed} / {self.total} tokens"
        if done_color:
            text(d, (right, self.ROW_OUT - 22), "✓ " + label, mono(17, True), done_color, anchor="rs")
        else:
            text(d, (right, self.ROW_OUT - 22), label, mono(17), TEXT if committed else GREY, anchor="rs")
        for s in range(self.total):
            tile(img, *self.out_pos(hx, s), self.OUT_TILE, TEXT if s < committed else (20, 20, 20))


# ============================================================================= scene: prompt typed
def prompt_chars(prompt):
    return parse_markdown(prompt.strip())[1]


PROMPT_STYLES = lambda size: {"text": (mono(size), TEXT), "bold": (mono(size, True), (250, 250, 250)),
                              "math": (mono(size), PURPLE), "rule": (mono(size), DIM), "think": (mono(size), PROSE)}

DATASETS = {"gsm8k": "GSM8K", "humaneval": "HumanEval", "mbpp": "MBPP", "chat": "Chat"}


def prompt_tag(prompt_id):
    """'HumanEval/124' stays as is; 'gsm8k/0a2730fd...' (a hash) becomes 'GSM8K'."""
    ds, _, rest = prompt_id.partition("/")
    name = DATASETS.get(ds.lower(), ds)
    return f"{name}/{rest}" if rest and len(rest) <= 6 else name


class PromptScene:
    # (box width, max text height, font sizes to try): short prompts get the big card, long ones a wider one
    FITS = ((1160, 300, (23, 21, 19, 17)), (1500, 490, (17, 16, 15)))

    def __init__(self, tl):
        self.tl = tl
        chars = prompt_chars(tl["prompt"])
        for box_w, max_h, sizes in self.FITS:
            for self.SIZE in sizes:
                self.LH = round(self.SIZE * 1.3)
                self.cw = mono(self.SIZE).getlength("M")
                self.ncols = int((box_w - 36 - 40) // self.cw)
                self.lines, self.pos = wrap(chars, self.ncols)
                if len(self.lines) * self.LH <= max_h:
                    break
            else:
                continue
            break
        self.BOX_W = box_w
        self.n = len(chars)
        self.x0 = (W - self.BOX_W) // 2
        self.h = 30 + len(self.lines) * self.LH + 26 + 30 + 20
        self.y0 = int(max(150, min(470 - self.h / 2, 744 - self.h)))

    def draw(self, img, d, t, dur, tl):
        x0, y0 = self.x0, self.y0
        compose(img, [("Speculate Twice,", 58, (128, 128, 128)), ("Verify Once", 58, (240, 240, 240))],
                W / 2, y0 - 70)
        d.rectangle([x0, y0, x0 + self.BOX_W, y0 + self.h], fill=PANEL)
        d.rectangle([x0, y0, x0 + 3, y0 + self.h], fill=BAR_BLUE)
        n = self.n
        k = int(n * clamp((t - 0.25) / 1.5))
        draw_lines(d, self.lines, x0 + 36, y0 + 30 + 22, k, PROMPT_STYLES(self.SIZE), self.cw, self.LH, bg=PANEL)
        # block cursor after the last typed char
        if k == 0:
            ln, col = 0, 0
        else:
            ln, col = self.pos[k - 1]
            col += 1
        if k < n or int(t * 2.2) % 2 == 0:
            cx, cy = x0 + 36 + col * self.cw, y0 + 30 + ln * self.LH
            d.rectangle([cx + 1, cy, cx + self.cw - 1, cy + self.LH - 3], fill=TEXT)
        ym = y0 + 30 + len(self.lines) * self.LH + 26 + 20
        f = mono(max(self.SIZE, 18))
        runs(d, x0 + 36, ym, [(prompt_tag(tl["prompt_id"]), UI_BLUE, f), (" · ", GREY, f), (tl["model"], TEXT, f),
                              (" BF16 · SGLang", GREY, f)], bg=PANEL)
        f2 = mono(22)
        y = y0 + self.h + 34
        runs(d, x0 - 4, y, [("batch size 1", TEXT, f2), ("   ", GREY, f2), (f"δ = {tl['delta']:g}", TEXT, f2),
                            (" DFlash and ours", GREY, f2), ("   ", GREY, f2), ("one arm at a time", TEXT, f2),
                            (" on the GPU", GREY, f2)])
        y = min(y0 + self.h + 110, 842)
        tip = [("Tip", AMBER, f2), (f"  δ = {tl['delta']:g} is lossy:", TEXT, f2),
               (f" BF16 keeps a draft token within {tl['delta']:g} nat of its top choice", GREY, f2)]
        tw = sum(f.getlength(s) for s, _, f in tip) + 28
        d.ellipse([W / 2 - tw / 2, y - 16, W / 2 - tw / 2 + 14, y - 2], fill=AMBER)
        runs(d, W / 2 - tw / 2 + 28, y, tip)
        put_center(img, caption_sprite(f"Running on {tl['gpu']}", 74), W / 2, 912)


# ============================================================================= scene: race
class Column:
    def __init__(self, idx, label, color, mode_parts, arm, prompt):
        self.x = COL_X[idx]
        self.label, self.color, self.mode_parts = label, color, mode_parts
        self.arm = arm
        ev = arm["events"]
        self.ev_t = [e["t"] for e in ev]
        self.ev_raw, self.ev_tok, r, tk = [], [], 0, 0
        for e in ev:
            r += len(e["text"])
            tk += int(e.get("tokens", 0))
            self.ev_raw.append(r)
            self.ev_tok.append(tk)
        self.text = "".join(e["text"] for e in ev)
        self.segs, chars = parse_markdown(self.text)
        self.seg_a = [s[0] for s in self.segs]
        self.cw = mono(TXT_SIZE).getlength("M")
        self.ncols = int((COL_W - TXT_PAD - 22) // self.cw)
        self.lines, self.pos = wrap(chars, self.ncols)
        self.plines = self.prompt_lines(prompt)
        self.p_top = 22
        self.p_h = 22 + len(self.plines) * LH + 16
        self.ans_y = self.p_top + self.p_h + 34  # baseline of the first answer line is ans_y + 20
        self.finish = max(float(arm["latency_s"]), self.ev_t[-1] if ev else 0.0)
        self.tokens = int(arm["tokens"])
        self.rate = self.tokens / float(arm["latency_s"])
        # scroll targets at each event (+ the "done" line at finish), in real seconds; set_clock maps them to video
        self.scroll_steps, prev = [], 0.0
        for i, t in enumerate(self.ev_t):
            tgt = self.target(self.disp_count(self.ev_raw[i]), done=False)
            if tgt != prev:
                self.scroll_steps.append((t, tgt - prev))
                prev = tgt
        tgt = self.target(len(chars), done=True)
        if tgt != prev:
            self.scroll_steps.append((self.finish, tgt - prev))
        self.set_clock(lambda t: t)

    def prompt_lines(self, prompt):
        """The prompt panel at the top of the column; a long prompt is cut at a line break with '... N more lines'."""
        chars = prompt_chars(prompt)
        lines, _ = wrap(chars, self.ncols)
        if len(lines) <= PROMPT_MAX_LINES:
            return lines
        raw = prompt.strip().split("\n")
        keep = 1
        while keep < len(raw) and len(wrap(prompt_chars("\n".join(raw[: keep + 1])), self.ncols)[0]) < PROMPT_MAX_LINES:
            keep += 1
        more = len(raw) - keep
        chars = prompt_chars("\n".join(raw[:keep])) + [("\n", "text")]
        chars += [(c, "think") for c in f"… {more} more line{'s' if more != 1 else ''}"]
        return wrap(chars, self.ncols)[0]

    def set_clock(self, to_v):
        """to_v maps real seconds since the request to video seconds since the request."""
        self.finish_v = to_v(self.finish)
        self.scroll_v = [(to_v(t0), dv) for t0, dv in self.scroll_steps]

    def disp_count(self, r):
        if r <= 0:
            return 0
        i = bisect.bisect_right(self.seg_a, r - 1) - 1
        a, b, d0, dl = self.segs[i]
        return d0 + (dl if r >= b else int(dl * (r - a) / (b - a)))

    def content_bottom(self, k, done):
        y = self.ans_y + (self.pos[k - 1][0] + 1) * LH if k > 0 else self.ans_y
        return y + (30 + LH if done else 0)

    def target(self, k, done):
        return max(0.0, self.content_bottom(k, done) + 18 - VIEW_H)

    def scroll(self, v):
        return sum(dv * (1 - math.exp(-(v - v0) / SCROLL_TAU)) for v0, dv in self.scroll_v if v >= v0)

    def state(self, t):
        n = bisect.bisect_right(self.ev_t, t)
        raw = self.ev_raw[n - 1] if n else 0
        tok = self.ev_tok[n - 1] if n else 0
        return self.disp_count(raw), tok

    def label_parts(self, done):
        """Model label, with the measured rate as a smaller suffix once done, fitted inside the column."""
        for size in range(64, 30, -2):
            parts = ((self.label, size),) + (((f" ({self.rate:.0f} tok/s)", round(size * 0.62)),) if done else ())
            b = gbox(label_runs_sprite(parts, self.color))
            if b[2] - b[0] <= COL_W - 150:
                return parts
        return parts

    def draw(self, img, d, t, v):
        """t = real seconds since the request (what the counters show); v = video seconds (drives the motion)."""
        x = self.x
        k, tok = self.state(t)
        done = t >= self.finish
        dv = v - self.finish_v
        sc = self.scroll(v)
        # transcript into its own layer so it clips at the viewport and can be dimmed
        lay = Image.new("RGB", (COL_W, VIEW_H), BG)
        ld = ImageDraw.Draw(lay)
        py = self.p_top - sc
        if py + self.p_h > 0:
            ld.rectangle([0, py, COL_W, py + self.p_h], fill=PANEL)
            ld.rectangle([0, py, 3, py + self.p_h], fill=BAR_BLUE)
            draw_lines(ld, self.plines, TXT_PAD, py + 22 + 20, 10**9, PROMPT_STYLES(TXT_SIZE), self.cw, LH,
                       -LH, VIEW_H, bg=PANEL)
        styles = {"text": (mono(TXT_SIZE), TEXT), "bold": (mono(TXT_SIZE, True), (250, 250, 250)),
                  "math": (mono(TXT_SIZE), PURPLE), "rule": (mono(TXT_SIZE), DIM), "think": (mono(TXT_SIZE), PROSE)}
        draw_lines(ld, self.lines, TXT_PAD, self.ans_y + 20 - sc, k, styles, self.cw, LH, 0, VIEW_H)
        dim = 0.5 * ease(dv / 0.5) if done else 0.0
        if dim > 0:
            lay = Image.blend(lay, Image.new("RGB", lay.size, BG), dim)
            ld = ImageDraw.Draw(lay)
        if done:
            a = ease_out(dv / 0.25)
            y = self.content_bottom(k, False) + 30 + 20 - sc
            ld.rectangle([TXT_PAD, y - 15, TXT_PAD + 12, y - 3], fill=mix(BG, self.color, a))
            runs(ld, TXT_PAD + 26, y, [("done in ", GREY, mono(TXT_SIZE)),
                                       (f"{self.finish:.2f} s", TEXT, mono(TXT_SIZE, True)),
                                       (f" · {self.tokens} tokens", GREY, mono(TXT_SIZE))], alpha=a)
        img.paste(lay, (x, 0))

        # input panel with the overlay label
        bar = BAR_BLUE if not done else (60, 60, 60)
        d.rectangle([x, INPUT_Y0, x + COL_W, INPUT_Y1], fill=PANEL if not done else (17, 17, 17))
        d.rectangle([x, INPUT_Y0, x + 3, INPUT_Y1], fill=bar)
        if not done:
            d.rectangle([x + TXT_PAD, 893, x + TXT_PAD + 12, 921], fill=TEXT)
        f = mono(TXT_SIZE)
        parts = [(self.mode_parts[0], UI_BLUE if not done else DIM, f), (" · ", GREY, f),
                 (self.mode_parts[1], TEXT if not done else PROSE, f), (self.mode_parts[2], GREY if not done else DIM, f)]
        runs(d, x + TXT_PAD, 962, parts, bg=PANEL if not done else (17, 17, 17))
        pop = 1 + 0.08 * (1 - ease_out(dv / 0.3)) if done else 1.0
        put_center(img, label_runs_sprite(self.label_parts(done), self.color), x + COL_W / 2, 896, scale=pop)

        # status line: spinner, elapsed, tokens
        running = 0 <= t < self.finish
        for i in range(8):
            if running:
                head = (v * 14) % 12
                lvl = clamp(1 - ((head - i) % 12) / 4)
                c = mix(SPIN_DIM, LABEL_BLUE, lvl)
                tile(img, x + 13 + i * 15, STATUS_Y - 6, 10, c)
            else:
                d.ellipse([x + 11 + i * 15, STATUS_Y - 8, x + 14 + i * 15, STATUS_Y - 5], fill=(50, 50, 50))
        el = clamp(t, 0, self.finish)
        runs(d, x + 150, STATUS_Y, [("elapsed ", GREY, f), (f"{el:.2f} s", TEXT, f)])
        tw = f.getlength(f"{tok} tokens")
        runs(d, x + COL_W - tw, STATUS_Y, [(str(tok), TEXT, f), (" tokens", GREY, f)])


class Race:
    def __init__(self, tl):
        a = tl["arms"]
        delta = f"δ={tl['delta']:g}"
        self.cols = [
            Column(0, tl["model"], LABEL_BLUE, ("BF16", tl["model"], " greedy"), a["bf16"], tl["prompt"]),
            Column(1, "+DFlash", LABEL_GREEN, ("DFlash", tl["model"], f" {delta}"), a["dflash"], tl["prompt"]),
            Column(2, "+Ours", AMBER, ("Ours", tl["model"], f" 4-bit replica {delta}"), a["ours"], tl["prompt"]),
        ]
        fin = sorted(c.finish for c in self.cols)
        # slow motion until all but the slowest arm are done (plus a short hold), then ramp up for the slowest
        self.v1 = fin[-2] / PLAY_SLOW + SLOW_TAIL
        if PLAY_SLOW * self.v1 >= fin[-1]:
            self.v1 = math.inf
        for c in self.cols:
            c.set_clock(self.to_v)
        self.v_end = self.to_v(fin[-1])
        self.dur = RACE_PRE + self.v_end + RACE_HOLD
        self.same = len({c.text for c in self.cols}) == 1

    def to_t(self, v):
        """Video seconds since the request -> real seconds since the request."""
        if v <= self.v1:
            return PLAY_SLOW * v
        x, t1 = v - self.v1, PLAY_SLOW * self.v1
        if x <= PLAY_RAMP:
            return t1 + PLAY_SLOW * x + (PLAY_FAST - PLAY_SLOW) * x * x / (2 * PLAY_RAMP)
        return t1 + PLAY_RAMP * (PLAY_SLOW + PLAY_FAST) / 2 + PLAY_FAST * (x - PLAY_RAMP)

    def to_v(self, t):
        if t <= PLAY_SLOW * self.v1:
            return t / PLAY_SLOW
        lo, hi = self.v1, self.v1 + PLAY_RAMP + t / PLAY_FAST + 1
        for _ in range(60):
            mid = (lo + hi) / 2
            if self.to_t(mid) < t:
                lo = mid
            else:
                hi = mid
        return hi

    def draw(self, img, d, s, dur, tl):
        v = s - RACE_PRE
        t = self.to_t(v)
        for c in self.cols:
            c.draw(img, d, t, v)
        # "Playback 0.25x" rolls over to "Playback 2x" during the ramp, and the new rate glows amber for a moment
        f = sans_italic(36, 520)
        x = 38 + f.getlength("Playback ")
        d.text((38, FOOT_Y + 12), "Playback", font=f, fill=PLAYBACK, anchor="ls")
        p = clamp((v - self.v1) / PLAY_RAMP) if self.v1 < math.inf else 0.0
        p_old, p_new = ease(2 * p), ease(2 * p - 1)  # old rate leaves in the first half, new arrives in the second
        old, new = f"{PLAY_SLOW:g}x", f"{PLAY_FAST:g}x"
        if p_old < 1:
            d.text((x, FOOT_Y + 12 - 10 * p_old), old, font=f, fill=mix(BG, PLAYBACK, 1 - p_old), anchor="ls")
        if p_new > 0:
            hi = mix(AMBER, PLAYBACK, clamp((v - self.v1 - PLAY_RAMP) / 1.0))
            d.text((x, FOOT_Y + 12 + 10 * (1 - p_new)), new, font=f, fill=mix(BG, hi, p_new), anchor="ls")
        cap = caption_sprite(f"Running on {tl['gpu']}", 30)
        bx = gbox(cap)
        put(img, cap, W - 14 - bx[2], FOOT_Y - (bx[1] + bx[3]) / 2)
        if self.same:
            a = ease_out((v - self.v_end - 0.3) / 0.4)
            fm = mono(22)
            runs(d, W / 2, FOOT_Y + 6, [("All three wrote the same ", GREY, fm),
                                        (f"{self.cols[0].tokens} tokens", TEXT, mono(22, True))],
                 alpha=a, anchor_center=True)


# ============================================================================= scene: end card
def compose(img, parts, cx, base_y, alpha=1.0, scale=1.0):
    """Label sprites side by side with their glyph bottoms on base_y; parts = [(text, size, color)]."""
    sprites = [label_sprite(s, sz, c) for s, sz, c in parts]
    boxes = [gbox(sp) for sp in sprites]
    gap = 0.22 * min(p[1] for p in parts)
    total = sum(b[2] - b[0] for b in boxes) + gap * (len(parts) - 1)
    x = cx - total / 2
    for sp, b in zip(sprites, boxes):
        put(img, with_alpha(sp, alpha), x - b[0], base_y - b[3])
        x += b[2] - b[0] + gap


def fmt_x(x):
    return f"{x:.2f}x" if x < 10 else f"{x:.1f}x"


def scene_end(img, d, t, dur, tl):
    sv_d, sv_b = tl["speedup_vs_dflash"], tl["speedup_vs_bf16"]
    a0 = ease_out((t - 0.05) / 0.5)
    s = caption_sprite("Speculate Twice, Verify Once", 40, PLAYBACK, weight=600, shadow=0)
    put_center(img, with_alpha(s, a0), W / 2, 170)
    a1 = ease_out((t - 0.25) / 0.45)
    compose(img, [(fmt_x(sv_d), 190, AMBER), ("faster than", 96, (240, 240, 240)), ("DFlash", 96, LABEL_GREEN)],
            W / 2, 420 + 14 * (1 - a1), a1)
    a2 = ease_out((t - 0.75) / 0.45)
    compose(img, [(fmt_x(sv_b), 120, AMBER), ("faster than", 66, (240, 240, 240)), ("BF16", 66, LABEL_BLUE)],
            W / 2, 575 + 10 * (1 - a2), a2)

    m = tl["median_of_reps"]
    reps = int(m.get("reps", 1))
    ar = tl["arms"]
    texts = {k: "".join(e["text"] for e in ar[k]["events"]) for k in ("bf16", "dflash", "ours")}
    td, to, tb = (int(ar[k]["tokens"]) for k in ("dflash", "ours", "bf16"))
    p = tl["pooled"]
    mm = re.search(r"(\d+)\s+prompts", p.get("note", ""))
    panel = re.match(r"\s*(\w+) panel", p.get("note", ""))
    across = f"Across all {mm.group(1)} {panel.group(1) + ' ' if panel else ''}prompts" if mm else "Pooled"
    nc = tl.get("_n_captured")
    f, fb = mono(26), mono(26, True)
    picked = f"Hand-picked prompt ({prompt_tag(tl['prompt_id'])}{f', 1 of {nc} captured' if nc else ''})"
    runs_ = "single run" if reps == 1 else f"median of {reps} runs"
    same = len(set(texts.values())) == 1
    what = [(" All three wrote the same ", SOFT, f), (f"{to} tokens.", TEXT, fb)] if same else []
    lines = [[(picked, TEXT, f), (f", {runs_}.", SOFT, f)] + what]
    if not same:  # say the headline is time to the full answer, since the answers differ
        lines.append([("Speedup = time to the full answer:", TEXT, fb),
                      (f" DFlash wrote {td} tokens, ours {to}, BF16 {tb}.", SOFT, f)])
    lines.append([(f"{across}: ", SOFT, f), (fmt_x(p["vs_dflash"]), AMBER, fb), (" DFlash, ", SOFT, f),
                  (fmt_x(p["vs_bf16"]), AMBER, fb), (" BF16.", SOFT, f)])
    if tl["delta"] > 0:
        exact = ""
        if mm and int(mm.group(1)) == OURS_EXACT_MATCH[1]:
            exact = f"; on those {OURS_EXACT_MATCH[1]}, ours matched BF16 exactly on {OURS_EXACT_MATCH[0]}"
        lines.append([(f"δ = {tl['delta']:g} is lossy:", TEXT, fb), (f" outputs can differ from BF16{exact}.", SOFT, f)])
    for i, ln in enumerate(lines):
        a3 = ease_out((t - 1.1 - 0.25 * i) / 0.5)
        runs(d, W / 2, 712 + i * 50, ln, alpha=a3, anchor_center=True)
    a4 = ease_out((t - 1.1 - 0.25 * len(lines)) / 0.5)
    f2 = mono(22)
    runs(d, W / 2, 712 + len(lines) * 50 + 14,
         [(f"{tl['model']} · {tl['gpu']} · batch size 1 · tuned DFlash and ours at δ = {tl['delta']:g}"
           " · each arm run on its own", GREY, f2)], alpha=a4, anchor_center=True)


# ============================================================================= driver
def synthetic_note(d, tl, alpha=1.0):
    if "synthetic" in tl.get("source", ""):
        text(d, (W / 2, FOOT_Y + 8), "DRAFT · synthetic chunk timing", mono(16), AMBER_DIM, alpha=alpha, anchor="ms")


def build_scenes(tl):
    method, prompt, race = Method(tl), PromptScene(tl), Race(tl)
    return [
        ("title", TITLE_S, scene_title),
        ("method", METHOD_S, method.draw),
        ("prompt", PROMPT_S, prompt.draw),
        ("race", race.dur, race.draw),
    ]


def render_frame(scenes, T, tl):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    t0 = 0.0
    for name, dur, fn in scenes:
        if T < t0 + dur or name == scenes[-1][0]:
            t = T - t0
            fn(img, d, t, dur, tl)
            if name in ("race", "end"):
                synthetic_note(d, tl)
            fin = 0.2 if name == "race" else FADE
            fout = 0.2 if name == "prompt" else (0.0 if name == "end" else FADE)
            a = min(1.0, t / fin if fin else 1.0, (dur - t) / fout if fout else 1.0)
            if name == "end":
                a = min(a, (dur - t) / END_FADE)
            if a < 1:
                img = Image.blend(Image.new("RGB", (W, H), BG), img, clamp(a))
            return img
        t0 += dur
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--timeline", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--preview", action="store_true", help="10 fps for fast iteration")
    ap.add_argument("--still", help="comma-separated global times; write PNGs instead of a video")
    a = ap.parse_args()
    tl = json.loads(Path(a.timeline).read_text())
    try:  # how many prompts were captured, for the end card's "1 of N"
        tl["_n_captured"] = len(json.loads((Path(a.timeline).parent / "captures_summary.json").read_text())["prompts"])
    except (OSError, ValueError, KeyError, TypeError):
        pass
    scenes = build_scenes(tl)
    total = sum(s[1] for s in scenes)
    if a.still:
        for T in [float(x) for x in a.still.split(",")]:
            p = f"{a.out}_{T:05.2f}.png"
            render_frame(scenes, T, tl).save(p)
            print(p)
        return
    fps = 10 if a.preview else FPS
    n = int(math.ceil(total * fps))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    cmd = [FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps),
           "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", str(CRF), "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", a.out]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(n):
        proc.stdin.write(render_frame(scenes, i / fps, tl).tobytes())
        if i % (fps * 2) == 0:
            print(f"\r{i}/{n} frames", end="", file=sys.stderr, flush=True)
    proc.stdin.close()
    rc = proc.wait()
    print(f"\rwrote {a.out}: {n} frames, {total:.1f} s at {fps} fps" + ("" if rc == 0 else f" (ffmpeg rc={rc})"))
    sys.exit(rc)


if __name__ == "__main__":
    main()
