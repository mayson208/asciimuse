"""Turns a font into a picture strip of letters, and measures the shape of each one."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = Path(__file__).parent.parent / "fonts" / "CascadiaMono.ttf"
ALL = "".join(chr(c) for c in range(32, 127))
# From dim to bright, three of about the same weight for each step, so a flat part still reads as writing.
# Each material has its own set, so a wall does not look like the same cloth as a petal.
RAMPS = {"plain": (".,.", ":-:", "=~=", "+i+", "*x*", "oso", "S%%", "#8#", "@Q8", "@#@"),
         "built": ("...", ":::", "---", "===", "+=+", "III", "HHH", "H#H", "###", "#@#")}
DRAW = "|_-~-/\\"          # upright, low, middle, high, high, rising, falling


@lru_cache(32)
def atlas(cell_w, cell_h):
    """(strip picture, shape table). The shape table has 4 x 8 coverage values per letter."""
    scale = 4
    w, h = cell_w * scale, cell_h * scale
    size = h
    while size > 4:
        font = ImageFont.truetype(str(FONT), size)
        font.set_variation_by_axes([700])
        up, down = font.getmetrics()
        if font.getlength("M") <= w * 1.04 and up + down <= h * 1.22:
            break
        size -= 1
    top = (h - (up + down)) / 2
    strip = Image.new("L", (cell_w * len(ALL), cell_h))
    shapes = np.zeros((len(ALL), 8, 4), "f4")
    for i, ch in enumerate(ALL):
        im = Image.new("L", (w, h))
        ImageDraw.Draw(im).text(((w - font.getlength(ch)) / 2, top), ch, 255, font=font)
        strip.paste(im.resize((cell_w, cell_h), Image.Resampling.LANCZOS), (i * cell_w, 0))
        shapes[i] = np.asarray(im.resize((4, 8), Image.Resampling.BOX), "f4")[::-1] / 255
    # A little blur makes near misses count as near.
    p = np.pad(shapes, ((0, 0), (1, 1), (1, 1)))
    shapes = p[:, 1:-1, 1:-1] * .6 + (p[:, :-2, 1:-1] + p[:, 2:, 1:-1] + p[:, 1:-1, :-2] + p[:, 1:-1, 2:]) * .1
    shapes /= shapes.mean((1, 2)).max() / .62
    return np.asarray(strip), shapes.reshape(len(ALL), 32)


@lru_cache(32)
def digits(cell_w, cell_h):
    """A picture strip of the numbers 1 to 9, with some air around each."""
    k = 4
    font = ImageFont.truetype(str(FONT), int(cell_h * k * .86))
    strip = Image.new("L", (cell_w * 9 * k, cell_h * k))
    pen = ImageDraw.Draw(strip)
    for i in range(9):
        pen.text(((i + .5) * cell_w * k, cell_h * k * .5), str(i + 1), 255, font=font, anchor="mm")
    return np.asarray(strip.resize((cell_w * 9, cell_h), Image.Resampling.LANCZOS))
