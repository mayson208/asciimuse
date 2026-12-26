"""Simple solids, text, and shapes made from a formula."""
from functools import lru_cache
from typing import ClassVar

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..engine import geo as g
from ..engine.letters import FONT
from ..script.thing import Mistake, Thing


class Solid(Thing):
    still = True
    options: ClassVar[dict] = {"color": "cyan"}

    def span(self):
        return -1.0, 1.0


class Cube(Solid):
    """A cube, 2 wide, with bright edges."""
    options: ClassVar[dict] = {"color": "cyan", "edge": 0.6}

    def shape(self, t):
        rgb = self.rgb(self.color)
        c = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], "f4") * 0.9
        rods = np.array([(a, b) for a in c for b in c if (a != b).sum() == 1 and (a <= b).all()])
        return g.Geo.join([g.boxes((0, 0, 0), (1.8, 1.8, 1.8), rgb), g.tubes(rods, 0.06, rgb, glow=self.edge)])


class Ball(Solid):
    def shape(self, t):
        return g.sphere(self.rgb(self.color), 36)


class Ring(Solid):
    options: ClassVar[dict] = {"color": "gold", "thick": 0.35}

    def shape(self, t):
        return g.torus(self.rgb(self.color), self.thick).turn(x=90)


class Shape(Solid):
    """Your own surface. formula(u, v) returns x, y, z. Add a third input to make it move with time."""
    options: ClassVar[dict] = {"color": "violet", "formula": None, "u": (0, 2 * np.pi), "v": (0, 2 * np.pi),
                               "detail": 60}

    def ready(self):
        if not callable(self.formula):
            raise Mistake("Shape needs a formula, like Shape(formula=lambda u, v: (cos(u), v, sin(u))).")
        self.moving = self.formula.__code__.co_argcount == 3

    def pose(self, t):
        return None if self.moving else "still"

    def shape(self, t):
        f = (lambda u, v: self.formula(u, v, t)) if self.moving else self.formula
        return g.formula(f, self.u, self.v, self.detail, self.rgb(self.color))


@lru_cache(32)
def word_blocks(text, tall=44):
    """A word as rows of bars: (x, y, width), 1 tall and centred."""
    font = ImageFont.truetype(str(FONT), tall)
    font.set_variation_by_axes([700])
    w = max(int(font.getlength(text)), 1)
    im = Image.new("L", (w, int(tall * 1.4)))
    ImageDraw.Draw(im).text((0, 0), text, 255, font=font)
    a = np.asarray(im) > 110
    rows = np.flatnonzero(a.any(1))
    if not len(rows):
        raise Mistake("Text needs at least one letter that can be seen.")
    a = a[rows[0]:rows[-1] + 1]
    bars = []
    for y, row in enumerate(a[::-1]):
        edge = np.flatnonzero(np.diff(np.concatenate([[0], row.astype("i1"), [0]])))
        bars += [((s + e) / 2 - w / 2, y + .5, e - s) for s, e in zip(edge[::2], edge[1::2], strict=True)]
    return np.array(bars, "f4") / a.shape[0], a.shape[0]


class Text(Solid):
    """Thick standing letters, 1 tall."""
    options: ClassVar[dict] = {"text": "hello", "color": "gold", "deep": 0.25}

    def shape(self, t):
        b, rows = word_blocks(str(self.text))
        n = len(b)
        return g.boxes(np.column_stack([b[:, 0], b[:, 1], np.zeros(n)]),
                       np.column_stack([b[:, 2], np.full(n, 1.02 / rows), np.full(n, self.deep)]), self.rgb(self.color))

    def span(self):
        return 0.0, 1.0
