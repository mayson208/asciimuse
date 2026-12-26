"""A decorated tree with presents, and a sky of small letters."""
from typing import ClassVar

import numpy as np

from ..engine import geo as g
from ..engine.colors import mix
from ..engine.geo import noise
from ..script.thing import Thing

BAUBLES = ("#ff2f3c", "#ffb52e", "#2f7bff", "#ff6fb5", "#cfe4ff", "#ff2f3c", "#ffb52e")
GIFTS = (("#8a5cff", "#ffc24a"), ("#17a34a", "#ffc24a"), ("#ff2f3c", "#ffc24a"), ("#1f7bff", "#ffc24a"), ("#ff2f3c", "#ffc24a"))


class ChristmasTree(Thing):
    """A full tree, 2.6 tall, with baubles, garlands, a star, snow and presents around it."""
    options: ClassVar[dict] = {"color": "#0fae55", "baubles": 95, "gifts": 9, "star": "#ffc13a", "garland": "#ff3b45",
                               "snow": "#b9dcff"}
    common: ClassVar[dict] = {**Thing.common, "birth": "pour", "over": 2.6}
    still = True
    shine = .35
    inner = False
    soft = .15

    def span(self):
        return -.05, 2.75

    def _wide(self, y):
        """How far the branches reach at a height."""
        k = np.clip((y - .22) / 2.12, 0, 1)
        return .90 * (1 - k) ** .90 * (1 + .10 * np.abs(np.sin(k * np.pi * 5)))

    def shape(self, t):
        rng = np.random.default_rng(self.seed)
        leaf, parts = self.rgb(self.color), []
        # Hundreds of small boughs, so light and dark lie close together.
        n = 620
        y = .22 + 2.1 * rng.uniform(0, 1, n) ** 1.35
        a, r = rng.uniform(0, 2 * np.pi, n), self._wide(y)
        out = np.column_stack([np.sin(a), np.zeros(n), np.cos(a)])
        root = out * (r * .55)[:, None] + np.column_stack([np.zeros(n), y + .10, np.zeros(n)])
        tip = out * (r * rng.uniform(.88, 1.06, n))[:, None] + np.column_stack([np.zeros(n), y - .05, np.zeros(n)])
        s = np.linspace(0, 1, 4)[None, :, None]
        thick = (.055 * (1 - .75 * s[..., 0])) * (.6 + .5 * r)[:, None]
        shade = (.35 + 1.75 * rng.uniform(0, 1, n) ** 1.3)[:, None, None] * np.ones((1, 4, 1))
        parts.append(g.tubes(root[:, None] * (1 - s) + tip[:, None] * s, thick, leaf * shade, 5))
        parts.append(g.lathe([(.80, .25), (.60, .8), (.36, 1.4), (.14, 1.95), (.01, 2.3)], leaf * .10, 20))
        # Garlands wind down around it.
        for rgb, off, w in ((self.rgb(self.garland), 0, .026), (self.rgb(self.star), np.pi, .017)):
            u = np.linspace(0, 1, 260)
            yy, ang = 2.15 - 1.85 * u, off + u * 2 * np.pi * 3.4
            rr = self._wide(yy) * 1.04
            yy = yy - .035 * np.abs(np.sin(ang * 4))
            parts.append(g.tubes(np.stack([np.sin(ang) * rr, yy, np.cos(ang) * rr], -1)[None], np.full((1, 260), w), rgb, 6, glow=.25))
        n = int(self.baubles)
        i = np.arange(n)
        y = .30 + 1.80 * ((i + .5) / n) ** 1.25
        a, r = i * 2.39996, self._wide(y) * 1.08
        size = (.062 + .042 * rng.uniform(0, 1, n)) * (1 - .35 * (y - .3) / 1.8)
        tint = np.array([self.rgb(BAUBLES[k]) for k in rng.integers(0, len(BAUBLES), n)])
        parts.append(g.copies(g.sphere(detail=12), np.column_stack([np.sin(a) * r, y, np.cos(a) * r]), size, tint=tint, glow=np.full(n, .12)))
        k = np.arange(10)
        rad = np.where(k % 2, .085, .20)
        pts = np.column_stack([np.sin(k * np.pi / 5) * rad, np.cos(k * np.pi / 5) * rad])
        gold = self.rgb(self.star)
        star = [g.prism([pts[j], (0, 0), pts[(j + 1) % 10]], .09, gold, glow=.9) for j in range(10)]
        parts += [g.Geo.join(star).move(0, 2.48, 0), g.Geo.join(star).turn(y=90).move(0, 2.48, 0)]
        parts += self._floor(rng)
        return g.Geo.join(parts)

    def _floor(self, rng):
        snow = self.rgb(self.snow)
        a, r = np.linspace(0, 2 * np.pi, 80), np.linspace(0, 1, 22)
        rr = np.outer(1.62 + .05 * np.sin(a * 5) + .03 * np.sin(a * 11), r)
        x, z = np.sin(a)[:, None] * rr, np.cos(a)[:, None] * rr
        y = .06 * (1 - r ** 4) + .025 * noise(x * 4, z * 4, 2)
        c = mix(snow * .10, snow * .42, noise(x * 9, z * 9, 5) * .5 + .5)
        parts = [g.surface(np.stack([x, np.broadcast_to(y, x.shape), z], -1), c)]
        for i in range(int(self.gifts)):
            box, band = (self.rgb(v) for v in GIFTS[i % len(GIFTS)])
            ang = i / self.gifts * 2 * np.pi + rng.uniform(-.12, .12)
            w, h = rng.uniform(.30, .38), rng.uniform(.24, .42)
            bow = [g.torus(band, .32, 14).scale(.055, .055, .03).turn(x=90, z=s * 35).move(s * .06, h + .05, 0) for s in (-1, 1)]
            gift = g.Geo.join([g.boxes((0, h / 2, 0), (w, h, w), box), g.boxes((0, h / 2, 0), (w * .22, h * 1.02, w * 1.04), band, glow=.2),
                               g.boxes((0, h / 2, 0), (w * 1.04, h * 1.02, w * .22), band, glow=.2),
                               g.boxes((0, h * .96, 0), (w * 1.08, h * .10, w * 1.08), box * 1.2), *bow])
            parts.append(gift.turn(y=np.degrees(ang) + rng.uniform(-22, 22)).move(np.sin(ang) * 1.24, .05, np.cos(ang) * 1.24))
        return parts


class Stars(Thing):
    """Small letters in the dark behind everything. fall makes them drift down like snow."""
    options: ClassVar[dict] = {"amount": 0.5, "color": "#cfe0ff", "fall": 0.05, "far": -2.5}
    common: ClassVar[dict] = {**Thing.common, "birth": "fade", "over": .8}

    def ready(self):
        self.p = self.rng.uniform(0, 1, (int(300 * self.amount), 5))

    def loose(self, t):
        p = self.p
        y = (p[:, 1] - t * self.fall * (.4 + p[:, 2])) % 1
        at = np.column_stack([(p[:, 0] - .5) * 8, y * 6.4 - 2.2, np.full(len(p), self.far) + p[:, 3]])
        k = (.12 + .88 * p[:, 3] ** 3) * (.55 + .45 * np.sin(t * (1 + 2 * p[:, 4]) + p[:, 2] * 40))
        return g.Loose(at, .034 + .012 * p[:, 3], self.rgb(self.color) * k[:, None], ".+.x.*.:")
