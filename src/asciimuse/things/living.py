"""Living things: a DNA helix and swimming koi."""
from typing import ClassVar

import numpy as np

from ..engine import geo as g
from ..engine.geo import between, ease, ease_out
from ..script.thing import Thing


class Helix(Thing):
    """DNA: two bands that wind around each other, joined by coloured rungs. 3 tall."""
    options: ClassVar[dict] = {"color": "#ff3fa4", "second": "#22b8ff", "rungs": ("#ffb020", "#36e06a", "#8a5cff", "#ff7a2e"),
                               "winds": 1.5, "wide": 0.62}
    common: ClassVar[dict] = {**Thing.common, "birth": "pour", "over": 2.4, "spin": 2.2}
    still = True
    soft = .30
    shine = .10
    inner = False                # the words along the strands matter more

    def span(self):
        return 0.0, 3.0

    def shape(self, t):
        u, parts = np.linspace(0, 1, 220), []
        turn = u * 2 * np.pi * self.winds
        # Each band is a broad flat ribbon, so whole words fit on it.
        v = np.linspace(-1, 1, 9)
        for side, name in ((0, self.color), (np.pi, self.second)):
            a = turn + side
            for face, r in ((1, self.wide), (-1, self.wide - .07)):
                x, z = np.sin(a) * r, np.cos(a) * r
                y = u[:, None] * 2.72 + .14 + v[None] * .135
                parts.append(g.surface(np.stack([np.broadcast_to(x[:, None], y.shape), y, np.broadcast_to(z[:, None], y.shape)], -1),
                                       self.rgb(name) * (1 if face > 0 else .55), glow=.10))
        n = int(self.winds * 9)
        k = (np.arange(n) + .5) / n
        a, y = k * 2 * np.pi * self.winds, k * 2.72 + .14
        out = np.column_stack([np.sin(a), np.zeros(n), np.cos(a)]) * (self.wide - .05)
        mid = np.column_stack([np.zeros(n), y, np.zeros(n)])
        rgb = np.array([self.rgb(c) for c in self.rungs], "f4")
        for s, pick in ((1, np.arange(n) % len(rgb)), (-1, (np.arange(n) + 2) % len(rgb))):
            path = np.stack([mid + out * s * f for f in (.04, .35, .7, 1)], 1)
            parts.append(g.tubes(path, .042, np.repeat(rgb[pick][:, None], 4, 1), 7, glow=.15))
        return g.Geo.join(parts)


class Koi(Thing):
    """Koi that swim in a circle, seen from above. Every letter lies along the body."""
    options: ClassVar[dict] = {"count": 2, "colors": ("#ff9a2e", "#f3ead8"), "patch": "#ff7a18", "words": "koi swim slowly in the dark water ",
                               "round": 1.02, "speed": 1.0, "water": 0.6}
    common: ClassVar[dict] = {**Thing.common, "over": 2.6}
    own_birth = True

    def ready(self):
        self.wide = None
        self.w = self.rng.uniform(0, 1, (46, 4))

    @staticmethod
    def _body(s):
        """Half the width of the body, from nose (0) to the root of the tail (1)."""
        return .150 * np.clip(np.sin(np.pi * np.clip(s, 0, 1) ** .62), 0, 1) ** .72 * (1 - .50 * s) + .018 * (s > .04)

    def _letters(self, rng, i):
        """Where each letter sits: s along the fish, d sideways, how bright, and which part."""
        k = self.wide
        rows, base, white = [], self.rgb(self.colors[i % len(self.colors)]), self.rgb("#fff3dc")
        patch = self.rgb(self.patch)
        for s in np.arange(.004, 1, .0225 * k):                                   # scales, one row after another
            w = self._body(s)
            d = np.arange(-w + .006, w, .0150 * k)
            v = d / max(w, .01)
            round_ = np.sqrt(np.clip(1 - v ** 2, 0, 1))
            light = .22 + .85 * round_ ** 1.4 * (.75 + .25 * np.sin(s * 9)) + .35 * np.exp(-((v + .15) / .16) ** 2)
            spots = np.sin(s * 14 + i * 2 + 1.5 * np.sin(v * 2.2 + s * 9)) + .4 * np.sin(v * 5 + s * 23) > .45
            c = np.where((spots & (i % 2 == 1))[:, None], patch, np.where((spots & (i % 2 == 0))[:, None], white * .9, base))
            rows += list(np.column_stack([np.full(len(d), s), d, light * rng.uniform(.65, 1.15, len(d)), np.zeros(len(d)), c]))
        for side in (-1, 1):                                                 # fins, thin enough to see through
            for at, long, wide, lean in ((.27, .24, .13, .95), (.60, .13, .07, .75)):
                for f in np.arange(0, 1, .085 * k):
                    for e in np.arange(-1, 1.01, .22 * k):
                        rows.append(np.array([at + f * long * (.55 + .5 * lean) + e * .045 * (1 + f), side * (self._body(at) * .9 + f * long * .80
                                              + e * wide * .12 * f), (.75 - .45 * f) * rng.uniform(.6, 1.1), 1, *(base * [1, .8, .7])]))
        for side in (-1, 1):                                                 # the tail: two long veils
            for f in np.arange(0, 1, .030 * k):
                for e in np.linspace(-1, 1, max(round(8 / k), 2)):
                    rows.append(np.array([1.0 + f * .72, side * (.02 + .30 * f ** 1.15) + e * (.018 + .085 * np.sin(np.pi * min(f * .8 + .12, 1))),
                                          (.62 - .42 * f) * rng.uniform(.45, 1.15), 2 + side * .5, *(base * [1, .78, .62])]))
        for side in (-1, 1):                                                 # whiskers and eyes
            for f in np.linspace(0, 1, 6):
                rows.append(np.array([.02 - f * .07, side * (.035 + f * .07), .6, 0, *white]))
            rows.append(np.array([.085, side * .070, 1.5, 3, *white]))
        return np.array(rows, "f4")

    def loose(self, t):
        long, now = 1.22, t * self.speed
        if self.wide != self.scene.cell[0] / 8:                              # the scene asks for other letters
            self.wide = self.scene.cell[0] / 8
            self.fish = [self._letters(np.random.default_rng(self.seed + i), i) for i in range(int(self.count))]
        out = [self._current(t)] if self.water else []
        for i, f in enumerate(self.fish):
            s, d, light, part = f[:, 0], f[:, 1], f[:, 2], f[:, 3]
            # The body is a wave that runs from the head to the tail along the circle.
            lead = -now * .62 + i * 2 * np.pi / len(self.fish)

            def spine(s, lead=lead, i=i):
                swing = .012 + .085 * np.clip(s, 0, 1.45) ** 1.7
                a = lead + s * long / self.round
                r = self.round + swing * np.sin(s * 4.4 - now * 4.2 + i * 1.3) - .10 * np.clip(s - 1, 0, 1)
                return np.stack([np.sin(a) * r, np.cos(a) * r], -1)
            p, q = spine(s), spine(s + .01)
            way = g.unit(np.column_stack([q - p, np.zeros(len(p))]))[:, :2]
            side = np.column_stack([-way[:, 1], way[:, 0]])
            flow = np.where(part > .5, 1 + .16 * np.sin(now * 3.1 - s * 6 + np.sign(d) * .6), 1.0)
            at = p + side * (d * flow)[:, None]
            # They are written from nose to tail.
            k = ease(between(t, .2 + s * self.over * .42, .65 + s * self.over * .42))
            hot = np.exp(-((t - (.45 + s * self.over * .42)) / .22) ** 2)
            col = f[:, 4:7] * (light * k)[:, None] * (1 + .10 * np.sin(now * 2 - s * 7))[:, None] + hot[:, None] * .5
            z = np.where(part > .5, -.03, 0.0) + np.random.default_rng(i).normal(0, 1, len(p)) * ((1 - k) * .5)
            size = np.where(part > .5, .0130, .0165) * self.wide * np.where(part > 2.8, 1.7, 1)
            letters = np.where(part > 2.8, 79 - 32, np.frombuffer((self.words * (len(p) // len(self.words) + 1))[:len(p)].encode(), "u1") - 32)
            letters = np.where(letters == 0, 42 - 32, letters)
            letters = np.where((part > 1.2) & (light < .30), 46 - 32, letters)
            out.append(g.Loose(np.column_stack([at[:, 0], at[:, 1] + 1.35, z]), size, col, letters, np.column_stack([side, np.zeros(len(p))])))
        return out

    def _current(self, t):
        """Faint lines of water that drift past."""
        w, n = self.w, 15
        u = np.arange(n)
        x = ((w[:, 0] + t * .012 * (1 + w[:, 2])) % 1 - .5)[:, None] * 5.4 + u * .034
        y = 1.35 + (w[:, 1] - .5)[:, None] * 3.4 + .022 * np.sin(x * 5 + w[:, 3:4] * 20 + t * .8)
        k = np.sin(np.pi * u / (n - 1)) * (.10 + .16 * w[:, 2:3]) * (.6 + .4 * np.sin(t * .9 + w[:, 3:4] * 30)) * float(ease_out(between(t, 0, 2)))
        at = np.stack([x, y, np.full_like(x, -.3)], -1).reshape(-1, 3)
        return g.Loose(at, .017 * self.wide, self.rgb("#5f9ccf") * (self.water * k).reshape(-1, 1), "~-")
