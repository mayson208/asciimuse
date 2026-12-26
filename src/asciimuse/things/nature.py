"""Ground, grass, trees, weather and small animals."""
from typing import ClassVar

import numpy as np

from ..engine import geo as g
from ..engine.colors import mix
from ..engine.geo import between, ease, ease_out, noise
from ..script.thing import Mistake, Thing, closest


def choose(thing, name, options):
    value = getattr(thing, name)
    if value not in options:
        raise Mistake(f"{type(thing).__name__} has no {name} '{value}'.{closest(str(value), list(options))}"
                      f" Choose from: {', '.join(options)}.")
    return options[value]


def hills(x, z, height, seed=0):
    """Rolling land that stays flat in the middle, so things can stand there."""
    r = np.hypot(x, z)
    away = ease((r - 1.8) / 6)
    return height * away * (noise(x * .22 + 3, z * .22, seed) * 1.0 + .35 * noise(x * .6, z * .6, seed + 1) + .35)


class Ground(Thing):
    """Land to stand on. path draws a trail from the front to the middle."""
    options: ClassVar[dict] = {"color": "forest", "hills": 0.6, "wide": 40.0, "path": None, "grass": 0.0,
                               "grass_color": None, "tall": 0.22}
    common: ClassVar[dict] = {**Thing.common, "birth": "none"}
    still = True
    shine = 0.0
    outline = 0.0

    def height(self, x, z):
        return hills(np.asarray(x, "f4"), np.asarray(z, "f4"), self.hills)

    def trail(self, z):
        """Where the path is at depth z."""
        return .38 * np.sin(z * .55) * np.clip(z / 3, 0, 1.6)

    def _on_path(self, x, z):
        wide = .30 + .045 * np.clip(z, 0, 9)
        return np.exp(-((x - self.trail(z)) / wide) ** 4) * (z > .3) if self.path else np.zeros_like(x)

    def shape(self, t):
        n = 110
        s = np.linspace(-1, 1, n, dtype="f4")
        s = np.sign(s) * np.abs(s) ** 1.7 * self.wide / 2                     # finer in the middle
        x, z = np.meshgrid(s, s, indexing="ij")
        rgb = self.rgb(self.color)
        c = mix(rgb * .62, rgb * 1.25, noise(x * 1.7, z * 1.7, 3) * .3 + noise(x * 5, z * 5, 4) * .2 + .5)
        if self.path:
            stones = .8 + .35 * noise(x * 6, z * 6, 8)[..., None]
            c = mix(c, self.rgb(self.path) * stones, self._on_path(x, z))
        parts = [g.surface(np.stack([x, self.height(x, z), z], -1).transpose(1, 0, 2), c.transpose(1, 0, 2))]
        if self.grass > 0:
            parts.append(self._blades())
        return g.Geo.join(parts)

    def _blades(self):
        rng = np.random.default_rng(self.seed + 1)
        n = int(9000 * self.grass)
        r, a = 11 * rng.uniform(.004, 1, n) ** .62, rng.uniform(0, 6.283, n)
        x, z = r * np.sin(a), r * np.cos(a)
        keep = self._on_path(x, z) < .3
        x, z = x[keep], z[keep]
        n = len(x)
        y, tall = self.height(x, z), self.tall * rng.uniform(.5, 1.3, n) * (1 + .5 * noise(x * .8, z * .8, 6))
        d, bend = rng.uniform(0, 3.14, n), rng.uniform(-.5, .5, (n, 2)) * tall[:, None]
        wide = .012 + .0022 * r[keep]
        u = np.array([0, .5, 1], "f4")
        side = np.array([-1, 1], "f4")
        w = (wide[:, None] * (1 - u * .92))[..., None] * side
        p = np.stack([x[:, None, None] + np.cos(d)[:, None, None] * w + (bend[:, :1] * u ** 2)[..., None],
                      np.broadcast_to((y[:, None] + tall[:, None] * u)[..., None], (n, 3, 2)),
                      z[:, None, None] + np.sin(d)[:, None, None] * w + (bend[:, 1:] * u ** 2)[..., None]], -1)
        rgb = self.rgb(self.grass_color or self.color)
        k = rng.uniform(.7, 1.35, (n, 1, 1, 1)) * (.45 + .85 * u)[None, :, None, None]
        c = np.broadcast_to(rgb * k, p.shape)
        blades = g.surface(p, c, sway=(u ** 2 * .16)[None, :, None], phase=(x * .8)[:, None, None])
        # Lit like the ground they stand on, not as thousands of tiny walls.
        blades.nrm = np.broadcast_to(np.array([0, 1, .15], "f4"), blades.nrm.shape)
        return blades


class Tree(Thing):
    """bare, leafy, blossom or pine. About 2.4 tall."""
    options: ClassVar[dict] = {"kind": "leafy", "color": None, "bark": "#5a4032"}
    still = True
    shine = .05

    def ready(self):
        self.leaf = choose(self, "kind", {"bare": None, "leafy": "#4f9a3f", "blossom": "#ffa9c6", "pine": "#2c6a48"})
        self.leaf = self.color or self.leaf

    def _branches(self, depth):
        rng = np.random.default_rng(self.seed)
        paths, radii, tips = [], [], []
        u = np.linspace(0, 1, 6)[:, None]
        todo = [(np.zeros(3), np.array([rng.uniform(-.12, .12), 1.0, 0]), .82, .085, 0)]
        while todo:
            p, d, long, r, level = todo.pop()
            d = d / np.linalg.norm(d)
            bend = rng.normal(0, .22 + .05 * level, 3) * long
            path = p + d * long * u + bend * u ** 2 + np.array([0, .05 * long, 0]) * u ** 2
            paths.append(path)
            radii.append(r * (1 - .42 * u[:, 0]) * (1 + (.9 * np.exp(-u[:, 0] * 9) if level == 0 else 0)))
            if level >= depth:
                tips.append(path[-1])
                continue
            for i in range(3 if level < 2 else int(rng.integers(2, 4))):
                a = rng.uniform(0, 6.283) if i else 0
                out = np.array([np.sin(a + i * 2.1), 0, np.cos(a + i * 2.1)])
                at = path[-1] if i < 2 else path[int(rng.integers(2, 5))]
                todo.append((at, d * .75 + out * rng.uniform(.5, .95) + [0, .12, 0], long * rng.uniform(.6, .78),
                             r * .58, level + 1))
        return np.array(paths, "f4"), np.array(radii, "f4"), np.array(tips, "f4")

    def shape(self, t):
        if self.kind == "pine":
            return self._pine()
        bare = self.kind == "bare"
        paths, radii, tips = self._branches(4 if bare else 2)
        y = paths[..., 1]
        wood = g.tubes(paths, np.maximum(radii, .006), self.rgb(self.bark), 6, sway=np.clip(y - .6, 0, 3) ** 1.5 * .03)
        if bare:
            return wood
        return g.Geo.join([wood, self._leaves(tips)])

    def _leaves(self, tips):
        """Clumps of leaves: lumpy balls, lighter on top."""
        rng = np.random.default_rng(self.seed + 2)
        at = np.concatenate([tips, tips.mean(0) + rng.normal(0, .3, (9, 3)) * [1, .6, 1] + [0, .12, 0]])
        size = rng.uniform(.24, .42, len(at))
        ball = g.sphere(detail=14)
        p = ball.pos
        parts = []
        rgb = self.rgb(self.leaf)
        lo, hi = at[:, 1].min() - .3, at[:, 1].max() + .4
        for i, (q, s) in enumerate(zip(at, size, strict=True)):
            lump = 1 + .20 * noise(p[:, 0] * 4 + i, p[:, 1] * 4 + p[:, 2] * 3, i) + .12 * noise(
                p[:, 0] * 9 + p[:, 2] * 8, p[:, 1] * 9, i + 3)
            pos = p * lump[:, None] * s * [1.1, .82, 1.1] + q
            k = np.clip((pos[:, 1] - lo) / (hi - lo), 0, 1) * .75 + .25 * (p[:, 1] * .5 + .5)
            c = mix(rgb * [.32, .42, .55], rgb * [1.25, 1.2, 1.0], k + .18 * noise(p[:, 0] * 11, p[:, 1] * 11 + i, 5))
            parts.append(g.Geo.make(pos, g.unit(p * .8 + (q - at.mean(0)) * .8 / s * .25), c, ball.idx,
                                    sway=np.clip(pos[:, 1] - .6, 0, 3) * .035, phase=i * .7))
        return g.Geo.join(parts)

    def _pine(self):
        rgb = self.rgb(self.leaf)
        parts = [g.lathe([(.09, 0), (.05, .8), (.01, 2.3)], self.rgb(self.bark), 8)]
        a = np.linspace(0, 2 * np.pi, 41)
        for i in range(8):
            y, r = .42 + i * .25, .66 * (1 - i / 9.2)
            rag = 1 + .18 * np.sin(a * 10 + i * 2) + .08 * np.sin(a * 23 + i)
            ring = np.stack([np.outer(np.sin(a) * rag, [r, r * .5, .01]),
                             np.array([y - .10, y + .15, y + .46]) - .06 * np.outer(rag - 1, [3, 1, 0]),
                             np.outer(np.cos(a) * rag, [r, r * .5, .01])], -1)
            c = mix(rgb * .5, rgb * 1.3, np.broadcast_to([1.0, .45, .15], ring.shape[:2]))
            parts.append(g.surface(ring, c, sway=y * .012))
        return g.Geo.join(parts)


class Rain(Thing):
    options: ClassVar[dict] = {"amount": 0.6, "color": "#9fc3ff", "slant": 0.18, "area": (9, 6, 9)}
    common: ClassVar[dict] = {**Thing.common, "birth": "fade", "over": 1.0}

    def ready(self):
        self.p = self.rng.uniform(0, 1, (int(1800 * self.amount), 4))

    def dots(self, t):
        w, h, d = self.area
        speed = 6.5 + 2.5 * self.p[:, 3]
        y = h - (self.p[:, 1] * h + t * speed) % h
        x = (self.p[:, 0] - .5) * w - (h - y) * self.slant
        z = (self.p[:, 2] - .4) * d
        return g.Dots(np.column_stack([x, y, z]), .0045, self.rgb(self.color) * (.25 + .5 * self.p[:, 3:4]),
                      stretch=(-.22 * self.slant, -.22, 0))


class Snow(Thing):
    options: ClassVar[dict] = {"amount": 0.5, "color": "white", "area": (9, 5, 8)}
    common: ClassVar[dict] = {**Thing.common, "birth": "fade", "over": 1.5}

    def ready(self):
        self.p = self.rng.uniform(0, 1, (int(1400 * self.amount), 4))

    def dots(self, t):
        w, h, d = self.area
        y = h - (self.p[:, 1] * h + t * (.4 + .4 * self.p[:, 3])) % h
        x = (self.p[:, 0] - .5) * w + .25 * np.sin(t * .8 + self.p[:, 3] * 40)
        z = (self.p[:, 2] - .4) * d + .2 * np.cos(t * .6 + self.p[:, 0] * 40)
        return g.Dots(np.column_stack([x, y, z]), .012 + .014 * self.p[:, 3], self.rgb(self.color) * .9, solid=.8)


class Petals(Thing):
    """Loose petals or leaves carried by the wind."""
    options: ClassVar[dict] = {"amount": 0.4, "color": "pink", "area": (8, 3.4, 5), "speed": 1.0}
    common: ClassVar[dict] = {**Thing.common, "birth": "fade", "over": 1.5}
    soft = .9
    shadow = False
    outline = 0.0

    def ready(self):
        self.p = self.rng.uniform(0, 1, (int(220 * self.amount), 6))

    def shape(self, t):
        p, (w, h, d), s = self.p, self.area, self.speed
        x = ((p[:, 0] + t * (.055 + .05 * p[:, 3]) * s) % 1 - .5) * w
        y = h * ((p[:, 1] - t * (.03 + .03 * p[:, 4]) * s) % 1) + .18 * np.sin(t * 1.4 + p[:, 5] * 30)
        z = (p[:, 2] - .5) * d + .2 * np.sin(t * 1.1 + p[:, 3] * 30)
        a, b = t * (2 + 3 * p[:, 4]) + p[:, 0] * 20, t * (1.5 + 2 * p[:, 5]) + p[:, 1] * 20
        u = np.stack([np.cos(a), np.sin(a) * np.sin(b), np.sin(a) * np.cos(b)], -1)
        v = np.stack([-np.sin(a) * .4, np.cos(b), -np.sin(b)], -1)
        size = (.032 + .03 * p[:, 3])[:, None] * np.sin(np.pi * np.clip((x / w + .5), 0, 1))[:, None] ** .3
        c = np.stack([x, y, z], -1)
        sheet = np.stack([np.stack([c - u * size, c - v * size * .5], 1), np.stack([c + v * size * .5, c + u * size], 1)], 1)
        return g.surface(sheet, self.rgb(self.color), glow=.25)


class Lightning(Thing):
    """Strikes at the given seconds, lighting up the clouds and the land."""
    options: ClassVar[dict] = {"strikes": (1.0, 5.0), "color": "#c9d4ff", "far": 13.0, "wide": 5.0, "power": 1.0}
    common: ClassVar[dict] = {**Thing.common, "birth": "none"}
    shadow = False
    outline = 0.0

    def ready(self):
        self.bolts = [self._bolt(np.random.default_rng(self.seed * 31 + i)) for i in range(len(self.strikes))]

    def _bolt(self, rng):
        x = rng.uniform(.25, .8) * self.wide * rng.choice([-1, 1])
        top, end = np.array([x + rng.uniform(-1, 1), 7.5, -self.far]), np.array([x, .2, -self.far])
        paths = []

        def strike(a, b, rough, level):
            pts = np.array([a, b])
            for _ in range(5):
                mid = (pts[1:] + pts[:-1]) / 2 + rng.normal(0, 1, (len(pts) - 1, 3)) * [rough, rough * .35, 0]
                pts = np.insert(pts, np.arange(1, len(pts)), mid, 0)
                rough *= .52
            paths.append((pts, .045 / (1 + level * 1.3)))
            if level < 2:
                for _ in range(4 - level * 2):
                    i = int(rng.integers(5, 24))
                    down = pts[i] + np.array([rng.uniform(-1.9, 1.9), -rng.uniform(.8, 2.2), 0]) / (1 + level * .6)
                    strike(pts[i], down, .22, level + 1)
        strike(top, end, .55, 0)
        r = np.array([k for _, k in paths])[:, None] * np.linspace(1, .55, 33)[None]
        # Points run from the top down, so a bolt can grow towards the ground.
        return np.array([p for p, _ in paths], "f4"), r, top[1]

    def _now(self, t):
        """(which strike, seconds since it hit, brightness). At most two flashes per strike."""
        t += self.start
        for i, s in enumerate(self.strikes):
            d = t - s
            if 0 <= d < 1.1:
                return i, d, (np.exp(-d * 9) + .75 * np.exp(-((d - .30) / .07) ** 2) + .16 * np.exp(-d * 3)) * self.power
        return None, 0, 0.0

    def shape(self, t):
        i, d, k = self._now(t)
        if i is None or k < .06 or d > .5:
            return None
        paths, r, top = self.bolts[i]
        bolt = g.tubes(paths, r, self.rgb(self.color), 4, glow=9 * min(k + .15, 1))
        reach = top - (top + .5) * ease_out(d / .07)
        bolt.idx = bolt.idx.reshape(-1, 3)[bolt.pos[bolt.idx.reshape(-1, 3), 1].min(1) >= reach].reshape(-1)
        return bolt if len(bolt.idx) else None

    def effects(self, t):
        i, _, k = self._now(t)
        if i is None:
            return {}
        x = self.bolts[i][0][0, 10]
        return {"sky_flash": float(k) * .55, "sky_at": tuple(x)}


class Bats(Thing):
    """A swarm that bursts out from one place and circles away."""
    options: ClassVar[dict] = {"count": 14, "color": "#17131f"}
    common: ClassVar[dict] = {**Thing.common, "birth": "none"}
    shadow = False
    soft = 0.0

    def ready(self):
        self.p = self.rng.uniform(0, 1, (self.count, 6))

    def shape(self, t):
        p = self.p
        age = np.clip(t - p[:, 0] * 1.0, 0, 99)
        a = p[:, 1] * 6.283 + age * (.9 + .7 * p[:, 2])
        r = 2.6 * ease_out(age / 3.5, 2) * (.5 + .8 * p[:, 3])
        at = np.stack([np.sin(a) * r * 1.3, age * (.35 + .4 * p[:, 4]) + .2 * np.sin(age * 3 + p[:, 5] * 9),
                       np.cos(a) * r * .7], -1)
        ahead = np.stack([np.cos(a), 0 * a, -np.sin(a)], -1)
        side = np.stack([np.sin(a), 0 * a, np.cos(a)], -1)
        flap = np.sin(t * 17 + p[:, 5] * 20)[:, None]
        s = (.10 + .05 * p[:, 3])[:, None] * np.minimum(age * 3, 1)[:, None]
        up = np.array([0, 1, 0])
        row = [at - side * s * 2.1 + up * flap * s * 1.1, at - side * s + up * (flap * .5 + .35) * s, at + ahead * s * .5,
               at + side * s + up * (flap * .5 + .35) * s, at + side * s * 2.1 + up * flap * s * 1.1]
        back = [row[0] - ahead * s * .5, row[1] - ahead * s * 1.0, at - ahead * s * .7, row[3] - ahead * s * 1.0,
                row[4] - ahead * s * .5]
        return g.surface(np.stack([np.stack(row, 1), np.stack(back, 1)], 1), self.rgb(self.color))


class Fireflies(Thing):
    """Small lights that wander and blink."""
    options: ClassVar[dict] = {"count": 40, "color": "#d8ff7a", "area": (5, 1.6, 3)}
    common: ClassVar[dict] = {**Thing.common, "birth": "fade", "over": 2.0}

    def ready(self):
        self.p = self.rng.uniform(0, 1, (self.count, 5))

    def dots(self, t):
        p, (w, h, d) = self.p, self.area
        x = (p[:, 0] - .5) * w + .35 * np.sin(t * (.4 + p[:, 3] * .5) + p[:, 1] * 30)
        y = .12 + p[:, 1] * h + .18 * np.sin(t * (.5 + p[:, 4] * .6) + p[:, 2] * 30)
        z = (p[:, 2] - .5) * d + .35 * np.cos(t * (.3 + p[:, 4] * .5) + p[:, 0] * 30)
        k = np.clip(np.sin(t * (1 + p[:, 3]) + p[:, 4] * 20), 0, 1) ** 1.5
        return g.Dots(np.column_stack([x, y, z]), .022, self.rgb(self.color) * (2.2 * k[:, None]))


class Smoke(Thing):
    """Soft puffs that rise and spread."""
    options: ClassVar[dict] = {"color": "#b9bccb", "tall": 1.6, "wide": 0.5, "wind": 0.35}
    common: ClassVar[dict] = {**Thing.common, "birth": "fade", "over": 1.5}

    def ready(self):
        self.p = self.rng.uniform(0, 1, (46, 4))

    def dots(self, t):
        p = self.p
        k = (p[:, 0] + t * (.13 + .03 * p[:, 1])) % 1
        x = k ** 1.4 * self.wind * 2 + np.sin(k * 5 + p[:, 2] * 6 + t * .6) * self.wide * .3 * k
        z = np.cos(k * 4 + p[:, 3] * 6) * self.wide * .3 * k
        fade = np.sin(np.pi * np.clip(k, 0, 1) ** .6)
        return g.Dots(np.column_stack([x, k * self.tall, z]), (.05 + .26 * k * self.wide * 2),
                      self.rgb(self.color) * (.55 * fade[:, None]), solid=float(.35 * between(t, 0, 1)))
