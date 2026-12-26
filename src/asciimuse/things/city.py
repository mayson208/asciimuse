"""A neon city street that builds itself, and the cars that fly through it."""
from typing import ClassVar

import numpy as np

from ..engine import geo as g
from ..engine.geo import between, ease, ease_out
from ..script.thing import Thing
from .basic import word_blocks

NEON = ("#ff3db8", "#33e6ff", "#a45bff", "#ff7a3d", "#4dffb0", "#ff4d6a")


def quads(corner, across, up, normal, rgb, glow):
    """Many flat rectangles at once: a corner, and the two sides that leave it."""
    p = np.stack([corner, corner + across, corner + across + up, corner + up], 1)
    n = len(p)
    idx = (np.arange(n)[:, None] * 4 + np.array([0, 1, 2, 0, 2, 3])).reshape(-1)
    return g.Geo.make(p, np.repeat(normal, 4, 0), np.repeat(rgb, 4, 0), idx, glow=np.repeat(glow, 4))


class City(Thing):
    """Towers on both sides of a street that runs away from the viewer. They rise one after another."""
    options: ClassVar[dict] = {"blocks": 11, "street": 3.4, "tall": 11.0, "signs": ("CODE", "RAMEN", "HOTEL", "24H",
                               "ARCADE", "PYTHON", "BAR", "SUSHI", "MOTEL"), "colors": NEON, "lit": 0.5}
    common: ClassVar[dict] = {**Thing.common, "over": 3.4}
    own_birth = True
    shine = .4
    shadow = False
    outline = .45                # only the near towers get lines: far ones would be a thicket
    inner = False
    marks = "built"

    def ready(self):
        self.neon = [self.rgb(c) for c in self.colors]
        self.parts, self.owner, self.towers = [], [], []
        rng, half, sign = self.rng, self.street / 2, 0
        for side in (-1, 1):
            z = 5.0
            for i in range(int(self.blocks)):
                deep, wide = rng.uniform(2.6, 4.4), rng.uniform(2.2, 3.4)
                tall = self.tall * rng.uniform(.45, 1.15) * (1 + .02 * i)
                x = side * (half + wide / 2)
                self._tower(x, z - deep / 2, wide, tall, deep, side)
                if i and (i + (side > 0)) % 2 == 0 or i == 1:
                    self._sign(side * half, z - .25, str(self.signs[sign % len(self.signs)]), side, sign)
                    sign += 1
                # A taller tower behind, so the street has depth.
                self._tower(side * (half + wide + 2.0), z - deep / 2, 2.8, tall * rng.uniform(1.2, 1.7), deep * .9, side,
                            True)
                z -= deep + rng.uniform(.15, .7)
        # Curb lights and lane marks show where the wet street is.
        for side in (-1, 1):
            self.towers.append(4.0)
            self._keep(g.boxes((side * half * .97, .02, -18), (.05, .03, 50), self.neon[1 if side < 0 else 0], glow=1.6))
        lane = -np.arange(26) * 1.8 + 6
        self._keep(g.boxes(np.column_stack([0 * lane, 0 * lane + .01, lane]), (.07, .015, .8), self.rgb("#ffe0a0"), glow=.9))
        self.all = g.Geo.join(self.parts)
        self.of = np.concatenate([np.full(len(p.pos), o) for p, o in zip(self.parts, self.owner, strict=True)])
        self.high, self.bright = self.all.pos[:, 1].copy(), self.all.fx[:, 0].copy()
        far = np.array([max(5 - z, 0) for z in self.towers])
        self.when = .15 + far / 45 * self.over * .55 + rng.uniform(0, .25, len(far))
        self.on = self.when[self.of] + .55 + rng.uniform(0, 1.0, len(self.of) // 4 + 1).repeat(4)[:len(self.of)]

    def _keep(self, geo):
        self.parts.append(geo)
        self.owner.append(len(self.towers) - 1)

    def _tower(self, x, z, w, h, d, side, back=False):
        rng = self.rng
        self.towers.append(z)
        base = self.rgb("#1a1a38") * rng.uniform(.6, 1.4) + self.neon[int(rng.integers(len(self.neon)))] * .015
        step = h * rng.uniform(.62, .8)
        size = [((x, step / 2, z), (w, step, d)), ((x + side * w * .1, (step + h) / 2, z), (w * .72, h - step, d * .72))]
        self._keep(g.boxes([c for c, _ in size], [s for _, s in size], base))
        tint = self.rgb(rng.choice(["#ffc27a", "#8fd0ff", "#ff9ed8", "#ffe2b0"]))
        for (cx, cy, cz), (sw, sh, sd) in size:
            self._windows(cx - side * (sw / 2 + .012), cy - sh / 2, cz, sd, sh, side, tint, back)
            self._windows(cx, cy - sh / 2, cz + sd / 2 + .012, sw, sh, 0, tint, back)
        c = self.neon[int(rng.integers(len(self.neon)))]
        if rng.uniform() < .6:                                                # a light strip up the corner
            self._keep(g.boxes((x - side * w / 2, step / 2, z + d / 2), (.05, step, .05), c, glow=1.8))
        if rng.uniform() < .6:
            self._keep(g.boxes((x, step + .03, z), (w + .06, .06, d + .06), c, glow=1.5))
        if back or rng.uniform() < .5:                                        # a mast with a red light
            self._keep(g.boxes((x, h + .5, z), (.03, 1.0, .03), base * 1.5))
            self._keep(g.sphere(self.rgb("red"), 6, glow=5).scale(.055).move(x, h + 1.0, z))

    def _windows(self, x, y, z, wide, tall, side, tint, back):
        rng = self.rng
        across, up = (.30, .40) if not back else (.36, .50)
        nx, ny = int((wide - .2) / across), int((tall - .3) / up)
        if nx < 1 or ny < 1:
            return
        i, j = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
        # Whole floors tend to be lit together.
        floor = rng.uniform(-.25, .25, ny)
        on = rng.uniform(0, 1, i.shape) < self.lit * (.75 if back else 1) + floor
        i, j = i[on], j[on]
        n = len(i)
        if not n:
            return
        a = (i - (nx - 1) / 2) * across - .10
        b = y + .25 + j * up
        z0 = np.zeros(n)
        if side:
            corner, along, normal = np.stack([z0 + x, b, z + a], 1), [0, 0, .20], [-side, 0, 0]
        else:
            corner, along, normal = np.stack([x + a, b, z0 + z], 1), [.20, 0, 0], [0, 0, 1]
        k = rng.uniform(.35, 1.2, n)
        rgb = np.where(rng.uniform(0, 1, (n, 1)) < .82, tint, self.neon[int(rng.integers(len(self.neon)))])
        self._keep(quads(corner, np.tile(along, (n, 1)), np.tile([0, .22, 0], (n, 1)), np.tile(normal, (n, 1)),
                         rgb * k[:, None] * .8, k * .55))

    def _sign(self, x, z, word, side, i):
        """An upright sign that sticks out over the street."""
        rgb, other = self.neon[i % len(self.neon)], self.neon[(i + 1) % len(self.neon)]
        size = .44
        tall = len(word) * size * 1.18 + .2
        low = 1.7 + (i * 1.3) % 2.6
        cx = x - side * .42
        self._keep(g.boxes((cx, low + tall / 2, z), (.62, tall, .10), self.rgb("#0c0a1c")))
        rim = [((cx, low, z), (.66, .035, .13)), ((cx, low + tall, z), (.66, .035, .13)),
               ((cx - .32, low + tall / 2, z), (.035, tall, .13)), ((cx + .32, low + tall / 2, z), (.035, tall, .13))]
        self._keep(g.boxes([c for c, _ in rim], [s for _, s in rim], other, glow=2.4))
        for j, ch in enumerate(word):
            if ch == " ":
                continue
            b, rows = word_blocks(ch)
            n = len(b)
            at = np.column_stack([b[:, 0] * size + cx, b[:, 1] * size + low + tall - .12 - (j + .92) * size * 1.18,
                                  np.full(n, z + .07)])
            self._keep(g.boxes(at, np.column_stack([b[:, 2] * size, np.full(n, size * 1.05 / rows), np.full(n, .04)]),
                               rgb, glow=3.2))

    def pose(self, t):
        return None if t < self.over + 1.6 and self.birth == "grow" else "built"

    def shape(self, t):
        if self.pose(t):
            t = 99
        up = ease_out(between(t, self.when, self.when + self.over * .42), 4)
        self.all.pos[:, 1] = self.high * up[self.of]
        self.all.fx[:, 0] = self.bright * ease(between(t, self.on, self.on + .25))
        return self.all

    def lights(self, t):
        k = float(between(t, 1.2, 2.6))
        return [((s * .9, 2.6, z), self.neon[i % len(self.neon)] * 2.2 * k, 4.5)
                for i, (s, z) in enumerate(((-1, 1.5), (1, -3), (-1, -8), (1, -13), (-1, -19)))]


class Cars(Thing):
    """Streams of flying cars, coming and going at different heights."""
    options: ClassVar[dict] = {"count": 26, "speed": 1.0, "length": 46.0, "street": 3.4}
    common: ClassVar[dict] = {**Thing.common, "birth": "none"}
    shadow = False
    shine = .8

    def ready(self):
        rng, n = self.rng, int(self.count)
        self.way = np.where(np.arange(n) % 2 == 0, 1, -1)                     # 1 comes towards the viewer
        lane = rng.integers(0, 3, n)
        half = self.street / 2
        self.x = -self.way * (half * .30 + rng.uniform(0, half * .32, n))
        self.y = 1.0 + lane * 1.45 + rng.uniform(-.2, .2, n) + (self.way > 0) * .6
        self.z = rng.uniform(0, 1, n)
        self.v = rng.uniform(4.6, 6.6, n) * self.speed
        paint = [self.rgb(c) for c in ("#2a2d55", "#5a1f4a", "#1d4a5c", "#3b3b46", "#6a2a22")]
        self.tint = np.array([paint[int(i)] for i in rng.integers(0, len(paint), n)])
        self.body, self.lamps = self._model()

    def _model(self):
        """One car, pointing towards +z, about 1 long."""
        w = np.ones(3)
        body = g.Geo.join([
            g.prism([(-.50, .02), (.50, .0), (.52, .07), (.30, .14), (-.46, .16)], .40, w).turn(y=-90),
            g.prism([(-.32, .14), (.16, .13), (.02, .25), (-.24, .26)], .32, w * .25).turn(y=-90),
            g.boxes([(-.21, .02, .26), (.21, .02, .26), (-.21, .02, -.30), (.21, .02, -.30)], (.09, .07, .20), w * .4)])
        front, back, under = self.rgb("#e8f6ff"), self.rgb("#ff2a3a"), self.rgb("#37e0ff")
        lamps = g.Geo.join([
            g.boxes([(-.13, .06, .52), (.13, .06, .52)], (.10, .035, .02), front, glow=7),
            g.boxes((0, .11, -.50), (.36, .035, .02), back, glow=6),
            g.boxes((0, -.02, 0), (.24, .012, .66), under, glow=2.5)])
        return body, lamps

    def _where(self, t):
        z = (self.z + self.way * t * self.v / self.length) % 1 * self.length - self.length + 9
        y = self.y + .06 * np.sin(t * 2 + self.z * 40)
        # The live camera travels back through the street as traffic keeps coming.
        lane = self.x - self.way * .65 if self.scene.live else self.x
        return np.column_stack([lane + .08 * np.sin(t * .9 + self.z * 30), y, z])

    def shape(self, t):
        at, turn = self._where(t), np.where(self.way > 0, 0, 180)
        k = ease(between(t, .2 + self.z, 1.2 + self.z))
        return g.Geo.join([g.copies(self.body, at, .85 * np.maximum(k, 1e-3), turn, self.tint),
                           g.copies(self.lamps, at, .85 * np.maximum(k, 1e-3), turn)])

    def dots(self, t):
        """Light that trails behind each car."""
        at, k = self._where(t), float(between(t, .8, 2))
        back = at - np.column_stack([0 * self.x, -.09 + 0 * self.x, self.way * .45])
        red, blue = self.rgb("#ff2a44"), self.rgb("#6fdcff")
        steps = np.arange(9)[None, :, None] * .15
        trail = (back[:, None] - np.stack([0 * self.x, 0 * self.x, self.way], 1)[:, None] * steps).reshape(-1, 3)
        fade = (np.linspace(1, 0, 9) ** 1.6)[None, :, None] * np.where(self.way > 0, .35, 1)[:, None, None]
        rgb = np.where(self.way[:, None, None] > 0, blue, red) * fade * .9 * k
        nose = at + np.column_stack([0 * self.x, .05 + 0 * self.x, self.way * .5])
        beam = np.where(self.way[:, None] > 0, 1.6, .0) * self.rgb("#cfeaff") * k
        return [g.Dots(trail, np.tile(.075 * (1 - .06 * np.arange(9)), len(at)), rgb.reshape(-1, 3)),
                g.Dots(nose, .15, beam)]
