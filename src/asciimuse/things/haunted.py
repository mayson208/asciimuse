"""An old crooked house, and the graveyard in front of it."""
from typing import ClassVar

import numpy as np

from ..engine import geo as g
from ..engine.geo import between, noise
from ..script.thing import Thing


class Parts:
    """Collects boxes and other shapes into one."""

    def __init__(self):
        self.box, self.more = [], []

    def add(self, x, y, z, w, h, d, rgb, glow=0.0, turn=0.0):
        """A box standing on height y."""
        self.box.append((x, y + h / 2, z, w, h, d, *rgb, glow, turn))

    def join(self):
        parts = list(self.more)
        if self.box:
            b = np.array(self.box, "f4")
            parts.append(g.boxes(b[:, :3], b[:, 3:6], b[:, 6:9], b[:, 10], glow=b[:, 9]))
        return g.Geo.join(parts)


def gable(wide, tall, deep, rgb, over=.12, thick=.07):
    """A steep roof with its ridge running from front to back, sitting at height 0."""
    w, parts = wide / 2 + over, []
    drop = over * tall / (wide / 2)
    for s in (-1, 1):
        a, b = np.array([s * w, -drop]), np.array([0, tall])
        out = g.unit(np.array([s * (b[1] - a[1]), w])) * thick
        q = [a, b, b + [0, thick * 1.6], a + out]
        parts.append(g.prism(q if s < 0 else q[::-1], deep + over * 2, rgb))
    return g.Geo.join(parts)


class HauntedHouse(Thing):
    """A crooked old mansion, about 3.6 tall. Its windows light up one by one from second `wake`."""
    options: ClassVar[dict] = {"color": "#77708f", "roof": "#3c3654", "window": "#ffb13d", "wake": 2.0, "crooked": 1.0}
    common: ClassVar[dict] = {**Thing.common, "birth": "none"}
    shine = .05
    outline = 1.0
    marks = "built"

    def ready(self):
        self.windows = []
        house, panes = self._build()
        self.count = len(house.pos)
        self.pane_of = np.concatenate([np.full(len(p.pos), i) for i, p in enumerate(panes)])
        self.all = g.Geo.join([house, *panes])
        self._bend(self.all)
        rng = self.rng
        order = rng.permutation(len(panes))
        self.when = self.wake + order * .28 + rng.uniform(0, .15, len(panes))
        self.quiver = rng.uniform(0, 50, len(panes))

    def _bend(self, geo):
        p, k = geo.pos, self.crooked
        p[:, 0] += k * (.055 * np.sin(p[:, 1] * 1.5 + .4) + .03 * np.maximum(p[:, 1] - 1.8, 0) ** 2 * np.sign(p[:, 0] + .01))
        p[:, 1] += k * .035 * np.sin(p[:, 0] * 2.1 + p[:, 2])

    def _build(self):
        wall, roof = self.rgb(self.color), self.rgb(self.roof)
        trim, dark, glass = wall * 1.75, wall * .28, self.rgb(self.window)
        k, panes = Parts(), []

        def block(x, z, w, h, d, y=0.0):
            k.add(x, y, z, w, h, d, wall)
            for i in range(1, int(h / .13)):                                # boards
                k.add(x, y + i * .13, z, w + .018, .022, d + .018, wall * .55)
            for sx in (-1, 1):
                k.add(x + sx * w / 2, y, z + d / 2, .07, h, .07, trim)
            k.add(x, y + h - .05, z, w + .12, .07, d + .12, trim)

        def window(x, y, z, w=.24, h=.42, arch=True):
            pane = [g.boxes((x, y + h / 2, z + .012), (w, h, .02), glass)]
            if arch:
                a = np.linspace(0, np.pi, 9)
                pane.append(g.prism(np.column_stack([np.cos(a) * w / 2, np.sin(a) * w * .55]), .02, glass).move(
                    x, y + h, z + .012))
            panes.append(g.Geo.join(pane))
            for sx in (-1, 0, 1):
                k.add(x + sx * (w / 2 + .012 * abs(sx)), y, z + .02, .022 if sx == 0 else .035, h, .04, dark if sx == 0 else trim)
            k.add(x, y + h * .52, z + .02, w, .022, .04, dark)
            k.add(x, y - .05, z + .03, w + .14, .045, .09, trim)
            if not arch:
                k.add(x, y + h, z + .03, w + .14, .05, .08, trim)

        # The main house, a wing on the right, and a tower on the left.
        block(0.15, 0, 1.7, 1.75, 1.5)
        block(1.25, -.1, .95, 1.15, 1.2)
        block(-.98, .38, .78, 2.65, .78)
        k.more += [gable(1.7, 1.25, 1.5, roof).move(.15, 1.75, 0), gable(.95, .75, 1.2, roof).move(1.25, 1.15, -.1)]
        for x, y, z, w, h, d in ((.15, 1.75, 0, 1.7, 1.25, 1.44), (1.25, 1.15, -.1, .95, .75, 1.14)):
            k.more.append(g.prism([(-w / 2, 0), (w / 2, 0), (0, h)], d, wall * .92).move(x, y, z))
        spire = g.lathe([(.66, -.06), (.50, .12), (.30, .72), (.10, 1.25), (.004, 1.72)], roof, 4).turn(y=45)
        spire.nrm = g.unit(spire.nrm)
        k.more += [spire.move(-.98, 2.65, .38), g.sphere(trim, 8).scale(.045).move(-.98, 4.32, .38)]
        k.add(-.98, 4.30, .38, .018, .38, .018, trim)
        k.add(-.98, 4.52, .38, .20, .022, .018, trim)
        k.add(.72, 2.05, -.25, .24, 1.15, .24, wall * .8)                     # chimney
        k.add(.72, 3.15, -.25, .32, .08, .32, trim)
        # Porch, door and steps.
        k.add(.22, 0, 1.0, 1.35, .16, .62, wall * .7)
        for i in range(3):
            k.add(.22, 0, 1.38 + i * .1, .62, .13 - i * .042, .12, wall * .8)
        for x in (-.40, -.06, .50, .84):
            k.add(x, .16, 1.25, .05, .72, .05, trim)
        k.add(.22, .88, 1.0, 1.52, .06, .75, roof * 1.5)
        k.add(.22, .94, .95, 1.36, .06, .6, roof)
        for x in (-.40, .84):
            for i in range(5):
                k.add(x + (.08 + i * .055) * (1 if x < 0 else -1), .16, 1.25, .014, .24, .014, trim)
            k.add(x + .2 * (1 if x < 0 else -1), .38, 1.25, .34, .028, .03, trim)
        k.add(.22, .16, .765, .34, .62, .03, dark)
        for y in (.22, .50):
            for x in (.145, .295):
                k.add(x, y, .785, .10, .20, .012, wall * .5)
        k.add(.22, .78, .77, .42, .05, .05, trim)
        k.more.append(g.sphere(self.rgb("gold"), 6).scale(.018).move(.345, .44, .80))
        # Windows. The tower has the tallest ones.
        for x, y in ((-.22, 1.08), (.22, 1.08), (.66, 1.08)):
            window(x, y, .75)
        window(.15, 1.98, .72, .26, .34)
        for y in (.45, 1.15, 1.90):
            window(-.98, y, .77, .27, .42)
        window(1.25, .42, .5, .30, .40, False)
        window(1.25, 1.24, .47, .18, .20)
        for x in (-.26, .70):
            window(x, .30, .75, .22, .36, False)
        # Two boards nailed over a window.
        k.more.append(g.boxes((0, 0, 0), (.42, .06, .02), wall * .9).turn(z=24).move(1.25, .62, .56))
        k.more.append(g.boxes((0, 0, 0), (.42, .06, .02), wall * .75).turn(z=-17).move(1.25, .58, .57))
        return k.join(), panes

    def _power(self, t):
        """How bright each window is. Old lamps stutter before they catch."""
        d = t + self.start - self.when
        on = between(d, 0, .5)
        stutter = np.where((d > 0) & (d < .6), noise(d * 9, self.quiver, 2) > -.1, True)
        return on * stutter * (.82 + .22 * noise(t * 5, self.quiver, 4))

    def shape(self, t):
        k = self._power(t)[self.pane_of]
        self.all.fx[self.count:, 0] = 2.6 * k
        if not hasattr(self, "pane_col"):
            self.pane_col = self.all.col[self.count:].copy()
        self.all.col[self.count:] = self.pane_col * (.05 + .95 * k[:, None])
        return self.all

    def lights(self, t):
        k = self._power(t)
        rgb = self.rgb(self.window)
        return [((.2, 1.0, 1.7), rgb * float(k.mean()) * 1.3, 2.6), ((-1.0, 1.2, 1.6), rgb * float(k[4:7].mean()) * .9, 2.2)]


class Graves(Thing):
    """Crooked tombstones and an iron fence."""
    options: ClassVar[dict] = {"count": 9, "color": "#7d7b90", "fence": True, "spread": 3.0}
    common: ClassVar[dict] = {**Thing.common, "birth": "none"}
    still = True
    shine = 0.0
    marks = "built"

    def shape(self, t):
        rng = np.random.default_rng(self.seed)
        parts, stone = [], self.rgb(self.color)
        a = np.linspace(0, np.pi, 11)
        round_top = [(-.13, 0), (.13, 0), *zip(np.cos(a) * .13, .30 + np.sin(a) * .13, strict=True)]
        for i in range(self.count):
            side = -1 if i % 2 else 1
            x, z = side * rng.uniform(.95, self.spread), 1.7 + rng.uniform(0, 1.9)
            rgb = stone * rng.uniform(.7, 1.1)
            if i % 4 == 2:
                s = g.Geo.join([g.boxes((0, .24, 0), (.07, .48, .06), rgb), g.boxes((0, .33, 0), (.28, .07, .06), rgb)])
            else:
                s = g.Geo.join([g.prism(round_top, .08, rgb), g.boxes((0, .02, 0), (.36, .06, .18), rgb * .8)])
            parts.append(s.scale(rng.uniform(.8, 1.25)).turn(rng.uniform(-9, 9), rng.uniform(-22, 22),
                                                            rng.uniform(-11, 11)).move(x, 0, z))
        if self.fence:
            iron = np.array([.030, .028, .045])
            xs = np.concatenate([np.arange(.75, 4.6, .15), -np.arange(.75, 4.6, .15)])
            n = len(xs)
            tall = .52 + .04 * np.sin(np.arange(n) * 9)
            parts.append(g.boxes(np.column_stack([xs, tall / 2, np.full(n, 3.9)]),
                                 np.column_stack([np.full(n, .024), tall, np.full(n, .024)]), iron))
            parts.append(g.copies(g.cone(iron, 4).scale(.032, .09, .032), np.column_stack([xs, tall, np.full(n, 3.9)])))
            for s in (-1, 1):
                for y in (.12, .42):
                    parts.append(g.boxes((s * 2.65, y, 3.9), (3.9, .025, .025), iron))
                parts += [g.boxes((s * .66, .42, 3.9), (.17, .84, .17), stone * .6),
                          g.sphere(stone * .7, 9).scale(.10).move(s * .66, .94, 3.9)]
        return g.Geo.join(parts)
