"""A spider lily over black water, whose reflection is another flower."""
from typing import ClassVar

import numpy as np

from ..engine import geo as g
from ..engine.colors import mix
from ..engine.geo import between, ease, ease_out
from ..script.thing import Thing
from .flowers import frames, leaves

FLORETS, PETALS, THREADS = 6, 6, 6


class SpiderLily(Thing):
    """A spider lily that stands in black water at y = 0, 1.8 tall, with its twin below.

    bloom: when it begins to open, and when it is open. twin: the colour of the reflection, or None for no water.
    wakes: when the first drop of light falls, and when the twin is open. words: what the long threads say.
    """
    options: ClassVar[dict] = {"color": "#ff2418", "tips": "#ffc23a", "stem": "#3ddc6a", "bloom": (1.6, 4.2),
                               "twin": "#2f8dff", "twin_tips": "#e6fbff", "wakes": (4.6, 8.2),
                               "words": "we will meet again on the other shore "}
    own_birth = True
    soft = .25
    shine = .12
    outline = 0.0                # the petals are narrow: solid colour shows them better than lines
    edge = .35
    tall = 1.00                  # where the stem ends

    def ready(self):
        rng = self.rng
        n = FLORETS
        az = np.arange(n) * 2 * np.pi / n + .35 + rng.uniform(-.12, .12, n)
        lift = np.array([.10, .50, .24, .42, .02, .36]) + rng.uniform(-.05, .05, n)
        self.out = g.unit(np.column_stack([np.cos(az), lift, np.sin(az)])).astype("f4")
        self.late = rng.uniform(0, .13, n)
        # Threads fan out of each small flower, then all bend up like the ribs of a bowl.
        m = n * THREADS
        self.fan = (np.tile((np.arange(THREADS) - 2.5) / 2.5, n) + rng.uniform(-.10, .10, m)).astype("f4")
        self.rise = rng.uniform(.55, 1.0, m)
        self.long = rng.uniform(.98, 1.25, m)
        k = 30
        self.drop_from = rng.permutation(m)[:k]
        self.drop_at = np.sort(rng.uniform(0, 1, k)) ** .9
        self.kept = None

    def pose(self, t):
        return None

    def span(self):
        return -2.0, 2.0

    # --- one flower, standing up ------------------------------------------------------------
    def _times(self, t):
        a, b = (v - self.start for v in self.bloom)
        c, d = (v - self.start for v in self.wakes)
        grow = float(ease_out(between(t, 0, a + .3), 1.7))
        return grow, between(t, a, b), between(t, c + (d - c) * .38, d)

    def _axes(self, grow, open_):
        """Where each small flower sits, and which way it points. In the bud they all point up."""
        k = ease(np.clip(open_ * 1.5 - self.late, 0, 1))[:, None]
        axis = g.unit(self.out * (.10 + .90 * k) + np.array([0, 1, 0]) * (1 - k) * .9)
        top = np.array([0, self.tall * max(grow, .02), 0])
        return top + axis * (.05 + .11 * k), axis.astype("f4"), k[:, 0]

    def _solid(self, grow, open_, main, tips, stem):
        u = np.linspace(0, 1, 24) * max(grow, .02)
        path = np.column_stack([np.zeros(24), u * self.tall, np.zeros(24)])
        parts = [g.tubes(path[None], np.full((1, 24), .024), mix(stem * .6, stem * 1.15, np.linspace(0, 1, 24))[None], 7, glow=.25)]
        size = float(ease(between(grow, .35, .95)))
        if size <= 0:
            return parts[0]
        base, axis, k = self._axes(grow, open_)
        top = path[-1:].repeat(FLORETS, 0)
        parts.append(g.tubes(np.stack([top, (top + base) / 2, base], 1), .014 * size, stem * .9, 5, glow=.2))
        # Six narrow petals for each small flower. They roll back until they almost touch the stem.
        nu, nv = 13, 5
        u, v = np.linspace(0, 1, nu, dtype="f4"), np.linspace(-1, 1, nv, dtype="f4")
        turn = np.arange(PETALS) * np.pi / 3
        x, a, z = frames(axis)
        side = x[:, None] * np.cos(turn)[None, :, None] + z[:, None] * np.sin(turn)[None, :, None]          # floret, petal, 3
        across = np.cross(np.broadcast_to(a[:, None], side.shape), side)
        kk = k[:, None, None]
        ang = np.radians(4 + kk * (30 + 150 * u ** 1.6) + 5 * kk * np.sin(turn * 2 + 1)[None, :, None])     # floret, petal, u
        step = (.20 + .56 * kk) * size / (nu - 1)
        r, y = (np.cumsum(f(ang) * step, -1) - f(ang) * step for f in (np.sin, np.cos))
        wide = (.026 + .022 * kk) * size * np.sin(np.pi * np.clip(u * .90 + .08, 0, 1)) ** .6
        wave = np.sin(u * 17 + turn[None, :, None] * 5)[..., None] * v * .016 * kk[..., None] * size         # crinkled edges
        p = (base[:, None, None, None] + side[:, :, None, None] * (r[..., None] + .006)[..., None]
             + a[:, None, None, None] * (y[..., None] + wave)[..., None]
             + across[:, :, None, None] * (wide[..., None] * v)[..., None])
        bright = np.clip(.34 + 1.25 * u, 0, 1.45)[:, None, None] * (1 - .45 * np.abs(v) ** 2)[None, :, None]
        shade = 1 - .32 * (np.arange(PETALS) % 3)[:, None, None, None]
        col = mix(main * .9, tips, (ease((u - .72) / .28) * .55)[:, None]) * bright * shade
        parts.append(g.surface(p.reshape(-1, nu, nv, 3), np.broadcast_to(col, p.shape).reshape(-1, nu, nv, 3), glow=.16))
        # Two dry leaflets hold the bud.
        parts.append(leaves(top[:2] - [0, .02, 0], np.array([[1, 0, .3], [-1, 0, -.2]]), np.array([[0, 1, 0]] * 2),
                            np.full(2, .20 * size), np.full(2, .035), np.ones(2), stem * .8, bend=1.9))
        return g.Geo.join(parts)

    def _threads(self, grow, open_, u):
        """Points along every thread: (threads, len(u), 3)."""
        base, axis, k = self._axes(grow, open_)
        f = np.repeat(np.arange(FLORETS), THREADS)
        k = ease(np.clip(k * 1.25 - .12, 0, 1))[f][:, None, None]
        a = axis[f]
        side = g.unit(np.cross(a, np.array([0, 1, 0])))
        s = (u if u.ndim == 2 else u[None])[..., None]
        flat = a[:, None] * (s * self.long[:, None, None] * (1.0 - .10 * s))
        up = np.array([0, 1, 0]) * (s ** 2.5 * self.rise[:, None, None] * .60)
        fan = side[:, None] * (self.fan[:, None, None] * (.10 * s + .38 * s ** 1.4))
        return base[f][:, None] + (flat + up + fan) * (.12 + .88 * k)

    # --- moving: air above the water, waves below --------------------------------------------
    def _air(self, p, t):
        h = np.clip(p[..., 1], 0, None)
        q = np.array(p, "f4")
        q[..., 0] += (.035 * np.sin(t * .85) + .012 * np.sin(t * 1.9 + p[..., 1] * 2)) * h ** 1.6
        q[..., 2] += .03 * np.sin(t * .63 + 1) * h ** 1.6
        return q

    def _under(self, p, t):
        """The same place in the water: upside down and never quite still."""
        q = self._air(p, t - .35)
        q[..., 0] += .022 * np.sin(q[..., 1] * 8 + t * 2.1) * np.clip(q[..., 1] * 1.5, 0, 1)
        q[..., 1] *= -1
        return q

    def shape(self, t):
        grow, open_, woken = self._times(t)
        red = self._solid(grow, open_, self.rgb(self.color), self.rgb(self.tips), self.rgb(self.stem))
        red.pos = self._air(red.pos, t).astype("f4")
        if not self.twin:
            return red
        # Asleep, the twin is only a dim shape. It gets its light together with its flowers.
        wake = .30 + .70 * float(ease(woken * 1.6))
        blue = self.rgb(self.twin)
        ghost = self._solid(grow, woken, blue * wake, self.rgb(self.twin_tips) * wake, mix(blue, self.rgb("#38ffe0"), .35) * .75 * wake)
        ghost.pos, ghost.nrm = self._under(ghost.pos, t).astype("f4"), ghost.nrm * np.array([1, -1, 1], "f4")
        ghost.nrm[:, 1] = np.abs(ghost.nrm[:, 1])                  # lit by the flower above it
        return g.Geo.join([red, ghost])

    # --- letters that lie along the threads, on the water, and fall ----------------------------
    def loose(self, t):
        grow, open_, woken = self._times(t)
        wide = self.scene.cell[0] / 6
        gold = self.rgb(self.tips)
        out = [self._written(t, grow, open_, wide, self.rgb(self.color), gold, self._air)]
        if self.twin:
            out += [self._written(t, grow, woken, wide, self.rgb(self.twin), self.rgb(self.twin_tips), self._under),
                    self._water(t, wide), *self._drops(t, wide)]
        return [v for v in out if v is not None]

    def _written(self, t, grow, open_, wide, main, tips, place):
        k = float(ease(open_ * 1.6))
        if k <= .02:
            return None
        n = max(int(44 / wide), 8)
        u = np.linspace(.04, 1, n)
        p, q = place(self._threads(grow, open_, u), t), place(self._threads(grow, open_, u + .01), t)
        many = len(p)
        text = np.frombuffer((self.words * (many * n // len(self.words) + 2)).encode(), "u1") - 32
        # Read from left to right, whichever way the thread goes on the screen.
        eye, target, _, _ = self.scene.camera.view(t + self.start)
        away = g.unit(target - eye)
        seen = (p * self.size + np.asarray(self.at) - eye) @ np.column_stack([[-away[2], 0, away[0]], away])
        left = np.median(np.diff(seen[..., 0] / seen[..., 1], axis=1), axis=1) < 0
        order = np.where(left[:, None], n - 1 - np.arange(n), np.arange(n))
        text = text[(order + np.arange(many)[:, None] * 11) % len(self.words)].astype(int)
        # A pulse of light runs outwards now and then.
        pulse = np.exp(-(((t * .55 + np.arange(many)[:, None] * .137) % 1.6 - u[None]) / .10) ** 2)
        light = (.55 + .55 * u[None] + .8 * pulse) * k
        col = mix(main * 1.05, tips, np.broadcast_to(u ** 2.6 * .75, (many, n))) * light[..., None]
        size = np.full((many, n), .0235 * wide)
        text[:, -1], size[:, -1] = ord("@") - 32, .036 * max(wide, .7)                  # the pollen at the end
        col[:, -1] = tips * 1.5 * k
        return g.Loose(p.reshape(-1, 3), size.reshape(-1), col.reshape(-1, 3), text.reshape(-1), (q - p).reshape(-1, 3))

    def _fall(self, t):
        """How far each drop is: 0 at the thread, 1 at the water, 2 at the twin."""
        a, b = (v - self.start for v in self.wakes)
        return (t - a - self.drop_at * (b - a) * .75) / .85

    def _drops(self, t, wide):
        k = self._fall(t)
        m = (k > 0) & (k < 2)
        if not m.any():
            return []
        from_ = self._air(self._threads(1.0, 1.0, np.ones(1))[self.drop_from[m], 0], t)
        out = []
        for i in range(7):                                         # a bright head, and a tail that fades
            j = k[m] - i * .045
            y = np.where(j < 1, 1 - np.clip(j, 0, 1) ** 2, -(1 - np.clip(2 - j, 0, 1) ** 2))
            at = np.column_stack([from_[:, 0], from_[:, 1] * y, from_[:, 2]])
            col = np.where((j < 1)[:, None], self.rgb(self.tips), self.rgb(self.twin_tips)) * (1.6 * .62 ** i)
            out.append(g.Loose(at, (.034 if i == 0 else .022) * max(wide, .8), col, "o" if i == 0 else ":"))
        return out

    def _water(self, t, wide):
        """Rings on the water: slow ones from the stem, small ones where a drop goes through."""
        # Only three ripples can still be visible, however long the window has been open.
        last = int(np.ceil(t / 1.4))
        ages = (t - i * 1.4 for i in range(max(0, last - 3), last))
        rings = [(0.0, 0.0, a * .42, (1 - a / 4.2) * min(a * 2, 1) * .55) for a in ages if 0 < a < 4.2]
        age = (self._fall(t) - 1) * .85
        spots = self._threads(1.0, 1.0, np.ones(1))[self.drop_from, 0]
        rings += [(p[0], p[2], .03 + a * .34, (1 - a / 1.3) * 1.1) for p, a in zip(spots, age, strict=True) if 0 < a < 1.3]
        at, way, col = [], [], []
        main, blue = self.rgb(self.color), self.rgb(self.twin)
        for x, z, r, k in rings:
            n = max(int(2 * np.pi * r / (.044 * wide)), 6)
            a = np.arange(n) / n * 2 * np.pi
            at.append(np.column_stack([x + np.cos(a) * r, np.zeros(n), z + np.sin(a) * r]))
            way.append(np.column_stack([-np.sin(a), np.zeros(n), np.cos(a)]))
            broken = .45 + .55 * np.sin(a * 5 + r * 9) ** 2
            col.append(mix(blue, main, .25 + .25 * np.sin(a * 2 + t)) * (k * broken)[:, None])
        if not at:
            return None
        return g.Loose(np.concatenate(at), .024 * wide, np.concatenate(col), "~-~=", np.concatenate(way))
