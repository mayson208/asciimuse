"""Flowers that grow, bud and open petal by petal."""
from typing import ClassVar

import numpy as np

from ..engine import geo as g
from ..engine.colors import mix
from ..engine.geo import between, ease, ease_out
from ..script.thing import Mistake, Thing, closest

GOLDEN = np.radians(137.508)

# petals: how many. long, wide: petal size from the middle layer to the outer one. shut, open: how far a
# petal leans out, in degrees, inner to outer. curl: extra bend at the tip. cup: hollow across. ruffle: waves.
KINDS = {
    "rose": {"petals": 34, "long": (.62, 1.0), "wide": (.34, .62), "shut": (-6, 4), "open": (-4, 58),
             "curl": (0, 62), "cup": .62, "ruffle": .035, "base": (.03, .15), "drop": .26, "tip": 5.0},
    "peony": {"petals": 40, "long": (.55, 1.0), "wide": (.28, .56), "shut": (-10, 6), "open": (4, 72),
              "curl": (-14, 22), "cup": .5, "ruffle": .10, "base": (.03, .16), "drop": .22, "tip": 4.0},
    "tulip": {"petals": 6, "long": (1.12, 1.2), "wide": (.44, .48), "shut": (15, 18), "open": (22, 31),
              "curl": (-46, -30), "cup": .75, "ruffle": .012, "base": (.05, .08), "drop": .03, "tip": 2.2},
    "mum": {"petals": 80, "long": (.34, 1.08), "wide": (.055, .115), "shut": (-8, 6), "open": (6, 104),
            "curl": (-60, -34), "cup": .5, "ruffle": .0, "base": (.02, .12), "drop": .30, "tip": 5.0},
    "daisy": {"petals": 21, "long": (.82, .88), "wide": (.115, .13), "shut": (4, 8), "open": (74, 84),
              "curl": (12, 20), "cup": .28, "ruffle": .01, "base": (.2, .23), "drop": .02, "tip": 5.0},
}
SIZE = {"mum": .30, "rose": .27, "peony": .24, "tulip": .27, "daisy": .22}
GREEN = "#4faa55"


def frames(axis):
    """Side and depth directions for each upward direction."""
    a = g.unit(np.asarray(axis, "f4"))
    ref = np.where(np.abs(a[..., 1:2]) > .98, np.array([1, 0, 0], "f4"), np.array([0, 1, 0], "f4"))
    x = g.unit(np.cross(ref, a))
    return x, a, np.cross(x, a)


def petal_colors(q, u, v, odd, main, deep, light, apart=0.0):
    """These never change while a flower opens, so they are worked out once."""
    many = (*odd.shape, len(u), len(v))
    # Deep in the throat, light at the rim, and the heart richer than the outside.
    # Only the tips show between other petals, so the change of colour happens there.
    tip = np.clip(u[:, None] + np.abs(v) ** 5 * .16, 0, 1)
    inner = (q * .45 + .55)[..., None, None] * (1 + odd[..., None, None] * .3)
    col = mix(np.asarray(deep)[:, None, None, None], np.asarray(main)[:, None, None, None],
              np.broadcast_to(ease((tip - .38) / .5) * inner, many))
    col = mix(col, np.asarray(light)[:, None, None, None],
              np.broadcast_to(ease((tip - .80) / .2) * .85 * inner, many))
    # Neighbours in turn lighter and darker, and dark along the sides, so that single petals can be told apart.
    turn = 1 - apart * (np.arange(odd.shape[1]) % 3 / 2)[None, :, None, None, None] * .5
    rim = 1 - apart * (np.abs(v) ** 3 * .65)[:, None]
    return (col * turn * rim).reshape(-1, len(u), len(v), 3)


def petals(kept, kind, at, axis, size, bloom, main, deep, light, turn, nu=11, nv=7, sway=0.0, phase=0.0,
           apart=0.0):
    """Every petal of many flowers of one kind. bloom is 0 (bud) to 1 (open) for each flower."""
    k = KINDS[kind]
    n, f = k["petals"], len(at)
    q = np.linspace(0, 1, n, dtype="f4")[None]                               # 0 inner, 1 outer
    ring = np.asarray(bloom, "f4")[:, None]
    # Outer petals open first, the heart last.
    b = ease(ring * 1.7 - (1 - q) * .7)
    seed = np.arange(f)[:, None] * 7.3 + np.arange(n)[None] * 1.7
    odd = np.sin(seed * 12.9898) * .5                                        # small differences between petals

    def by(name, x=q):
        lo, hi = k[name]
        return lo + (hi - lo) * x
    az = np.arange(n)[None] * GOLDEN + np.asarray(turn, "f4")[:, None] + odd * .25
    lean = np.radians(by("shut") + (by("open") - by("shut")) * b + odd * 7 * b)
    curl = np.radians(by("curl") * b)
    u = np.linspace(0, 1, nu, dtype="f4")
    v = np.sin(np.linspace(-1, 1, nv, dtype="f4") * np.pi / 2)
    ang = lean[..., None] + curl[..., None] * u ** 1.8
    step = by("long")[..., None] * (1 + odd[..., None] * .1) / (nu - 1) * (.55 + .45 * ease_out(ring, 2))[..., None]
    r = by("base")[..., None] + np.cumsum(np.sin(ang) * step, -1) - np.sin(ang) * step
    y = np.cumsum(np.cos(ang) * step, -1) - np.cos(ang) * step - k["drop"] * q[..., None] * b[..., None]
    wide = by("wide")[..., None] * (.3 + .7 * np.sqrt(np.sin(np.clip(u * 1.9, 0, np.pi / 2)))) * np.sqrt(
        np.clip(1 - u ** k["tip"], .004, 1)) * (.62 + .38 * b[..., None])
    # Across the petal: sideways, and hollowed towards the middle of the flower.
    s = wide[..., None] * v
    hollow = k["cup"] * wide[..., None] * v ** 2 * (1.5 - .75 * b[..., None, None])
    wave = k["ruffle"] * np.sin(v * 7 + seed[..., None, None] * 3) * (u ** 2)[:, None] * (.3 + .7 * b[..., None, None])
    rr = r[..., None] - np.cos(ang)[..., None] * (hollow + wave)
    yy = y[..., None] + np.sin(ang)[..., None] * (hollow + wave)
    ca, sa = np.cos(az)[..., None, None], np.sin(az)[..., None, None]
    local = np.stack([rr * ca - s * sa, yy, rr * sa + s * ca], -1)
    x, a, z = frames(axis)
    basis = np.stack([x, a, z], 1)[:, None, None]                            # flower, petal, u, 3 x 3
    world = (local @ basis) * np.asarray(size, "f4")[:, None, None, None, None] + np.asarray(at, "f4")[
        :, None, None, None]
    if "col" not in kept:
        kept["col"] = petal_colors(q, u, v, odd, main, deep, light, apart)
    col = kept["col"]
    return g.surface(world.reshape(-1, nu, nv, 3), col, sway=sway,
                     phase=np.repeat(np.broadcast_to(phase, (f,)), n)[:, None, None])


def hearts(at, axis, size, bloom, rgb):
    """The round yellow middle of a daisy."""
    ball = g.sphere(rgb, 12).scale(.27, .16, .27)
    parts = []
    for p, a, s, b in zip(at, axis, size, bloom, strict=True):
        x, y, z = frames(a[None])
        m = np.concatenate([x, y, z])
        k = s * (.5 + .5 * b)
        parts.append(g.Geo(ball.pos @ m * k + p + y[0] * .05 * k, ball.nrm @ m, ball.col, ball.fx, ball.idx))
    return g.Geo.join(parts)


def leaves(at, out, up, long, wide, grown, col, phase=0.0, bend=1.1, nu=9, nv=5):
    """Pointed leaves that bend outwards, folded along the middle."""
    n = len(at)
    u, v = np.linspace(0, 1, nu, dtype="f4"), np.linspace(-1, 1, nv, dtype="f4")
    k = np.asarray(grown, "f4")[:, None]
    ang = np.radians(16) + bend * u ** 1.3 * k
    step = np.asarray(long, "f4")[:, None] * k / (nu - 1)
    r, y = np.cumsum(np.sin(ang) * step, -1), np.cumsum(np.cos(ang) * step, -1)
    w = np.asarray(wide, "f4")[:, None] * k * np.clip(np.sin(np.pi * u ** .75), 0, 1) ** .9
    out, up = g.unit(np.asarray(out, "f4")), g.unit(np.asarray(up, "f4"))
    side = g.unit(np.cross(up, out))
    p = (np.asarray(at)[:, None, None] + out[:, None, None] * r[..., None, None] + up[:, None, None] * y[
        ..., None, None] + side[:, None, None] * (w[..., None] * v)[..., None]
        + up[:, None, None] * (np.abs(v) * w[..., None] * .45)[..., None])
    vein = (1 - .45 * np.exp(-(v * 5) ** 2))[None, None, :, None]
    shade = (.62 + .5 * u)[None, :, None, None]
    c = np.broadcast_to(np.asarray(col, "f4").reshape(-1, 1, 1, 3) * vein * shade, (n, nu, nv, 3))
    return g.surface(p, c, glow=.14, sway=(u ** 2)[None, :, None] * .05, phase=np.broadcast_to(phase, (n,))[:, None, None])


def along(path, k):
    """Paths cut short at k (0 to 1), with the same number of points."""
    n = path.shape[1]
    x = np.linspace(0, 1, n, dtype="f4")[None] * np.clip(k, .001, 1)[:, None] * (n - 1)
    i = np.minimum(x.astype(int), n - 2)
    f = (x - i)[..., None]
    row = np.arange(len(path))[:, None]
    return path[row, i] * (1 - f) + path[row, i + 1] * f


class Bouquet(Thing):
    """A tied bunch, 2 tall. bloom is when the buds begin to open, and when the last one is open."""
    options: ClassVar[dict] = {"stems": 14, "color": "pink", "flowers": "mixed", "bloom": (2, 6), "ribbon": "crimson",
                               "filler": 1.0}
    own_birth = True
    soft = .3
    shine = .12
    outline = 1.0
    inner = False

    def ready(self):
        kinds = {"mixed": ["rose", "peony", "tulip", "daisy"]}
        for k in ("rose", "peony", "tulip", "daisy"):
            kinds[k] = kinds[{"peony": "peonies", "daisy": "daisies"}.get(k, k + "s")] = [k]
        if self.flowers not in kinds:
            raise Mistake(f"Bouquet has no flowers called '{self.flowers}'.{closest(self.flowers, list(kinds))}"
                          f" Choose from: {', '.join(kinds)}.")
        n, rng = int(np.clip(self.stems, 1, 30)), self.rng
        # Heads sit on a dome: the first in the middle, the others spiral out.
        i = np.arange(n)
        ring = np.sqrt((i + .35) / n) if n > 1 else np.zeros(1)
        az = i * GOLDEN + .6
        spread = min(.26 + .04 * n, .88)
        x, z = ring * np.sin(az) * spread, ring * np.cos(az) * spread * .85
        y = 1.74 - .50 * ring ** 2 + rng.uniform(-.05, .05, n)
        self.heads = np.column_stack([x, y, z]).astype("f4")
        tie = np.array([0, .62, 0], "f4")
        self.axis = g.unit((self.heads - tie) * [1.25, 1, 1.25] + [0, .1, .12]).astype("f4")
        foot = np.column_stack([-x * .42, np.full(n, .02) + rng.uniform(0, .07, n), -z * .42])
        s = np.linspace(0, 1, 22)[None, :, None]
        low = foot[:, None] + (tie - foot)[:, None] * (s / .36)
        a, c = tie + (self.heads - tie) * [.22, .45, .22], self.heads
        w = np.clip((s - .36) / .64, 0, 1)
        high = tie * (1 - w) ** 2 + 2 * a[:, None] * w * (1 - w) + c[:, None] * w ** 2
        self.paths = np.where(s < .36, low, high).astype("f4")
        names = kinds[self.flowers]
        self.kind = np.array([names[0]] + [names[j % len(names)] for j in range(1, n)])
        self.scale = np.array([SIZE[k] for k in self.kind]) * rng.uniform(.92, 1.1, n) * (1.15 if n < 5 else 1)
        self.late = np.concatenate([[.12], rng.uniform(0, .5, n - 1)])
        self.turn0 = rng.uniform(0, 6.28, n)
        self.phase = rng.uniform(0, 6.28, n)
        main = self.rgb(self.color)
        hues = {"rose": main, "peony": mix(main, self.rgb("#ffcdb8"), .7), "tulip": mix(main, self.rgb("violet"), .55),
                "daisy": self.rgb("#fff6ea")}
        self.main = np.array([hues[k] * rng.uniform(.88, 1.1) for k in self.kind], "f4")
        # Flowers of one kind take turns between deeper, plain and paler, so neighbours do not melt into one.
        turn = np.array([(self.kind[:i] == k).sum() % 3 for i, k in enumerate(self.kind)])
        for i in np.nonzero((turn > 0) & (self.kind != "daisy"))[0]:
            self.main[i] = mix(self.main[i], main * [.95, .45, .60], .75) if turn[i] == 1 else mix(self.main[i], self.rgb("#ffd9a8"), .45)
        self.kept = {}
        self.leafy = rng.uniform(-.4, .4, (3 * n, 3)).astype("f4")

    def _times(self, t):
        a, b = (v - self.start for v in self.bloom)
        grow = ease_out(between(t, 0, max(a, .3)) * 1.0, 1.7)
        span = max(b - a, .1)
        return grow, ease(between(t, a + self.late * span * .7, a + (.55 + self.late * .9) * span))

    def pose(self, t):
        return "open" if t > max(self.bloom[1] - self.start, .3) + .1 else None

    def shape(self, t):
        grow, bloom = self._times(t)
        n = len(self.heads)
        up = np.clip(grow * 1.12 - self.late * .2, 0, 1)
        tip = along(self.paths, up)
        green = self.rgb(GREEN)
        stem_col = mix(green * .55, green * 1.1, np.linspace(0, 1, 22))[None].repeat(n, 0)
        sway = np.linspace(0, 1, 22)[None] ** 3 * .04
        parts = [g.tubes(tip, .021, stem_col, 6, glow=.25, sway=np.broadcast_to(sway, (n, 22)))]
        head = tip[:, -1]
        axis = g.unit(self.axis * up[:, None] + np.array([0, 1, 0]) * (1 - up[:, None]))
        bud = ease(between(up, .45, 1.0))
        size = self.scale * (.10 + .90 * (bud * .62 + bloom * .38)) * np.clip(bud * 8, 0, 1)
        gold = self.rgb("#ffb52e")
        for kind in dict.fromkeys(self.kind):
            m = self.kind == kind
            main = self.main[m]
            deep = main * np.array([.42, .07, .17]) if kind != "daisy" else main * .72
            parts.append(petals(self.kept.setdefault(kind, {}), kind, head[m] - axis[m] * size[m, None] * .25, axis[m], size[m], bloom[m], main, deep,
                                mix(main, self.rgb("cream"), .5), self.turn0[m], nu=8, nv=5, sway=.04, phase=self.phase[m]))
            if kind == "daisy":
                parts.append(hearts(head[m] - axis[m] * size[m, None] * .25, axis[m], size[m], bloom[m], gold))
        parts += [self._cups(head, axis, size), self._greens(up, tip), self._ribbon(grow)]
        return g.Geo.join(parts)

    def _cups(self, head, axis, size):
        """Green sepals that hold each bud."""
        n = len(head)
        az = np.tile(np.arange(5) * 1.2566, n)
        x, _, z = frames(np.repeat(axis, 5, 0))
        out = x * np.cos(az)[:, None] + z * np.sin(az)[:, None]
        s = np.repeat(size * (self.kind != "daisy"), 5)
        return leaves(np.repeat(head - axis * size[:, None] * .3, 5, 0), out, np.repeat(axis, 5, 0), s * .42, s * .13,
                      np.ones(5 * n), self.rgb(GREEN) * .9, nu=6, bend=2.6)

    def _greens(self, up, tip):
        """Leaves on the stems, and a collar of larger ones under the flowers."""
        n = len(up)
        parts = []
        for j, place in enumerate((.60, .76)):
            row = self.paths[:, int(place * 21)]
            out = row * [1, 0, 1] + self.leafy[j * n:(j + 1) * n] * [1, 0, 1] + [0, 0, .01]
            grown = ease(between(up, place, place + .3))
            parts.append(leaves(row, out, np.tile([0, 1, 0], (n, 1)), np.full(n, .5 - j * .12), np.full(n, .085), grown,
                                self.rgb(GREEN), self.phase))
        m = 13
        az = np.arange(m) * 2 * np.pi / m + .2
        out = np.column_stack([np.sin(az), np.zeros(m), np.cos(az)])
        grown = ease(between(up.max(), .45 + .1 * np.sin(az * 3), .95))
        green = mix(self.rgb(GREEN), self.rgb("#1f6b52"), (np.sin(az * 5) * .5 + .5))
        parts.append(leaves(out * .05 + [0, .72, 0], out, np.tile([0, 1, 0], (m, 1)), .92 + .12 * np.sin(az * 4),
                            np.full(m, .13), grown, green, az, bend=.85))
        return g.Geo.join(parts)

    def _ribbon(self, grow):
        if not self.ribbon:
            return None
        k = float(ease(between(grow, .35, .8)))
        if k <= 0:
            return None
        rgb = self.rgb(self.ribbon)
        band = g.lathe([(.075, -.075), (.092, -.05), (.082, 0), (.092, .05), (.075, .075)], rgb, 20).scale(1, k, 1).move(
            y=.62)
        u, v = np.linspace(0, 1, 26, dtype="f4"), np.linspace(-1, 1, 4, dtype="f4")
        sheets = []
        for side in (-1, 1):
            a = u * 2 * np.pi                                               # a loop of the bow
            x = side * (1 - np.cos(a)) * .125 * k
            y = np.sin(a) * .075 * k + np.abs(x) * .22
            sheets.append(np.stack([np.stack([x, y + .0 * x, np.full_like(x, .10) + np.sin(a / 2) * .03 + 0 * x], -1)
                                    + np.array([0, w * .026 * k, w * .03 * k]) for w in v], 1))
            x = side * (.02 + u * .15 + .025 * np.sin(u * 7)) * k             # a tail
            y = -u * .44 * k
            z = .11 + .04 * np.sin(u * 6 + side)
            sheets.append(np.stack([np.stack([x + w * .032 * k, y + w * side * .012, z + 0 * x], -1) for w in v], 1))
        bow = np.stack(sheets) + np.array([0, .62, 0])
        knot = g.sphere(rgb, 10).scale(.042 * k).move(0, .62, .125)
        return g.Geo.join([band, knot, g.surface(bow, rgb * 1.05, glow=.6, sway=0.01)]).turn(y=22 - self.turn)      # the bow faces the viewer

    def dots(self, t):
        """Baby's breath: clouds of tiny white flowers between the big ones."""
        if self.filler <= 0:
            return None
        if not hasattr(self, "_mist"):
            rng = np.random.default_rng(self.seed + 5)
            n = int(170 * self.filler)
            az, r = rng.uniform(0, 6.283, n), np.sqrt(rng.uniform(.25, 1, n)) * (np.abs(self.heads[:, 0]).max() + .22)
            clump = np.round(az * 2.2) / 2.2
            az = clump + (az - clump) * .55
            y = 1.82 - .50 * (r / r.max()) ** 2 + rng.uniform(-.14, .12, n)
            self._mist = np.column_stack([r * np.sin(az), y, r * np.cos(az) * .85]).astype("f4")
            self._when = rng.uniform(0, 1, n)
        _, bloom = self._times(t)
        k = ease(between(bloom.mean() * 1.3, self._when * .7, self._when * .7 + .3))
        return g.Dots(self._mist, .021 * k, self.rgb("#fff3f8") * (.9 * k[:, None]), solid=1.0)

    def span(self):
        return 0.0, 2.1


class Flower(Thing):
    """One large flower on a stem with leaves, 2.7 tall. kind is mum, rose, peony, tulip or daisy."""
    options: ClassVar[dict] = {"kind": "mum", "color": "#1f6bff", "tips": "#a9d4ff", "heart": "#ffc13a", "leaf": "#e8a23a",
                               "stem": "#2fa866", "bloom": (1.0, 4.5), "wide": 1.0}
    own_birth = True
    soft = .12
    shine = .10

    def ready(self):
        if self.kind not in KINDS:
            raise Mistake(f"Flower has no kind '{self.kind}'.{closest(self.kind, list(KINDS))} Choose from: {', '.join(KINDS)}.")
        self.kept = {}

    def pose(self, t):
        return "open" if t > self.bloom[1] - self.start + .1 else None

    def span(self):
        return 0.0, 2.7

    def shape(self, t):
        a, b = (v - self.start for v in self.bloom)
        grow, bloom = float(ease_out(between(t, 0, a + .4), 1.6)), float(ease(between(t, a, b)))
        u = np.linspace(0, 1, 26) * max(grow, .02)
        path = np.column_stack([.10 * np.sin(u * 2.6), u * 1.9, .05 * np.sin(u * 4)]).astype("f4")
        parts = [g.tubes(path[None], np.full((1, 26), .032), self.rgb(self.stem), 7, glow=.2, sway=(u ** 2 * .05)[None])]
        at = np.array([.12, .28, .42, .56])
        az = np.array([.25, 3.0, .55, 3.5])
        root = np.column_stack([.10 * np.sin(at * 2.6), at * 1.9, .05 * np.sin(at * 4)])
        out = np.column_stack([np.cos(az), np.zeros(4), np.sin(az) * .6])
        parts.append(leaves(root, out, np.tile([0, .62, .78], (4, 1)), np.array([1.05, 1.1, .95, .6]), np.array([.24, .26, .22, .14]),
                            ease(between(grow, at, at + .35)), self.rgb(self.leaf), az, bend=1.55))
        size = np.array([.78 * self.wide * (.12 + .88 * bloom) * float(between(grow, .5, 1)) + 1e-3])
        main, tips = self.rgb(self.color)[None], self.rgb(self.tips)[None]
        axis = g.unit(np.array([[.10, .55, .83]], "f4")) if self.kind != "tulip" else np.array([[0, 1, 0]], "f4")
        head = path[-1:] + axis * .02
        parts.append(petals(self.kept, self.kind, head, axis, size, np.array([bloom]), main * 1.25, main * .10, tips,
                            np.zeros(1), nu=9, nv=7, sway=.02, apart=1.0))
        if self.kind in ("mum", "daisy"):
            n = 60
            i = np.arange(n) + .5
            r, a = np.sqrt(i / n) * .20 * size[0], i * GOLDEN
            x, up, z = frames(axis)
            seeds = head + x * (np.cos(a) * r)[:, None] + z * (np.sin(a) * r)[:, None] + up * (.30 * size[0] - r[:, None] * .5)
            parts.append(g.copies(g.sphere(self.rgb(self.heart), 7), seeds, .030 * size[0] / .8 * bloom + 1e-4, glow=np.full(n, .35)))
        return g.Geo.join(parts)


class Pollen(Thing):
    """Slow specks of light that rise and drift."""
    options: ClassVar[dict] = {"color": "gold", "amount": 0.4, "area": (3.0, 2.6, 2.2)}
    common: ClassVar[dict] = {**Thing.common, "birth": "fade", "over": 2.0}

    def ready(self):
        n = int(260 * self.amount)
        self.p, self.q = self.rng.uniform(0, 1, (n, 3)), self.rng.uniform(0, 6.28, (n, 2))

    def dots(self, t):
        w, h, d = self.area
        y = (self.p[:, 1] + t * (.03 + .04 * self.p[:, 0])) % 1
        x = (self.p[:, 0] - .5) * w + .16 * np.sin(t * .7 + self.q[:, 0])
        z = (self.p[:, 2] - .5) * d + .16 * np.cos(t * .5 + self.q[:, 1])
        k = np.sin(np.pi * y) * (.55 + .45 * np.sin(t * 2.2 + self.q[:, 1] * 3))
        return g.Dots(np.column_stack([x, y * h, z]), .009 + .012 * self.p[:, 2], self.rgb(self.color) * k[:, None] * 1.4)
