"""A stage for a whole scene in space: things built once out of letters, and then lit, moved and looked at in every frame.

Two halves. Maker collects letters on the surfaces of things, once for each letter size. Stage is one moment: a camera, lamps, and what
turns those letters into a picture. Everything the script decides stays in the script: shapes, colours, light and time.

Measures: x runs to the right, y up, z towards you. With the usual camera you see about 5.6 across and 6 high where it looks at.
"""
import numpy as np

from .craft import (
    Kit,
    blend,
    bump,
    camera,
    chance,
    chosen_ones,
    codes,
    colour,
    dot,
    gust,
    project,
    smooth,
    turned,
    unit,
)
from .engine.card import Lazy, Stack, look
from .engine.geo import Loose
from .script.scene import Scene
from .script.touch import touch
from .things.letters import Letters, ink

LENS, AWAY = 4.6, 11.0
RAMP = codes(".:-=+*coaeS8%#@")
WHITE = np.array([1.0, 1.0, 1.0])


def paint_of(rgb):
    return colour(rgb) if isinstance(rgb, str) else rgb if isinstance(rgb, Lazy) else np.asarray(rgb, float)


# ---------------------------------------------------------------------------------------------------------------
# Building
# ---------------------------------------------------------------------------------------------------------------
class Maker(Kit):
    """The kit with everything a scene needs. More for each letter, besides what a Kit knows:
    born    the second at which it arrives: letter by letter, bright in its own colour
    thin    1 for sheets that are seen from both sides, such as petals, wings, flags and leaves
    shine   how much it gleams, 0 cloth to 1 chrome
    sway    how far the wind moves it
    group   a number, for things that move as one: see Stage.solid(groups=...)
    tag     any number of your own, to find these letters again in draw(): y["tag"]
    rim     how much of the light from behind it catches: 0 for a dark line or a flat dark surface that must stay dark
    """
    USUAL = {**Kit.USUAL, "born": 0.0, "thin": 0.0, "shine": 0.0, "sway": 0.0, "group": 0, "rim": 1.0, "tag": 0.0}  # noqa: RUF012

    def __init__(self, k, eye=(0, 2.0, AWAY), lens=LENS, **more):
        """k as draw() gets it. eye: about where the camera stands. Things far from it get larger letters, so that on the screen all are alike."""
        self.eye, self.fine, self.always = np.asarray(eye, float), .0144 * k / lens, {}
        super().__init__(self.fine * np.linalg.norm(self.eye), **more)

    def place(self, at=(0, 0, 0), turn=0.0, big=1.0):
        """Everything after this stands here, turned round the upright line, and this much bigger."""
        super().place(at, turn, big)
        self.size = self.fine * max(np.linalg.norm(self.eye - self.at), 1.5)
        return self

    def where(self, point):
        """Where a point of the thing that is being built stands in the scene, after place(). For the pivots of groups."""
        x, y, z = np.asarray(point, float) * self.big
        c, s = np.cos(self.turn), np.sin(self.turn)
        return np.array([x * c + z * s, y, z * c - x * s]) + self.at

    def set(self, **always):
        """What all letters get from now on, until the next set(): kit.set(born=2.0, group=1). Each set() starts from nothing."""
        self.always = always
        return self

    def _far(self, at):
        """The letter size for something built at this place: far away, larger ones, as after place()."""
        away = np.linalg.norm(self.where(at) - self.eye)
        return self.fine * away if away > 1.25 * np.linalg.norm(self.at - self.eye) else self.size

    def ball(self, at, r, rgb, paint=None, **given):
        """As in the Kit. A moon far away gets larger letters by itself."""
        usual, self.size = self.size, self._far(at)
        try:
            super().ball(at, r, rgb, paint=paint, **given)
        finally:
            self.size = usual

    def add(self, p, n, way, rgb, **given):
        given = {**self.always, **given}
        _whole(p)
        super().add(p, n, way, paint_of(rgb), **given)

    def surface(self, shape, rgb, paint=None, out="round", **given):
        """As in the Kit. Here u and v never leave 0 to 1, so roots and powers in a shape are safe."""
        def safe(u, v):
            p = shape(np.clip(u, 0, 1), np.clip(v, 0, 1))
            _whole(p)
            return p
        super().surface(safe, rgb, paint, out, **given)

    def lathe(self, points, rgb, paint=None, **given):
        """As in the Kit, but the points may lie as far apart as they like."""
        super().lathe(_even(points, self.size / self.big), rgb, paint=paint, **given)

    def pipe(self, points, r, rgb, r2=None, ends=True, **given):
        """As in the Kit, but the points may lie as far apart as they like. r(u): u is how far along, 0 to 1. ends: closed with a disc."""
        if callable(r2):                                                      # paint comes after the colour everywhere else
            r2, given["paint"] = None, r2
        q, s = _even(points, self.size / self.big), self.size / self.big
        super().pipe(q, r, rgb, r2, **given)
        thick = r if callable(r) else (lambda u: r + ((r if r2 is None else r2) - r) * u)
        for i, j, u in ((0, 1, 0.0), (-1, -2, 1.0)) if ends else ():
            wide = float(np.max(thick(np.array([u]))))
            if wide > s * .8:
                n = unit((q[i] - q[j])[None])[0]
                one = unit(np.cross(n, [0, 1.0, 0] if abs(n[1]) < .85 else [1.0, 0, 0])[None])[0]
                m = max(int(np.pi * (wide / s) ** 2), 3)
                far, a = wide * np.sqrt((np.arange(m) + .5) / m)[:, None], (np.arange(m) * 2.39996)[:, None]
                p = q[i] + far * (np.cos(a) * one + np.sin(a) * np.cross(n, one))
                if "paint" not in given:
                    self.add(p, n, one, rgb, **{"size": self.size * 1.1, **{k: v for k, v in given.items() if k in {**self.USUAL, **self.more}}})

    def plate(self, outline, thick, rgb, at=(0, 0, 0), turns=(), paint=None, edge=None, **given):
        """A flat thing with an outline: a guitar, a key, a star, a sign, a gear. outline: [(x, y), ...] once round; make it smooth with
        spline(). It faces you; turns as in turned(). paint(x, y, p, n) is asked for the two faces. edge: the colour of its side."""
        q, s, at = np.asarray(outline, float), self.size / self.big, np.asarray(at, float)
        low, high = q.min(0), q.max(0)
        y, x = (a.ravel() for a in np.meshgrid(np.arange(high[1] - s / 2, low[1], -s), np.arange(low[0] + s / 2, high[0], s), indexing="ij"))
        inside = _inside(x, y, q)
        x, y = x[inside], y[inside]
        for side in (1, -1):
            p = turned(np.column_stack([x, y, 0 * x + side * thick / 2]), *turns) + at
            n = turned(np.tile([0, 0, float(side)], (len(x), 1)), *turns)
            mine = {"rgb": rgb, "way": turned(np.tile([1.0, 0, 0], (len(x), 1)), *turns), "size": self.size * 1.06, **given}
            if paint is not None:
                mine |= paint(x, y, p, n)
                keep = chosen_ones(mine.pop("keep", None), len(p))
                if keep is not None:
                    mine = {name: a[keep] if np.ndim(a) and len(a) == len(p) else a for name, a in mine.items()}
                    p, n = p[keep], n[keep]
            self.add(p, n, mine.pop("way"), mine.pop("rgb"), **mine)
        round_ = _even(np.vstack([q, q[:1]]), s)
        a, b = round_[:-1], np.roll(round_[:-1], -1, 0)
        along = unit(np.column_stack([b - a, np.zeros(len(a))]) + 1e-12)
        out = np.column_stack([along[:, 1], -along[:, 0], 0 * along[:, 0]])
        out = out if _inside(*(a + out[:, :2] * -s * .3).T, q).mean() > .5 else -out
        for z in np.arange(max(int(thick / s), 1)) * s - (max(int(thick / s), 1) - 1) * s / 2:
            self.add(turned(np.column_stack([a, np.full(len(a), z)]), *turns) + at, turned(out, *turns), turned(along, *turns),
                     rgb if edge is None else edge, **{"size": self.size * 1.06, **given})

    def glass(self, p, n):
        """For things you look into, as the answer of a paint(): only the edge and a streak of light stay, and nothing is hidden behind them."""
        c, s = np.cos(self.turn), np.sin(self.turn)
        def there(q):
            return np.column_stack([q[:, 0] * c + q[:, 2] * s, q[:, 1], q[:, 2] * c - q[:, 0] * s])
        view, n = unit(self.eye - (there(p) * self.big + self.at)), there(n)
        see = np.abs((view * n).sum(1))
        streak = np.exp(-((n @ unit(np.array([[-.62, .30, .72]]))[0] - .985) / .012) ** 2)
        return {"keep": (see < .34) | (streak > .4), "hides": 0.0, "glow": .10 + .30 * smooth(.34, .05, see) + .5 * streak, "shine": .8}

    def body(self, parts, melt=.05, paint=None, tight=1.0, fur=0.0, comb=(-.4, -1, 0), **given):
        """Soft shapes that melt into each other like clay: animals, people, clouds, fruit. Each part is
        ("ball", middle, r, rgb) where r is a number or (x, y, z), or ("ball", middle, r, rgb, turns) with turns as in turned(),
        or ("bone", from, to, r at from, r at to, rgb). melt: how softly they run together.
        paint(p, n, who) may return light, rgb, sign, glow, shine, keep and so on; who is the number of the part each letter lies on.
        fur: how long its hairs are, .05 to .15; paint may return "fur" for each letter, 0 on a nose. comb: the way they lie."""
        s, found = self.size * tight / self.big, []
        parts = [(a[0], *(np.asarray(q, float) if i in (0, 1) else q for i, q in enumerate(a[1:]))) for a in parts]

        def each(p):
            out = []
            for kind, a, b, *rest in parts:
                if kind == "ball":
                    r = np.broadcast_to(b, 3)
                    q = p - a
                    for axis, angle in reversed(rest[1]) if len(rest) > 1 else ():
                        q = turned(q, (axis, -angle))
                    far = np.linalg.norm(q / r, axis=1) + 1e-9
                    out.append(far * (far - 1) / (np.linalg.norm(q / r ** 2, axis=1) + 1e-9))
                else:
                    way = b - a
                    h = np.clip((p - a) @ way / max(way @ way, 1e-9), 0, 1)
                    out.append(np.linalg.norm(p - a - h[:, None] * way, axis=1) - (rest[0] + (rest[1] - rest[0]) * h))
            return np.array(out)

        def skin(p):
            d = each(p)
            low = d.min(0)
            return low - melt * np.log(np.exp(-(d - low) / max(melt, 1e-4)).sum(0))

        def out_of(p):
            e = 2e-3
            return unit(np.column_stack([skin(p + e * w) - skin(p - e * w) for w in np.eye(3)]) + 1e-12)
        for i, (kind, a, b, *rest) in enumerate(parts):
            if kind == "ball":
                r = np.broadcast_to(b, 3).astype(float)
                p, way = _rows_round(r, s)
                for turn in rest[1] if len(rest) > 1 else ():
                    p, way = turned(p, turn), turned(way, turn)
                p = p + a
            else:
                p, way = _rows_along(a, b, rest[0], rest[1], s)
            for _ in range(4):                                               # onto the common skin
                p = p - out_of(p) * np.clip(skin(p), -s * 12, s * 12)[:, None]
            mine = (each(p).argmin(0) == i) & (np.abs(skin(p)) < s * .5)
            found.append((p[mine], way[mine], np.full(mine.sum(), i), np.tile(paint_of(rest[0] if kind == "ball" else rest[2]), (mine.sum(), 1))))
        p, way, who, rgb = (np.concatenate(q) for q in zip(*found, strict=True))
        n = out_of(p)
        way = unit(way - n * (way * n).sum(1)[:, None] + 1e-9)
        given = {"size": self.size * tight * 1.06, "rgb": rgb, "way": way, **given}
        if paint is not None:
            new = paint(p, n, who)
            keep = chosen_ones(new.pop("keep", None), len(p))
            given |= {name: paint_of(q) if name == "rgb" and isinstance(q, str) else q for name, q in new.items()}
            if keep is not None:
                given = {name: q[keep] if np.ndim(q) and len(q) == len(p) else q for name, q in given.items()}
                p, n = p[keep], n[keep]
        fur = given.pop("fur", fur)
        if np.any(fur):
            self._fur(p, n, fur, comb, dict(given))
            given["light"] = np.asarray(given.get("light", 1.0)) * .74                # down between the hairs it is darker
        self.add(p, n, given.pop("way"), given.pop("rgb"), **given)

    def _fur(self, p, n, long, comb, given):
        """Tufts on a surface: hairs that lean the way they are combed, stand off a little, and catch the light at their tips. long: one length or one for each letter."""
        long = long * np.ones(len(p))
        given.pop("way")
        rgb, light = np.broadcast_to(given.pop("rgb"), (len(p), 3)), given.pop("light", 1.0) * np.ones(len(p))
        lay = np.asarray(comb, float) / np.linalg.norm(comb)
        lay = lay - n * (n @ lay)[:, None]
        cell = np.floor(p / np.maximum(long * .55, .03)[:, None])                      # hairs of one tuft lean the same way
        a, b = chance(cell @ [1.0, 57.0, 113.0], 5.0), chance(cell @ [71.0, 1.0, 31.0], 6.0)
        lean = unit(lay + np.cross(n, lay) * ((a - .5) * 1.1)[:, None] + n * .38 + 1e-9)
        each = chance(p @ [913.0, 517.0, 299.0], 7.0)
        for h in (.35, .7, 1.0):
            on = (each < 1.05 - .62 * h) & (b * .8 + .35 > h * .75) & (long > .01)
            more = {name: q[on] if np.ndim(q) and len(q) == len(p) else q for name, q in given.items()}
            self.add((p + lean * (long * h * (.6 + .6 * b))[:, None])[on], n[on], lean[on], rgb[on], light=(light * (.80 + .42 * h) * (.85 + .3 * a))[on], **more)

    def sheet(self, shape, rgb, paint=None, **given):
        """A thin thing that is seen from both sides: a petal, a wing, a sail. shape(u, v) gives places, u and v from 0 to 1."""
        self.surface(shape, paint_of(rgb), paint, (0, .3, 1), **{"thin": 1.0, "tight": .95, **given})

    def ground(self, height, rgb, x=(-6, 6), z=(-9, 6), paint=None, **given):
        """Land or water seen from the camera: height(x, z). Its rows lie as far apart as the letters are large on the screen."""
        near, rows = z[1], []
        xs = np.linspace(x[0], x[1], 600)
        gone, before = np.zeros(len(xs)), height(xs, np.full(len(xs), near)) + 0 * xs         # rows since the first, at each x
        while near > z[0]:
            deep = max(self.eye[2] - near, 1.2)
            s, flat = self.fine * np.hypot(deep, self.eye[1]), float(np.clip((self.eye[1] + .3) / deep, .16, .9))
            s *= .80                                                          # rows a little closer than wide, or dark ground looks combed
            step = s / flat / 4
            now = height(xs, np.full(len(xs), near - step)) + 0 * xs
            more = (step * flat + np.maximum(np.abs(now - before) - step * .25, 0)) / s       # a slope looks taller, and gets more rows
            if more.max() > 1:
                step /= more.max()
                now = height(xs, np.full(len(xs), near - step)) + 0 * xs
                more = (step * flat + np.maximum(np.abs(now - before) - step * .25, 0)) / s
            new = np.floor(gone + more) > np.floor(gone)
            if new.any() or not rows:
                here = (xs > -.62 * deep - 1) & (xs < .62 * deep + 1)
                far = np.concatenate([[0], np.cumsum(np.hypot(np.diff(xs), np.diff(before)))])                # letters along the slope
                across = np.interp(np.arange(chance(near * 7.0) * s, far[-1], s), far, xs)
                i = np.clip(np.searchsorted(xs, across), 0, len(xs) - 1)
                across = across[(new | (not rows))[i] & here[i]]
                rows.append(np.column_stack([across, np.full(len(across), near), np.full(len(across), s / .88)]))
            gone, before, near = gone + more, now, near - step
        a, b, s = np.concatenate(rows).T

        def at(a, b):
            return np.column_stack([a, height(a, b) + 0 * a, b])
        p, e = at(a, b), .01
        n = unit(np.cross(at(a, b + e) - p, at(a + e, b) - p))
        given = {"rgb": rgb, "way": unit(at(a + e, b) - p), "size": s * 1.30, "hides": 1.8, **given}
        if paint is not None:
            new = paint(a, b, p, n)
            keep = chosen_ones(new.pop("keep", None), len(p))
            given |= new
            if keep is not None:
                given = {name: q[keep] if np.ndim(q) and len(q) == len(p) else q for name, q in given.items()}
                p, n = p[keep], n[keep]
        self.add(p, n, given.pop("way"), given.pop("rgb"), **given)

    def backdrop(self, paint, aim=(0, 0, 0), far=25.0, wide=10.0, high=8.0, **given):
        """The sky or the wall behind everything, square to the camera. paint(x, y) gets the measures of the picture, 0, 0 its middle and 3 its top edge,
        and returns the same as other paints: at least rgb. It shines by itself (glow .5), so no light reaches it. For a wide piece: wide=16."""
        keep, big = (self.at, self.turn, self.big), far / float(np.linalg.norm(self.eye - np.asarray(aim, float)))
        out = unit((self.eye - np.asarray(aim, float))[None])[0]
        side = unit(np.array([[out[2], 0, -out[0]]]))[0]
        up, middle = np.cross(out, side), seen_at(0, 0, far, self.eye, aim)
        self.place()
        self.size = self.fine * far

        def painted(u, v, p, n):
            return {"glow": .5, "light": 0 * u, "rim": 0.0, **paint((u - .5) * wide, (v - .5) * high)}
        self.surface(lambda u, v: middle + ((u - .5) * wide * big)[:, None] * side + ((v - .5) * high * big)[:, None] * up, "#ffffff", painted, out=out, **given)
        self.place(*keep)

    def title(self, text, at, high, rgb, **given):
        """Big letters or digits, each built out of many small ones, standing up and looking at you. at is their middle."""
        tall = 160
        wide = int(tall * .72 * len(text)) + 40
        a = ink(text, wide, tall, int(tall * .92)) / 255.0
        rows, across = np.flatnonzero(a.max(1) > .5), np.flatnonzero(a.max(0) > .5)
        a = a[rows[0]:rows[-1] + 1, across[0]:across[-1] + 1]
        one, s = high / a.shape[0], self.size / self.big
        y, x = (q.ravel() for q in np.meshgrid(np.arange(s / 2, high, s), np.arange(s / 2, a.shape[1] * one, s), indexing="ij"))
        i, j = np.minimum((y / one).astype(int), a.shape[0] - 1), np.minimum((x / one).astype(int), a.shape[1] - 1)
        soft = _blur(a)[i, j]
        keep = a[i, j] > .5
        p = np.column_stack([x - a.shape[1] * one / 2, high / 2 - y, 0 * x])[keep] + np.asarray(at, float)
        given = {"light": .62 + .5 * smooth(.95, .55, soft[keep]), "size": self.size * 1.06, **given}
        self.add(p, (0, 0, 1), (1, 0, 0), rgb, **given)

    def text(self, text, at, high, rgb, way=(1, 0, 0), n=(0, 0, 1), **given):
        """A line of single letters that can be read, high units tall. at is its middle, way is where it runs."""
        a, way = codes(text), unit(np.asarray(way, float)[None])[0]
        p = np.asarray(at, float) + ((np.arange(len(a)) - (len(a) - 1) / 2) * high * .80)[:, None] * way
        a, p = a[a > 0], p[a > 0]                                             # a space is nothing, not a letter to choose
        self.add(p, n, way, rgb, **{"sign": a, "size": high / self.big ** 0, "hides": 0.0, "light": .4, "glow": .8, **given})

    def round_text(self, text, r, at, high, rgb, lies=False, **given):
        """The same on a ring round at. lies: flat like writing on a plate, else standing up like a halo that faces you."""
        many = max(int(2 * np.pi * r / (high * .80)), 1)
        a = codes((text * (many // len(text) + 1))[:many])
        w = np.arange(many) / many * 2 * np.pi
        c, s, o = np.cos(w), np.sin(w), 0 * w
        p, way = (np.column_stack([s, o, c]), np.column_stack([c, o, -s])) if lies else (np.column_stack([s, c, o]), np.column_stack([c, -s, o]))
        p, way, a = p[a > 0], way[a > 0], a[a > 0]
        self.add(np.asarray(at, float) + p * r, (0, 1, 0) if lies else (0, 0, 1), way, rgb, **{"sign": a, "size": high, "hides": 0.0, "light": .4, "glow": .8, **given})

    def done(self, sun=None, hollow=1.0, cube=.07):
        """All letters in one list, for on_card(). sun: where the main light comes from, for shadows that things throw on each other.
        hollow: how much darker it is in corners and under things, 0 to 1. Things in a group cast no shadow, because they move."""
        a = self.all()
        a["group"] = a["group"].astype("i4")
        solid = (a["hides"] > .5) & (a["group"] == 0) & (a["thin"] < .5)
        a["air"] = np.ones(len(solid), "f4")
        if hollow and solid.any():
            a["air"] = (1 - hollow * (1 - _open_air(a["p"], a["n"], solid, cube))).astype("f4")
        a["sun"] = _in_the_sun(a["p"], a["n"], solid, sun, cube) if sun is not None and solid.any() else np.ones(len(solid), "f4")
        return a


def seen_at(x, y, far, eye=(0, 2.0, AWAY), aim=(0, 0, 0)):
    """The place that far from the camera which is seen at x, y, in the measures of the picture: 0, 0 is its middle, 2.8 the right edge
    and 3 the top edge of a tall one. For moons and mountains: something r large there looks r * 11 / far large."""
    eye, right, up, ahead = camera(np.asarray(eye, float), np.asarray(aim, float))
    away = np.linalg.norm(np.asarray(eye, float) - np.asarray(aim, float))
    return eye + ahead * far + (right * x + up * y) * far / away


def _even(points, s):
    """The same line, with a point at least every s. Its own corners stay, and u runs evenly along it."""
    q = np.asarray(points, float)
    far = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
    if far[-1] <= 0:
        return q
    at = np.linspace(0, far[-1], max(int(far[-1] / s * 2), 24) + 1)
    return np.column_stack([np.interp(at, far, q[:, i]) for i in range(q.shape[1])])


def _whole(p):
    odd = ~np.isfinite(np.asarray(p, float)).all(-1)
    if odd.any():
        raise ValueError(f"{odd.sum()} of {odd.size} places are not numbers. Is there a root or a power of something below 0 in the shape?")


def _inside(x, y, line):
    """Which places lie inside a closed line."""
    odd = np.zeros(len(x), bool)
    for (ax, ay), (bx, by) in zip(line, np.roll(line, -1, 0), strict=True):
        odd ^= ((ay > y) != (by > y)) & (x < (bx - ax) * (y - ay) / (by - ay if by != ay else 1e-12) + ax)
    return odd


def _rows_round(r, s):
    """Letters in rings round an egg shape, and which way each ring runs."""
    many = max(int(np.pi * max(r[1], (r[0] + r[2]) / 2) / s), 2)
    rows = []
    for u in (np.arange(many) + .5) / many * np.pi:
        m = max(int(2 * np.pi * np.sin(u) * (r[0] + r[2]) / 2 / s), 3)
        v = (np.arange(m) + .5) / m * 2 * np.pi
        rows.append(np.column_stack([np.full(m, u), v]))
    u, v = np.concatenate(rows).T
    return (np.column_stack([np.sin(u) * np.cos(v), np.cos(u), np.sin(u) * np.sin(v)]) * r,
            np.column_stack([np.sin(v), 0 * v, -np.cos(v)]) * r)


def _rows_along(a, b, ra, rb, s):
    """Letters in rings round a bone with a thickness at each end."""
    long = np.linalg.norm(b - a)
    d = (b - a) / max(long, 1e-9)
    one = unit(np.cross(d, [0, 1.0, 0] if abs(d[1]) < .9 else [1.0, 0, 0])[None])[0]
    two, rows = np.cross(d, one), []
    ends = [(-ra * np.cos(q), ra * np.sin(q)) for q in np.arange(s / 2 / ra, np.pi / 2, s / ra)] if ra > s / 2 else []
    ends += [(q * long, ra + (rb - ra) * q) for q in np.linspace(0, 1, max(int(long / s), 2))]
    ends += [(long + rb * np.sin(q), rb * np.cos(q)) for q in np.arange(s / 2 / rb, np.pi / 2, s / rb)] if rb > s / 2 else []
    for x, r in ends:
        m = max(int(2 * np.pi * r / s), 3)
        v = (np.arange(m) + .5) / m * 2 * np.pi
        rows.append(a + d * x + (one * np.cos(v)[:, None] + two * np.sin(v)[:, None]) * r)
    p = np.concatenate(rows)
    return p, np.tile(d, (len(p), 1))


def _blur(a):
    for axis in (0, 1):
        a = sum(np.roll(a, i, axis) for i in range(-4, 5)) / 9
    return a


def _open_air(p, n, solid, cube):
    """How much open air each letter sees, counted in cubes: little in corners, folds and under things."""
    low, high = p[solid].min(0) - cube * 14, p[solid].max(0) + cube * 14
    cube = max(cube, float((np.prod(high - low) / 4e6) ** (1 / 3)))
    shape = tuple(((high - low) / cube).astype(int) + 2)
    q = np.zeros(shape, "f4")
    q[tuple(((p[solid] - low) / cube).astype(int).T)] = 1
    out = np.ones(len(p), "f4")
    for wide, far, flat, strong in ((1.5, 2.0, .14, 1.9), (4.0, 5.3, .075, 3.4)):                 # close by, and further away
        reach = int(2.6 * wide)
        soft = np.exp(-(np.arange(-reach, reach + 1) / wide) ** 2 / 2)
        air = q
        for axis in range(3):
            air = sum(np.roll(air, i - reach, axis) * float(w) for i, w in enumerate(soft / soft.sum()))
        i = np.clip(((p + n * far * cube - low) / cube).astype(int), 0, np.array(shape) - 1)
        out *= 1 - np.clip((air[tuple(i.T)] - flat) * strong, 0, .75)
    return out


def _in_the_sun(p, n, solid, sun, cube):
    """1 in the light, .30 in the shadow of something else. A map of what the sun sees first."""
    sun = np.asarray(sun, float) / np.linalg.norm(sun)
    one = unit(np.cross(sun, [0, 1.0, 0] if abs(sun[1]) < .9 else [1.0, 0, 0])[None])[0]
    two = np.cross(sun, one)
    cube = cube * .8
    x, y, near = p @ one, p @ two, p @ sun
    i, j = ((x - x.min()) / cube).astype(int) + 1, ((y - y.min()) / cube).astype(int) + 1
    seen = np.full((i.max() + 2, j.max() + 2), -99.0)
    np.maximum.at(seen, (i[solid], j[solid]), near[solid])
    lit = np.zeros(len(p), "f4")
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            lit += near > seen[i + a, j + b] - cube * (2.2 + 2.5 / np.maximum(np.abs(n @ sun), .25))
    return (.30 + .70 * lit / 9).astype("f4")                                # never quite black, or a shadow looks like a hole


# ---------------------------------------------------------------------------------------------------------------
# One moment
# ---------------------------------------------------------------------------------------------------------------
class Stage:
    """The scene at second t. Give it lamps, then ask it for layers: solid(), points(), stars(), motes(), burst(). picture() puts them together."""

    def __init__(self, t, mouse, k, eye=(0, 2.0, AWAY), aim=(0, 0, 0), lens=LENS, lean=.16):
        """lean: how far the camera walks round when the pointer moves, 0 for not at all."""
        self.t, self.mouse, self.k, self.lens = float(t), touch(mouse), k, lens
        aim, eye = np.asarray(aim, float), np.asarray(eye, float)
        way = turned((eye - aim)[None], (1, lean * self.mouse[0]))[0] + [0, 3 * lean * self.mouse[1], 0]
        self.cam, self.away = camera(aim + way, aim), float(np.linalg.norm(way))
        self.ways, self.lamps, self.all_round, self.edge, self.mist = [], [], np.array([.10, .11, .14]), np.zeros(3), None

    # --- light
    def sky(self, rgb, power=.12):
        """Light from everywhere. Keep it low: dark parts give the picture its depth."""
        self.all_round = paint_of(rgb) * power

    def sun(self, way, rgb="#ffffff", power=1.0):
        """Light from far away. way: where it comes from. The first one is stopped by shadows, if done(sun=...) worked them out."""
        self.ways.append((np.asarray(way, float) / np.linalg.norm(way), paint_of(rgb) * power))

    def lamp(self, at, rgb, power=1.0, reach=1.5):
        """Light from a place: a fire, a lantern, a glowing thing. At reach it is about half as strong. Up to six."""
        self.lamps.append((np.asarray(at, float), paint_of(rgb) * power, float(reach)))

    def rim(self, rgb, power=.5):
        """Light from behind that draws the edge of every form."""
        self.edge = paint_of(rgb) * power

    def fog(self, rgb, begin, end):
        """Things further away than begin fade into this colour, until nothing is left of them at end. In distance from the camera."""
        self.mist = paint_of(rgb), begin, end

    def light_on(self, p, n, y, view):
        air, sun, shine = y["air"], y["sun"], y["shine"]
        see = -dot(n, view)
        total = (air * .75 + .25)[:, None] * self.all_round
        gleam = 0.0
        mirrored = view + n * (2 * see)[:, None]
        for i, (way, rgb) in enumerate(self.ways):
            d = np.maximum(dot(n, way), 0) * (sun if i == 0 else 1.0)
            total = total + (d * (.55 + .45 * air))[:, None] * rgb
            gleam = gleam + (np.maximum(dot(mirrored, way), 0) ** 24 * d)[:, None] * rgb
        for at, rgb, reach in self.lamps:
            q = at - p
            far = np.sqrt(dot(q, q) + 1e-6)
            d = (.25 + .75 * np.maximum(dot(n, q) / far, 0)) / (1 + (far / reach) ** 2)
            total = total + (d * (.4 + .6 * air))[:, None] * rgb
            gleam = gleam + (np.maximum(dot(mirrored, q) / far, 0) ** 24 / (1 + (far / reach) ** 2))[:, None] * rgb
        edge = smooth(.55, .05, np.maximum(see, 0)) * (.3 + .7 * air) * (y["hides"] < 1.5) * (.30 + .70 * y["rgb"].max(1)) * y["rim"]      # not on the ground, which is all edge; less on dark things
        return total, gleam * (shine * 1.4)[:, None] + edge[:, None] * self.edge

    # --- layers
    def solid(self, y, groups=None, move=None, light=1.0, glow=1.0, here=1.0, front=0.0, wind=1.0, rgb=None):
        """What Maker.done() made, as it is now. groups: {number: (turns, pivot, shift)} for things that move as one; turns as in turned():
        {1: (((1, angle),), (0, 1, 0), (0, .2, 0))} turns group 1 round the upright line through (0, 1, 0), then lifts it. A fourth thing
        is the group it hangs on, for a jaw on a head or a hand on an arm: {2: (turns, pivot, (0, 0, 0), 1)}. Pivots are where things were built.
        move(p, y): new places for each letter. light, glow and here may be a number or one for each letter; here fades things in, 0 to 1.
        rgb: other colours than they were built with, such as blend(y["rgb"], other, k), for autumn or for heat."""
        t = self.t
        if rgb is not None:
            y = {**y, "rgb": rgb if isinstance(rgb, Lazy) else np.broadcast_to(paint_of(rgb), (len(y["p"]), 3))}
        p, n, way = y["p"], y["n"], y["way"]
        if groups:
            p, n, way = self._posed(groups, y, p, n, way)
        if move is not None:
            p = move(p, y)
        age = t - y["born"]
        come = smooth(0, .55, age) * here
        a = y["luck"] * 6.283
        off = (1 - smooth(0, .8, age)) ** 2 * .16
        blow = y["sway"] * wind * (gust(t, p[:, 0] * .5) * .5 + self.mouse.wind * .7 + .12 * np.sin(t * 2.1 + p[:, 0] * 3 + p[:, 1] * 2))
        p = p + np.column_stack([np.cos(a) * off + blow, np.sin(a) * off - .15 * np.abs(blow), .3 * off + .3 * blow])
        view = unit(p - self.cam[0])
        see = -dot(n, view)
        thin = y["thin"] > .5
        n = n * np.where(thin & (see < 0), -1.0, 1.0)[:, None]
        see = np.where(thin, np.abs(see), see)
        see = np.where(y["hides"] > .5, see, np.maximum(see, .4))
        total, gleam = self.light_on(p, n, y, view)
        rgb = y["rgb"]
        lit = rgb * (y["light"] * light)[:, None] * total + rgb * (y["glow"] * glow)[:, None] + gleam
        lit = lit * come[:, None] + (bump(age, .30, .20) * .45)[:, None] * blend(rgb, WHITE, .15)
        xy, near, deep = project(p, self.cam, self.lens)
        if self.mist:
            fog, begin, end = self.mist
            lit = blend(lit, fog * (.25 + .75 * y["light"])[:, None] * .5, smooth(begin, end, deep) * .92 * (1 - .8 * np.minimum(y["glow"], 1)))      # what shines comes through
        tip, *_ = project(p + way * .02, self.cam, self.lens)
        bright = lit.max(1)
        lit = lit * ((np.minimum(bright, .8) + np.maximum(bright - .8, 0) * .35) / np.maximum(bright, .001))[:, None]
        full = np.where(y["hides"] > 1.5, .62, .18)                               # wide ground keeps full letters in the dark, or its rows look combed
        chosen = look(RAMP, np.rint((full + (1 - full) * np.clip(bright, 0, 1) ** .48) * 14 + (y["luck"] - .5) * 1.3).astype(int))
        sign = np.where(y["sign"] > 0, y["sign"], chosen)
        show = (see > .015) & (come > .02) & (deep > .6)
        steep = np.minimum(1 / np.maximum(see, .14), 6.0)
        return Loose(xy, y["size"] * near, lit, np.where(show & (bright > .0015), sign, 0), tip - xy, self.rank(deep, front),
                     show & (y["hides"] > .5) & (come > .8), 9 + 8980 / 28 * y["size"] * 1.35 * steep * y["hides"])

    def _posed(self, groups, y, p, n, way):
        many = max(groups) + 2                                               # the last row is for all groups that nobody named: they stay
        rows, pivot, shift = np.tile(np.eye(3), (many, 1, 1)), np.zeros((many, 3)), np.zeros((many, 3))
        for i, (turns, *more) in groups.items():
            rows[i] = turned(np.eye(3), *turns) if turns else np.eye(3)
            for table, q in zip((pivot, shift), more, strict=False):
                table[i] = q
        own, on = [q.copy() for q in (rows, pivot, shift)], {i: more[2] for i, (_, *more) in groups.items() if len(more) > 2}
        for i in on:
            j, seen = i, {i}
            while (j := on.get(j)) is not None:                              # along with what it hangs on, and what that hangs on
                if j in seen or j not in groups:
                    raise ValueError(f"Group {i} hangs on group {j}, which is not in groups, or hangs on it.")
                seen.add(j)
                shift[i] = (pivot[i] + shift[i] - own[1][j]) @ own[0][j] + own[1][j] + own[2][j] - pivot[i]
                rows[i] = rows[i] @ own[0][j]
        g = np.minimum(y["group"], many - 1)
        x, up, z, at, go = (look(q, g) for q in (rows[:, 0], rows[:, 1], rows[:, 2], pivot, shift))

        def round_(q):
            return q[:, 0][:, None] * x + q[:, 1][:, None] * up + q[:, 2][:, None] * z
        return round_(p - at) + at + go, round_(n), round_(way)

    @staticmethod
    def rank(deep, front=0.0):
        """The order in the picture: what is near lies in front. front, in units of the scene, brings something forward."""
        return 8980 - np.clip(deep - front, 0, 28) * (8980 / 28)

    def points(self, p, rgb, size=.03, signs="*", way=None, front=0.0, light=1.0):
        """Loose letters in space that shine by themselves. rgb: one colour or one for each. light: a number or one for each; below .01 it is gone."""
        p = p if isinstance(p, Lazy) else np.atleast_2d(np.asarray(p, float))
        n = len(p)
        if p.shape[1] != 3:
            raise ValueError(f"Places need three numbers each, x, y and z. These have {p.shape[1]}.")
        xy, near, deep = project(p, self.cam, self.lens)
        light = light * np.ones(n)
        rgb = paint_of(rgb)
        rgb = (rgb if isinstance(rgb, Lazy) else np.broadcast_to(rgb, (n, 3))) * light[:, None]
        a = codes(signs) if isinstance(signs, str) else signs
        a = a[(np.arange(n) * 7919) % len(a)] if len(a) != n else a
        size = np.maximum(size, .0144 * self.k * self.away / self.lens * .8)
        if way is None:
            tip = np.zeros((n, 3))
        else:
            tip = project(p + np.broadcast_to(np.asarray(way, float), (n, 3)) * .02, self.cam, self.lens)[0] - xy
        return Loose(xy, size * near, rgb, np.where((light > .01) & (deep > .6), a, 0), tip, self.rank(deep, front), False, 9)

    def stars(self, many=380, rgb="#cfe0ff", low=-1.0, power=1.0, far=16.0, come=(0.0, 2.0)):
        """A night sky behind everything. low: how far down it reaches, as a height far away."""
        i = np.arange(many) + 1.0
        eye, right, up, ahead = self.cam
        wide = far / self.lens
        x, y = (chance(i, 61.0) - .5) * 5.2 * wide, (chance(i, 62.0) - .5) * 2.7 * wide
        p = eye + ahead * far + x[:, None] * right + y[:, None] * up
        big = chance(i, 63.0)
        light = (.12 + .8 * big ** 5) * (.75 + .25 * np.sin(self.t * (1 + big * 2) + i)) * float(smooth(*come, self.t)) * smooth(low - .3, low + .6, p[:, 1]) * power
        rgb = blend(np.broadcast_to(paint_of(rgb), (many, 3)), np.array([1, .93, .8]), chance(i, 64.0) * .6)
        return self.points(p, rgb, (.030 + .034 * big ** 6) * far / self.lens, codes("..+*")[(big ** 3 * 3.99).astype(int)], light=light, front=-7.0)      # just before a backdrop

    def motes(self, kind="dust", many=300, rgb=None, low=-3.0, high=3.4, wide=3.4, power=1.0, come=(0.0, 1.5), size=None, signs=None, deep=(-5, 6)):
        """What floats in the air: "snow", "rain", "dust", "fireflies", "embers", "petals", "leaves" or "bubbles". signs: other letters for it.
        deep: from which z to which, such as (-8, -3) for rain behind a window."""
        speed, sway, usual_signs, own, usual, grow = {
            "snow": (-.42, .16, ".*+'", "#e8f1ff", .5, .034), "rain": (-6.5, .0, "|", "#8fb0d8", .34, .044), "dust": (.05, .20, "..'", "#ffe2b0", .4, .026),
            "fireflies": (.03, .45, "*", "#d6ff5a", 1.0, .036), "embers": (.75, .20, "*.'", "#ff7a24", .9, .030), "petals": (-.45, .40, "*'*", "#ff9ac0", .8, .050),
            "leaves": (-.55, .50, "*+*", "#ff9a3a", .8, .054), "bubbles": (.55, .12, "o..", "#a8e4ff", .5, .042)}[kind]
        i, t = np.arange(many) + 1.0, self.t
        a, b, c, d = (chance(i, q) for q in (21.0, 22.0, 23.0, 24.0))
        tall = high - low
        y = low + (a * tall + t * speed * (.7 + .6 * b)) % tall
        z = deep[0] + (deep[1] - deep[0]) * c
        push = self.mouse.wind * .5
        x = (d - .5) * 2 * wide * (1.35 - .06 * z) + sway * np.sin(t * (.6 + .8 * b) + a * 40) + push * (.4 + b) + (.12 * (y - low) if kind == "rain" else 0)
        near = smooth(low, low + .4, y) * smooth(high, high - .5, y) * float(smooth(*come, t))
        light = usual * power * (.35 + .65 * b) * near
        if kind in ("fireflies", "embers"):
            light = light * (.5 + .5 * np.sin(t * (1.2 + 2.5 * b) + a * 60)) ** 2
        way = (-.12, 1, 0) if kind == "rain" else np.column_stack([np.cos(t * (b - .5) * 5 + a * 9), np.sin(t * (b - .5) * 5 + a * 9), 0 * a]) if kind in ("petals", "leaves") else None
        if kind == "rain":
            way = (0, 0, 0)
        return self.points(np.column_stack([x, y, z]), paint_of(own if rgb is None else rgb), (size or grow) * (.8 + .5 * c), signs or usual_signs, way=way, light=light)

    def burst(self, at, start, rgb, big=1.0, many=260, over=2.2, fall=.35, signs="*+x:.", flat=0.0, seed=1.0, every=None, way=None):
        """Everything flies out from one place at second start: a firework, a splash, an explosion. flat: 1 keeps it in a ring on the ground.
        every: comes again after so many seconds, for ever. way: where it is thrown, for a splash or a fountain, (0, 1, 0) for straight up.
        Always there, dark when it is not its time, so nothing has to be made ready while you watch."""
        i, thrown = np.arange(many) + seed * 131, way
        a, b, c = (chance(i, q) for q in (31.0, 32.0, 33.0))
        age = max(self.t - start, 0.0)
        age = age % max(every, over) if every else age
        up = (b * 2 - 1) * (1 - flat) + flat * .12 * b
        side = np.sqrt(np.maximum(1 - up ** 2, 0))
        way = np.column_stack([np.cos(a * 6.283) * side, up, np.sin(a * 6.283) * side])
        if thrown is not None:
            way = unit(way * .45 + np.asarray(thrown, float) / np.linalg.norm(thrown))
        p = np.asarray(at, float) + way * (big * (1 - np.exp(-2.4 * age)) * (.55 + .45 * c ** .4))[:, None] - np.array([0, 1.0, 0]) * fall * age ** 2
        q = np.clip(age / (over * (.6 + .4 * c)), 0, 1)
        on = self.t >= start and age < over
        light = (1 - q) ** 1.2 * float(on) * float(smooth(0, .06, age + .01)) * (.75 + .5 * np.sin(age * 14 + c * 40) ** 2)
        colours = blend(np.broadcast_to(paint_of(rgb), (many, 3)), WHITE, .8 * float(np.exp(-age * 5)))
        return self.points(p, colours, .036 + .012 * c, signs, light=light)

    def smoke(self, at, rgb="#b8b4c0", start=0.0, stop=1e9, rise=2.6, wide=.9, begin=.15, way=(.15, 1, 0), over=4.0, many=7000, power=1.0, under=None, seed=1.0):
        """Smoke, steam, or a cloud that keeps coming: soft puffs that rise, grow and thin out. It begins `begin` wide and ends `wide` wide, `rise` further on in the
        direction `way`, after `over` seconds. under: the colour that lights it from below, as fire does. Between start and stop it comes out."""
        i, t = np.arange(many) + seed * 977.0, self.t
        puffs = 26
        j = np.floor(chance(i, 41.0) * puffs)
        phase = (j + chance(j + seed, 42.0) * .6) / puffs
        q = (t / over + phase) % 1.0
        born = t - q * over
        a, up, c = chance(i, 43.0) * 6.283, chance(i, 44.0) * 2 - 1, chance(i, 45.0) ** (1 / 3)
        side = np.sqrt(np.maximum(1 - up ** 2, 0)) * c
        ball = np.column_stack([np.cos(a + t * .3) * side, up * c, np.sin(a + t * .3) * side])
        r = (begin + (wide - begin) * q ** .7) * (.42 + .3 * chance(j, 46.0))
        go = np.asarray(way, float) / np.linalg.norm(way)
        aside = np.column_stack([chance(j, 47.0) - .5, .4 * (chance(j, 48.0) - .5), chance(j, 49.0) - .5]) * (begin + (wide - begin) * q)[:, None]
        p = np.asarray(at, float) + go * (rise * q ** .8)[:, None] + aside + ball * r[:, None]
        p = p + np.column_stack([.12 * wide * np.sin(q * 7 + t * .5 + j) + self.mouse.wind * .5 * q, 0 * q, 0 * q])
        there = smooth(0, .06, q) * smooth(1.0, .55, q) * (born >= start) * (born <= stop)
        top = .5 + .5 * ball[:, 1] / np.maximum(c, .2)
        light = power * there * (.12 + .46 * top ** 1.5) * (.6 + .4 * c ** 4)
        rgb = np.broadcast_to(paint_of(rgb), (many, 3))
        if under is not None:
            rgb = blend(rgb, paint_of(under) * 1.6, (1 - top) * (1 - q) ** 1.5)
        return self.points(p, rgb, .030 + .022 * q, "o*%&a+", light=light)

    def fire(self, at, high=1.5, wide=.5, rgb="#ff6a1c", start=0.0, power=1.0, many=5200, signs="*o+x:'", seed=1.0):
        """Flames that lick upwards from a place, white and yellow at the heart, the colour rgb outside, with sparks. It flares up at second start.
        Put a lamp in its middle, in its colour, and let it flicker: power * (.85 + .15 * np.sin(t * 11) * np.sin(t * 7.3))."""
        i, t = np.arange(many) + seed * 1301.0, self.t
        a, b, c, d = (chance(i, q) for q in (51.0, 52.0, 53.0, 54.0))
        up = float(smooth(start, start + 1.2, t))
        tongues = 7
        j = np.floor(a * tongues)
        turn = j / tongues * 6.283 + seed
        tall = (.55 + .45 * chance(j + seed, 55.0)) * (.80 + .20 * np.sin(t * (3 + 2 * chance(j, 56.0)) + j * 2.1)) * np.where(j < 1, 1.25, 1.0)      # one stands in the middle
        q = (b + t * (.9 + .5 * c)) % 1.0
        r = wide * .5 * (1 - q) ** .75 * (.35 + .65 * np.minimum(q * 5, 1)) * d ** .5 * .62
        out = np.where(j < 1, 0.0, wide * .27) * (1 - .55 * q)
        bend = wide * .30 * q ** 1.3 * np.sin(t * 5.1 - q * 5 + j * 1.7) + self.mouse.wind * .6 * q ** 1.5
        x = out * np.cos(turn) + r * np.cos(c * 6.283) + bend
        z = out * np.sin(turn) + r * np.sin(c * 6.283)
        spark = c > .988
        y = high * tall * q * up * np.where(spark, 1.7, 1.0)
        heart = np.clip(1.15 - q * 1.15 - d * .45, 0, 1)
        own = paint_of(rgb)
        col = blend(blend(own * np.array([.8, .35, .5]), np.broadcast_to(own, (many, 3)), smooth(0, .35, heart)), np.array([1.0, .72, .22]), smooth(.3, .75, heart))
        col = blend(col, np.array([1.0, .93, .70]), smooth(.75, 1.0, heart))
        light = power * up * smooth(1.0, .55, q) * smooth(0, .06, q) * (.42 + .75 * heart) * (.8 + .2 * np.sin(t * 9 + d * 40))
        return self.points(np.asarray(at, float) + np.column_stack([x, y, z]), col, .036 - .010 * q, signs, light=light)

    def beam(self, start, end, wide, rgb="#ffe8b0", narrow=.05, power=.5):
        """A cone of light from start to end: a lighthouse, a headlamp, a torch, the sun through a window. narrow and wide: how thick at both ends.
        Soft at its sides and fading along its way."""
        a, b = np.asarray(start, float), np.asarray(end, float)
        way = b - a
        across = np.cross(way, (a + b) / 2 - self.cam[0])
        across = across / max(np.linalg.norm(across), 1e-6)
        u, v = (q.ravel() for q in np.meshgrid((np.arange(170) + .5) / 170, np.linspace(-1, 1, 44)))
        r = narrow + (wide - narrow) * u
        p = a + way * u[:, None] + across * (v * r)[:, None]
        light = power * np.exp(-3.2 * v ** 2) * (1 - u) ** .8 * (narrow / r) ** .25 * (.92 + .08 * np.sin(self.t * 2.3 + u * 9))
        return self.points(p, rgb, .03, ":", light=light)

    def picture(self, layers, give=1.0, step=.0150):
        """All layers as one picture. give: how much a hand moves them, one number, or one for each layer: 1 a petal, .05 a house."""
        return Stack([q for d in layers for q in (d if isinstance(d, (list, tuple)) else [d])], step=step * self.k, cut=.003, give=give, outline=False)


def perform(draw, plan, seconds=14, shape="tall", letters=70, ending="dissolve", background="black"):
    """The scene around draw() and plan(): it follows the pointer, goes on live, and has an ending in a video. scene = perform(...); scene.play()."""
    scene = Scene(seconds=seconds, background=background, letters=letters, shape=shape)
    piece = scene.add(Letters(draw=draw, plan=plan, finest=.42))
    scene.mouse.follow(piece)
    scene.camera.place(at=(0, 0, 7), look=(0, 0, 0), zoom=20.25)
    scene.ending(ending, over=1.2)
    return scene
