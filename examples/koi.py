"""Two koi in a garden pond at night, and the old story about them: the one that never turns back becomes a dragon.

One drop falls from a bamboo pipe. Its ring runs over the black water, and the pond is there where the ring has been. Two koi come up
from the deep and circle the moon that lies in the water, faster and faster, until the whirl bursts and a dragon swims out of it.

How the script works: every animal is modelled straight, like a fish on a table: how far back, how far to the side, how high. Each frame
only its spine is worked out, a row of places with three directions each. Every letter looks up its own piece of spine and is carried
along, so a body of thousands of letters bends by moving a few hundred points. The water is a small map of heights and slopes. All that
lies under it is seen through those slopes, so stones and fish swim when a ring passes over them.

Measures: the pond is about eight wide. x runs to the right, y up from the water, z towards you.
"""
import numpy as np

from asciimuse import Letters, Loose, Scene, Stack, craft, look, on_card
from asciimuse.craft import (
    blend,
    bump,
    chance,
    cloud,
    codes,
    colour,
    dot,
    kept,
    smooth,
    spine,
    spline,
    touch,
    unit,
)

SECONDS = 25

# ---------------------------------------------------------------------------------------------------------------
# The story, in seconds
# ---------------------------------------------------------------------------------------------------------------
#> 0.2 6
DROP = .9                                                                    # the first drop touches the water
SPREAD = 2.1                                                                 # so far its ring runs in a second
RISE = 3.4                                                                   # the koi come up
BLOOM = 5.6                                                                  # the lotuses open
WHIRL = 3.6                                                                  # so long the koi circle faster and faster
BURST = 14.6                                                                 # and then
COMES = 4.6                                                                  # so long the dragon swims before it lifts its head
STAYS = 21.0                                                                 # so long it is there
ROUND = 48.0                                                                 # live, the whole story comes back after so many seconds

# ---------------------------------------------------------------------------------------------------------------
# Colours
# ---------------------------------------------------------------------------------------------------------------
GOLD, AMBER, FLAME, CRIMSON = colour("#ffc23a"), colour("#ff8f1a"), colour("#ff5a14"), colour("#e8201c")
PEARL, SCARLET, IVORY, CREAM = colour("#fff2e2"), colour("#ff3a16"), colour("#f3e3c0"), colour("#ffdf9c")
MOON, TEAL, DEEP, ICE = colour("#cfe4ff"), colour("#1fa7b8"), colour("#0d4f7c"), colour("#7fe9ff")
LEAF, MOSS, STONE, GRAVEL = colour("#3fbf62"), colour("#5f9e3a"), colour("#8b95ad"), colour("#8e90a8")
PINK, BLUSH, BAMBOO, WARM = colour("#ff5fa8"), colour("#ffd3e6"), colour("#a9b84c"), colour("#ffb455")

ACROSS, UP, OUT = np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])

# ---------------------------------------------------------------------------------------------------------------
# The garden, in tables
# ---------------------------------------------------------------------------------------------------------------
SPOUT = np.array([2.35, 0, -1.55])                                           # here the drops fall
LANTERN = np.array([-3.75, .1, -3.55])
# where a lily pad lies, how big, which way its notch looks
PADS = [(-2.75, 1.95, .62, .6), (-3.05, .85, .40, 2.4), (-2.05, 2.75, .44, 4.0), (2.75, 1.75, .56, 2.0), (2.15, 2.55, .40, 5.2), (3.15, .85, .34, .3), (-2.1, -2.75, .46, 1.0),
        (-1.25, -3.05, .32, 3.3), (1.35, -2.95, .40, 5.0), (.35, 3.15, .34, 1.7)]
LOTUS = [(-2.62, 1.75, .56, 0), (2.62, 1.62, .46, 1), (-1.95, -2.62, .36, 1)]  # x, z, how big, and pink or white
MOON_AT = np.array([0, 0, -.05])                                             # where the moon lies in the water
SAYS = ("the koi that never turns back", "becomes a dragon")


def shore(a):
    """How far the water reaches in each direction."""
    return 3.72 + .26 * np.sin(2 * a + .7) + .18 * np.sin(3 * a + 2.1) + .09 * np.sin(5 * a + .4)


#> 4.4 4
def inside(x, z):
    """Below 1 is water, 1 is the edge."""
    z = z * 1.03
    return np.hypot(x, z) / shore(np.arctan2(z, x))


# ---------------------------------------------------------------------------------------------------------------
# The clock. First the story runs once, then live it comes back again and again
# ---------------------------------------------------------------------------------------------------------------
def since(t):
    """Seconds since the last burst. Below 0: until the first one."""
    return t - BURST if t < BURST else (t - BURST) % ROUND


#> 7.2 4
def whirl(t):
    """0 calm, 1 just before the burst."""
    left = -since(t) if t < BURST else ROUND - since(t)
    return float(np.clip(1 - left / WHIRL, 0, 1))


def koi_there(t):
    """How much of the koi there is. They leave at the burst, and come back out of the dragon."""
    a = since(t)
    return float(smooth(RISE, RISE + 2.2, t)) if t < BURST else float(1 - smooth(0, .5, a) + smooth(STAYS + .6, STAYS + 3.0, a))


def dragon_there(t):
    a = since(t)
    return 0.0 if t < BURST else float(smooth(.1, 1.0, a) * (1 - smooth(STAYS, STAYS + 2.0, a)))


def arrived(t):
    """How far the dragon is on its way: 0 deep under water at the edge, 1 head up in the middle."""
    a = since(t)
    return 0.0 if t < BURST else float(1 - (1 - np.clip(a / COMES, 0, 1)) ** 2.0)


#> 10.6 3
def roar(t):
    a = since(t) - COMES - .5
    return 0.0 if t < BURST else float(smooth(0, .35, a) * (1 - smooth(1.7, 2.5, a)))


# ---------------------------------------------------------------------------------------------------------------
# The camera
# ---------------------------------------------------------------------------------------------------------------
LENS = 2.72
HOME_EYE = np.array([0, 8.1, 4.9])


def camera(t, mouse):
    q = dragon_there(t) * float(smooth(.35, 1, arrived(t)))
    turn = .10 * np.sin(t * .21) + .10 * mouse[0]
    high, back = 8.3 - 2.0 * q + .5 * float(1 - smooth(0, 7, t)) + .3 * mouse[1], 4.6 + 1.7 * q
    near = 1 - .05 * whirl(t)
    aim = np.array([.10 * mouse[0], .10 + .42 * q, .06 - .12 * q])
    eye = aim + np.array([np.sin(turn) * back, high, np.cos(turn) * back]) * near
    return craft.camera(eye, aim)


def project(p, cam):
    return craft.project(p, cam, LENS)


def rank(deep, front=0.0):
    """The order for the Stack: what is near lies in front."""
    return 8900 - (np.minimum(deep, 22.0) - front) * 400


# ---------------------------------------------------------------------------------------------------------------
# The water: a map of 96 by 96 places with its height, its slope in two directions, and the shadows on the bottom
# ---------------------------------------------------------------------------------------------------------------
MAP, WIDE = 96, 5.2
gx_, gz_ = (q.ravel().astype("f4") for q in np.meshgrid(np.linspace(-WIDE, WIDE, MAP), np.linspace(-WIDE, WIDE, MAP)))
CLACK = 6.4                                                                  # the bamboo tips over every so many seconds


def drops(t, touches=()):
    """The rings on the water now: where, how old, how strong. The first drop, those of the bamboo, the burst, petals, and the koi."""
    out = [(SPOUT[0], SPOUT[2], t - DROP, 1.5)]
    last = np.floor((t - 7.3) / CLACK)
    out += [(SPOUT[0], SPOUT[2], t - 7.3 - (last - i) * CLACK, .8 if last - i >= 0 else 0) for i in (0, 1)]
    a = since(t) if t >= BURST else -1.0
    out += [(0, 0, a, 2.3), (0, 0, a - .5, 1.6), (0, 0, a - COMES + .1, 1.7), (0, 0, a - COMES - .7, 1.5), (0, 0, a - STAYS - .3, 1.5)]
    for i in range(3):                                                       # a petal comes down
        n = np.floor(t / 3.7 + i / 3)
        r, w = 1.2 + 2.0 * float(chance(n, i + 3.0)), 6.283 * float(chance(n, i + 8.0))
        out.append((r * np.cos(w), r * np.sin(w), (t / 3.7 + i / 3 - n) * 3.7, .38 if t > 6 else 0))
    return out + [(x, z, age, 1.25 * float(smooth(0, .05, age))) for age, x, z in touches]          # and where you touch it


def water(t, spines, there, touches):
    """The map for this moment."""
    high, sx, sz = (np.zeros(MAP * MAP, "f4") for _ in range(3))
    for x, z, age, strong in drops(t, touches):
        if not 0 < age < 5 or strong <= 0:
            continue
        dx, dz = gx_ - x, gz_ - z
        d = np.sqrt(dx * dx + dz * dz) + .02
        q = d - age * SPREAD
        near = np.flatnonzero(np.abs(q + .35) < 1.0)
        q, d = q[near], d[near]
        hill = strong * .11 * np.exp(-age * .55) * np.exp(-((q + .35) / .42) ** 2)
        high[near] += hill * np.cos(q * 11)
        s = -hill * np.sin(q * 11) * 11 / d
        sx[near] += s * dx[near]
        sz[near] += s * dz[near]
    # A breath of wind, and the whirl that the koi make
    a, b = gx_ * 2.3 + t * .8 + np.sin(gz_ * 1.7 + t * .5), gz_ * 3.1 - t * .9 + np.sin(gx_ * 1.3 - t * .4)
    sx += .050 * np.cos(a)
    sz += .060 * np.cos(b)
    w = whirl(t) + .55 * float(bump(since(t), .2, .7)) * (t > BURST)
    if w > 0:
        r, turn = np.sqrt(gx_ ** 2 + gz_ ** 2) + .05, np.arctan2(gz_, gx_)
        arm = np.cos(3 * turn - 9 * np.log(r + .4) - t * 7) * np.exp(-(r / 2.1) ** 2) * w * .60
        sx += arm * gx_ / r
        sz += arm * gz_ / r
    dark = np.zeros(MAP * MAP, "f4")
    for p, much, wide in spines:                                             # what swims throws a shadow on the bottom
        if much > .05:
            for x, _y, z in p:
                i, j = int((x - .15 + WIDE) / (2 * WIDE) * (MAP - 1)), int((z + .25 + WIDE) / (2 * WIDE) * (MAP - 1))
                if 5 < i < MAP - 6 and 5 < j < MAP - 6:
                    rows = (np.arange(j - 5, j + 6)[:, None] * MAP + np.arange(i - 5, i + 6)[None]).ravel()
                    dark[rows] = np.maximum(dark[rows], much * np.exp(-((gx_[rows] - x + .15) ** 2 + (gz_[rows] - z - .25) ** 2) / wide ** 2))
    return np.column_stack([high, sx, sz, dark]).astype("f4") * [there, there, there, 1]


def at_water(table, x, z):
    """Height, slopes and shadow at any place, smooth between the points of the map."""
    i, j = np.clip((x + WIDE) / (2 * WIDE) * (MAP - 1), 0, MAP - 1.01), np.clip((z + WIDE) / (2 * WIDE) * (MAP - 1), 0, MAP - 1.01)
    a, b = np.floor(i), np.floor(j)
    n, u, v = (b * MAP + a).astype(int), i - a, j - b
    return blend(blend(look(table, n), look(table, n + 1), u), blend(look(table, n + MAP), look(table, n + MAP + 1), u), v)


def through(p, cam, table):
    """Where something under water seems to be, and what the water is like above it."""
    eye = cam[0]
    down = np.maximum(-p[:, 1], 0)
    q = down / (eye[1] + down)
    w = at_water(table, p[:, 0] + (eye[0] - p[:, 0]) * q, p[:, 2] + (eye[2] - p[:, 2]) * q)
    push = .42 * np.minimum(down, 1.2)
    return np.column_stack([p[:, 0] + w[:, 1] * push, p[:, 1], p[:, 2] + w[:, 2] * push]), w, down


NET = 192                                                                    # the net of light that water throws on the bottom, once, and it can be laid side by side


def net_of_light():
    rng = np.random.default_rng(4)
    p = rng.random((46, 2))
    x, y = (q.ravel() for q in np.meshgrid((np.arange(NET) + .5) / NET, (np.arange(NET) + .5) / NET))
    d = np.sqrt(sum(((np.stack([x, y], 1)[:, None, i] - p[None, :, i] + .5) % 1 - .5) ** 2 for i in (0, 1)))
    d.sort(axis=1)
    return np.exp(-((d[:, 1] - d[:, 0]) / .020) ** 1.0).astype("f4")


def dancing(net, x, z, t):
    """The light on the bottom: two of those nets drift over each other, and it is bright where both are."""
    def one(a, b):
        return look(net, ((np.floor(b * NET) % NET) * NET + np.floor(a * NET) % NET).astype(int))
    a = one(x * .19 + t * .021 + 7, z * .21 + t * .013 + 7)
    b = one(x * .23 - t * .017 + z * .05 + 9, z * .19 - t * .019 + 9)
    return np.minimum(a, b) * 1.5 + .22 * a * b


# ---------------------------------------------------------------------------------------------------------------
# The building kit. Every part of the garden and of the animals comes from these
# ---------------------------------------------------------------------------------------------------------------
def fine(k):
    """How big a letter is at the water, so that it has a normal size on the screen."""
    return .0144 * k * 9.4 / LENS


def skin(shape, s, long=None, seed=0.0):
    """Letters spread evenly over a surface shape(u, v), u and v from 0 to 1. Gives u and v."""
    v0 = np.linspace(0, 1, 25)
    p = np.stack([shape(np.full(25, u), v0) for u in np.linspace(.002, .998, 25)])
    if long is None:
        long = np.linalg.norm(np.diff(p, axis=0), axis=2).sum(0).max()
    out = []
    for u in (np.arange(max(round(long / s), 1)) + .5) / max(round(long / s), 1):
        row = np.linalg.norm(np.diff(shape(np.full(25, u), v0), axis=0), axis=1)
        far = np.concatenate([[0], np.cumsum(row)])
        m = max(round(far[-1] / s), 1)
        out.append(np.column_stack([np.full(m, u), np.interp((np.arange(m) + .5 + .0 * seed) / m * far[-1], far, v0)]))
    return np.concatenate(out).T


def felt(shape, u, v, e=.004):
    """The place, which way the surface looks, and which way u and v run."""
    p = shape(u, v)
    a, b = shape(u + e, v) - shape(u - e, v), shape(u, v + e) - shape(u, v - e)
    return p, unit(np.cross(b, a)), unit(a), unit(b)


NAMES = {"p": 3, "n": 3, "way": 3, "rgb": 3, "light": 1, "sign": 1, "glow": 1, "size": 1, "hides": 1, "luck": 1, "sway": 1, "lag": 1, "who": 1, "row": 1, "u": 1, "wet": 1, "between": 1}


class Kit:
    """One long list of letters."""
    def __init__(self, k):
        self.k, self.s, self.rows = k, fine(k), []

    def add(self, p, n, way, rgb, light=1.0, sign=0, glow=0.0, size=None, hides=1.0, sway=0.0, lag=0.0, who=0, row=0, u=0.0, wet=0.0, between=0.0):
        m = len(p)
        if m:
            luck = chance(p[:, 0] * 91, p[:, 1] * 57, p[:, 2] * 33 + who)
            given = {"p": p, "n": n, "way": way, "rgb": rgb, "light": light, "sign": codes(sign) if isinstance(sign, str) else sign, "glow": glow, "size": self.s if size is None else size,
                     "hides": hides, "luck": luck, "sway": sway, "lag": lag, "who": who, "row": row, "u": u, "wet": wet, "between": between}
            self.rows.append(np.concatenate([np.broadcast_to(np.asarray(given[name], "f4"), (m, w) if w > 1 else (m,)).reshape(m, w) for name, w in NAMES.items()], 1))

    def surface(self, shape, rgb, paint=None, tight=1.0, turn=1.0, across=False, long=None, **more):
        """A bent surface. paint(u, v, p, n) may give colour, light, letter and so on for each place."""
        s = self.s * tight
        u, v = skin(shape, s, long)
        p, n, a, b = felt(shape, u, v)
        more = {"rgb": rgb, "size": s * 1.06, **more}
        if paint is not None:
            new = paint(u, v, p, n * turn)
            keep = new.pop("keep", None)
            more |= new
            if keep is not None:
                more = {name: (q[keep] if np.ndim(q) and len(q) == len(u) else q) for name, q in more.items()}
                p, n, a, b = p[keep], n[keep], a[keep], b[keep]
        self.add(p, n * turn, b if across else a, **more)

    def ball(self, at, r, rgb, squash=(1, 1, 1), **more):
        at, squash = np.asarray(at, float), np.asarray(squash, float) * r

        def shape(u, v):
            a, b = u * np.pi, v * 2 * np.pi
            return at + np.column_stack([np.sin(a) * np.cos(b), np.cos(a), np.sin(a) * np.sin(b)]) * squash
        self.surface(shape, rgb, turn=1.0, **more)

    def pipe(self, points, r, rgb, r2=None, **more):
        """A round pipe through these points. r may be a function of u."""
        c = np.asarray(points, float)
        q = np.linspace(0, 1, len(c))
        thick = r if callable(r) else (lambda u: r + ((r if r2 is None else r2) - r) * u)

        def shape(u, v):
            m = np.column_stack([np.interp(u, q, c[:, i]) for i in range(3)])
            d = unit(np.column_stack([np.interp(u + .03, q, c[:, i]) - np.interp(u - .03, q, c[:, i]) for i in range(3)]))
            one = unit(np.cross(d, np.where(np.abs(d[:, 1:2]) < .85, UP, ACROSS)))
            two = np.cross(d, one)
            return m + (one * np.cos(v * 2 * np.pi)[:, None] + two * np.sin(v * 2 * np.pi)[:, None]) * thick(u)[:, None]
        self.surface(shape, rgb, **more)

    def all(self):
        a, out, at = np.concatenate(self.rows).astype("f4"), {}, 0
        for name, w in NAMES.items():
            out[name] = a[:, at:at + w] if w > 1 else a[:, at]
            if name in ("sign", "who", "row"):
                out[name] = out[name].astype("i4")
            at += w
        return out


# ---------------------------------------------------------------------------------------------------------------
# The pond and the garden round it
# ---------------------------------------------------------------------------------------------------------------
def bottom(x, z):
    return -1.55 * smooth(1.02, .62, inside(x, z)) - .12


def pebbles(x, z, size=.30):
    """Which stone lies at a place, how far from its middle, and how far from the gap to the next one."""
    i, j = np.floor(x / size), np.floor(z / size)
    one, two, name = np.full(len(x), 9.0), np.full(len(x), 9.0), np.zeros(len(x))
    ox, oz = np.zeros(len(x)), np.zeros(len(x))
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            cx, cz = i + a + .5 + .8 * (chance(i + a, j + b, 1.0) - .5), j + b + .5 + .8 * (chance(i + a, j + b, 2.0) - .5)
            dx, dz = x / size - cx, z / size - cz
            d = np.hypot(dx, dz)
            first = d < one
            two = np.where(first, one, np.minimum(two, d))
            name, ox, oz = np.where(first, chance(i + a, j + b, 3.0), name), np.where(first, dx, ox), np.where(first, dz, oz)
            one = np.minimum(one, d)
    return name, ox, oz, two - one


def bed(kit):
    """Pebbles on the bottom of the pond."""
    s = kit.s * 1.12
    x, z = (q.ravel() for q in np.meshgrid(np.arange(-4.4, 4.4, s), np.arange(-4.4, 4.4, s * 1.12)))
    x = x + s * .5 * (np.round(z / s / 1.12) % 2)
    keep = inside(x, z) < 1.0
    x, z = x[keep], z[keep]
    name, ox, oz, gap = pebbles(x, z)
    n = unit(np.column_stack([ox * 1.5, np.ones(len(x)), oz * 1.5]))
    round_ = smooth(.02, .22, gap)
    rgb = blend(blend(np.broadcast_to(STONE, (len(x), 3)), WARM * .8, smooth(.72, .80, name)), TEAL, smooth(.30, .22, name) * .6)
    kit.add(np.column_stack([x, bottom(x, z) + .10 * round_, z]), n, ACROSS, rgb, (.10 + .90 * round_) * (.30 + .36 * chance(name * 91, 2.0)) * (.8 + .4 * cloud(x * 6, z * 6)), size=s * 1.05)


def ground(kit):
    """Raked gravel, written in lines that run round the pond, and moss near the water."""
    s, words = kit.s * 1.25, codes("still water runs deep * ")
    for ring in np.arange(1.10, 4.5, s * 1.5 / 3.7):
        a0 = np.linspace(0, 2 * np.pi, 720)
        r0 = shore(a0) * ring
        x0, z0 = r0 * np.cos(a0), r0 * np.sin(a0) / 1.03
        far = np.concatenate([[0], np.cumsum(np.hypot(np.diff(x0), np.diff(z0)))])
        q = np.arange(0, far[-1], s * .98)
        x, z = np.interp(q, far, x0), np.interp(q, far, z0)
        way = unit(np.column_stack([np.interp(q + .05, far, x0) - x, q * 0, np.interp(q + .05, far, z0) - z]) + 1e-9)
        flip = np.where(way[:, 0] < 0, -1.0, 1.0)                            # nobody reads upside down
        i = np.arange(len(q))
        sign = words[np.where(flip > 0, i, -i) % len(words)]
        keep = (x > -13.5) & (x < 13.5) & (z > -13) & (z < 5.6)
        groove = .5 + .5 * np.cos((ring * 3.7) / (s * 6) * 2 * np.pi)
        moss = smooth(.50, .60, .5 * cloud(x * 1.3 + 11, z * 1.3 + 30) + .5 * cloud(x * 3.1 + 40, z * 3.1 + 20)) * smooth(1.55, 1.2, ring) + smooth(1.18, 1.12, ring)
        moss = np.clip(moss, 0, 1)
        rgb = blend(np.broadcast_to(GRAVEL, (len(x), 3)), MOSS, moss)
        y = .10 + .10 * moss * cloud(x * 3, z * 3)
        n = unit(np.column_stack([.5 * (cloud(x * 3 + .2, z * 3) - cloud(x * 3 - .2, z * 3)) * moss * 6, np.ones(len(x)), .35 * np.sin(q * 0 + ring * 40) + moss * 0]))
        light = np.where(moss > .5, .45 + .7 * cloud(x * 5, z * 5), .02 + .80 * groove ** 2)
        kit.add(np.column_stack([x, y, z])[keep], n[keep], (way * flip[:, None])[keep], rgb[keep], light[keep], np.where(moss > .5, 0, sign)[keep], size=s * 1.02)


def rocks(kit):
    """Stones round the water, some with moss on their heads."""
    rng = np.random.default_rng(11)
    a = 0.0
    while a < 2 * np.pi - .05:
        r = .26 + .30 * rng.random() ** 1.5
        a += r * .62 / 3.8
        far = shore(a) * (1.045 + .03 * rng.random())
        at = np.array([far * np.cos(a), -.02 + .05 * rng.random(), far * np.sin(a) / 1.03])
        seed, tall, mossy = rng.random() * 50, .62 + .35 * rng.random(), rng.random() < .55
        flat = np.array([1.15 + .2 * rng.random(), tall, 1.0]) * r
        turn = rng.random() * 3

        def shape(u, v, at=at, flat=flat, seed=seed, turn=turn):
            p, q = np.clip(u, 0, 1) * np.pi * .60, v * 2 * np.pi
            d = np.column_stack([np.sin(p) * np.cos(q), np.cos(p), np.sin(p) * np.sin(q)])
            rough = 1 + .26 * (cloud(d[:, 0] * 1.7 + seed, d[:, 2] * 1.7 + d[:, 1] * 2 + 9) - .5) + .07 * np.round(3 * cloud(d[:, 0] * 3 + seed + 4, d[:, 2] * 3 + d[:, 1] * 3)) / 3
            d = np.sign(d) * np.abs(d) ** .84 * flat * rough[:, None]        # a stone has corners
            c, s = np.cos(turn), np.sin(turn)
            return at + np.column_stack([d[:, 0] * c - d[:, 2] * s, d[:, 1], d[:, 0] * s + d[:, 2] * c])

        def paint(u, v, p, n, seed=seed, mossy=mossy):
            grain = cloud(p[:, 0] * 11 + seed, p[:, 2] * 11 + p[:, 1] * 9)
            crack = np.abs(cloud(p[:, 0] * 4 + seed, p[:, 2] * 4 + p[:, 1] * 5) - .5) < .022
            moss = mossy * smooth(.55, .8, n[:, 1] + .5 * (grain - .5))
            return {"rgb": blend(np.broadcast_to(STONE, (len(u), 3)), MOSS, moss), "light": np.where(crack, .25, .55 + .55 * grain) * (.5 + .5 * smooth(-.05, .10, p[:, 1])), "wet": smooth(.16, .0, p[:, 1])}
        kit.surface(shape, STONE, paint, turn=1.0)


def reeds(kit):
    """Grass and irises between the stones."""
    rng = np.random.default_rng(5)
    for a in (.62, .95, 2.2, 2.55, 3.35, 3.7, 4.15, 5.35, 5.75, 6.05):
        far = shore(a) * 1.10
        for _ in range(20):
            x, z = far * np.cos(a) + rng.normal(0, .13), far * np.sin(a) / 1.03 + rng.normal(0, .13)
            lean, tall, w = rng.normal(0, .35, 2), .5 + .6 * rng.random(), .034 + .020 * rng.random()
            root, luck = np.array([x, .02, z]), rng.random()

            def blade(u, v, root=root, lean=lean, tall=tall, w=w):
                return root + np.column_stack([lean[0] * u ** 1.8 + (v - .5) * 2 * w * (1 - u) ** .6, tall * (u - .22 * u ** 3), lean[1] * u ** 1.8])

            def paint(u, v, p, n, luck=luck):
                return {"light": .8 + 1.0 * u, "rgb": blend(np.broadcast_to(LEAF * .8, (len(u), 3)), CREAM, .35 * u * luck), "sway": .10 * u ** 2, "lag": np.full(len(u), luck * 6)}
            kit.surface(blade, LEAF, paint, hides=0.0)
        for i in range(2 if a in (.95, 2.55, 4.15, 5.75) else 0):            # an iris
            top = np.array([far * np.cos(a) + .16 * i, .92 - .16 * i, far * np.sin(a) / 1.03 + .1 * i])
            kit.pipe([top - UP * .9, top], .012, LEAF, light=.6, hides=0.0, sign="|")
            for q in range(6):
                w = q * np.pi / 3 + i

                def petal(u, v, w=w, top=top, q=q):
                    out = .02 + .17 * u
                    b = (v - .5) * .13 * np.sin(np.pi * np.clip(u, 0, 1) ** .7)
                    return top + np.column_stack([out * np.cos(w) - b * np.sin(w), .05 * u + (.10 * u if q % 2 else -.16 * u ** 2), out * np.sin(w) + b * np.cos(w)])
                kit.surface(petal, colour("#7a5cff"), lambda u, v, p, n: {"light": .5 + .6 * u, "rgb": blend(np.broadcast_to(GOLD, (len(u), 3)), colour("#7a5cff"), smooth(.10, .35, u))}, tight=.7, glow=.12)


def lathe(kit, at, points, rgb, sides=0, **more):
    """A round thing, or one with flat sides: how far out and how high, from bottom to top."""
    r, h = np.asarray(points, float).T
    q = np.linspace(0, 1, len(r))

    def shape(u, v):
        a = v * 2 * np.pi
        flat = np.cos(np.pi / sides) / np.cos((a % (2 * np.pi / sides)) - np.pi / sides) if sides else 1.0
        x = np.interp(u, q, r) * flat
        return at + np.column_stack([x * np.cos(a), np.interp(u, q, h), x * np.sin(a)])
    kit.surface(shape, rgb, turn=-1.0, across=True, **more)


def lantern(kit):
    """A stone lantern. There is a candle in it."""
    def stone(u, v, p, n):
        grain = cloud(p[:, 0] * 13 + 5, p[:, 2] * 13 + p[:, 1] * 11)
        moss = smooth(.5, .85, n[:, 1] + .5 * (grain - .5)) * .4
        return {"rgb": blend(np.broadcast_to(STONE, (len(u), 3)), MOSS, moss), "light": .65 + .5 * grain}
    lathe(kit, LANTERN, [(.0, .0), (.46, .0), (.46, .14), (.36, .22), (.17, .30), (.15, .82), (.20, .90), (.40, 1.02), (.42, 1.12), (.30, 1.14)], STONE, 6, paint=stone)

    def box(u, v, p, n):
        a = v * 6 % 1
        hole = (np.abs(a - .5) < .30) & (np.abs(u - .5) < .36)
        bars = hole & ((np.abs(a - .5) < .035) | (np.abs(u - .5) < .05))
        flame = np.exp(-((a - .5) / .16) ** 2 - ((u - .42) / .26) ** 2)
        return {"rgb": np.where(hole[:, None], WARM, STONE), "light": np.where(hole, .2, .8), "glow": np.where(hole & ~bars, .55 + 1.0 * flame, 0), "sign": np.where(hole, codes("#"), 0)}
    lathe(kit, LANTERN, [(.27, 1.14), (.27, 1.56)], STONE, 6, paint=box)
    lathe(kit, LANTERN, [(.27, 1.56), (.66, 1.55), (.68, 1.62), (.44, 1.74), (.22, 1.92), (.10, 1.98), (.13, 2.06), (.11, 2.16), (.0, 2.27)], STONE, 6, paint=stone)


def fence(kit):
    """The bamboo that brings the water, and the posts it hangs between."""
    for q in (-1, 1):
        at = SPOUT + [1.15, 0, q * .22]
        kit.pipe([at, at + UP * .95], .05, BAMBOO, light=.8, sign="|")
    kit.pipe([SPOUT + [2.6, 1.55, .0], SPOUT + [1.45, 1.30, .0]], .07, BAMBOO, light=.9, sign="=")
    kit.pipe([SPOUT + [2.6, 0, .0], SPOUT + [2.6, 1.7, .0]], .085, BAMBOO, light=.7, sign="|")


def pads(kit):
    """Lily pads. They ride on the rings, see garden()."""
    for i, (x, z, r, notch) in enumerate(PADS):
        def shape(u, v, x=x, z=z, r=r, notch=notch, i=i):
            a = notch + .13 + v * (2 * np.pi - .26)
            q = r * u * (1 + .025 * np.sin(a * 9 + i))
            return np.column_stack([x + q * np.cos(a), .025 + .055 * r * smooth(.84, 1.0, u) + .010 * np.sin(a * 5 + i) * u, z + q * np.sin(a)])

        def paint(u, v, p, n, i=i):
            a = v * 17
            fork = .5 + .20 * smooth(.45, .95, u)
            vein = np.exp(-((a % 1 - fork) / .055) ** 2) + np.exp(-((a % 1 - 1 + fork) / .055) ** 2)
            vein = np.minimum(vein, 1) * smooth(1, .85, u)
            edge = smooth(.90, .97, u)
            old = smooth(.55, .75, cloud(p[:, 0] * 3 + i, p[:, 2] * 3))
            drop = smooth(.965, .985, chance(np.floor(p[:, 0] / .07), np.floor(p[:, 2] / .07), 4.0))
            rgb = blend(blend(np.broadcast_to(LEAF, (len(u), 3)), colour("#b7e06a"), .75 * vein), colour("#c2487a"), .75 * edge)
            return {"rgb": blend(rgb, MOON, drop), "light": (.34 + .22 * cloud(p[:, 0] * 7, p[:, 2] * 7) - .10 * old + .55 * vein + .5 * edge) * (.62 + .55 * u) + .9 * drop,
                    "sign": np.where(vein > .5, codes("-"), 0), "wet": .6, "u": 2.0 + i}
        kit.surface(shape, LEAF, paint, turn=-1.0 if felt(shape, np.array([.5]), np.array([.3]))[1][0, 1] < 0 else 1.0, tight=.9)


# ---------------------------------------------------------------------------------------------------------------
# The lotuses: each petal in two shapes, closed and open
# ---------------------------------------------------------------------------------------------------------------
def lotuses(k):
    kit, opened = Kit(k), []
    for number, (x, z, big, pale) in enumerate(LOTUS):
        rings = ((8, .28, 1.0, .95), (8, .62, .95, .82), (7, 1.0, .82, .66), (5, 1.32, .62, .5))
        for ring, (count, lift, long, wide) in enumerate(rings):
            for i in range(count):
                a = (i + .5 * (ring % 2)) / count * 2 * np.pi + ring * .3 + number

                def petal(u, v, up, cup, a=a, long=long, wide=wide, x=x, z=z, big=big):
                    u = np.clip(u, 0, 1)
                    w = (v - .5) * 2
                    half = wide * .36 * np.sin(np.pi * u ** .72) ** .8 + .02
                    bend = up + (cup - .5) * .9 * u
                    out = .06 + long * u * np.cos(bend)
                    high = .05 + long * u * np.sin(bend) + .34 * half * w ** 2 * (.5 + cup) - .10 * u ** 3
                    b = half * w * (1 - .12 * w ** 2)
                    return np.column_stack([x + big * (out * np.cos(a) - b * np.sin(a)), .06 + big * high, z + big * (out * np.sin(a) + b * np.cos(a))])

                def paint(u, v, p, n, pale=pale, ring=ring, i=i, number=number):
                    w = np.abs(v - .5) * 2
                    lines = .5 + .5 * np.cos(w * 5 * np.pi + .4 * np.sin(u * 6))
                    tip = smooth(.35, 1.0, u)
                    rgb = blend(np.broadcast_to(BLUSH if not pale else PEARL, (len(u), 3)), PINK if not pale else BLUSH, np.clip(tip + .3 * smooth(.7, 1, w), 0, 1))
                    return {"rgb": rgb, "light": (.52 + .28 * lines) * (.45 + .75 * smooth(0, .5, u)) * (1 + .35 * smooth(.86, .97, w)) * (.86 + .28 * ((i + ring) % 2)), "u": np.full(len(u), ring + number * 10.0),
                            "glow": .10 + .08 * tip}
                s = kit.s * .82
                u, v = skin(lambda u, v, petal=petal, lift=lift: petal(u, v, lift, .55), s)
                p, n, way, _ = felt(lambda u, v, petal=petal, lift=lift: petal(u, v, lift, .55), u, v)
                q, m, _, _ = felt(lambda u, v, petal=petal: petal(u, v, 1.38, 1.05), u, v)
                flip = np.where(n[:, 1] < 0, -1.0, 1.0)[:, None]
                kit.add(p, n * flip, way, size=s * 1.06, **paint(u, v, p, n))
                opened.append(np.column_stack([q, m * flip]))
        s, heart = kit.s * .8, np.array([x, .06 + big * .34, z])             # the seed head and the golden threads
        before = sum(map(len, kit.rows))
        kit.ball(heart, big * .15, GOLD, (1, .7, 1), light=.9, glow=.35, tight=.8, u=number * 10 + 4.0)
        a, r = np.arange(60) * 2.399, big * (.16 + .13 * chance(np.arange(60) + 1.0, 4.0))
        p = heart + np.column_stack([r * np.cos(a), .02 + r * .5, r * np.sin(a)])
        kit.add(p, UP, unit(np.column_stack([np.cos(a), a * 0 + .5, np.sin(a)])), GOLD, 1.0, "i", .6, s * 1.2, hides=0.0, u=number * 10 + 4.0)
        new = np.concatenate(kit.rows[-2:])
        opened.append(np.column_stack([(new[:, :3] - heart) * .5 + heart, new[:, 3:6]]))
        assert before + len(new) == sum(map(len, kit.rows))
    closed = np.concatenate(opened).astype("f4")
    return {**kit.all(), "p0": closed[:, :3], "n0": closed[:, 3:]}


# ---------------------------------------------------------------------------------------------------------------
# The animals. Modelled straight: x is how far forward (the body lies behind 0), y how high, z how far to the side
# ---------------------------------------------------------------------------------------------------------------
KOI_LONG, KOI_ROWS = 4.7, 60                                                 # the spine goes on behind the body, for the tail
SMALL = 4                                                                    # so many others swim in the deep
DRAGON_LONG, DRAGON_ROWS = 15.0, 260
WHO_DRAGON, WHO_HEAD, WHO_JAW, WHO_PIPE = 2 + SMALL, 3 + SMALL, 4 + SMALL, 5 + SMALL
ANIMALS = WHO_PIPE + 1
FIRST_ROW = np.array([i * KOI_ROWS for i in range(2 + SMALL)] + [(2 + SMALL) * KOI_ROWS + q for q in (0, DRAGON_ROWS, DRAGON_ROWS + 1, DRAGON_ROWS + 2)])
STEPS = np.array([KOI_LONG / (KOI_ROWS - 1)] * (2 + SMALL) + [DRAGON_LONG / (DRAGON_ROWS - 1), 1e9, 1e9, 1e9])
ROWS = FIRST_ROW[-1] + 1
BODY = 2.45                                                                  # of a koi, without its tail


def scales(back, around, row_long, count):
    """A coat of scales. Gives how bright each place is, and a chance for the scale it lies on."""
    q = back / row_long
    row = np.floor(q)
    v = around * count + .5 * (row % 2)
    x, y = v % 1 - .5, q - row
    edge = y - (1.0 - 1.9 * x ** 2)                                          # each scale ends in a round edge, over the next one
    under = edge > 0
    row, y = np.where(under, row + 1, row), np.where(under, y - 1, y)
    v = around * count + .5 * (row % 2)
    x = v % 1 - .5
    depth = np.clip(1.0 - 1.9 * x ** 2 - y, 0, 1.4)                          # 0 at its edge
    light = .42 + .30 * smooth(.9, .15, depth) + .55 * bump(depth, .10, .10) - .30 * smooth(1.0, 1.35, depth)
    return light, chance(row, np.floor(v), 6.0)


def koi(kit, who, big, kind):
    """One koi. kind 0: white with red patches, 1: gold, 2: a small dark one from the deep."""
    pos = np.array([0, .03, .08, .16, .26, .38, .52, .68, .82, .93, 1.0])
    half = np.array([.03, .125, .195, .265, .325, .345, .310, .215, .125, .074, .062])
    tall = np.array([.02, .075, .135, .210, .270, .300, .275, .205, .130, .090, .080])
    pos_, tight = np.linspace(0, 1, 60), .62 if kind < 2 else .95
    soft = np.convolve(np.pad(np.interp(pos_, pos, half), 2, "edge"), np.ones(5) / 5, "valid"), np.convolve(np.pad(np.interp(pos_, pos, tall), 2, "edge"), np.ones(5) / 5, "valid")

    def wide(u):
        return np.interp(u, pos_, soft[0]) * np.sqrt(np.clip(u / .035, .02, 1))

    def high(u):
        return np.interp(u, pos_, soft[1]) * np.sqrt(np.clip(u / .035, .02, 1))
    plain = (PEARL, GOLD, STONE * .8)[kind]
    fin = (colour("#ffe9d6"), AMBER, STONE * .7)[kind]

    def body(u, v):
        a = v * 2 * np.pi
        return big * np.column_stack([-u * BODY, high(u) * np.cos(a), wide(u) * np.sin(a)])

    def paint(u, v, p, n):
        side = np.abs((v + .5) % 1 - .5) * 2                                 # 0 on the back, 1 at the belly
        coat, one = scales(u * BODY, (v + .5) % 1, .118, 17)
        head = smooth(.245, .225, u + .03 * np.cos(v * 2 * np.pi))
        spots = cloud(u * 5.2 + who * 3 + 2, np.sin(v * 2 * np.pi) * 1.3 + 7)
        if kind == 0:
            red = smooth(.50, .55, spots + .05 * (one - .5)) * smooth(.62, .45, side) * smooth(.10, .15, u) * smooth(.97, .92, u)
            red = np.maximum(red, smooth(.105, .085, np.hypot((u - .135) * 2.45, wide(u) * np.sin(v * 2 * np.pi))) * (side < .5))
            rgb = blend(np.broadcast_to(plain, (len(u), 3)), SCARLET, red)
        elif kind == 1:
            rgb = blend(blend(np.broadcast_to(plain, (len(u), 3)), FLAME, smooth(.42, .02, side) * (.35 + .5 * one)), CREAM, smooth(.6, .9, side))
        else:
            rgb = blend(np.broadcast_to(plain, (len(u), 3)), SCARLET * .8, smooth(.52, .60, spots) * (who % 2))
        light = blend_(coat * (.86 + .28 * one), .72 + .12 * cloud(u * 30, v * 20), head)
        gill = bump(u + .035 * np.cos(v * 2 * np.pi * 1.0), .215, .010) * (side > .12)
        light = light * (1 - .65 * gill) * (1 + .55 * bump(side, .0, .045) * smooth(.2, .3, u))
        light = np.where(bump(side, .50, .02) * (1 - head) > .5, light * .7, light)                                                 # the line along its side
        nostril = (np.hypot((u - .045) * 2.45, np.abs(wide(u) * np.sin(v * 2 * np.pi)) - .035) < .017) & (side < .5)
        return {"rgb": rgb, "light": np.where(nostril, .1, light), "u": u, "sign": np.where((coat > .95) & (head < .5), codes("("), 0)}
    kit.surface(body, plain, paint, turn=-1.0, tight=tight * big ** .3, long=BODY * big, who=who)
    if kind < 2:
        for q in (-1, 1):                                                    # eyes, and the barbels at its mouth
            at = np.array([-.085 * BODY, .080, q * .172]) * big

            def pupil(u, v, p, n, at=at, q=q):
                d = (p - at) / (.044 * big)
                out = np.hypot(d[:, 0] - .10, d[:, 1] * .72 - d[:, 2] * q * .70)                                                      # how far from the middle of the eye
                glint = np.hypot(out - .28, d[:, 0] - .30) < .22
                return {"rgb": np.where((out < .62)[:, None], colour("#16233f"), GOLD if kind == 0 else IVORY), "light": np.where(glint, 2.6, np.where(out < .62, .9, 1.0)), "sign": np.where(out < .62, codes("@"), 0)}
            kit.ball(at, .044 * big, IVORY, paint=pupil, tight=.42, who=who, u=.05)
            for out, long in ((.05, .15), (.075, .22)):
                kit.pipe(big * np.array([(-.06, -.02, q * out), (.03, -.03, q * (out + .07)), (.02 - long * .3, -.05, q * (out + .07 + long * .6))]), .008 * big, plain, light=1.0, tight=.6, hides=0.0, sign="-", who=who, u=.02)

    def rays(w, u, count, thin=.55):
        """The rays of a fin fork on their way to its edge."""
        a = .5 + .5 * np.cos(w * count * 2 * np.pi)
        b = .5 + .5 * np.cos(w * count * 4 * np.pi)
        return smooth(thin, .95, np.where(u < .55, a, np.maximum(a, b)))

    def leaf(shape, count, sway, lag, shine=1.0, sign="-"):
        def veil(u, v, p, n):
            line, rim = rays(v, u, count), np.maximum(smooth(.93, .99, u), smooth(.46, .495, np.abs(v - .5)))
            rgb = blend(np.broadcast_to(fin, (len(u), 3)), (SCARLET, FLAME, plain)[kind], (.55 * smooth(.45, .0, u)) if kind < 2 else u * 0)
            return {"light": shine * (.20 + .55 * line + .45 * rim) * (1.05 - .40 * u), "rgb": rgb, "sway": big * sway * u ** 1.4, "lag": lag + u * 3.4, "u": np.clip(-p[:, 0] / big / BODY, 0, 2) * .62,
                    "sign": np.where(line > .5, codes(sign), 0)}
        kit.surface(shape, fin, veil, tight=tight * 1.05 * big ** .3, who=who, glow=.05)
    for q in (-1, 1):
        def breast(u, v, q=q):                                               # the big ones by its shoulders, like wings
            a, r = .35 + 1.02 * v, u * (.78 - .34 * np.abs(v - .62) ** 1.3 * 2)
            return big * np.column_stack([-.27 * BODY - r * np.cos(a) + .06, -.05 - .10 * r, q * (.24 + r * np.sin(a))])

        def belly(u, v, q=q):
            a, r = .25 + .85 * v, u * (.42 - .20 * np.abs(v - .55))
            return big * np.column_stack([-.56 * BODY - r * np.cos(a), -.10 - .12 * r, q * (.20 + r * np.sin(a))])

        def tail(u, v, q=q):                                                 # two long veils
            long = 1.62 * (1 - .30 * np.abs(v - .55) ** 1.5 * 2)
            mid = .02 + .46 * np.clip(u, 0, 1) ** .85 + .06 * np.sin(u * 5)
            w = (v - .5) * (.07 + .56 * np.sin(np.pi * np.clip(u, 0, 1) ** .62 * .80))
            return big * np.column_stack([-BODY * .985 - u * long, .02 + .05 * np.sin(u * 4 + v * 5) * u, q * (mid + w)])
        leaf(breast, 7, .10, q * .6)
        leaf(tail, 9, .20, q * .5 + 1)
        if kind < 2:
            leaf(belly, 5, .06, q * .6 + 2)

    def sail(u, v):                                                          # the fin on its back leans over a little
        at = .33 + .36 * v
        h = .26 * u * (1 - .75 * v) * smooth(-.02, .12, v)
        return big * np.column_stack([-at * BODY - .20 * u, high(at) * .96 + h * .72, .75 * h + .012])
    leaf(sail, 11, .05, 1.5, 1.15, "/")


def blend_(a, b, k):
    return a + (b - a) * k


def flame_of(kit, root, way, up, long, wide, curl, who, light=1.0, warm=0.0, sway=.10, lag=0.0, u=0.0, tight=.8, first=CRIMSON, last=GOLD):
    """One tuft of fire: a mane, a beard, the crest on the back."""
    root, way, up = np.asarray(root, float), unit(np.asarray(way, float)[None])[0], np.asarray(up, float)
    over = unit(np.cross(way, up)[None])[0]
    up = np.cross(over, way)

    def shape(a, b):
        a = np.clip(a, 0, 1)
        w = (b - .5) * wide * (1 - a) ** .75 * (.55 + 1.6 * a * (1 - a) + .45)
        s = np.sin(a * np.pi * 1.35) * curl
        return root + way * (a * long)[:, None] + over * (w + s * long)[:, None] + up * (.12 * long * np.sin(a * np.pi))[:, None]

    def paint(a, b, p, n):
        line = .5 + .5 * np.cos((b - .5) * 5 * np.pi)
        return {"rgb": blend(blend(np.broadcast_to(first, (len(a), 3)), FLAME, smooth(.05, .45, a + warm)), last, smooth(.45, .95, a + warm)), "light": light * (.40 + .45 * line + .35 * a), "sway": sway * a ** 1.5,
                "lag": lag + a * 2.4, "u": np.full(len(a), u)}
    kit.surface(shape, first, paint, who=who, tight=tight, glow=.14)


def dragon(kit):
    """Its body: scales, plates on the belly, a crest of fire, four legs and a tail like a torch."""
    pos, r = np.array([0, .03, .10, .22, .45, .65, .82, .94, 1.0]), np.array([.24, .235, .25, .305, .325, .29, .20, .10, .035])

    def thick(u):
        return np.interp(u, pos, r)

    def body(u, v):
        a = v * 2 * np.pi
        return np.column_stack([-u * DRAGON_LONG * .93, thick(u) * np.cos(a), thick(u) * np.sin(a)])

    def paint(u, v, p, n):
        side = np.abs((v + .5) % 1 - .5) * 2
        coat, one = scales(u * DRAGON_LONG, (v + .5) % 1, .165, 13)
        belly = smooth(.62, .68, side)
        plate = (u * DRAGON_LONG / .19) % 1
        rgb = blend(blend(np.broadcast_to(GOLD, (len(u), 3)), FLAME, smooth(.60, .0, side) * (.25 + .55 * one)), CREAM, belly)
        rgb = blend(rgb, SCARLET, .8 * smooth(.62, .92, u) * (1 - belly))
        light = blend_(coat * (.80 + .36 * one), .45 + .55 * smooth(.0, .5, plate) * smooth(1.0, .82, plate), belly)
        return {"rgb": rgb, "light": light, "u": u, "sign": np.where((coat > .95) & (belly < .5), codes("("), 0)}
    kit.surface(body, GOLD, paint, turn=-1.0, tight=.80, long=DRAGON_LONG * .93, who=WHO_DRAGON, glow=.10)
    for i, at in enumerate(np.arange(.045, .97, .0205)):                     # the crest
        h = (.17 + .20 * np.sin(np.pi * at) ** .7) * (1 + .18 * (i % 2))
        flame_of(kit, (-at * DRAGON_LONG * .93, thick(at) * .93, 0), (-.75, 1.0, 0), (0, 0, 1), h * 1.5, .20, .10 * (-1) ** i, WHO_DRAGON, 1.0, sway=.05, lag=i * .5, u=at, tight=.72)
    for i in range(9):                                                       # the end of the tail
        a = i / 9 * 2 * np.pi
        flame_of(kit, (-DRAGON_LONG * .925, .02 * np.cos(a), .02 * np.sin(a)), (-1, .34 * np.cos(a), .34 * np.sin(a)), (0, np.cos(a + 1.5), np.sin(a + 1.5)), .85 + .25 * (i % 2), .20, .12, WHO_DRAGON, sway=.16, lag=i, u=1.0)
    for at in (.265, .60):                                                   # legs, stretched out over the water
        for q in (-1, 1):
            x, y = -at * DRAGON_LONG * .93, -.02
            hip, knee, foot = np.array([x, y, q * .24]), np.array([x - .30, y + .16, q * .62]), np.array([x + .10, y + .02, q * .92])
            kit.pipe(spline([hip, knee, foot], 14), lambda u: .125 - .070 * np.clip(u, 0, 1) + .02 * bump(u, .5, .1), GOLD, tight=.72, who=WHO_DRAGON, u=at, glow=.10,
                     paint=lambda u, v, p, n: {"light": scales(u * .9, v, .10, 8)[0], "rgb": blend(np.broadcast_to(GOLD, (len(u), 3)), FLAME, .5 * scales(u * .9, v, .10, 8)[1])})
            flame_of(kit, knee, (-1, .5, q * .5), (0, 1, 0), .42, .16, .1, WHO_DRAGON, sway=.05, u=at)
            for j in range(4):
                a = (j - 1.4) * .52
                way = np.array([np.cos(a), .0, q * np.sin(a) + q * .25])
                kit.pipe(spline([foot, foot + way * .13 + UP * .05, foot + way * .22], 8), .038, GOLD, .026, tight=.6, light=.9, who=WHO_DRAGON, u=at, glow=.10)
                kit.pipe(spline([foot + way * .21, foot + way * .29 + UP * .02, foot + way * .36 - UP * .06], 8), .026, IVORY, .003, tight=.5, light=1.1, who=WHO_DRAGON, u=at, glow=.15)


def dragon_head(kit):
    """Its head, in a frame of its own: x to its nose, y to the top of its head, z to its left."""
    me, big = WHO_HEAD, 1.22
    pos = np.linspace(-.46, .74, 9)
    half = np.array([.18, .31, .345, .315, .235, .195, .215, .215, .10])
    top = np.array([.10, .24, .285, .255, .165, .125, .150, .150, .05])
    low = np.array([.22, .20, .16, .11, .09, .085, .085, .080, .04])

    def even(x, q):
        return np.interp(x, np.linspace(-.46, .74, 60), np.convolve(np.pad(np.interp(np.linspace(-.46, .74, 60), pos, q), 3, "edge"), np.ones(7) / 7, "valid"))

    def skull(u, v):
        x, a = -.46 + 1.20 * np.clip(u, 0, 1), v * 2 * np.pi
        c, s = np.cos(a), np.sin(a)
        end = np.sqrt(np.clip((1 - u) / .10, .0, 1))                         # round at the nose
        y = np.where(c > 0, even(x, top) * np.abs(c) ** .85, -even(x, low) * np.abs(c) ** .7) * end
        z = even(x, half) * np.sign(s) * np.abs(s) ** .80 * end
        brow = .085 * bump(x, .10, .13) * bump(np.abs(z), .20, .075) * (c > 0)
        nose = .075 * bump(x, .60, .075) * bump(np.abs(z), .115, .055) * (c > 0)
        ridge = .030 * bump(z, 0, .045) * (c > 0) * smooth(.62, .3, x)
        cheek = .05 * bump(x, -.12, .16) * bump(y, -.02, .10) * np.sign(z)
        return big * np.column_stack([x, y + brow + nose + ridge, z + cheek])

    def paint(u, v, p, n):
        x, y, z = (p / big).T
        side = np.abs((v + .5) % 1 - .5) * 2
        coat, one = scales(-x + 2, (v + .5) % 1, .105, 15)
        snout = smooth(.16, .30, x)
        wrinkle = .5 + .5 * np.cos((x + .30 * np.abs(z)) * 62)
        light = blend_(coat * (.85 + .3 * one), .62 + .34 * smooth(.4, .9, wrinkle), snout)
        hole = np.hypot((x - .665) / .045, (np.abs(z) - .105) / .038) < 1
        lip = smooth(.60, .66, side) * smooth(.80, .74, side)
        rgb = blend(blend(np.broadcast_to(GOLD, (len(u), 3)), FLAME, (.30 + .45 * one) * (1 - snout) + .25 * snout), CREAM, .75 * lip)
        socket = smooth(1.35, .95, np.hypot((x - .135) / .115, (np.abs(z) - .235) / .085)) * (y > .02)
        roof = side > .80
        rgb = np.where(roof[:, None], CRIMSON, rgb)
        return {"rgb": rgb, "light": np.where(hole, .05, np.where(roof, .35, light * (1 - .80 * socket) + .25 * lip)), "sign": np.where(coat * (1 - snout) > .95, codes("("), 0)}
    kit.surface(skull, GOLD, paint, tight=.60, who=me, glow=.12)

    def eye(q):
        at, r = big * np.array([.150, .150, q * .262]), .088 * big
        look_ = unit(np.array([[.80, .28, q * .62]]))[0]
        side = unit(np.cross(look_, UP)[None])[0]
        up = np.cross(side, look_)

        def shape(u, v):
            a, b = u * 1.45, v * 2 * np.pi
            return at + r * (look_ * np.cos(a)[:, None] + side * (np.sin(a) * np.cos(b))[:, None] + up * (np.sin(a) * np.sin(b))[:, None])

        def iris(u, v, p, n):
            d = (p - at) / r
            x, y, a = d @ side, d @ up, u * 1.45
            slit = np.abs(x) < .20 * np.sqrt(np.clip(1 - (y / .74) ** 2, 0, 1))
            glint = np.hypot(x + .28 * q, y - .34) < .16
            rays = .75 + .25 * np.cos(np.arctan2(y, x) * 14)
            return {"rgb": blend(np.broadcast_to(ICE, (len(u), 3)), colour("#23ffb0"), smooth(.35, .8, a)), "glow": np.where(glint, 2.0, np.where(slit, .0, np.where(a > .92, .12, 1.25 * rays))), "light": .1,
                    "sign": np.where(slit & ~glint, codes("."), codes("@"))}
        kit.surface(shape, ICE, iris, tight=.36, who=me, turn=1.0 if felt(shape, np.array([.4]), np.array([.2]))[1][0] @ look_ > 0 else -1.0)

        def lid(u, v, p, n):                                                 # it covers the top of the eye, and hangs lowest near the nose
            d = (p - at) / r
            x, y = d @ side * -q, d @ up
            low = .34 - .42 * x
            return {"keep": y > low, "light": .34 - .20 * bump(y - low, .0, .10), "rgb": blend(np.broadcast_to(CRIMSON, (len(u), 3)), AMBER, smooth(.1, .5, y - low))}
        r_eye, r = r, r * 1.16
        kit.surface(shape, GOLD, lid, tight=.40, who=me, glow=.04, turn=1.0 if felt(shape, np.array([.4]), np.array([.2]))[1][0] @ look_ > 0 else -1.0)
        r = r_eye
        for i in range(5):                                                   # brows like fire
            flame_of(kit, big * np.array([.20 - .07 * i, .250 + .012 * i, q * (.20 + .022 * i)]), (-.55, .75, q * (.45 + .12 * i)), (1, 0, 0), .26 + .05 * i, .10, .08 * q, me, 1.15, .25, .03, i, tight=.6)
    for q in (-1, 1):
        eye(q)
        # Antlers
        horn = spline(big * np.array([(-.14, .25, q * .14), (-.30, .50, q * .24), (-.44, .74, q * .42), (-.52, 1.00, q * .47), (-.50, 1.22, q * .62)]), 30)
        bone = {"tight": .62, "who": me, "glow": .10, "paint": lambda u, v, p, n: {"light": .55 + .40 * np.cos(u * 46) ** 2 * (1 - u) + .35 * u, "rgb": blend(np.broadcast_to(AMBER * .8, (len(u), 3)), IVORY, smooth(.0, .35, u))}}
        kit.pipe(horn, .064 * big, IVORY, .012, **bone)
        kit.pipe(spline([horn[13], horn[13] + big * np.array([.12, .17, q * .10]), horn[13] + big * np.array([.12, .34, q * .10])], 12), .036 * big, IVORY, .008, **bone)
        kit.pipe(spline([horn[20], horn[20] + big * np.array([-.02, .08, q * .17]), horn[20] + big * np.array([.02, .22, q * .26])], 12), .030 * big, IVORY, .008, **bone)
        # Ears, whiskers
        flame_of(kit, big * np.array([-.24, .14, q * .30]), (-.35, .28, q * 1.0), (1, .2, 0), .42 * big, .24, .06 * q, me, .9, .15, .03, first=AMBER, tight=.6)
        w = spline(big * np.array([(.60, .05, q * .20), (.68, .16, q * .42), (.52, .26, q * .78), (.52, .04, q * 1.12), (.40, -.20, q * 1.40), (.46, -.12, q * 1.74)]), 40)
        kit.pipe(w, .030, GOLD, .006, tight=.62, who=me, glow=.35, sign="=", hides=0.0, paint=lambda u, v, p, n: {"light": 1.0 + 0 * u, "sway": .16 * u ** 1.4, "lag": u * 5 + 2, "rgb": blend(np.broadcast_to(FLAME, (len(u), 3)), CREAM, u)})
        for x, long in ((.60, .17), (.50, .09), (.42, .08), (.34, .08), (.26, .07)):                                                # teeth
            z = float(even(np.array([x]), half)[0]) * .86
            kit.pipe(big * np.array([(x, -.05, q * z), (x + .012, -.05 - long * .6, q * z), (x - .01, -.05 - long, q * z * .95)]), .026 * big * (long / .12) ** .4, PEARL, .003, tight=.45, light=1.2, who=me, glow=.2)
    for i in range(34):                                                      # the mane, in two rows round the back of its head
        a, back = (i % 17 - 8) / 8 * 2.35, i // 17
        c, s = np.cos(a), np.sin(a)
        root = big * np.array([-.36 - .10 * back, .02 + .24 * c, .33 * s])
        flame_of(kit, root, (-.55 - .35 * back, .95 * c + .10, 1.05 * s), (1, 0, 0), big * (.62 + .22 * back + .16 * chance(i + 1.0, 3.0)), .23, .13 * (1 if s > 0 else -1), me, .95, -.05 * back, .10, i * 1.3, tight=.70)
    # The lower jaw, that opens
    me = WHO_JAW

    def jaw(u, v):
        x, a = .86 * u, v * 2 * np.pi
        w = np.interp(x, [0, .2, .45, .7, .86], [.24, .215, .165, .150, .07]) * np.sqrt(np.clip((1 - u) / .10, 0, 1))
        c = np.cos(a)
        return big * np.column_stack([x, np.where(c > 0, .015 * c, .10 * c * (1 - .35 * u)), w * np.sign(np.sin(a)) * np.abs(np.sin(a)) ** .75])

    def gum(u, v, p, n):
        in_ = np.cos(v * 2 * np.pi) > .08
        return {"rgb": np.where(in_[:, None], CRIMSON, GOLD), "light": np.where(in_, .38, .55 + .35 * np.cos(u * 40) ** 2)}
    kit.surface(jaw, GOLD, gum, tight=.62, who=me, glow=.12)

    def tongue(u, v):
        return big * np.column_stack([.10 + .74 * u, .035 + .05 * np.sin(u * 4.2), (v - .5) * .17 * (1 - .75 * u ** 2)])
    kit.surface(tongue, SCARLET, lambda u, v, p, n: {"light": .55 + .5 * np.abs(v - .5) * 2, "sway": .02 * u, "lag": u * 3}, tight=.6, who=me, glow=.35)
    for q in (-1, 1):
        for x, long in ((.76, .13), (.62, .07), (.52, .07), (.42, .06)):
            z = np.interp(x, [0, .2, .45, .7, .86], [.24, .215, .165, .150, .07]) * .88
            kit.pipe(big * np.array([(x, .0, q * z), (x, long, q * z * 1.02)]), .022 * big, PEARL, .003, tight=.45, light=1.2, who=me, glow=.2)
    for i in range(9):                                                       # a beard
        q = (i - 4) / 4
        flame_of(kit, big * np.array([.62 - .30 * abs(q), -.08, .14 * q]), (-.30 + .2 * (1 - abs(q)), -1.0, .55 * q), (1, 0, 0), big * (.40 - .12 * abs(q)), .13, .10 * (-1) ** i, me, .95, .1, .07, i, tight=.65)


def bamboo(kit):
    """The pipe that fills, tips over, and knocks on its stone."""
    def paint(u, v, p, n):
        joint = np.minimum(np.abs(u - .36), np.abs(u - .74)) < .012
        return {"light": np.where(joint, .35, .75 + .25 * np.cos(v * 40)), "rgb": blend(np.broadcast_to(BAMBOO, (len(u), 3)), LEAF, .4 * cloud(u * 9, v * 4)), "sign": codes("=")[0]}
    kit.pipe([(-.95, 0, 0), (1.05, 0, 0)], .095, BAMBOO, tight=.8, who=WHO_PIPE, paint=paint)


def animals(k):
    kit = Kit(k)
    koi(kit, 0, 1.12, 1)
    koi(kit, 1, 1.12, 0)
    for i in range(SMALL):
        koi(kit, 2 + i, .50 + .08 * (i % 3), 2)
    dragon(kit)
    dragon_head(kit)
    bamboo(kit)
    a = kit.all()
    who, x = a["who"], a["p"][:, 0].astype(float)
    many = np.where(who < WHO_DRAGON, KOI_ROWS, np.where(who == WHO_DRAGON, DRAGON_ROWS, 1))
    at = np.clip(-x / STEPS[who], 0, many - 1.001 * (many > 1) - (many == 1))
    row = np.floor(at)
    a["between"] = (at - row).astype("f4")
    a["p"][:, 0] = x + at * STEPS[who]                                       # only what sticks out before the first piece or behind the last
    a["row"] = (FIRST_ROW[who] + row).astype("i4")
    return a


# ---------------------------------------------------------------------------------------------------------------
# The spines, once a frame
# ---------------------------------------------------------------------------------------------------------------
def koi_spine(t, i, mouse, touches):
    """The two koi circle, one behind the other. The body goes where the head has been, and a wave runs through it."""
    back = np.arange(KOI_ROWS) * STEPS[0]
    w = whirl(t)
    turn = -.62 * t - 5.2 * w ** 3 + i * np.pi
    r = 1.82 - .62 * smooth(0, 1, w) + .10 * np.sin(t * .5 + i)
    a = turn + back / r * (1 - .1 * w)
    r = r + .22 * w * back ** 1.2 + .06 * back
    middle = np.array([.75 * mouse[0], 0, -.65 * mouse[1]]) * float(smooth(6, 9, t))
    for age, x, z in touches:                                                # they come to see what fell in
        middle = middle + (np.array([x, 0, z]) * .55 - middle) * float(smooth(0, 1.6, age) * smooth(5.5, 2.4, age) * .6 * (1 - w))
    beat = t * 4.6 + 26 * w ** 3 + i * 2
    wave = (.018 + .085 * np.minimum(back / BODY, 1.35) ** 1.8) * np.sin(beat - back * 2.0)
    come = float(smooth(RISE, RISE + 3.0, t)) if t < BURST else float(1 - .0 * t)
    y = -.36 - 1.15 * (1 - come) + .07 * np.sin(t * .9 + i * 2) + .05 * np.sin(back + t)
    return middle + np.column_stack([(r + wave) * np.cos(a), np.full(KOI_ROWS, 1.0) * y, (r + wave) * np.sin(a) * .93])


def small_spine(t, i):
    """The others go their own way, down in the dark."""
    q = t * (.20 + .03 * i) + i * 1.9 - np.arange(KOI_ROWS) * STEPS[0] / 2.4
    p = np.column_stack([2.5 * np.sin(q + i), np.full(KOI_ROWS, -1.02 - .06 * i), 2.3 * np.sin(q * 1.31 + i * 2.1)])
    return p


def dragon_road(s, t):
    """The way it swims, from the middle outwards: s is how far from the end, where its head is lifted out of the water."""
    ring = smooth(.4, 4.6, s)
    r = .02 + 2.38 * ring + .035 * np.maximum(s - 5, 0)
    a = 2.2 - .10 * np.sin(t * .35) + s / 2.45 + .5 * (1 - ring)
    y = 1.62 * smooth(3.2, .3, s) + smooth(2.6, 5.0, s) * (.24 * np.sin(s * 1.55 - t * 1.5) - .02) - .75 * smooth(14, 17, s)
    return np.column_stack([r * np.cos(a) + .05 * np.sin(t * .9) * smooth(3, 0, s), y, r * np.sin(a) * .95 + .18 * smooth(2.4, 0, s)])


def spines(t, mouse, cam, touches):
    """Where every piece of every animal is: a place and three directions, one row for each."""
    place, one, two, three = (np.zeros((ROWS, 3)) for _ in range(4))
    shadows = []
    for i in range(2 + SMALL):
        p = koi_spine(t, i, mouse, touches) if i < 2 else small_spine(t, i - 2)
        a = FIRST_ROW[i]
        lean = np.array([0, 1.0, 0]) + (np.array([.22, 0, .22]) * -unit(p * [1, 0, 1] + 1e-6) if i < 2 else 0)
        f, u, s = spine(p, np.broadcast_to(lean, p.shape))
        place[a:a + KOI_ROWS], one[a:a + KOI_ROWS], two[a:a + KOI_ROWS], three[a:a + KOI_ROWS] = p, f, u, s
        if i < 2:
            shadows.append((p[2:38:3], .8 * koi_there(t), .30))
    a, n = FIRST_ROW[WHO_DRAGON], DRAGON_ROWS
    go = arrived(t)
    way = np.arange(n) * STEPS[WHO_DRAGON] + (1 - go) * 15.5
    p = dragon_road(way, t)
    lift = smooth(3.0, .6, way)[:, None]                                     # where the neck rises, its back is turned away from you
    f, u, s = spine(p, UP * (1 - lift) + np.array([0, .25, -1.0]) * lift)
    place[a:a + n], one[a:a + n], two[a:a + n], three[a:a + n] = p, f, u, s
    shadows.append((p[::5], .75 * dragon_there(t), .36))
    # Its head looks where it swims, and once it is up, at you
    up = float(smooth(.80, 1.0, go))
    at = p[0] + f[0] * .22
    to = cam[0] + cam[1] * 2.6 * mouse[0] + cam[2] * 2.2 * mouse[1] - at
    to = to / np.linalg.norm(to) - UP * (.36 - .22 * roar(t)) + np.array([.10 * np.sin(t * .7), .05 * np.sin(t * 1.1), 0])
    ahead = f[0] * (1 - up) + to / np.linalg.norm(to) * up
    ahead /= np.linalg.norm(ahead)
    side = np.cross(ahead, UP + np.array([.10 * np.sin(t * .6), 0, -.35 * up]))
    side /= np.linalg.norm(side)
    top = np.cross(side, ahead)
    h, j = FIRST_ROW[WHO_HEAD], FIRST_ROW[WHO_JAW]
    place[h], one[h], two[h], three[h] = at + ahead * .10, ahead, top, side
    gape = .30 + .10 * np.sin(t * 1.3) + .42 * roar(t)
    place[j] = place[h] + (ahead * -.12 - top * .13) * 1.22
    one[j], two[j], three[j] = ahead * np.cos(gape) - top * np.sin(gape), top * np.cos(gape) + ahead * np.sin(gape), side
    # The bamboo
    q = (t - 7.3) % CLACK if t > 7.3 else 9 - max(1.2 - abs(t - DROP + .25), 0) * 0
    first = float(bump(t, DROP - .1, .35))
    dip = -.30 + (.62 * float(smooth(CLACK - .5, CLACK - .05, q) + (1 - smooth(.35, .9, q))) if t > 7.3 else .62 * first)
    b = FIRST_ROW[WHO_PIPE]
    place[b], one[b], two[b], three[b] = SPOUT + [1.15, .82, 0], (-np.cos(dip), -np.sin(dip), 0), (-np.sin(dip), np.cos(dip), 0), (0, 0, 1)
    return [q.astype("f4") for q in (place, one, two, three)], shadows


# ---------------------------------------------------------------------------------------------------------------
# From here on everything runs on the graphics card, for all letters at once
# ---------------------------------------------------------------------------------------------------------------
RAMP = codes(".:-=+*coaeS8%#@")
MOON_WAY = unit(np.array([[-.42, .80, -.30]]))[0]
KEY_WAY = unit(np.array([[-.38, .72, .52]]))[0]
SINKS = np.array([.95, .34, .20])                                            # red light does not get far in water


def held(lit):
    """What is brighter than the screen can show rises more slowly, so it keeps its colour."""
    bright = lit.max(1)
    return lit * ((np.minimum(bright, .8) + np.maximum(bright - .8, 0) * .40) / np.maximum(bright, .001))[:, None], bright


def written(p, way, size, lit, y, cam, facing_, show, solid, front=0.0, sign=None):
    """The last step for all solid things: choose the letter, and put it in its place."""
    xy, near, deep = project(p, cam)
    end, *_ = project(p + way * .02, cam)
    lit, bright = held(lit)
    chosen = look(RAMP, np.rint((.18 + .82 * np.clip(bright, 0, 1) ** .48) * 14 + (y["luck"] - .5) * 1.3).astype(int))
    sign = np.where(y["sign"] > 0, y["sign"], chosen) if sign is None else sign
    steep = np.minimum(1 / np.maximum(facing_, .14), 6.0)
    return Loose(xy, size * near, lit, np.where(show & (bright > .0015), sign, 0), end - xy, rank(deep, front), solid, 9 + 400 * size * 1.25 * np.where(y["hides"] > .5, steep, 0))


def ring_of_light(x, z, t):
    """The first ring brings everything: how much is there, and how close the ring is."""
    far = np.sqrt((x - SPOUT[0]) ** 2 + (z - SPOUT[2]) ** 2)
    q = (t - DROP) * SPREAD - far
    return smooth(-.05, .9, q), bump(q, .12, .20) * float(smooth(DROP, DROP + .2, t))


def glows(t):
    """How bright the candle and the dragon are."""
    return (.80 + .12 * np.sin(t * 9) * np.sin(t * 5.3) + .08 * np.sin(t * 2.1)) * float(smooth(1.6, 3.5, t)), dragon_there(t) * (.75 + .9 * roar(t)) + 1.6 * float(bump(since(t), .12, .30)) * (t > BURST - 1)


def garden(t, y, cam, field, net):
    """Everything that stands still: the bed of the pond, stones, lantern, gravel, grass, and the pads that ride on the rings."""
    p, n = y["p"], y["n"]
    candle, fire = glows(t)
    here, ring = ring_of_light(p[:, 0], p[:, 2], t)
    blow = y["sway"] * (np.sin(t * 1.3 + y["lag"]) + .4 * np.sin(t * 3.1 + y["lag"] * 2))
    p = np.column_stack([p[:, 0] + blow, p[:, 1], p[:, 2]])
    q, w, down = through(p, cam, field)
    floats = y["u"] > 1.5
    q = np.column_stack([q[:, 0], q[:, 1] + np.where(floats, w[:, 0] * .8, 0.0), q[:, 2]])
    n = np.where(floats[:, None], np.column_stack([n[:, 0] - w[:, 1] * .6, n[:, 1], n[:, 2] - w[:, 2] * .6]), n)
    d = unit(q - cam[0])
    facing_ = np.maximum(-dot(n, d), np.where(y["hides"] > .5, -1.0, .4))
    moon = .10 + .55 * np.maximum(dot(n, MOON_WAY), 0)
    to = LANTERN + UP * 1.35 - p
    r2 = dot(to, to)
    warm = np.maximum(dot(n, to) / np.sqrt(r2 + .01), .12) * candle * 1.9 / (.35 + r2)
    from_ = np.array([0, .9, 0.0]) - p
    f2 = dot(from_, from_)
    blaze = np.maximum(dot(n, from_) / np.sqrt(f2 + .01) * .8 + .2, 0) * fire * 1.7 / (1.2 + f2)
    under = down > .06
    light = np.where(under, dancing(net, p[:, 0], p[:, 2], t) * .85 + moon * .34, moon * .62) * (1 - .72 * w[:, 3] * smooth(.05, .3, down))
    shine = y["wet"] * smooth(.80, .97, dot(n, unit((MOON_WAY - np.array([0, -.8, -.5]))[None])[0])) * .5
    lit = y["rgb"] * y["light"][:, None] * (light[:, None] * MOON + warm[:, None] * WARM * 1.5 + blaze[:, None] * AMBER) + shine[:, None] * MOON
    lit = lit * np.exp(-down[:, None] * SINKS) + (down * .012 * (light + .3))[:, None] * TEAL
    lit = lit + y["rgb"] * (y["glow"] * np.where(y["glow"] > .3, candle, 1.0))[:, None]
    far = np.sqrt(p[:, 0] ** 2 + p[:, 2] ** 2)
    lit = lit * (here * (1 - .85 * smooth(4.2, 8.0, far)))[:, None] + (ring * (.05 + .30 * y["light"]))[:, None] * ICE
    show = (facing_ > .02) & (here > .01)
    return written(q, y["way"], y["size"], lit, y, cam, facing_, show, show & (y["hides"] > .5))


def lotus(t, y, cam, field):
    """Closed at first. They open ring after ring, the outer petals first."""
    ring, number = y["u"] % 10, np.floor(y["u"] / 10)
    opens = smooth(0, 1, (t - BLOOM - ring * .45 - number * .6) / 2.6)
    p, n = blend(y["p0"], y["p"], opens), unit(blend(y["n0"], y["n"], opens))
    w = at_water(field, p[:, 0], p[:, 2])
    p = np.column_stack([p[:, 0], p[:, 1] + w[:, 0] * .8, p[:, 2]])
    here, flash = ring_of_light(p[:, 0], p[:, 2], t)
    d = unit(p - cam[0])
    see = -dot(n, d)
    n = n * np.where(see < 0, -1.0, 1.0)[:, None]                            # a petal has two sides
    tone = .30 + .75 * np.maximum(dot(n, KEY_WAY), 0) + .22 * smooth(.7, .1, np.abs(see))
    _candle, fire = glows(t)
    lit = y["rgb"] * (y["light"] * tone * .62 + y["glow"])[:, None] + y["rgb"] * AMBER * (y["light"] * fire * .22)[:, None]
    lit = lit * here[:, None] + (flash * .3)[:, None] * ICE + (bump(opens, .55, .22) * .10)[:, None] * BLUSH
    return written(p, y["way"], y["size"], lit, y, cam, np.abs(see), here > .01, y["hides"] > .5)


def living(t, y, bones, cam, field, net):
    """The koi and the dragon. Every letter is carried by its own piece of spine."""
    place, one, two, three = bones
    a, row = y["p"], y["row"]
    who, back = y["who"], y["u"]
    sway = y["sway"] * np.sin(t * (3.2 + 5 * whirl(t)) - y["lag"])
    after_ = np.where(y["between"] > 0, row + 1, row)
    f, u, s, p = (blend(look(q, row), look(q, after_), y["between"]) for q in (one, two, three, place))
    p = p + f * a[:, 0][:, None] + u * (a[:, 1] + sway * .55)[:, None] + s * (a[:, 2] + sway * .75)[:, None]
    n = f * y["n"][:, 0][:, None] + u * y["n"][:, 1][:, None] + s * y["n"][:, 2][:, None]
    way = f * y["way"][:, 0][:, None] + u * y["way"][:, 1][:, None] + s * y["way"][:, 2][:, None]
    small, beast = (who > 1) & (who < WHO_DRAGON), (who >= WHO_DRAGON) & (who < WHO_PIPE)
    q, _w, down = through(p, cam, field)
    # Each comes and goes in its own way: a line of light runs from head to tail
    koi_, dragon_ = koi_there(t), dragon_there(t)
    after = since(t)
    going = float(smooth(STAYS - .2, STAYS + 2.0, after)) if t > BURST else 0.0
    luck = y["luck"]
    there = np.where(beast, dragon_, np.where(small, float(smooth(4.0, 7.0, t)), np.where(who == WHO_PIPE, 1.0, koi_)))
    front = there * 1.5 - back * .75 * np.where(beast, 0.0, 1.0) - luck * .35
    here = np.where(beast, smooth(0, .25, dragon_ * 1.3 - luck * .8), np.where(who == WHO_PIPE, smooth(0, .8, t - luck), smooth(0, .20, front)))
    line = np.where(beast | (who == WHO_PIPE), 0.0, bump(front, .14, .11) * float(koi_ < .999) * min(koi_ * 20, 1))
    # What is gone turns into sparks that drift up
    loose = np.where(beast, going * (1 - here) * (going < 1), 0.0)
    q = q + loose[:, None] * np.column_stack([np.sin(luck * 90) * .5, .4 + luck, np.cos(luck * 70) * .5])
    d = unit(q - cam[0])
    thin = y["sway"] > 0
    see = -dot(n, d)
    n = np.where((thin & (see < 0))[:, None], -n, n)
    see = np.where(thin, np.maximum(np.abs(see), .15), see)
    key = np.maximum(dot(n, KEY_WAY), 0)
    tone = .16 + .30 * smooth(.02, .30, key) + .48 * smooth(.48, .85, key)
    edge = smooth(.42, .08, see) * smooth(-.2, .5, dot(n, MOON_WAY))
    net_ = dancing(net, p[:, 0] + 1.3, p[:, 2] + .7, t) * smooth(.05, .25, down) * np.maximum(n[:, 1], 0)
    hot = whirl(t) ** 2
    own = y["glow"] * np.where(beast, .8 + .5 * roar(t), 1.0 + 3 * hot)
    lit = y["rgb"] * (y["light"] * (tone * np.where(small, .55, 1.05) + net_ * .75) + own)[:, None]
    lit = lit * np.where(who == WHO_PIPE, .55, 1.0)[:, None] + (edge * np.where(small, .04, .16))[:, None] * MOON
    lit = lit * np.exp(-(np.maximum(down - np.where(small, 0.0, .30), 0) * np.where(small, 1.0, .55))[:, None] * SINKS) + (y["light"] * hot * .55 * bump((back * 2 - t * 2.4) % 1, .5, .22))[:, None] * CREAM
    foam = bump(p[:, 1], .0, .035) * np.where(beast, dragon_, 0.0) * (.4 + .6 * luck)                                             # where the dragon breaks the water
    lit = lit + foam[:, None] * ICE * .8
    lit = lit * here[:, None] + (line * (.3 + luck))[:, None] * ICE + (loose * bump(loose, .3, .25) * 2.0)[:, None] * AMBER
    show = (see > .02) & (here + line + loose > .02)
    return written(q, way, y["size"], lit, y, cam, see, show, show & (here > .55) & (y["hides"] > .5), .02)


def surface(t, y, cam, field):
    """The skin of the water. You only see it where it is not flat: rings catch the moon. And the moon itself lies in it."""
    x, z = y["x"], y["z"]
    w = at_water(field, x, z)
    here, flash = ring_of_light(x, z, t)
    slope = w[:, 1] * .55 + w[:, 2] * -.85
    dark = w[:, 1] * -.55 + w[:, 2] * .85
    glint = smooth(.10, .55, slope) + .25 * smooth(.16, .6, dark)
    line = smooth(.975, 1.0, np.sin(z * 9 + 1.6 * np.sin(x * .9 + t * .25) + 2.2 * cloud(x * .7, z * .8) + t * .35)) * smooth(.52, .72, cloud(x * .8 + t * .10, z * 1.9))   # the lines a calm pond shows
    px, pz = (x - MOON_AT[0] + w[:, 1] * .14) / .84, (z - MOON_AT[2] + w[:, 2] * .14) / .84
    r = np.sqrt(px ** 2 + pz ** 2)
    seas = smooth(.44, .62, cloud(px * 2.4 + 8, pz * 2.4 + 5) * .7 + cloud(px * 6 + 3, pz * 6 + 9) * .3)
    calm = float(smooth(.0, 2.6, t)) * (1 - dragon_there(t))
    moon = smooth(1.02, .97, r) * (.46 - .26 * seas + .22 * bump(r, .96, .06)) * calm
    halo = np.exp(-np.maximum(r - 1, 0) * 2.6) * .05 * calm * smooth(.3, .8, y["luck"])
    lit = (glint * .50 * here + line * .10 * here + moon + halo)[:, None] * MOON + ((flash * .55) * smooth(.1, .6, y["luck"]))[:, None] * ICE
    _candle, fire = glows(t)
    lit = lit + (glint * fire * .7 * np.exp(-(x ** 2 + z ** 2) / 5))[:, None] * AMBER
    to = np.sqrt((x + 2.6) ** 2 + (z + 2.6) ** 2)
    lit = lit + (glows(t)[0] * .55 * bump(to, .0, .9) * smooth(.02, .22, np.abs(w[:, 2])))[:, None] * WARM * here[:, None]                  # the lantern lies in it too
    p = np.column_stack([x, w[:, 0] * .8, z])
    xy, near, deep = project(p, cam)
    end, *_ = project(np.column_stack([x + .02, p[:, 1] + w[:, 1] * .02, z]), cam)
    lit, bright = held(lit)
    sign = np.where(moon > .05, look(RAMP, np.rint((.12 + .80 * np.clip(bright, 0, 1) ** .6) * 14 + (y["luck"] - .5) * 1.5).astype(int)), look(codes("~-=~~=-~"), (y["luck"] * 7.99).astype(int)))
    return Loose(xy, y["size"] * near, lit, np.where(bright > .015, sign, 0), end - xy, rank(deep, .0), False, 9)


def sentence(t, y, cam, field):
    """What the old story says, on a ring round the dragon."""
    a = since(t) - COMES - .9 if t > BURST else -1.0
    show = smooth(0, .5, a * 1.0 - y["late"] * 1.7) * float(1 - smooth(STAYS - COMES - 2.4, STAYS - COMES - 1.2, a))
    grow = 1 - .25 * float(np.exp(-max(a, 0) * 1.6))
    x, z = y["r"] * grow * np.cos(y["a"]), y["r"] * grow * np.sin(y["a"]) * .97
    w = at_water(field, x, z)
    p = np.column_stack([x + w[:, 1] * .05, .06 + w[:, 0], z + w[:, 2] * .05])
    way = np.column_stack([-np.sin(y["a"]) * y["turn"], y["a"] * 0, np.cos(y["a"]) * y["turn"] * .97])
    xy, near, deep = project(p, cam)
    end, *_ = project(p + way * .03, cam)
    light = show * (.95 + .9 * bump((a * .42 - y["late"]) % 1.6, .2, .10))
    return Loose(xy, y["size"] * near, light[:, None] * (CREAM * .55 + GOLD * .45), y["sign"], end - xy, rank(deep, 2.0), show > .3, 9)


def drifting(t, cam, k):
    """Petals that come down and stay on the water, fireflies, the water from the pipe, and the splash."""
    air, late = cam, since(t)
    i = np.arange(26)
    b, c, e = (chance(i + 1.0, q) for q in (31, 32, 33))
    life = t * .055 + b
    turn_, q = np.floor(life), life % 1
    r, w = 1.0 + 2.5 * chance(i + 1.0, turn_ % 61 + 2), 6.283 * chance(i + 1.0, turn_ % 53 + 9)
    fall = np.clip(q / .34, 0, 1)
    y = 3.6 * (1 - fall) + .035
    x, z = r * np.cos(w) + (1 - fall) * (1.2 + .5 * np.sin(t * 1.7 + e * 9)) + .25 * np.maximum(q - .34, 0), r * np.sin(w) - (1 - fall) * .8 + .30 * np.maximum(q - .34, 0)
    show = float(smooth(4.5, 7, t)) * np.sin(np.pi * np.clip(q, 0, 1)) ** .35
    m, j = (g.ravel() for g in np.meshgrid(np.arange(30), i))                # a petal is thirty letters
    v = np.sqrt((m + .5) / 30)
    o = m * 2.39996
    spin = e[j] * 6.3 + t * (1.6 * (1 - fall[j]) + .10) + 3 * b[j]
    lx, lz = .115 * v * np.cos(o) * (1 + .35 * np.cos(o)), .070 * v * np.sin(o)
    roll = (1 - fall[j]) * np.sin(t * 2.6 + c[j] * 6)
    p = np.column_stack([x[j] + lx * np.cos(spin) - lz * np.sin(spin), y[j] + lz * roll * 1.2 + .015 * v, z[j] + lx * np.sin(spin) + lz * np.cos(spin)])
    rgb = blend(np.tile(PINK, (len(j), 1)), BLUSH, .35 + .6 * v)
    xy, near, deep = project(p, air)
    petals = Loose(xy, .036 * max(k, .85) * near, rgb * (.62 * show[j] * (.6 + .5 * v))[:, None], look(codes("ooec"), (m % 4).astype(int)), np.zeros((len(j), 3)), rank(deep, .05), False, 9)
    # Fireflies over the grass
    i = np.arange(44)
    b, c, e = (chance(i + 1.0, q) for q in (41, 42, 43))
    r, w = 3.1 + 2.6 * b, 6.283 * c + .10 * np.sin(t * .5 + e * 9)
    p = np.column_stack([r * np.cos(w) + .25 * np.sin(t * .8 + e * 20), .5 + 1.0 * e + .2 * np.sin(t * 1.1 + b * 30), r * np.sin(w) + .25 * np.cos(t * .7 + b * 20)])
    xy, near, deep = project(p, air)
    pulse = smooth(.25, 1, np.sin(t * (1.1 + e) + b * 40)) * float(smooth(5, 8, t))
    flies = Loose(xy, .050 * near, pulse[:, None] * (colour("#d8ff5a") * 1.2), codes("*")[0], np.zeros((44, 3)), rank(deep), False, 9)
    # The thread of water from the pipe, and the first drop
    i = np.arange(60)
    q = (chance(i + 1.0, 3) + t * 1.9) % 1
    tip = SPOUT + [1.45, 1.27, 0]
    p = np.column_stack([tip[0] - .10 * q, tip[1] - .42 * q ** 1.5, tip[2] + .03 * (chance(i + 1.0, 5) - .5)])
    pour = float(smooth(2.5, 4, t)) * .5 + 0 * q
    own = np.clip((t - DROP + .42) / .42, 0, 1)
    one = np.array([[SPOUT[0], .9 * (1 - own ** 2) + .02, SPOUT[2]]]) + np.column_stack([np.zeros(5), np.arange(5) * .05, np.zeros(5)])
    p, light = np.concatenate([p, one]), np.concatenate([pour, np.full(5, 1.2 if 0 < own < 1 else 0.0)])
    away = (t - 7.3) % CLACK if t > 7.3 else 9.0                             # and what runs out when it tips
    m = np.arange(40)
    q = np.clip(away - m * .008, 0, 1.0)
    out = np.column_stack([SPOUT[0] + .22 - .25 * q + .03 * np.sin(m), np.maximum(.52 - 4.0 * q ** 2, .02), SPOUT[2] + .05 * np.cos(m * 2.0)])
    p, light = np.concatenate([p, out]), np.concatenate([light, np.where((away < .5) & (q > 0), .7, 0.0)])
    xy, near, deep = project(p, air)
    thread = Loose(xy, .032 * near, light[:, None] * ICE, codes("|")[0], np.zeros((len(p), 3)), rank(deep), False, 9)
    # The burst: water thrown up in a crown
    i = np.arange(1500)
    b, c, e = (chance(i + 1.0, q) for q in (51, 52, 53))
    again = np.where(i % 3 == 0, COMES - .75, 0.0)                           # and a smaller one when its head comes up
    q = np.maximum((late if t > BURST else -1.0) - again - e * .22, 0)
    w, out, high = 6.283 * b, .35 + (.4 + 1.7 * c) * q * np.where(again > 0, .55, 1.0), (2.6 + 3.2 * e * (1 - .4 * c)) * np.where(again > 0, .7, 1.0)
    y = high * q - 4.9 * q ** 2
    p = np.column_stack([out * np.cos(w + .5 * q), np.maximum(y, .02), out * np.sin(w + .5 * q)])
    light = np.where((q > 0) & (y > 0), 1.0, 0.0) * np.exp(-q * .9) * (.4 + .8 * c)
    xy, near, deep = project(p, air)
    splash = Loose(xy, (.030 + .03 * b) * near, light[:, None] * blend(np.tile(ICE, (1500, 1)), CREAM, b), look(codes("*o.+:'"), (c * 5.99).astype(int)), np.zeros((1500, 3)), rank(deep), False, 9)
    return petals, flies, thread, splash


# ---------------------------------------------------------------------------------------------------------------
# Putting it together, 60 times a second
# ---------------------------------------------------------------------------------------------------------------
@kept
def plan(k):
    kit = Kit(k)
    for part in (bed, ground, rocks, reeds, lantern, fence, pads):
        part(kit)
    s = kit.s * .98
    x, z = (q.ravel() for q in np.meshgrid(np.arange(-4.2, 4.2, s), np.arange(-4.2, 4.2, s * 1.15)))
    keep = inside(x, z) < .99
    x, z = x[keep].astype("f4"), z[keep].astype("f4")
    skin_ = {"x": x, "z": z, "luck": chance(x * 91, z * 57).astype("f4"), "size": np.full(len(x), s * 1.04, "f4")}
    rows = []
    for text, far, second in ((SAYS[0], 2.80, 0), (SAYS[1], 3.36, 1)):
        i = np.arange(len(text))
        rows.append(np.column_stack([np.pi / 2 - (i - (len(text) - 1) / 2) * (.172 + .080 * second) / far, np.full(len(i), far), codes(text), np.full(len(i), -1.0), i / len(text) * .5 + second * .5, np.full(len(i), .19 + .08 * second)]))
    a = np.concatenate(rows).astype("f4")
    words = {"a": a[:, 0], "r": a[:, 1], "sign": a[:, 2].astype("i4"), "turn": a[:, 3], "late": a[:, 4], "size": a[:, 5]}
    return on_card({"garden": kit.all(), "lotus": lotuses(k), "living": animals(k), "skin": skin_, "net": net_of_light(), "words": words})


def draw(t, mouse, k):
    p, t, mouse = plan(k), float(t), touch(mouse)
    cam = camera(t, mouse)
    touches = [(age, *np.clip(craft.reached(cam, x, y, LENS, floor=0.0)[[0, 2]], -4, 4)) for age, x, y in mouse.strikes if age < 6]
    bones, shadows = spines(t, mouse, cam, touches)
    field = water(t, shadows, float(smooth(0, 1, t)), touches).astype("f4")
    layers = [garden(t, p["garden"], cam, field, p["net"]), lotus(t, p["lotus"], cam, field), living(t, p["living"], bones, cam, field, p["net"]), surface(t, p["skin"], cam, field),
              sentence(t, p["words"], cam, field), *drifting(t, cam, k),
              *craft.sparks(mouse, [ICE, "#dff4ff", "#8fc8ff"], k, many=36, reach=.26, fall=.30, over=.9, size=.020, signs="o.'")]
    return Stack(layers, step=.0150 * k, give=(.12, .5, .15, .4, .5))


#> 13.6
scene = Scene(seconds=SECONDS, background="black", letters=70)
pond = scene.add(Letters(draw=draw, plan=plan, finest=.42))
scene.mouse.follow(pond)
scene.camera.place(at=(0, 0, 7), look=(0, 0, 0), zoom=20.25)
scene.ending("dissolve", over=1.2)
scene.play()
