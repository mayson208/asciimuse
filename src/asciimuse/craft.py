"""The craft of a written-out piece: small maths, light, letters for each material, surfaces, motion and entrances.

A script still decides every letter itself. These are the tools it does that with, so that each piece
does not have to write them again. All of them take numpy arrays, and letters on the graphics card as well.
The numbers in here were found by measuring what looks good.
"""
import numpy as np

from .engine.card import Lazy, at_once, look, on_card, rows_at_once
from .engine.geo import Loose
from .engine.kept import kept  # noqa: F401  (for scripts)
from .script.touch import Touch, touch  # noqa: F401  (for scripts)

DEPTH = 500                   # steps of order in one unit of depth: 24 of them, .05, is far enough apart for a dark gap


# ---------------------------------------------------------------------------------------------------------------
# Small maths
# ---------------------------------------------------------------------------------------------------------------
def smooth(a, b, x):
    """0 below a, 1 above b, and a soft step between them."""
    if (quick := at_once("smooth", a, b, x)) is not None:
        return quick
    x = np.clip((x - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


def bump(x, middle, wide):
    """A soft hill of height 1."""
    if (quick := at_once("bump", x, middle, wide)) is not None:
        return quick
    return np.exp(-((x - middle) / wide) ** 2)


def chance(*seed):
    """A number from 0 to 1 that looks random, but is always the same for the same seed."""
    n = sum(s * k for s, k in zip(seed, (127.1, 311.7, 74.7), strict=False))
    return np.modf(np.abs(np.sin(n) * 43758.5453))[0]


def cloud(x, y, chance=chance):
    """Soft hills between 0 and 1: chance at whole numbers, blended in between."""
    i, j = np.floor(x), np.floor(y)
    u, v = x - i, y - j
    u, v = u * u * (3 - 2 * u), v * v * (3 - 2 * v)
    low = chance(i, j) * (1 - u) + chance(i + 1, j) * u
    high = chance(i, j + 1) * (1 - u) + chance(i + 1, j + 1) * u
    return low * (1 - v) + high * v


SPOTS = on_card(chance(*np.divmod(np.arange(4096), 64)).astype("f4"))


def spot(i, j):
    """The same chance, looked up instead of worked out. For whole numbers from 0 to 63."""
    return look(SPOTS, (i * 64 + j).astype(int))


def remembered(curve):
    """Work a curve out once at a great many places between 0 and 1. After that it only has to be looked up."""
    table = on_card(curve(np.linspace(0, 1, 16385)))
    return lambda s: look(table, (np.clip(s, 0, 1) * 16384 + .5).astype(int))


# ---------------------------------------------------------------------------------------------------------------
# Colour
# ---------------------------------------------------------------------------------------------------------------
WHITE = np.array([1.0, .95, .92])


def colour(name):
    """"#ff2418" as light: red, green, blue."""
    plain = str(name).removeprefix("#")
    plain = "".join(c * 2 for c in plain) if len(plain) == 3 else plain
    try:
        return np.array([int(plain[i:i + 2], 16) / 255 for i in range(0, 6, 2)] if len(plain) == 6 else int("no")) ** 2.2
    except ValueError:
        raise ValueError(f"'{name}' is not a colour. It needs six signs from 0 to f, like #ff2418.") from None


def blend(a, b, k):
    if (quick := rows_at_once("blend", a, b, k)) is not None:
        return quick
    k = k if hasattr(k, "shape") else np.asarray(k, "f4")
    return a + (b - a) * (k[..., None] if len(k.shape) else k)


def chosen_ones(keep, n):
    """What a paint says about keep, one True or False for each of n letters. None: all of them."""
    return None if keep is None else np.array(np.broadcast_to(keep, n), bool)


def ladder(*colours):
    """A row of colours to walk through with on(). Worked out once."""
    c, k = np.array(colours, float), np.linspace(0, len(colours) - 1, 256)
    return on_card(np.column_stack([np.interp(k, np.arange(len(c)), c[:, i]) for i in range(3)]).astype("f4"))


def on(ladder, k):
    """The colour at k, from 0 to 1."""
    return look(ladder, (np.clip(k, 0, 1) * 255).astype(int))


# ---------------------------------------------------------------------------------------------------------------
# Letters. Every material is written in its own, from almost nothing to full.
# ---------------------------------------------------------------------------------------------------------------
LETTERS = {
    "petal": " .,:;ictosaeS&8@",      # round and soft
    "leaf": " .,'\"vyrxYVkXW%",       # they fork, like veins
    "stem": " .:;|il1tfIHBM",         # upright
    "water": " .-~=~cszoeS&",         # they lie flat
    "stone": " .:-=+tLTEH#MW",        # corners and courses
    "energy": " .:/+x*01%#@",         # sparks and digits
    "skin": " .:;i1tcoeaS0#@",
}


def codes(text):
    return np.frombuffer(text.encode("ascii"), "u1").astype(int) - 32


def pick(ramp, light, jitter=0.0):
    """The letter that carries this much light. ramp is a material from LETTERS, or your own row of letters."""
    ramp = codes(LETTERS.get(ramp, ramp))
    return look(ramp, np.rint(np.clip(light, 0, 1) * (len(ramp) - 1) + jitter).astype(int))


# ---------------------------------------------------------------------------------------------------------------
# Three numbers for each letter: a place or a direction in space. x runs right, y up, z towards you.
# ---------------------------------------------------------------------------------------------------------------
def dot(a, b):
    if (quick := rows_at_once("dot", a, b)) is not None:
        return quick
    return a[:, 0] * b[..., 0] + a[:, 1] * b[..., 1] + a[:, 2] * b[..., 2]


def cross(a, b):
    if (quick := rows_at_once("cross", a, b)) is not None:
        return quick
    return np.column_stack([a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1], a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2], a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]])


def unit(a):
    if (quick := rows_at_once("unit", a)) is not None:
        return quick
    return a / np.sqrt(np.maximum(dot(a, a), 1e-24))[:, None]


def turned(p, *turns):
    """Turn places around the middle. turns: (axis 0 to 2, angle), one after the other. An angle may differ for each letter."""
    q = [p[:, 0], p[:, 1], p[:, 2]]
    for axis, angle in turns:
        i, j = (axis + 1) % 3, (axis + 2) % 3
        c, s = np.cos(angle), np.sin(angle)
        q[i], q[j] = q[i] * c - q[j] * s, q[i] * s + q[j] * c
    return np.column_stack(q)


def standing(places, *turns):
    """How things stand this moment: where the three directions of each point after these turns, and its place. Work it out
    once a frame, look the rows up for each letter, and let carried() take the letter along. Much quicker than turning letters."""
    return *(turned(np.tile(axis, (len(places), 1)), *turns) for axis in np.eye(3)), np.asarray(places, float)


def carried(p, stand):
    """From a thing of its own to its place in the scene. stand comes from standing()."""
    return p[:, 0][:, None] * stand[0] + p[:, 1][:, None] * stand[1] + p[:, 2][:, None] * stand[2] + stand[3]


def arc(u, long, start, bend):
    """A line that starts at an angle and keeps bending. Returns how far out and how high it is."""
    bend = bend + .001
    return long * (np.cos(start) - np.cos(start + bend * u)) / bend, long * (np.sin(start + bend * u) - np.sin(start)) / bend


def spline(points, many=40):
    """A smooth line through a few places: a branch, a horn, a whisker."""
    p = np.asarray(points, float)
    q = np.concatenate([[2 * p[0] - p[1]], p, [2 * p[-1] - p[-2]]])
    u = np.linspace(0, len(p) - 1 - 1e-6, many)
    i = u.astype(int)
    f = (u - i)[:, None]
    a, b, c, d = q[i], q[i + 1], q[i + 2], q[i + 3]
    return .5 * (2 * b + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f ** 2 + (3 * b - a - 3 * c + d) * f ** 3)


def spine(p, up):
    """Three directions for every place along a spine, from the head back: forward, up, and to its left."""
    f = np.empty_like(p)
    f[1:-1], f[0], f[-1] = p[:-2] - p[2:], p[0] - p[1], p[-2] - p[-1]
    f = f / np.maximum(np.linalg.norm(f, axis=1), 1e-9)[:, None]
    side = np.cross(f, up)
    side /= np.maximum(np.linalg.norm(side, axis=1), 1e-9)[:, None]
    return f, np.cross(side, f), side


def camera(eye, aim):
    """A camera at eye that looks at aim, for project(): its place, right, up and ahead."""
    eye = np.asarray(eye, float)
    ahead = np.asarray(aim, float) - eye
    ahead = ahead / np.linalg.norm(ahead)
    right = np.array([-ahead[2], 0, ahead[0]])
    right = right / np.linalg.norm(right)
    return eye, right, np.cross(right, ahead), ahead


def project(p, cam, lens=2.7):
    """Places in space through that camera: where on the screen, how much larger things are there, and how far away they are."""
    eye, right, up, ahead = cam
    d = p - eye
    deep = np.maximum(dot(d, ahead), .5)
    near = lens / deep
    return np.column_stack([dot(d, right) * near, dot(d, up) * near]), near, deep


def seen(p, away=7.0):
    """Where a place lands on the flat screen when you look from this far away."""
    near = away / (away - p[:, 2])
    return np.column_stack([p[:, 0] * near, p[:, 1] * near]), near


# ---------------------------------------------------------------------------------------------------------------
# Surfaces. shape(u, v) gives a place in space: u runs from root to tip, v from edge to edge, -1 to 1.
# ---------------------------------------------------------------------------------------------------------------
def sheet(k, long, wide, width=None, seed=0, close=1.0):
    """Letters in rows that run from root to tip. width(u) is half the width there, from 0 to 1. Where the sheet is narrow
    some rows stop, each at a place of its own, so the letters never crowd. Returns u, v, and a chance for each letter."""
    n = max(int(wide / (.0225 * k * close)) // 2 * 2, 2)
    row, u = np.meshgrid(np.arange(-n, n + 1), np.arange(.012, 1, .0150 * k * close / long), indexing="ij")
    row, u = row.ravel(), u.ravel()
    if width is not None:
        half = np.clip(width(u), 1e-3, 1)
        # Of every eight rows one goes on the longest, then one more, then two more, then the other four.
        rank = np.select([row % 8 == 0, row % 4 == 0, row % 2 == 0], [0, .25, .5], 1.0)
        keep = half > rank * (.46 + .14 * chance(row, seed + 1.0))
        row, u = row[keep], u[keep]
    return u, row / n, chance(u * 83, row * .47, seed + 1.0)


def surface(shape, u, v, e=.012):
    """What a letter has to know about its place: where it is, which way the surface faces, and which way u runs."""
    p = shape(u, v)
    along, over = shape(u + e, v) - p, shape(u, v + e) - p
    return p, unit(cross(over, along)), unit(along)


def facing(n):
    """The side of a thin sheet that you see, and True where that is its back."""
    back = n[:, 2] < 0
    return n * np.where(back, -1.0, 1.0)[:, None], back


# ---------------------------------------------------------------------------------------------------------------
# Light. Three clear tones and a bright rim, like a drawing. Smooth light turns into speckle once it is letters.
# ---------------------------------------------------------------------------------------------------------------
SUN, BEHIND = np.array([-.45, .62, .64]), np.array([.70, .35, -.62])


def shade(n, sun=SUN, soft=.10, wrap=.0):
    """Shadow, body and light as one number: .14, .50 or .86, with a soft step between. wrap lets light through thin things."""
    d = dot(n, np.asarray(sun) / np.linalg.norm(sun)) * (1 - wrap) + wrap
    return .14 + .36 * smooth(.16 - soft, .16 + soft, d) + .36 * smooth(.70 - soft, .70 + soft, d)


def rim(n, behind=BEHIND, thin=.45):
    """Light from behind that comes round the edge. It gives dark things a shape."""
    b = np.asarray(behind) / np.linalg.norm(behind)
    return smooth(1 - thin, 1.0, 1 - np.abs(n[:, 2])) * smooth(-.25, .55, dot(n, b * [1, 1, 0]))


def hot(rgb, light, white=.85):
    """Colour times light. Only the very brightest goes to white, so everything around it keeps its colour, and light above
    .75 rises more slowly. Otherwise bright parts next to each other run together in one white spot."""
    held = np.minimum(light, .75) + np.maximum(light - .75, 0) * .45
    return blend(rgb, WHITE, white * smooth(.86, 1.25, light)) * held[:, None]


# ---------------------------------------------------------------------------------------------------------------
# The small things that belong to one material. u and v as above. Each gives 0 to 1.
# ---------------------------------------------------------------------------------------------------------------
def midrib(u, v, wide=.09):
    """The ridge from root to tip."""
    return np.exp(-(v / (wide * (1.25 - u))) ** 2) * smooth(1.0, .72, u)


def veins(u, v, count=9, slant=.55, thin=.80):
    """Side veins that leave the midrib and bend towards the tip."""
    a = np.abs(v)
    return smooth(thin, .99, np.cos((u - slant * a ** 1.25) * count * 2 * np.pi)) * smooth(.03, .14, a) * smooth(1.0, .70, a)


def fibres(u, v, count=7, wave=.05, seed=0.0):
    """Fine lines from root to tip that spread with the petal and wander a little."""
    return .5 + .5 * np.cos((v + wave * np.sin(u * 7 + seed)) * count * np.pi)


def edge(u, v, wide=.09, tip=.05):
    """The outermost rows, and the tip."""
    return np.maximum(smooth(1 - wide * 1.6, 1 - wide * .4, np.abs(v)), smooth(1 - tip * 1.6, 1 - tip * .5, u))


# ---------------------------------------------------------------------------------------------------------------
# Motion. Nothing moves in step: each part follows the one it hangs on, a moment later.
# ---------------------------------------------------------------------------------------------------------------
def gust(t, place=0.0, strength=1.0):
    """The wind at a place, as it passes: a calm breath, and now and then a real gust."""
    a = t - np.asarray(place, "f4") * .55 if not isinstance(place, Lazy) else t - place * .55
    calm = .30 * np.sin(a * .9) + .16 * np.sin(a * 2.3 + 1)
    return strength * (calm + .85 * np.exp(-((a % 6.7 - 3.1) / .55) ** 2))


def grown(t, start, over, spring=.12):
    """0 before start, 1 at the end. It goes a little too far first and settles, unless spring is 0."""
    k = np.clip((t - start) / over, 0, 1)
    soft = k * k * (3 - 2 * k)
    return soft + spring * np.sin(np.pi * np.clip((t - start) / over * 1.0 - .72, 0, 1) / .9) * soft * np.exp(-3 * np.maximum((t - start) / over - 1, 0))


def follow(t, u, speed=1.6, lag=1.5, seed=0.0):
    """A sway that travels from the root to the tip, and is widest at the tip."""
    return (np.sin(t * speed - u * lag + seed) + .35 * np.sin(t * speed * 2.3 - u * lag * 2 + seed * 1.7)) * u ** 1.5


def felt(mouse, rise=.05, fade=.8, strikes=False):
    """How strongly the last clicks are still felt, from 1 to 0: one number for each. strikes: only those that are not close together,
    for what lights up the whole picture. Then there are three."""
    age = np.array([c[0] for c in (mouse.strikes if strikes else mouse.last())])
    return (1 - np.exp(-age / rise)) * np.exp(-age / fade)


def near(mouse, x, y, wide=.3, rise=.05, fade=.8):
    """The same at places in the picture: the warmth around every click, 0 to 1."""
    total = x * 0
    for power, (_, cx, cy) in zip(felt(mouse, rise, fade), mouse.last(), strict=True):
        total = total + float(power) * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / wide ** 2)
    return np.clip(total, 0, 1)


def reached(cam, x, y, lens=2.7, floor=None, deep=7.0):
    """The place in space behind a place in the picture: on the ground of that height, or else so far away. The other way of project()."""
    eye, right, up, ahead = cam
    way = ahead + right * (x / lens) + up * (y / lens)
    if floor is not None and way[1] * (floor - eye[1]) > 0:
        deep = min((floor - eye[1]) / way[1], 60.0)
    return eye + way * deep


FLUNG = np.random.default_rng(77).random((997, 5)).astype("f4")


def sparks(mouse, colours, k, many=70, reach=.55, fall=.35, over=1.7, size=.020, signs="*+.", drift=0.0, order=99999):
    """What flies off where someone clicks: sparks, seeds or petals. They shoot out, slow down, sink by fall, and go out one by one.
    drift carries them aside. colours: a few, and every spark takes one. A list: empty as long as nobody clicks."""
    clicks = [c for c in mouse.clicks if c[0] < over * 1.3]
    if not clicks:
        return []
    colours, parts, marks = np.array([colour(c) if isinstance(c, str) else c for c in colours]), [], codes(signs)
    for age, x, y in clicks:
        own = int(abs(x * 7919 + y * 104729) * 100)                          # a click keeps its own sparks, also when others follow
        a, b, c, d, e = FLUNG[(own + np.arange(many)) % len(FLUNG)].T
        life, way = over * (.55 + .75 * b), a * 6.2832
        s = np.clip(age / life, 0, 1)
        out = reach * (.18 + .82 * c ** .7) * (1 - np.exp(-age * 3.4))
        px = x + np.cos(way) * out + (drift * s + .035 * np.sin(age * 5 + d * 40)) * s
        py = y + np.sin(way) * out * .92 - fall * s * s * (.6 + .8 * d)
        light = smooth(0, .06, age + .02) * (1 - s) ** 1.3 * (.75 + .5 * np.sin(age * (5 + 5 * e) + d * 30) ** 2)
        rgb = blend(colours[(e * len(colours)).astype(int) % len(colours)], WHITE, .75 * np.exp(-age * 5))
        parts.append((np.column_stack([px, py, 0 * px]), rgb * light[:, None], marks[(d * len(marks)).astype(int) % len(marks)],
                      np.column_stack([np.cos(way + age * (b - .5) * 6), np.sin(way + age * (b - .5) * 6), 0 * px])))
    at, rgb, sign, way = (np.concatenate(q) for q in zip(*parts, strict=True))
    return [Loose(at, size * max(k, .6), rgb, sign, way, order)]


def landing(t, start, xy, light, luck, over=.8, reach=1.2):
    """Letters fly in from the dark and land white-hot. start may differ for each letter. Returns places and light."""
    k = smooth(start, start + over, t)
    turn, far = luck * 6.283, (1 - k) ** 2 * reach
    flash = np.exp(-((t - start - over * .9) / (over * .22)) ** 2) * light.max(1)
    xy = np.column_stack([xy[:, 0] + np.cos(turn) * far, xy[:, 1] + np.sin(turn) * far])
    return xy, light * k[:, None] + WHITE * (flash * .7)[:, None]


# ---------------------------------------------------------------------------------------------------------------
# To the screen
# ---------------------------------------------------------------------------------------------------------------
def letters(p, n, along, light, signs, size, away=7.0, front=0.0, hides=True):
    """Letters on a surface in space, ready for a Stack(). They lie along the surface, and what is in front hides the rest."""
    xy, near = seen(p, away)
    tip, _ = seen(p + along * .01, away)
    steep = np.sqrt(np.maximum(1 - n[:, 2] ** 2, 0)) / np.maximum(np.abs(n[:, 2]), .12)       # a surface seen from the side is deep
    return Loose(xy, size * near, light, signs, tip - xy, (p[:, 2] + front) * DEPTH + 4000, hides, 12 + steep * 11)


# ---------------------------------------------------------------------------------------------------------------
# The building kit: solid things out of letters. A full scene is one long list of them, made once.
# ---------------------------------------------------------------------------------------------------------------
class Kit:
    """Collects letters. kit = Kit(size, sway=0.0) gives every letter a number called sway besides the usual ones.

    Usual for each letter: p place, n where its surface looks, way it is written in, rgb, light, sign (0: chosen by light), glow,
    size, hides, luck. A paint(u, v, p, n) may return any of them, and keep: which letters stay."""
    USUAL = {"light": 1.0, "sign": 0, "glow": 0.0, "size": None, "hides": 1.0}  # noqa: RUF012

    def __init__(self, size, **more):
        self.size, self.more, self.rows = size, more, []
        self.place()

    def place(self, at=(0, 0, 0), turn=0.0, big=1.0):
        """Everything after this is moved here, turned round the upright line, and made this much bigger."""
        self.at, self.turn, self.big = np.asarray(at, float), turn, big
        return self

    def add(self, p, n, way, rgb, **given):
        many = len(p)
        if not many:
            return
        if unknown := set(given) - set(self.USUAL) - set(self.more):
            raise ValueError(f"The kit does not know {sorted(unknown)}. Name them when you make it, like Kit(size, sway=0.0).")
        c, s = np.cos(self.turn), np.sin(self.turn)
        three = []
        for q in (p, n, way):
            q = np.broadcast_to(np.asarray(q, float), (many, 3))
            three.append(np.column_stack([q[:, 0] * c + q[:, 2] * s, q[:, 1], q[:, 2] * c - q[:, 0] * s]))
        three[0] = three[0] * self.big + self.at
        row = {"p": three[0], "n": three[1], "way": three[2], "rgb": np.broadcast_to(np.asarray(rgb, float), (many, 3)),
               "luck": chance(three[0][:, 0] * 91, three[0][:, 1] * 57, three[0][:, 2] * 33)}
        for name, usual in {**self.USUAL, **self.more}.items():
            q = given.get(name, usual)
            q = self.size if q is None else codes(q)[0] if isinstance(q, str) else q
            row[name] = np.broadcast_to(np.asarray(q, float), (many,))
        self.rows.append({name: q.astype("f4") for name, q in row.items()})

    def surface(self, shape, rgb, paint=None, out="round", tight=1.0, across=False, long=None, **given):
        """Letters spread evenly over shape(u, v), u and v from 0 to 1. out: the side you see, "round" for closed things,
        a direction, or a function that gives the direction for each place."""
        s = self.size * tight / self.big
        v0 = np.linspace(0, 1, 25)
        if long is None:
            p = np.stack([shape(np.full(25, u), v0) for u in np.linspace(.002, .998, 25)])
            long = np.linalg.norm(np.diff(p, axis=0), axis=2).sum(0).max()
        many = max(round(long / s), 1)
        rows = []
        for u in (np.arange(many) + .5) / many:
            far = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(shape(np.full(25, u), v0), axis=0), axis=1))])
            m = max(round(far[-1] / s), 1)
            rows.append(np.column_stack([np.full(m, u), np.interp((np.arange(m) + .5) / m * far[-1], far, v0)]))
        u, v = np.concatenate(rows).T
        p, e = shape(u, v), .004
        a, b = shape(u + e, v) - shape(u - e, v), shape(u, v + e) - shape(u, v - e)
        n = unit(np.cross(b, a) + 1e-12)
        if isinstance(out, str):                                             # away from the middle of its own ring
            see = dot(n, p - sum(shape(u, np.full(len(u), q / 8)) for q in range(8)) / 8)
        else:
            see = dot(n, out(p) if callable(out) else np.asarray(out, float))
        n = n if see.sum() >= 0 else -n
        given = {"rgb": rgb, "size": s * self.big * 1.06, "way": unit((b if across else a) + 1e-12), **given}
        if paint is not None:
            new = paint(u, v, p, n)
            keep = chosen_ones(new.pop("keep", None), len(p))
            given |= new
            if keep is not None:
                given = {name: (q[keep] if np.ndim(q) and len(q) == len(u) else q) for name, q in given.items()}
                p, n = p[keep], n[keep]
        self.add(p, n, given.pop("way"), given.pop("rgb"), **given)

    def ball(self, at, r, rgb, paint=None, **given):
        """r is one number, or how far it reaches in x, y and z. u runs from top to bottom."""
        at, r = np.asarray(at, float), np.broadcast_to(np.asarray(r, float), 3)

        def shape(u, v):
            a, b = u * np.pi, v * 2 * np.pi
            return at + np.column_stack([np.sin(a) * np.cos(b), np.cos(a), np.sin(a) * np.sin(b)]) * r
        self.surface(shape, rgb, paint, **{"across": True, **given})

    def pipe(self, points, r, rgb, r2=None, **given):
        """A round pipe through these places. r may be a function of u; r2 is its thickness at the end."""
        c = np.asarray(points, float)
        q = np.linspace(0, 1, len(c))
        thick = r if callable(r) else (lambda u: r + ((r if r2 is None else r2) - r) * u)

        def along(u):
            return np.column_stack([np.interp(u, q, c[:, i]) for i in range(3)])

        def shape(u, v):
            d = unit(along(u + .03) - along(u - .03) + 1e-12)
            one = unit(np.cross(d, np.where(np.abs(d[:, 1:2]) < .85, np.array([0, 1.0, 0]), np.array([1.0, 0, 0]))))
            two = np.cross(d, one)
            return along(u) + (one * np.cos(v * 2 * np.pi)[:, None] + two * np.sin(v * 2 * np.pi)[:, None]) * thick(u)[:, None]
        self.surface(shape, rgb, **given)

    def lathe(self, points, rgb, at=(0, 0, 0), sides=0, part=(0.0, 1.0), **given):
        """A turned thing: how far out and how high, from bottom to top. sides: with flat sides. part: only a part of the way round."""
        r, h = np.asarray(points, float).T
        q, at = np.linspace(0, 1, len(r)), np.asarray(at, float)

        def shape(u, v):
            a = (part[0] + (part[1] - part[0]) * v) * 2 * np.pi
            flat = np.cos(np.pi / sides) / np.cos((a % (2 * np.pi / sides)) - np.pi / sides) if sides else 1.0
            x = np.interp(u, q, r) * flat
            return at + np.column_stack([x * np.sin(a), np.interp(u, q, h), x * np.cos(a)])
        self.surface(shape, rgb, **{"across": True, **given})

    def box(self, at, half, rgb, paint=None, faces="+x-x+y-y+z-z", **given):
        """A box: its middle and half its sizes. paint(u, v, p, n) is asked for each face; n tells which one it is."""
        at, half = np.asarray(at, float), np.asarray(half, float)
        for i in range(0, len(faces), 2):
            sign, axis = (1 if faces[i] == "+" else -1), "xyz".index(faces[i + 1])
            right, up = ((2, 1), (0, 2), (0, 1))[axis]

            def shape(u, v, sign=sign, axis=axis, right=right, up=up):
                p = np.zeros((len(u), 3))
                p[:, axis], p[:, right], p[:, up] = sign, v * 2 - 1, 1 - u * 2
                return at + p * half
            look_ = np.zeros(3)
            look_[axis] = sign
            self.surface(shape, rgb, paint, look_, across=True, **given)

    def all(self):
        """One long list, ready for on_card."""
        out = {name: np.concatenate([row[name] for row in self.rows]) for name in self.rows[0]}
        out["sign"] = out["sign"].astype("i4")
        return out
