"""You are written in four letters. A strand of DNA comes together, becomes two, and the two wind up into a chromosome.

Inside the nucleus of a cell, loose letters drift about: A, T, G and C. A only fits T, and G only fits C. They find each other, and a strand
grows from below. Then a ring comes down and opens it like a zip. Each half still knows what is missing, so each gets its other half back:
one has become two, and they are the same. The two wind up, tighter and tighter, until they are what a cell hands on: an X.

How the script works: one strand is modelled standing up, twice in the same place, once for each copy. Half of each copy is new, and hidden until
its turn comes. Opening the zip only pushes the two copies apart above a certain height. Every letter also knows a second place, on the
chromosome, and in the end it goes there. So the X is written with the very letters the strand was made of.

Measures: the strand is about ten high, and stands at 0. x runs to the right, y up, z towards you.
"""
import numpy as np

from asciimuse import Letters, Loose, Scene, Stack, craft, look, on_card
from asciimuse.craft import (
    Kit,
    blend,
    bump,
    chance,
    cloud,
    codes,
    colour,
    dot,
    kept,
    smooth,
    spline,
    touch,
    unit,
)

SAYS = ("you are written", "in four letters")
SECONDS = 28

# ---------------------------------------------------------------------------------------------------------------
# The story, in seconds
# ---------------------------------------------------------------------------------------------------------------
#> 0.2 4
GROWS, GROWN = .8, 6.2                                                       # the strand comes together
OPENS, OPEN = 8.0, 15.7                                                      # the ring comes down through it
FOLDS, FOLDED = 17.2, 21.0                                                   # the two wind up
WORDS = 21.6
END = 38.0                                                                   # live: the X comes apart again, and it all starts over
BACK = 4.0                                                                   # so long that takes
WHOLE = OPENS - 3.5                                                          # and it goes on from here, with the whole strand
LOOP = END + BACK - WHOLE                                                    # one time round, live

# ---------------------------------------------------------------------------------------------------------------
# Colours
# ---------------------------------------------------------------------------------------------------------------
PINK, SKY = colour("#ff2f9c"), colour("#1aa8ff")                             # the two sides of the strand
ROSE, ICE, HOT = colour("#ff9fd2"), colour("#a8e6ff"), colour("#fff3e0")
BASES = {"A": colour("#ffb52e"), "T": colour("#35e07a"), "G": colour("#9a6bff"), "C": colour("#ff6a3a")}
FITS = {"A": "T", "T": "A", "G": "C", "C": "G"}
TEAL, GOLD, AMBER = colour("#1fd6c1"), colour("#ffcf5a"), colour("#ff9a3d")
DUSK, PLUM, NAVY = colour("#4a3fd8"), colour("#8f2fb4"), colour("#2145b8")
UP = np.array([0, 1.0, 0])

# ---------------------------------------------------------------------------------------------------------------
# The strand, in numbers
# ---------------------------------------------------------------------------------------------------------------
RADIUS, PITCH, STEPS = .74, 2.75, 10                                         # how wide, how high one turn is, how many pairs in a turn
LOW, TOP = -5.3, 5.3
GROOVE = 2.45                                                                # how far apart the two sides are, as an angle: one groove is wide, one is narrow
WIDE, THICK = .40, .055                                                      # of the ribbons
ORDER = "GATTACAGCTTGACCATGCAAGTCCTGA"                                       # what this strand says
APART = 1.0                                                                  # how far each copy moves to its side
PAIRS = np.arange(LOW + .12, TOP, PITCH / STEPS)                             # the height of every pair
CLOSES = 1.25                                                                # so far above the opening ring the closing ones follow


#> 4.2 4
def on_side(y, side, r=RADIUS):
    """A place on one of the two ribbons."""
    a = y / PITCH * 2 * np.pi + side * GROOVE
    return np.column_stack([r * np.sin(a), y, r * np.cos(a)])


# ---------------------------------------------------------------------------------------------------------------
# The clock
# ---------------------------------------------------------------------------------------------------------------
def moment(t):
    """Which second of the story it is. Live, it goes from the end back to the whole strand, and on from there."""
    if t < END:
        return t
    a = (t - END) % LOOP
    return END + a if a < BACK else WHOLE + a - BACK


def fork(m):
    """How high the ring is."""
    return 5.6 - 12.4 * float(np.clip((m - OPENS) / (OPEN - OPENS), 0, 1)) if m < END else -6.8


def wound(m, y):
    """0: a strand, 1: part of the chromosome. It starts in the middle."""
    far = np.abs(y) / TOP
    if m < END:
        return smooth(0, 1, (m - FOLDS - far * 1.5) / (FOLDED - FOLDS - 1.5))
    return 1 - smooth(0, 1, (m - END - far * 1.0) / 1.7)


#> 8 3
def together(m):
    """At the very end the two copies become one again: 1 apart, 0 one."""
    return 1.0 if m < END else float(1 - smooth(END + 2.4, END + BACK - .1, m))


#> 11.6 3
def beat(t, m):
    """A heart: two beats, and a rest. Only once the chromosome is there."""
    q = (t * .95) % 1
    much = float(smooth(FOLDED - .3, FOLDED + .5, m) * (1 - smooth(END - .5, END, m)))
    return much * float(np.exp(-((q - .12) / .05) ** 2) + .65 * np.exp(-((q - .34) / .06) ** 2))


# ---------------------------------------------------------------------------------------------------------------
# The camera
# ---------------------------------------------------------------------------------------------------------------
LENS, AWAY = 4.6, 11.0


def camera(t, mouse):
    turn = .20 * np.sin(t * .17) + .20 * mouse[0]
    m = moment(t)                                                            # a step back, while there are two
    near = .80 + .20 * float(smooth(1, 8, t)) + .03 * np.sin(t * .23) + .16 * float(smooth(OPENS, OPENS + 3, m) * (1 - smooth(FOLDS + 1, FOLDED, m)))
    aim = np.array([0, -1.7 * float(1 - smooth(1.0, 7.0, t)), 0])
    eye = aim + np.array([np.sin(turn) * AWAY, 1.5 + .7 * np.sin(t * .11) + .8 * mouse[1], np.cos(turn) * AWAY]) * near
    return craft.camera(eye, aim)


def project(p, cam):
    return craft.project(p, cam, LENS)


def rank(deep, front=0.0):
    """The order for the Stack: what is near lies in front."""
    return 8900 - (np.clip(deep, 5, 27) - 5 - front) * 380


def fine(k, deep=AWAY):
    return .0144 * k * deep / LENS


# ---------------------------------------------------------------------------------------------------------------
# Building one strand
# ---------------------------------------------------------------------------------------------------------------
def strand(k):
    """Two ribbons with a rail on both edges and a stud at every pair, and the pairs between them."""
    kit = Kit(fine(k), side=0.0, pair=-1.0, own=0.0)
    slope = np.arctan2(PITCH, 2 * np.pi * RADIUS)
    long = (TOP - LOW) / PITCH * np.hypot(2 * np.pi * RADIUS, PITCH)

    def outside(p):
        return p * [1, 0, 1]
    for side, (rgb, pale) in enumerate(((PINK, ROSE), (SKY, ICE))):
        def tilted(u, v, r, side=side):
            """v goes across the ribbon, which stands at a right angle to the way it climbs."""
            y0, w = LOW + u * (TOP - LOW), (v - .5) * WIDE
            a = y0 / PITCH * 2 * np.pi + side * GROOVE - w * np.sin(slope) / RADIUS
            return np.column_stack([r * np.sin(a), y0 + w * np.cos(slope), r * np.cos(a)])

        def face(u, v, p, n, rgb=rgb, pale=pale):
            w = np.abs(v - .5) * 2
            line = .5 + .5 * np.cos(w * 4 * np.pi)
            weave = .86 + .14 * np.sin(u * long * 24 + (v - .5) * 9)
            return {"rgb": blend(np.broadcast_to(rgb, (len(u), 3)), pale, .30 * smooth(.65, .95, w)), "light": (.52 + .22 * line * smooth(1, .3, w) + .22 * smooth(.6, .9, w)) * weave,
                    "sign": codes("ATGC")[(chance(np.floor(u * 900), 3.0) * 3.99).astype(int)]}
        kit.surface(lambda u, v, tilted=tilted: tilted(u, v, RADIUS + THICK / 2), rgb, face, outside, long=long, side=side, glow=.04, hides=2.2)
        kit.surface(lambda u, v, tilted=tilted: tilted(u, v, RADIUS - THICK / 2), rgb, lambda u, v, p, n: {"light": .26 + .20 * (np.abs(v - .5) > .36)}, lambda p: -outside(p), long=long, side=side, tight=1.15, glow=.03)
        for rim in (0.0, 1.0):
            kit.pipe(tilted(np.linspace(0, 1, 220), np.full(220, rim), RADIUS), .034, blend(rgb, pale, .22), side=side, tight=.80, glow=.05, paint=lambda u, v, p, n: {"light": .80 + .20 * np.cos(u * 900)})
            for y in PAIRS:
                kit.ball(tilted(np.array([(y - LOW) / (TOP - LOW)]), np.array([rim]), RADIUS)[0], .068, blend(rgb, pale, .65), side=side, tight=.62, glow=.08)
        words, step = codes("made of you   "), .150                          # and in large letters, along the middle, what it says
        i = np.arange(int(long / step))
        i = i[np.array(list("made of you   "))[i % len(words)] != " "]
        u, half = (i + .5) * step / long, np.full(len(i), .5)
        p, q = tilted(u, half, RADIUS + .055), tilted(u + .001, half, RADIUS + .055)
        kit.add(p, unit(outside(p)), unit(q - p), HOT, sign=words[i % len(words)], size=.135, hides=0.0, side=side, light=.9, glow=.55, own=3.0)
    for j, y in enumerate(PAIRS):
        first = ORDER[j % len(ORDER)]
        a, b = (on_side(np.array([y]), s, RADIUS - .17)[0] for s in (0, 1))
        half, way = np.linalg.norm(b - a) / 2, (b - a) / np.linalg.norm(b - a)
        kit.place((a + b) / 2, np.arctan2(-way[2], way[0]))
        cut = half * (.17 if first in "AG" else -.17)                        # A and G are the long ones
        for side, name in enumerate((first, FITS[first])):
            x0, x1 = (-half, cut - .055) if side == 0 else (cut + .055, half)
            rgb = BASES[name]

            def plate(u, v, p, n, x0=x0, x1=x1, rgb=rgb, name=name):
                rim = np.maximum(np.abs((p[:, 0] - (x0 + x1) / 2) / ((x1 - x0) / 2)), np.abs(p[:, 2]) / .165)
                flat = abs(n[0, 1]) > .5
                return {"light": (.50 + .45 * smooth(.72, .92, rim)) if flat else .92 + 0 * u, "rgb": blend(np.broadcast_to(rgb, (len(u), 3)), HOT, .30 * smooth(.75, .95, rim) * flat),
                        "sign": codes(name)[0] * (chance(u * 91, v * 57) > .12)}
            kit.box(((x0 + x1) / 2, 0, 0), ((x1 - x0) / 2, .042, .165), rgb, plate, side=side, pair=j, glow=.10, tight=.92)
            kit.add(np.array([[(x0 + x1) / 2, .07, 0]]), UP, (1, 0, 0), HOT, sign=name, size=.20, hides=0.0, side=side, pair=j, glow=.8, own=1.0)
        holds = 2 if first in "AT" else 3                                    # two bonds hold A and T together, three hold G and C
        for q in range(holds):
            x = np.linspace(cut - .045, cut + .045, 5)
            kit.add(np.column_stack([x, 0 * x + .02, 0 * x + (q - (holds - 1) / 2) * .105]), UP, (1, 0, 0), HOT, sign="-", size=.036, hides=0.0, side=0, pair=j, light=.9, glow=.6, own=2.0)
        kit.place()
    return kit.all()


# ---------------------------------------------------------------------------------------------------------------
# The chromosome: two arms that cross, each a thick coil
# ---------------------------------------------------------------------------------------------------------------
def coil(s, v):
    """Which turn of the coil a place lies on."""
    return s * 8.5 - v + .18 * np.sin(s * 7)


def arm(k, side):
    """One half of the X. u runs from its lower to its upper end."""
    kit = Kit(fine(k) * 1.02, along=0.0)

    def middle(s):
        far = np.abs(s)
        return np.column_stack([side * (.17 + .88 * far ** 1.25 - .06 * far ** 4), .50 + s * np.where(s > 0, 1.42, 1.90), side * .10 * np.cos(s * 3)])            # the upper arms are shorter

    def shape(u, v):
        s, a = np.clip(u, 0, 1) * 2 - 1, v * 2 * np.pi
        far = np.abs(s)
        r = (.23 + .25 * smooth(.02, .30, far)) * np.sqrt(np.clip(1 - np.maximum((far - .86) / .14, 0) ** 2, 0, 1))
        r = r * (1 + .17 * (np.abs(np.cos(coil(s, v) * np.pi)) ** .7 - .5)) + .002
        d = unit(middle(s + .02) - middle(s - .02))
        out = unit(np.cross(d, np.array([0, 0, 1.0])))
        return middle(s) + (out * np.cos(a)[:, None] + np.cross(d, out) * np.sin(a)[:, None]) * r[:, None]

    def paint(u, v, p, n):
        s = u * 2 - 1
        w = coil(s, v)
        turn = np.floor(w + .5)
        q = w - turn                                                         # across the cord, from -.5 to .5
        twist = (turn + v) * 9 + q * 1.5                                     # the cord itself is the strand: a pink and a blue thread, twisted
        f = twist % 1
        pink, edge = (f < .5)[:, None], np.minimum(np.abs(f - .5), np.minimum(f, 1 - f))
        ridge = smooth(.50, .30, np.abs(q)) * (.45 + .55 * smooth(.0, .10, edge))
        rgb = blend(np.where(pink, PINK, SKY), np.where(pink, ROSE, ICE), .75 * smooth(.17, .25, edge) * smooth(.30, .10, np.abs(q)))
        band = .72 + .28 * smooth(.35, .55, cloud(s * 6 + 20, side * 1.0 + 4))
        thread = .88 + .12 * np.sin(f * 6.283 * 4)
        waist, tip = bump(s, 0, .055), smooth(.90, .985, np.abs(s))
        return {"rgb": blend(blend(rgb, GOLD, waist), HOT, tip * .8), "light": (.10 + .86 * ridge) * band * thread + .35 * waist + .4 * tip, "along": s, "sign": codes("ATGC")[(chance(u * 997, v * 331) * 3.99).astype(int)],
                "glow": .10 * ridge + .35 * waist + .4 * tip}
    kit.surface(shape, PINK, paint, long=4.1)
    return kit.all()


def both(k):
    """The strand twice, and for every letter its place on the chromosome."""
    one, out = strand(k), []
    y, n = one["p"][:, 1], len(one["p"])
    order = np.lexsort((np.arctan2(one["p"][:, 0], one["p"][:, 2]), np.floor(y / .22)))            # floor by floor, and round: so they go there in streams
    for copy in (0, 1):
        q, x = {name: v.copy() for name, v in one.items()}, arm(k, copy * 2 - 1)
        q["copy"], q["new"] = np.full(n, copy * 2 - 1.0, "f4"), (q["side"] != copy).astype("f4")
        goal = np.lexsort((np.arctan2(x["n"][:, 0], x["n"][:, 2]), np.floor(x["along"] / .045)))
        place = np.floor(np.arange(n) * len(goal) / n)                       # there are more letters than places: some are not needed there
        to, stays = np.empty(n, int), np.zeros(n, "f4")
        to[order], stays[order] = goal[place.astype(int)], np.diff(place, prepend=-1) > 0
        q |= {"x_" + name: x[name][to] for name in ("p", "n", "way", "rgb", "light", "glow", "sign", "size")}
        out.append({**q, "stays": stays})
    return {name: np.concatenate([q[name] for q in out]) for name in out[0]}


# ---------------------------------------------------------------------------------------------------------------
# The rings that do the work, the loose letters, and the room they are in
# ---------------------------------------------------------------------------------------------------------------
def rings(k):
    """One that opens the strand, and one on each half that closes it again. Built round 0, lying flat."""
    kit = Kit(fine(k), which=0.0)
    for which, (parts, r, fat, high, rgb, pale) in enumerate(((6, 1.02, .25, .30, TEAL, ICE), (3, .90, .12, .17, AMBER, GOLD), (3, .90, .12, .17, AMBER, GOLD))):
        def shape(u, v, parts=parts, r=r, fat=fat, high=high):
            a, b = u * 2 * np.pi, v * 2 * np.pi
            lobe = .62 + .38 * np.abs(np.cos(a * parts / 2)) ** .55
            o = r + fat * lobe * np.cos(b)
            return np.column_stack([o * np.sin(a), high * lobe * np.sin(b), o * np.cos(a)])

        def paint(u, v, p, n, parts=parts, rgb=rgb, pale=pale):
            lobe = np.abs(np.cos(u * np.pi * parts)) ** .55
            fold = np.sin(u * 2 * np.pi * parts * 3 + 3 * np.sin(v * 6.283 * 2))
            bright = smooth(.6, .95, fold)
            return {"rgb": blend(np.broadcast_to(rgb, (len(u), 3)), pale, .7 * bright), "light": (.16 + .55 * lobe) * (.70 + .30 * smooth(-.2, .6, fold)) + .15 * bright, "glow": .06 + .10 * bright}
        kit.surface(shape, rgb, paint, long=2 * np.pi * r, which=which)
    return kit.all()


LOOSE = 54


def loose_ones(k):
    """Single letters of the alphabet of life: a plate, a stud, and its name."""
    kit = Kit(fine(k), which=0.0, own=0.0)
    for i in range(LOOSE):
        name = "ATGC"[i % 4]
        long = .25 if name in "AG" else .18
        kit.box((0, 0, 0), (long, .040, .15), BASES[name], lambda u, v, p, n, name=name: {"light": .62 + .3 * (np.abs(p[:, 2]) > .115), "sign": codes(name)[0] + 0 * u}, which=i, glow=.10, tight=1.1)
        kit.ball((long + .09, 0, 0), .075, (ROSE, ICE)[i // 4 % 2], which=i, tight=.8, glow=.12)
        kit.add(np.array([[0, .06, 0]]), UP, (1, 0, 0), HOT, sign=name, size=.18, hides=0.0, which=i, glow=.8, own=1.0)
    return kit.all()


def wall_at(x, y):
    """The wall of the nucleus, a very large ball round us."""
    return 3.0 - np.sqrt(np.maximum(13.5 ** 2 - x ** 2 - y ** 2, 1))


PORES = [(-4.4, 3.0, .62), (-1.9, 4.1, .52), (1.5, 3.4, .60), (4.6, 2.5, .56), (-5.3, -.3, .60), (5.6, -.9, .64), (-3.3, .9, .42), (3.2, .3, .46), (-4.0, -3.2, .66), (3.8, -3.4, .60), (-1.4, -4.0, .50), (1.3, -2.7, .40),
         (-8.0, 2.2, .7), (8.1, 1.6, .7), (-8.4, -2.6, .7), (8.3, -3.0, .7), (6.6, 4.4, .6), (-6.7, 5.0, .6),
         (-2.6, 6.6, .6), (2.2, 6.2, .64), (.2, 8.6, .6), (5.0, 7.6, .6), (-5.0, 8.4, .6), (-2.4, -6.4, .62), (2.0, -5.8, .58), (.1, -8.2, .62), (5.2, -6.8, .6), (-5.2, -7.6, .6)]


def room(k):
    """The wall with its pores, and long threads with beads on them that hang in the back."""
    kit = Kit(fine(k, AWAY + 10.5), beat=0.0)
    s = kit.size * 1.15
    x, y = (q.ravel() for q in np.meshgrid(np.arange(-11.5, 11.6, s), np.arange(-10.5, 10.6, s)))
    net = np.abs(cloud(x * .55 + 30, y * .55 + 30) + .45 * cloud(x * 1.4 + 9, y * 1.4 + 60) - .72)                       # folds in the wall
    much = np.exp(-(net / .022) ** 2) * .9
    for px, py, r in PORES:
        far = np.hypot(x - px, y - py)
        much = np.where(far < r * 1.35, 0, much + .30 * np.exp(-((far - r * 1.55) / .09) ** 2))
    keep = much > .12 + .22 * chance(x * 31, y * 17)
    x, y, much = x[keep], y[keep], much[keep]
    kit.add(np.column_stack([x, y, wall_at(x, y)]), (0, 0, 1), (1, 0, 0), blend(np.broadcast_to(NAVY, (len(x), 3)), PLUM, cloud(x * .4 + 5, y * .4 + 5)), light=much * .42, size=s, hides=0.0, beat=np.hypot(x, y))
    for number, (px, py, r) in enumerate(PORES):
        at, far = np.array([px, py, wall_at(px, py) + .1]), np.hypot(px, py)
        for i in range(8):                                                   # eight parts, as in a real one
            a = i * np.pi / 4 + number
            kit.ball(at + r * np.array([np.cos(a), np.sin(a), 0]), r * .27, DUSK, light=.62, beat=far, glow=.03)
        a = np.arange(0, 2 * np.pi, s / r / .45)
        for q in (.45, .28, .12):
            kit.add(at + r * q * np.column_stack([np.cos(a), np.sin(a), 0 * a]), (0, 0, 1), np.column_stack([-np.sin(a), np.cos(a), 0 * a]), SKY, light=.25, glow=.10, size=s, hides=0.0, beat=far)
    rng = np.random.default_rng(3)
    for number in range(9):
        x0, z = (-1 if number % 2 else 1) * (2.6 + 1.0 * number), -2.6 - rng.random() * 3.0
        line = spline([(x0 + rng.normal(0, .8), q, z + rng.normal(0, .5)) for q in np.linspace(-9.5, 9.5, 12)], 250)
        kit.size = fine(k, AWAY - z)
        kit.pipe(line, .022, DUSK, light=.45, beat=abs(x0))
        long = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
        for q in np.arange(.1, long[-1], .36):                               # beads on a string: so it is stored
            at = np.array([np.interp(q, long, line[:, i]) for i in range(3)])
            kit.ball(at, (.125, .105, .125), DUSK if number % 3 else PLUM, lambda u, v, p, n: {"light": .30 + .34 * (np.sin(u * 14 + v * 6.28) > .1)}, beat=abs(x0))
    return kit.all()


# ---------------------------------------------------------------------------------------------------------------
# From here on everything runs on the graphics card, for all letters at once
# ---------------------------------------------------------------------------------------------------------------
RAMP = codes(".:-=+*coaeS8%#@")
KEY = unit(np.array([[-.45, .55, .70]]))[0]
RIM = unit(np.array([[.75, .25, -.45]]))[0]


def held(lit):
    """What is brighter than the screen can show rises more slowly, so it keeps its colour."""
    bright = lit.max(1)
    return lit * ((np.minimum(bright, .8) + np.maximum(bright - .8, 0) * .40) / np.maximum(bright, .001))[:, None], bright


def written(p, way, size, lit, y, cam, see, show, solid, sign=None, front=0.0):
    """The last step for all solid things: choose the letter, and put it in its place."""
    xy, near, deep = project(p, cam)
    end, *_ = project(p + way * .02, cam)
    lit, bright = held(lit)
    chosen = look(RAMP, np.rint((.18 + .82 * np.clip(bright, 0, 1) ** .48) * 14 + (y["luck"] - .5) * 1.3).astype(int))
    own = y["sign"] if sign is None else sign
    way = end - xy
    way = way * np.where(way[:, 0] < 0, -1.0, 1.0)[:, None]                  # nobody reads upside down
    return Loose(xy, size * near, lit, np.where(show & (bright > .0015), np.where(own > 0, own, chosen), 0), way, rank(deep, front), solid, 9 + 380 * size * 1.25 * np.minimum(1 / np.maximum(see, .14), 6.0) * y["hides"])


def turned(p, c, s):
    """Turned round the upright line. c and s: cosine and sine of how far."""
    return np.column_stack([p[:, 0] * c + p[:, 2] * s, p[:, 1], p[:, 2] * c - p[:, 0] * s])


def shine(n, view, soft=.20):
    """Three clear tones and a bright rim."""
    key = np.maximum(dot(n, KEY), 0)
    return soft + .34 * smooth(.02, .30, key) + .50 * smooth(.45, .85, key), smooth(.45, .10, -dot(n, view)) * smooth(-.1, .5, dot(n, RIM))


def coming(t):
    """The pairs on their way in: how far each still has to go, how far off it is, and how hot. The last row is for what is not a pair."""
    i = np.arange(len(PAIRS))
    age = t - GROWS - (GROWN - GROWS - 1.1) * i / len(PAIRS)
    q = np.clip(age / 1.25, 0, 1)
    left = (1 - q) ** 2 * (1 + 1.2 * q)
    a, b = (6.283 * chance(i + 1.0, q_) for q_ in (3.0, 5.0))
    far = 2.0 + 1.6 * chance(i + 1.0, 9.0)
    row = np.column_stack([np.cos(a) * far * left, .9 * np.sin(b + t * .3) * left, np.sin(a) * far * .8 * left, left, bump(age, 1.30, .24)])
    return np.concatenate([row, np.zeros((1, 5))]).astype("f4")


def dna(t, m, y, cam, mouse):
    """The strand, its opening, its two copies, and the way to the chromosome."""
    first = t < GROWN + 2
    rows, which = coming(t if first else 99.0), np.where(y["pair"] < 0, len(PAIRS), y["pair"]).astype(int)
    trip, still = look(rows[:, :3], which), look(rows[:, 3:], which)         # still: how much of the way is left, and how hot
    high, ribbon, bonds, big, words = y["p"][:, 1], y["pair"] < 0, np.abs(y["own"] - 2) < .5, y["own"] > .5, y["own"] > 2.5
    # Together, from below. The ribbons run ahead of the pairs
    front = LOW - .3 + (TOP - LOW + 1.0) * float(smooth(GROWS - .4, GROWN + .6, t)) if first else 99.0
    here = np.where(ribbon, smooth(0, .12, front - high), smooth(0, .4, t - .2 - y["luck"] * .5))
    hot = np.where(ribbon, bump(front - high, .10, .16), still[:, 1] * .75) * float(first)
    round_ = -.42 * t + .9 * mouse.wind                                      # a sweep of the hand winds it a little
    c, s = np.cos(round_), np.sin(round_)
    p, n, way = turned(y["p"], c, s) + trip, turned(y["n"], c, s), turned(y["way"], c, s)
    # The ring has gone past: the two copies move apart, and what is new comes in from the side
    over, one = high - fork(m), together(m)
    new = y["new"] > .5
    done = smooth(.80, 1.45, over) * float(one > .002)                       # on the way back both stay whole until they lie in one another
    late = np.where(new, 1 - done, 0.0)
    p = p + np.column_stack([y["copy"] * (APART * smooth(-.15, 1.75, over) * one + late * 1.5), late * .5 * np.sin(y["pair"] * 2.0), late * .9 * np.cos(y["pair"] * 1.7)])
    here = here * np.where(new, done, 1.0) * np.where(bonds, np.maximum(smooth(.05, -.05, over), done), 1.0)
    hot = hot + np.where(new, bump(done, .55, .28) * .8, 0.0) + np.where(bonds, bump(over, .0, .16) * 1.5, 0.0)
    # Wound up. On its way each letter goes round and round
    w = wound(m, high)
    swing = .42 * np.sin(t * .37) + .12 * np.sin(t * .9)
    c, s = np.cos(swing), np.sin(swing)
    b, r = (1 - w) * 7.0 + high * 2.0, .9 * w * (1 - w) * (1.2 + .3 * y["luck"])
    pulse = beat(t, m)
    p = blend(p, turned(y["x_p"], c, s) * (1 + .028 * pulse), w) + np.column_stack([np.cos(b) * r, 0 * r, np.sin(b) * r])
    n, way = unit(blend(n, turned(y["x_n"], c, s), w)), unit(blend(way, turned(y["x_way"], c, s), w))
    rgb, light, glow = blend(y["rgb"], y["x_rgb"], smooth(.35, .9, w)), y["light"] + (y["x_light"] - y["light"]) * w, y["glow"] + (y["x_glow"] - y["glow"]) * w
    view = unit(p - cam[0])
    see = -dot(n, view)
    tone, rim = shine(n, view)
    lit = rgb * (light * tone * 1.05 + glow * (1 + 1.2 * pulse))[:, None] + (rim * .12)[:, None] * ICE
    lit = np.where(big[:, None], rgb * (glow + .1)[:, None], lit) + (hot * .75)[:, None] * HOT
    for age, x, q in mouse.strikes:                                          # a click runs along the strand, up and down, as light
        at = float(craft.reached(cam, x, q, LENS, deep=AWAY)[1])
        front = bump(np.abs(high - at), age * 3.4, .16 + .10 * age) * float(np.exp(-age * .9) * (age < 8))
        lit = lit + rgb * (front * 1.1)[:, None] + (front * .35)[:, None] * HOT
    lit = lit * here[:, None]
    moving = (w > .02) & (w < .98)
    lit = lit * np.where(words, 1 - w, 1.0)[:, None]
    see = np.where(big & ~words, .4, see)                        # the names of the pairs can be read from everywhere, the words only from outside
    see = np.where(moving, np.maximum(np.abs(see), .3), see)
    show = (see > .03) & (here > .03) & (~words | (see > .44)) & np.where(w > .55, y["stays"] > .5, ~big | (w < .3))
    solid = show & (y["hides"] > .5) & (here > .9) & ~moving & (still[:, 0] < .05)
    return written(p, way, y["size"] + (np.minimum(y["size"], y["x_size"]) - y["size"]) * w, lit, y, cam, see, show, solid, np.where(w > .5, y["x_sign"], y["sign"]), np.where(big, .10, 0.0) + np.where(ribbon, .16 * (1 - w), 0.0))


def workers(t, m, y, cam):
    """The ring that opens, and the two that close."""
    f, out = fork(m), APART * float(smooth(-.15, 1.75, CLOSES))
    at = np.array([[0, f, 0], [-out, f + CLOSES, 0], [out, f + CLOSES, 0]], "f4")
    a, i = np.array([t * 2.6, -t * 1.7, t * 1.7], "f4"), y["which"].astype(int)
    c, s = look(np.cos(a), i), look(np.sin(a), i)
    p, n, way = turned(y["p"], c, s) + look(at, i), turned(y["n"], c, s), turned(y["way"], c, s)
    view = unit(p - cam[0])
    tone, rim = shine(n, view)
    see = -dot(n, view)
    here = float(OPENS - .2 < m < OPEN + .1)
    lit = (y["rgb"] * (y["light"] * tone * 1.15 + y["glow"])[:, None] + (rim * .35)[:, None] * ICE) * here
    show = (see > .03) & (here > .5)
    return written(p, way, y["size"], lit, y, cam, see, show, show)


def drifting(t, m, y, cam):
    """Loose letters that float by, each turning in its own way."""
    i = np.arange(LOOSE)
    b, c, d = (chance(i + 1.0, q) for q in (31.0, 32.0, 33.0))
    r, w = 1.9 + 3.2 * b, 6.283 * c + t * (.03 + .05 * d) * np.where(i % 2, 1, -1)
    up = ((d * 7 + t * (.05 + .07 * b)) % 1 - .5) * 8.0
    at = np.column_stack([r * np.cos(w) * 1.25, up, r * np.sin(w) - .6]).astype("f4")
    a, e = t * (.3 + .5 * b) + c * 6, .7 * np.sin(t * .4 + b * 9)
    calm = 1 - .45 * float(smooth(FOLDS, FOLDED, m)) * float(m < END)
    fade = (smooth(4.0, 3.2, np.abs(up)) * float(smooth(.1, 1.6, t)) * smooth(3.4, 2.4, at[:, 2]) * (1 - smooth(-.6, .2, at[:, 2]) * smooth(2.5, 1.9, np.abs(at[:, 0]))) * calm).astype("f4")
    j = y["which"].astype(int)
    ca, sa, ce, se = (look(q.astype("f4"), j) for q in (np.cos(a), np.sin(a), np.cos(e), np.sin(e)))

    def go(q):
        return turned(np.column_stack([q[:, 0], q[:, 1] * ce - q[:, 2] * se, q[:, 1] * se + q[:, 2] * ce]), ca, sa)
    p, n, way = go(y["p"]) + look(at, j), go(y["n"]), go(y["way"])
    view = unit(p - cam[0])
    tone, rim = shine(n, view)
    big = y["own"] > .5
    see = np.where(big, .4, -dot(n, view))
    much = look(fade, j) * smooth(17, 9, dot(p - cam[0], cam[3]))
    lit = (y["rgb"] * (y["light"] * tone + y["glow"])[:, None] + (rim * .15)[:, None] * ICE) * much[:, None]
    show = (see > .03) & (much > .03)
    return written(p, way, y["size"], lit, y, cam, see, show, show & ~big, None, np.where(big, .10, 0.0))


def background(t, m, y, cam):
    """The wall and the threads. A light from the middle runs over them when the heart beats."""
    p, n = y["p"], y["n"]
    p = np.column_stack([p[:, 0] + .05 * np.sin(t * .5 + p[:, 1] * .8 + p[:, 0]), p[:, 1], p[:, 2]])
    here = smooth(0, 1.6, t * 2.2 - y["beat"] * .7)
    wave = bump((t * .95 - .12) % 1 * 9.0, y["beat"], .9) * float(smooth(FOLDED - .3, FOLDED + .5, m) * (1 - smooth(END - .5, END, m)))
    view = unit(p - cam[0])
    tone, rim = shine(n, view)
    lit = y["rgb"] * (y["light"] * (tone * .62 + wave * .75) + y["glow"] * (.8 + .4 * np.sin(t * .8 + y["beat"]) + wave * 2))[:, None] + (rim * .06 * y["hides"])[:, None] * SKY
    see = np.where(y["hides"] > .5, -dot(n, view), .8)
    show = (see > .03) & (here > .02)
    return written(p, y["way"], y["size"], lit * here[:, None], y, cam, see, show, show & (y["hides"] > .5))


# ---------------------------------------------------------------------------------------------------------------
# Small things: dust, sparks where the zip opens, and the sentence
# ---------------------------------------------------------------------------------------------------------------
def small(t, m, cam):
    i = np.arange(340)
    b, c, d = (chance(i + 1.0, q) for q in (51.0, 52.0, 53.0))
    p = np.column_stack([9 * (b - .5) + .3 * np.sin(t * .3 + c * 9), ((c * 5 + t * (.012 + .02 * d)) % 1 - .5) * 8, 7 * (d - .6)])
    xy, near, deep = project(p, cam)
    light = (.12 + .45 * chance(i + 1.0, 54.0) ** 3) * (.7 + .3 * np.sin(t * (.6 + d) + b * 20)) * float(smooth(0, 1.5, t))
    dust = Loose(xy, (.018 + .022 * d) * near, light[:, None] * blend(np.broadcast_to(ICE, (340, 3)), ROSE, b), codes(".+*'")[(c * 3.99).astype(int)], np.zeros((340, 3)), rank(deep), False, 9)
    i = np.arange(260)
    b, c, d = (chance(i + 1.0, q) for q in (61.0, 62.0, 63.0))
    age, w = (b + t * 1.3) % 1, 6.283 * c
    far = .15 + age * (.5 + d)
    p = np.column_stack([np.cos(w) * far, fork(m - .4) + .12 + age * (.6 - .9 * age) * (1 + d), np.sin(w) * far])
    light = float(OPENS + .5 < m < OPEN - .8) * (1 - age) ** 1.5 * (.4 + d)
    xy, near, deep = project(p, cam)
    sparks = Loose(xy, .042 * near, light[:, None] * blend(np.broadcast_to(HOT, (260, 3)), GOLD, d), np.where(light > .03, codes("*+x'")[(c * 3.99).astype(int)], 0), np.zeros((260, 3)), rank(deep, .3), False, 9)
    return dust, sparks


def sentence(t, m, cam):
    """What it says, each letter falling into its place. It is held up to you, whichever way you look."""
    parts = []
    for row, (text, high) in enumerate(zip(SAYS, (-1.93, -2.38), strict=True)):
        i = np.arange(len(text))
        late = (i + row * len(SAYS[0])) * .055
        q = smooth(0, 1, (m - WORDS - late) / .55) * float(1 - smooth(END - 1.0, END - .2, m))
        p = cam[1] * ((i - (len(text) - 1) / 2) * .225)[:, None] + UP * (high + .7 * (1 - q) ** 2)[:, None] + np.array([0, 0, .9])
        shimmer = .30 * bump((t * .22 - late * .4) % 1, .3, .05)
        rgb = np.array(list(BASES.values()))[(i + row) % 4]
        parts.append((p, blend(rgb, HOT, .55) * (q * (1.0 + shimmer))[:, None], codes(text)))
    p, lit, sign = (np.concatenate(q) for q in zip(*parts, strict=True))
    xy, near, deep = project(p, cam)
    return Loose(xy, .27 * near, lit, np.where(lit.max(1) > .02, sign, 0), np.zeros((len(p), 3)), rank(deep, 1.5), lit.max(1) > .5, 9)


# ---------------------------------------------------------------------------------------------------------------
# Putting it together, 60 times a second
# ---------------------------------------------------------------------------------------------------------------
@kept
def plan(k):
    k = max(k, .42)
    return on_card({"dna": both(k), "rings": rings(k), "loose": loose_ones(k), "room": room(k)})


def draw(t, mouse, k):
    p, t, mouse = plan(k), float(t), touch(mouse)
    m, cam = float(moment(t)), camera(t, mouse)
    return Stack([background(t, m, p["room"], cam), dna(t, m, p["dna"], cam, mouse), workers(t, m, p["rings"], cam), drifting(t, m, p["loose"], cam), *small(t, m, cam), sentence(t, m, cam),
                  *craft.sparks(mouse, [PINK, SKY, ROSE, ICE], k, many=44, reach=.42, fall=.10, over=1.9, size=.030, signs="ATGC")], step=.0150 * k, give=(.1, .7))


#> 15.4
scene = Scene(seconds=SECONDS, background="black", letters=70)
life = scene.add(Letters(draw=draw, plan=plan, finest=.42))
scene.mouse.follow(life)
scene.camera.place(at=(0, 0, 7), look=(0, 0, 0), zoom=20.25)
scene.ending("dissolve", over=1.2)
scene.play()
