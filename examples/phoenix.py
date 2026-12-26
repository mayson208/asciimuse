"""A phoenix that rises out of its own ashes, written out letter by letter.

A cold night, a ring of broken pillars, dead trees, and in the middle a heap of ash with one last ember in it. The ember
begins to beat. The heap cracks, burns, and a bird comes up out of it with its wings half closed. It opens its wings feather by feather,
and then it cries out. The cry runs over the ground as a ring of light, lights up the words in the stones, and where it meets
the dead trees they come into blossom, while behind the bird a sun rises that is made of the words it lives by. From
then on the bird hangs there on slow wings and looks at you. Now and then it burns down to ash, and comes back.

How the script works: every feather is one row in a table (FEATHERS), with a place on a bone, a length and a kind.
pose() bends the bones for this moment and says where each feather stands. feathers() then lays the letters of all feathers
along them at once. The body and the head are round tubes that turn with the neck. The world is one long list of letters,
built once in plan() and lit by the fire of the bird.

x runs right, y up, z towards you. The ground is y = -1, the bird hangs round the middle.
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
    felt,
    fibres,
    grown,
    gust,
    kept,
    ladder,
    on,
    pick,
    shade,
    sheet,
    smooth,
    touch,
    unit,
)

SECONDS = 20

# ---------------------------------------------------------------------------------------------------------------
# The story, in seconds
# ---------------------------------------------------------------------------------------------------------------
#> 0.2 5
EMBER = 2.2                                                                  # the heap begins to beat
FIRE = 4.0                                                                   # it burns
RISE = (4.6, 7.6)                                                            # the bird comes up, half closed
OPEN = 7.0                                                                   # the first feathers open
CRY = 10.4                                                                   # the moment
SUN = 11.2                                                                   # the words come up behind it
REST = SECONDS + 16                                                          # live: from here on it burns down once every ROUND
ROUND, BURN = 44.0, 3.4

WORDS = "from my ashes i rise * "
RUNES = [(.96, "* nothing is lost in the fire *"), (1.36, "* what burns returns * what burns returns *")]

FLAME = ladder(colour("#1c0204"), colour("#7a0a08"), colour("#e0280a"), colour("#ff7a10"), colour("#ffb02a"), colour("#ffe08a"))
COLD = ladder(colour("#060a1c"), colour("#24346e"), colour("#6c88d8"), colour("#d4e2ff"))
GOLD, RED, PALE, HOT = colour("#ffb52e"), colour("#ff3410"), colour("#ffe9b0"), colour("#fff6dc")
CYAN, DEEP = colour("#3fe8ff"), colour("#0a2f9c")
STONE, ASH, BARK = colour("#8fa0d0"), colour("#8088a4"), colour("#9088b8")
ROSE, LEAF = colour("#ff6fa8"), colour("#3fd0a0")
MOON = unit(np.array([[-.55, .62, .55]]))[0]
ground = -1.0


def age_of(t):
    """The bird's own clock, and how far it has burned down. Live it dies and comes back, for ever."""
    if t < REST:
        return t, 0.0
    now = (t - REST) % ROUND
    if now < BURN:
        return 30.0, now / BURN
    return FIRE - .6 + now - BURN, 0.0


def risen(a):
    return float(smooth(0, 1, smooth(*RISE, a)))


FEELS = {"hand": touch((0, 0))}                                              # what the hand does now, see draw()


def flare():
    """Somebody blew into the fire."""
    return float(felt(FEELS["hand"], .10, .8, strikes=True).max())


#> 3.8 4
def heat(t):
    """How strongly the fire shines on the world."""
    a, burn = age_of(t)
    beat = .5 + .5 * np.sin(t * 5.2)
    level = .20 * smooth(EMBER, FIRE, a) * (.4 + .6 * beat) + .55 * smooth(FIRE, RISE[0] + .6, a) + .45 * smooth(OPEN, CRY, a)
    return float(level + .9 * flare() + 1.3 * np.exp(-max(a - CRY, 0) * 1.6) * (a > CRY - .05)) * (1 + .05 * np.sin(t * 11) + .04 * np.sin(t * 17.3)) * (1 - .75 * float(smooth(.4, 1, burn)))


# ---------------------------------------------------------------------------------------------------------------
# The camera: near the ember first, then back, because the bird needs the room
# ---------------------------------------------------------------------------------------------------------------
LENS = 5.2


def camera(t, mouse):
    back = float(smooth(FIRE - .8, OPEN + 1.2, t))
    eye = np.array([.30, -.52, 3.7]) * (1 - back) + np.array([.0, -.34, 5.2]) * back
    aim = np.array([0, -.72, 0]) * (1 - back) + np.array([0, -.03, 0]) * back
    eye = eye + [.34 * np.sin(t * .21) * back + .42 * mouse[0], .03 * np.sin(t * .29) + .10 * mouse[1], 0]
    hit = t - CRY
    if hit > 0:
        eye = eye + np.array([np.sin(hit * 61), np.sin(hit * 47 + 1), 0]) * .014 * np.exp(-hit * 3)
    ahead = unit((aim - eye)[None])[0]
    right = unit(np.array([[-ahead[2], 0, ahead[0]]]))[0]
    return eye, right, np.cross(right, ahead), ahead


def project(p, cam):
    """From the scene to the screen: place, and how much bigger near things are."""
    eye, right, up, ahead = cam
    d = p - eye
    near = LENS / np.maximum(dot(d, ahead), .3)
    return np.column_stack([dot(d, right) * near, dot(d, up) * near]), near


def flat(n, way=(1.0, 0, 0)):
    return np.tile(np.asarray(way, float), (n, 1))


# ---------------------------------------------------------------------------------------------------------------
# The feathers. Each is one row: what kind it is, on which part, where on that part, how long, how wide.
# ---------------------------------------------------------------------------------------------------------------
FLIGHT, COVERT, PLUME, CREST, HACKLE, FLARE = range(6)
WING_R, WING_L, TAIL, HEAD, NECK = range(5)
BONES = np.array([.20, .27, .17])                                            # upper arm, forearm, hand


def spline(points, u):
    """A calm line through a few points. u runs from 0 to 1."""
    c = np.asarray(points, float)
    c = c[:, None] if c.ndim == 1 else c
    c = np.vstack([2 * c[0] - c[1], c, 2 * c[-1] - c[-2]])
    q = np.clip(np.asarray(u, float), 0, .99999) * (len(c) - 3)
    j, f = q.astype(int), (q % 1)[:, None]
    a, b, e, g = c[j], c[j + 1], c[j + 2], c[j + 3]
    return .5 * (2 * b + (e - a) * f + (2 * a - 5 * b + 4 * e - g) * f ** 2 + (3 * b - a - 3 * e + g) * f ** 3)


# From the root of the tail over the breast and up the bent neck to the head, and how thick the bird is there.
TRUNK = [(0, -.33, -.02), (0, -.21, .02), (0, -.05, .05), (0, .11, .06), (-.010, .24, .04), (-.050, .37, .02), (-.052, .50, .01), (-.005, .60, .01)]
THICK = [.026, .074, .118, .152, .112, .070, .055, .060]


def coat():
    """The feathers of breast and neck, in rows that lie over each other like tiles. For each: root, way, across, and how high it sits."""
    out = []
    levels = np.concatenate([np.linspace(.10, .60, 12), np.linspace(.65, .965, 9)])
    for j, u in enumerate(levels):
        mid, r = spline(TRUNK, [u])[0], float(spline(THICK, [u])[0, 0])
        way = unit(spline(TRUNK, [u - .02]) - spline(TRUNK, [u + .02]))[0]
        side = unit(np.cross(way, [0, 0, 1.0])[None])[0]
        front = np.cross(way, side) * (1 if np.cross(way, side)[2] > 0 else -1)
        wide = float(np.interp(u, [0, .45, .7, 1], [.022, .029, .021, .016]))
        n = max(int(np.pi * r / (wide * 1.25)), 5)
        for i in range(n + j % 2):
            q = ((i + .5 * (1 - j % 2)) / n - .5) * np.pi * 1.04
            normal = side * np.sin(q) + front * np.cos(q)
            d = unit((way + normal * .16 + side * np.sin(q) * .20)[None])[0]
            across = np.cross(normal, d)
            some = float(chance(i + 1.0, j + 1.0))
            long = float(np.interp(u, [0, .45, .62, .8, 1], [.085, .105, .125, .105, .070])) * (.86 + .34 * some)
            out.append((*(mid - way * (.012 * (some - .5) - .034 * np.cos(q)) + (side * np.sin(q) + front * np.cos(q) * .86) * r), *d, *across, u, long, wide, j, q))
    return np.array(out)


COAT = coat()


def table():
    rows = []
    slots = np.concatenate([np.linspace(.40, .92, 4), np.linspace(1.03, 1.93, 9), np.linspace(2.02, 3.0, 10)])
    long = np.interp(slots, [.4, 1, 1.6, 2, 2.5, 3], [.30, .39, .45, .54, .62, .55])
    for part in (WING_R, WING_L):
        for r, (share, wide) in enumerate([(1.0, .050), (.50, .040), (.30, .034), (.17, .028)]):
            for i, c in enumerate(slots):
                c = c - .5 * (r % 2) * .1
                hand = float(smooth(1.6, 2.1, c)) * (r > 0)                  # out here the fan is wide, and there is more to cover
                rows.append((FLIGHT if r == 0 else COVERT, part, c, long[i] * share * (1 + .06 * np.sin(i * 2.7 + r)) * (1 + .12 * hand), wide * (1.12 if c > 2 and r == 0 else 1 + .35 * hand), r,
                             3000 + 440 * r + 17 * (len(slots) - i)))
        for i, c in enumerate(slots):                                        # the flame at the end of every flight feather
            rows.append((FLARE, part, c, .17 + .05 * np.sin(i * 1.9), .050, 5, 2990 - i))
        for i, c in enumerate(np.linspace(.12, 3.0, 22)):                     # the small ones along the front edge
            rows.append((COVERT, part, c, .098, .024, 4, 4800 + 17 * (22 - i)))
    for i in range(11):                                                      # the tail: the middle one lies on top, the others fan out
        side = i - 5
        rows.append((PLUME, TAIL, side / 5, (.70, .60, .80, .66, .90, .74)[abs(side)] * (1 + .03 * np.sin(side * 3.0)), .072, 0, 2700 - 60 * abs(side) + 25 * (side > 0)))
    for r in range(2):
        for i in range(9 - 2 * r):                                           # short feathers over the root of the tail
            side = i - 4 + r
            rows.append((COVERT, TAIL, side / 4 * .95, (.34, .21)[r] - .02 * abs(side), .036, 1, 2900 + 120 * r - 20 * abs(side)))
    for i in range(6):
        rows.append((CREST, HEAD, i / 5, .30 - .11 * abs(i / 5 - .35), .024, 0, 5750 + 17 * i))
    for i, c in enumerate(COAT):
        rows.append((COVERT if c[9] < .5 else HACKLE, NECK, i, c[10], c[11], 5, 5225 + 22 * c[12] + 3 * (i % 4)))
    return np.array(rows, float)


FEATHERS = table()
KIND, PART, SLOT, LONG, BROAD, ROW, ORDER = FEATHERS.T
KIND, PART, ROW, COUNT = KIND.astype(int), PART.astype(int), ROW.astype(int), len(FEATHERS)
LUCK = chance(np.arange(COUNT) + 1.0, 4)
# How warm each is, on the ladder from crimson to pale gold: rows of dark and light take turns.
WARMTH = np.select([KIND == FLIGHT, KIND == PLUME, KIND == CREST, PART == TAIL, PART == NECK], [.03, .15, .48, .14, 0], np.array([0, .27, .04, .25, .44, 0])[ROW])
WARMTH[PART == NECK] = np.interp(COAT[:, 9], [0, .25, .45, .62, .80, 1], [.02, .05, .16, .28, .36, .12]) + .04 * (COAT[:, 12] % 2)


#> 6.8 4
def widths(kind, u):
    """Half the width of a feather from quill to tip."""
    u = np.clip(u, .001, .999)
    if kind == FLIGHT:
        return (.24 + .76 * smooth(0, .30, u)) * np.sqrt(1 - u ** 6) * (1 - .25 * smooth(.55, 1, u))
    if kind == COVERT:
        return (.55 + .45 * smooth(0, .35, u)) * np.maximum(1 - u ** 3.5, 0) ** .6
    if kind == PLUME:                                                        # loose and thin, with an eye at the end
        return np.maximum(.16 + .62 * np.sin(np.pi * np.minimum(u * 1.12, 1) ** .8), .72 * np.sqrt(np.maximum(1 - ((u - .90) / .092) ** 2, 0)))
    if kind == CREST:
        return np.maximum(.20, np.sqrt(np.maximum(1 - ((u - .88) / .115) ** 2, 0)))
    if kind == FLARE:
        return 1 - .5 * u
    return np.maximum(np.sin(np.pi * u ** .55), .02) ** .8


def plan_feathers(k):
    parts = []
    for i in range(COUNT):
        kind = KIND[i]
        fine = .64 if kind in (CREST, HACKLE) or ROW[i] >= 4 else .72
        u, v, luck = sheet(k, LONG[i], BROAD[i], lambda q, kind=kind: widths(kind, q), i, close=fine)
        n = len(u)
        half = widths(kind, u)
        a = np.abs(v)
        rib = np.exp(-(v / .20) ** 2) * smooth(1.0, .80, u)
        # The barbs: fine lines that leave the quill at a slant. Here and there the vane has split.
        barb = .5 + .5 * np.cos((u * LONG[i] - .55 * a * half * BROAD[i]) / .016 * np.pi)
        split = smooth(.93, .99, np.cos((u * 5.3 - .30 * a + LUCK[i] * 7) * np.pi * 1.6)) * smooth(.35, .7, a) * (kind in (FLIGHT, PLUME))
        border = np.maximum(smooth(.78, .97, a), smooth(.93, .985, u))
        eye = np.full(n, 9.0)
        if kind in (PLUME, CREST):
            r0 = .052 if kind == PLUME else .024
            eye = np.hypot((u - (.905 if kind == PLUME else .885)) * LONG[i], v * half * BROAD[i]) / r0
        if kind == PLUME:                                                    # its barbs hang loose: you can look through between them
            strand = np.cos((u * LONG[i] - .95 * a * half * BROAD[i]) / .020 * np.pi) + .5 * (luck - .5)
            open_ = (strand < .1) & (a > .16) & (eye > 1.05)
            barb = np.where(open_, 0, .55 + .45 * barb)
            border = border * ~open_ * .6
            split = split * 0
        sign = np.where(a < .15, codes("="), np.where(v > 0, codes("\\"), codes("/")))
        parts.append(np.column_stack([np.full(n, i), u, v, luck, half, rib, barb * (1 - .8 * split), border, eye, sign, np.full(n, fine)]))
    i, u, v, luck, half, rib, barb, border, eye, sign, fine = np.concatenate(parts).T
    streak = fibres(u, v, 3, .03, i)
    return i.astype("i4"), u, v, luck, half, rib, .7 * barb + .3 * streak, border, eye, sign.astype("i4"), fine


# ---------------------------------------------------------------------------------------------------------------
# How the bird stands this moment
# ---------------------------------------------------------------------------------------------------------------
NAPE = np.array([.0, .16, .0])                                               # the neck turns round this point


def beat(t, a, late=0.0):
    """The stroke of the wings. Slow on the wind, one huge stroke with the cry, and later a strong one now and then."""
    s = t - late
    calm = .11 * np.sin(s * 1.9) + .035 * np.sin(s * 3.8 + .6)
    x = a - late - CRY
    great = .20 * bump(x, -.45, .32) - .62 * bump(x, .12, .26) + .12 * bump(x, .75, .3)
    y = (s - 3.0) % 8.7 - 4
    strong = (.16 * bump(y, -.5, .32) - .36 * bump(y, .05, .27)) * float(a > CRY + 4)
    for age, *_ in FEELS["hand"].strikes:                                     # a click, and it beats its wings once
        strong += (.10 * bump(age - late, .10, .14) - .40 * bump(age - late, .52, .24)) * float(a > CRY + 1)
    return (calm + strong) * float(smooth(OPEN + 1.5, CRY - .5, a)) + great


def body_at(t, a):
    """Where the middle of the bird is. It sinks as the wings go up, and is lifted by the stroke."""
    up = risen(a)
    return np.array([.012 * np.sin(t * .8), -1.95 * (1 - up) + .02 - .16 * beat(t, a, .16) + .018 * np.sin(t * 1.9 + 1), .0])


def neck_turn(t, a, mouse):
    """How the neck turns: aside and up. It looks at the mouse, and throws its head back for the cry."""
    cry = float(bump(a - CRY, .25, .55))
    wake = float(smooth(OPEN, OPEN + 1.5, a))
    side = -.30 - .34 * mouse[0] + .14 * np.sin(t * .47) * wake
    lift = .16 * mouse[1] + .42 * cry - .34 * (1 - wake) + .05 * np.sin(t * .9)
    return side, lift


def weight(y):
    """How much of the turn of the neck a place follows: nothing at the chest, everything at the head."""
    return smooth(.14, .52, y)


def necked(p, w, side, lift, move=True):
    """Turn places (or directions) with the neck, each as far as its weight says."""
    q = p - NAPE if move else p
    c, s = np.cos(lift * w), np.sin(lift * w)
    x, y = q[:, 0] * c - q[:, 1] * s, q[:, 0] * s + q[:, 1] * c
    c, s = np.cos(side * w), np.sin(side * w)
    out = np.column_stack([x * c + q[:, 2] * s, y, q[:, 2] * c - x * s])
    return out + NAPE if move else out


def wing(part, t, a):
    """Bend three bones, and fan the feathers from them. Every joint follows the one before it, a moment later."""
    m = np.where(PART == part)[0]
    c, row, hand = SLOT[m], ROW[m], 1.0 if part == WING_R else -1.0
    open_ = [float(grown(a, OPEN + .28 * j, 1.7, .10)) for j in range(3)]
    flap = [beat(t, a, .10 * j) * (1 + .28 * j) for j in range(3)]
    angle = [f + (o - f) * w + b for f, o, w, b in zip((-1.15, 1.22, -.85), (.50, .95, .75), open_, flap, strict=True)]
    joints = [np.array([.095, .15])]
    for j in range(3):
        joints.append(joints[-1] + BONES[j] * np.array([np.cos(angle[j]), np.sin(angle[j])]))
    joints = np.array(joints)
    b = np.minimum(c.astype(int), 2)
    f = c - b
    root = joints[b] + (joints[b + 1] - joints[b]) * f[:, None]
    # The fan. The outer feathers open last.
    way = np.interp(c, [.4, 1, 2, 3], [-1.46, -1.12, -.14, 1.20])
    spread = grown(a, OPEN + .35 + .42 * c, 1.7, .16)
    late = np.array([beat(t, a, .16 + .16 * q) for q in np.linspace(0, 3, 7)])
    lag = np.interp(c, np.linspace(0, 3, 7), late) * (.75 + .30 * c)
    phi = (-1.62 + .10 * c) * (1 - spread) + way * spread + lag + .018 * np.sin(t * 2.3 + c * 5) * c / 3
    small = row == 4
    bone = np.array(angle)[b]
    phi = np.where(small, bone + .35 * smooth(2.4, 3, c) - .10, phi - .05 * row)
    # The wing is a bowl: it opens towards you, and more so on the way down.
    sweep = .20 + .55 * -beat(t, a, .05) + .10 * np.sin(t * .7)
    out, up = np.array([hand * np.cos(sweep), 0, np.sin(sweep)]), np.array([0, np.cos(.12), -np.sin(.12)])
    d = np.cos(phi)[:, None] * out + np.sin(phi)[:, None] * up
    s = -np.sin(phi)[:, None] * out + np.cos(phi)[:, None] * up
    place = root[:, :1] * out + root[:, 1:] * up + np.array([0, 0, -.03]) + np.array([0, 0, .012]) * row[:, None]
    curl = np.where(row == 0, np.interp(c, [.4, 1.5, 2.2, 3], [.55, .60, .50, .22]), .35) - 1.2 * (lag - beat(t, a, .10))
    size = .74 + .26 * np.clip(spread, 0, 1.1)
    long = LONG[m] * size
    burns, feather = KIND[m] == FLARE, KIND[m] == FLIGHT
    bend = (curl * spread)[feather] + .001                                   # a flame begins where its feather ends, and turns up
    end = place[feather] + d[feather] * (long[feather] * np.sin(bend) / bend)[:, None] + s[feather] * (long[feather] * (1 - np.cos(bend)) / bend)[:, None]
    ahead = d[feather] * np.cos(bend)[:, None] + s[feather] * np.sin(bend)[:, None]
    place[burns] = end - ahead * .055
    d[burns] = unit(ahead + [0, .55, 0])
    s[burns] = unit(np.cross([0, 0, 1.0], d[burns]))
    size = np.where(burns, float(smooth(OPEN + .6, CRY, a)) * (1 + .5 * float(bump(a - CRY, .5, .6))) + .01, size)
    curl = np.where(burns, .5 * np.sin(t * 2.2 + c * 3), curl * spread)
    return m, place, d, s, curl, np.where(small, .1, -.16 - .20 * lag), np.where(small, 1, size)


def pose(t, a, mouse):
    """For every feather: its root, which way it runs, which way is across, how it bends, and how long it is now."""
    place, d, s = np.zeros((COUNT, 3)), np.zeros((COUNT, 3)), np.zeros((COUNT, 3))
    curl, lift, size = np.zeros(COUNT), np.zeros(COUNT), np.ones(COUNT)
    for part in (WING_R, WING_L):
        m, *rest = wing(part, t, a)
        for old, new in zip((place, d, s, curl, lift, size), rest, strict=True):
            old[m] = new
    body = body_at(t, a)
    # The tail streams down and curls outwards. It hangs after the body, so it swings later.
    m = np.where(PART == TAIL)[0]
    q, free = SLOT[m], float(smooth(OPEN - 1.0, CRY - 1, a))
    swing = .10 * np.sin(t * .95 - .8 + q) + .25 * float(gust(t, .4)) * .4 + .20 * beat(t, a, .5) * q
    phi = -np.pi / 2 + q * (.10 + .46 * free) + swing * .5
    d[m] = np.column_stack([np.cos(phi), np.sin(phi), .10 + 0 * q])
    s[m] = np.column_stack([-np.sin(phi), np.cos(phi), 0 * q])
    place[m] = np.column_stack([q * .055, -.275 + .02 * np.abs(q), -.04 + 0 * q])
    curl[m] = q * np.where(ROW[m] == 0, 1.55, .5) * free + .25 * np.sin(t * .95 - 1.6 + q * 2) * free
    curl[m[np.abs(q) < .01]] += .55 * free
    lift[m], size[m] = .06, .55 + .45 * free
    side, up = neck_turn(t, a, mouse)
    # The crest stands up when it cries.
    m = np.where(PART == HEAD)[0]
    q, high = SLOT[m], float(bump(a - CRY, .3, .8))
    phi = 1.72 + 1.12 * q - .22 * high * q + .05 * np.sin(t * 2.1 - q * 3)
    root = np.column_stack([-.02 - .062 * q, .705 - .045 * q ** 2, .0 * q])
    d[m], s[m], place[m] = (necked(x, np.ones(len(m)), side, up, mv) for x, mv in (
        (np.column_stack([np.cos(phi), np.sin(phi), .12 * np.sin(q * 9)]), False), (np.column_stack([-np.sin(phi), np.cos(phi), 0 * q]), False), (root, True)))
    curl[m], size[m] = .75 + .25 * np.sin(t * 1.7 - q * 2), .5 + .5 * float(smooth(OPEN, OPEN + 1.6, a))
    # The coat goes along with the neck.
    m = np.where(PART == NECK)[0]
    w = weight(COAT[:, 1])
    place[m], d[m], s[m] = necked(COAT[:, :3], w, side, up), necked(COAT[:, 3:6], w, side, up, False), necked(COAT[:, 6:9], w, side, up, False)
    lift[m] = .10 + .10 * float(bump(a - CRY, .2, .6))                       # and stands on end for the cry
    return place + body, d, s, curl, lift, size


def world_of(p, t, a, burn, luck):
    """What the ashes hide, and what the last fire takes. Returns the place, how much of a letter is there, and how hot it is."""
    top = ground + .02 + .20 * bump(np.hypot(p[:, 0], p[:, 2]), 0, .26) * float(1 - smooth(CRY, CRY + 1.0, a) * .4)
    clear = p[:, 1] - top
    here = smooth(.0, .02, clear)
    fresh = bump(clear, .03, .07) * (1 - float(smooth(RISE[1] - .3, RISE[1] + .5, a)))
    if not burn:
        return p, here, fresh
    start = .34 * luck + .30 * smooth(-.9, 1.0, p[:, 1])                      # the fire takes it from below
    gone = smooth(start + .04, start + .32, burn)
    far = np.maximum(burn - start, 0)
    p = np.column_stack([p[:, 0] + .25 * far * np.sin(luck * 40 + p[:, 1] * 5), p[:, 1] + .30 * far - 5.5 * far * far * (.5 + luck), p[:, 2]])    # up with the heat, then down as ash
    return p, here * (1 - gone), fresh + 1.1 * bump(burn, start, .07)


# ---------------------------------------------------------------------------------------------------------------
# Laying the letters along the feathers
# ---------------------------------------------------------------------------------------------------------------
KEY = np.array([-.35, .55, .75])


def feathers(t, a, burn, plan, stand, cam, k):
    i, u, v, luck, half, rib, barb, border, eye, sign, fine = plan
    place, d, s, curl, lift, size = stand
    m = np.cross(d, s)
    m = m * np.where(m[:, 2] < 0, -1.0, 1.0)[:, None]
    long, bend = look(LONG * size, i), look(curl + .001, i)
    wide = look(BROAD * np.minimum(size, 1), i) * half * v
    d, s, m, root = look(d, i), look(s, i), look(m, i), look(place, i)
    turn = bend * u
    cos, sin = np.cos(turn), np.sin(turn)
    x, y = long * sin / bend, long * (1 - cos) / bend
    # Loose ends move in the heat.
    ripple = .010 * np.sin(t * 5.0 - u * 6 + i * 1.3) * u * u
    x, y = x - wide * sin, y + wide * cos + ripple
    push = look(lift, i)
    p = root + d * x[:, None] + s * y[:, None] + m * (long * push * u * u - .22 * half * look(BROAD, i) * v * v)[:, None]
    along = d * cos[:, None] + s * sin[:, None]
    n = unit(m + (s * cos[:, None] - d * sin[:, None]) * (.62 * v)[:, None] - along * (2 * push * u)[:, None])
    p, here, fresh = world_of(p, t, a, burn, luck)
    tone = shade(n, KEY, wrap=.22)
    part = look(PART, i)
    # Under the feathers that lie on top of it a feather is dark, and one long side lies in the shadow of its neighbour.
    under = look(np.where(KIND == FLIGHT, .46, np.where((KIND == COVERT) & (ROW < 4), .42, .10)), i)
    deep = .22 + .78 * smooth(under - .10, under + .28, u)
    lee = 1 - .34 * smooth(.1, .9, -v * look(np.where(PART == WING_L, -1.0, 1.0), i)) * (part < 2)
    one = look(.80 + .36 * LUCK, i)
    light = (.10 + tone) * (.46 + .60 * barb) * deep * lee * one + (.22 * rib + .26 * border) * (.30 + tone) * deep
    # Warmth runs from the heart out to the tips.
    far = look(np.where(PART < 2, .25 * SLOT + .1, .3), i) + u * .5
    wave = bump((far - t * .30) % 1.6, .8, .12) * smooth(CRY - 1, CRY + 1, a)
    tips = smooth(.55, 1.0, u) * look(np.where(KIND == FLIGHT, 1.0, 0.0), i)
    flick = .5 + .5 * np.sin(t * 9 + luck * 30 - u * 14)
    light = light + .13 * wave * (.4 + border) + tips * (.10 + .14 * flick * border)
    base = look(WARMTH, i) + u * u * look(np.where(KIND == FLIGHT, .42, np.where(KIND == PLUME, .24, .16)), i)
    rgb = on(FLAME, base + .30 * light + .15 * border * (.3 + tone) + .06 * tips)
    # The flames: noise that runs from the quill to the end, and frays there.
    burns = look((KIND == FLARE).astype("f4"), i)
    air = cloud(v * 1.3 + i * 3.1 + 20, u * 2.3 - t * 2.6 + 900) * .65 + cloud(v * 3 + i * 1.7 + 50, u * 5.5 - t * 4.4 + 900) * .35
    body = air + .55 * (1 - v * v) - 1.05 * u - .20
    core = smooth(.0, .60, body)
    light = np.where(burns > .5, smooth(0, .25, body) * (.30 + .50 * core), light)
    rgb = blend(rgb, on(FLAME, .22 + .72 * core), burns)
    ring = np.where(eye < .36, 1.0, 0.0)
    spot = smooth(1.02, .92, eye)
    inner = blend(blend(np.column_stack([u * 0 + DEEP[0], u * 0 + DEEP[1], u * 0 + DEEP[2]]), CYAN, bump(eye, .55, .10) + ring), GOLD, smooth(.70, .82, eye))
    rgb = blend(rgb, inner, spot)
    light = light * (1 - spot) + spot * (.55 + .45 * tone) * np.where((eye > .36) & (eye < .46), .25, 1.0) * (.9 + .2 * ring)
    rgb = blend(rgb, HOT, np.clip(fresh, 0, 1) * .9)
    glow = np.minimum(light, .80) + np.maximum(light - .80, 0) * .4
    glow = glow * 1.05 * here + fresh * .7 * here
    xy, near = project(p, cam)
    end, _ = project(p + along * .01, cam)
    solid = np.where(burns > .5, pick(" .'^()sS$&", core + .15, luck * 2 - 1), pick(" .:;ixoe#@", light + .16, luck - .5))
    signs = np.where(spot > .5, look(codes("*@o0"), (luck * 4).astype(int)), np.where((light > .16) & (light < .62) & (burns < .5), sign, solid))
    return Loose(xy, .0150 * k * fine * near, rgb * glow[:, None], signs, end - xy, look(ORDER, i), (here > .5) & (burns < .5), 10)


# ---------------------------------------------------------------------------------------------------------------
# Body, neck, head and legs: round tubes along a bent line, covered with small feathers that lie like scales
# ---------------------------------------------------------------------------------------------------------------
def tube(points, r, s, squash=1.0, step=1.45):
    """Letters round a bent line. Returns places, directions, how far along and how far round (in units), and the line itself."""
    dense = np.linspace(0, 1, 400)
    line = spline(points, dense)
    far = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
    at = np.interp(np.arange(s * .5, far[-1], s * step), far, dense)
    mid, rad = spline(points, at), np.maximum(spline(r, at)[:, 0], .002)
    way = unit(spline(points, np.minimum(at + .01, 1)) - spline(points, np.maximum(at - .01, 0)))
    side = unit(np.cross(way, np.tile([0, 0, 1.0], (len(at), 1))))
    front = np.cross(side, way) * np.where(np.cross(side, way)[:, 2] < 0, -1, 1)[:, None]
    slope = np.gradient(rad, np.interp(at, dense, far)) if len(at) > 2 else rad * 0
    out = []
    for j in range(len(at)):
        n = max(int(2 * np.pi * rad[j] / s), 3)
        q = (np.arange(n) + .5 * (j % 2)) / n * 2 * np.pi
        c, z = np.cos(q)[:, None], np.sin(q)[:, None]
        p = mid[j] + (side[j] * c + front[j] * z * squash) * rad[j]
        nn = unit(side[j] * c + front[j] * z / squash - way[j] * np.clip(slope[j], -2, 2))
        around = unit(-side[j] * z + front[j] * c * squash)
        around = around * np.where(around[:, :1] < 0, -1, 1)                  # so that it reads from left to right
        turn = np.arctan2(c, z)[:, 0]                                        # 0 is the side that you see
        out.append(np.column_stack([p, nn, around, np.full(n, np.interp(at[j], dense, far)), turn * rad[j], np.full(n, at[j]), turn]))
    a = np.concatenate(out)
    return a[:, :3], a[:, 3:6], a[:, 6:9], a[:, 9], a[:, 10], a[:, 11], a[:, 12]


def scales(far, turn, rad, high, count):
    """Breast feathers: each ends in a bright curve, and throws a shadow on the one below it."""
    row = np.floor(far / high)
    c = turn / (2 * np.pi) * count + .5 * (row % 2)
    across = np.abs((c % 1) * 2 - 1)
    q = (far / high) % 1 - .42 * across ** 2.0
    luck = chance(np.floor(c), row, 3)
    lip = bump(q, .13, .15)
    body = smooth(.10, .35, q) * (1 - .55 * smooth(.35, 1.0, q)) * (.75 + .5 * luck) * (.7 + .3 * np.exp(-(across / .25) ** 2))
    return .10 + .52 * body + .80 * lip, np.where(lip > .5, codes("u"), np.where(across < .2, codes("|"), codes(":")))


HR = .104                                                                    # the size of the head
SKULL = np.array([.030, .640, .010])


def plan_flesh(k):
    """All of it once, in the bird's own space: place, direction, colour, light, letter, weight for the neck, order."""
    parts = []

    def add(p, n, along, rgb, light, sign, w, order, fine, wet=0.0):
        m = len(p)
        rgb = np.broadcast_to(rgb, (m, 3))
        cols = [np.broadcast_to(np.asarray(q, float), (m,))[:, None] for q in (light, sign, w, order, fine, wet)]
        parts.append(np.concatenate([p, n, along, rgb, *cols], 1))

    def fire(h):
        c = np.array([colour(x) for x in ("#1c0204", "#7a0a08", "#e0280a", "#ff7a10", "#ffc23a", "#fff2c0")])
        return np.column_stack([np.interp(np.clip(h, 0, 1), np.linspace(0, 1, 6), c[:, j]) for j in range(3)])
    s = .0150 * k * .80
    p, n, along, _far, _round, u, turn = tube(TRUNK, np.array(THICK) * .93, s, .86)
    # What lies under the coat: dark, but the breast glows through.
    warm = .16 + .22 * bump(u, .42, .16) * np.exp(-(turn / .8) ** 2) + .20 * smooth(.6, .95, u)
    add(p, n, along, fire(warm), .22 + .12 * chance(p[:, 0] * 91, p[:, 1] * 57), codes(":"), weight(p[:, 1]), 5205, .80, .55 * bump(u, .40, .10) * np.exp(-(turn / .55) ** 2))
    # The head looks to the right. All in units of HR, round the middle of the skull.
    s = .0150 * k * .62

    def on_head(points):
        return SKULL + np.asarray(points, float) * HR
    p, n, along, far, _round, u, turn = tube(on_head([(-1.0, -.12, 0), (-.62, .10, 0), (0, .16, 0), (.55, .06, 0), (.98, -.02, 0)]), np.array([.34, .76, .88, .72, .50]) * HR, s, .78)
    x, y = ((p - SKULL) / HR)[:, :2].T
    light, sign = scales(1 - far, turn, 0, .024, 15)
    patch = smooth(.36, .24, np.abs(y - .14 - .10 * (x - .4)) + .16 * np.abs(x - .36)) * smooth(-.6, .1, x)       # the dark mask round the eye
    cheek = bump(y, -.30, .20) * smooth(-.5, .3, x) + .9 * bump(y, .80 - .30 * np.maximum(x, 0) ** 1.6, .14) * smooth(-.9, -.2, x)
    add(p, n, along, fire(.38 + .22 * light + .24 * cheek - .26 * patch), (.30 + light) * (1 - .70 * patch) + .25 * cheek, sign, 1.0, 5700, .62)
    for points, r, order, up in (([(.50, .14, 0), (1.02, .18, 0), (1.42, .02, 0), (1.66, -.32, 0), (1.64, -.70, 0)], [.37, .30, .20, .11, .02], 5726, 1),
                                 ([(.45, -.22, 0), (.95, -.29, 0), (1.32, -.40, 0)], [.22, .15, .04], 5716, 0)):
        p, n, along, far, _round, u, turn = tube(on_head(points), np.array(r) * HR, s, .62, 1.12)
        y = n[:, 1]
        hole = np.exp(-((u - .20) / .05) ** 2 - ((turn - .5) / .30) ** 2) * up                                        # the nostril
        light = (.55 + .40 * smooth(-.2, .9, y) + .25 * bump(u, .4, .2)) * (1 - .85 * hole)
        add(p, n, along, blend(np.broadcast_to(GOLD, (len(p), 3)), HOT, .65 * smooth(.2, .9, y) + .25 * u), light, look(codes("8&#0"), (chance(p[:, 0] * 97, p[:, 1] * 41) * 4).astype(int)), 1.0, order, .62, -1.0 * (1 - up))
    # The eye: a bright ring, blue fire, a slit, and a wet spot of light. A hard brow over it.
    s2 = s * .62
    gx, gy = (q.ravel() for q in np.meshgrid(np.arange(-.30, .30, s2 / HR), np.arange(-.30, .30, s2 * 1.2 / HR)))
    r = np.hypot(gx, gy * 1.12)
    inside = (r < .27) & (gy < .115 - .42 * gx)                              # the brow cuts it off at a slant: that makes the look hard
    gx, gy, r = gx[inside], gy[inside], r[inside]
    p = on_head(np.column_stack([.40 + gx, .22 + gy, .60 - .25 * gx]))
    light = np.where(r > .215, .95, np.where(r < .085, .05, .85)) + .9 * (np.hypot(gx + .06, gy - .08) < .05)
    rgb = np.where((r > .215)[:, None], GOLD, np.where((np.hypot(gx + .06, gy - .08) < .05)[:, None], HOT, CYAN))
    add(p, flat(len(p), (0, .3, .95)), flat(len(p)), rgb, light, np.where(r > .215, codes("o"), codes("@")), 1.0, 5732, .62 * .66, 2.0)
    for z, lit, dy in ((.66, 1.0, 0), (.64, .55, .09)):
        q = np.arange(0, 1, s / (.95 * HR))
        p = on_head(np.column_stack([-.10 + .92 * q, .54 + dy - .40 * q ** 1.3, np.full(len(q), z)]))
        add(p, flat(len(p), (0, .4, .9)), flat(len(p), (.95, -.28, 0)), PALE if lit == 1 else GOLD, lit, codes("="), 1.0, 5736, .72)
    # Legs: feathered thighs, gold shins with rings, and three claws each, half closed.
    s = .0150 * k * .72
    for side in (-1, 1):
        p, n, along, far, _round, u, turn = tube([(side * .070, -.17, .07), (side * .092, -.27, .09), (side * .098, -.37, .09)], [.058, .050, .018], s)
        light, sign = scales(1 - far, turn, 0, .034, 7)
        add(p, n, along, fire(.30 + .32 * light), light, sign, 0.0, 5300, .72)
        p, n, along, far, _round, u, turn = tube([(side * .098, -.36, .09), (side * .100, -.42, .095), (side * .098, -.475, .10)], [.013, .011, .014], s)
        add(p, n, along, GOLD, .45 + .45 * (np.floor(far / .014) % 2), codes("="), 0.0, 5250, .72)
        for toe in (-1, 0, 1):
            base = np.array([side * .098, -.470, .105])
            line = [base, base + [toe * .030, -.022, .03], base + [toe * .046, -.058, .035], base + [toe * .038, -.095, .01]]
            p, n, along, far, _round, u, turn = tube(line, [.013, .012, .010, .002], s)
            add(p, n, along, blend(np.broadcast_to(GOLD, (len(p), 3)), HOT, smooth(.6, .9, u)), .60 + .35 * smooth(.5, .9, u), codes("="), 0.0, 5260, .72)
    a = np.concatenate(parts).astype("f4")
    return a[:, :3], a[:, 3:6], a[:, 6:9], a[:, 9:12], a[:, 12], a[:, 13].astype("i4"), a[:, 14], a[:, 15], a[:, 16], a[:, 17], chance(a[:, 0] * 377, a[:, 1] * 591)


def flesh(t, a, burn, plan, mouse, cam, k):
    p, n, along, rgb, light, sign, w, order, fine, wet, luck = plan
    side, up = neck_turn(t, a, mouse)
    beak = float(bump(a - CRY, .30, .42)) + .10 * float(smooth(.96, 1, np.sin(t * .9)))
    p = np.column_stack([p[:, 0], p[:, 1] - .040 * beak * (wet < -.5) * smooth(.09, .19, p[:, 0]), p[:, 2]])                  # the lower half of the beak drops
    p, n, along = necked(p, w, side, up), necked(n, w, side, up, False), necked(along, w, side, up, False)
    breath = 1 + .025 * np.sin(t * 1.9) * (1 - w)
    p = np.column_stack([p[:, 0] * breath, p[:, 1], p[:, 2] * breath]) + body_at(t, a)
    p, here, fresh = world_of(p, t, a, burn, luck)
    eye = cam[0]
    front = dot(n, unit(eye - p))
    tone = shade(n, KEY, wrap=.10)
    heart = np.where((wet > 0) & (wet < 1), wet, 0) * (.5 + .5 * np.sin(t * 3.8) ** 3) * smooth(RISE[0], CRY, a)
    lit = np.where(wet > 1.5, light * (1 + .5 * float(bump(a - CRY, .3, .5))), light * (.22 + 1.02 * tone) + .30 * smooth(.45, .05, front) * light) + .40 * heart * light
    rgb = blend(blend(rgb, PALE, .5 * heart), HOT, np.clip(fresh, 0, 1) * .9)
    glow = (np.minimum(lit, .85) + np.maximum(lit - .85, 0) * .4) * 1.05 * here + fresh * .6 * here
    xy, near = project(p, cam)
    end, _ = project(p + along * .01, cam)
    return Loose(xy, .0150 * k * fine * near, rgb * glow[:, None], np.where(front > .02, sign, 0), end - xy, order, (front > .02) & (here > .5), 14)


# ---------------------------------------------------------------------------------------------------------------
# The world: the ground with its stones, the heap, pillars, trees, mountains. Built once, lit by the fire.
# ---------------------------------------------------------------------------------------------------------------
class Kit:
    """One long list of letters for everything solid."""

    def __init__(self, k):
        self.s, self.parts = .0152 * k, []

    def add(self, p, n, along, rgb, light, sign, born, order=None, kind=0.0, big=1.0, hides=1.0):
        m = len(p)

        def col(x, w=1):
            x = np.asarray(x, float)
            return np.broadcast_to(x, (m, 3)) if w == 3 else np.broadcast_to(x, (m,))[:, None]
        order = 1950 + p[:, 2] * 330 if order is None else order
        self.parts.append(np.concatenate([p, col(n, 3), col(along, 3), col(rgb, 3), *(col(x) for x in (light, sign, born, order, kind, big, hides))], 1).astype("f4"))


SOLID, RUNE, EMBERS, FAR, BUD = range(5)                                     # how a letter of the world is lit


def heap_at(x, z):
    """How high the ash lies: a soft cone with ridges where it has slipped."""
    r, a = np.hypot(x, z * .9), np.arctan2(z, x)
    return .215 * np.exp(-(r / .27) ** 2) * (1 + .16 * np.sin(a * 5 + 3 * r) + .10 * np.sin(a * 11 + 1)) + .030 * np.exp(-(r / .50) ** 2) * cloud(x * 14 + 30, z * 14 + 30)


def ground_letters(kit):
    """Rows as they will be seen, so that the letters lie as close far away as near by."""
    eye = .66
    z, rows = [], np.arange(-.135, -1.02, -kit.s * 1.22)                      # how far below the horizon on the screen
    for y in rows:
        z.append(5.2 - eye * LENS / -y)
    parts = []
    for q in z:
        if -9 < q < 2.6:
            near = LENS / (5.2 - q)
            x = np.arange(-1.45 / near, 1.45 / near, kit.s / near)
            parts.append(np.column_stack([x + kit.s * .3 * chance(q * 31, 1), np.full(len(x), q)]))
    x, z = np.concatenate(parts).T
    keep = np.hypot(x, z) > .56
    s = kit.s * LENS / 5.2 / 1.02                                            # the heap stands up, so it needs rows of its own, close together
    hx, hz = (q.ravel() for q in np.meshgrid(np.arange(-.56, .56, s), np.arange(-.30, .56, s * 1.7)))
    hx = hx + s * .5 * chance(hz * 31, 1)
    mound = (np.hypot(hx, hz) <= .56) & (chance(hx * 91, hz * 53) < .22 + .78 * smooth(.50, .30, np.hypot(hx, hz)))
    x, z = np.concatenate([x[keep], hx[mound]]), np.concatenate([z[keep], hz[mound]])
    r, a = np.hypot(x, z), np.arctan2(x, z)
    h = heap_at(x, z)
    e = .01
    n = unit(np.column_stack([-(heap_at(x + e, z) - h) / e, np.ones(len(x)), -(heap_at(x, z + e) - h) / e]))
    p = np.column_stack([x, ground + h, z])
    # Paving: rings of slabs round the heap, each a little different, some of them cracked.
    ring = np.floor((r - .52) / .30)
    count = 10 + 6 * np.clip(ring, 0, 9)
    b = (a / (2 * np.pi) + .5) * count + .37 * ring
    q, c = ((r - .52) / .30) % 1, b % 1
    joint = np.minimum(np.minimum(q, 1 - q) * .30, np.minimum(c, 1 - c) * 2 * np.pi * r / count)
    slab = chance(np.floor(b) + 1, ring + 5, 2)
    crack = smooth(.030, .0, np.abs(cloud(x * 5 + 40, z * 5 + 40) - .5)) * (slab > .45)
    stone = (.34 + .50 * slab) * (.66 + .5 * cloud(x * 26 + 50, z * 15 + 50)) * (1 - .75 * crack)
    lip = (joint > .014) & (joint < .034)
    stone = np.where(joint < .014, .05, stone + .30 * lip) * smooth(2.45, 1.4, r)
    dust = smooth(.52, .34, r + .10 * (cloud(x * 9 + 20, z * 9 + 20) - .5))
    grit = .55 + .90 * cloud(x * 34 + 60, z * 26 + 60) + .45 * bump((np.arctan2(z, x) * 7 + 5 * r) % 1, .5, .2)
    wild = (r > 2.2) * .22 * cloud(x * 4 + 90, z * 5 + 90)                    # beyond the stones only bare earth
    light = stone * (1 - dust) + grit * dust + wild
    rgb = blend(np.broadcast_to(STONE, (len(x), 3)), ASH, dust)
    sign = np.where(dust > .5, look(codes(".:%,&;"), (chance(x * 71, z * 37) * 6).astype(int)), np.where(joint < .014, codes("."), np.where(lip, codes("="), codes("-"))))
    grain = chance(x * 53, z * 71)
    sign = np.where((dust <= .5) & (joint >= .034), look(codes("-=:~-%"), (grain * 6).astype(int)), sign)
    light = light * (1 - .85 * np.maximum(bump(r, .955, .045), bump(r, 1.355, .05)) * (z > 0)) * np.where(dust > .5, .44, .75 + .5 * grain)
    # Cracks in the ash through which you see the ember.
    seam = smooth(.10, .0, np.abs(cloud(x * 11 + 10, z * 13 + 10) - .5)) * smooth(.36, .12, r)
    kit.add(p, n, (1.0, 0, 0), rgb, light, sign, .2 + 1.3 * r + .3 * chance(x * 17, z * 29), 1000 + z * 200 + 260 * smooth(.5, .3, r), np.where(seam > .30, EMBERS, SOLID) + .0, hides=dust > .3)
    # The words in the second ring of slabs. They can be read from the front.
    for far, text in RUNES:
        size, letter = .044, codes(text)
        q = (np.arange(len(text)) - (len(text) - 1) / 2) * size / far
        p = np.column_stack([far * np.sin(q), np.full(len(q), ground + .006), far * np.cos(q)])
        way = np.column_stack([np.cos(q), 0 * q, -np.sin(q)])
        keep = letter > 0
        kit.add(p[keep], (0, 1.0, 0), way[keep], STONE, .5, letter[keep], 1.2 + far, 1300 + p[keep, 2] * 200, RUNE, big=size / kit.s * .85, hides=0)


def pillar(kit, x, z, r, high, seed, lean=0.0):
    """A fluted pillar that broke off long ago, on a square foot."""
    s = kit.s * .92 / (LENS / (5.2 - z))

    def shaft(low, top, rad, flutes):
        a, y = (q.ravel() for q in np.meshgrid(np.arange(-np.pi / 2, np.pi / 2, s / rad), np.arange(low, top, s * 1.3)))
        edge = top - .10 * cloud(a * 2.2 + seed * 7 + 20, np.full(len(a), seed + 3.0)) - .05 * np.abs(np.sin(a * 3 + seed))
        keep = y < edge if flutes else y < 9
        a, y, edge = a[keep], y[keep], edge[keep]
        groove = .5 + .5 * np.cos(a * 14) if flutes else np.ones(len(a))
        drum = (y - low) % .34
        chip = smooth(.62, .80, cloud(a * 4 + seed * 9 + 9, y * 9 + 9))
        light = (.30 + .70 * groove) * (.75 + .4 * cloud(a * 12 + 40, y * 30 + 40)) * (1 - .6 * chip) * np.where(drum < s * 1.4, .15, 1)
        light = np.where(edge - y < s * 2 if flutes else False, 1.1, light)
        nn = np.column_stack([np.sin(a + .30 * np.sin(a * 14) * flutes), 0 * a, np.cos(a + .30 * np.sin(a * 14) * flutes)])
        p = np.column_stack([x + rad * np.sin(a) + lean * (y - ground), y, z + rad * np.cos(a)])
        kit.add(p, nn, (1.0, 0, 0), STONE, light, np.where(groove > .6, codes("H"), np.where(groove > .3, codes("|"), codes(":"))), .8 + 1.4 * (y - ground) + .3 * chance(a * 9, y * 31))
    shaft(ground + .10, ground + high, r, True)
    shaft(ground + .06, ground + .10, r * 1.18, False)
    shaft(ground, ground + .06, r * 1.38, False)


def drum(kit, x, z, r, long, way):
    """A piece of a pillar that lies on the ground, with its round end towards you."""
    s = kit.s * .92 / (LENS / (5.2 - z))
    ax = np.array([np.cos(way), 0, np.sin(way)])
    up, out = np.array([0, 1.0, 0]), np.array([-np.sin(way), 0, np.cos(way)])
    mid = np.array([x, ground + r * .92, z])
    q, l_ = (v.ravel() for v in np.meshgrid(np.arange(0, 2 * np.pi, s / r), np.arange(0, long, s * 1.1)))
    n = up * np.cos(q)[:, None] + out * np.sin(q)[:, None]
    groove = .5 + .5 * np.cos(q * 14)
    kit.add(mid + ax * l_[:, None] + n * r, n, ax, STONE, (.25 + .7 * groove) * (.7 + .5 * cloud(q * 6 + 9, l_ * 30 + 9)), codes("="), 1.5 + .4 * chance(q, l_))
    m = np.arange(int(np.pi * r * r / (s * s * 1.2)))
    rr, a = np.sqrt((m + .5) / len(m)) * r, m * 2.39996
    grain = .5 + .5 * np.cos(rr / r * 22)
    kit.add(mid + (up * np.cos(a)[:, None] + out * np.sin(a)[:, None]) * rr[:, None], -ax, out, STONE, .35 + .45 * grain, codes("o"), 1.6)


def trees(kit):
    """Dead trees. Every branch forks until it is a twig, and every twig remembers that it can bear a blossom."""
    rng = np.random.default_rng(11)
    buds = []
    for x, z, high, side in ((-1.24, -.80, .50, 1), (1.26, -.90, .47, -1), (-1.95, -2.2, .55, 1), (1.98, -2.3, .60, -1), (-.86, -3.0, .40, -1), (.95, -3.2, .42, 1)):
        near = LENS / (5.2 - z)
        s = kit.s / near
        tips = [(np.array([x, ground, z]), np.array([.06 * side, 1.0, 0]), high, .050 if z > -1.5 else .040, 0)]
        while tips:
            p0, way, long, r, level = tips.pop()
            pieces, step = 5, long / 5
            for j in range(pieces):
                way = unit((way + rng.normal(0, .16, 3) * [1, .6, .8] + [.03 * side, .03, 0])[None])[0]
                p1 = p0 + way * step
                r1 = r * (1 - .075)
                branch(kit, p0, p1, r, r1, s, 1.0 + 1.6 * (p0[1] - ground) + .35 * level)
                if level < 4 and j > 0 and rng.random() < .55:
                    off = unit((way + rng.choice([-1, 1]) * np.array([.85, .15, .4 * rng.normal()]))[None])[0]
                    tips.append((p1, off, long * rng.uniform(.50, .72), r1 * .60, level + 1))
                p0, r = p1, r1
                if level >= 2:
                    buds.append((*(p1 + rng.normal(0, .012, 3)), rng.uniform(.018, .034), rng.random()))
            if level < 4:
                for q in (-1, 1):
                    off = unit((way + q * np.array([.60, .05, .3 * rng.normal()]))[None])[0]
                    tips.append((p0, off, long * rng.uniform(.55, .75), r * .72, level + 1))
    # The blossoms: five petals round a heart, as small as they are.
    b = np.array(buds)
    b = b[np.abs(b[:, 0] * LENS / (5.2 - b[:, 2])) < 1.3]
    b = b[rng.permutation(len(b))[:620]]
    m = np.arange(11)
    ring = np.where(m == 0, 0, np.where(m < 6, .55, 1.0))
    a = np.where(m < 6, m * 2 * np.pi / 5, (m - 6) * 2 * np.pi / 5)
    i, j = (q.ravel() for q in np.meshgrid(np.arange(len(b)), m, indexing="ij"))
    size, luck = b[i, 3], b[i, 4]
    turn = a[j] + luck * 6
    p = b[i, :3] + np.column_stack([np.cos(turn), np.sin(turn) * .85, .3 * np.sin(turn + 1)]) * (ring[j] * size)[:, None] + [0, 0, .06]
    rgb = np.where((j == 0)[:, None], GOLD, blend(np.broadcast_to(ROSE, (len(i), 3)), np.array([1.0, .82, .90]), np.clip(luck * 1.1 - .15 + .35 * (ring[j] < .9), 0, 1)))
    kit.add(p, (0, 0, 1.0), np.column_stack([np.cos(turn), np.sin(turn), 0 * turn]), rgb, .55 + .45 * luck, np.where(j == 0, codes("*"), np.where(ring[j] < .9, codes("o"), codes("*"))),
            1.0, None, BUD, big=np.minimum(size / .026, 1.1) * .80 * max(.0112 / kit.s, 1), hides=0)


def branch(kit, a, b, r, r1, s, born):
    """One piece of a branch: a bark-covered half tube, or a single line of letters once it is thin."""
    long = np.linalg.norm(b - a)
    way = (b - a) / long
    m = int(np.ceil(np.pi * r / (s * 1.0)))
    side = unit(np.cross(way, [0, 0, 1.0])[None])[0]
    if m < 2:
        u = np.arange(s / 2, long + s * .4, s) / long
        kit.add(a + way * (u * long)[:, None], (0, .3, .95), way, BARK, .75, codes("-"), born, big=.92, hides=0)
        return
    front = np.cross(side, way)
    front = front * (1 if front[2] > 0 else -1)
    u, c = (q.ravel() for q in np.meshgrid(np.arange(s / 2, long + s * .4, s) / long, (np.arange(m) + .5) / m * np.pi, indexing="ij"))
    n = side * np.cos(c)[:, None] + front * np.sin(c)[:, None]
    p = a + way * (u * long)[:, None] + n * (r + (r1 - r) * u)[:, None]
    bark = .35 + .65 * np.abs(np.sin(c * 5 + 6 * cloud(p[:, 1] * 9 + 20, c * 2 + 20)))
    kit.add(p, n, way, BARK, bark, np.where(bark > .8, codes("="), codes("-")), born, big=.95)


def mountains(kit):
    """Two rows of mountains: a sharp line, and below it the ribs that run down."""
    for z, base, high, seed, lit in ((-7.0, .42, .60, 3, .60), (-9.5, .70, .95, 8, .36)):
        near = LENS / (5.2 - z)
        s = kit.s * 1.05 / near
        x = np.arange(-1.4 / near, 1.4 / near, s)
        top = sum(w * np.abs((x * f + seed * 1.7 + 50) % 2 - 1) for w, f in ((.55, .55), (.28, 1.3), (.13, 3.1), (.06, 7.3))) * high * 1.15
        top = top * (.45 + .55 * smooth(.2, 2.2, np.abs(x))) + ground + base * .3
        y = np.arange(0, 1.2, s * 1.5)
        i, j = (q.ravel() for q in np.meshgrid(np.arange(len(x)), np.arange(len(y)), indexing="ij"))
        down = y[j]
        p = np.column_stack([x[i], top[i] - down, np.full(len(i), z)])
        rib = cloud(x[i] * 3 + down * 2.2 + 60 + seed, down * 1.1 + 60) * .6 + cloud(x[i] * 8 - down * 3 + 80, down * 2 + 80) * .5
        light = np.where(j == 0, 1.0, smooth(.50, .72, rib) * .55 * smooth(1.0, .1, down)) * lit
        slope = np.gradient(top, x)[i]
        kit.add(p, (0, 0, 1.0), np.column_stack([np.ones(len(i)), np.where(j == 0, slope, 0), 0 * slope]), STONE, light, np.where(j == 0, codes("-"), codes(":")),
                .4 + .25 * np.abs(x[i]), 140 if z > -8 else 90, FAR, hides=1)


def grass(kit):
    """What comes up between the stones once the ring of light has passed: blades, and a few flowers."""
    rng = np.random.default_rng(5)
    r, a = rng.uniform(.55, 2.2, 300), rng.uniform(-1.9, 1.9, 300)
    x, z = r * np.sin(a), r * np.cos(a)
    keep = (z < 1.75) & (np.abs(x) > .16)
    x, z = x[keep], z[keep]
    for m in range(6):
        high = rng.uniform(.6, 1.2, len(x))
        lean = np.sin(x * 40 + z * 9) * .010 * m
        p = np.column_stack([x + lean, ground + .012 + m * .0165 * high, z])
        flower = (m == 5) & (chance(x * 9, z * 7) > .45)
        kit.add(p, (0, 0, 1.0), np.column_stack([lean + .001, 0 * x + .03, 0 * x]) if m < 5 else (1.0, 0, 0), np.where(flower[:, None], ROSE, LEAF) if m == 5 else LEAF,
                np.where(flower, 1.0, .30 + .11 * m), np.where(flower, codes("*"), codes("-")) if m == 5 else codes("-"), 1.0, 1700 + z * 300, BUD + 0.0, big=(np.where(flower, 1.25, .75) * .9 if m == 5 else .75) * max(.0100 / kit.s, 1), hides=0)


def plan_world(k):
    kit = Kit(k)
    ground_letters(kit)
    for q in ((-.98, -.25, .085, .98, 1, .02), (1.02, -.35, .085, .70, 2, -.02), (-.62, -1.7, .085, .62, 3, .0), (.66, -1.8, .085, .95, 4, .015)):
        pillar(kit, *q)
    drum(kit, .74, .40, .095, .30, -.35)
    drum(kit, -.93, .62, .085, .20, 2.6)
    trees(kit)
    mountains(kit)
    grass(kit)
    a = np.concatenate(kit.parts)
    return a[:, :3], a[:, 3:6], a[:, 6:9], a[:, 9:12], a[:, 12], a[:, 13].astype("i4"), a[:, 14], a[:, 15], a[:, 16], a[:, 17], a[:, 18], chance(a[:, 0] * 37, a[:, 1] * 59, a[:, 2] * 11)


def world(t, a, plan, body, cam, k):
    p, n, along, rgb, light, sign, born, order, kind, big, hides, luck = plan
    here = smooth(0, .35, t - born)
    r = np.hypot(p[:, 0], p[:, 2])
    # The ring of the cry runs out over everything.
    ring = (a - CRY) * 1.15
    passed = bump(r + .25 * smooth(ground + .1, .4, p[:, 1]), ring, .13) * float(smooth(3.4, .6, a - CRY)) * float(a > CRY)
    after = smooth(0, 1.6, (t - CRY) * 1.15 - r * .85 - .3 - 1.1 * luck)      # what has come to life stays alive
    # The fire of the bird is one lamp, the moon another.
    lamp = np.array([0.0, max(body[1] + .15, ground + .16), .12])
    way = lamp - p
    far = np.sqrt(dot(way, way))
    warm = heat(t) * (.10 + .90 * np.maximum(dot(n, way) / far, 0)) / (.35 + 1.5 * far * far) * 1.05
    moon = .09 + .36 * smooth(.05, .30, dot(n, MOON)) + .30 * smooth(.60, .85, dot(n, MOON))
    eye, *_ = cam
    front = np.where(hides > .5, dot(n, eye - p), 1.0)
    cold = rgb * (light * moon * .80)[:, None] * np.array([.62, .80, 1.25])
    fire = (light * np.minimum(warm, 1.15))[:, None] * (np.array([1.0, .36, .07]) * .75 + .25 * rgb)
    out = cold + fire + (passed * (.25 + light) * .9)[:, None] * GOLD
    # The words in the stones, the seams in the ash, the mountains, the blossoms.
    pulse = .5 + .5 * np.sin(p[:, 0] * 5 - t * 1.4)
    lit = after * (.62 + .30 * pulse) + passed
    out = np.where((kind == RUNE)[:, None], cold * .9 + fire * .8 + blend(GOLD * lit[:, None], HOT, .5 * passed) * lit[:, None], out)
    pump = smooth(EMBER - .6, FIRE, a) * (.45 + .55 * np.sin(t * 2.6 - r * 5) ** 2) * (1 - .35 * float(smooth(CRY, CRY + 2, a)))
    last = .35 * bump(r, .10, .10) * float(smooth(1.0, 2.2, t))
    out = np.where((kind == EMBERS)[:, None], out * .4 + on(FLAME, .28 + .50 * pump * (.6 + .6 * luck)) * (1.25 * pump + last)[:, None], out)
    dawn = float(smooth(SUN, SUN + 4, t))
    out = np.where((kind == FAR)[:, None], light[:, None] * (np.array([.13, .20, .50]) * (1 - .4 * dawn) + np.array([1.0, .22, .12]) * dawn * .55 * np.exp(-(p[:, 0] / 2.6) ** 2)[:, None]), out)
    out = np.where((kind > FAR + .5)[:, None], rgb * (light * after)[:, None] * (.62 + .30 * np.minimum(warm, 1))[:, None] + (bump(after, .45, .2) * .6)[:, None] * HOT, out)
    land = bump(t - born, .28, .12)
    out = out * here[:, None] + (land * .30 * light * (kind < BUD))[:, None] * np.array([.7, .85, 1.25])
    sway = .012 * (kind > FAR + .5) * np.sin(t * 1.7 + p[:, 0] * 6 + p[:, 2] * 4) * smooth(ground, 0, p[:, 1])
    p = np.column_stack([p[:, 0] + sway, p[:, 1], p[:, 2]])
    xy, near = project(p, cam)
    end, _ = project(p + along * .01, cam)
    size = np.where(kind > FAR + .5, .25 + .75 * after, 1.0)
    sharp = np.where(front > 0, sign, 0)
    return Loose(xy, .0152 * k * big * near * size, out, sharp, end - xy, order, (front > 0) & (hides > .5) & (here > .5), 60)


# ---------------------------------------------------------------------------------------------------------------
# The sun of words, and the stars
# ---------------------------------------------------------------------------------------------------------------
def plan_sun(k):
    """Rings of words. The upper half reads from left to right, and the lower half too, because there the line runs back."""
    parts, text = [], codes(WORDS)
    base = .0205 * max(k, .62)
    for j, r in enumerate(np.arange(.30, .66, .047)):
        size = base * (1.25 if j in (2, 5) else 1.0)
        for half in (1, -1):
            m = int(np.pi * r / size)
            q = (np.arange(m) + .5) / m * np.pi
            a = np.pi - q if half > 0 else np.pi + q
            letter = np.where(np.abs(np.sin(a)) > .5 * size / r + .05, text[(np.arange(m) + j * 5) % len(text)], 0)   # a gap where the halves meet
            way = np.column_stack([np.sin(a), -np.cos(a)]) * half
            parts.append(np.column_stack([r * np.cos(a), r * np.sin(a), way, letter, np.full(m, size), np.full(m, j), np.full(m, r)]))
    for i in range(72):                                                      # the rays, long and short in turn
        a, long = i / 72 * 2 * np.pi, (.17, .07, .11, .07)[i % 4]
        r = np.arange(.665, .665 + long, base)
        parts.append(np.column_stack([r * np.cos(a), r * np.sin(a), np.full(len(r), np.cos(a)), np.full(len(r), np.sin(a)), np.full(len(r), codes("-")[0]), np.full(len(r), base), 9 + 0 * r, r]))
    a = np.concatenate(parts)
    return a[:, 0], a[:, 1], a[:, 2:4], a[:, 4].astype("i4"), a[:, 5], a[:, 6], a[:, 7]


def sun(t, a, burn, plan, cam):
    x, y, way, sign, size, ring, r = plan
    up = float(smooth(0, 1, smooth(SUN, SUN + 4.5, t)))
    mid = np.array([-cam[3][0] * .55, -1.05 + 1.62 * up - cam[3][1] * .5])
    strong = float(smooth(SUN, SUN + 1.2, t)) * (.35 + .65 * float(smooth(OPEN, CRY, a))) * (1 - .6 * burn)
    wave = bump((r * 1.6 - t * .22) % 1.0, .5, .16)
    lit = np.where(ring > 8, .60 - 1.6 * (r - .66), .42 + .20 * ((ring == 2) | (ring == 5)) + .34 * wave)
    above = smooth(-.60, -.40, y + mid[1])                                   # it comes up from behind the mountains
    light = lit * above * strong * (.92 + .08 * np.sin(t * 3 + r * 40))
    rgb = on(FLAME, .40 + .42 * light + .10 * (ring == 2))
    at = np.column_stack([x + mid[0], y + mid[1], x * 0])
    return Loose(at, size, rgb * light[:, None], sign, np.column_stack([way, x * 0]), 60)


def stars(t, k):
    i = np.arange(150) + 1.0
    x, y, b = 2.4 * chance(i, 1) - 1.2, 1.5 * chance(i, 2) - .25, chance(i, 3)
    light = (.16 + .60 * b ** 4) * (.65 + .35 * np.sin(t * (1 + b) + i)) * float(smooth(.2, 2.5, t)) * (1 - .45 * float(smooth(SUN, SUN + 4, t)))
    return Loose(np.column_stack([x, y, x * 0]), .0150 * max(k, .55), light[:, None] * np.array([.70, .82, 1.15]), np.where(b > .82, codes("+"), codes(".")), flat(len(i)), 5)


# ---------------------------------------------------------------------------------------------------------------
# Fire and air
# ---------------------------------------------------------------------------------------------------------------
def plan_fire(k):
    """A place for every letter that can burn: one sheet behind the bird, one before it."""
    parts, s = [], .0150 * k
    for z, wide, high in ((-.16, .56, .78), (.34, .46, .30)):
        x, y = (q.ravel() for q in np.meshgrid(np.arange(-wide, wide, s), np.arange(0, high, s * 1.45)))
        parts.append(np.column_stack([x, y, np.full(len(x), z), np.full(len(x), wide), np.full(len(x), high), chance(x * 51, y * 87)]))
    return tuple(np.concatenate(parts).T)


def fire(t, a, burn, plan, cam, k):
    x, y, z, wide, high, luck = plan
    big = float(.30 * smooth(FIRE - 1.0, FIRE, a) + .70 * smooth(FIRE, RISE[0] + .8, a) - .52 * smooth(RISE[1], CRY, a) + .55 * bump(a, CRY + .3, .6))
    if burn:
        big = max(big, .95 * float(smooth(.0, .35, burn) * smooth(1.0, .8, burn)))
    h = y / high
    # Tongues: noise that streams up, pulled together towards the top.
    q = x / (1 - .45 * h) + .05 * np.sin(y * 9 - t * 4.2 + z * 7) * h
    n = cloud(q * 7.5 + 40 + z * 20, y * 4.2 - t * 2.4 + 400) * .62 + cloud(q * 17 + 60, y * 9 - t * 4.1 + 700) * .38
    edge_ = 1 - (x / wide) ** 2
    body = n + .95 * edge_ - h * (1.35 / (big + .02)) - .80
    light = smooth(.0, .42, body) * float(smooth(0, .1, big))
    core = smooth(.12, .62, body)
    rgb = on(FLAME, .28 + .66 * core * (1 - .35 * h))
    p = np.column_stack([x, ground + .03 + heap_at(x, z * 0 + .05) * .8 + y, z])
    xy, near = project(p, cam)
    lean = .5 * np.sin(y * 9 - t * 4.2 + z * 7)
    return Loose(xy, .0150 * k * near, rgb * (light * (.42 + .40 * core))[:, None], pick(" .'^()sS$&8", core * .9 + .1, luck * 2 - 1), np.column_stack([x * 0 + 1, .3 * lean, x * 0]), np.where(z > 0, 6500, 2300),
                 False, 10)


def tongues(t, a, burn, stand, cam, k):
    """Small flames that let go of the ends of the feathers, each with a tail that remembers where it was."""
    who = np.where((KIND == FLIGHT) | (KIND == PLUME))[0]
    place, d, s, curl, _lift, size = stand
    long, c = (LONG * size)[who], curl[who] + .001
    tip = place[who] + d[who] * (long * np.sin(c) / c)[:, None] + s[who] * (long * (1 - np.cos(c)) / c)[:, None]
    way = d[who] * np.cos(c)[:, None] + s[who] * np.sin(c)[:, None]
    i, m, j = (q.ravel() for q in np.meshgrid(np.arange(len(who)), np.arange(9), np.arange(5), indexing="ij"))
    b = chance(i + 1.0, m + 1.0)
    life = (t * (.55 + .35 * b) + chance(i + 3.0, m + 7.0) - j * .030) % 1.0
    rise_ = life * (.12 + .13 * b)
    p = tip[i] + way[i] * (rise_ * .55 - .035)[:, None] + np.column_stack([.018 * np.sin(life * 9 + b * 20 + t) + (b - .5) * .045, rise_ * .95, 0 * b])
    show = float(smooth(OPEN + .6, CRY, a)) * (1 - float(smooth(.2, .5, burn))) * np.where(KIND[who] == PLUME, .35, 1.0)[i]
    light = np.sin(np.pi * np.clip(life, 0, 1)) ** .7 * (1 - life) * (1 - j * .16) * show * 1.5
    rgb = np.array([[.95, .30, .05]]) * (1 - life[:, None]) + np.array([[.8, .06, .02]]) * life[:, None] + np.array([[.15, .35, .08]]) * ((1 - life) ** 3)[:, None]
    xy, near = project(p, cam)
    return Loose(xy, .0140 * max(k, .5) * near * (1.05 - .5 * life), rgb * light[:, None], np.where(j == 0, codes("^"), np.where(j == 1, codes("("), codes("'"))), np.zeros((len(i), 3)), 2950)


def sparks(t, a, burn, cam, k):
    """Embers rise from the heap in a slow spiral. With the cry a great many fly out at once."""
    n = np.arange(420)
    b, c, e = chance(n + 1.0, 11), chance(n + 1.0, 12), chance(n + 1.0, 13)
    i, j = (q.ravel() for q in np.meshgrid(n, np.arange(3), indexing="ij"))
    life = (t * (.10 + .13 * b[i]) + c[i] - j * .006) % 1.0
    turn = e[i] * 6.283 + life * (3 + 3 * b[i])
    wide = .10 + .62 * life ** .8 * (.4 + c[i])
    p = np.column_stack([wide * np.cos(turn), ground + .12 + 2.2 * life * (.55 + .6 * e[i]), wide * np.sin(turn) * .8])
    many = float(.12 * smooth(EMBER, FIRE, a) + .88 * smooth(FIRE, RISE[0] + .6, a) - .45 * smooth(CRY + 1, CRY + 4, a)) + .5 * float(burn > .1)
    light = (e[i] < many) * np.sin(np.pi * life) ** .6 * (1 - .30 * j) * (.55 + .45 * np.sin(t * (6 + 5 * b[i]) + e[i] * 30)) * .95
    rgb = np.where((b[i] > .75)[:, None], GOLD, np.array([1.0, .26, .05]))
    xy, near = project(p, cam)
    return Loose(xy, .0135 * max(k, .5) * near * (.7 + .5 * b[i]) * (1 - .2 * j), rgb * light[:, None], np.where(j == 0, look(codes("*+.o"), (c[i] * 4).astype(int)), codes(".")),
                 np.zeros((len(i), 3)), np.where(p[:, 2] > .12, 6600, 2200))


def flakes(t, cam, k):
    """Ash that falls. After the cry the same flakes are petals."""
    i = np.arange(230) + 1.0
    b, c, e = chance(i, 21), chance(i, 22), chance(i, 23)
    fall = (t * (.030 + .035 * b) + c) % 1.0
    p = np.column_stack([-1.5 + 3 * e + .10 * np.sin(t * .8 + b * 30) + .10 * float(gust(t, .5)), 1.35 - 2.35 * fall, -1.2 + 2.0 * b + .06 * np.cos(t * .9 + c * 20)])
    petal = smooth(0, 1.5, t - CRY - 1.5 - 5 * c)
    light = (.16 + .20 * c) * float(smooth(.5, 2.5, t)) * smooth(0, .06, fall) * smooth(1, .95, fall) * (1 + 1.1 * petal * (e > .35))
    rgb = blend(np.broadcast_to(np.array([.55, .66, 1.0]), (len(i), 3)), ROSE, petal * (e > .35))
    xy, near = project(p, cam)
    turn = t * (.8 + b) + c * 9
    return Loose(xy, .0140 * max(k, .5) * near * (.7 + .5 * b), rgb * light[:, None], np.where(petal > .5, codes("o"), look(codes(".,'~"), (c * 4).astype(int))),
                 np.column_stack([np.cos(turn), np.sin(turn), 0 * turn]), np.where(p[:, 2] > .15, 6700, 1500))


def cry(t, a, body, cam, k):
    """You can see the cry: three rings of light in the air, written with its own sound."""
    x = a - CRY
    n = 84
    m, j = (q.ravel() for q in np.meshgrid(np.arange(n), np.arange(3), indexing="ij"))
    r = np.maximum(x * 1.25 - j * .15, 0)
    q = m / n * 2 * np.pi
    light = (r > .02) * float(x > 0) * np.exp(-np.maximum(r - .1, 0) * 2.0) * (.75 - .2 * j) * smooth(1.6, 1.1, r)
    at = np.column_stack([.16 + r * np.cos(q), body[1] + .66 + r * np.sin(q), 0 * r])
    text = codes("skree")
    way = np.column_stack([np.sin(q), -np.cos(q), 0 * q]) * np.where(np.sin(q) < 0, -1, 1)[:, None]
    return Loose(at, .034 * (.35 + .9 * r), HOT * light[:, None], text[np.where(np.sin(q) < 0, m, -m) % 5], way, 1980)


# ---------------------------------------------------------------------------------------------------------------
# Putting it together, 60 times a second
# ---------------------------------------------------------------------------------------------------------------
@kept
def plan(k):
    return on_card({"feathers": plan_feathers(k), "flesh": plan_flesh(k), "world": plan_world(k), "sun": plan_sun(k), "fire": plan_fire(k)})


def draw(t, mouse, k):
    p, t, mouse = plan(k), float(t), touch(mouse)
    FEELS["hand"] = mouse
    a, burn = age_of(t)
    cam, body, stand = camera(t, mouse), body_at(t, a), pose(t, a, mouse)
    return Stack([stars(t, k), sun(t, a, burn, p["sun"], cam), world(t, a, p["world"], body, cam, k), feathers(t, a, burn, p["feathers"], stand, cam, k),
                  flesh(t, a, burn, p["flesh"], mouse, cam, k), fire(t, a, burn, p["fire"], cam, k), tongues(t, a, burn, stand, cam, k), sparks(t, a, burn, cam, k),
                  flakes(t, cam, k), cry(t, a, body, cam, k),
                  *craft.sparks(mouse, ["#ff7a1a", "#ffc637", "#ff3d12", "#fff0c8"], k, many=110, reach=.70, fall=-.42, over=2.0, size=.022)],
                 step=.0165 * k, give=(.05, .1, .06, .8, .5))


#> 10
scene = Scene(seconds=SECONDS, background="black", letters=70)
bird = scene.add(Letters(draw=draw, plan=plan, finest=.42))
scene.mouse.follow(bird)
scene.camera.place(at=(0, 0, 7), look=(0, 0, 0), zoom=20.25)
scene.ending("scatter", over=1.2)
scene.play()
