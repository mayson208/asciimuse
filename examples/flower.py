"""A star falls into a meadow at night, and a blue flower grows where it fell. Then the flower gives the light back: a whole sky full.

It is dark. One star comes down beside a pool, and its light runs out through the grass. Where it fell the light climbs up a stem, runs
through the veins of the gold leaves, and wakes a bud. The flower opens row by row, more than a hundred petals round a warm heart. When it
is all open its seeds rise as sparks, find their places among the stars, and draw a great flower that fills the sky: make a wish. And the
meadow answers. Every small flower in it opens, from here to the fence. Live, one more star falls about once a minute, and it all comes back.

How the script works: the meadow is built once as one long list of letters, with the kit from asciimuse.craft, and only light, wind and
camera change. The blue flower is made of sheets that bend each frame, because it opens and moves. The sky is written on the picture you
see at the end, and hangs far away behind everything. The pool draws the same sky once more, upside down, wherever the way to it goes
through the water.

Measures: the flower is about two and a half high and stands near 0. x runs to the right, y up from the ground, z towards you.
"""
import numpy as np

from asciimuse import Letters, Loose, Scene, Stack, craft, look, on_card
from asciimuse.craft import (
    Kit,
    arc,
    blend,
    bump,
    carried,
    chance,
    cloud,
    codes,
    colour,
    dot,
    edge,
    fibres,
    follow,
    grown,
    hot,
    kept,
    ladder,
    midrib,
    on,
    pick,
    shade,
    sheet,
    smooth,
    sparks,
    spline,
    standing,
    surface,
    touch,
    unit,
)

SECONDS = 27

# ---------------------------------------------------------------------------------------------------------------
# The story, in seconds
# ---------------------------------------------------------------------------------------------------------------
#> 0.2 6
FALLS, LAND = .5, 1.9                                                        # a star falls, and touches the ground
CLIMBS = 2.7                                                                 # so long the light needs to the top of the stem
OPENS = 4.7                                                                  # the first petals of the great flower let go
ROWS = 3.0                                                                   # so long until the innermost row follows
SEEDS = 12.0                                                                 # the first seed rises
DRAWS = 15.0                                                                 # the lines between the stars begin
DONE = 18.0                                                                  # the flower in the sky is whole, and the meadow answers
FADES = 41.0                                                                 # it goes out again, star by star
ROUND = 52.0                                                                 # live, the next star falls after so many seconds

# ---------------------------------------------------------------------------------------------------------------
# Colours
# ---------------------------------------------------------------------------------------------------------------
BLUE = ladder(colour("#030a30"), colour("#0b2fae"), colour("#2f7dff"), colour("#cfe8ff"))
OLD = ladder(colour("#0a0630"), colour("#3320a0"), colour("#6a62ff"), colour("#d9d4ff"))
GILT = ladder(colour("#1c0a00"), colour("#8a4206"), colour("#ffa51f"), colour("#fff0b8"))
RUST = ladder(colour("#1c0500"), colour("#8a2a06"), colour("#ff7a1f"), colour("#ffe0a0"))
GREEN = ladder(colour("#02140f"), colour("#0b5040"), colour("#2fb088"), colour("#c4ffe0"))
GOLD, EMBER, ICE, PALE = colour("#ffbe3a"), colour("#ff6a14"), colour("#d6ecff"), colour("#fff4d8")
MOON, NIGHT, ROYAL, SKYBLUE = colour("#9dbcff"), colour("#31509f"), colour("#2b6cff"), colour("#7fb4ff")
GRASS, TEAL, MOSS, VIOLET = colour("#1f9a5c"), colour("#1a8f8c"), colour("#6fae3a"), colour("#a45cff")
WOOD, STONE, REED, WHITE = colour("#a08468"), colour("#8492b8"), colour("#a8683a"), colour("#eef4ff")
SKY_IN_WATER = colour("#4d8cff")
UP = np.array([0, 1.0, 0])

# ---------------------------------------------------------------------------------------------------------------
# The meadow, in tables
# ---------------------------------------------------------------------------------------------------------------
FOOT = np.array([-.30, .07, .0])                                             # here the star falls and the flower grows
POOL, POOL_WIDE, WATER = np.array([3.45, -2.40]), np.array([3.25, 4.25]), -.13
# stones: where, how big, how much moss
STONES = [((3.95, -.02, .55), (.58, .44, .44), .75), ((4.75, -.04, .85), (.34, .24, .30), .3), ((3.25, -.10, .95), (.22, .15, .18), .5), ((.22, -.02, -1.75), (.42, .32, .32), .6),
          ((.36, -.06, -.75), (.20, .13, .17), .2), ((.62, -.08, .55), (.24, .15, .18), .6), ((-.05, -.02, -3.6), (.34, .24, .26), .4), ((1.1, -.02, -6.4), (.44, .30, .30), .7),
          ((2.0, -.05, -6.95), (.26, .18, .2), .3), ((-2.35, .0, 1.0), (.34, .22, .26), .8), ((5.7, 0, -.4), (.5, .36, .4), .4), ((4.7, -.02, -7.0), (.5, .32, .3), .5), ((6.5, 0, -5.0), (.6, .4, .4), .5)]
FENCE = [(-5.9, 1.4), (-4.75, -.1), (-3.85, -1.7), (-3.15, -3.4), (-2.6, -5.2), (-2.15, -7.1), (-1.75, -9.2)]
TREE = np.array([-6.1, -.15, -11.5])

# ---------------------------------------------------------------------------------------------------------------
# The great flower and its two buds: where, how big, how far it tips towards you and aside, when it opens, how far
# ---------------------------------------------------------------------------------------------------------------
FLOWERS = [((-.24, 2.70, .22), 1.26, 1.00, -.06, OPENS, 1.0),
           ((1.18, 1.72, .30), .46, .66, .50, 7.4, .55),
           ((-1.46, 1.62, .34), .27, .42, -.55, 8.6, .16)]
HEAD = np.array([f[0] for f in FLOWERS])
SIZE, TILT, YAW, WHEN, WIDE = (np.array([f[i] for f in FLOWERS], float) for i in range(1, 6))
MANY = [112, 46, 20]                                                         # petals
AGED, SEPALS = 17, 9                                                         # old petals under the great flower, and green leaves round each bud
STEMS = [(2.55, .054), (1.75, .031), (1.45, .024)]                           # how long and how thick
LEAVES_AT = [0, .40, .30]                                                    # how far up the side stems leave

# ---------------------------------------------------------------------------------------------------------------
# The camera
# ---------------------------------------------------------------------------------------------------------------
LENS, AWAY, FAR = 3.4, 8.2, 55.0


def story(t):
    """The clock of the story. It starts again with every round, and only the growing of the flower does not."""
    return t % ROUND


def gaze(t):
    """How far the camera looks up into the sky, from 0 to 1."""
    s = story(t)
    first = float(1 - smooth(.4, 2.5, s))
    again = float(smooth(48.0, 51.5, s))
    return max(first, again, float(smooth(SEEDS + .4, 16.6, s) * (1 - smooth(FADES, FADES + 4, s))))


def seen_from(high, turn, close, tilt=0.0):
    """high: 0 looks at the flower, 1 at the sky above it. close: how far away, 1 is usual."""
    aim = np.array([-.05 + 1.13 * high, 2.12 + 1.46 * high - 2.1 * (1 - close) * (1 - high), 0])
    away = (AWAY + 4.3 * high) * close
    return craft.camera(np.array([aim[0] + np.sin(turn) * away, 2.55 + tilt - .7 * (1 - close), np.cos(turn) * away]), aim)


def camera(t, mouse):
    high = gaze(t)
    close = 1 - .30 * float(1 - smooth(3.4, 7.6, t)) * (1 - high)
    turn = (1 - .72 * high) * (.09 * np.sin(t * .17 + .4) + .15 * mouse[0]) + .012 * np.sin(t * .4)
    return seen_from(high, turn, close, .35 * mouse[1] * (1 - .75 * high))              # the words must stay in the picture


def project(p, cam):
    return craft.project(p, cam, LENS)


LAST = seen_from(1.0, 0.0, 1.0)                                              # the picture at the end. The sky is written on it


def sky_place(x, y):
    """The place far away that you see at x, y in the last picture."""
    eye, right, up, ahead = LAST
    return (x * FAR / LENS)[:, None] * right + (y * FAR / LENS)[:, None] * up + (eye + ahead * FAR)


def rank(near, front=0.0):
    """The order for the Stack. It follows the size on the screen, so a step of one letter counts the same near and far."""
    return np.minimum(200 + 7500 * (near + front * near * near / LENS), 8960)


def fine(k, deep=AWAY):
    """How big a letter is at this distance, so that it has a normal size on the screen."""
    return .0146 * k * deep / LENS


# ---------------------------------------------------------------------------------------------------------------
# Ground, pool and wind
# ---------------------------------------------------------------------------------------------------------------
def pool(x, z):
    """Below 1 is water, 1 is the edge."""
    a, b = (x - POOL[0]) / POOL_WIDE[0], (z - POOL[1]) / POOL_WIDE[1]
    turn = np.arctan2(b, a)
    return (np.abs(a) ** 3 + np.abs(b) ** 3 + 1e-6) ** (1 / 3) * (1 + .07 * np.sin(turn * 3 + 1.0) + .04 * np.sin(turn * 5 + 2.4))


def half(d):
    """How far the meadow reaches to each side at this distance. Enough for a wide picture, also when the camera has gone back."""
    return .80 * d + 4.4


def ground(x, z):
    """A small rise under the flower, soft waves further out, and a hollow for the pool."""
    r2 = (x - FOOT[0]) ** 2 + (z - FOOT[2]) ** 2
    y = .07 * np.exp(-r2 / 1.4) + .30 * smooth(2.0, 7.0, np.sqrt(r2)) * (cloud(x * .33 + 20, z * .33 + 20) - .35)
    return y - .20 * smooth(1.22, .98, pool(x, z))


def wind(t, x, z):
    """How hard the wind blows at a place: a breath that never stops, and a gust that walks over the meadow every nine seconds."""
    return .15 * np.sin(t * 1.1 - x * .7 + z * .4) + .07 * np.sin(t * 2.7 - x * 1.9 + z * 1.1) + .85 * gusts(t, x, z)


def gusts(t, x, z):
    q = (t * 2.3 - x * .62 - z * .22 + 4.0) % 20.7
    return np.exp(-((q - 10.0) / 1.7) ** 2)


def flower_wind(t):
    return float(wind(t, FOOT[0], FOOT[2]))


# ---------------------------------------------------------------------------------------------------------------
# Building the meadow: everything that stands still
# ---------------------------------------------------------------------------------------------------------------
def turf(kit, k):
    """The ground, row after row from here to the back. Mostly dark: only tufts and clover catch the moon."""
    rows, d = [], 4.2
    while d < 27:
        z, s = AWAY - d, fine(k, d)
        x = np.arange(-half(d), half(d), s * 1.04)
        rows.append(np.column_stack([x + s * .5 * (len(rows) % 2), np.full(len(x), z), np.full(len(x), s)]))
        d += .0146 * k * d * d / (LENS * 1.95) * 1.02
    x, z, s = np.concatenate(rows).T
    keep = (pool(x, z) > 1.0) & (cloud(x * 1.3 + 40, z * 1.6 + 40) + .5 * cloud(x * 4 + 9, z * 5 + 9) > .62) & (chance(x * 13, z * 29) > .42)
    x, z, s = x[keep], z[keep], s[keep]
    y, e = ground(x, z), .05
    n = unit(np.column_stack([ground(x - e, z) - ground(x + e, z), np.full(len(x), 2 * e), ground(x, z - e) - ground(x, z + e)]))
    patch = cloud(x * 2.3 + 3, z * 3.1 + 3)
    bank = bump(pool(x, z), 1.04, .05)
    rgb = blend(blend(np.broadcast_to(GRASS, (len(x), 3)), TEAL, patch), STONE, bank * .7)
    turn = 6.283 * chance(x * 7, z * 11)
    kit.add(np.column_stack([x, y, z]), n, np.column_stack([np.cos(turn), 0 * x, np.sin(turn)]), rgb, light=.18 + .42 * smooth(.35, .9, patch) + .35 * bank, size=s * 1.03, hides=1.9)


def stones(kit, k):
    """Old stones at the water, with moss on their heads and cracks in their sides."""
    for number, (at, r, moss) in enumerate(STONES):
        kit.size = fine(k, AWAY - at[2])
        at, r = np.array(at), np.array(r)

        def rock(u, v, at=at, r=r, seed=number * 7.3):
            a, b = np.clip(u, 0, 1) * np.pi * .62, v * 2 * np.pi
            q = np.column_stack([np.sin(a) * np.cos(b), np.cos(a), np.sin(a) * np.sin(b)])
            rough = 1 + .22 * (cloud(q[:, 0] * 1.6 + seed + 9, q[:, 2] * 1.6 + q[:, 1] + 9) - .5) + .07 * (cloud(q[:, 0] * 5 + seed + 9, q[:, 2] * 5 + q[:, 1] * 3 + 9) - .5)
            flat = np.sign(q) * np.abs(q) ** .86                              # not a ball: broad sides, and a flat head
            return at + flat * r * rough[:, None]

        def skin(u, v, p, n, at=at, r=r, moss=moss, seed=number * 7.3):
            q = (p - at) / r
            green = smooth(.42, .62, .62 * n[:, 1] + .5 * cloud(p[:, 0] * 6 + seed + 9, p[:, 2] * 6 + 9) - .35 * (1 - moss))
            crack = smooth(.035, .0, np.abs(cloud(q[:, 0] * 2.3 + seed + 20, q[:, 1] * 2.9 + q[:, 2] + 20) - .5)) * (1 - green)
            grain = cloud(p[:, 0] * 21 + 9, p[:, 1] * 26 + p[:, 2] * 9 + 40)
            wet = smooth(.10, -.02, p[:, 1])
            return {"rgb": blend(np.broadcast_to(STONE, (len(u), 3)), MOSS, green), "light": (.62 + .42 * grain) * (1 - .75 * crack) * (1 - .45 * wet) + .15 * green}
        kit.surface(rock, STONE, skin, out=lambda p, at=at: p - at, across=True)
    kit.size = fine(k)


def fence(kit, k):
    """An old fence that walks away to the left. One post leans, one rail has come down."""
    def grain(u, v, p, n):
        return {"light": .55 + .45 * (.5 + .5 * np.sin(v * 25 + 3 * cloud(u * 9 + 5, v * 4 + 5))) * (.8 + .4 * cloud(u * 14 + 3, v * 9 + 3))}
    tops = []
    for i, (x, z) in enumerate(FENCE):
        kit.size = fine(k, AWAY - z)
        y0 = float(ground(np.array([x]), np.array([z]))[0])
        lean = (.17 if i == 2 else .03 * np.sin(i * 2.7)) * np.array([1.0, 0, .5])
        high = .98 + .07 * np.sin(i * 1.9)
        at = np.array([x, y0 - .05, z])
        kit.pipe([at, at + lean * .5 + UP * high * .5, at + lean + UP * high], .078, WOOD, .070, paint=grain)
        kit.ball(at + lean + UP * high, (.074, .035, .074), WOOD, light=1.25)
        tops.append((at, lean, high))
    for i in range(len(FENCE) - 1):
        kit.size = fine(k, AWAY - (FENCE[i][1] + FENCE[i + 1][1]) / 2)
        (a, la, ha), (b, lb, hb) = tops[i], tops[i + 1]
        for q in (.42, .80):
            one, two = a + la * q + UP * ha * q, b + lb * q + UP * hb * q
            if i == 1 and q == .80:                                          # this one hangs from one nail only
                two = two * [1, 0, 1] + UP * (b[1] + .07) + (one - two) * [.10, 0, .10]
            sag = (one + two) / 2 - UP * .035
            kit.pipe(spline([one - (two - one) * .05, sag, two + (two - one) * .05], 12), .043, WOOD, .039, paint=grain)
    kit.size = fine(k)


def old_tree(kit, k):
    """One tree on the rise behind the fence, bent by the wind of many years."""
    kit.size = fine(k, AWAY - TREE[2])
    rng, leaves = np.random.default_rng(12), []

    def grow(at, way, long, r, level):
        mid = at + way * long * .5 + rng.normal(0, .05, 3) * long
        end = at + way * long
        kit.pipe(spline([at, mid, end], 8), r, WOOD * .55, r * .66, light=.55, tight=1.0)
        if level == 0:
            leaves.append(end)
            return
        if level < 3:
            leaves.append(mid + (0, .1, 0))
        for i in range(3 if level > 1 else 2):
            a = i * 2.1 + rng.random() * 1.5
            out = np.array([np.cos(a) * .75 + .22, .62 + .25 * rng.random(), np.sin(a) * .55])
            grow(end, unit((way * .55 + out * .8)[None])[0], long * (.68 + .12 * rng.random()), r * .62, level - 1)
    grow(TREE.copy(), np.array([.10, .99, 0]), 1.25, .20, 3)
    middle = np.mean(leaves, 0)
    for number, at in enumerate(leaves):
        r = .30 + .17 * rng.random()

        def tuft(u, v, p, n, number=number):
            q = cloud(p[:, 0] * 5 + 50, p[:, 1] * 5 + number)
            return {"keep": q + .3 * chance(p[:, 0] * 31, p[:, 1] * 47) > .62, "light": .20 + .85 * q ** 1.5, "way": unit(np.cross(n, UP) + n * .3 + 1e-6), "rgb": blend(np.broadcast_to(TEAL, (len(u), 3)), GRASS, q)}
        kit.ball(at, (r * 1.15, r * .95, r), TEAL, tuft, out=lambda p, at=at: (p - at) + .5 * (p - middle))
    kit.size = fine(k)


def hills(kit, k):
    """Three rows of hills, each fainter than the one before it, with woods along their backs."""
    for z, high, dim, wood in ((-19.0, .25, .60, .55), (-27.0, 1.35, .46, .42), (-38.0, 3.3, .40, .12)):
        d = AWAY - z
        kit.size = fine(k, d)

        def back(x, z=z, high=high):
            return high + d_(z) * (.052 * cloud(x * 2.1 / d_(z) + 30, z) + .030 * cloud(x * 6.0 / d_(z) + 50, z))

        def ridge(u, v, z=z, d=d, wood=wood):
            x = (v - .5) * 2 * half(d)
            jag = wood * smooth(.40, .75, cloud(x * 5 / d + 11, z + 3)) * (.30 + 1.1 * chance(np.floor(x * 2.2), z) * (1 - np.abs((x * 2.2) % 1 - .5) * 2))
            return np.column_stack([x, back(x) + jag * np.maximum(1 - u * 5, 0) - u * (d * .062 + 1.3), z + u * 3.0])

        def slope(u, v, p, n, dim=dim, d=d):
            fields = cloud(p[:, 0] * 9 / d + 60, p[:, 1] * 2.4 + 30) * .6 + .4 * cloud(p[:, 0] * 30 / d + 60, p[:, 1] * 7 + 30)
            crest = np.exp(-(u / .055) ** 2)
            keep = (fields > .40) | (u < .10)
            return {"light": dim * (.95 * crest * (.15 + 1.1 * smooth(.3, .7, cloud(p[:, 0] * 14 / d + 5, p[:, 0] * 0 + 8))) + .55 * smooth(.42, .85, fields) * (1 - .75 * u)), "keep": keep, "rgb": blend(np.broadcast_to(NIGHT, (len(u), 3)), SKYBLUE, .55 * crest)}
        kit.surface(ridge, NIGHT, slope, out=(0, .3, 1), across=True, when=.2)
    kit.size = fine(k)


def d_(z):
    return AWAY - z


def pads(kit, k):
    """A few lily pads on the water, each with its notch, and veins that run out from it."""
    for x, z, r, turn in ((1.75, -.75, .27, .5), (2.25, -.35, .20, 2.6), (.85, -2.6, .27, 4.1), (4.5, -.7, .32, 1.4), (1.15, -4.9, .34, 5.3), (5.6, -2.7, .30, .2), (4.95, -5.6, .36, 3.0)):
        kit.size = fine(k, AWAY - z) * .92

        def pad(u, v, x=x, z=z, r=r, turn=turn):
            a = turn + .22 + v * (2 * np.pi - .44)
            return np.column_stack([x + r * u * np.cos(a), WATER + .012 + .035 * u ** 6, z + r * u * np.sin(a)])

        def veined(u, v, p, n):
            line = smooth(.75, 1.0, np.cos(v * 2 * np.pi * 11)) * smooth(.1, .3, u)
            return {"light": .40 + .45 * line + .55 * smooth(.84, .97, u), "rgb": blend(np.broadcast_to(TEAL, (len(u), 3)), ICE, .35 * smooth(.86, 1, u))}
        kit.surface(pad, TEAL, veined, out=UP, across=True)
    kit.size = fine(k)


# ---------------------------------------------------------------------------------------------------------------
# Grass. Every blade is a line that bends. Its letters know where it stands, how high it is and how far up they are
# ---------------------------------------------------------------------------------------------------------------
def blades(k):
    rng = np.random.default_rng(5)
    rows = []

    def plant(x, z, h, bend, cols=1, kind=0.0):
        n = len(x)
        lean = rng.uniform(0, 2 * np.pi, n)
        rows.append(np.column_stack([x, ground(x, z) - .02, z, np.broadcast_to(h, n), np.cos(lean) * bend, np.sin(lean) * bend * .6, np.full(n, cols), np.full(n, kind), rng.random(n)]))
    d = 4.5
    while d < 25:                                                            # the field, closer together towards the back
        x = np.arange(-half(d), half(d), .0092 * d)
        x, z = x + rng.normal(0, .010 * d, len(x)), AWAY - d + rng.normal(0, .012 * d, len(x))
        thick = cloud(x * .8 + 70, z * .8 + 70) * .6 + .4 * cloud(x * 2.4 + 70, z * 2.4 + 70)
        r, w = np.hypot(x - FOOT[0], z - FOOT[2]), pool(x, z)
        keep = (w > 1.03) & (thick > .40 + .22 * rng.random(len(x)))
        low = np.where((z > .3) & (x > .2) & (w < 1.7), .45, 1.0)      # not in the way of the water
        h = (.18 + .54 * thick * rng.uniform(.6, 1.15, len(x))) * low * (.62 + .38 * smooth(.3, 1.5, r))
        plant(x[keep], z[keep], h[keep], rng.uniform(.10, .55, keep.sum()))
        d += .0062 * d * d
    for x, z, n, h, wide in ((-2.55, 2.75, 34, 1.15, .42), (2.75, 2.75, 30, .92, .44), (-3.5, 2.1, 26, 1.0, .4), (3.9, 2.2, 26, 1.0, .4), (-1.75, 3.0, 13, .55, .25),
                             (-5.2, 2.0, 26, 1.1, .5), (5.6, 1.8, 26, 1.1, .5)):     # tufts in front that frame the picture
        plant(x + rng.normal(0, wide * .5, n), z + rng.normal(0, .14, n), h * rng.uniform(.55, 1.1, n), rng.uniform(.25, .75, n), 3)
    for x, z in ((.55, .85), (-.95, .45), (.25, -.55), (-.72, -.5), (3.6, 1.2), (-2.5, .9), (2.55, 1.35)):                                  # and round the flower and the stones
        plant(x + rng.normal(0, .12, 15), z + rng.normal(0, .07, 15), rng.uniform(.25, .62, 15), rng.uniform(.3, .8, 15), 2)
    a = rng.uniform(np.pi * 1.02, np.pi * 1.93, 95)                          # reeds along the far bank
    a = a + .12 * np.sin(a * 9)
    far = rng.uniform(1.03, 1.17, 95)
    x, z = POOL[0] + POOL_WIDE[0] * far * np.cos(a), POOL[1] + POOL_WIDE[1] * far * np.sin(a)
    plant(x, z, rng.uniform(.55, 1.25, 95), rng.uniform(.08, .35, 95), 2)
    plant(x[:20], z[:20] + .05, rng.uniform(1.15, 1.6, 20), rng.uniform(.04, .16, 20), 1, 1.0)
    b = np.concatenate(rows)
    size = fine(k, AWAY - b[:, 2])
    out = []
    for cols in (1, 2, 3):
        for c in range(cols):
            q = np.flatnonzero((b[:, 6] == cols) & (b[:, 7] == 0))
            m = np.maximum((b[q, 3] / size[q] / .98).astype(int), 3)
            i = np.repeat(q, m)
            s = (np.arange(len(i)) - np.repeat(np.cumsum(m) - m, m) + .5) / np.repeat(m, m)
            out.append(np.column_stack([i, s, (c - (cols - 1) / 2) * size[i] * .92 * (1.02 - s ** 2), np.zeros(len(i)), np.full(len(i), cols)]))
    q = np.flatnonzero(b[:, 7] == 1)                                         # cattails: a thin stalk with a brown head
    for i in q:
        s = np.arange(.02, 1, size[i] / b[i, 3])
        for c in (-1, 0, 1):
            here = ((s > .76) & (s < .93)) if c else s > 0
            out.append(np.column_stack([np.full(here.sum(), i), s[here], np.full(here.sum(), c * size[i] * .85), ((s > .76) & (s < .93))[here] * 1.0, np.full(here.sum(), 2)]))
    i, s, off, head, cols = np.concatenate(out).T
    i = i.astype(int)
    tone = .32 + .95 * chance(i * .37 + 1.0, 4.0) ** 1.6
    rgb = blend(blend(np.broadcast_to(GRASS, (len(i), 3)), TEAL, .75 * chance(i * .73 + 1, 9.0)), MOON, .34 * s ** 4)
    rgb = np.where((head > 0)[:, None], REED, rgb)
    root = b[i, :3]
    r = np.hypot(root[:, 0] - FOOT[0], root[:, 2] - FOOT[2])
    p = root + UP * (b[i, 3] * s)[:, None]
    n = np.column_stack([b[i, 4], np.full(len(i), .5), b[i, 5] + .6])
    out = {"root": root, "h": b[i, 3], "bx": b[i, 4], "bz": b[i, 5], "s": s, "off": off, "rgb": rgb, "light": tone * (.10 + .95 * s ** 1.4) + .5 * head, "size": size[i] * 1.04,
           "luck": chance(i * 3.1, s * 77), "far": r, "wide": (cols > 1) * 1.0, "when": arrives(r) + .25 * b[i, 8], **light_on(p, unit(n))}
    return {name: q.astype("f4") for name, q in out.items()}


# ---------------------------------------------------------------------------------------------------------------
# The small flowers of the meadow. They sleep as buds until the sky is ready
# ---------------------------------------------------------------------------------------------------------------
KINDS = [(10, .165, .027, WHITE, 1.42), (6, .135, .047, VIOLET, 1.25), (5, .115, .050, GOLD, 1.12), (8, .145, .036, SKYBLUE, 1.35)]     # petals, how long, how broad, colour, how wide open


def small_flowers(k):
    rng = np.random.default_rng(17)
    spots = []
    for _try in range(9000):
        d = 5.2 * (19 / 5.2) ** rng.random()
        x, z = (rng.uniform(-.50, .62) * d if rng.random() < .62 else rng.uniform(-.95, .95) * half(d)), AWAY - d
        w = pool(np.array([x]), np.array([z]))[0]
        r = np.hypot(x - FOOT[0], z)
        patch = cloud(x * .55 + 33, z * .55 + 33)
        if w < 1.10 or r < .75 or patch < .30 or (z > 1.0 and .4 < x < 2.1) or (r < 2.6 and z > 0 and rng.random() < .55):
            continue
        if all(np.hypot((x - q[0]) / d, (z - q[1]) / d * .55) > (.042 if d < 9 else .026) for q in spots):
            spots.append((x, z))
        if len(spots) >= 430:
            break
    out = []
    for i, (x, z) in enumerate(spots):
        d = AWAY - z
        s0 = fine(k, d)
        kind = [0, 1, 3, 0, 1, 2, 3][int(cloud(np.array([x * .9 + 80]), np.array([z * .9 + 80]))[0] * 13 + rng.random() * 3.2) % 7]
        many, long, broad, rgb, spread = KINDS[kind]
        big = rng.uniform(.72, 1.12) * (1 + .045 * max(d - 8, 0))
        h = rng.uniform(.34, .68) * (.8 if z > 1.2 else 1)
        r = np.hypot(x - FOOT[0], z)
        base = [x, float(ground(np.array([x]), np.array([z]))[0]), z, h, rng.uniform(-.25, .25), rng.uniform(.45, .85), r, spread, rng.random()]

        def put(part, a, u, v, long_, broad_, col, light, base=base, s0=s0):
            n = len(u)
            out.append(np.column_stack([np.tile(base, (n, 1)), np.full(n, part), np.broadcast_to(a, n), u, v, np.full(n, long_), np.full(n, broad_), np.broadcast_to(col, (n, 3)), np.broadcast_to(light, n), np.full(n, s0)]))
        s = np.arange(.03, 1, s0 / h)
        put(0, 0, s, s * 0, 0, 0, GRASS, .30 + .5 * s)
        nu, nv = max(int(np.ceil(long * big / s0)), 3), max(int(np.ceil(broad * big * 2 / s0 / 1.1)), 2)
        u, v = (q.ravel() for q in np.meshgrid((np.arange(nu) + .5) / nu, ((np.arange(nv) + .5) / nv * 2 - 1), indexing="ij"))
        keep = np.abs(v) < np.sqrt(np.clip(1.15 - (2 * u - 1.05) ** 2, .1, 1)) + .05
        u, v = u[keep], v[keep]
        for m in range(many):
            put(1, (m + .3 * rng.random()) / many * 2 * np.pi, u, v, long * big, broad * big, rgb, (.26 + .80 * u) * (1.05 - .42 * np.abs(v)) * (.62 + .36 * (m % 2) + .14 * rng.random()))
        m = np.arange(max(int((.036 * big / s0) ** 2 * 3.4), 3))
        q = np.sqrt((m + .4) / len(m))
        put(2, m * 2.4, q, q * 0, .036 * big, 0, GOLD if kind != 2 else EMBER, 1.15 - .3 * q)
    a = np.concatenate(out)
    names = ("x", "y0", "z", "h", "bend", "tip", "far", "spread", "late", "part", "a", "u", "v", "long", "broad")
    d = {name: a[:, i] for i, name in enumerate(names)}
    d |= {"rgb": a[:, 15:18], "light": a[:, 18], "size": a[:, 19] * 1.04, "luck": chance(np.arange(len(a)) * 1.0, 6.0), "when": arrives(a[:, 6]) + .3}
    p = np.column_stack([a[:, 0], a[:, 1] + a[:, 3] * .8, a[:, 2]])
    d |= light_on(p, np.tile([0, .7, .7], (len(p), 1)))
    return {name: q.astype("f4") for name, q in d.items()}


#> 4.4 3
def arrives(r):
    """When the ring of light reaches a place this far from where the star fell."""
    return 2.7 * (1 - np.exp(-np.asarray(r) / 7.5))


def light_on(p, n):
    """How much light the great flower throws on a place, and how much comes from the spot where the star fell. Worked out once."""
    out = {}
    for name, at, near, falls in (("blue", HEAD[0] + (0, -.1, .3), .55, .34), ("gold", FOOT + (0, .35, .25), .16, 1.1)):
        a = at - p
        r2 = (a * a).sum(1)
        out[name] = (.30 + .70 * np.maximum((a * n).sum(1) / np.sqrt(r2 + 1e-6), 0)) / (near + r2 * falls)
    return out


# ---------------------------------------------------------------------------------------------------------------
# Light and the last step, for everything in the meadow
# ---------------------------------------------------------------------------------------------------------------
RAMP = codes(".:-=+*coaeS8%#@")
MOON_WAY = unit(np.array([[-.58, .66, .30]]))[0]


def now(t, strikes=()):
    """What shines at this moment."""
    s = story(t)
    woke = float(smooth(LAND, LAND + .25, s))
    drawn = float(smooth(DRAWS, DONE, s) * (1 - smooth(FADES, FADES + 5, s)))
    done = float(np.exp(-max(s - DONE, 0) * .9)) * float(smooth(DONE - .1, DONE + .1, s))
    rested = float(smooth(FADES, FADES + 6, s)) if t > ROUND or s > FADES else 0.0   # the flower rests until the next star
    if t > ROUND and s < LAND + 2:
        rested = 1 - float(smooth(LAND, LAND + 2, s))
    bloom = float(smooth(OPENS, OPENS + 4.5, t))
    return {"t": t, "s": s, "strikes": strikes, "far": 1 + .44 * gaze(t), "moon": .30 + .70 * float(smooth(.0, 2.5, t)), "sky": drawn, "flash": done, "rested": rested, "bloom": bloom * (1 - .45 * rested),
            "gold": woke * (1.6 * float(np.exp(-max(s - LAND, 0) * .9)) + .34 * float(1 - smooth(OPENS, OPENS + 3, s))) + .10 * bloom,
            "give": float(bump(s, SEEDS + .6, 1.3))}


def ring_of_light(far, state):
    """Two rings run over the meadow in every round: one from the star that fell, one when the sky answers."""
    s = state["s"]
    way = 2.7 * (1 - np.exp(far * (-1 / 7.5)))
    light = 0.0
    for age, *_ in state["strikes"]:                                          # and one from the flower when somebody touches the picture
        light = light + bump(age - way * .8, .10, .16) * float(.62 * (age < 8))
    return light + bump(s - LAND - way, .10, .15) + 1.15 * bump(s - DONE - way * 1.25, .12, .22)


def shine(y, n, state):
    """All the light that falls on a letter of the meadow."""
    lit = ((.10 + .50 * np.maximum(dot(n, MOON_WAY), 0)) * state["moon"])[:, None] * MOON
    lit = lit + (y["blue"] * (state["bloom"] * .85))[:, None] * ROYAL + (y["gold"] * (state["gold"] * .60))[:, None] * GOLD
    return lit + ((.35 + .65 * np.maximum(n[:, 1], 0)) * (state["sky"] * .20 + state["flash"] * .35))[:, None] * SKYBLUE


def held(lit):
    """What is brighter than the screen can show rises more slowly, so it keeps its colour."""
    bright = lit.max(1)
    return lit * ((np.minimum(bright, .75) + np.maximum(bright - .75, 0) * .35) / np.maximum(bright, .001))[:, None], bright


def written(p, way, size, lit, cam, luck, show, solid, see=1.0, sign=None, front=0.0, slope=1.0, middle=None, laid=None):
    """The last step for all solid things: choose the letter, and put it in its place."""
    xy, near, _ = project(p, cam)
    end, *_ = project(p + way * .02, cam)
    lit, bright = held(lit)
    chosen = look(RAMP, np.rint((.14 + .86 * np.clip(bright, 0, 1) ** .52) * 14 + (luck - .5) * 1.4).astype(int)) if sign is None else sign
    steep = np.minimum(1 / np.maximum(see, .14), 6.0)
    ordered = near if middle is None else LENS / np.maximum(dot(middle - cam[0], cam[3]), .5)    # a petal is one thing: its edges do not hide its own middle
    order, slack = rank(ordered, front), 9 + near * near * size * (7500 / LENS * 1.25) * steep * slope
    if laid is not None:                                                      # things that lie on each other like cards: each has one order as a whole
        sure, own = laid
        order, slack = order + (own - order) * sure, slack + (5 - slack) * sure
    return Loose(xy, size * near, lit, np.where(show & (bright > .0015), chosen, 0), end - xy, order, solid, slack)


def meadow(y, cam, state):
    """Everything that stands still: ground, stones, fence, tree, hills, pads."""
    p, n = y["p"], y["n"]
    age = state["t"] - y["when"]
    here = smooth(0, .8, age)
    lit = y["rgb"] * y["light"][:, None] * shine(y, n, state) * here[:, None]
    lit = lit + y["rgb"] * (ring_of_light(y["far"], state) * y["light"] * .42)[:, None]
    see = -dot(n, unit(p - cam[0]))
    show = (see > .015) & (here > .01)
    return written(p, y["way"], y["size"], lit, cam, y["luck"], show, show, see, slope=y["hides"])


def grass(y, cam, state):
    """Blades stand up when the ring of light comes by. A gust lays them over, and their backs flash like silver."""
    t, s = state["t"], y["s"]
    grow = smooth(0, 1.1, t - y["when"] - LAND)
    x, z = y["root"][:, 0], y["root"][:, 2]
    gust = gusts(t, x, z)
    push = wind(t, x, z)
    h, ss = y["h"] * grow, s * s
    bx, bz = y["bx"] + push * .62, y["bz"] + push * .10
    bow = bx * bx + bz * bz
    p = y["root"] + np.column_stack([h * bx * ss + y["off"], h * (s - .30 * np.minimum(bow, 1.2) * ss * s), h * bz * ss])
    way = np.column_stack([bx * s * 2, 1 - .9 * np.minimum(bow, 1.2) * ss, bz * s * 2])
    n = unit(np.column_stack([-way[:, 1] * .55, .45 + .4 * bx * bx, s * 0 + .7]))
    lit = y["rgb"] * y["light"][:, None] * shine(y, n, state) * 1.15
    lit = lit + (gust * s ** 2 * y["light"] * (.30 * state["moon"]))[:, None] * MOON
    lit = lit + y["rgb"] * (ring_of_light(y["far"], state) * y["light"] * .55)[:, None]
    show = (grow > .03)
    return written(p, unit(way), y["size"], lit * smooth(0, .4, grow)[:, None], cam, y["luck"], show, show & (y["wide"] > .5) & (s < .93), slope=.7)


def answer(far, late, s):
    """How far a small flower is open: only a little before the sky is ready, then all the way, and to sleep again at the end."""
    k = np.clip((s - DONE - 3.4 * (1 - np.exp(far * (-1 / 7.5))) - .5 * late) / 1.0, 0, 1)
    return k * k * (3 - 2 * k) * (1 + .35 * np.sin(np.pi * k) * k) * (1 - smooth(FADES + 2, FADES + 7, s - late * 2))


def wildflowers(y, cam, state):
    t, s, u, a = state["t"], state["s"], y["u"], y["a"]
    grow = smooth(0, 1.2, t - LAND - y["when"])
    o = answer(y["far"], y["late"], s)
    push = wind(t, y["x"], y["z"])
    bx = y["bend"] + push * .34
    stem, petal, heart = y["part"] < .5, (y["part"] > .5) & (y["part"] < 1.5), y["part"] > 1.5
    q = np.where(stem, u, 1.0)
    h = y["h"] * grow * (1 + .10 * o)
    foot = np.column_stack([y["x"] + h * bx * q * q, y["y0"] + h * (q - .3 * bx * bx * q), y["z"]])
    # A petal: closed it points up, open it lies flat and lifts its tip a little
    angle = .12 + (y["spread"] - .12) * o
    curve = u * (.55 - .85 * o)
    size = (.50 + .50 * o) * grow
    r = y["long"] * u * size * np.sin(angle - curve * .5) + .012
    up = y["long"] * u * size * np.cos(angle - curve * .5)
    side = y["v"] * y["broad"] * size * np.sin(np.clip(u * .85, .10, .80) * np.pi) ** .8 * (.45 + .55 * o)
    r, side = np.where(heart, u * y["long"] * (.4 + .6 * o), r), np.where(petal, side, 0)
    up = np.where(heart, .030 * (1 - u * u) + .006, up)
    ca, sa = np.cos(a), np.sin(a)
    e, f = r * ca - side * sa, r * sa + side * ca
    tip = y["tip"] + push * .15
    c, d = np.cos(tip), np.sin(tip)
    p = foot + np.where(stem, 0.0, 1.0)[:, None] * np.column_stack([e, up * c - f * d, up * d + f * c])
    n = unit(np.column_stack([-ca * .5, c + .3 * sa, d + .3]))
    way = np.where(stem[:, None], np.column_stack([bx * u * 2, u * 0 + 1, u * 0]), np.column_stack([ca, -sa * d + c * .2, sa * c + d * .2]))
    lit = y["rgb"] * y["light"][:, None] * shine(y, n, state) * np.where(stem, .9, 1.25)[:, None]
    shining = np.where(stem, .05, .10 + .56 * o) * (1 - .25 * state["rested"])
    lit = lit + y["rgb"] * (shining * y["light"] * grow * (1 + 1.1 * bump(o, .6, .35) * float(s < DONE + 6)))[:, None]
    lit = lit + y["rgb"] * (ring_of_light(y["far"], state) * y["light"] * .4)[:, None]
    show = (grow > .05) & (~heart | (o > .2))
    return written(p, unit(way), y["size"], lit, cam, y["luck"], show, show & ~stem & (o > .3), front=np.where(heart, .05, 0.0), slope=1.2)


# ---------------------------------------------------------------------------------------------------------------
# The stem of the great flower, and the side stems of its buds
# ---------------------------------------------------------------------------------------------------------------
def stem_at(j, s, t):
    """A place on a stem. s runs from 0 at the foot to 1 at the flower."""
    x, y = np.maximum(1 - s, 0), s
    main = np.column_stack([FOOT[0] * x ** 1.4 + HEAD[0, 0] * y + .15 * np.sin(np.pi * y * 1.2) * x, FOOT[1] + (HEAD[0, 1] - FOOT[1]) * y, HEAD[0, 2] * y * y + FOOT[2] * x])
    out = [main]
    for i, up in ((1, LEAVES_AT[1]), (2, LEAVES_AT[2])):
        a, b = np.array([FOOT[0] * (1 - up) ** 1.4 + HEAD[0, 0] * up + .15 * np.sin(np.pi * up * 1.2) * (1 - up), FOOT[1] + (HEAD[0, 1] - FOOT[1]) * up, HEAD[0, 2] * up * up]), HEAD[i]
        out.append(np.column_stack([a[0] + (b[0] - a[0]) * (.35 * y + .65 * np.sin(y * np.pi / 2)), a[1] + (b[1] - a[1]) * (.45 * y + .55 * y * y), a[2] + (b[2] - a[2]) * y]))
    where = np.where((j == 0)[:, None], out[0], np.where((j == 1)[:, None], out[1], out[2]))
    sway = np.where(j == 0, .085, .075) * y * y * (flower_wind(t) + .30 * np.sin(t * 1.1 + j * 2))
    return where + np.column_stack([sway, -.25 * np.abs(sway), s * 0])


def risen(t):
    return np.array([float(grown(t, LAND + .1, CLIMBS, .03)), float(grown(t, 4.3, 2.2, .04)), float(grown(t, 5.0, 2.2, .04))])


def plan_stem(k):
    parts, s0 = [], fine(k)
    for j, (long, wide) in enumerate(STEMS):
        n = max(round(2.9 * wide / s0), 2)
        s, v = (a.ravel() for a in np.meshgrid(np.arange(.004, .985, s0 / long), (np.arange(n) + .5) / n * 2 - 1, indexing="ij"))
        parts.append(np.column_stack([np.full(len(s), j), s, v, np.full(len(s), wide), chance(s * 91, v, j)]))
    j, s, v, wide, luck = np.concatenate(parts).T
    return j.astype("i4"), s, v, wide, luck


def looking(p, n, cam):
    """The side of a thin sheet that you see, how much of it you see, and True where that is its back."""
    see = dot(n, unit(cam[0] - p))
    back = see < 0
    return n * np.where(back, -1.0, 1.0)[:, None], np.abs(see), back


def bright_rim(n, see, thin=.5):
    """The light of the moon that comes round the edge from behind."""
    return smooth(1 - thin, 1.0, 1 - see) * smooth(-.3, .5, dot(n, np.array([-.55, .75, .0])))


def stem(plan, t, cam, state, k):
    j, s, v, wide, luck = plan
    up = look(risen(t), j)
    p = stem_at(j, s * up, t)
    along = unit(stem_at(j, (s + .01) * up, t) - p)
    side = unit(np.column_stack([along[:, 1], -along[:, 0], s * 0]))
    a = v * 1.45
    n = side * np.sin(a)[:, None] + np.column_stack([s * 0, s * 0, np.cos(a)])
    knot = np.where(j == 0, bump(s, .15, .018) + bump(s, .30, .018) + bump(s, .44, .018), 0.0)          # it is thicker where a leaf grows
    p = p + n * (wide * (1.15 - .35 * s + .35 * knot))[:, None]
    ridge = .5 + .5 * np.cos(a * 6 + s * 7)                                  # it is ribbed, and the ribs wind a little
    first = bump(s * .95 - (state["s"] - LAND) / CLIMBS, .0, .05) * np.where(j == 0, 1.0, .0)     # the light of the star on its way up
    sap = bump((s * 1.2 - t * .22) % 1.0, .5, .045) * float(smooth(7, 9, t))
    see = dot(n, unit(cam[0] - p))
    light = shade(n) * (.55 + .45 * ridge) * (.85 + .25 * luck) + .50 * bright_rim(n, np.maximum(see, 0)) + .28 * sap
    light = light * (.45 + .55 * smooth(.0, .25, s)) * smooth(0, .15, up) + first * 1.1
    rgb = blend(blend(on(GREEN, .14 + .66 * light), on(BLUE, .4 + .4 * light), smooth(.80, 1.0, s) * .5), PALE, first)
    return written(p, along, fine(k) * 1.04, hot(rgb, light, .4), cam, luck, (up > .02) & (see > -.05), see > 0, np.maximum(see, .3), pick("stem", light, luck - .5))


# ---------------------------------------------------------------------------------------------------------------
# Gold leaves with deep lobes, no two alike. First the veins light up, then the leaf fills out between them.
#   how far up  which way  rise  bend  long  wide  roll  twist  lobes  old  when
# ---------------------------------------------------------------------------------------------------------------
LEAVES = [(.11, -1.40, .98, .52, 1.78, .43, 1.22, .15, 4.5, .10, 2.9),
          (.14, 1.34, .92, .66, 1.66, .41, -1.22, -.20, 4.5, .0, 3.2),
          (.34, -1.30, .48, .62, 1.28, .30, 1.15, .4, 3.5, .0, 3.8),
          (.31, 1.20, .60, 1.15, 1.10, .27, -1.10, .5, 3.5, .30, 4.0),
          (.50, 1.90, .50, .40, .62, .15, -1.25, -.2, 2.5, .0, 4.8),
          (.10, -.42, .70, 1.75, 1.02, .24, .20, -.2, 3.5, 1.0, 3.4),
          (.07, .62, .85, 1.55, .74, .19, -.20, .2, 3.5, .75, 3.7)]
LEAF = [np.array([row[c] for row in LEAVES], float) for c in range(11)]


#> 7.6 4
def leaf_width(u, lobes=4.5):
    u = np.clip(u, .0005, .9995)
    whole = np.sin(np.pi * u ** .72) ** .85
    notch = np.abs(np.sin(np.pi * (u * lobes + .12))) ** .7                   # cuts between the lobes
    return whole * (.50 + .50 * notch) * smooth(.0, .10, u) + .03


def plan_leaves(k):
    parts, scale = [], AWAY / LENS
    for i in range(len(LEAVES)):
        lobes = LEAF[8][i]
        u, v, luck = sheet(k, LEAF[4][i] / scale, LEAF[5][i] / scale * 1.40, lambda u, lobes=lobes: leaf_width(u, lobes), i + 90)
        parts.append(np.column_stack([np.full(len(u), i), u, v, luck, u * 0, u * 0]))
        for m in range(3 if i != 4 else 1):                                  # dew
            du, dv, dl = drop(k, .20 + .62 * float(chance(i + 1.0, m + 3.0)), .75 * float(chance(i + 2.0, m + 5.0)) - .37, .024 + .014 * float(chance(i, m)), LEAF[4][i], LEAF[5][i])
            parts.append(np.column_stack([np.full(len(du), i), du, dv, dl[:, 0] * 0 + .5, dl]))
    i, u, v, luck, dx, dy = np.concatenate(parts).T
    lobes = LEAF[8][i.astype(int)]
    width = leaf_width(u, lobes)
    across = np.abs(v) * width / .85                                          # how far from the middle, not counted in lobes
    away = u * lobes + .62 - across * .95                                     # one side vein goes into the tip of every lobe
    side = smooth(.90, .99, np.cos(2 * np.pi * away)) * smooth(.04, .12, across) * smooth(1.0, .8, np.abs(v))
    small = smooth(.88, .99, np.cos(2 * np.pi * (u * lobes * 4 + across * 5))) * smooth(.10, .2, across)
    puffed = .5 - .5 * np.cos(2 * np.pi * (away - .10))                       # each lobe is a little cushion between its veins
    return i.astype("i4"), u, v, luck, across, side, small, puffed, midrib(u, v, .10), edge(u, v, .13, .03), width, np.sin(u * lobes * 6.283) * np.abs(v), dx, dy


def drop(k, u, v, r, long, wide):
    """A drop of dew: letters in a small disc round a place on a sheet. Also gives how far each is from its middle, right and up."""
    s = fine(k) * .66
    n = max(int(np.ceil(r / s)), 2)
    a, b = (q.ravel() * r / n for q in np.meshgrid(np.arange(-n, n + 1), np.arange(-n, n + 1)))
    keep = np.hypot(a, b) < r * 1.05
    a, b = a[keep], b[keep]
    return u + a / long, v + b / wide, np.column_stack([a, b + 1e-4]) / r


def dewy(p, n, dx, dy, light, rgb, awake):
    """Dew stands on the sheet like a small lens: dark above, a bright spot, and light that gathers at its lower edge."""
    r2 = dx * dx + dy * dy
    wet = r2 > 0
    ball = np.sqrt(np.maximum(1.12 - r2, .0))
    spark = np.exp(-((dx + .35) ** 2 + (dy + .35) ** 2) * 7) * 1.35 + .55 * smooth(.35, .95, .7 * dx + .7 * dy) + .22
    p = p + n * np.where(wet, .012 + .030 * ball, 0.0)[:, None]
    return p, np.where(wet, spark * awake, light), blend(rgb, ICE, np.where(wet, .45 + .5 * smooth(.3, .9, spark), 0.0)), wet


def leaves(plan, t, cam, state, k):
    i, u, v, luck, across, side, small, puffed, rib, border, width, waves, dx, dy = plan
    age = t - LEAF[10]
    size, fill = np.clip(grown(t, LEAF[10], 1.6), 0, 1.1), look(age - .80, i)
    foot = look(stem_at(np.zeros(len(LEAVES), int), LEAF[0] * risen(t)[0], t) + [0, 0, .03], i)
    air = np.array([float(wind(t - .35 * q, FOOT[0], q)) for q in range(len(LEAVES))])       # each a little later than the one before
    a = LEAF[1] + .05 * np.sin(t * .7 + LEAF[0] * 30)
    ahead = look(np.column_stack([np.sin(a), 0 * a, np.cos(a)]), i)
    level = look(np.column_stack([np.cos(a), 0 * a, -np.sin(a)]), i)
    start = look(LEAF[2] * (.25 + .75 * np.minimum(size, 1)) - .10 * air, i)
    bend = look(LEAF[3] * (1.6 - .6 * size) + .22 * air, i) + .10 * follow(t, u, 1.2, 1.5, i * 2.1)
    long, wide = look(LEAF[4] * size, i), look(LEAF[5] * (.25 + .75 * smooth(.3, 2.0, age)), i)
    roll, twist = look(LEAF[6] + .5 * (1 - smooth(.3, 2.0, age)) + .16 * air, i), look(LEAF[7], i)

    back_way = look(np.sign(LEAF[1]), i)                                     # the edges bend away from you

    def shape(u, v):
        out, high = arc(u, long, start, bend)
        b = start + bend * u
        half = width * wide * v
        r = roll + twist * u
        lift = np.sin(r) * half
        fold = (.36 * np.abs(half) - .07 * waves * wide) * back_way
        # across the leaf: partly level, partly along its own upright
        return foot + ahead * (out - np.cos(b) * lift)[:, None] + UP * (high + np.sin(b) * lift)[:, None] + level * (np.cos(r) * half + fold)[:, None]
    p, n, along = surface(shape, u, v)
    n, see, back = looking(p, n, cam)
    tone = shade(n, wrap=.32)
    vein = np.maximum(rib, side)
    blade = smooth(0, .25, fill * .75 + .06 - across + .08 * luck)            # grows from the middle vein to the edge
    light = (.10 + 1.08 * tone) * (.84 + .10 * luck) * (1 - .30 * small) * (.50 + .64 * puffed) * (1.12 - .45 * across) * blade
    light = light + vein * (.20 + .50 * tone) + .30 * border * (.2 + tone) * blade
    light = np.where(back, light * .62, light) + .30 * bright_rim(n, see) * blade
    spark = bump(fill + .75 - u * 1.1 - across * .5, .15, .13) * vein         # the light that runs ahead through the veins
    again = bump((state["s"] - LAND - 1.2) * .55 - u, .0, .10) * vein * float(t > ROUND)
    light = light * (.40 + .60 * smooth(.02, .4, u)) * look(np.clip(size * 3, 0, 1), i) * (1 - .18 * state["rested"]) + .9 * spark + .6 * again
    old = look(LEAF[9], i)
    rgb = blend(on(GILT, .28 + .56 * light), on(RUST, .28 + .56 * light), old)
    shown = look(smooth(1.2, 2.2, age), i)
    p, light, rgb, wet = dewy(p, n, dx, dy, light, rgb, shown)
    signs = np.where(wet, pick("petal", light), np.where(vein > .5, pick("stem", light), pick("leaf", light + .22, 1.4 * (luck - .5))))
    show = look(size > .02, i) & (~wet | (light > .05))
    return written(p, along, fine(k) * state["far"] * np.where(wet, .68, 1.04), hot(rgb, light * .96, .5), cam, luck, show, show & (light > .04), see, signs, np.where(wet, .015, 0.0), 1.5)


# ---------------------------------------------------------------------------------------------------------------
# The petals. Each stands .38 of a turn further than the one before. Inside they are short and bend over the heart, outside
# they are long and lie flat, and the oldest hang down and curl. Green leaves hold the bud until it opens.
# ---------------------------------------------------------------------------------------------------------------
PETALS = np.array([(j, .13 + .87 * (m + .5) / n, m * 2.39996 + j, chance(m + 1.0, j), 0) for j, n in enumerate(MANY) for m in range(n)]
                  + [(0, 1.0, (m + .3 * chance(m, 3.0)) * 2 * np.pi / AGED, chance(m + 1.0, 8.0), 1) for m in range(AGED)]
                  + [(j, 1.0, m * 2 * np.pi / SEPALS + j, chance(m + 1.0, 9.0), 2) for j in range(len(FLOWERS)) for m in range(SEPALS)], float)
OF, OUT, TURN, LUCK, KIND = PETALS[:, 0].astype(int), PETALS[:, 1], PETALS[:, 2], PETALS[:, 3], PETALS[:, 4]
AGE, SEPAL = (KIND == 1) * 1.0, KIND == 2
LONG = SIZE[OF] * np.where(SEPAL, .50, (.13 + .89 * OUT ** .72) * (.93 + .14 * LUCK) * (1 - .10 * AGE))
BROAD = SIZE[OF] * np.where(SEPAL, .135, (.054 + .056 * OUT ** .7) * np.where(OF > 0, 1.35, 1) * (1 - .10 * AGE))
START = np.where(SEPAL, .46, .20 + .25 * OUT), np.where(SEPAL, 2.05, .42 + .94 * OUT ** .9 + AGE * (.30 + .22 * LUCK))
CURL = np.where(SEPAL, -.72, -.75 - .35 * OUT), np.where(SEPAL, .75, -.60 + 1.0 * OUT ** .7 + AGE * (.55 + 1.1 * LUCK))
BEGINS = WHEN[OF] + np.where(SEPAL, -.55, np.where(KIND == 1, 1.3 + .8 * LUCK, np.where(OF == 0, ROWS, 1.6) * (1 - OUT) + .25 * LUCK))
# In the open flower the petals lie on each other from the outside in. LAID is the place of each in that pile.
LAID = np.where(SEPAL, -14, np.where(KIND == 1, -8 + LUCK * 6, (1 - OUT) * MANY[0])) * 1.1
PILE = 110, 260                                                               # so far in front of the middle of the flower the pile begins, and the heart lies


def petal_width(u):
    """A slim spoon: narrow at the heart, widest past the middle, and a soft point."""
    u = np.clip(u, .0005, .9995)
    return (.42 + .58 * np.sin(np.pi / 2 * np.minimum(u * 1.5, 1.0))) * np.sqrt(1 - u ** 5) * (1 - .12 * u)


def rows_for(k, wide):
    """How wide to call a petal, so that it always gets enough rows of letters to be full, also when the letters are big."""
    return .0225 * k * .92 * (2 * np.ceil(wide * 1.45 / (.0225 * k * .92) / 2) + .01)


def plan_petals(k):
    parts, scale = [], AWAY / LENS
    for i in range(len(PETALS)):
        u, v, luck = sheet(k, LONG[i] / scale, rows_for(k, BROAD[i] * 1.15 / scale), petal_width, i, close=.92)
        parts.append(np.column_stack([np.full(len(u), i), u, v, luck, u * 0, u * 0]))
        if (OF[i] == 0 and OUT[i] > .45 and not SEPAL[i] and i % 4 == 1) or (KIND[i] == 1 and i % 3 == 0):                                                  # dew
            du, dv, dl = drop(k, .58 + .28 * LUCK[i], .5 * float(chance(i, 7.0)) - .25, .022 + .013 * float(chance(i, 9.0)), LONG[i], BROAD[i])
            parts.append(np.column_stack([np.full(len(du), i), du, dv, dl[:, 0] * 0 + .5, dl]))
    i, u, v, luck, dx, dy = np.concatenate(parts).T
    j = i.astype(int)
    lines = .70 * fibres(u, v, 5, .05, i) + .30 * cloud(u * 7 + i, v * 6 + 20)
    return j.astype("i4"), OF[j].astype("i4"), u, v, luck, lines, midrib(u, v, .16), edge(u, v, .15, .045), petal_width(u), dx, dy


def petals(plan, t, stand, cam, state, k):
    i, j, u, v, luck, lines, rib, border, width, dx, dy = plan
    stand = [look(a, j) for a in stand]
    open_ = np.clip(grown(t, BEGINS, 1.9, .16), 0, 1.12) * np.where(SEPAL, .35 + .65 * WIDE[OF], WIDE[OF])
    swell = smooth(-3.3, .2, t - WHEN[OF])                                    # the bud swells while the stem carries it up
    grow = np.where(SEPAL, .55 + .45 * smooth(0, 2, t - WHEN[OF]), .36 + .64 * np.clip(open_ / WIDE[OF], 0, 1.05)) * swell
    breath = .035 * np.sin(t * .9 - OUT * 3.0) * OUT - .10 * state["rested"] * OUT + .05 * state["give"]        # it never stands quite still
    start = look(START[0] * (1 - open_) + (START[1] + breath) * open_, i)
    curl = look(CURL[0] * (1 - open_) + CURL[1] * open_, i)
    long, wide, a = look(LONG * grow, i), look(BROAD * grow * (1 + .26 * gaze(t)), i), look(TURN, i)
    foot = look(SIZE[OF] * np.where(SEPAL, .10, .035 + .085 * OUT + .10 * open_ * (1 - OUT)) * grow, i)
    sink = look(SIZE[OF] * np.where(SEPAL, -.035, .16 * (1 - OUT) - .03 * AGE) * grow, i)
    old, sepal, out = look(AGE, i), look(SEPAL * 1.0, i), look(OUT, i)
    o, one = look(np.clip(open_, 0, 1), i), look(.78 + .36 * LUCK, i)
    c, s = np.cos(a), np.sin(a)

    def shape(u, v):
        r, y = arc(u, long, start, curl)
        lift = long * .16 * out * o * u ** 4 * (1 - old)                      # the tip looks up again
        half = width * wide
        y = y + sink + lift + half * ((.66 - .25 * sepal) * v * v - .10) + .022 * long * follow(t, u, 1.4, 1.6, i * 1.7)
        r = r + foot
        return carried(np.column_stack([r * c - half * v * s, y, r * s + half * v * c]), stand)
    p, n, along = surface(shape, u, v)
    middle = shape(u, v * 0)
    n, see, back = looking(p, n, cam)
    tone = shade(n, wrap=.24)
    look_near = .24 - .11 * gaze(t)                                           # from far away the edges must not be all you see
    deep = .13 + .87 * smooth(.10, .80, u + .30 * (1 - out) + .55 * sepal)    # dark where they go down between the others
    light = (.17 + .90 * tone) * (.66 + .34 * lines) * deep * one            # the side away from the moon stays blue, or only its edge is left
    light = np.where(back, light * .72, light) + (.12 * rib + look_near * border * smooth(.30, .8, u)) * (.12 + tone) * deep + .10 * bright_rim(n, see) * deep
    tip = smooth(.70, .98, u) * (.35 + .65 * tone)
    rgb = blend(on(BLUE, .11 + .54 * light), on(OLD, .10 + .62 * light), np.clip(old * .75 + .22 * smooth(.5, .0, u) * out, 0, 1))
    rgb = blend(rgb, ICE, np.clip(.42 * tip * border + .08 * tip, 0, 1) * (.3 + .7 * o))
    rgb = blend(rgb, on(GREEN, .10 + .72 * light), sepal)
    first = np.where(j == 0, float(smooth(OPENS + 3.2, OPENS + 5.0, t)), 0.0)
    warm = smooth(.52, .12, out) * smooth(1.0, .2, u) * first                 # the heart shines on the petals round it
    rgb = blend(rgb, GOLD, .70 * warm)
    wake = bump((state["s"] - SEEDS + .9) * .9 - out * .8, .0, .16) * np.where(j == 0, 1.0, .3) * (1 - sepal)     # a wave of light before the seeds let go
    light = (light * (1 - .24 * state["rested"]) + .20 * warm) * (1 + .55 * wake)
    light = light * look(smooth(-2.75, -1.9, t - WHEN[OF]), i)
    glint = .75 + .45 * np.sin(t * 1.3 + i * 2.0)
    p, light, rgb, wet = dewy(p, n, dx, dy, light, rgb, look(smooth(1.6, 2.6, t - BEGINS), i) * glint)
    show = look(swell > .02, i) & (~wet | (light > .05))
    flat = look(np.where(OF == 0, 1.0, 0.0) * smooth(.45, .95, np.clip(open_, 0, 1)), i)
    pile = rank(project(stand[3], cam)[1]) + PILE[0] + look(LAID, i) + np.where(wet, 14, 0)
    return written(p, along, fine(k) * state["far"] * np.where(wet, .68, 1.04), hot(rgb, light * 1.06, .25), cam, luck, show, show, see, pick("petal", light, 1.8 * (luck - .5)), np.where(wet, .015, 0.0), 1.9, middle, (flat, pile))


def plan_heart(k):
    n = int(np.pi * (.155 * SIZE[0]) ** 2 / (fine(k) * .90) ** 2) + 9
    m = np.arange(n)
    return np.sqrt((m + .5) / n), m * 2.39996, chance(m, 5)


def heart(plan, t, stand, cam, state, k):
    """A low dome of tiny gold flowers, wound in two spirals. It beats, slowly, and faster before the seeds let go."""
    r, a, luck = plan
    ready = float(np.clip(grown(t, OPENS + 2.6, 2.2), 0, 1.1))
    beat = .5 + .5 * np.sin(t * 1.5)
    size = .155 * SIZE[0] * ready * (1 + .10 * state["give"]) + .001
    p = carried(np.column_stack([size * r * np.cos(a), size * (1.95 - .9 * r * r), size * r * np.sin(a)]), [x[0] for x in stand])
    ringed = .5 + .5 * np.cos(r * 15 - t * 1.5)
    spiral = .5 + .5 * np.cos(a * 8 + r * 14)
    light = (.36 + .26 * ringed + .20 * spiral + .22 * (1 - r) * beat) * (.70 + .5 * luck) * float(smooth(.1, .8, ready)) * (1 + .5 * state["give"] - .3 * state["rested"])
    rgb = blend(blend(GOLD, EMBER, smooth(.45, 1.0, r) * .65), PALE, (1 - r) * .55)
    return written(p, np.column_stack([np.cos(a), np.sin(a), r * 0]), fine(k) * 1.04, hot(rgb, light * 1.05, .5), cam, luck, ready > .1 + r * 0, ready > .1 + r * 0, 1.0,
                   look(codes("*o%&8@"), (luck * 6).astype(int)), .05, laid=(min(ready, 1.0), rank(project(stand[3][:1], cam)[1]) + PILE[1]))


def heads(t, mouse):
    """Where the three flowers are, and which way they look. They lean a little towards the mouse."""
    at, air = stem_at(np.arange(3), risen(t), t), flower_wind(t)
    q = np.arange(3)
    air = air + 2.4 * mouse.wind
    nod = TILT + .05 * np.sin(t * .8 + q * 1.9) + .10 * air - .13 * mouse[1] + .17 * gaze(t)                 # when the camera is far away it turns its face up to you
    aside = YAW + .05 * np.sin(t * .6 + q * 2.3) + .10 * air + .24 * mouse[0]
    return standing(at, (0, nod), (1, aside))


# ---------------------------------------------------------------------------------------------------------------
# The night sky, drawn on the last picture: x from left to right, y from bottom to top, 1.2 is about the edge
# ---------------------------------------------------------------------------------------------------------------
MID, REACH = np.array([.34, .46]), .490                                       # the great flower of stars
CROWN = [(17, .30, 1.00, .110, .0), (17, .22, .79, .098, .5), (13, .15, .56, .088, .2), (8, .13, .36, .076, .4)]     # petals, from, to, half as wide, turned by. From the back to the front
WISH = codes("make*a*wish*")
MOON_AT, MOON_BIG = np.array([-.70, .60]), .078


def crown():
    """All petals of the flower in the sky, the hindmost first: angle, from, to, half as wide."""
    return [((m + turn) / n * 2 * np.pi + np.pi / 2, a, b, w, row) for row, (n, a, b, w, turn) in enumerate(CROWN) for m in range(n)]


def covered(p, after):
    """Which places lie behind a petal that comes later, or behind the heart."""
    hid = np.hypot(p[:, 0], p[:, 1]) < .150
    for a, near, far, w, _row in crown()[after:]:
        along, across = p[:, 0] * np.cos(a) + p[:, 1] * np.sin(a), p[:, 1] * np.cos(a) - p[:, 0] * np.sin(a)
        u = (along - near) / (far - near)
        hid |= (u > 0) & (u < 1) & (np.abs(across) < w * petal_width(u) * 1.02)
    return hid


def outlines():
    """Both sides of every petal as a line of places, from its foot to its tip."""
    out = []
    u = np.concatenate([np.linspace(.02, .9, 60), 1 - .1 * (1 - np.linspace(0, 1, 25)) ** 2])
    for number, (a, near, far, w, row) in enumerate(crown()):
        for side in (-1, 1):
            r, q = near + (far - near) * u, side * w * petal_width(u) * smooth(1.0, .93, u) ** .5
            p = np.column_stack([r * np.cos(a) - q * np.sin(a), r * np.sin(a) + q * np.cos(a)])
            out.append((number, row, p, ~covered(p, number + 1)))
    return out


def star_goals():
    """Every seed has a place to go. First the bright stars at the tips and shoulders of the petals, then the dust that fills them."""
    main, light = [], []
    for a, near, far, w, row in crown():
        for u, side in ((1.0, 0), (.62, -1), (.62, 1)):
            r, q = near + (far - near) * u, side * w * float(petal_width(np.array([u]))[0])
            main.append((r * np.cos(a) - q * np.sin(a), r * np.sin(a) + q * np.cos(a)))
            light.append(row)
    main, row = np.array(main), np.array(light)
    after = np.repeat(np.arange(len(crown())) + 1, 3)
    free = np.array([not covered(p[None], n)[0] for p, n in zip(main, after, strict=True)])
    main, row = main[free], row[free]
    rng, dust, tone = np.random.default_rng(21), [], []
    for number, (a, near, far, w, r_) in enumerate(crown()):
        m = int(5000 * (far - near) * w)
        u, v = rng.random(m) ** .8, rng.uniform(-1, 1, m)
        v = np.where(rng.random(m) < .35, v * .12, v)                        # a denser line in the middle: its vein
        r, q = near + (far - near) * u, v * w * petal_width(u) * .92
        p = np.column_stack([r * np.cos(a) - q * np.sin(a), r * np.sin(a) + q * np.cos(a)])
        keep = ~covered(p, number + 1)
        dust.append(p[keep])
        tone.append((.16 + 1.10 * u ** 1.5 + .20 * (np.abs(v) < .13))[keep] * (.62 + .15 * r_))
    m = np.arange(230)                                                       # and the heart, in gold
    dust.append(np.column_stack([np.cos(m * 2.39996), np.sin(m * 2.39996)]) * (.142 * np.sqrt((m + .5) / 230))[:, None])
    tone.append(2.0 + .5 * np.cos(np.sqrt((m + .5) / 230) * 19) * np.cos(m * 2.39996 * 8 + 9 * np.sqrt(m / 230)))
    return np.concatenate([main, *dust]), len(main), np.concatenate([.9 + .1 * row, *tone])


GOALS, STARS, TONE = star_goals()
WILD = np.random.default_rng(22).random((5, len(GOALS)))
FROM_MID = np.hypot(GOALS[:, 0], GOALS[:, 1])
ARMS = .5 + .5 * np.cos(3 * np.arctan2(GOALS[:, 1], GOALS[:, 0]) - 4 * FROM_MID)     # they rise in three streams, and those become arms
LEAVE = SEEDS + 1.7 * FROM_MID ** .8 + .45 * WILD[0] + .60 * ARMS                 # the heart first, the tips last
TRIP = 2.3 + .55 * WILD[1]
TRAIL = 4                                                                    # letters in the tail of each seed


def sky(p, t):
    """The flower in the sky turns, but so slowly that you only notice later, and it breathes. Gives places on the last picture."""
    a, big = .09 * np.sin(t * .11), REACH * (1 + .012 * np.sin(t * .8))
    return MID[0] + (p[:, 0] * np.cos(a) - p[:, 1] * np.sin(a)) * big, MID[1] + (p[:, 0] * np.sin(a) + p[:, 1] * np.cos(a)) * big


def glow_of_sky(s):
    """The flower of stars flares up when it is whole, and goes out at the end of the round."""
    return float(1 - smooth(FADES, FADES + 5, s)) * (1 + .9 * float(np.exp(-max(s - DONE, 0) * 1.6)) * float(smooth(DONE - .15, DONE + .05, s)))


def plan_seeds(k):
    n = len(GOALS)
    behind = np.concatenate([np.full(n, q) for q in range(TRAIL)])
    i = np.tile(np.arange(n), TRAIL)
    gold = TONE[i] > 1.5
    main = i < STARS
    rgb = np.where(gold[:, None], blend(np.broadcast_to(EMBER, (len(i), 3)), GOLD, np.clip(TONE[i] - 1.45, 0, 1)), blend(blend(np.broadcast_to(ROYAL, (len(i), 3)), SKYBLUE, WILD[4][i]), ICE, np.clip(TONE[i] - .55, 0, 1)))
    rgb = np.where(main[:, None], ICE, rgb)
    sign = np.where(main, codes("*"), np.where(gold, codes("*o+%")[(WILD[3][i] * 3.99).astype(int)], codes(".:+*")[(WILD[3][i] ** 1.5 * 3.99).astype(int)]))
    return {"goal": GOALS[i], "behind": behind, "leave": LEAVE[i], "trip": TRIP[i], "swirl": WILD[2][i], "luck": WILD[3][i], "beat": WILD[4][i], "arm": ARMS[i], "rgb": rgb, "main": main * 1.0,
            "tone": np.where(gold, .45 + .25 * TONE[i], TONE[i]), "sign": sign.astype("i4"), "size": np.where(main, 1.5, np.where(gold, 1.0, .72 + .3 * WILD[3][i]))}


def seeds(y, t, start, cam, k):
    """All seeds with their tails: the same path, a little earlier each time. start: where the heart is on the screen. The path is drawn on
    the screen, from the flower in front to a place far behind it. Gives the letters, and how much of each star is there."""
    s = story(t)
    q = np.clip((s - y["leave"] - y["behind"] * .055) / y["trip"], 0, 1)
    e = q * q * (3 - 2 * q)
    x, h = sky(y["goal"], t)
    xy, *_ = project(sky_place(x, h), cam)
    air, turn = np.sin(np.pi * q), y["swirl"] * 6.283 + q * 6.5
    wide = (.02 + .15 * y["luck"]) * air
    middle = project(sky_place(MID[:1], MID[1:]), cam)[0][0]
    up = smooth(0, .62, q)                                                   # first up in a column, then out in a whirl like a galaxy
    a = (1 - e) * (3.4 + .5 * y["luck"])
    far = smooth(.12, 1.0, q)
    gx, gy = xy[:, 0] - middle[0], xy[:, 1] - middle[1]
    here = np.column_stack([start[0] + (middle[0] - start[0]) * up + (gx * np.cos(a) - gy * np.sin(a)) * far + wide * np.cos(turn) + .05 * air * flower_wind(t),
                            start[1] + (middle[1] - start[1]) * up + (gx * np.sin(a) + gy * np.cos(a)) * far + wide * .45 * np.sin(turn)])
    there = smooth(.93, 1.0, q)
    flash = bump(s - y["leave"] - y["trip"], .05, .16)
    twinkle = .74 + .26 * np.sin(t * (1.0 + 2.6 * y["beat"]) + y["swirl"] * 6.283)
    head = np.where(y["behind"] < .5, 1.0, 0.0)
    fade = smooth(-.2, 1.2, y["luck"] * 3.6 + FADES - s)                      # at the end they go out one by one
    star = head * there * y["tone"] * twinkle * (.80 * glow_of_sky(min(s, FADES))) * fade
    light = smooth(0, .05, q) * (1 - y["behind"] / TRAIL) ** 1.5 * 1.1 * (1 - there) * (.22 + 1.0 * y["arm"] ** 1.5) * (.50 + .75 * y["beat"]) + star + .5 * flash * head
    rgb = blend(blend(GOLD, PALE, y["beat"] * .5), y["rgb"], np.clip(there * 1.2 - flash * .5, 0, 1))
    size = .0150 * max(k, .64) * np.where(head > .5, .8 + (y["size"] - .8) * there + .5 * flash, .7)
    order = np.where(q < .42, 8955.0, 660.0)                                  # they come out in front of the flower, and end up far behind it
    return Loose(here, size, rgb * light[:, None], np.where(light > .02, np.where(there > .5, y["sign"], np.where((y["luck"] > .80) & (y["behind"] < .5), codes("*")[0], codes(".")[0])), 0), here * 0, order), star


def plan_lines(k):
    """The words along the petals. Where a line runs to the left they are written the other way round, so you can read them."""
    parts, size = [], .0172 * max(k, .66)
    for number, _row, p, free in outlines():
        far = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
        at = np.arange(.012, far[-1], size / REACH * 1.02)
        x, y = np.interp(at, far, p[:, 0]), np.interp(at, far, p[:, 1])
        way = np.column_stack([np.interp(at + .02, far, p[:, 0]) - np.interp(at - .02, far, p[:, 0]), np.interp(at + .02, far, p[:, 1]) - np.interp(at - .02, far, p[:, 1])])
        way = way / np.maximum(np.hypot(*way.T), 1e-9)[:, None]
        left = way[:, 0].mean() < 0
        c = np.arange(len(at)) + number * 5
        keep = np.interp(at, far, free * 1.0) > .6
        flip = np.where(way[:, 0] < 0, -1.0, 1.0)
        parts.append(np.column_stack([x, y, way * flip[:, None], WISH[(c[::-1] if left else c) % len(WISH)], np.full(len(at), number), at / far[-1]])[keep])
    q = np.concatenate(parts)
    return q[:, :2], q[:, 2:4], q[:, 4].astype(int), q[:, 5], q[:, 6], size


def lines(plan, t, cam):
    """One petal after the other is drawn, from its foot to its tip, the front row first."""
    at, way, signs, number, along, size = plan
    s, n = story(t), len(crown())
    begin = DRAWS + (n - 1 - number) / n * 2.0
    front = (s - begin) / .8
    light = smooth(along - .01, along + .05, front) * (.40 + .34 * along + .12 * np.sin(along * 7 - t * 1.4 + number)) + .7 * bump(front, along + .03, .05)
    light = light * glow_of_sky(s)
    x, h = sky(at, t)
    x2, h2 = sky(at + way * .02, t)
    xy, _, _ = project(sky_place(x, h), cam)
    end, _, _ = project(sky_place(x2, h2), cam)
    rgb = blend(colour("#5f9dff"), ICE, np.clip(light, 0, 1) * smooth(.3, 1.0, along))
    rgb = blend(rgb, GOLD, np.where(number >= n - CROWN[-1][0], .75, np.where(number >= n - CROWN[-1][0] - CROWN[-2][0], .22, 0.0)))  # the inner petals take the colour of the heart
    return Loose(xy, size, rgb * light[:, None], np.where(light > .02, signs, 0), end - xy, 655)


SAYS = "make a wish"


def wish(t, cam):
    """The words you can read from far away, on a bow over the flower. They land one after the other."""
    s, n = story(t), len(SAYS)
    q = np.arange(n) - (n - 1) / 2
    a = np.pi / 2 - q * .178
    late = s - (DONE - .5) - np.arange(n) * .11
    there = smooth(0, .5, late)
    flash = bump(late, .42, .16)
    r = REACH + .115 + .30 * (1 - there) ** 2
    x, y = MID[0] + r * np.cos(a), MID[1] + r * np.sin(a)
    xy, *_ = project(sky_place(x, y), cam)
    end, *_ = project(sky_place(x + np.sin(a) * .02, y - np.cos(a) * .02), cam)
    light = there * (.92 + .08 * np.sin(t * 1.4 - q)) * float(1 - smooth(FADES - 1, FADES + 2, s)) + .5 * flash
    return Loose(xy, .090, blend(np.broadcast_to(GOLD, (n, 3)), PALE, .35 + .5 * flash) * light[:, None], np.where(light > .02, codes(SAYS), 0), end - xy, 9500)


def plan_stars(k):
    """The stars that are always there: single ones, and the milky way with its dark lanes."""
    rng = np.random.default_rng(3)
    n = 40000
    x, y = rng.uniform(-2.9, 2.9, n), rng.uniform(-.62, 1.75, n)
    along, across = x * .80 - y * .60, x * .60 + y * .80 - .18                # the milky way runs from the lower right up to the left
    band = np.exp(-((across - .10 * np.sin(along * 2.2)) / .25) ** 2)
    knots = cloud(along * 3.2 + 40, across * 5 + 40) * .6 + .4 * cloud(along * 8 + 40, across * 11 + 40)
    lane = smooth(.05, .0, np.abs(across - .10 * np.sin(along * 2.2) - .05 * np.sin(along * 7) + .02) - .045 * knots)      # dust in front of it
    much = .014 + .95 * band * smooth(.30, .75, knots) * (1 - .85 * lane)
    keep = rng.random(n) < much
    x, y, band, knots = x[keep], y[keep], band[keep], knots[keep]
    n = len(x)
    luck, big = rng.random(n), rng.random(n)
    single = big > .978
    light = np.where(single, .55 + .45 * luck, (.14 + .62 * big ** 3) * (.40 + 1.2 * band * smooth(.3, .8, knots)))
    tint = blend(blend(np.broadcast_to(SKYBLUE, (n, 3)), VIOLET, .55 * smooth(.45, .8, knots) * band), PALE, np.where(luck > .80, .8, .15))
    sign = np.where(single, codes("+*")[(luck * 1.99).astype(int)], codes("..'*")[(big * 1.02 * 3.99).astype(int).clip(0, 3)])
    return {"x": x, "y": y, "light": light, "rgb": tint, "sign": sign.astype("i4"), "luck": luck, "single": single * 1.0, "size": np.where(single, .015 + .012 * luck ** 3, .0115) * max(k, .55) ** .4}


def stars(y, t, cam):
    s = story(t)
    turn = .0016 * np.sin(t * .05)
    x, h = y["x"] + turn * y["y"] * 10, y["y"]
    xy, *_ = project(sky_place(x, h), cam)
    twinkle = .78 + .22 * np.sin(t * (.8 + 2.4 * y["luck"]) + y["luck"] * 90)
    behind = np.exp(-(((x - MID[0]) ** 2 + (h - MID[1]) ** 2) / .92 ** 2) ** 3)   # they make room for the great flower
    room = float(smooth(SEEDS + 2, DONE, s) * (1 - smooth(FADES, FADES + 5, s)))
    light = y["light"] * twinkle * float(smooth(0, 1.6, t)) * (1 - .97 * room * behind)
    return Loose(xy, y["size"], y["rgb"] * light[:, None], np.where(light > .02, y["sign"], 0), xy * 0, 600), light


@kept
def plan_moon(k):
    """A thin moon, with its dark side only just there."""
    s = .0098 * max(k, .5) / MOON_BIG
    a, b = (q.ravel() for q in np.meshgrid(np.arange(-1, 1.01, s), np.arange(-1, 1.01, s * 1.1)))
    keep = a * a + b * b < 1
    a, b = a[keep], b[keep]
    sun = smooth(.0, .28, -.80 * a + .10 * b - .52 * np.sqrt(1 - a * a - b * b))
    light = sun * (.75 + .4 * cloud(a * 3 + 20, b * 3 + 20)) - .02
    return sky_place(MOON_AT[0] + a * MOON_BIG, MOON_AT[1] + b * MOON_BIG), light, blend(np.broadcast_to(MOON, (len(a), 3)), PALE, sun * .8)


def moon(t, cam, k):
    """It stands in the upper left."""
    p, light, rgb = plan_moon(k)
    light = light * float(smooth(.2, 1.8, t))
    return Loose(project(p, cam)[0], .0106 * max(k, .5), rgb * light[:, None], RAMP[(np.clip(.25 + light, 0, 1) * 14).astype(int)] * (light > .03), p * 0, 640)


# ---------------------------------------------------------------------------------------------------------------
# The pool. It has no picture of its own: it shows the sky once more, upside down
# ---------------------------------------------------------------------------------------------------------------
def in_pool(p, cam, t):
    """Mirror these places in the water. Gives where you see them there, and True where the way to them really goes through the pool."""
    eye = cam[0]
    low = p * np.array([1.0, -1.0, 1.0]) + np.array([0, 2 * WATER, 0])
    q = (eye[1] - WATER) / np.maximum(eye[1] - low[:, 1], .01)
    x, z = eye[0] + (low[:, 0] - eye[0]) * q, eye[2] + (low[:, 2] - eye[2]) * q
    xy, _, _ = project(low, cam)
    near = LENS / np.maximum(dot(np.column_stack([x, z * 0 + WATER, z]) - eye, cam[3]), .5)
    wave = .0045 * np.sin(z * 7 + t * 1.5 + np.sin(x * 2 + t * .5) * 1.5) + .0025 * np.sin(z * 17 - t * 2.3)
    return xy + np.column_stack([wave * near * 2.4, wave * 0]), near, (q > 0) & (q < 1) & (pool(x, z) < .975)


def mirrored_stars(y, light, t, cam):
    xy, near, wet = in_pool(sky_place(y["x"], y["y"]), cam, t)
    light = light * float(smooth(LAND + .6, LAND + 1.8, t))
    return Loose(xy, y["size"], y["rgb"] * (light * 1.25)[:, None], np.where(wet, y["sign"], 0), xy * 0, rank(near) - 6)


def flower_in_the_water(x, y, t):
    """The flower of stars, mirrored in the pool: how much blue, how much gold at a place on the last picture.

    The pool is a narrow strip, so an honest mirror would only show the lowest petals. Here the whole flower is folded into it,
    with fewer and broader petals than the one above, because a wave leaves nothing of a thin line."""
    x, y = (x - .315) / .335, (y + .918) / .148
    x = x + .040 * np.sin(y * 8 - t * 1.5) + .016 * np.sin(y * 19 + t * 2.3 + x * 2)          # every row slides a little to the side
    y = y + .05 * np.sin(x * 4 + t * .9)
    r, a = np.sqrt(x * x + y * y), np.arctan2(-y, x) - np.pi / 2
    blue = r * 0
    for n, near, far, w, turn, tone in ((10, .26, 1.0, .185, .0, 1.0), (7, .20, .56, .130, .5, .80)):
        off = ((a * n / (2 * np.pi) - turn + .5) % 1 - .5) * 2 * np.pi / n
        u = np.clip((r * np.cos(off) - near) / (far - near), 0, 1)
        side = np.abs(r * np.sin(off)) / np.maximum(w * petal_width(u), .001)
        inside = smooth(1.15, .80, side) * smooth(0, .06, u) * smooth(1.0, .93, u)
        gap = smooth(1.75, 1.25, side) * smooth(0, .06, u) * smooth(1.0, .93, u)               # dark round the front petals
        blue = blue * (1 - gap) + inside * (.16 + 1.05 * u * u) * tone
    gold = smooth(.21, .14, r)
    return blue * (1 - gold), gold, r


def plan_water(k):
    """The skin of the water, as rows of letters. Most of them stay dark."""
    rows, d = [], 5.4
    while d < 16.2:
        s = fine(k, d)
        x = np.arange(-.4, 7.2, s * 1.04)
        rows.append(np.column_stack([x, np.full(len(x), AWAY - d), np.full(len(x), s)]))
        d += .0146 * k * d * d / (LENS * 2.08) * 1.15
    x, z, s = np.concatenate(rows).T
    q = pool(x, z)
    keep = q < .985
    x, z, s, q = x[keep], z[keep], s[keep], q[keep]
    return {"x": x, "z": z, "size": s, "edge": bump(q, .97, .035), "luck": chance(x * 31, z * 57), "far": np.hypot(x - FOOT[0], z - FOOT[2])}


def water(y, t, cam, state):
    """Glints where a wave turns to the moon, a line of light at the bank, and rings where something touched it."""
    x, z = y["x"], y["z"]
    calm = np.sin(x * 2.2 + t * .55 + 1.7 * np.sin(z * 1.3 + t * .2)) + np.sin(z * 9 + x * .9 - t * 1.25 + 1.3 * np.sin(x * 1.7 - t * .3))
    glint = smooth(1.52, 1.95, calm) * (.35 + .65 * gusts(t, x, z))
    rings = 0.0
    for i in range(2):                                                       # a gnat or a drop, now and then
        turn, age = divmod(t + i * 2.6, 5.2)
        at = POOL + POOL_WIDE * .62 * np.array([np.cos(turn * 2.4 + i), np.sin(turn * 2.4 + i) * .8])
        far = np.hypot(x - at[0], z - at[1])
        rings = rings + bump(far, age * .42, .035) * float(np.exp(-age * .8)) + .5 * bump(far, max(age * .42 - .17, 0), .03) * float(np.exp(-age * .9))
    sheen = np.exp(-((x - 1.3) / .6) ** 2) * smooth(.4, 1.4, calm)
    here = smooth(0, .8, state["t"] - LAND - arrives(2.0) - .1 * y["far"])
    light = (glint * .80 * smooth(.35, .6, y["luck"]) + rings * .55 + y["edge"] * .22 * smooth(.45, .7, y["luck"]) + .10 * ring_of_light(y["far"], state)) * here
    blue = (sheen * (.16 * state["bloom"] + .20 * state["sky"]) * (y["luck"] > .4) + .30 * ring_of_light(y["far"], state) * (y["luck"] > .5)) * here
    p = np.column_stack([x, x * 0 + WATER, z])
    q, _, _ = craft.project(p, LAST, LENS)
    petal, gold, r = flower_in_the_water(q[:, 0], q[:, 1], t)
    s = state["s"]
    there = smooth(0, 1.2, s - SEEDS - 2.6 - 1.7 * r) * glow_of_sky(s) * (.78 + .22 * np.sin(z * 5.5 + t * 1.3 + 1.6 * np.sin(x * 1.9 + t * .4)))
    lit = light[:, None] * MOON + blue[:, None] * ROYAL + (petal * there * .80)[:, None] * SKY_IN_WATER + (gold * there * .50)[:, None] * GOLD
    return written(p, np.column_stack([x * 0 + 1, x * 0, x * 0]), y["size"], lit, cam, y["luck"], here > .01, False, 1.0, look(codes("--~-=~"), (y["luck"] * 5.99).astype(int)), 0, 0)


# ---------------------------------------------------------------------------------------------------------------
# What flies: the star that falls, sparks, shooting stars, fireflies, moths, seeds on the wind. Few enough to work out here
# ---------------------------------------------------------------------------------------------------------------
def falling_star(t, cam, k):
    """The star that starts it all, and the crown of sparks where it lands."""
    s = story(t)
    if not FALLS <= s < LAND + 2.2:
        return []
    n = np.arange(46)
    q = np.clip((s - FALLS) / (LAND - FALLS) - n * .0115, 0, 1)
    a, *_ = project(sky_place(np.array([1.02]), np.array([1.22])), cam)
    b, near, _ = project((FOOT + [0, .12, .05])[None], cam)
    e = q ** 1.5
    xy = a + (b - a) * e[:, None] + np.column_stack([0 * e, .16 * np.sin(np.pi * e)])
    light = np.where((s > FALLS) & (s < LAND + .45), (1 - n / 46) ** 1.6 * np.where(q > 0, 1, 0) * np.where(q >= 1, float(np.exp(-max(s - LAND, 0) * 9)), 1.0), 0)
    way = np.tile((b - a)[0], (46, 1))
    star = Loose(xy, np.where(n == 0, .034, .019 - .0001 * n) * max(k, .55) ** .5, blend(np.broadcast_to(PALE, (46, 3)), SKYBLUE, n / 46) * light[:, None] * 1.1, np.where(n == 0, codes("*"), codes("-")), way, 8950)
    m = np.arange(170)
    age = s - LAND - .05 * chance(m, 3.0)
    speed, rise = 1.0 + 2.6 * chance(m + 1.0, 4.0) ** 2, .25 + 1.25 * chance(m + 1.0, 5.0)    # how fast, and how steeply they fly up
    turn, out, high = m * 2.39996, speed * np.cos(rise), speed * np.sin(rise) * 1.25
    age_ = np.clip(age, 0, 2.4)
    p = FOOT + np.column_stack([np.cos(turn) * out * age_ * .8, .1 + high * age_ - 2.3 * age_ ** 2, np.sin(turn) * out * age_ * .8])
    light = np.where((age > 0) & (age < 1.9) & (p[:, 1] > .02), np.exp(-age_ * 1.7) * 1.2, 0)
    xy, near, _ = project(p, cam)
    return star, Loose(xy, .045 * max(k, .55) ** .5 * near, blend(np.broadcast_to(GOLD, (170, 3)), PALE, np.exp(-age_ * 3)) * light[:, None], codes("*+.'")[m % 4], p * 0, rank(near, .2))


def shooting_star(t, cam, k):
    """Now and then a small one crosses the sky, each time somewhere else."""
    turn, now_ = divmod(t - 7.6, 8.7)
    n = np.arange(22)
    a, b = float(chance(turn + 1.0, 3.0)), float(chance(turn + 1.0, 8.0))
    q = now_ / .85 - n * .028
    side = 1 if turn % 2 else -1
    x, y = side * (-1.1 + .9 * a + .95 * q), 1.12 - .30 * b - (.22 + .22 * b) * q
    light = np.where((q > 0) & (q < 1) & (t > 7), np.sin(np.pi * np.clip(q, 0, 1)) * (1 - n / 22) ** 1.5, 0)
    xy, *_ = project(sky_place(x, y), cam)
    return Loose(xy, .0165 * max(k, .55), blend(np.broadcast_to(ICE, (22, 3)), SKYBLUE, n / 22) * light[:, None], np.where(n == 0, codes("*"), codes("-")), np.tile([side * .95, -(.22 + .22 * b), 0], (22, 1)), 650)


FLIES = [chance(np.arange(74) + 1.0, q) for q in (31.0, 32.0, 33.0)]
FLOATS = [chance(np.arange(30) + 1.0, q) for q in (41.0, 42.0, 43.0)]


def fireflies(t, cam, state, k):
    """They sit in the grass, one lights up and then another. When the meadow answers they all rise."""
    i, (a, b, c) = np.arange(74), FLIES
    d = 5.6 * 2.7 ** a
    z = AWAY - d
    x = (b - .5) * 1.5 * d + .35 * np.sin(t * (.25 + .2 * c) + c * 40)
    up = state["sky"] * float(smooth(DONE, DONE + 6, state["s"]))
    y = ground(x, z) + .25 + .75 * c + .16 * np.sin(t * .7 + b * 50) + up * (.4 + 1.5 * a)
    blink = np.maximum(np.sin(t * (.7 + .7 * c) + a * 60), 0) ** 3
    light = (blink * .95 + up * .25) * smooth(0, 1, t - LAND - arrives(np.hypot(x, z)) - .8)
    p = np.column_stack([x, y, z + .2 * np.cos(t * .3 + b * 30)])
    j = np.repeat(i, 5)                                                      # a bright middle, and a little light round it
    q = np.tile(np.arange(5), len(i))
    p = p[j] + np.column_stack([np.cos(q * np.pi / 2), np.sin(q * np.pi / 2), 0 * q]) * np.where(q == 0, 0, .030)[:, None]
    xy, near, _ = project(p, cam)
    return Loose(xy, np.where(q == 0, .046, .026) * near * max(k, .55) ** .5, blend(np.broadcast_to(GOLD, (len(j), 3)), colour("#d8ff6a"), .45) * (light[j] * np.where(q == 0, 1, .28))[:, None], np.where(q == 0, codes("*"), codes(".")), p * 0, rank(near))


def drifting(t, cam, state, k):
    """Seeds on the wind, each a small umbrella."""
    i, (a, b, c) = np.arange(30), FLOATS
    z = -6 + 8.0 * a
    wide = 1.7 * (AWAY - z) / LENS
    x = ((b + t * (.020 + .016 * c)) % 1 - .5) * 2 * wide
    y = .7 + 3.6 * c + .22 * np.sin(t * .6 + a * 40)
    m = 6
    j, q = np.repeat(i, m), np.tile(np.arange(m), len(i))
    tilt = .35 * np.sin(t * .8 + b * 30)
    dx, dy = np.where(q == 5, 0, (q - 2) * .030), np.where(q == 5, -.07, .035 - .008 * (q - 2) ** 2)
    p = np.column_stack([x[j] + dx * np.cos(tilt[j]) - dy * np.sin(tilt[j]), y[j] + dy * np.cos(tilt[j]) + dx * np.sin(tilt[j]), z[j]])
    light = (.30 + .35 * c[j]) * float(smooth(6.5, 9, t)) * np.where(q == 5, .8, 1)
    xy, near, _ = project(p, cam)
    return Loose(xy, .032 * near * max(k, .55) ** .5, blend(np.broadcast_to(ICE, (len(j), 3)), GOLD, (q == 5) * .8) * light[:, None], codes("\\'|'/.")[q], p * 0, rank(near))


def plan_moth(k):
    """One pair of wings: how far out, how far along the body, and how light."""
    s = fine(k) * .60 / .25
    a, b = (q.ravel() for q in np.meshgrid(np.arange(s * .4, 1, s), np.arange(-1, 1, s)))
    front = ((a - .50) / .50) ** 2 + ((b - .18 - .52 * a) / (.10 + .34 * a)) ** 2
    rear = ((a - .30 - .16 * np.maximum(-b, 0)) / (.32 - .20 * np.maximum(-b - .4, 0))) ** 2 + ((b + .42) / .56) ** 2      # with a long tail
    q = np.minimum(front, rear)
    keep = q < 1
    a, b, q, front = a[keep], b[keep], q[keep], front[keep]
    rim = smooth(.70, .84, q)
    vein = smooth(.55, .95, np.cos(np.arctan2(b, a + .05) * 13)) * (1 - rim)  # veins run out from the body
    eye = np.hypot(a - .60, b - .50)
    rgb = blend(blend(np.broadcast_to(VIOLET, (len(a), 3)), ROYAL, smooth(.35, .0, a)), ICE, np.maximum(rim, .55 * vein))
    rgb = np.where((eye < .15)[:, None], np.where((eye < .07)[:, None], WHITE, GOLD), rgb)
    light = np.where(eye < .15, 1.0, .42 + .50 * rim + .25 * vein)
    return a, b, light, rgb


MOTHS = 2


#> 11.2 3
def moths(plan, t, stand, cam, k):
    """Pale moths that cannot leave the flower alone."""
    a, b, tone, colours = plan
    n, out = len(a), []
    for i in range(MOTHS):
        q = t * (.42 + .05 * i) + i * 3.1
        there = float(smooth(9.0 + i * .5, 11.5 + i * .5, t))
        off = (1 if i % 2 else -1) * (1.80 + .32 * i + 3.5 * (1 - there))        # beside the flower, never before its heart

        def place(q, i=i, off=off):
            return np.array([stand[3][0][0] + off + .42 * np.cos(q * 1.4) + .14 * np.sin(q * 3.7), stand[3][0][1] + .15 + .75 * np.sin(q * 1.6 + i * 1.7) + .07 * np.sin(t * 5.2 + i), .55 + .5 * np.sin(q)])
        at, go = place(q), place(q + .05) - place(q)
        go = go / np.linalg.norm(go)
        go = go * [1, 1, .2] + UP * .5                                       # you see it from above, with its wings spread
        go /= np.linalg.norm(go)
        side, over = np.array([go[1], -go[0], 0]) / np.hypot(go[0], go[1]), np.array([0, 0, 1.0])
        flap = .35 + .62 * np.sin(t * (17 + i) + i * 2)
        for w in (-1, 1):
            p = at + (np.outer(a * w * np.cos(flap), side) + np.outer(a * np.sin(flap), over) + np.outer(b * .95, go)) * (.25 + .02 * i) * (1 + .22 * gaze(t))
            out.append(np.column_stack([p, tone * there * (.55 + .45 * np.cos(flap)), colours]))
    out = np.concatenate(out)
    xy, near, _ = project(out[:, :3], cam)
    return Loose(xy, fine(k) * .70 * (1 + .22 * gaze(t)) * near, out[:, 4:] * out[:, 3:4], pick("petal", .25 + .6 * out[:, 3]), np.zeros((n * 2 * MOTHS, 3)), rank(near), out[:, 3] > .1, 14)


# ---------------------------------------------------------------------------------------------------------------
# Putting it together, 60 times a second
# ---------------------------------------------------------------------------------------------------------------
@kept
def plan(k):
    """Everything that only depends on the size of the letters. Worked out once for each size."""
    k = max(k, .42)
    kit = Kit(fine(k), when=-1.0)
    for part in (turf, stones, fence, old_tree, hills, pads):
        part(kit, k)
    a = kit.all()
    a["far"] = np.hypot(a["p"][:, 0] - FOOT[0], a["p"][:, 2] - FOOT[2]).astype("f4")
    a["when"] = np.where(a["when"] < 0, LAND + arrives(a["far"]) + .3 * a["luck"], a["when"]).astype("f4")
    a |= {name: q.astype("f4") for name, q in light_on(a["p"], a["n"]).items()}
    mine = {"meadow": a, "grass": blades(k), "small": small_flowers(k), "petals": plan_petals(k), "heart": plan_heart(k), "stem": plan_stem(k), "leaves": plan_leaves(k),
            "seeds": plan_seeds(k), "lines": plan_lines(k), "stars": plan_stars(k), "water": plan_water(k)}
    return {**on_card(mine), "moth": plan_moth(k)}


def draw(t, mouse, k):
    p, t, mouse = plan(k), float(t), touch(mouse)
    k = max(k, .42)
    s, cam, state = story(t), camera(t, mouse), now(t, mouse.strikes)
    stand = heads(t, mouse)
    far, light = stars(p["stars"], t, cam)
    layers = [far, moon(t, cam, k), shooting_star(t, cam, k), mirrored_stars(p["stars"], light, t, cam), meadow(p["meadow"], cam, state), water(p["water"], t, cam, state),
              grass(p["grass"], cam, state), wildflowers(p["small"], cam, state), stem(p["stem"], t, cam, state, k), leaves(p["leaves"], t, cam, state, k),
              petals(p["petals"], t, stand, cam, state, k), heart(p["heart"], t, stand, cam, state, k), *falling_star(t, cam, k), fireflies(t, cam, state, k), drifting(t, cam, state, k),
              moths(p["moth"], t, stand, cam, k)]
    if SEEDS <= s < FADES + 6:
        start = project((stand[3][0] + stand[1][0] * .22)[None], cam)[0][0]
        up, _star = seeds(p["seeds"], t, start, cam, k)
        layers += [up, lines(p["lines"], t, cam), wish(t, cam)]
    layers += sparks(mouse, [GOLD, SKYBLUE, ROYAL, PALE], k, many=80, reach=.62, fall=-.30, over=2.6, size=.024, signs="*+.", drift=.12 + .5 * mouse.wind)      # seeds of light: they rise
    return Stack(layers, step=.0124 * k, give=(.05, 0, .3, .05, .12, .4, 1, 1, .5, .7, .8, .8))


#> 14.8
scene = Scene(seconds=SECONDS, background="black", letters=70)
flower = scene.add(Letters(draw=draw, plan=plan, finest=.42))
scene.mouse.follow(flower)
scene.camera.place(at=(0, 0, 7), look=(0, 0, 0), zoom=20.25)
scene.ending("scatter", over=1.2)
scene.play()
