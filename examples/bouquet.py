"""A bouquet, written out letter by letter.

Stems rise and a ribbon ties them. The buds open one by one: roses, lilies, cosmos. Then a gust takes loose petals along,
and they come down as two words. Nothing is drawn but the letters this script places; asciimuse.craft holds the small maths.

x runs right, y up, z towards you. The picture is about 2.3 wide and 2.5 high, with 0 in the middle.
"""
import numpy as np

from asciimuse import Letters, Loose, Scene, Stack, look, on_card
from asciimuse.craft import (
    Touch,
    arc,
    blend,
    bump,
    carried,
    chance,
    cloud,
    codes,
    colour,
    edge,
    facing,
    felt,
    fibres,
    follow,
    grown,
    gust,
    hot,
    kept,
    ladder,
    letters,
    midrib,
    on,
    pick,
    rim,
    shade,
    sheet,
    smooth,
    sparks,
    standing,
    surface,
    touch,
    turned,
    unit,
    veins,
)

SECONDS = 15
GUST = 9.1                                                                   # when the first petals let go
ROUND = 13.4                                                                 # and how long until it happens again, live
WORDS = "for you"

# ---------------------------------------------------------------------------------------------------------------
# The flowers. This table is the arrangement: one big rose to look at, the rest around it, smaller and further back.
# ---------------------------------------------------------------------------------------------------------------
ROSE, LILY, COSMOS, BUD = range(4)
#    kind    where the head is     size  tilt  yaw   opens  colours
#> 0.2 5
FLOWERS = [
    (ROSE, (-.12, .13, .44), .375, 1.02, -.10, 2.0, 0),
    (LILY, (.37, .53, .08), .58, 1.00, .30, 3.0, 1),
    (COSMOS, (-.52, .59, .04), .32, 1.02, -.42, 3.9, 2),
    (ROSE, (.50, .00, .30), .26, .98, .48, 4.6, 3),
    (ROSE, (-.64, .08, .20), .25, .95, -.55, 5.1, 4),
    (COSMOS, (-.10, .83, -.12), .24, .80, -.02, 5.6, 5),
    (COSMOS, (.84, .25, .12), .19, .90, .62, 6.0, 2),
    (BUD, (.72, .82, -.14), .36, .32, .50, 3.4, 1),
    (BUD, (-.40, .87, -.20), .31, .30, -.35, 4.2, 1),
]
KIND = np.array([f[0] for f in FLOWERS])
HEAD = np.array([f[1] for f in FLOWERS])
SIZE, TILT, YAW, OPENS = (np.array([f[i] for f in FLOWERS], float) for i in (2, 3, 4, 5))
FAR = np.clip(.72 + .60 * HEAD[:, 2], .60, 1.0)                              # what stands further back is dimmer

COLOURS = [("#24000c", "#8f0428", "#ff1846", "#ff8a98"),                     # 0 the red rose
           ("#3a0420", "#a80f58", "#ff3d9a", "#ffa6d0"),                     # 1 the lilies
           ("#0d0638", "#3a1ab0", "#8a5cff", "#d8c8ff"),                     # 2 violet cosmos
           ("#3a1004", "#d04a12", "#ff9a4a", "#ffe2b8"),                     # 3 apricot rose
           ("#38081c", "#b03060", "#ff86a8", "#ffe0e6"),                     # 4 pale rose
           ("#14204a", "#3f63c8", "#8fb8ff", "#eaf4ff")]                     # 5 sky blue cosmos
PAINT = on_card(np.concatenate([np.column_stack([np.interp(np.linspace(0, 3, 256), range(4), one) for one in np.array([*map(colour, c)]).T])
                                for c in COLOURS]).astype("f4"))             # 256 steps for each
DYE = np.array([f[6] for f in FLOWERS])
GREEN = ladder(colour("#03120a"), colour("#0c4a26"), colour("#35b256"), colour("#c8f59a"))
SAGE = ladder(colour("#04141a"), colour("#12505a"), colour("#4fb0a0"), colour("#d4ffe6"))
SATIN = ladder(colour("#240004"), colour("#8a0616"), colour("#ff2038"), colour("#ffb0a0"))
THROAT, PALE, RUST, GOLD = colour("#d8ff9e"), colour("#ffe3f1"), colour("#ff7a1a"), colour("#ffb52a")

TIE = np.array([0, -.42, .10])                                               # where the ribbon holds the stems


# ---------------------------------------------------------------------------------------------------------------
# Where things are: the stems carry the heads, the wind moves the stems, and the whole bouquet turns a little.
# ---------------------------------------------------------------------------------------------------------------
REST = np.random.default_rng(4)
GRASS = 9                                                                    # thin stems behind the flowers: gypsophila
SPRAY = np.column_stack([np.linspace(-.90, .92, GRASS) + REST.uniform(-.06, .06, GRASS),
                         .96 - .58 * np.abs(np.linspace(-1, 1, GRASS)) ** 1.8 + REST.uniform(-.06, .10, GRASS),
                         REST.uniform(-.40, -.22, GRASS)])
ENDS = np.concatenate([HEAD, SPRAY])                                         # where every stem ends, and how it gets there
BOW = np.column_stack([ENDS[:, 0] * .20, (ENDS[:, 1] - TIE[1]) * .58, (ENDS[:, 2] - TIE[2]) * .45])
STARTS = np.concatenate([.1 + .07 * np.arange(len(HEAD)), .5 + .08 * (np.arange(GRASS) * 4 % GRASS)])


def risen(t):
    return np.clip(grown(t, STARTS, 1.9, .05), 0, 1.02)


def line(j, s, t):
    """A place on stem j. s is 0 at the ribbon, 1 at the flower, and below 0 it is the cut end under the ribbon."""
    bow, end = look(BOW, j), look(ENDS - TIE, j)
    up = np.maximum(s, 0)
    path = bow * (2 * up * (1 - up))[:, None] + end * (up * up)[:, None] + bow * (np.minimum(s, 0) * .52)[:, None] * np.array([1.7, 1, 1])
    sway = up * up * (.050 * gust(t, .3) + .016 * np.sin(t * 1.3 + j * 1.7))
    return path + TIE + np.column_stack([sway, -.25 * np.abs(sway), s * 0])


def shaken(mouse, heads):
    """How much each flower still nods from a click close to it."""
    return sum(power * np.cos(age * 7) * np.exp(-((heads[:, 0] - x) ** 2 + (heads[:, 1] - y) ** 2) / (SIZE * 1.2) ** 2)
               for power, (age, x, y) in zip(felt(mouse, .08, .7), mouse.last(), strict=True))


def shed(mouse, heads, k):
    """A click shakes petals out of the flower that is closest, in its own colours. The wind takes them along."""
    found = []
    for age, x, y in mouse.clicks:
        j = DYE[np.argmin(np.hypot(heads[:, 0] - x, heads[:, 1] - y) - SIZE * .5)]
        found += sparks(Touch(mouse, [(age, x, y)]), [COLOURS[j][2], COLOURS[j][3], COLOURS[j][3], "#ffd080"], k, many=90, reach=.50, fall=.75,
                        over=2.6, size=.040, signs="@&%@0", drift=.25 + .4 * mouse.wind)
    return found


def stands(t, mouse, heads):
    """How everything stands this moment: where the three directions of the bouquet point, and those of each flower, with its place.
    Worked out here once, so that a letter only has to be carried along."""
    lean = (1, .20 * np.sin(t * .42) + .28 * mouse[0]), (0, -.10 * mouse[1]), (2, -.030 * gust(t) - .10 * mouse.wind)       # slowly round, to the mouse, with the wind
    many = np.arange(len(HEAD))
    shy = shaken(mouse, heads)
    nod = TILT + .05 * np.sin(t * .8 + many * 1.9) + .10 * gust(t, .5) + .42 * shy
    turn = YAW + .05 * np.sin(t * .6 + many * 2.3) + .10 * gust(t, .4) + .30 * mouse.wind - .22 * shy
    whole = [row[0] for row in standing(TIE[None], *lean)]
    return whole, standing(turned(heads - TIE, *lean) + TIE, (0, nod), (1, turn), *lean)


#> 3 3
def world(p, whole):
    """From the still bouquet to where it is now."""
    return carried(p - TIE, whole)


def painted(j, light):
    """The colours of flower j, from its shadow to its brightest edge."""
    return look(PAINT, look(DYE, j) * 256 + (np.clip(light, 0, 1) * 255).astype(int))


# ---------------------------------------------------------------------------------------------------------------
# Roses. Petals lie in a spiral, each .38 of a turn further, tight and upright inside, wide and flat outside.
# ---------------------------------------------------------------------------------------------------------------
def rose_petals():
    """One row for each petal of each rose: flower, how far out (0 to 1), its turn, and how late it opens."""
    rows = []
    for j in np.flatnonzero(KIND == ROSE):
        many = 30 if SIZE[j] > .3 else 21
        for m in range(many):
            q = (m + .5) / many
            rows.append((j, q, m * 2.39996 + j, .95 * (1 - q)))
    return np.array(rows)


ROSES = rose_petals()
OF = ROSES[:, 0].astype(int)


def plan_roses(k):
    parts = []
    for i, (j, q, _, _) in enumerate(ROSES):
        size = SIZE[int(j)]
        wide = size * (.10 + .92 * q) * (1.75 - 1.02 * q ** .8)
        u, v, luck = sheet(k, size * (.74 + .82 * q), wide, lambda u: .40 + .60 * np.sin(np.pi / 2 * np.clip(u * 1.5, 0, 1)), i)
        parts.append(np.column_stack([np.full(len(u), i), u, v, luck]))
    i, u, v, luck = np.concatenate(parts).T
    lines = .6 * fibres(u, v, 13, .03, i) + .4 * cloud(u * 4 + i, v * 14 + 40)
    return i.astype("i4"), OF[i.astype(int)].astype("i4"), u, v, luck, lines, edge(u, v, .05, .055)


def roses(t, plan, stand, k):
    i, j, u, v, luck, lines, border = plan
    stand = [look(a, j) for a in stand]
    size, q, turn = SIZE[OF], ROSES[:, 1], ROSES[:, 2]
    open_ = np.clip(grown(t, OPENS[OF] + ROSES[:, 3], 2.3, .10), 0, 1.08)
    grow = size * (.62 + .38 * open_) * smooth(-.6, .9, t - OPENS[OF] + 1.6)
    far, high = look(grow * (.05 + .95 * q ** 1.05), i), look(grow * (.92 - .58 * q), i)
    lip, half = look(grow * (.05 + .15 * q), i), look(1.75 - 1.05 * q ** .8, i)
    tight, tall = look(grow * (.13 + .17 * q), i), look(grow * (.95 - .10 * q), i)
    o, out, around, seed = look(open_, i), look(q, i), look(turn, i), i * 1.7

    def shape(u, v):
        top = u * (1 - .15 * np.abs(v) ** 3 + .05 * bump(v, 0, .3))           # round shoulders, a small point in the middle
        # Open: the inner ones go up at once, the outer ones run flat first. Then the lip rolls over.
        r = far * ((1 - (1 - top) ** 3) * (1 - out) + top * out) + lip * top ** 5
        y = high * (top * (1 - out) + top * top * out) - lip * 1.10 * top ** 7
        y = y + .030 * out * np.sin(v * 5 + seed) * top ** 4 + .008 * np.sin(t * 1.7 + seed) * top * out
        # Closed: all of them wrapped round each other, together at the tip.
        rb = tight * np.sqrt(np.maximum(np.sin(np.pi * (.06 + .86 * top)), 0))
        r, y = rb + (r - rb) * o, tall * top + (y - tall * top) * o
        a = around + v * half
        return carried(np.column_stack([r * np.cos(a), y, r * np.sin(a)]), stand)
    p, n, along = surface(shape, u, v)
    n, back = facing(n)
    tone = shade(n, wrap=.10)
    deep = .16 + .30 * (1 - out) + (.84 - .30 * (1 - out)) * smooth(.25, .92, u)     # dark between the petals
    light = (.02 + tone) * (.62 + .34 * lines) * deep * look(.84 + .26 * chance(np.arange(len(q)) + 3.0), i)
    light = np.where(back, light * .72, light) + border * (.12 + .36 * tone) + .20 * rim(n) * deep
    light = light * look(FAR * np.where(SIZE < .3, 1.22, 1.0), j)
    rgb = painted(j, .10 + .58 * light)
    return letters(p, n, along, hot(rgb, light * 1.10, .22), pick("petal", light, 1.8 * (luck - .5)), .0150 * k)


# ---------------------------------------------------------------------------------------------------------------
# Lilies, their buds, and cosmos: one ring of petals on a heart.
# ---------------------------------------------------------------------------------------------------------------
def ring_petals():
    """flower, number in the ring, turn, length, width, how far it leans out, how far it bends, how late it opens"""
    rows = []
    for j in np.flatnonzero(KIND != ROSE):
        for m in range(8 if KIND[j] == COSMOS else 6):
            odd = m % 2
            if KIND[j] == COSMOS:
                rows.append((j, m, m * np.pi / 4 + j, 1.0 - .05 * odd, .40, 1.18 + .05 * odd, .42 - .12 * odd, .07 * (m * 3 % 8)))
            else:
                rows.append((j, m, m * np.pi / 3 + .45 + j, .96 - .06 * odd, .235 + .075 * odd, .62, 1.38 + .30 * odd, .13 * (m * 5 % 6)))
    return np.array(rows)


RING = ring_petals()
ON = RING[:, 0].astype(int)


def lily_width(u):
    u = np.clip(u, .0005, .9995)
    return np.sin(np.pi * u ** .86) ** .80 * .93 + .10 * (1 - u)


def cosmos_width(u):
    """Narrow at the heart, widest near the end, and cut off almost straight."""
    u = np.clip(u, .0005, .9995)
    return (.16 + .84 * np.sin(np.pi / 2 * np.minimum(u * 1.35, 1.0)) ** 1.5) * np.sqrt(1 - u ** 9)


def plan_ring(k):
    parts = []
    for i, (j, _, _, long, wide, *_) in enumerate(RING):
        size, width = SIZE[int(j)], cosmos_width if KIND[int(j)] == COSMOS else lily_width
        u, v, luck = sheet(k, long * size, wide * size, width, i + 40)
        parts.append(np.column_stack([np.full(len(u), i), u, v, luck]))
    i, u, v, luck = np.concatenate(parts).T
    j = ON[i.astype(int)]
    star = KIND[j] == COSMOS
    lines = np.where(star, .75 * fibres(u, v, 8, .02, i) + .25 * cloud(u * 5 + i, v * 9 + 9),
                     .55 * fibres(u, v, 9, .05, i) + .45 * cloud(u * 5 + 3 * i, v * 16 + 40))
    freckle = smooth(.83, .90, cloud(u * 30 + i * 9, v * 11 + 20)) * smooth(.62, .30, u) * smooth(.10, .2, u) * (np.abs(v) < .62) * ~star
    rib = np.where(star, .35 * midrib(u, v, .07), midrib(u, v, .10))
    return i.astype("i4"), j.astype("i4"), star, u, v, luck, rib, lines, edge(u, v, .085, .035), freckle


def ring(t, plan, stand, k):
    i, j, star, u, v, luck, rib, lines, border, freckle = plan
    stand = [look(a, j) for a in stand]
    shut, cup = KIND[ON] == BUD, KIND[ON] == COSMOS
    open_ = np.clip(grown(t, OPENS[ON] + RING[:, 7], 2.2), 0, 1.1) * np.where(shut, .07, 1.0)       # a bud stops early
    grow = SIZE[ON] * (.66 + .34 * np.where(shut, 1, open_)) * smooth(-1.6, .3, t - OPENS[ON] + .6)
    o, long, wide = look(open_, i), look(grow * RING[:, 3], i), look(grow * RING[:, 4], i)
    around, start, bend, odd, seed = look(RING[:, 2], i), look(RING[:, 5], i), look(RING[:, 6], i), look(RING[:, 1] % 2, i), i * 2.1
    fat, tall = look(grow * np.where(cup, .20, .155), i), look(grow * np.where(cup, .55, .95), i)

    def shape(u, v):
        r, y = arc(u, long, start, bend)
        half = np.where(star, cosmos_width(u), lily_width(u)) * wide
        y = y + half * np.where(star, -.10 * v * v + .05 * np.cos(v * 9), .42 * v * v - .05 * bump(v, 0, .20))
        y = y + .030 * long * np.sin(u * 21 + seed + v * 2) * v * v * u + .035 * long * follow(t, u, 1.5, 1.6, seed) + .030 * long * odd
        r = r + .05 * long
        c, s = np.cos(around), np.sin(around)
        # The bud: every petal bent round the same long drop, three inside and three outside.
        rb = fat * (np.sin(np.pi * np.clip(u, .0005, .9995) ** .80) ** .75 * (1 + .07 * odd + .10 * bump(v, 0, .22)) + .10 * (1 - u))
        a = around + v * 1.12 * (1 - .25 * u) + .5 * u
        x, z = rb * np.cos(a), rb * np.sin(a)
        return carried(np.column_stack([x + (r * c - half * v * s - x) * o, tall * u + (y - tall * u) * o, z + (r * s + half * v * c - z) * o]), stand)
    p, n, along = surface(shape, u, v)
    n, back = facing(n)
    tone = shade(n, wrap=.12)
    throat = smooth(.46, .06, u + .10 * np.abs(v)) * np.where(star, .0, 1.0)
    light = (.10 + tone) * (.70 + .44 * lines) * (1 - .25 * bump(np.abs(v), .20, .08)) + .36 * rib * (.35 + tone)
    light = light + .22 * throat * (.3 + .9 * lines) * o
    light = np.where(back, light * .62, light) + .26 * rim(n)
    light = light * (1 - .75 * freckle * o) + border * (.28 + .34 * tone)
    light = light * (.45 + .55 * smooth(.0, np.where(star, .45, .08), u)) * look(FAR, j)
    rgb = painted(j, .16 + .72 * light)
    rgb = blend(rgb, THROAT, np.clip(throat * (.55 + .5 * rib) * (.35 + .65 * o), 0, 1))
    rgb = blend(rgb, PALE, np.clip((.55 * border + .50 * rib * smooth(.2, .7, u) * tone * 1.4) * np.where(star, .5, 1.0), 0, 1))
    return letters(p, n, along, hot(rgb, light * 1.05, .5), pick("petal", light, 2.2 * (luck - .5)), .0150 * k)


# ---------------------------------------------------------------------------------------------------------------
# The hearts: six stamens and a pistil in the lily, a gold cushion of tiny flowers in the cosmos.
# ---------------------------------------------------------------------------------------------------------------
def plan_threads(k):
    n = int(.50 / (.0125 * k))
    strands = max(round(.016 / (.0150 * k)), 1)                               # a thread stays as thick when the letters get smaller
    hair, step, side = (a.ravel() for a in np.meshgrid(np.arange(7), np.arange(n), np.arange(strands), indexing="ij"))
    return (np.full(len(hair), 1, "i4"), hair.astype("i4"), (step + .5) / n, (side - (strands - 1) / 2) * .0125 * k,
            chance(hair + 1.0, step, side))


def threads(t, plan, stand, k):
    j, i, u, side, luck = plan
    stand = [look(a, j) for a in stand]
    ready = float(grown(t, OPENS[1] + 1.0, 1.5))
    out = ready * SIZE[1]
    around, lean = i * (np.pi / 3) + .95, np.where(i == 6, .02, .22)

    def hair(u):
        r, y = arc(u, .70 * out + .001, lean, .66 * np.where(i == 6, .3, 1.0))
        y = y + .02 + .015 * follow(t, u, 1.9, 1.2, i * 1.3)
        return carried(np.column_stack([r * np.cos(around), y, r * np.sin(around)]), stand)
    p = hair(u)
    along = unit(hair(u + .02) - p)
    end = smooth(.84, .88, u)
    p = p + np.column_stack([-along[:, 1], along[:, 0], u * 0]) * (side * (1 + 1.1 * end))[:, None]
    light = (.42 + .42 * u - .06 * end) * smooth(.1, .4, ready)
    rgb = blend(blend(THROAT, PALE, u * .6), RUST, end * (i < 6))
    signs = np.where(end > .5, codes("#"), pick("stem", light, luck - .5))
    return letters(p, np.column_stack([u * 0, u * 0, u * 0 + 1]), along, hot(rgb, light), signs, .0150 * k * (1 + .5 * end), front=.03)


def plan_hearts(k):
    parts = []
    for j in np.flatnonzero(KIND == COSMOS):
        n = int(np.pi * (.20 * SIZE[j]) ** 2 / (.0165 * k) ** 2 * 1.25) + 7
        m = np.arange(n)
        parts.append(np.column_stack([np.full(n, j), np.sqrt((m + .5) / n), m * 2.39996, chance(m, j)]))
    j, r, a, luck = np.concatenate(parts).T
    return j.astype("i4"), r, a, luck


def hearts(t, plan, stand, k):
    j, r, a, luck = plan
    stand = [look(a, j) for a in stand]
    size = look(SIZE * .20 * np.clip(grown(t, OPENS + .5, 1.4), 0, 1.1), j)
    p = carried(np.column_stack([size * r * np.cos(a), size * (.55 - .45 * r * r) + .010, size * r * np.sin(a)]), stand)
    n = unit(p - carried(np.column_stack([r * 0, size * -.55, r * 0]), stand))
    ringed = .5 + .5 * np.cos(r * 13 - .6)
    light = (.30 + .55 * shade(n)) * (.55 + .5 * ringed) * (.75 + .5 * luck) * smooth(.02, .05, size) * look(FAR, j)
    rgb = blend(GOLD, RUST, np.clip(1.15 - ringed - .3 * r, 0, 1) * .7)
    return letters(p, n, n, hot(rgb, light * 1.1, .5), look(codes("o*%&8@"), (luck * 6).astype(int)), .0165 * k, front=.02)


# ---------------------------------------------------------------------------------------------------------------
# Green: stems, big leaves with side veins, and gypsophila behind everything
# ---------------------------------------------------------------------------------------------------------------
def plan_stems(k):
    parts = []
    for j in range(len(ENDS)):
        wide = .019 if j < len(HEAD) else .006
        long = 1.0 + .62 * np.linalg.norm(BOW[j])
        rows = int(wide / (.0190 * k))
        s, v = (a.ravel() for a in np.meshgrid(np.arange(-.98, .995, .0145 * k / long), np.arange(-rows, rows + 1) / max(rows, 1), indexing="ij"))
        parts.append(np.column_stack([np.full(len(s), j), s, v, np.full(len(s), wide), chance(s * 91, v, j)]))
    j, s, v, wide, luck = np.concatenate(parts).T
    return j.astype("i4"), s, v, wide, luck


def stems(t, plan, whole, k):
    j, s, v, wide, luck = plan
    up = look(risen(t), j)
    grow = np.where(s > 0, up, float(smooth(0, .8, t)))
    p = world(line(j, s * grow, t), whole)
    along = unit(world(line(j, (s + .01) * grow, t), whole) - p)
    side = np.column_stack([along[:, 1], -along[:, 0], s * 0])
    bulge = np.sqrt(1 - .95 * v * v)
    n = unit(side * v[:, None] + np.column_stack([s * 0, s * 0, bulge]))
    p = p + side * (v * wide)[:, None] + np.column_stack([s * 0, s * 0, wide * bulge])
    knots = bump((s * 5.3 + j * .37) % 1.0, .5, .05)                          # a joint now and then
    cut = smooth(-.94, -.97, s)                                               # the fresh cut end
    light = (shade(n) * (.72 + .45 * luck) + .35 * knots + .5 * rim(n) + .5 * cut) * np.where(wide > .01, 1.0, .62)
    light = light * (.50 + .50 * np.maximum(smooth(-.02, -.30, s), smooth(.35, .9, s))) * smooth(0, .25, up)
    return letters(p, n, along, hot(on(GREEN, .14 + .72 * light), light), pick("stem", light, luck - .5), .0150 * k)


#     foot on the stems   angle  bend  long  wide  roll  when
LEAVES = [((-.05, -.30, .02), 2.80, -.62, .98, .150, .55, 1.0),
          ((.05, -.30, .02), .30, .70, .98, .150, -.55, 1.2),
          ((-.06, -.34, .26), 3.42, -.95, .70, .120, .75, 1.5),
          ((.07, -.35, .24), -.30, .95, .68, .120, -.75, 1.6),
          ((-.12, .05, .02), 2.70, -.35, 1.02, .125, .30, 1.9),
          ((.14, .10, .00), .55, .30, 1.02, .125, -.30, 2.0),
          ((-.05, .20, -.16), 1.98, -.25, .92, .100, -.25, 2.3),
          ((.08, .25, -.18), 1.42, -.25, .88, .100, .25, 2.4),
          ((.00, -.30, .34), 2.05, .60, .36, .100, .45, 1.7)]
LEAF = [np.array([row[c] for row in LEAVES], float) for c in range(7)]


def leaf_width(u):
    return np.sin(np.pi * np.clip(u, .0005, .9995) ** .78) ** .9


def plan_leaves(k):
    parts = []
    for i in range(len(LEAVES)):
        u, v, luck = sheet(k, LEAF[3][i], LEAF[4][i], leaf_width, i + 70)
        parts.append(np.column_stack([np.full(len(u), i), u, v, luck]))
    i, u, v, luck = np.concatenate(parts).T
    return i.astype("i4"), u, v, luck, veins(u, v, 7, .32), midrib(u, v, .10), edge(u, v, .11, .03), i % 3 == 1


def leaves(t, plan, whole, k):
    i, u, v, luck, side, rib, border, sage = plan
    size = np.clip(grown(t, LEAF[6], 1.7), 0, 1.1)
    foot, angle, bend = look(LEAF[0], i), look(LEAF[1], i), look(LEAF[2] * (1.6 - .6 * size), i)
    long, wide, roll = look(LEAF[3] * size, i), look(LEAF[4] * size, i), look(LEAF[5] + (1 - size), i)
    bend = bend + .10 * follow(t, u, 1.3, 1.5, i * 2.1) + .10 * gust(t, .3) * u

    def shape(u, v):
        a, b = angle + bend * u * .5, angle + bend * u
        half = leaf_width(u) * wide
        off, fold = half * v * np.cos(roll), half * (v * np.sin(roll) - .45 * np.abs(v))
        z = .16 * u * (1 - u) + fold + .012 * np.sin(u * 17 + i) * np.abs(v)
        return world(foot + np.column_stack([long * u * np.cos(a) - off * np.sin(b), long * u * np.sin(a) + off * np.cos(b), z]), whole)
    p, n, along = surface(shape, u, v)
    n, back = facing(n)
    tone = shade(n, wrap=.08)
    light = (.16 + tone) * (.80 + .16 * luck) * (1 - .62 * side) + .42 * rib * (.3 + tone) + .40 * border * (.25 + tone) + .42 * rim(n)
    light = np.where(back, light * .7, light) * (.40 + .60 * smooth(.05, .5, u))
    light = light * look(np.clip(size * 3, 0, 1) * np.clip(.95 + 1.1 * LEAF[0][:, 2], .74, 1), i)
    rgb = np.where(sage[:, None], on(SAGE, .10 + .8 * light), on(GREEN, .10 + .8 * light))
    return letters(p, n, along, hot(rgb, light), pick("leaf", light, 2 * (luck - .5)), .0150 * k)


def plan_spray(k):
    """Gypsophila. Every thin stem forks, and each fork ends in a tiny white flower of five petals."""
    rng, forks, stars = np.random.default_rng(12), [], []
    for g in range(GRASS):
        j = len(HEAD) + g
        for _ in range(19):
            s, a, long = rng.uniform(.62, 1.0), rng.uniform(.15, np.pi - .15), rng.uniform(.07, .19)
            tip = np.array([np.cos(a) * long, np.sin(a) * long, rng.uniform(-.05, .05)])
            n = max(int(long / (.0150 * k)), 2)
            w = (np.arange(n) + .5) / n
            path = w[:, None] * tip - np.column_stack([0 * w, .07 * long * np.sin(np.pi * w), 0 * w])
            forks.append(np.column_stack([np.full(n, j), np.full(n, s), path, np.tile(tip, (n, 1)), w]))
            r = rng.uniform(.020, .033)
            m = max(int(np.pi * r * r / (.0125 * k) ** 2), 5)
            far, turn = np.sqrt((np.arange(m) + .5) / m), np.arange(m) * 2.39996
            five = r * far * (.62 + .38 * np.cos(5 * turn + g))
            stars.append(np.column_stack([np.full(m, j), np.full(m, s), np.tile(tip, (m, 1)), five * np.cos(turn), five * np.sin(turn), far,
                                          np.full(m, rng.random())]))
    a, b = np.concatenate(forks), np.concatenate(stars)
    return ((a[:, 0].astype("i4"), a[:, 1], a[:, 2:5], a[:, 5:8], a[:, 8]),
            (b[:, 0].astype("i4"), b[:, 1], b[:, 2:5], b[:, 5], b[:, 6], b[:, 7], b[:, 8]))


def twigs(t, plan, whole, k):
    j, s, off, tip, w = plan
    out = look(np.clip(grown(t, STARTS + 1.5, 1.2), 0, 1.1), j)
    p = world(line(j, s * look(risen(t), j), t) + off * out[:, None], whole)
    rgb = on(SAGE, .45 + .1 * w) * (.55 * smooth(0, .4, out))[:, None]
    return letters(p, np.column_stack([w * 0, w * 0, w * 0 + 1]), unit(tip), rgb, pick("stem", .30 + .2 * w), .0135 * k, hides=False)


def blossoms(t, plan, whole, k):
    j, s, tip, x, y, far, luck = plan
    late = look(STARTS, j) + 2.4 + 2.6 * luck
    out, big = look(np.clip(grown(t, STARTS + 1.5, 1.2), 0, 1.1), j), grown(t, late, .6, .3)
    p = world(line(j, s * look(risen(t), j), t) + tip * out[:, None], whole) + np.column_stack([x * big, y * big, x * 0 + .02])
    light = (.80 - .36 * far + .10 * np.sin(t * 2.2 + luck * 40)) * smooth(0, .3, big) + .7 * bump(t, late + .35, .16)
    rgb = blend(blend(PALE, colour("#cfe4ff"), luck), GOLD, smooth(.40, .15, far) * .8)
    flat, right = np.column_stack([x * 0, x * 0, x * 0 + 1]), np.column_stack([x * 0 + 1, x * 0, x * 0])
    return letters(p, flat, right, rgb * (light * .85)[:, None], pick("petal", light), .0140 * k)


# ---------------------------------------------------------------------------------------------------------------
# The ribbon: a band round the stems, two loops, a knot and two long tails. Its weave is made of words.
# ---------------------------------------------------------------------------------------------------------------
BAND, LEFT, RIGHT, TAIL_A, TAIL_B, KNOT = range(6)
#> 4.8 1
WEAVE = codes("with*love*")
STRIPS = [(.24, .062), (.74, .066), (.74, .066), (.56, .048), (.50, .048), (.10, .040)]


def plan_ribbon(k):
    parts = []
    for i, (long, wide) in enumerate(STRIPS):
        rows, steps = max(int(wide / (.0195 * k)), 1), int(long / (.0140 * k))
        a, b = (x.ravel() for x in np.meshgrid(np.arange(steps), np.arange(-rows, rows + 1), indexing="ij"))
        parts.append(np.column_stack([np.full(len(a), i), (a + .5) / steps, b / rows, WEAVE[(a + b * 3) % len(WEAVE)], WEAVE[(-a - b * 3) % len(WEAVE)]]))
    i, u, v, sign, other = np.concatenate(parts).T
    return i.astype("i4"), u, v, sign.astype("i4"), other.astype("i4"), smooth(.70, .92, np.abs(v))


def ribbon(t, plan, whole, k):
    i, u, v, sign, other, hem = plan
    size = look(np.clip(grown(t, np.array([.9, 1.5, 1.6, 1.8, 1.9, 1.3]), .9, .25), 0, 1.2), i)
    way = np.where((i == LEFT) | (i == TAIL_A), -1.0, 1.0)
    loop, tail, knot = (i == LEFT) | (i == RIGHT), (i == TAIL_A) | (i == TAIL_B), i == KNOT
    wind = float(gust(t, .2))

    def shape(u, v):
        # The band goes round the front of the stems.
        a = (u - .5) * 3.0
        band = np.column_stack([.098 * np.sin(a) * (1 + .10 * v * v), v * .060 + .012 * np.sin(a * 2), .088 * np.cos(a) + .012 * np.sin(v * 7)])
        # A loop starts at the knot, swings out behind, and comes back in front.
        far, turn = np.sin(np.pi * np.clip(u, .0005, .9995)), np.sin(2 * np.pi * u)
        loops = np.column_stack([way * (.31 * far ** .75), .10 * far - .055 * turn + (.020 + .062 * far) * v + .02 * follow(t, far, 1.5, 1, way),
                                 .13 - .075 * turn + .02 * np.sin(v * 6 + u * 9) * far])
        # A tail hangs down, waves, and curls towards its end.
        x = way * (.03 + .20 * u ** 1.2) + .030 * np.sin(u * 7 - t * 1.7 + way) * u + .16 * wind * u * u
        curl = u * 3.4 * way + .4
        tails = np.column_stack([x + v * .046 * np.cos(curl + .5 * np.sin(t * .9 + way)), -.03 - .35 * u + .02 * v + .06 * abs(wind) * u * u,
                                 .13 + .05 * np.sin(u * 8 - t * 1.7) * u + v * .046 * np.sin(curl)])
        knots = np.column_stack([v * .040, (u - .5) * .10, .165 - .02 * v * v - .16 * (u - .5) ** 2])
        q = np.where(loop[:, None], loops, np.where(tail[:, None], tails, np.where(knot[:, None], knots, band)))
        return world(TIE + q * size[:, None], whole)
    p, n, along = surface(shape, u, v)
    n, back = facing(n)
    tone = shade(n, soft=.16)
    fold = np.where(loop, .5 + .5 * np.cos(v * 8 + u * 3), np.where(tail, .5 + .5 * np.cos(v * 4 + u * 11), .5 + .5 * np.cos(v * 9)))
    shine = bump((u * 1.7 + .12 * v - t * .16) % 1.0, .5, .07)                 # light that travels along the satin
    light = (.12 + tone) * (.74 + .32 * fold) + .24 * shine * tone + .34 * hem * (.3 + tone) + .20 * rim(n)
    light = np.where(back, light * .50, light) * smooth(.05, .5, size)
    left = along[:, 0] < 0                                                   # there the words run the other way, so they are never upside down
    along, sign = along * np.where(left, -1.0, 1.0)[:, None], np.where(left, other, sign)
    return letters(p, n, along, hot(on(SATIN, .10 + .74 * light), light, .5), sign, .0150 * k, front=.02)


# ---------------------------------------------------------------------------------------------------------------
# The gust. It takes loose petals from the flowers, turns them round and round, and lays them down as two words.
# ---------------------------------------------------------------------------------------------------------------
ROUND_O = [(.50 + .42 * np.cos(a), .50 + .50 * np.sin(a)) for a in np.linspace(.5 * np.pi, 2.5 * np.pi, 13)]
HAND = {                                                                     # how a pen writes: how wide, and its strokes
    "f": (.78, [[(.80, 1.66), (.62, 1.84), (.40, 1.70), (.32, 1.30), (.32, .6), (.32, 0)], [(.04, 1.0), (.34, 1.0), (.66, 1.02)]]),
    "o": (1.06, [ROUND_O]),
    "r": (.76, [[(.12, 1.0), (.12, .5), (.12, 0)], [(.12, .55), (.24, .84), (.44, .99), (.66, .96)]]),
    "y": (.94, [[(.06, 1.0), (.24, .55), (.42, .10)], [(.80, 1.0), (.62, .55), (.42, .02), (.24, -.42), (.02, -.56)]]),
    "u": (.98, [[(.08, 1.0), (.08, .45), (.18, .10), (.42, 0), (.66, .14), (.78, .45), (.80, 1.0)], [(.80, 1.0), (.80, .5), (.82, 0)]]),
    " ": (1.55, []),
}


def rounded(q, n=12):
    """A smooth line through these points."""
    lines = [q[:1]]
    for i in range(len(q) - 1):
        a, b, c, d = q[max(i - 1, 0)], q[i], q[i + 1], q[min(i + 2, len(q) - 1)]
        s = (np.arange(n) + 1)[:, None] / n
        lines.append(.5 * (2 * b + (c - a) * s + (2 * a - 5 * b + 4 * c - d) * s ** 2 + (3 * b - a - 3 * c + d) * s ** 3))
    return np.concatenate(lines)


def written(text, high, middle, apart):
    """Places along the pen, and which way it goes there."""
    x, places = 0, []
    for c in text:
        wide, strokes = HAND[c]
        for stroke in strokes:
            q = rounded(np.array(stroke) + [x, 0]) * high
            step = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(q, axis=0).T))])
            n = max(round(step[-1] / apart), 2)
            at = np.linspace(.3, n - .3, n) / n * step[-1]
            place, before, after = (np.column_stack([np.interp(at + d, step, q[:, i]) for i in (0, 1)]) for d in (0, -.004, .004))
            places.append(np.column_stack([place, np.arctan2(*(after - before).T[::-1])]))
        x += wide
    return np.concatenate(places) + [middle[0] - x * high / 2, middle[1], 0]


GOAL = written(WORDS, .200, (0, -1.03), .036)
LOOSE = len(GOAL)
FROM = np.array([0, 1, 4, 0, 1, 0, 4, 1, 0, 2])[np.random.default_rng(2).integers(0, 10, LOOSE)]    # which flower each one leaves
WILD = np.random.default_rng(3).random((LOOSE, 5)).T


def plan_loose(k):
    u, v, luck = sheet(k, .066, .0235, lambda u: np.sin(np.pi * np.clip(u, 0, 1) ** .7) ** .7, 5, close=.80)
    i = np.repeat(np.arange(LOOSE), len(u))
    return i.astype("i4"), FROM[i].astype("i4"), np.tile(u, LOOSE), np.tile(v, LOOSE), np.tile(luck, LOOSE)


def flight(t, heads):
    """Where every loose petal is, how it is turned, how much of it there is, and its flash when it lands."""
    a, b, c, d, e = WILD
    now = (t - GUST) % ROUND
    along = (GOAL[:, 0] - GOAL[:, 0].min()) / np.ptp(GOAL[:, 0])
    late, long = .55 * a + 1.05 * along, 1.9 + .5 * b                         # they come down from left to right
    s = np.clip((now - late) / long, 0, 1)
    k, air, angle = s * s * (3 - 2 * s), np.sin(np.pi * s), c * 6.283
    start = heads[FROM] + (SIZE[FROM] * .7)[:, None] * np.column_stack([np.cos(angle), np.sin(angle), 0 * angle + .3])
    goal = np.column_stack([GOAL[:, :2], .34 + .03 * d])
    swirl = angle + s * 7.5
    p = start + (goal - start) * k[:, None]
    p += np.column_stack([(.34 + .4 * e) * air + .20 * air * np.cos(swirl), .34 * air + .16 * air * np.sin(swirl), .5 * air * d])
    p[:, 0] += .05 * np.sin(s * 14 + angle) * (1 - s)                         # the last bit they swing down, like a leaf
    gone = np.clip((now - 6.75 - .7 * along - .3 * b) / 1.7, 0, 1)            # the next gust sweeps the words away
    p += np.column_stack([1.9 * gone ** 1.6, .55 * gone * a + .10 * np.sin(gone * 9 + angle) * gone, gone * .3])
    spin = (1 - k) * 9 + gone * 8
    turns = np.column_stack([.45 * (d - .5) + spin * (a - .3), .35 * (e - .5) + spin * (b - .6), GOAL[:, 2] + (b - .5) * .75 + spin * .5 * (c - .5)])
    return p, turns, smooth(0, .05, s) * smooth(1, .7, gone), np.exp(-((now - late - long) / .18) ** 2)


def loose(t, plan, heads, k):
    i, j, u, v, luck = plan
    p, turns, there, flash = (look(a, i) for a in flight(t, heads))

    def shape(u, v):
        half = .0235 * np.sin(np.pi * np.clip(u, .0005, .9995) ** .7) ** .7
        q = np.column_stack([(u - .5) * .066, half * v, .010 * v * v + .048 * (u - .5) ** 2]) * (.3 + .7 * there)[:, None]
        return p + turned(q, (0, turns[:, 0]), (1, turns[:, 1]), (2, turns[:, 2]))
    at, n, along = surface(shape, u, v, .03)
    n, _ = facing(n)
    light = (.10 + .80 * shade(n, wrap=.2)) * (.80 + .25 * luck) + .16 * bump(v, 0, .3) + .16 * u - .04
    light = light * there + .42 * flash
    return letters(at, n, along, hot(painted(j, .24 + .60 * light), light, .5), pick("petal", light + .15, luck - .5), .0135 * k, front=.4, hides=there > .6)


# ---------------------------------------------------------------------------------------------------------------
# Pollen: a few points of gold that rise from the open flowers, and sparkles that come and go
# ---------------------------------------------------------------------------------------------------------------
DUST = np.random.default_rng(8).random((64, 6)).T


def pollen(t, k):
    a, b, c, d, e, f = DUST
    up = (a + t * (.030 + .03 * b)) % 1.0
    x = (c - .5) * 2.3 + .10 * np.sin(t * .5 + d * 6.3) + .10 * gust(t, c)
    light = np.sin(np.pi * up) * (.5 + .5 * np.sin(t * (1.2 + 2 * e) + f * 6.3)) ** 3 * smooth(3.0, 6.5, t) * np.where(f > .8, 1.0, .55)
    rgb = blend(np.broadcast_to(GOLD, (64, 3)), PALE, (e > .55) * .9)
    signs = np.where(f > .8, codes("+"), np.where(f > .4, codes("*"), codes(".")))
    return Loose(np.column_stack([x, -.62 + 1.85 * up, x * 0]), .020 * max(k, .6), rgb * light[:, None], signs, np.tile([1.0, 0, 0], (64, 1)), 100)


# ---------------------------------------------------------------------------------------------------------------
# Putting it together, 60 times a second
# ---------------------------------------------------------------------------------------------------------------
@kept
def plan(k):
    """Everything that only depends on the size of the letters. Worked out once for each size."""
    return on_card({"roses": plan_roses(k), "ring": plan_ring(k), "threads": plan_threads(k), "hearts": plan_hearts(k),
                    "stems": plan_stems(k), "leaves": plan_leaves(k), "spray": plan_spray(k), "ribbon": plan_ribbon(k), "loose": plan_loose(k)})


def draw(t, mouse, k):
    p, t, mouse = plan(k), float(t), touch(mouse)
    many = np.arange(len(HEAD))
    heads = line(many, risen(t)[many], t)
    whole, stand = stands(t, mouse, heads)
    layers = [stems(t, p["stems"], whole, k), leaves(t, p["leaves"], whole, k), ribbon(t, p["ribbon"], whole, k),
              twigs(t, p["spray"][0], whole, k), blossoms(t, p["spray"][1], whole, k),
              roses(t, p["roses"], stand, k), ring(t, p["ring"], stand, k), threads(t, p["threads"], stand, k), hearts(t, p["hearts"], stand, k)]
    if t >= GUST:
        layers.append(loose(t, p["loose"], heads, k))
    return Stack([*layers, pollen(t, k), *shed(mouse, heads, k)], step=.0165 * k)


#> 6.3
scene = Scene(seconds=SECONDS, background="black", letters=70)
bouquet = scene.add(Letters(draw=draw, plan=plan))
scene.mouse.follow(bouquet)
scene.camera.place(at=(0, 0, 7), look=(0, 0, 0), zoom=20.25)
scene.ending("scatter", over=1.1)
scene.play()
