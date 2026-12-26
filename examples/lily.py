"""A red spider lily over black water, whose reflection is another flower, written out letter by letter.

The lily opens. Drops of light fall from its threads, go through the water, and wake a blue lotus on the other side. Then the
two worlds turn over: the lotus stands in the air and the lily is the reflection. Live they keep changing places.

x runs right, y up, z towards you. The water is y = 0. Each flower is built standing up in a world of its own; the world of
the lotus hangs upside down under the other one, and one turn moves both.
"""
import numpy as np

from asciimuse import Letters, Loose, Scene, Stack, look, on_card
from asciimuse.craft import (
    DEPTH,
    arc,
    blend,
    bump,
    carried,
    chance,
    cloud,
    codes,
    colour,
    cross,
    edge,
    facing,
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
    seen,
    shade,
    sheet,
    smooth,
    sparks,
    standing,
    surface,
    touch,
    turned,
    unit,
)

SECONDS = 16
SWAP, TURN, ROUND = 10.2, 2.9, 14.0                                          # the first turn, how long it takes, and how often
RAIN = SWAP - 5.2                                                            # the drops fall before every turn
WORDS = codes("we*will*meet*again*on*the*other*shore*")
TILT = .21                                                                   # we look down on the water a little

RED = ladder(colour("#1a0002"), colour("#8f0408"), colour("#ff2414"), colour("#ffb27a"))
BLUE = ladder(colour("#040a30"), colour("#1b3fc4"), colour("#4fa2ff"), colour("#e6f6ff"))
GREEN = ladder(colour("#02140a"), colour("#0c5a2c"), colour("#3ddc6a"), colour("#d4ffd0"))
TEAL = ladder(colour("#021018"), colour("#0a4a6a"), colour("#2fa8c8"), colour("#d0faff"))
GOLD, EMBER, ICE, PALE = colour("#ffc23a"), colour("#ff6a14"), colour("#d6ecff"), colour("#fff4d8")
SEA, WARM = colour("#2a6cff"), colour("#ff3a22")

# ---------------------------------------------------------------------------------------------------------------
# The arrangement: how high each flower stands, and when it opens
# ---------------------------------------------------------------------------------------------------------------
HIGH = np.array([.47, .60])                                                  # the lily above, the lotus below
OPENS = np.array([1.9, 6.4])
#> 0.2 1
FLORETS, PETALS, THREADS = 7, 6, 6                                           # a spider lily is seven small flowers on one stem
AROUND = np.arange(FLORETS) * 2 * np.pi / FLORETS + .28
DOWN = np.array([1.34, 1.10, 1.28, 1.04, 1.38, 1.12, 1.24])                    # how far each leans out from the stem
FIRST = OPENS[0] + .26 * np.array([0, 3, 5, 1, 4, 6, 2])                     # they open one after the other, all round


def turns(t):
    """How many times the two worlds have changed places. Between two whole numbers they are turning."""
    if t < SWAP:
        return 0.0
    n, now = divmod(t - SWAP, ROUND)
    return n + float(smooth(0, 1, smooth(0, 1, now / TURN) * .6 + .4 * min(now / TURN, 1)))


def worlds(t, mouse):
    """How the world of the lily and the world of the lotus stand, and how much each is in the air, from 0 to 1."""
    lean = (1, .20 * np.sin(t * .37) + .34 * mouse[0] + .35 * mouse.wind)
    over = (0, TILT - .10 * mouse[1] + np.pi * turns(t))
    air = .5 + .5 * np.cos(np.pi * turns(t))
    return [(lean, over), ((0, np.pi), lean, over)], (air, 1 - air)


def wet(p, air, t):
    """Under water nothing is quite still."""
    x = p[:, 0] + (1 - air) * .016 * np.sin(p[:, 1] * 13 + t * 2.0)
    return np.column_stack([x, p[:, 1], p[:, 2]])


def placed(places, own, way):
    """Things that first turn on their own place, and then with their world."""
    return standing(turned(places, *way), *own, *way)


#> 4 3
def rushing(t):
    """How fast the world turns. Long things stay behind."""
    return (turns(t + .02) - turns(t - .02)) / .04


#> 1.6 3
def awake(t):
    """The lotus is only a dim shape until the light has reached it."""
    return float(smooth(OPENS[1] - .4, OPENS[1] + 1.6, t))


# ---------------------------------------------------------------------------------------------------------------
# The stems, and the seven short ones that carry the small flowers
# ---------------------------------------------------------------------------------------------------------------
def risen(t):
    return np.array([float(grown(t, .2, 2.2, .04)), float(grown(t, .7, 2.6, .04))])


def top(j, t):
    """Where the stem ends. It sways, and the reflection a moment later."""
    a = t - .35 * j
    return np.array([.035 * (gust(a, .3) + .4 * np.sin(a * .9)), HIGH[j] * risen(t)[j], .02 * np.sin(a * .7 + 1)])


moment = {}


def florets(t):
    """For each small flower: where it begins, how it leans, and how far open it is. Many parts ask, so it is worked out once."""
    if t not in moment:
        moment.clear()
        moment[t] = spread(t)
    return moment[t]


def spread(t):
    open_ = np.clip(grown(t, FIRST, 1.9, .14), 0, 1.10)
    down = .16 + (DOWN - .16) * open_ + .03 * np.sin(t * .8 + AROUND * 2)
    way = np.column_stack([np.sin(down) * np.cos(AROUND), np.cos(down), -np.sin(down) * np.sin(AROUND)])
    return top(0, t) + way * (.030 + .105 * open_)[:, None], down, way, open_


def plan_stems(k):
    parts = []
    for j, (long, wide) in enumerate([(.60, .021), (.70, .021), *[(.11, .013)] * FLORETS]):
        rows = max(round(wide / (.0130 * k)), 1)
        s, v = (a.ravel() for a in np.meshgrid(np.arange(.004, 1, .0145 * k / long), np.arange(-rows, rows + 1) / rows, indexing="ij"))
        parts.append(np.column_stack([np.full(len(s), j), s, v, np.full(len(s), wide), chance(s * 91, v, j)]))
    j, s, v, wide, luck = np.concatenate(parts).T
    return j.astype("i4"), s, v, wide, luck


def stems(t, plan, ways, air, k):
    j, s, v, wide, luck = plan
    tops, (heads, *_) = [top(0, t), top(1, t)], florets(t)
    foot = np.array([[0, 0, 0], [0, 0, 0], *[tops[0]] * FLORETS])
    ends = np.array([*tops, *heads])
    stand = [look(np.array([a, b, *[a] * FLORETS]), j) for a, b in zip(*[[x[0] for x in standing(np.zeros((1, 3)), *w)] for w in ways], strict=True)]
    a, b = look(foot, j), look(ends, j)

    def line(s):
        q = a + (b - a) * s[:, None]
        return carried(np.column_stack([q[:, 0] - .02 * np.sin(np.pi * s) * (j < 2), q[:, 1], q[:, 2]]), stand)
    p = line(s)
    along = unit(line(s + .01) - p)
    side, round_ = unit(np.column_stack([along[:, 1], -along[:, 0], s * 0])), np.sqrt(1 - .95 * v * v)
    n = unit(side * v[:, None] + np.column_stack([s * 0, s * 0, round_]))
    p = p + side * (v * wide)[:, None] + np.column_stack([s * 0, s * 0, wide * round_])
    up = look(np.array([air[0], air[1], *[air[0]] * FLORETS]), j)
    ridge = .5 + .5 * np.cos(v * 9 + s * 5)
    sap = bump((s * .8 - t * .20) % 1.0, .5, .05) * (j < 2)
    light = (shade(n) * (.70 + .30 * ridge + .22 * luck) + .45 * rim(n) + .28 * sap) * (.50 + .50 * smooth(0, .3, s)) * (.55 + .45 * up)
    light = light * np.where(j == 1, .45 + .55 * awake(t), 1.0) * smooth(0, .3, look(np.append(risen(t), florets(t)[3] * 3 + .2 * (t > 1)), j))
    rgb = np.where((j == 1)[:, None], on(TEAL, .12 + .72 * light), on(GREEN, .12 + .72 * light))
    rgb = np.where((j > 1)[:, None], blend(rgb, on(RED, .2 + .5 * light), .6 * s), rgb)
    return letters(wet(p, up, t), n, along, hot(rgb, light), pick("stem", light, luck - .5), .0150 * k)


# ---------------------------------------------------------------------------------------------------------------
# The lily's petals: narrow ribbons with a crinkled edge. They roll back until they almost touch the stem.
# ---------------------------------------------------------------------------------------------------------------
RIBBON = np.array([(f, m * np.pi / 3 + .3 * f, chance(m + 1.0, f)) for f in range(FLORETS) for m in range(PETALS)])
OF, ANGLE, LUCK = RIBBON[:, 0].astype(int), RIBBON[:, 1], RIBBON[:, 2]
LONG, BROAD = .38 + .08 * LUCK, .043


def ribbon_width(u):
    u = np.clip(u, .0005, .9995)
    return (.34 + .66 * np.sin(np.pi / 2 * np.minimum(u * 1.7, 1.0))) * np.sqrt(1 - u ** 4)


def plan_ribbons(k):
    parts = []
    for i in range(len(RIBBON)):
        u, v, luck = sheet(k, LONG[i], BROAD * 1.1, ribbon_width, i, close=.90)
        parts.append(np.column_stack([np.full(len(u), i), u, v, luck]))
    i, u, v, luck = np.concatenate(parts).T
    return i.astype("i4"), u, v, luck, .75 * fibres(u, v, 3, .05, i) + .25 * cloud(u * 5 + i, v * 3 + 20), midrib(u, v, .22), edge(u, v, .22, .05)


def ribbons(t, plan, way, air, k):
    i, u, v, luck, lines, rib, border = plan
    heads, down, _, open_ = florets(t)
    stand = [look(a, look(OF, i)) for a in placed(heads, [(2, -down), (1, AROUND)], way)]
    o = np.clip(open_[OF] * 1.12 - .12 * LUCK, 0, 1.1)
    size = look((.42 + .58 * np.clip(o, 0, 1)) * smooth(.9, 2.1, t), i)
    start = look(.05 + .72 * o, i)
    curl = look(.10 + (1.30 + .55 * LUCK) * o + .06 * np.sin(t * 1.0 + LUCK * 6), i)
    long, wide, a, out = look(LONG, i) * size, BROAD * size, look(ANGLE, i), look(np.clip(o, 0, 1), i)
    c, s = np.cos(a), np.sin(a)

    def shape(u, v):
        r, y = arc(u, long, start, curl)
        half = ribbon_width(u) * wide
        crinkle = .009 * np.sin(u * 19 + i * 2.1) * v * out                   # the edge waves up and down
        y = y + crinkle + half * .45 * v * v
        r = r + .012
        return carried(np.column_stack([r * c - half * v * s, y, r * s + half * v * c]), stand)
    p, n, along = surface(shape, u, v)
    n, back = facing(n)
    tone = shade(n, wrap=.36)
    deep = .30 + .70 * smooth(.02, .40, u)
    light = (.13 + .84 * tone) * (.78 + .22 * lines) * deep * look(.64 + .40 * LUCK, i)
    light = np.where(back, light * .80, light) + .14 * rib * tone * deep + .30 * border * (.15 + tone) * deep + .20 * rim(n) * deep
    light = light * (.60 + .40 * air)
    rgb = on(RED, .20 + .48 * light)
    rgb = blend(rgb, GOLD, np.clip(.40 * smooth(.88, 1.0, u) * border + .22 * rib * smooth(.5, 0, u), 0, 1))
    return letters(wet(p, air, t), n, along, hot(rgb, light * 1.02, .15), pick("petal", light + .08, 1.6 * (luck - .5)), .0150 * k)


# ---------------------------------------------------------------------------------------------------------------
# The threads: six from every small flower, written with words. They sweep out like the ribs of a bowl, gold at the end.
# ---------------------------------------------------------------------------------------------------------------
MANY = FLORETS * THREADS
FROM = np.repeat(np.arange(FLORETS), THREADS)
FAN = np.tile((np.arange(THREADS) - 2.5) / 2.5, FLORETS) + .16 * (chance(np.arange(MANY), 3) - .5)
REACH = .66 + .20 * chance(np.arange(MANY), 5)
RISE = .15 + .24 * chance(np.arange(MANY), 9)


def threads_at(i, s, t):
    """A place on thread i, s from 0 at the flower to 1 at the tip, in the world of the lily."""
    heads, _, way, open_ = florets(t)
    side = unit(cross(way, np.tile([0.0, 1.0, 0.0], (FLORETS, 1))))
    o = look(open_[FROM], i)
    o = smooth(0, 1, o * 1.5 - .5 * s)                                        # the tips are the last to let go
    out = look(REACH, i) * s * (1 - .10 * s) * o
    fan = look(FAN, i) * (.07 * s + .30 * s ** 1.4) * o
    up = look(RISE, i) * s ** 2.3 * o * 1.15 + (1 - o) * s * .24 * smooth(.9, 2.1, t)
    sway = .030 * follow(t, s, 1.3, 1.4, i * .9) + .05 * gust(t, .5) * s * s
    late = -.16 * rushing(t) * s * s                                          # they trail behind when the world turns
    a, b = look((way * [1.12, .42, 1.12])[FROM], i), look(side[FROM], i)
    p = look(heads[FROM], i) + a * out[:, None] + b * fan[:, None]
    return np.column_stack([p[:, 0] + sway, p[:, 1] + up, p[:, 2] + late])


def plan_threads(k):
    step = .0200 * max(k, .55)
    i, s = (a.ravel() for a in np.meshgrid(np.arange(MANY), np.arange(.03, .975, step / .92), indexing="ij"))
    c = np.rint((s - .03) / (step / .92)).astype(int)
    root, tip = (seen(turned(threads_at(np.arange(MANY), np.full(MANY, d), 9.0), (0, TILT)))[0][:, 0] for d in (.3, 1.0))
    left = tip < root                                                         # these run to the left on the screen
    c = np.where(left[i], c.max() - c, c)                                     # so that you can read them from left to right
    return i, s, WORDS[(c + i * 7) % len(WORDS)], np.where(left[i], -1.0, 1.0), step


def threads(t, plan, way, air, k):
    i, s, signs, sense, step = plan
    whole = [x[0] for x in standing(np.zeros((1, 3)), *way)]
    p, q = (wet(carried(threads_at(i, s + d, t), whole), air, t) for d in (0, .01))
    ready = look(smooth(.02, .5, florets(t)[3])[FROM], i)
    pulse = bump((t * .42 + i * .137) % 1.7, s, .07)                          # light runs out along the threads
    light = (.50 + .30 * smooth(0, .7, s) + .55 * pulse) * ready * (.48 + .52 * air) * look(.80 + .30 * chance(np.arange(MANY), 7), i)
    rgb = blend(on(RED, .50 + .22 * s + .15 * pulse), GOLD, np.clip(smooth(.72, 1.0, s) * .85 + .4 * pulse, 0, 1))
    (xy, near), (end, _) = seen(p), seen(q)
    return Loose(xy, step * .98 * near, hot(rgb, light * 1.15, .3), signs, (end - xy) * sense[:, None], p[:, 2] * DEPTH + 4040, light > .2, 14)


def anthers(t, way, air, k):
    """The pollen at the end of each thread: a short bar that lies across it and rocks."""
    i, m = (a.ravel() for a in np.meshgrid(np.arange(MANY), np.arange(-1, 2), indexing="ij"))
    whole = [x[0] for x in standing(np.zeros((1, 3)), *way)]
    p, q = (wet(carried(threads_at(i, np.full(len(i), d), t), whole), air, t) for d in (.985, 1.0))
    (xy, near), (end, _) = seen(p), seen(q)
    a = np.arctan2(end[:, 1] - xy[:, 1], end[:, 0] - xy[:, 0]) + 1.35 + .35 * np.sin(t * 1.6 + i)
    along = np.column_stack([np.cos(a), np.sin(a)])
    size = .0225 * max(k, .62)
    ready = smooth(.3, .8, florets(t)[3])[FROM][i]
    light = ready * (.74 + .26 * np.sin(t * 2.1 + i * 1.7)) * (.5 + .5 * air) * np.where(m == 0, 1.15, .85)
    return Loose(xy + along * (m * size * .62)[:, None], size * near, hot(np.tile(blend(GOLD, PALE, .25), (len(i), 1)), light * 1.15, .6),
                 np.where(m == 0, codes("@"), codes("o")), np.column_stack([along, light * 0]), p[:, 2] * DEPTH + 4100, light > .5, 14)


# ---------------------------------------------------------------------------------------------------------------
# The lotus: broad petals in a cup, each with fine veins and a pointed tip, round a gold heart
# ---------------------------------------------------------------------------------------------------------------
LEAVES = 27
OUT = .10 + .90 * (np.arange(LEAVES) + .5) / LEAVES                          # 0 at the heart, 1 outside
SPUN, FATE = np.arange(LEAVES) * 2.39996, chance(np.arange(LEAVES), 21)
TALL, FULL = .27 + .22 * OUT ** .8, .070 + .055 * OUT


def lotus_width(u):
    """A boat: narrow foot, widest above the middle, then a tip that is drawn out."""
    u = np.clip(u, .0005, .9995)
    return (.30 + .70 * np.sin(np.pi / 2 * np.minimum(u * 1.75, 1.0))) * np.maximum(1 - np.maximum(u - .45, 0) ** 1.6 * 2.55, .02) ** .9


def plan_lotus(k):
    parts = []
    for i in range(LEAVES):
        u, v, luck = sheet(k, TALL[i], FULL[i] * 1.15, lotus_width, i + 60, close=.94)
        parts.append(np.column_stack([np.full(len(u), i), u, v, luck]))
    i, u, v, luck = np.concatenate(parts).T
    lines = .7 * fibres(u, v * (1.15 - .4 * u), 7, .03, i) + .3 * cloud(u * 7 + i, v * 6 + 20)
    return i.astype("i4"), u, v, luck, lines, midrib(u, v, .10), edge(u, v, .13, .05)


def lotus_open(t):
    """The outer petals first. Later it breathes."""
    return np.clip(grown(t, OPENS[1] + 1.7 * (1 - OUT) + .2 * FATE, 1.9, .12), 0, 1.10)


def lotus_stand(t, way):
    return [x[0] for x in placed(top(1, t)[None], [(0, .06 * np.sin(t * .7)), (2, .05 * np.sin(t * .6 + 2) + .06 * gust(t, .4))], way)]


def lotus(t, plan, way, air, k):
    i, u, v, luck, lines, rib, border = plan
    stand = lotus_stand(t, way)
    o = lotus_open(t)
    late = .10 * abs(rushing(t))
    size = (.46 + .54 * np.clip(o, 0, 1)) * float(smooth(1.6, 3.2, t))
    start = look(.10 * OUT * (1 - o) + (.24 + .98 * OUT ** 1.15 + .03 * np.sin(t * .9 - OUT * 3)) * o + late * OUT, i)
    curl = look(-.15 * (1 - o) + (-.55 + .35 * OUT) * o, i)
    long, wide = look(TALL * size, i), look(FULL * (.55 + .45 * np.clip(o, 0, 1)) * size, i)
    a, foot, out = look(SPUN, i), look((.018 + .055 * OUT) * size, i), look(OUT, i)
    c, s = np.cos(a), np.sin(a)

    def shape(u, v):
        r, y = arc(u, long, start, curl)
        half = lotus_width(u) * wide
        y, r = y + half * .30 * v * v, r + foot - half * .34 * v * v          # each petal is a shallow boat
        return carried(np.column_stack([r * c - half * v * s, y, r * s + half * v * c]), stand)
    p, n, along = surface(shape, u, v)
    n, back = facing(n)
    tone = shade(n, wrap=.26)
    deep = .22 + .78 * smooth(.05, .62, u + .22 * (1 - out))
    light = (.03 + tone) * (.60 + .40 * lines) * deep * look(.80 + .34 * FATE, i)
    light = np.where(back, light * .80, light) + .16 * rib * tone * deep + .32 * border * smooth(.2, .7, u) * (.25 + tone) + .24 * rim(n) * deep
    glow = smooth(.55, .0, u) * smooth(.9, .2, out) * awake(t)                # the heart shines into the cup
    light = (light + .22 * glow) * (.16 + .84 * awake(t)) * (.72 + .28 * air)
    tip = smooth(.68, 1.0, u)
    rgb = blend(on(BLUE, .16 + .62 * light), ICE, np.clip(.45 * tip * border + .20 * tip, 0, 1))
    rgb = blend(rgb, GOLD, .55 * glow)
    return letters(wet(p, air, t), n, along, hot(rgb, light * 1.12, .3), pick("petal", light + .04, 1.7 * (luck - .5)), .0150 * k)


def plan_heart(k):
    n = int(np.pi * .062 ** 2 / (.0125 * k) ** 2) + 7
    m = np.arange(n)
    pod = np.column_stack([np.sqrt((m + .5) / n) * .062, np.full(n, .115), m * 2.39996, np.zeros(n)])
    ring, step = (a.ravel() for a in np.meshgrid(np.arange(38), np.arange(0, 1, .0150 * max(k, .5) / .12), indexing="ij"))
    fine = np.column_stack([.058 + .075 * step, .03 + .125 * step + .03 * chance(ring, 2), ring * 2 * np.pi / 38, .2 + .8 * step])
    return np.concatenate([pod, fine]).T


def heart(t, plan, way, air, k):
    """The seed pod, and the ring of gold stamens round it."""
    r, y, a, s = plan
    stand = lotus_stand(t, way)
    ready = float(np.clip(grown(t, OPENS[1] + 1.5, 1.6), 0, 1.1))
    r = r * (.4 + .6 * ready) + .006 * np.sin(t * 1.4 + a * 3) * s
    p = wet(carried(np.column_stack([r * np.cos(a), y * ready, r * np.sin(a)]), stand), air, t)
    light = (np.where(s > 0, .35 + .75 * s, .62 + .30 * np.cos(r * 160)) + .12 * np.sin(t * 2 + a * 5)) * ready * (.6 + .4 * air)
    rgb = blend(np.broadcast_to(GOLD, (len(r), 3)), PALE, np.clip(np.where(s > .8, .7, .15), 0, 1))
    up = np.tile([0.0, 0.0, 1.0], (len(r), 1))
    return letters(p, up, np.column_stack([np.cos(a), np.sin(a), r * 0]), hot(rgb, light, .5), np.where(s == 0, codes("8"), np.where(s > .85, codes("o"), codes(":"))), .0150 * k, front=.02)


# ---------------------------------------------------------------------------------------------------------------
# The drops of light. They fall from the flower in the air, go through the water, and gather in the other one.
# ---------------------------------------------------------------------------------------------------------------
DROPS = 20
LET_GO = np.sort(chance(np.arange(DROPS), 31)) * 2.9
CARRY = (np.arange(DROPS) * 11) % MANY                                       # the thread each one hangs on
FALL, SINK, TAIL = .85, .95, 7


def rain(t):
    """Which rain it is, and how long ago each of its drops let go."""
    n = int(max(np.floor((t - RAIN) / ROUND), 0))
    return n, t - RAIN - n * ROUND - LET_GO


def begin(n, t):
    """Where the drops hang: on the threads of the lily, or on the petals of the lotus, in the world of that flower."""
    if n % 2 == 0:
        return threads_at(CARRY, np.ones(DROPS), RAIN + n * ROUND)
    a = np.arange(DROPS) * 2.39996
    return np.column_stack([.44 * np.cos(a), np.full(DROPS, HIGH[1] + .10), .44 * np.sin(a)])


def drops(t, ways, k):
    n, age = rain(t)
    m, i = (a.ravel() for a in np.meshgrid(np.arange(TAIL), np.arange(DROPS), indexing="ij"))
    now, start = age[i] - m * .032, begin(n, t)[i]
    a, b = np.clip(now / FALL, 0, 1), np.clip((now - FALL) / SINK, 0, 1)
    under = HIGH[1 - n % 2]
    y = np.where(now < FALL, start[:, 1] * (1 - a * a), -under * (1 - (1 - b) ** 2))
    pull = 1 - .92 * b * b
    p = carried(np.column_stack([start[:, 0] * pull, y, start[:, 2] * pull]), [x[0] for x in standing(np.zeros((1, 3)), *ways[n % 2])])
    light = (now > 0) * (1 - m / TAIL) ** 1.5 * smooth(1.0, .85, b) * 1.1
    here, there = (GOLD, ICE) if n % 2 == 0 else (ICE, GOLD)
    rgb = np.where((now < FALL)[:, None], here, there)
    xy, near = seen(p)
    return Loose(xy, np.where(m == 0, .026, .017) * max(k, .6) * near, hot(rgb, light, .5), np.where(m == 0, codes("o"), codes(":")),
                 np.tile([1.0, 0, 0], (len(m), 1)), p[:, 2] * DEPTH + 4060)


# ---------------------------------------------------------------------------------------------------------------
# The water: slow rings from the stem, a ring for every drop, and a circle of words
# ---------------------------------------------------------------------------------------------------------------
def plan_water(k):
    size = .0225 * max(k, .55)
    r = np.arange(.05, 1.30, size * .95)
    many = np.maximum((2 * np.pi * r / size).astype(int), 5)
    r = np.repeat(r, many)
    a = np.concatenate([np.arange(n) / n * 2 * np.pi for n in many])
    x, z = r * np.cos(a), r * np.sin(a)
    return x, z, r, np.sign(np.sin(a) + 1e-9) * np.sin(a), np.where(np.sin(a) > 0, -1.0, 1.0) * np.cos(a), cloud(x * 3 + 9, z * 3 + 9), chance(x * 71, z * 53), size


def touched(x, y, whole):
    """The place on the water that lies behind this place in the picture."""
    whole = np.array(whole)
    eye, way = np.array([0, 0, 7.0]) @ whole.T, np.array([x, y, -7.0]) @ whole.T
    s = eye[1] / -way[1] if abs(way[1]) > .2 else 1.0
    p = eye + way * np.clip(s, .7, 1.3)
    return float(np.clip(p[0], -1.1, 1.1)), float(np.clip(p[2], -1.1, 1.1))


def water(t, plan, way, air, k, mouse):
    x, z, r, tx, tz, patch, luck, size = plan
    whole = [q[0] for q in standing(np.zeros((1, 3)), *way)]
    slow = smooth(.62, 1.0, np.sin(r * 24 - t * 2.2 + 1.2 * patch)) * smooth(1.28, .5, r) * smooth(0, .35, t * .5 - r)
    light = slow * (.10 + .30 * patch)
    n, age = rain(t)
    hit, age = begin(n, t), age - FALL
    for d in range(DROPS):
        if 0 < age[d] < 1.5:
            far = np.sqrt((x - hit[d, 0]) ** 2 + (z - hit[d, 2]) ** 2)
            light = light + bump(far, .02 + .24 * age[d], .020) * (1 - age[d] / 1.5) * .95
    if t > SWAP:
        now = (t - SWAP) % ROUND
        for start in (0.0, TURN * .86):                                       # one great ring as the worlds let go, and one as they land
            light = light + bump(r, (now - start) * .85, .055) * float(smooth(1.7, .4, now - start)) * (now > start) * (.45 + .55 * patch)
    for age, *at in mouse.strikes:                                            # and a ring from where you touch it
        wx, wz = touched(*at, whole)
        far = np.sqrt((x - wx) ** 2 + (z - wz) ** 2)
        light = light + (bump(far, .05 + .62 * age, .035) + .5 * bump(far, .62 * age - .09, .03)) * float(smooth(2.0, .2, age) * (age < 8))
    side = .5 + .5 * np.sin(np.arctan2(z, x) * 2 + r * 4 + t * .3)
    rgb = blend(np.broadcast_to(SEA, (len(r), 3)), WARM, .75 * side * smooth(1.0, .1, r))
    p = carried(np.column_stack([x, .008 * np.sin(r * 24 - t * 2.2), z]), whole)
    q = carried(np.column_stack([x + tx * .01, x * 0, z + tz * .01]), whole)
    (xy, near), (end, _) = seen(p), seen(q)
    return Loose(xy, size * near, rgb * np.clip(light, 0, 1.2)[:, None], pick(" .-~~=", np.clip(light * 1.4, 0, 1), luck - .5), end - xy, p[:, 2] * DEPTH + 3990)


def plan_words(k):
    """Two half circles, and both are read from left to right."""
    parts, size = [], .034 * max(k, .75)
    for r in (.93, 1.08):
        a = np.arange(.06, np.pi - .06, size / r)
        text = WORDS[np.arange(len(a)) % len(WORDS)]
        for sign in (1, -1):
            parts.append(np.column_stack([-r * np.cos(a), sign * r * np.sin(a), np.sin(a), sign * np.cos(a), text, a / np.pi, np.full(len(a), r)]))
    x, z, tx, tz, text, along, r = np.concatenate(parts).T
    return x, z, tx, tz, text.astype(int), along, r, size


def words(t, plan, way, air):
    x, z, tx, tz, signs, along, r, size = plan
    whole = [q[0] for q in standing(np.zeros((1, 3)), *way)]
    front = (t - 7.4 - (r > 1) * .5) / 2.0
    light = smooth(along - .01, along + .04, front) * (.42 + .30 * bump((t * .22 + (r > 1) * .4) % 1.4, along, .10) + .20 * abs(rushing(t))) + .8 * bump(front, along + .02, .03)
    light = light * smooth(0, .07, along) * smooth(1, .93, along)
    rgb = blend(np.broadcast_to(blend(SEA, ICE, .45), (len(x), 3)), GOLD, np.clip(bump((t * .22 + (r > 1) * .4) % 1.4, along, .10), 0, 1))
    p, q = carried(np.column_stack([x, x * 0, z]), whole), carried(np.column_stack([x + tx * .01, x * 0, z + tz * .01]), whole)
    (xy, near), (end, _) = seen(p), seen(q)
    return Loose(xy, size * near, rgb * light[:, None], signs, end - xy, p[:, 2] * DEPTH + 3995)


# ---------------------------------------------------------------------------------------------------------------
# The other shore: a field of small lilies far away, each with its reflection. And pollen in the air.
# ---------------------------------------------------------------------------------------------------------------
def plan_shore(k):
    rng, parts = np.random.default_rng(8), []
    size = .0150 * max(k, .55)
    for f in range(46):
        x, z = rng.uniform(-2.3, 2.3), rng.uniform(-4.4, -2.2)
        x = np.sign(x) * (.30 + abs(x) * .88)                                 # the middle stays free for the flower
        tall, wide = rng.uniform(.14, .30), rng.uniform(.12, .20)
        s = np.arange(0, 1, size / tall)
        parts.append(np.column_stack([np.full(len(s), x), s * tall, np.full(len(s), z), np.zeros(len(s)), np.full(len(s), f), s * .4]))
        for a in rng.uniform(-1, 1, 15):                                      # threads that sweep out and up, and petals that hang
            s = np.arange(.05, 1, size / wide)
            up = (.10 + .75 * (1 - abs(a))) * s + .55 * s ** 2.6 if rng.random() < .68 else .22 * s - .75 * s * s
            parts.append(np.column_stack([x + wide * a * (1.15 * s - .3 * s * s) * (1 if up[-1] > 0 else .6), tall + wide * up, np.full(len(s), z), np.ones(len(s)), np.full(len(s), f), s]))
    return *np.concatenate(parts).T, size


def shore(t, plan, air, mouse):
    x, y, z, bloom, f, s, size = plan
    still = abs(2 * air - 1) ** 3                                             # it is not there while the worlds turn
    show = smooth(0, 1.4, t - 3.4 - chance(f, 4) * 2.0) * still
    sway = .05 * gust(t, x) * y + .008 * np.sin(t * 1.1 + f)
    parts = []
    for up in (1, -1):
        p = turned(np.column_stack([x + sway * (1 if up > 0 else 1.4), y * up, z]), (1, .10 * mouse[0]), (0, .12 - .06 * mouse[1]))
        red = (air > .5) == (up > 0)
        light = show * np.where(bloom > 0, .16 + .30 * s ** 2, .10) * (.40 + .60 * chance(f, 6)) * (1.0 if up > 0 else .24 * (1 if red else awake(t)))
        rgb = np.where((bloom > 0)[:, None], blend(on(RED if red else BLUE, .56 + .14 * s), GOLD if red else ICE, .6 * smooth(.8, 1, s)), on(GREEN if red else TEAL, .5))
        xy, near = seen(p)
        parts.append(Loose(xy, size * near, rgb * light[:, None], np.where(bloom > 0, np.where(s > .85, codes("*"), codes(":")), codes(".")),
                           np.column_stack([x * 0 + 1, x * 0, x * 0]), 5))
    return parts


def pollen(t, ways, air, k):
    """Gold rises from the lily, and pale light from the lotus."""
    i = np.arange(84)
    j, (a, b, c) = i % 2, (chance(i, 40 + d) for d in range(3))
    life = (t * (.10 + .08 * b) + c) % 1.0
    r, turn = .25 + .62 * a, b * 6.283 + t * .12
    p = np.column_stack([r * np.cos(turn) + .05 * np.sin(t * .8 + i), .55 + .62 * life + .10 * a, r * np.sin(turn)])
    sides = [carried(p, [x[0] for x in standing(np.zeros((1, 3)), *w)]) for w in ways]
    q = np.where((j == 0)[:, None], sides[0], sides[1])
    ready = np.where(j == 0, smooth(3.0, 5.0, t), smooth(7.6, 9.4, t))
    light = ready * np.sin(np.pi * life) ** 1.5 * (.45 + .55 * np.sin(t * 2 + i * 2.4) ** 2) * np.where(j == 0, .4 + .6 * air[0], .4 + .6 * air[1]) * .85
    xy, near = seen(q)
    return Loose(xy, .0165 * max(k, .6) * near, np.where((j == 0)[:, None], GOLD, ICE) * light[:, None], np.where(a > .75, codes("*"), codes(".")),
                 np.tile([1.0, 0, 0], (len(i), 1)), q[:, 2] * DEPTH + 4080)


# ---------------------------------------------------------------------------------------------------------------
# Putting it together, 60 times a second
# ---------------------------------------------------------------------------------------------------------------
@kept
def plan(k):
    """Everything that only depends on the size of the letters. Worked out once for each size."""
    whole = {"ribbons": plan_ribbons(k), "lotus": plan_lotus(k), "stems": plan_stems(k)}
    sized = {"water": plan_water(k), "threads": plan_threads(k), "shore": plan_shore(k)}            # these end with the size of a letter
    return {**on_card(whole), **{name: (*on_card(parts), size) for name, (*parts, size) in sized.items()}, "words": plan_words(k), "heart": plan_heart(k)}


def draw(t, mouse, k):
    p, t, mouse = plan(k), float(t), touch(mouse)
    ways, air = worlds(t, mouse)
    layers = [stems(t, p["stems"], ways, air, k), ribbons(t, p["ribbons"], ways[0], air[0], k), threads(t, p["threads"], ways[0], air[0], k),
              anthers(t, ways[0], air[0], k), lotus(t, p["lotus"], ways[1], air[1], k), heart(t, p["heart"], ways[1], air[1], k),
              water(t, p["water"], ways[0], air[0], k, mouse), words(t, p["words"], ways[0], air[0]), *shore(t, p["shore"], air[0], mouse),
              pollen(t, ways, air, k)]
    if t > RAIN:
        layers.append(drops(t, ways, k))
    layers += sparks(mouse, [GOLD, WARM, ICE, SEA], k, many=60, reach=.42, fall=.45, over=1.6, size=.022, signs="*o.")
    return Stack(layers, step=.0165 * k)


#> 7
scene = Scene(seconds=SECONDS, background="black", letters=70)
flowers = scene.add(Letters(draw=draw, plan=plan))
scene.mouse.follow(flowers)
scene.camera.place(at=(0, 0, 7), look=(0, 0, 0), zoom=20.25)
scene.ending("scatter", over=1.2)
scene.play()
