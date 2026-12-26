"""One lily, made with nothing but asciimuse.craft. The trial of the toolbox, and an example of how a flower is written."""
import numpy as np

from asciimuse import Letters, Scene, Stack, look, on_card
from asciimuse.craft import (
    arc,
    blend,
    bump,
    chance,
    cloud,
    codes,
    colour,
    edge,
    facing,
    fibres,
    follow,
    grown,
    gust,
    hot,
    ladder,
    letters,
    midrib,
    on,
    pick,
    rim,
    shade,
    sheet,
    smooth,
    surface,
    turned,
    unit,
    veins,
)

PINK = ladder(colour("#3a0420"), colour("#a80f58"), colour("#ff3d9a"), colour("#ff9ccb"))
GREEN = ladder(colour("#04160c"), colour("#0f5a2c"), colour("#3fbf5a"), colour("#c8f59a"))
THROAT, PALE, RUST = colour("#d8ff9e"), colour("#ffe3f1"), colour("#ff7a1a")
TILT, FACE = .98, (.02, .34, .0)                                             # how far the flower looks at you, and where it is


def outline(u):
    return np.sin(np.pi * np.clip(u, 0, 1) ** .86) ** .80 * .93 + .10 * (1 - u)


def petal_width(u):
    """The same outline, as sums the graphics card can do."""
    u = np.clip(u, .0005, .9995)
    return np.sin(np.pi * u ** .86) ** .80 * .93 + .10 * (1 - u)


def plan(k):
    parts = []
    for i in range(6):
        u, v, luck = sheet(k, .98, .30 if i % 2 else .23, outline, i)
        parts.append(np.column_stack([np.full(len(u), i), u, v, luck]))
    i, u, v, luck = np.concatenate(parts).T
    lines = .55 * fibres(u, v, 9, .05, i) + .45 * cloud(u * 5 + 3 * i, v * 16 + 40)
    freckle = smooth(.83, .90, cloud(u * 30 + i * 9, v * 11 + 20)) * smooth(.62, .30, u) * smooth(.10, .2, u) * (np.abs(v) < .62)
    petals = i.astype("i4"), u, v, luck, midrib(u, v, .10), lines, edge(u, v, .085, .035), freckle, chance(i + 1.0) * 6
    n = int(.70 / (.0125 * k))
    strands = max(round(.021 / (.0150 * k)), 1)                               # a thread stays as thick when the letters get smaller
    hair, step, side = (a.ravel() for a in np.meshgrid(np.arange(7), np.arange(n), np.arange(strands), indexing="ij"))
    threads = hair.astype("i4"), (step + .5) / n, (side - (strands - 1) / 2) * .0125 * k, chance(hair + 1.0, step, side)
    u, v, luck = sheet(k, 1.30, .032, None, 9)
    stem = u, v, luck
    parts = []
    for i in range(3):
        u, v, luck = sheet(k, .85, .165, lambda u: np.sin(np.pi * u ** .8) ** .9, i + 20)
        parts.append(np.column_stack([np.full(len(u), i), u, v, luck]))
    i, u, v, luck = np.concatenate(parts).T
    return on_card({"petals": tuple(a.astype("f4") if a.dtype == "f8" else a for a in petals), "threads": threads, "stem": stem,
                    "leaves": (i.astype("i4"), u, v, luck, veins(u, v, 11, .30), midrib(u, v, .12), edge(u, v, .12, .03))})


def whole(p, t):
    """The flower on its stem: it looks at you, turns a little, and nods in the wind."""
    p = turned(p, (0, TILT + .05 * np.sin(t * .7) + .05 * gust(t)), (1, .28 * np.sin(t * .35)), (2, -.10 + .06 * gust(t, .3)))
    return p + np.array(FACE)


def petals(t, plan, k):
    i, u, v, luck, rib, lines, border, freckle, seed = plan
    each = np.arange(6)
    open_ = np.clip(grown(t, .4 + .16 * ((each * 5) % 6), 2.2), 0, 1.1)       # one after the other
    start, bend = look(.10 + .52 * open_, i), look(.18 + (1.22 + .30 * (each % 2)) * open_, i)
    long, wide = look(np.where(each % 2, .90, .96), i), look(np.where(each % 2, .30, .225) * (.45 + .55 * open_), i)
    around = i * (np.pi / 3) + .10 * np.sin(seed) + .45

    def shape(u, v):
        r, y = arc(u, long, start, bend)
        half = petal_width(u) * wide
        y = y + half * (.42 * v * v - .05 * bump(v, 0, .20)) + .020 * np.sin(u * 21 + seed + v * 2) * v * v * u
        y = y + .035 * follow(t, u, 1.5, 1.6, seed)
        lift = .030 * (i % 2)                                                 # three lie over the other three
        return whole(np.column_stack([(r + .012) * np.cos(around) - half * v * np.sin(around), y + lift,
                                      (r + .012) * np.sin(around) + half * v * np.cos(around)]), t)
    p, n, along = surface(shape, u, v)
    n, back = facing(n)
    tone = shade(n, wrap=.12)
    throat = smooth(.46, .06, u + .10 * np.abs(v))
    light = (.10 + tone) * (.62 + .46 * lines) * (1 - .25 * bump(np.abs(v), .20, .08)) + .38 * rib * (.35 + tone) + .24 * throat * (.3 + .9 * lines)
    light = np.where(back, light * .60, light) + .30 * rim(n)
    light = light * (1 - .75 * freckle) + border * (.30 + .34 * tone)
    deep = smooth(.0, .07, u) * .50 + .50                                    # it is dark down in the heart
    rgb = on(PINK, .16 + .72 * light)
    rgb = blend(rgb, THROAT, np.clip(throat * (.55 + .5 * rib), 0, 1))
    rgb = blend(rgb, PALE, np.clip(.62 * border + .50 * rib * smooth(.2, .7, u) * tone * 1.4, 0, 1))
    light = light * deep * look(np.clip(open_ * 4, 0, 1), i)
    return letters(p, n, along, hot(rgb, light * 1.05, .6), pick("petal", light, 2.4 * (luck - .5)), .0150 * k)


def threads(t, plan, k):
    """Six stamens with rust-coloured ends, and the pistil in the middle."""
    i, u, side, luck = plan
    out = grown(t, 1.7, 1.5)
    around = i * (np.pi / 3) + .95
    lean = np.where(i == 6, .02, .20)

    def line(u):
        r, y = arc(u, .66 * out + .02, lean * out, .62 * np.where(i == 6, .3, 1.0))
        return whole(np.column_stack([r * np.cos(around), y + .02 + .02 * follow(t, u, 1.9, 1.2, i * 1.3), r * np.sin(around)]), t)
    p = line(u)
    along = unit(line(u + .02) - p)
    end = smooth(.86, .90, u)
    p = p + np.column_stack([-along[:, 1], along[:, 0], u * 0]) * (side * (1 + .9 * end))[:, None]
    light = (.42 + .42 * u - .06 * end) * smooth(0, .2, out)
    rgb = blend(blend(THROAT, PALE, u * .6), RUST, end * (i < 6))
    flat = np.column_stack([u * 0, u * 0, u * 0 + 1])
    signs = np.where(end > .5, codes("#"), pick("stem", light, luck - .5))
    return letters(p, flat, along, hot(rgb, light), signs, .0150 * k * (1 + .55 * end), front=.03)


def stalk(t, u):
    """The line of the stem, from below the picture up to the flower."""
    top = np.array([.02, .28]) + np.array([.02, 0]) * gust(t)
    return np.column_stack([top[0] - .16 * (1 - u) ** 1.7 + .015 * follow(t, u, 1.1, 1, 0), top[1] - 1.30 * (1 - u), u * 0 - .10])


def stem(t, plan, k):
    u, v, luck = plan
    p = stalk(t, u) + np.column_stack([v * .030, u * 0, .030 * np.sqrt(1 - .95 * v * v)])
    n = unit(np.column_stack([v, u * 0, np.sqrt(1 - .95 * v * v)]))
    along = unit(stalk(t, u + .01) - stalk(t, u))
    light = shade(n) * (.75 + .5 * luck) * smooth(1.02, .92, u) * smooth(u - .1, u + .1, t * 1.3) + .4 * rim(n)
    return letters(p, n, along, hot(on(GREEN, .2 + .7 * light), light), pick("stem", light, luck - .5), .0150 * k)


def leaves(t, plan, k):
    i, u, v, luck, side, rib, border = plan
    each = np.arange(3)
    size = np.clip(grown(t, .2 + .35 * each, 1.6), 0, 1.1)
    foot = look(np.array([[-.06, -.42, -.06], [-.07, -.62, -.02], [-.01, -.24, -.14]]), i)
    aside = look(np.array([1.0, -1.0, 1.0]), i)
    long, start, bend = look(np.array([.80, .84, .58]) * size, i), look(np.array([.50, .42, .62]), i), look(np.array([1.10, .95, .75]), i)

    def shape(u, v):
        r, y = arc(u, long, start, bend + .12 * follow(t, u, 1.3, 1.5, i * 2.1))
        half = .165 * np.sin(np.pi * np.clip(u, .0005, .9995) ** .8) ** .9
        return foot + np.column_stack([aside * (r + .30 * half * v), y - half * .85 * v + .22 * half * np.abs(v), half * v * .55 + .10 * u])
    p, n, along = surface(shape, u, v)
    n, back = facing(n)
    tone = shade(n, wrap=.1)
    light = (.16 + tone) * (.62 + .24 * luck) * (1 - .50 * side) + .45 * rib * (.3 + tone) + .42 * border * (.3 + tone) + .5 * rim(n)
    light = np.where(back, light * .6, light) * look(np.clip(size * 3, 0, 1), i)
    return letters(p, n, along, hot(on(GREEN, .10 + .8 * light), light), pick("leaf", light, 2 * (luck - .5)), .0150 * k)


plans = {}


def draw(t, mouse, k):
    p = plans.setdefault(k, None) or plan(k)
    plans[k] = p
    return Stack([petals(t, p["petals"], k), threads(t, p["threads"], k), stem(t, p["stem"], k), leaves(t, p["leaves"], k)], step=.0165 * k)


scene = Scene(seconds=10, background="black", letters=70)
scene.add(Letters(draw=draw))
scene.camera.place(at=(0, 0, 7), look=(0, 0, 0), zoom=20.25)
scene.play()
