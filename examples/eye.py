"""An eye asleep in a flower. A drop of dew wakes it, it finds you, and at the bottom of its pupil is what it sees.

It is dark. Light runs through the veins of a closed red flower, and the flower opens petal by petal. Behind it an eye is asleep.
A drop of dew hangs from the highest petal, falls, and lands on the lashes: the eye wakes. It looks round, blinks, and finds you.
The pupil widens, and there are stars in it. You fall in. The threads of the iris break into single letters, and those letters
come together again as a galaxy, in the colours of the eye: you are all i see. Live, you are let out again, and it goes on.

How the script works: skin, lids, ball, iris, lashes, brow, petals and dew are solid things in space, built once out of letters.
Each frame moves only the light, the camera, and what is alive: the lids slide over the ball and fold away under the crease, the lashes
tip over with them, the pupil pushes the threads of the iris together, and the wet cornea mirrors a window that stays where it is.

Measures: the ball has its middle at 0 and is 1.22 in radius. x runs to the right, y up, z towards you. It is an invented face.
"""
import numpy as np

from asciimuse import Letters, Loose, Scene, Stack, look, on_card
from asciimuse.craft import (
    Kit,
    blend,
    bump,
    carried,
    chance,
    cloud,
    codes,
    colour,
    dot,
    felt,
    kept,
    ladder,
    on,
    smooth,
    spline,
    standing,
    touch,
    unit,
)

SECONDS = 26
WORDS = ("you are", "all i see")                                             # what is waiting at the bottom of the pupil

# ---------------------------------------------------------------------------------------------------------------
# The story, in seconds
# ---------------------------------------------------------------------------------------------------------------
VEINS = .15                                                                  # light runs through the veins of the closed flower
#> 0.2 5
OPENS, EACH = 1.7, .17                                                       # it opens, and every petal waits a little longer
FALLS, LANDS = 4.55, 5.2                                                     # the drop lets go, and lands on the lashes
WAKES = LANDS + .12                                                          # the eye opens
BLINKS = (9.3, 12.1)                                                         # it blinks at these seconds
DIVE = 14.4                                                                  # you start to fall
FALLING = 3.6                                                                # and that takes so long
SAYS = 5.2                                                                   # so long after DIVE the first word is there
BACK = 15.5                                                                  # live, so long after DIVE you are let out again
ROUND = 52.0                                                                 # and after so many seconds you fall again

# ---------------------------------------------------------------------------------------------------------------
# Colours, as light. A ladder runs from the dark to the brightest place of one material
# ---------------------------------------------------------------------------------------------------------------
SKIN = ladder(*(colour(c) for c in ("#000000", "#2b0716", "#6e2030", "#b55d53", "#e09079", "#f8b99c", "#ffe8d6")))
SHADOW = ladder(*(colour(c) for c in ("#000000", "#25061c", "#6d1238", "#b83a50", "#ee7c66", "#ffbd98", "#ffeccf")))
PETAL = ladder(*(colour(c) for c in ("#000000", "#30000c", "#780016", "#c80a26", "#ff2c3e", "#ff7a74", "#ffd2c2")))
UNDER = ladder(*(colour(c) for c in ("#000000", "#3a0418", "#8e1836", "#d8405c", "#ff7c86", "#ffb0ac", "#ffe4da")))
WET = ladder(*(colour(c) for c in ("#000000", "#1b1020", "#54405a", "#9c8896", "#d9c8cc", "#fff0ea", "#ffffff")))
FLESH = ladder(*(colour(c) for c in ("#000000", "#3a0612", "#861f30", "#cf4c55", "#f58a83", "#ffc4b4", "#fff2ea")))
DEEP, BLUE, ICE = colour("#1238b0"), colour("#3f83ff"), colour("#a4d2ff")
AMBER, GOLD, CREAM = colour("#ff8a1e"), colour("#ffc04a"), colour("#fff1cf")
LIMBUS, VIOLET, ROSE = colour("#0a1a5e"), colour("#8a5cff"), colour("#ff6a8a")
LASH, HAIR, SKY = colour("#4c2030"), colour("#96382e"), colour("#e9f3ff")
BLOOD = colour("#ff3a44")

KEY = unit(np.array([[-.52, .60, .62]]))[0]                                  # the window: above, and to the left
COOL = unit(np.array([[.80, -.30, .42]]))[0]                                 # a little violet light from the other side

# ---------------------------------------------------------------------------------------------------------------
# The shape of the eye. s runs from the outer corner, 0, to the inner one, 1
# ---------------------------------------------------------------------------------------------------------------
BALL, LID, IRIS = 1.22, 1.29, .545                                           # the ball, the lids that lie on it, and the iris
OUTER, INNER = -1.255, 1.235                                                 # x of the two corners
CORNEA = .74                                                                 # how round the cornea is, rounder than the ball
DISC = np.sqrt(BALL ** 2 - IRIS ** 2)                                        # so far in front of the middle the iris lies


def along(x):
    return np.clip((x - OUTER) / (INNER - OUTER), 0, 1)


def across(s):
    return OUTER + (INNER - OUTER) * s


def hill(s, lean, power):
    return np.maximum(np.sin(np.pi * np.clip(s, 0, 1) ** lean), 0) ** power


def middle(s):
    """The line between the corners. The outer one lies higher, which gives the eye its lift."""
    return .135 - .285 * s


def low(s):
    return middle(s) - .475 * hill(s, .93, .80) * (1 - .30 * smooth(.80, 1, s))


def top_open(s):
    return middle(s) + .505 * hill(s, .90, .70) * (1 - .42 * smooth(.80, 1, s))


def top_shut(s):
    return low(s) + .035 * hill(s, 1, .5)


def fold(s):
    """The crease above the lid."""
    return top_open(s) + (.285 - .05 * s) * hill(s, 1, .50)


# ---------------------------------------------------------------------------------------------------------------
# The shape of the face round it
# ---------------------------------------------------------------------------------------------------------------
def brow_line(x):
    """Where the middle of the brow runs: up to its arch, and down to the temple."""
    return 1.53 - .20 * np.maximum(x + .55, 0) ** 1.5 - .30 * np.maximum(-.55 - x, 0) ** 1.7


def face(x, y):
    """How far the skin comes towards you at this place."""
    s = along(x)
    over, under = y - fold(s), low(s) - y
    dome = np.sqrt(np.maximum(LID ** 2 - x ** 2 - y ** 2, 0))
    flat = .62 - .26 * smooth(-1.2, -2.3, x) + .62 * smooth(1.25, 2.35, x) + .20 * smooth(.9, 1.5, x)
    flat = flat + .42 * bump(y, brow_line(x) - .10, .62) + .42 * smooth(-.25, -1.15, y) + .10 * smooth(-1.1, -2.0, y)
    z = .09 * np.logaddexp(dome / .09, flat / .09)
    ends = smooth(0, .14, s) * smooth(1, .86, s)
    q = np.maximum(over, 0) / .055
    z = z + .085 * q * np.exp(1 - q) * ends + .05 * np.exp(-np.maximum(over, 0) / .3) * (over > 0) * ends     # the fold hangs over the lid
    z = z + .050 * bump(under, .17, .10) * ends - .032 * bump(under, .36, .07) * ends                       # the soft roll below the eye
    tear = y - (-.52 - .55 * (1.15 - x))                                     # the hollow that runs down from the inner corner
    return z - .075 * bump(tear, 0, .16) * smooth(-.3, .4, x) * smooth(1.6, 1.0, x)


# ---------------------------------------------------------------------------------------------------------------
# The petals: from which side they come, how far away the root is, how near they are, how long and wide,
# how far they tip towards you, how hollow (below 0: like a dome), how bright, and how far the tip rolls up. The first to open lie on top
# ---------------------------------------------------------------------------------------------------------------
PETALS = [(-1.98, 3.30, 1.98, 2.00, 1.00, -.10, -.34, 1.00, -.10), (-1.08, 3.36, 1.86, 2.02, .98, -.06, -.30, .95, -.08), (-2.72, 3.22, 1.80, 1.85, .86, .04, .22, .90, .15),
          (-.40, 3.42, 1.66, 1.72, .84, -.02, -.26, .90, -.07), (.92, 3.22, 2.15, 1.95, .90, .30, .34, 1.00, .15), (.28, 3.00, 1.60, 1.50, .74, .12, .24, .82, .14),
          (2.42, 3.32, 1.95, 1.72, .82, .26, .32, .92, .15), (3.26, 3.05, 1.60, 1.42, .72, .06, .22, .80, .13), (1.62, 3.34, 1.80, 1.55, .76, .22, .30, .84, .14),
          # These lie further out and behind. You see them in a wide window.
          (.02, 5.00, 1.35, 2.35, 1.05, .10, .26, .80, .14), (-.58, 5.00, 1.25, 2.45, 1.10, .02, -.28, .78, -.08), (.60, 5.10, 1.20, 2.30, 1.05, .18, .28, .74, .14),
          (3.05, 5.00, 1.35, 2.35, 1.05, .08, .26, .80, .14), (3.72, 5.00, 1.25, 2.45, 1.10, .02, -.28, .78, -.08), (2.54, 5.10, 1.20, 2.30, 1.05, .18, .28, .74, .14)]


def half_width(u):
    """Half the width of a petal on its way from the root to the tip."""
    return (.42 + .58 * smooth(-.05, .62, u)) * (1 - .52 * np.maximum((u - .48) / .52, 0) ** 2.2)


def petal_shape(i, u, c):
    """A petal lying on a table: root at 0, tip at +y. c runs from edge to edge, -1 to 1."""
    _, _, _, long, wide, _, hollow, _, roll = PETALS[i]
    u = np.maximum(u, 0)
    w = half_width(u) * wide
    ruffle = np.sin(c * 4.4 + i * 1.9 + u * 1.7) * .5 + np.sin(c * 9.5 + i * 3.1 - u * 3) * .26
    x = c * w * (1 + .02 * np.sin(u * 23 + i))
    y = long * u * (1 - .045 * np.exp(-(c / .30) ** 2) * u ** 5 - .20 * np.abs(c) ** 2.4 * u ** 4) + .035 * np.sin(c * 8 + i * 2) * u ** 6
    z = hollow * w * c * c * 1.1 + .120 * ruffle * u ** 1.2 * (.45 + .55 * np.abs(c)) - .16 * np.sin(np.pi * u) * long * .35
    rolled = smooth(.66, 1.04, u + .10 * (c * c) + .03 * np.sin(c * 6 + i))   # the tip rolls back towards you
    side = smooth(.70, 1.0, np.abs(c)) * smooth(.15, .6, u)
    pleat = .020 * np.sin(c * 15 + 2 * np.sin(u * 4 + i) + i) * smooth(0, .5, u) * (1 - rolled)
    return np.column_stack([x - np.sign(c) * side * .03, y - .10 * rolled ** 2, z + pleat + roll * (1.15 * rolled + .45 * side)])


# ---------------------------------------------------------------------------------------------------------------
# The clock
# ---------------------------------------------------------------------------------------------------------------
def since(t):
    """Seconds since you last started to fall. Below 0: until the first time."""
    return t - DIVE if t < DIVE else (t - DIVE) % ROUND


def soft(a, b, x):
    return float(smooth(a, b, x))


#> 8 4
def fallen(t):
    """How far you have fallen into the pupil: 0 outside, 1 inside."""
    a = since(t)
    return soft(0, FALLING, a) * (1 - soft(BACK, BACK + 3.4, a))


def galaxy_there(t):
    """How far the letters of the iris have become a galaxy."""
    a = since(t)
    return soft(FALLING - 2.75, FALLING + 1.4, a) * (1 - soft(BACK - 1.3, BACK + 1.5, a))


#> 4.6 3
def shut_by(t, at):
    """One blink: quickly shut, a moment of rest, slower open."""
    return float(np.interp(t, [at - .10, at, at + .05, at + .34], [0, 1, 1, 0]))


def lift(t, mouse):
    """How far the upper lid is up: 0 asleep, 1 awake."""
    up = float(np.interp(t, [WAKES, WAKES + .22, WAKES + .42, WAKES + .62, WAKES + 1.5], [0, .34, .20, .16, 1.0]))
    up = up * up * (3 - 2 * up) * (1 + .07 * float(bump(t, WAKES + 1.9, .5)))
    for at in BLINKS:
        up *= 1 - shut_by(t, at)
    for age, *_ in mouse.strikes:                                            # who touches it makes it blink
        up *= 1 - shut_by(age, .16)
    a = since(t)
    if t > DIVE and a > BACK + 3.2:                                          # after it has let you out: every few seconds, never in step
        up *= 1 - shut_by(a, BACK + 3.9)
        i = np.floor((t - DIVE) / 4.4)
        at = DIVE + i * 4.4 + 1 + 2.2 * float(chance(i % 97 + 1, 4.0))
        if BACK + 6 < since(at) < ROUND - 1.5:
            up *= 1 - shut_by(t, at)
            if chance(i % 97 + 1, 9.0) > .72:                                # sometimes twice
                up *= 1 - shut_by(t, at + .42)
    return up


def gaze(t, mouse):
    """Where it looks, as two angles. Eyes jump from place to place, and are never quite still in between."""
    x = np.interp(t, [6.9, 7.0, 7.9, 8.02, 9.3, 9.4, 11.2, 11.27, 12.1, 12.2], [0, -.36, -.36, .34, .34, 0, 0, .10, .10, 0])
    y = np.interp(t, [6.9, 7.0, 7.9, 8.02, 9.3, 9.4, 11.2, 11.27, 12.1, 12.2], [.02, .06, .06, -.10, -.10, 0, 0, .10, .10, 0])
    if t > DIVE:
        i = np.floor(t / 3.7)
        far = .10 * soft(BACK + 4, BACK + 6, since(t)) * (1 - soft(ROUND - 2, ROUND - 1, since(t)))
        x, y = far * (chance(i % 89 + 1, 2.0) - .5) * 2, far * (chance(i % 89 + 1, 3.0) - .5)
    j = np.floor(t * 2.3) % 997
    tiny = np.array([chance(j, 1.0) - .5, chance(j, 2.0) - .5]) * .022
    return (np.array([x, y]) + np.clip(mouse, -1, 1) * [.42, .26] + tiny) * (1 - soft(0, .25, fallen(t)))


def pupil(t, mouse):
    """How wide it is, as a part of the iris. It widens for what comes close, and it shrinks when light falls in."""
    near = np.exp(-(mouse[0] ** 2 + mouse[1] ** 2) * 3)
    calm = .315 + .035 * near + .010 * np.sin(t * 1.7) + .008 * np.sin(t * 4.3)
    woken = .17 * (1 - soft(WAKES + .8, WAKES + 2.6, t))
    finds = .10 * soft(12.2, 14.2, t) * (1 - soft(DIVE + 1, DIVE + 2, t))
    calm = calm - .075 * float(felt(mouse, .12, .9, strikes=True).max())      # and flinch
    return calm + woken + finds + .30 * soft(.05, .75, fallen(t))


def dawn(t):
    return soft(1.2, 4.6, t)


def petal_open(t):
    """How far each petal is open."""
    late = OPENS + EACH * np.minimum(np.arange(len(PETALS)), 9)
    q = np.clip((t - late) / 2.5, 0, 1)
    return q * q * (3 - 2 * q) + .035 * np.sin(np.pi * np.clip((t - late - 1.9) / 1.5, 0, 1))


# ---------------------------------------------------------------------------------------------------------------
# The camera
# ---------------------------------------------------------------------------------------------------------------
LENS, AWAY = 4.6, 6.75
AIM = np.array([.0, .07, 1.0])


def turned_by(angles):
    """The three directions of the ball once it looks there: right, up and forward."""
    a, b = angles
    ca, sa, cb, sb = np.cos(a), np.sin(a), np.cos(b), np.sin(b)
    return np.array([[ca, 0, -sa], [-sa * sb, cb, -ca * sb], [sa * cb, sb, ca * cb]])


def camera(t, mouse):
    q = fallen(t)
    calm = 1 - soft(0, .5, q)
    turn, up = (.115 * np.sin(t * .23 - .9) + .15 * mouse[0]) * calm, (.05 + .035 * np.sin(t * .31) + .09 * mouse[1]) * calm
    hole = np.array([0, 0, DISC])
    far = AWAY * (1 - .10 * (1 - soft(.5, 7, t))) * (1 - .05 * soft(12, DIVE, t) * (1 - soft(BACK, BACK + 4, since(t)) * float(t > DIVE)))
    far = far * (.40 / far) ** q
    aim = AIM + (hole - AIM) * soft(0, .55, q)
    ahead = -np.array([np.sin(turn) * np.cos(up), np.sin(up), np.cos(turn) * np.cos(up)])
    right = unit(np.array([[-ahead[2], 0, ahead[0]]]))[0]
    return aim - ahead * far, right, np.cross(right, ahead), ahead


def project(p, cam):
    eye, right, up, ahead = cam
    d = p - eye
    deep = np.maximum(dot(d, ahead), .06)
    near = LENS / deep
    return np.column_stack([dot(d, right) * near, dot(d, up) * near]), near, deep


def rank(deep, front=0.0):
    """The order for the Stack: what is near lies in front."""
    return 8900 - (np.clip(deep - front, 0, 13)) * 600


def fine(k, z=1.0):
    """How big a letter is at this distance, so that it has a normal size on the screen."""
    return .0144 * k * (AWAY + 1.0 - z) / LENS


# ---------------------------------------------------------------------------------------------------------------
# Building the skin. Its rows run round the eye like rings round a stone in water
# ---------------------------------------------------------------------------------------------------------------
def round_the_eye(u, v):
    """u: from the eye, 0, to the edge of the picture, 1. v: once round."""
    a = v * 2 * np.pi
    x = (OUTER + INNER) / 2 + (INNER - OUTER) / 2 * np.cos(a)
    s = along(x)
    y = np.where(np.sin(a) >= 0, fold(s), low(s) - .012 * hill(s, 1, .5))
    bx, by = 2.55 * np.cos(a), 2.42 * np.sin(a) + .04
    x, y = x + (bx - x) * u, y + (by - y) * u
    return np.column_stack([x, y, face(x, y)])


FRECKLES = [(-1.32, -.92), (-1.05, -1.12), (-.72, -1.02), (-.40, -1.22), (-.10, -1.10), (.22, -1.30), (.55, -1.16), (.86, -1.02), (1.18, -1.18), (1.42, -.82),
            (-1.50, -.62), (1.55, -.42), (.38, -.98), (-.88, -1.32), (1.02, -1.42), (-.25, -1.42)]


def skin(kit, _k):
    def paint(u, v, p, n):
        x, y = p[:, 0], p[:, 1]
        s = along(x)
        over, under = y - fold(s), low(s) - y
        upper = np.sin(v * 2 * np.pi) >= 0
        far = np.hypot(x / 2.25, (y - .05) / 2.45)
        edge = (1 - smooth(.34, .96, far)) ** 1.35      # it goes under in the dark
        pores = .98 + .03 * cloud(x * 21 + 40, y * 21 + 40) + .09 * (chance(x * 93, y * 71) - .5)
        lines = 1 - .07 * smooth(.6, 1, np.sin(u * 95 + 3 * cloud(x * 3 + 9, y * 3 + 9))) * np.exp(-np.maximum(under, 0) * 2.5)
        dark = 1 - .42 * np.exp(-((x - 1.12) / .22) ** 2 - ((y - .24) / .24) ** 2)           # beside the nose
        dark *= 1 - .55 * bump(y - brow_line(x), 0, .10) * smooth(1.15, .9, x) * smooth(-1.9, -1.5, x)
        # A line of black that leaves the outer corner and points at the temple.
        q = np.clip((OUTER + .10 - x) / .50, 0, 1)
        wing = smooth(1.35, .85, np.abs(y - (.128 + .235 * q ** 1.25)) / (.058 * (1 - q) ** 1.15 + .001)) * (x < OUTER + .10) * (q < 1)
        for fx, fy in FRECKLES:
            dark *= 1 - .16 * np.exp(-((x - fx) ** 2 + (y - fy) ** 2) / .022 ** 2)
        make = np.where(upper, smooth(1.5, 1.2, np.abs(x)) * np.exp(-np.maximum(over, 0) / .20) * smooth(1.05, .75, s), 0) * (.55 + .45 * smooth(.6, 0, s))
        make = np.maximum(make, .50 * np.exp(-((x + 1.35) / .26) ** 2 - ((y - .32) / .26) ** 2))
        make = np.maximum(make, np.where(~upper, .55 * np.exp(-(under / .06) ** 2) * smooth(.75, .2, s) * hill(s, 1, .4), 0))
        return {"light": pores * lines * edge * (1 - .96 * wing), "ao": dark, "make": make, "gloss": .5 + .8 * bump(y, 1.12, .2) + .5 * bump(y, -1.2, .35),
                "blush": .55 * np.exp(-((y + 1.15) / .5) ** 2) + .8 * np.exp(-np.maximum(under, 0) / .07) * ~upper * hill(s, 1, .4),
                "give": np.where(upper, 0, np.exp(-np.maximum(under, 0) / .28)) * hill(s, 1, .6), "raise_": smooth(.0, .55, over) * upper,
                "crease": np.exp(-(np.maximum(over, 0) / .035) ** 2) * upper * (x < INNER) * (x > OUTER), "keep": edge > .001}
    at, long = evenly(round_the_eye)
    kit.surface(lambda u, v: round_the_eye(at(u), v), (1, 1, 1), lambda u, v, p, n: paint(at(u), v, p, n), (0, 0, 1), across=True, long=long * .93)


def brow(kit, k, seed=5):
    """Single hairs. Next to the nose they stand up, then they lie down towards the temple, from above and from below."""
    rng, s = np.random.default_rng(seed), kit.size
    many = 900
    for i in range(many):
        q = (i + rng.uniform()) / many
        x = 1.02 - 2.78 * q
        thick = (.120 - .035 * q) * smooth(1.04, .62, q) * smooth(-.05, .10, q)
        side = np.clip(rng.normal(0, .46), -1.25, 1.25)                      # most in the middle, a few at the edge
        y = brow_line(x) + side * thick
        a = np.interp(q, [0, .12, .35, .65, 1], [1.75, 2.15, 2.62, 3.02, 3.50]) - .42 * side * smooth(.08, .4, q) + rng.normal(0, .10)
        long = rng.uniform(.17, .27) * (1 - .30 * q) * (.75 + .25 * smooth(0, .15, q))
        u = np.arange(0, 1, s * .30 / long)
        b = a + .35 * u
        px, py = x + np.cumsum(np.cos(b)) * s * .30, y + np.cumsum(np.sin(b)) * s * .30
        p = np.column_stack([px, py, face(px, py) + .012 + .008 * np.sin(np.pi * u)])
        kit.add(p, (0, 0, 1), np.column_stack([np.cos(b), np.sin(b), 0 * b]), HAIR, sign=codes("+-")[(u > .5).astype(int)], light=.07 + (.08 + .42 * rng.uniform() ** 3) * bump(u, .62, .34) * (1 - .5 * smooth(-1.1, -1.75, px)),
                hair=1.0, raise_=1.0, size=s * np.where(u > .5, .78, .62 - .30 * u) * (1 - .25 * abs(side)) * .64 / k)


def rim(kit, _k):
    """The lower lid has a thickness: a moist edge between the lashes and the ball, with the tears standing in it."""
    def shape(u, v):
        s = .012 + .976 * v
        x, y = across(s), low(s) - .012 + u * .064 * hill(s, 1, .4)
        r = LID + .012 * np.sin(np.pi * u) - u * (LID - BALL - .005)
        return np.column_stack([x, y, np.sqrt(np.maximum(r ** 2 - x ** 2 - y ** 2, .02))])

    def paint(u, v, p, n):
        return {"light": .46 + .26 * bump(u, .30, .25) - .25 * bump(u, 0, .12) + .035 * np.sin(v * 160), "ao": .55 + .45 * hill(v, 1, .5), "moist": 1.0, "give": hill(v, 1, .6)}
    kit.surface(shape, (1, 1, 1), paint, (0, .5, 1), across=True, tight=.80)
    s = np.arange(.05, .955, kit.size * .55 / (INNER - OUTER))               # and this is where the tears stand against the ball
    x, y = across(s), low(s) + .052 * hill(s, 1, .4)
    way = np.column_stack([np.gradient(x), np.gradient(y), 0 * x])
    kit.add(np.column_stack([x, y, np.sqrt(BALL ** 2 - x ** 2 - y ** 2 + .03) + .02]), (0, .5, .8), unit(way), CREAM, sign="-", light=1.0, tear=.10 + s, give=hill(s, 1, .6), size=kit.size * .85)


def corner(kit, _k):
    """The red corner next to the nose: a small wet ball, and a fold in front of the white."""
    def paint(u, v, p, n):
        return {"light": .72 + .30 * cloud(p[:, 0] * 24, p[:, 1] * 24), "moist": 1.0, "ao": .9}
    kit.ball((1.085, -.105, .60), (.115, .070, .10), (1, 1, 1), paint, tight=.72)
    kit.ball((1.17, -.128, .575), (.075, .040, .07), (1, 1, 1), paint, tight=.72)
    kit.pipe(spline([(.985, .075, .70), (.952, -.02, .735), (.945, -.12, .74), (.972, -.225, .70)], 12), .030, (1, 1, 1), paint=lambda u, v, p, n: {"light": .30 + 0 * u, "moist": 1.0, "ao": .85}, tight=.72)


# ---------------------------------------------------------------------------------------------------------------
# The lid. Its letters know how far they are from its edge. When it goes up, they disappear under the crease
# ---------------------------------------------------------------------------------------------------------------
def lid(k):
    size = fine(k, 1.25)
    psi = np.arange(np.arcsin(OUTER / LID) + .02, np.arcsin(INNER / LID) - .01, size / LID)
    q, psi = (a.ravel() for a in np.meshgrid(np.arange(.004, 1.6, size), psi, indexing="ij"))
    x = LID * np.sin(psi)
    s = along(x)
    ring = np.sqrt(LID ** 2 - x ** 2)
    need = ring * (np.arcsin(np.clip(fold(s) / ring, -.98, .98)) - np.arcsin(np.clip(top_shut(s) / ring, -.98, .98)))
    keep = q < need + .02
    x, s, q, ring = x[keep], s[keep], q[keep], ring[keep]
    e = .003
    liner = 1 - smooth(.030, .050, q + .016 * s - .022 * (1 - s) ** 2)
    make = np.clip(.95 - .12 * smooth(.25, .6, q), 0, 1) * smooth(1.0, .80, s) * smooth(0, .05, s)
    plum = .75 * smooth(.42, .02, s) + .35 * smooth(.16, .03, q) + .25 * smooth(.8, .95, s)              # darker outside, brightest in the middle
    shimmer = np.exp(-((s - .52) / .20) ** 2) * smooth(.04, .12, q)
    lines = 1 - .05 * smooth(.5, 1, np.sin(q * 62 + 2.5 * cloud(x * 4 + 9, q * 3 + 2))) * smooth(.08, .2, q)
    pores = .98 + .03 * cloud(x * 23 + 40, q * 23 + 40) + .08 * (chance(x * 93, q * 71) - .5)
    return {"x": x, "s": s, "q": q, "ring": ring, "shut": top_shut(s), "open": top_open(s), "fold": fold(s), "slope0": (top_shut(s + e) - top_shut(s - e)) / (2 * e * (INNER - OUTER)),
            "slope1": (top_open(s + e) - top_open(s - e)) / (2 * e * (INNER - OUTER)), "light": lines * pores * (1 - .97 * liner) * (1 - .35 * np.clip(plum, 0, 1)), "make": make, "shimmer": shimmer,
            "size": np.full(len(x), size * 1.06), "luck": chance(x * 91, q * 57, 3.0), "liner": liner, "hides": np.ones(len(x)), "sign": np.zeros(len(x), "i4")}


# ---------------------------------------------------------------------------------------------------------------
# The ball: the white with its fine veins, and the iris
# ---------------------------------------------------------------------------------------------------------------
def little_veins(seed=11):
    """Veins that come in from both corners, wander and branch. A list of points: x, y, how strong."""
    rng, out = np.random.default_rng(seed), []

    def grow(x, y, a, strong, long):
        for _ in range(int(long / .012)):
            a += rng.normal(0, .26)
            x, y = x + np.cos(a) * .012, y + np.sin(a) * .012
            if np.hypot(x, y) < IRIS + .09:
                return
            strong *= .985
            out.append((x, y, strong))
            if rng.uniform() < .045 and strong > .25:
                grow(x, y, a + rng.choice([-1, 1]) * rng.uniform(.4, .8), strong * .7, long * .5)
    for y in (-.20, -.10, .02, .12, .20, .30, -.30):
        grow(1.12, y * .9 - .08, np.pi + rng.normal(0, .15), rng.uniform(.5, 1), .50)
        grow(-1.16, y * .9 + .10, rng.normal(0, .15), rng.uniform(.5, 1), .48)
    return np.array(out)


def white(k):
    """Rings round the iris, so that the letters follow the ball."""
    size, places = fine(k, 1.0) * .94, []
    for i, b in enumerate(np.arange(np.arcsin(IRIS / BALL) - .015, 1.75, size / BALL)):
        n = max(round(2 * np.pi * np.sin(b) * BALL / size), 1)
        a = (np.arange(n) + .5 * (i % 2)) / n * 2 * np.pi
        places.append(np.column_stack([np.full(n, b), a]))
    b, a = np.concatenate(places).T
    p = np.column_stack([np.sin(b) * np.cos(a), np.sin(b) * np.sin(a), np.cos(b)]) * BALL
    keep = np.abs(p[:, 1]) < 1.0
    p, a, b = p[keep], a[keep], b[keep]
    v, red = little_veins(), np.zeros(len(p))
    for i in range(0, len(v), 400):
        d2 = (p[:, 0, None] - v[None, i:i + 400, 0]) ** 2 + (p[:, 1, None] - v[None, i:i + 400, 1]) ** 2
        red = np.maximum(red, (np.exp(-d2 / .0085 ** 2) * v[None, i:i + 400, 2]).max(1))
    red = red * (p[:, 2] > 0)
    pink = smooth(.66, 1.15, np.abs(p[:, 0] - .03)) * .42
    soft_ = smooth(IRIS - .01, IRIS + .06, np.sin(b) * BALL)                 # the iris has no hard edge
    tone = (.94 + .10 * cloud(p[:, 0] * 9 + 20, p[:, 1] * 9 + 20)) * (.35 + .65 * soft_)
    return {"p": p, "way": np.column_stack([-np.sin(a), np.cos(a), 0 * a]), "light": tone, "red": red, "pink": pink, "size": np.full(len(p), size * 1.06), "luck": chance(p[:, 0] * 91, p[:, 1] * 57),
            "hides": np.ones(len(p)), "sign": np.zeros(len(p), "i4")}


def iris(k):
    """Threads that run from the pupil to the rim, and the pupil itself. d: 0 at the pupil, 1 at the rim, below 0 inside."""
    size = fine(k, 1.1) * .80
    most = int(2 * np.pi * IRIS / size / 8) * 8
    d, a, thread = [], [], []
    for ring in np.arange(.335, 1.0, size * 1.02 / IRIS):
        step = 1 if ring > .60 else 2
        n = np.arange(0, most, step)
        d.append(np.full(len(n), (ring - .33) / .67) + (chance(n, 5.0) - .5) * .03)
        a.append((n + .5 * (chance(n, 8.0) - .5)) / most * 2 * np.pi)
        thread.append(n)
    for ring in np.arange(.02, .33, size * 1.05 / IRIS):
        n = max(int(2 * np.pi * ring * IRIS / size), 1)
        d.append(np.full(n, ring / .33 - 1))
        a.append(np.arange(n) / n * 2 * np.pi)
        thread.append(np.arange(n))
    d, a, thread = np.concatenate(d), np.concatenate(a), np.concatenate(thread)
    inside, c = d < 0, np.clip(d, 0, 1)
    own = .30 + .95 * chance(thread, 2.0) ** 1.3                             # every thread has its own strength
    a = np.where(inside, a, a + .030 * np.sin(c * 7 + thread * 1.7) + .045 * np.sin(c * 4 + a * 3))
    ca, sa = np.cos(a), np.sin(a)
    bundle = .42 + .95 * cloud(ca * 7 + 20, sa * 7 + 20 + c * .8)
    # Crypts: small hollows between the bundles, dark inside, with a bright lower lip.
    pits = cloud(ca * 5.5 + 40, sa * 5.5 + 40 + c * 3.4)
    hole = smooth(.62, .78, pits) * smooth(.14, .30, c) * smooth(.86, .60, c)
    lip = bump(pits, .60, .045) * smooth(.14, .30, c) * smooth(.86, .60, c)
    collar_at = .26 + .055 * np.sin(a * 11 + 2 * np.sin(a * 4)) + .030 * np.sin(a * 23)
    collar = np.exp(-((c - collar_at) / .080) ** 2)
    furrow = 1 - .22 * smooth(.75, 1, np.cos((c + .02 * np.sin(a * 5)) * 26)) * smooth(.45, .6, c)       # where it folds when it widens
    ring = smooth(1.0, .80, c)
    caught = .55 + .85 * smooth(-.9, .9, -np.sin(a - .75) * (.35 + .65 * c))                             # light that came in above, and glows on the far side
    tone = (own * bundle * (1 - .80 * hole) * furrow + .55 * collar * (.4 + .6 * own) + .30 * lip) * caught * (.16 + .84 * ring) * smooth(-.02, .06, c)
    rgb = blend(DEEP, BLUE, smooth(1.0, .70, c) * (.30 + .70 * own))
    rgb = blend(rgb, ICE, smooth(.95, 1.7, own * bundle * caught + .4 * lip))
    rgb = blend(rgb, AMBER, np.clip(collar * .95 + smooth(.34, .04, c) * .60 + .25 * (cloud(ca * 3 + 60, sa * 3 + 60) > .72) * smooth(.75, .4, c), 0, 1))
    rgb = blend(rgb, CREAM, .35 * smooth(.9, 1.5, tone))
    rgb = blend(rgb, LIMBUS, smooth(.86, .98, c))
    # The place of every letter in the galaxy: two arms that wind out of a bright middle.
    # The eye alone has too few of them for a sky, so three more wait unseen behind each one.
    d, ca, sa, rgb, inside, c, thread = (np.concatenate([q] * 4) for q in (d, ca, sa, rgb, inside, c, thread))
    tone = np.concatenate([tone, np.zeros(3 * len(tone))])
    i = np.arange(len(d))
    first = (i < len(d) // 4) * 1.0
    luck, more, third = chance(i * .37, 1.0), chance(i * .53, 2.0), chance(i * .71, 3.0)
    much = np.where(first > 0, .03 + .97 * np.clip(.65 * c + .35 * luck, 0, 1), luck)
    far = .02 + 1.12 * much ** 1.12
    spread = (chance(i * .19, 4.0) + chance(i * .43, 5.0) + chance(i * .91, 6.0) - 1.5) * 1.0
    arm = np.floor(more * 2) * np.pi + spread * (.55 + .75 * (third > .72)) + 2.35 * np.log(far + .10)
    thick = (chance(i * .23, 7.0) + chance(i * .61, 8.0) - 1) * (.040 + .075 * np.exp(-(far / .16) ** 2))
    lane = smooth(.85, .15, np.abs(spread))
    star = third ** 14
    glow = .20 + .72 * lane * np.exp(-(far / .75) ** 2) + .32 * np.exp(-(far / .15) ** 2) + 1.0 * star
    dust = 1 - .60 * bump(spread, -.42, .16) * smooth(.1, .3, far)
    born = (third > .93) & (lane > .5) & (far > .25)                         # where new stars are born it is red
    sky = blend(blend(np.broadcast_to(CREAM, (len(d), 3)), GOLD, smooth(.02, .20, far)), BLUE, smooth(.18, .50, far + .16 * (more * 7 % 1 - .5)))
    sky = blend(blend(sky, ICE, .55 * lane * smooth(.3, .6, far)), ROSE, .85 * born)
    signs = codes("!|l|I1|i")[(chance(thread, np.rint(c * 40)) * 7.99).astype(int)]
    return {"d": d, "ca": ca, "sa": sa, "rgb": rgb, "light": tone, "inside": inside * first, "first": first, "luck": luck, "size": np.full(len(d), size * 1.10), "sign": signs.astype("i4"),
            "far": far, "arm": arm, "thick": thick, "sky": sky, "glow": glow * dust * smooth(1.18, .8, far), "point": codes(".:*+.o.x'")[(more * 41 % 1 * 8.99).astype(int)].astype("i4"), "late": .55 * more + .45 * c}


# ---------------------------------------------------------------------------------------------------------------
# Lashes. Every one is a hair in space: out of the edge of the lid, towards you, and up in a curve
# ---------------------------------------------------------------------------------------------------------------
def lashes(k, seed=8):
    rng, size, hairs = np.random.default_rng(seed), fine(k, 1.5), []
    # Above they stand in little groups: the roots apart, the tips together. off is how far a hair stands from the middle of its group.
    for at in np.linspace(.020, .955, 31) + rng.normal(0, .003, 31):
        together = rng.integers(4, 7)
        tallest = np.interp(at, [0, .10, .30, .55, .80, 1], [.50, .66, .72, .63, .46, .26]) * rng.uniform(.90, 1.08)
        lean = np.interp(at, [0, .15, .4, .55, .8, 1], [-1.25, -.92, -.40, -.06, .44, .66]) + rng.normal(0, .03)
        for j in range(together):
            off = (j - (together - 1) / 2) * .0078 + rng.normal(0, .001)
            long = tallest * (1 - rng.uniform(0, .30) * (j != together // 2))
            hairs.append((at + off, lean - .92 * off * (INNER - OUTER) / (.86 * long), long, rng.uniform(-.62, -.42), rng.uniform(1.75, 2.15), 1.0, rng.uniform(0, 1)))
    # Below they are short and fine, stand further apart, and bend down and away from the eye.
    for at in np.linspace(.08, .84, 19) + rng.normal(0, .008, 19):
        lean = np.interp(at, [0, .3, .6, 1], [-1.25, -.75, -.12, .55]) + rng.normal(0, .06)
        together = rng.integers(1, 4)
        for j in range(together):
            off, long = (j - (together - 1) / 2) * .011, np.interp(at, [0, .3, 1], [.27, .24, .14]) * rng.uniform(.65, 1.1)
            hairs.append((at + off, lean - .70 * off * (INNER - OUTER) / (.86 * long), long, -rng.uniform(.05, .25), -rng.uniform(.7, 1.0), 0.0, rng.uniform(0, 1)))
    hairs = np.array(hairs)
    many = np.maximum((hairs[:, 2] / (size * .20)).astype(int), 10)
    row = np.repeat(np.arange(len(hairs)), many)
    u = np.concatenate([(np.arange(m) + .3) / m for m in many])
    s, lean, long, start, bend, upper, luck = hairs[row].T
    s = np.clip(s, .008, .985)
    x = across(s)
    # Thick at the root and pointed at the end. No letter can be drawn smaller than a few dots, so the end is written in thinner ones.
    thick = np.where(upper > .5, 1.0, .52) * (1 - .82 * u ** 1.2) * .64 / k
    part = np.where(upper > .5, np.searchsorted([.42, .84], u), np.searchsorted([.0, .55], u))
    sign, wide = codes("#+-")[part], np.choose(part, [.92 * thick, 1.30 * thick, np.full(len(u), 1.05 * .64 / k)])
    return {"s": s, "x": x, "u": u, "lean": lean, "long": long, "start": start, "bend": bend, "upper": upper, "luck": luck, "ring": np.sqrt(LID ** 2 - x ** 2), "shut": top_shut(s), "open": top_open(s),
            "low": low(s) - .020, "give": hill(s, 1, .6), "size": size * wide, "sign": sign.astype("i4"), "wave": rng.uniform(0, 6.28, len(hairs))[row]}


# ---------------------------------------------------------------------------------------------------------------
# Building the petals, and the dew on them
# ---------------------------------------------------------------------------------------------------------------
# which petal, where on it (from root to tip, from edge to edge), how big
DEW = [(0, .80, -.42, .078), (0, .70, .30, .055), (0, .88, .10, .040), (0, .60, -.10, .034), (0, .74, -.62, .030), (0, .66, .60, .040), (1, .78, .34, .066), (1, .86, -.22, .046), (1, .66, -.05, .032), (1, .72, .62, .034),
       (2, .80, .20, .056), (2, .72, -.34, .038), (3, .80, -.25, .058), (3, .70, .30, .036), (3, .88, .22, .030), (4, .76, -.40, .070), (4, .84, .22, .048), (4, .66, .10, .034), (4, .70, .58, .032), (5, .80, .10, .044),
       (6, .78, .28, .060), (6, .85, -.20, .038), (6, .68, -.36, .034), (7, .80, .16, .042), (8, .82, -.12, .046), (8, .74, .34, .030),
       (9, .80, .30, .060), (9, .66, -.20, .044), (10, .74, .10, .056), (11, .76, -.30, .050), (12, .80, -.10, .060), (12, .64, .34, .042), (13, .78, .26, .054), (14, .74, .12, .050)]


def petal_veins(u, c, i):
    """Veins that leave the root together, spread like a fan and fork on the way."""
    fan = c * (1.0 + .25 * (1 - u))
    one = np.abs(((fan * 6.5 + .22 * np.sin(u * 6 + i)) % 1) - .5) * 2       # 1 on a vein
    two = np.abs(((fan * 13 + .35 * np.sin(u * 9 + i * 2) + .5) % 1) - .5) * 2
    return np.maximum(smooth(.80, .99, one) * smooth(1.05, .6, u), .6 * smooth(.80, .99, two) * smooth(.35, .6, u))


def petals(kit, k):
    for i, (_, _, z, _long, wide, _, _, bright, _) in enumerate(PETALS):
        kit.size = fine(k, z + .15)

        def shape(u, v, i=i):
            return petal_shape(i, u, v * 2 - 1)

        def paint(u, v, p, n, i=i, bright=bright, wide=wide):
            c = v * 2 - 1
            hem = np.minimum((1 - np.abs(c)) * half_width(u) * wide, (1 - u) * PETALS[i][3])
            vein = petal_veins(u, c, i)
            silk = .5 + .5 * np.sin(c * 44 + 5 * cloud(u * 4 + i, c * 5 + 9) + 3 * np.sin(u * 5 + i))
            tone = (.80 + .16 * silk + .16 * cloud(u * 7 + i * 3, c * 6 + 30)) * (.04 + .96 * smooth(.0, .50, u)) * (1 - .30 * vein)
            wet = np.zeros(len(u))
            for j, at, side, r in DEW:                                       # a drop throws a shadow, and light into the shadow
                if j == i:
                    q = shape(np.array([at]), np.array([(side + 1) / 2]))[0]
                    d = p - q
                    a, b = d[:, 0] / r, d[:, 1] / r
                    wet += np.exp(-((a - .25) ** 2 + (b + .30) ** 2) / 1.1)
                    tone = tone * (1 - .55 * np.exp(-((a - .5) ** 2 + (b + .75) ** 2) / .9))
            return {"light": tone * bright, "vein": vein, "hem": np.exp(-(hem / .020) ** 2) * smooth(.15, .4, u), "who": i, "u": u}
        at, long = evenly(shape)
        kit.surface(lambda u, v, at=at, shape=shape: shape(at(u), v), (1, 1, 1), lambda u, v, p, n, at=at, paint=paint: paint(at(u), v, p, n), (0, 0, 1), long=long)
        for j, at, side, r in DEW:
            if j == i:
                dewdrop(kit, shape, at, (side + 1) / 2, r, i)


def dewdrop(kit, shape, u, v, r, who):
    """Half a ball of water on the petal."""
    e = .01
    p, a, b = shape(np.array([u]), np.array([v]))[0], shape(np.array([u + e]), np.array([v]))[0], shape(np.array([u]), np.array([v + e]))[0]
    one, two = unit((a - p)[None])[0], unit((b - p)[None])[0]
    up = np.cross(one, two)
    up = up / np.linalg.norm(up) * (1 if up[2] > 0 else -1)
    s = kit.size * .74
    x, y = (q.ravel() for q in np.meshgrid(np.arange(-r, r + s, s), np.arange(-r, r + s, s)))
    d = np.hypot(x, y) / r
    x, y, d = x[d < 1], y[d < 1], d[d < 1]
    h = np.sqrt(1 - d * d)
    n = unit((x / r)[:, None] * one + (y / r)[:, None] * two + h[:, None] * up)
    kit.add(p + x[:, None] * one + y[:, None] * two + (h * r * .62)[:, None] * up, n, two, (1, 1, 1), drop=1.0, who=who, u=u, size=s * 1.1, light=1 - .55 * d ** 6)


def evenly(shape, many=160):
    """The same surface, walked along with even steps: where it bends up, its rows would lie too far apart otherwise."""
    u, v = np.linspace(0, 1, many), np.linspace(.04, .96, 24)
    p = np.stack([shape(u, np.full(many, q)) for q in v])
    far = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=1), axis=2).max(0))])
    return (lambda a: np.interp(a, far / far[-1], u)), far[-1]


def held_petals(open_, t, mouse):
    """How the petals stand: closed over the eye at first, then drawn back and tipped towards you. They sway a little."""
    side, root, z, _, _, tip, *_ = np.array(PETALS).T
    i = np.arange(len(PETALS))
    shut = 1 - open_
    side = side + .20 * shut * np.cos(i * 2.4) + .016 * np.sin(t * .55 + i * 1.9) + .02 * mouse[0] * np.cos(i * 2.1)
    root = root - .62 - (1.30 + .10 * np.cos(i * 1.7)) * shut
    tip = tip + .030 * np.sin(t * .8 + i * 1.3) - .26 * shut + .02 * mouse[1]
    at = np.column_stack([np.cos(side) * root, np.sin(side) * root + .05, z - .10 * shut])
    return standing(at, (0, tip), (2, side + np.pi / 2))


# ---------------------------------------------------------------------------------------------------------------
# Who stands in whose light. Looked down from the window, once, while building
# ---------------------------------------------------------------------------------------------------------------
class Heights:
    """A map of how near things come, made a little wider and softer. shade() asks how much stands before a place."""
    N, WIDE = 200, 3.4

    def __init__(self, p):
        g = np.full((self.N, self.N), -1.0)
        i, j = self.cell(p[:, 0], p[:, 1])
        np.maximum.at(g, (j, i), p[:, 2])
        g[1:-1, 1:-1] = np.max([g[1 + a:self.N - 1 + a, 1 + b:self.N - 1 + b] for a in (-1, 0, 1) for b in (-1, 0, 1)], 0)
        self.g = g

    def cell(self, x, y):
        return (np.clip((q / self.WIDE + 1) * self.N / 2, 0, self.N - 1).astype(int) for q in (x, y))

    def shade(self, p, strong, wide=1.0):
        dark = np.zeros(len(p))
        ways = [(r * np.cos(a), r * np.sin(a)) for r in (.05, .11, .18) for a in np.arange(8) * np.pi / 4]
        for step in (.07, .16, .28, .45):                                    # some way towards the window, and round there
            for a, b in ways:
                q = p + KEY * step
                i, j = self.cell(q[:, 0] + a * wide * (.4 + step), q[:, 1] + b * wide * (.4 + step))
                dark += smooth(.02, .10, self.g[j, i] - q[:, 2])
        return (1 - strong * np.minimum(dark / (4 * len(ways)) * 1.7, 1)).astype("f4")


# ---------------------------------------------------------------------------------------------------------------
# From here on everything runs on the graphics card, for all letters at once
# ---------------------------------------------------------------------------------------------------------------
RAMP = codes(".:-=+*coaeS8%#@")


def written(p, way, size, lit, y, cam, see, show, solid, front=0.0, rounder=1.25):
    """The last step for all solid things: choose the letter, and put it in its place."""
    xy, near, deep = project(p, cam)
    end, *_ = project(p + way * .02, cam)
    bright = lit.max(1)
    chosen = look(RAMP, np.rint((.16 + .84 * np.clip(bright, 0, 1) ** .48) * 14 + (y["luck"] - .5) * 1.3).astype(int))
    sign = np.where(y["sign"] > 0, y["sign"], chosen)
    steep = np.minimum(1 / np.maximum(see, .14), 6.0)
    show = show & (deep > .10)
    return Loose(xy, size * np.minimum(near, 1.9), lit, np.where(show & (bright > .002), sign, 0), end - xy, rank(deep, front), solid & show, 10 + 600 * size * rounder * steep * y["hides"])


def now(t, mouse):
    """What the whole eye is doing at this moment."""
    look_at = gaze(t, mouse)
    q = fallen(t)
    splash = t - LANDS
    return {"t": t, "mouse": mouse, "gaze": look_at, "ball": turned_by(look_at), "lift": lift(t, mouse), "pupil": pupil(t, mouse), "dawn": dawn(t), "open": petal_open(t), "fallen": q, "galaxy": galaxy_there(t),
            "outside": 1 - soft(.80, .97, q), "follow": .13 * look_at[1], "ring": splash if 0 < splash < 1.6 else 9.0}


def edge_of_lid(y, state):
    """Where the edge of the upper lid is. It goes a little way along with the eye when it looks up or down."""
    up = state["lift"]
    return y["shut"] + (y["open"] - y["shut"]) * up + state["follow"] * up * smooth(.0, .3, y["s"]) * smooth(1.0, .7, y["s"])


def light_on(n, d, wrap=.30):
    """Light from the window. wrap: how far it creeps round, for things that light sinks into. Also the shine."""
    body = np.clip((dot(n, KEY) + wrap) / (1 + wrap), 0, 1)
    h = unit(KEY - d)
    return body, np.maximum(dot(n, h), 0)


def glitter(y, n, state):
    """Fine dust in the make-up. A grain flashes when it happens to lie right."""
    t, m = state["t"], state["mouse"]
    turn = y["luck"] * 211 + n[:, 0] * 7 + n[:, 1] * 9 + t * .9 + m[0] * 3 + m[1] * 2
    return np.maximum(np.sin(turn), 0) ** 22 * np.where((y["luck"] * 37) % 1 > .62, 1.0, 0.0)


def skin_now(y, cam, state):
    """The skin, the brow, the moist edge below and the red corner."""
    p, n, t = y["p"], y["n"], state["t"]
    up = state["lift"]
    move = y["give"] * (.045 * (1 - up) + .25 * state["follow"]) + y["raise_"] * (.030 * (up - 1) + .006 * np.sin(t * .9))
    p = p + np.column_stack([0 * move, move, 0 * move])
    d = unit(p - cam[0])
    body, shine = light_on(n, d)
    wake = smooth(-.5, .4, state["dawn"] * 2.6 - .55 * np.sqrt(dot(p, p)))
    shadow = 1 - (1 - y["shadow"]) * state["open"].min()
    drop = bump(state["ring"] * 1.1 - np.hypot(p[:, 0] + .30, p[:, 1] + .30), 0, .07) * np.exp(-min(state["ring"], 9.0) * 2.0)      # the drop sends a ring through the light
    dark = (y["ao"] + (1 - y["ao"]) * .70 * (1 - up) * y["crease"]) * (1 - .55 * up * y["crease"])     # shut, the lid is smooth and the crease only a soft line
    tone = dark * y["light"] * shadow * (.23 + .06 * n[:, 2] + .52 * body)
    gloss = y["gloss"] * (.07 * shine ** 12 + .10 * shine ** 60) * shadow * y["light"]
    plain = blend(on(SKIN, tone + gloss + .10 * drop), on(FLESH, tone * 1.02 + gloss), np.clip(y["blush"], 0, 1) * .55)
    lit = blend(plain, on(SHADOW, tone * 1.02 + gloss * 1.5), np.clip(y["make"], 0, 1) * .85)
    lit = lit + (glitter(y, n, state) * y["make"] * shadow * body * dark * (1 - up * y["crease"]) * smooth(.3, .7, y["light"]) * .30)[:, None] * CREAM
    lit = lit + (np.maximum(dot(n, COOL), 0) ** 2 * .035 * y["light"] * y["ao"])[:, None] * VIOLET
    moist = on(FLESH, y["light"] * y["ao"] * (.20 + .62 * body)) + (.65 * shine ** 40 + .12 * shine ** 8)[:, None] * CREAM
    lit = np.where((y["moist"] > .5)[:, None], moist, lit)
    lit = np.where((y["hair"] > .5)[:, None], y["rgb"] * (y["light"] * (.35 + .65 * shadow))[:, None], lit)
    s = y["tear"]
    stand = .16 + .75 * bump(s, .52 + .02 * np.sin(t * .7), .055) + .55 * bump(s, .78, .03) + .35 * bump(s, .30, .04) + .22 * np.maximum(np.sin(s * 47 + t * .8), 0) ** 6
    lit = np.where((s > 0)[:, None], (stand * smooth(.3, .9, up))[:, None] * SKY, lit)
    lit = lit * (wake * state["outside"])[:, None]
    # What lies between the lids is seen only while they are open.
    gate = np.where(y["moist"] + (s > 0) > .5, up > .06, y["light"] > -1)
    see = -dot(n, d)
    show = (see > .015) & gate
    return written(p, y["way"], y["size"], lit, y, cam, np.where(y["hair"] > .5, .9, see), show, show & (y["tear"] + y["hair"] <= 0) & ((y["crease"] < .20) | (up > .5)), .034 * y["hair"] + .02 * (s > 0))


def lid_now(y, cam, state):
    """The upper lid. It slides over the ball, and what goes past the crease is folded away."""
    up = state["lift"]
    edge = edge_of_lid(y, state)
    ring = y["ring"]
    a = np.arcsin(np.clip(edge / ring, -.98, .98)) + y["q"] / ring
    p = np.column_stack([y["x"], ring * np.sin(a), ring * np.cos(a)])
    bulge = bump(p[:, 0] - BALL * state["ball"][2][0], 0, .40) * bump(p[:, 1] - BALL * state["ball"][2][1], 0, .45)     # the cornea pushes it out a little
    n = p * (1 / LID)
    n = unit(n + np.column_stack([(p[:, 0] - BALL * state["ball"][2][0]) * bulge * .45, 0 * a, 0 * a]))
    p = p * (1 + .040 * bulge)[:, None]
    d = unit(p - cam[0])
    body, shine = light_on(n, d)
    below = y["fold"] + .030 * (up - 1) - p[:, 1]                            # how far below the crease
    deep = 1 - (.70 * up + .04) * smooth(.10 + .05 * up, .0, below)
    calm = 1 - up                                                            # asleep it lies in softer light, and is bright along its middle, not in one spot
    tone = y["light"] * deep * (.13 + .49 * body ** 1.2 - calm * .115 * smooth(.60, 1.0, body))
    gloss = (.05 * shine ** 8 + (.06 + .20 * y["shimmer"]) * shine ** 26) * deep * (1 - y["liner"]) * (1 - .75 * calm)
    lit = blend(on(SKIN, tone + gloss * .5), on(SHADOW, tone * 1.05 + gloss + .05 * y["shimmer"] * deep), y["make"])
    lit = lit + (glitter(y, n, state) * y["make"] * deep * (.25 + .75 * body) * (.02 + .98 * y["shimmer"]) * (1 - y["liner"]) * .75)[:, None] * CREAM
    lit = lit + (y["liner"] * shine ** 30 * .30)[:, None] * ROSE
    drop = bump(state["ring"] * 1.1 - np.hypot(p[:, 0] + .30, p[:, 1] + .30), 0, .06) * np.exp(-min(state["ring"], 9.0) * 2.0)
    wake = smooth(-.5, .4, state["dawn"] * 2.6 - .55 * np.sqrt(dot(p, p)))
    lit = (lit + (drop * .35 * deep)[:, None] * SKY) * (wake * state["outside"])[:, None]
    slope = y["slope0"] + (y["slope1"] - y["slope0"]) * up
    way = np.column_stack([1 + 0 * a, slope, 0 * a])
    show = below > -.004
    return written(p, way, y["size"], lit, y, cam, np.maximum(-dot(n, d), .1), show, show, .11 * (1 - up))


def swung(p, m):
    """With the ball, wherever it looks."""
    return p[:, 0][:, None] * m[0] + p[:, 1][:, None] * m[1] + p[:, 2][:, None] * m[2]


TABLE = np.linspace(0, 1, 1025)
LIDS = on_card(np.column_stack([top_shut(TABLE), top_open(TABLE), low(TABLE), hill(TABLE, 1, .6)]).astype("f4"))


def between_lids(x, y, state):
    """How far a place is below the upper lid and above the lower one."""
    s = along(x)
    e = look(LIDS, (s * 1024 + .5).astype(int))
    up = state["lift"]
    top = e[:, 0] + (e[:, 1] - e[:, 0]) * up + state["follow"] * up * smooth(.0, .3, s) * smooth(1.0, .7, s)
    return top - y, y - e[:, 2] - e[:, 3] * (.045 * (1 - up) + .25 * state["follow"]), s


def shade_of_lid(under, above, s):
    """The lid and the lashes throw a soft shadow on the ball. The lower lid a small one."""
    return (.10 + .90 * smooth(-.02, .30, under)) * (.55 + .45 * smooth(.0, .16, above)) * smooth(-.02, .10, s) * (1 - .35 * smooth(.88, 1.0, s))


def white_now(y, cam, state):
    p = swung(y["p"], state["ball"])
    n = p * (1 / BALL)
    d = unit(p - cam[0])
    under, above, s = between_lids(p[:, 0], p[:, 1], state)
    body, shine = light_on(n, d, .45)
    shade = shade_of_lid(under, above, s)
    tone = y["light"] * shade * (.27 + .40 * body)
    lit = blend(on(WET, tone), on(FLESH, tone * .95), np.clip(y["pink"] + .80 * y["red"], 0, .92))
    lit = lit + ((.25 * shine ** 90 + .03 * shine ** 10) * shade * shade)[:, None] * SKY
    lit = lit + (np.maximum(dot(n, COOL), 0) ** 2 * .10 * shade)[:, None] * VIOLET
    lit = lit * (state["outside"] * soft(.3, .8, state["dawn"]))
    show = (under > .0) & (above > .015) & (p[:, 2] > .15) & (state["lift"] > .03)
    return written(p, swung(y["way"], state["ball"]), y["size"], lit, y, cam, np.maximum(-dot(n, d), .1), show, show)


WINDOW = unit(np.array([[-.40, .47, .79]]))[0]                               # where the window hangs, seen from the eye
W_RIGHT = unit(np.cross([[0, 1.0, 0]], WINDOW[None]))[0]
W_UP = np.cross(WINDOW, W_RIGHT)


def mirrored(n, d, t):
    """What the cornea mirrors: a window with a cross and a curtain, and far down the red of the petals."""
    r = d - 2 * dot(d, n)[:, None] * n
    ahead = np.maximum(dot(r, WINDOW), .05)
    a, b = dot(r, W_RIGHT) / ahead, dot(r, W_UP) / ahead
    a = a + .10 * b
    pane = smooth(.41, .36, np.abs(a)) * smooth(.52, .47, np.abs(b)) * (dot(r, WINDOW) > .1)
    bars = smooth(.018, .050, np.abs(a - .02)) * smooth(.018, .050, np.abs(b - .08))
    curtain = 1 - .45 * smooth(.10, .40, a) * (.6 + .4 * np.sin(a * 60 + b * 3))
    window = pane * bars * curtain * (.78 + .30 * smooth(-.4, .5, b))
    low_ = smooth(-.38, -.72, r[:, 1]) * smooth(-.98, -.84, r[:, 1])
    red = low_ * (.35 + .65 * np.maximum(np.sin(r[:, 0] * 7.5 + 1.0 + .1 * np.sin(t * .6)), 0))
    return window, red


def iris_now(y, cam, state):
    """The iris, and the pupil that is never quite black. While you fall it breaks up, and becomes a galaxy."""
    t, m, wide = state["t"], state["ball"], state["pupil"]
    d = y["d"]
    r = np.where(d < 0, (d + 1) * wide, wide + d * (1 - wide))
    ca, sa = y["ca"], y["sa"]
    q = np.column_stack([r * ca * IRIS, r * sa * IRIS, DISC - .05 - .07 * (1 - r)])
    p = swung(q, m)
    c = np.sqrt(np.maximum(1 - (r * IRIS / CORNEA) ** 2, .01))               # and here is the cornea above that letter
    n = swung(np.column_stack([r * ca * (IRIS / CORNEA), r * sa * (IRIS / CORNEA), c]), m)
    view = unit(p - cam[0])
    window, red = mirrored(n, view, t)
    under, above, s = between_lids(p[:, 0], p[:, 1], state)
    shade = shade_of_lid(under, above, s)
    pulse = bump(d - (t * .22) % 1.9, 0, .06) * .30                          # a slow ring of light runs outward
    outside = 1 - y["inside"]
    here = 1 - soft(.45, .8, state["fallen"])
    lit = y["rgb"] * ((y["light"] * (1.18 + pulse) * (.12 + .88 * shade)) * outside)[:, None]
    lit = lit + (y["inside"] * .018 * shade)[:, None] * DEEP
    rim_ = smooth(.80, 1.0, r) * np.maximum(dot(n, COOL), 0) * .22
    calm = smooth(.02, .10, under) * here
    lit = lit + (red * .30 * calm)[:, None] * BLOOD + (rim_ * calm)[:, None] * VIOLET
    lit = blend(lit, np.broadcast_to(SKY, (len(y["luck"]), 3)) if not hasattr(d, "node") else 0 * lit + SKY, np.clip(window * calm, 0, 1)) * y["first"][:, None] * (.35 + .65 * smooth(.0, .5, state["dawn"]))
    xy, near, deep = project(p, cam)
    end, *_ = project(p + swung(np.column_stack([-sa, ca, 0 * sa]), m) * .02, cam)
    way = end - xy
    size = y["size"] * np.minimum(near, 1.9)
    show = (under > 0) & (above > .012) & (state["lift"] > .03) & (deep > .05)
    flick = np.floor((y["luck"] * 13 + t * (.5 + y["luck"])) % 1 * 1.15)     # now and then a letter changes
    sign = np.where(window * calm > .30, codes("#")[0], np.where(flick > 0, codes("1")[0], y["sign"]))
    order = rank(deep, .0)
    g = state["galaxy"]
    if g > 0:
        turn = y["arm"] + t * .055
        x, z = y["far"] * np.cos(turn), y["far"] * np.sin(turn)
        tilt, roll = 1.02 + .10 * np.sin(t * .13) - .16 * state["mouse"][1], -.34 + .10 * state["mouse"][0]
        h, w = y["thick"] * np.sin(tilt) + z * np.cos(tilt), z * np.sin(tilt) - y["thick"] * np.cos(tilt)
        close = 3.4 / (3.4 + w)
        gx, gy = (x * np.cos(roll) - h * np.sin(roll)) * close, (x * np.sin(roll) + h * np.cos(roll)) * close
        k = smooth(0, 1, (g * 1.55 - y["late"] * .55))
        # On the way every letter goes round the middle once more, as if it were pulled in.
        whirl = 2.6 * (1 - k) * k + .9 * (1 - k)
        cw, sw = np.cos(whirl), np.sin(whirl)
        gx, gy = gx * cw - gy * sw, gx * sw + gy * cw
        out = np.maximum(np.hypot(xy[:, 0], xy[:, 1]), .001)
        hold = np.minimum(out, 2.4) / out
        xy = np.column_stack([xy[:, 0] * hold * (1 - k) + gx * k, xy[:, 1] * hold * (1 - k) + gy * k])
        size = size * (1 - k) + (y["size"] * .78) * k * (1 + .9 * smooth(1.0, 1.3, y["glow"]))
        twinkle = .80 + .20 * np.sin(t * (1 + 2 * y["luck"]) + y["luck"] * 90)
        lit = lit * (1 - k)[:, None] + y["sky"] * (y["glow"] * 1.25 * twinkle * k)[:, None] + (.35 * k * (1 - k) * 4 * y["glow"])[:, None] * ICE
        show = show | (k > .02)
        sign = np.where(k > .4, y["point"], sign)
        way = way * (1 - k)[:, None] + np.column_stack([k * .01, 0 * k])
        order = np.where(k > .02, 5000.0, order)
    return Loose(xy, size, lit, np.where(show, sign, 0), way, order, show & (y["first"] > .5) & (g <= 0), 26)


def lashes_now(y, cam, state):
    """Each hair bends in space. When the lid comes down it takes them along, and they point at you, and then at the ground."""
    up, t = state["lift"], state["t"]
    u, long, upper = y["u"], y["long"], y["upper"]
    edge = edge_of_lid(y, state) + .006
    below = y["low"] + y["give"] * (.045 * (1 - up) + .25 * state["follow"])
    root = np.arcsin(np.clip(np.where(upper > .5, edge, below) / y["ring"], -.98, .98))
    sn, cs = np.sin(root), np.cos(root)
    hang = soft(1.0, .55, up) * upper                                        # halfway down they already point down and out
    a0 = y["start"] - .42 * hang + .012 * np.sin(t * 1.4 + y["wave"]) + .10 * upper * float(np.exp(-min(max(t - LANDS, 0), 9) * 3) * np.sin(max(t - LANDS, 0) * 26)) * (t > LANDS)
    c = y["bend"] * (1 - .52 * hang)
    a1 = a0 + c * u
    ahead, rise = long * (np.sin(a1) - np.sin(a0)) / c, long * (np.cos(a0) - np.cos(a1)) / c
    side = long * y["lean"] * (.12 * u + .74 * u * u)
    ring = y["ring"] + .012
    p = np.column_stack([y["x"] * 1.01 + side + ahead * y["x"] * (.45 / LID), ring * sn + ahead * sn + rise * cs, ring * cs + ahead * cs - rise * sn])
    tx, tn, tt = y["lean"] * (.12 + 1.48 * u) + np.cos(a1) * y["x"] * (.45 / LID), np.cos(a1), np.sin(a1)
    way = unit(np.column_stack([tx, tn * sn + tt * cs, tn * cs - tt * sn]))
    d = unit(p - cam[0])
    h = unit(KEY - d)
    gleam = np.sqrt(np.maximum(1 - dot(way, h) ** 2, 0)) ** 38                # a hair shines all along the side that meets the light
    lit = LASH * (.06 + .05 * y["luck"])[:, None] + (gleam * (.004 + .16 * y["luck"] ** 7) * bump(u, .45, .30))[:, None] * blend(ROSE, SKY, np.full(1, .20))[0]
    wake = smooth(.10, .7, state["dawn"])
    lit = lit * (wake * state["outside"])
    xy, near, deep = project(p, cam)
    end, *_ = project(p + way * .02, cam)
    show = deep > .3
    # A hair is thinner than a letter of the skin, so it cuts no hole. It is written over the skin, in letters that are nearly black.
    return Loose(xy, y["size"] * np.minimum(near, 1.9), lit, np.where(show, y["sign"], 0), end - xy, rank(deep, .12), False, 60)


def petals_now(y, cam, state, stand):
    """Velvet: dark where you look straight at it, bright where it turns away, and light that comes through from behind."""
    t = state["t"]
    who = y["who"]
    rows = [look(s.astype("f4"), who) for s in stand]
    p = carried(y["p"], rows)
    n = carried(y["n"], [*rows[:3], np.zeros(3)])
    way = carried(y["way"], [*rows[:3], np.zeros(3)])
    d = unit(p - cam[0])
    see = -dot(n, d)
    under = see < 0
    side = np.where(under, -1.0, 1.0)
    n, see = n * side[:, None], np.abs(see)
    body, shine = light_on(n, d, .18)
    open_ = look(state["open"].astype("f4"), who)
    shadow = 1 - (1 - y["shadow"]) * np.clip(open_, 0, 1)
    light = state["dawn"]
    sheen = smooth(.62, .10, see)
    through = np.maximum(-dot(n, KEY), 0) * .30
    tone = y["light"] * shadow * (.05 + .50 * body ** 1.5 + .13 * sheen * (.3 + .7 * body) + through) + .10 * shine ** 14 * shadow + .26 * y["hem"] * shadow * (.35 + .65 * body)
    tone = np.maximum(tone - .09, 0) * 1.17                                  # the folds go down into real black
    lit = blend(on(PETAL, tone), on(UNDER, tone * .92), np.where(under, 1.0, 0.0))
    lit = lit + (np.maximum(dot(n, COOL), 0) ** 2 * .010 * shadow * y["light"])[:, None] * VIOLET
    # At the very beginning there are only the veins, and light that runs along them.
    run = (t - VEINS) * .85 - y["u"] - .035 * np.minimum(who, 9)
    vein = y["vein"] * smooth(.04, .34, y["u"]) * smooth(0, .12, run) * (1 - .92 * soft(1.8, 3.8, t)) * (.26 + .9 * np.exp(-np.maximum(run, 0) * 3.4))
    hem = y["hem"] * smooth(.75, 1.05, run) * (1 - soft(2.0, 3.8, t)) * .55
    lit = lit * light + (vein * .95)[:, None] * blend(BLOOD, GOLD, np.full(1, .16))[0] + hem[:, None] * BLOOD
    # A drop is a lens: dark where the light comes in, bright on the other side, and one hard spark.
    f = dot(n, unit(np.array([[.50, -.62, .30]]))[0])
    lens = .16 + .74 * smooth(.05, .85, f) + .20 * smooth(.45, .10, see)
    spark = smooth(.935, .965, shine) + .45 * smooth(.975, .99, dot(n, unit(np.array([[.42, -.30, .85]]))[0]))
    water = on(UNDER, lens * y["light"] * (.55 + .45 * shadow)) + (spark * 1.0)[:, None] * SKY
    lit = np.where((y["drop"] > .5)[:, None], water * light, lit) * state["outside"]
    show = see > .02
    solid = show & (y["u"] > .30)                                            # near the root they are nearly black, and black must not hide anything
    return written(p, way, y["size"], lit, y, cam, see, show, solid, .03 * y["drop"], 1.5)


# ---------------------------------------------------------------------------------------------------------------
# Small things, few enough to work out here: the drop that falls, pollen in the light, the stars, and the words
# ---------------------------------------------------------------------------------------------------------------
DROP = 460
golden = np.arange(DROP) + .5
ROUND_ = np.column_stack([np.cos(golden * 2.39996) * np.sqrt(1 - (1 - 2 * golden / DROP) ** 2), 1 - 2 * golden / DROP, np.sin(golden * 2.39996) * np.sqrt(1 - (1 - 2 * golden / DROP) ** 2)])
HIT = np.array([-.30, -.30, 1.42])                                           # where it lands


def the_drop(t, cam, k):
    """It swells at the tip of the highest petal, lets go, falls, and bursts into small ones."""
    grow, age = soft(3.1, 4.3, t), t - LANDS
    size = .0144 * max(k, .5) * .95
    if t < LANDS:
        q = max(t - FALLS, 0) / (LANDS - FALLS)
        at = np.array([HIT[0], 1.02 - .05 * grow, 1.90]) * (1 - q * q) + HIT * q * q
        long = 1 + .45 * soft(3.9, FALLS, t) * (1 - min(q * 3, 1)) + .25 * q
        r = .085 * grow
        p = at + ROUND_ * [r / long ** .5, r * long, r / long ** .5]
        p[:, 0] -= (ROUND_[:, 1] > 0) * (p[:, 0] - at[0]) * ROUND_[:, 1] * .65                     # it has a neck
        light = (.14 + .80 * smooth(0, .85, ROUND_ @ unit(np.array([[.5, -.62, .4]]))[0]) + 1.0 * (ROUND_ @ unit(np.array([[-.42, .45, .8]]))[0] > .955)) * (ROUND_[:, 2] > -.05) * grow
        rgb = blend(np.broadcast_to(ROSE, (DROP, 3)), SKY, smooth(.35, .95, light))
        way = np.zeros((DROP, 3))
    else:
        i = np.arange(DROP)
        a, fast = i * 2.39996, .35 + 1.0 * chance(i + 1.0, 5.0)
        up = .5 + 1.1 * chance(i + 1.0, 6.0)
        go = min(age, 3.0)
        p = HIT + np.column_stack([np.cos(a) * fast * go * .9, up * go - 2.6 * go ** 2, np.sin(a) * fast * go * .4 + .15])
        light = 1.1 * smooth(.95, .15, go * (1 + chance(i + 1.0, 7.0))) * (chance(i + 1.0, 8.0) > .45)
        rgb, way = np.broadcast_to(SKY, (DROP, 3)), np.zeros((DROP, 3))
    xy, *_ = project(p, cam)
    return Loose(xy, np.full(DROP, size * (1.0 if t < LANDS else .8)), rgb * light[:, None], np.where(light > .03, codes("o*.:")[np.arange(DROP) % 4] if t >= LANDS else codes("oc0e")[np.arange(DROP) % 4], 0), way, 8960, t < LANDS and grow > .3, 40)


def pollen(t, cam, k, state):
    """Gold dust in the light of the window, and it leans away when you move."""
    i = np.arange(170)
    a, b, c = (chance(i + 1.0, q) for q in (31.0, 32.0, 33.0))
    z = 1.6 + 3.0 * b ** 1.5
    x = ((a + t * (.006 + .010 * c)) % 1 - .5) * 4.0 + .10 * np.sin(t * .5 + c * 30) - .25 * state["mouse"][0] * b
    y = ((c + t * (.010 + .012 * a)) % 1 - .5) * 4.4 + .08 * np.sin(t * .7 + a * 30)
    beam = np.exp(-((x * .75 + y * .66 - .3) / 1.1) ** 2)
    light = (.10 + .75 * a * c) * beam * (.6 + .4 * np.sin(t * (1 + b) + i)) * soft(2.5, 6, t) * state["outside"]
    xy, _, deep = project(np.column_stack([x, y, z]), cam)
    return Loose(xy, .0144 * max(k, .5) * (.75 + .9 * b * c), light[:, None] * GOLD, np.where((light > .10) & (deep > .4), codes(".'*:")[(b * 97 % 1 * 3.99).astype(int)], 0), np.zeros((170, 3)), rank(deep), False, 9)


def stars(t, cam, k, state):
    """There are stars behind the pupil from the beginning. You see them through it, as through a small round window."""
    i = np.arange(2600)
    a, b, c = (chance(i + 1.0, q) for q in (41.0, 42.0, 43.0))
    q = fallen(t)
    middle_, near, _deep = project(BALL * .985 * state["ball"][2][None] * [1, 1, DISC / BALL], cam)
    r = state["pupil"] * IRIS * float(near[0])
    full = min(r, 3.6)                                                       # how large the round window is on the screen
    wide = .22 + 2.25 * soft(.05, 1.0, q)
    r0, w = np.sqrt(b) * 1.15, a * 2 * np.pi + t * .006
    xy = np.column_stack([np.cos(w) * r0, np.sin(w) * r0]) * wide + middle_ * (1 - soft(.4, .9, q))
    off = np.hypot(*(xy - middle_).T)
    inside = smooth(full * .97, full * .86, off)
    awake = soft(.85, .95, state["lift"])                                    # not over a lid that comes down
    big = c ** 7
    much = .06 * soft(7, 9, t) + .34 * soft(12, 14.2, t) + .85 * soft(.1, .6, q)
    if t > DIVE:
        much = .16 + 1.05 * soft(.1, .6, q)
    light = (.16 + 1.0 * big) * (.70 + .30 * np.sin(t * (1 + 2 * c) + i)) * much * inside * awake
    rgb = blend(blend(np.broadcast_to(ICE, (2600, 3)), CREAM, chance(i + 1.0, 44.0)), ROSE, .5 * (chance(i + 1.0, 45.0) > .9))
    size = .0144 * max(k, .5) * (.62 + 1.0 * big + .35 * soft(.3, 1, q))
    return Loose(xy, size, light[:, None] * rgb, np.where(light > .024, codes(".'+*")[(big * 3.99).astype(int)], 0), np.zeros((2600, 3)), 8955 if q < .6 else 4000, False, 9)


#> 11.4 3
def words(t, state):
    """What it sees. Every letter comes out of the dark as a spark."""
    out = []
    a, m = since(t), state["mouse"]
    gone = 1 - soft(BACK - 1.6, BACK - .6, a)
    number = 0
    for line, (word, y, bow) in enumerate(zip(WORDS, (.86, -.88), (-.10, .10), strict=True)):
        for i, letter in enumerate(word):
            x = (i - (len(word) - 1) / 2) * .150
            age = a - SAYS - .13 * number - .35 * line
            number += 1
            q = soft(0, .55, age)
            flash = float(np.exp(-(max(age, 0) - .35) ** 2 / .03)) * (age > 0)
            light = q * (.88 + .08 * np.sin(t * 1.7 - i * .6)) * gone + .5 * flash * gone
            if letter != " ":
                at = (x * (1 + .5 * (1 - q)) + .02 * m[0], y + bow * (x / .7) ** 2 + .008 * np.sin(t * .9 + i * .7) + .015 * m[1])
                out.append((*at, .150 * (.55 + .45 * q), light, codes(letter)[0], 1.0, 2 * bow * x / .49))
    x, y, size, light, sign, wx, wy = np.array(out).T
    rgb = blend(np.broadcast_to(GOLD, (len(x), 3)), CREAM, np.full(len(x), .45))
    return Loose(np.column_stack([x, y]), size, rgb * light[:, None], np.where(light > .02, sign, 0).astype(int), np.column_stack([wx, wy]), 9500, False)


# ---------------------------------------------------------------------------------------------------------------
# Putting it together, 60 times a second
# ---------------------------------------------------------------------------------------------------------------
@kept
def plan(k):
    k = max(k, .42)
    flesh = Kit(fine(k), ao=1.0, make=0.0, gloss=0.0, blush=0.0, give=0.0, raise_=0.0, crease=0.0, moist=0.0, tear=0.0, hair=0.0)
    for part in (skin, brow, rim, corner):
        part(flesh, k)
    a = flesh.all()
    flower = Kit(fine(k), vein=0.0, hem=0.0, who=0.0, u=0.0, drop=0.0)
    petals(flower, k)
    b = flower.all()
    b["who"] = b["who"].astype("i4")
    # Once with everything open: who takes the light away from whom.
    stand = held_petals(np.ones(len(PETALS)), 0.0, np.zeros(2))
    p = carried(b["p"], [s[b["who"]] for s in stand])
    heights = Heights(p)
    a["shadow"], b["shadow"] = heights.shade(a["p"], .40, 2.4), np.where(b["drop"] > .5, 1, heights.shade(p, .70)).astype("f4")
    rest = {"lid": lid(k), "white": white(k), "iris": iris(k), "lashes": lashes(k)}
    for part in rest.values():
        for name, q in part.items():
            part[name] = q if q.dtype.kind == "i" else q.astype("f4")
    return on_card({"skin": a, "petals": b, **rest})


def draw(t, mouse, k):
    p, t, mouse = plan(k), float(t), touch(mouse)
    cam, state = camera(t, mouse), now(t, mouse)
    layers = [skin_now(p["skin"], cam, state), white_now(p["white"], cam, state), iris_now(p["iris"], cam, state), lid_now(p["lid"], cam, state), lashes_now(p["lashes"], cam, state),
              petals_now(p["petals"], cam, state, held_petals(state["open"], t, mouse)), stars(t, cam, k, state), the_drop(t, cam, k), pollen(t, cam, k, state), words(t, state)]
    return Stack(layers, step=.0075 * k, cut=.0015, give=(.05, 0, 0, .05, .25, .9))


#> 14
scene = Scene(seconds=SECONDS, background="black", letters=70)
eye = scene.add(Letters(draw=draw, plan=plan, finest=.42))
scene.mouse.follow(eye)
scene.camera.place(at=(0, 0, 7), look=(0, 0, 0), zoom=20.25)
scene.ending("dissolve", over=1.2)
scene.play()
