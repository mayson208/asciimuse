"""New Year on a snowy hill. A toy train brings the light, the light grows a tree, and the star on top fires the new year into the sky.

A little train comes round in the dark, and where it has been there is snow, a village, a snowman, presents. After one round its light
jumps over and runs up in a spiral: branch after branch grows behind it. The star comes on. Then all the lamps go out, one part after
the other. It is quiet for a moment. The star fires, and out of the fireworks fall the balloons: 2026.

How the script works: everything is built once, out of letters, with the kit from asciimuse.craft: pipes, balls, boxes, turned things.
While building, each letter also works out how much light the lamps on the tree would throw on it, one number for each colour. Each frame
then only has to decide which lamps are on. That is why the whole hill changes colour when they do.

Measures: the tree is about four high and stands at 0. x runs to the right, y up from the snow, z towards you.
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

YEAR = "2026"
SECONDS = 26

# ---------------------------------------------------------------------------------------------------------------
# The story, in seconds
# ---------------------------------------------------------------------------------------------------------------
#> 0.2 5
LEAVES = .3                                                                  # the train sets off
CLIMB, CLIMBS = 5.6, 4.4                                                     # the light jumps onto the tree, and needs so long to the top
STAR = CLIMB + CLIMBS + .1                                                   # the star comes on
OUT = 13.4                                                                   # the lamps go out
FIRE = 2.5                                                                   # so long after that the star fires
YEAR_LANDS = FIRE + 1.2                                                      # and the balloons start to come together
ROUND = 54.0                                                                 # live, the lamps go out again after so many seconds

# ---------------------------------------------------------------------------------------------------------------
# Colours
# ---------------------------------------------------------------------------------------------------------------
NIGHT, MOON, SNOW, FROST = colour("#5a7fd0"), colour("#a9c6ff"), colour("#e8f1ff"), colour("#bfe0ff")
WARM, GOLD, AMBER, CREAM = colour("#ffb04a"), colour("#ffc637"), colour("#ff9a1f"), colour("#fff0c8")
RED, WINE, GREEN, PINE = colour("#ff2f38"), colour("#a3122a"), colour("#2fae55"), colour("#1f8a4a")
BLUE, PINK, VIOLET, TEAL = colour("#3c86ff"), colour("#ff5fb0"), colour("#9a5cff"), colour("#25c7b7")
WOOD, BARK, COAL, IRON = colour("#a8683a"), colour("#6b4a35"), colour("#2b3244"), colour("#5a6478")
LAMPS = np.array([GOLD, RED, BLUE, colour("#4dff9a")])                                    # the four colours on the string
FIREWORKS = np.array([GOLD, RED, colour("#5fb4ff"), PINK, colour("#7dffb0"), CREAM, VIOLET])
UP = np.array([0, 1.0, 0])

# ---------------------------------------------------------------------------------------------------------------
# The hill, in tables
# ---------------------------------------------------------------------------------------------------------------
TOP, LOW, WIDE = 3.82, .52, 1.26                                             # the tree: its tip, its lowest branches, how far they reach
TURNS = 7.0                                                                  # so often the string goes round
RAIL = 2.08                                                                  # how far out the train runs
START = -2.5                                                                 # the angle where it starts, 0 is in front
# presents: angle, how far out, half sizes, turned how far, paper, ribbon, pattern
GIFTS = [(-.98, 1.30, (.24, .22, .20), .5, RED, GOLD, "stripes"), (-.46, 1.36, (.19, .15, .19), -.3, BLUE, SNOW, "flakes"), (.02, 1.30, (.27, .20, .20), .15, VIOLET, GOLD, "dots"),
         (.50, 1.38, (.17, .27, .17), .6, GREEN, RED, "plaid"), (.98, 1.32, (.24, .17, .20), -.4, PINK, SNOW, "stripes"), (1.62, 1.34, (.20, .24, .20), .2, TEAL, GOLD, "dots"),
         (-1.62, 1.34, (.20, .18, .22), .1, GOLD, RED, "plaid"), (-.72, .98, (.16, .34, .16), .9, TEAL, RED, "flakes"), (.74, .98, (.18, .36, .18), .2, RED, SNOW, "dots")]
HOUSES = [((-3.05, -.12, -4.5), .42, 1.0), ((3.35, -.22, -5.2), -.50, 1.06), ((-1.05, -.65, -8.2), .1, .95)]
SNOWMAN, POST = (-2.45, 0, -.75), (2.62, 0, -.95)
CARS = 5                                                                     # the engine, coal, presents, sweets, and the last one


#> 4.4 3
def reach(y):
    """How far the branches come out at this height."""
    return WIDE * np.clip((TOP + .08 - y) / (TOP - LOW), 0, 1.1) ** .92


def ground(x, z):
    """How high the snow lies. Flat round the tree, soft hills further out, and behind it the hill falls away."""
    r = np.hypot(x, z)
    out = smooth(2.4, 3.6, r)
    y = -.055 * np.maximum(r - 2.9, 0) ** 2 + .34 * out * (cloud(x * .7 + 20, z * .7 + 20) - .45) + .05 * out * cloud(x * 2.6 + 9, z * 2.6 + 9)
    return np.maximum(y, -2.6 + .2 * cloud(x * .5 + 40, z * .5 + 40))


# ---------------------------------------------------------------------------------------------------------------
# The clock
# ---------------------------------------------------------------------------------------------------------------
#> 11.2 3
def since(t):
    """Seconds since the lamps last went out. Below 0: until the first time."""
    return t - OUT if t < OUT else (t - OUT) % ROUND


def lamps_on(t, s):
    """How bright the lamps are at the place s of the string, 0 below and 1 at the top."""
    a = since(t)
    first = smooth(0, .12, (t - CLIMB) / CLIMBS - s)
    if a < 0:
        return first
    dark = smooth(0, .10, a - .42 * np.floor(s * 2.999))                     # they go out in three parts
    back = smooth(0, .25, a - FIRE - .15 - .8 * (1 - s))                     # and come back from the star down
    return first * (1 - dark * (1 - back))


#> 7.6 4
def group_light(t):
    """The four colours take turns. Every ten seconds they do it another way."""
    i, way = np.arange(4), int(t / 10) % 4
    if way == 0:
        q = .80 + .20 * np.sin(t * 1.6 + i * 1.57)
    elif way == 1:
        q = .45 + .75 * smooth(.1, .8, np.sin(t * 2.4 + i * 1.57))
    elif way == 2:
        q = .55 + .65 * (np.floor(t * 1.5) % 4 == i)
    else:
        q = np.full(4, .78 + .22 * np.sin(t * 1.1))
    return q


def star_light(t):
    a = since(t)
    on = float(smooth(STAR, STAR + .25, t)) * (1 + 1.3 * float(np.exp(-max(t - STAR, 0) * 2.2)))
    if a < 0:
        return on
    flare = 2.6 * float(np.exp(-max(a - FIRE, 0) * 1.5)) * float(smooth(FIRE - .05, FIRE + .05, a))
    ember = .10 * float(smooth(1.6, FIRE - .1, a)) * (1 + np.sin(a * 30) * .3)
    return on * (1 - float(smooth(1.26, 1.4, a)) * (1 - float(smooth(FIRE - .05, FIRE + .05, a)))) + flare + ember


def year_there(t):
    """How old the balloons are: below 0 they are not there. And how much of them is still up."""
    a = since(t)
    if t < OUT:
        return -9.0, 0.0
    if t > OUT + ROUND * .5 and a < YEAR_LANDS:                              # the old ones burst when the lamps go out
        return 60.0, float(1 - smooth(1.2, 1.9, a))
    return a - YEAR_LANDS, 1.0


def travelled(t):
    """How far the train has come, as an angle. One quick round to bring everything, then it takes its time."""
    t = np.maximum(t - LEAVES, 0)
    fast = 5.35
    return .40 * t + .80 * (t - np.logaddexp(0, (t - fast) * 2.2) / 2.2 + np.logaddexp(0, -fast * 2.2) / 2.2)


# ---------------------------------------------------------------------------------------------------------------
# The camera
# ---------------------------------------------------------------------------------------------------------------
LENS, AWAY = 4.6, 11.2


def camera(t, mouse):
    a = since(t)
    near = 1 - .20 * float(1 - smooth(.5, 8.5, t)) - (.05 * float(smooth(0, 2.2, a) * (1 - smooth(FIRE, FIRE + 1.6, a))) if t > OUT else 0)
    turn = .17 * np.sin(t * .13 - .5) + .16 * mouse[0]
    aim = np.array([.0, 1.98 - .75 * float(1 - smooth(2, 9, t)), 0])
    eye = np.array([np.sin(turn) * AWAY * near, aim[1] + 2.35 * near + .5 * mouse[1], np.cos(turn) * AWAY * near])
    return craft.camera(eye, aim)


def project(p, cam):
    return craft.project(p, cam, LENS)


def rank(deep, front=0.0):
    """The order for the Stack: what is near lies in front."""
    return 8900 - (np.clip(deep, 6, 34) - 5 - front) * 300


def fine(k, deep=AWAY):
    """How big a letter is at this distance, so that it has a normal size on the screen."""
    return .0144 * k * deep / LENS


# ---------------------------------------------------------------------------------------------------------------
# Building the hill
# ---------------------------------------------------------------------------------------------------------------
def snow(kit, k):
    """The snow, row after row from here to the back, as close as the screen needs it."""
    rows, d = [], 4.6
    while d < 21:
        z, s = AWAY - d, fine(k, d)
        x = np.arange(-.76 * d, .76 * d, s * 1.02)
        rows.append(np.column_stack([x + s * .5 * (len(rows) % 2), np.full(len(x), z)]))
        d += .0144 * k * d * d / (LENS * 4.3) * .98
    x, z = np.concatenate(rows).T
    y, e = ground(x, z), .05
    n = unit(np.column_stack([ground(x - e, z) - ground(x + e, z), np.full(len(x), 2 * e), ground(x, z - e) - ground(x, z + e)]))
    r = np.hypot(x, z)
    under = .30 + .70 * smooth(.25, 1.75, r)                                 # dark below the tree
    for a, far, (w, _h, _d), *_ in GIFTS:
        under *= 1 - .6 * np.exp(-((x - np.sin(a) * far) ** 2 + (z - np.cos(a) * far - .05) ** 2) / (w * 1.5) ** 2)
    for q, wide in ((SNOWMAN, .42), (POST, .16)):
        under *= 1 - .55 * np.exp(-((x - q[0]) ** 2 + (z - q[2]) ** 2) / wide ** 2)
    steps = np.zeros(len(x))                                                 # somebody walked from the house to the snowman
    for i in range(17):
        q = i / 16
        fx, fz = -2.9 + .42 * q + .22 * np.sin(q * 5), -3.4 + 2.35 * q
        steps += np.exp(-(((x - fx - .055 * (-1) ** i) / .045) ** 2 + ((z - fz) / .085) ** 2))
    ripple = .5 + .5 * np.sin(z * 9 + 2.5 * cloud(x * 1.1 + 5, z * 1.1 + 5) * 3)
    sparkle = chance(x * 31, z * 17) > .985
    light = (.42 + .28 * cloud(x * 2.2 + 3, z * 4 + 3) + .16 * ripple) * under * (1 - .7 * np.minimum(steps, 1))
    kit.add(np.column_stack([x, y, z]), n, (1, 0, 0), SNOW, light=light + .8 * sparkle, size=fine(k, AWAY - z) * 1.05, ice=sparkle * 1.0, hides=1.9)


def rails(kit, k):
    s = kit.size
    for r in (RAIL - .085, RAIL + .085):
        a = np.arange(0, 2 * np.pi, s * .9 / r)
        kit.add(np.column_stack([r * np.sin(a), np.full(len(a), .075), r * np.cos(a)]), UP, np.column_stack([np.cos(a), a * 0, -np.sin(a)]), FROST, sign="=", light=1.5, size=s * 1.3, hides=.49)
    for a in np.repeat(np.arange(76) * np.pi / 38, 2) + np.tile([-.0065, .0065], 76):
        m = np.arange(-.15, .151, s * .8)
        kit.add(np.column_stack([(RAIL + m) * np.sin(a), np.full(len(m), .025), (RAIL + m) * np.cos(a)]), UP, (np.sin(a), 0, np.cos(a)), WOOD, sign="#", light=.8, size=s, hides=.45)


def presents(kit, _k):
    for a, far, (w, h, d), turn, paper, ribbon, pattern in GIFTS:
        kit.place((np.sin(a) * far, h + .01, np.cos(a) * far), a + turn)

        def wrap(u, v, p, n, w=w, h=h, d=d, paper=paper, ribbon=ribbon, pattern=pattern):
            x = p[:, 0] if abs(n[0, 2]) > .5 or abs(n[0, 1]) > .5 else p[:, 2]
            y = p[:, 1] if abs(n[0, 1]) < .5 else p[:, 2]
            wide, tall = (w if abs(n[0, 0]) < .5 else d), (h if abs(n[0, 1]) < .5 else d)
            band = (np.abs(x) < .038) | ((np.abs(y) < .038) & (abs(n[0, 1]) > .5))
            rim = np.maximum(np.abs(x) / wide, np.abs(y) / tall)
            if pattern == "stripes":
                q = np.sin((x + y) * 48) > .25
            elif pattern == "dots":
                q = np.hypot((x / .085 + .5 * (np.floor(y / .075) % 2)) % 1 - .5, y / .075 % 1 - .5) < .27
            elif pattern == "plaid":
                q = (np.abs(x / .11 % 1 - .5) < .13) | (np.abs(y / .11 % 1 - .5) < .13)
            else:
                fx, fy = (x / .13 % 1 - .5), (y / .13 % 1 - .5)
                q = (np.hypot(fx, fy) < .36) & (np.minimum(np.minimum(np.abs(fx), np.abs(fy)), np.abs(np.abs(fx) - np.abs(fy))) < .07)
            rgb = blend(np.broadcast_to(paper, (len(u), 3)), paper * .35 if pattern == "plaid" else SNOW, q * .8)
            rgb = np.where(band[:, None], ribbon, rgb)
            lid = (abs(n[0, 1]) < .5) & (y > tall - .055)
            return {"rgb": rgb, "light": (.62 + .30 * band) * (1 - .35 * smooth(.93, 1.0, rim)) * np.where(np.abs(y - tall + .06) < .012, .45, 1) + .12 * lid + .25 * (abs(n[0, 1]) > .5)}
        kit.box((0, 0, 0), (w, h, d), paper, wrap, "+x-x+y+z-z", tight=.82)
        for q in range(4):                                                   # the bow
            b = q * np.pi / 2 + .4
            c, s = np.cos(b), np.sin(b)
            kit.pipe(spline([(0, h, 0), (.07 * c, h + .085, .07 * s), (.145 * c, h + .075, .145 * s), (.10 * c, h + .012, .10 * s), (0, h + .012, 0)], 16), .021, ribbon, tight=.7, light=1.0, glow=.05)
        kit.ball((0, h + .025, 0), .032, ribbon, tight=.6)
    kit.place()


def snowman(kit, _k):
    kit.place((SNOWMAN[0], ground(np.array([SNOWMAN[0]]), np.array([SNOWMAN[2]]))[0], SNOWMAN[2]), .55, 1.12)
    for y, r in ((.22, .27), (.56, .195), (.835, .145)):
        kit.ball((0, y, 0), (r, r * .94, r), SNOW, lambda u, v, p, n: {"light": .60 + .18 * cloud(p[:, 0] * 14 + 9, p[:, 1] * 14 + 9)}, tight=.85)
    for y, z in ((.48, .19), (.56, .20), (.64, .183)):
        kit.ball((0, y, z), .021, COAL, light=1.5, tight=.6)
    for x in (-.05, .05):
        kit.ball((x, .875, .132), .019, COAL, light=1.5, tight=.55, sign="@")
    for i in range(7):
        a = (i - 3) * .27
        kit.ball((np.sin(a) * .085, .845 - np.cos(a) * .070, .133), .0095, COAL, light=1.6, tight=.5, sign="o")
    kit.pipe([(0, .845, .13), (.012, .838, .30)], .024, AMBER, .004, tight=.6, light=1.1)
    kit.lathe([(.0, .955), (.185, .95), (.185, .968), (.108, .972), (.105, 1.13), (.0, 1.135)], IRON, tight=.75,
              paint=lambda u, v, p, n: {"rgb": np.where((np.abs(p[:, 1] - 1.0) < .024)[:, None], RED, IRON), "light": .8 + 0 * u})
    stripes = {"tight": .7, "paint": lambda u, v, p, n: {"rgb": np.where((np.sin(u * 60) > 0)[:, None], RED, SNOW), "light": .85 + 0 * u}}
    a = np.linspace(0, 2 * np.pi, 24)
    kit.pipe(np.column_stack([np.sin(a) * .135, .715 + .01 * np.cos(a), np.cos(a) * .135]), .036, RED, **stripes)
    kit.pipe(spline([(.06, .70, .14), (.10, .58, .20), (.11, .44, .22)], 10), .032, RED, **stripes)
    for q in (-1, 1):
        arm = spline([(q * .16, .60, 0), (q * .33, .69, .03), (q * .47, .83, .02)], 12)
        kit.pipe(arm, .014, BARK, .009, tight=.7, light=1.2)
        for x, y in ((.09, .05), (.02, .10), (-.05, .08)):
            kit.pipe([arm[-1], arm[-1] + np.array([q * x, y, .02])], .008, BARK, .005, tight=.7, light=1.2)
    kit.place()


def lamp_post(kit, _k):
    kit.place((POST[0], ground(np.array([POST[0]]), np.array([POST[2]]))[0], POST[2]))
    kit.lathe([(.0, .0), (.11, .0), (.11, .06), (.06, .12), (.035, .2), (.032, 1.45), (.055, 1.48), (.02, 1.52)], IRON, light=1.7, tight=.7)
    kit.lathe([(.055, 1.52), (.095, 1.80)], WARM, sides=6, tight=.75,
              paint=lambda u, v, p, n: {"rgb": np.where((np.abs(v * 6 % 1 - .5) > .42)[:, None], IRON, CREAM), "glow": np.where(np.abs(v * 6 % 1 - .5) > .42, 0, .75 + .35 * bump(u, .4, .3)), "candle": 1.0 + 0 * u})
    kit.lathe([(.135, 1.79), (.12, 1.83), (.05, 1.91), (.0, 1.97)], IRON, sides=6, tight=.8, light=.8, paint=lambda u, v, p, n: {"rgb": blend(np.broadcast_to(IRON, (len(u), 3)), SNOW, smooth(.2, .4, u))})
    kit.ball((0, 1.36, .02), (.13, .13, .05), PINE, tight=.8, light=.8, paint=lambda u, v, p, n: {"keep": np.hypot(p[:, 0], p[:, 1] - 1.36) > .06, "rgb": blend(np.broadcast_to(GREEN, (len(u), 3)), RED, chance(np.floor(v * 14), np.floor(u * 9)) > .85)})
    kit.place()


def houses(kit, k):
    """Three cottages with thick snow on their roofs."""
    w, h, d = .78, .46, .58
    for number, (at, turn, big) in enumerate(HOUSES):
        kit.size = fine(k, AWAY - at[2])
        kit.place(at, turn, big)

        def wall(u, v, p, n, number=number):
            side = abs(n[0, 0]) > .5
            x, y = (p[:, 2] if side else p[:, 0]), p[:, 1]
            log = np.abs(np.sin(y * 32)) ** .5
            rgb, light, glow, candle = np.broadcast_to(WOOD, (len(u), 3)), .30 + .48 * log, np.zeros(len(u)), np.zeros(len(u))
            for cx in ((-.27, .27) if side else (-.48, .48)):
                a, b = np.abs(x - cx) / .15, np.abs(y - .50) / .17
                pane = (a < 1) & (b < 1)
                bars = pane & ((a < .13) | (b < .11))
                frame = (np.maximum(a, b) < 1.28) & ~pane
                fire = .55 + .45 * np.exp(-(a ** 2 + (b - .4) ** 2))
                rgb = np.where(pane[:, None], np.where(bars[:, None], WOOD * .6, WARM), np.where(frame[:, None], SNOW, rgb))
                glow, light, candle = np.where(pane & ~bars, fire, glow), np.where(pane, .2, np.where(frame, .7, light)), np.where(pane, 2.0 + number, candle)
            if not side and n[0, 2] > 0:
                door = (np.abs(x) < .16) & (y < .62)
                ring = np.hypot(x, y - .45)
                wreath = (ring > .045) & (ring < .10)
                rgb = np.where(door[:, None], np.where(wreath[:, None], GREEN, RED * .8), rgb)
                light = np.where(door, np.where(wreath, .9, .5 + .2 * (np.sin(x * 70) > 0)), light)
            return {"rgb": rgb, "light": light, "glow": glow, "candle": candle}
        kit.box((0, h, 0), (w, h, d), WOOD, wall, "+x-x+z")
        for q in (-1, 1):                                                    # the roof, with a gable at both ends
            def roof(u, v, q=q):
                x = (v - .5) * 2 * (w + .16)
                bulge = .035 * np.sin(v * 9 + q) + .05 * smooth(.8, 1.0, u)
                return np.column_stack([x, 2 * h + .62 - .72 * u - bulge * .6 + .10, q * (.0 + (d + .20) * u + bulge * .5)])
            kit.surface(roof, SNOW, lambda u, v, p, n: {"light": .55 + .25 * cloud(p[:, 0] * 5 + 9, u * 6 + 9) + .25 * smooth(.93, 1, u)}, out=(0, 1, .2 * q))

            def under(u, v, q=q):                                            # the thick edge of the snow, with icicles
                x = (v - .5) * 2 * (w + .16)
                return np.column_stack([x, 2 * h + .62 - .72 - .03 + .10 - u * (.07 + .12 * np.maximum(np.sin(v * 71), 0) ** 6), np.full(len(u), q * (d + .22))])
            kit.surface(under, FROST, out=(0, 0, q), light=.75)

            def gable(u, v, q=q):
                z = (v - .5) * 2 * d * (1 - u)
                return np.column_stack([np.full(len(u), q * w), 2 * h + .62 * u, z])
            kit.surface(gable, WOOD, lambda u, v, p, n: {"light": .30 + .45 * np.abs(np.sin(p[:, 1] * 32)) ** .5}, out=(q, 0, 0), across=True)
        kit.box((.40, 2 * h + .72, -.12), (.10, .30, .10), WINE * 1.4, lambda u, v, p, n: {"light": .5 + .35 * (np.abs(p[:, 1] * 18 % 1 - .5) < .36)}, "+x-x+z")
        kit.box((.40, 2 * h + 1.05, -.12), (.13, .045, .13), SNOW, light=.8)
    kit.place()
    kit.size = fine(k)


def forest(kit, k):
    """Dark firs with snow on them, all round the back, and two rows of mountains."""
    rng = np.random.default_rng(8)
    spots = [(-4.6, -3.0, 1.9), (-4.05, -2.0, 1.5), (4.75, -3.1, 2.1), (4.35, -1.7, 1.45), (-5.0, -5.6, 2.4), (5.6, -6.0, 2.7), (1.35, -7.4, 1.9), (.35, -9.0, 2.3), (-2.5, -8.8, 2.3), (2.3, -9.3, 2.6)]
    spots += [(x + rng.normal(0, .15), -10.2 - rng.random() * 1.6, 2.1 + rng.random() * 1.1) for x in np.arange(-14, 14.1, .78)]
    spots += [(-6.3, -3.4, 2.2), (-7.2, -1.6, 2.0), (6.6, -3.0, 2.3), (7.4, -1.2, 1.9), (-7.6, -5.6, 2.7), (8.0, -5.4, 2.6), (-6.1, -.4, 1.5), (6.3, .2, 1.4)]
    for x, z, tall in spots:
        kit.size = fine(k, AWAY - z)
        y0 = float(ground(np.array([x]), np.array([z]))[0]) - .1
        tiers, seed = 6, rng.random() * 40
        outline = [(.0, .0), (.05, .0), (.05, .12 * tall)]
        for i in range(tiers):
            q = i / tiers
            outline += [(.27 * tall * (1 - q) ** .9 + .02, tall * (.12 + .86 * q)), (.27 * tall * (1 - q) ** .9 * .52, tall * (.12 + .86 * (q + .95 / tiers)))]
        outline += [(.0, tall)]

        def paint(u, v, p, n, seed=seed, y0=y0, tall=tall):
            tier = ((p[:, 1] - y0) / tall - .12) / .86 * 6 % 1
            white = smooth(.40, .62, cloud(v * 26 + seed, tier * 2 + 5) * .6 + tier * .55)
            jag = tier > .16 * chance(np.floor(v * 60), np.floor(p[:, 1] * 9), seed)
            return {"rgb": blend(np.broadcast_to(PINE, (len(u), 3)), SNOW, white * .85), "light": (.22 + .20 * chance(p[:, 0] * 50, p[:, 1] * 50) + .34 * white), "keep": jag}
        kit.lathe(outline, PINE, (x, y0, z), part=(-.27, .27), paint=paint, out=(0, .25, 1))
    for z, high, dim in ((-15.0, 1.15, .42), (-20.0, 2.0, .30)):
        d = AWAY - z
        kit.size = fine(k, d)

        def ridge(u, v, z=z, high=high, d=d):
            x = (v - .5) * d * 1.6
            peak = high * (.35 + .9 * cloud(x * .28 + 30, z) + .28 * cloud(x * .9 + 50, z) + .10 * cloud(x * 2.8 + 70, z)) - 2.1
            return np.column_stack([x, peak - u * 2.6, z + u * 1.2])

        def rock(u, v, p, n, dim=dim):
            q = cloud(p[:, 0] * 1.6 + 60 + u * 3, u * 7 + 3) + .35 * cloud(p[:, 0] * 5 + 60, u * 18 + 3)
            return {"light": dim * (.35 + .85 * smooth(.5, .8, q) * (1 - .5 * u)), "rgb": blend(np.broadcast_to(NIGHT, (len(u), 3)), SNOW, .6 * smooth(.5, .8, q))}
        kit.surface(ridge, SNOW, rock, out=(0, .2, 1), across=True)
    kit.size = fine(k)


# ---------------------------------------------------------------------------------------------------------------
# The tree
# ---------------------------------------------------------------------------------------------------------------
def branches():
    """Every branch: its angle, the height it grows at, how long it is. From the bottom up."""
    out = []
    for i, y in enumerate(LOW + .10 + (TOP - LOW - .20) * np.linspace(0, 1, 23) ** .93):
        r = reach(y - .06)
        many = max(round(5.0 + 8.4 * r / WIDE), 5)
        for j in range(many):
            luck = float(chance(i + 1.0, j + 2.0))
            out.append(((j + .5 * (i % 2) + .35 * (luck - .5)) / many * 2 * np.pi, y + .05 * (luck - .5), r * (.90 + .20 * float(chance(i + 3.0, j + 1.0)))))
    return out


def on_string(p):
    """Which place of the string is next to this point: 0 at the bottom, 1 at the top."""
    a = np.arctan2(p[:, 0], p[:, 2]) / 2 / np.pi
    f = np.clip((p[:, 1] - LOW) / (TOP - LOW - .1), 0, 1) * TURNS
    return np.clip((np.round(f - a) + a) / TURNS, 0, 1)


def bulbs():
    """The string of lamps: place, which of the four colours, how far along."""
    far = np.linspace(0, 1, 4000)
    y = LOW + .02 + far * (TOP - LOW - .16)
    a = far * TURNS * 2 * np.pi
    r = reach(y) * 1.0 + .05
    p = np.column_stack([r * np.sin(a), y - .10 * reach(y), r * np.cos(a)])
    long = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    at = np.arange(.05, long[-1], .148)
    s = np.interp(at, long, far)
    return np.column_stack([np.interp(at, long, p[:, i]) for i in range(3)]), np.arange(len(at)) % 4, s


def fir(kit, _k):
    kit.pipe([(0, -.02, 0), (0, TOP - .1, 0)], .12, BARK, .02, root=0.0, light=.6, hides=1.0)
    kit.lathe([(.0, LOW - .02), (WIDE * .62, LOW + .16), (WIDE * .30, 2.2), (.02, TOP - .1)], PINE, light=.10, tight=1.25,
              paint=lambda u, v, p, n: {"light": .05 + .10 * chance(u * 900, v * 700), "stem": on_string(p), "ry": p[:, 1]})
    tips = []
    for a, y, long in branches():
        ahead, side = np.array([np.sin(a), 0, np.cos(a)]), np.array([np.cos(a), 0, -np.sin(a)])
        lift = .10 + .16 * smooth(2.6, TOP, y)

        def fan(u, v, ahead=ahead, side=side, y=y, long=long, lift=lift):
            c, w = np.clip(u, 0, 1), (v - .5) * 2
            half = (.085 + .32 * long) * (c + .03) ** .55 * (1.02 - c) ** .62 * 1.35
            high = y + lift * long * c - .50 * long * c ** 2 + .12 * long * c ** 5 - .34 * half * w ** 2
            return ahead * (.05 + long * u)[:, None] + side * (half * w)[:, None] + UP * high[:, None]

        def needles(u, v, p, n, long=long, y=y, a=a, ahead=ahead, side=side):
            w = (v - .5) * 2
            twig = u * long / .088 - np.abs(w) * 1.5                         # side twigs run out and forward
            q = twig % 1
            on = np.exp(-((q - .5) / .24) ** 2)
            mid = np.exp(-(w / .10) ** 2)
            keep = np.abs(w) < 1.0 - .42 * np.abs(q - .5) * 2 * smooth(.05, .3, u)
            tip = smooth(.45, 1.0, np.maximum(u, np.abs(w)))
            white = smooth(.62, .74, .55 * cloud(p[:, 0] * 5 + 9, p[:, 2] * 5 + 9) + .45 * cloud(p[:, 0] * 13 + 9, p[:, 2] * 13 + 9) + .10 * on) * smooth(.15, .4, u)
            rgb = blend(blend(np.broadcast_to(PINE, (len(u), 3)), colour("#7fe07a"), tip * .6 * on), BARK, mid * smooth(.7, .2, u) * .7)
            way = ahead * .75 + side * (np.sign(w) * (.9 + .25 * np.sin(twig * 6.3)))[:, None]
            return {"rgb": blend(rgb, SNOW, white), "light": (.30 + .66 * on + .25 * mid) * (.55 + .55 * tip) + .45 * white, "keep": keep, "way": unit(way),
                    "sign": np.where((white < .5) & (on > .35), codes("/")[0], 0) * (chance(u * 77, v * 51) > .35), "ry": np.full(len(u), y), "stem": np.full(len(u), 0.0), "sway": u ** 1.5 * long}
        kit.surface(fan, PINE, needles, out=UP)
        tips.append(ahead * (.05 + long) + UP * (y + (lift - .38) * long))
    kit.pipe([(0, TOP - .25, 0), (0, TOP + .10, 0)], .03, PINE, .02, light=.8, ry=TOP - .3, stem=1.0)
    return np.array(tips)


def decorations(kit, tips):
    """Balls, sweets and bows at the ends of the branches, a ribbon and the wire of the lamps."""
    chosen, colours = [], (RED, GOLD, BLUE, SNOW, PINK, VIOLET, TEAL, RED, GOLD)
    for i in np.argsort(chance(np.arange(len(tips)) + 1.0, 7.0)):
        if all(np.linalg.norm(tips[i] - tips[j]) > .30 for j in chosen) and .58 < tips[i][1] < TOP - .45:
            chosen.append(i)
    for number, i in enumerate(chosen):
        tip, luck = tips[i], float(chance(i + 1.0, 5.0))
        away = unit(tip[None] * [1, 0, 1])[0]
        hang = {"ry": tip[1], "pop": 1.0, "rx": tip[0], "rz": tip[2]}
        if number % 7 == 3:                                                  # a sugar cane
            side = np.array([away[2], 0, -away[0]])
            line = [tip + away * .03 + UP * y + side * x for x, y in ((0, -.24), (0, -.12), (0, -.01), (.03, .045), (.075, .035), (.09, -.02))]
            kit.pipe(spline(line, 30), .021, RED, tight=.62, paint=lambda u, v, p, n: {"rgb": np.where((np.sin(u * 44 + v * 6.3) > 0)[:, None], RED, SNOW), "light": .95 + 0 * u}, glow=.05, **hang)
            continue
        r, rgb = .062 + .045 * luck, colours[number % len(colours)]
        at = tip + away * .035 - UP * (r + .02)

        def paint(u, v, p, n, at=at, r=r, rgb=rgb, number=number):
            y = (p[:, 1] - at[1]) / r
            a = np.arctan2(p[:, 0] - at[0], p[:, 2] - at[2])
            kind = number % 4
            q = (np.abs(y) < .20) if kind == 1 else (np.abs(y - .28 * np.sign(np.sin(a * 5)) * np.abs((a * 5 / np.pi) % 1 - .5)) < .13) if kind == 2 else np.zeros(len(u), bool)
            shine = np.exp(-((n @ unit(np.array([[-.42, .62, .66]]))[0] - 1) / .022) ** 2)
            return {"rgb": blend(blend(np.broadcast_to(rgb, (len(u), 3)), CREAM if kind == 1 else GOLD, q * .85), SNOW, shine), "light": .50 + .45 * smooth(-.6, .8, n[:, 1]) + .4 * shine, "glow": .06 + .75 * shine}
        kit.ball(at, r, rgb, paint, tight=.66, **hang)
        kit.pipe([at + UP * r * .9, at + UP * (r + .03)], .018, GOLD, tight=.5, light=1.1, **hang)

    def ribbon(u, v):
        y = LOW + .10 + u * (TOP - LOW - .45)
        a = -u * 4.6 * 2 * np.pi + 1.0
        r = reach(y) * .99 + .045 + .02 * np.sin(a * 9)
        return np.column_stack([r * np.sin(a), y - .09 * r - .05 * np.abs(np.sin(a * 4.5)) + (v - .5) * .085 * (.5 + .5 * smooth(TOP, 2.0, y)), r * np.cos(a)])
    kit.surface(ribbon, RED, lambda u, v, p, n: {"rgb": np.where((np.abs(v - .5) > .32)[:, None], GOLD, RED), "light": .55 + .40 * np.sin(u * 260) ** 2, "stem": on_string(p), "ry": p[:, 1]}, tight=.85, long=21.0,
                out="round", glow=.05)


def star(kit):
    """Five points, each with a ridge, front and back."""
    kit.place((0, TOP + .32, 0))
    for i in range(5):
        for q in (-1, 1):
            for side in (-1, 1):
                a, b = i * 2 * np.pi / 5, i * 2 * np.pi / 5 + side * np.pi / 5
                tip, dent, ridge = np.array([np.sin(a), np.cos(a), 0]) * .34, np.array([np.sin(b), np.cos(b), 0]) * .145, np.array([0, 0, q * .10])

                def facet(u, v, tip=tip, dent=dent, ridge=ridge):
                    return ridge * (1 - u)[:, None] + (tip * v[:, None] + dent * (1 - v)[:, None]) * u[:, None]
                kit.surface(facet, GOLD, out=(0, 0, q), tight=.72, light=.62 + .38 * (side > 0), glow=(.55 if side > 0 else .36), rgb_=0.0)
    kit.place()


# ---------------------------------------------------------------------------------------------------------------
# The train. Each wagon looks to the right, along x, and stands on the rail at y = 0
# ---------------------------------------------------------------------------------------------------------------
def train(kit):
    t = {"tight": .70}

    def wheels(places, r, car, red=RED):
        for x in places:
            for q in (-1, 1):
                def wheel(u, v, x=x, q=q, r=r):
                    a = v * 2 * np.pi
                    return np.column_stack([x + r * u * np.cos(a), r + r * u * np.sin(a), np.full(len(u), q * .115) + q * .012 * (u > .8)])
                kit.surface(wheel, red, lambda u, v, p, n: {"light": np.where(u > .78, 1.0, np.where((np.abs(v * 6 % 1 - .5) > .32) | (u < .25), .75, .16)), "rgb": np.where((u > .78)[:, None], GOLD, red)},
                            out=(0, 0, q), tight=.6, car=car, spin=1.0, hub=x, hub_y=r)
    # The engine
    kit.pipe([(-.10, .195, 0), (.27, .195, 0)], .098, GREEN, car=0, **t,
             paint=lambda u, v, p, n: {"rgb": np.where((np.abs(u * 3 % 1 - .5) > .42)[:, None], GOLD, GREEN), "light": .65 + .35 * smooth(0, 1, n[:, 1])})
    kit.surface(lambda u, v: np.column_stack([np.full(len(u), .272), .195 + .098 * u * np.sin(v * 6.283), .098 * u * np.cos(v * 6.283)]), IRON, out=(1, 0, 0), car=0, light=.9, **t)
    kit.ball((.285, .215, 0), .036, CREAM, car=0, glow=1.5, tight=.6)
    kit.lathe([(.034, .27), (.030, .36), (.056, .42), (.052, .44), (.0, .43)], RED, (.18, 0, 0), car=0, tight=.62, light=.9)
    kit.lathe([(.040, .27), (.040, .315), (.0, .345)], GOLD, (.04, 0, 0), car=0, tight=.62, light=1.0, glow=.1)

    def cabin(u, v, p, n):
        hole = (np.abs(p[:, 0] + .18) < .055) & (np.abs(p[:, 1] - .315) < .048) & (abs(n[0, 2]) > .5)
        return {"rgb": np.where(hole[:, None], WARM, RED), "glow": np.where(hole, .9, 0), "light": .8 + 0 * u}
    kit.box((-.18, .235, 0), (.088, .155, .112), RED, cabin, car=0, **t)
    kit.box((-.18, .402, 0), (.112, .014, .135), GOLD, car=0, light=.9, **t)
    kit.box((.02, .085, 0), (.27, .022, .098), IRON, car=0, light=.9, **t)
    kit.surface(lambda u, v: np.column_stack([.29 + .085 * u, .10 - .085 * u, (v - .5) * .19 * (1 - .55 * u)]), RED, out=(1, .4, 0), car=0, light=.9, **t)
    wheels((-.17,), .072, 0)
    wheels((.0, .11, .22), .046, 0)
    # Four wagons
    for car, paint in ((1, BLUE), (2, RED), (3, GOLD), (4, VIOLET)):
        def board(u, v, p, n, paint=paint):
            return {"rgb": np.where(((np.abs(p[:, 1] - .20) < .012) | (np.abs(p[:, 0] * 9 % 1 - .5) > .44))[:, None], GOLD, paint), "light": .75 + 0 * u}
        kit.box((0, .145, 0), (.185, .070, .110), paint, board, "+x-x+z-z", car=car, **t)
        kit.box((0, .068, 0), (.20, .012, .095), IRON, car=car, light=.9, **t)
        wheels((-.12, .12), .046, car, IRON * 1.6)
        kit.pipe([(.185, .075, 0), (.30, .075, 0)], .012, IRON, car=car, light=1.2, **t)
    for i in range(16):                                                      # coal, presents, sweets, a little tree
        x, z = (i % 5 - 2) * .072, (i // 5 - 1.2) * .066
        kit.ball((x, .215 + .03 * (i % 3 == 1), z), .036, IRON, car=1, light=.7, tight=.7)
        if i < 11:
            kit.ball((x, .22 + .028 * (i % 2), z), .034, (RED, SNOW, PINK, TEAL)[i % 4], car=3, light=.95, tight=.62)
    for x, h, rgb in ((-.10, .075, TEAL), (.0, .10, PINK), (.105, .06, GREEN)):
        kit.box((x, .20 + h, 0), (.045, h, .07), rgb, lambda u, v, p, n, x=x: {"rgb": np.where((np.abs(p[:, 0] - x) < .011)[:, None], CREAM, rgb), "light": .9 + 0 * u}, "+x-x+y+z-z", car=2, **t)  # noqa: B023
    kit.lathe([(.02, .20), (.02, .25), (.115, .25), (.055, .35), (.085, .35), (.03, .45), (.0, .50)], GREEN, car=4, tight=.7,
              paint=lambda u, v, p, n: {"rgb": np.where((chance(np.floor(u * 22), np.floor(v * 14)) > .82)[:, None], GOLD, GREEN), "light": .55 + .45 * chance(u * 50, v * 70), "glow": .8 * (chance(np.floor(u * 22), np.floor(v * 14)) > .82)})


# ---------------------------------------------------------------------------------------------------------------
# The balloons
# ---------------------------------------------------------------------------------------------------------------
STROKES = {
    "0": [[(.30 * np.sin(a), .56 + .50 * np.cos(a)) for a in np.linspace(0, 2 * np.pi, 13)]],
    "1": [[(-.18, .82), (-.02, .98), (.04, 1.06)], [(.04, 1.06), (.04, .55), (.04, .05)]],
    "2": [[(-.28, .80), (-.19, 1.0), (.0, 1.07), (.20, .99), (.27, .78), (.16, .53), (-.06, .30), (-.27, .08)], [(-.27, .07), (.0, .06), (.29, .07)]],
    "3": [[(-.25, .92), (-.02, 1.07), (.22, .92), (.18, .68), (-.04, .58)], [(-.04, .58), (.22, .48), (.27, .24), (.05, .05), (-.26, .18)]],
    "4": [[(.14, .05), (.14, .55), (.14, 1.05)], [(.14, 1.05), (-.10, .70), (-.30, .34)], [(-.30, .34), (.0, .33), (.30, .34)]],
    "5": [[(.25, 1.05), (.0, 1.05), (-.23, 1.04)], [(-.23, 1.04), (-.25, .82), (-.26, .62)], [(-.26, .62), (.05, .70), (.28, .42), (.08, .06), (-.26, .14)]],
    "6": [[(.20, 1.05), (-.06, .92), (-.24, .62), (-.29, .33), (-.17, .10), (.03, .05), (.23, .14), (.29, .34), (.17, .55), (-.04, .58), (-.24, .44)]],
    "7": [[(-.27, 1.04), (.0, 1.05), (.28, 1.04)], [(.28, 1.04), (.10, .55), (-.06, .05)]],
    "8": [[(.24 * np.sin(a), .82 + .24 * np.cos(a)) for a in np.linspace(0, 2 * np.pi, 11)], [(.29 * np.sin(a), .32 + .27 * np.cos(a)) for a in np.linspace(0, 2 * np.pi, 11)]],
    "9": [[(-.20, .06), (.06, .20), (.24, .50), (.29, .79), (.17, 1.01), (-.03, 1.06), (-.23, .97), (-.29, .78), (-.17, .57), (.04, .54), (.24, .67)]]}
PLACES = ((-1.87, 2.74), (-.99, 2.90), (.99, 2.90), (1.87, 2.74))
FAT = .122


def balloons(k):
    kit = Kit(fine(k) * .94, which=0.0)
    for i, (digit, (x, y)) in enumerate(zip(YEAR, PLACES, strict=True)):
        kit.place((x, y, -.25), 0, 1.03)
        for stroke in STROKES[digit]:
            line = spline([(a, b, 0) for a, b in stroke], 60)
            kit.pipe(line, FAT, GOLD, which=i, paint=lambda u, v, p, n: {"light": .86 + .14 * np.cos(v * 2 * np.pi * 3 + u * 9), "sign": 0 * u})
            for end in (line[0], line[-1]):
                kit.ball(end, FAT, GOLD, which=i, light=.9)
    return kit.all()


# ---------------------------------------------------------------------------------------------------------------
# How much light each lamp of the tree throws on each letter. Worked out once
# ---------------------------------------------------------------------------------------------------------------
def lit_by_tree(d):
    at, group, _s = bulbs()
    p, n = d["p"], d["n"]
    out = np.zeros((len(p), 4), "f4")
    near = np.flatnonzero((np.hypot(p[:, 0], p[:, 2]) < 5.2) & (p[:, 1] < 4.6))
    few, group_ = at[::2].astype("f4"), group[(np.arange(len(at)) // 2 * 2)[::2]]
    colours = (np.arange(len(few)) + group_ * 0) % 4                         # half of the lamps are enough, and all four colours stay
    for i in range(0, len(near), 16000):
        j = near[i:i + 16000]
        a = few[None] - p[j][:, None]
        r2 = (a * a).sum(2) + .006
        w = (.25 + .75 * np.maximum((a * n[j][:, None]).sum(2) / np.sqrt(r2), 0)) / (r2 + .02)
        for g in range(4):
            out[j, g] = w[:, colours == g].sum(1)
    far = smooth(5.2, 4.0, np.hypot(p[:, 0], p[:, 2])).astype("f4")
    return out * (far * .020)[:, None]


def warm_light(d):
    """What the street lamp and the windows throw on the snow around them."""
    p, n = d["p"], d["n"]
    out = np.zeros(len(p), "f4")
    lamps = [(np.array(POST) + [0, 1.66, 0], .85)]
    for at, turn, big in HOUSES:
        for x in (-.48, .48):
            z = 1.1
            lamps.append((np.array([at[0] + big * (x * np.cos(turn) + z * np.sin(turn)), at[1] + .5, at[2] + big * (z * np.cos(turn) - x * np.sin(turn))]), .26))
    for at, much in lamps:
        a = at - p
        r2 = (a * a).sum(1) + .03
        out += much * (.2 + .8 * np.maximum((a * n).sum(1) / np.sqrt(r2), 0)) / (r2 + .12)
    return np.minimum(out, 2.2).astype("f4")


# ---------------------------------------------------------------------------------------------------------------
# From here on everything runs on the graphics card, for all letters at once
# ---------------------------------------------------------------------------------------------------------------
RAMP = codes(".:-=+*coaeS8%#@")
MOON_WAY = unit(np.array([[-.45, .72, .40]]))[0]


def held(lit):
    """What is brighter than the screen can show rises more slowly, so it keeps its colour."""
    bright = lit.max(1)
    return lit * ((np.minimum(bright, .8) + np.maximum(bright - .8, 0) * .40) / np.maximum(bright, .001))[:, None], bright


def written(p, way, size, lit, y, cam, see, show, solid, front=0.0):
    """The last step for all solid things: choose the letter, and put it in its place."""
    xy, near, deep = project(p, cam)
    end, *_ = project(p + way * .02, cam)
    lit, bright = held(lit)
    chosen = look(RAMP, np.rint((.18 + .82 * np.clip(bright, 0, 1) ** .48) * 14 + (y["luck"] - .5) * 1.3).astype(int))
    sign = np.where(y["sign"] > 0, y["sign"], chosen)
    steep = np.minimum(1 / np.maximum(see, .14), 6.0)
    return Loose(xy, size * near, lit, np.where(show & (bright > .0015), sign, 0), end - xy, rank(deep, front), solid, 9 + 300 * size * 1.25 * steep * y["hides"])


def now(t, mouse, cam):
    """What shines at this moment: the four colours, the star, the fireworks, and the lamp of the train."""
    fire, fire_from = np.zeros(3), np.array([0, 4.0, -4.0])
    for age, at, rgb, *_ in (*bursts(t), *lit_by_hand(mouse, mouse.strikes, cam)):
        if 0 < age < 2.4:
            fire += rgb * np.exp(-age * 2.0) * smooth(0, .06, age)
            fire_from = at
    angle = START + travelled(t) + .30 / RAIL
    lamp = np.array([RAIL * np.sin(angle), .24, RAIL * np.cos(angle)])
    a = since(t)
    quiet = 1 - .55 * float(smooth(.2, 1.6, a) * (1 - smooth(FIRE - .1, FIRE + .3, a))) if t >= OUT else 1.0                          # even the moon holds its breath
    return {"t": t, "moon": quiet, "groups": group_light(t), "star": star_light(t), "fire": np.minimum(fire, 1.1), "from": fire_from, "lamp": lamp, "ahead": np.array([np.cos(angle), 0, -np.sin(angle)]),
            "engine": float(smooth(0, .5, t)), "candle": .92 + .05 * np.sin(t * 7) + .03 * np.sin(t * 11.3)}


def shine(p, n, y, state, on):
    """All the light that falls on a letter."""
    g = state["groups"]
    lit = ((.050 + .25 * np.maximum(dot(n, MOON_WAY), 0)) * state["moon"])[:, None] * MOON
    for i in range(4):
        lit = lit + (y[f"g{i}"] * on * g[i])[:, None] * LAMPS[i]
    lit = lit + (y["warm"] * state["candle"])[:, None] * WARM
    a = np.array([0, TOP + .32, .25]) - p
    r2 = dot(a, a)
    lit = lit + ((.25 + .75 * np.maximum(dot(n, a) / np.sqrt(r2), 0)) * state["star"] * .34 / (.35 + r2 * .30))[:, None] * GOLD
    a = state["from"] - p
    lit = lit + (.30 + .70 * np.maximum(dot(n, a) / np.sqrt(dot(a, a)), 0))[:, None] * (state["fire"] * .55)
    d = p - state["lamp"]                                                    # the lamp of the train: a cone in front of it
    f = dot(d, state["ahead"])
    side2 = np.maximum(dot(d, d) - f * f, 0)
    beam = np.exp(-side2 / (.07 + .32 * np.maximum(f, 0)) ** 2) * smooth(-.02, .15, f) * np.exp(-np.maximum(f, 0) * .75) + .25 * np.exp(-dot(d, d) * 5)
    return lit + (beam * state["engine"] * 1.1)[:, None] * CREAM


def hill(y, cam, state):
    """Everything that stands still. It is there once the train has gone past."""
    p, n, t = y["p"], y["n"], state["t"]
    past = float(travelled(t)) - y["when"]
    here, line = smooth(0, .75, past), bump(past, .16, .14) * float(t < 9)
    on = lamps_on(t, .22)
    lit = y["rgb"] * y["light"][:, None] * shine(p, n, y, state, on)
    dim = np.where(y["candle"] > 1.5, .82 + .18 * np.sin(t * .9 + y["candle"] * 2), state["candle"])
    lit = lit + y["rgb"] * (y["glow"] * dim)[:, None]
    twinkle = y["ice"] * np.maximum(np.sin(t * 2.2 + y["luck"] * 60), 0) ** 6
    lit = (lit + twinkle[:, None] * SNOW * .7) * here[:, None] + (line * .22 * y["light"])[:, None] * FROST
    see = -dot(n, unit(p - cam[0]))
    see = np.where(y["hides"] > .5, see, np.maximum(see, .4))
    show = (see > .015) & (here > .01)
    return written(p, y["way"], y["size"], lit, y, cam, see, show, show & (y["hides"] > .5))


def tree(y, cam, state):
    """The branches grow out of the stem when the light comes past, and things pop out at their ends."""
    t = state["t"]
    s = y["s"]
    age = t - CLIMB - s * CLIMBS + .12
    grow = smooth(0, .75, age)
    pop = np.clip((age - .35) / .42, 0, 1)
    pop = pop * (1 + 1.1 * (1 - pop) * pop * 2)                              # a little too far, and back
    size = np.where(y["pop"] > .5, pop, grow)
    root = np.column_stack([y["rx"], y["ry"], y["rz"]])
    p = root + (y["p"] - root) * size[:, None]
    wind = .010 * np.sin(t * 1.1 + p[:, 0] * 1.4 + p[:, 1]) + .005 * np.sin(t * 2.3 + p[:, 2] * 3)
    p = p + np.column_stack([wind * (y["sway"] + .3), wind * y["sway"] * .8, wind * 0])
    on = lamps_on(t, s)
    lit = y["rgb"] * y["light"][:, None] * shine(p, y["n"], y, state, on) + y["rgb"] * (y["glow"] * (.12 + .88 * on))[:, None]
    lit = lit + (bump(age, .22, .20) * .55 * y["light"])[:, None] * GOLD
    see = -dot(y["n"], unit(p - cam[0]))
    see = np.where(y["leaf"] > .5, np.maximum(np.abs(see), .25), see)
    show = (see > .02) & (size > .04)
    return written(p, y["way"], y["size"] * np.minimum(size * 1.4, 1), lit, y, cam, see, show, show & (y["hides"] > .5) & (size > .5))


def star_top(y, cam, state):
    t = state["t"]
    size = smooth(STAR - .5, STAR + .1, t)
    middle = np.array([0, TOP + .32, 0])
    turn = .35 * np.sin(t * .7)
    c, s = np.cos(turn), np.sin(turn)
    a, n = y["p"] - middle, y["n"]
    p = middle + np.column_stack([a[:, 0] * c + a[:, 2] * s, a[:, 1], a[:, 2] * c - a[:, 0] * s]) * (size * (1 + .10 * min(state["star"], 3)))
    n = np.column_stack([n[:, 0] * c + n[:, 2] * s, n[:, 1], n[:, 2] * c - n[:, 0] * s])
    lit = y["rgb"] * (y["light"] * .25 + y["glow"] * np.minimum(state["star"], 2.2) * 1.15)[:, None]
    see = -dot(n, unit(p - cam[0]))
    show = (see > .02) & (size > .05)
    return written(p, y["way"], y["size"], lit, y, cam, see, show, show, .05)


def engine_frame(t):
    """Where each wagon is, and which way it goes."""
    a = START + travelled(np.asarray(t)) - np.arange(CARS) * .272
    return a


def wagons(y, cam, state):
    t = state["t"]
    a = engine_frame(t).astype("f4")
    ax, ay = look(np.cos(a), y["car"]), look(np.sin(a), y["car"])            # forward is (cos, 0, -sin), outwards is (sin, 0, cos)
    turn = -float(travelled(t)) * RAIL / .055
    c, s = np.cos(turn), np.sin(turn)
    q, m = y["p"], y["n"]
    dx, dy = q[:, 0] - y["hub"], q[:, 1] - y["hub_y"]
    x = np.where(y["spin"] > .5, y["hub"] + dx * c - dy * s, q[:, 0])
    h = np.where(y["spin"] > .5, y["hub_y"] + dx * s + dy * c, q[:, 1])
    out, h = RAIL + q[:, 2], h + .05 + .003 * np.sin(t * 17 + y["car"] * 2)
    p = np.column_stack([out * ay + x * ax, h, out * ax - x * ay])
    n = np.column_stack([m[:, 2] * ay + m[:, 0] * ax, m[:, 1], m[:, 2] * ax - m[:, 0] * ay])
    w = y["way"]
    way = np.column_stack([w[:, 2] * ay + w[:, 0] * ax, w[:, 1], w[:, 2] * ax - w[:, 0] * ay])
    lamp = shine(p, n, y, {**state, "engine": 0.0}, 0.0)
    on = lamps_on(t, .2)
    glow = np.maximum(dot(n, unit(np.array([[0, 1.0, 0]]))[0]) * .4 + .6 - .4 * m[:, 2], 0) * on * .40       # what the tree throws on it
    lit = y["rgb"] * (y["light"][:, None] * (lamp * 1.5 + glow[:, None] * WARM + .10) + y["glow"][:, None]) * state["engine"]
    see = -dot(n, unit(p - cam[0]))
    show = see > .02
    return written(p, way, y["size"], lit, y, cam, see, show, show, .06)


def year(y, cam, state):
    """The sparks of the fireworks come together. Shiny foil: it mirrors a dark sky, a bright band, and the lamps below."""
    t = state["t"]
    age, much = year_there(t)
    luck, late = y["luck"], chance(y["luck"] * 77, 3.0)
    q = smooth(0, 1, (age - late * .9 - y["which"] * .22) / 1.0)
    b = luck * 6.283 * 7
    start = np.column_stack([y["p"][:, 0] * .3 + (1.0 + 1.6 * late) * np.cos(b), 4.0 + .9 * np.sin(b), -1.5 + 1.0 * np.cos(b * 1.7)])
    float_ = .028 * np.sin(t * .9 + y["which"] * 1.7)
    p = start + (y["p"] - start) * q[:, None]
    p = p + np.column_stack([.5 * float_ * q, float_ * q - (1 - much) * (.3 + luck) * 1.2 + .35 * q * (1 - q), 0 * q])
    d = unit(p - cam[0])
    n = y["n"]
    see = -dot(n, d)
    up = d[:, 1] + 2 * see * n[:, 1]                                         # where a mirror there would look: up or down
    side = d[:, 0] + 2 * see * n[:, 0]
    tone = .40 + .62 * smooth(.02, .16, up) * smooth(.80, .45, up) + .95 * bump(up, .62, .055) + .28 * smooth(-.35, -.75, up) + .22 * bump(side, .72, .10)
    rgb = blend(blend(0 * n + AMBER * .75, GOLD, smooth(.25, .65, tone)), CREAM, smooth(.95, 1.5, tone))
    fire = state["fire"]
    lit = rgb * (y["light"] * tone * (.62 + .10 * state["star"]))[:, None] + (.16 * smooth(.2, .9, up))[:, None] * fire
    lit = lit * smooth(.7, 1.0, q)[:, None] + (np.where(age > late * .9, 1.0, 0.0) * (1 - smooth(.7, 1.0, q)) * np.where((luck * 53) % 1 > .72, .55, 0.0))[:, None] * GOLD
    glitter = np.maximum(np.sin(t * 3.1 + luck * 120), 0) ** 60 * smooth(.9, 1, q)
    lit = (lit + (glitter * .8)[:, None] * CREAM) * smooth(0, .3, much - luck * .7 * float(much < 1))[:, None]
    see = np.where(q > .98, see, .5)
    show = (see > .02) & (age > late * .9) & (much > .01)
    return written(p, y["way"], y["size"], lit, y, cam, see, show, show & (q > .98) & (much > .9), .0)


def string(y, cam, state):
    """The lamps themselves, a little way round each of them."""
    t = state["t"]
    on = lamps_on(t, y["s"]) * look(state["groups"].astype("f4"), y["group"])
    there = smooth(0, .1, (t - CLIMB) / CLIMBS - y["s"])
    head = bump((t - CLIMB) / CLIMBS - y["s"], -.002, .007) * float(t < STAR + .3)
    xy, near, deep = project(y["p"], cam)
    rgb = look(LAMPS.astype("f4"), y["group"])
    lit = rgb * (.10 * there + 1.05 * on)[:, None] + (on * .35 * y["core"])[:, None] * CREAM + (head * 1.3)[:, None] * CREAM
    return Loose(xy, y["size"] * near * (1 + 1.2 * head), lit, np.where(there + head > .02, y["sign"], 0), xy * 0, rank(deep, .10), False, 14)


# ---------------------------------------------------------------------------------------------------------------
# The sky: stars, fireworks, snow and steam. Few enough to work out here
# ---------------------------------------------------------------------------------------------------------------
KEEP, RAYS, TAIL = 7, 150, 8
GRAND = np.array([0, .42, .8, 1.35, 1.8, 2.5, 3.3, 4.3, 5.4, 6.7, 8.2, 9.8, 11.6])
golden = np.arange(RAYS) + .5
BALL = np.column_stack([np.cos(golden * 2.39996) * np.sqrt(1 - (1 - 2 * golden / RAYS) ** 2), 1 - 2 * golden / RAYS, np.sin(golden * 2.39996) * np.sqrt(1 - (1 - 2 * golden / RAYS) ** 2)])


def bursts(t):
    """The rockets in the air now: how old, where, which colour, which kind, how big. Below 0 it is still on its way up."""
    a = since(t) - FIRE if t >= OUT else -9.0
    if a < -1 and t < OUT + ROUND * .5:
        return []
    turn = np.floor((t - OUT) / ROUND)
    rest = np.arange(int((ROUND - FIRE - 14) / 3.4)) * 3.4 + 14.5            # later one now and then
    begin = np.concatenate([GRAND, rest])
    out = []
    for i in np.flatnonzero((a - begin > -.8) & (a - begin < 3.0))[-KEEP:]:
        c = [float(chance(i + 1.0, turn % 40 + 1, q)) for q in (3.0, 5.0, 7.0, 9.0, 11.0)]
        side = 1 if (i + turn) % 2 else -1
        at = np.array([0, 4.7, -2.0]) if i == 0 else np.array([side * (1.0 + 2.3 * c[0]), 3.3 + 1.5 * c[1], -5.0 - 1.5 * c[2]])
        out.append((a - begin[i], at, FIREWORKS[int(c[3] * 6.99)] if i else GOLD, i % 3, 1.05 + .75 * c[4] + .5 * (i == 0)))
    return out


def lit_by_hand(mouse, clicks, cam):
    """Every click is a rocket that goes off right there."""
    out = []
    for age, x, y in clicks:
        if age < 3.0:
            luck = int(abs(x * 7919 + y * 104729) * 100)
            out.append((age, craft.reached(cam, x, y, LENS, deep=AWAY + 1.5), FIREWORKS[luck % 7], luck % 3, .85 + .1 * (luck % 5)))
    return out


def fireworks(t, cam, k, mouse):
    many = KEEP + len(mouse.last())
    ps, cs, ss = np.zeros((many, RAYS * TAIL, 3)), np.zeros((many, RAYS * TAIL, 3)), np.zeros((many, RAYS * TAIL))
    late = np.tile(np.arange(TAIL), RAYS)
    ray = np.repeat(BALL, TAIL, axis=0)
    luck = np.repeat(chance(np.arange(RAYS) + 1.0, 4.0), TAIL)
    for i, (age, at, rgb, kind, big) in enumerate((*bursts(t), *lit_by_hand(mouse, mouse.clicks, cam))):
        if age < 0:                                                          # on its way up
            q = np.clip(1 + age / .8, 0, 1) - late * .035
            p = np.column_stack([at[0] * (.75 + .25 * q), at[1] - (1 - q) ** 2 * 3.6, np.full(len(q), at[2])]) + ray * .02
            light = np.where((luck < .16) & (q > 0), .7 * (1 - late / TAIL), 0)
            ps[i], cs[i], ss[i] = p, light[:, None] * CREAM, .05
            continue
        d = ray.copy()
        if kind == 1:                                                        # a ring round a ball
            flat = luck < .45
            d[flat] = unit(d[flat] * [1, .12, 1]) * 1.25
            d[~flat] *= .62
        slow, fall, long = ((2.3, .22, .040), (2.3, .22, .040), (1.35, .42, .085))[kind]
        q = np.maximum(age - late * long * (1 + .4 * age), 0)
        p = at + d * (big * (1 - np.exp(-slow * q)))[:, None] * (.92 + .16 * luck[:, None]) - UP * (fall * q ** 2)[:, None]
        light = np.exp(-age * (1.25 if kind != 2 else .85)) * (1 - late / TAIL) ** 1.3 * (1.5 if age < .25 else 1.0) * smooth(3.0, 2.3, age)
        crackle = np.where(age > 1.0, .45 + 1.1 * (np.sin(age * 40 + luck * 200) > .2), 1.0)
        tint = blend(np.broadcast_to(rgb if kind != 1 else FIREWORKS[2], (len(d), 3)), rgb, (luck < .45) if kind == 1 else np.ones(len(d)))
        tint = blend(tint, CREAM, np.clip(.75 - age * 1.6, 0, 1) * (late < 3))
        ps[i], cs[i], ss[i] = p, tint * (light * crackle * 1.15)[:, None], .062 - .004 * late
    p, rgb, size = ps.reshape(-1, 3), cs.reshape(-1, 3), ss.reshape(-1)
    xy, near, deep = project(p, cam)
    sign = codes("*+x:.'..")[np.tile(late, many)]
    return Loose(xy, size * max(k, .5) ** .5 * near * 1.35, rgb, np.where(rgb.max(1) > .02, sign, 0), np.zeros((len(p), 3)), rank(deep), False, 9)


def sky(t, cam, k):
    """Stars far away, and a shooting star of light round the top of the tree."""
    i = np.arange(420)
    x, y = 26 * (chance(i + 1.0, 61) - .5), 1.0 + 10.5 * chance(i + 1.0, 62)
    p = np.column_stack([x, y, np.full(420, -22.0)])
    big = chance(i + 1.0, 63)
    light = (.10 + .75 * big ** 5) * (.75 + .25 * np.sin(t * (1 + big * 2) + i)) * float(smooth(0, 2.5, t))
    xy, near, deep = project(p, cam)
    stars = Loose(xy, (.055 + .075 * big ** 6) * near, light[:, None] * blend(np.broadcast_to(MOON, (420, 3)), CREAM, chance(i + 1.0, 64)), codes("..+*")[(big ** 3 * 3.99).astype(int)], np.zeros((420, 3)), rank(deep), False, 9)
    # Rays of the star
    much = star_light(t)
    a, r = np.repeat(np.arange(16), 14) * np.pi / 8 + .12 * np.sin(t * .5), np.tile(np.arange(14), 16)
    far = .42 + r * .052 * (1 + .55 * (np.repeat(np.arange(16), 14) % 2 == 0)) * (.8 + .35 * min(much, 2.6))
    p = np.array([0, TOP + .32, .02]) + np.column_stack([np.sin(a) * far, np.cos(a) * far, a * 0])
    light = np.minimum(much, 2.8) * .34 * np.exp(-r * .21) * (.75 + .25 * np.sin(t * 5 + a * 3 - r))
    xy, near, deep = project(p, cam)
    rays = Loose(xy, .046 * near, light[:, None] * GOLD, np.where(light > .02, codes("-")[0], 0), np.column_stack([np.sin(a), np.cos(a), a * 0]), rank(deep, .1), False, 9)
    return stars, rays


def snowfall(t, cam, k):
    i = np.arange(620)
    b, c, e = (chance(i + 1.0, q) for q in (21, 22, 23))
    z = -7 + 14.5 * b
    wide = .46 * (AWAY - z)
    x = ((c + t * (.006 + .012 * e)) % 1 - .5) * 2 * wide + .16 * np.sin(t * .8 + e * 30)
    y = 5.6 - ((e + t * (.055 + .045 * c)) % 1) * 6.4
    p = np.column_stack([x, y, z])
    light = (.30 + .5 * c) * float(smooth(0, 1.2, t)) * smooth(-.1, .3, y - ground(x, z)) * smooth(5.6, 5.0, y)
    xy, near, deep = project(p, cam)
    return Loose(xy, (.026 + .022 * c * c) * near, light[:, None] * SNOW, codes(".*+'")[(b * 97 % 1 * 3.99).astype(int)], np.zeros((620, 3)), rank(deep), False, 9)


def steam(t, cam, k):
    """Steam behind the engine, and smoke from the chimneys."""
    i = np.arange(26)
    age = (i / 26 + t * .42) % 1 * 2.4
    born = t - age
    a = START + travelled(np.maximum(born, 0)) + .18 / RAIL
    puff = np.column_stack([RAIL * np.sin(a), .50 + .55 * age ** .8, RAIL * np.cos(a)]) + np.column_stack([.10 * age, 0 * age, 0 * age])
    show = (born > .2) * smooth(2.4, .8, age) * smooth(0, .12, age)
    j, m = (q.ravel() for q in np.meshgrid(i, np.arange(22)))
    w = m * 2.39996 + j
    r = (.035 + .085 * age[j]) * np.sqrt((m + .5) / 22)
    p1 = puff[j] + np.column_stack([r * np.cos(w), r * np.sin(w) * .8, r * np.sin(w * 1.7)])
    l1 = show[j] * (.17 + .12 * np.sin(w))
    parts = [(p1, l1, np.full(len(p1), .040))]
    for number, (at, turn, big) in enumerate(HOUSES):
        m = np.arange(150)
        q = (chance(m + 1.0, number + 2.0) + t * .10) % 1
        r = .03 + .22 * q
        w = m * 2.4
        x0, z0 = .40, -.18
        base = np.array([at[0] + big * (x0 * np.cos(turn) + z0 * np.sin(turn)), at[1] + big * 2.05, at[2] + big * (z0 * np.cos(turn) - x0 * np.sin(turn))])
        p = base + np.column_stack([r * np.cos(w) + .45 * q ** 1.6 + .07 * np.sin(q * 9 - t), 1.35 * q, r * np.sin(w)])
        parts.append((p, .20 * smooth(1, .35, q) * smooth(0, .08, q) * float(smooth(6.5, 9, t)), np.full(150, .055)))
    p, light, size = (np.concatenate(q) for q in zip(*parts, strict=True))
    xy, near, deep = project(p, cam)
    return Loose(xy, size * near, light[:, None] * FROST, np.where(light > .01, codes("oc~o")[(np.arange(len(p)) % 4)], 0), np.zeros((len(p), 3)), rank(deep, .05), False, 9)


# ---------------------------------------------------------------------------------------------------------------
# Putting it together, 60 times a second
# ---------------------------------------------------------------------------------------------------------------
def with_light(d):
    g = lit_by_tree(d)
    for i in range(4):
        d[f"g{i}"] = g[:, i]
    d["warm"] = warm_light(d)
    return d


@kept
def plan(k):
    k = max(k, .42)
    still = Kit(fine(k), ice=0.0, candle=0.0)
    for part in (snow, rails, presents, snowman, lamp_post, houses, forest):
        part(still, k)
    a = with_light(still.all())
    p = a["p"]
    r = np.hypot(p[:, 0], p[:, 2])
    a["when"] = ((np.arctan2(p[:, 0], p[:, 2]) - START) % (2 * np.pi) * .90 + .10 * np.maximum(r - 2.4, 0) ** .8 + .55 * cloud(p[:, 0] * 1.3 + 30, p[:, 2] * 1.3 + 30) + .30 * a["luck"] - .30).astype("f4")
    grown = Kit(fine(k), rx=0.0, ry=0.0, rz=0.0, stem=-1.0, root=0.0, pop=0.0, sway=0.0, leaf=0.0)
    tips = fir(grown, k)
    needles = sum(len(q["p"]) for q in grown.rows)
    decorations(grown, tips)
    b = with_light(grown.all())
    b["leaf"][:needles] = 1.0
    root = np.column_stack([b["rx"], b["ry"], b["rz"]])
    b["s"] = on_string(np.where(b["pop"][:, None] > .5, root, b["p"])).astype("f4")
    # A branch grows as one piece: everything on it waits for its own middle
    cars = Kit(fine(k) * .95, car=0.0, spin=0.0, hub=0.0, hub_y=0.0)
    train(cars)
    c = cars.all()
    c["car"] = c["car"].astype("i4")
    for q in ("g0", "g1", "g2", "g3", "warm"):
        c[q] = np.zeros(len(c["luck"]), "f4")
    top = Kit(fine(k) * .95, rgb_=0.0)
    star(top)
    at, group, s = bulbs()
    m = 5                                                                    # each lamp is a few letters: a bright middle, and light around it
    w = np.arange(m) * 2 * np.pi / (m - 1)
    ring = np.column_stack([np.cos(w), np.sin(w), 0 * w]) * np.where(np.arange(m) == 0, 0, .026)[:, None]
    lamps = {"p": (at[:, None] + ring[None]).reshape(-1, 3).astype("f4"), "group": np.repeat(group, m).astype("i4"), "s": np.repeat(s, m).astype("f4"), "core": np.tile((np.arange(m) == 0) * 1.0, len(at)).astype("f4"),
             "size": np.tile(np.where(np.arange(m) == 0, .062, .036), len(at)).astype("f4"), "sign": np.tile(np.where(np.arange(m) == 0, codes("@")[0], codes("o")[0]), len(at)).astype("i4")}
    return on_card({"hill": a, "tree": b, "train": c, "star": top.all(), "year": balloons(k), "lamps": lamps})


def draw(t, mouse, k):
    p, t, mouse = plan(k), float(t), touch(mouse)
    cam = camera(t, mouse)
    state = now(t, mouse, cam)
    stars, rays = sky(t, cam, k)
    layers = [stars, hill(p["hill"], cam, state), tree(p["tree"], cam, state), string(p["lamps"], cam, state), wagons(p["train"], cam, state), star_top(p["star"], cam, state), year(p["year"], cam, state), rays,
              fireworks(t, cam, k, mouse), snowfall(t, cam, k), steam(t, cam, k)]
    return Stack(layers, step=.0150 * k, give=(.05, .08, .55, .6, .06, .1, .3, .3, .4))


#> 14.2
scene = Scene(seconds=SECONDS, background="black", letters=70)
hilltop = scene.add(Letters(draw=draw, plan=plan, finest=.42))
scene.mouse.follow(hilltop)
scene.camera.place(at=(0, 0, 7), look=(0, 0, 0), zoom=20.25)
scene.ending("dissolve", over=1.2)
scene.play()
