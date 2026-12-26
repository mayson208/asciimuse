"""A sports car at night, first drawn by the wind and then written out letter by letter.

It is dark, and there is only air. The air bends round something that is not there yet. Then the car writes itself into that
shape, from the nose to the tail. Lamps come on overhead, the flat six starts, and it pulls away through a tunnel. At speed the skin turns to
glass: six pistons, the gearbox, the cage, the radiator that fills the nose. Then it closes, the wing opens, and it drives on.

How the script works: the body is one smooth surface through 184 measured points (NET), eight lines from nose to tail. build()
puts letters on that surface once, and decides for each what it is: paint, glass, carbon, a gap between two panels, a lamp.
Everything bolted to it is made with a small building kit. draw() then only moves the camera and the light. Paint is a mirror: for every
letter we follow the line of sight as it bounces off the car, and look which lamp in the tunnel it hits. So the light runs over the
body as it does over a real one.

All measures are in metres. x runs from nose to tail (the nose is at -2.31), y up from the road, z towards the side we look at.
"""
import numpy as np

from asciimuse import Letters, Loose, Scene, Stack, look, on_card
from asciimuse.craft import (
    blend,
    bump,
    chance,
    cloud,
    codes,
    colour,
    dot,
    felt,
    kept,
    smooth,
    sparks,
    touch,
    unit,
)

SECONDS = 20

# ---------------------------------------------------------------------------------------------------------------
# The story, in seconds
# ---------------------------------------------------------------------------------------------------------------
WRITE = (2.4, 5.6)                                                           # the car writes itself, nose to tail
#> 0.2 4
LAMPS = 5.2                                                                  # the lamps overhead come on, one after the other
EYES = 6.5                                                                   # headlights
START = 7.3                                                                  # the engine catches
ROLL = 7.9                                                                   # and it pulls away
SHIFTS = [9.7, 11.0, 16.6]                                                   # a gear up: a flame, and the car nods
GLASS = (11.3, 12.7, 15.2, 16.3)                                             # the skin turns to glass from nose to tail, and closes again
AGAIN = 24.0                                                                 # live, that comes back every so many seconds
WING = 16.4                                                                  # the wing opens: less drag

# ---------------------------------------------------------------------------------------------------------------
# Colours. Change PAINT and TRIM for another car.
# ---------------------------------------------------------------------------------------------------------------
PAINT, TRIM = colour("#dfe8f5"), colour("#ff1626")
CARBON, RUBBER, STEEL, GOLD = colour("#8492ac"), colour("#8490a8"), colour("#c9d6ea"), colour("#ffc04a")
COOL, ICE, EMBER, HOT = np.array([.80, .93, 1.18]), colour("#5aa8ff"), colour("#ff2a10"), colour("#ff8a1e")
CHALK = np.array([1.0, 1.0, 1.0])
AIR, STONE = colour("#4f9dff"), colour("#8ea2c8")

# What shines by itself: every letter may hang on one of these
NONE, HEAD, TAIL, CABIN, CORE, PIPE, SPARK_1, SPARK_2, SPARK_3, SPARK_4, SPARK_5, SPARK_6, MARK = range(13)

# What moves as a whole
BODY, WHEEL_FL, WHEEL_FR, WHEEL_RL, WHEEL_RR, FLAP, PISTON_1, PISTON_2, PISTON_3, PISTON_4, PISTON_5, PISTON_6, FAN, CRANK = range(14)
FRONT_AXLE, REAR_AXLE, FRONT_R, REAR_R = -1.254, 1.203, .350, .367
BORES = [1.44, 1.62, 1.80]                                                   # the cylinders, three on each side
ENGINE_Y = .43
PIVOT = np.zeros((14, 3))
PIVOT[WHEEL_FL], PIVOT[WHEEL_FR] = (FRONT_AXLE, FRONT_R, .80), (FRONT_AXLE, FRONT_R, -.80)
PIVOT[WHEEL_RL], PIVOT[WHEEL_RR] = (REAR_AXLE, REAR_R, .78), (REAR_AXLE, REAR_R, -.78)
PIVOT[FLAP], PIVOT[FAN], PIVOT[CRANK] = (1.98, 1.222, 0), (2.02, .56, 0), (0, ENGINE_Y, 0)
RIDES = np.array([1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1.0])               # the wheels stay on the road when the body nods


# ---------------------------------------------------------------------------------------------------------------
# How fast, and how far
# ---------------------------------------------------------------------------------------------------------------
def gather(rate, until=60.0):
    """Add up a speed over time. After the end it goes on evenly."""
    t = np.linspace(0, until, 6001)
    v = rate(t)
    s = np.concatenate([[0], np.cumsum((v[1:] + v[:-1]) / 2 * np.diff(t))])
    return lambda q: float(np.interp(q, t, s) + max(q - until, 0) * v[-1])


#> 6 3
def pace(t):
    """Metres a second."""
    return 11.5 * smooth(ROLL, ROLL + 5, t) + 6.5 * bump(t, 17.6, 1.3)


def revs(t):
    """From standing to 9,000 a minute, as a number from 0 to 1. It drops with every gear."""
    r = .16 * smooth(START, START + .15, t) + .34 * bump(t, START + .3, .16) + .70 * smooth(ROLL, SHIFTS[0], t)
    for s in SHIFTS:
        r = r - .30 * smooth(s, s + .08, t) + .28 * smooth(s + .1, s + 1.5, t)
    return np.clip(r, 0, 1)


far_ = gather(pace)
turns_ = gather(lambda t: 26 * revs(t))                                      # the crank, slowed down so that you can follow it
rolls_ = gather(lambda t: 8.5 * smooth(ROLL, ROLL + 2.5, t))                 # the wheels too


FEELS = {"hand": touch((0, 0))}                                              # what the hand does now, see draw()


def blip():
    """A click is a foot on the pedal: the headlights flash, and a flame comes out of the pipes."""
    return float(felt(FEELS["hand"], .05, .28, strikes=True).max())


def flame(t):
    """The pop from the pipes at a gear change. Live it comes with the glass."""
    late = [SECONDS + (np.floor((t - SECONDS) / AGAIN) + .74) * AGAIN] if t > SECONDS + 1 else []
    return max(float(sum(smooth(s, s + .03, t) * np.exp(-max(t - s, 0) * 5.0) for s in [START + .16, *SHIFTS, *late])), 1.1 * blip())


def glass(t):
    """Two edges that travel along the car: up to the first the skin is clear, from the second it is closed again."""
    a, b, c, d = GLASS
    if t > SECONDS + 1:
        a, b, c, d = (SECONDS + (np.floor((t - SECONDS) / AGAIN) + q) * AGAIN for q in (.42, .49, .74, .80))
    return -2.7 + 5.4 * float(np.clip((t - a) / (b - a), 0, 1)), -2.7 + 5.4 * float(np.clip((t - c) / (d - c), 0, 1))


# ---------------------------------------------------------------------------------------------------------------
# The body. Eight lines from the lower lip of the nose, over the car, to the lower edge of the tail. Measured from the car.
# ---------------------------------------------------------------------------------------------------------------
def table(text):
    return np.array([[float(v) for v in row.split()] for row in text.strip().splitlines()])


NET = np.stack([table("""
-2.20 -2.27 -2.305 -2.25 -2.05 -1.77 -1.45 -1.15 -.89 -.55 -.20 .15 .55 .95 1.30 1.65 1.93 2.06 2.14 2.225 2.258 2.25 2.13
-2.19 -2.255 -2.29 -2.235 -2.04 -1.77 -1.45 -1.15 -.885 -.545 -.195 .15 .55 .95 1.30 1.65 1.93 2.05 2.13 2.215 2.25 2.24 2.12
-2.10 -2.15 -2.18 -2.14 -1.97 -1.75 -1.45 -1.15 -.86 -.52 -.17 .15 .55 .95 1.30 1.65 1.93 2.04 2.11 2.18 2.21 2.20 2.09
-2.01 -2.055 -2.08 -2.05 -1.90 -1.71 -1.43 -1.14 -.86 -.54 -.20 .15 .55 .95 1.30 1.64 1.88 1.99 2.06 2.12 2.15 2.14 2.04
-1.89 -1.93 -1.95 -1.92 -1.80 -1.64 -1.41 -1.13 -.86 -.54 -.20 .15 .55 .95 1.30 1.61 1.80 1.90 1.96 2.01 2.03 2.02 1.93
-1.78 -1.82 -1.84 -1.83 -1.72 -1.58 -1.38 -1.12 -.86 -.54 -.20 .15 .55 .95 1.30 1.57 1.73 1.81 1.86 1.89 1.90 1.88 1.80
-1.72 -1.75 -1.76 -1.75 -1.66 -1.54 -1.36 -1.11 -.86 -.54 -.20 .15 .55 .95 1.28 1.53 1.67 1.75 1.79 1.815 1.82 1.80 1.74
-1.69 -1.69 -1.68 -1.66 -1.60 -1.50 -1.34 -1.10 -.86 -.54 -.20 .15 .55 .95 1.26 1.49 1.61 1.68 1.71 1.73 1.735 1.735 1.71"""), table("""
.11 .28 .44 .525 .60 .685 .765 .83 .88 1.055 1.215 1.282 1.265 1.17 1.08 .955 .86 .81 .745 .665 .59 .36 .15
.11 .28 .44 .525 .60 .685 .765 .83 .88 1.05 1.205 1.272 1.255 1.16 1.07 .945 .855 .807 .743 .665 .59 .36 .15
.11 .28 .44 .525 .605 .69 .765 .83 .875 1.03 1.165 1.215 1.195 1.105 1.015 .905 .835 .80 .742 .665 .59 .36 .15
.11 .28 .44 .525 .635 .742 .812 .852 .872 .872 .875 .88 .885 .91 .935 .875 .81 .78 .735 .665 .59 .36 .15
.11 .27 .43 .52 .665 .795 .847 .853 .835 .815 .815 .82 .83 .86 .875 .835 .785 .765 .725 .66 .585 .36 .15
.11 .24 .38 .47 .61 .705 .738 .742 .735 .715 .71 .71 .715 .74 .76 .735 .705 .69 .665 .625 .56 .34 .15
.11 .20 .29 .35 .42 .46 .48 .47 .45 .43 .42 .42 .43 .47 .50 .49 .47 .46 .44 .42 .38 .27 .15
.11 .11 .11 .11 .11 .12 .13 .14 .15 .15 .15 .15 .15 .15 .15 .15 .15 .15 .15 .15 .15 .15 .15"""), table("""
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
.30 .30 .30 .29 .27 .28 .30 .32 .34 .33 .30 .29 .285 .28 .27 .26 .26 .27 .29 .30 .30 .30 .30
.56 .56 .56 .54 .50 .53 .57 .62 .665 .62 .565 .545 .535 .515 .49 .47 .46 .48 .52 .54 .55 .55 .54
.69 .69 .69 .67 .62 .625 .66 .71 .755 .77 .775 .775 .775 .745 .70 .66 .63 .63 .65 .67 .68 .68 .67
.78 .79 .80 .785 .735 .745 .775 .81 .825 .835 .84 .842 .845 .855 .84 .80 .765 .765 .775 .785 .79 .79 .78
.85 .865 .875 .875 .87 .885 .905 .905 .88 .875 .875 .877 .885 .915 .93 .915 .89 .875 .87 .865 .86 .86 .85
.87 .885 .895 .90 .905 .915 .93 .925 .875 .855 .855 .86 .88 .935 .95 .94 .915 .90 .895 .89 .885 .88 .86
.875 .885 .89 .895 .905 .91 .92 .91 .875 .865 .865 .87 .885 .925 .935 .925 .91 .90 .895 .89 .885 .88 .865""")], -1)
LINES, STATIONS = NET.shape[:2]


def basis(x, n):
    """How much each of n points pulls on a smooth curve at x."""
    i = np.clip(np.floor(x).astype(int), 0, n - 2)
    f = x - i
    out, row = np.zeros((len(x), n + 2)), np.arange(len(x))
    for j, w in enumerate(((1 - f) ** 3, 3 * f ** 3 - 6 * f ** 2 + 4, -3 * f ** 3 + 3 * f ** 2 + 3 * f + 1, f ** 3)):
        out[row, i + j] += w / 6
    return out


def pull(x, n, calm, middle=0):
    """The curve goes through the measured points as well as a calm curve can: paint shows every ripple. middle: 1 for what is
    level at the middle of the car, -1 for what goes through zero there. So both halves meet without a fold."""
    b, d = basis(np.arange(n) * 1.0, n), np.diff(np.eye(n + 2), 3, axis=0)
    h = np.zeros((1, n + 2))
    if middle:
        h[0, :3] = (1, 0, -1) if middle > 0 else (1, 4, 1)
    return basis(x, n) @ np.linalg.solve(b.T @ b + calm * d.T @ d + 1e3 * h.T @ h + 1e-9 * np.eye(n + 2), b.T)


def shell(u, v):
    """The place on the body for every u (0 to 22, nose to tail) and v (0 to 7, middle to sill)."""
    q = np.einsum("ui,jic->ujc", pull(u, STATIONS, .03), NET)
    level, across = pull(v, LINES, .002, 1), pull(v, LINES, .002, -1)
    return np.concatenate([np.einsum("vj,ujc->uvc", level, q[..., :2]), np.einsum("vj,ujc->uvc", across, q[..., 2:])], -1)


def side(*points):
    """Places on the side of the car, taken from a straight picture of it, in metres."""
    return np.array([((x - 720) * .00476, .84 - (y - 406) * .00476) for x, y in points])


DOOR = side((588, 401), (578, 412), (570, 430), (567, 452), (568, 480), (574, 510), (580, 531), (620, 530), (700, 529), (760, 526), (785, 518),
            (800, 505), (815, 480), (830, 450), (836, 430), (834, 412), (826, 400))
PANE = side((601, 401), (640, 371), (680, 347), (700, 338), (720, 335), (760, 333), (800, 335), (840, 341), (880, 350), (920, 362), (950, 374),
            (961, 382), (957, 389), (945, 392), (880, 396), (800, 400), (720, 402), (601, 401))
INTAKE = side((862, 465), (862, 452), (865, 445), (875, 430), (890, 417), (911, 414), (913, 418), (907, 431), (893, 450), (880, 463), (866, 466), (862, 465))
BLADES = [side((343, 546), (361, 481), (365, 477), (383, 477), (377, 498), (375, 545), (343, 546)),                                             # before the front wheel
          side((526, 471), (539, 474), (563, 477), (578, 524), (586, 557), (538, 557), (539, 524), (532, 485), (526, 471)),                    # behind it
          side((1048, 471), (1069, 469), (1082, 477), (1098, 527), (1097, 550), (1057, 550), (1056, 524), (1050, 488), (1048, 471))]           # and behind the rear wheel
SLATS = [side((452, 422), (460, 411), (470, 404), (482, 405), (470, 421), (452, 422)), side((476, 421), (489, 406), (506, 405), (491, 421), (476, 421)),
         side((442, 422), (489, 421), (508, 430), (527, 448), (504, 437), (481, 427), (434, 427), (442, 422))]                                 # on the front wing
SLIVER = side((428, 428), (439, 415), (456, 406))
SMOKE = side((1057, 427), (1138, 421), (1161, 421), (1161, 438), (1076, 440), (1057, 427))                                                   # the rear lamp, seen from the side
LOWER = side((1176, 463), (1159, 467), (1134, 473), (1126, 480), (1110, 526), (1091, 529), (1091, 561), (1176, 561), (1176, 463))             # the black part of the tail
CREASES = [side((300, 461), (398, 459)), side((520, 455), (640, 451), (760, 447)), side((1034, 458), (1079, 454), (1121, 451)), side((1000, 431), (1056, 426))]
# The name on the door: the middle of every stroke, in metres. ASCII is filled, MUSE is only an outline
STRIPE = np.array([(-.665, .354), (.732, .368), (.718, .280), (-.645, .278), (-.665, .354)])
STROKES = {"A": [[(0, 0), (0, .75), (.25, 1), (1, 1), (1, 0)], [(0, .42), (1, .42)]], "S": [[(1, 1), (.2, 1), (0, .8), (.2, .52), (.8, .48), (1, .2), (.8, 0), (0, 0)]],
           "C": [[(1, 1), (.25, 1), (0, .75), (0, .25), (.25, 0), (1, 0)]], "I": [[(.5, 0), (.5, 1)]], "M": [[(0, 0), (0, 1), (.5, .45), (1, 1), (1, 0)]],
           "U": [[(0, 1), (0, .25), (.25, 0), (1, 0), (1, 1)]], "E": [[(1, 1), (0, 1), (0, 0), (1, 0)], [(0, .5), (.8, .5)]]}


def drawn(word, start, step, wide):
    """A word in strokes that leans forward, from this place on."""
    return [[(start + i * step + x * wide + .055 * y, .300 + .098 * y) for x, y in line] for i, c in enumerate(word) for line in STROKES[c]]


ASCII, MUSE = drawn("ASCII", -.535, .102, .066), drawn("MUSE", -.005, .150, .102)


def away_from(x, y, line):
    """How far each place is from a line through these points."""
    out = np.full(len(x), 9.0)
    for (ax, ay), (bx, by) in np.stack([line[:-1], line[1:]], 1):
        dx, dy = bx - ax, by - ay
        q = np.clip(((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy + 1e-12), 0, 1)
        out = np.minimum(out, np.hypot(x - ax - q * dx, y - ay - q * dy))
    return out


def within(x, y, line):
    """True for places inside a closed line."""
    odd = np.zeros(len(x), bool)
    for (ax, ay), (bx, by) in np.stack([line[:-1], line[1:]], 1):
        odd ^= ((ay > y) != (by > y)) & (x < (bx - ax) * (y - ay) / (by - ay + 1e-12) + ax)
    return odd


# ---------------------------------------------------------------------------------------------------------------
# Big lettering, five dots wide and seven high, for the door, the plate and the road
# ---------------------------------------------------------------------------------------------------------------
FONT = {"A": "0E11111F111111", "C": "0E11101010110E", "E": "1F10101E10101F", "G": "0E11101711110E", "H": "1111111F111111", "I": "0E04040404040E",
        "L": "1010101010101F", "M": "111B1515111111", "N": "11111915131111", "O": "0E11111111110E", "P": "1E11111E101010", "R": "1E11111E141211",
        "S": "0F10100E01011E", "U": "1111111111110E", "T": "1F040404040404", "0": "0E11131519110E", "1": "040C040404040E", "3": "1F02040201110E", "4": "02060A121F0202",
        "6": "0608101E11110E", "8": "0E11110E11110E", "9": "0E11110F01020C", ".": "00000000000C0C", ":": "000C0C000C0C00", " ": "00000000000000"}


def dots(text):
    """A picture of a text: seven rows and six columns for each letter, in dots of 8 by 8."""
    rows = [[int(FONT[c][2 * r:2 * r + 2], 16) >> (4 - i) & 1 if i < 5 else 0 for c in text for i in range(6)] for r in range(7)]
    fine = np.kron(np.pad(np.array(rows, float), 1), np.ones((8, 8)))         # rounded: enlarged, blurred, and cut sharp again
    soft = np.exp(-(np.arange(-7, 8) / 3.6) ** 2)
    for axis in (0, 1):
        fine = np.apply_along_axis(np.convolve, axis, fine, soft / soft.sum(), "same")
    return (fine[8:-8, 8:-8] > .46).astype(float)


def printed(text, x, y, wide, high, slant=0.0):
    """1 where the text is, for places x, y measured from its lower left corner."""
    d = dots(text)
    i, j = np.floor((x - slant * y) / wide * (d.shape[1] - 8)).astype(int), np.floor((1 - y / high) * 56).astype(int)
    ok = (i >= 0) & (i < d.shape[1]) & (j >= 0) & (j < 56)
    return np.where(ok, d[np.clip(j, 0, 55), np.clip(i, 0, d.shape[1] - 1)], 0)


# ---------------------------------------------------------------------------------------------------------------
# The building kit. Every tool adds letters to one long list.
# ---------------------------------------------------------------------------------------------------------------
ACROSS, UP, OUT = np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])
LENS = 3.1                                                                   # at this distance one metre is one unit on the screen
LETTER = .0152 * .80 / .47                                                   # a letter in metres at size 1, so that it is a normal letter on the screen


class Kit:
    """gloss: how much of a mirror it is. glow and lamp: light of its own. skin: 1 for what turns to glass. line: 1 for edges, which stay
    visible in the glass. sign 0 means: choose the letter by its light."""

    def __init__(self, k):
        self.k, self.size, self.parts = k, LETTER * k, []
        self.group, self.skin, self.fine, self.twin = BODY, 0.0, 1.0, False

    def add(self, p, n, along, rgb, light=1.0, sign=0, gloss=0.0, glow=0.0, lamp=NONE, line=0.0, hides=1.0, big=None):
        m = len(p)
        if not m:
            return

        def wide(x, w):
            return np.broadcast_to(np.asarray(x, float), (m, w)) if w > 1 else np.broadcast_to(np.asarray(x, float), (m,))[:, None]
        row = np.concatenate([wide(p, 3), wide(n, 3), wide(along, 3), wide(rgb, 3), wide(light, 1), wide(codes(sign) if isinstance(sign, str) else sign, 1),
                              wide(gloss, 1), wide(glow, 1), wide(lamp, 1), wide(self.group, 1), wide(self.skin, 1), wide(line, 1), wide(hides, 1),
                              wide(self.fine if big is None else big, 1)], 1)
        self.parts.append(row.astype("f4"))
        if self.twin:                                                        # the same on the other side of the car
            row = row.copy()
            row[:, [2, 5, 8]] *= -1
            if WHEEL_FL <= self.group <= WHEEL_RL:
                row[:, 17] += 1
            self.parts.append(row.astype("f4"))

    def grid(self, wide, high, tight=1.0):
        s = self.size * self.fine * tight
        a, b = np.meshgrid(np.arange(s / 2, max(wide, s), s), np.arange(s / 2, max(high, s), s * 1.08))
        return a.ravel(), b.ravel()

    def panel(self, o, u, v, wide, high, rgb, light=1.0, sign=0, **more):
        """A flat piece from corner o along u and v."""
        a, b = self.grid(wide, high)
        o, u, v = np.asarray(o, float), unit(np.asarray(u, float)[None])[0], unit(np.asarray(v, float)[None])[0]
        self.add(o + u * a[:, None] + v * b[:, None], np.cross(u, v), u, rgb, light, sign, **more)

    def block(self, low, high, rgb, light=1.0, sign=0, **more):
        """A box, all six sides."""
        (x0, y0, z0), (x1, y1, z1) = low, high
        for o, u, v, w, h in (((x0, y0, z1), ACROSS, UP, x1 - x0, y1 - y0), ((x1, y0, z0), -ACROSS, UP, x1 - x0, y1 - y0), ((x0, y1, z1), ACROSS, -OUT, x1 - x0, z1 - z0),
                              ((x1, y0, z1), -OUT, UP, z1 - z0, y1 - y0), ((x0, y0, z0), OUT, UP, z1 - z0, y1 - y0), ((x0, y0, z0), ACROSS, OUT, x1 - x0, z1 - z0)):
            self.panel(o, u, v, w, h, rgb, light, sign, **more)

    def beam(self, a, b, r, rgb, light=1.0, sign="=", r2=None, **more):
        """A pole or a pipe from a to b. A letter lies along it, so a thin one is written with -."""
        a, b, s = np.asarray(a, float), np.asarray(b, float), self.size * self.fine
        long = np.linalg.norm(b - a)
        way = (b - a) / max(long, 1e-9)
        one = unit(np.cross(way, OUT if abs(way[2]) < .9 else ACROSS)[None])[0]
        two = np.cross(one, way)
        m = max(int(np.ceil(2 * np.pi * r / (s * 1.05))), 1) if r > s * .45 else 1
        u, c = (q.ravel() for q in np.meshgrid(np.arange(s / 2, max(long, s), s) / max(long, s), np.arange(m) / m * 2 * np.pi + .3, indexing="ij"))
        rr = r + ((r if r2 is None else r2) - r) * u
        if m == 1:
            n, p = np.broadcast_to(unit(np.array([[-.3, .7, .6]]))[0], (len(u), 3)), a + way * (u * long)[:, None]
        else:
            n = one * np.cos(c)[:, None] + two * np.sin(c)[:, None]
            p = a + way * (u * long)[:, None] + n * rr[:, None]
        more = {"hides": float(m > 1), **more}
        self.add(p, n, way, rgb, light, sign, **more)

    def path(self, points, r, rgb, **more):
        for i in range(len(points) - 1):
            self.beam(points[i], points[i + 1], r, rgb, **more)

    def ring(self, middle, axis, r, tube, rgb, light=1.0, sign="=", **more):
        """A hoop round an axis."""
        axis = np.asarray(axis, float)
        one = unit(np.cross(axis, UP if abs(axis[1]) < .9 else ACROSS)[None])[0]
        two = np.cross(axis, one)
        s = self.size * self.fine
        a = np.arange(0, 2 * np.pi, s / r)
        m = max(int(np.ceil(2 * np.pi * tube / s)), 1) if tube > s * .5 else 1
        for j in range(m):
            c = j / m * 2 * np.pi
            out = one * np.cos(a)[:, None] + two * np.sin(a)[:, None]
            n = out * np.cos(c) + axis * np.sin(c) if m > 1 else np.broadcast_to(axis, out.shape)
            self.add(np.asarray(middle, float) + out * r + (n * tube if m > 1 else 0), n, two * np.cos(a)[:, None] - one * np.sin(a)[:, None], rgb, light, sign, **more)

    def disc(self, middle, axis, r0, r1, rgb, light=1.0, sign=0, **more):
        axis = np.asarray(axis, float)
        one = unit(np.cross(axis, UP if abs(axis[1]) < .9 else ACROSS)[None])[0]
        two, s = np.cross(axis, one), self.size * self.fine
        for r in np.arange(r0 + s / 2, r1, s):
            a = np.arange(0, 2 * np.pi, s / r)
            out = one * np.cos(a)[:, None] + two * np.sin(a)[:, None]
            shine = light(a, r) if callable(light) else light
            self.add(np.asarray(middle, float) + out * r, axis, two * np.cos(a)[:, None] - one * np.sin(a)[:, None], rgb, shine, sign, **more)


# ---------------------------------------------------------------------------------------------------------------
# The skin: letters in rows that run with the air, and what each of them is
# ---------------------------------------------------------------------------------------------------------------
LAMP_AT = np.array([-1.72, .697, .704])                                      # the middle of a headlight
LAMP_WIDE, LAMP_TALL = .124, .128                                            # half as wide, half as tall, seen from the front


def busy(x, y, z):
    """Where there is much to see the letters are smaller: lamps, grilles, lettering, slats."""
    return (((x < -1.50) & (np.hypot((z - .704) / .15, (y - .697) / .17) < 1)) | ((x < -1.6) & (y < .62)) | ((x > -1.95) & (x < -1.2) & (z < .44) & (y > .6)) | ((x > -1.45) & (x < -.90) & (z > .60) & (y > .62))
            | ((x > -.70) & (x < .76) & (y > .26) & (y < .43) & (z > .7)) | ((x > .64) & (x < .96) & (y > .52) & (y < .84) & (z > .7)) | ((x > 1.55) & (y > .39) & (y < .78)))


def rows(s):
    """Letters evenly over half the body. Where the rows come together every second one stops, and then every second of those."""
    count = 512
    v = (np.arange(count) + .5) / count * (LINES - 1)
    u = np.linspace(0, STATIONS - 1, 1600)
    p = shell(u, v)
    apart = np.linalg.norm(np.gradient(p, axis=1), axis=-1)
    size = np.where(busy(*np.moveaxis(p, -1, 0)), max(s * .62, min(s, .0058)), s)
    us, vs, sizes = [], [], []
    for j in range(count):
        level = next((n for n in range(6, 0, -1) if j % 2 ** n == 0), 0)
        step = np.linalg.norm(np.diff(p[:, j], axis=0), axis=1)
        for here in np.unique(size[:, j]):                                   # the large letters of this row, then the small ones
            on = size[:, j] == here
            long = np.concatenate([[0], np.cumsum(step * on[1:])])
            q = np.interp(np.arange(here * (.3 + .5 * (j % 2)), long[-1], here), long + np.arange(len(u)) * 1e-9, u)
            room = np.interp(q, u, apart[:, j]) * 2.0 ** level               # to the next row that is still there
            on = room > here * .70
            us.append(q[on])
            vs.append(np.full(on.sum(), v[j]))
            sizes.append(np.clip(room[on], here, here * 1.4))                # a letter fills it, so no row shows as a stripe
    return np.concatenate(us), np.concatenate(vs), np.concatenate(sizes)


def bonnet_edge(x):
    """How far from the middle the gap beside the bonnet runs."""
    return np.interp(x, [-2.20, -1.3, -.9], [.39, .587, .69])


def round_lamp(y, z):
    """How far from the middle of a headlight, seen from the front: 1 is its edge."""
    return np.hypot((z - LAMP_AT[2]) / LAMP_WIDE, (y - LAMP_AT[1]) / LAMP_TALL)


def folds(p):
    """The lines that give the nose its shape. They are too sharp for the smooth surface, so they are pressed into it afterwards."""
    x, y, z = p.T
    out = np.zeros_like(p)
    bump_ = smooth(-1.62, -1.90, x) * smooth(.88, .74, z)                    # the shoulder of the bumper: a ridge from corner to corner, hollow below it
    ridge = .486 - .022 * smooth(.50, .85, z)
    out[:, 0] -= bump_ * (.015 * np.exp(-((y - ridge) / np.where(y > ridge, .050, .020)) ** 2) - .015 * np.exp(-((y - ridge + .058) / .030) ** 2))
    lid = (y > .54) & (x < -.86)
    edge = np.interp(x, [-1.95, -.95], [.405, .560])                         # the bonnet lies lower between two straight shoulders, closed by an arc at the back
    tray = smooth(edge + .013, edge - .013, z) * smooth(-2.02, -1.80, x) * smooth(-.945, -.985, x + .10 * z * z)
    out[:, 1] -= lid * .013 * tray
    out[:, 1] -= lid * .005 * np.exp(-((z - bonnet_edge(x)) / .035) ** 2)    # both sides of the gap roll into it
    crown = .72 + .03 * smooth(-1.5, -1.1, x)
    out[:, 1] += (x < -.7) * .007 * np.exp(-((z - crown) / .05) ** 2) * smooth(-1.62, -1.40, x) * smooth(-.75, -1.05, x) * (y > .7)          # the crest of the front wing
    r = np.where(x < -1.3, round_lamp(y, z), 9.0)                            # and the paint dips before it meets the glass
    out += (np.array([.55, -.75, -.35]) * (.010 * np.exp(-((r - 1) / .10) ** 2) - .004 * np.exp(-((r - 1.28) / .10) ** 2))[:, None])
    return out


def shell_at(u, v, plain=False):
    """The same surface, for single places."""
    a, level, across = pull(u, STATIONS, .03), pull(v, LINES, .002, 1), pull(v, LINES, .002, -1)
    p = np.column_stack([np.einsum("ni,nj,ji->n", a, w, NET[..., c], optimize=True) for c, w in enumerate((level, level, across))])
    return p if plain else p + folds(p)


def written(x, y):
    """The stripe on the door with the name in it. 1 where it is red, 2 where a letter shows the paint, 0 beside it."""
    solid, open_ = (np.min([away_from(x, y, np.array(stroke)) for stroke in strokes], 0) for strokes in (ASCII, MUSE))
    out = np.where(within(x, y, STRIPE), 1, 0)
    out = np.where((solid < .0165) | (open_ < .0185), 1, out)
    return np.where((solid < .0110) | ((open_ < .0140) & (open_ > .0075)), 2, out)


def nose_at(want, plain=True):
    """The places on the front of the body that lie at these heights and distances from the middle."""
    uu, vv = (q.ravel() for q in np.meshgrid(np.linspace(1.0, 8.0, 100), np.linspace(1.5, 6.5, 90)))
    net = shell_at(uu, vv, True)
    first = np.array([np.argmin(((net[:, 1:] - w) ** 2).sum(1)) for w in want])
    u, v, e = uu[first], vv[first], 1e-3
    for _ in range(8):                                                       # walk over the body until you stand right behind each place
        off = want - shell_at(u, v, True)[:, 1:]
        du, dv = ((shell_at(u + e * i, v + e * (1 - i), True) - shell_at(u - e * i, v - e * (1 - i), True))[:, 1:] / (2 * e) for i in (1, 0))
        det = du[:, 0] * dv[:, 1] - du[:, 1] * dv[:, 0]
        det = np.where(np.abs(det) < 1e-5, 1e-5, det)
        u = np.clip(u + np.clip((off[:, 0] * dv[:, 1] - off[:, 1] * dv[:, 0]) / det, -.3, .3), .5, 8.5)
        v = np.clip(v + np.clip((du[:, 0] * off[:, 1] - du[:, 1] * off[:, 0]) / det, -.3, .3), 1.0, 6.8)
    return shell_at(u, v, plain)


def skin(kit, lamps=True):
    u, v, s = rows(kit.size * .50)                                           # the car gets smaller letters than the tunnel
    e = 1e-3
    p = shell_at(u, v)
    du, dv = (shell_at(u + e, v) - shell_at(u - e, v)) / (2 * e), (shell_at(u, v + e) - shell_at(u, v - e)) / (2 * e)
    n, along = unit(np.cross(dv, du)), unit(du)
    n = n * np.sign(np.sum(n * (p - [0, .45, 0]) * [.3, 1, 1], 1))[:, None]
    x, y, z = p.T.copy()
    m = len(x)
    # The wheel arches are open
    keep = ~((z > .58) & (np.hypot(x - FRONT_AXLE, y - FRONT_R) < .382)) & ~((z > .55) & (np.hypot(x - REAR_AXLE, y - REAR_R) < .398))
    for blade in BLADES:                                                     # no paint under what is bolted on, or it would shine through
        keep &= ~((n[:, 2] > .25) & within(x, y, blade))
    keep &= ~((x > 1.99) & (z < .50) & (y > .765))
    ring = np.where((x < -1.3) & (n[:, 0] < .35), round_lamp(y, z), 9.0)
    if lamps:
        keep &= ring > .985                                                  # the headlights are made apart, see plan_lamp()
    rgb, light, sign, gloss = np.broadcast_to(PAINT, (m, 3)).copy(), np.ones(m), np.zeros(m, int), np.ones(m)
    glow, lamp, line, hides, rise = np.zeros(m), np.zeros(m, int), np.zeros(m), np.ones(m), np.zeros(m)
    flank = n[:, 2] > .25

    def make(where, colour_=None, l=None, g=None, letter=None, edge=None):
        if colour_ is not None:
            rgb[where] = colour_
        for a, value in ((light, l), (gloss, g), (sign, codes(letter)[0] if letter else None), (line, edge)):
            if value is not None:
                a[where] = value[where] if np.ndim(value) else value

    def tint(w, colour_, l=None, g=None, edge=None):
        """The same, but w says how much of it: letters on an edge are half one thing and half the other, so the edge is smooth."""
        rgb[:] = rgb + (np.asarray(colour_) - rgb) * w[:, None] if colour_ is not None else rgb
        for a, value in ((light, l), (gloss, g)):
            if value is not None:
                a[:] = a + (value - a) * w
        if edge is not None:
            line[:] = np.maximum(line, edge * w)

    def gap(d, where=True, wide=.70):
        """A gap between two panels: a dark line, and a lit lip beside it."""
        q = d / s
        tint(smooth(wide + 2.4, wide + .6, q) * smooth(wide - .2, wide + .6, q) * where, None, 1.18)
        tint(smooth(wide + .45, wide - .40, q) * where, None, .07, .04, 1.0)
    front, tail = (x < -1.55), (x > 1.60)
    # Bonnet, roof and engine lid
    gap(np.abs(z - bonnet_edge(x)) * .97, (y > .537) & (x < -.90))
    gap(np.abs(y - .537), (z < .392) & (x < -2.0), .6)
    gap(np.abs(y - np.interp(z, [.39, .6, .9], [.537, .556, .580])), front & (z >= .392) & (x < -1.62), .6)      # the bumper ends here
    gap(np.abs(z - .165), (u > 10.6) & (u < 12.5) & (n[:, 1] > .5), .5)
    gap(np.abs(z - np.interp(x, [1.45, 1.95], [.60, .56])), (x > 1.45) & (x < 1.98) & (n[:, 1] > .4))
    # Flanks
    gap(away_from(x, y, DOOR), flank & (x > -.9) & (x < .7))
    for c in CREASES[1:]:
        d = away_from(x, y, c)
        make(flank & (d < s * .8), None, .72, .7, None, .8)
        make(flank & (d >= s * .8) & (d < s * 2), None, 1.2)
    # Windows. Tinted glass: at night it is a dark mirror. A black border runs round it
    screen = (u > 8.25) & (u < 10.35) & (v < 2.02)
    back = (u > 12.75) & (u < 15.75) & (v < 1.95)
    d = away_from(x, y, PANE)
    pane = within(x, y, PANE) & (v > 1.9) & (v < 3.4)
    post = np.abs(x - .47 - .22 * (y - 1.0)) < .062                          # the pillar behind the door leans
    frame = (pane & ((d < .020) | post)) | (screen & ((v > 1.86) | (u < 8.42) | (u > 10.16) | ((u > 10.02) & (z < .10)))) | (back & ((v > 1.80) | (u > 15.55) | (u < 12.95)))
    clear = (pane | screen | back) & ~frame
    make(clear, colour("#16233c"), .16, 1.30)
    make(frame, CARBON, .07, 1.05)
    make((pane & (d < s * .9)) | (screen & (v > 2.02 - .03)), CARBON, .55, .8, None, .7)
    make(back & ~frame & (np.abs((u * 7) % 1 - .5) < .14) & (u > 14.2), CARBON, .5, .6)        # the slats over the engine
    # Nose: one black opening with a frame in it. In the middle the mesh before the radiator, in the corners a slim lamp
    top = np.interp(z, [0, .25, .333, .40, .47, .478, .50, .56, .69, .712, .724], [.345, .346, .350, .360, .379, .386, .412, .421, .437, .432, .418])
    outer = .727 + (.42 - y) * .165                                          # its outer edge runs out towards the road
    mouth_ = smooth(-.55, .55, np.minimum(top - y, outer - z) / s) * (x < -1.55)
    mouth = mouth_ > .5
    tint(mouth_, CARBON, .20, .50)
    inner = (z / .500) ** 8 + ((y - .243) / .086) ** 8                       # a box with round corners
    mesh = mouth & (inner < 1)
    comb = (np.floor(y / (s * 1.05)) + np.floor(z / (s * 1.05))) % 2
    make(mesh, STEEL, (.08 + .30 * comb) * smooth(.330, .25, y) * smooth(.50, .44, z), .06, "x")
    make(mesh & (np.abs(z - .155) < s * .6), CARBON, .5, .4, "|")
    lip_ = mouth & (inner >= 1)
    tint(lip_ * np.exp(-((inner - 1.25) / .30) ** 2), CARBON, .42, .60, .5)                       # the frame round the mesh
    ramp = mouth & (z > .515) & (y < top - .045)                             # beside it a slope of satin plastic that leads the air to a slit in the corner
    fall = smooth(.52, .70, z)
    make(ramp, CARBON, .95 - .70 * fall, .22)
    n[ramp] = unit(n + np.array([-.10, .55, -.30]))[ramp]
    slit = mouth & (outer - z < .036) & (y < top - .03)
    make(slit, CARBON, .02, .02)
    rise[mesh], rise[ramp], rise[slit] = -.050, (-.010 - .028 * fall)[ramp], -.050
    slot = mouth & (z > .478) & (z < .705) & (y > top - .034)                # the slim lamp in the corner: black glass, with one thin line of light
    make(slot, CARBON, .05, 1.0)
    blade = (x < -1.55) & (z > .455) & (z < .655) & (np.abs(y - np.interp(z, [.455, .58, .655], [.374, .3835, .392])) < np.maximum(s * .62, .0045) * smooth(.66, .60, z))
    make(blade, PAINT, .95, .9, None, .8)                                    # and a tongue of paint below it
    make((x < -1.6) & (y < .148), CARBON, .30, .7)
    tint(np.exp(-((y - .150) / (s * 1.1)) ** 2) * (x < -1.5) * (z < outer), CARBON, .85, 1.0, 1.0)
    # The nostrils: a hole each side, where the air from the radiator leaves. Its bottom lies deep in the bonnet
    side_ = .415 - .10 * smooth(-1.70, -1.84, x)
    hole = (x > -1.83) & (x < -1.52) & (z > .15) & (z < side_)
    make(hole, CARBON, .16, .25)
    scoop = hole & (x < -1.70)                                               # in front a round lip of satin plastic leads the air down, behind it the duct is black
    make(scoop, CARBON, .26 + .34 * np.exp(-((x + 1.765) / .030) ** 2), .55)
    make(hole & ~scoop & (np.abs(np.abs(z - .30) - .035) < s * .6), CARBON, .45, .5, "=")         # ribs in the duct
    make(((np.abs(x + 1.83) < s * .8) & (z > .19) & (z < .33)) | ((np.abs(z - side_) < s * .7) & (x > -1.83) & (x < -1.52)) | ((np.abs(x + 1.52) < s * .8) & (z > .19) & (z < .415)), None, 1.30, 1.0, None, .8)
    rise[hole] = (-.055 * smooth(-1.83, -1.67, x) * smooth(-1.50, -1.58, x))[hole]
    foot = .095 + .05 * smooth(-1.5, -1.27, x)
    fin = (x > -1.82) & (x < -1.27) & (z > foot) & (z < .198)        # and the fin beside it, which turns that hot air away from the roof
    make(fin, CARBON, .30 + .16 * (np.abs(z - .150) < s * .6), .45)
    make(fin & ((z > .198 - s) | (x > -1.27 - s)), None, 1.1, 1.0, None, .9)
    lift = .050 * smooth(-1.82, -1.42, x) * np.clip((z - foot) / (.198 - foot), 0, 1)
    rise[fin] = lift[fin]
    # The slats on the front wings, where the wheel arch breathes out
    wing = (v > 3.6) & (z > .62) & (x > -1.45) & (x < -.88)
    for i, slat in enumerate(SLATS):
        inside = wing & within(x, y, slat)
        make(inside, CARBON, .20, .45)
        make(inside & (away_from(x, y, slat) < s * .8), CARBON, .75, .8, None, .8)
        rise[inside] = -.012 if i == 2 else .010
    make(wing & (away_from(x, y, SLIVER) < s * .9), CARBON, .05, .05, None, .8)
    # The intake before the rear wheel
    d = away_from(x, y, INTAKE)
    hole2 = flank & within(x, y, INTAKE)
    make(hole2, CARBON, .05, .05, ":")
    rise[hole2] = -np.minimum(d[hole2] * 2.5, .05)
    make(flank & (d < s * .75), CARBON, .60, .8, None, 1.0)
    make(flank & ~hole2 & (d >= s * .75) & (d < s * 2.2) & (x > .80), None, 1.25)
    # The lips of the arches
    for ax, ay, r in ((FRONT_AXLE, FRONT_R, .382), (REAR_AXLE, REAR_R, .398)):
        d = np.hypot(x - ax, y - ay) - r
        make((z > .6) & (d > 0) & (d < s * 1.1), None, 1.25, 1.0, None, 1.0)
        make((z > .6) & (d >= s * 1.1) & (d < s * 2.2), None, .80)
    make((x > 1.95) & (n[:, 0] > .45), None, None, .40)                      # the tail curves so much that a sharp mirror would show slivers
    # Tail: the light from corner to corner, and the dark lower half
    strip = tail & (y > .700) & (y < .757) & (z < .775)
    pod = tail & (((y > .664) & (y < .757) & (z > .44) & (z < .80)) | (flank & within(x, y, SMOKE)))
    make(strip | pod, CARBON, .10, 1.0)
    make(pod & (np.abs(y - .664) < s * .7), CARBON, .5, .8, None, .8)
    red = tail & (strip | pod) & (np.abs(y - .733) < np.maximum(s * .55, .009))
    make(red, TRIM, .9, 0, "=", 1.0)
    glow[red], lamp[red] = 1.7, TAIL
    red = pod & (np.abs(y - .690) < s * .8) & (z > .50) & (z < .78)
    make(red, TRIM, .5, 0, "-")
    glow[red], lamp[red] = .7, TAIL
    lower = ((x > 1.90) & (y < .535) & (z < .755)) | (flank & (x > 1.5) & within(x, y, LOWER))
    make(lower, CARBON, .34, .55)
    make((x > 1.90) & (z < .755) & (np.abs(y - .535) < s * .7), None, .9, .9, None, .9)
    make(lower & (np.abs(z - .29) < s * .7) & (y > .36), None, .04, 0, "|")
    make(lower & (np.abs(y - .300) < s * .7) & (z < .755), None, .8, .8, "=", .6)
    red = lower & (z > .52) & (z < .735) & (np.abs(y - .435) < .012)
    make(red, TRIM, .5, .6, "=")
    glow[red], lamp[red] = .50, TAIL
    # The headlights lie in a black rubber ring
    tint(smooth(1.055 + s * 4, 1.055, ring), None, .05, .10, 1.0)
    if not lamps:                                                            # in the wet road four spots of light are enough
        spot = (ring < .9) & (np.hypot((np.abs(z - LAMP_AT[2]) - .062) / .036, (np.abs(y - LAMP_AT[1]) - .046) / .024) < 1)
        glow[spot], lamp[spot] = 1.5, HEAD
    # The lines that stay when it is glass: the outline, and every so often a section
    make((np.abs((u + .5) % 1 - .5) < .012) | (np.abs((v + .5) % 1 - .5) < .012), None, None, None, None, np.maximum(line, .5))
    kit.skin = 1.0
    door = flank & (x > -.72) & (x < .78) & (y > .25) & (y < .45)
    p = p + n * rise[:, None]
    for hand in (1, -1):
        ink = np.zeros(m, int)
        if hand < 0:                                                         # a round cap in the bumper hides the towing eye, on one side only
            cap = np.exp(-((np.hypot(z - .345, y - .432) - .023) / (s * .55)) ** 2) * (x < -1.9)
            light[:] = light * (1 - .45 * cap)
        ink[door] = written(x[door] if hand > 0 else .066 - x[door], y[door])
        c, g2, l2, line2 = rgb.copy(), glow.copy(), lamp.copy(), line.copy()
        c[ink == 1], g2[ink == 1], l2[ink == 1] = TRIM, .16, MARK
        g2[ink == 2], l2[ink == 2] = .12, MARK
        line2[ink == 2] = 1.0
        flip = np.array([1, 1, hand])
        kit.add(p[keep] * flip, n[keep] * flip, along[keep] * flip, c[keep], light[keep], sign[keep], gloss[keep], g2[keep], l2[keep], line2[keep], hides[keep], big=(s * np.where(x < -1.3, 1.10, 1.0))[keep] / kit.size)
        edge_ = fin & (z > .198 - s * 1.2)                                   # the upright side of the fins
        for i in range(12):
            on = edge_ & (lift > i * s)
            kit.add((p[on] - n[on] * (i * s[on])[:, None]) * flip, unit(np.array([[.1, .2, 1.0]]))[0] * flip, along[on] * flip, CARBON, .22, 0, .3, big=s[on] / kit.size)
    kit.skin = 0.0


# ---------------------------------------------------------------------------------------------------------------
# The headlights. Their letters lie on the clear cover only. For each of them lamp() looks through the cover, every frame again, and finds out
# what is behind it there: one of the four lights, the round one in the middle, or the bottom of the bowl. So it has real depth when you move.
# Lengths in here: 1 is half the width of the lamp. a goes outwards, b up, c towards the road ahead
# ---------------------------------------------------------------------------------------------------------------
def plan_lamp(k):
    s = float(np.clip(LETTER * k * .42, .0031, .0050))
    a, b = (q.ravel() for q in np.meshgrid(np.arange(-1.03, 1.031, s / LAMP_WIDE), np.arange(-1.03, 1.031, s / LAMP_TALL * .80)))   # it leans back, so the rows lie closer
    r = np.hypot(a, b)
    a, b, r = (q[r < 1.02] for q in (a, b, r))
    want = np.column_stack([LAMP_AT[1] + b * LAMP_TALL, LAMP_AT[2] + a * LAMP_WIDE])
    p = nose_at(want)
    fit = np.column_stack([a * 0 + 1, a, b, a * a, a * b, b * b])            # one calm curve for the glass, whatever the paint does round it
    form = np.linalg.lstsq(fit, p[:, 0], rcond=None)[0]
    dome = .020 * (1 - r ** 2) - .010 * smooth(.90, 1.03, r)                 # it stands proud of the paint, and turns in at the edge
    x = fit @ form - dome
    slope = [form[1] + 2 * form[3] * a + form[4] * b + .040 * a + a * .30 * smooth(.86, 1.02, r), form[2] + form[4] * a + 2 * form[5] * b + .040 * b + b * .30 * smooth(.86, 1.02, r)]
    n = unit(np.column_stack([a * 0 - 1, slope[1] / LAMP_TALL, slope[0] / LAMP_WIDE]))
    p = np.column_stack([x, want])
    depth = (form[0] + form[1] * a + form[2] * b - x) / LAMP_WIDE            # how far the glass is before the plane that the lamp is built on
    hand = np.repeat([1.0, -1.0], len(a))
    one = {"p": p, "n": n}
    out = {name: np.concatenate([q, q * [1, 1, -1]]).astype("f4") for name, q in one.items()}
    out |= {name: np.concatenate([q, q]).astype("f4") for name, q in (("a", a), ("b", b), ("c", depth), ("r", r))}
    luck = chance(a * 91, b * 57, a * 0 + 3)
    return out | {"hand": hand.astype("f4"), "luck": np.concatenate([luck, luck]).astype("f4"), "lean_a": np.full(2 * len(a), form[1] / LAMP_WIDE, "f4"), "lean_b": np.full(2 * len(a), form[2] / LAMP_WIDE, "f4"), "size": s}


def ball(q, w, middle, radius):
    """Where a line from q along w meets a ball. Gives 1 or 0, and the direction in which its surface looks there."""
    m = q - middle
    ww, mw = dot(w, w), dot(m, w)
    under = mw * mw - ww * (dot(m, m) - radius * radius)
    far = (-mw - np.sqrt(np.maximum(under, 0))) / ww
    return smooth(0, .006, under / ww), (m + w * far[:, None]) / radius


def lamp(t, y, cam):
    lift, dip = nod(t)
    p, n, r, hand = y["p"], y["n"], y["r"], y["hand"]
    p = np.column_stack([p[:, 0], p[:, 1] + lift + dip * p[:, 0] * .5, p[:, 2]])
    d = unit(p - cam[0])
    f = -dot(n, d)
    seen_, f = f > .02, np.maximum(f, 0)
    # The line of sight, in the lengths of the lamp
    wa, wb = d[:, 2] * hand / LAMP_WIDE, d[:, 1] / LAMP_TALL
    w = np.column_stack([wa, wb, -np.maximum(d[:, 0] / LAMP_WIDE - y["lean_a"] * wa - y["lean_b"] * wb, .9)])
    q = np.column_stack([y["a"], y["b"], y["c"]])
    # The bowl: flat at the bottom, and its wall comes up to the cover. A few steps along the line find the place
    far = (q[:, 2] + .62) / -w[:, 2]
    for _ in range(4):
        h = q + w * far[:, None]
        rr = np.minimum(np.hypot(h[:, 0], h[:, 1]), 1.05)
        far = far * .35 + .65 * (q[:, 2] + .62 - .62 * rr ** 5) / -w[:, 2]
    h = q + w * far[:, None]
    a, b = h[:, 0], h[:, 1]
    rr = np.hypot(a, b)
    on = lights(t)[HEAD]
    room = .25 + .75 * float(smooth(LAMPS, LAMPS + 1.5, t))
    A, B = np.abs(a), np.abs(b)
    # What the bottom looks like: dark chrome, brighter towards the wall below, a bright ring, and black slats between the lights
    chrome = .035 + .10 * smooth(.35, .95, rr) * smooth(.5, -.9, b) + .05 * smooth(.2, .9, b) * smooth(1.0, .8, rr)
    chrome = chrome + .34 * bump(rr, .87, .016) + .13 * bump(rr, .335, .018)
    slats = smooth(.30, .42, A) * smooth(.21, .15, B) * smooth(.86, .80, rr)
    chrome = chrome * (1 - .7 * slats) + .11 * slats * smooth(.55, .85, np.sin(b * 78))
    vent = np.hypot(a / .25, (b - .66) / .10)                                # a small dark window at the top
    chrome = chrome * smooth(.85, 1.0, vent) + .20 * bump(vent, 1.0, .10)
    grain = smooth(-.60, -.68, b) * smooth(.86, .80, rr)                     # and cut glass at the bottom
    chrome = chrome + grain * .16 * smooth(.1, .8, np.sin(a * 46) * np.sin(b * 46))
    # The light that the four lamps throw over it: narrow by the lamp, wide at the wall
    along, beside = A * .81 + B * .586, np.abs(B * .81 - A * .586)
    wedge = np.exp(-(beside / (.045 + .30 * np.maximum(along - .40, 0))) ** 2) * smooth(.30, .56, along) * smooth(.99, .78, rr)
    wash = .05 * np.exp(-(rr / .8) ** 2) + .16 * grain * (.4 + .6 * smooth(.0, .8, np.sin(a * 46) * np.sin(b * 46))) + .22 * bump(rr, .87, .03) * smooth(.2, .7, B)
    glow = 1.05 * wedge + wash
    deep_ = chrome * smooth(1.04, .90, rr)
    # Four lenses, each in a dark ring
    side_a, side_b = np.where(a > 0, 1.0, -1.0), np.where(b > 0, 1.0, -1.0)
    place = np.column_stack([side_a * .50, side_b * .355, a * 0 - .42])
    ring_, _ = ball(q, w, place, .185)
    hit, m = ball(q, w, place, .150)
    ahead = np.maximum(m[:, 2] - .15 * m[:, 0] * side_a, 0)
    deep_ = deep_ * (1 - .75 * ring_)
    glow = glow * (1 - .55 * ring_)
    glass_ = .05 + .35 * smooth(.88, .97, m[:, 1] * .75 + m[:, 2] * .62) + .16 * (1 - np.clip(m[:, 2], 0, 1)) ** 2
    deep_ = deep_ * (1 - hit) + glass_ * hit
    glow = glow * (1 - hit) + hit * (.28 + 2.3 * smooth(.50, .92, ahead))
    # The round one in the middle, dark, with rings cut into the glass
    collar, _ = ball(q, w, np.array([0, -.01, -.44]), .255)
    hit, m = ball(q, w, np.array([0, -.01, -.36]), .205)
    out = np.hypot(m[:, 0], m[:, 1])
    deep_ = deep_ * (1 - .6 * collar * (1 - hit)) + .10 * collar * (1 - hit)
    deep_ = deep_ * (1 - hit) + hit * (.04 + .50 * smooth(.90, .975, m[:, 1] * .62 + m[:, 2] * .72 - m[:, 0] * .30) + .20 * bump(out, .62, .06) + .26 * smooth(.86, .98, out))
    glow = glow * (1 - hit) + hit * (.10 + .22 * bump(out, .62, .10) + .28 * np.exp(-(out / .25) ** 2))
    # The cover: a black border is printed on it, and it mirrors the tunnel. The flatter you look, the more
    border = smooth(.875, .915, r)
    lit = (deep_ * room * (1 - border))[:, None] * COOL + (glow * (1 - .94 * border))[:, None] * on
    sees = mirror(p, d + n * (2 * f)[:, None], t, .6)
    lit = lit + sees * (.075 + .80 * (1 - f) ** 4 + .10 * smooth(.93, .99, r))[:, None]
    lit = lit + (bump(r, .975, .012) * .10 * room)[:, None] * COOL           # the thickness of the glass
    x = p[:, 0]
    e0, e1 = glass(t)
    clear = smooth(0, .16, e0 - x) * smooth(0, .16, x - e1)
    lit = lit * (1 - .45 * clear)[:, None] + ((bump(x, e0, .045) + bump(x, e1, .045)) * .4)[:, None] * (ICE + .2)
    age = t - WRITE[0] - (WRITE[1] - WRITE[0]) * (x + 2.35) / 4.7 - .35 * y["luck"]
    here = smooth(0, .25, age)
    lit = lit * here[:, None] + (bump(age, .10, .09) * .5)[:, None] * (ICE + .15)
    turn_ = np.column_stack([p[:, 0] * 0, p[:, 0] * 0, hand])                # the letters read outwards
    bright = lit.max(1)
    lit = lit * ((np.minimum(bright, .8) + np.maximum(bright - .8, 0) * .40) / np.maximum(bright, .001))[:, None]
    sign = look(RAMP, np.rint((.42 + .58 * np.clip(bright, 0, 1) ** .42) * 14 + (y["luck"] - .5) * 1.2).astype(int))
    xy, near, deep = project(p, cam)
    end, *_ = project(p + turn_ * .01, cam)
    steep = np.sqrt(np.maximum(1 - f ** 2, 0)) / np.maximum(f, .12)
    return Loose(xy, y["size"] * 1.5 * near, lit, np.where(seen_, sign, 0), end - xy, rank(deep, .004), (here > .5) & seen_, 7 + np.minimum(steep, 6.0) * 5.5)


# ---------------------------------------------------------------------------------------------------------------
# What is bolted to it
# ---------------------------------------------------------------------------------------------------------------
def ribbon(kit, line, wide, z, rgb, **more):
    """A flat blade that stands upright and follows a line, seen from both sides."""
    line = np.asarray(line, float)
    long = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
    a, b = kit.grid(long[-1], wide)

    def at(q):
        return np.column_stack([np.interp(q, long, line[:, 0]), np.interp(q, long, line[:, 1]), q * 0])
    way = unit(at(a + .02) - at(a - .02))
    p = at(a) + np.column_stack([-way[:, 1], way[:, 0], a * 0]) * (b - wide / 2)[:, None]
    rim_ = np.where(np.abs(b - wide / 2) > wide / 2 - kit.size * .6, .8, 0)
    for hand in (-1, 1):
        kit.add(p + OUT * (z + hand * .010), OUT * hand, way, rgb, .8, line=rim_, **more)


def foil(kit, x0, x1, y0, y1, half, thick, rgb, droop=0.0, **more):
    """A wing: a curved upper and lower side, and a bright front and back edge."""
    a, b = kit.grid(2 * half, x1 - x0)
    q, z = b / (x1 - x0), a - half
    y = y0 + (y1 - y0) * q ** 1.4 - droop * (z / half) ** 2
    hill = thick * np.sin(np.pi * np.clip(q, 0, 1) ** .7)
    slope = (y1 - y0) / (x1 - x0)
    end = np.where((q < .10) | (q > .90), .9, 0)
    kit.add(np.column_stack([x0 + b, y + hill * .35, z]), unit(np.array([[-slope, 1, 0]]))[0], OUT, rgb, 1.0, line=end, **more)
    kit.add(np.column_stack([x0 + b, y - hill, z]), unit(np.array([[slope, -1, 0]]))[0], OUT, rgb, .8, line=end, **more)
    kit.beam((x0, y0, -half), (x0, y0, half), thick * .6, rgb, 1.0, 0, line=.9, **more)
    kit.beam((x1, y1, -half), (x1, y1, half), .006, rgb, 1.1, "=", line=.9, **more)


def aero(kit):
    """Splitter, blades before and behind the wheels, fins on the roof, the ducktail, and the wing on its swan necks."""
    kit.skin, kit.fine = 1.0, .72
    dark = {"gloss": .8}
    lip = [np.array([-2.325 + .34 * abs(z) ** 3 + .30 * abs(z) ** 12, .100, z * .935]) for z in np.sin(np.linspace(-1, 1, 41) * np.pi / 2)]             # under the nose
    z = np.linspace(.512, .690, int(.18 / .0035))                            # the thin line of light in the corner of the bumper
    p = nose_at(np.column_stack([np.interp(z, [.50, .56, .69], [.412, .421, .437]) - .017, z]), False)
    kit.twin = True
    for i in (-.5, .5):
        kit.add(p + [-.004, i * .003, 0], unit(np.array([[-1.0, .1, .5]]))[0], OUT, COOL, .3, "=", glow=.62 * smooth(.505, .53, z), lamp=HEAD, big=.0058 / (LETTER * kit.k))
    kit.twin = False
    kit.panel((-2.24, .092, -.74), OUT, ACROSS, 1.48, .62, CARBON, .05)      # closed from below, or the road would mirror what is inside
    kit.path(lip, .011, CARBON, light=.75, sign="=", line=1.0, **dark)
    dense = np.array([np.interp(np.linspace(0, 40, int(2.2 / (kit.size * kit.fine))), np.arange(41), np.array(lip)[:, i]) for i in range(3)]).T
    for inset in np.arange(0, .17, kit.size * kit.fine):                     # a flat plate that reaches under the nose
        kit.add(dense + np.column_stack([dense[:, 0] * 0 + inset, dense[:, 0] * 0 + .02 * inset, -dense[:, 2] * inset * .25]), UP, OUT, CARBON, .55, 0, .9)
        if inset < .024:
            kit.add(dense + [.004, -inset, 0], unit(np.array([[-1.0, .1, 0]]))[0], OUT, CARBON, .7, 0, .7)
    kit.twin = True
    for j, blade in enumerate(BLADES):                                       # beside the arches
        (x0, y0), (x1, y1) = blade.min(0), blade.max(0)
        a, b = kit.grid(x1 - x0, y1 - y0, .8)
        x, y = x0 + a, y0 + b
        ok, d, q = within(x, y, blade), away_from(x, y, blade), a / (x1 - x0)
        out = (q if j == 0 else 1 - q) ** 2                                  # towards the wheel they stand out
        z = np.max([np.interp(x, NET[i, :, 0], NET[i, :, 2]) for i in (5, 6, 7)], 0) + .016 + (.030, .045, .010)[j] * out
        rim_ = d < kit.size * .55
        kit.add(np.column_stack([x, y, z])[ok], unit(np.column_stack([(-1.0 if j == 0 else 1.0) * (.15 + .5 * out), a * 0 + .10, a * 0 + 1]))[ok], UP, CARBON,
                np.where(rim_, 1.05, .30)[ok], gloss=.55, line=np.where(rim_, 1.0, 0)[ok], big=kit.fine * .8)
    kit.beam((-.70, .125, .885), (.82, .125, .905), .024, CARBON, .7, "=", line=.8, **dark)              # the sill
    kit.beam((-.70, .158, .880), (.82, .158, .900), .008, CARBON, 1.1, "-", **dark)
    ribbon(kit, side((800, 324), (812, 319), (850, 324), (890, 332)) - [0, .012], .035, .455, CARBON, **dark)
    # Mirrors on their stalks: a white cap over a black foot
    m = int(.42 / (kit.size * kit.fine))
    a, b = (q.ravel() for q in np.meshgrid(np.linspace(0, np.pi, m), np.linspace(0, 2 * np.pi, int(m * 1.7), endpoint=False)))
    n = np.column_stack([-np.cos(a), np.sin(a) * np.cos(b), np.sin(a) * np.sin(b)])
    big = np.array([.120, .058, .098])
    q = np.sign(n) * np.abs(n) ** .80                                        # rounder than a box, and more of a box than an egg
    p = np.array([-.345, .935, .885]) + q * big * np.column_stack([a * 0 + 1, 1 - .25 * np.maximum(-n[:, 2], 0), a * 0 + 1])
    p[:, 0] = np.minimum(p[:, 0], -.262)
    n = unit(np.sign(n) * np.abs(n) ** 1.2 / big)
    face, low = p[:, 0] > -.264, p[:, 1] < .912
    kit.add(p, np.where(face[:, None], ACROSS, n), OUT, np.where((face | low)[:, None], CARBON, PAINT), np.where(face, .12, np.where(low, .28, 1.0)), gloss=np.where(low, .5, 1.0),
            line=np.where(np.abs(p[:, 1] - .912) < .006, .7, 0))
    kit.beam((-.44, .845, .775), (-.385, .905, .860), .026, CARBON, .45, 0, .020, gloss=.5)
    kit.beam((.235, .688, .884), (.475, .706, .892), .017, PAINT, 1.25, "=", gloss=1.0, line=.7)         # the door handle
    # Swan necks: they hold the wing from above, so the air below it is left alone
    neck = [(1.635, .935), (1.71, 1.10), (1.777, 1.225), (1.82, 1.255), (1.869, 1.264), (1.93, 1.252), (1.975, 1.236)]
    ribbon(kit, neck, .085, .30, CARBON, gloss=.9)
    kit.path([(x - .036, y + .024, .30) for x, y in neck[:-1]], .008, CARBON, light=1.2, sign="=", line=1.0, **dark)
    kit.beam((1.805, .905, .30), (1.735, 1.10, .30), .013, CARBON, .7, "=", gloss=.8)
    plate = side((1083, 354), (1095, 329), (1105, 319), (1178, 314), (1179, 324), (1155, 347), (1143, 352), (1083, 354))        # the end plates
    a, b = kit.grid(.50, .24)
    x, y = 1.72 + a, 1.075 + b
    ok, d = within(x, y, plate), away_from(x, y, plate)
    rim_ = d < kit.size * .7
    for hand in (-1, 1):
        kit.add(np.column_stack([x, y, a * 0 + .805 + hand * .008])[ok], OUT * hand, ACROSS, CARBON, np.where(rim_, 1.1, .32)[ok], gloss=.7, line=np.where(rim_, 1.0, 0)[ok])
    kit.twin = False
    foil(kit, 1.79, 2.09, 1.150, 1.180, .800, .030, CARBON, droop=.012, gloss=1.0)
    kit.group = FLAP
    foil(kit, 1.975, 2.180, 1.222, 1.262, .795, .014, CARBON, droop=.012, gloss=1.0)
    kit.group = BODY
    # The ducktail: it grows out of the engine lid, hollow on top, and drops down to the lamps
    a, b = kit.grid(1.24, .235, .8)
    z, q = a - .62, b / .235
    far = np.abs(z)
    lid = np.interp(far, [0, .26, .46, .63, .765], [.862, .857, .837, .812, .785])
    end = np.interp(far, [0, .29, .52, .65, .775], [.748, .746, .744, .737, .727])
    tip = end + (.888 - end) * smooth(.63, .40, far)
    kit.add(np.column_stack([1.915 - .10 * far ** 2 + b - .12 * far * q ** 2, lid + (tip - lid) * q ** 1.7 - .012 * np.sin(np.pi * q), z]),
            unit(np.column_stack([-1.7 * (tip - lid) / .235 * q ** .7, a * 0 + 1, z * 0])), OUT, PAINT, np.where(q > .95, 1.25, 1.0), gloss=1.0, line=np.where(q > .95, 1.0, 0), big=kit.fine * .8)
    a, b = kit.grid(1.24, .15, .8)
    z, far = a - .62, np.abs(a - .62)
    tip = np.interp(far, [0, .29, .52, .65], [.748, .746, .744, .737])
    tall = (.888 - tip) * smooth(.63, .40, far)
    ok = b < tall
    kit.add(np.column_stack([2.150 - .10 * far ** 2 - .12 * far + .012 * b / .15, tip + tall - b, z])[ok], unit(np.array([[1, .75, 0]]))[0], OUT, PAINT, 1.1, gloss=.45, big=kit.fine * .8)
    # The name across the tail
    for i, c in enumerate("ASCIIMUSE"):
        z = .30 - i * .075
        kit.add(np.array([[2.245 - .06 * z * z, .683, z]]), ACROSS, -OUT, STEEL, .9, c, .6, .10, MARK, .8, 1, .046 / (LETTER * kit.k))
    for i, c in enumerate("NIGHT"):
        kit.add(np.array([[2.262, .620, .075 - i * .0375]]), ACROSS, -OUT, TRIM, 1.0, c, .3, .35, MARK, .5, 1, .036 / (LETTER * kit.k))
    # Number plates
    for x, y, way in ((-2.345, .390, -1), (2.285, .435, 1)):
        a, b = kit.grid(.52, .11, .9)
        rgb = np.where((a < .042)[:, None], colour("#2058ff"), CHALK)
        kit.add(np.column_stack([a * 0 + x, y - .055 + b, (.26 - a) * way]), ACROSS * way, -OUT * way, rgb, .16, "=", .10, .04, MARK)
        for i, c in enumerate("ASCII 001"):
            if c != " ":
                kit.add(np.array([[x + .006 * way, y, (.190 - i * .051) * way]]), ACROSS * way, -OUT * way, CHALK, .5, c, 0, .26, MARK, 0, 1, .062 / (LETTER * kit.k))
    # Pipes, and the fins of the diffuser
    for z in (-.063, .063):
        kit.ring((2.262, .235, z), ACROSS, .050, .009, STEEL, 1.3, "o", gloss=1.0, line=1.0)
        kit.disc((2.18, .235, z), ACROSS, 0, .046, HOT, .05, "o", glow=.8, lamp=PIPE)
        kit.beam((2.10, .235, z), (2.262, .235, z), .050, STEEL, .5, "=", gloss=.8)
    for z in (-.50, -.38, -.22, .22, .38, .50):
        a, b = kit.grid(.24, .13)
        ok = b > .10 - .5 * a
        kit.add(np.column_stack([2.0 + a, .09 + b, a * 0 + z])[ok], OUT, ACROSS, CARBON, .22, gloss=.35, line=.5)
        kit.beam((2.242, .10, z), (2.242, .215, z), .008, CARBON, .45, "=", gloss=.5, line=.8)
    kit.beam((2.19, .200, -.62), (2.19, .200, .62), .012, CARBON, 1.0, "=", gloss=.9, line=.8)
    kit.skin, kit.fine = 0.0, 1.0


def wheel(kit, group, x, r, rim_, out, inner):
    """Tyre, forged rim with seven forked spokes, one nut in the middle, and a brake disc."""
    kit.group, kit.twin, kit.fine = group, True, .62
    s = kit.size * kit.fine
    profile = np.array([(rim_ + .004, out - .022), (rim_ + .020, out - .006), ((rim_ + r) / 2, out), (r - .022, out - .010), (r - .006, out - .024), (r, out - .045), (r, inner + .03),
                        (r - .03, inner), (rim_, inner + .01)])
    long = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(profile, axis=0), axis=1))])
    for q in np.arange(s / 2, long[-1], s):
        rr, z = (np.interp(q, long, profile[:, i]) for i in (0, 1))
        r2, z2 = (np.interp(q + .004, long, profile[:, i]) for i in (0, 1))
        way = np.array([r2 - rr, z2 - z]) / max(np.hypot(r2 - rr, z2 - z), 1e-6)
        a = np.arange(0, 2 * np.pi, s / rr)
        c, d = np.cos(a), np.sin(a)
        n = np.column_stack([-c * way[1], -d * way[1], a * 0 + way[0]])      # outward, at right angles to the profile
        light = np.full(len(a), .20)
        if rr > r - .003:                                                    # tread: four grooves, and slanted cuts
            light = np.where((np.abs((z - inner) / (out - inner) * 5 % 1 - .5) > .40) | ((a * 34 + z * 40) % 1 < .16), .05, .34)
        elif z > out - .014:
            light = np.where(np.abs(rr - r + .030) < s * .6, .42, .22)
        kit.add(np.column_stack([x + c * rr, r + d * rr, a * 0 + z]), n, np.column_stack([-d, c, a * 0]), RUBBER, light, "=" if rr > r - .003 else 0, gloss=.16)
    text = "275/35 ZR 20" if r < .36 else "335/30 ZR 21"                     # what is really written on them
    for turn_ in (0.0, np.pi):
        for i, ch in enumerate(text):
            if ch == " ":
                continue
            a = turn_ + np.pi / 2 - (i - 5.5) * .085
            c, d, rr = np.cos(a), np.sin(a), (rim_ + r) / 2 + .004
            kit.add(np.array([[x + c * rr, r + d * rr, out + .004]]), OUT, np.array([[d, -c, 0]]), STEEL, .55, ch, 0, .05, MARK, 0, 1, .024 / (LETTER * kit.k))
    red = {"gloss": .75, "glow": .10, "lamp": MARK}
    kit.ring((x, r, out - .016), OUT, rim_, .010, TRIM, 1.15, "=", line=1.0, **red)
    kit.ring((x, r, out - .030), OUT, rim_ - .018, .008, TRIM, .55, "=", **red)
    a = np.arange(0, 2 * np.pi, s / rim_)
    c, d = np.cos(a), np.sin(a)
    for q in np.arange(.045, .16, s):                                        # the barrel, seen between the spokes
        kit.add(np.column_stack([x + c * (rim_ - .022), r + d * (rim_ - .022), a * 0 + out - q]), np.column_stack([-c, -d, a * 0 + .2]), np.column_stack([-d, c, a * 0]), TRIM, .30 - 1.4 * q, "=", gloss=.3)

    def at(a, rr, z):
        return np.array([x + np.cos(a) * rr, r + np.sin(a) * rr, z])
    for i in range(7):
        a = i / 7 * 2 * np.pi + .2
        fork = at(a, rim_ * .52, out - .050)
        kit.beam(at(a, .045, out - .066), fork, .0135, TRIM, 1.0, "=", .0125, line=1.0, **red)
        for hand in (-1, 1):
            kit.beam(fork, at(a + hand * .235, rim_ - .010, out - .020), .0115, TRIM, 1.05, "=", .0105, line=1.0, **red)
            kit.beam(at(a + hand * .449, rim_ * .40, out - .062), fork, .008, TRIM, .6, "-", line=.4, **red)
    kit.disc((x, r, out - .046), OUT, 0, .050, CARBON, lambda a, rr: np.where(rr > .040, 1.3, .35), 0, gloss=1.0)
    kit.ring((x, r, out - .040), OUT, .040, .006, STEEL, .8, "o", gloss=.8, line=1.0)
    kit.disc((x, r, out - .115), OUT, .085, .205, STEEL, lambda a, rr: np.where((a * 3.5 + rr * 60) % 1 < .28, .10, .50), "o", gloss=.35)
    kit.group = BODY
    for rr in (.150, .172, .194, .214):                                      # the caliper stays where it is
        kit.path([at(q + (np.pi if x > 0 else 0), rr, out - .085) for q in np.linspace(-.40, .40, 7)], .013, GOLD, light=.75 if .16 < rr < .2 else 1.0, sign="#", gloss=.6)
    kit.twin, kit.fine = False, 1.0


def cabin(kit):
    """Two bucket seats, the steering wheel, the dashboard, and the cage behind them."""
    kit.fine = .85
    for z in (-.36, .36):
        for part, lean, tall, y0, x0 in ((0, .28, .66, .36, .28), (1, -1.45, .46, .34, .26)):              # the back, the cushion
            a, b = kit.grid(.50, tall)
            w, q = a - .25, b / tall
            half = .25 * (1 - .42 * smooth(.62, .95, q)) if part == 0 else np.full(len(q), .24)
            ok = np.abs(w) < half
            x = x0 + b * np.sin(lean) - (1.5 * w * w if part == 0 else 0)
            y = y0 + b * np.cos(lean) + (1.2 * w * w if part else 0)
            seam = (np.abs(np.abs(w) - .12) < kit.size * .5) | (np.abs(np.abs(w) - half) < kit.size * .8)
            belt = (np.abs(np.abs(w) - .065) < kit.size * .7) & (part == 0) & (q < .82)
            light = np.where(belt, 1.0, np.where(seam, .9, .30))
            face = np.array([-np.cos(lean), np.sin(lean), 0])
            for hand in (1, -1):                                             # the shell has a back as well
                kit.add((np.column_stack([x, y, z + w]) - face * (.05 if hand < 0 else 0))[ok], face * hand, OUT, np.where(belt[:, None] & (hand > 0), TRIM, STEEL)[ok], light[ok],
                        np.where(belt, codes("H"), codes("#"))[ok], .5 if hand < 0 else 0, np.where(belt, .22, .05)[ok], CABIN, np.where(seam, .8, 0)[ok])
    kit.ring((-.265, .765, -.36), unit(np.array([[.92, .38, 0]]))[0], .165, .012, STEEL, .9, "=", glow=.12, lamp=CABIN)
    kit.beam((-.275, .765, -.50), (-.275, .765, -.22), .012, STEEL, .8, "=", glow=.1, lamp=CABIN)
    kit.beam((-.30, .92, -.375), (-.30, .92, -.345), .012, GOLD, 1.2, "#", glow=.6, lamp=CABIN)
    a, b = kit.grid(1.26, .20)
    kit.add(np.column_stack([-.42 - .5 * b, .80 + .25 * b, a - .63]), unit(np.array([[.45, .9, 0]]))[0], OUT, STEEL, .25, "=", glow=.02, lamp=CABIN)
    for i in range(5):                                                       # five round dials, the largest in the middle
        kit.ring((-.40, .855, -.36 + (i - 2) * .072), ACROSS, .030 if i != 2 else .040, .004, ICE, 1, "o", glow=.7, lamp=CABIN)
    bar = {"gloss": .3}
    kit.twin = True
    kit.path([(.62, .20, .60), (.60, .85, .60), (.55, 1.13, .47), (.55, 1.17, .30), (.55, 1.17, 0)], .020, STEEL, light=.35, sign="=", line=.8, **bar)
    kit.beam((.55, 1.15, .42), (1.18, .60, .46), .018, STEEL, .35, "=", line=.8, **bar)
    kit.beam((.60, .82, .58), (.56, 1.12, 0), .015, STEEL, .30, "=", **bar)
    kit.twin = False
    for z in (-1, 1):
        kit.beam((.62, .30, .58 * z), (.56, 1.12, -.42 * z), .015, STEEL, .30, "=", line=.6, **bar)
    kit.fine = 1.0


def engine(kit):
    """Four litres, six cylinders lying flat, three on each side. They fire 1 6 2 4 3 5."""
    kit.fine = .62
    kit.block((1.32, .33, -.105), (1.92, .53, .105), STEEL, .35, glow=.10, lamp=CORE, gloss=.7)
    for x in np.arange(1.35, 1.92, .055):
        kit.beam((x, .325, .108), (x, .535, .108), .006, STEEL, 1.0, "=", gloss=.6)
    kit.group = CRANK
    kit.beam((1.30, ENGINE_Y, 0), (2.0, ENGINE_Y, 0), .020, STEEL, 1.0, "=", gloss=.8)
    kit.group = BODY
    for hand, sign in ((0, 1), (1, -1)):
        for i, x in enumerate(BORES):
            spark = SPARK_1 + i + 3 * hand
            for q in np.arange(.13, .37, .026):                              # the barrel is only ribs, so that you can look in
                kit.ring((x, ENGINE_Y, sign * q), OUT * sign, .072, .006, STEEL, .75, "=", gloss=.6, glow=.12, lamp=spark, hides=0)
            kit.disc((x, ENGINE_Y, sign * .385), OUT * sign, 0, .070, CHALK, .1, "*", glow=1.5, lamp=spark)
            kit.group = PISTON_1 + i + 3 * hand
            kit.disc((x, ENGINE_Y, sign * .275), OUT * sign, 0, .064, STEEL, lambda a, rr: np.where(rr > .050, 1.4, .8), "0", gloss=.9, glow=.25, lamp=MARK)
            kit.beam((x, ENGINE_Y, sign * .235), (x, ENGINE_Y, sign * .275), .062, STEEL, 1.0, "=", gloss=.8, glow=.12, lamp=MARK)
            kit.beam((x, ENGINE_Y, sign * .08), (x, ENGINE_Y, sign * .235), .016, STEEL, 1.1, "=", gloss=.6, glow=.10, lamp=MARK)
            kit.group = BODY
            tube = [np.array([x + .10 * v + (1.92 - x) * v ** 2, ENGINE_Y - .07 - .17 * np.sin(v * np.pi * .62), sign * (.42 + .07 * np.sin(v * np.pi) - .10 * v * v)]) for v in np.linspace(0, 1, 7)]
            kit.path(tube, .021, HOT, light=.35, sign="=", glow=.75, lamp=PIPE)                          # headers, glowing
            kit.path([(x, ENGINE_Y + .06, sign * .40), (x, .60, sign * .36), (x, .665, sign * .24)], .026, STEEL, light=.8, sign="=", gloss=.7)          # what it breathes through
        for y in (.345, .515):                                               # the heads: only their edges, or you would not see the pistons
            for z in (.365, .455):
                kit.beam((1.36, y, z * sign), (1.88, y, z * sign), .009, STEEL, 1.1, "=", gloss=.8, glow=.10, lamp=CORE)
            for x in (1.36, 1.53, 1.71, 1.88):
                kit.beam((x, y, .365 * sign), (x, y, .455 * sign), .008, STEEL, 1.0, "=", gloss=.8, glow=.10, lamp=CORE)
        kit.beam((1.34, .69, .20 * sign), (1.90, .69, .20 * sign), .062, CARBON, .9, 0, gloss=1.0, line=.6)
        kit.beam((2.00, .25, .16 * sign), (2.03, .25, .50 * sign), .070, STEEL, .42, 0, gloss=.9, glow=.05, lamp=PIPE)                                  # silencers
        kit.beam((2.02, .25, .16 * sign), (2.10, .235, .063 * sign), .040, STEEL, .5, "=", gloss=.8, glow=.12, lamp=PIPE)
    kit.beam((1.62, .70, -.20), (1.62, .70, .20), .045, CARBON, .9, 0, gloss=1.0)
    kit.group = FAN
    for i in range(9):
        a = i / 9 * 2 * np.pi
        kit.beam((2.02, .56 + .02 * np.sin(a), .02 * np.cos(a)), (2.02, .56 + .095 * np.sin(a + .3), .095 * np.cos(a + .3)), .012, STEEL, 1.0, "=", gloss=.6)
    kit.group = BODY
    kit.ring((2.02, .56, 0), ACROSS, .105, .009, STEEL, 1.0, "o", gloss=.8)
    # Gearbox and drive shafts
    for x0, x1, r0, r1 in ((.72, .84, .06, .11), (.84, 1.10, .11, .145), (1.10, 1.30, .145, .19)):
        kit.beam((x0, .40, 0), (x1, .40, 0), r0, STEEL, .75, 0, r1, gloss=.6, line=.3)
    for x in (.84, .93, 1.02, 1.11, 1.20):
        kit.ring((x, .40, 0), ACROSS, float(np.interp(x, [.84, 1.10, 1.30], [.115, .15, .195])), .006, STEEL, 1.2, "=", gloss=.7)
    for i in range(3):
        kit.disc((.90 + .11 * i, .40, .155 + .02 * i), OUT, .02, .055, GOLD, lambda a, rr: np.where((a * 8 / np.pi) % 1 < .5, 1.0, .4), "*", gloss=.4)
    kit.twin = True
    kit.beam((REAR_AXLE, REAR_R, .15), (REAR_AXLE, REAR_R, .72), .022, STEEL, 1.0, "=", gloss=.7)
    kit.twin, kit.fine = False, 1.0


def underneath(kit):
    """The radiator that fills the nose, the tank, wishbones, springs, and the frame."""
    kit.fine = .75
    for w in np.linspace(-.33, .33, 23):
        kit.beam((-2.02, .20, w), (-1.72, .50, w), .006, ICE, .8, "-", glow=.20, lamp=MARK)
    for q in np.linspace(0, .30, 7):
        kit.beam((-2.02 + q, .20 + q, -.34), (-2.02 + q, .20 + q, .34), .008, STEEL, .9, "=", gloss=.6)
    for z in (-.25, .25):                                                    # hot air, up and out through the nostrils
        kit.path([(-1.78, .46, z), (-1.70, .56, z), (-1.62, .68, z)], .05, CARBON, light=.4, sign="-", gloss=.6)
    kit.block((-1.02, .20, -.40), (-.62, .42, .40), STEEL, .16, gloss=.8)                               # the tank, with its straps
    for z in (-.40, -.2, 0, .2, .40):
        kit.path([(-1.03, .20, z), (-1.03, .43, z), (-.61, .43, z), (-.61, .20, z)], .009, ICE, light=1.0, sign="=", gloss=.7)
    kit.twin = True
    frame = {"sign": "=", "line": .6}
    for x, r, inner in ((FRONT_AXLE, FRONT_R, .34), (REAR_AXLE, REAR_R, .32)):
        for y, dy in ((r - .12, .03), (r + .10, .05)):
            for dx in (-.17, .15):
                kit.beam((x + dx, y + dy, inner), (x, y, .70), .013, STEEL, 1.0, "=", .018, gloss=.7, line=.5)
        q = np.linspace(0, 1, 60)                                            # the spring round its damper
        a, top, foot = q * 2 * np.pi * 6.5, np.array([x + .03, r + .40, .50]), np.array([x, r - .06, .62])
        kit.path(list(foot + (top - foot) * q[:, None] + np.column_stack([np.cos(a), a * 0, np.sin(a)]) * .055), .010, TRIM, light=1.0, sign="=", glow=.30, lamp=MARK, gloss=.5)
        kit.beam(foot, top, .022, STEEL, .9, "=", gloss=.8)
    kit.path([(-1.55, .24, .36), (-.95, .19, .46), (.62, .19, .62), (1.05, .24, .42), (1.95, .28, .40)], .022, ICE, light=.65, **frame)
    kit.path([(-1.55, .52, .40), (-.95, .62, .60), (-.75, .80, .68), (-.18, 1.17, .52), (.45, 1.17, .50)], .016, ICE, light=.65, **frame)
    kit.twin = False
    for x in (-.60, -.2, .2, .60):
        kit.beam((x, .18, -.60), (x, .18, .60), .015, ICE, .5, **frame)
    kit.beam((-.9, .21, .03), (.75, .30, .03), .018, STEEL, .7, "=", gloss=.5)
    kit.fine = 1.0


def well(kit):
    """The inside of the wheel arches: black, so that you do not see through the car."""
    kit.twin, kit.skin = True, 1.0
    for x, y, r in ((FRONT_AXLE, FRONT_R, .40), (REAR_AXLE, REAR_R, .415)):
        s = kit.size * .9
        q, z = (a.ravel() for a in np.meshgrid(np.arange(-.45, np.pi + .45, s / r), np.arange(.50, .90, s)))
        kit.add(np.column_stack([x + r * np.cos(q), y + r * np.sin(q), z]), np.column_stack([-np.cos(q), -np.sin(q), q * 0 + .3]), OUT, CARBON, .04, ".")
        kit.panel((x - r, .12, .50), ACROSS, UP, 2 * r, .62, CARBON, .03, ".")
    kit.twin, kit.skin = False, 0.0


def hollow(p, n, solid):
    """How much open air each letter sees: little under the wing, in the arches and in the gaps. Counted in cubes of three centimetres."""
    cube, low = .03, np.array([-2.6, -.3, -1.3])
    q = np.zeros((172, 60, 87))
    np.add.at(q, tuple(((p[solid] - low) / cube).astype(int).T), 1.0)
    q = np.minimum(q, 1.0)
    out = np.ones(len(p))
    for wide, far, flat_, strong in ((1.5, .06, .14, 1.9), (4.0, .16, .075, 3.4)):              # close by, and further away
        reach = int(2.6 * wide)
        soft = np.exp(-(np.arange(-reach, reach + 1) / wide) ** 2 / 2)
        air_ = q
        for axis in range(3):
            air_ = sum(np.roll(air_, i - reach, axis) * w for i, w in enumerate(soft / soft.sum()))
        at = (p + n * far - low) / cube - .5
        i = np.clip(np.floor(at).astype(int), 0, np.array(q.shape) - 2)
        f = np.clip(at - i, 0, 1)
        full = 0
        for a in range(8):
            c = np.array([a & 1, a >> 1 & 1, a >> 2])
            full = full + air_[tuple((i + c).T)] * np.prod(np.where(c, f, 1 - f), 1)
        out = out * (1 - np.clip((full - flat_) * strong, 0, .75))
    return out


def build(k, whole=True):
    """The car, once for each size of letters. Without its inside for the reflection in the road."""
    kit = Kit(k)
    skin(kit, whole)
    aero(kit)
    wheel(kit, WHEEL_FL, FRONT_AXLE, FRONT_R, .262, .925, .660)
    wheel(kit, WHEEL_RL, REAR_AXLE, REAR_R, .278, .942, .610)
    well(kit)
    if whole:
        for part in (cabin, engine, underneath):
            part(kit)
    a = np.concatenate(kit.parts)
    open_ = hollow(a[:, :3], a[:, 3:6], a[:, 20] > .5)
    out = (a[:, 18] > .5) | ((a[:, 17] > 0) & (a[:, 17] < 5))                # what you see from outside
    a[:, 12] *= np.where(out, open_, 1)
    a[:, 14] *= np.where(out, .25 + .75 * open_, 1)
    x, z = a[:, 0], np.abs(a[:, 2])                                          # the fins on the bonnet stand before the paint behind them, however flat you look
    fins = (a[:, 18] > .5) & (x > -1.82) & (x < -1.27) & (z > .094) & (z < .1985) & (a[:, 1] > .6) & (a[:, 9] < .5)
    ids = {name: a[:, i].astype("i4") for name, i in (("sign", 13), ("lamp", 16), ("group", 17))}
    return {"p": a[:, :3], "n": a[:, 3:6], "along": a[:, 6:9], "rgb": a[:, 9:12], "light": a[:, 12], "gloss": a[:, 14], "glow": a[:, 15], "skin": a[:, 18],
            "line": a[:, 19], "hides": a[:, 20], "big": a[:, 21], "front": np.where(fins, .14, 0).astype("f4"), "luck": chance(a[:, 0] * 91, a[:, 1] * 57, a[:, 2] * 33).astype("f4"), **ids}


# ---------------------------------------------------------------------------------------------------------------
# The camera goes round the car. When, the angle (0 is straight before the nose, 90 the side), how high, how far, and where it looks: height, place
# ---------------------------------------------------------------------------------------------------------------
SHOTS = np.array([(0, 62, 1.0, 7.0, .60, .05), (3.0, 50, 1.15, 6.6, .58, .05), (5.2, 36, .95, 4.9, .56, -.55), (6.75, 25, .84, 2.35, .60, -1.28), (8.1, 28, .80, 4.1, .56, -.95), (9.2, 52, .85, 6.1, .57, -.20), (10.9, 84, .95, 7.4, .60, .05),
                  (13.2, 128, 2.40, 6.5, .50, .10), (15.2, 146, 1.75, 6.0, .58, .25), (16.6, 146, 1.10, 5.6, .68, .50), (18.4, 66, .75, 7.2, .60, .05), (20, 36, 1.12, 6.0, .58, -.05)], float)


def camera(t, mouse):
    if t < SECONDS:
        i = int(np.clip(np.searchsorted(SHOTS[:, 0], t, "right") - 1, 0, len(SHOTS) - 2))
        a, b = SHOTS[i], SHOTS[i + 1]
        w, q = b[0] - a[0], (t - a[0]) / (b[0] - a[0])

        def slope(j):
            return np.zeros(5) if j in (0, len(SHOTS) - 1) else (SHOTS[j + 1, 1:] - SHOTS[j - 1, 1:]) / (SHOTS[j + 1, 0] - SHOTS[j - 1, 0])
        round_, high, far, aim, place = ((2 * q ** 3 - 3 * q ** 2 + 1) * a[1:] + (q ** 3 - 2 * q ** 2 + q) * w * slope(i) + (3 * q ** 2 - 2 * q ** 3) * b[1:]
                                  + (q ** 3 - q ** 2) * w * slope(i + 1))
    else:                                                                    # live: slowly round to the tail and back, higher while it is glass
        c = np.cos((t - SECONDS) * np.pi / AGAIN)
        a, b = glass(t)
        open_ = float(np.clip((a - max(b, -2.7)) / 5.4, 0, 1))
        round_, high, far, aim, place = 90 - 54 * c, 1.07 + .05 * c + 1.1 * open_, 7.4 - 1.4 * abs(c) ** 1.5 - 1.1 * max(c, 0) ** 3, .59 - .08 * open_, -.05 * c - .45 * max(c, 0) ** 3
    turn_ = np.radians(round_ + 14 * mouse[0])
    eye = np.array([-np.cos(turn_) * far, max(high + .45 * mouse[1] + .010 * np.sin(t * .9), .18), np.sin(turn_) * far])
    eye[0] += place
    age = min([t - s for s in (START, *SHIFTS) if t >= s], default=9.0)
    eye = eye + np.array([np.sin(age * 61), np.sin(age * 47 + 1), 0]) * .012 * np.exp(-age * 5)
    ahead = unit((np.array([place, aim, 0]) - eye)[None])[0]
    right = unit(np.array([[-ahead[2], 0, ahead[0]]]))[0]
    return eye, right, np.cross(right, ahead), ahead


def project(p, cam):
    eye, right, up, ahead = cam
    d = p - eye
    deep = np.maximum(dot(d, ahead), .30)
    near = LENS / deep
    return np.column_stack([dot(d, right) * near, dot(d, up) * near]), near, deep


def rank(deep, front=0.0):
    """The order for the Stack: what is near lies in front."""
    return 8500 - (deep - front) * 240


# ---------------------------------------------------------------------------------------------------------------
# The lamps, and what a mirror sees of them
# ---------------------------------------------------------------------------------------------------------------
HIGH, WIDE, APART = 4.3, 6.4, 7.0                                            # the ceiling, half the width of the tunnel, from lamp to lamp


def mirror(p, r, t, soft=1.0):
    """Follow a line from p in direction r until it hits the tunnel, and say how much light is there."""
    gone, across = far_(t), r[:, 2]
    s = (HIGH - p[:, 1]) / np.maximum(r[:, 1], .02)                          # to the ceiling: two rows of long lamps, dark between them
    x, z = p[:, 0] + r[:, 0] * s, p[:, 2] + across * s
    at = (x - gone) / APART
    cell = np.floor(at)
    on = smooth(0, .5, t - LAMPS - .13 * np.minimum(np.abs(cell - .5), 9))
    a, row = np.abs(at - cell - .5) * APART, np.abs(np.abs(z) - 1.35)
    lamp = smooth(2.45 + .15 * soft, 2.45 - .35 * soft, a) * smooth(.62 + .10 * soft, .62 - .28 * soft, row) * np.where(r[:, 1] > .02, 1.0, 0.0) * np.exp(-s * .055) * on
    glow = .10 * np.exp(-((np.abs(z) - 1.35) / 2.2) ** 2) * smooth(-.1, .5, r[:, 1]) * on
    # The walls: a strip of light along each. Hard above, soft below, as in a car studio
    left = np.where(across > 0, 1.0, -1.0)
    s = (WIDE - p[:, 2] * left) / np.maximum(np.abs(across), .02)
    y, x = p[:, 1] + r[:, 1] * s, p[:, 0] + r[:, 0] * s
    seam = .75 + .25 * smooth(.02, .10, np.abs((x - gone) / APART * 2 % 1 - .5))
    strip = smooth(1.78 + .05 * soft, 1.72 - .05 * soft, y) * smooth(.45, 1.60, y) * seam * np.exp(-s * .05) * float(smooth(LAMPS - .4, LAMPS + 1.2, t))
    s = p[:, 1] / np.maximum(-r[:, 1], .02)                                  # below the horizon: the road, light under the lamps
    floor = smooth(.02, -.10, r[:, 1]) * (.055 + .055 * np.cos((p[:, 0] + r[:, 0] * s - gone) / APART * 2 * np.pi + np.pi)) * np.exp(-s * .10) * float(smooth(LAMPS, LAMPS + 1.5, t))
    return (lamp * 1.55 + glow + floor)[:, None] * COOL + (strip * np.where(across > 0, .95, 0.0))[:, None] * (ICE * .55 + COOL * .35) + (strip * np.where(across > 0, 0.0, 1.2))[:, None] * EMBER


#> 3.2 3
def lights(t):
    """What shines by itself, at this moment."""
    out = np.zeros((13, 3))
    on = float(smooth(EYES, EYES + .05, t) * (1 - .8 * bump(t, EYES + .14, .04)) * (1 - .6 * bump(t, EYES + .28, .04)))
    out[HEAD] = COOL * (.05 * float(smooth(WRITE[0], WRITE[0] + .6, t)) + on + .9 * blip())
    out[TAIL] = EMBER * [1.0, .55, .9] * float(smooth(START - .5, START - .45, t)) * (1.0 + .5 * sum(float(bump(t, s, .15)) for s in SHIFTS))
    out[CABIN] = COOL * (.25 + .75 * float(smooth(EYES + .3, EYES + .8, t)))
    hot = max(float(revs(t)), .9 * blip())
    out[CORE] = HOT * (.2 + 1.2 * hot)
    out[PIPE] = (EMBER + (HOT - EMBER) * hot) * (.10 + 1.1 * hot + 2.4 * flame(t))
    a = turns_(t) / (4 * np.pi) * 6                                          # six fires in two turns
    for i, number in enumerate((0, 5, 1, 3, 2, 4)):
        age = (a - i) % 6
        out[SPARK_1 + number] = (HOT + (COOL - HOT) * np.exp(-age * 4)) * np.exp(-age * 1.5) * 1.5 * float(smooth(START, START + .1, t))
    out[MARK] = 1.0
    return out.astype("f4")


def posture(t):
    """How each group stands: three rows for its turn, and how far it has moved."""
    m, move = np.tile(np.eye(3), (14, 1, 1)), np.zeros((14, 3))

    def spun(a, axis):
        c, s = np.cos(a), np.sin(a)
        return [[c, s, 0], [-s, c, 0], [0, 0, 1]] if axis == 2 else [[1, 0, 0], [0, c, s], [0, -s, c]]
    for g, r in ((WHEEL_FL, 1), (WHEEL_FR, 1), (WHEEL_RL, .95), (WHEEL_RR, .95)):
        m[g] = spun(rolls_(t) * r, 2)
    q = ((t - SECONDS) / AGAIN) % 1                                          # live the wing opens once each round too
    open_ = float(smooth(WING, WING + .35, t) * (1 - smooth(SECONDS - .6, SECONDS, t))) if t < SECONDS else float(smooth(.80, .815, q) * (1 - smooth(.97, .99, q)))
    m[FLAP] = spun(.12 - .50 * open_, 2)
    m[FAN] = spun(turns_(t) * .7, 0)
    for i in range(6):                                                       # pistons that face each other go out and in together
        hand, j = divmod(i, 3)
        move[PISTON_1 + i, 2] = (1 - 2 * hand) * .045 * np.cos(turns_(t) + j * 2 * np.pi / 3)
    return m, move


def nod(t):
    """The body dips and shakes: at the start, at every gear, and a little from the road."""
    age, going = t - START, float(smooth(ROLL, ROLL + 3, t))
    dip = -.018 * float(sum(np.exp(-max(t - s, 0) * 3.5) * np.sin(max(t - s, 0) * 9) for s in SHIFTS))
    shake = .0035 * np.sin(t * 71) * float(smooth(0, .05, age) * np.exp(-max(age, 0) * 2.2)) + .0008 * np.sin(t * 60) * float(smooth(0, .1, age)) + .004 * np.sin(t * 71) * blip()
    return shake + .004 * going * (np.sin(t * 7.1) + .6 * np.sin(t * 11.3 + 1)), dip + .003 * going * np.sin(t * 5.3) - .010 * float(bump(t, ROLL + .9, .7))


RAMP = codes(".:-=+*coaeS8%#@")


def car(t, y, cam, k, below=False):
    """Every letter of the car: move, light, arrive. below: its reflection in the wet road."""
    (m, move), group = posture(t), y["group"]
    a = [look(m[:, i], group) for i in range(3)]
    middle = look(PIVOT, group)

    def moved(v):
        return a[0] * v[:, 0][:, None] + a[1] * v[:, 1][:, None] + a[2] * v[:, 2][:, None]
    p, n, along = moved(y["p"] - middle) + middle + look(move, group), moved(y["n"]), moved(y["along"])
    lift, dip = nod(t)
    p = np.column_stack([p[:, 0], p[:, 1] + (lift + dip * p[:, 0] * .5) * look(RIDES, group), p[:, 2]])
    eye = cam[0] * [1, -1, 1] if below else cam[0]                           # what an eye below the road would see
    d = unit(p - eye)
    x, skin_ = p[:, 0], y["skin"]
    facing_ = np.where(y["hides"] > .5, -dot(n, d), np.abs(dot(n, d)))
    seen_, f = facing_ > .03, np.maximum(facing_, 0)
    # The skin turns to glass
    e0, e1 = glass(t)
    clear = smooth(0, .16, e0 - x) * smooth(0, .16, x - e1)
    scan = bump(x, e0, .045) + bump(x, e1, .045)
    # Paint: a little light of its own, and the lamps it mirrors. The flatter you look at it, the more of a mirror it is
    sees = mirror(p, d + n * (2 * f)[:, None], t)
    grazing = (1 - f) ** 4
    lamps_on = float(smooth(LAMPS, LAMPS + 1.5, t))
    first = .35 * float(smooth(WRITE[0], WRITE[0] + .8, t)) * (1 - .55 * lamps_on)
    pool = .75 - .25 * np.cos((x - far_(t)) / APART * 2 * np.pi)              # each lamp that goes by
    passing = (.5 - .5 * np.cos((x - far_(t)) / APART * 2 * np.pi)) ** 1.4
    soft = ((.05 + .15 * np.maximum(n[:, 1], 0) ** 2 * pool + (.06 + .20 * passing) * np.maximum(n[:, 2] - n[:, 0] * .35, 0) * smooth(-.35, .5, n[:, 1])) * lamps_on
            + first * (.12 + .40 * smooth(.2, 1.0, n[:, 1]) + .30 * smooth(.5, 1, n[:, 2] * .8 - n[:, 0] * .6)))
    back = smooth(.1, .9, n[:, 1] * .35 - n[:, 2]) * lamps_on * .22
    outside = y["rgb"] * (y["light"] * soft)[:, None] * (COOL * 1.15) + y["rgb"] * (y["light"] * back)[:, None] * EMBER
    outside = outside + sees * (y["gloss"] * (.30 + .80 * grazing) * np.minimum(y["light"] + .15, 1.2))[:, None] * (.55 + .45 * y["rgb"])
    shines = look(lights(t), y["lamp"]) * y["glow"][:, None]
    own = np.where((y["lamp"] == MARK)[:, None], y["rgb"] * shines, shines)
    # Of the glass only lines are left, and what is inside gets its light
    ghost = (y["line"] * .30 + .42 * grazing * grazing + .035)[:, None] * ICE
    inside = (.13 + .70 * np.maximum(n[:, 1], 0) ** 1.5 + .28 * smooth(.2, 1, n[:, 2] * .8 + n[:, 0] * .5) + .45 * grazing) * y["light"]
    bare = y["rgb"] * (inside * (.10 + clear))[:, None] * COOL + sees * (y["gloss"] * .35 * clear)[:, None]
    wheels = ((group > 0) & (group < 5))[:, None]
    lit = np.where((skin_ > .5)[:, None], outside * (1 - clear)[:, None] + ghost * clear[:, None], np.where(wheels, outside, bare)) + own * (1 - .6 * clear * skin_)[:, None]
    lit = lit + (scan * skin_ * (.25 + y["line"]))[:, None] * (ICE * 1.3 + .25)
    # It writes itself, from nose to tail
    age = t - WRITE[0] - (WRITE[1] - WRITE[0]) * (x + 2.35) / 4.7 - .35 * y["luck"]
    here = smooth(0, .25, age)
    lit = lit * here[:, None] + (bump(age, .10, .09) * (.35 + .5 * y["line"]))[:, None] * (ICE + .15)
    solid = (y["hides"] > .5) & (here > .5) & seen_ & ((skin_ < .5) | (clear < .5))
    if below:
        p = np.column_stack([x + .010 * np.sin(p[:, 1] * 38 + x * 9 + far_(t) * 4), -p[:, 1], p[:, 2]])
        along = np.column_stack([along[:, 0], -along[:, 1], along[:, 2]])
        lit = lit * (.42 * np.exp(-np.abs(p[:, 1]) * 1.5) * (.55 + .45 * smooth(.30, .60, cloud(x * 3 - far_(t) * 3 + 2000, p[:, 2] * 4 + 20))))[:, None]
    bright = lit.max(1)
    lit = lit * ((np.minimum(bright, .8) + np.maximum(bright - .8, 0) * .40) / np.maximum(bright, .001))[:, None]
    heavy = np.clip(bright, 0, 1)
    heavy = np.where(skin_ > .5, .30 + .70 * heavy ** .42, heavy ** .7)                   # paint is closed: heavy letters, and the light does the rest
    sign = np.where(y["sign"] > 0, y["sign"], look(RAMP, np.rint(heavy * 14 + (y["luck"] - .5) * 1.2).astype(int)))
    xy, near, deep = project(p, cam)
    end, *_ = project(p + along * .01, cam)
    steep = np.sqrt(np.maximum(1 - f ** 2, 0)) / np.maximum(f, .12)
    return Loose(xy, LETTER * k * y["big"] * near, lit, np.where(seen_, sign, 0), end - xy, rank(deep, y["front"]), solid, 5 + np.minimum(steep, 6.0) * min(6.8 * k, 5.5))


# ---------------------------------------------------------------------------------------------------------------
# The tunnel and the road. The letters stand still, what is written on them goes by
# ---------------------------------------------------------------------------------------------------------------
WORDS = "GREEN HELL   NIGHT   9000 RPM  ASCIIMUSE  "                   # painted on the road, as fans do at a race
PLACES = len(WORDS) * 48
LONG = 42.0                                                                  # after so many metres the road starts again


def steps(s, until, thin=6):
    """Places from the car outwards. Further away they are further apart, so on the screen they are not."""
    out = [0.0]
    while out[-1] < until:
        out.append(out[-1] + s * (1 + out[-1] / thin))
    a = np.array(out)
    return np.concatenate([-a[:0:-1], a])


def plan_road(k):
    s = LETTER * k * .92
    parts = []
    for x in steps(s * 1.05, 30, 12):
        wide = 1 + abs(x) / 12
        z = np.arange(-WIDE + .5, 9.4 if abs(x) < 7 else WIDE - .3, s * wide * 1.35)     # beside the car it runs on, past where the camera drives
        parts.append(np.column_stack([np.full(len(z), x), z + s * wide * .6 * chance(x * 7.0, 3), np.full(len(z), wide)]))
    x, z, wide = np.concatenate(parts).T
    return x, z, s * wide, chance(x * 31, z * 57), chance(x * 73, z * 19)


def road(t, plan, cam, k):
    x, z, size, a, b = plan
    gone = far_(t)
    p = np.column_stack([x, x * 0, z])
    d = unit(p - cam[0])
    here = (x - gone) % LONG
    # Wet asphalt is a rough mirror: each letter leans its own way, puddles are smooth
    wet = smooth(.42, .62, cloud(here * 1.1 + 5, z * 1.3 + 30))
    rough = .16 - .12 * wet
    nx, nz = (a - .5) * rough, (b - .5) * rough
    down = -d[:, 1]
    r = np.column_stack([d[:, 0] + 2 * down * nx, down, d[:, 2] + 2 * down * nz])
    sees = mirror(p, r, t, 1.0 + 1.6 * (1 - wet))
    lit = sees * ((.12 + .88 * (1 - down) ** 4) * (.30 + .60 * wet))[:, None]
    on = float(smooth(LAMPS, LAMPS + 1.5, t))
    pool = .5 - .5 * np.cos((x - gone) / APART * 2 * np.pi)
    lit = lit + ((.050 + .050 * pool) * on * (.55 + .9 * a * a) * np.exp(-(z / 8.5) ** 2))[:, None] * (STONE * COOL)
    # Lines, and the words
    line = np.exp(-((z - 3.80) / .06) ** 4) + np.exp(-((z + 3.80) / .07) ** 4) + np.exp(-((z + 1.75) / .06) ** 4) * np.where(here % 7 < 3, 1.0, 0.0)
    row = (z - 2.72) / .74 * 56
    ink = look(WRITING, (np.floor(np.clip(row, 0, 55)) * PLACES + np.floor(here / LONG * PLACES)).astype(int))
    ink = ink * np.where((row >= 0) & (row < 56), 1.0, 0.0) * (.60 + .40 * cloud(here * 9, z * 9))
    paint = np.minimum(line + ink * .85, 1.0)
    lit = lit + (paint * on * (.07 + .15 * pool))[:, None] * COOL
    # The headlights before the nose, the red of the tail, the dark under the car
    ahead = -x - 2.2
    beam = float(lights(t)[HEAD].max()) * np.exp(-(np.maximum(np.abs(z) - .35, 0) / (.35 + .32 * np.maximum(ahead, 0))) ** 2) * smooth(0, .8, ahead) * np.exp(-np.maximum(ahead, 0) * .22)
    lit = lit + (beam * (.16 + .30 * a * a + .45 * paint))[:, None] * COOL
    red = np.exp(-((x - 2.9) / .85) ** 2 - (z / 1.0) ** 2) * smooth(2.1, 2.5, x)
    tail, fire = lights(t)[TAIL], flame(t)
    lit = lit + (red * (.18 + .30 * a))[:, None] * tail + (np.exp(-((x - 3.0) / .7) ** 2 - (z / .5) ** 2) * fire * (.4 + .6 * a))[:, None] * HOT
    shadow = smooth(.95, 1.25, np.abs(z)) + smooth(2.15, 2.45, np.abs(x))
    lit = lit * (.10 + .90 * np.minimum(shadow, 1.0))[:, None]
    xy, near, deep = project(p, cam)
    end, *_ = project(p + ACROSS * .02, cam)
    bright = lit.max(1)
    sign = np.where(paint > .5, codes("#"), look(codes(".-~=~=s="), np.rint(np.clip(bright, 0, 1) * 6 + b).astype(int)))
    fade = smooth(.6, 1.3, deep) * smooth(34, 14, deep)
    return Loose(xy, size * near, lit * fade[:, None], sign, end - xy, rank(deep, -.05))


def plan_tunnel(k):
    """Walls that stand up straight and bend over into a flat arch. Returns where each letter is, and which way the wall faces."""
    s = LETTER * max(k, .6) * 1.55
    arch = np.array([(-WIDE, 0), (-WIDE, .5), (-WIDE, 2.2), (-WIDE + .35, 3.2), (-WIDE + 1.3, 3.9), (-WIDE + 2.9, 4.22), (0, HIGH), (WIDE - 2.9, 4.22), (WIDE - 1.3, 3.9), (WIDE - .35, 3.2), (WIDE, 2.2), (WIDE, 0)])
    long = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(arch, axis=0), axis=1))])
    parts = []
    for x in steps(s * 1.1, 75):
        wide = 1 + abs(x) / 6
        q = np.arange(s * wide / 2, long[-1], s * wide * 1.15)
        parts.append(np.column_stack([np.full(len(q), x), np.interp(q, long, arch[:, 1]), np.interp(q, long, arch[:, 0]), q, np.full(len(q), wide)]))
    x, y, z, q, wide = np.concatenate(parts).T
    return x, y, z, q, s * wide, chance(x * 31, q * 57)


def tunnel(t, plan, cam, k):
    x, y, z, _q, size, luck = plan
    gone = far_(t)
    on = float(smooth(LAMPS - .4, LAMPS + 1.4, t))
    at = (x - gone) / APART
    cell = np.floor(at)
    lamp_on = smooth(0, .5, t - LAMPS - .13 * np.minimum(np.abs(cell - .5), 9))
    a = np.abs(at - cell - .5) * APART
    top = smooth(3.9, 4.2, y)
    lamp = smooth(2.50, 2.35, a) * smooth(.40, .32, np.abs(np.abs(z) - 1.35)) * top * lamp_on
    # Light that the lamps throw on the walls, ribs of concrete, panels with a gap between them
    near_ = np.exp(-((a - .3) / 2.4) ** 2)
    rib = smooth(.30, .22, np.abs(a - 3.5))
    tile = np.where((np.abs((x - gone) / 1.75 % 1 - .5) > .47) | (np.abs(y / .74 % 1 - .5) > .455), .25, 1.0)
    wall = (.055 + .11 * near_) * (.55 + .45 * smooth(4.4, 1.0, y)) * tile * (.85 + .3 * luck) + .05 * rib
    lit = (wall * on)[:, None] * (STONE * COOL)
    strip = smooth(1.76, 1.70, y) * smooth(1.40, 1.48, y) * on * np.where(np.abs((x - gone) / 3.5 % 1 - .5) > .485, .25, 1.0)
    halo = np.exp(-((y - 1.6) / .55) ** 2) * on * .14
    far_side = z < 0
    lit = lit + ((strip * .80 + halo) * np.where(far_side, 1.0, 0.0))[:, None] * EMBER * 1.2 + ((strip * .80 + halo) * np.where(far_side, 0.0, 1.0))[:, None] * ICE
    lit = lit + (lamp * .85)[:, None] * COOL + (np.exp(-(np.maximum(np.abs(np.abs(z) - 1.35) - .4, 0) / .5) ** 2) * top * smooth(3.1, 2.2, a) * lamp_on * .16)[:, None] * COOL
    p = np.column_stack([x, y, z])
    xy, near, deep = project(p, cam)
    end, *_ = project(p + ACROSS * .02, cam)
    fade = smooth(4.5, 6.5, deep) * smooth(76, 30, deep)                     # what is right beside the camera is left out
    sign = np.where(lamp > .5, codes("="), np.where(strip > .5, codes("="), look(codes(".:-=+#"), np.rint(np.clip(lit.max(1), 0, .4) * 12 + luck).astype(int))))
    return Loose(xy, size * near, lit * fade[:, None], sign, end - xy, rank(deep, -.3))


# ---------------------------------------------------------------------------------------------------------------
# The air. It knows the shape of the car before we do
# ---------------------------------------------------------------------------------------------------------------
def plan_air(k):
    """Threads of air. Each keeps its direction round the car, and is pushed outward by as much as the car is thick there."""
    u, v = (q.ravel() for q in np.meshgrid(np.linspace(0, STATIONS - 1, 220), np.linspace(0, LINES - 1, 90)))
    body = shell_at(u, v)
    core = .40
    xs = np.linspace(-6, 7, 261)                                             # how thick the car is, for each place along it and each direction
    thick = np.zeros((261, 40))
    i = np.clip(np.rint((body[:, 0] + 6) / .05).astype(int), 0, 260)
    j = np.clip(np.rint((np.arctan2(body[:, 1] - core, body[:, 2]) + .25) / (np.pi / 2 + .25) * 39).astype(int), 0, 39)
    np.maximum.at(thick, (i, j), np.hypot(body[:, 1] - core, body[:, 2]))
    for _ in range(2):                                                       # fill what was missed
        thick = np.maximum(thick, np.maximum(np.roll(thick, 1, 1), np.roll(thick, -1, 1)) * (thick == 0))
    wide = np.exp(-(np.arange(-24, 25) / 5.0) ** 2)                          # air gives way before it has to, and closes slowly behind
    late = np.exp(-np.maximum(np.arange(-24, 25), 0) / 14.0) * (np.arange(-24, 25) >= 0)
    near_ = np.array([np.convolve(row, wide / wide.sum(), "same") for row in thick.T]).T
    after = np.array([np.convolve(row, late / late.sum(), "same") for row in thick.T]).T
    thick = np.maximum(np.maximum(near_, thick), after * .9)
    rng = np.random.default_rng(9)
    count = 230
    way = rng.uniform(-.20, np.pi / 2, count)
    hand = np.where(rng.random(count) < .62, 1, -1)
    start = .06 + .62 * rng.random(count) ** 1.5
    s = LETTER * max(k, .5) * 1.15
    x = np.arange(-4.6, 5.4, s)
    parts = []
    for c in range(count):
        f = (way[c] + .25) / (np.pi / 2 + .25) * 39
        lo = int(f)
        full = np.interp(x, xs, thick[:, lo] * (1 - f + lo) + thick[:, min(lo + 1, 39)] * (f - lo))
        far = np.sqrt((start[c] * 1.15) ** 2 + full ** 2) + .025
        lift = .34 * smooth(1.7, 3.2, x) * np.sin(max(way[c], 0)) ** 2       # the wing throws the air up
        y, z = core + far * np.sin(way[c]) + lift, far * np.cos(way[c]) * hand[c]
        press = np.gradient(far, x)
        parts.append(np.column_stack([x, np.maximum(y, .05), z, np.full(len(x), c), press, start[c] * np.ones(len(x))]))
    x, y, z, c, press, out = np.concatenate(parts).T
    p = np.column_stack([x, y, z])
    return {"p": p.astype("f4"), "way": np.gradient(p, axis=0).astype("f4"), "c": c.astype("f4"), "luck": chance(c, 5.0).astype("f4"), "two": chance(c, 8.0).astype("f4"),
            "press": press.astype("f4"), "out": out.astype("f4")}


def air(t, y, cam, k):
    p, luck = y["p"], y["luck"]
    x = p[:, 0]
    e0, e1 = glass(t)
    open_ = float(np.clip((e0 - max(e1, -2.7)) / 5.4, 0, 1))
    alone = float(smooth(.2, 1.4, t) * (1 - .95 * smooth(WRITE[0] + .8, WRITE[1] + .6, t)))
    fast = float(smooth(ROLL + 1.5, ROLL + 5, t))
    strong = alone + fast * (.045 + .55 * open_ + .10 * float(bump(t, 17.6, 1.3)))
    speed = 2.6 + 1.6 * luck + 4.0 * fast
    flow = (x / (2.0 + 1.6 * y["two"]) - t * speed / 3.0 + luck * 7) % 1.0
    pulse = np.exp(-((1 - flow) / .30) ** 2) + .18
    comes = smooth(0, .5, (t - .2) * 5.5 - (x + 4.6) - 1.5 * luck)            # the first breath of wind
    hug = np.exp(-y["out"] * 2.2)
    light = pulse * comes * strong * (.35 + .95 * hug) * smooth(5.3, 3.6, x) * smooth(-4.6, -3.6, x)
    push = np.clip(y["press"] * 1.6, 0, 1)                                   # where it is pushed away it glows: there it presses on the car
    rgb = blend(blend(np.column_stack([x * 0 + AIR[0], x * 0 + AIR[1], x * 0 + AIR[2]]), COOL, .75 * push), EMBER * 1.2, .85 * open_ * push)
    light = np.where(light < .07, 0.0, light)                               # too faint to see: then it would only be a dark speck on the paint
    wave = .012 * np.sin(x * 5 - t * 7 + luck * 40) * smooth(1.8, 4.0, x) * 3
    p = np.column_stack([x, p[:, 1] + wave, p[:, 2]])
    xy, near, deep = project(p, cam)
    end, *_ = project(p + y["way"], cam)
    sign = look(codes("-~-=~-"), (luck * 6 + flow * 2).astype(int))
    return Loose(xy, LETTER * max(k, .5) * .72 * near, rgb * (light * (1 + .8 * push) * .78)[:, None], sign, end - xy, rank(deep, .02))


# ---------------------------------------------------------------------------------------------------------------
# Loose light: the beams of the headlights, the flame, sparks and spray
# ---------------------------------------------------------------------------------------------------------------
def beams(t, cam, k):
    """Two cones of light in the damp air."""
    on = float(lights(t)[HEAD].max())
    i = np.arange(1500)
    a, b, c = (chance(i + 1.0, q) for q in (31, 32, 33))
    long = (a + t * .10 * (.4 + b)) % 1.0
    far, wide = .10 + 3.4 * long, .10 + .34 * long
    turn_ = c * 6.283
    x = LAMP_AT[0] - .10 - far
    y = LAMP_AT[1] + np.sin(turn_) * wide * np.sqrt(b) - .10 * far
    z = np.where(i % 2 == 0, 1.0, -1.0) * (LAMP_AT[2] + .02 * far) + np.cos(turn_) * wide * np.sqrt(b)
    light = on * .36 * (1 - long) ** 1.6 * (1 - .6 * b) * smooth(0, .06, long)
    xy, near, deep = project(np.column_stack([x, np.maximum(y, .02), z]), cam)
    light = light * smooth(3.0, 4.6, deep)                                   # right before the lens it would be dust
    light = np.where(light < .13, 0.0, light)
    return Loose(xy, LETTER * max(k, .5) * .75 * near, light[:, None] * COOL, look(codes(".:-~"), (b * 4).astype(int)), np.zeros((len(i), 3)), rank(deep))


def fire(t, cam, k):
    """Blue at the pipe, then yellow, then red. Sparks fly on."""
    power = flame(t)
    i = np.arange(900)
    a, b, c = (chance(i + 1.0, q) for q in (41, 42, 43))
    q = (a + t * (6 + 5 * b)) % 1.0
    long = (.22 + .75 * power) * (.5 + .5 * c)
    x = 2.27 + q * long
    wide = .030 + .080 * np.sin(np.pi * np.minimum(q * 1.1, 1)) * power
    way = c * 40
    y = .235 + np.cos(way) * wide * b + .06 * q * q
    z = np.where(i % 2 == 0, .063, -.063) * (1 - .4 * q) + np.sin(way) * wide * b
    rgb = blend(blend(np.broadcast_to(np.array([.35, .55, 1.4]), (len(i), 3)), HOT * 1.3, smooth(.04, .22, q)), EMBER, smooth(.45, .95, q))
    light = (1 - q) ** .8 * min(power * 1.5, 1.25)
    xy, near, deep = project(np.column_stack([x, y, z]), cam)
    return Loose(xy, LETTER * max(k, .5) * .85 * near, rgb * light[:, None], look(codes("*+x#%"), (b * 5).astype(int)), np.zeros((len(i), 3)), rank(deep, .1))


def spray(t, cam, k):
    """Water that the tyres throw up. It catches the red light."""
    going = float(smooth(ROLL + .8, ROLL + 4, t))
    i = np.arange(1100)
    a, b, c = (chance(i + 1.0, q) for q in (51, 52, 53))
    q = (a + t * (.9 + .7 * b)) % 1.0
    rear = i % 5 > 0
    x = np.where(rear, REAR_AXLE + .28, FRONT_AXLE + .28) + q * (2.6 * going) * (.6 + .5 * c)
    y = .05 + (.10 + .50 * b) * np.sin(np.minimum(q * 1.7, np.pi / 2)) * (1 - .55 * q) * going
    z = np.where(i % 2 == 0, 1.0, -1.0) * (.80 + .10 * c + .30 * q * c)
    lit = (np.sin(np.pi * q) * (.16 + .16 * c) * going)[:, None] * COOL + (np.sin(np.pi * q) * np.where(x > 2.2, .28, 0.0) * going)[:, None] * EMBER
    xy, near, deep = project(np.column_stack([x, y, z]), cam)
    return Loose(xy, LETTER * max(k, .5) * .62 * near, lit, look(codes(".:'`"), (b * 4).astype(int)), np.zeros((len(i), 3)), rank(deep))


# ---------------------------------------------------------------------------------------------------------------
# Putting it together, 60 times a second
# ---------------------------------------------------------------------------------------------------------------
WRITING = on_card(dots(WORDS).ravel().astype("f4"))
@kept
def plan(k):
    return on_card({"car": build(k), "below": build(max(k * 1.5, .75), False), "lamp": plan_lamp(k), "road": plan_road(max(k, .5)), "tunnel": plan_tunnel(k), "air": plan_air(k)})


def draw(t, mouse, k):
    p, t, mouse = plan(k), float(t), touch(mouse)
    FEELS["hand"] = mouse
    cam = camera(t, mouse)
    # Everything is there from the first moment, only dark: a layer that came in later would have to be made ready while you watch
    layers = [air(t, p["air"], cam, k), car(t, p["car"], cam, k), lamp(t, p["lamp"], cam), car(t, p["below"], cam, max(k * 1.5, .75), True), tunnel(t, p["tunnel"], cam, k), road(t, p["road"], cam, k),
              beams(t, cam, k), fire(t, cam, k), spray(t, cam, k)]
    layers += sparks(mouse, [HOT, EMBER, COOL], k, many=60, reach=.42, fall=.50, over=1.1, size=.018, signs="*+.")
    return Stack(layers, step=.0125 * k, give=(1, .02, 0, .02, .03, .03, .1))


#> 9.6
scene = Scene(seconds=SECONDS, background="black", letters=70)
racer = scene.add(Letters(draw=draw, plan=plan, finest=.42))                             # finer than this adds letters nobody can tell apart
scene.mouse.follow(racer)
scene.camera.place(at=(0, 0, 7), look=(0, 0, 0), zoom=20.25)
scene.ending("dissolve", over=1.2)
scene.play()
