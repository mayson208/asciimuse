"""A narrow street at night, in the rain. The power fails, and the neon comes back one sign at a time.

All of it is lit at once, and nobody looks at any of it. Then a fuse blows, far away, and the dark comes up the street towards you.
For a moment there are stars over the city, and two eyes on a crate. One small sign finds its way back, then another. The last to come is
the big one, over the street, that never worked before.

How the script works: build() makes the whole street once, as one long list of letters: walls, pipes, cables, signs, the wet road. For each
letter it works out which three lamps reach it best. draw() then only moves the camera and switches lamps, so every sign really lights
the walls and the road around it. Behind each window lies a room, found by following your line of sight through the glass.

All measures are in metres. x runs to the right (the street is ten wide), y up from the road, z towards you. The far end is at -60.
"""
import numpy as np

from asciimuse import Letters, Loose, Scene, Stack, craft, look, on_card
from asciimuse.craft import blend, bump, chance, cloud, codes, colour, dot, kept, smooth, touch, unit

SECONDS = 22

# ---------------------------------------------------------------------------------------------------------------
# The story, in seconds
# ---------------------------------------------------------------------------------------------------------------
#> 0.2 6
WRITE = 3.2                                                                  # the street writes itself, from the ground up
CUT = 5.6                                                                    # a fuse blows at the far end, and the dark comes closer
FALLS = 1.1                                                                  # in this time it is here
FIRST_BACK, LAST_BACK = 8.5, 14.4                                            # the signs return one by one, faster and faster
BIG = 15.0                                                                   # the big one, letter by letter
RAYS = 17.3                                                                  # and what is above it
AGAIN = 34.0                                                                 # live, a short dip runs through the street every so many seconds
TRAIN = 16.0                                                                 # a train crosses, and live it comes back twice in that time

# ---------------------------------------------------------------------------------------------------------------
# Colours
# ---------------------------------------------------------------------------------------------------------------
PINK, CYAN, VIOLET, AMBER = colour("#ff2f92"), colour("#22e6ff"), colour("#9a4dff"), colour("#ffa02a")
RED, GREEN, WARM, WHITE_ = colour("#ff2a2a"), colour("#3dff9a"), colour("#ffc27a"), colour("#dff2ff")
CONCRETE, TILE, BRICK, METAL = colour("#a8a4bc"), colour("#b8c0d4"), colour("#b87a78"), colour("#8c96b4")
ASPHALT, PAINT_, STEEL, WOOD = colour("#7c809a"), colour("#dfe4f0"), colour("#8e98b8"), colour("#b88a62")
NIGHT, MOONSHINE, HAZE = colour("#5a78c8"), np.array([.42, .60, 1.0]), colour("#b0409a")

# ---------------------------------------------------------------------------------------------------------------
# Writing with tubes. Each letter is a few strokes through places in a box, 0 to 1 wide and 0 to 1 high.
# ---------------------------------------------------------------------------------------------------------------


def bow(x, y, rx, ry, a, b, n=9):
    """A piece of a circle, from angle a to b in degrees."""
    q = np.radians(np.linspace(a, b, n))
    return [(x + rx * np.cos(c), y + ry * np.sin(c)) for c in q]


GLYPHS = {
    "A": [[(.08, 0), (.5, 1), (.92, 0)], [(.22, .34), (.78, .34)]],
    "B": [[(.12, 0), (.12, 1)], [(.12, 1), *bow(.52, .76, .32, .24, 90, -90), (.12, .52)], [(.12, .52), *bow(.54, .26, .36, .26, 90, -90), (.12, 0)]],
    "C": [bow(.54, .5, .42, .5, 48, 312, 15)],
    "D": [[(.12, 0), (.12, 1), *bow(.42, .5, .48, .5, 90, -90, 13), (.12, 0)]],
    "E": [[(.86, 1), (.12, 1), (.12, 0), (.86, 0)], [(.12, .52), (.70, .52)]],
    "G": [[*bow(.52, .5, .42, .5, 48, 330, 15), (.90, .46), (.56, .46)]],
    "H": [[(.12, 0), (.12, 1)], [(.88, 0), (.88, 1)], [(.12, .5), (.88, .5)]],
    "I": [[(.5, 0), (.5, 1)], [(.26, 1), (.74, 1)], [(.26, 0), (.74, 0)]],
    "K": [[(.14, 0), (.14, 1)], [(.86, 1), (.16, .44)], [(.38, .62), (.88, 0)]],
    "L": [[(.16, 1), (.16, 0), (.86, 0)]],
    "M": [[(.08, 0), (.08, 1), (.5, .36), (.92, 1), (.92, 0)]],
    "N": [[(.12, 0), (.12, 1), (.88, 0), (.88, 1)]],
    "O": [bow(.5, .5, .42, .5, 90, 450, 19)],
    "P": [[(.14, 0), (.14, 1), *bow(.50, .73, .36, .27, 90, -90), (.14, .46)]],
    "R": [[(.14, 0), (.14, 1), *bow(.50, .73, .36, .27, 90, -90), (.14, .46)], [(.48, .46), (.90, 0)]],
    "S": [[*bow(.5, .75, .36, .25, 30, 270, 11), *bow(.5, .25, .38, .25, 90, -150, 11)]],
    "T": [[(.06, 1), (.94, 1)], [(.5, 1), (.5, 0)]],
    "U": [[(.12, 1), (.12, .36), *bow(.5, .36, .38, .36, 180, 360, 9), (.88, 1)]],
    "Y": [[(.08, 1), (.5, .5), (.92, 1)], [(.5, .5), (.5, 0)]],
    "Z": [[(.12, 1), (.88, 1), (.12, 0), (.90, 0)]],
    "J": [[(.72, 1), (.72, .28), *bow(.42, .28, .30, .28, 0, -160, 7)]],
    "2": [[*bow(.5, .72, .36, .28, 160, -30, 9), (.12, 0), (.90, 0)]],
    "4": [[(.70, 0), (.70, 1), (.08, .30), (.94, .30)]],
    # A few Japanese ones, as they hang there: ra - me n (noodles), ho te ru (hotel), ka ra o ke, ba - (bar)
    "ra": [[(.20, .94), (.80, .94)], [(.10, .66), (.88, .66), (.80, .34), (.42, .02)]],
    "|": [[(.5, .96), (.5, .04)]],
    "me": [[(.80, .96), (.58, .46), (.10, .04)], [(.22, .66), (.86, .20)]],
    "n": [[(.12, .88), (.38, .70)], [(.10, .08), (.50, .22), (.92, .76)]],
    "ho": [[(.08, .72), (.92, .72)], [(.5, 1), (.5, .04), (.36, .12)], [(.28, .50), (.08, .20)], [(.72, .50), (.92, .20)]],
    "te": [[(.22, .92), (.78, .92)], [(.06, .62), (.94, .62)], [(.54, .62), (.46, .26), (.22, .02)]],
    "ru": [[(.30, .92), (.28, .42), (.06, .04)], [(.58, .96), (.58, .08), (.76, .16), (.96, .44)]],
    "ka": [[(.10, .70), (.88, .70), (.82, .20), (.70, .04), (.58, .12)], [(.48, .98), (.42, .50), (.12, .04)]],
    "o": [[(.08, .70), (.92, .70)], [(.62, .98), (.62, .04), (.46, .10)], [(.60, .68), (.10, .14)]],
    "ke": [[(.30, .98), (.10, .54)], [(.24, .74), (.92, .74)], [(.62, .74), (.55, .30), (.30, .02)]],
    "ba": [[(.32, .76), (.08, .08)], [(.60, .80), (.92, .08)], [(.70, 1), (.76, .88)], [(.86, 1), (.92, .88)]],
}
# Pictures made of tubes, in the same kind of box
PICTURES = {
    "bowl": [[(.05, .50), (.95, .50), *bow(.5, .50, .42, .42, 0, -180, 13), (.05, .50)], [(.34, .08), (.30, 0), (.70, 0), (.66, .08)], [(.52, .56), (.98, .98)], [(.42, .56), (.90, 1.02)],
             [(.18, .62), (.24, .72), (.16, .82), (.22, .94)], [(.36, .66), (.42, .76), (.34, .86), (.40, .98)]],
    "glass": [[(.08, .95), (.92, .95), (.5, .46), (.08, .95)], [(.5, .46), (.5, .06)], [(.24, .02), (.76, .02)], bow(.70, .92, .12, .12, 0, 360, 11), [(.24, .80), (.76, .80)]],
    "fish": [[(.96, .52), *bow(.60, .52, .34, .25, 20, 160, 9), (.10, .84), (.18, .52), (.10, .20), *bow(.60, .52, .34, .25, 200, 340, 9), (.96, .52)], bow(.80, .58, .03, .03, 0, 360, 6),
             bow(.62, .52, .10, .18, -70, 70, 7), bow(.46, .52, .10, .18, -70, 70, 7)],
    "arrow": [[(.5, 1), (.5, .10)], [(.12, .46), (.5, .04), (.88, .46)]],
    "note": [[(.34, .20), (.34, .94), (.84, 1.0), (.84, .30)], bow(.24, .18, .12, .10, 0, 360, 11), bow(.74, .28, .12, .10, 0, 360, 11), [(.34, .78), (.84, .84)]],
    "cat": [[(.18, .30), (.14, .94), (.36, .74), (.64, .74), (.86, .94), (.82, .30), *bow(.5, .30, .32, .24, 0, -180, 9)], bow(.36, .50, .04, .07, 0, 360, 7), bow(.64, .50, .04, .07, 0, 360, 7),
            [(.44, .28), (.5, .23), (.56, .28)], [(.02, .36), (.26, .32)], [(.98, .36), (.74, .32)]],
}


def parts_of(text):
    """The letters of a sign. A list holds letters by name."""
    return list(text) if isinstance(text, (str, tuple)) else text


def away_from(x, y, line):
    """How far each place is from a line through these points."""
    out = np.full(len(x), 99.0)
    line = np.asarray(line, float)
    for (ax, ay), (bx, by) in np.stack([line[:-1], line[1:]], 1):
        dx, dy = bx - ax, by - ay
        q = np.clip(((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy + 1e-12), 0, 1)
        out = np.minimum(out, np.hypot(x - ax - q * dx, y - ay - q * dy))
    return out


# ---------------------------------------------------------------------------------------------------------------
# The street, in tables. Side: -1 is left, 1 is right.
# ---------------------------------------------------------------------------------------------------------------
# side, from z, to z, distance of the front from the middle, height, made of, how wide a window bay is, what is on the ground floor
HOUSES = [(-1, 16, 6.5, 5.2, 10.5, "tile", 1.9, "shutter"), (-1, 6.5, -1.0, 5.0, 8.6, "concrete", 1.7, "shop"), (-1, -1.0, -8.5, 5.4, 11.4, "brick", 1.6, "door"),
          (-1, -8.5, -15, 5.0, 9.2, "tile", 1.8, "shop"), (-1, -15, -24, 5.5, 13.0, "concrete", 1.9, "shutter"), (-1, -24, -34, 5.1, 10.0, "brick", 1.7, "shop"),
          (-1, -34, -46, 5.4, 14.0, "metal", 2.0, "shop"), (-1, -46, -60, 5.0, 11.0, "tile", 2.0, "shop"),
          (1, 16, 8.0, 5.0, 9.0, "brick", 1.7, "shop"), (1, 8.0, 1.0, 5.4, 11.2, "metal", 1.8, "door"), (1, 1.0, -6.0, 5.1, 8.2, "tile", 1.7, "shop"),
          (1, -6.0, -14, 5.5, 12.2, "concrete", 1.8, "shutter"), (1, -14, -22, 5.0, 9.4, "brick", 1.6, "shop"), (1, -22, -33, 5.4, 12.6, "tile", 1.9, "shop"),
          (1, -33, -45, 5.0, 10.4, "concrete", 1.9, "shop"), (1, -45, -60, 5.3, 13.0, "metal", 2.0, "shop")]

# What it says, how, side, z, height of its middle, how tall, its colour, the colour of its frame. In the order in which they come back
SIGNS = [(("ba", "|"), "tube", -1, -2.4, 3.9, 1.7, PINK, VIOLET), ("glass", "picture", -1, -2.4, 5.6, 1.25, CYAN, None),
         ("bowl", "picture", 1, -1.8, 4.35, 1.35, AMBER, None),
         ("HOTEL", "tube", -1, -11.5, 5.7, 3.7, CYAN, PINK), (("ka", "ra", "o", "ke"), "tube", 1, -12.0, 5.2, 3.2, GREEN, VIOLET),
         ("24H", "box", -1, -16.0, 3.7, 1.7, WHITE_, CYAN), ("note", "picture", 1, -12.0, 7.6, 1.3, PINK, None), ("CODE", "tube", 1, -4.6, 7.9, 2.5, PINK, CYAN),
         (("ho", "te", "ru"), "box", -1, -20.0, 6.4, 3.0, VIOLET, WHITE_), ("SUSHI", "tube", 1, -18.5, 5.7, 3.8, CYAN, RED), ("fish", "picture", 1, -18.5, 8.3, 1.3, AMBER, None),
         ("PYTHON", "box", -1, -26.0, 6.3, 4.4, GREEN, WHITE_), ("RAMEN", "box", 1, 2.2, 5.0, 3.0, RED, WARM), ("cat", "picture", -1, -5.4, 7.5, 1.7, AMBER, None), ("ARCADE", "tube", 1, -25.0, 6.6, 4.8, VIOLET, CYAN),
         ("BAR", "tube", -1, -31.0, 4.6, 2.4, RED, AMBER), (("ra", "|", "me", "n"), "box", 1, -31.0, 5.4, 3.4, AMBER, WHITE_), ("MOTEL", "tube", -1, -38.0, 7.0, 4.6, PINK, CYAN),
         ("JAZZ", "tube", 1, -39.0, 6.2, 3.6, AMBER, PINK), ("arrow", "picture", -1, -38.0, 10.3, 1.6, AMBER, None), ("24H", "tube", 1, -48.0, 6.0, 3.4, CYAN, RED),
         ("SUSHI", "box", -1, -50.0, 6.6, 4.4, PINK, WHITE_)]
WORD = "IMAGINE"
GATE = -7.0                                                                  # where the big sign stands
STALL = (3.05, 4.75, -3.6, -1.0)                                             # the noodle stall: x from and to, z from and to
CAT = np.array([-1.92, .78, 1.55])                                           # it sits on a crate
TRACK = -30.0                                                                # the railway crosses here
POLES = [(-4.15, 4.6), (4.25, -4.6), (-4.2, -13.0), (4.2, -20.5), (-4.2, -28.0), (4.2, -40.0)]

# Everything that can be switched. Number 0 is always dark
S0 = 1
SHOPS = S0 + len(SIGNS)                                                      # one lamp for the ground floor of each house
HOMES = SHOPS + len(HOUSES)                                                  # the windows hang on 24 fuses
COOK, LANTERN, VENDING, TUBE = range(HOMES + 24, HOMES + 28)
BIG0 = TUBE + 1                                                              # the seven letters
BULBS = BIG0 + 7                                                             # four rows of bulbs that run round it
RAY0 = BULBS + 4                                                             # and nine rays
TOWER, BEACON, CANDLE = range(RAY0 + 9, RAY0 + 12)
LAMPS = CANDLE + 1

COLOURS = np.zeros((LAMPS, 3))
PLACE = np.zeros((LAMPS, 3))                                                 # where a lamp hangs, which way it shines, how strong it is
SHINES = np.zeros((LAMPS, 3))
POWER = np.zeros(LAMPS)


#> 4.4 3
def front_at(side, z):
    """How far the houses stand from the middle of the street there."""
    return next((h[3] for h in HOUSES if h[0] == side and h[2] <= z <= h[1]), 5.2)


def sign_box(sign):
    """Middle, width and height of a sign. It hangs on a wall, and its face looks down the street towards you."""
    text, kind, side, z, y, tall, *_ = sign
    count = 1 if kind == "picture" else len(parts_of(text))
    wide = tall * 1.05 if kind == "picture" else tall / count * 1.05
    return np.array([side * (front_at(side, z) - .30 - wide / 2), y, z]), wide, tall, count


for i_, sign_ in enumerate(SIGNS):
    PLACE[S0 + i_], wide_, tall_, _ = sign_box(sign_)
    COLOURS[S0 + i_], SHINES[S0 + i_] = sign_[6], (-.45 * sign_[2], -.15, 1)
    POWER[S0 + i_] = .9 + .55 * wide_ * tall_ ** .5
for i_, (side_, z0_, z1_, x_, *_r) in enumerate(HOUSES):
    COLOURS[SHOPS + i_] = (WARM, WHITE_, WARM, colour("#ff9ad0"))[i_ % 4]
    PLACE[SHOPS + i_], SHINES[SHOPS + i_], POWER[SHOPS + i_] = (side_ * (x_ - .35), 2.0, (z0_ + z1_) / 2), (-side_, -.2, 0), 1.15 if _r[3] == "shop" else .35
COLOURS[HOMES:HOMES + 24] = np.array([(WARM, colour("#ffd9a0"), colour("#a8d8ff"), colour("#ffb060"), colour("#ff9ac8"), WARM)[i % 6] for i in range(24)])
COLOURS[COOK], PLACE[COOK], SHINES[COOK], POWER[COOK] = WARM, (3.8, 1.95, -2.2), (-.5, -.5, .6), 2.0
COLOURS[LANTERN], PLACE[LANTERN], SHINES[LANTERN], POWER[LANTERN] = RED, (3.0, 2.3, -.8), (-.6, -.3, .7), 1.3
COLOURS[VENDING], PLACE[VENDING], SHINES[VENDING], POWER[VENDING] = WHITE_, (-4.1, 1.2, -.5), (.2, -.1, 1), 1.5
COLOURS[TUBE], PLACE[TUBE], SHINES[TUBE], POWER[TUBE] = WHITE_, (-4.6, 3.1, 4.2), (.6, -.7, .1), .9
for i_ in range(7):
    COLOURS[BIG0 + i_], PLACE[BIG0 + i_], SHINES[BIG0 + i_], POWER[BIG0 + i_] = blend(PINK, colour("#ff5ab4"), np.float64(.4)), ((i_ - 3) * 1.18, 6.2, GATE + .3), (0, -.35, 1), 2.1
COLOURS[BULBS:BULBS + 4], COLOURS[RAY0:RAY0 + 9] = WARM, CYAN
for i_ in range(9):
    PLACE[RAY0 + i_], SHINES[RAY0 + i_], POWER[RAY0 + i_] = ((i_ - 4) * .7, 8.8, GATE + .3), (0, -.3, 1), .8
COLOURS[TOWER], COLOURS[BEACON], COLOURS[CANDLE] = colour("#ffe0b0"), RED, colour("#ff8a30")
SHINES = SHINES / np.maximum(np.linalg.norm(SHINES, axis=1), 1e-9)[:, None]

# When each of them comes on for the first time, and when it comes back
rng_ = np.random.default_rng(5)
START = 1.0 + 2.6 * rng_.random(LAMPS)
RETURN = np.full(LAMPS, 99.0)
q_ = np.linspace(0, 1, len(SIGNS))
RETURN[S0:S0 + len(SIGNS)] = FIRST_BACK + (LAST_BACK - FIRST_BACK) * (1 - (1 - q_) ** 1.0) ** .62                                      # slow at first, then faster
RETURN[SHOPS:SHOPS + len(HOUSES)] = 11.0 + 3.6 * rng_.random(len(HOUSES))
RETURN[HOMES:HOMES + 24] = 11.5 + 4.5 * rng_.random(24)
RETURN[[COOK, LANTERN, VENDING, TUBE, TOWER, BEACON]] = 9.7, 10.0, 10.6, 12.2, 17.6, 10.4
START[BIG0:BIG0 + 7], RETURN[BIG0:BIG0 + 7] = 99, BIG + .26 * np.arange(7)
START[BULBS:BULBS + 4], RETURN[BULBS:BULBS + 4] = 99, BIG - .25
START[RAY0:RAY0 + 9], RETURN[RAY0:RAY0 + 9] = 99, RAYS + .07 * np.abs(np.arange(9) - 4)
START[HOMES], RETURN[HOMES] = 99, 99                                         # nobody is home there
START[HOMES + 1], RETURN[HOMES + 1] = 99, 99
WHERE = np.where(PLACE[:, 2] == 0, -20 + 24 * chance(np.arange(LAMPS) + 1.0, 3), PLACE[:, 2])               # how far up the street, for the dark that comes closer


def struck(age, seed):
    """A neon tube that is switched on: it stutters, flashes, and settles."""
    pulse = np.where(chance(np.floor(np.maximum(age, 0) * 26), seed) > .52 - .5 * np.clip(age / .7, 0, 1), 1.0, .06)
    return np.where(age < 0, 0, np.where(age < .60, pulse, 1.0)) * (1 + .55 * np.exp(-np.maximum(age - .55, 0) * 5) * (age > .55))


def levels(t, mouse, cam):
    """How bright every lamp is."""
    i = np.arange(LAMPS)
    seed = i * 1.37 + 2
    falls = CUT + FALLS * np.clip((WHERE + 52) / 58, 0, 1)
    before = struck(t - START, seed) * np.where(t < falls, np.where(t > falls - .22, .25 + 1.1 * (chance(np.floor(t * 40), seed) > .5), 1.0), 0)
    out = before + struck(t - RETURN, seed + 9)
    out = out * (.955 + .045 * np.sin(t * 50 + seed * 9))                    # the mains hums
    for bad in (S0 + 4, S0 + 15):                                            # these two never quite make it
        out[bad] *= .30 if chance(np.floor(t * 11), bad * 1.0) > .86 else 1.0
    if t > SECONDS:
        q = (t - SECONDS) % AGAIN - (AGAIN - 7) - .9 * np.clip((WHERE + 52) / 58, 0, 1)                   # live: a dip runs through the street
        out = out * np.where((q > 0) & (q < .55), np.where(chance(np.floor(t * 30), seed) > .6, .7, .08), 1.0)
        home = (i >= HOMES + 2) & (i < HOMES + 24)                           # and people switch lamps off and on
        out = out * np.where(home & (chance(np.floor(t / 23 + seed), seed) > .8), .0, 1.0)
    run = .25 + .95 * (.5 + .5 * np.cos((np.arange(4) / 4 - t * 1.1) * 2 * np.pi)) ** 3
    out[BULBS:BULBS + 4] *= run
    sweep = .55 + .65 * bump((t * .55) % 1.6, np.abs(np.arange(9) - 4) / 4 + .1, .22)
    out[RAY0:RAY0 + 9] *= sweep
    out[BEACON] *= .15 + 1.1 * float(smooth(.4, .9, np.sin(t * 2.4)))
    out[CANDLE] = float(smooth(CUT + 1.5, CUT + 2.3, t) * (1 - smooth(14, 15, t))) * (.8 + .2 * np.sin(t * 9) * np.sin(t * 5.3))
    out[BIG0:BIG0 + 7] = np.maximum(out[BIG0:BIG0 + 7], .05 * alive(t))      # not lit yet, but you can just read it
    out[RAY0:RAY0 + 9] = np.maximum(out[RAY0:RAY0 + 9], .05 * alive(t))
    xy, _, deep = project(PLACE, cam)
    for age, x, y in mouse.last():                                           # touch a sign, and it goes out, stutters, and comes back
        if age < 3:
            i = NEON[np.argmin(np.hypot(*(xy[NEON] - [x, y]).T) + 9 * (deep[NEON] < .5))]
            out[i] *= struck(age - .12, i * 1.37 + 5) if age > .12 else 0
    out[0] = 0
    return out


NEON = np.r_[S0:S0 + len(SIGNS), BIG0:BIG0 + 7, LANTERN, VENDING]            # what a hand can put out for a moment


def alive(t):
    """How much of the city has power: 1 all, 0 nothing. The stars show when it is dark."""
    return float(smooth(1.0, 3.6, t) * (1 - smooth(CUT, CUT + FALLS + .2, t)) + .75 * smooth(FIRST_BACK + 1, LAST_BACK + 1, t) + .25 * smooth(BIG, RAYS, t))


# ---------------------------------------------------------------------------------------------------------------
# The camera walks up the street, a little above the ground, and looks up at the end
# ---------------------------------------------------------------------------------------------------------------
LENS = 1.9                                                                   # at this distance one metre is one unit on the screen
HOME_EYE = np.array([0, 1.7, 6.2])                                           # from here everything must be fine enough
WALK = np.array([(0, 1.0, 1.35, 14.0, -.2, 3.6, -8), (4.6, .55, 1.45, 11.8, -.1, 3.6, -8), (7.4, .10, 1.50, 10.8, -.1, 4.4, -8), (9.0, -.10, 1.50, 10.2, -.1, 4.3, -8), (13.5, -.05, 1.60, 7.6, 0, 3.7, -8),
                 (17.5, .0, 1.55, 6.6, 0, 4.7, -8), (22, .0, 1.70, 7.4, 0, 4.4, -8)], float)


def camera(t, mouse):
    q = np.array([np.interp(t + np.linspace(-1.2, 1.2, 13), WALK[:, 0], WALK[:, i]).mean() for i in range(1, 7)])
    eye, aim = q[:3], q[3:]
    if t > SECONDS:
        a = (t - SECONDS) * 2 * np.pi / 40
        eye = eye + np.array([.75 * np.sin(a), .25 * np.sin(a * 2), 1.4 * (1 - np.cos(a))])
        aim = aim + np.array([.30 * np.sin(a), -.3 * (1 - np.cos(a)), 0])
    step = 1 - float(smooth(16, 19, t))
    eye = eye + np.array([.55 * mouse[0], .035 * abs(np.sin(t * 2.3)) * step + .35 * mouse[1], 0])
    aim = aim + np.array([-.9 * mouse[0], .5 * mouse[1], 0])
    eye[1] = max(eye[1], .35)
    ahead = unit((aim - eye)[None])[0]
    right = unit(np.array([[-ahead[2], 0, ahead[0]]]))[0]
    return eye, right, np.cross(right, ahead), ahead


def project(p, cam):
    eye, right, up, ahead = cam
    d = p - eye
    deep = np.maximum(dot(d, ahead), .30)
    near = LENS / deep
    return np.column_stack([dot(d, right) * near, dot(d, up) * near]), near, deep


def rank(deep, front=0.0):
    """The order for the Stack: what is near lies in front. From 9000 on nothing is ever hidden, so stay below that."""
    return 8980 - (np.minimum(deep, 88.0) - front) * 100


# ---------------------------------------------------------------------------------------------------------------
# The building kit. Every tool adds letters to one long list.
# ---------------------------------------------------------------------------------------------------------------
ACROSS, UP, OUT = np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])


def fine(p, k):
    """How big a letter is in metres, so that it has the size of a normal letter on the screen."""
    p = np.asarray(p, float)
    return .0076 * k * np.maximum(np.linalg.norm(p - HOME_EYE, axis=-1), 3.6)


def tilt(p, u):
    """How short something along u looks from where we stand. Then fewer letters will do."""
    d = np.asarray(p, float) - HOME_EYE
    return float(np.clip(np.sqrt(max(1 - (d @ u / np.linalg.norm(d)) ** 2, 0)), .20, 1))


class Kit:
    def __init__(self, k):
        self.k, self.parts, self.panes, self.born = k, [], [], None

    def add(self, p, n, along, rgb, light=1.0, sign=0, glow=0.0, lamp=0, size=None, hides=1.0, wet=0.0, sway=0.0):
        """rgb: its colour. light: its own shadows and scratches. glow and lamp: light of its own. wet: how much of a mirror it is."""
        m = len(p)
        if not m:
            return
        size = fine(p, self.k) if size is None else size
        born = (.25 + 1.5 * smooth(8, -45, p[:, 2]) + 1.1 * smooth(0, 13, p[:, 1]) + .35 * chance(p[:, 0] * 31, p[:, 1] * 57, p[:, 2] * 11)) * WRITE / 3.0

        def wide(x, w):
            return np.broadcast_to(np.asarray(x, float), (m, w)) if w > 1 else np.broadcast_to(np.asarray(x, float), (m,))[:, None]
        self.parts.append(np.concatenate([wide(p, 3), wide(n, 3), wide(along, 3), wide(rgb, 3), wide(light, 1), wide(codes(sign) if isinstance(sign, str) else sign, 1), wide(glow, 1),
                                          wide(lamp, 1), wide(size, 1), wide(hides, 1), wide(wet, 1), wide(sway, 1), wide(born, 1)], 1).astype("f4"))

    def panel(self, o, u, v, wide, high, rgb, light=1.0, sign=0, paint=None, tight=1.0, **more):
        """A flat piece from corner o along u and v. paint(a, b) may give colour, light, letter and glow for each place on it."""
        o, u, v = np.asarray(o, float), np.asarray(u, float), np.asarray(v, float)
        n, middle = np.cross(u, v), o + u * wide / 2 + v * high / 2
        if n @ (middle - HOME_EYE) > .15 * np.linalg.norm(middle - HOME_EYE) and n @ (middle - HOME_EYE - [1, -.2, 8]) > 0:
            return                                                           # we never see this side
        s = float(fine(middle, self.k)) * tight
        a, b = np.meshgrid(np.arange(s / 2, max(wide, s), s / tilt(middle, u)), np.arange(s / 2, max(high, s), s * 1.06 / tilt(middle, v)))
        a, b = a.ravel(), b.ravel()
        if paint is not None:
            keep, new = paint(a, b, s)
            a, b = a[keep], b[keep]
            more = {**more, **{name: (q[keep] if np.ndim(q) else q) for name, q in new.items()}}
        more = {"rgb": rgb, "light": light, "sign": sign, **more}
        self.add(o + u * a[:, None] + v * b[:, None], n, u, size=s * 1.04, **more)

    def block(self, low, high, rgb, light=1.0, sign=0, **more):
        """A box, all six sides."""
        (x0, y0, z0), (x1, y1, z1) = low, high
        for o, u, v, w, h, own in (((x0, y0, z1), ACROSS, UP, x1 - x0, y1 - y0, 1.0), ((x1, y0, z1), -OUT, UP, z1 - z0, y1 - y0, .85), ((x0, y0, z0), OUT, UP, z1 - z0, y1 - y0, .85),
                                   ((x0, y1, z1), ACROSS, -OUT, x1 - x0, z1 - z0, 1.1), ((x0, y0, z0), ACROSS, OUT, x1 - x0, z1 - z0, .6)):
            self.panel(o, u, v, w, h, rgb, light * own, sign, **more)

    def beam(self, a, b, r, rgb, light=1.0, sign="=", r2=None, tight=1.0, **more):
        """A pole or a pipe from a to b. A letter lies along it, so a thin one is written with -."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        s = float(fine((a + b) / 2, self.k)) * tight
        long = np.linalg.norm(b - a)
        way = (b - a) / max(long, 1e-9)
        one = unit(np.cross(way, OUT if abs(way[2]) < .9 else ACROSS)[None])[0]
        two = np.cross(one, way)
        m = max(int(np.ceil(2 * np.pi * r / (s * 1.05))), 1) if r > s * .45 else 1
        u, c = (q.ravel() for q in np.meshgrid(np.arange(s / 2, max(long, s), s / tilt((a + b) / 2, way)) / max(long, s), np.arange(m) / m * 2 * np.pi + .3, indexing="ij"))
        rr = r + ((r if r2 is None else r2) - r) * u
        if m == 1:
            n, p = np.broadcast_to(unit(np.array([[-.2, .5, .8]]))[0], (len(u), 3)), a + way * (u * long)[:, None]
        else:
            n = one * np.cos(c)[:, None] + two * np.sin(c)[:, None]
            p = a + way * (u * long)[:, None] + n * rr[:, None]
        self.add(p, n, way, rgb, light, sign, **{"hides": float(m > 1), "size": s * 1.04, **more})

    def path(self, points, r, rgb, **more):
        for i in range(len(points) - 1):
            self.beam(points[i], points[i + 1], r, rgb, **more)

    def wire(self, a, b, sag, rgb=STEEL, light=.30, **more):
        """A cable that hangs through."""
        q = np.linspace(0, 1, 9)
        a, b = np.asarray(a, float), np.asarray(b, float)
        self.path(a + (b - a) * q[:, None] - UP * (4 * sag * q * (1 - q))[:, None], .008, rgb, light=light, sign="-", **more)

    def ball(self, at, r, rgb, light=1.0, sign=0, squash=(1, 1, 1), glow=0.0, ribs=0, shape=None, **more):
        s = float(fine(at, self.k))
        big, squash = r * max(squash), np.asarray(squash, float)
        m = max(int(np.pi * big / s), 4)
        a = (np.arange(m) + .5) / m * np.pi
        parts = [np.column_stack([np.full(max(int(2 * np.pi * np.sin(q) * big / s), 3), q), np.arange(max(int(2 * np.pi * np.sin(q) * big / s), 3)) / max(int(2 * np.pi * np.sin(q) * big / s), 3) * 2 * np.pi]) for q in a]
        a, b = np.concatenate(parts).T
        n = np.column_stack([np.sin(a) * np.sin(b), np.cos(a), np.sin(a) * np.cos(b)])
        p = n * r * squash
        if shape is not None:
            p = shape(p)
        lines = np.where(np.abs((a / np.pi * ribs) % 1 - .5) > .40, .45, 1.0) if ribs else 1.0
        self.add(np.asarray(at, float) + p, unit(n / squash), np.column_stack([np.cos(b), b * 0, -np.sin(b)]), rgb, light * lines, sign, glow=glow * lines, size=s * 1.04, **more)

    def tubes(self, strokes, o, u, v, wide, high, rgb, lamp, glow=1.5, thick=None):
        """Neon: a white-hot line, and beside it the colour of the gas."""
        n = np.cross(u, v)
        s = float(fine(o, self.k))
        rows = [(0.0, .62, glow)] if high < s * 9 else [(-.80, .12, glow * .72), (0.0, .72, glow), (.80, .12, glow * .72)]
        if thick and thick > s * 3:
            m = int(thick / s / .8)
            rows = [(q * m / 2 * .8, .75 * (1 - abs(q)) ** .8 + .05, glow * (1 - .45 * abs(q))) for q in np.linspace(-1, 1, m)]
        for line in strokes:
            line = np.asarray(line, float) * [wide, high]
            long = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
            q = np.arange(0, long[-1] + s * .4, s * .80)
            x, y = np.interp(q, long, line[:, 0]), np.interp(q, long, line[:, 1])
            e = s * .5
            dx, dy = np.interp(q + e, long, line[:, 0]) - np.interp(q - e, long, line[:, 0]), np.interp(q + e, long, line[:, 1]) - np.interp(q - e, long, line[:, 1])
            size = np.maximum(np.hypot(dx, dy), 1e-9)
            dx, dy = dx / size, dy / size
            for off, white, g in rows:
                p = o + u * (x - dy * off * s)[:, None] + v * (y + dx * off * s)[:, None] + n * .06
                self.add(p, n, u * dx[:, None] + v * dy[:, None], blend(rgb, np.ones(3), np.float64(white)), .35, "=" if white > .3 else "-", glow=g, lamp=lamp, size=s * 1.1)


# ---------------------------------------------------------------------------------------------------------------
# The houses
# ---------------------------------------------------------------------------------------------------------------
STOREY, FLOOR1 = 2.9, 3.75                                                   # how high a floor is, and where the first one begins
NAMES = ["TATTOO", "RECORDS", "BAKERY", "COMICS", "LAUNDRY", "TEA HOUSE", "NOODLES", "COINS", "BOOKS", "RADIO", "CURRY", "GAMES", "DRINKS", "PIZZA", "KARAOKE", "TOYS"]


def masonry(made, a, y, s, seed, row_=None, step=None):
    """The skin of a wall: tiles, bricks, sheet metal or bare concrete, with rain and age on it. A joint is exactly one letter."""
    row_, step = s * 1.06 if row_ is None else row_, s * 1.25 if step is None else step
    streak = smooth(.45, .85, cloud(a * 2.3 + seed * 7, y * .22 + seed)) * .55            # where the rain runs down
    blotch = .80 + .36 * cloud(a * .9 + seed, y * 1.1 + 5)
    if made == "metal":
        wave = .5 + .5 * np.cos(a * 2 * np.pi / max(.22, s * 4))
        light = (.35 + .75 * wave) * blotch * (1 - streak * .7)
        return METAL, np.where(np.abs(y % 2.4 - 1.2) > 1.17, .25, light), np.where(wave > .5, codes("H"), codes("|"))
    if made == "concrete":
        joint = (np.abs(a % 1.8 - .9) > .88) | (np.abs(y % STOREY - 1.2) < .02)
        hole = np.hypot(a % .9 - .45, y % .97 - .5) < .035
        return CONCRETE, np.where(joint | hole, .22, .80 * blotch * (1 - streak)), 0
    high, long = (max(.11, s * 2.6), max(.26, s * 5.5)) if made == "brick" else (max(.15, s * 3), max(.15, s * 3))
    row = np.floor(y / high)
    c = a / long + (.5 * (row % 2) if made == "brick" else 0)
    joint = (y % high < row_) | (c % 1 * long < step)
    one = chance(row, np.floor(c), seed)
    light = np.where(joint, .50, .86 + .22 * one) * blotch * (1 - streak * .6)
    if made == "tile":
        light = np.where((one > .985) & ~joint, .12, light)                  # some have fallen off
    return (BRICK if made == "brick" else TILE), light, np.where(joint, codes("-"), 0)


def writing(text, a, b, wide, high):
    """How far each place is from the strokes of a word that fills this box, in heights of a letter."""
    each, out = wide / len(text), np.full(len(a), 9.0)
    for i, c in enumerate(text):
        if c == " ":
            continue
        near_ = (a > (i - .2) * each) & (a < (i + 1.2) * each)
        x, y = (a[near_] - (i + .10) * each) / high, b[near_] / high
        d = np.min([away_from(x, y, np.array(line) * [each * .80 / high, 1]) for line in GLYPHS[c]], 0)
        out[near_] = np.minimum(out[near_], d)
    return out


def house(kit, number):
    side, z0, z1, far, high, made, bay, ground = HOUSES[number]
    z0 = min(z0, 9.0)
    long = z0 - z1
    bay = long / max(round(long / bay), 1)
    parts, z = [], z0
    while z > z1:                                                            # one column of letters after the other, up the street
        s = float(fine((far, 1.7, z), kit.k))
        s = 1.15 ** np.floor(np.log(s) / np.log(1.15) + .3)                  # in steps, so that the rows of neighbours line up
        y = np.arange(s / 2, high, s * 1.06)
        step = s / max(far / np.hypot(far, z - HOME_EYE[2]), .20)
        parts.append(np.column_stack([np.full(len(y), z), y, np.full(len(y), s), np.full(len(y), step)]))
        z -= step
    z, y, s, step = np.concatenate(parts).T
    a = (z0 - z) if side < 0 else (z - z1)                                   # from left to right as you stand before it
    rgb, light, sign = masonry(made, a, y, float(np.median(s)), number + 1.0, s * 1.06, step)
    m = len(a)
    rgb, light, sign = np.broadcast_to(rgb, (m, 3)).copy(), light.copy(), np.broadcast_to(sign, (m,)).copy()
    glow, lamp, out = np.zeros(m), np.zeros(m, int), np.zeros(m)

    def make(where, colour_=None, l=None, letter=None, g=None, on=None, push=None):
        for q, value in ((rgb, colour_), (light, l), (sign, codes(letter)[0] if letter else None), (glow, g), (lamp, on), (out, push)):
            if value is not None:
                q[where] = value[where] if np.ndim(value) and len(value) == m else value
    # Floors, windows
    row, col = np.floor((y - FLOOR1) / STOREY), np.floor(a / bay)
    b, c = (y - FLOOR1) - (row + .52) * STOREY, a - (col + .5) * bay
    luck = chance(col, row, number + 3.0)
    half, tall = bay * (.30 + .06 * (number % 3)), .62 + .14 * (number % 2)
    there = (row >= 0) & (FLOOR1 + (row + 1) * STOREY < high - .25)
    edge = np.maximum(np.abs(c) - half, np.abs(b) - tall)
    window = there & (edge < 0)
    make(there & (edge >= 0) & (edge < np.maximum(.07, s * .9)), METAL, 1.05, "#", push=.05)
    make(there & (b < -tall - .06) & (b > -tall - .20) & (np.abs(c) < half + .14), METAL, 1.35, "=", push=.12)                   # the sill, and the wet it drips
    make(there & (b < -tall - .20) & (np.abs(c) < half) & (chance(np.floor(a * 9), col, row) > .55), None, light * .55)
    line = np.abs(y - FLOOR1 - row * STOREY)
    make((row >= 0) & (line < np.maximum(.08, s * .8)), None, 1.15, "=", push=.10)
    make((y > high - np.maximum(.28, s * 2)), None, 1.2, "=", push=.14)
    # The ground floor
    low, middle = y < 2.86, a % 3.1 - 1.55
    shop = SHOPS + number
    pillar = low & (np.abs(middle) > 1.42)
    glass_ = np.zeros(m, bool)
    if ground == "shutter":
        slat = (y / np.maximum(.17, s * 3)) % 1
        make(low & ~pillar, METAL, .25 + .65 * slat, "=")
        tag = low & ~pillar & (np.abs(y - 1.5) < .75)                        # somebody was here with a spray can
        wild = np.abs(np.sin(a * 2.1 + 2.4 * np.sin(y * 2.7 + number)) - (y - 1.5) * .9)
        make(tag & (wild < .20), (PINK, CYAN, GREEN)[number % 3], 1.15, "%")
    elif ground == "door":
        door = low & (np.abs(middle) < .55) & (y < 2.35)
        make(low & ~pillar & (np.abs(middle) < .68) & (y < 2.5), METAL, 1.1, "#")
        make(door, WOOD, .55 + .3 * (np.abs(middle) < .4), "H")
        glass_ = door & (np.abs(middle) < .30) & (y > 1.35) & (y < 2.1)
        poster = low & (np.abs(np.abs(middle) - 1.05) < .26) & (np.abs(y - 1.55) < .42)
        make(poster, (AMBER, CYAN, PINK, WHITE_)[number % 4], .55 + .75 * (cloud(a * 9, y * 7) > .5), "%")
    else:
        glass_ = low & ~pillar & (y > .62) & (y < 2.62) & (np.abs(np.abs(middle) - .74) > .045)
        make(low & ~pillar & ~glass_, METAL, .95, "#", push=.04)
        make(low & (y < .55), TILE, .75, "=")
    make(pillar, CONCRETE, 1.0 - .4 * (y % .5 < .1), "H", push=.12)
    fascia = (y >= 2.86) & (y < 3.52)
    if ground != "door":                                                     # the lit board over the shop, with its name on it, again and again
        text = NAMES[number]
        wide = len(text) * .42
        d = writing(text, a % (wide + .9) - .45, y - 3.0, wide, .38)
        ink, bright = fascia & (d < .13), number % 2
        make(fascia, COLOURS[shop], .5, None, .34, shop, .22)
        make(ink, np.ones(3) if bright else colour("#101830"), .3, "#", 1.05 if bright else .02, shop, .22)
        make(fascia & (np.abs(y - 3.19) > .30), METAL, .9, "=", .05, shop, .22)
    # The rooms behind the glass are drawn apart, see rooms()
    fuse = HOMES + 2 + (luck * 21.99).astype(int)
    fuse = np.where(chance(col * 3.1, row, number + 8.0) < .38, HOMES, fuse)
    if number == 2:
        fuse = np.where((row == 1) & (col == 1), CANDLE, fuse)               # one of them has a candle in the house
    hole = window | glass_
    p = np.column_stack([side * (far - out), y, z])
    along, n = np.broadcast_to(OUT * side, (m, 3)), np.broadcast_to(-ACROSS * side, (m, 3))
    keep = ~hole
    kit.add(p[keep], n[keep], along[keep], rgb[keep], light[keep] * (.55 + .45 * smooth(0, .6, y))[keep], sign[keep], glow[keep], lamp[keep], s[keep] * 1.04,
            wet=.65 if made in ("tile", "metal") else .25)
    kit.panes.append(np.column_stack([p, n, along, np.where(window, c, middle), np.where(window, b, y - 1.6), np.where(window, half, 1.45), np.where(window, tall, 1.2),
                                      np.where(window, luck, chance(np.floor(a / 3.1), number + 1.0)), np.where(window, fuse, shop), s * 1.04, np.where(window, 0, 1)])[hole])
    # The end of the house, where it stands out or stands taller than the next one
    front = [h for h in HOUSES if h[0] == side and h[2] == HOUSES[number][1]]
    near_x, near_h = (front[0][3], front[0][4]) if front else (99, 0)

    def end(a2, b2, s2):
        x = a2 if side > 0 else 5.5 - a2
        rgb2, light2, sign2 = masonry(made, a2 + 40, b2, s2, number + 9.0)
        i, j = np.floor(a2 / 1.5), np.floor((b2 - FLOOR1) / STOREY)
        inside = (np.abs(a2 / 1.5 % 1 - .5) < .24) & (np.abs((b2 - FLOOR1) / STOREY % 1 - .5) < .20) & (j >= 0) & (b2 < high - .5)
        lit = inside & (chance(i, j, number + 20.0) > .5)
        return (x + far < near_x) | (b2 > near_h), {
            "rgb": np.where(inside[:, None], np.where(lit[:, None], WARM, STEEL), rgb2), "light": np.where(inside, .12, light2), "sign": np.where(inside, codes("#"), sign2),
            "glow": np.where(lit, np.where((np.abs(a2 / 1.5 % 1 - .5) < .02) | (np.abs((b2 - FLOOR1) / STOREY % 1 - .56) < .012), .04, .20 + .45 * smooth(.38, .70, (b2 - FLOOR1) / STOREY % 1) * cloud(a2 * 3, b2 * 2)), 0), "lamp": np.where(lit, HOMES + 2 + (chance(i, j, 5.0) * 21).astype(int), 0)}
    if number % 8:
        kit.panel((far if side > 0 else -far - 5.5, 0, z0), ACROSS, UP, 5.5, high, CONCRETE, paint=end)
    furniture(kit, number, side, z0, z1, far, high, bay, half, tall, ground)


def furniture(kit, number, side, z0, z1, far, high, bay, half, tall, ground):
    """What people hang on a house over the years."""
    rng = np.random.default_rng(number + 40)
    x = side * far
    for row in range(int((high - .25 - FLOOR1) // STOREY)):
        for col in range(round((z0 - z1) / bay)):
            z = z0 - (col + .5) * bay if side < 0 else z1 + (col + .5) * bay
            y = FLOOR1 + (row + .52) * STOREY - tall
            if z > 5 or z < -40:
                continue
            if rng.random() < .40:                                           # an air conditioner under the window
                low, top = sorted((x - side * .06, x - side * .52))
                kit.block((low, y - .78, z - .42), (top, y - .22, z + .42), CONCRETE, 1.05, "=")
                middle = np.array([x - side * .53, y - .50, z])
                for r in (.10, .20):
                    kit.path([middle + UP * r * np.sin(c) + OUT * r * np.cos(c) for c in np.linspace(0, 2 * np.pi, 13)], .008, STEEL, light=.7, sign="-")
                kit.beam((x - side * .2, y - .8, z + .3), (x - side * .08, y - 2.2, z + .34), .015, STEEL, .5, "-")
            elif rng.random() < .30 and number % 2 == 0:                     # a balcony with washing on it
                out = x - side * .75
                kit.block((min(x, out), y - .28, z - half - .2), (max(x, out), y - .16, z + half + .2), CONCRETE, .9, "=")
                for q in np.linspace(z - half - .2, z + half + .2, 7):
                    kit.beam((out, y - .16, q), (out, y + .72, q), .012, STEEL, .75, "-")
                kit.beam((out, y + .72, z - half - .2), (out, y + .72, z + half + .2), .02, STEEL, 1.0, "=")
                kit.beam((x, y + .72, z + half + .2), (out, y + .72, z + half + .2), .02, STEEL, 1.0, "=")
                for i, q in enumerate(np.linspace(z - half, z + half - .35, 3)):
                    kit.panel(((x + out) / 2 - .2, y + .75, q), ACROSS, UP, .42, .62, (WHITE_, PINK, CYAN)[(i + row) % 3], .55, "%", sway=.05)
    for z in (z0 - .35, (z0 + z1) / 2 + rng.uniform(-1, 1)):                 # drainpipes
        if z < 6:
            kit.beam((x - side * .12, 0, z), (x - side * .12, high - .2, z), .055, METAL, .9, "=", wet=.6)
            for y in np.arange(1.2, high, 2.3):
                kit.beam((x - side * .12, y, z), (x - side * .12, y + .10, z), .075, METAL, 1.2, "#")
    if ground == "shop" and z0 > -40:                                        # a striped awning
        colours = [(RED, WHITE_), (GREEN, WHITE_), (VIOLET, AMBER), (CYAN, WHITE_)][number % 4]
        wide = min(z0, 6.5) - z1 - 1.2

        def stripes(a, b, s):
            one = np.floor(a / max(.30, s * 3)) % 2 == 0
            drop = b < max(.16, s * 1.5)
            return np.ones(len(a), bool), {"rgb": np.where(one[:, None], colours[0], colours[1]), "light": np.where(drop, .55, .95) * (.75 + .35 * cloud(a * 5, b * 5)), "sign": codes("=")[0]}
        way = unit(np.array([[side * .95, .42, 0]]))[0]
        kit.panel((x - side * 1.0, 2.44, z1 + .6 + (wide if side < 0 else 0)), -OUT if side < 0 else OUT, way, wide, 1.02, RED, paint=stripes, wet=.4)
    if z0 > -45:                                                             # on the roof: a tank, aerials, a railing
        z = (z0 + z1) / 2
        kit.beam((x + side * 1.6, high, z), (x + side * 1.6, high + 1.7, z), .75, WOOD, .8, "H")
        kit.beam((x + side * 1.6, high + 1.7, z), (x + side * 1.6, high + 2.2, z), .80, WOOD, .7, "=", .05)
        at = x + side * .4
        for _ in range(3):
            q, tall_ = z1 + (z0 - z1) * rng.random(), 1.2 + 1.6 * rng.random()
            kit.beam((at, high, q), (at, high + tall_, q), .014, STEEL, .9, "-")
            for j in range(3):
                kit.beam((at - .35 + .07 * j, high + tall_ - .16 * j, q), (at + .35 - .07 * j, high + tall_ - .16 * j, q), .010, STEEL, .9, "-")
        kit.beam((x + side * .1, high + .55, min(z0, 6)), (x + side * .1, high + .55, z1), .015, STEEL, .8, "-")


# ---------------------------------------------------------------------------------------------------------------
# The signs
# ---------------------------------------------------------------------------------------------------------------
def hang(kit, number):
    text, kind, side, z, _y, tall, first, second = SIGNS[number]
    middle, wide, tall, count = sign_box(SIGNS[number])
    lamp, each = S0 + number, tall / count
    corner = middle - ACROSS * wide / 2 - UP * tall / 2
    if kind == "picture":
        strokes = [(PICTURES[text], corner, wide, tall)]
    else:
        strokes = [(GLYPHS[c], corner + ACROSS * wide * .19 + UP * (tall - (i + 1) * each + each * .14), wide * .62, each * .72) for i, c in enumerate(text)]

    def far_from(a, b):
        out = np.full(len(a), 9.0)
        for lines, o, w, h in strokes:
            x, y = a - (o - corner)[0], b - (o - corner)[1]
            close = (x > -each) & (x < w + each) & (y > -each * .6) & (y < h + each * .6)
            for line in lines:
                out[close] = np.minimum(out[close], away_from(x[close], y[close], np.asarray(line, float) * [w, h]))
        return out

    def plate(a, b, s):
        d = far_from(a, b)
        rim_ = np.minimum(np.minimum(a, wide - a), np.minimum(b, tall - b))
        if kind == "box":                                                    # a lit box: the letters are cut out of its face
            pale = first.sum() > 1.5
            ink, side_ = d < max(each * .062, s * .55), rim_ < s * 1.1
            face = .55 * (.80 + .20 * np.sin(b / each * np.pi) ** 2)
            return np.ones(len(a), bool), {
                "rgb": np.where(side_[:, None], second, np.where(ink[:, None], colour("#0a0a18") if pale else np.ones(3), first)), "light": .35,
                "glow": np.where(side_, .95, np.where(ink, .03 if pale else 1.25, face)), "sign": np.where(ink, codes("#"), np.where(side_, codes("="), codes("H")))}
        near_ = .30 * np.exp(-d / (.10 * each + .04))
        bolts = (rim_ < s * 2.2) & (np.floor(b / (s * 4)) % 4 == 0)
        return np.ones(len(a), bool), {"light": np.where(bolts, .9, .30 + .10 * cloud(a * 7, b * 7)), "glow": near_, "rgb": blend(np.broadcast_to(STEEL, (len(a), 3)), first, smooth(.02, .14, near_)), "sign": 0}

    def bars(a, b, s):                                                       # an open frame of thin rods behind the pictures
        return (a % .35 < s) | (b % .35 < s), {"light": .28, "sign": codes("+")[0]}
    if kind == "picture":
        kit.panel(corner - OUT * .1, ACROSS, UP, wide, tall, STEEL, paint=bars, hides=0.0)
    else:
        kit.block((corner[0], corner[1], z - .24), (corner[0] + wide, corner[1] + tall, z - .02), METAL, .45, "H")
        kit.panel(corner, ACROSS, UP, wide, tall, STEEL, lamp=lamp, paint=plate)
    if kind != "box":
        for lines, o, w, h in strokes:
            kit.tubes(lines, o, ACROSS, UP, w, h, first, lamp, 1.55, thick=each * .085)
        if second is not None:
            e = .045 * wide + .02
            kit.tubes([[(e, e), (wide - e, e), (wide - e, tall - e), (e, tall - e), (e, e)]], corner, ACROSS, UP, 1, 1, second, lamp, 1.25)
    wall, inner = side * front_at(side, z), middle[0] + side * wide / 2
    for y in (corner[1] + tall * .12, corner[1] + tall * .88):               # the arms that hold it
        kit.beam((inner, y, z - .12), (wall, y, z - .12), .035, STEEL, .8, "=")
        kit.beam((inner, y, z - .12), (wall, y - .35, z - .12), .015, STEEL, .6, "-")


def gate(kit):
    """The big sign on its steel frame, over the whole street. It has never worked since anybody can remember."""
    z, low, high, half = GATE, 5.02, 7.38, 4.35
    for side in (-1, 1):
        x = side * 4.15
        kit.beam((x, 0, z), (x, 7.7, z), .24, RED * .7 + .06, .95, "H", wet=.6)
        for y in (.0, 1.0, 4.4, 7.4):
            kit.beam((x, y, z), (x, y + .16, z), .33, STEEL, 1.15, "#", wet=.6)
        kit.path([(x, 4.5, z), (x - side * .8, 5.0, z)], .07, STEEL, light=.9)
        kit.tubes([[(0, 0), (0, 3.0)]], np.array([x - .02, 1.3, z + .27]), ACROSS, UP, 1, 1, PINK, BULBS + 1 + side, 1.0)

    def board(a, b, s):
        rib = np.abs(a % .62 - .31) > .285
        rim_ = np.minimum(np.minimum(a, 2 * half - a), np.minimum(b, high - low - b))
        i = np.clip(np.rint((a - half) / 1.18), -3, 3)
        near_ = np.exp(-((a - half - i * 1.18) / .46) ** 2 - ((b - 1.18) / .75) ** 2)
        rust = cloud(a * 3, b * 5)
        iron = blend(np.broadcast_to(colour("#5a3a78"), (len(a), 3)), RED, .35 * smooth(.5, .8, rust))
        return np.ones(len(a), bool), {"light": np.where(rim_ < .10, 1.1, np.where(rib, .22, .42 + .30 * rust)), "sign": np.where(rim_ < .10, codes("#"), 0), "glow": near_ * .24,
                                       "lamp": BIG0 + 3 + i.astype(int), "rgb": blend(iron, PINK, near_ * .6)}
    kit.block((-half, low, z - .30), (half, high, z - .02), STEEL, .5, "H")
    kit.panel((-half, low, z), ACROSS, UP, 2 * half, high - low, STEEL, paint=board)
    for i, c in enumerate(WORD):
        kit.tubes(GLYPHS[c], np.array([(i - 3) * 1.18 - .47, low + .40, z + .10]), ACROSS, UP, .94, 1.58, COLOURS[BIG0], BIG0 + i, 1.9, thick=.17)
    # Bulbs run all the way round
    e = .13
    corners = [(-half + e, low + e), (half - e, low + e), (half - e, high - e), (-half + e, high - e), (-half + e, low + e)]
    size, long = float(fine((0, 6, z), kit.k)), 0
    for i in range(4):
        (x0, y0), (x1, y1) = corners[i:i + 2]
        m = round((abs(x1 - x0) + abs(y1 - y0)) / .29)
        q = (np.arange(m) + .5) / m
        p = np.column_stack([x0 + (x1 - x0) * q, y0 + (y1 - y0) * q, q * 0 + z + .12])
        for dx, dy in ((0, 0),) if size > .035 else ((-.3, -.3), (.3, -.3), (.3, .3), (-.3, .3)):
            kit.add(p + np.array([dx, dy, 0]) * size * 1.4, OUT, ACROSS, WARM * .6 + .4, .6, "o", glow=1.25, lamp=BULBS + (np.arange(m) + long) % 4, size=max(size * 1.2, .05))
        long += m
    # A fan of rays above it
    o = np.array([0, high + .05, z])
    for i in range(9):
        a = np.radians(162 - 18 * i)
        way, far = np.array([np.cos(a), np.sin(a)]), 2.05 + .45 * (i % 2 == 0)
        kit.tubes([[tuple(way * .95), tuple(way * far)]], o, ACROSS, UP, 1, 1, CYAN if i % 2 == 0 else VIOLET, RAY0 + i, 1.5, thick=.10)
        kit.beam(o + [*(way * .5), -.06], o + [*(way * far), -.06], .02, STEEL, .5, "-")
    kit.tubes([bow(0, 0, .78, .78, 0, 180, 19), bow(0, 0, .52, .52, 0, 180, 15)], o, ACROSS, UP, 1, 1, AMBER, RAY0 + 4, 1.5, thick=.09)
    for x in (-3, -1, 1, 3):
        kit.beam((x, high, z - .3), (x, high + .9, z - .8), .03, STEEL, .6, "-")


# ---------------------------------------------------------------------------------------------------------------
# What stands in the street
# ---------------------------------------------------------------------------------------------------------------
def stall(kit):
    """Noodles until four in the morning."""
    x0, x1, z0, z1 = STALL
    kit.block((x0 + .25, .14, z0), (x1, 1.05, z1 - .25), WOOD, .85, "=", glow=.05, lamp=COOK)
    kit.block((x0 + .05, 1.05, z0 - .05), (x1, 1.14, z1 - .12), WOOD, 1.25, "=", glow=.18, lamp=COOK)
    for x, z in ((x0 + .1, z0), (x0 + .1, z1), (x1 - .05, z1)):
        kit.beam((x, .14, z), (x, 2.55, z), .045, WOOD, 1.0, "=")

    def inside(a, b, s):                                                     # shelves with bowls and bottles, in the light of the kitchen
        shelf = b % .42 < max(.05, s * .8)
        thing = chance(np.floor(a / .13), np.floor(b / .42), 7.0)
        full = (b % .42 < .10 + .24 * thing) & (np.abs(a / .13 % 1 - .5) < .36) & ~shelf
        kinds = np.where((thing > .66)[:, None], RED + .1, np.where((thing > .33)[:, None], GREEN * .5 + WARM * .5, WARM))
        return np.ones(len(a), bool), {"glow": np.where(shelf, .75, np.where(full, .30 + .75 * thing, .16)), "rgb": np.where(full[:, None], kinds, WARM),
                                       "sign": np.where(shelf, codes("="), np.where(full, codes("U"), codes(":")))}
    kit.panel((x0 + .15, 1.14, z0 + .05), ACROSS, UP, x1 - x0 - .2, 1.35, WARM, .2, lamp=COOK, paint=inside)
    kit.panel((x1 - .03, 1.14, z0), OUT, UP, z1 - z0, 1.35, WARM, .2, lamp=COOK, paint=inside)
    for i, (h, d) in enumerate(((2.56, .35), (2.68, .18), (2.82, .0))):      # the roof
        kit.block((x0 - d, h, z0 - d), (x1, h + .13, z1 + d), RED * .5 + .05, 1.15 - .1 * i, "=")
    kit.beam((x0 - .36, 2.60, z1 + .36), (x1, 2.60, z1 + .36), .035, AMBER, 1.2, "=")
    wide = (x1 - x0 - .08) / 4
    for i, name in enumerate(("ra", "|", "me", "n")):                        # the cloth over the counter, one sign on each piece: noodles

        def cloth(a, b, s, name=name):
            d = np.min([away_from((a - wide * .16) / (wide * .68), (b - .12) / .52, np.array(q)) for q in GLYPHS[name]], 0)
            fold, ink = .75 + .25 * np.sin(a * 24 + b * 3), d < .11
            return (b > .03 * (1 + np.sin(a * 17))) & (np.abs(a - wide / 2) < wide * .47), {
                "rgb": np.where(ink[:, None], np.ones(3), RED), "light": fold, "glow": np.where(ink, .85, .22 * fold), "sign": np.where(ink, codes("#"), 0)}
        kit.panel((x0 + .04 + i * wide, 1.84, z1 + .10), ACROSS, UP, wide, .72, RED, paint=cloth, lamp=COOK, sway=.03)
    for i in range(3):                                                       # stools before it
        x, z = x0 - .22 + .55 * i, z1 + .42 + .06 * i
        kit.beam((x, .0 if x < 3.35 else .14, z), (x, .62, z), .03, STEEL, .9, "=")
        kit.beam((x, .62, z), (x, .70, z), .17, RED, .9, "#")
    for i in range(4):                                                       # and red lanterns
        at = np.array([x0 - .30, 2.22, z1 + .34 - i * .62])
        kit.ball(at, .19, RED, .5, "=", (1, 1.25, 1), glow=.95, ribs=6, lamp=LANTERN)
        kit.beam(at + UP * .23, at + UP * .30, .07, colour("#201018"), .8, "#")
        kit.beam(at - UP * .30, at - UP * .23, .07, AMBER, .8, "#", glow=.3, lamp=LANTERN)
        kit.beam(at - UP * .30, at - UP * .46, .012, AMBER, .9, "-", glow=.3, lamp=LANTERN)
    for i in range(3):                                                       # bowls on the counter, with something hot in them
        kit.ball((x0 + .42 + i * .42, 1.20, z1 - .28), .10, WHITE_, .9, "=", (1, .62, 1), glow=.35, lamp=COOK)


def machine(kit):
    """A machine that sells cans. The only thing here that is always polite."""
    x0, x1, y0, y1, z = -4.72, -3.72, .14, 2.06, -.6
    kit.block((x0, y0, z - .75), (x1, y1, z - .02), colour("#4060c0"), .9, "H", wet=.5)

    def front(a, b, s):
        case = (np.abs(a - .5) < .42) & (b > .72) & (b < 1.78)
        row, col = np.floor((b - .72) / .265), np.floor((a - .08) / .14)
        x, y = (a - .08) / .14 % 1 - .5, (b - .72) / .265 % 1
        can = case & (np.abs(x) < .32) & (y > .14) & (y < .80)
        kind = chance(row, col, 3.0)
        rgb = np.where((kind > .75)[:, None], RED, np.where((kind > .5)[:, None], CYAN, np.where((kind > .25)[:, None], AMBER, GREEN)))
        band, button = np.abs(y - .47) < .10, case & (y < .10) & (np.abs(x) < .3)
        slot, head = (np.abs(a - .5) < .30) & (b > .18) & (b < .40), b > 1.82
        glow = np.where(can, np.where(band, 1.0, .72) * (1 - 1.2 * np.abs(x) ** 2), np.where(button, 1.1, np.where(case, .50, np.where(head, .70, .10))))
        return np.ones(len(a), bool), {
            "rgb": np.where((can & ~band)[:, None], rgb, np.where(head[:, None], CYAN, WHITE_)), "glow": np.where(slot, .02, glow), "light": np.where(slot, .1, .6),
            "sign": np.where(can, codes("0"), np.where(button, codes("="), np.where(case, codes(":"), codes("H"))))}
    kit.panel((x0, y0, z), ACROSS, UP, x1 - x0, y1 - y0, WHITE_, lamp=VENDING, paint=front)


def clutter(kit):
    """Boxes, bins, bottles, plants, a cone. And the crate that the cat likes."""
    def crate(x, y, z, w, h, d, rgb, light=.95):
        kit.block((x - w / 2, y, z - d / 2), (x + w / 2, y + h, z + d / 2), rgb, light, "=")
        for q in (.02, .5, .98):
            kit.beam((x - w / 2, y + h * q, z + d / 2 + .01), (x + w / 2, y + h * q, z + d / 2 + .01), .018, rgb, 1.35, "=")
        for q in (-1, 1):
            kit.beam((x + q * w / 2, y, z + d / 2 + .01), (x + q * w / 2, y + h, z + d / 2 + .01), .022, rgb, 1.35, "=")
    crate(-1.95, 0, 1.50, .80, .40, .60, WOOD)
    crate(-1.92, .40, 1.50, .66, .38, .52, AMBER * .5 + .08)
    crate(-2.62, 0, 1.25, .46, .34, .42, CYAN * .4 + .05)
    for i in range(6):
        x, z = -2.74 + .12 * (i % 3), 1.18 + .14 * (i // 3)
        kit.beam((x, .30, z), (x, .50, z), .035, GREEN, .8, "H", wet=.8)
        kit.beam((x, .50, z), (x, .58, z), .014, GREEN, .9, "-")
    for x, z, h in ((-4.5, -3.0, .95), (-4.2, -3.5, .85), (4.6, 1.2, .9), (4.5, -9.5, 1.0), (-4.5, -17, .9), (4.4, -23, 1.0)):          # bins
        kit.beam((x, .14, z), (x, .14 + h, z), .26, METAL, .8, "H", .30, wet=.5)
        kit.beam((x, .14 + h, z), (x, .22 + h, z), .33, METAL, 1.1, "=", .10, wet=.5)
    rng = np.random.default_rng(3)
    for x, z in ((4.65, -4.3), (4.7, .0), (-4.75, -4.6), (-4.6, -9.2), (4.7, -15), (-4.75, 2.6)):                                      # plants by the doors
        kit.beam((x, .14, z), (x, .44, z), .14, BRICK, .9, "=", .18)
        a, r, h = rng.random(90) * 6.28, rng.random(90) ** .5 * .36, rng.random(90)
        p = np.column_stack([x + r * np.cos(a) * (.4 + .8 * h), .5 + h * .75, z + r * np.sin(a) * (.4 + .8 * h)])
        kit.add(p, unit(np.column_stack([np.cos(a), a * 0 + .6, np.sin(a)])), unit(np.column_stack([np.cos(a), a * 0 + .9, np.sin(a)])), GREEN * .7 + .05, .5 + .7 * h, "%", hides=0, sway=.03)
    for x, z in ((1.75, -2.7), (2.35, -2.2)):                                # cones
        kit.beam((x, .03, z), (x, .66, z), .15, colour("#ff6a20"), 1.0, "=", .03, wet=.4)
        kit.beam((x, .28, z), (x, .42, z), .108, WHITE_, 1.3, "#", .080)
        kit.block((x - .19, 0, z - .19), (x + .19, .04, z + .19), colour("#ff6a20"), .8, "=")


#> 8 4
def cat(kit):
    """It sits on its crate and does not mind the rain."""
    fur = colour("#aeb2d6")
    x, y, z = CAT

    def part(dx, dy, dz, r, squash, light=.8):
        kit.ball((x + dx, y + dy, z + dz), r, fur, light, 0, squash)
    part(0, .13, 0, .15, (.95, .95, 1.10))
    part(.015, .27, .03, .112, (.88, 1.25, .85))
    part(.03, .455, .055, .088, (1.05, .92, .95))
    part(.045, .435, .125, .036, (1.2, .8, .9), 1.1)
    for q in (-1, 1):
        kit.beam((x + .03 + q * .055, y + .505, z + .05), (x + .03 + q * .072, y + .595, z + .045), .036, fur, .95, "^", .003)
        kit.beam((x + .02 + q * .05, y + .0, z + .13), (x + .02 + q * .045, y + .26, z + .10), .026, fur, .95, "=")
    tail = [(-.12, .05, -.05), (-.24, .03, .04), (-.33, -.06, .12), (-.35, -.20, .14), (-.31, -.32, .14), (-.24, -.36, .15)]
    kit.path([(x + a, y + b, z + c) for a, b, c in tail], .028, fur, light=.95)


def overhead(kit):
    """Poles, transformers, and far too many cables. And the railway across the street."""
    for x, z in POLES:
        kit.beam((x, .1, z), (x, 7.9, z), .13, CONCRETE, .8, "H", .10, wet=.3)
        for y in (6.6, 7.3):
            kit.beam((x - .75, y, z), (x + .75, y, z), .045, STEEL, .9, "=")
            for q in (-.65, -.3, .3, .65):
                kit.beam((x + q, y + .04, z), (x + q, y + .20, z), .04, WHITE_, .9, "#")
        kit.beam((x + .30, 5.3, z), (x + .30, 6.2, z), .22, METAL, .95, "H")
        kit.beam((x + .30, 6.2, z), (x + .30, 6.27, z), .24, METAL, 1.2, "=")
        kit.block((x - .16, 1.5, z + .13), (x + .16, 2.0, z + .16), AMBER, .7, "%")
    rng = np.random.default_rng(8)
    for n in range(len(POLES) - 1):
        (xa, za), (xb, zb) = POLES[n:n + 2]
        for i in range(6):
            q, y = (-.65, -.3, .3, .65, 0, .1)[i], (7.5, 7.5, 7.5, 6.8, 6.3, 5.9)[i]
            kit.wire((xa + q, y, za), (xb + q, y - .05 * i, zb), .5 + .12 * i, light=.34)
    for x, z in POLES:                                                       # from each pole to the houses around it
        for i in range(5):
            side, to = rng.choice([-1, 1]), z - rng.uniform(-3, 6)
            kit.wire((x, 6.0 + .2 * i, z), (side * front_at(side, to), rng.uniform(4.6, 7.5), to), rng.uniform(.15, .6), light=.30)
    z = TRACK                                                                # the bridge
    for side in (-1, 1):
        kit.block((side * 5.0 - .45, 0, z - 1.0), (side * 5.0 + .45, 7.0, z + .9), CONCRETE, .75, 0)
    kit.block((-14, 7.0, z - 1.6), (14, 8.1, z + 1.4), STEEL, .70, "H")
    for x in np.arange(-7, 7.1, 1.0):
        kit.beam((x, 7.1, z + 1.45), (x, 8.0, z + 1.45), .05, STEEL, 1.1, "=")
        kit.beam((x, 7.1, z + 1.45), (x + 1.0, 8.0, z + 1.45), .035, STEEL, .8, "=")
    kit.beam((-14, 8.9, z + 1.4), (14, 8.9, z + 1.4), .03, STEEL, .8, "-")


def distance(kit):
    """The rest of the city: towers with a few hundred windows, and the tall one with red lights on it."""
    rng = np.random.default_rng(12)

    def far_wall(seed, rate):
        def paint(a, b, s):
            i, j = np.floor(a / .95), np.floor(b / 1.3)
            inside = (a / .95 % 1 > .30) & (b / 1.3 % 1 > .36)
            on = inside & (chance(i, j, seed) < rate)
            tint = np.where((chance(i, j, seed + 1) > .7)[:, None], CYAN * .5 + .4, WARM)
            return np.ones(len(a), bool), {"rgb": np.where(on[:, None], tint, NIGHT), "light": np.where(inside, .12, .34 + .2 * (a / .95 % 1 < .15)), "glow": np.where(on, .45 + .5 * chance(j, i, seed), 0),
                                           "lamp": np.where(on, HOMES + 2 + (chance(i, j, seed + 2) * 21).astype(int), 0), "sign": np.where(on, codes("#"), 0)}
        return paint
    for n, (x, wide, high, z) in enumerate([(-9.5, 9, 27, -72), (11, 8, 31, -78), (-3.2, 5, 21, -70), (6.2, 4.5, 24, -74), (-18, 9, 38, -86), (19, 9, 34, -88)]):
        kit.panel((x - wide / 2, 0, z), ACROSS, UP, wide, high, NIGHT, paint=far_wall(n + 2.0, .30))
        kit.beam((x + rng.uniform(-1, 1), high, z), (x, high + 4, z), .10, STEEL, .8, "=")
    x, z = .9, -82.0

    def tall(a, b, s):
        ok, more = far_wall(31.0, .62)(a, b, s)
        line = np.abs(np.abs(a - 3.6) - 3.35) < s * .7
        more["glow"], more["rgb"] = np.where(line, 1.0, more["glow"]), np.where(line[:, None], AMBER, more["rgb"])
        more["lamp"] = np.where(line | (more["lamp"] > 0), TOWER, 0)
        return ok, more
    kit.panel((x - 3.6, 0, z), ACROSS, UP, 7.2, 43, NIGHT, paint=tall)
    kit.panel((x - 2.2, 43, z), ACROSS, UP, 4.4, 6, NIGHT, .5, "H")
    kit.beam((x, 49, z), (x, 60, z), .22, STEEL, .9, "=", .06)
    kit.add(np.array([[x - 3.2, 43.5, z + .5], [x + 3.2, 43.5, z + .5], [x, 49.5, z + .5], [x, 59.8, z + .5]]), OUT, ACROSS, RED, .3, "@", glow=2.2, lamp=BEACON, size=.8, hides=0)


# ---------------------------------------------------------------------------------------------------------------
# The ground
# ---------------------------------------------------------------------------------------------------------------
def pool(x, z):
    """Where the water stands. 1 is a mirror."""
    return smooth(.40, .60, cloud(x * .75 + 40, z * .34 + 70) * .72 + cloud(x * 2.1 + 20, z * .9 + 90) * .28 + .10 * bump(np.abs(x), 3.1, .35))


def street(kit):
    parts, z = [], 11.0
    while z > -66:
        far = max(np.hypot(HOME_EYE[1], z - HOME_EYE[2]), 3.6)
        s = float(fine((0, 0, z), kit.k))
        x = np.arange(-5.6, 5.6, s * 1.02)
        parts.append(np.column_stack([x + s * chance(z * 7, 3.0), np.full(len(x), z), np.full(len(x), s)]))
        z -= s * .92 / np.clip(HOME_EYE[1] / far, .055, 1)
    x, z, s = np.concatenate(parts).T
    z = z + s * 1.2 * (chance(x * 13, z * 7) - .5)
    side, wide = np.abs(x), np.maximum(.055, s * .6)
    walk, speck = side > 3.42, chance(x * 31, z * 57)
    light = .34 + .46 * speck ** 2 + .16 * cloud(x * 3, z * 1.2)
    light = np.where(np.abs(cloud(x * 1.3 + 9, z * .8 + 9) - .5) < .012, .10, light)                                                # cracks
    rgb, sign = np.broadcast_to(ASPHALT, (len(x), 3)).copy(), codes(".:-~=.")[(speck * 6).astype(int)]
    bars = (z < -3.0) & (z > -5.7) & (side < 3.1) & (np.abs(x / .92 % 1 - .5) < .27)                                                # the crossing before the gate
    line = (np.abs(side - 3.02) < wide) & ((z > -2.6) | (z < -6.2))
    white = (bars | line) & (cloud(x * 5, z * 5) > .22) & ~walk
    rgb[white], light[white], sign[white] = PAINT_, 1.5, codes("#")
    rgb[walk], light[walk], sign[walk] = TILE, (.55 + .35 * chance(np.floor(side / .45), np.floor(z / .9)))[walk], codes("=")
    light[walk & ((side % .45 < np.maximum(.05, s * .7)) | (z % .9 < .09))] = .20
    kerb, drain = np.abs(side - 3.42) < np.maximum(.09, s * .7), np.abs(side - 3.24) < .09
    rgb[kerb], light[kerb], sign[kerb] = CONCRETE, 1.35, codes("=")
    light[drain], sign[drain] = np.where(z[drain] % .3 < .12, .1, .5), codes("#")
    for cx, cz in ((-.75, -.4), (1.1, -15.0)):                               # manholes
        r = np.hypot(x - cx, z - cz)
        lid = r < .42
        ring = (np.abs(r - .38) < .035) | (np.abs(r - .22) < .03) | (np.abs((x - cx) % .14 - .07) < .02)
        light[lid], sign[lid], rgb[lid] = np.where(ring, 1.1, .28)[lid], codes("o"), METAL
    water = pool(x, z)
    kit.add(np.column_stack([x, np.where(walk, .14, 0.0), z]), UP, ACROSS, rgb, light * (1 - .55 * water * ~white), sign, size=s * 1.02, wet=.35 + .65 * water, hides=0)


# ---------------------------------------------------------------------------------------------------------------
# Putting the street together, and finding out which lamps reach each letter
# ---------------------------------------------------------------------------------------------------------------
def reached(p, n):
    """The three lamps that give each letter the most light, and how much. A lamp shines forward more than backward."""
    who, how = np.zeros((len(p), 3), "i4"), np.zeros((len(p), 3), "f4")
    order, lamps = np.argsort(p[:, 2], kind="stable"), np.flatnonzero(POWER > 0)
    for part in np.array_split(order, max(len(p) // 12000, 1)):
        q, m = p[part], n[part]
        near_ = lamps[(PLACE[lamps, 2] > q[:, 2].min() - 15) & (PLACE[lamps, 2] < q[:, 2].max() + 15)]
        if len(near_) < 3:
            continue
        d = PLACE[near_][None].astype("f4") - q[:, None]
        r2 = (d ** 2).sum(-1)
        d = d / np.sqrt(r2 + 1e-6)[..., None]
        falls = np.clip((d * m[:, None]).sum(-1) * .85 + .15, 0, 1)
        front = .30 + .70 * np.clip(-(d * SHINES[near_][None]).sum(-1) * .8 + .35, 0, 1)
        w = POWER[near_] * falls * front / (.80 + .20 * r2) * smooth(15, 10, np.sqrt(r2))
        best = np.argpartition(-w, 2, axis=1)[:, :3]
        who[part], how[part] = near_[best], np.take_along_axis(w, best, 1)
    return who, how


def build(k, whole=True):
    """The street, once for each size of letters. For its reflection in the road only what is low and near."""
    kit = Kit(k)
    for i in range(len(HOUSES)):
        house(kit, i)
    for i in range(len(SIGNS)):
        hang(kit, i)
    for part in (gate, stall, machine, clutter, overhead, *((cat, distance, street) if whole else ())):
        part(kit)
    a, g = np.concatenate(kit.parts), np.concatenate(kit.panes).astype("f4")
    if not whole:
        a, g = (q[(q[:, 1] < 9.5) & (q[:, 2] > -40)] for q in (a, g))
    who, how = reached(a[:, :3], a[:, 3:6])
    out = {"p": a[:, :3], "n": a[:, 3:6], "along": a[:, 6:9], "rgb": a[:, 9:12], "light": a[:, 12], "sign": a[:, 13].astype("i4"), "glow": a[:, 14], "lamp": a[:, 15].astype("i4"), "size": a[:, 16],
           "hides": a[:, 17], "wet": a[:, 18], "sway": a[:, 19], "born": a[:, 20], "luck": chance(a[:, 0] * 91, a[:, 1] * 57, a[:, 2] * 33).astype("f4")}
    for i in range(3):
        out[f"who{i}"], out[f"how{i}"] = who[:, i], how[:, i]
    return out, {"p": g[:, :3], "n": g[:, 3:6], "along": g[:, 6:9], "a": g[:, 9], "b": g[:, 10], "half": g[:, 11], "tall": g[:, 12], "luck": g[:, 13], "lamp": g[:, 14].astype("i4"), "size": g[:, 15], "shop": g[:, 16]}


# ---------------------------------------------------------------------------------------------------------------
# All solid things at once: arrive, get their light, and stand in the rain
# ---------------------------------------------------------------------------------------------------------------
RAMP = codes(".:-=+*coaeS8%#@")
MOON_WAY = unit(np.array([[-.35, .75, .55]]))[0]


def held(lit):
    """What is brighter than the screen can show rises more slowly, so it keeps its colour."""
    bright = lit.max(1)
    return lit * ((np.minimum(bright, .8) + np.maximum(bright - .8, 0) * .40) / np.maximum(bright, .001))[:, None], bright


LOW = .70                                                                    # the mirror picture is pressed together, so the tall signs lie in the road too


def ripple(p, cam, t):
    """Where the mirror image of something meets the road, how still the water is there, and how the rain moves it."""
    eye = cam[0]
    q = eye[1] / (eye[1] + p[:, 1] * LOW)
    x, z = eye[0] + (p[:, 0] - eye[0]) * q, eye[2] + (p[:, 2] - eye[2]) * q
    still_ = pool(x, z) * np.where(np.abs(x) < 3.35, 1.0, .35)
    wave = np.sin(z * 9 + t * 3.1 + x * 4) + .6 * np.sin(z * 17 - t * 4.3 + x * 9)
    return x, z, still_, wave


def solid(t, y, cam, L, below=False):
    p, n = y["p"], y["n"]
    blow = y["sway"] * (np.sin(t * 2.1 + p[:, 0] * 3 + p[:, 2] * 5) + .5 * np.sin(t * 3.7 + p[:, 1] * 4))
    age = t - y["born"]
    here = smooth(0, .30, age)
    p = np.column_stack([p[:, 0] + blow, p[:, 1] + .5 * (1 - here) ** 2, p[:, 2]])
    eye = cam[0] * [1, -1, 1] if below else cam[0]
    d = unit(p - eye)
    facing_ = -dot(n, d)
    front = np.where(y["hides"] > .5, facing_, np.maximum(np.abs(facing_), .3))
    seen_ = front > .02
    power = alive(t)
    lamps = L[:, None] * COLOURS
    gets = look(lamps, y["who0"]) * y["how0"][:, None] + look(lamps, y["who1"]) * y["how1"][:, None] + look(lamps, y["who2"]) * y["how2"][:, None]
    # Wet things throw the light back towards you when you look at them flat
    shine = 1 + y["wet"] * 1.6 * (1 - np.clip(facing_, 0, 1)) ** 3
    above = np.maximum(n[:, 1], 0)
    moon = (.030 + .10 * np.maximum(dot(n, MOON_WAY), 0) + .03 * above) * (1 - .72 * power)
    dusk = (.050 + .030 * above) * power                                     # the glow of the clouds over the city
    first = float(1 - smooth(1.6, 3.4, t)) * .10
    lit = y["rgb"] * y["light"][:, None] * (gets * (1.55 * shine)[:, None] + (moon + first)[:, None] * MOONSHINE * 1.4 + dusk[:, None] * HAZE)
    glint = y["wet"] * smooth(.5, 1, above) * (1 - np.clip(facing_, 0, 1)) ** 2 * smooth(.35, 1.0, y["luck"])                     # the road is wet: it throws the colours on towards you
    lit = lit + gets * (glint * .62)[:, None] + y["rgb"] * (look(L, y["lamp"]) * y["glow"])[:, None]
    xy, near, deep = project(p, cam)
    far = 1 - np.exp(-np.maximum(deep - 9, 0) * .016)                        # wet air: far away everything is a little more the colour of the city
    lit = lit * (1 - .55 * far)[:, None] + (far * y["light"] * (.035 * power + .004))[:, None] * HAZE
    land = bump(age, .20, .10)
    lit = lit * here[:, None] + (land * (.10 + .30 * y["light"]))[:, None] * (CYAN * .6 + VIOLET * .5)
    solid_ = (y["hides"] > .5) & (here > .5) & seen_
    if below:
        _x, _z, still_, wave = ripple(p, cam, t)
        lit = lit * ((.09 + .80 * still_) * np.exp(-p[:, 1] * .05))[:, None]
        p = np.column_stack([p[:, 0] + .012 * wave * (.4 + p[:, 1] * .3), -p[:, 1] * (LOW + .02 * wave), p[:, 2]])
        xy, near, deep = project(p, cam)
    end, *_ = project(p + y["along"] * .02 * ([1, -1, 1] if below else 1), cam)
    lit, bright = held(lit)
    heavy = .22 + .78 * np.clip(bright, 0, 1) ** .45
    sign = np.where(y["sign"] > 0, y["sign"], look(RAMP, np.rint(heavy * 14 + (y["luck"] - .5) * 1.4).astype(int)))
    show = seen_ & (bright > .0015) & (dot(p - cam[0], cam[3]) > .7)
    steep = np.minimum(1 / np.maximum(front, .12), 7.0)
    return Loose(xy, y["size"] * near, lit, np.where(show, sign, 0), end - xy, rank(deep), solid_, 7 + 100 * y["size"] * 1.3 * np.where(y["hides"] > .5, steep, 0))


def rooms(t, y, cam, L, below=False):
    """What you see through a window. The letters lie on the glass; each follows your line of sight into the room and finds the wall,
    the ceiling with its lamp, a shelf, a plant, somebody who is still up. Shops have racks full of things."""
    p, n = y["p"], y["n"]
    eye = cam[0] * [1, -1, 1] if below else cam[0]
    d = unit(p - eye)
    a, b, luck, shop = y["a"], y["b"], y["luck"], y["shop"] > .5
    da, db, dc = dot(d, y["along"]), d[:, 1], np.maximum(-dot(d, n), .04)
    half, tall = y["half"] * np.where(shop, 1.0, 1.35), y["tall"] * np.where(shop, 1.05, 1.45)
    room = np.where(shop, 2.4, 2.0)
    side = np.where(da > 0, 1.0, -1.0)
    to_side = (half - a * side) / np.maximum(np.abs(da), .02)
    to_top = np.where(db > 0, tall - b, tall + b) / np.maximum(np.abs(db), .02)
    to_back = room / dc
    far = np.minimum(np.minimum(to_side, to_top), to_back)
    x, h, c = a + da * far, b + db * far, dc * far                           # the place you see: across, up, and how deep in the room
    back, top = to_back <= far + 1e-4, to_top <= far + 1e-4
    lamp_x, lamp_c = (luck - .5) * half, room * .45
    bulb = np.exp(-((x - lamp_x) ** 2 + (h - tall * .8) ** 2 + (c - lamp_c) ** 2) * 1.1)
    light = .26 + 1.0 * bulb
    u = luck * 40
    paper = .78 + .22 * np.where(np.sin(x * 26 + u) > 0, 1.0, -1.0)
    wall = light * np.where(back, paper, .70)
    # On the back wall of a home: a picture, or a shelf. Before it, sometimes, somebody
    frame = np.maximum(np.abs(x - half * .4) / .24, np.abs(h - .12) / .18)
    wall = np.where(back & (frame < 1), np.where(frame > .74, 1.0, .25), wall)
    shelf = back & (np.abs((h + .1) % .34 - .05) < .035) & (x < 0)
    wall = np.where(shelf & (luck > .5), .95, wall)
    flat = 1.1 / dc                                                          # a person, one metre behind the glass
    px, ph = a + da * flat - half * .35 * np.sin(u + t * .12) * np.where(luck > .5, 1.0, .3), b + db * flat + .12
    who = np.where((luck > .74) & ~shop & ((np.hypot(px / .13, (ph - .22) / .16) < 1) | ((np.abs(px) < .25 - .10 * smooth(-.15, .06, ph)) & (ph < .06))), 1.0, 0.0)
    # The racks of a shop: four boards, on each a row of things in many colours
    along_ = np.where(back, x, c * side + 3 * side)                          # they stand along the side walls too
    rack = (h + tall) / (tall * .42)
    board, up, thing = np.floor(rack), rack % 1, np.floor((along_ + 9) / .19)
    kind = chance(thing, board, np.floor(luck * 50))
    full = ~top & (up < .28 + .55 * kind) & (np.abs((along_ + 9) / .19 % 1 - .5) < .40) & (rack < 4)
    goods = np.where(kind > .75, 1.0, 0.0)[:, None] * RED + np.where((kind <= .75) & (kind > .5), 1.0, 0.0)[:, None] * CYAN + np.where((kind <= .5) & (kind > .25), 1.0, 0.0)[:, None] * AMBER + np.where(kind <= .25, 1.0, 0.0)[:, None] * WHITE_
    tubes = top & (db > 0) & (np.abs(x % 1.1 - .55) < .07) & (np.abs(c - 1.2) < .9)                                                    # strip lights on its ceiling
    store = np.where(tubes, 2.2, np.where(full, .95 - .16 * c, np.where(~top & (up > .90), 1.0, np.where(top & (db < 0), .10, .24 - .05 * c))))
    glow = np.where(shop, store * .72, wall * (1 - .93 * who) * .62)
    # Curtains hang right behind the glass, the bars of the window stand before it
    curtain = ~shop & (np.abs(a) > y["half"] * (.35 + .9 * np.abs(luck % .5)))
    glow = np.where(curtain, .30 * (.55 + .45 * np.sin(np.abs(a) * 60 + b * 2)), glow)
    bar = np.where(shop, np.abs(b - .72) < .035, (np.abs(a) < .022) | (np.abs(b - y["tall"] * .3) < .022))
    glow = np.where(bar, .03, glow)
    lamps = L[:, None] * COLOURS
    tint = look(lamps, y["lamp"])
    lit = tint * glow[:, None]
    lit = np.where((shop & full & ~bar)[:, None], goods * (look(L, y["lamp"]) * glow)[:, None], lit)
    # The glass mirrors the other side of the street: broad stripes in the colours that burn there
    street_ = street_light(t, L)
    mirror = look(street_, np.clip(np.rint((p[:, 2] + d[:, 2] * 6 + 64) / 2), 0, 39).astype(int))
    stripe = smooth(.55, .8, cloud(p[:, 1] * .3 + d[:, 1] * 2 + 7, p[:, 2] * 2.6 + d[:, 2] * 7 + 60))
    lit = lit + mirror * ((.03 + .20 * (1 - dc) ** 4) * stripe)[:, None] + ((1 - alive(t)) * .035 * stripe)[:, None] * MOONSHINE
    age = t - (.25 + 1.5 * smooth(8, -45, p[:, 2]) + 1.1 * smooth(0, 13, p[:, 1])) * WRITE / 3.0
    here = smooth(0, .4, age)
    xy, near, deep = project(p, cam)
    haze = 1 - np.exp(-np.maximum(deep - 9, 0) * .016)
    lit = lit * (here * (1 - .45 * haze))[:, None]
    facing_ = -dot(n, d)
    if below:
        _x, _z, still_, wave = ripple(p, cam, t)
        lit = lit * ((.09 + .76 * still_) * np.exp(-p[:, 1] * .05))[:, None]
        p = np.column_stack([p[:, 0] + .012 * wave * (.4 + p[:, 1] * .3), -p[:, 1] * (LOW + .02 * wave), p[:, 2]])
        xy, near, deep = project(p, cam)
    end, *_ = project(p + y["along"] * .02, cam)
    lit, bright = held(lit)
    sign = look(RAMP, np.rint((.18 + .80 * np.clip(bright, 0, 1) ** .5) * 14).astype(int))
    show = (facing_ > .02) & (dot(p - cam[0], cam[3]) > .7)
    steep = np.minimum(1 / np.maximum(facing_, .12), 7.0)
    return Loose(xy, y["size"] * near, lit, np.where(show, sign, 0), end - xy, rank(deep), show & (here > .5), 7 + 100 * y["size"] * 1.3 * steep)


def street_light(t, L):
    """The colour of the air along the street, every two metres from -64 to 14."""
    z = np.arange(40) * 2.0 - 64
    w = POWER * np.exp(-((z[:, None] - PLACE[None, :, 2]) / 3.4) ** 2)
    return ((w * L) @ COLOURS * .55).astype("f4")


# ---------------------------------------------------------------------------------------------------------------
# People. An umbrella, a coat, two legs. Nobody has time to look up
# ---------------------------------------------------------------------------------------------------------------
# where across the street, where they start, how fast (towards the far end is minus), how tall, the colour of the umbrella
PEOPLE = [(-2.45, -2.5, -.62, 1.0, RED), (2.15, -9.0, .55, .96, CYAN), (-1.2, -13.5, -.70, 1.03, WHITE_), (.75, -17.0, .60, .98, AMBER), (-2.9, -19, .50, .95, VIOLET), (2.6, -22, -.58, 1.0, PINK),
          (-.4, -25, .52, 1.0, GREEN), (1.6, -27, -.66, .97, WHITE_)]


def plan_people(k):
    """One person, built once for each: canopy, stick, coat, legs."""
    rows = []
    for i, (_x, z, _v, _h, _c) in enumerate(PEOPLE):
        s = float(fine((0, 1.2, max(z, -14)), k))

        def add(p, n, kind, shade_, who=i, size=s):
            rows.append(np.column_stack([p, n, np.full(len(p), kind), shade_ * np.ones(len(p)), np.full(len(p), who), np.full(len(p), size)]))
        a, b = np.meshgrid(np.linspace(.05, 1.25, max(int(.75 / s), 5)), np.linspace(0, 2 * np.pi, max(int(3.6 / s), 16), endpoint=False), indexing="ij")
        a, b = a.ravel(), b.ravel()
        rib = np.abs(b / (2 * np.pi) * 8 % 1 - .5)                           # eight ribs, and the cloth hangs through between them
        r, up = .60 * np.sin(a), .52 * np.cos(a) - .05 * np.sin(rib * 2 * np.pi) * a * .5
        n = np.column_stack([np.sin(a) * np.sin(b), np.cos(a), np.sin(a) * np.cos(b)])
        add(np.column_stack([r * np.sin(b), 1.42 + up, r * np.cos(b)]), n, 0, np.where(rib > .42, 1.5, .85) + .5 * (a > 1.18))
        q = np.arange(1.05, 1.95, s)
        add(np.column_stack([q * 0 + .10, q, q * 0]), np.tile(OUT, (len(q), 1)), 1, .9)
        h, b = np.meshgrid(np.arange(.55, 1.42, s), np.linspace(0, 2 * np.pi, max(int(1.3 / s), 8), endpoint=False), indexing="ij")
        h, b = h.ravel(), b.ravel()
        wide = np.interp(h, [.55, .9, 1.25, 1.36, 1.42], [.25, .20, .21, .15, .07])
        add(np.column_stack([wide * np.sin(b), h, .72 * wide * np.cos(b)]), unit(np.column_stack([np.sin(b), h * 0 + .15, np.cos(b)])), 2, .75 + .35 * np.cos(b * 7))
        h, b = np.meshgrid(np.arange(1.40, 1.66, s), np.linspace(0, 2 * np.pi, max(int(.6 / s), 6), endpoint=False), indexing="ij")
        h, b = h.ravel(), b.ravel()                                          # the head, in the dark under the umbrella
        r = .105 * np.sqrt(np.clip(1 - ((h - 1.53) / .135) ** 2, 0, 1))
        add(np.column_stack([r * np.sin(b), h, r * np.cos(b)]), unit(np.column_stack([np.sin(b), h * 0, np.cos(b)])), 2, .45)
        for leg in (-1, 1):
            h, b = np.meshgrid(np.arange(.02, .62, s), np.linspace(0, 2 * np.pi, max(int(.42 / s), 5), endpoint=False), indexing="ij")
            h, b = h.ravel(), b.ravel()
            add(np.column_stack([leg * .09 + .062 * np.sin(b), h, .062 * np.cos(b)]), unit(np.column_stack([np.sin(b), h * 0, np.cos(b)])), 3 + (leg > 0), .7)
    a = np.concatenate(rows).astype("f4")
    return {"p": a[:, :3], "n": a[:, 3:6], "kind": a[:, 6], "light": a[:, 7], "who": a[:, 8].astype("i4"), "size": a[:, 9], "luck": chance(a[:, 0] * 91, a[:, 1] * 57, a[:, 2] * 33).astype("f4")}


def people(t, y, cam, L, below=False):
    x, z0, v, h, c = (np.array([q[i] for q in PEOPLE], "f4") for i in range(5))
    stops = 1 - .85 * smooth(CUT + FALLS, CUT + FALLS + .3, t) * (1 - smooth(9.2, 10.4, t))                                             # when it goes dark they stand still
    gone = t if t < CUT + FALLS else (CUT + FALLS) + .15 * (min(t, 9.8) - CUT - FALLS) + max(t - 9.8, 0)
    z = (z0 + v * gone + 32) % 29.5 - 32                                     # they come back from the other end
    edge_ = smooth(0, 1.5, z + 32) * smooth(-2.5, -3.6, z) if t > 4 else np.ones(len(z))
    step = gone * np.abs(v) * 5.2 + x * 9
    swing = np.sin(step) * stops
    way = np.sign(v)
    who, kind, p = y["who"], y["kind"], y["p"]
    tall = look(h, who)
    leg = np.where(kind == 3, 1.0, np.where(kind == 4, -1.0, 0.0))
    lean = leg * look(swing, who) * (p[:, 1] - .62) * -.55 * look(way, who)
    bob = np.abs(look(np.cos(step) * stops, who)) * .025
    n = y["n"]
    p = np.column_stack([look(x, who) + p[:, 0] * tall, (p[:, 1] + bob * np.where(leg != 0, 0.0, 1.0)) * tall, look(z, who) + p[:, 2] * tall + lean])
    eye = cam[0] * [1, -1, 1] if below else cam[0]
    d = unit(p - eye)
    facing_ = -dot(n, d)
    air = street_light(t, L)
    at = np.clip(np.rint((p[:, 2] + 64) / 2), 0, 38).astype(int)
    behind, before = look(air, np.maximum(at - 2, 0)), look(air, np.minimum(at + 1, 39))
    umbrella = kind == 0
    cloth = np.where(umbrella[:, None], look(c, who), look((c * .16 + STEEL * .13).astype("f4"), who))
    thin = np.where(umbrella, .55, 0.0)                                      # light from behind comes through the cloth of the umbrella
    edge2 = (1 - np.clip(facing_, 0, 1)) ** 2
    lit = cloth * y["light"][:, None] * (before * (np.where(umbrella, .55, .22) * (.12 + .30 * np.maximum(n[:, 2], 0) + .35 * np.maximum(n[:, 1], 0)))[:, None] + behind * (thin * .30)[:, None])
    lit = lit + behind * (edge2 * np.where(umbrella, .20, .035) * np.maximum(n[:, 1] * .5 + .6, 0))[:, None] + ((1 - alive(t)) * (.02 + .10 * np.maximum(n[:, 1], 0)))[:, None] * MOONSHINE
    here = float(smooth(2.6, 3.6, t))
    lit = lit * (look(edge_.astype("f4"), who) * here)[:, None]
    xy, near, deep = project(p, cam)
    if below:
        _x, _z, still_, wave = ripple(p, cam, t)
        lit = lit * (.12 + .6 * still_)[:, None]
        p = np.column_stack([p[:, 0] + .01 * wave, -p[:, 1], p[:, 2]])
        xy, near, deep = project(p, cam)
    lit, bright = held(lit)
    sign = look(RAMP, np.rint((.30 + .70 * np.clip(bright, 0, 1) ** .45) * 14 + (y["luck"] - .5) * 1.4).astype(int))
    show = (facing_ > .02) & (look(edge_.astype("f4"), who) > .05)
    return Loose(xy, y["size"] * 1.05 * near, lit, np.where(show, sign, 0), np.column_stack([p[:, 0] * 0 + 1, p[:, 0] * 0]), rank(deep), show & (here > .5), 14)


# ---------------------------------------------------------------------------------------------------------------
# The cat's eyes, the train, the sky
# ---------------------------------------------------------------------------------------------------------------
def eyes(t, cam, mouse, k):
    """In the light you hardly see them. In the dark they are all there is."""
    s = float(fine(CAT, k)) * .55
    a, b = (q.ravel() for q in np.meshgrid(np.arange(-.026, .0261, s), np.arange(-.022, .0221, s)))
    a, b = np.concatenate([a, a]), np.concatenate([b, b])
    side = np.repeat([-1.0, 1.0], len(a) // 2)
    blink = 1 - float(sum(bump(t, q, .07) for q in (4.2, 7.6, 7.85, 12.2)) + (bump((t % 5.3), 2.0, .07) + bump(t % 8.9, 6.1, .07) if t > SECONDS else 0))
    lid = max(blink, .05)
    r = np.hypot(a / .026, b / (.021 * lid))
    slit = np.abs(a - .008 * mouse[0]) / (.0035 + .010 * (1 - alive(t))) < np.sqrt(np.maximum(1 - (b / .021) ** 2, 0))
    dark = 1 - alive(t)
    light = np.where(r > 1, 0, np.where(slit, .04, 1.0 - .4 * r)) * (.30 + 1.35 * dark) * float(smooth(2.8, 3.4, t))
    p = CAT + np.column_stack([.03 + side * .036 + a, .468 + b + side * a * .25, np.full(len(a), .148)])
    xy, near, deep = project(p, cam)
    return Loose(xy, s * 1.5 * near, light[:, None] * (GREEN * .75 + AMBER * .55), np.where(light > .01, codes("@"), 0), np.zeros((len(a), 3)), rank(deep, .06))


def train(t, cam, L, k):
    """It crosses the bridge at the end of the street. In every window somebody is on the way home."""
    since = t - TRAIN if t < SECONDS + 6 else (t - TRAIN) % (AGAIN / 2)
    s = float(fine((0, 9, TRACK), k))
    a, b = (q.ravel() for q in np.meshgrid(np.arange(0, 44, s * 1.05), np.arange(0, 2.7, s * 1.08)))
    x = 34 - since * 17 + a - 12
    car, h = a % 11, b
    window = (h > 1.15) & (h < 2.05) & (np.abs(car % 1.8 - .9) < .68) & (car > .5) & (car < 10.5)
    head = window & (np.hypot((car % 1.8 - .5 - .7 * chance(np.floor(a / 1.8), 4.0)) / .22, (h - 1.28) / .30) < 1) & (chance(np.floor(a / 1.8), 6.0) > .35)
    gap = (car < .22) | (h < .12)
    light = np.where(gap, .02, np.where(head, .06, np.where(window, 1.05, .16 + .12 * (np.abs(h - 2.35) < .1) + .5 * (np.abs(h - .75) < .10))))
    rgb = np.where(window[:, None], WARM * .8 + .2, np.where((np.abs(h - .75) < .10)[:, None], CYAN, STEEL))
    on = 1.0 if 0 < since < 5.2 else 0.0
    p = np.column_stack([x, 8.12 + b, np.full(len(a), TRACK + .3)])
    xy, near, deep = project(p, cam)
    show = (np.abs(x) < 9) & (on > 0)
    return Loose(xy, s * 1.05 * near, rgb * (light * on)[:, None], np.where(show, np.where(window, codes("#"), codes("=")), 0), np.zeros((len(a), 3)), rank(deep), show, 12)


MOON = np.array([-17.0, 96.0, -170.0])


def plan_sky(k):
    rng = np.random.default_rng(21)
    count = 9000
    a, h = rng.uniform(-1.3, 1.3, count), rng.uniform(.12, 1.1, count)
    band = np.exp(-((a * .9 + (h - .55) * .55 - .02) / .13) ** 2)            # the Milky Way runs across
    keep = rng.random(count) < .30 + .70 * band
    a, h, band = a[keep], h[keep], band[keep]
    stars = np.column_stack([a * 200, h * 200, np.full(len(a), -200.0)])
    size = rng.random(len(a)) ** 9
    s = .0152 * max(k, .5) * 1.25
    x, y = (q.ravel() for q in np.meshgrid(np.arange(-1.35, 1.35, s), np.arange(.05, 1.35, s * 1.1)))
    x, y = x + (rng.random(len(x)) - .5) * s * .9, y + (rng.random(len(x)) - .5) * s * .9
    return {"stars": stars.astype("f4"), "size": size.astype("f4"), "band": band.astype("f4"), "luck": rng.random(len(a)).astype("f4"), "x": x.astype("f4"), "y": y.astype("f4"),
            "grain": chance(x * 91, y * 57).astype("f4")}, s


def sky(t, plan, cam, k):
    y, s = plan
    dark = (1 - alive(t)) * float(smooth(CUT + .3, CUT + 1.6, t))
    twinkle = .70 + .30 * np.sin(t * (2 + 3 * y["luck"]) + y["luck"] * 40)
    xy, _near, _deep = project(y["stars"] + [cam[0][0], 0, 0], cam)
    light = dark * (.16 + 1.25 * y["size"] + .10 * y["band"]) * twinkle
    rgb = blend(np.column_stack([y["luck"] * 0 + .75, y["luck"] * 0 + .85, y["luck"] * 0 + 1.2]), np.column_stack([y["luck"] * 0 + 1.2, y["luck"] * 0 + .85, y["luck"] * 0 + .6]), smooth(.7, 1, y["luck"]))
    stars = Loose(xy, .0065 + .012 * y["size"], rgb * light[:, None], np.where(y["size"] > .45, codes("*"), np.where(y["size"] > .10, codes("+"), codes("."))), np.zeros((len(y["luck"]), 3)), 20)
    # Low clouds hang over the roofs and take the colour of the street
    p = np.column_stack([y["x"] * 180 + cam[0][0], y["y"] * 180, y["x"] * 0 - 180.0])
    a = cloud(y["x"] * 3.2 + t * .035 + 30, y["y"] * 7 + 20) * .62 + cloud(y["x"] * 8 + t * .06 + 50, y["y"] * 17 + 40) * .38
    thick = smooth(.30, .86, a) * smooth(1.45, .25, y["y"])
    xy, _near, _deep = project(p, cam)
    lit = (thick * alive(t) * (.20 + .62 * smooth(1.0, .15, y["y"])))[:, None] * (HAZE * .8 + VIOLET * .25) + (thick * dark * .035)[:, None] * MOONSHINE
    clouds = Loose(xy, s * 1.05, lit, look(codes(".:~-~="), (thick * 4 + y["grain"] * 1.9).astype(int)), np.column_stack([y["x"] * 0 + 1, y["x"] * 0, y["x"] * 0]), 10)
    # The moon was always there
    m = np.arange(1500)
    r, q = np.sqrt((m + .5) / 1500), m * 2.39996
    x, h = r * np.cos(q), r * np.sin(q)
    seas = smooth(.48, .66, cloud(x * 2.6 + 8, h * 2.6 + 5) * .7 + cloud(x * 6 + 3, h * 6 + 9) * .3)
    ball_ = np.sqrt(np.maximum(1 - r ** 2, 0))
    glow = (.95 - .50 * seas) * (.45 + .55 * ball_) * (.015 + .985 * dark)
    xy, _near, _deep = project(MOON + [cam[0][0], 0, 0] + np.column_stack([x * 9.5, h * 9.5, x * 0]), cam)
    moon = Loose(xy, .0110, glow[:, None] * np.array([.86, .93, 1.10]), look(codes(".:oe8@"), (glow * 5.5).astype(int)), np.zeros((1500, 3)), 30)
    return stars, clouds, moon


# ---------------------------------------------------------------------------------------------------------------
# Rain, the rings it makes, steam, and the sparks of the fuse
# ---------------------------------------------------------------------------------------------------------------
def rain(t, cam, L, k):
    """Every drop is lit by the piece of street it falls through."""
    i, m = (q.ravel() for q in np.meshgrid(np.arange(620), np.arange(5), indexing="ij"))
    a, b, c = (chance(i + 1.0, q) for q in (11, 12, 13))
    fall = t * (1.05 + .5 * c) + b
    turn_ = np.floor(fall)
    z = 3.8 - 24 * a ** 1.5
    x = (chance(i + 1.0, turn_ % 97 + 2) - .5) * 9.6
    q = fall - turn_
    air = street_light(t, L)
    light = look(air, np.clip(np.rint((z + 64) / 2), 0, 39).astype(int)) * (.17 * (.3 + .7 * c))[:, None] + ((1 - alive(t)) * .030 * c)[:, None] * MOONSHINE
    p = np.column_stack([x + .10 * q, 8.5 * (1 - q) + m * .085, z])
    xy, near, deep = project(p, cam)
    end, *_ = project(p - np.array([.004, .10, 0]), cam)
    show = float(smooth(1.0, 3.4, t))
    drops = Loose(xy, np.clip(.050 * near, .005, .013), light * (show * (1 - .16 * m) * smooth(1.2, 3.0, deep))[:, None], codes("-"), end - xy, rank(deep))
    # Rings on the water
    m, j = (q.ravel() for q in np.meshgrid(np.arange(14), np.arange(110)))
    n = m + 14 * j
    own = t * 1.5 + chance(j + 1.0, 5.0)
    age, seed = own % 1, np.floor(own) % 89
    x, z = (chance(j + 1.0, seed + 1.0) - .5) * 6.6, 4.4 - 15 * chance(j + 1.0, seed + 7.0) ** 1.2
    r, w = .03 + .24 * age, m / 14 * 2 * np.pi
    p = np.column_stack([x + r * np.cos(w), x * 0 + .004, z + r * np.sin(w)])
    light = look(air, np.clip(np.rint((z + 62) / 2), 0, 39).astype(int)) * (.50 * (1 - age) ** 1.5 * (.4 + .6 * pool(x, z)) * show)[:, None] + ((1 - alive(t)) * .10 * (1 - age))[:, None] * MOONSHINE
    xy, near, deep = project(p, cam)
    end, *_ = project(p + np.column_stack([-np.sin(w) * .01, w * 0, np.cos(w) * .01]), cam)
    return drops, Loose(xy, np.clip(.030 * near, .004, .012), light, codes("-"), end - xy, rank(deep, .05) + n * 0)


def steam(t, cam, L, k):
    """From the pots of the stall, and out of the ground."""
    i = np.arange(900)
    a, b, c = (chance(i + 1.0, q) for q in (21, 22, 23))
    q = (t * (.16 + .10 * b) + a) % 1.0
    pot = i % 4 > 0
    wide = np.where(pot, .10 + .62 * q, .30 + 1.5 * q)
    x = np.where(pot, 4.30, -.75) + (c - .5) * wide + .22 * np.sin(q * 5 + t * .7 + c * 3) * q + .25 * q * q
    y = np.where(pot, 1.30, .03) + np.where(pot, 1.9, 1.7) * q ** .85
    z = np.where(pot, -.85, -.4) + (b - .5) * wide * .8
    air = street_light(t, L)
    light = np.where(pot, 1.0, .42) * np.sin(np.pi * q) ** .8 * (1 - q) ** .7 * (.5 + .5 * cloud(x * 4 + 9, y * 3 - t * .8 + 90))
    rgb = look(air, np.clip(np.rint((z + 64) / 2), 0, 39).astype(int)) * .30 + np.where(pot, L[COOK] * .16, 0.0)[:, None] * WARM + (1 - alive(t)) * .05 * MOONSHINE
    p = np.column_stack([x, y, z])
    xy, _near, deep = project(p, cam)
    return Loose(xy, .0145 * max(k, .5) * (.8 + .9 * q), rgb * (light * float(smooth(2.6, 4, t)))[:, None], look(codes("~:-~."), (c * 5).astype(int)), np.zeros((len(i), 3)), rank(deep))


def sparks(t, cam, k):
    """The transformer on the near pole gives up. Live, that happens again with every dip."""
    began = CUT + FALLS * .72 if t < SECONDS else SECONDS + (np.floor((t - SECONDS) / AGAIN) + 1) * AGAIN - 6.4
    age = t - began
    i = np.arange(420)
    a, b, c = (chance(i + 1.0, q) for q in (61, 62, 63))
    late = np.where(i % 3 == 0, .45 * a, 0)
    q = np.maximum(age - late, 0)
    speed, turn_ = 1.0 + 3.6 * b, a * 6.283
    x, z = POLES[1]
    p = np.column_stack([x + .30 + np.cos(turn_) * speed * q * .55, 6.0 + (np.sin(turn_) * speed * .7 + 1.4) * q - 4.9 * q * q, z + .3 + (c - .3) * 2 * q])
    p = np.column_stack([p[:, 0], np.maximum(p[:, 1], .03), p[:, 2]])
    light = np.where((age > 0) & (q > 0), np.exp(-q * (1.6 + 1.4 * c)) * 1.6, 0.0) * (1.0 if age < 4 else 0.0)
    xy, _near, deep = project(p, cam)
    rgb = blend(np.tile(np.array([1.0, .95, 1.1]), (len(i), 1)), AMBER * 1.1, smooth(.08, .6, q))
    return Loose(xy, np.where(b > .6, .016, .011), rgb * light[:, None], look(codes("*+.x"), (c * 4).astype(int)), np.zeros((len(i), 3)), rank(deep, .4))


# ---------------------------------------------------------------------------------------------------------------
# Putting it together, 60 times a second
# ---------------------------------------------------------------------------------------------------------------
@kept
def plan(k):
    things, panes = build(k)
    wet, wet_panes = build(max(k * 1.7, 1.0), False)
    sky_, size = plan_sky(k)
    return {**on_card({"solid": things, "rooms": panes, "wet": wet, "wet rooms": wet_panes, "people": plan_people(k), "sky": sky_}), "size": size}


def draw(t, mouse, k):
    p, t, mouse = plan(k), float(t), touch(mouse)
    cam = camera(t, mouse)
    L = levels(t, mouse, cam).astype("f4")
    # Everything is there from the first moment, only dark: a layer that came in later would have to be made ready while you watch
    layers = [*sky(t, (p["sky"], p["size"]), cam, k), solid(t, p["solid"], cam, L), rooms(t, p["rooms"], cam, L), solid(t, p["wet"], cam, L, True), rooms(t, p["wet rooms"], cam, L, True),
              people(t, p["people"], cam, L), people(t, p["people"], cam, L, True), eyes(t, cam, mouse, k), train(t, cam, L, k), *rain(t, cam, L, k), steam(t, cam, L, k), sparks(t, cam, k),
              *craft.sparks(mouse, ["#bfe8ff", "#ffffff", "#ffd27a"], k, many=60, reach=.36, fall=1.10, over=1.2, size=.018, signs="*+.'")]
    return Stack(layers, step=.0150 * k, give=[.03] * (len(layers) - 6) + [0.0])


#> 11.4
scene = Scene(seconds=SECONDS, background="black", letters=70)
city = scene.add(Letters(draw=draw, plan=plan, finest=.42))                           # finer than this adds letters nobody can tell apart
scene.mouse.follow(city)
scene.camera.place(at=(0, 0, 7), look=(0, 0, 0), zoom=20.25)
scene.ending("dissolve", over=1.2)
scene.play()
