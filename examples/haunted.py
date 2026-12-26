"""A haunted house on a stormy night, built board by board and written out letter by letter.

The place writes itself out of the dark, from the ground up, until lightning shows all of it. Somebody walks through the
rooms and lights the lamps, one after the other, while the gate swings open and we glide up the path. Then every light goes
out. In the next flash there is a figure at a window. And then the house itself wakes up: two windows open as eyes,
the hoods above them come down as brows, and the porch is its mouth. From then on it watches you.

How the script works: build() makes every solid thing once, as letters that stand in space and know their place, the way
their surface faces, their colour, which lamp shines on them, and when they arrive. draw() then only moves the camera, the
light, and what hangs on a hinge. Rain, fog, bats, clouds and the eyes are worked out anew for each moment.

x runs right, y up, z towards you. The front wall of the house is z = .30, the gate is z = 2.1, and the camera starts beyond it.
"""
import numpy as np

from asciimuse import Letters, Loose, Scene, Stack, look, on_card
from asciimuse.craft import blend, bump, chance, cloud, codes, colour, dot, gust, kept, smooth, touch, unit

SECONDS = 20

# ---------------------------------------------------------------------------------------------------------------
# The story, in seconds
# ---------------------------------------------------------------------------------------------------------------
STRIKES = [3.5, 12.9]                                                        # lightning. Live it returns every AGAIN seconds
AGAIN = 11.0
#> 0.2 5
GATE = 4.9                                                                   # the gate begins to open
WALK = (5.4, 11.2)                                                           # the camera goes up the path
DARK = 11.5                                                                  # all lamps go out
WAKE = 14.0                                                                  # the eyes open
DOOR = 15.0                                                                  # and the mouth

# The rooms: when its lamp is lit, and in which order they go out. Room 0 is outside.
OUTSIDE, LEFT_EYE, RIGHT_EYE, HALL, PARLOUR, KITCHEN, CELLAR, STAIRS, BELFRY, ATTIC, WING, PUMPKIN, LANTERN = range(13)
LIT = np.array([99, 7.3, 7.9, 5.2, 5.7, 6.2, 4.5, 8.4, 8.9, 9.5, 6.8, 4.0, 4.9])
OUT = np.array([0, .30, .36, .52, .46, .56, .50, .18, .06, .0, .42, 99, .64])
LAMP = np.array([colour(c) for c in ("#000000", "#ff9a1e", "#ff9a1e", "#ffa52e", "#ff8a18", "#ffb040", "#ff7a10", "#ffa52e", "#ffb84a",
                                     "#ff8a18", "#ffa52e", "#ff7a08", "#ffd070")])

MOON, FLASH, AMBER = np.array([.30, .46, 1.0]), np.array([.72, .86, 1.25]), colour("#ff9a2a")
BLOOD, GHOST, FOG = colour("#ff2208"), colour("#7dffd8"), colour("#5b7fb8")
MOONLIGHT, STORM = unit(np.array([[.60, .52, .60]]))[0], unit(np.array([[-.55, .45, .70]]))[0]

# What things are made of
WOOD, TRIM, SLATE, STONE = colour("#c49cc0"), colour("#e8ddf0"), colour("#8492c8"), colour("#9aa4b8")
BRICK, IRON, BARK, GRASS = colour("#c08a90"), colour("#a4b4d8"), colour("#a08ca0"), colour("#7fb09a")
DOORS, CLOTH, PAPER, EARTH = colour("#a8606a"), colour("#c8b090"), colour("#e0b070"), colour("#7c8498")
GOURD, BONE = colour("#ff8a28"), colour("#e8e4d4")

# ---------------------------------------------------------------------------------------------------------------
# Things that move as a whole: each turns round a point of its own. The house is one too, because it breathes.
# ---------------------------------------------------------------------------------------------------------------
YARD, HOUSE, BROW_L, BROW_R, DOOR_G, GATE_L, GATE_R, VANE, LAMP_G, CHAIR, SHUT_A, SHUT_B, SHUT_C, SHUT_D, SHUT_E, SIGN = range(16)
ground = -.66
PIVOT = np.zeros((16, 3))
PIVOT[BROW_L], PIVOT[BROW_R] = (-.19, .155, .32), (.19, .155, .32)
PIVOT[DOOR_G] = (-.085, -.40, .30)
PIVOT[GATE_L], PIVOT[GATE_R] = (-.42, -.45, 2.10), (.42, -.45, 2.10)
PIVOT[VANE], PIVOT[LAMP_G], PIVOT[CHAIR] = (-.63, 1.17, .18), (.0, -.235, .56), (.30, -.545, .50)
PIVOT[SHUT_A], PIVOT[SHUT_B], PIVOT[SHUT_C], PIVOT[SHUT_D] = (-.285, .0, .31), (-.095, .0, .31), (.095, .0, .31), (.285, .0, .31)
PIVOT[SHUT_E], PIVOT[SIGN] = (-.725, .0, .39), (.56, -.37, 1.05)
BELONGS = np.array([0, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0.0])       # which of them breathe with the house


FEELS = {"hand": touch((0, 0))}                                              # what the hand does now, see draw()


def strike(t, live_from=SECONDS + 3):
    """How long ago the last lightning was, and its number."""
    past = [(t - s, i) for i, s in enumerate(STRIKES) if t >= s]
    if t >= live_from:
        n, age = divmod(t - live_from, AGAIN)
        past.append((age, len(STRIKES) + int(n)))
    past += [(age, 1000 + int(abs(x * 7919 + y * 104729) * 100) % 997) for age, x, y in FEELS["hand"].strikes if age < 9]             # or somebody touches the sky
    return min(past) if past else (99.0, 0)


def flash(t):
    """The light of the lightning: a hard flash, a flicker, and a slow end."""
    age, _ = strike(t)
    return float(np.exp(-age * 9) + .75 * bump(age, .16, .035) + .55 * bump(age, .30, .06) + .22 * np.exp(-age * 2.2)) if age < 4 else 0.0


def awake(t):
    return float(smooth(WAKE, WAKE + 1.4, t))


def mouth(t):
    return float(smooth(DOOR, DOOR + 1.3, t))


def lamps(t):
    """How bright each room is, and its colour. The flames flicker, each in its own way."""
    i = np.arange(len(LIT))
    on = smooth(LIT, LIT + .25, t) * (1 + .7 * np.exp(-np.maximum(t - LIT, 0) * 4))
    off = 1 - smooth(DARK + OUT, DARK + OUT + .16, t)
    flicker = .86 + .09 * np.sin(t * 7.3 + i * 2.1) * np.sin(t * 3.1 + i) + .06 * np.sin(t * 17 + i * 5)
    level = on * off * flicker
    # Later one candle still wanders through the tower and the wing.
    if t > SECONDS:
        rooms = np.array([CELLAR, STAIRS, BELFRY, STAIRS, CELLAR, WING])
        place = (t - SECONDS) * .16 % len(rooms)
        for n, r in enumerate(rooms):
            away = min(abs(place - n), len(rooms) - abs(place - n))
            level[r] = max(level[r], .55 * smooth(.75, .15, away) * flicker[r])
    rgb = LAMP * level[:, None]
    breath = .80 + .20 * np.sin(t * 1.25)
    rgb[HALL] = rgb[HALL] + BLOOD * 1.25 * mouth(t) * breath
    age, n = strike(t)
    if n:                                                                    # the lightning also comes in from behind
        rgb[LEFT_EYE if n == 1 else BELFRY if n < 1000 else (RIGHT_EYE, STAIRS, ATTIC, WING, PARLOUR, KITCHEN)[n % 6]] += FLASH * min(.75 * flash(t) + .22 * float(smooth(2.0, .8, age)), 1.0)
    rgb[PARLOUR] = rgb[PARLOUR] + BLOOD * .55 * mouth(t) * breath
    rgb[KITCHEN] = rgb[KITCHEN] + BLOOD * .55 * mouth(t) * breath
    return rgb


# ---------------------------------------------------------------------------------------------------------------
# The camera. It starts low, before the gate, and ends in front of the porch.
# ---------------------------------------------------------------------------------------------------------------
LENS = 4.6                                                                   # at this distance one unit is one unit on the screen


def camera(t, mouse):
    a = float(smooth(0, 1, smooth(*WALK, t)))
    near = float(smooth(DARK + 1.0, DOOR + 1.5, t))
    eye = np.array([1.05, -.30, 6.35]) * (1 - a) + np.array([.16, .0, 4.92]) * a + np.array([-.10, .0, -.30]) * near
    aim = np.array([.02, .02, 0]) * (1 - a) + np.array([.0, .18, 0]) * a
    eye = eye + [.09 * np.sin(t * .23) + .30 * mouse[0], .02 * np.sin(t * .31) + .07 * a + .10 * mouse[1], 0]
    age, _ = strike(t)
    eye = eye + np.array([np.sin(age * 71), np.sin(age * 53 + 1), 0]) * .012 * np.exp(-age * 4)      # thunder shakes the ground
    ahead = unit((aim - eye)[None])[0]
    right = unit(np.array([[-ahead[2], 0, ahead[0]]]))[0]
    return eye, right, np.cross(right, ahead), ahead


def project(p, cam):
    """From the scene to the screen: place, how much bigger near things are, and how far away."""
    eye, right, up, ahead = cam
    d = p - eye
    deep = np.maximum(dot(d, ahead), .25)
    near = LENS / deep
    return np.column_stack([dot(d, right) * near, dot(d, up) * near]), near, deep


def rank(deep, front=0.0):
    """The order for the Stack: what is near lies in front."""
    return 8500 - (deep - front) * 500


# ---------------------------------------------------------------------------------------------------------------
# The building kit. Every tool adds letters to one long list.
# ---------------------------------------------------------------------------------------------------------------
ACROSS, UP, FRONT = np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])
FIELDS = ("p", "n", "along", "rgb", "light", "sign", "born", "room", "glow", "group", "sway", "big", "hides")


#> 3.8 3
def crooked(p):
    """No line in this house is straight any more. The tower leans out, the roofs sag."""
    h = np.maximum(p[:, 1] - ground, 0)
    x = p[:, 0] - .055 * smooth(-.35, -.85, p[:, 0]) * h ** 1.6 + .012 * np.sin(p[:, 1] * 5 + 1) * smooth(0, .3, h) + .030 * smooth(.4, .9, p[:, 0]) * h
    y = p[:, 1] - .030 * smooth(.35, .9, p[:, 0]) * smooth(.2, .6, h) + .010 * np.sin(p[:, 0] * 7 + .6) * smooth(.1, .5, h)
    return np.column_stack([x, y, p[:, 2]])


class Kit:
    def __init__(self, k):
        self.size, self.parts, self.rng = .0152 * k, [], np.random.default_rng(13)
        self.group, self.room, self.fine, self.born = YARD, OUTSIDE, 1.0, None

    def add(self, p, n, along, rgb, light, sign, glow=0.0, sway=0.0, born=None, room=None, hides=1.0):
        """rgb is the colour of the thing, light its own shadows and scratches, glow how much of the lamp of its room reaches it."""
        m = len(p)
        if not m:
            return
        born = born if born is not None else self.born if self.born is not None else 1.0 + 1.9 * smooth(-.7, 1.1, p[:, 1]) + .35 * chance(p[:, 0] * 31, p[:, 1] * 57)

        def wide(x, w):
            return np.broadcast_to(np.asarray(x, float), (m, w)) if w > 1 else np.broadcast_to(np.asarray(x, float), (m,))[:, None]
        row = [wide(p, 3), wide(n, 3), wide(along, 3), wide(rgb, 3), wide(light, 1), wide(codes(sign) if isinstance(sign, str) else sign, 1), wide(born, 1),
               wide(self.room if room is None else room, 1), wide(glow, 1), wide(self.group, 1), wide(sway, 1), wide(self.fine, 1), wide(hides, 1)]
        self.parts.append(np.concatenate(row, 1).astype("f4"))

    def grid(self, wide, high, tight=1.0):
        s = self.size * self.fine * tight
        a, b = np.meshgrid(np.arange(s / 2, wide, s), np.arange(s / 2, high, s * 1.12))
        return a.ravel(), b.ravel()

    def beam(self, a, b, r, rgb, light=1.0, signs="|", r2=None, glow=0.0, sway=0.0, bark=0.0, born=None, room=None):
        """A pole, a branch, a bar: a round thing from a to b."""
        a, b, s = np.asarray(a, float), np.asarray(b, float), self.size * self.fine
        long = np.linalg.norm(b - a)
        way = (b - a) / max(long, 1e-9)
        side = unit(np.cross(way, FRONT if abs(way[2]) < .9 else ACROSS)[None])[0]
        over = np.cross(side, way)
        m = max(int(np.ceil(2 * np.pi * r / (s * 1.05))), 1) if r > s * .45 else 1
        u, c = (q.ravel() for q in np.meshgrid(np.arange(s / 2, max(long, s), s) / max(long, s), np.arange(m) / m * 2 * np.pi + .3, indexing="ij"))
        rr = r + ((r if r2 is None else r2) - r) * u
        if m == 1:
            n, p = np.tile(FRONT * .8 + ACROSS * .6, (len(u), 1)), a + way * (u * long)[:, None]
        else:
            n = side * np.cos(c)[:, None] + over * np.sin(c)[:, None]
            p = a + way * (u * long)[:, None] + n * rr[:, None]
        signs = signs.translate(str.maketrans("|/\\", "---"))                 # a letter lies along the pole, so a line has to lie down
        sign = codes(signs)[(np.rint(u * long / s) + np.rint(c * 5)).astype(int) % len(signs)]
        rough = 1 - bark * np.abs(np.sin(c * 3 + u * long * 22 + 2 * cloud(u * long * 30, c * 2)))
        self.add(p, n, way, rgb, light * rough * (.85 + .3 * chance(u * 77, c * 31)), sign, glow, sway * smooth(0, 1, u) if np.isscalar(sway) else sway[0] + (sway[1] - sway[0]) * u, born, room, float(m > 1))      # a thin line hides nothing

    def path(self, points, r, rgb, **more):
        for i in range(len(points) - 1):
            a, b = points[i:i + 2]
            self.beam(a, b, r, rgb, **more)

    def block(self, low, high, rgb, light=1.0, signs="#=", glow=0.0, room=None, mortar=0.0):
        """A box: its front, its top and its two sides."""
        (x0, y0, z0), (x1, y1, z1) = low, high
        for o, u, v, wide, tall in (((x0, y0, z1), ACROSS, UP, x1 - x0, y1 - y0), ((x0, y1, z1), ACROSS, -FRONT, x1 - x0, z1 - z0),
                                    ((x1, y0, z1), -FRONT, UP, z1 - z0, y1 - y0), ((x0, y0, z0), FRONT, UP, z1 - z0, y1 - y0)):
            a, b = self.grid(wide, tall)
            n = np.cross(u, v)
            lines = 1.0
            sign = codes(signs)[(np.rint(a * 91) + np.rint(b * 57)).astype(int) % len(signs)]
            if mortar:
                row = np.floor(b / mortar)
                joint = np.minimum((b / mortar) % 1, ((a / mortar * .5 + row * .5 + .1 * chance(row, 3)) % 1) * 2)
                lines = np.where(joint < .24, .30, .75 + .5 * chance(row, np.floor(a / mortar * .5 + row * .5)))
                sign = np.where(joint < .24, codes("."), sign)
            self.add(np.asarray(o, float) + u * a[:, None] + v * b[:, None], n, u, rgb, light * lines * (.8 + .4 * cloud(a * 23 + x0 * 9, b * 23)), sign, glow, room=room)


# ---------------------------------------------------------------------------------------------------------------
# Walls, windows and the rooms behind them
# ---------------------------------------------------------------------------------------------------------------
class Window:
    """A window in a wall: its middle, its size, whether it is arched, and the room behind it."""

    def __init__(self, a, b, wide, high, room, arch=True, panes=(2, 3), broken=0.0, depth=.15):
        self.a, self.b, self.wide, self.high, self.room, self.arch, self.panes, self.broken, self.depth = a, b, wide, high, room, arch, panes, broken, depth

    def top(self, a, grow=0.0):
        half, x = self.wide / 2 + grow, np.abs(a - self.a)
        if not self.arch:
            return np.full(np.shape(a), self.b + self.high / 2 + grow)
        return self.b + self.high / 2 - self.wide / 2 + np.sqrt(np.maximum(half ** 2 - x ** 2, 0))

    def inside(self, a, b, grow=0.0):
        return (np.abs(a - self.a) < self.wide / 2 + grow) & (b > self.b - self.high / 2 - grow) & (b < self.top(a, grow))


def boards(a, b, seed, high=.034):
    """Weatherboards: light on the upper lip, a dark line below, joints, knots, and paint that has peeled off."""
    row = np.floor(b / high)
    up = (b / high) % 1
    long = .34 + .2 * chance(row, seed)
    joint = ((a + chance(row, seed + 4)) / long) % 1
    plank = chance(row, np.floor((a + chance(row, seed + 4)) / long), seed)
    peeled = smooth(.56, .74, cloud(a * 9 + seed, b * 13 + 3))
    grain = .5 + .5 * np.sin(a * 60 + 9 * cloud(a * 8 + seed, b * 70))
    light = (.95 + .75 * plank) * (1 - .42 * peeled) * (.86 + .22 * grain) * (.62 + .55 * up)
    line = up < .32
    light = np.where(line, .22, light)
    light = np.where(joint * long < .010, .12, light)
    gone = (plank > .965) & (cloud(a * 5 + seed, row * 3.1) > .4)                # a board that fell off
    sign = np.where(line, codes("_"), np.where(peeled > .5, codes(":"), np.where(chance(a * 71, row, seed) > .985, codes("o"), codes("="))))
    return np.where(gone, .05, light), sign


def wall(kit, origin, right, wide, high, windows=(), top=None, seed=1, base=0.0, glow=None):
    """A wall of boards with holes where the windows are. top(a) cuts it off, for a gable."""
    a, b = kit.grid(wide, high)
    keep = np.ones(len(a), bool) if top is None else b < top(a)
    for w in windows:
        keep &= ~w.inside(a, b)
    a, b = a[keep], b[keep]
    light, sign = boards(a, b, seed)
    light = light * (.72 + .28 * smooth(0, .12, b)) * (1 - .35 * smooth(.45, .8, cloud(a * 4 + seed * 3, b * 2.4)))        # damp climbs up from the ground
    near, room = np.zeros(len(a)), np.zeros(len(a))
    for w in windows:                                                        # a little light spills over the frame
        far = np.hypot(np.maximum(np.abs(a - w.a) - w.wide / 2, 0), np.maximum(np.abs(b - w.b) - w.high / 2, 0))
        spill = .75 * np.exp(-far / .055)
        room, near = np.where(spill > near, w.room, room), np.maximum(near, spill)
    if glow is not None:
        room, near = np.where(glow(a, b) > near, HALL, room), np.maximum(near, glow(a, b))
    out = np.cross(right, UP)
    kit.add(np.asarray(origin, float) + right * a[:, None] + UP * b[:, None], out, right, WOOD, light, sign, near * (.4 + light), room=room)
    for w in windows:
        window(kit, w, np.asarray(origin, float), right, out)


def window(kit, w, o, right, out):
    """Frame, sill, hood, glazing bars, curtains, and the room you see through it."""
    def at(a, b, d=0.0):
        return o + right * a + UP * b + out * d
    low, half = w.b - w.high / 2, w.wide / 2
    spring = w.b + w.high / 2 - (half if w.arch else 0)
    r = .0075
    for side in (-1, 1):
        kit.beam(at(w.a + side * half, low, .008), at(w.a + side * half, spring, .008), r, TRIM, .95, "|", glow=.30, room=w.room)
    if w.arch:
        angle = np.linspace(0, np.pi, 9)
        kit.path([at(w.a + half * np.cos(q), spring + half * np.sin(q), .008) for q in angle], r, TRIM, light=.95, signs="=", glow=.30, room=w.room)
    else:
        kit.beam(at(w.a - half, spring, .008), at(w.a + half, spring, .008), r, TRIM, .95, "=", glow=.30, room=w.room)
    kit.beam(at(w.a - half - .018, low - .004, .018), at(w.a + half + .018, low - .004, .018), .011, TRIM, 1.0, "=", glow=.25, room=w.room)
    # The bars between the panes. In an old house some are gone.
    if w.room not in (LEFT_EYE, RIGHT_EYE):
        for i in range(1, w.panes[0]):
            x = w.a - half + w.wide * i / w.panes[0]
            kit.beam(at(x, low), at(x, float(w.top(x))), .003, TRIM, .55, "|", glow=.10, room=w.room)
        for i in range(1, w.panes[1]):
            y = low + w.high * i / w.panes[1]
            if y < spring + half * .5 and chance(i * 1.0, w.a * 7) > w.broken:
                kit.beam(at(w.a - half, y), at(w.a + half, y), .003, TRIM, .55, "-", glow=.10, room=w.room)
    interior(kit, w, at, right, out)


def interior(kit, w, at, right, out):
    """The room: striped paper, a picture, a shelf, a lamp that hangs down, and torn curtains."""
    more = .10 if abs(out[2]) > .5 else .05
    wide, high = w.wide + 2 * more, w.high + 2 * more
    a, b = kit.grid(wide, high, 1.05)
    x, y = a - wide / 2, b - high / 2                                        # 0 in the middle of the window
    lamp = np.array([.25 * w.wide * np.sin(w.room * 2.3), .20 * w.high])
    far = np.hypot((x - lamp[0]) / (w.wide * .95), (y - lamp[1]) / (w.high * .80))
    glow = 2.3 * np.exp(-far ** 2 * 1.0) + .42
    stripes = .70 + .30 * np.sign(np.sin(x * 190))
    flowers = bump((x * 26) % 1, .5, .22) * bump((y * 26 + np.floor(x * 26) * .5) % 1, .5, .22)
    glow = glow * (stripes + .35 * flowers)
    sign = np.where(flowers > .5, codes("*"), np.where(stripes > .9, codes("H"), codes(":")))
    px, py, pw, ph = -.24 * w.wide * np.sign(lamp[0] + 1e-3), -.02 * w.high, .15 * w.wide, .12 * w.high                 # a portrait
    frame = np.maximum(np.abs(x - px) / pw, np.abs(y - py) / ph)
    glow = np.where(frame < 1, .10, np.where(frame < 1.35, .85, glow))
    sign = np.where((frame >= 1) & (frame < 1.35), codes("#"), sign)
    head = np.hypot((x - px) / pw, (y - py) / ph - .1) < .5
    glow = np.where(head, .42, glow)
    rail = np.abs(y + .26 * w.high) < .006                                   # the wooden rail along the wall, darker panels below
    glow = np.where(y < -.26 * w.high, glow * .55, glow)
    glow, sign = np.where(rail, .95, glow), np.where(rail, codes("="), sign)
    p = at(w.a, w.b, -w.depth) + right * x[:, None] + UP * y[:, None]
    kit.add(p, out, right, PAPER, .015, sign, glow, room=w.room)
    if w.room in (LEFT_EYE, RIGHT_EYE, HALL):
        return
    # The lamp: a chain, a shade, and the flame
    top, mid = at(w.a + lamp[0], w.b + w.high / 2 + .02, -.085), at(w.a + lamp[0], w.b + lamp[1] + .01, -.085)
    kit.beam(top, mid, .002, IRON, .05, ":", glow=.5, room=w.room)
    m = np.arange(26)
    q, ang = np.sqrt((m + .5) / 26), m * 2.39996
    kit.add(mid + right * (.020 * q * np.cos(ang))[:, None] + UP * (.022 * q * np.sin(ang) - .012)[:, None], out, right, TRIM, .02, "@", 4.2 - q, room=w.room)
    # The curtains hang in folds, and are torn below
    a, b = kit.grid(w.wide, w.high)
    x = a - w.wide / 2
    b0 = b - w.high / 2
    edge = w.wide * (.20 + .13 * smooth(-.1, .5, b0 / w.high) + .02 * np.sin(b * 60 + w.room))
    torn = b / w.high > .10 + .25 * chance(np.floor(a / .012), w.room + 2.0)
    keep = (np.abs(x) > edge) & torn & w.inside(w.a + x, w.b + b0)
    x, b0 = x[keep], b0[keep]
    fold = .5 + .5 * np.sin(np.abs(x) / w.wide * 60 + b0 * 14)
    kit.add(at(w.a, w.b, -.022) + right * x[:, None] + UP * b0[:, None], out, UP, CLOTH, .10 + .18 * fold, np.where(fold > .5, codes(")"), codes(":")), .20 + .60 * fold, room=w.room)


def shingles(kit, origin, right, down, wide, long, seed, shape=None, rgb=SLATE, sag=.0):
    """A roof of slates in rows, each row half a slate further. Some are missing, moss grows on others."""
    a, b = kit.grid(wide, long)
    if shape is not None:
        keep = shape(a, b)
        a, b = a[keep], b[keep]
    high = .040
    row, up = np.floor(b / high), (b / high) % 1
    c = a / .046 + .5 * (row % 2)
    slate, across = np.floor(c), c % 1
    round_ = up > .62 + .38 * (1 - np.abs(across * 2 - 1) ** 3)              # fish scales: each ends in a curve
    luck = chance(slate, row, seed)
    light = np.where(round_ | (across < .13), .14, (.45 + .75 * luck) * (.70 + .45 * up))
    light = np.where(luck > .955, .05, light)
    moss = smooth(.60, .78, cloud(a * 6 + seed, b * 6))
    n = unit(np.cross(down, right)[None])[0]
    p = np.asarray(origin, float) + right * a[:, None] + down * b[:, None] - UP * (sag * np.sin(np.pi * a / wide))[:, None]
    sign = np.where(round_, codes("u"), np.where(across < .13, codes("|"), codes("n")))
    kit.add(p, n, right, blend(np.broadcast_to(rgb, (len(a), 3)), GRASS, .6 * moss), light, sign)


# ---------------------------------------------------------------------------------------------------------------
# The house
# ---------------------------------------------------------------------------------------------------------------
EYES = [Window(.23, .53, .185, .235, LEFT_EYE), Window(.61, .53, .185, .235, RIGHT_EYE)]                  # on the front wall, in its own measure
FLOOR = -.545


def body(kit):
    """The middle of the house: two storeys and a steep gable."""
    front = np.array([-.42, FLOOR, .30])
    windows = [*EYES, Window(.13, .17, .13, .19, PARLOUR, arch=False, panes=(2, 2)), Window(.71, .17, .13, .19, KITCHEN, arch=False, panes=(2, 2), broken=.6),
               Window(.42, .865, .13, .15, ATTIC, panes=(2, 2))]
    door = Window(.42, .145, .17, .29, HALL, arch=True, panes=(1, 1), depth=.24)

    def gable(a):
        return np.where(np.abs(a - .42) < .42, .69 + (.42 - np.abs(a - .42)) * 1.48, 0)

    def porch(a, b):                                                         # the lantern lights up the wall under the porch roof
        return .80 * np.exp(-((a - .42) / .34) ** 2 - ((b - .25) / .16) ** 2) * (b < .36)
    wall(kit, front, ACROSS, .84, 1.34, [*windows, door], gable, 1, glow=porch)
    wall(kit, (.42, FLOOR, .30), -FRONT, .80, .69, [], None, 2)
    wall(kit, (-.42, FLOOR, -.50), FRONT, .80, .69, [], None, 3)
    kit.block((-.44, ground - .05, -.5), (.44, FLOOR, .315), STONE, .8, "%#", mortar=.045)
    # Two slopes of the roof, and the carved boards along the gable
    peak, foot = np.array([0, .785, 0]), np.array([.475, .080, 0])
    for side in (-1, 1):
        down = (foot - peak) * [side, 1, 1]
        long = np.linalg.norm(down)
        way = down / long
        o = peak + [0, .012, .365] if side > 0 else peak + [0, .012, -.52]
        shingles(kit, o, -FRONT if side > 0 else FRONT, way, .885, long, 5 + side, sag=.02)
        a, b = peak + [0, .008, .372], peak + down + [0, .008, .372]
        kit.beam(a, b, .017, TRIM, 1.1, "/=" if side < 0 else "\\=")
        kit.beam(a + [0, -.040, 0], b + [0, -.040, 0], .008, TRIM, .7, "~")
        for q in np.linspace(.06, .94, 15):                                  # wooden lace under it
            c = a + (b - a) * q
            kit.beam(c - [0, .045, 0], c - [0, .078 + .012 * np.sin(q * 40), 0], .006, TRIM, .85, "#", r2=.002)
    kit.beam((0, .80, .37), (0, .93, .37), .010, IRON, 1.0, "|", r2=.003)
    kit.beam((-.035, .865, .37), (.035, .865, .37), .005, IRON, 1.0, "+")
    kit.beam((-.25, .395, .325), (.25, .395, .325), .010, TRIM, .8, "=")
    for x in (-.42, .42):                                                    # the corner posts
        kit.beam((x, FLOOR, .31), (x, .12, .31), .013, TRIM, .85, "|I")
    front_door(kit)
    brows(kit)


def brows(kit):
    """The hoods above the two big windows, and their shutters. When the house wakes, these make the look on its face."""
    for group, side, x in ((BROW_L, -1, -.19), (BROW_R, 1, .19)):
        kit.group = group
        q = np.linspace(-1, 1, 9)
        line = [np.array([x + .145 * v, .150 + .030 * (1 - v * v), .335]) for v in q]
        kit.path(line, .017, TRIM, light=1.15, signs="=#", glow=.22, room=LEFT_EYE if side < 0 else RIGHT_EYE)
        kit.path([c + [0, .024, -.005] for c in line], .009, TRIM, light=.75, signs="=")
        kit.beam((x, .175, .34), (x, .235, .335), .014, TRIM, 1.0, "A", r2=.004)
    for group, x, way, broken in ((SHUT_A, -.285, -1, 0), (SHUT_B, -.095, 1, 1), (SHUT_C, .095, -1, 0), (SHUT_D, .285, 1, 0)):
        kit.group = group
        shutter(kit, x, way, .078 if group in (SHUT_A, SHUT_D) else .070, broken)
    kit.group = HOUSE


def shutter(kit, x, way, wide, broken):
    a, b = kit.grid(wide, .215)
    slat = (b / .017) % 1
    rim_ = (a < .009) | (a > wide - .009) | (b < .010) | (b > .205) | (np.abs(b - .11) < .006)
    keep = ~(bool(broken) & (np.abs(b - .055) < .02) & (a > .02))
    light = np.where(rim_, .95, np.where(slat < .4, .12, .45 + .4 * slat))
    p = np.column_stack([x + way * a, -.125 + b, np.full(len(a), .322)])
    kit.add(p[keep], FRONT, ACROSS, DOORS, light[keep], np.where(rim_, codes("H"), codes("="))[keep], .10, room=LEFT_EYE if x < 0 else RIGHT_EYE)


def front_door(kit):
    kit.group = DOOR_G
    a, b = kit.grid(.17, .29)
    keep = b < .205 + np.sqrt(np.maximum(.085 ** 2 - (a - .085) ** 2, 0))
    a, b = a[keep], b[keep]
    u, v = (a / .085) % 1, (b / .095) % 1
    panel = (np.abs(u - .5) < .32) & (np.abs(v - .5) < .34)
    lip = panel & ~((np.abs(u - .5) < .24) & (np.abs(v - .5) < .26))
    light = np.where(lip, .20, np.where(panel, .62, .85)) * (.8 + .4 * cloud(a * 40, b * 9))
    p = np.column_stack([-.085 + a, FLOOR + b, np.full(len(a), .285)])
    kit.add(p, FRONT, UP, DOORS, light, np.where(lip, codes("."), codes("|")), .20, room=LANTERN)
    kit.beam((.055, -.415, .292), (.055, -.385, .292), .006, PAPER, 1.4, "o", glow=.6, room=LANTERN)
    kit.group = HOUSE


def tower(kit):
    """Three rooms on top of each other under a witch's hat, with a weathervane."""
    o = np.array([-.83, ground, .38])
    kit.block((-.845, ground - .05, -.04), (-.415, FLOOR, .395), STONE, .8, "%#", mortar=.045)
    windows = [Window(.205, .30, .13, .23, CELLAR), Window(.205, .66, .13, .23, STAIRS, broken=.5), Window(.205, .995, .15, .22, BELFRY)]
    wall(kit, o, ACROSS, .41, 1.17, windows, None, 11)
    wall(kit, (-.42, ground, .38), -FRONT, .41, 1.17, [Window(.20, .995, .13, .20, BELFRY)], None, 12)
    wall(kit, (-.83, ground, -.03), FRONT, .41, 1.17, [Window(.20, .66, .12, .20, STAIRS)], None, 13)
    for y in (-.20, .17):                                                    # bands between the storeys
        kit.beam((-.84, y, .39), (-.41, y, .39), .012, TRIM, .85, "=")
        kit.beam((-.41, y, .39), (-.41, y, -.03), .012, TRIM, .6, "=")
    for x in (-.83, -.42):
        kit.beam((x, ground + .1, .385), (x, .50, .385), .012, TRIM, .85, "|I")
    # The hat: four slopes that swing outwards at the foot
    mid, edge_, tip, low = np.array([-.625, 0, .175]), .275, 1.13, .475
    for right, out in ((ACROSS, FRONT), (-FRONT, ACROSS), (FRONT, -ACROSS)):
        a, b = kit.grid(2 * edge_, .80)
        s = b / .80                                                          # 0 at the eaves, 1 at the tip
        half = edge_ * ((1 - s) * .62 + .38 * (1 - s) ** 4) + .004
        x = a - edge_
        keep = np.abs(x) < half
        s, x, half, b, a = s[keep], x[keep], half[keep], b[keep], a[keep]
        row, up = np.floor(b / .038), (b / .038) % 1
        c = x / .044 + .5 * (row % 2)
        across, luck = c % 1, chance(np.floor(c), row, 3 + out[0])
        round_ = up < .38 * np.abs(across * 2 - 1) ** 3 + .10
        light = np.where(round_ | (across < .13), .14, (.42 + .75 * luck) * (1.12 - .4 * up))
        p = mid + right * x[:, None] + out * half[:, None] + UP * (low + (tip - low) * s)[:, None]
        n = unit(out * (.90 + .1 * s[:, None]) + UP * (.30 + .25 * (1 - s))[:, None])
        kit.add(p, n, right, SLATE, np.where(luck > .96, .05, light), np.where(round_, codes("u"), np.where(across < .13, codes("|"), codes("n"))))
    for sx in (-1, 1):
        s = np.linspace(0, 1, 12)
        half = edge_ * ((1 - s) * .62 + .38 * (1 - s) ** 4) + .004
        kit.path([mid + [sx * h, low + (tip - low) * q, h] for h, q in zip(half, s, strict=True)], .008, TRIM, light=.75, signs="/" if sx < 0 else "\\")
    kit.beam((-.905, low, .455), (-.345, low, .455), .013, TRIM, 1.0, "=")
    kit.beam((-.345, low, .455), (-.345, low, -.10), .013, TRIM, .7, "=")
    for x in np.linspace(-.88, -.37, 12):
        kit.beam((x, low - .012, .45), (x, low - .050, .45), .007, TRIM, .8, "#", r2=.002)
    kit.beam((-.625, tip - .02, .175), (-.625, 1.25, .175), .007, IRON, 1.0, "|", r2=.003)
    kit.group = VANE                                                         # a crow in iron that turns with the wind
    y = 1.17
    kit.beam((-.72, y, .18), (-.54, y, .18), .004, IRON, 1.1, "-")
    kit.path([(-.72, y, .18), (-.69, y + .022, .18), (-.69, y - .022, .18), (-.72, y, .18)], .004, IRON, light=1.1, signs="<")
    kit.path([(-.54, y - .02, .18), (-.565, y + .012, .18), (-.60, y + .040, .18), (-.625, y + .062, .18), (-.65, y + .052, .18)], .007, IRON, light=1.1, signs="#")
    kit.group = HOUSE
    kit.group = SHUT_E                                                       # one loose shutter that bangs
    a, b = kit.grid(.075, .23)
    slat = (b / .017) % 1
    p = np.column_stack([-.690 - a - .002, -.115 + b, np.full(len(a), .392)])
    kit.add(p, FRONT, ACROSS, DOORS, np.where((a < .009) | (a > .066), .9, np.where(slat < .4, .12, .7)), "=", .1, room=STAIRS)
    kit.group = HOUSE


def wing(kit):
    """The low part on the right, with a chimney that will not stand much longer."""
    o = np.array([.42, ground, .17])
    wall(kit, o, ACROSS, .46, .66, [Window(.24, .34, .15, .19, WING, arch=False, broken=.5)], None, 21)

    def slope(a):
        return .66 + .26 * np.clip(1 - np.abs(a - .30) / .30, 0, 1)
    wall(kit, (.88, ground, .17), -FRONT, .60, .95, [], slope, 22)
    kit.block((.42, ground - .05, -.4), (.895, ground + .09, .185), STONE, .8, "%#", mortar=.045)
    down = np.array([0, -.27, .345])
    shingles(kit, (.40, .270, -.125), ACROSS, unit(down[None])[0], .51, np.linalg.norm(down), 9, sag=.025)
    kit.beam((.40, .0, .22), (.91, .0, .22), .012, TRIM, .9, "=")
    kit.beam((.905, .272, -.125), (.905, .0, .215), .011, TRIM, .9, "\\")
    # The chimney, in blocks that have slipped
    y, x = .10, .66
    for i in range(9):
        x += .012 * np.sin(i * 2.2) + .003 * i
        kit.block((x - .055, y, -.17), (x + .055, y + .058, -.06), BRICK, .75 + .2 * (i % 2), "#H", mortar=.029)
        y += .058
    kit.block((x - .070, y, -.185), (x + .070, y + .024, -.045), STONE, 1.0, "=")
    for d in (-.026, .028):
        kit.beam((x + d, y + .02, -.11), (x + d, y + .075, -.11), .015, BRICK, .9, "U")
    # The cellar hatch and a pile of wood
    for i in range(11):
        r, c = divmod(i, 4)
        kit.beam((.60 + .055 * c + .027 * (r % 2), ground + .022 + .040 * r, .22), (.60 + .055 * c + .027 * (r % 2), ground + .022 + .040 * r, .33), .021, BARK, .8, "o@", bark=.4)


#> 6.6 2
def porch(kit):
    """The mouth. The carved edge of its roof and the railing are the teeth."""
    kit.block((-.47, ground, .30), (.47, FLOOR, .64), WOOD, .55, "=-", glow=.28, room=HALL)
    down = np.array([0, -.075, .36])
    shingles(kit, (-.49, -.165, .30), ACROSS, unit(down[None])[0], .98, np.linalg.norm(down), 17, sag=.012)
    kit.beam((-.49, -.250, .665), (.49, -.250, .665), .016, TRIM, 1.1, "=")
    for i, x in enumerate(np.linspace(-.455, .455, 27)):                     # upper teeth: long, short, and one that is gone
        if i not in (7, 18):
            deep = .034 + .030 * (i % 3 == 0) + .010 * np.sin(i * 5)
            kit.beam((x, -.262, .662), (x, -.262 - deep, .662), .0125, BONE, 1.05, "#", r2=.002, glow=.30, room=HALL)
    for x, lean in ((-.44, .0), (-.165, .010), (.165, -.012), (.44, .015)):
        kit.beam((x, FLOOR, .63), (x + lean, -.25, .63), .0165, TRIM, .95, "|H", glow=.22, room=HALL)
        kit.block((x - .026, FLOOR, .605), (x + .026, FLOOR + .035, .655), TRIM, .9, "=", glow=.2, room=HALL)
        for side in (-1, 1):                                                 # brackets
            kit.beam((x + lean + side * .055, -.258, .63), (x + lean, -.325, .63), .006, TRIM, .85, "/" if side > 0 else "\\", glow=.2, room=HALL)
    for low, high in ((-.42, -.185), (.185, .42)):                           # the railing: lower teeth
        kit.beam((low, FLOOR + .115, .635), (high, FLOOR + .105, .635), .009, TRIM, 1.0, "=", glow=.2, room=HALL)
        for i, x in enumerate(np.linspace(low + .015, high - .015, 9)):
            if (i, low > 0) not in ((3, True), (6, False)):
                kit.beam((x, FLOOR + .005, .635), (x + .006 * np.sin(i * 7), FLOOR + .108 + .034 * (i % 2 == 0), .635), .0095, BONE, .95, "H#", r2=.003, glow=.26, room=HALL)
    for i in range(4):                                                       # steps, worn in the middle
        z, y = .64 + .055 * i, FLOOR - .029 * (i + 1)
        kit.block((-.155 - .012 * i, ground - .05, z), (.155 + .012 * i, y + .012, z + .058), WOOD, .75, "=", glow=.40 - .07 * i, room=HALL)
    kit.group = LAMP_G                                                       # the lantern on its chain
    kit.beam((0, -.235, .56), (0, -.295, .56), .002, IRON, .9, ":")
    for x in (-.017, .017):
        kit.beam((x, -.30, .575), (x, -.345, .575), .003, IRON, .9, "|")
    kit.beam((-.022, -.297, .57), (.022, -.297, .57), .006, IRON, 1.0, "^")
    kit.beam((-.022, -.348, .57), (.022, -.348, .57), .005, IRON, 1.0, "=")
    kit.beam((0, -.343, .57), (0, -.305, .57), .010, TRIM, .02, "@", glow=2.6, room=LANTERN)
    kit.group = CHAIR                                                        # a chair that rocks with nobody in it
    x, z, y = .30, .50, FLOOR
    for s in (-.042, .042):
        kit.path([(x + s, y + .012 + .030 * q * q, z + .07 * q) for q in np.linspace(-1, 1, 6)], .005, WOOD, light=.9, signs="=", glow=.35, room=HALL)
        kit.beam((x + s, y + .012, z + .035), (x + s, y + .105, z + .04), .005, WOOD, .9, "|", glow=.35, room=HALL)
        kit.beam((x + s, y + .012, z - .035), (x + s, y + .195, z - .065), .006, WOOD, .9, "|", glow=.35, room=HALL)
        kit.beam((x + s, y + .105, z + .045), (x + s, y + .110, z - .05), .005, WOOD, .9, "=", glow=.35, room=HALL)
    for q in np.linspace(.10, .185, 5):
        kit.beam((x - .042, y + q, z - .055), (x + .042, y + q, z - .055), .004, WOOD, .85, "=", glow=.35, room=HALL)
    a, b = kit.grid(.084, .080)
    kit.add(np.column_stack([x - .042 + a, np.full(len(a), y + .065), z - .035 + b]), UP, ACROSS, WOOD, .8, "=", .4, room=HALL)
    kit.group = HOUSE
    # Spider webs in the corners of the porch
    for sx in (-1, 1):
        c = np.array([sx * .425, -.268, .64])
        for q in np.linspace(0, np.pi / 2, 5):
            kit.beam(c, c + .085 * np.array([-sx * np.cos(q), -np.sin(q), 0]), .001, TRIM, .45, ".")
        for r in (.03, .052, .075):
            kit.path([c + r * np.array([-sx * np.cos(q), -np.sin(q), 0]) for q in np.linspace(0, np.pi / 2, 5)], .001, TRIM, light=.4, signs=".")


# ---------------------------------------------------------------------------------------------------------------
# The grounds
# ---------------------------------------------------------------------------------------------------------------
def trail(z):
    """Where the middle of the path is."""
    return .10 * np.sin((z - .85) * 2.4) * smooth(.8, 1.4, z) * smooth(2.4, 1.9, z)


def height(x, z):
    """The ground: hollows and humps, and flat where the path is."""
    path = smooth(.16, .34, np.abs(x - trail(z)))
    return ground - .010 - .055 * smooth(.6, 2.4, z) + path * (.055 * (cloud(x * 2.6 + 7, z * 2.2 + 3) - .35) + .10 * smooth(.9, 2.2, np.abs(x)))


def scale_at(z):
    """How big things there are once the camera has arrived. Letters are made that much smaller, so they all look the same size."""
    return LENS / np.where(z > 2.6, np.maximum(6.6 - z, 1.2), np.maximum(4.75 - z, .9))


def earth(kit):
    s = kit.size
    z, rows = -1.7, []
    while z < 4.9:
        rows.append(z)
        z += s * 1.25 / (.72 * scale_at(z) / max((6.6 if z > 2.6 else 4.75) - z, .9) + .02)        # rows that end up equally far apart on the screen
    for z in rows:
        near = scale_at(z)
        kit.fine = 1 / near
        x = np.arange(-1.45 / near - .25, 1.45 / near + .25 + 1.3 * smooth(1.2, 2.6, z) + .8 * (z > 2.6), s / near)
        x = x + (chance(z * 97) - .5) * s
        away = np.abs(x - trail(z))
        path = smooth(.215, .175, away + .03 * np.sin(z * 31 + x * 9)) * (z > .72)
        y = height(x, z)
        # Flagstones with grass in the joints
        i, j = np.floor(z / .11), np.floor(x / .13 + .5 * (np.floor(z / .11) % 2))
        fx, fz = (x / .13 + .5 * (i % 2)) % 1, (z / .11) % 1
        joint = np.minimum(np.minimum(fx, 1 - fx) * 1.2, np.minimum(fz, 1 - fz)) < .13
        stone = np.where(joint, .12, .75 + .5 * chance(i, j, 5))
        soil = .22 + .62 * smooth(.35, .8, cloud(x * 9, z * 9)) + .35 * chance(x * 91, z * 17)
        light = soil * (1 - path) + stone * path
        rgb = blend(blend(np.broadcast_to(EARTH, (len(x), 3)), GRASS, .75 * smooth(.3, .7, cloud(x * 4 + 2, z * 4))), STONE, path)
        sign = np.where(path > .5, np.where(joint, codes("."), codes("=")), np.where(chance(x * 53, z * 29) > .55, codes(","), codes("~")))
        # What light falls on it: from the door down the path, from the windows on the lawn
        hall = 1.7 * np.exp(-((x - trail(z) * .7) / (.13 + .17 * max(z - .7, 0))) ** 2) * np.exp(-max(z - .78, 0) / .95) * (z > .7)
        cellar = .8 * np.exp(-((x + .66) / .20) ** 2 - ((z - .72) / .32) ** 2)
        side = .7 * np.exp(-((x - .68) / .20) ** 2 - ((z - .52) / .30) ** 2)
        glow = np.maximum(hall, np.maximum(cellar, side))
        room = np.where(hall >= glow, HALL, np.where(cellar >= glow, CELLAR, WING))
        n = np.column_stack([-(height(x + .02, z) - y) / .02, np.ones(len(x)), -(height(x, z + .02) - y) / .02 + .35])
        kit.add(np.column_stack([x, y, np.full(len(x), z)]), unit(n), ACROSS, rgb, light, sign, glow * (.35 + 1.2 * light), room=room, born=.35 + .5 * np.abs(x) + .3 * chance(x * 7, z * 5))
    kit.fine = 1.0


def lawn(kit):
    """Long grass that nobody has cut for years, and dead weeds with seed heads."""
    rng = kit.rng
    for _ in range(900):
        z = rng.uniform(.35, 3.0)
        near = scale_at(z)
        x = rng.uniform(-1.4, 1.4 + 1.6 * (z > 1.9)) / near ** .8
        if abs(x - trail(z)) < .20 or (z < .8 and -.88 < x < .92):
            continue
        kit.fine, foot = 1 / near, np.array([x, height(x, z), z])
        for _ in range(rng.integers(2, 6)):
            tall, lean = rng.uniform(.035, .115), rng.uniform(-.045, .045)
            tip = foot + [lean, tall, 0]
            kit.beam(foot + [rng.uniform(-.02, .02), 0, 0], tip, .001, GRASS, rng.uniform(.35, 1.0), "/|" if lean > .01 else "\\|" if lean < -.01 else "|", sway=tall * .35, born=2.0 + rng.random())
            if tall > .098:
                kit.beam(tip, tip + [lean * .2, .012, 0], .004, BONE, .9, "*", sway=(tall * .35, tall * .37), born=2.8)
    kit.fine = 1.0


def fence(kit):
    """Iron pickets with spear heads. Some lean, some are gone. Two stone posts hold the gate."""
    z = 2.10
    kit.fine = 1 / scale_at(z)
    rng = kit.rng
    for side in (-1, 1):
        kit.block((side * .47 - .045, height(0, z) - .02, z - .045), (side * .47 + .045, -.36, z + .045), STONE, .95, "#%", mortar=.045)
        kit.block((side * .47 - .058, -.36, z - .058), (side * .47 + .058, -.335, z + .058), STONE, 1.1, "=")
        globe(kit, (side * .47, -.300, z), .036, STONE, 1.0, "o0@")
        for y in (-.615, -.475):
            kit.beam((side * .52, y, z), (side * 1.05 + .9 * (side > 0), y - .01, z), .0045, IRON, .9, "=")
        for x in np.arange(.555, 1.05 + .9 * (side > 0), .043):
            if rng.random() < .10:
                continue
            lean, tall = rng.normal(0, .007), rng.uniform(-.425, -.405)
            foot = np.array([side * x, height(side * x, z) - .01, z])
            kit.beam(foot, (side * x + lean, tall, z), .0042, IRON, 1.0, "|")
            kit.path([(side * x + lean - .011, tall - .012, z), (side * x + lean, tall + .022, z), (side * x + lean + .011, tall - .012, z)], .003, IRON, light=1.2, signs="^")
    for group, side in ((GATE_L, -1), (GATE_R, 1)):
        kit.group = group
        for y in (-.645, -.485):
            kit.beam((side * .415, y, z), (side * .01, y, z), .005, IRON, 1.0, "=")
        for q in np.linspace(.02, .405, 10):
            tall = -.475 + .115 * np.sqrt(max(1 - (q / .43) ** 2, 0))         # together the two make an arch
            kit.beam((side * q, -.70, z), (side * q, tall, z), .0042, IRON, 1.05, "|")
            kit.beam((side * q, tall, z), (side * q, tall + .026, z), .007, IRON, 1.2, "A", r2=.001)
        q = np.linspace(0, 2.6 * np.pi, 22)                                  # a curl of iron in the middle
        kit.path([(side * (.21 + .068 * (1 - c / 9) * np.cos(c)), -.565 + .068 * (1 - c / 9) * np.sin(c), z + .006) for c in q], .0035, IRON, light=1.2, signs="@")
    kit.group, kit.fine = YARD, 1.0


def globe(kit, at, r, rgb, light, signs, ribs=0, squash=1.0, face=False, room=None):
    """A ball. With ribs it is a pumpkin, with a face it grins."""
    n = int(4 * np.pi * r * r / (kit.size * kit.fine) ** 2 * 1.0) + 12
    i = np.arange(n) + .5
    y, a = 1 - 2 * i / n, i * 2.39996
    c = np.sqrt(1 - y * y)
    d = np.column_stack([c * np.cos(a), y, c * np.sin(a)])
    line = np.ones(n)
    if ribs:
        line = .45 + .55 * np.abs(np.sin(a * ribs / 2)) ** .6
    glow, sign = np.zeros(n), codes(signs)[(i % len(signs)).astype(int)]
    if face:
        u, v = d[:, 0], d[:, 1]
        eyes = (np.abs(np.abs(u) - .36) < .19 - .7 * np.maximum(v - .10, 0) * (v > .10)) & (v > .06) & (v < .42)
        nose = (np.abs(u) < .10 - .5 * (v + .05)) & (v > -.10) & (v < .06)
        grin = (np.abs(v + .36 - .55 * u * u) < .13 - .05 * np.sign(np.sin(u * 22))) & (np.abs(u) < .66)
        cut = (eyes | nose | grin) & (d[:, 2] > 0)
        glow = np.where(cut, 2.0, .16 * np.maximum(d[:, 2], 0))
        line, sign = np.where(cut, .1, line), np.where(cut, codes("@"), sign)
    kit.add(np.asarray(at) + d * [r, r * squash, r], d, np.column_stack([-np.sin(a), a * 0, np.cos(a)]), rgb, light * line, sign, glow, room=room, born=3.0)


def pumpkins(kit):
    for x, z, r in ((-.245, .76, .058), (.255, .74, .047), (.335, .82, .036), (-.335, 1.62, .042)):
        y = height(x, z)
        kit.fine = min(1 / scale_at(z), .62)
        globe(kit, (x, y + r * .80, z), r, GOURD, .62, "()", ribs=9, squash=.84, face=True, room=PUMPKIN)
        kit.beam((x, y + r * 1.6, z), (x + .012, y + r * 1.6 + .022, z), .006, GRASS, .8, "/", born=3.2)
    kit.fine = 1.0


def graves(kit):
    """Old stones in the grass: slabs, crosses, and one that is broken. Their names have worn away."""
    rows = [(-.60, .84, .115, .25, "rip", .05), (-.79, .98, .11, .25, "+", -.09), (-.98, .90, .115, .27, "1666", -.05), (-.55, 1.30, .10, .17, "rip", -.10),
            (-.86, 1.42, .10, .21, "+", .10), (.84, .92, .115, .25, "rip", -.07), (1.02, 1.02, .11, .27, "+", .08), (.72, 1.34, .10, .17, "1799", .09), (.98, 1.50, .10, .20, "rip", -.05)]
    for x, z, wide, high, text, lean in rows:
        kit.fine = 1 / scale_at(z)
        foot = np.array([x, height(x, z) - .012, z])
        right = np.array([np.cos(lean), np.sin(lean), 0])
        up = np.array([-np.sin(lean), np.cos(lean), 0])
        if text == "+":
            kit.beam(foot, foot + up * high, .017, STONE, 1.6, "#H")
            kit.beam(foot + up * high * .68 - right * wide * .52, foot + up * high * .68 + right * wide * .52, .016, STONE, 1.6, "#=")
            kit.block(foot - [.035, 0, .03], foot + [.035, .030, .03], STONE, .9, "#")
            continue
        a, b = kit.grid(wide, high)
        c = a - wide / 2
        keep = b < high - wide / 2 + np.sqrt(np.maximum((wide / 2) ** 2 - c * c, 0))
        a, b, c = a[keep], b[keep], c[keep]
        rim_ = b > high - wide / 2 + np.sqrt(np.maximum((wide / 2) ** 2 - c * c, 0)) - .010
        rim_ |= np.abs(c) > wide / 2 - .008
        crack = np.abs(c - .012 * np.sin(b * 55) - (b - high * .5) * .5) < .0035
        moss = smooth(.55, .75, cloud(a * 30 + x * 9, b * 30))
        light = np.where(rim_, 1.55, .90 + .45 * cloud(a * 60, b * 60 + x))
        light = np.where(crack, .08, light) * (.55 + .45 * smooth(0, .06, b))
        kit.add(foot + right * c[:, None] + up * b[:, None], FRONT, right, blend(np.broadcast_to(STONE, (len(a), 3)), GRASS, .8 * moss), light, np.where(rim_, codes("="), codes("%")))
        d = np.linspace(0, np.pi, 12)                                        # it is thick: the top edge runs back
        for back in (.012, .024):
            kit.path([foot + right * (wide / 2 * np.cos(q)) + up * (high - wide / 2 + wide / 2 * np.sin(q)) - FRONT * back for q in d], .006, STONE, light=.8, signs="=")
        m = np.arange(len(text))
        big = .019
        p = foot + right * ((m - (len(text) - 1) / 2) * big)[:, None] + up * (high * .58) + FRONT * .012
        old, kit.fine = kit.fine, big / kit.size
        kit.add(p, FRONT, right, BONE, 2.2, codes(text))
        kit.fine = old
    kit.fine = 1.0


def branch(kit, a, way, long, r, left, rng, reach=0.0):
    """A branch that bends, and splits, and splits again. The thinner it is, the more the wind moves it."""
    p, steps = np.asarray(a, float), 4
    for i in range(steps):
        way = unit((way + rng.normal(0, .20, 3) * [1, .7, .5] + UP * (.05 if left > 2 else -.03))[None])[0]
        q = p + way * long / steps
        r1, r2 = r * (1 - .35 * i / steps), r * (1 - .35 * (i + 1) / steps)
        s1, s2 = reach, reach + long / steps * (.02 + .012 / max(r2 * 40, .1)) * .5
        kit.beam(p, q, r1, BARK, .95 if r > .006 else .75, "|/\\" if r > .01 else ("/" if way[0] > .25 else "\\" if way[0] < -.25 else "|"), r2=r2, sway=(s1, s2), bark=.55 if r > .01 else 0)
        p, reach = q, s2
        if left and i >= 1:
            for _ in range(2 if i == steps - 1 else 1):
                turn = rng.uniform(.45, .95) * rng.choice([-1, 1])
                c, s = np.cos(turn), np.sin(turn)
                other = np.array([way[0] * c - way[1] * s, way[0] * s + way[1] * c, way[2] + rng.uniform(-.4, .4)])
                branch(kit, p, unit(other[None])[0], long * rng.uniform(.58, .78), r2 * .62, left - 1, rng, reach)


def trees(kit):
    for x, z, way, long, r, left, seed in ((-1.22, -.62, (.04, 1, .05), .80, .066, 4, 3), (1.28, -.55, (-.06, 1, .1), .82, .068, 4, 8), (-2.0, -1.2, (.05, 1, 0), .9, .05, 3, 5), (2.1, -1.3, (-.1, 1, 0), .9, .05, 3, 6)):
        kit.fine = 1 / scale_at(z)
        foot = np.array([x, height(x, z) - .02, z])
        branch(kit, foot, np.array(way, float), long, r, left, np.random.default_rng(seed))
        for q in np.linspace(.3, 2 * np.pi, 6):                              # roots that hold on to the ground
            kit.beam(foot + [0, .06, 0], foot + [.17 * np.cos(q), .0, .10 * np.sin(q)], r * .55, BARK, .8, "~", r2=.008, bark=.5)
    kit.fine = 1.0


def sign(kit):
    """The board beside the path. What it says is written in draw(), because it changes its mind."""
    kit.fine = 1 / scale_at(1.05)
    x, z = .56, 1.05
    kit.beam((x, height(x, z) - .02, z - .012), (x + .008, -.33, z - .012), .010, BARK, .9, "|H", bark=.5)
    kit.group = SIGN
    a, b = kit.grid(.27, .10)
    keep = (a < .245 + .05 * np.abs(b / .10 - .5)) & (a > .010 * np.abs(np.sin(b * 90)))
    a, b = a[keep], b[keep]
    split = np.abs(b - .05 - .003 * np.sin(a * 40)) < .004
    light = np.where(split, .06, .42 + .25 * cloud(a * 12, b * 90)) * np.where((b < .008) | (b > .092), 1.7, 1)
    kit.add(np.column_stack([x - .125 + a, -.42 + b, np.full(len(a), z)]), FRONT, ACROSS, BARK, light, "=")
    kit.group, kit.fine = YARD, 1.0


def crows(kit):
    """Three of them: on a gate post, on a gravestone and on the roof."""
    for x, y, z, way in ((-.47, -.262, 2.10, 1), (.84, -.445, .92, -1), (.24, .455, .372, -1)):
        kit.fine = 1 / scale_at(z)
        kit.group = HOUSE if z < .5 else YARD
        kit.beam((x - .020 * way, y + .010, z), (x + .016 * way, y + .038, z), .014, IRON, .55, "%&", r2=.012, born=3.2)
        kit.beam((x + .018 * way, y + .046, z), (x + .026 * way, y + .050, z), .010, IRON, .6, "@", born=3.2)
        kit.beam((x + .034 * way, y + .049, z), (x + .052 * way, y + .043, z), .003, IRON, 1.0, "-", born=3.2)
        kit.beam((x - .020 * way, y + .012, z), (x - .056 * way, y - .006, z), .008, IRON, .5, "=", r2=.003, born=3.2)
        for d in (0, .010):
            kit.beam((x + d, y - .010, z), (x + d, y + .008, z), .001, IRON, .9, "|", born=3.2)
    kit.group, kit.fine = YARD, 1.0


def hills(kit):
    """Far away: two ridges and a dead forest, just enough to have a horizon."""
    rng = kit.rng
    for z, base, tall, light in ((-3.2, -.34, .22, .16), (-2.3, -.48, .16, .22)):
        kit.fine = 1 / scale_at(z)
        x = np.arange(-3.0, 3.0, kit.size * kit.fine)
        top = base + tall * cloud(x * 1.3 + z, x * 0 + 2) + .05 * cloud(x * 6, x * 0 + z)
        for d in np.arange(0, .5, kit.size * kit.fine * 1.6):
            kit.add(np.column_stack([x, top - d, np.full(len(x), z)]), FRONT, ACROSS, SLATE, light * np.exp(-d * 9) * (.6 + .6 * chance(x * 9, d * 31)), "^" if d == 0 else ".", born=.6)
        for _ in range(46):
            a = rng.uniform(-2.7, 2.7)
            y = np.interp(a, x, top)
            h = rng.uniform(.08, .20)
            kit.beam((a, y, z), (a + rng.normal(0, .01), y + h, z), .002, SLATE, light * 1.8, "|", born=.9)
            for q in (.45, .65, .8):
                s = rng.choice([-1, 1])
                kit.beam((a, y + h * q, z), (a + s * h * .3, y + h * (q + .25), z), .001, SLATE, light * 1.5, "/" if s > 0 else "\\", born=1.0)
    kit.fine = 1.0


def build(k):
    """Everything that stands still, or turns on a hinge. Worked out once for each size of letters."""
    kit = Kit(k)
    kit.group = HOUSE
    for part in (body, tower, wing, porch):
        part(kit)
    kit.group = YARD
    for part in (earth, lawn, fence, graves, trees, sign, pumpkins, crows, hills):
        part(kit)
    a = np.concatenate(kit.parts)
    home = BELONGS[a[:, 15].astype(int)] > 0
    p, along = a[:, :3].copy(), a[home, 6:9]
    p[home] = crooked(a[home, :3])
    a[home, 6:9] = unit(crooked(a[home, :3] + along * .01) - p[home])
    a[:, :3] = p
    pivot = PIVOT.copy()
    pivot[BELONGS > 0] = crooked(PIVOT[BELONGS > 0])
    signs, room, group = (a[:, i].astype("i4") for i in (13, 15, 17))
    return {"p": a[:, :3], "n": a[:, 3:6], "along": a[:, 6:9], "rgb": a[:, 9:12], "light": a[:, 12], "sign": signs, "born": a[:, 14], "room": room,
            "glow": a[:, 16], "group": group, "sway": a[:, 18], "big": a[:, 19], "hides": a[:, 20]}, pivot


# ---------------------------------------------------------------------------------------------------------------
# What hangs on a hinge
# ---------------------------------------------------------------------------------------------------------------
def turn(axis, angle):
    """Three rows: where right, up and front go."""
    c, s = np.cos(angle), np.sin(angle)
    i, j = (axis + 1) % 3, (axis + 2) % 3
    m = np.eye(3)
    m[i, i], m[i, j], m[j, i], m[j, j] = c, s, -s, c
    return m


def hinges(t):
    wind = float(gust(t, .2))
    look_, open_ = awake(t), mouth(t)
    m = np.tile(np.eye(3), (16, 1, 1))
    cross_ = .36 * look_ + .05 * look_ * np.sin(t * .7)                      # the brows come down towards the middle
    m[BROW_L], m[BROW_R] = turn(2, -cross_), turn(2, cross_)
    m[DOOR_G] = turn(1, -1.75 * open_ - .02 * np.sin(t * 3) * open_)
    swing = smooth(0, 1, (t - GATE) / 2.8)
    swing = 1.35 * float(swing) + .06 * np.sin(t * 1.1) * float(swing)
    m[GATE_L], m[GATE_R] = turn(1, swing), turn(1, -swing)
    m[VANE] = turn(1, .5 * np.sin(t * .5) + 1.2 * wind)
    m[LAMP_G] = turn(2, .16 * np.sin(t * 2.3) + .25 * wind)
    m[CHAIR] = turn(0, .13 * np.sin(t * 2.1))
    bang = .20 + .16 * np.sin(t * 1.7) * wind
    wide = .55 - .45 * look_
    m[SHUT_A], m[SHUT_D] = turn(1, -(wide * .5 + bang * .4)), turn(1, wide * .5 + bang * .3)
    m[SHUT_B], m[SHUT_C] = turn(1, wide * .5 + bang * .3), turn(1, -(wide * .5 + bang * .4))
    m[SHUT_E] = turn(1, -abs(1.2 * np.sin(t * .8 + 1.5 * wind)) * .8)
    m[SIGN] = turn(2, -.07 + .03 * np.sin(t * 1.9) + .04 * wind + .5 * float(bump(t, WAKE + .9, .22)))
    return m


def breathing(t):
    return .5 * awake(t) * (np.sin(t * 1.25) + .25 * np.sin(t * 2.5))


def breathe(p, home, t):
    """Once it is awake the house swells and sinks, very slowly."""
    b = breathing(t) * home
    return np.column_stack([p[:, 0] * (1 + .022 * b), p[:, 1] + (p[:, 1] - ground) * .020 * b, p[:, 2] * (1 + .03 * b)])


# ---------------------------------------------------------------------------------------------------------------
# All solid things at once: move, light, arrive
# ---------------------------------------------------------------------------------------------------------------
def solid(t, y, pivot, cam, k):
    m, group = hinges(t), y["group"]
    a = [look(m[:, i], group) for i in range(3)]
    middle = look(pivot, group)

    def moved(v):
        return a[0] * v[:, 0][:, None] + a[1] * v[:, 1][:, None] + a[2] * v[:, 2][:, None]
    p, n, along = moved(y["p"] - middle) + middle, moved(y["n"]), moved(y["along"])
    p = breathe(p, look(BELONGS, group), t)
    age = t - y["born"]
    here = smooth(0, .30, age)
    blow = y["sway"] * (gust(t, p[:, 0], 1.3) + .35 * np.sin(t * 2.6 + p[:, 0] * 7 + p[:, 2] * 5))
    p = np.column_stack([p[:, 0] + blow, p[:, 1] + .16 * (1 - here) ** 2, p[:, 2]])
    eye, *_ = cam
    xy, near, deep = project(p, cam)
    end, *_ = project(p + along * .01, cam)
    d = unit(p - eye)
    front = np.where(y["hides"] > .5, -dot(n, d), .8)                         # a thin line is seen from every side
    seen_ = front > .05
    # The moon in three clear steps, the lightning from the other side, a little sky from above, and the lamps
    moon = dot(n, MOONLIGHT)
    moon = .10 + .30 * smooth(.05, .22, moon) + .42 * smooth(.62, .80, moon) + .10 * n[:, 1]
    edge_ = smooth(.45, .0, front) * smooth(-.2, .6, n[:, 1] + n[:, 0] * .8) * .5            # the outline of round things
    bolt = flash(t)
    storm = bolt * (.12 + 1.25 * smooth(-.05, .75, dot(n, STORM)))
    light = y["light"]
    away = np.exp(-np.maximum(deep - 4.2, 0) * .16)                          # the air is wet: far things fade
    cold = (light * (moon + edge_))[:, None] * MOON * (1.0 + .10 * np.sin(t * .4)) + (light * storm)[:, None] * FLASH
    warm = look(lamps(t).astype("f4"), y["room"]) * y["glow"][:, None]
    rgb = y["rgb"] * cold * (1.15 * away)[:, None] + warm * (.55 + .45 * y["rgb"])
    land = bump(age, .24, .10)                                               # each letter arrives with a spark
    rgb = rgb * here[:, None] + (land * .42 * light)[:, None] * FLASH
    steep = np.sqrt(np.maximum(1 - front ** 2, 0)) / np.maximum(front, .12)
    return Loose(xy, .0152 * k * y["big"] * near, rgb, np.where(seen_, y["sign"], 0), end - xy, rank(deep), seen_ & (here > .5) & (y["hides"] > .5), 10 + np.minimum(steep, 2.2) * 9)


# ---------------------------------------------------------------------------------------------------------------
# The eyes
# ---------------------------------------------------------------------------------------------------------------
def plan_eyes(k):
    parts = []
    s = .0150 * k * .72
    for j, w in enumerate(EYES):
        a, b = np.meshgrid(np.arange(-.10, .10, s), np.arange(-.125, .125, s * 1.1))
        a, b = a.ravel(), b.ravel()
        keep = w.inside(w.a + a, w.b + b, -.004)
        parts.append(np.column_stack([a[keep], b[keep], np.full(keep.sum(), j)]))
    a, b, j = np.concatenate(parts).T
    return a, b, j.astype("i4"), np.column_stack([-.42 + a + np.where(j == 0, EYES[0].a, EYES[1].a), FLOOR + EYES[0].b + b, np.full(len(a), .292)]), chance(a * 377, b * 591)


def eyes(t, plan, cam, mouse, k):
    """Two irises of ember, with slits for pupils. They look at the mouse, and blink."""
    a, b, j, p, luck = plan
    up = awake(t)
    beat = (t - WAKE - 3.1) % 5.3
    blink = 1 - float(bump(beat, .1, .085)) * (t > WAKE + 2.5) - .8 * float(bump(beat, .42, .07)) * (int((t - WAKE) / 5.3) % 3 == 0)
    open_ = up * blink
    x, y = a - .030 * float(np.clip(mouse[0], -1.2, 1.2)), b + .012 - .034 * float(np.clip(mouse[1], -1.2, 1.2))
    slant = np.where(j == 0, 1.0, -1.0)                                      # the lids fall towards the nose: that makes it angry
    lid = .098 * open_ - .02 - slant * a * .62 - 2.0 * a * a
    low = -.112 * open_ + 1.8 * a * a
    inside = smooth(-.004, .006, lid - b) * smooth(-.004, .006, b - low) * smooth(0, .1, up)
    r = np.sqrt((x * 1.05) ** 2 + (y * .92) ** 2)
    angle = np.arctan2(y, x)
    narrow = .0085 + .006 * np.sin(t * .8) + .020 * flash(t)
    slit = smooth(.8, 1.15, np.sqrt((x / narrow) ** 2 + (y / .066) ** 2))
    fibre = .5 + .5 * np.sin(angle * 26 + 3 * np.sin(r * 90) + t * .5)
    flame = .5 + .5 * np.sin(r * 120 - t * 3.0 + angle * 3)
    iris = smooth(.092, .078, r)
    light = (.42 + .40 * fibre + .25 * flame * bump(r, .035, .03) + .55 * bump(r, .020, .016)) * iris * slit + .14 * (1 - iris)
    light = light + .75 * bump(r, .083, .006)
    light = light + 1.3 * bump(np.sqrt((x + .022) ** 2 + (y - .030) ** 2), 0, .009)             # the wet spot of light
    rgb = blend(blend(np.broadcast_to(colour("#ffd23a"), (len(a), 3)), colour("#ff5a08"), smooth(.018, .070, r)), BLOOD, .8 * (1 - iris))
    p = breathe(crooked(p), 1.0, t)
    xy, near, deep = project(p, cam)
    edge_ = bump(lid - b, .004, .006) + bump(b - low, .004, .006)
    light = (light * inside + .30 * edge_ * smooth(0, .1, up)) * (.90 + .10 * np.sin(t * 6 + luck * 3)) * 1.15
    sign = look(codes("/|\\-*0o%"), ((angle / np.pi * 4 + 8.5) % 4 + 4 * (luck > .72)).astype(int))
    return Loose(xy, .0150 * k * .78 * near, rgb * np.minimum(light, 1.35)[:, None], sign, np.column_stack([a * 0 + 1, a * 0, a * 0]), rank(deep, .01), up > .02, 14)


# ---------------------------------------------------------------------------------------------------------------
# Somebody
# ---------------------------------------------------------------------------------------------------------------
def body_shape(x, y):
    """A person as a dark shape: head, neck, shoulders, a long gown. y = 0 is the floor, the head ends at 1."""
    head = np.sqrt((x / .085) ** 2 + ((y - .885) / .115) ** 2) < 1
    hair = (np.abs(x) < .105 - .15 * np.maximum(y - .85, 0)) & (y > .66) & (y < .93)
    coat = (np.abs(x) < .055 + .17 * smooth(.80, .66, y) - .05 * smooth(.62, .48, y) + .10 * smooth(.45, 0, y)) & (y < .80)
    return head | hair | coat


def plan_figure(k):
    s = .0150 * k * .8
    x, y = (a.ravel() for a in np.meshgrid(np.arange(-.30, .30, s / .30), np.arange(0, 1.01, s * 1.1 / .30)))
    keep = body_shape(x, y)
    x, y = x[keep], y[keep]
    rim_ = ~(body_shape(x + .035, y + .02) & body_shape(x - .035, y))
    return x, y, rim_.astype(float), chance(x * 91, y * 37)


VISITS = [(4.7, 5.6, -.56, .56, FLOOR, 0), (6.9, 8.3, -.55, .55, -.19, 0), (9.2, 11.3, -.10, .01, .175, 1)]              # when, from where to where, on which floor


def figure(t, plan, cam, k):
    """Who lights the lamps: a shape that passes behind the windows. In the lightning it stands still, and looks at you."""
    x, y, rim_, _luck = plan
    tall, bright, at = .30, 0.0, None
    for a, b, x0, x1, floor, stay in VISITS:
        if a < t < b + stay * .3:
            q = min((t - a) / (b - a), 1)
            at = np.array([x0 + (x1 - x0) * (q if not stay else float(smooth(0, .5, q))), floor + .004 * abs(np.sin(t * 7)), .20])
    age, n = strike(t)
    if 1 <= n < 1000 and age < 2.0:
        tall = .235
        at, bright = np.array([-.212, -.165, .20] if n == 1 else [-.640, .200, .30]), 1.0                  # later at the top of the tower
    if at is None:
        return None
    p = np.column_stack([at[0] + x * tall * (1 - .22 * bright), at[1] + y * tall, x * 0 + at[2]])
    p = breathe(crooked(p), 1.0, t)
    xy, near, deep = project(p, cam)
    eyes_ = np.minimum(np.hypot(x - .040, y - .895), np.hypot(x + .040, y - .895)) < .026
    light = rim_ * .035 * (1 - bright) + 1.5 * eyes_ * bright * float(smooth(2.0, 1.2, age))
    rgb = np.where(eyes_[:, None], BONE, FLASH) * light[:, None]
    return Loose(xy, .0150 * k * .8 * near, rgb, np.where(eyes_, codes("o"), codes("H")), np.tile([1.0, 0, 0], (len(x), 1)), rank(deep), True, 10)


# ---------------------------------------------------------------------------------------------------------------
# The sky: the moon, the clouds before it, and the lightning
# ---------------------------------------------------------------------------------------------------------------
DISC, WIDE_ = np.array([.66, .93]), .185


def plan_sky(k):
    s = .0165 * max(k, .5)
    n = int(np.pi * WIDE_ ** 2 / (s * .82) ** 2)
    i = np.arange(n) + .5
    r, a = np.sqrt(i / n), i * 2.39996
    x, y = r * np.cos(a), r * np.sin(a)
    sea = smooth(.45, .70, cloud(x * 2.2 + 5, y * 2.2 + 8)) * .42 + .16 * smooth(.5, .8, cloud(x * 6, y * 6 + 3))
    for cx, cy, cr in ((.3, .35, .16), (-.4, -.2, .2), (.1, -.55, .13), (-.25, .5, .10), (.55, -.15, .09)):
        q = np.hypot(x - cx, y - cy) / cr
        sea = sea + .30 * (q < .85) - .28 * bump(q, 1.0, .16)
    moon = (x, y, np.clip(1 - sea, .1, 1.2) * (.72 + .28 * np.sqrt(np.maximum(1 - r * r, 0))), chance(i, 3))
    gx, gy = (q.ravel() for q in np.meshgrid(np.arange(-1.3, 1.3, s * 1.25), np.arange(.02, 1.32, s * 1.35)))
    gx, gy = gx + s * .9 * (chance(gx * 51, gy * 87) - .5), gy + s * .9 * (chance(gx * 23, gy * 41) - .5)
    star = np.arange(70) + 1.0
    return moon, (gx, gy, chance(gx * 77, gy * 31)), (2.5 * chance(star, 1) - 1.25, .2 + 1.05 * chance(star, 2), chance(star, 3)), s


def cloudy(x, y, t):
    """How thick the clouds are at a place on the screen: large ones, torn at the edges, driven by the storm."""
    drift = t * .055
    low = cloud(x * 1.5 - drift + 30, y * 3.6 + 9) * .62 + cloud(x * 3.6 - drift * 1.7 + 50, y * 8 + 4) * .28 + cloud(x * 9 - drift * 3 + 70, y * 17) * .14
    return smooth(.46, .74, low)


def sky(t, plan, cam, k):
    (mx, my, mark, fleck), (gx, gy, fate), (sx, sy, kind), s = plan
    shift = np.array([-cam[3][0] * .9, .06 - cam[3][1] * .9])                # it stays where it is when the camera turns
    rise = float(smooth(.2, 3.2, t))
    x, y = DISC[0] + shift[0] + mx * WIDE_, DISC[1] + shift[1] + my * WIDE_
    veil = cloudy(x, y, t)
    light = mark * (1 - .80 * veil) * rise * .92
    flat = np.column_stack([x * 0 + 1, x * 0, x * 0])
    moon = Loose(np.column_stack([x, y]), s * .95, light[:, None] * np.array([.86, .92, 1.0]), look(codes("@08%&#"), (fleck * 6).astype(int)), flat, 20, True, 5)
    thick = cloudy(gx, gy, t)
    far = np.hypot(gx - DISC[0] - shift[0], gy - DISC[1] - shift[1])
    edge_ = thick * (1 - thick) * 4                                          # clouds shine where they are thin
    bolt = flash(t)
    light = (.016 + .34 * np.exp(-far / .24)) * (edge_ + .25 * thick) * rise + bolt * (.16 * thick + .22 * edge_) * (.5 + .5 * fate)
    clouds = Loose(np.column_stack([gx, gy]), s, light[:, None] * np.array([.55, .70, 1.15]), look(codes("~-=~s~"), (fate * 6).astype(int)),
                   np.column_stack([gx * 0 + 1, gx * 0, gx * 0]), 30)
    light = (.25 + .6 * kind ** 3) * (.6 + .4 * np.sin(t * 2 + kind * 40)) * (1 - cloudy(sx, sy, t)) * rise
    stars = Loose(np.column_stack([sx, sy]), s, light[:, None] * np.array([.75, .85, 1.1]), np.where(kind > .8, codes("+"), codes(".")), np.tile([1.0, 0, 0], (len(sx), 1)), 5)
    return [stars, moon, clouds]


def lightning(t, cam, k):
    """A bolt that forks, somewhere else every time."""
    age, n = strike(t)
    if age > .55:
        return []
    rng = np.random.default_rng(100 + n)
    x = -.28 if n == 0 else rng.uniform(-.35, .45)
    if n >= 1000:
        x = float(np.clip(FEELS["hand"].strikes[0][1], -1.05, 1.05))
    lines, tips = [], [(x, 1.30, -np.pi / 2 + rng.uniform(-.2, .2), 1.0, 26)]
    while tips:
        x, y, way, power, left = tips.pop()
        for _ in range(left):
            q = way + rng.normal(0, .55)
            nx, ny = x + .042 * np.cos(q), y + .042 * np.sin(q)
            lines.append((x, y, nx, ny, power))
            if rng.random() < .13 and power > .3:
                tips.append((nx, ny, way + rng.choice([-1, 1]) * rng.uniform(.4, .9), power * .5, left // 3 + 2))
            x, y = nx, ny
            if y < -.15:
                break
    a = np.array(lines)
    s = .0140 * max(k, .5)
    u = np.arange(0, 1, s / .044)
    p = (a[:, None, :2] + (a[:, None, 2:4] - a[:, None, :2]) * u[None, :, None]).reshape(-1, 2)
    way = np.repeat(a[:, 2:4] - a[:, :2], len(u), 0)
    light = np.repeat(a[:, 4], len(u)) * min(flash(t) * 1.6, 1.3)
    slope = way[:, 0] / np.minimum(way[:, 1], -.003)
    sign = np.where(np.abs(slope) > 2.2, codes("-"), np.where(np.abs(slope) < .45, codes("|"), np.where(slope > 0, codes("/"), codes("\\"))))
    return [Loose(p, s * 1.1, light[:, None] * np.array([.88, .93, 1.15]), sign, np.zeros((len(p), 3)), 40)]


# ---------------------------------------------------------------------------------------------------------------
# The air: rain, fog on the ground, bats, lights over the graves, smoke
# ---------------------------------------------------------------------------------------------------------------
def rain(t, cam, k):
    """Thin and far more quiet than the house. It only shows when there is light behind it."""
    i, m = (a.ravel() for a in np.meshgrid(np.arange(210), np.arange(3), indexing="ij"))
    _a, b, c = (chance(i + 1.0, d) for d in (11, 12, 13))
    speed = 1.9 + 1.1 * c
    fall = (t * speed / 2.8 + b) % 1.0
    turn_ = np.floor(t * speed / 2.8 + b)
    x = -1.5 + 3.0 * chance(i + 1.0, turn_ + 2.0) - .28 * fall + m * .006 * .8
    y = 1.35 - 2.8 * fall + m * .020 * (.7 + c)
    light = (.045 + .11 * c ** 2 + .50 * flash(t)) * (1 - m * .28) * float(smooth(.5, 3, t))
    return Loose(np.column_stack([x, y]), .0135 * max(k, .5) * (.7 + .5 * c), light[:, None] * np.array([.55, .75, 1.15]), codes("/"), np.zeros((len(i), 3)), 8900)


def plan_fog(k):
    parts, s = [], .0190 * max(k, .55)
    for z in (-.55, .52, .98, 1.38, 1.80, 2.35):
        near = float(scale_at(z))
        x, y = np.meshgrid(np.arange(-1.55 / near, 1.55 / near, s * 1.15 / near), np.arange(0, .24, s * 1.45 / near))
        parts.append(np.column_stack([x.ravel(), y.ravel(), np.full(x.size, z), np.full(x.size, s / near)]))
    x, y, z, size = np.concatenate(parts).T
    x, y = x + size * 1.3 * (chance(x * 51, y * 87, z) - .5), y + size * 1.2 * (chance(x * 23, y * 41, z) - .5)
    return x, y, z, size, np.random.default_rng(4).random(len(x))


def fog(t, plan, cam, k):
    x, y, z, size, luck = plan
    way = np.where(z > 1.2, 1.0, -.7)
    a = cloud(x * 1.9 + way * t * .11 + z * 9 + 40, y * 6.5 + t * .05 + 20) * .65 + cloud(x * 5 + way * t * .19 + z * 5 + 60, y * 15 - t * .08 + 30) * .40
    thick = smooth(.44, .86, a) * smooth(.235, .02, y) * smooth(-.004, .03, y)
    path = np.where(z > .7, 1 - .55 * np.exp(-(x / .26) ** 2), 1.0)
    light = thick * path * float(smooth(1.5, 5, t)) * (1.7 + 1.0 * flash(t)) * (.7 + .5 * luck)
    red = mouth(t) * np.exp(-(x / .45) ** 2) * np.where(z > .7, np.exp(-(z - .7) * .8), 0) * .75
    rgb = blend(np.broadcast_to(FOG, (len(x), 3)) if isinstance(x, np.ndarray) else np.column_stack([x * 0 + FOG[0], x * 0 + FOG[1], x * 0 + FOG[2]]), BLOOD, red)
    p = np.column_stack([x, ground - .055 * smooth(.6, 2.4, z) + y, z])
    xy, near, deep = project(p, cam)
    return Loose(xy, size * near, rgb * light[:, None], look(codes("~-~~.-"), (luck * 6).astype(int)), np.column_stack([x * 0 + 1, x * 0, x * 0]), rank(deep))


BATS = 46


def bats(t, cam, k):
    """They burst out of the tower when the house wakes. A few always stay round the roof."""
    i = np.arange(BATS)
    a, b, c = (chance(i + 1.0, d) for d in (21, 22, 23))
    stay = i < 9
    start = np.where(stay, 3.6 + 1.5 * a, DOOR + .1 + 1.3 * b)
    age = np.maximum(t - start, 0)
    if t > SECONDS + 6:                                                      # live they do it again now and then
        age = np.where(stay, age, np.maximum((t - SECONDS - 6) % 17 - 1.3 * b, 0))
    way = c * 6.283
    turn_ = way + age * (1.1 + .9 * a) * np.where(b > .5, 1, -1)
    far = np.where(stay, .30 + .28 * a, .06 + .30 * age ** 1.25)
    x = -.62 + far * np.cos(turn_) * 1.25 + np.where(stay, .32, .20 * age)
    y = .40 + .22 * smooth(0, 1, age) + np.where(stay, .46 + .18 * b + .10 * np.sin(age * 1.7 + way), .16 * age + .14 * np.sin(age * 2.3 + way))
    z = .45 + .55 * far * np.sin(turn_)
    show = smooth(0, .2, age) * np.where(stay, 1.0, smooth(4.6, 3.4, age))
    flap = np.sin(t * (15 + 5 * a) + way)
    size = .030 + .014 * c
    j, m = (q.ravel() for q in np.meshgrid(i, np.arange(7), indexing="ij"))
    u = (m - 3) / 3
    wx, wy = u * size[j] * (.80 + .20 * np.abs(flap[j])), np.abs(u) * size[j] * .62 * flap[j] - .30 * size[j] * np.abs(u) ** 2
    lean = .4 * np.sin(turn_)[j]
    p = np.column_stack([x[j] + wx, y[j] + wy + wx * lean, z[j]])
    xy, near, deep = project(p, cam)
    light = show[j] * (.42 + .30 * (m == 3) + 1.0 * flash(t))
    sign = codes("/^\\W/^\\")[m]
    return Loose(xy, .0145 * max(k, .5) * near * (.8 + .4 * c[j]), light[:, None] * np.array([.62, .66, 1.0]), sign, np.zeros((len(m), 3)), rank(deep), light > .2, 10)


def wisps(t, cam, k):
    """Small green lights that rise from the graves, each with a tail."""
    homes = np.array([(-.60, .84), (-.79, .98), (-.98, .90), (.84, .92), (1.02, 1.02), (.72, 1.34), (-.86, 1.42), (.98, 1.50)])
    i, m = (a.ravel() for a in np.meshgrid(np.arange(len(homes)), np.arange(9), indexing="ij"))
    q = t - m * .07
    a, b = chance(i + 1.0, 5) * 6.283, chance(i + 1.0, 6)
    rise = (q * .09 + b) % 1.0
    x = homes[i, 0] + .07 * np.sin(q * .9 + a) + .03 * np.sin(q * 2.1 + a * 2)
    z = homes[i, 1] + .05 * np.cos(q * .8 + a)
    y = ground + .10 + .42 * rise + .02 * np.sin(q * 2.7 + a)
    strong = .55 + .45 * float(smooth(DARK, DARK + 1, t))
    light = np.sin(np.pi * rise) * 1.5 * (1 - m / 9) ** 1.8 * strong * float(smooth(8, 11, t)) * (.75 + .25 * np.sin(t * 5 + a))
    xy, near, deep = project(np.column_stack([x, y, z]), cam)
    return Loose(xy, np.where(m == 0, .020, .0125) * max(k, .55) * near ** .5, light[:, None] * GHOST, np.where(m == 0, codes("o"), codes(":")), np.zeros((len(i), 3)), rank(deep))


def smoke(t, cam, k):
    """From the chimney. Somebody is at home."""
    i = np.arange(90)
    a, b = chance(i + 1.0, 7), chance(i + 1.0, 8)
    life = (t * .16 + a) % 1.0
    wind = .30 + .20 * float(gust(t, .5))
    x = .79 + wind * life ** 1.4 + (.02 + .12 * life) * np.sin(b * 6.283 + life * 5)
    y = .70 + .62 * life + (.02 + .05 * life) * np.cos(b * 9 + life * 4)
    p = np.column_stack([x, y, np.full(len(i), -.11)])
    xy, _near, deep = project(p, cam)
    light = np.sin(np.pi * life) ** .8 * (1 - life) * .24 * float(smooth(5.2, 7, t)) * (.6 + .4 * b)
    return Loose(xy, .0165 * max(k, .55) * (1 + life), light[:, None] * np.array([.75, .80, 1.1]), look(codes("sS~c"), (b * 4).astype(int)), np.zeros((len(i), 3)), rank(deep))


def warning(t, pivot, cam, k):
    """KEEP OUT. Until the house is hungry."""
    later = float(smooth(WAKE + .8, WAKE + 1.1, t))
    text = "keep out" if later < .5 else "come in!"
    signs, m = codes(text), np.arange(len(text))
    q = np.column_stack([(m - 3.5) * .0275, np.full(len(m), .002 + .0), np.full(len(m), .012)])
    r = hinges(t)[SIGN]
    p = q @ r + pivot[SIGN]
    xy, near, deep = project(p, cam)
    end, *_ = project(p + r[0] * .01, cam)
    light = float(smooth(2.6, 3.4, t)) * (.55 + 1.0 * flash(t) + .5 * later) * np.where(signs == 0, 0, 1)
    rgb = blend(np.broadcast_to(BONE * .8, (len(m), 3)), BLOOD * 1.4, np.full(len(m), later))
    return Loose(xy, .0255 * near, rgb * light[:, None], signs, end - xy, rank(deep, .02))


# ---------------------------------------------------------------------------------------------------------------
# Putting it together, 60 times a second
# ---------------------------------------------------------------------------------------------------------------
@kept
def plan(k):
    things, pivot = build(k)
    *sky_, size = plan_sky(k)
    return {**on_card({"solid": things, "eyes": plan_eyes(k), "fog": plan_fog(k)}), "pivot": pivot, "figure": plan_figure(k), "sky": (*on_card(sky_), size)}


def draw(t, mouse, k):
    p, t, mouse = plan(k), float(t), touch(mouse)
    FEELS["hand"] = mouse
    cam = camera(t, mouse)
    house_ = solid(t, p["solid"], p["pivot"], cam, k)
    layers = [*sky(t, p["sky"], cam, k), *lightning(t, cam, k), house_, fog(t, p["fog"], cam, k),
              warning(t, p["pivot"], cam, k), rain(t, cam, k)]
    if t > 3.6:
        layers += [bats(t, cam, k), smoke(t, cam, k)]
    if t > 8:
        layers.append(wisps(t, cam, k))
    if t > WAKE:
        layers.append(eyes(t, p["eyes"], cam, mouse, k))
    who = figure(t, p["figure"], cam, k)
    if who is not None:
        layers.append(who)
    layers[0].give, house_.give = 0, .05                                                        # wind moves fog, rain and bats, but not a house
    return Stack(layers, step=.0165 * k)


#> 9.9
scene = Scene(seconds=SECONDS, background="black", letters=70)
house = scene.add(Letters(draw=draw, plan=plan, finest=.42))                          # finer than this adds letters nobody can tell apart
scene.mouse.follow(house)
scene.camera.place(at=(0, 0, 7), look=(0, 0, 0), zoom=20.25)
scene.ending("dissolve", over=1.2)
scene.play()
