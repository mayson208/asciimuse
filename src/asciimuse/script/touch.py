"""What the hand does to a piece: a fast sweep makes wind, and a click is felt where it lands.

The window keeps the last sweeps and clicks and when they were made. A piece only sees how long ago each was, so every
frame can still be worked out on its own. A video has no hand, and looks as it always did.
"""
import numpy as np

GUSTS, CLICKS, STRIKES = 12, 8, 3                            # so many are felt at the same time
CALM, FADES = 2.4, 9.0                           # after so many seconds a gust, or a click, is over
NEVER = 99.0
REST = 1.2                                       # seconds between two strikes, so that no hand can make a picture flash quickly
REACH = .46                                      # how far to the side a gust is felt
RING = 1.9                                       # how fast the ring of a click runs outward


def spring(age):
    """Pushed at once, swung back a little too far, and still again."""
    return (1 - np.exp(-age * 16)) * np.exp(-age * 2.7) * np.cos(age * 5.2)


class Touch(tuple):
    """Where the pointer is: (x, y), each from -1 to 1. And what the hand did, in the units of the picture:
    clicks are (age, x, y), the newest first, and gusts are (age, x, y, push right, push up).
    strikes are always three of those clicks, never close after each other: for what lights up the whole picture."""
    def __new__(cls, at, clicks=(), gusts=(), strikes=None):
        self = super().__new__(cls, (float(at[0]), float(at[1])))
        self.clicks, self.gusts = tuple(clicks), tuple(gusts)
        self.strikes = (tuple(clicks if strikes is None else strikes) + ((NEVER, 0.0, 0.0),) * STRIKES)[:STRIKES]
        return self

    def last(self, many=CLICKS):
        """Always so many clicks. Those that never were are 99 seconds old, so sums over them always have the same steps."""
        return (self.clicks + ((NEVER, 0.0, 0.0),) * many)[:many]

    @property
    def wind(self):
        """All gusts together, for what bends as a whole. To the right is above 0, about -1 to 1."""
        return float(np.clip(sum(g[3] * spring(max(g[0], 0)) for g in self.gusts) * 4, -1.5, 1.5))

    def placed(self, half):
        """The same in the units of the picture. half is how wide and how high half of it is."""
        w, h = half
        return Touch(self, [(a, x * w, y * h) for a, x, y in self.clicks], [(a, x * w, y * h, u * w, v * h) for a, x, y, u, v in self.gusts],
                     [(a, x * w, y * h) for a, x, y in self.strikes])

    def numbers(self):
        """For the graphics card: (x, y, age, reach) and (push) of each gust, and (x, y, age) of each click."""
        return [(x, y, a, REACH) for a, x, y, _, _ in self.gusts], [(u, v) for *_, u, v in self.gusts], [(x, y, a, 1.0) for a, x, y in self.clicks]


def touch(pointer):
    """Any pointer as a Touch, so that a script never has to ask which kind it got."""
    return pointer if isinstance(pointer, Touch) else Touch(pointer)


class Hand:
    """Remembers sweeps and clicks for the window. Times are seconds of the piece."""
    FAST, STEP = 2.6, .15                        # half pictures a second before it is wind, and the way between two gusts

    def __init__(self):
        self.clear()

    def clear(self):
        self.clicks, self.strikes, self.gusts = [], [], []
        self.before, self.speed, self.left = None, np.zeros(2), np.zeros(2)

    def click(self, t, x, y):
        new = (t, float(x), float(y))
        self.clicks = [new, *self.clicks][:CLICKS]
        if not self.strikes or not 0 <= t - self.strikes[0][0] < REST:
            self.strikes = [new, *self.strikes][:STRIKES]

    def move(self, t, x, y, dt):
        """The pointer is here now. It makes wind only while it goes fast."""
        now = np.array([x, y], float)
        if self.before is None or dt <= 0:
            self.before, self.left = now, now
            return
        self.speed += ((now - self.before) / dt - self.speed) * (1 - .0001 ** min(dt * 6, 1))
        self.before = now
        fast = float(np.hypot(*self.speed))
        if fast < self.FAST:
            self.left = now
        elif np.hypot(*(now - self.left)) > self.STEP:
            self.left = now
            self.gusts = [g for g in self.gusts if t - g[0] < CALM]
            if len(self.gusts) < GUSTS:          # never take one away that is still felt: things would jump
                push = self.speed / fast * min(.05 + fast * .013, .19)
                self.gusts.append((t, *map(float, now), *map(float, push)))

    def away(self):
        """The pointer has left the art, or belongs to something else."""
        self.before, self.speed = None, np.zeros(2)

    def at(self, t, pointer):
        """What is felt at second t."""
        return Touch(pointer, [(t - q, x, y) for q, x, y in self.clicks if 0 <= t - q < FADES],
                     [(t - q, *rest) for q, *rest in self.gusts if 0 <= t - q < CALM],
                     [(t - q, x, y) for q, x, y in self.strikes if 0 <= t - q < FADES])
