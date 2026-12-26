"""What every ingredient has in common."""
import difflib
from typing import ClassVar

import numpy as np

from ..engine.colors import color as to_color
from ..engine.geo import ease

BIRTHS = ("grow", "assemble", "type", "ignite", "pour", "fade", "none")


class Mistake(Exception):
    """A mistake in a script, explained in plain words."""


def closest(word, options):
    near = difflib.get_close_matches(word, options, 1, 0.5)
    return f" Did you mean '{near[0]}'?" if near else ""


class Thing:
    """An ingredient. Subclasses set `options` and write `shape(t)`.

    Every ingredient accepts:
      at      where it stands, (x, y, z)
      size    1 is normal
      turn    degrees around the upright axis
      spin    turns per 10 seconds
      start   second it begins to appear
      over    seconds it takes to appear
      stop    second it disappears
      birth   grow, assemble, type, ignite, pour, fade or none
      glow    extra light of its own
    """
    options: ClassVar[dict] = {}
    common: ClassVar[dict] = {"at": (0, 0, 0), "size": 1.0, "turn": 0.0, "spin": 0.0, "start": 0.0, "over": 1.5,
                              "stop": None, "birth": "grow", "glow": 0.0}
    still = False        # True when the shape never changes, so it is only built once
    shadow = True
    outline = 1.0        # how strongly edges are drawn
    inner = True         # lines inside the shape too. Off for soft things with many folds, and for things that shine
    marks = "plain"      # which letters it is made of: plain or built
    soft = None          # light that wraps around, for petals, clouds and skin. None: as the light says
    edge = 1.0           # how much of the rim light it catches
    toon = 0.0           # 1 is painted in flat steps, like a cartoon
    shine = 0.2
    paint = None         # its own drawing step, in GLSL, for things that need detail in every dot
    own_birth = False    # True when shape() animates "grow" itself

    def __init__(self, **given):
        allowed = {**self.common, **type(self).options}
        for k in given:
            if k not in allowed:
                raise Mistake(f"{type(self).__name__} has no option '{k}'.{closest(k, list(allowed))}"
                              f" It accepts: {', '.join(allowed)}.")
        for k, v in {**allowed, **given}.items():
            setattr(self, k, v)
        if self.birth not in BIRTHS:
            raise Mistake(f"birth='{self.birth}' does not exist. Choose from: {', '.join(BIRTHS)}.")
        self.at = tuple(float(v) for v in self.at)
        self.scene = self.line = None
        self.leaning = 0.0
        self.pointer = (0.0, 0.0)    # where the mouse is, -1 to 1, if it follows it
        self.following = False
        self.path = None
        self.seed = 0

    # --- for ingredient authors -------------------------------------------------
    def ready(self):
        """Called once when added to a scene. Prepare random choices here, using self.rng."""

    def shape(self, t):
        """Return a Geo for second t since this thing started, or None."""

    def span(self):
        """Lowest and highest point, for things that are poured."""
        return 0.0, 2.0

    def dots(self, t):
        """Return Dots, a list of Dots, or None."""

    def loose(self, t):
        """Return Loose letters, a list of them, or None. They follow a body instead of the grid."""

    def values(self, t):
        """Numbers for `paint`, the thing's own drawing step, if it has one."""
        return {}

    def extras(self, t):
        """More shapes that are drawn the normal way: a list of (name, pose, function that makes it)."""
        return []

    def pose(self, t):
        """Something that stays equal while the shape stays the same, so it is not built again.
        None means the shape is new every frame."""
        return "still" if self.still else None

    def effects(self, t):
        """Changes to the whole picture: flash, glitch, invert, shake, sky_flash, waves."""
        return {}

    def lights(self, t):
        """Return a list of (position, colour, reach)."""
        return []

    def rgb(self, value):
        return to_color(value)

    def born(self, t):
        """0 to 1, how far it has appeared."""
        return 1.0 if self.birth == "none" or self.over <= 0 else float(ease(t / self.over))

    def attach(self, scene, line, seed):
        self.scene, self.line, self.seed = scene, line, seed
        self.rng = np.random.default_rng(seed)
        self.ready()

    # --- for scripts -------------------------------------------------------------
    def move(self, to=None, start=0.0, end=None, path=None):
        """Travel to a place between two seconds, or follow path(t) -> (x, y, z)."""
        if path is None and to is None:
            raise Mistake("move() needs a place, like move(to=(2, 0, 0)), or a path.")
        if path is None:
            a, b = np.array(self.at), np.array(to, float)
            span = max((start + 2 if end is None else end) - start, 1e-6)

            def path(t):
                return a + (b - a) * float(ease((t - start) / span))
        self.path = path
        return self

    def place(self, t):
        return np.asarray(self.path(t) if self.path else self.at, "f4")
