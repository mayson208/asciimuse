"""The scene: what a script writes to. It turns everything into one Frame for a given second."""
import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from .. import styles
from ..engine.card import Stack
from ..engine.colors import color
from ..engine.letters import RAMPS
from ..engine.renderer import Frame, Item
from ..engine.view import light_box, look_at, model_matrix, perspective
from .camera import Camera
from .light import LIGHTS, SKIES, SKY_BASE
from .thing import Mistake, Thing, closest
from .touch import touch

HOME = str(Path(__file__).parent.parent)
KINDS = {"grow": 0, "none": 0, "assemble": 1, "type": 2, "ignite": 3, "pour": 4, "fade": 5}
ENDINGS = ("loop", "dissolve", "scatter", "freeze")
FADE_OUT = 0.6
SHAPES = {"tall": (1080, 1152), "wide": (1920, 960), "portrait": (1080, 1344)}      # size of the art in a video, in dots
BIGGEST, SMALLEST = 24, 2        # how wide a letter is at letters=0 and at letters=100, in dots

caught = None       # a list while a command is loading a script, so play() does not open a window


def script_line():
    """(file, line) of the script that called us."""
    f = sys._getframe(1)
    while f and f.f_code.co_filename.startswith(HOME):
        f = f.f_back
    return (f.f_code.co_filename, f.f_lineno) if f else ("", 0)


def pick(name, options, what):
    if name not in options:
        raise Mistake(f"There is no {what} called '{name}'.{closest(str(name), list(options))}"
                      f" Choose from: {', '.join(options)}.")
    return options[name] if isinstance(options, dict) else name


def change(base, given, what):
    """A copy of base with the given parts replaced."""
    for k in given:
        if k not in base:
            raise Mistake(f"{what} has no option '{k}'.{closest(k, list(base))} It accepts: {', '.join(base)}.")
    return {**base, **given}


class Mouse:
    """What the mouse does in the window. Videos use a slow planned path instead."""

    def __init__(self):
        self.peek = 0.0

    def lean(self, thing, amount=0.2):
        """The thing bends towards the mouse."""
        thing.leaning = float(amount)
        return self

    def follow(self, thing):
        """The thing looks at the mouse. Works for an Eye and for creatures."""
        thing.following = True
        return self

    def look(self, amount=0.3):
        """The camera shifts a little with the mouse."""
        self.peek = float(amount)
        return self

    @staticmethod
    def planned(t):
        """The movement used when nobody is holding the mouse."""
        return 0.75 * float(np.sin(t * 0.9)), 0.45 * float(np.sin(t * 1.37 + 0.6))


class Scene:
    """A piece of a given length. Units: the ground is y = 0 and a subject is about 2 tall."""

    def __init__(self, seconds=10, style="glow", background=None, light="studio", words=None, seed=1,
                 letters=50, shape="tall", **look):
        if not 1 <= seconds <= 60:
            raise Mistake(f"seconds={seconds} does not work. A piece lasts 1 to 60 seconds.")
        self.seconds, self.seed, self.words = float(seconds), int(seed), words
        change(styles.BASE, look, "Scene")
        self.look, self.background = look, background
        self.shape = pick(shape, SHAPES, "shape")
        self.style = pick(style, tuple(styles.STYLES), "style")
        self.set_letters(letters)
        self.things, self.line = [], script_line()
        self.camera, self.mouse = Camera(), Mouse()
        self.camera.scene = self
        self.light(light)
        self._sky, self._fog, self._wind = None, (0.0, None, 0.0), 0.0
        self._ending = ("loop", 0.7)
        self.live = False  # The player enables this on its own scene. Exports load a separate copy.
        self._wet = 0.0

    # --- for scripts ------------------------------------------------------------------------
    def set_style(self, style):
        self.style = pick(style, tuple(styles.STYLES), "style")
        self.set_letters(self.letters)

    def set_letters(self, percent):
        """How many letters: 0 is a few very big ones, 100 is a great many tiny ones. Each 10 is a clear step."""
        if isinstance(percent, bool) or not isinstance(percent, (int, float)) or not 0 <= percent <= 100:
            raise Mistake(f"letters={percent!r} does not work. It is a number from 0 (few and big) to 100 (many and tiny).")
        self.letters = percent
        # Preserve existing scenes through 90. The final tenth reaches a finer 2 x 4 cell.
        wide = BIGGEST * (3 / BIGGEST) ** (min(percent, 90) / 100)
        if percent > 90:
            wide += (SMALLEST - wide) * ((percent - 90) / 10)
        w, h = self.shape
        self.numbers = round(w / wide / 2), round(h / wide / 3.4)     # the numbers of the "code" look
        # That look lays its numbers over a whole picture, which stays equally sharp.
        cell = 4 if self.style == "code" else round(wide)
        cols = w // cell
        self.cell, self.grid = (cell, cell * 2), (cols - cols * cell % 2, h // (cell * 2))    # a video needs an even width

    def add(self, thing):
        """Put an ingredient in the scene, and get it back so it can be changed."""
        if isinstance(thing, type) and issubclass(thing, Thing):
            raise Mistake(f"Add () after {thing.__name__}, like scene.add({thing.__name__}()).")
        if not isinstance(thing, Thing):
            raise Mistake(f"scene.add() needs an ingredient, such as Bouquet(), not {type(thing).__name__}.")
        self.things.append(thing)
        thing.attach(self, script_line(), self.seed * 1009 + len(self.things))
        return thing

    def light(self, name="studio", **given):
        """studio, day, sunset, moon or neon. Any part can be changed, like light("day", power=1.5)."""
        self.lamp = change(pick(name, LIGHTS, "light"), given, "light()")
        return self

    def sky(self, name="night", **given):
        """day, sunset, night, storm, space or neon."""
        self._sky = change({**SKY_BASE, **pick(name, SKIES, "sky")}, given, "sky()")
        return self

    def fog(self, amount=0.3, color=None, low=0.0):
        """Far things fade away. low above zero keeps the fog near the ground."""
        self._fog = (float(amount), color, float(low))
        return self

    def wind(self, amount=0.3):
        self._wind = float(amount)
        return self

    def wet(self, amount=0.4):
        """The ground becomes a mirror, like a street after rain. Leave out Ground when you use this."""
        self._wet = float(amount)
        return self

    def ending(self, kind="dissolve", over=0.9):
        """loop, dissolve, scatter or freeze."""
        self._ending = (pick(kind, ENDINGS, "ending"), float(over))
        return self

    def play(self):
        """Open the window, or hand the scene to the command that loaded this script."""
        if caught is not None:
            caught.append(self)
        elif not os.environ.get("ASCIIMUSE_QUIET"):
            from ..window import show
            show(script_line()[0])
        return self

    # --- for the engine ---------------------------------------------------------------------
    @property
    def loops(self):
        return self._ending[0] == "loop"

    @property
    def paper(self):
        """The colour behind the letters."""
        if self.style == "ink":
            return color(styles.PAPER)
        return color(self.background or "night")

    def finish(self, t):
        f = {**styles.BASE, **styles.STYLES[self.style], **self.look, "bg": self.paper}
        kind, over = self._ending
        if not self.live and kind != "freeze" and over > 0 and t > self.seconds - over:
            f["end"] = float(np.clip((t - self.seconds + over) / over, 0, 1))
            f["endkind"] = 2 if kind == "scatter" else 1
        return f

    def frame(self, t, aspect, pointer=None):
        """Everything needed to draw second t."""
        pointer = touch(Mouse.planned(t) if pointer is None else pointer)
        px, py = pointer
        effects = self._effects(t)
        eye, target, zoom, roll = self.camera.view(t)
        eye = eye + effects["shake"] * np.sin(np.array([61.0, 73.0, 47.0]) * t) * 0.2
        view = look_at(eye, target, roll)
        right, up = view[0, :3], view[1, :3]
        if self.mouse.peek:
            eye = eye + (right * px + up * py) * self.mouse.peek
            view = look_at(eye, target, roll)
        proj = perspective(zoom, aspect)
        lamp = self.lamp
        sun = np.asarray(lamp["sun"], "f8")
        sun = sun / np.linalg.norm(sun)
        reach = max(float(np.linalg.norm(eye - target)) * 1.1, 4.0)
        fog, fog_color, low = self._fog
        horizon = color(self._sky["low"]) if self._sky else self.paper * 0.5
        lit = {"u_sun": sun, "u_suncol": color(lamp["main"]) * lamp["power"], "u_amb": color(lamp["above"]) * 0.55,
               "u_ground": color(lamp["below"]) * 0.5, "u_rimcol": color(lamp["rim"]) * lamp["rims"],
               "u_fogcol": color(fog_color) if fog_color else horizon, "u_fog": fog * 0.1, "u_foglow": low,
               "u_wind": self._wind}
        f = Frame(t, proj @ view, light_box(sun, target, reach), tuple(eye), proj[1, 1] / 2, lit=lit,
                  finish=self.finish(t))
        # Lightning lights the land too, not only the clouds.
        strike = effects["sky_flash"] * np.array([.75, .85, 1.3])
        lit["u_suncol"] = lit["u_suncol"] + strike * 3.0
        lit["u_amb"] = lit["u_amb"] + strike * .5
        half = float(np.linalg.norm(eye - target)) / proj[1, 1]               # half of the picture's height, there where it is looked at
        felt = pointer.placed((half * aspect, half))
        lamps = []
        for th in self.things:
            self._put(f, th, t, felt, right, lamps)
        lamps = lamps[:8]
        pad = 8 - len(lamps)
        lit["u_nl"] = len(lamps)
        lit["u_lp"] = [p for p, _ in lamps] + [(0, 0, 0)] * pad
        lit["u_lc"] = [c for _, c in lamps] + [(0, 0, 0, 1)] * pad
        if self._sky:
            f.sky = self._sky_values(effects)
        if self.style != "words" and self.words:
            f.words = self.words.replace("\n", " ") + " "
        if self.style == "words":
            f.words = (self.words or "asciimuse").replace("\n", " ") + " "
        self._screen(f, effects)
        return f

    @staticmethod
    def _awake(th, t):
        return t >= th.start and (th.stop is None or t < th.stop)

    def _put(self, f, th, t, pointer, right, lamps):
        if not self._awake(th, t):
            return
        age = t - th.start
        birth, kind = th.born(age), KINDS[th.birth]
        size = th.size
        if th.birth == "grow" and not th.own_birth:
            size = size * max(birth, 1e-4)
        if th.stop is not None and t > th.stop - FADE_OUT:
            birth, kind = min(birth, (th.stop - t) / FADE_OUT), KINDS["fade"]
        if th.following:
            th.pointer = pointer
        model = model_matrix(th.place(t), th.turn + th.spin * 36 * age, size)
        first = len(f.items)
        look = {
            "u_soft": self.lamp["soft"] if th.soft is None else th.soft, "u_shine": th.shine,
            "u_glow": float(th.glow), "u_birth": 1.0 if kind == 0 else birth, "u_kind": kind,
            "u_outline": th.outline, "u_marks": (tuple(RAMPS).index(th.marks) + 1) * (1 if th.inner else -1), "u_edge": th.edge, "u_toon": th.toon, "u_dim": 0.0, "u_yr": th.span(),
            "u_lean": right * pointer[0] * th.leaning * 0.12}
        f.items.append(Item(th, lambda: th.shape(age), th.pose(age), model, {**look, **th.values(age)}, th.shadow,
                            paint=th.paint))
        for name, pose, make in th.extras(age):
            f.items.append(Item((th, name), make, pose, model, look, th.shadow))
        if self._wet:
            flip = np.diag([1.0, -1.0, 1.0, 1.0])
            f.items += [replace(it, model=flip @ it.model, shadow=False, again=True,
                                uniforms={**it.uniforms, "u_dim": 1 - self._wet}) for it in f.items[first:]]
        found = th.dots(age)
        strength = birth if kind else 1.0
        for d in ([] if found is None else found if isinstance(found, list) else [found]):
            d.col = np.asarray(d.col) * strength
            f.dots.append((d, model))
            if self._wet:
                x, y, z = d.stretch
                f.dots.append((replace(d, col=d.col * self._wet, stretch=(x, -y, z)), flip @ model))
        found = th.loose(age)
        for d in ([] if found is None else found if isinstance(found, list) else [found]):
            for part in d.layers if isinstance(d, Stack) else [d] if strength != 1 else []:
                part.col = part.col * strength if strength != 1 else part.col
            if isinstance(d, Stack):
                d.touch = pointer
            f.loose.append((d, model))
        for place, rgb, far in th.lights(age):
            where = (model @ np.array([*place, 1.0]))[:3]
            lamps.append((tuple(where), (*(float(v) * strength for v in rgb), float(far))))

    def _effects(self, t):
        total = {"flash": 0.0, "glitch": 0.0, "invert": 0.0, "shake": 0.0, "sky_flash": 0.0,
                 "sky_at": (0.0, 0.5, -0.8), "waves": []}
        for th in self.things:
            if self._awake(th, t):
                for k, v in th.effects(t - th.start).items():
                    if k == "waves":
                        total[k] += v
                    else:
                        total[k] = v if k == "sky_at" else max(total[k], float(v))
        return total

    @staticmethod
    def _screen(f, effects):
        """Effects that happen to the letters themselves."""
        for k in ("flash", "glitch", "invert"):
            f.finish[k] = effects[k]
        f.finish["waves"] = []
        for place, radius, strength in effects["waves"]:
            q = f.vp @ np.array([*place, 1.0])
            if q[3] > 0.1:
                f.finish["waves"].append((q[0] / q[3], q[1] / q[3], radius, strength))

    def _sky_values(self, effects):
        s = self._sky
        moon, at = np.asarray(s["moon_at"], "f8"), np.asarray(effects["sky_at"], "f8")
        return {"u_top": color(s["top"]), "u_low": color(s["low"]), "u_cloudcol": color(s["cloud"]),
                "u_shadecol": color(s["shade"]), "u_moondir": moon / np.linalg.norm(moon),
                "u_mooncol": color(s["moon_color"]), "u_flash": effects["sky_flash"],
                "u_flashdir": at / np.linalg.norm(at),
                **{f"u_{k}": float(s[k]) for k in ("stars", "clouds", "moon", "scale", "aurora", "drift")}}
