"""An eye close up, between petals. The skin, the ball and the petals are painted in eye_paint.py; the lashes are hairs."""
from typing import ClassVar

import numpy as np

from ..engine import geo as g
from ..engine.geo import ease, ease_out, noise
from ..script.thing import Mistake, Thing, closest
from .eye_paint import CREASE, EYE, LID_LOW, LID_TOP, curve

EYES = {"dark": (.017, .0085, .0068), "brown": (.115, .046, .018), "hazel": (.115, .075, .026), "green": (.052, .090, .045),
        "blue": (.045, .085, .150), "grey": (.095, .105, .115)}
SKINS = {"porcelain": (.74, .47, .38), "fair": (.66, .37, .27), "light": (.44, .215, .145), "tan": (.46, .215, .130),
         "brown": (.29, .125, .068), "deep": (.13, .052, .030)}


def place(x, y, z=0.0):
    """From the sheet the eye is traced on (1120 x 1400, y down) to the scene."""
    return np.stack(np.broadcast_arrays((np.asarray(x) - 560) / 560, (700 - np.asarray(y)) / 560, z), -1).astype("f4")


class Eye(Thing):
    """A human eye as a camera sees it from very near. Petals open to show it.

    It is 2 wide and 2.5 tall, the shape of shape="portrait". It looks at the mouse with scene.mouse.follow(eye).
    """
    options: ClassVar[dict] = {"color": "dark", "skin": "light", "petals": "#c4121c", "lashes": 1.0, "open": 1.0,
                               "blink": (4.6, 8.3)}
    common: ClassVar[dict] = {**Thing.common, "over": 3.0}
    own_birth = True
    shadow = False
    outline = 0.0
    shine = .10
    edge = 0.0
    paint = EYE

    def ready(self):
        for name, choices in (("color", EYES), ("skin", SKINS)):
            if getattr(self, name) not in choices:
                raise Mistake(f"Eye has no {name} '{getattr(self, name)}'.{closest(str(getattr(self, name)), list(choices))}"
                              f" Choose from: {', '.join(choices)}.")
        self.card = g.Geo.make([[-1.4, -1.6, 0], [1.4, -1.6, 0], [1.4, 1.6, 0], [-1.4, 1.6, 0]], np.tile([0, 0, 1], (4, 1)),
                               (1, 1, 1), [0, 1, 2, 0, 2, 3])
        self.hairs = self._plan(self.rng)

    def pose(self, t):
        return "card"

    def shape(self, t):
        return self.card

    # --- lashes ------------------------------------------------------------------------------------
    def _plan(self, rng):
        """Where each lash starts, how it leans, bends and how long it is. They cross and gather in loose bunches."""
        rows = []
        for middle, many, wide, lean, long in (
                (30, 13, 48, -.95, 150), (120, 12, 40, -.62, 165), (185, 10, 28, -.40, 170), (236, 17, 24, -.05, 178),
                (292, 11, 26, -.34, 165), (345, 5, 26, .08, 90), (402, 11, 30, .52, 150), (455, 12, 30, .55, 160),
                (505, 11, 28, .62, 150), (556, 9, 26, .80, 150), (604, 8, 24, 1.0, 135), (648, 6, 22, 1.25, 110)):
            n = max(int(many * self.lashes), 0)
            x = middle + rng.normal(0, .55, n) * wide
            rows.append(np.column_stack([x, lean + rng.normal(0, .34, n) + (middle - x) * .012, long * rng.uniform(.55, 1.25, n),
                                         rng.uniform(-.25, 1.15, n), rng.uniform(1.0, 2.7, n), rng.normal(0, 4, n)]))
        top = np.concatenate(rows)
        n = int(46 * self.lashes)
        x = np.sort(rng.uniform(60, 760, n))
        low = np.column_stack([x, (x - 300) / 300 + rng.normal(0, .30, n), rng.uniform(50, 175, n), rng.uniform(.3, 1.6, n),
                               rng.uniform(.6, 1.1, n), rng.uniform(4, 13, n)])
        n = int(26 * self.lashes)                                           # the fine ones in the inner corner
        x = rng.uniform(600, 690, n)
        corner = np.column_stack([x, rng.normal(1.75, .30, n), rng.uniform(70, 230, n), rng.uniform(-.5, .5, n),
                                  rng.uniform(.7, 1.4, n), rng.normal(0, 5, n)])
        return top, low, corner

    def _lashes(self, k):
        top, low, corner = self.hairs
        u = np.linspace(0, 1, 15)
        parts = []

        def hair(x, y, angle, bend, long, thick, z, rgb):
            """angle 0 points up, positive to the right. bend is how much it turns on the way."""
            a = angle[:, None] + bend[:, None] * (u ** 1.3)
            step = long[:, None] / (len(u) - 1)
            px = x[:, None] + (np.cumsum(np.sin(a), 1) - np.sin(a[:, :1])) * step
            py = y[:, None] - (np.cumsum(np.cos(a), 1) - np.cos(a[:, :1])) * step
            r = thick[:, None] * (1 - .86 * u ** 1.5) / 560
            parts.append(g.tubes(place(px, py, z + .10 * np.sin(u * 2.2)), r, rgb, 5))
        shut = 1 - k
        ink = np.array([.0035, .0028, .0030])
        x, lean, long, bend, thick, off = top.T
        y0, y1 = curve(LID_TOP, x), curve(LID_LOW, x) - 4
        y = y0 * k + y1 * shut
        # They start out along the lid, then curl up. A closed lid points them down.
        away = np.where(lean < .1, -1.0, 1.0)
        start = lean + away * .62
        hair(x, y - 3 + off * .4, start + away * shut * .9, -away * bend * (1.05 * k - .5 * shut), long * (.8 + .2 * k), thick * 1.25, .01,
             ink)
        x, lean, long, bend, thick, off = low.T
        hair(x, curve(LID_LOW, x) + off, np.pi - lean * .8, -np.sign(lean) * .55 * bend, long, thick * .9, .004, ink * 4)
        x, lean, long, bend, thick, off = corner.T
        y = curve(LID_TOP, x) * k + (curve(LID_LOW, x) - 4) * shut
        hair(x, y + off, lean, bend, long, thick, .006, ink * 2.5)
        # A few hairs of the lid itself, fine as down.
        x = np.linspace(690, 1010, int(30 * self.lashes))
        wob = np.sin(x * 91.7)
        hair(x, curve(CREASE, x) * .45 + curve(LID_TOP, x) * .55 + wob * 22, 1.95 + wob * .25, wob * .4, 46 + 22 * wob, np.full(len(x), .42), .004,
             ink * 5)
        return g.Geo.join(parts)

    def extras(self, t):
        k = self._lift(t)[0]
        # The petals lie over the lashes while they are closed.
        if self.petals and self._bloom(t) < .42:
            return []
        return [("lashes", round(k, 3), lambda: self._lashes(k))]

    # --- time ----------------------------------------------------------------------------------------
    def _bloom(self, t):
        return 1.0 if self.birth == "none" else float(ease_out(np.clip(t / max(self.over, .1), 0, 1), 2))

    def _gaze(self, t):
        if self.following:
            aim = np.clip(self.pointer, -1, 1) * [.55, -.35]
        else:
            aim = np.array([.40 * noise(t * .45, 1, 3).item(), .22 * noise(t * .45, 5, 3).item()])
        return aim + .016 * np.array([noise(np.floor(t * 2.7), i, 9).item() for i in (1, 2)])     # tiny jumps

    def _lift(self, t):
        """(how open the eye is, where it looks)."""
        k, gaze = 1.0, self._gaze(t)
        if self.birth != "none":
            x = (t - self.over * .42) / max(self.over * .62, .1)
            k = float(np.interp(x, [0, .3, .45, .58, .8, 1], [0, .22, .10, .45, .9, 1]))
        for b in self.blink:
            d = t + self.start - b
            if -.10 < d < .34:
                k *= 1 - float(ease((d + .10) / .10) if d < 0 else 1 - ease(d / .34))
        return k * self.open, gaze

    def values(self, t):
        k, gaze = self._lift(t)
        return {"u_lift": k, "u_gaze": gaze, "u_pupil": .33 + .02 * float(np.sin(t * 1.1)), "u_bloom": self._bloom(t),
                "u_petals": 1.0 if self.petals else 0.0, "u_petal": self.rgb(self.petals or "red"), "u_skin": SKINS[self.skin],
                "u_iris": EYES[self.color]}
