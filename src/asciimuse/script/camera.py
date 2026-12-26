"""The camera. Every move is written down, and worked out again for any second."""
import numpy as np

from ..engine.geo import ease, noise


class Camera:
    """Starts 6 away at eye height, looking at a subject 2 tall."""

    def __init__(self):
        self.eye, self.target, self.zoom = np.array([0, 1.5, 6.0]), np.array([0, 1.0, 0]), 40.0
        self.moves = []
        self.holds = []
        self.scene = None

    def _span(self, start, end):
        return start, self.scene.seconds if end is None else end

    def place(self, at=None, look=None, zoom=None):
        """Where the camera begins. zoom is the angle it sees: smaller is closer."""
        if at is not None:
            self.eye = np.array(at, float)
        if look is not None:
            self.target = np.array(look, float)
        if zoom is not None:
            self.zoom = float(zoom)
        return self

    def orbit(self, degrees=40, start=0.0, end=None, closer=0.0, rise=0.0):
        """Circle around the subject."""
        a, b = self._span(start, end)
        self.moves.append(("orbit", a, b, degrees, closer, rise))
        return self

    def push(self, closer=1.5, start=0.0, end=None):
        """Move towards the subject. Below zero moves away."""
        a, b = self._span(start, end)
        self.moves.append(("orbit", a, b, 0.0, closer, 0.0))
        return self

    def travel(self, to, look=None, start=0.0, end=None):
        """Fly to a place, and turn to look at another."""
        a, b = self._span(start, end)
        self.moves.append(("travel", a, b, np.array(to, float), None if look is None else np.array(look, float)))
        return self

    def whip(self, degrees=60, at=0.0, seconds=0.3):
        """A very fast turn."""
        self.moves.append(("orbit", at, at + seconds, degrees, 0.0, 0.0))
        return self

    def cut(self, at, to=None, look=None, zoom=None):
        """Jump to another view at this second."""
        self.moves.append(("cut", at, at, to, look, zoom))
        return self

    def shake(self, at=0.0, strength=0.3, seconds=0.6):
        """A hit you can feel."""
        self.moves.append(("shake", at, at + seconds, strength))
        return self

    def float(self, amount=0.05):
        """A slow drift, as if held by hand."""
        self.moves.append(("float", 0.0, 1.0, amount))
        return self

    def hold(self, start, end):
        """Freeze every move, and carry on from there."""
        self.holds.append((start, end))
        return self

    def _smooth(self, t, a, b):
        x = np.clip((t - a) / max(b - a, 1e-6), 0, 1)
        # A move that lasts the whole piece starts already moving and never quite stops.
        return x * 0.6 + ease(x) * 0.4 if b - a > 3 else ease(x)

    def view(self, t):
        """(eye, target, zoom, roll) at second t."""
        now = t
        for a, b in sorted(self.holds):
            now -= min(max(t - a, 0), b - a)
        eye, target, zoom, roll = self.eye.copy(), self.target.copy(), self.zoom, 0.0
        extra = np.zeros(3)
        for kind, a, b, *v in sorted(self.moves, key=lambda m: m[1]):
            if kind == "shake":
                if a <= t < b:
                    k = v[0] * (1 - (t - a) / (b - a)) ** 2
                    extra += k * 0.5 * np.array([noise(t * 27, i, 5) for i in range(3)], "f8")
                    roll += k * 5 * noise(t * 23, 9, 5).item()
                continue
            if kind == "float":
                extra += v[0] * np.array([noise(t * 0.5, i, 8) for i in range(3)], "f8")
                continue
            if now < a:
                continue
            k = self._smooth(now, a, b)
            if self.scene.live and a == 0 and b == self.scene.seconds and kind in ("orbit", "travel"):
                # Ease through both turnarounds without reversing the objects or weather.
                k = .5 - .5 * np.cos(np.pi * now / b)
            if kind == "cut":
                eye = eye if v[0] is None else np.array(v[0], "f8")
                target = target if v[1] is None else np.array(v[1], "f8")
                zoom = zoom if v[2] is None else v[2]
            elif kind == "travel":
                eye = eye + (v[0] - eye) * k
                if v[1] is not None:
                    target = target + (v[1] - target) * k
            else:
                degrees, closer, rise = v
                d = eye - target
                r, ang = np.hypot(d[0], d[2]), np.arctan2(d[0], d[2]) + np.radians(degrees) * k
                flat = np.array([np.sin(ang) * r, d[1], np.cos(ang) * r])
                n = np.linalg.norm(flat)
                flat *= max(n - closer * k, 0.4) / max(n, 1e-6)
                eye = target + flat + np.array([0, rise * k, 0])
        return eye + extra, target + extra * 0.6, zoom, roll
