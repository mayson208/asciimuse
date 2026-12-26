"""Shapes as plain NumPy arrays: points, directions, colours and triangles."""
from dataclasses import dataclass

import numpy as np

F = "f4"


def ease(x):
    """Smooth start and stop, 0 to 1."""
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def ease_out(x, power=3):
    return 1 - (1 - np.clip(x, 0, 1)) ** power


def pop(x, over=1.7):
    """0 to 1 with a small overshoot, like something springing into place."""
    x = np.clip(x, 0, 1) - 1
    return 1 + (over + 1) * x ** 3 + over * x ** 2


def between(t, a, b):
    """How far t is from a to b, 0 to 1."""
    return np.clip((np.asarray(t, F) - a) / np.maximum(np.asarray(b, F) - a, 1e-6), 0, 1)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


@dataclass
class Geo:
    """fx holds three values per point: glow, sway in the wind, and a random phase."""
    pos: np.ndarray
    nrm: np.ndarray
    col: np.ndarray
    fx: np.ndarray
    idx: np.ndarray

    @staticmethod
    def make(pos, nrm, col, idx, glow=0.0, sway=0.0, phase=0.0):
        pos = np.asarray(pos, F).reshape(-1, 3)
        n = len(pos)
        fx = np.empty((n, 3), F)
        for i, v in enumerate((glow, sway, phase)):
            fx[:, i] = np.asarray(v, F).reshape(-1) if np.ndim(v) else v
        col = np.asarray(col, F)
        col = np.broadcast_to(col, (n, 3)) if col.ndim == 1 else col.reshape(-1, 3)
        return Geo(pos, np.asarray(nrm, F).reshape(-1, 3), col, fx, np.asarray(idx, "u4").reshape(-1))

    @staticmethod
    def join(parts):
        parts = [p for p in parts if p is not None and len(p.idx)]
        if not parts:
            z = np.zeros((0, 3), F)
            return Geo(z, z, z, z, np.zeros(0, "u4"))
        off = np.cumsum([0] + [len(p.pos) for p in parts[:-1]])
        return Geo(*(np.concatenate([getattr(p, k) for p in parts]) for k in ("pos", "nrm", "col", "fx")),
                   np.concatenate([p.idx + o for p, o in zip(parts, off)]).astype("u4"))

    def packed(self):
        a = np.empty((len(self.pos), 12), F)
        a[:, :3], a[:, 3:6], a[:, 6:9], a[:, 9:] = self.pos, self.nrm, self.col, self.fx
        return a

    # Every change returns a new shape, so they can be chained.
    def move(self, x=0, y=0, z=0):
        return Geo(self.pos + np.array([x, y, z], F), self.nrm, self.col, self.fx, self.idx)

    def scale(self, x, y=None, z=None):
        s = np.array([x, x if y is None else y, x if z is None else z], F)
        return Geo(self.pos * s, unit(self.nrm / np.where(s == 0, 1, s)), self.col, self.fx, self.idx)

    def turn(self, x=0, y=0, z=0):
        """Degrees around each axis."""
        m = rotation(x, y, z)
        return Geo(self.pos @ m.T, self.nrm @ m.T, self.col, self.fx, self.idx)

    def paint(self, rgb, glow=None):
        fx = self.fx.copy()
        if glow is not None:
            fx[:, 0] = glow
        return Geo(self.pos, self.nrm, np.broadcast_to(np.asarray(rgb, F), self.pos.shape), fx, self.idx)


def rotation(x=0, y=0, z=0):
    a, b, c = np.radians([x, y, z])
    rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return (ry @ rx @ rz).astype(F)


_grid_cache = {}


def grid_index(b, nu, nv):
    key = (b, nu, nv)
    if key not in _grid_cache:
        i = np.arange(nu - 1)[:, None] * nv + np.arange(nv - 1)
        quad = np.stack([i, i + nv, i + 1, i + 1, i + nv, i + nv + 1], -1).reshape(-1)
        _grid_cache[key] = (quad + (np.arange(b) * nu * nv)[:, None]).astype("u4").reshape(-1)
        if len(_grid_cache) > 200:
            _grid_cache.pop(next(iter(_grid_cache)))
    return _grid_cache[key]


def surface(p, col, glow=0.0, sway=0.0, phase=0.0):
    """Skin over grids of points. p is (nu, nv, 3), or (many, nu, nv, 3) for many sheets at once."""
    p = np.asarray(p, F)
    if p.ndim == 3:
        p = p[None]
    b, nu, nv, _ = p.shape
    du, dv = np.empty_like(p), np.empty_like(p)
    du[:, 1:-1], du[:, 0], du[:, -1] = p[:, 2:] - p[:, :-2], p[:, 1] - p[:, 0], p[:, -1] - p[:, -2]
    dv[:, :, 1:-1] = p[:, :, 2:] - p[:, :, :-2]
    dv[:, :, 0], dv[:, :, -1] = p[:, :, 1] - p[:, :, 0], p[:, :, -1] - p[:, :, -2]
    n = np.stack([du[..., 1] * dv[..., 2] - du[..., 2] * dv[..., 1],
                  du[..., 2] * dv[..., 0] - du[..., 0] * dv[..., 2],
                  du[..., 0] * dv[..., 1] - du[..., 1] * dv[..., 0]], -1)
    n /= np.sqrt((n * n).sum(-1, keepdims=True)) + 1e-12

    def spread(v):
        return np.broadcast_to(v, (b, nu, nv)) if np.ndim(v) else v
    col = np.asarray(col, F)
    if col.ndim > 1:
        col = np.broadcast_to(col, p.shape)
    return Geo.make(p, n, col, grid_index(b, nu, nv), spread(glow), spread(sway), spread(phase))


def tubes(paths, radius, col, sides=7, **fx):
    """Round tubes along many paths at once. paths is (many, n, 3), radius is (many, n)."""
    p = np.asarray(paths, F)
    if p.ndim == 2:
        p = p[None]
    b, n, _ = p.shape
    r = np.broadcast_to(np.asarray(radius, F), (b, n))
    tan = unit(np.gradient(p, axis=1))
    ref = np.where(np.abs(tan[..., 1:2]) > 0.95, np.array([1, 0, 0], F), np.array([0, 1, 0], F))
    side = unit(np.cross(tan, ref))
    up = np.cross(side, tan)
    a = np.linspace(0, 2 * np.pi, sides + 1, dtype=F)[None, :, None, None]
    ring = np.cos(a) * side[:, None] + np.sin(a) * up[:, None]
    pts = p[:, None] + ring * r[:, None, :, None]
    col = np.asarray(col, F)
    col = np.broadcast_to(col, pts.shape) if col.ndim == 1 else np.broadcast_to(
        col.reshape(b, 1, -1, 3), pts.shape)
    fx = {k: (np.broadcast_to(np.asarray(v, F).reshape(b, 1, -1), (b, sides + 1, n)) if np.ndim(v) else v)
          for k, v in fx.items()}
    g = surface(pts, col, **fx)
    g.nrm = np.broadcast_to(ring, pts.shape).reshape(-1, 3).astype(F)
    return g


def formula(f, u=(0, 2 * np.pi), v=(0, 2 * np.pi), detail=48, col=(1, 1, 1), **fx):
    """A surface from a formula: f(u, v) returns x, y, z."""
    uu, vv = np.meshgrid(np.linspace(*u, detail, dtype=F), np.linspace(*v, detail, dtype=F), indexing="ij")
    x, y, z = (np.broadcast_to(np.asarray(k, F), uu.shape) for k in f(uu, vv))
    return surface(np.stack([x, y, z], -1), col, **fx)


def sphere(col=(1, 1, 1), detail=20, **fx):
    def f(u, v):
        return np.sin(v) * np.sin(u), -np.cos(v), np.sin(v) * np.cos(u)
    g = formula(f, (0, 2 * np.pi), (0, np.pi), detail, col, **fx)
    g.nrm = g.pos.copy()
    return g


def torus(col=(1, 1, 1), thick=0.4, detail=40, **fx):
    def f(u, v):
        r = 1 + thick * np.cos(v)
        return r * np.cos(u), thick * np.sin(v), r * np.sin(u)
    return formula(f, col=col, detail=detail, **fx)


_BOX_N = np.array([[0, 0, 1], [0, 0, -1], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], F)
_BOX_U = np.array([[1, 0, 0], [-1, 0, 0], [0, 0, -1], [0, 0, 1], [1, 0, 0], [1, 0, 0]], F)


def boxes(center, size, col=(1, 1, 1), turn=0.0, **fx):
    """Many boxes at once. size is width, height, depth. turn is degrees around the upright axis."""
    c = np.atleast_2d(np.asarray(center, F))
    b = len(c)
    s = np.broadcast_to(np.asarray(size, F), (b, 3)) / 2
    vv = np.cross(_BOX_N, _BOX_U)
    corners = np.stack([_BOX_N - _BOX_U - vv, _BOX_N + _BOX_U - vv, _BOX_N + _BOX_U + vv, _BOX_N - _BOX_U + vv], 1)
    p = corners[None] * s[:, None, None]
    n = np.broadcast_to(_BOX_N[None, :, None], p.shape)
    a = np.radians(np.broadcast_to(np.asarray(turn, F), (b,)))[:, None, None]

    def spin(q):
        return np.stack([q[..., 0] * np.cos(a) + q[..., 2] * np.sin(a), q[..., 1],
                         -q[..., 0] * np.sin(a) + q[..., 2] * np.cos(a)], -1)
    p = spin(p) + c[:, None, None]
    col = np.asarray(col, F)
    col = np.broadcast_to(col if col.ndim == 1 else col[:, None, None], p.shape)
    idx = (np.arange(b * 6)[:, None] * 4 + np.array([0, 1, 2, 0, 2, 3])).reshape(-1)
    fx = {k: np.broadcast_to(np.asarray(v, F)[:, None, None], p.shape[:-1]) if np.ndim(v) else v
          for k, v in fx.items()}
    return Geo.make(p, spin(n), col, idx, **fx)


def lathe(profile, col=(1, 1, 1), sides=24, **fx):
    """Spin an outline of (radius, height) pairs around the upright axis."""
    pr = np.asarray(profile, F)
    a = np.linspace(0, 2 * np.pi, sides + 1, dtype=F)[:, None]
    p = np.stack([pr[None, :, 0] * np.sin(a), np.broadcast_to(pr[None, :, 1], (sides + 1, len(pr))),
                  pr[None, :, 0] * np.cos(a)], -1)
    return surface(p, col, **fx)


def cone(col=(1, 1, 1), sides=16, **fx):
    return lathe([(1, 0), (0.5, 0.5), (0.001, 1)], col, sides, **fx)


def prism(points, depth, col=(1, 1, 1), **fx):
    """A flat convex outline of (x, y) points, given thickness."""
    p = np.asarray(points, F)
    n, parts = len(p), []
    for z, d in ((depth / 2, 1), (-depth / 2, -1)):
        q = np.column_stack([p, np.full(n, z, F)])
        idx = np.array([[0, i, i + 1] for i in range(1, n - 1)])
        parts.append(Geo.make(q, np.tile([0, 0, d], (n, 1)), col, idx, **fx))
    for i in range(n):
        a, b = p[i], p[(i + 1) % n]
        e = b - a
        nn = unit(np.array([e[1], -e[0], 0], F))
        q = [[*a, -depth / 2], [*b, -depth / 2], [*b, depth / 2], [*a, depth / 2]]
        parts.append(Geo.make(q, np.tile(nn, (4, 1)), col, [0, 1, 2, 0, 2, 3], **fx))
    return Geo.join(parts)


def copies(geo, at, size=1.0, turn=0.0, tint=None, **fx):
    """Put many copies of one shape around. turn is degrees around the upright axis."""
    at = np.atleast_2d(np.asarray(at, F))
    b, n = len(at), len(geo.pos)
    s = np.asarray(size, F)
    s = np.broadcast_to(s[:, None] if s.ndim == 1 else s, (b, 3))[:, None]
    a = np.radians(np.broadcast_to(np.asarray(turn, F), (b,)))[:, None]

    def spin(q):
        return np.stack([q[..., 0] * np.cos(a) + q[..., 2] * np.sin(a), np.broadcast_to(q[..., 1], (b, n)),
                         -q[..., 0] * np.sin(a) + q[..., 2] * np.cos(a)], -1)
    pos = spin(geo.pos[None] * s) + at[:, None]
    nrm = spin(np.broadcast_to(unit(geo.nrm[None] / np.maximum(s, 1e-6)), (b, n, 3)))
    col = np.broadcast_to(geo.col, (b, n, 3))
    if tint is not None:
        col = col * np.asarray(tint, F).reshape(-1, 1, 3)
    f = np.broadcast_to(geo.fx, (b, n, 3)).copy()
    for i, k in enumerate(("glow", "sway", "phase")):
        if k in fx:
            f[..., i] = np.asarray(fx[k], F).reshape(-1, 1)
    idx = (geo.idx[None] + (np.arange(b) * n)[:, None]).reshape(-1)
    return Geo(pos.reshape(-1, 3).astype(F), nrm.reshape(-1, 3).astype(F), col.reshape(-1, 3).astype(F),
               f.reshape(-1, 3), idx.astype("u4"))


def noise(x, y=0.0, seed=0):
    """Smooth random hills between -1 and 1."""
    x, y = np.broadcast_arrays(np.asarray(x, "f8"), np.asarray(y, "f8"))
    xi, yi = np.floor(x), np.floor(y)
    fx, fy = x - xi, y - yi
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)

    def h(a, b):
        v = np.sin(a * 127.1 + b * 311.7 + seed * 74.7) * 43758.5453
        return (v - np.floor(v)) * 2 - 1
    top = h(xi, yi) * (1 - fx) + h(xi + 1, yi) * fx
    low = h(xi, yi + 1) * (1 - fx) + h(xi + 1, yi + 1) * fx
    return (top * (1 - fy) + low * fy).astype(F)


@dataclass
class Dots:
    """Points of light. solid 0 adds light, 1 covers what is behind."""
    pos: np.ndarray
    size: np.ndarray
    col: np.ndarray
    solid: float = 0.0
    stretch: tuple = (0, 0, 0)

    def packed(self):
        n = len(self.pos)
        return np.concatenate([np.asarray(self.pos, F), np.broadcast_to(np.asarray(self.size, F).reshape(-1, 1), (n, 1)),
                               np.broadcast_to(np.asarray(self.col, F), (n, 3))], 1).astype(F)


@dataclass
class Loose:
    """Letters that may lie anywhere. way is the direction a letter reads in; (0, 0, 0) keeps it upright."""
    at: np.ndarray
    size: object = .02            # how wide a letter is
    col: object = (1, 1, 1)
    text: object = "*"            # one letter for each place, or a text that repeats
    way: object = (0, 0, 0)
    order: object = 0             # in a Stack: which layer lies in front, and which letters hide what is behind them
    stamps: object = False
    near: object = 0              # in a Stack: how much further back than the front a letter may lie and still be seen
    give: object = 1.0            # in a Stack: how much the hand moves it. 0 is a rock, 1 a petal

    def packed(self):
        n = len(self.at)
        a = np.empty((n, 11), F)
        a[:, :6] = 0
        at, way = np.asarray(self.at), np.asarray(self.way)                   # flat scenes may leave out the third number
        a[:, :at.shape[-1]], a[:, 3:3 + way.shape[-1]], a[:, 6:9], a[:, 9] = at, way, self.col, self.size
        s = np.atleast_1d(self.text) if not isinstance(self.text, str) else np.frombuffer(self.text.encode("ascii"), "u1") - 32
        a[:, 10] = s if len(s) == n else s[np.arange(n) % len(s)]
        return a
