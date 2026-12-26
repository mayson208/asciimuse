"""Real 3D forms for bodies, made of bones with flesh around them.

A form is a list of parts: bones (round, thick at one end and thinner at the other) and balls. Parts in one group melt into
each other like clay. Groups only touch, so a crease stays between two fingers, unless a group grows out of the first one,
like fingers out of a palm. relief() looks at a form from the front and
tells for every place how deep it lies, which way the skin faces there, and how closed in it is. A script paints from that.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

F = np.float32


@dataclass
class Form:
    groups: list = field(default_factory=list)        # each: (name, how softly it melts, bones, balls, how softly it grows out of the first group)

    def group(self, name, soft=.05, bones=(), balls=(), grows=0.0):
        """bones: (from, to, thickness there, thickness here). balls: (middle, size), where size has three numbers."""
        self.groups.append((name, soft, [tuple(np.asarray(v, F) for v in b) for b in bones], [tuple(np.asarray(v, F) for v in b) for b in balls], grows))
        return self

    def turned(self, *turns):
        """The same form, turned. turns: (axis 0 to 2, angle), done in this order. Balls keep their own directions."""
        m = np.eye(3)
        for axis, angle in turns:
            i, j = (axis + 1) % 3, (axis + 2) % 3
            r = np.eye(3)
            r[i, i] = r[j, j] = np.cos(angle)
            r[i, j], r[j, i] = -np.sin(angle), np.sin(angle)
            m = r @ m
        m = m.astype(F)
        new = Form()
        for name, soft, bones, balls, grows in self.groups:
            new.groups.append((name, soft, [(m @ a, m @ b, r0, r1) for a, b, r0, r1 in bones], [(m @ c, s) for c, s in balls], grows))
        return new

    def distance(self, p):
        """How far each place is from the skin (below 0 is inside), and which group is nearest."""
        best, who = np.full(len(p), 9, F), np.zeros(len(p), int)
        first = None
        for g, (_, soft, bones, balls, grows) in enumerate(self.groups):
            d = None
            for a, b, r0, r1 in bones:
                pa, ba = p - a, b - a
                u = np.clip(pa @ ba / (ba @ ba), 0, 1)
                one = np.sqrt(((pa - u[:, None] * ba) ** 2).sum(1)) - (r0 + (r1 - r0) * u)
                d = one if d is None else melt(d, one, soft)
            for c, s in balls:
                q = p - c
                k0, k1 = np.sqrt(((q / s) ** 2).sum(1)), np.sqrt(((q / (s * s)) ** 2).sum(1))
                one = k0 * (k0 - 1) / np.maximum(k1, 1e-6)
                d = one if d is None else melt(d, one, soft)
            near = d < best
            if first is None:
                first = d
            elif grows:
                d = melt(d, first, grows)
            best, who = np.minimum(best, d), np.where(near, g, who)
        return best, who


def together(make, count):
    """make(0), make(1) and so on, worked out at the same time. For the poses of one form."""
    with ThreadPoolExecutor() as many:
        return list(many.map(make, range(count)))


def melt(a, b, k):
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.minimum(a, b) - h * h * k * .25


@dataclass
class Relief:
    """What relief() found, as pictures. at(x, y) reads them for any place."""
    x0: float
    y0: float
    step: float
    hit: np.ndarray
    depth: np.ndarray
    facing: np.ndarray
    open: np.ndarray              # 1 in the open, 0 deep in a crease
    edge: np.ndarray              # 1 where something else begins right behind
    who: np.ndarray

    def border(self, gap):
        """Places along the outside, gap apart, and the direction the line runs there."""
        inner = self.hit.copy()
        for axis in (0, 1):
            for by in (1, -1):
                inner &= np.roll(self.hit, by, axis)
        j, i = np.nonzero(self.hit & ~inner)
        x, y = self.x0 + i * self.step, self.y0 + j * self.step
        _, first = np.unique(np.floor(x / gap) * 100003 + np.floor(y / gap), return_index=True)
        n = self.facing[j[first], i[first]]
        return x[first], y[first], np.column_stack([-n[:, 1], n[:, 0]])

    def shrunk(self, by):
        """Where the form is, without its outermost edge of this width."""
        inner = self.hit.copy()
        for _ in range(max(round(by / self.step), 0)):
            inner = inner & np.roll(inner, 1, 0) & np.roll(inner, -1, 0) & np.roll(inner, 1, 1) & np.roll(inner, -1, 1)
        return inner

    def at(self, x, y, *names):
        h, w = self.hit.shape
        i = np.clip(np.rint((np.asarray(x) - self.x0) / self.step), 0, w - 1).astype(int)
        j = np.clip(np.rint((np.asarray(y) - self.y0) / self.step), 0, h - 1).astype(int)
        return tuple(getattr(self, n)[j, i] for n in names)


def relief(form, box, step):
    """Look at a form along the third direction. box is (left, bottom, right, top)."""
    x, y = np.meshgrid(np.arange(box[0], box[2], step, F), np.arange(box[1], box[3], step, F))
    shape = x.shape
    ends = [v for _, _, bones, balls, _ in form.groups for v in (*(a[2] + r for a, _, r, _ in bones), *(b[2] + r for _, b, _, r in bones),
                                                              *(c[2] + s.max() for c, s in balls))]
    top = float(max(ends)) + step
    low = float(min(v for _, _, bones, balls, _ in form.groups for v in (*(a[2] - r for a, _, r, _ in bones), *(b[2] - r for _, b, _, r in bones),
                                                                         *(c[2] - s.max() for c, s in balls)))) - step
    p = np.column_stack([x.ravel(), y.ravel(), np.full(x.size, top, F)])
    alive, hit, who = np.arange(len(p)), np.zeros(len(p), bool), np.zeros(len(p), int)
    for _ in range(70):
        d, g = form.distance(p[alive])
        there = d < step * .15
        hit[alive[there]], who[alive[there]] = True, g[there]
        p[alive, 2] -= np.where(there, 0, d * .9)
        alive = alive[~there & (p[alive, 2] > low)]
        if not len(alive):
            break
    q, e = p[hit], step
    n = np.column_stack([form.distance(q + e * np.eye(3, dtype=F)[i])[0] - form.distance(q - e * np.eye(3, dtype=F)[i])[0] for i in range(3)])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    size = max(box[2] - box[0], box[3] - box[1])
    closed = sum(np.clip(h - form.distance(q + n * h)[0], 0, h) / h * w for h, w in ((size * .02, .45), (size * .045, .35), (size * .09, .20)))

    def picture(values, empty):
        full = np.full((len(p), *values.shape[1:]), empty, values.dtype)
        full[hit] = values
        return full.reshape(*shape, *values.shape[1:])
    depth = picture(q[:, 2], low)
    behind = np.zeros(shape, F)
    for a, b in ((0, 1), (0, -1), (1, 1), (1, -1)):
        behind = np.maximum(behind, depth - np.roll(depth, b, a))
    behind, who = np.clip(behind / (step * 9), 0, 1), picture(who[hit], -1)
    for a, b in ((0, 1), (1, 1)):                                             # and a line where two fingers lie against each other
        other = np.roll(who, b, a)
        behind = np.maximum(behind, (who > 0) & (other > 0) & (who != other))
    behind = np.maximum.reduce([behind, *(np.roll(behind, b, a) * .8 for a, b in ((0, 1), (0, -1), (1, 1), (1, -1)))])
    return Relief(box[0], box[1], step, hit.reshape(shape), depth, picture(n.astype(F), 0), 1 - picture(closed.astype(F), 0),
                  (behind * hit.reshape(shape)).astype(F), who)


# ---------------------------------------------------------------------------------------------------------------
# The hand. One unit is the distance from the wrist to the middle knuckle.
# ---------------------------------------------------------------------------------------------------------------
FINGERS = {  # knuckle, the lengths of its three bones, thickness from knuckle to tip, spread to the side
    "index": ((.96, .33, .02), (.50, .30, .23), (.108, .090, .079, .060), .03),
    "middle": ((1.00, .11, .06), (.54, .34, .24), (.112, .094, .082, .062), .00),
    "ring": ((.94, -.11, .04), (.49, .32, .24), (.106, .089, .078, .060), -.03),
    "little": ((.84, -.31, -.03), (.38, .22, .21), (.092, .076, .066, .050), -.07),
}


def hand(bends, thumb=((.54, .47, -.20), (.86, .52, -.27), (1.10, .47, -.27))):
    """A right hand from the back: x runs to the fingers, y to the thumb, z to you.

    bends: for each finger how far its three joints are bent, in degrees. 0 is straight, a fist is about 85, 100, 65.
    """
    form, palm = Form(), []
    for name, (knuckle, _, thick, _) in FINGERS.items():
        palm.append(((.10, knuckle[1] * .52, -.02), knuckle, .150, thick[0] * .95))
    root = (.16, .19, -.10)
    form.group("palm", .16, bones=[*palm, ((-.55, 0, -.02), (.12, 0, -.02), .215, .215), (root, thumb[0], .15, .125)],
               balls=[((.55, -.10, -.13), (.44, .34, .13)), ((.40, .30, -.18), (.30, .19, .15))])
    joints = {"thumb": [np.array(v, float) for v in thumb]}
    for name, (knuckle, long, thick, spread) in FINGERS.items():
        a, at, bones = 0.0, np.array(knuckle, float), []
        joints[name] = [at.copy()]
        for bone, bend, r0, r1 in zip(long, bends[name], thick, thick[1:], strict=False):
            a += np.radians(bend)
            to = at + bone * np.array([np.cos(a) * np.cos(spread), np.cos(a) * np.sin(spread), -np.sin(a)])
            bones.append((at.copy(), to, r0, r1))
            at = to
            joints[name].append(at.copy())
        form.group(name, .035, bones=bones, grows=.07)
    form.group("thumb", .05, bones=[(thumb[0], thumb[1], .118, .100), (thumb[1], thumb[2], .102, .070)], grows=.08)
    return form, joints
