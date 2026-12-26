"""Runs the maths of a script on the graphics card.

A script writes ordinary Python with numpy: x + np.sin(t). When x comes from on_card(), nothing is worked out yet. We only
note what has to be done with it. At the end those notes become one small program for the graphics card, which does it for
all letters at the same time. The program is kept, so the next frame only sends the new numbers, such as the time.

Without a suitable card the same notes are worked out by numpy instead: slower, with the same picture.
"""
from functools import lru_cache
from itertools import count
from math import gcd
from operator import attrgetter
from time import perf_counter

import numpy as np

from ..script.touch import CLICKS, GUSTS, RING, spring
from .geo import Loose

GROUP = 128
OVER = 9000                   # letters with this order or higher lie over everything
REACH = 2.7                                      # so far from the middle letters can hide each other: the edge of a video twice as wide as high


BORN = count()


class Node:
    """One step: what to do (op) with what (args). t is the kind of number: f, i or b. w is 1, or 2 to 4 for a row of them."""
    __slots__ = ("args", "born", "mark", "n", "num", "op", "t", "w")

    def __init__(self, op, args, t, w, n):
        self.op = op
        self.args = args
        self.t = t
        self.w = w
        self.n = n
        self.mark = None
        self.born = next(BORN)                                                # a step is always younger than the steps it needs


def _arg(x):
    """Whatever a script puts into a sum, as a step or as a plain number."""
    kind = type(x)
    if kind is Lazy:
        return x.node
    if kind is float or kind is int:
        return x
    if kind is bool:
        return int(x)
    if isinstance(x, np.generic):
        return _arg(x.item())
    x = np.asarray(x)
    if x.size == 1:
        return _arg(x.item())
    if x.ndim == 1 and len(x) in (2, 3):
        return Node("vec", tuple(float(v) for v in x), "f", len(x), 0)
    return _leaf(x, False)


def _leaf(x, stays):
    if x.ndim > 2 or (x.ndim == 2 and not 1 <= x.shape[1] <= 4):
        raise ValueError(f"The graphics card takes one number, or up to 4, for each letter, not an array of shape {x.shape}.")
    t = "b" if x.dtype == bool else "i" if x.dtype.kind in "iu" else "f"
    return Node("stay" if stays else "send", (x,), t, 1 if x.ndim == 1 else x.shape[1], len(x))


def _size(args):
    n, w = 0, 1
    for a in args:
        if type(a) is Node:
            if a.n:
                if n and a.n != n:
                    raise ValueError(f"These belong to different letters: {n} of one and {a.n} of the other.")
                n = a.n
            w = max(w, a.w)
    return n, w


def _whole(a):
    return a.t != "f" if type(a) is Node else type(a) is int


def _do(op, *given):
    """Note one step. This runs thousands of times for each frame, so it is written to be quick."""
    args, n, w, whole, column = [], 0, 1, True, False
    for x in given:
        kind = type(x)
        a = x.node if kind is Lazy else x if kind is float or kind is int else _arg(x)
        args.append(a)
        if type(a) is Node:
            if a.n and a.n != n:
                if n:
                    raise ValueError(f"These belong to different letters: {n} of one and {a.n} of the other.")
                n = a.n
            w = max(w, a.w)
            if a.t == "f":
                whole = False
        elif type(a) is float:
            whole = False
    if n == 2 or n == 3:                                                      # three numbers: a colour, or one for each of three letters?
        mine = [x for x in given if type(x) is Lazy]
        column = any(x.column for x in mine)
        if w == n and not column and all(x.node.w == 1 for x in mine):
            args = [_leaf(np.array(a.args), False) if type(a) is Node and a.op == "vec" else a for a in args]
            w = 1
    if op in KEEPS:                                                           # whole numbers stay whole
        t = "i" if whole else "f"
    elif op in ASKS:
        t = "b"
    elif op == "where":
        t = "i" if _whole(args[1]) and _whole(args[2]) else "f"
    else:
        t = "f"
    return Lazy(Node(op, tuple(args), t, w, n), column)


def _two(op, turned=False):
    """The quick way for x + y and its like, which are most of all steps. Whatever is not plain goes to _do()."""
    keeps = op in ("add", "sub", "mul")

    def step(self, o):
        a, kind = self.node, type(o)
        n = a.n
        if n > 3:
            if kind is float:
                return Lazy(Node(op, (o, a) if turned else (a, o), "f", a.w, n))
            if kind is Lazy:
                b = o.node
                if b.n == n:
                    w, v = a.w, b.w
                    return Lazy(Node(op, (b, a) if turned else (a, b), "i" if keeps and a.t != "f" and b.t != "f" else "f", max(v, w), n))
        return _do(op, o, self) if turned else _do(op, self, o)
    return step


KEEPS = {"add", "sub", "mul", "max", "min", "mod", "neg", "abs", "clip"}
ASKS = {"lt", "le", "gt", "ge", "eq", "ne", "and", "or", "xor", "not"}
UFUNCS = {"add": "add", "subtract": "sub", "multiply": "mul", "divide": "div", "power": "pow", "remainder": "mod", "negative": "neg",
          "maximum": "max", "minimum": "min", "absolute": "abs", "sin": "sin", "cos": "cos", "exp": "exp", "floor": "floor", "rint": "rint",
          "sqrt": "sqrt", "tanh": "tanh", "sign": "sign", "hypot": "hypot", "arctan2": "atan", "arcsin": "asin", "less": "lt",
          "less_equal": "le", "greater": "gt", "greater_equal": "ge", "equal": "eq", "not_equal": "ne", "bitwise_and": "and",
          "bitwise_or": "or", "bitwise_xor": "xor", "logical_and": "and", "logical_or": "or", "invert": "not", "logical_not": "not"}


class Lazy:
    """Stands for one number, or a row of up to 4, for each letter. Use it like a numpy array."""
    __slots__ = ("column", "node")
    __hash__ = None

    def __init__(self, node, column=False):
        self.node, self.column = node, column                                 # column: made with x[:, None]

    def __len__(self):
        return self.node.n

    @property
    def shape(self):
        return (self.node.n,) if self.node.w == 1 else (self.node.n, self.node.w)

    __add__ = _two("add")
    __radd__ = _two("add", True)
    __sub__ = _two("sub")
    __rsub__ = _two("sub", True)
    __mul__ = _two("mul")
    __rmul__ = _two("mul", True)
    __truediv__ = _two("div")
    __rtruediv__ = _two("div", True)
    def __pow__(self, o): return _do("mul", self, self ** (o - 1)) if type(o) is int and 1 < o < 9 else self if o == 1 else _do("pow", self, o)
    def __rpow__(self, o): return _do("pow", o, self)
    def __mod__(self, o): return _do("mod", self, o)
    def __neg__(self): return _do("neg", self)
    def __abs__(self): return _do("abs", self)
    def __lt__(self, o): return _do("lt", self, o)
    def __le__(self, o): return _do("le", self, o)
    def __gt__(self, o): return _do("gt", self, o)
    def __ge__(self, o): return _do("ge", self, o)
    def __eq__(self, o): return _do("eq", self, o)
    def __ne__(self, o): return _do("ne", self, o)
    def __and__(self, o): return _do("and", self, o)
    def __or__(self, o): return _do("or", self, o)
    def __xor__(self, o): return _do("xor", self, o)
    def __invert__(self): return _do("not", self)

    def __bool__(self):
        raise TypeError("This is different for each letter, so 'if' cannot ask it. Use np.where(question, yes, no).")

    def __array__(self, dtype=None, copy=None):
        raise TypeError("These letters live on the graphics card. This numpy function does not work there.")

    def copy(self):
        return Lazy(self.node)

    def astype(self, kind):
        t = {"f": "f", "i": "i", "u": "i", "b": "b"}[np.dtype(kind).kind]
        n = self.node
        return self if n.t == t else Lazy(Node("cast", (n,), t, n.w, n.n))

    def max(self, axis=1):
        return Lazy(Node("most", (self.node,), self.node.t, 1, self.node.n))

    def __getitem__(self, key):
        """x[:, None], light[:, 0], and x[mask]. The last one leaves all letters: only what is put back is limited."""
        if type(key) is Lazy and key.node.t == "b":
            return Lazy(self.node)
        if type(key) is tuple and len(key) == 2 and (key[0] is Ellipsis or key[0] == slice(None)):
            if key[1] is None:
                return Lazy(self.node, True)
            if type(key[1]) is int:
                n = self.node
                return Lazy(Node("part", (n, key[1] % n.w), n.t, 1, n.n)) if n.w > 1 else self
        raise IndexError("On the graphics card, letters can be picked with a mask, like x[y > 0], and tables with look(table, number).")

    def __setitem__(self, mask, value):
        if type(mask) is not Lazy or mask.node.t != "b":
            raise IndexError("On the graphics card, only light[mask] = ... works.")
        old, value = self.node, _arg(value)
        w = max(old.w, value.w if type(value) is Node else 1)
        self.node = Node("where", (mask.node, value, old), "i" if _whole(old) and _whole(value) else "f", w, old.n)

    def __array_ufunc__(self, ufunc, method, *given, **more):
        name = ufunc.__name__
        if method == "__call__" and not more:
            if name in UFUNCS:
                return _do(UFUNCS[name], *given)
            if name == "modf":
                whole = _do("trunc", given[0])
                return given[0] - whole, whole
        raise TypeError(f"np.{name} does not work on the graphics card in this way.")

    def __array_function__(self, func, types, args, more):
        if func.__name__ not in FUNCTIONS:
            raise TypeError(f"np.{func.__name__} does not work on the graphics card.")
        return FUNCTIONS[func.__name__](*args, **more)


def _stack(parts):
    parts = [_arg(p) for p in parts]
    n, _ = _size(parts)
    return Lazy(Node("stack", tuple(parts), "f", sum(p.w if type(p) is Node else 1 for p in parts), n))


def _like(value):
    return lambda x, *a, dtype=None: Lazy(Node("same", (_arg(a[0] if a else value),), "f", 1, x.node.n))


FUNCTIONS = {"where": lambda q, a, b: _do("where", q, a, b), "clip": lambda x, low, high: _do("clip", x, low, high),
             "column_stack": _stack, "zeros_like": _like(0.0), "ones_like": _like(1.0), "full_like": _like(0.0), "copy": Lazy.copy}


def on_card(thing):
    """Put arrays on the graphics card, where they stay. Tuples, lists and dicts are gone through."""
    if isinstance(thing, dict):
        return {k: on_card(v) for k, v in thing.items()}
    if isinstance(thing, (tuple, list)):
        return tuple(on_card(v) for v in thing)
    return Lazy(_leaf(thing, True)) if isinstance(thing, np.ndarray) else thing


def flat(tree, arrays):
    """A plan taken apart: its arrays go on the list, and what is left can be written to a file. whole() puts it together again."""
    if type(tree) is Lazy and tree.node.op == "stay":
        return "card", flat(tree.node.args[0], arrays)[1]
    if isinstance(tree, np.ndarray):
        at = next((i for i, a in enumerate(arrays) if a is tree), len(arrays))
        if at == len(arrays):
            arrays.append(tree)
        return "array", at
    if isinstance(tree, dict):
        return "dict", {k: flat(v, arrays) for k, v in tree.items()}
    if isinstance(tree, (tuple, list)):
        return type(tree).__name__ if type(tree) in (tuple, list) else "tuple", [flat(v, arrays) for v in tree]
    return "same", tree


def whole(tree, arrays):
    kind, v = tree
    if kind == "card":
        return Lazy(_leaf(arrays[v], True))
    if kind == "array":
        return arrays[v]
    if kind == "dict":
        return {k: whole(x, arrays) for k, x in v.items()}
    return v if kind == "same" else {"tuple": tuple, "list": list}[kind](whole(x, arrays) for x in v)


def look(table, number):
    """Row number of a table, for each letter. A number outside the table gives the nearest row."""
    if type(number) is not Lazy:
        if type(table) is Lazy:
            table = table.node.args[0]
        return table[np.clip(number, 0, len(table) - 1)]
    table = table.node if type(table) is Lazy else _leaf(np.asarray(table), False)
    if table.op not in ("stay", "send"):
        raise TypeError("look() needs a table that is ready, not one that is still being worked out for each letter.")
    n = number.astype(int).node
    return Lazy(Node("look", (table, n), table.t, table.w, n.n))


# ---------------------------------------------------------------------------------------------------------------
# Working it out with numpy
# ---------------------------------------------------------------------------------------------------------------
def _floor_mod(a, b):
    if np.result_type(a, b).kind in "iu":        # whole numbers stay whole, as on the card
        return a % b
    return a - b * np.floor(a / b)


def _soft(a, b, x):
    x = np.clip((x - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


def _hill(x, middle, wide):
    return np.exp(-((x - middle) / wide) ** 2)


def at_once(op, *given):
    """smooth() and bump() are asked for hundreds of times a frame. On the card each is one step. None: work it out the normal way."""
    lazy = [x for x in given if type(x) is Lazy]
    if lazy and all(x.node.w == 1 and not x.column for x in lazy) and all(type(x) is Lazy or np.ndim(x) == 0 for x in given):
        return _do(op, *(x if type(x) is Lazy else float(x) for x in given))
    return None


def rows_at_once(op, *given):
    """The same for dot(), cross(), unit() and blend(), which work on rows of three. None: work it out the normal way."""
    if not any(type(x) is Lazy for x in given):
        return None
    args = [_arg(x) for x in given]
    n = _size(args)[0]
    rows = args[:2]
    if n <= 3 or any(type(a) is not Node or a.w != 3 for a in rows) or (op == "blend" and _size(args[2:])[1] > 1):
        return None
    return Lazy(Node(op, tuple(args), "f", 1 if op == "dot" else 3, n))


HANDS = {v: getattr(np, k) for k, v in UFUNCS.items()} | {"clip": lambda x, a, b: np.minimum(np.maximum(x, a), b), "where": np.where,
                                                           "trunc": np.trunc, "sqrt": lambda x: np.sqrt(np.maximum(x, 0)), "pow": lambda a, b: np.maximum(a, 0) ** b,
                                                           "mod": _floor_mod, "atan": np.arctan2, "smooth": _soft, "bump": _hill,
                                                           "dot": lambda a, b: (a * b).sum(1), "cross": np.cross, "blend": lambda a, b, k: a + (b - a) * k,
                                                           "unit": lambda a: a / np.sqrt(np.maximum((a * a).sum(1), 1e-24))[:, None]}


def worked_out(x):
    """The numbers themselves, as a numpy array. Anything that is not lazy comes back as it is."""
    return _value(x.node, {}) if type(x) is Lazy else x


def _value(node, done):
    if type(node) is not Node:
        return np.float32(node) if type(node) is float else node
    if id(node) in done:
        return done[id(node)]
    op, args = node.op, node.args
    if op in ("stay", "send"):
        v = args[0].astype("f4") if node.t == "f" else args[0]
        v = v[:, 0] if v.ndim == 2 and node.w == 1 else v
    elif op == "vec":
        v = np.array(args, "f4")[None]
    elif op == "part":
        v = _value(args[0], done)[:, args[1]]
    else:
        got = [_value(a, done) for a in args]
        if op == "look":
            v = got[0][np.clip(got[1], 0, len(got[0]) - 1)]
        elif op == "same":
            v = np.full(node.n, got[0], "f4")
        elif op == "stack":
            v = np.column_stack([np.broadcast_to(g, node.n) if np.ndim(g) == 0 else g for g in got])
        elif op == "cast":
            v = got[0].astype({"f": "f4", "i": "i4", "b": bool}[node.t])
        elif op == "most":
            v = got[0].max(1) if got[0].ndim == 2 else got[0]
        else:
            if node.w > 1:
                got = [g[:, None] if np.ndim(g) == 1 else g for g in got]
            v = HANDS[op](*got)
            if node.t == "f" and v.dtype != np.float32:
                v = v.astype("f4")
    done[id(node)] = v
    return v


# ---------------------------------------------------------------------------------------------------------------
# Who stands in front
# ---------------------------------------------------------------------------------------------------------------
class Stack:
    """Layers of Loose letters that hide each other.

    Each layer may have an order: a higher one lies in front. A layer with stamps=True hides what is behind it, down to
    the gaps between its letters. With an order for each letter, such as its depth, near says how far behind the front still
    counts as the same surface. step is the size of the squares in which that is decided. Letters darker than cut go.
    outline: a dark line, one letter wide, round everything that lies in front. Without it things blend with what is behind them.
    give is how much a hand moves it: 1 is petals, .1 is stone. One number for all, or one for each layer; layers after the last get 1.
    """
    touch = None                                                              # what the hand does, see script/touch.py. The scene sets it

    def __init__(self, layers, step=0.016, cut=0.023, give=1.0, outline=True):
        self.layers, self.step, self.cut, self.outline = list(layers), step, cut, outline
        for d, own in zip(self.layers, np.broadcast_to(give, len(self.layers)).tolist() if np.isscalar(give) else give, strict=False):
            d.give = d.give * own
        self.shares = [1.0] * len(self.layers)                                # how many of its letters each layer shows, see mixed()

    def packed(self):
        rows, order, stamps, near = [], [], [], []
        for d, share in zip(self.layers, self.shares, strict=True):
            done = {}

            def real(x, done=done):
                return _value(x.node, done) if type(x) is Lazy else x
            a = Loose(real(d.at), real(d.size), real(d.col), real(d.text), real(d.way)).packed()
            n = len(a)
            if self.touch and (self.touch.gusts or self.touch.clicks):
                _stirred(a, np.broadcast_to(np.asarray(real(d.give), "f4"), n), self.touch)
            some = slice(None) if share >= 1 else np.arange(int(n * share)) * leap(n) % n
            rows.append(a[some])
            order.append(np.broadcast_to(real(d.order), n)[some])
            near.append(np.broadcast_to(real(d.near), n)[some])
            stamps.append(np.broadcast_to(real(d.stamps), n)[some])
        a, order, stamps = np.concatenate(rows), np.concatenate(order).astype("i4"), np.concatenate(stamps).astype(bool)
        keep = (a[:, 6:9].max(1) > self.cut) & (a[:, 10] > 0)
        if stamps.any():
            wide = int(2 * REACH / self.step) + 6
            i, j = (np.clip((a[:, c] + REACH) / self.step, 0, wide - 6).astype(int) + 3 for c in (0, 1))
            grid = np.full((wide, wide), -1, "i4")
            np.maximum.at(grid, (j[stamps], i[stamps]), order[stamps])
            tall = grid.copy()
            most = np.maximum if self.outline else np.minimum                 # without the line only gaps are closed
            tall[1:-1] = np.maximum(grid[1:-1], most(grid[:-2], grid[2:]))
            both = tall.copy()
            both[:, 1:-1] = np.maximum(tall[:, 1:-1], most(tall[:, :-2], tall[:, 2:]))
            order = order + np.concatenate(near).astype("i4")
            keep &= (order >= OVER) | ((tall[j, i] <= order) & (both[j, i] < order + 24))
        return a[keep]


def _stirred(a, give, touch):
    """What the hand does to letters, in place: gusts carry them along, and the ring of a click lifts and lights them."""
    at, move, lit = a[:, :2].copy(), np.zeros((len(a), 2), "f4"), np.zeros(len(a), "f4")
    luck = ((np.arange(len(a)) % 8191) * 7919 % 1024) / 1024
    gusts, pushes, clicks = touch.numbers()
    for (x, y, age, reach), push in zip(gusts, pushes, strict=True):
        near = np.exp(-((at[:, 0] - x) ** 2 + (at[:, 1] - y) ** 2) / reach ** 2)
        move += (near * spring(age * (.85 + .3 * luck)) * (.75 + .5 * luck))[:, None] * np.array(push, "f4")
    for x, y, age, _ in clicks:
        d = at - [x, y]
        far = np.maximum(np.hypot(*d.T), 1e-3)
        ring = np.exp(-((far - age * RING) / .10) ** 2) * np.exp(-age * 2.4)
        move += (ring * .06 / far)[:, None] * d
        lit += ring
    a[:, :2] += move * give[:, None]
    a[:, 6:9] *= (1 + 2.4 * lit)[:, None]


@lru_cache(maxsize=256)
def leap(n):
    """Step through n letters with this leap, and any number of steps is spread evenly over all of them."""
    most = max(min(4000, (1 << 32) // max(n, 1) - 1, n // 3), 2)
    return min((s for s in range(max(most // 3, 1), most) if gcd(s, n) == 1), key=lambda s: abs(n % s / s - .618), default=1)


def mixed(old, new, q):
    """On the way from one size of letters to another: old ones go while new ones come. q runs from 0 to 1."""
    if not (isinstance(old, Stack) and isinstance(new, Stack)):
        return new if q > .5 else old
    out = Stack([], max(old.step, new.step), max(old.cut, new.cut), outline=old.outline and new.outline)
    for stack, share in ((old, min((1 - q) * 1.35, 1.0)), (new, min(q * 1.35, 1.0))):
        for d, own in zip(stack.layers, stack.shares, strict=True):
            if len(d.at) < 200:                                               # a few letters, such as a word, change all at once
                share_ = own if (stack is new) == (q > .5) else 0
            else:
                share_ = own * share
            if share_ > 0:
                out.layers.append(d)
                out.shares.append(share_)
    return out


# ---------------------------------------------------------------------------------------------------------------
# Working it out on the graphics card
# ---------------------------------------------------------------------------------------------------------------
ONE = {"sin": "sin({})", "cos": "cos({})", "exp": "exp({})", "abs": "abs({})", "floor": "floor({})", "rint": "roundEven({})",
       "sqrt": "sqrt(max({},0.))", "tanh": "tanh(clamp({},-40.,40.))", "sign": "sign({})", "neg": "(-{})", "trunc": "trunc({})", "asin": "asin({})"}
TWO = {"add": "({}+{})", "sub": "({}-{})", "mul": "({}*{})", "div": "({}/{})", "max": "max({},{})", "min": "min({},{})",
       "pow": "pow(max({},0.),{})", "mod": "mod({},{})", "hypot": "length(vec2({},{}))", "atan": "atan({},{})"}
THREE = {"smooth": "soft({},{},{})", "bump": "hill({},{},{})"}
ROWS = {"dot": (3, 3), "cross": (3, 3), "unit": (3,), "blend": (3, 3, 1)}      # how wide each thing is that they take
ASK = {"lt": "<", "le": "<=", "gt": ">", "ge": ">=", "eq": "==", "ne": "!=", "and": "&&", "or": "||", "xor": "!="}
TYPES = {"f": ("float", "vec{}"), "i": ("int", "ivec{}"), "b": ("bool", "bvec{}")}

HEAD = f"""#version 430
layout(local_size_x={GROUP}) in;
layout(std430,binding=0) readonly buffer S{{ float s[]; }};
layout(std430,binding=1) readonly buffer D{{ float d[]; }};
layout(std430,binding=2) readonly buffer I{{ int k[]; }};
layout(std430,binding=3) restrict buffer O{{ float o[]; }};
layout(std430,binding=4) restrict buffer G{{ int g[]; }};
uniform int u_n, u_f, u_i, u_out, u_wide; uniform uint u_leap, u_all; uniform float u_step, u_cut; uniform int u_outline;
uniform int u_gusts, u_clicks; uniform vec4 u_gust[{GUSTS}], u_click[{CLICKS}]; uniform vec2 u_push[{GUSTS}];
float spring(float a){{ return (1.-exp(-a*16.))*exp(-a*2.7)*cos(a*5.2); }}
void stir(inout vec3 at,inout vec3 col,int e,float give){{
  float luck=float((e%8191)*7919%1024)/1024., lit=0.; vec2 move=vec2(0.);
  for(int i=0;i<u_gusts;i++){{ vec4 q=u_gust[i]; vec2 d=at.xy-q.xy;
    move+=exp(-dot(d,d)/(q.w*q.w))*spring(q.z*(.85+.3*luck))*(.75+.5*luck)*u_push[i]; }}
  for(int i=0;i<u_clicks;i++){{ vec4 q=u_click[i]; vec2 d=at.xy-q.xy; float far=max(length(d),1e-3), w=(far-q.z*{RING})/.10;
    w=exp(-w*w)*exp(-q.z*2.4); move+=w*.06/far*d; lit+=w; }}
  at.xy+=move*give; col*=1.+2.4*lit;
}}
float soft(float a,float b,float x){{ x=clamp((x-a)/(b-a),0.,1.); return x*x*(3.-2.*x); }}
float hill(float x,float m,float w){{ x=(x-m)/w; return exp(-x*x); }}
vec3 unit(vec3 a){{ return a/sqrt(max(dot(a,a),1e-24)); }}
vec3 blend(vec3 a,vec3 b,float k){{ return a+(b-a)*k; }}
ivec2 spot(vec2 p){{ return ivec2(clamp((p+{REACH})/u_step,0.,float(u_wide-6)))+3; }}
"""
CLEAR = HEAD + "void main(){ uint e=gl_GlobalInvocationID.x; if(e<uint(u_n)) g[e]=-1; }"
CULL = HEAD + """
int tall(ivec2 c){ int j=c.x+c.y*u_wide; int up=g[j-u_wide], low=g[j+u_wide]; return max(g[j],u_outline>0?max(up,low):min(up,low)); }
void main(){
  int e=int(gl_GlobalInvocationID.x); if(e>=u_n) return; int a=u_out+e*12; int order=int(o[a+11]);
  if(o[a+10]<.5||order>=9000) return; ivec2 c=spot(vec2(o[a],o[a+1])); int here=tall(c);
  int l=tall(c-ivec2(1,0)), r=tall(c+ivec2(1,0));
  if(here>order||max(here,u_outline>0?max(l,r):min(l,r))>=order+24) o[a+10]=0.;
}"""


def _type(t, w):
    return TYPES[t][0] if w == 1 else TYPES[t][1].format(w)


class _Writer:
    """Turns a list of steps into the text of one program for the card."""
    def __init__(self, steps):
        self.f = self.i = 0
        self.lines = [self.line(n) for n in steps]

    def given(self, a, t, w):
        """One thing to work with, as kind t and w wide."""
        if type(a) is not Node:
            if type(a) is int:
                text, have, wide = f"k[u_i+{self.i}]", "i", 1
                self.i += 1
            else:
                text, have, wide = f"d[u_f+{self.f}]", "f", 1
                self.f += 1
        else:
            text, have, wide = f"v{a.num}", a.t, a.w
        if have != t:
            text = f"({text}!={'0.' if have == 'f' else '0'})" if t == "b" and wide == 1 else f"{_type(t, wide)}({text})"
        return f"{_type(t, w)}({text})" if wide != w else text

    def line(self, n):
        op, a, w = n.op, n.args, n.w
        mine = _type(n.t, w)
        if op in ("stay", "send"):
            start = f"k[u_i+{self.i}]"
            self.i += 1
            return f"{mine} v{n.num}={self.fetch(op, start, 'e', n.t, w)};"
        if op == "look":
            table = a[0]
            start, rows = f"k[u_i+{self.i}]", f"k[u_i+{self.i + 1}]"
            self.i += 2
            row = f"clamp({self.given(a[1], 'i', 1)},0,{rows}-1)"
            return f"int r{n.num}={row}; {mine} v{n.num}={self.fetch(table.op, start, f'r{n.num}', n.t, w)};"
        if op == "vec":
            self.f += w
            return f"{mine} v{n.num}=vec{w}({','.join(f'd[u_f+{self.f - w + i}]' for i in range(w))});"
        if op == "part":
            text = f"v{a[0].num}.{'xyzw'[a[1]]}"
        elif op == "stack":
            text = f"vec{w}({','.join(self.given(x, 'f', x.w if type(x) is Node else 1) for x in a)})"
        elif op in ("same", "cast"):
            text = self.given(a[0], n.t, w)
        elif op in ROWS:
            text = f"{op}({','.join(self.given(x, 'f', wide) for x, wide in zip(a, ROWS[op], strict=True))})"
        elif op == "most":
            v = f"v{a[0].num}"
            text = {1: v, 2: f"max({v}.x,{v}.y)", 3: f"max({v}.x,max({v}.y,{v}.z))"}[a[0].w]
        elif op == "where":
            text = f"{self.given(a[0], 'b', 1)} ? {self.given(a[1], n.t, w)} : {self.given(a[2], n.t, w)}"
        elif op == "clip":
            text = "min(max({},{}),{})".format(*(self.given(x, n.t, w) for x in a))
        elif op == "not":
            text = f"!{self.given(a[0], 'b', 1)}"
        elif op in ASK:
            t = "b" if op in ("and", "or", "xor") else "i" if all(_whole(x) for x in a) else "f"
            text = f"{self.given(a[0], t, 1)}{ASK[op]}{self.given(a[1], t, 1)}"
        elif op == "mod" and n.t == "i":
            p, q = self.given(a[0], "i", w), self.given(a[1], "i", w)
            text = f"(({p}%{q})+{q})%{q}"
        else:
            text = (ONE if len(a) == 1 else TWO if len(a) == 2 else THREE)[op].format(*(self.given(x, n.t, w) for x in a))
        return f"{mine} v{n.num}={text};"

    @staticmethod
    def fetch(op, start, row, t, w):
        store = "s" if op == "stay" else "d"
        got = [f"{store}[{start}+{row}*{w}+{i}]" for i in range(w)]
        if w > 1:
            return f"{_type(t, w)}({','.join(got)})"
        return {"f": got[0], "i": f"int({got[0]})", "b": f"{got[0]}>.5"}[t]


class Card:
    """Everything one renderer keeps on the graphics card for this."""
    def __init__(self, ctx):
        self.ctx, self.programs = ctx, {}
        self.clear, self.cull = self._ready(CLEAR), self._ready(CULL)
        self.stay, self.where, self.kept, self.used = ctx.buffer(reserve=1 << 22), {}, {}, 0
        self.gaps, self.half = [], None                                       # room that is free again, and an array that is partly sent
        self.send, self.out, self.grid = ctx.buffer(reserve=1 << 20, dynamic=True), None, ctx.buffer(reserve=1 << 16)
        self.compiled = 0

    # --- what goes to the card --------------------------------------------------------------
    def _stay(self, x):
        """Where an array lies that stays on the card. It is sent the first time only."""
        at = self.where.get(id(x))
        if at is None:
            at = self._room(x.size)
            self.stay.write(np.ascontiguousarray(x, "f4").ravel(), offset=at * 4)
            self.where[id(x)], self.kept[id(x)] = at, x                       # keeping it keeps its id from being used again
        return at

    def _room(self, size):
        """Where so many numbers still fit."""
        for i, (at, free) in enumerate(self.gaps):
            if free >= size:
                self.gaps[i] = at + size, free - size
                return at
        at, need = self.used, (self.used + size) * 4
        if need > self.stay.size:
            bigger = self.ctx.buffer(reserve=max(need * 3 // 2, self.stay.size))
            if self.used:
                self.ctx.copy_buffer(bigger, self.stay, size=self.used * 4)
            self.stay.release()
            self.stay = bigger
        self.used += size
        return at

    def _free(self, at, size):
        out = []
        for a, n in sorted([*self.gaps, (at, size)]):
            if out and out[-1][0] + out[-1][1] == a:
                out[-1] = out[-1][0], out[-1][1] + n
            elif n:
                out.append((a, n))
        self.gaps = out

    def early(self, arrays, seconds=.003):
        """Send arrays before they are needed, for no longer than this. True when all of them are there."""
        end = perf_counter() + seconds
        for x in arrays:
            if id(x) in self.where:
                continue
            if self.half is None or self.half[0] is not x:
                self._drop_half()
                self.half = [x, self._room(x.size), 0]
            flat = x.reshape(-1)
            while self.half[2] < x.size:
                if perf_counter() > end:
                    return False
                a = self.half[2]
                self.stay.write(np.ascontiguousarray(flat[a:a + (1 << 19)], "f4"), offset=(self.half[1] + a) * 4)
                self.half[2] = a + (1 << 19)
            self.where[id(x)], self.kept[id(x)] = self.half[1], x
            self.half = None
        return True

    def another(self):
        """Another piece comes: let go of everything the last one had here."""
        for p, _ in self.programs.values():
            p.release()
        self.stay.release()
        self.stay, self.programs = self.ctx.buffer(reserve=1 << 22), {}
        self.where, self.kept, self.used, self.gaps, self.half = {}, {}, 0, [], None

    def _drop_half(self):
        if self.half:
            self._free(self.half[1], self.half[0].size)
            self.half = None

    def forget(self, arrays):
        """These are not needed any more. Their room is used for others."""
        self._drop_half()
        for x in arrays:
            if id(x) in self.where:
                self._free(self.where.pop(id(x)), x.size)
                del self.kept[id(x)]

    def _steps(self, ends):
        """All steps the ends need, each one after the steps it needs itself."""
        mark, steps, todo = object(), [], [n for n in ends if type(n) is Node]
        for n in todo:                                                        # the list grows while we go through it
            if n.mark is not mark:
                n.mark = mark
                steps.append(n)
                for a in n.args[1:] if n.op == "look" else n.args:
                    if type(a) is Node and a.mark is not mark:
                        todo.append(a)
        steps.sort(key=attrgetter("born"))
        for i, n in enumerate(steps):
            n.num = i
        return steps

    def _numbers(self, steps, sent):
        """The key of the program, and the numbers it gets this time."""
        key, f, i = [], [], []
        for n in steps:
            op, args = n.op, n.args
            key.append(op)
            key.append(n.t)
            key.append(n.w)
            if op == "vec":
                f += args
                continue
            if op == "stay":
                i.append(self._stay(args[0]))
                continue
            if op == "send":
                i.append(sent(args[0]))
                continue
            if op == "look":
                table = args[0]
                key.append(table.op)
                i.append(self._stay(table.args[0]) if table.op == "stay" else sent(table.args[0]))
                i.append(table.n)
                args = args[1:]
            elif op == "part":
                key.append(args[0].num)
                key.append(args[1])
                continue
            for a in args:
                if type(a) is Node:
                    key.append(a.num)
                elif type(a) is int:
                    key.append("i")
                    i.append(a)
                else:
                    key.append("f")
                    f.append(a)
        return key, f, i

    def _program(self, key, steps, ends):
        key = tuple(key)
        if key not in self.programs:
            w = _Writer(steps)
            at, way, col, size, sign, order, stamps, near, give = (f"v{n.num}" for n in ends)
            body = "\n  ".join(w.lines)
            self.programs[key] = self._ready(HEAD + f"""void main(){{
  int e=int(gl_GlobalInvocationID.x); if(e>=u_n) return; int a=u_out+e*12; e=int(uint(e)*u_leap%u_all);
  {body}
  vec3 at={at}, way={way}, col={col}; float sign_=float({sign});
  if(u_gusts+u_clicks>0) stir(at,col,e,{give});
  if({stamps}!=0.){{ ivec2 c=spot(at.xy); atomicMax(g[c.x+c.y*u_wide],int({order})); }}
  if(max(col.r,max(col.g,col.b))<=u_cut) sign_=0.;
  o[a]=at.x; o[a+1]=at.y; o[a+2]=at.z; o[a+3]=way.x; o[a+4]=way.y; o[a+5]=way.z;
  o[a+6]=col.r; o[a+7]=col.g; o[a+8]=col.b; o[a+9]={size}; o[a+10]=sign_; o[a+11]=float(int({order})+int({near}));
}}""")
            self.compiled += 1
        return self.programs[key]

    # --- one frame --------------------------------------------------------------------------
    @staticmethod
    def _ends(d, n):
        def end(x, w=1):
            x = _arg(x)
            if type(x) is not Node:
                x = Node("same", (float(x),), "f", 1, n)
            if x.w < w:
                x = Node("stack", (x, *(0.0,) * (w - x.w)), "f", w, n) if x.w > 1 else Node("stack", (x,) * w, "f", w, n)
            return x if x.t == "f" else Node("cast", (x,), "f", x.w, n)
        text = d.text
        if isinstance(text, str):
            letters = np.frombuffer(text.encode("ascii"), "u1") - 32
            text = letters[np.arange(n) % len(letters)]
        return [end(d.at, 3), end(d.way, 3), end(d.col, 3), end(d.size), end(text), end(d.order), end(d.stamps), end(d.near), end(d.give)]

    def prepare(self, stack):
        """Write the programs for these layers, and collect their numbers. Nothing is drawn yet."""
        chunks, length, jobs, total, known = [], 0, [], 0, {}
        if self.used * 4 > 1 << 29:                                           # far more than one piece needs: start again
            self.where, self.kept, self.used, self.gaps, self.half = {}, {}, 0, [], None

        def sent(x):
            nonlocal length
            if id(x) in known:
                return known[id(x)][0]
            known[id(x)] = length, x
            flat = np.ascontiguousarray(x, "f4").ravel()
            chunks.append(flat)
            length += len(flat)
            return length - len(flat)
        for d, share in zip(stack.layers, stack.shares, strict=True):
            n = len(d.at)
            some = n if share >= 1 else int(n * share)
            if not some:
                continue
            ends = self._ends(d, n)
            steps = self._steps(ends)
            key, f, i = self._numbers(steps, sent)
            key += [e.num for e in ends]
            jobs.append((self._program(key, steps, ends), some, sent(np.array(f, "f4")), sent(np.array(i, "i4").view("f4")), total * 12, n))
            total += some
        return jobs, chunks, length, total

    def run(self, stack):
        """Work out all letters of a stack. Gives the buffer they are in, and how many there are."""
        jobs, chunks, length, total = self.prepare(stack)
        if not total:
            return None, 0
        if self.out is None or self.out.size < total * 48:
            if self.out:
                self.out.release()
            self.out = self.ctx.buffer(reserve=int(total * 1.25) * 48)
        if self.send.size < length * 4:
            self.send.release()
            self.send = self.ctx.buffer(reserve=length * 8, dynamic=True)
        self.send.orphan()
        self.send.write(np.concatenate(chunks))
        wide = int(2 * REACH / stack.step) + 6
        if self.grid.size < wide * wide * 4:
            self.grid.release()
            self.grid = self.ctx.buffer(reserve=wide * wide * 4)
        for i, b in enumerate((self.stay, self.send, self.send, self.out, self.grid)):
            b.bind_to_storage_buffer(i)
        hides = any(type(d.stamps) is Lazy or np.any(d.stamps) for d in stack.layers)
        if hides:
            self._go(self.clear, wide * wide)
            self.ctx.memory_barrier()
        hand = self._hand(stack.touch)
        for program, n, f, i, out, every in jobs:
            self._go(program, n, u_f=f, u_i=i, u_out=out, u_wide=wide, u_step=stack.step, u_cut=stack.cut, u_all=every, u_leap=1 if n == every else leap(every), **hand)
        self.ctx.memory_barrier()
        if hides:
            self._go(self.cull, total, u_out=0, u_wide=wide, u_step=stack.step, u_outline=int(stack.outline))
            self.ctx.memory_barrier()
        return self.out, total

    def _ready(self, source):
        """A program, and the numbers it can be given."""
        p = self.ctx.compute_shader(source)
        return p, {name: p[name] for name in p}

    @staticmethod
    def _hand(touch):
        """What the hand does, as the programs want it. Without a hand they skip it."""
        gusts, pushes, clicks = touch.numbers() if touch else ((), (), ())
        found = {"u_gusts": len(gusts), "u_clicks": len(clicks)}
        if gusts:
            more = GUSTS - len(gusts)
            found |= {"u_gust": gusts + [(0, 0, 0, 1)] * more, "u_push": pushes + [(0, 0)] * more}
        if clicks:
            found["u_click"] = clicks + [(0, 0, 0, 0)] * (CLICKS - len(clicks))
        return found

    @staticmethod
    def _go(program, n, **values):
        program, slots = program
        for name, v in (("u_n", n), *values.items()):
            if name in slots:                                                 # a driver drops what a program does not use
                slots[name].value = v
        program.run(-(-n // GROUP))

    def free(self):
        for x in (*(p for p, _ in (*self.programs.values(), self.clear, self.cull)), self.stay, self.send, self.out, self.grid):
            if x:
                x.release()
        self.programs = {}
