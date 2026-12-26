"""The script that types itself, under the art or beside it.

Only a small part of a long script fits on a phone, so the author says which part, and when, with a line above it:

    #> 2.4        what follows, up to the next empty line, is typed from second 2.4 of the piece
    #> 2.4 5      the same, but only 5 lines

Without such lines Asciimuse chooses. Everything shown is really in the script, under its own line number.
"""
import ast
import re

import numpy as np
from PIL import Image, ImageDraw

from ..window.frame import COLORS, accent, font, readable, rgb, wrap_code

MARK = re.compile(r"\s*#>\s*(\d+(?:\.\d+)?)(?:\s+(\d+))?\s*$")
CLOSE = re.compile(r"(?<=\S) {3,}(?=# )")          # a remark far to the right comes closer, there is no room
MOST, LONG = 16, 78                              # lines chosen when nobody marked any, and how long those may be
PACE = 58                                        # signs typed in a second, when there is time
REST = .28                                       # of the video that is left to look at the art, at least
BLINK = 1.06


def marked(lines):
    """The passages the author marked: (second, numbers of the lines)."""
    found = []
    for i, line in enumerate(lines):
        m = MARK.match(line)
        if m:
            these, most = [], int(m[2] or 40)
            for n in range(i + 1, min(i + 1 + most, len(lines))):
                if MARK.match(lines[n]) or not (lines[n].strip() or m[2]):
                    break
                these.append(n)
            if these:
                found.append((float(m[1]), these))
    return sorted(found, key=lambda f: f[0])


def chosen(lines):
    """Without marks: the whole of a short script. Of a long one, how its parts begin and how they are put together."""
    full = [i for i, line in enumerate(lines) if line.strip()]
    if len(full) <= MOST + 4:
        return [full]
    try:
        body = ast.parse("\n".join(lines)).body
    except SyntaxError:
        return [full[:MOST]]
    end = [i for node in body if not isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom))
           and any(isinstance(n, ast.Name) and n.id == "scene" or isinstance(n, ast.Call) and getattr(n.func, "id", "") == "perform"
                   for n in ast.walk(node)) for i in range(node.lineno - 1, node.end_lineno)][-7:]
    parts = []
    for node in body:
        if isinstance(node, ast.FunctionDef):
            first = node.body[1:] if ast.get_docstring(node) else node.body
            these = [node.lineno - 1]
            for n in first:
                if n.end_lineno - n.lineno > 1 or len(these) > 3 or max(len(lines[i]) for i in range(n.lineno - 1, n.end_lineno)) > LONG:
                    break
                these += range(n.lineno - 1, n.end_lineno)
            if len(these) > 2 and len(lines[these[0]]) <= LONG:
                parts.append(these[:4])
    room = max((MOST - len(end)) // 4, 1)
    parts = [parts[round(i)] for i in np.linspace(0, len(parts) - 1, min(room, len(parts)))] if parts else []
    return [*parts, end] if end else parts or [full[:MOST]]


def passages(text, seconds):
    """What is typed and when: (from second, to second, numbers of the lines), one after the other."""
    lines = text.split("\n")
    last, found = seconds * (1 - REST), marked(lines)
    if not found:
        parts = chosen(lines)
        size = [sum(len(lines[i].strip()) + 4 for i in p) for p in parts]
        pace = min(sum(size) / PACE * 1.5, last) / max(sum(size), 1)
        found = [(pace * sum(size[:i]), p) for i, p in enumerate(parts)]
    least = sum(len(lines[i].strip()) + 4 for i in found[-1][1]) / PACE if found else 0
    if found and found[-1][0] + least > last:                                   # a short video: all of it a little sooner
        k = max(last - least, last * .6) / max(found[-1][0], .01)
        found = [(at * min(k, 1), p) for at, p in found]
    out = []
    for i, (at, these) in enumerate(found):
        room = (found[i + 1][0] if i + 1 < len(found) else max(last, at + .3)) - at
        need = sum(len(lines[n].strip()) + 4 for n in these) / PACE
        out.append((at, at + max(min(need, room * .94), .05), these))
    return out


class Panel:
    """The panel with the code, as a picture for every moment."""

    def __init__(self, text, name, size, seconds, style="glow", credit=True, look="dark"):
        w, h = self.size = size
        c = COLORS[look]
        self.back = np.array([round(255 * v) for v in rgb(c["back"])], "f4")
        self.tint = np.array([round(255 * v) for v in rgb(accent(style, look))], "f4")
        s = self.s = max(round(min(w / 40, h / 21)), 8)                         # the letters, large enough for a phone
        while s > 8 and w / font(s).getlength("M") < 62:
            s -= 1
        self.s, f, small = s, font(s), font(max(round(s * .8), 7))
        self.m, self.row, self.pad = f.getlength("M"), round(s * 1.52), round(s * 1.5)
        self.top = round(self.row * 2.0)
        text = "\n".join(CLOSE.sub("  ", line) for line in text.rstrip().expandtabs(4).split("\n"))
        said, digits = passages(text, seconds), len(str(text.count("\n") + 1))
        self.x = round(self.pad + self.m * (digits + 2))
        wide = int((w - self.x - self.pad * .6) / self.m)
        rows = {}
        for row in wrap_code(text, wide):
            rows.setdefault(row[4] - 1, []).append(row)
        self.rows, self.when, self.starts, at = [], [], [], 0                     # pictures, seconds of every sign, places
        for part, (a, b, these) in enumerate(said):
            these = [r for n in these for r in rows[n]]
            weigh = [np.array([.25 if ch == " " else 1 for ch in r[2]] + [3.0]) for r in these]      # a breath at the end of a line
            ends = np.cumsum(np.concatenate(weigh))
            ends, n = a + (b - a) * ends / ends[-1], 0
            at += self.row * .7 if part else 0
            shift = min((len(lines_) - len(lines_.lstrip()) for lines_ in (r[2] for r in these if r[0] and r[2].strip())), default=0)
            for r, v in zip(these, weigh, strict=True):
                show, indent, chars, kinds, _ = r
                skip = shift if show else 0
                indent = max(indent - (0 if show else shift), 0)
                im = Image.new("RGB", (w, self.row), c["back"])
                d = ImageDraw.Draw(im)
                if show:
                    d.text((self.x - self.m * 1.6, self.row / 2), str(show), c["faint"], font=f, anchor="rm")
                i = skip
                while i < len(chars):
                    j = i
                    while j < len(chars) and kinds[j] == kinds[i]:
                        j += 1
                    color = readable(kinds[i], look) if kinds[i][0] == "#" else c[kinds[i]]
                    d.text((self.x + (indent + i - skip) * self.m, self.row / 2), chars[i:j], color, font=f, anchor="lm")
                    i = j
                self.rows.append(np.asarray(im, "f4"))
                self.when.append((ends[n + skip:n + len(v)], indent, part))
                self.starts.append(at)
                n, at = n + len(v), at + self.row
        self.parts, self.done = said, said[-1][1] if said else 0
        self.starts = np.array(self.starts, float)
        if w < h and at < h - self.top - self.row * 2:                             # beside the art: in the middle, if it fits
            self.starts += (h - self.top * 2 - at) * .5
        head = Image.new("RGB", (w, self.top), c["back"])
        d = ImageDraw.Draw(head)
        y = self.top * .5
        d.text((self.pad, y), name, c["dim"], font=small, anchor="lm")
        if credit:
            d.text((w - self.pad, y), "made with asciimuse", c["dim"], font=small, anchor="rm")
        self.head = np.asarray(head, "f4")
        self.first = [v[0][0] - .02 for v in self.when]                           # when each row begins
        self.kept = None

    def shown(self, t):
        """How many signs of every row are typed at this second."""
        return [int(np.searchsorted(v[0][:-1], t, "right")) for v in self.when]

    def scrolled(self, t):
        """How far the code has moved up, in dots. It glides, and the row being typed never touches the bottom."""
        room = self.size[1] - self.top - self.row * 2.6
        far = 0.0
        for at, first in zip(self.starts, self.first, strict=True):
            q = min(max((t - first) / .30 + .5, 0), 1)
            far += (max(at - room, far) - far) * q * q * (3 - 2 * q)
        return far

    def picture(self, t):
        typed = self.shown(t)
        now = next((i for i in reversed(range(len(typed))) if self.first[i] <= t), 0)
        blink = t < self.done + .1 or (t - self.done) % BLINK < BLINK / 2
        far = self.scrolled(t)
        still = (tuple(typed), round(far, 1), blink, t > self.done and min(round((t - self.done) * 30), 40))
        if self.kept and self.kept[0] == still:
            return self.kept[1]
        w, h = self.size
        out = np.empty((h, w, 3), "f4")
        out[:] = self.back
        if self.rows:
            here, after = self.when[now][2], min(max((t - self.done) / 1.2, 0), 1)     # at the end all of it lights up again
            for i, n in enumerate(typed):
                y = round(self.top + self.starts[i] - far)
                if self.first[i] > t or y + self.row <= self.top or y >= h:
                    continue
                values, indent, part = self.when[i]
                x = w if n >= len(values) - 1 else round(self.x + (indent + n) * self.m)
                gone = 1 if part == here else .55 + .45 * after
                a, b = max(self.top - y, 0), min(h - y, self.row)
                out[y + a:y + b, :x] += (self.rows[i][a:b, :x] - self.back) * gone
                if i == now and blink:
                    x = round(self.x + (indent + n) * self.m) + 1
                    up, low = max(y + round(self.row * .14), self.top), min(y + round(self.row * .86), h)
                    out[up:max(low, up), x:x + round(self.m * .92)] = self.tint
        out[:self.top] = self.head
        out = np.clip(out + .5, 0, 255).astype("u1")
        self.kept = still, out
        return out


def layout(size):
    """Where the art and the code go in a video of this size: two (x, y, wide, high). Wide: beside each other, else below."""
    w, h = size
    if w > h * 1.25:
        art = round(w * .5625 / 2) * 2
        return (0, 0, art, h), (art, 0, w - art, h)
    art = round(h * .6 / 2) * 2
    return (0, 0, w, art), (0, art, w, h - art)
