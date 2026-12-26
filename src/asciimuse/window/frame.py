"""What surrounds the art: a control panel with the script in it, and a bar below. Text and icons are drawn
with Pillow, only when they change. Everything that moves is a plain box drawn by the graphics card."""
import io
import keyword
import re
import tokenize
from functools import lru_cache

from PIL import Image, ImageDraw, ImageFont

from ..engine.letters import FONT
from ..styles import STYLES

PANEL, BAR, PAD, FOLLOW = 420, 52, 22, 210         # sizes at 100% screen scale
HEAD, ROW, GAP, TITLE, SLIDE, SAY, FOOT = 122, 34, 10, 38, 56, 58, 48
LEAST = HEAD + TITLE + ROW * len(STYLES) + GAP + SLIDE + TITLE + 60 + SAY + FOOT      # the panel needs this height
COLORS = {
    "dark": {"back": "#07070a", "text": "#e4e5ee", "dim": "#9496a6", "faint": "#4a4b57", "line": "#ffffff",
             "error": "#ff7a7a",
             "error_back": "#2c1016", "word": "#c792ea", "name": "#7fd4ff", "string": "#a5e075", "number": "#ffb86b"},
    "light": {"back": "#f1eee7", "text": "#22222a", "dim": "#66635c", "faint": "#bdb8ac", "line": "#000000",
              "error": "#b3261e",
              "error_back": "#fbe5e2", "word": "#8b2fc9", "name": "#0b6fa4", "string": "#3f7d14", "number": "#a85400"},
}
# Each look has its own colour, for a dark and a light frame. The one in use colours the controls.
ACCENTS = {"glow": ("#ff6aa8", "#cf2269"), "code": ("#5ad1ff", "#0a7fb0"), "terminal": ("#39ff7a", "#0b8f3e"),
           "words": ("#ffc24a", "#a86a00"), "ink": ("#f4efe4", "#2c2c34")}
TIPS = {
    "play": "play or pause  [space]", "restart": "watch it grow again  [R]",
    "follow": "the piece follows your pointer, or moves by itself  [F]",
    "letters": "few and big, or many and tiny  [down] [up]",
    "pieces": "see all pieces  [G]", "previous": "the piece before  [page up]", "next": "the next piece  [page down]",
    "frame": "light or dark frame  [L]", "export": "save this as a video  [E]",
    "save:length": "how many seconds  [left] [right]", "save:whole": "exactly as long as the piece  [W]",
    "save:code": "the script types itself beside the art  [S]", "save:credit": "a small line above the script  [M]",
    "save:folder": "choose another folder  [D]", "save:start": "make the video  [enter]",
    "save:cancel": "stop, and keep nothing  [C]", "save:show": "show the video in its folder  [O]",
    "save:again": "choose for another video",
}
SIZES = {"tall": "1080 x 1920, TikTok and Reels", "square": "1080 x 1080", "wide": "1920 x 1080", "window": "as it is now"}
REST = "[G] all pieces   [tab] only the art"


@lru_cache(32)
def font(size, weight=400):
    f = ImageFont.truetype(str(FONT), size)
    f.set_variation_by_axes([weight])
    return f


def rgb(name):
    return tuple(int(name[i:i + 2], 16) / 255 for i in (1, 3, 5))


def accent(style, look):
    return ACCENTS.get(style, ACCENTS["glow"])[look == "light"]


class Layout:
    """Where everything is, in dots from the top left of the window."""

    def __init__(self, w, h, k, controls):
        self.w, self.h, self.k = w, h, k
        p = self.p
        self.panel = controls and w >= p(PANEL + 280) and h >= p(LEAST)
        self.bar = p(BAR) if controls else 0
        self.x = w - p(PANEL) if self.panel else w           # where the art ends and the panel begins
        self.boxes = {}
        if controls:
            top, mid = h - self.bar, p(PAD)
            self.boxes["play"] = (0, top, mid + p(26), h)
            self.boxes["restart"] = (mid + p(26), top, mid + p(62), h)
            self.boxes["follow"] = (max(self.x - p(FOLLOW), mid + p(62)), top, self.x, h)
        if not self.panel:
            return
        a, b, y = self.x, w, p(HEAD) + p(TITLE)
        self.boxes["previous"] = b - p(PAD + 56), p(82), b - p(PAD + 28), p(118)
        self.boxes["next"] = b - p(PAD + 28), p(82), b - p(PAD - 6), p(118)
        self.boxes["pieces"] = a, 0, b, p(HEAD)
        for s in STYLES:
            self.boxes["style:" + s] = (a, y, b, y + p(ROW))
            y += p(ROW)
        y += p(GAP)
        self.boxes["letters"] = (a + p(108), y, b - p(76), y + p(SLIDE))
        self.lines = [p(HEAD), y, y + p(SLIDE), h - p(FOOT) - p(SAY), h - p(FOOT)]
        self.script = (a, y + p(SLIDE) + p(TITLE), b, h - p(FOOT) - p(SAY))
        half = (a + b) // 2
        self.boxes["frame"], self.boxes["export"] = (a, h - p(FOOT), half, h), (half, h - p(FOOT), b, h)

    def p(self, v):
        return round(v * self.k)

    def hit(self, x, y):
        """The control at a place, and how far along it that is."""
        for name, (a, b, c, d) in self.boxes.items():
            if a <= x < c and b <= y < d:
                return name, (x - a) / max(c - a, 1)
        return None, 0


class Card:
    """What is asked before an export, over the art: its place and the boxes in it. `step` is ask, busy or done."""
    WIDE, PATH = 440, 66

    def __init__(self, layout, step):
        middle = ROW * (len(SIZES) + 3) + SLIDE + 2 * GAP + self.PATH if step == "ask" else SLIDE + self.PATH + GAP
        tall, room = TITLE + GAP + middle + FOOT, (layout.x, layout.h - layout.bar)
        self.step, self.k = step, min(layout.k, (room[0] - 16) / self.WIDE, (room[1] - 16) / tall)       # a small window gets a small card
        p, w, h = self.p, self.p(self.WIDE), self.p(tall)
        self.x, self.y, self.w, self.h = x, y, _, _ = (room[0] - w) // 2, (room[1] - h) // 2, w, h
        self.boxes, self.lines, end = {}, [], y + h
        foot = end - p(FOOT)
        self.lines.append(foot)
        at = y + p(TITLE + GAP)
        if step == "ask":
            for name in SIZES:
                self.boxes["save:size:" + name] = x, at, x + w, at + p(ROW)
                at += p(ROW)
            at += p(GAP)
            self.lines.append(at)
            for name in ("code", "credit"):
                self.boxes["save:" + name] = x, at, x + w, at + p(ROW)
                at += p(ROW)
            at += p(GAP)
            self.lines += [at, at + p(SLIDE + ROW)]
            self.boxes["save:length"] = x + p(108), at, x + w - p(76), at + p(SLIDE)
            self.boxes["save:whole"] = x, at + p(SLIDE), x + w, at + p(SLIDE + ROW)
            self.boxes["save:folder"] = x, at + p(SLIDE + ROW), x + w, foot
            self.boxes["save:start"] = x, foot, x + w, end
        elif step == "busy":
            self.boxes["save:cancel"] = x, foot, x + w, end
        else:
            self.boxes["save:show"], self.boxes["save:again"] = (x, foot, x + w // 2, end), (x + w // 2, foot, x + w, end)
        self.bar = x + p(PAD), y + p(TITLE + GAP + SLIDE / 2), w - 2 * p(PAD)                              # how far a running export is

    def p(self, v):
        return round(v * self.k)

    def holds(self, x, y):
        return self.x <= x < self.x + self.w and self.y <= y < self.y + self.h


# --- the script as text -------------------------------------------------------------------------
def paint_code(text):
    """For every line, its text and the kind of each character: word, name, string, number, dim, text or a colour."""
    lines = text.split("\n")
    kinds = [["text"] * len(ln) for ln in lines]
    try:
        for t in tokenize.generate_tokens(io.StringIO(text).readline):
            kind = None
            if t.type == tokenize.NAME:
                kind = "word" if keyword.iskeyword(t.string) else "name" if t.string[0].isupper() else None
            elif t.type == tokenize.STRING:
                kind = t.string[1:-1] if re.fullmatch(r"#[0-9a-fA-F]{6}", t.string[1:-1]) else "string"
            elif t.type in (tokenize.NUMBER, tokenize.COMMENT):
                kind = "number" if t.type == tokenize.NUMBER else "dim"
            if kind:
                for row in range(t.start[0] - 1, min(t.end[0], len(lines))):
                    a = t.start[1] if row == t.start[0] - 1 else 0
                    b = t.end[1] if row == t.end[0] - 1 else len(lines[row])
                    kinds[row][a:b] = [kind] * (b - a)
    except (tokenize.TokenError, SyntaxError):
        pass                                                 # half-typed code stays plain from there on
    return list(zip(lines, kinds, strict=True))


def wrap_code(text, wide):
    """Rows of (number to show or 0, indent, characters, kinds, line it belongs to), each at most `wide` long."""
    rows = []
    for number, (line, kinds) in enumerate(paint_code(text.rstrip("\n").expandtabs(4)), 1):
        show, indent, at = number, 0, 0
        while True:
            room = max(wide - indent, 8)
            end = len(line)
            if end - at > room:
                space = line.rfind(" ", at + room // 3, at + room)
                end = space + 1 if space > 0 else at + room
            rows.append((show, indent, line[at:end], kinds[at:end], number))
            at, show, indent = end, 0, len(line) - len(line.lstrip()) + 2
            if at >= len(line):
                break
    return rows


def readable(color, look):
    """A colour named in the script, moved far enough from the background to be read."""
    c = rgb(color)
    light = .3 * c[0] + .59 * c[1] + .11 * c[2]
    goal, t = (1, max(.52 - light, 0) / max(1 - light, .01)) if look == "dark" \
        else (0, max(light - .42, 0) / max(light, .01))
    return tuple(round(255 * (v + (goal - v) * t)) for v in c)


def wrap(text, fit):
    lines, now = [], ""
    for word in text.split(" "):
        if now and len(now) + len(word) + 1 > fit:
            lines.append(now)
            now = word
        else:
            now = f"{now} {word}" if now else word
        while len(now) > fit:                                # a long file name
            lines.append(now[:fit])
            now = now[fit:]
    return [*lines, now]


# --- pictures -----------------------------------------------------------------------------------
class Pictures:
    """Draws on see-through pictures."""

    def __init__(self, layout, look):
        self.at, self.look, self.c, self.p = layout, look, COLORS[look], layout.p

    def _new(self, w, h):
        im = Image.new("RGBA", (max(w, 1), max(h, 1)))
        return im, ImageDraw.Draw(im)

    def name(self, stem, color):
        """The name of the piece in big square dots."""
        f = font(16, 600)
        mask = Image.new("1", (max(round(f.getlength(stem)), 1) + 2, 24))
        d = ImageDraw.Draw(mask)
        d.fontmode = "1"
        d.text((1, 1), stem, 1, font=f)
        mask = mask.crop(mask.getbbox() or (0, 0, 1, 1))
        s = max(min(self.p(4), self.p(PANEL - 2 * PAD) // mask.width), 1)
        im, d = self._new(mask.width * s, mask.height * s)
        gap = 1 if s > 2 else 0
        for y in range(mask.height):
            for x in range(mask.width):
                if mask.getpixel((x, y)):
                    d.rectangle((x * s, y * s, x * s + s - 1 - gap, y * s + s - 1 - gap), fill=color)
        return im

    def panel(self, style):
        """Every word in the panel that stays where it is."""
        at, p, c = self.at, self.p, self.c
        im, d = self._new(at.w - at.x, at.h)
        f, small, pad = font(p(14)), font(p(12)), p(PAD)
        right = im.width - pad
        d.text((pad, p(HEAD) + p(TITLE / 2 + 3)), "look", c["dim"], font=small, anchor="lm")
        for i, s in enumerate(STYLES):
            y = (at.boxes["style:" + s][1] + at.boxes["style:" + s][3]) // 2
            r, on, tint = p(4), s == style, accent(s, self.look)
            d.rectangle((pad, y - r, pad + 2 * r, y + r), fill=tint if on else None, outline=tint, width=max(p(1), 1))
            d.text((pad + p(24), y), s, c["text"] if on else c["dim"], font=f, anchor="lm")
            d.text((right, y), str(i + 1), c["dim"], font=small, anchor="rm")
        y = (at.boxes["letters"][1] + at.boxes["letters"][3]) // 2
        d.text((pad, y), "letters", c["text"], font=f, anchor="lm")
        d.text((pad, at.script[1] - p(TITLE / 2 - 3)), "script", c["dim"], font=small, anchor="lm")
        _, b, e, g = at.boxes["frame"]
        d.text((pad, (b + g) // 2), "light frame" if self.look == "dark" else "dark frame", c["text"], font=f, anchor="lm")
        d.text((e - at.x - pad, (b + g) // 2), "L", c["dim"], font=small, anchor="rm")
        return im

    def button(self, word, key, w, h):
        im, d = self._new(w, h)
        d.text((self.p(PAD), h // 2), word, self.c["text"], font=font(self.p(14)), anchor="lm")
        d.text((w - self.p(PAD), h // 2), key, self.c["dim"], font=font(self.p(12)), anchor="rm")
        return im

    def saving(self, card, size, seconds, whole, story, window, path, name, percent, tint, code=True, credit=True):
        """Every word on the export card, and the small squares."""
        im, d = self._new(card.w, card.h)
        p, c, f, small = card.p, self.c, font(max(card.p(14), 6)), font(max(card.p(12), 6))
        pad, right = p(PAD), card.w - p(PAD)

        def place(box):
            return (box[0] - card.x, box[1] - card.y, box[2] - card.x, box[3] - card.y)

        def square(y, on):
            r = p(5)
            d.rectangle((pad, y - r, pad + 2 * r, y + r), fill=tint if on else None, outline=tint if on else c["dim"], width=max(p(1), 1))

        def long(words, y, rows):
            fit = max(int((right - pad) / f.getlength("M")), 8)
            lines = wrap(words, fit)
            if len(lines) > rows:
                lines = [*lines[:rows - 1], "..." + words[3 - fit:]]
            for i, ln in enumerate(lines):
                d.text((pad, y + p(19) * i), ln, c["text"], font=f, anchor="lm")

        def foot(box, word, key):
            a, b, e, g = place(box)
            d.text((a + pad, (b + g) // 2), word, tint, font=f, anchor="lm")
            d.text((e - pad, (b + g) // 2), key, c["dim"], font=small, anchor="rm")
        title = {"ask": f"save {name} as a video", "busy": f"making a video of {name}", "done": "the video is saved"}[card.step]
        d.text((pad, p(TITLE / 2 + 3)), title, c["dim"], font=small, anchor="lm")
        if card.step == "ask":
            for s, words in SIZES.items():
                _, b, _, g = place(card.boxes["save:size:" + s])
                square((b + g) // 2, s == size)
                d.text((pad + p(24), (b + g) // 2), s, c["text" if s == size else "dim"], font=f, anchor="lm")
                d.text((right, (b + g) // 2), f"{window[0]} x {window[1]}, {words}" if s == "window" else words, c["dim"], font=small, anchor="rm")
            for box, on, words, key in (("save:code", code, "the script types itself", "S"),
                                        ("save:credit", code and credit, "made with asciimuse", "M")):
                _, b, _, g = place(card.boxes[box])
                square((b + g) // 2, on)
                d.text((pad + p(24), (b + g) // 2), words, c["text" if on else "dim"], font=f, anchor="lm")
                d.text((right, (b + g) // 2), key, c["dim"], font=small, anchor="rm")
            _, b, _, g = place(card.boxes["save:length"])
            d.text((pad, (b + g) // 2), "length", c["text"], font=f, anchor="lm")
            d.text((right, (b + g) // 2), f"{seconds:g} s", c["text"], font=f, anchor="rm")
            _, b, _, g = place(card.boxes["save:whole"])
            square((b + g) // 2, whole)
            d.text((pad + p(24), (b + g) // 2), "the whole piece", c["text" if whole else "dim"], font=f, anchor="lm")
            words = f"{story:g} s" if whole or seconds == story else f"lives on after {story:g} s" if seconds > story else "stops before its end"
            d.text((right, (b + g) // 2), words, c["dim"], font=small, anchor="rm")
            _, b, _, _ = place(card.boxes["save:folder"])
            d.text((pad, b + p(15)), "folder", c["dim"], font=small, anchor="lm")
            d.text((right, b + p(15)), "change  D", c["dim"], font=small, anchor="rm")
            long(path, b + p(35), 2)
            foot(card.boxes["save:start"], "make the video", "enter")
        elif card.step == "busy":
            d.text((right, p(TITLE / 2 + 3)), f"{percent}%", c["text"], font=f, anchor="rm")
            d.text((pad, p(TITLE + GAP + SLIDE + 4)), "goes to", c["dim"], font=small, anchor="lm")
            long(path, p(TITLE + GAP + SLIDE + 25), 2)
            foot(card.boxes["save:cancel"], "cancel", "C")
        else:
            long(path, p(TITLE + GAP + 12), 5)
            foot(card.boxes["save:show"], "open the folder", "O")
            foot(card.boxes["save:again"], "another video", "")
        return im

    def text(self, words, w, h, color, size=13, anchor="rm", rows=1):
        im, d = self._new(w, h)
        f = font(self.p(size))
        fit = max(int(w / f.getlength("M")), 8)
        lines = wrap(words, fit)
        if len(lines) > rows:                                # keep the start, and the end where a file name is
            lines = [words[:fit]] if rows == 1 else [*lines[:rows - 1], "..." + words[3 - fit:]]
        for i, ln in enumerate(lines):
            y = h / 2 + self.p(17) * (i - (len(lines) - 1) / 2)
            d.text((w if anchor[0] == "r" else 0, y), ln, color, font=f, anchor=anchor)
        return im

    def rows(self, text):
        a, _, b, _ = self.at.script
        return wrap_code(text, int((b - a - self.p(PAD + 30 + 12)) / font(self.p(13)).getlength("M")))

    def code(self, rows, first, bad):
        """The script, from row `first` on. `bad` is the line with the mistake."""
        a, y0, b, y1 = self.at.script
        im, d = self._new(b - a, y1 - y0)
        p, c, f = self.p, self.c, font(self.p(13))
        tall, wide, left = p(20), f.getlength("M"), p(PAD + 30)
        for i, (number, indent, chars, kinds, line) in enumerate(rows[first:first + im.height // tall]):
            y = i * tall + tall // 2
            if number:
                d.text((p(PAD + 14), y), str(number), c["error" if line == bad else "dim"], font=f, anchor="rm")
            at = 0
            while at < len(chars):
                end = at
                while end < len(chars) and kinds[end] == kinds[at]:
                    end += 1
                kind = kinds[at]
                color = readable(kind, self.look) if kind[0] == "#" else c[kind]
                d.text((left + (indent + at) * wide, y), chars[at:end], color, font=f, anchor="lm")
                at = end
        return im

    def icon(self, name, color):
        """play, pause, restart, previous or next, drawn eight times too big and made smaller, so the edges are smooth."""
        s = self.p(16)
        im = Image.new("L", (s * 8, s * 8))
        d, u = ImageDraw.Draw(im), s * 8 / 16
        if name == "pause":
            for x in (3, 10):
                d.rectangle((x * u, 2 * u, (x + 3) * u, 14 * u), fill=255)
        elif name == "play":
            d.polygon([(3 * u, 1.5 * u), (3 * u, 14.5 * u), (14 * u, 8 * u)], fill=255)
        elif name in ("previous", "next"):
            a, b = (10.5, 5.5) if name == "previous" else (5.5, 10.5)
            d.line([(a * u, 3 * u), (b * u, 8 * u), (a * u, 13 * u)], fill=255, width=round(1.6 * u), joint="curve")
        else:
            d.rectangle((2 * u, 2.5 * u, 4 * u, 13.5 * u), fill=255)
            d.polygon([(14 * u, 2.5 * u), (14 * u, 13.5 * u), (5 * u, 8 * u)], fill=255)
        out = Image.new("RGBA", (s, s), color)
        out.putalpha(im.resize((s, s), Image.Resampling.LANCZOS))
        return out

    def card(self, stem, number, path, w, h):
        """One piece in the gallery: its picture, and its name under it."""
        im, d = self._new(w, h)
        p, c = self.p, self.c
        tall = h - p(30)
        d.rectangle((0, 0, w, tall - 1), fill="#000000")
        try:
            im.paste(Image.open(path).convert("RGB").resize((w, tall), Image.Resampling.LANCZOS), (0, 0))
        except OSError:                                      # not drawn yet, or it cannot be drawn
            d.text((w / 2, tall / 2), "...", COLORS["dark"]["dim"], font=font(p(16)), anchor="mm")
        d.text((0, h - p(13)), wrap(stem, max(int((w - p(24)) / font(p(13)).getlength("M")), 4))[0], c["text"], font=font(p(13)), anchor="lm")
        d.text((w, h - p(13)), str(number), c["dim"], font=font(p(12)), anchor="rm")
        return im

    def state(self, word, w, h, color):
        """What the piece is doing, in one word behind a small square."""
        im, d = self._new(w, h)
        r, y = self.p(3), h // 2
        d.rectangle((0, y - r, 2 * r, y + r), fill=color)
        d.text((self.p(18), y), word, self.c["dim"], font=font(self.p(13)), anchor="lm")
        return im

    def follow(self, on, w, h, color):
        """The box that says whether the piece follows the pointer, with its name and its key."""
        im, d = self._new(w, h)
        p, c, y = self.p, self.c, h // 2
        r, left, thin = p(7), p(PAD), max(p(1), 1)
        d.rectangle((left, y - r, left + 2 * r, y + r), outline=color if on else c["dim"], width=thin)
        if on:
            d.rectangle((left + p(4), y - r + p(4), left + 2 * r - p(4), y + r - p(4)), fill=color)
        d.text((left + p(26), y), "follow pointer", c["text" if on else "dim"], font=font(p(13)), anchor="lm")
        d.text((w - p(PAD), y), "F", c["dim"], font=font(p(12)), anchor="rm")
        return im

    def ramp(self, w, h, color):
        """The letters dial: a few tall marks on the left, many small ones on the right."""
        im, d = self._new(w, h)
        thin, x = max(self.p(1), 1), 0.0
        while x < w:
            t = x / w
            tall = self.p(9 - 6 * t)
            d.rectangle((round(x), h // 2 - tall, round(x) + thin - 1, h // 2 + tall), fill=color)
            x += self.p(14) * (1 - t) + max(self.p(3), 2) * t
        return im

    def mistake(self, text, width):
        """A mistake in the script, over the lower part of the art. The last good picture stays visible."""
        p, f = self.p, font(self.p(14))
        fit = max(int((width - p(40)) / f.getlength("M")), 10)
        first = wrap("This script has a mistake. Showing the last version that worked.", fit)
        lines = [*first, *wrap(text, fit)][:8]
        tall = p(21) * len(lines) + p(24)
        im = Image.new("RGBA", (max(width, 1), tall), self.c["error_back"])
        d = ImageDraw.Draw(im)
        for i, ln in enumerate(lines):
            d.text((p(20), p(22) + p(21) * i), ln, self.c["error" if i < len(first) else "text"], font=f, anchor="lm")
        return im
