"""The score sheet: one piece beside its example clip, and what can be measured about both.

Everything is measured on the picture shrunk until a letter is about one dot. What is left then are the forms, and that is
where a piece is strong or weak. No number here ranks pieces the way an eye does (tried on all nine, 2026-12-24): the busy city
has more detail than the eye. They say where to look, not what is good. A clip filmed from a screen is a little softer than ours, so its numbers are a floor.
"""
import json
from itertools import pairwise
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..engine.letters import FONT
from ..engine.renderer import Renderer
from ..script.load import load
from ..script.thing import Mistake
from .tools import measure, still

CLIPS = Path("out/base/clips.json")          # private: the clips are for measuring and are never put in the repository
MOMENTS = (.15, .40, .65, .92)
TALL = 100                                   # dots from top to bottom of the picture that is measured
ROWS = (("detail", "form inside the shapes", "{:.2f}"), ("flow", "lines that run together", "{:.2f}"), ("shadow", "share of dark parts", "{:.0%}"), ("body", "share of middle tones", "{:.0%}"),
        ("hot", "share of bright parts", "{:.0%}"), ("shades", "different shades", "{:.0f}"), ("focus", "one place to look", "{:.2f}"),
        ("black", "empty black", "{:.0%}"), ("story", "change over time", "{:.2f}"))


def small(picture):
    im = Image.fromarray(picture)
    return np.asarray(im.resize((max(round(TALL * im.width / im.height), 8), TALL), Image.Resampling.BOX), "f4") / 255


def light(a):
    return a @ np.array([.3, .59, .11], "f4")


def soften(g, n):
    """The average of the (2n + 1) by (2n + 1) dots around each dot."""
    p = np.pad(g, n + 1, "edge").cumsum(0).cumsum(1)
    w = 2 * n + 1
    return (p[w:, w:] - p[:-w, w:] - p[w:, :-w] + p[:-w, :-w])[:g.shape[0], :g.shape[1]] / w ** 2


def forms(picture):
    """What one moment is made of."""
    a = small(picture)
    g = light(a)
    top = max(float(np.percentile(g, 99.5)), 1e-3)
    g, lit = g / top, g / top > .10
    if lit.sum() < 30:
        return dict.fromkeys(("detail", "flow", "shadow", "body", "hot", "shades", "focus"), 0.0) | {"black": 1.0}
    # Form is what differs from its surroundings two to five dots away. Differences next door are the letters themselves.
    part = np.abs(soften(g, 1) - soften(g, 4))
    inside = soften(lit.astype("f4"), 3) > .85                               # not the outline against the black
    detail = float((part[inside] / (soften(g, 4)[inside] + .08)).mean()) if inside.sum() > 30 else 0.0
    # Do neighbouring slopes point the same way? High for veins, lashes and folds, low for speckle.
    dy, dx = np.gradient(soften(g, 1))
    p, q, r = (soften(v, 4) for v in (dx * dx, dy * dy, dx * dy))
    strong = np.sqrt(np.maximum(p + q, 0)) * inside
    flow = float((np.sqrt((p - q) ** 2 + 4 * r * r) / (p + q + 1e-6) * strong).sum() / (strong.sum() + 1e-6))
    rgb = a[lit] / a[lit].max(1, keepdims=True)
    most, least = rgb.max(1), rgb.min(1)
    hue = np.argmax(rgb, 1) * 4 + (np.sort(rgb, 1)[:, 1] * 3.99).astype(int)
    kinds = np.bincount(np.where(most - least < .2, 12, hue) * 3 + np.digitize(g[lit], (.33, .70)), minlength=39)
    blocks = soften(g * (.3 + part), 12)
    return {"detail": detail, "flow": flow, "shadow": float((g[lit] < .33).mean()), "body": float(((g[lit] >= .33) & (g[lit] < .70)).mean()),
            "hot": float((g[lit] >= .70).mean()), "shades": float((kinds > lit.sum() * .01).sum()),
            "focus": float(blocks.max() / (blocks.mean() + 1e-4)), "black": float((g < .06).mean())}


def judged(pictures):
    """The middle of what the moments give, and how much changes between them."""
    each = [forms(p) for p in pictures]
    seen = [e for e in each if e["black"] < .97] or each
    out = {k: float(np.median([e[k] for e in seen])) for k in seen[0]}
    g = [light(small(p)) for p in pictures]
    out["story"] = float(np.mean([np.abs(a - b).mean() / (max(a.mean(), b.mean()) + .01) for a, b in pairwise(g)]))
    return out


def clip(name):
    """Pictures of the four moments of an example clip, only the part with the art."""
    import av
    known = json.loads(CLIPS.read_text(encoding="utf-8")) if CLIPS.exists() else {}
    if name not in known and not Path(name).exists():
        raise Mistake(f"There is no example clip called '{name}'. Known here: {', '.join(known) or 'none'}. A path to a video works too.")
    c = known.get(name, {"file": name})
    path = CLIPS.parent / c["file"] if name in known else Path(name)
    x0, y0, x1, y1 = c.get("box", (0, 0, 1, 1))
    first, last = c.get("part", (0, 1))
    with av.open(str(path)) as v:
        frames = [f.to_ndarray(format="rgb24") for f in v.decode(video=0)]
    out = []
    for m in MOMENTS:
        f = frames[min(int(len(frames) * (first + (last - first) * m)), len(frames) - 1)]
        h, w = f.shape[:2]
        out.append(f[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)].copy())
    return out


def greys(picture):
    """Only shadow, body and light. A piece that cannot be read like this is weak underneath."""
    g = light(small(picture))
    g = g / max(np.percentile(g, 99.5), 1e-3)
    return Image.fromarray(np.choose(np.digitize(g, (.10, .33, .70)), (0, 70, 150, 255)).astype("u1")).convert("RGB")


def closest(picture, size=.30):
    """The two parts with the most to see, cut out at full size."""
    a = light(small(picture))
    h, w = a.shape
    n = round(TALL * size / 2)
    part, out = soften(np.abs(soften(a, 1) - soften(a, 4)), n), []
    H, W = picture.shape[:2]
    for _ in range(2):
        j, i = np.unravel_index(np.argmax(part), part.shape)
        j, i = np.clip(j, n, h - n), np.clip(i, n, w - n)
        y, x, r = int(j / h * H), int(i / w * W), int(size / 2 * H)
        out.append(Image.fromarray(picture[max(y - r, 0):y + r, max(x - r, 0):x + r]))
        part[max(j - 2 * n, 0):j + 2 * n, max(i - 2 * n, 0):i + 2 * n] = -1
    return out


def sheet(rows, table, title):
    tall, pad = 400, 8
    font, bold = (ImageFont.truetype(str(FONT), s) for s in (18, 26))
    rows = [(name, [im.convert("RGB").resize((round(im.width * tall / im.height), tall), Image.Resampling.LANCZOS if im.height > tall
                                             else Image.Resampling.NEAREST) for im in ims]) for name, ims in rows]
    wide = max(sum(im.width + pad for im in ims) for _, ims in rows) + pad
    out = Image.new("RGB", (max(wide, 1100), 60 + len(rows) * (tall + 34) + 34 + 28 * len(table)), "#17171d")
    pen, y = ImageDraw.Draw(out), 60
    pen.text((pad, 14), title, "#f0f0f6", font=bold)
    for name, ims in rows:
        pen.text((pad, y + 5), name, "#a0a2b4", font=font)
        x = pad
        for im in ims:
            out.paste(im, (x, y + 30))
            x += im.width + pad
        y += tall + 34
    for i, line in enumerate(table):
        for x, words in zip((pad, 340, 500), line, strict=False):
            pen.text((x, y + 12 + i * 28), words, "#f0f0f6" if i else "#a0a2b4", font=font)
    return out


def score(a):
    scene = load(a.script)
    if a.letters is not None:
        scene.set_letters(a.letters)
    r = Renderer.of(scene)
    ours = [still(r, scene, scene.seconds * m, (0.0, 0.0)) for m in MOMENTS]
    r.close()
    best = max(ours[1:], key=lambda p: forms(p)["detail"] * (forms(p)["black"] < .95))
    theirs = clip(a.clip) if a.clip else []
    here, there = judged(ours), judged(theirs) if theirs else {}
    usual, slow = measure(scene, 120)
    lines = len(Path(a.script).read_text(encoding="utf-8").splitlines())
    table = [("", "ours", f"clip: {a.clip}" if theirs else "")]
    table += [(says, how.format(here[k]), how.format(there[k]) if there else "") for k, says, how in ROWS]
    table += [("speed", f"{usual:.1f} ms, slowest {slow:.1f}", ""), ("length of the script", f"{lines} lines", "")]
    rows = [("ours", [Image.fromarray(p) for p in ours])]
    if theirs:
        rows.append(("the clip", [Image.fromarray(p) for p in theirs]))
    near = closest(best)
    if theirs:
        near += closest(theirs[2])                                           # by then the name of the maker has moved out of the way
    rows += [("shadow, body and light only", [greys(p) for p in ours]), ("close by: ours" + (", then the clip" if theirs else ""), near)]
    out = Path(a.out) if a.out else Path("out") / (Path(a.script).stem + "_score.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet(rows, table, Path(a.script).stem).save(out)
    for line in table:
        print("{:26}{:>24}{:>20}".format(*line))
    print(out.resolve())
