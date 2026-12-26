"""What each command does."""
import ast
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..engine.letters import FONT
from ..engine.renderer import Renderer
from ..script import history
from ..script.load import load, source
from ..script.thing import Mistake
from ..script.touch import Touch
from .flashes import MOST, Flashes

WARM = 8            # earlier frames drawn before a still, so letters have settled
SAFE = {"asciimuse", "math", "random", "numpy"}


def still(renderer, scene, t, pointer=None):
    """The picture at second t. Always the same for the same script."""
    renderer.reset()
    w, h = renderer.size
    for i in range(WARM, -1, -1):
        renderer.draw(scene.frame(max(t - i / 60, 0), w / h, pointer))
    return renderer.picture()


DOORS = {"open", "exec", "eval", "compile", "getattr", "globals", "vars", "locals", "breakpoint", "input", "__import__", "__builtins__", "__loader__", "__spec__"}
FILES = {"os", "sys", "subprocess", "ctypes", "ctypeslib", "f2py", "builtins", "modules", "load", "save", "savez", "savez_compressed", "loadtxt", "savetxt", "genfromtxt",
         "fromfile", "tofile", "memmap", "DataSource"}


def strangers(text):
    """Imports and calls that reach outside Asciimuse. It warns about what a script says openly; it is not a wall that nobody can climb."""
    found = set()
    for n in ast.walk(ast.parse(text)):
        if isinstance(n, ast.Import):
            found |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            found |= {n.module.split(".")[0] if n.module else "another file"} | {a.name for a in n.names if a.name in FILES or a.name.startswith("_")}
        elif isinstance(n, ast.Name) and n.id in DOORS:
            found.add(n.id + "()")
        elif isinstance(n, ast.Attribute) and (n.attr in FILES or (n.attr.startswith("_") and n.attr != "__init__")):
            found.add("." + n.attr)
    return sorted(found - SAFE)


def new(a):
    """A finished small piece, to run at once and to change."""
    path = Path(a.script).with_suffix(".py")
    if path.exists():
        raise Mistake(f"{path} is already there. Choose another name.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text((Path(__file__).parent.parent / "starters" / "owl.py").read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
    history.keep(path)
    print(f"{path.resolve()}\nSee it: asciimuse play {path}\nPictures of it: asciimuse look {path}")


def check(a):
    path = Path(a.script)
    odd = []
    if path.exists():
        try:
            odd = strangers(source(path))
        except SyntaxError as e:
            raise Mistake(f"Line {e.lineno} cannot be read by Python: {e.msg}.") from None
    if odd and not a.trust:
        raise Mistake(f"This script also uses {', '.join(odd)}, which can reach outside Asciimuse."
                      " It was not run. Read it first, then add --trust if you are happy with it.")
    scene = load(path)
    r = Renderer.of(scene)
    busy = max(float(still(r, scene, t).std()) for t in np.linspace(0.05, scene.seconds * 0.9, 6))
    notes = [f"Line {t.line[1]}: {type(t).__name__} starts at {t.start}, after the piece ends."
             for t in scene.things if t.start >= scene.seconds]
    flashes = Flashes(30)
    r.reset()
    for i in range(int(scene.seconds * 30)):
        r.draw(scene.frame(i / 30, r.size[0] / r.size[1]))
        flashes.see(r.picture()[::12, ::12].mean(-1) / 255)
    many, when = flashes.worst()
    if many > MOST:
        notes.append(f"It flashes {many:g} times in the second after {when:.1f}. More than {MOST} can harm people with epilepsy: make it slower or softer.")
    if busy < 3:
        notes.append("The picture is almost empty. Is something in front of the camera, and lit?")
    for n in notes:
        print(n)
    print(f"{'OK' if not notes else 'Look at the notes above'}: it draws at six moments of its {scene.seconds:g} seconds, {scene.style} style. "
          "What it looks like, only asciimuse look can tell.")
    return 1 if notes else 0


def look(a):
    scene = load(a.script)
    if a.style:
        scene.set_style(a.style)
    if a.letters is not None:
        scene.set_letters(a.letters)
    try:
        times = [float(v) for v in a.at.split(",")] if a.at else \
            [round(scene.seconds * k, 2) for k in (0.06, 0.18, 0.32, 0.5, 0.7, 0.88)]
    except ValueError:
        raise Mistake("--at needs seconds with commas between them, like --at 0.5,2,6.") from None
    try:
        x, y = (float(v) for v in a.click.split(",")) if a.click else (0, 0)
    except ValueError:
        raise Mistake("--click needs two numbers from -1 to 1 with a comma between them, like --click 0.2,-0.1.") from None
    hand = Touch((x, y), [(.3, x, y)]) if a.click else None
    try:
        near = [float(v) for v in a.zoom.split(",")] if a.zoom else None
        if near and (len(near) != 3 or not 1 <= near[2] <= 20):
            raise ValueError
    except ValueError:
        raise Mistake("--zoom needs x,y,times, like --zoom=0.1,0.4,3. x and y go from -1 to 1, times from 1 to 20.") from None
    scene.live = a.live
    r = Renderer.of(scene)
    w, h = r.size

    def seen(t):
        picture = Image.fromarray(still(r, scene, t, hand))
        if not near:
            return picture
        (w, h), (x, y, times) = r.size, near
        wide, high = w / times, h / times
        left, top = (float(np.clip(c - s / 2, 0, whole - s)) for c, s, whole in (((x + 1) / 2 * w, wide, w), ((1 - y) / 2 * h, high, h)))
        return picture.resize((w, h), Image.Resampling.LANCZOS, box=(left, top, left + wide, top + high))
    if a.each:
        out = Path(a.out) if a.out else Path("out") / (Path(a.script).stem + ".png")
        out.parent.mkdir(parents=True, exist_ok=True)
        for t in times:
            one = out.with_name(f"{out.stem}_{t:g}{out.suffix or '.png'}")
            seen(t).save(one)
            print(one.resolve())
        return
    if not a.large and len(times) > 1:
        w, h = round(w * 0.6), round(h * 0.6)
    across = min(3, len(times))
    down = -(-len(times) // across)
    pad, label = 10, 26
    sheet = Image.new("RGB", (across * (w + pad) + pad, down * (h + label + pad) + pad), "#26262c")
    pen, font = ImageDraw.Draw(sheet), ImageFont.truetype(str(FONT), 17)
    for i, t in enumerate(times):
        x, y = pad + i % across * (w + pad), pad + i // across * (h + label + pad)
        sheet.paste(seen(t).resize((w, h), Image.Resampling.LANCZOS), (x, y + label))
        pen.text((x + 2, y + 2), f"{t:g} s", "#d8d8e0", font=font)
    out = Path(a.out) if a.out else Path("out") / (Path(a.script).stem + ".png")
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    print(out.resolve())


def grey(picture):
    return np.asarray(picture, "f4")[..., :3] @ np.array([.3, .59, .11], "f4")


def fine(g):
    """Only the finest detail: how each dot differs from the four around it."""
    return g[1:-1, 1:-1] - (g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]) / 4


def quality(renderer, scene, t):
    """Is it still a picture once the letters are on it? Returns numbers a test can hold to a limit."""
    shown = still(renderer, scene, t)
    a, b = grey(shown), grey(renderer.drawn())
    levels = np.bincount(renderer.letters().ravel(), minlength=10)
    edges = np.abs(fine(b)) > 12                                             # where the picture has real edges
    return {"likeness": float(np.corrcoef(a.ravel(), b.ravel())[0, 1]),
            "sharpness": float(np.corrcoef(fine(a)[edges], fine(b)[edges])[0, 1]) if edges.sum() > 500 else 0.0,
            "dark": float(np.percentile(a, 2)), "light": float(np.percentile(a, 99)),
            "levels": int((levels[1:] > levels.sum() * .004).sum())}


def glowing(renderer, scene, t):
    """Does it look like one bright thing made of readable letters on black? Returns numbers a test can hold to a limit."""
    a = still(renderer, scene, t).astype("f4")
    top = a.max(-1)
    lit = top > 150
    vivid = (top - a.min(-1))[lit] / top[lit]
    return {"letter": int(scene.cell[1]), "black": float((top < 40).mean()), "lit": float(lit.mean()),
            "vivid": float(np.percentile(vivid, 70)), "kinds": len(np.unique(renderer.letters())),
            "lines": int(renderer.lines().sum())}


def compare(a):
    scene = load(a.script)
    r = Renderer.of(scene)
    t = scene.seconds * .4 if a.at is None else a.at
    ours = still(r, scene, t, (0.0, 0.0))
    try:
        example = Image.open(a.example).convert("RGB")
    except OSError:
        raise Mistake(f"'{a.example}' cannot be opened as a picture.") from None
    (w, h), (ew, eh) = r.size, example.size
    k = max(w / ew, h / eh)                                                  # fill the frame, cut what sticks out
    example = example.resize((round(ew * k), round(eh * k)), Image.Resampling.LANCZOS)
    x, y = (example.width - w) // 2, (example.height - h) // 2
    example = example.crop((x, y, x + w, y + h))
    sheet = Image.new("RGB", (w * 2 + 12, h), "#26262c")
    sheet.paste(example, (0, 0))
    sheet.paste(Image.fromarray(ours), (w + 12, 0))
    out = Path(a.out) if a.out else Path("out") / (Path(a.script).stem + "_compare.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    e = np.asarray(example)
    p, q = (np.asarray(Image.fromarray(v).resize((11, 14), Image.Resampling.BOX), "f4") for v in (e, ours))
    print(f"Colour difference: {np.abs(p - q).mean():.0f} of 255 (under 16 is close)")
    for name, f in (("Darkest", lambda v: np.percentile(grey(v), 2)), ("Middle", lambda v: np.median(grey(v))),
                    ("Brightest", lambda v: np.percentile(grey(v), 99)), ("Fine detail", lambda v: fine(grey(v)).std())):
        print(f"{name}: example {f(e):.0f}, ours {f(ours):.0f}")
    print(out.resolve())


def measure(scene, frames=240):
    """Milliseconds per frame over the whole piece: typical, and at the slowest 5 percent."""
    r = Renderer.of(scene)
    w, h = r.size
    spent = []
    for i in range(-20, frames):
        t = max(i, 0) / frames * scene.seconds
        begin = time.perf_counter()
        r.draw(scene.frame(t, w / h))
        r.ctx.finish()
        if i >= 0:
            spent.append((time.perf_counter() - begin) * 1000)
    r.close()
    return float(np.median(spent)), float(np.percentile(spent, 95))


def speed(a):
    usual, slow = measure(load(a.script))
    print(f"{usual:.1f} ms per frame, {slow:.1f} ms at the slowest moments. 60 frames a second needs under 16.7.")


def score(a):
    from .score import score as go
    go(a)


def play(a):
    from ..window import show
    show(a.script, "light" if a.light else "dark", letters=a.letters)


def export(a):
    from ..export.video import SIGN, size_of, write
    size = size_of(a.size) if a.size else None
    scene = load(a.script)
    if a.style:
        scene.set_style(a.style)
    if a.letters is not None:
        scene.set_letters(a.letters)
    out = Path(a.out or "out")
    if not out.suffix or out.is_dir():                                    # a folder, there already or not
        out = out / (Path(a.script).stem + ".mp4")

    def tell(line, **how):
        try:
            print(line, flush=True, **how)
        except OSError:                          # the window that asked was closed; the video is still made
            pass

    def progress(done, frames):
        if a.progress:
            tell(f"{SIGN}frame {done} {frames}")
        elif sys.stderr.isatty() and (done % 10 == 0 or done == frames):
            tell(f"\r{done * 100 // frames}% of {frames / 60:g} seconds", end="" if done < frames else "\n", file=sys.stderr)
    try:
        path = write(scene, out, size, a.seconds, begin=(lambda part: tell(f"{SIGN}part {part}")) if a.progress else None,
                     progress=progress, code=None if a.art_only else a.script, credit=not a.no_credit)
    except KeyboardInterrupt:
        print("Cancelled. Nothing was saved.", file=sys.stderr)
        return 1
    if path.name != out.name:
        tell(f"{out.name} is already there, so this one is called {path.name}.")
    tell(f"{SIGN}saved {path.resolve()}" if a.progress else path.resolve())
    return 0


def undo(a):
    history.undo(a.script)
    print(f"{a.script} is back to the version before.")
