"""The other pieces in the same folder: which there are, a small picture of each, and where the pictures stand in the gallery.

The pictures are drawn by a second, unhurried copy of Asciimuse, so the art in the window keeps moving. They are kept
until a script changes. A script nobody has opened on this computer is never run for its picture. Run as a program, this file is that second copy: python -m asciimuse.window.pieces folder
"""
import hashlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from ..script import history

WIDE = 480                                   # of the stored pictures; the window makes them fit


def pieces(folder):
    """Every script in the folder that shows a piece."""
    found = []
    for path in sorted(Path(folder).glob("*.py")):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if "asciimuse" in text and ".play(" in text:
            found.append(path)
    return found


def picture_of(path):
    """Where the picture of this version of the script is kept."""
    path = Path(path).resolve()
    return path.parent / ".history" / "pictures" / f"{path.stem}-{hashlib.sha1(path.read_bytes()).hexdigest()[:12]}.png"


def paint_all(folder):
    """Start making the pictures that are not there yet. Returns the running program, or None."""
    if all(picture_of(p).exists() for p in pieces(folder) if history.opened(p)):
        return None
    calm = subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 0
    return subprocess.Popen([sys.executable, "-P", "-m", "asciimuse.window.pieces", str(folder)], creationflags=calm,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def places(count, area, p, first=0):
    """Where each card stands: {number: (left, top, right, bottom)}, and how many rows do not fit.

    area is (left, top, right, bottom), p turns sizes into dots, first is the top row in view."""
    left, top, right, bottom = area
    gap, label = p(18), p(30)
    for across in range(2, 9):
        wide = (right - left - gap * (across + 1)) // across
        tall = round(wide * 16 / 15) + label
        rows, fit = -(-count // across), max((bottom - top - gap) // (tall + gap), 1)
        if rows <= fit or (right - left - gap * (across + 2)) // (across + 1) < p(150):
            break
    over = max(rows - fit, 0)
    first = min(max(first, 0), over)
    used = min(rows, fit) * (tall + gap) - gap
    y0 = top + max((bottom - top - used) // 2, gap)
    out = {}
    for i in range(count):
        row, col = divmod(i, across)
        if first <= row < first + fit:
            x, y = left + gap + col * (wide + gap), y0 + (row - first) * (tall + gap)
            out[i] = (x, y, x + wide, y + tall)
    return out, across, over


def paint(path, out):
    """Three moments of the piece, and the one with the most to see is kept."""
    from ..commands.tools import still, strangers
    from ..engine.renderer import Renderer
    from ..script.load import load, source
    if not history.opened(path) or strangers(source(path)):       # nobody asked to run this one yet
        return
    scene = load(path)
    r = Renderer.of(scene)
    try:
        shots = [still(r, scene, scene.seconds * k, (0.0, 0.0)) for k in (.35, .5, .65)]
    finally:
        r.close()
    im = Image.fromarray(max(shots, key=lambda a: float(a.std())))
    a = np.asarray(im.resize((WIDE, round(WIDE * im.height / im.width)), Image.Resampling.LANCZOS), "f4")
    a = a * min(max(235 / max(np.percentile(a.max(-1), 99), 1), 1), 1.8)       # tiny letters melt together and get darker
    for old in out.parent.glob(f"{path.stem}-*.png"):
        if len(old.stem) == len(path.stem) + 13:
            old.unlink()
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_suffix(".part")
    Image.fromarray(a.clip(0, 255).astype("u1")).save(part, "PNG")
    part.replace(out)                                          # it appears whole, never half written


if __name__ == "__main__":
    for piece in pieces(sys.argv[1]):
        goal = picture_of(piece)
        if not goal.exists():
            try:
                paint(piece, goal)
            except Exception as e:                             # noqa: BLE001  one broken script must not stop the others
                print(f"{piece.name}: {e}", file=sys.stderr)
