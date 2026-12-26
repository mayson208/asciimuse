"""Writes a piece to a video file, frame by frame. A slow computer takes longer but loses no quality.

The video is made under another name next to its goal, and gets its real name only when it is whole. So nothing half done
ever stands under the final name, and a file that is already there is never replaced.
"""
import math
import os
import re
import tempfile
from fractions import Fraction
from itertools import count
from pathlib import Path

import av
import numpy as np

from ..engine.renderer import Renderer
from ..script.load import explain
from ..script.thing import Mistake

SIZES = {"tall": (1080, 1920), "square": (1080, 1080), "wide": (1920, 1080)}
KINDS = {".mp4": "mp4", ".mov": "mov", ".mkv": "matroska"}
LONGEST = 600                                    # seconds


def size_of(text):
    """The size in dots for a name, or for something like 1280x720."""
    if text in SIZES:
        return SIZES[text]
    found = re.fullmatch(r"(\d{2,4})x(\d{2,4})", str(text))
    w, h = (int(v) // 2 * 2 for v in found.groups()) if found else (0, 0)            # a video needs even numbers
    if not (100 <= w <= 4096 and 100 <= h <= 4096):
        raise Mistake(f"There is no video size '{text}'. Choose from: {', '.join(SIZES)}, or give one yourself, like 1280x720.")
    return w, h


SIGN = "@asciimuse "                              # begins every line that is meant for another program, so nothing a script prints is taken for one


def names(goal):
    """The name asked for, and then the same with -2, -3 and so on."""
    goal = Path(goal)
    yield goal
    for n in count(2):
        yield goal.with_name(f"{goal.stem}-{n}{goal.suffix}")


def free(goal):
    """The first of those names that no file has yet."""
    return next(p for p in names(goal) if not p.exists())


def settle(part, goal):
    """Give the finished video its name. If another file took that name in the meantime, it gets the next one."""
    for path in names(goal):
        try:
            if os.name == "nt":
                os.rename(part, path)            # refuses when the name is taken
            else:
                with open(path, "x"):            # takes the name, and refuses when it is taken; works on every kind of disk
                    pass
                os.replace(part, path)
            return path
        except FileExistsError:
            continue


def fit(scene, size):
    """A renderer that fills this size. The whole composition stays in view: a taller video shows more above and below it,
    a wider one more to the sides."""
    if size is None:
        return Renderer.of(scene)
    (w, h), (sw, sh) = size, scene.shape
    k = min(w / sw, h / sh)
    cell = max(round(scene.cell[0] * k), 2)
    cols, rows = math.ceil(w / cell), math.ceil(h / (cell * 2))                      # a little too big, `cut` takes the rest off
    wide, tall = cols * cell, rows * cell * 2
    numbers = tuple(round(n * a / (b * k)) for n, a, b in zip(scene.numbers, (wide, tall), scene.shape, strict=True))
    more, view = max((sw / sh) / (wide / tall), 1), scene.camera.view

    def wider(t):
        eye, target, zoom, roll = view(t)
        return eye, target, math.degrees(2 * math.atan(math.tan(math.radians(zoom) / 2) * more)), roll
    scene.camera.view = wider
    return Renderer(None, cols, rows, (cell, cell * 2), numbers=numbers)


def cut(picture, size):
    """The middle of the picture, in exactly this size."""
    h, w = picture.shape[:2]
    x, y = (w - size[0]) // 2, (h - size[1]) // 2
    return picture[y:y + size[1], x:x + size[0]]


def last(scene, seconds):
    """Make the piece fit a length. Longer than its story, it goes on live, as in the window. Shorter, it stops there, and its
    closing effect stays away, because half of one looks like a fault."""
    if seconds is None:
        return scene.seconds
    if not 0 < seconds <= LONGEST:
        raise Mistake(f"A video of {seconds:g} seconds does not work. It lasts more than 0 and at most {LONGEST} seconds.")
    if seconds > scene.seconds:
        scene.live = True
    elif seconds < scene.seconds:
        scene.ending("freeze")
    return seconds


def write(scene, out, size=None, seconds=None, fps=60, quality=17, begin=None, progress=None, code=None, credit=True):
    """Save a video, and return the name it got. Without a size it is the shape of the piece, 1080 x 1152. With `code`, the
    path of the script, that script types itself under the art, or beside it.

    begin(part) hears under which name the video is being made, progress(done, all) hears of every frame."""
    out = Path(out).absolute()
    if out.suffix.lower() not in KINDS:
        raise Mistake(f"A video cannot be saved as '{out.name}'. End the name with .mp4, .mov or .mkv.")
    length = last(scene, seconds)
    frames = max(round(length * fps), 1)
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        handle, part = tempfile.mkstemp(prefix=out.stem + "-", suffix=".part", dir=out.parent)
        os.close(handle)
    except OSError as e:
        raise Mistake(f"Nothing can be saved in the folder {out.parent}. {e.strerror or e}.") from None
    r = None
    try:
        size, room, panel = with_code(scene, size or SIZES["tall"], length, code, credit) if code else (size, size, None)
        if begin:
            begin(part)
        r = fit(scene, room)
        _film(scene, r, part, KINDS[out.suffix.lower()], size or r.size, frames, fps, quality, progress, room or r.size, panel)
        return settle(part, out)
    except OSError as e:
        raise Mistake(f"The video could not be saved in {out.parent}. {e.strerror or e}.") from None
    finally:
        if r:
            r.close()
        Path(part).unlink(missing_ok=True)       # only still there when something went wrong, or it was cancelled


def with_code(scene, size, seconds, script, credit):
    """The size of the video, the room for the art in it, and the panel with where it goes."""
    from .code import Panel, layout
    art, (x, y, w, h) = layout(size)
    text = Path(script).read_text(encoding="utf-8-sig")
    return size, art[2:], (x, y, Panel(text, Path(script).name, (w, h), seconds, scene.style, credit))


def _film(scene, r, part, kind, size, frames, fps, quality, progress, room, panel):
    w, h = r.size
    with av.open(part, "w", format=kind, options={"movflags": "+faststart"} if kind != "matroska" else {}) as box:
        s = box.add_stream("libx264", rate=fps)
        c = s.codec_context
        c.width, c.height, c.pix_fmt, c.time_base = *size, "yuv420p", Fraction(1, fps)
        c.options = {"crf": str(quality), "preset": "medium"}
        for i in range(frames):
            try:
                frame = scene.frame(i / fps, w / h)
            except Exception as e:               # a mistake that only shows while drawing
                raise Mistake(explain(e)) from e
            r.draw(frame)
            whole = cut(r.picture(), room)
            if panel:
                x, y, code = panel
                page = np.zeros((size[1], size[0], 3), "u1")
                page[:room[1], :room[0]] = whole
                side = code.picture(i / fps)
                page[y:y + side.shape[0], x:x + side.shape[1]] = side
                whole = page
            f = av.VideoFrame.from_ndarray(whole.copy(), format="rgb24")
            f.pts = i
            box.mux(s.encode(f))
            if progress:
                progress(i + 1, frames)
        box.mux(s.encode())
