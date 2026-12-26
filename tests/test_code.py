"""The script that types itself in a video."""
import re
from itertools import pairwise
from pathlib import Path

import av
import numpy as np
import pytest

from asciimuse.export.code import MARK, Panel, chosen, layout, passages
from asciimuse.export.video import write
from asciimuse.script.load import load

PIECES = sorted((Path(__file__).parent.parent / "examples").glob("*.py"))
LONG = "\n".join(["import math", "", *[f"def part{i}(t):\n    \"\"\"Part {i}.\"\"\"\n    a = t * {i}\n    return a\n" for i in range(30)],
                  "scene = make()", "scene.play()"])


@pytest.mark.parametrize("path", PIECES, ids=lambda p: p.stem)
def test_every_piece_shows_a_few_lines_in_time(path):
    text, seconds = path.read_text(encoding="utf-8"), load(path).seconds
    said = passages(text, seconds)
    lines = text.split("\n")
    assert 5 <= sum(len(p) for _, _, p in said) <= 24
    assert lines[said[-1][2][-1]] == "scene.play()"
    assert all(a < b for a, b, _ in said) and all(p[1] <= q[0] for p, q in pairwise(said))
    assert said[-1][1] <= seconds * .75                              # then there is time to look
    assert not any(MARK.match(lines[i]) for _, _, p in said for i in p)


def test_without_marks_it_chooses():
    said = chosen(LONG.split("\n"))
    shown = [LONG.split("\n")[i] for p in said for i in p]
    assert 8 <= len(shown) <= 20 and shown[0] == "def part0(t):" and shown[-1] == "scene.play()"
    assert chosen(["x ="] * 40) == [list(range(16))]      # broken code is no reason to stop
    assert chosen(["a = 1", "", "b = 2"]) == [[0, 2]]


def test_marks_and_a_short_video():
    text = "#> 3\nb = 2\nc = 3\n\nd = 4\n#> 1 1\na = 1\nq = 0"
    assert [(a, p) for a, _, p in passages(text, 20)] == [(1.0, [6]), (3.0, [1, 2])]
    assert passages(text, 2)[-1][1] <= 2 * .75


def test_typing_goes_forward_and_ends_with_all_of_it():
    code = Panel(LONG, "x.py", (540, 384), 12)
    counts = [sum(code.shown(t)) for t in np.arange(0, 12, .05)]
    assert counts[0] == 0 and counts == sorted(counts) and max(np.diff(counts)) < 30
    assert counts[-1] == sum(len(LONG.split("\n")[i].strip()) for _, _, p in code.parts for i in p) + \
        sum(len(LONG.split("\n")[i]) - len(LONG.split("\n")[i].lstrip()) for _, _, p in code.parts for i in p)
    far = [code.scrolled(t) for t in np.arange(0, 12, 1 / 60)]
    assert max(np.abs(np.diff(far))) < code.row / 3                  # it glides
    a, b = code.picture(11), code.picture(11 + .53)
    assert a.shape == (384, 540, 3) and (a != b).any()               # the cursor blinks


def test_only_the_credit_goes(tmp_path):
    one, two = (Panel(LONG, "x.py", (540, 384), 12, credit=on).picture(4) for on in (True, False))
    rows, cols = np.nonzero((one != two).any(-1))
    assert rows.max() < 40 and cols.min() > 270


@pytest.mark.parametrize("size", [(1080, 1920), (1080, 1080), (1920, 1080), (200, 100), (100, 100), (100, 300)])
def test_art_and_code_fill_the_video(size):
    (_, _, w, h), (x, y, a, b) = layout(size)
    assert w * h + a * b == size[0] * size[1] and (x, y) in ((w, 0), (0, h))
    assert Panel("scene.play()", "x.py", (a, b), 3).picture(1).shape == (b, a, 3)


def test_the_art_is_the_same_with_and_without_the_script(tmp_path):
    script, seen = PIECES[0].parent / "cube.py", []
    for size, code in (((300, 600), script), ((300, 360), None)):
        out = write(load(script), tmp_path / f"{len(seen)}.mp4", size, .5, quality=1, code=code)     # hardly compressed
        with av.open(str(out)) as box:
            seen.append([f.to_ndarray(format="rgb24") for f in box.decode(video=0)][-1])
    assert seen[0].shape == (600, 300, 3) and seen[1].shape == (360, 300, 3)
    assert np.abs(seen[0][:350].astype(int) - seen[1][:350]).mean() < 2
    assert seen[0][370:].max() > 100                                 # and there is code below it


def test_remarks_are_the_words_of_the_script():
    line = "A = 1" + " " * 60 + "# why"
    assert re.sub(r"\s+", "", line) == "A=1#why"
    assert Panel(line, "x.py", (540, 384), 5).shown(4) == [len("A = 1  # why")]
