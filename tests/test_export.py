"""Exporting: names, sizes, lengths, remembered choices and cancelling, from the command line and from a hidden window."""
import json
import time
from pathlib import Path

import av
import numpy as np
import pytest

from asciimuse import Mistake
from asciimuse.commands import main
from asciimuse.export import video
from asciimuse.script.load import load
from asciimuse.window.saving import Choices

GOOD = "from asciimuse import *\nscene = Scene(seconds=2)\nscene.add(Cube(at=(0, 1, 0), birth='none'))\nscene.ending('dissolve')\nscene.play()\n"


@pytest.fixture
def script(tmp_path):
    p = tmp_path / "piece.py"
    p.write_text(GOOD, encoding="utf-8")
    return p


@pytest.fixture
def window(script, tmp_path, monkeypatch):
    from asciimuse.window.window import Window
    monkeypatch.chdir(tmp_path)
    try:
        w = Window(script, visible=False)
    except Mistake as e:
        pytest.skip(str(e))
    w._mouse = lambda: (-9, -9)
    yield w
    if w.job:
        w.job.cancel()
    w.close()


def facts(path):
    with av.open(str(path)) as box:
        s = box.streams.video[0]
        return s.codec_context.width, s.codec_context.height, s.frames


def draw(w):
    fbo = w.ctx.framebuffer([w.ctx.texture((w.w, w.h), 3)])
    w.paint(fbo)
    return np.frombuffer(fbo.read(components=3, alignment=1), "u1").reshape(w.h, w.w, 3)[::-1]


def until(w, ready, seconds=90):
    """Let the window live until something is so."""
    end = time.monotonic() + seconds
    while not ready():
        assert time.monotonic() < end, w.note
        w.step(1 / 60)
        time.sleep(.005)


def test_an_export_never_replaces_a_file(script, tmp_path, capsys):
    goal = tmp_path / "v.mp4"
    goal.write_bytes(b"mine")
    ask = ["export", str(script), "--out", str(goal), "--seconds", "0.1", "--size", "200x100"]
    assert main(ask) == 0
    said = capsys.readouterr().out
    assert "v.mp4 is already there" in said and said.strip().endswith("v-2.mp4")
    assert main(ask) == 0
    assert goal.read_bytes() == b"mine" and facts(tmp_path / "v-2.mp4") == facts(tmp_path / "v-3.mp4") == (200, 100, 6)
    assert not list(tmp_path.glob("*.part"))


def test_the_usual_folder_and_a_folder_as_goal(script, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    short = ["--seconds", "0.05", "--size", "200x100"]
    assert main(["export", str(script), *short]) == main(["export", str(script), *short]) == 0
    assert {p.name for p in (tmp_path / "out").iterdir()} == {"piece.mp4", "piece-2.mp4"}
    assert main(["export", str(script), "--out", str(tmp_path), *short]) == 0
    assert (tmp_path / "piece.mp4").exists()


def test_a_folder_that_is_not_there_yet_is_made(script, tmp_path):
    assert main(["export", str(script), "--seconds", "0.1", "--out", str(tmp_path / "new" / "clips")]) == 0
    assert (tmp_path / "new" / "clips" / "piece.mp4").exists()


def test_a_name_taken_while_the_video_was_made(tmp_path):
    part, goal = tmp_path / "x.part", tmp_path / "x.mp4"
    part.write_bytes(b"new")
    goal.write_bytes(b"old")
    assert video.settle(part, goal) == tmp_path / "x-2.mp4"
    assert goal.read_bytes() == b"old" and (tmp_path / "x-2.mp4").read_bytes() == b"new" and not part.exists()


@pytest.mark.parametrize("name, size", video.SIZES.items())
def test_sizes(script, tmp_path, name, size):
    out = tmp_path / "v.mp4"
    assert main(["export", str(script), "--out", str(out), "--size", name, "--seconds", "0.1", "--letters", "35"]) == 0
    assert facts(out) == (*size, 6)


def test_the_whole_subject_stays_in_view(script):
    """As wide in a tall video as in the usual one, and as high in a wide one."""
    def reach(size):
        scene = load(script)
        r = video.fit(scene, size)
        r.draw(scene.frame(.5, r.size[0] / r.size[1]))
        lit = video.cut(r.picture(), size or r.size).max(-1) > 90
        r.close()
        return np.ptp(np.flatnonzero(lit.any(0))), np.ptp(np.flatnonzero(lit.any(1)))
    usual = reach(None)
    assert reach((1080, 1920)) == pytest.approx(usual, rel=.08)
    assert np.divide(reach((1920, 1080)), 1080 / 1152) == pytest.approx(usual, rel=.08)


def test_lengths(script, tmp_path):
    """The whole piece ends as written. A longer video goes on live, a shorter one stops without half an ending."""
    def at_end(seconds):
        scene = load(script)
        long = video.last(scene, seconds)
        return long, scene.live, "end" in scene.finish(long - 1 / 60)
    assert at_end(None) == at_end(2) == (2, False, True)
    assert at_end(1.7) == (1.7, False, False)
    assert at_end(3) == (3, True, False)
    out = tmp_path / "v.mp4"
    assert main(["export", str(script), "--out", str(out), "--size", "200x200", "--seconds", "3", "--art-only"]) == 0
    assert facts(out) == (200, 200, 180)
    with av.open(str(out)) as box:
        *_, final = box.decode(video=0)
    assert final.to_ndarray(format="rgb24").max() > 150              # still there, a second after its story


@pytest.mark.parametrize("wrong", [["--size", "huge"], ["--size", "20x20"], ["--seconds", "0"], ["--seconds", "nan"],
                                   ["--seconds", "601"], ["--out", "v.gif"]])
def test_wrong_choices_are_told(script, tmp_path, monkeypatch, capsys, wrong):
    monkeypatch.chdir(tmp_path)
    assert main(["export", str(script), *wrong]) == 1
    assert "Mistake:" in capsys.readouterr().err and not list(tmp_path.rglob("*.part")) and not list(tmp_path.rglob("*.mp4"))


@pytest.mark.parametrize("stop", [KeyboardInterrupt, OSError(28, "No space left on device")])
def test_a_stopped_export_leaves_nothing(script, tmp_path, monkeypatch, capsys, stop):
    from asciimuse.engine.renderer import Renderer
    drawn, picture = [], Renderer.picture

    def broken(self):
        drawn.append(1)
        if len(drawn) == 5:
            raise stop
        return picture(self)
    monkeypatch.setattr(Renderer, "picture", broken)
    assert main(["export", str(script), "--out", str(tmp_path / "v.mp4")]) == 1
    assert len(drawn) == 5 and {p.name for p in tmp_path.iterdir()} == {"piece.py"}
    assert ("Cancelled" in (said := capsys.readouterr().err)) or "No space left" in said


def test_choices_are_remembered(tmp_path):
    now = Choices(tmp_path)
    assert (now.size, now.seconds, now.folder) == ("tall", None, Path("out").resolve())
    now.size, now.seconds, now.folder = "wide", 12, tmp_path / "vidéos"
    now.keep()
    again = Choices(tmp_path)
    assert (again.size, again.seconds, again.folder) == ("wide", 12, tmp_path / "vidéos")
    for odd in ("{", "[]", '{"size": "huge", "seconds": "x", "folder": 3}', '{"seconds": true}'):
        now.file.write_text(odd, encoding="utf-8")
        again = Choices(tmp_path)
        assert (again.size, again.seconds, again.folder) == ("tall", None, Path("out").resolve())


def test_the_card_exports_with_the_choices(window, tmp_path, monkeypatch):
    import glfw

    from asciimuse.window import window as module
    shown = []
    monkeypatch.setattr(module, "reveal", shown.append)
    plain = draw(window)
    window.key(glfw.KEY_E)
    assert window.asking and window.job is None                      # nothing is made before it is asked
    for _ in range(40):
        window.step(1 / 60)
    assert np.abs(draw(window).astype(int) - plain).mean() > 1
    for name, (a, b, c, d) in window.card.boxes.items():
        assert 0 <= a < c <= window.at.x and 0 <= b < d <= window.h - window.at.bar
        assert window.at.hit((a + c) / 2, (b + d) / 2)[0] == name
    window.key(glfw.KEY_DOWN)
    assert window.choices.size == "square"
    window.do("save:length", 0)
    window.key(glfw.KEY_RIGHT)
    window.key(glfw.KEY_LEFT)
    assert window.choices.seconds == 1
    window.choices.folder = tmp_path / "my videos"
    window.key(glfw.KEY_ENTER)
    until(window, lambda: window.job.done > 0)
    before = window.t
    window.step(1 / 60)
    draw(window)
    assert window.t > before and window.card.step == "busy" and "save:cancel" in window.at.boxes      # the art goes on
    until(window, lambda: window.job is None)
    made = tmp_path / "my videos" / "piece.mp4"
    assert facts(made) == (1080, 1080, 60)
    assert window.saved_as == made and str(made) in window.note and window.card.step == "done"
    draw(window)
    window.key(glfw.KEY_O)
    assert shown == [made]
    kept = json.loads((tmp_path / ".history" / "export.json").read_text(encoding="utf-8"))
    assert kept == {"size": "square", "seconds": 1, "folder": str(tmp_path / "my videos"), "code": True, "credit": True}
    window.do("save:again")
    assert window.card.step == "ask"
    window.do("save:start")
    window.do("export")                                              # closed: the export goes on, and E shows where it went
    until(window, lambda: window.job is None)
    window.do("export")
    assert window.card.step == "done" and window.saved_as == made.with_name("piece-2.mp4")
    window.do("export")
    window.do("export")
    assert window.card.step == "ask"
    window.key(glfw.KEY_ESCAPE)
    assert not window.asking and not glfw.window_should_close(window.win)


def test_cancelling_leaves_no_file(window, tmp_path):
    import glfw
    window.do("export")
    window.choices.seconds = 60
    window.do("save:start")
    until(window, lambda: window.job.done > 0)
    assert len(list((tmp_path / "out").iterdir())) == 1              # only the unfinished one, under another name
    assert not (tmp_path / "out" / "piece.mp4").exists()
    window.key(glfw.KEY_C)
    until(window, lambda: window.job is None, 10)
    assert "cancelled" in window.note and not list((tmp_path / "out").iterdir())
    assert window.card.step == "ask"


def test_a_failed_export_says_why(window, script, tmp_path):
    (tmp_path / "file").write_text("x")
    window.choices.folder = tmp_path / "file"
    window.do("save:start")
    until(window, lambda: window.job is None)
    assert "export failed" in window.note and "Nothing can be saved" in window.note


def test_as_the_window_is_now(window, tmp_path):
    size = tuple(v // 2 * 2 for v in window.renderer.size)
    window.choices.size, window.choices.seconds = "window", 1
    window.do("save:start")
    until(window, lambda: window.job is None)
    assert facts(tmp_path / "out" / "piece.mp4") == (*size, 60)


def test_the_folder_window_answers_later(window, tmp_path, monkeypatch):
    import subprocess
    import sys

    from asciimuse.window import window as module
    answers = [str(tmp_path / "there"), ""]
    monkeypatch.setattr(module, "ask_folder", lambda now: subprocess.Popen(
        [sys.executable, "-c", f"print({answers.pop(0)!r})"], stdout=subprocess.PIPE, encoding="utf-8"))
    for _ in range(2):                                               # the second time it is closed without a choice
        window.do("save:folder")
        until(window, lambda: window.picker is None)
        assert window.choices.folder == tmp_path / "there"


def test_the_card_in_a_small_window(window):
    import glfw
    glfw.set_window_size(window.win, 420, 400)
    glfw.poll_events()
    window._size()
    window.do("export")
    window.step(1)
    for step in ("ask", "done"):
        window.saved_as = window.path if step == "done" else None
        window._cards()
        assert window.card.step == step and window.card.y >= 0 and window.card.y + window.card.h <= window.h - window.at.bar
        draw(window)
