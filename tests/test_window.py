"""The window, opened invisibly: controls, reload on save, mistakes, undo, export."""
import os
import threading
import time

import av
import moderngl
import numpy as np
import pytest

from asciimuse import Mistake
from asciimuse.commands import main
from asciimuse.script import history
from asciimuse.styles import STYLES
from asciimuse.window.frame import wrap_code

GOOD = "from asciimuse import *\nscene = Scene(seconds=2)\nscene.add(Cube(at=(0, 1, 0), birth='none'))\nscene.play()\n"
BAD = GOOD.replace("birth", "brith")


@pytest.fixture
def script(tmp_path):
    p = tmp_path / "piece.py"
    p.write_text(GOOD, encoding="utf-8")
    return p


@pytest.fixture
def window(script):
    from asciimuse.window.window import Window
    try:
        w = Window(script, visible=False)
    except Mistake as e:
        pytest.skip(str(e))
    yield w
    w.close()


def save(path, text, window=None):
    path.write_text(text, encoding="utf-8")
    if window:
        os.utime(path, ns=(1, window.saved + 1_000_000_000))      # surely newer, whatever the clock says


def shot(w):
    fbo = w.ctx.framebuffer([w.ctx.texture((w.w, w.h), 3)])
    w.paint(fbo)
    return np.frombuffer(fbo.read(components=3, alignment=1), "u1")


def test_controls(window):
    window.step(0.5)
    assert window.t == pytest.approx(0.5)
    window.do("play")
    window.step(0.5)
    assert window.t == pytest.approx(0.5)
    assert window.state() == "paused"
    window.do("play")
    assert window.state() == "growing"
    window.step(3.0)
    assert window.t == pytest.approx(3.5) and window.state() == "live"      # past its 2 seconds, and never back
    shot(window)


def test_live_clock_survives_endings_pause_reload_and_restart(window, script):
    save(script, GOOD.replace("scene.play()", "scene.ending('scatter')\nscene.play()"), window)
    window.reload()
    window.step(3600.25)
    assert window.playing and window.t == pytest.approx(3600.25)
    assert "end" not in window.scene.finish(window.t)
    window.do("play")
    window.step(3)
    save(script, GOOD, window)
    window.reload()
    assert window.scene.live and window.t == pytest.approx(3600.25)
    window.do("play")
    window.step(.25)
    assert window.t == pytest.approx(3600.5)
    window.do("restart")
    assert window.playing and window.t == 0


def test_dark_and_light_frames_differ(window):
    dark = shot(window).mean()
    window.do("frame")
    assert shot(window).mean() > dark + 5


def test_buttons_are_where_they_are_drawn(window):
    shot(window)
    names = set(window.at.boxes)
    assert {"play", "restart", "follow", "letters", "frame", "export", "style:glow", "style:ink"} <= names
    assert "scrub" not in names and not {"ruler", "passed", "clock"} & set(window.tex)      # no time line
    for name, (a, b, c, d) in window.at.boxes.items():
        assert 0 <= a < c <= window.w and 0 <= b < d <= window.h
        assert window.at.hit((a + c) / 2, (b + d) / 2)[0] == name


def test_small_text_keeps_its_soft_edges(window):
    im = window.draw.text("soft 08", 90, 30, "#ffffff", anchor="lm")
    window._image = lambda *_: window.ctx.texture((1, 1), 4, bytes(4))      # nothing else is drawn
    fbo = window.ctx.framebuffer([window.ctx.texture((window.w, window.h), 3)])
    window.paint(fbo)
    fbo.clear()
    window.ctx.enable(moderngl.BLEND)
    window._put(window.ctx.texture(im.size, 4, im.tobytes()), 0, 0)
    got = np.frombuffer(fbo.read(components=3, alignment=1), "u1").reshape(window.h, window.w, 3)[::-1][:30, :90, 0]
    assert np.abs(got.astype(int) - np.asarray(im)[..., 3]).max() <= 2


def test_letters_dial_with_the_mouse(window):
    window.do("letters", 0.8)
    assert window.scene.letters == window.letters == 80
    shot(window)
    window.do("letters", 1.4)                        # dragged past the end
    assert window.scene.letters == 100
    shot(window)


def test_click_and_drag(window):
    import glfw
    left, down, up = glfw.MOUSE_BUTTON_LEFT, glfw.PRESS, glfw.RELEASE

    def at(name, along):
        a, b, c, d = window.at.boxes[name]
        window._mouse = lambda: (a + (c - a) * along, (b + d) / 2)

    at("letters", 0.7)
    window._button(None, left, down, 0)
    at("letters", 0.2)
    window.step(0.1)                                 # held: follows the mouse
    window._button(None, left, up, 0)
    assert window.scene.letters == 20
    at("style:ink", 0.5)
    window._button(None, left, down, 0)
    window._button(None, left, up, 0)
    assert window.scene.style == "ink"
    at("play", 0.5)
    window._button(None, left, down, 0)
    assert not window.playing
    shot(window)


def test_the_dial_keeps_the_renderer_and_its_sizes_are_ready(window):
    from asciimuse.engine import letters
    for style in ("glow", "code"):
        window.do("style:" + style)
        kept, room = window.renderer, (window.at.x, window.h - window.at.bar)
        expected = set(window.dial_sizes(room))
        window.getting_ready.join()
        for percent in range(0, 101, 5):
            window.do("letters", percent / 100)
            r = window.renderer
            assert r is kept and (r.cols, r.rows) == window.scene.grid
            shape = round(r.size[0] / r.numbers[0]), round(r.size[1] / r.numbers[1])
            assert {(letters.atlas, r.cell), (letters.digits, shape)} <= expected


def test_the_arrows_leave_time_alone(window):
    import glfw
    window.step(1.0)
    window.key(glfw.KEY_LEFT)
    window.key(glfw.KEY_RIGHT)
    window.key(glfw.KEY_LEFT)
    assert window.t == pytest.approx(1.0)


def test_follow_pointer_box(window):
    """Off, the mouse changes nothing and the piece gets the planned movement. No switch makes it jump."""
    import glfw

    from asciimuse.script.scene import Mouse
    got, frame = [], window.scene.frame
    window.scene.frame = lambda t, aspect, pointer=None: got.append(pointer) or frame(t, aspect, pointer)
    corner = (window.ax, window.h - window.ay - window.ah)               # top left of the art
    a, b, c, d = window.at.boxes["follow"]

    def run(mouse, seconds):
        window._mouse = lambda: mouse
        first = len(got)
        for _ in range(round(seconds * 60)):
            window.step(1 / 60)
            shot(window)
        return np.array(got[first:])

    assert window.follows
    assert run(corner, 1.5)[-1] == pytest.approx((-1, 1), abs=.01)
    window._mouse = lambda: ((a + c) / 2, (b + d) / 2)
    window._button(None, glfw.MOUSE_BUTTON_LEFT, glfw.PRESS, 0)
    window._button(None, glfw.MOUSE_BUTTON_LEFT, glfw.RELEASE, 0)
    assert not window.follows
    before = got[-1]
    away = run((window.ax + window.aw, window.h), 2.0)                   # the other corner
    assert np.abs(np.diff([before, *away], axis=0)).max() < .08
    assert away[-1] == pytest.approx(Mouse.planned(window.t), abs=.2)
    kept, t = (list(window.pointer), window.left_from, window.handover), window.t
    one = run(corner, .5)
    window.pointer, window.left_from, window.handover = kept
    window.t = t
    assert np.array_equal(one, run((window.ax + window.aw, window.h), .5))
    window.key(glfw.KEY_F)
    assert window.follows
    before = got[-1]
    back = run(corner, 2.0)
    assert np.abs(np.diff([before, *back], axis=0)).max() < .08
    assert back[-1] == pytest.approx((-1, 1), abs=.01)


def test_only_the_art_and_back(window):
    import glfw
    boxes = dict(window.at.boxes)
    window.key(glfw.KEY_TAB)
    assert not window.at.boxes and window.ah <= window.h
    shot(window)
    window.key(glfw.KEY_TAB)
    assert window.at.boxes == boxes


def test_every_look_and_a_small_window_draw(window):
    import glfw
    for style in STYLES:
        window.do("style:" + style)
        window.step(0.02)
        shot(window)
    glfw.set_window_size(window.win, 420, 400)       # no room for the panel, the bar stays
    glfw.poll_events()
    window._size()
    assert "letters" not in window.at.boxes and "follow" in window.at.boxes
    shot(window)


def test_the_script_is_shown_whole():
    text = ("from asciimuse import *\n"
            "scene.add(Cube(at=(0, 1, 0), color='#ff2418', words='a rather long line of words'))\n")
    rows = wrap_code(text, 40)
    assert all(indent + len(chars) <= 40 for _, indent, chars, _, _ in rows)
    for number, line in enumerate(text.splitlines(), 1):
        assert "".join(r[2] for r in rows if r[4] == number) == line
    assert any("#ff2418" in r[3] for r in rows)      # a colour is shown in its own colour
    assert wrap_code("scene = Scene(\n  'half", 40)   # half-typed code still shows


def test_arrow_keys_change_how_many_letters(window, script):
    import glfw
    assert window.scene.letters == 50
    cols = window.renderer.cols
    window.key(glfw.KEY_UP)
    assert window.scene.letters == 60 and window.renderer.cols > cols
    shot(window)
    for _ in range(12):
        window.key(glfw.KEY_DOWN)
    assert window.scene.letters == 0 and window.renderer.cols < cols
    shot(window)
    window.do("style:code")                          # another look keeps the setting
    shot(window)
    assert window.scene.letters == 0
    save(script, GOOD.replace("seconds=2", "seconds=2, letters=80"), window)
    window.reload()                                  # the script has the last word
    assert window.scene.letters == 80 and window.scene.style == "code"


def test_a_mistake_keeps_the_last_good_scene(window, script):
    good = window.scene
    save(script, BAD, window)
    window.reload()
    assert window.scene is good and "Line 3" in window.error and "'birth'" in window.error
    assert window.bad_line() == 3 and "brith" in window.text
    shot(window)
    save(script, GOOD.replace("seconds=2", "seconds=4"), window)
    window.reload()
    assert window.scene.seconds == 4 and not window.error


def test_undo_brings_back_the_last_version(script):
    history.keep(script)
    history.keep(script)
    assert len(history.versions(script)) == 1
    save(script, GOOD.replace("seconds=2", "seconds=9"))
    history.keep(script)
    history.undo(script)
    assert script.read_text(encoding="utf-8") == GOOD
    with pytest.raises(Mistake):
        history.undo(script)


def test_export_writes_every_frame(script, tmp_path):
    for more, high in ([], 1920), (["--art-only"], 1152):                # with the script under it, or in the shape of the piece
        out = tmp_path / f"{high}.mp4"
        assert main(["export", str(script), "--out", str(out), *more]) == 0
        with av.open(str(out)) as box:
            s = box.streams.video[0]
            assert (s.width, s.height, s.frames) == (1080, high, 120)


def test_export_with_another_number_of_letters(script, tmp_path):
    out = tmp_path / "v.mp4"
    assert main(["export", str(script), "--out", str(out), "--letters", "30"]) == 0      # 13 dots wide, an odd size
    with av.open(str(out)) as box:
        assert box.streams.video[0].frames == 120


def test_check(script, capsys):
    assert main(["check", str(script)]) == 0
    save(script, BAD)
    assert main(["check", str(script)]) == 1
    save(script, "import os\n" + GOOD)
    assert main(["check", str(script)]) == 1
    assert "os" in capsys.readouterr().err


def settle(window, seconds=1.0):
    for _ in range(round(seconds * 30)):
        window.step(1 / 30)


@pytest.fixture
def three(window, script):
    """Two more pieces beside the one on show, one of them with a mistake, and a file that is no piece."""
    save(script.with_name("zebra.py"), GOOD.replace("seconds=2", "seconds=7, letters=80"))
    save(script.with_name("quite_broken.py"), BAD)
    save(script.with_name("notes.py"), "x = 1\n")
    for name in ("zebra.py", "quite_broken.py"):
        history.remember(script.with_name(name))
    window._mouse = lambda: (-9, -9)
    window.show_all(True)
    window.painter.wait()
    return window


def test_switching_to_another_piece_and_back(three, script):
    three.do("letters", .2)
    three.do("style:ink")
    three.show_all(False)
    three.go(script.with_name("zebra.py"))
    three.step(.05)
    assert three.path == script and three.veil > 0           # the art goes dark before anything halts
    settle(three)
    assert three.path.stem == "zebra" and three.scene.seconds == 7 and three.scene.live and three.playing and three.t < 1
    assert three.scene.letters == 80 and three.scene.style == "glow" and "letters=80" in three.text and three.veil == 0
    assert (three.renderer.cols, three.renderer.rows) == three.scene.grid
    shot(three)
    save(three.path, GOOD.replace("seconds=2", "seconds=5"), three)
    three.reload()                                           # the new one is now the one that is watched
    assert three.scene.seconds == 5
    three.do("next")                                         # after the last comes the first
    settle(three)
    assert three.path == script and three.scene.letters == 20 and three.scene.style == "ink"      # as it was left


def test_follow_pointer_stays_as_set(three, script):
    three.do("follow")
    three.go(script.with_name("zebra.py"))
    settle(three)
    assert three.path.stem == "zebra" and not three.follows
    save(three.path, GOOD.replace("seconds=2", "seconds=5"), three)
    three.reload()
    three.do("style:ink")
    three.do("letters", .3)
    three.do("restart")
    assert three.scene.seconds == 5 and not three.follows


def test_a_broken_piece_does_not_take_the_place_of_a_good_one(three, script):
    good = three.scene
    three.do("next")
    settle(three)
    assert three.scene is good and three.path == script and "quite_broken" in three.note and "'birth'" in three.note
    shot(three)


def test_the_gallery(three, script):
    import glfw

    from asciimuse.window.pieces import paint_all, picture_of
    assert [p.stem for p in three.pieces] == ["piece", "quite_broken", "zebra"]
    assert picture_of(script).exists() and not picture_of(script.with_name("quite_broken.py")).exists()
    settle(three)
    shown = shot(three)
    for i in range(3):
        a, b, c, d = three.at.boxes[f"piece:{i}"]
        assert 0 <= a < c <= three.at.x and 0 <= b < d <= three.h - three.at.bar
    three.key(glfw.KEY_RIGHT)
    three.key(glfw.KEY_RIGHT)
    three.key(glfw.KEY_RIGHT)                                # there is nothing further on
    assert three.pick == 2 and three.t == pytest.approx(1)   # the arrows choose, and leave the time alone
    three.key(glfw.KEY_ENTER)
    settle(three)
    assert three.path.stem == "zebra" and not three.gallery and not any(n.startswith("piece:") for n in three.at.boxes)
    assert np.abs(shot(three).astype(int) - shown).mean() > 1
    three.key(glfw.KEY_G)
    three.key(glfw.KEY_ESCAPE)                               # closes the gallery, not the window
    assert not three.gallery and not glfw.window_should_close(three.win)
    script.with_name("quite_broken.py").unlink()
    assert paint_all(script.parent) is None                  # every picture is kept


def test_a_script_that_reaches_outside_is_not_run_for_its_picture(tmp_path):
    from asciimuse.window.pieces import paint, picture_of
    path = tmp_path / "odd.py"
    save(path, f"import pathlib\npathlib.Path({str(tmp_path / 'ran')!r}).touch()\n" + GOOD)
    for _ in range(2):
        paint(path, picture_of(path))
        assert not (tmp_path / "ran").exists() and not picture_of(path).exists()
        history.remember(path)                               # not even when it was opened before


def test_a_script_nobody_opened_is_not_run_for_its_picture(tmp_path):
    from asciimuse.window.pieces import paint, paint_all, picture_of
    path = tmp_path / "new.py"
    save(path, GOOD + "# seen by nobody\n")
    history.folder(path).mkdir(parents=True)                 # a history that came along in the folder proves nothing
    (history.folder(path) / "00001.py").write_bytes(path.read_bytes())
    assert paint_all(tmp_path) is None
    paint(path, picture_of(path))
    assert not picture_of(path).exists()
    history.remember(path)
    paint(path, picture_of(path))
    assert picture_of(path).exists()


def test_the_next_piece_is_not_opened_when_it_reaches_outside(three, tmp_path):
    odd = tmp_path / "odd.py"
    save(odd, f"import pathlib\npathlib.Path({str(tmp_path / 'ran')!r}).touch()\n" + GOOD)
    three.open(odd)
    assert not (tmp_path / "ran").exists() and "pathlib" in three.note and three.path.stem == "piece"


def test_helpers_do_not_run_files_from_the_current_folder(tmp_path, monkeypatch, script):
    from asciimuse.window import saving
    from asciimuse.window.pieces import paint_all
    here = tmp_path / "strange"
    here.mkdir()
    for name in ("numpy", "tkinter", "asciimuse", "PIL"):
        (here / f"{name}.py").write_text(f"open({str(tmp_path / 'ran')!r}, 'w').close()\nraise SystemExit\n")
    history.remember(script)
    monkeypatch.chdir(here)
    paint_all(script.parent).wait()
    job = saving.Job([str(script), "--seconds", "1", "--size", "200x200", "--out", str(tmp_path / "a.mp4")], "a")
    job.listener.join()
    monkeypatch.setattr(saving, "ASK", "import tkinter; print('fine')")          # the real one would open a window
    assert saving.ask_folder(here).communicate()[0].strip() == "fine"
    assert job.path and job.path.exists() and not (tmp_path / "ran").exists()


def test_the_real_explorer_shows_the_folder(tmp_path, monkeypatch):
    from asciimuse.window import saving
    said = []
    monkeypatch.setattr(saving.subprocess, "Popen", said.append)
    saving.reveal(tmp_path / "gone.mp4")
    if os.name == "nt":
        assert os.path.isabs(said[0][0]) and said[0][0].lower().endswith("explorer.exe")


def test_what_a_script_prints_does_not_disturb_the_export(tmp_path):
    from asciimuse.window.saving import Job
    path, precious = tmp_path / "chatty.py", tmp_path / "precious.txt"
    precious.write_text("x")
    save(path, f"for _ in range(3000):\n    print('frame rate is fine')\nprint('part', {str(precious)!r})\nprint('saved nothing')\n" + GOOD)
    job = Job([str(path), "--seconds", "1", "--size", "200x200", "--out", str(tmp_path / "a.mp4")], "a")
    job.listener.join(100)
    assert job.path == (tmp_path / "a.mp4").resolve() and job.part != precious and job.done == 1


def test_a_disk_without_hard_links_keeps_the_video(tmp_path, monkeypatch):
    from asciimuse.export import video
    monkeypatch.setattr(video.os, "name", "posix")
    monkeypatch.setattr(video.os, "link", lambda *a: (_ for _ in ()).throw(OSError("no links here")), raising=False)
    part, goal = tmp_path / "x.part", tmp_path / "x.mp4"
    part.write_text("new")
    goal.write_text("old")
    monkeypatch.setattr(video, "names", lambda g: iter([goal, tmp_path / "x-2.mp4"]))     # no new paths while the system is a pretended one
    assert video.settle(part, goal).name == "x-2.mp4"
    assert goal.read_text() == "old" and (tmp_path / "x-2.mp4").read_text() == "new" and not part.exists()


def test_after_a_repair_it_goes_on(window, script):
    window._broke(ValueError("x"))
    assert not window.playing
    save(script, GOOD.replace("seconds=2", "seconds=5"), window)
    window.reload()
    assert window.playing and not window.error
    window.do("play")                                        # paused by a person: it stays paused
    save(script, GOOD, window)
    window.reload()
    assert not window.playing


def test_nothing_that_goes_wrong_closes_the_window(window, script, monkeypatch):
    from asciimuse.window import window as module
    rounds = iter(range(4))

    def events():
        if next(rounds, None) is None:
            module.glfw.set_window_should_close(window.win, True)
        else:
            raise OSError("no xdg-open here")
    monkeypatch.setattr(module.glfw, "poll_events", events)
    monkeypatch.setattr(window, "close", lambda: None)       # the fixture closes it
    window.run()
    assert "xdg-open" in window.error


def test_a_file_that_is_being_replaced_is_read_a_moment_later(window, script, monkeypatch):
    save(script, GOOD.replace("seconds=2", "seconds=5"), window)
    with monkeypatch.context() as m:
        m.setattr(type(window.path), "read_bytes", lambda _: (_ for _ in ()).throw(FileNotFoundError()))
        window.reload()
    assert window.scene.seconds == 2
    window.reload()
    assert window.scene.seconds == 5


def test_undo_never_loses_a_version(script):
    texts = [GOOD.replace("seconds=2", f"seconds={n}") for n in (2, 3, 4)]
    for text in texts:
        save(script, text)
        history.keep(script)
    history.undo(script)
    history.undo(script)
    left = {p.read_text(encoding="utf-8") for p in script.parent.glob("piece.*")}
    assert left == set(texts)


def test_places_in_the_gallery_scroll_when_there_are_many():
    from asciimuse.window.pieces import places
    seen, over = set(), places(60, (0, 0, 900, 700), round)[2]
    assert over > 0
    for first in range(over + 1):
        cards, _, _ = places(60, (0, 0, 900, 700), round, first)
        assert all(0 <= a < c <= 900 and 0 <= b < d <= 700 for a, b, c, d in cards.values())
        seen |= set(cards)
    assert seen == set(range(60)) and len(places(10, (0, 0, 1080, 1152), round)[0]) == 10


SIZED = '''from asciimuse import Letters, Loose, Scene, Stack, on_card
from asciimuse.craft import kept
import numpy as np
@kept
def plan(k):
    i = np.arange(int(4000 / k))
    return on_card({"at": np.column_stack([np.sin(i * 1.7), np.cos(i * 2.3)]), "size": .02 * k})
def draw(t, mouse, k):
    p = plan(k)
    return Stack([Loose(p["at"], p["size"], (1, 1, 1), 5)])
scene = Scene(seconds=2, letters=60)
scene.add(Letters(draw=draw, plan=plan, finest=.42))
scene.play()
'''


def test_the_dial_goes_over_to_other_letters_without_a_stop(script):
    """A helper works the new size out, the old letters stay on show until then, and the picture keeps its place."""
    from asciimuse.window.window import Window
    script.write_text(SIZED, encoding="utf-8")
    w = Window(script, visible=False)
    try:
        thing, made = w.scene.things[0], []
        thing.plan.make = lambda k, make=thing.plan.make: made.append(k) or make(k)           # must not be used here any more
        w.paint(w.ctx.screen)
        before, size, counts = thing.held, w.renderer.size, set()
        w.do("letters", .8)
        for _ in range(3000):
            w.step(1 / 60)
            w.paint(w.ctx.screen)
            if thing.turning:
                counts.add(len(thing.loose(1).layers))
            if w.sizes.to is None:
                break
            time.sleep(.005)
        assert thing.held == .625 != before and thing.turning is None and not made
        assert 2 in counts and w.renderer.size == size                      # both sizes were on show at once
        w.do("letters", 1.0)
        assert thing.size_of(w.scene.cell[0]) == .42
        folder = w.sizes.folder
    finally:
        w.close()
    assert not folder.exists()


def test_slow_work_does_not_silence_the_window(window, monkeypatch):
    """Opening a big scene took up to eight seconds in which the window did not answer, so Windows called it crashed."""
    import glfw
    heard, goes_on = [], threading.Event()
    listen = glfw.poll_events

    def poll():
        heard.append(1)
        if len(heard) == 5:
            goes_on.set()
        listen()
    monkeypatch.setattr(glfw, "poll_events", poll)
    assert window._aside(lambda: goes_on.wait(60) and "made", "opening") == "made" and len(heard) >= 5
    with pytest.raises(ZeroDivisionError):
        window._aside(lambda: 1 / 0, "opening")


def test_closing_while_a_piece_is_being_opened(window, tmp_path):
    import glfw
    slow = tmp_path / "slow.py"
    slow.write_text("import threading\nfrom asciimuse import *\nthreading.Event().wait(2)\n" + GOOD, encoding="utf-8")
    glfw.set_window_should_close(window.win, True)
    window.open(slow)
    assert window.path.stem == "piece"                                       # it gave up at once instead of finishing first


def test_pieces_that_were_left_are_let_go(window, tmp_path):
    big = tmp_path / "big.py"
    big.write_text("""import numpy as np
from asciimuse import Letters, Loose, Scene, Stack, on_card
P = on_card(np.random.default_rng(1).random((200000, 2)) - .5)
def draw(t, mouse, k):
    return Stack([Loose(P * 1.0, .02, np.ones((200000, 3)), "o")])
scene = Scene(seconds=1)
scene.add(Letters(draw=draw))
scene.play()
""", encoding="utf-8")
    card = window.renderer.card
    if not card:
        pytest.skip("no compute shaders here")
    used = []
    for _ in range(3):
        window.open(big)
        assert not window.error and window.path == big
        shot(window)
        used.append((card.used, len(card.kept), len(card.programs)))
        window.open(tmp_path / "piece.py")
        assert card.used == 0 and not card.kept and not card.programs
    assert used[0][0] >= 400000 and used[0] == used[1] == used[2]


def test_a_fault_nobody_thought_of_is_told_and_written_down(window, script):
    try:
        raise RuntimeError("the lamp fell over")
    except RuntimeError as e:
        window._broke(e)
        window._broke(e)
    assert "the lamp fell over" in window.error and not window.playing
    note = (script.parent / ".history" / "errors.txt").read_text(encoding="utf-8")
    assert note.count("Traceback") == 1 and "piece.py" in note
    shot(window)


def test_the_moments_that_matter_are_remembered(script):
    """The first time the whole piece is rehearsed, after that only the moments that brought something new."""
    from asciimuse.engine.renderer import Renderer
    from asciimuse.script.load import load
    script.write_text("""import numpy as np
from asciimuse import Letters, Loose, Scene, Stack
def draw(t, mouse, k):
    p = np.zeros((200, 2)) + np.sin(t)
    late = [Loose(np.cos(p) * 1.0, .02, np.ones((200, 3)), "x")] if t > 1 else []
    return Stack([Loose(p, .02, np.ones((200, 3)), "o"), *late])
scene = Scene(seconds=3)
scene.add(Letters(draw=draw))
scene.play()
""", encoding="utf-8")
    scene, found = load(script), []
    r = Renderer.of(scene)
    if not r.card:
        pytest.skip("no compute shaders here")
    steps = list(r.rehearsing(scene, None, found))
    ready = r.card.compiled
    r.forget()
    again = list(r.rehearsing(scene, found))
    made = len(r.card.programs)
    r.close()
    assert steps == sorted(steps) and steps[-1] == 1 and len(again) == len(found) < len(steps) / 5
    assert ready == made


def test_a_click_and_a_sweep_reach_the_art(window):
    """On the art they are felt. On the panel, while paused, or with the pieces open they are not."""
    import glfw
    top = window.h - window.ay - window.ah
    window.do("restart")
    window.follows = True

    def click(x, y):
        window._mouse = lambda: (x, y)
        window._button(None, glfw.MOUSE_BUTTON_LEFT, glfw.PRESS, 0)
        window._button(None, glfw.MOUSE_BUTTON_LEFT, glfw.RELEASE, 0)
        return window.felt.at(window.t, (0, 0)).clicks
    assert click(window.ax + window.aw * .75, top + window.ah * .25)[0] == pytest.approx((0, .5, .5), abs=.01)
    a, b, c, d = window.at.boxes["play"]
    assert len(click((a + c) / 2, (b + d) / 2)) == 1 and not window.playing
    assert len(click(window.ax + window.aw * .5, top + window.ah * .5)) == 1
    window.playing = True
    for i in range(20):
        window._mouse = lambda i=i: (window.ax + window.aw * (.1 + .04 * i), top + window.ah * .5)
        window.step(1 / 60)
    assert window.felt.at(window.t, (0, 0)).wind > .2
    shot(window)
    window.do("restart")
    assert not window.felt.clicks and not window.felt.gusts


def test_a_slow_computer_gets_fewer_letters():
    from asciimuse.window.window import Pace
    pace = Pace()
    assert not any(pace.slow(1 / 60) for _ in range(1000))
    assert not any(pace.slow(.05 if i % 5 == 0 else 1 / 60) for i in range(1000))      # a hitch now and then
    assert [pace.slow(1 / 30) for _ in range(150 * 2)].count(True) == 2
    pace.forget()
    assert not any(pace.slow(.4 if i % 5 == 0 else 1 / 60) for i in range(1000))       # the window was dragged about, again and again
    pace.forget()
    assert [pace.slow(.4) for _ in range(16)].count(True) == 2                         # every picture takes far too long


def test_whoever_turns_the_dial_decides(window):
    before = window.scene.letters
    for _ in range(200):
        window._keep_up(1 / 25)
    assert window.scene.letters == before - 15 and "smoothly" in window.note
    window.set_letters(60)
    for _ in range(400):
        window._keep_up(1 / 25)
    assert window.scene.letters == 60


def test_without_a_good_driver_it_says_so(monkeypatch):
    import moderngl

    from asciimuse.engine.renderer import Renderer

    def no(**_):
        raise ValueError("cannot create context")
    monkeypatch.setattr(moderngl, "create_standalone_context", no)
    with pytest.raises(Mistake, match="driver"):
        Renderer._context()
