"""The promises the engine makes: same second same picture, steady letters, plain mistakes."""
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest

from asciimuse import Ball, ChristmasTree, Cube, Eye, Koi, Letters, Mistake, Scene, Text
from asciimuse.commands import main
from asciimuse.commands.tools import still, strangers
from asciimuse.engine import geo
from asciimuse.engine.card import on_card, worked_out
from asciimuse.engine.renderer import Renderer
from asciimuse.engine.view import look_at, model_matrix, perspective
from asciimuse.script.load import load
from asciimuse.script.thing import Thing
from asciimuse.script.touch import Touch

STILL = Touch((0, 0))

EXAMPLES = sorted((Path(__file__).parent.parent / "examples").glob("*.py"))
WRITTEN_OUT = ("eye", "bouquet", "flower", "lily", "haunted", "car", "city", "phoenix", "koi", "tree", "dna")  # these place every letter themselves, in one long script


@pytest.fixture(scope="module")
def renderer():
    r = Renderer()
    yield r
    r.close()


def cube_scene(**look):
    scene = Scene(seconds=6, **look)
    scene.add(Cube(at=(0, 1, 0), spin=3, turn=20))
    return scene


def write(tmp_path, text):
    p = tmp_path / "piece.py"
    p.write_text(text, encoding="utf-8")
    return p


def test_same_second_gives_the_same_picture(renderer):
    first = still(renderer, cube_scene(), 3)
    still(renderer, cube_scene(style="terminal"), 1)      # something else in between
    assert np.array_equal(first, still(renderer, cube_scene(), 3))


def test_picture_is_the_right_way_up(renderer):
    scene = Scene(seconds=6)
    scene.add(Ball(at=(-1, 2, 0), size=0.5, birth="none"))
    y, x = np.nonzero(renderer_letters(renderer, scene, 2))
    assert y.mean() < renderer.rows / 2 and x.mean() < renderer.cols / 2


def renderer_letters(renderer, scene, t):
    still(renderer, scene, t)
    return renderer.letters()


def test_a_still_scene_does_not_flicker(renderer):
    scene = Scene(seconds=10)
    scene.add(Ball(at=(0, 1, 0), birth="none"))
    before = renderer_letters(renderer, scene, 3)
    for i in range(1, 11):
        renderer.draw(scene.frame(3 + i / 60, renderer.size[0] / renderer.size[1]))
        after = renderer.letters()
        assert (before != after).mean() < 0.01
        before = after


def test_nothing_is_drawn_before_it_starts(renderer):
    scene = Scene(seconds=6)
    scene.add(Cube(at=(0, 1, 0), start=3))
    assert not renderer_letters(renderer, scene, 2).any()
    assert renderer_letters(renderer, scene, 5).any()


@pytest.mark.parametrize("ending", ["loop", "dissolve", "scatter"])
def test_endings_leave_nothing(renderer, ending):
    scene = cube_scene().ending(ending) if ending != "loop" else cube_scene()
    middle, end = still(renderer, scene, 4).mean(), still(renderer, scene, 6).mean()
    assert end < middle * 0.35


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_examples_draw_and_stay_short(renderer, path):
    scene = load(path)
    assert still(renderer, scene, scene.seconds * 0.6).std() > 5
    if path.stem not in WRITTEN_OUT:
        assert len([ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]) <= 40
    assert strangers(path.read_text(encoding="utf-8")) == []


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_examples_hold_to_their_look(path):
    """The quality bar in numbers. A whole picture must stay sharp; everything else must glow on black in readable letters."""
    from asciimuse.commands.tools import glowing, quality
    scene = load(path)
    if scene.style == "glow":
        r = Renderer.of(scene)
        q = glowing(r, scene, scene.seconds * .5)
        r.close()
        # The city and the close-up of the eye fill the frame. Everything else is one thing on black.
        assert q["letter"] >= 12 and q["black"] > {"city": .12, "eye": .25}.get(path.stem, .35) and q["lit"] > .01 and q["vivid"] > .5, q
        along = path.stem in ("lily", *WRITTEN_OUT)                    # their letters lie along bodies and threads instead of edges
        assert path.stem in WRITTEN_OUT or q["kinds"] >= 12, q    # counted on the grid, where these have none
        assert along or q["lines"] > 60, q
        return
    r = Renderer.of(scene)
    q = quality(r, scene, scene.seconds * .6)
    r.close()
    assert q["likeness"] > .90 and q["sharpness"] > .75, q
    assert q["dark"] < 60 and q["light"] > 120 and q["levels"] >= 5, q


@pytest.mark.parametrize("name", WRITTEN_OUT)
def test_nothing_lies_behind_a_written_out_piece(name):
    """The first eye was a painting with numbers laid over it. Now the letters of the script are all there is."""
    scene = load(EXAMPLES[0].parent / f"{name}.py")
    for t in np.linspace(.5, scene.seconds - .5, 9):
        frame = scene.frame(t, 1.0)
        assert all(item.geo() is None for item in frame.items) and not frame.dots and frame.loose
    r = Renderer.of(scene)
    still(r, scene, 6)
    a = r.drawn().max(-1)
    r.close()
    assert (a > 60).mean() < .5                                              # there is black between the letters


def test_the_city_goes_dark_and_comes_back_sign_by_sign():
    """The whole street lit, then nothing at all, then one sign after the other, and the big one last."""
    g = load(EXAMPLES[0].parent / "city.py").things[0].draw.__globals__
    signs = slice(g["S0"], g["S0"] + len(g["SIGNS"]))
    big = slice(g["BIG0"], g["BIG0"] + len(g["WORD"]))

    def lit(t, which):                                                       # over a fifth of a second, for tubes stutter
        return int((np.max([g["levels"](t + q, STILL, g["camera"](t, STILL))[which] for q in np.linspace(0, .2, 13)], 0) > .5).sum())
    assert lit(5, signs) == len(g["SIGNS"]) and lit(5, big) == 0
    assert lit(7.6, signs) == lit(7.6, big) == 0 and g["alive"](7.6) == 0
    back = [lit(t, signs) for t in np.arange(8, 15.1, .5)]
    assert back == sorted(back) and back[0] == 0 and 0 < back[2] < 5 and back[-1] == len(g["SIGNS"])
    assert lit(14.6, big) == 0 and lit(17.5, big) == len(g["WORD"])
    least = [g["levels"](t, STILL, g["camera"](t, STILL))[big].mean() for t in np.arange(g["SECONDS"], g["SECONDS"] + g["AGAIN"], .05)]       # live: a short dip, and it is over
    assert min(least) < .35 and np.mean(np.array(least) < .6) < .05


def test_a_wide_picture_is_filled_to_its_edges(tmp_path):
    """Letters further than 1.5 from the middle used to vanish, so a wide street ended in two straight black edges."""
    street = (EXAMPLES[0].parent / "city.py").read_text(encoding="utf-8")
    scene = load(write(tmp_path, street.replace("letters=70)", 'letters=70, shape="wide")')))
    r = Renderer.of(scene)
    a = still(r, scene, 18).max(-1)
    r.close()
    edge = a.shape[1] // 10
    assert (a[:, :edge] > 60).mean() > .05 and (a[:, -edge:] > 60).mean() > .05


def test_nothing_in_the_city_is_too_near_to_be_hidden():
    """The engine never hides an order of 9000 or more. A crate near the camera was see-through because of that."""
    g = load(EXAMPLES[0].parent / "city.py").things[0].draw.__globals__
    assert g["rank"](np.array([.3, 5, 60, 500])).max() < 9000 and g["rank"](np.array([500.0]))[0] > 0


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda path: path.stem)
def test_live_motion_past_the_export_length(path):
    scene = load(path)
    scene.live = True
    r = Renderer.of(scene)
    try:
        def picture(t):
            frame = scene.frame(t, r.size[0] / r.size[1], (0, 0))
            assert "end" not in frame.finish
            r.reset()
            r.draw(frame)
            return r.picture()

        before, after = picture(scene.seconds - 1 / 60), picture(scene.seconds + 1 / 60)
        assert min(before.std(), after.std()) > 5
        if path.stem in ("cube", "koi"):
            assert np.abs(before.astype(float) - after).mean() < 15
        late, later = picture(3600), picture(3600.5)
        assert late.std() > 5 and not np.array_equal(late, later)
    finally:
        r.close()


@pytest.mark.parametrize(("text", "says"), [
    ("from asciimuse import *\nscene = Scene()\nscene.add(Cube(colour='red'))\nscene.play()", ["Line 3", "'color'"]),
    ("from asciimuse import *\nscene = Scene()\nscene.add(Cubee())\nscene.play()", ["Line 3", "'Cube'"]),
    ("from asciimuse import *\nscene = Scene()\nscene.add(Cube)\nscene.play()", ["Line 3", "Cube()"]),
    ("from asciimuse import *\nscene = Scene()\nscene.camera.orbitt()\nscene.play()", ["Line 3", "'orbit'"]),
    ("from asciimuse import *\nscene = Scene(style='glo')\nscene.play()", ["Line 2", "'glow'"]),
    ("from asciimuse import Cubes", ["'Cube'"]),
    ("from asciimuse import *\nscene = Scene(", ["cannot be read"]),
    ("from asciimuse import *\nscene = Scene()", ["scene.play()"]),
])
def test_mistakes_are_explained(tmp_path, text, says):
    with pytest.raises(Mistake) as e:
        load(write(tmp_path, text))
    for part in says:
        assert part in str(e.value)


@pytest.mark.parametrize("data, says", [(b"\xff\xfe\x00bad", "not a text file"), (b"raise SystemExit(3)", "ends itself"), (None, "a folder")])
def test_what_is_no_script_is_explained(tmp_path, capsys, data, says):
    path = tmp_path / "odd.py"
    path.mkdir() if data is None else path.write_bytes(data)
    assert main(["check", str(path)]) == 1
    assert says in capsys.readouterr().err


def test_undo_works_without_the_window(tmp_path, capsys):
    script = tmp_path / "owl.py"
    assert main(["new", str(script)]) == 0
    first = script.read_bytes()
    script.write_bytes(first.replace(b"SECONDS = 16", b"SECONDS = 12"))
    assert main(["look", str(script), "--at", "1", "--out", str(tmp_path / "a.png")]) == 0
    assert main(["undo", str(script)]) == 0 and script.read_bytes() == first
    script.write_bytes(first + b"\n# more")                                  # changed and not looked at yet
    assert main(["undo", str(script)]) == 0 and script.read_bytes() == first
    assert main(["undo", str(script)]) == 1 and "no earlier version" in capsys.readouterr().err


def test_a_place_where_nothing_can_be_saved(tmp_path, capsys):
    (tmp_path / "file").write_text("x")
    script = Path("examples/cube.py")
    assert main(["look", str(script), "--out", str(tmp_path / "file" / "a.png")]) == 1
    assert "cannot be read or written" in capsys.readouterr().err


def test_strangers_are_noticed():
    assert strangers("import os\nfrom math import pi\nopen('x')") == ["open()", "os"]


@pytest.mark.parametrize(("text", "says"), [
    ("import numpy as np\nnp.load('x')", ".load"), ("from asciimuse.window.saving import subprocess", "subprocess"), ("().__class__.__subclasses__()", ".__class__"),
    ("a = open\na('x')", "open()"), ("from . import x", "another file"), ("getattr(1, 'x')", "getattr()"),
    ("import random\nrandom._os.system('x')", "._os"), ("from random import _os", "_os"), ("import math\nmath.os.remove('x')", ".os"),
    ("import numpy\nnumpy.savetxt('x', [])", ".savetxt")])
def test_back_doors_are_noticed_too(text, says):
    assert says in strangers(text)


def test_a_script_is_judged_by_what_python_reads(tmp_path, capsys):
    hidden = "# coding: utf-7\n# +AAo-import os\nfrom asciimuse import *\nscene = Scene()\nscene.play()\n"      # line 2 is a line break and code
    path = tmp_path / "a.py"
    path.write_text(hidden, encoding="ascii")
    assert main(["check", str(path)]) == 1 and "also uses os" in capsys.readouterr().err
    path.write_text(Path("examples/cube.py").read_text(encoding="utf-8"), encoding="utf-8-sig")                  # with a mark at the front
    assert main(["check", str(path)]) == 0


@pytest.mark.parametrize("path", [*EXAMPLES, Path("src/asciimuse/starters/owl.py")], ids=lambda p: p.stem)
def test_our_own_pieces_need_no_trust(path):
    assert strangers(path.read_text(encoding="utf-8")) == []


def test_lines_are_remembered(tmp_path):
    scene = load(write(tmp_path, "from asciimuse import *\nscene = Scene()\n\nscene.add(Text(text='hi'))\nscene.play()"))
    assert scene.things[0].line[1] == 4


def test_matrices():
    vp = perspective(40, 1) @ look_at((0, 1, 6), (0, 1, 0))
    q = vp @ np.array([0, 1, 0, 1.0])
    assert np.allclose(q[:2] / q[3], 0) and q[3] == pytest.approx(6)
    assert (vp @ np.array([1, 2, 0, 1.0]))[:2].min() > 0
    assert np.allclose(model_matrix((1, 2, 3), 90, 2) @ [1, 0, 0, 1], [1, 2, 1, 1])




def test_text_needs_letters():
    scene = Scene()
    thing = scene.add(Text(text=" "))
    with pytest.raises(Mistake):
        thing.shape(1)


def test_a_painted_thing_is_really_loaded_and_drawn():
    """The painted skin of the eye once went into the wrong field, so it was never loaded."""
    scene = Scene(seconds=9, style="code")
    scene.add(Eye())
    card = scene.frame(6, 2.0).items[0]
    assert card.paint and not card.again


def test_letters_needs_a_function():
    with pytest.raises(Mistake, match="draw=draw"):
        Scene().add(Letters())


def test_letters_go_from_few_and_big_to_many_and_tiny():
    scenes = [Scene(letters=p) for p in range(0, 101, 10)]
    many = [s.grid[0] * s.grid[1] for s in scenes]
    assert many == sorted(set(many)) and many[0] < 1200 and many[-1] > 60000       # every 10 is a real step
    assert scenes[-1].grid == (540, 288) and scenes[-1].cell == (2, 4)
    assert Scene(letters=95).grid == (360, 192)
    assert Scene(letters=62).grid == (154, 82)
    assert all(s.grid[0] * s.cell[0] % 2 == 0 for s in scenes)                     # a video needs an even width
    for wrong in (-1, 101, "small"):
        with pytest.raises(Mistake, match="0"):
            Scene(letters=wrong)


@pytest.mark.parametrize("name", ["tree", "koi", "eye"])
def test_more_letters_really_draw_more(name):
    drawn = []
    for percent in (0, 50, 100):
        ready = {"koi": Koi, "tree": ChristmasTree}.get(name)                # the ready-made ones, not the scenes
        scene = Scene(seconds=12, letters=percent) if ready else load(EXAMPLES[0].parent / f"{name}.py")
        if ready:
            scene.add(ready())
        scene.set_letters(percent)
        r = Renderer.of(scene)
        assert still(r, scene, 6).std() > 5
        drawn.append(scene.grid[0])
        if name == "koi":
            drawn[-1] = len(scene.things[0].fish[0])
        r.close()
    assert drawn[0] * 2 < drawn[1] and drawn[1] * 2 < drawn[2]


class Box(Thing):
    """A plain box without rounded corners. It casts no shadow, so only the gap can darken what is behind it."""
    options: ClassVar[dict] = {"color": "#3377ff"}
    common: ClassVar[dict] = {**Thing.common, "birth": "none"}
    shadow = False

    def shape(self, t):
        return geo.boxes((0, 0, 0), (1, 1, 1), self.rgb(self.color) * .5)


def lines_of(thing, letters=70):
    """How many places inside a shape hold a line, and the signs used, once it stands still."""
    scene = Scene(seconds=10, letters=letters, background="black")
    scene.add(thing)
    scene.camera.place(at=(0, 1, 6), look=(0, 1, 0), zoom=30)
    r = Renderer.of(scene)
    still(r, scene, 5)
    a = np.frombuffer(r.t_cells[r.turn ^ 1][1].read(), "f4").reshape(r.rows, r.cols, 4)[::-1, :, 2]
    signs = r.letters()
    r.close()
    return a < -1.5, signs


def test_a_fold_inside_a_shape_gets_a_line_but_a_flat_wall_does_not():
    """The corner between two walls once vanished, because only the outside of a shape was drawn."""
    corner, signs = lines_of(Box(at=(0, 1, 0), size=1.4, turn=45))
    assert corner.sum() > 20
    down = np.argmax(np.bincount(np.nonzero(corner)[1]))                     # the corner stands upright in the middle
    assert abs(down - corner.shape[1] / 2) < 3
    assert (signs[:, down][corner[:, down]] == ord("|") - 32).mean() > .7
    flat, _ = lines_of(Box(at=(0, 1, 0), size=1.4))
    assert flat.sum() < corner.sum() / 4


def test_what_lies_behind_steps_back():
    """A dark gap keeps two parts of the same colour apart. Only the one behind is darkened."""
    scene = Scene(seconds=10, letters=70, background="black", light="studio")
    scene.add(Box(at=(0, 1, -2), size=5))
    scene.camera.place(at=(0, 1, 6), look=(0, 1, 0), zoom=34)

    def drawn():
        r = Renderer.of(scene)
        still(r, scene, 5)
        a = r.drawn().astype(int).max(-1)
        r.close()
        return a
    alone = drawn()
    scene.add(Box(at=(0, 1, 1), size=1))
    both = drawn()
    h, w = both.shape
    front = both[h // 2]
    left = next(x for x in range(w // 2, 0, -1) if front[x] < alone[h // 2, x] * .5)  # first dark dot beside the small cube
    assert w * .25 < left < w * .48
    assert front[left - scene.cell[0] * 5] > alone[h // 2, left - scene.cell[0] * 5] * .8  # further away it is lit again


@pytest.mark.parametrize("name", ["tree", "koi", "eye"])
def test_another_letter_size_on_the_same_renderer_gives_the_same_picture(name):
    scene = load(EXAMPLES[0].parent / f"{name}.py")
    scene.set_letters(30)
    r = Renderer.of(scene)
    still(r, scene, 5)
    for percent in (100, 60):                                                # 100 also changes how finely it draws
        scene.set_letters(percent)
        r.resize(*scene.grid, scene.cell, scene.numbers)
        fresh = Renderer(r.ctx, *scene.grid, scene.cell, numbers=scene.numbers)
        assert np.array_equal(still(r, scene, 5), still(fresh, scene, 5))
    r.close()


def test_black_is_really_black():
    scene = Scene(seconds=6, background="black")
    scene.add(Ball(at=(0, 1, 0), size=.4, birth="none"))
    r = Renderer.of(scene)
    assert still(r, scene, 3)[:60, :60].max() == 0
    r.close()


def test_the_lily_wakes_the_lotus_and_they_change_places():
    """The reflection sleeps until the light has fallen into it. Then the two worlds turn over, again and again."""
    scene = load(EXAMPLES[0].parent / "lily.py")
    script = scene.things[0].draw.__globals__
    r = Renderer.of(scene)

    def blue(t):
        a = still(r, scene, t).astype(int)[scene.cell[1] * scene.grid[1] // 2:]
        return int(((a[..., 2] > 120) & (a[..., 2] > a[..., 0] + 30)).sum())
    asleep = script["RAIN"] + script["FALL"]
    assert script["awake"](asleep) == 0 and script["awake"](script["SWAP"]) == 1
    assert blue(asleep - .3) * 2 < blue(script["SWAP"] - .1)
    r.close()

    def heights(t):
        """How high the lily and the lotus stand on the screen."""
        ways, _ = script["worlds"](t, STILL)
        return [script["turned"](script["top"](j, t)[None], *ways[j])[0, 1] for j in (0, 1)]
    turn, again = script["SWAP"], script["ROUND"]
    for t, first in ((turn - .1, True), (turn + again - .1, False), (turn + 2 * again - .1, True), (3600.0, None)):
        lily, lotus = heights(t)
        assert abs(lily) > .4 and abs(lotus) > .4 and lily * lotus < 0       # one in the air, one under the water
        assert first is None or (lily > 0) == first


def test_the_bouquet_opens_one_by_one_and_its_petals_land_as_words():
    scene = load(EXAMPLES[0].parent / "bouquet.py")
    script = scene.things[0].draw.__globals__
    heads, goal, start = script["HEAD"], script["GOAL"], script["GUST"]
    assert len(set(script["OPENS"])) == len(heads)                           # no two flowers open together
    landed, _, there, _ = script["flight"](start + 5, heads)
    assert np.allclose(landed[:, :2], goal[:, :2], atol=1e-6) and np.all(there == 1)
    assert np.all(script["flight"](start + 10, heads)[2] == 0)               # the next gust has swept them away
    again = script["flight"](start + script["ROUND"] + 5, heads)[0]
    assert np.allclose(again, landed)                                        # and later they are written once more


def test_the_house_goes_dark_and_then_wakes_and_watches():
    """Every lamp is lit, every lamp goes out, and then the eyes open and turn with the mouse. Also after an hour."""
    scene = load(EXAMPLES[0].parent / "haunted.py")
    script = scene.things[0].draw.__globals__
    rooms = [i for i in range(1, len(script["LIT"])) if i != script["PUMPKIN"]]
    at = script["DARK"]
    assert all(script["lamps"](at - .2)[rooms].max(1) > .3) and script["lamps"](at + 1.1)[rooms].max() < .01
    assert script["awake"](script["WAKE"]) == 0 and script["awake"](3600.0) == script["mouth"](3600.0) == 1

    def pupil(t, x):
        """The middle of the dark slit in the left eye, on the screen."""
        cam, plan = script["camera"](t, STILL), script["plan_eyes"](.75)
        d = script["eyes"](t, plan, cam, np.array([x, 0.0]), .75)
        left = plan[2] == 0
        slit = left & (np.abs(plan[1]) < .03) & (np.abs(plan[0]) < .06) & (np.asarray(d.col).max(1) < .15)
        return np.asarray(d.at)[slit, 0].mean()
    for t in (18.4, 3602.0):
        assert pupil(t, -1) < pupil(t, 0) < pupil(t, 1)


def test_the_car_has_the_measures_of_the_real_one_and_opens_and_closes():
    """Length, width, height and wheelbase from the maker, within two centimetres. The skin turns to glass and closes again, live too."""
    script = load(EXAMPLES[0].parent / "car.py").things[0].draw.__globals__
    u, v = (a.ravel() for a in np.meshgrid(np.linspace(0, 22, 200), np.linspace(0, 7, 80)))
    p = script["shell_at"](u, v)
    size = p.max(0) - p.min(0)
    assert abs(size[0] - 4.572) < .02 and abs(p[:, 2].max() * 2 - 1.900) < .02 and abs(p[:, 1].max() - 1.29) < .02
    assert abs(script["REAR_AXLE"] - script["FRONT_AXLE"] - 2.457) < .001
    assert np.abs(p[v == 0, 2]).max() < .002                                  # both halves meet in the middle

    def open_(t):
        a, b = script["glass"](t)
        return b < 0 < a
    a, b, c, d = script["GLASS"]
    assert not open_(a) and open_((b + c) / 2) and not open_(d)
    seen = [open_(3600 + s) for s in np.arange(0, script["AGAIN"], .5)]
    assert .15 < np.mean(seen) < .5


def test_the_seeds_of_the_flower_become_the_stars():
    """After the finale every seed rests on its own star, and the words between the stars can be read from left to right."""
    script = load(EXAMPLES[0].parent / "flower.py").things[0].draw.__globals__
    t = float((script["LEAVE"] + script["TRIP"]).max()) + 1
    goals, cam = script["GOALS"], script["camera"](t, STILL)
    up, star = script["seeds"](on_card(script["plan_seeds"](1.0)), t, np.zeros(2), cam, 1.0)
    places = script["project"](script["sky_place"](*script["sky"](goals, t)), cam)[0]
    assert np.allclose(worked_out(up.at)[:len(goals)], places, atol=1e-4)
    assert (worked_out(star)[:len(goals)] > 0).mean() > .99
    assert (script["plan_lines"](1.0)[1][:, 0] > -1e-6).all()


def test_the_star_wakes_the_flower_and_the_meadow_answers_the_sky():
    """Nothing grows before the star lands. The petals open from the outside in, the meadow opens only after the sky, and live it all comes back."""
    script = load(EXAMPLES[0].parent / "flower.py").things[0].draw.__globals__
    plan, middle, k = script["plan"](1.0), STILL, 1.0
    who, out = worked_out(plan["petals"][0]), script["OUT"]
    hero = (script["OF"] == 0) & (script["KIND"] == 0)
    assert hero.sum() == 112

    def far(t):
        """How far the letters of each petal reach from the heart, for the outer and the inner rows."""
        stand = script["heads"](t, middle)
        d = script["petals"](plan["petals"], t, stand, script["camera"](t, middle), script["now"](t), k)
        heart = script["project"](stand[3][:1], script["camera"](t, middle))[0]
        light = np.where(worked_out(d.text) > 0, worked_out(d.col).sum(1), 0)
        away = np.hypot(*(worked_out(d.at)[:, :2] - heart).T)
        return [away[(hero & rows)[who]].mean() for rows in (out > .8, out < .35)], light[hero[who]].sum()

    def small(t):
        d = script["wildflowers"](plan["small"], script["camera"](t, middle), script["now"](t))
        return np.where(worked_out(d.text) > 0, worked_out(d.col).sum(1), 0).sum()
    assert far(script["LAND"] - .1)[1] < 1 and small(script["LAND"] - .1) == 0
    (outer, inner), _ = far(script["OPENS"] + 1.9)
    (outer_, inner_), light = far(script["SEEDS"] - 1)
    assert light > 100 and outer / outer_ > .75 > inner / inner_             # the outer row is open, the inner one is not yet
    for turn in (0, 1, 70):                                                  # the last one is an hour later
        t = turn * script["ROUND"]
        asleep, awake = small(t + script["DONE"] - .2), small(t + script["DONE"] + 5)
        assert awake > asleep * 2
        words = [(script["wish"](t + s, script["camera"](t + s, middle)).text > 0).sum() for s in (script["SEEDS"], script["DONE"] + 3)]
        assert words == [0, len("makeawish")]


def test_the_phoenix_comes_out_of_the_ash_opens_and_burns_down_again():
    """Nothing of the bird shows before the fire. Then it rises half closed, opens, and live it dies and comes back, each time."""
    script = load(EXAMPLES[0].parent / "phoenix.py").things[0].draw.__globals__
    plan, still_ = script["plan_flesh"](1.0), STILL

    def bird(t):
        """How much light the body gives, how high the head is, and how far apart the ends of the wings are."""
        a, burn = script["age_of"](t)
        d = script["flesh"](t, a, burn, plan, still_, script["camera"](t, still_), 1.0)
        place, way, *_ = script["pose"](t, a, still_)
        end = place + way * script["LONG"][:, None]
        return float(np.asarray(d.col).sum()), script["body_at"](t, a)[1], float(np.ptp(end[script["KIND"] == script["FLIGHT"], 0]))
    asleep, closed, open_ = bird(script["FIRE"]), bird(script["OPEN"]), bird(script["CRY"] + 3)
    assert asleep[0] == 0 and closed[0] > 100 and asleep[1] < closed[1] < open_[1] + .1
    assert closed[2] < open_[2] * .65 and open_[2] > 1.6
    for turn in (0, 1, 80):                                                  # the last one is almost an hour later
        t = script["REST"] + turn * script["ROUND"]
        assert bird(t + script["BURN"] - .01)[0] < open_[0] * .02            # burned down
        assert bird(t + script["BURN"] + 9)[2] > 1.6 and bird(t - .1)[0] > open_[0] * .5


def test_the_koi_circle_until_the_whirl_bursts_and_the_dragon_looks_at_you():
    """The two koi stay opposite each other. The dragon is there only after the burst, and live they take turns each time."""
    script = load(EXAMPLES[0].parent / "koi.py").things[0].draw.__globals__
    plan, middle = script["plan"](1.0), STILL

    def seen(t):
        """How much light the koi and the dragon give, where the koi are, and where the dragon's head is and looks."""
        cam = script["camera"](t, middle)
        bones, shadows = script["spines"](t, middle, cam, [])
        d = script["living"](t, plan["living"], bones, cam, script["water"](t, shadows, 1.0, []).astype("f4"), plan["net"])
        light, who, head = worked_out(d.col).sum(1), worked_out(plan["living"]["who"]), script["FIRST_ROW"][script["WHO_HEAD"]]
        to = cam[0] - bones[0][head]
        return light[who < 2].sum(), light[who == script["WHO_DRAGON"]].sum(), bones[0][[0, script["KOI_ROWS"]]], bones[0][head], bones[1][head] @ to / np.linalg.norm(to)
    assert seen(script["RISE"])[0] < 1
    burst, round_ = script["BURST"], script["ROUND"]
    for turn in (0, 1, 75):                                                  # the last one is an hour later
        t = burst + turn * round_
        koi, dragon, heads, *_ = seen(t - 5)
        assert koi > 100 and dragon == 0 and np.linalg.norm(heads.sum(0)[[0, 2]]) < .8 < np.linalg.norm(heads[0] - heads[1])
        koi, dragon, _, head, looks = seen(t + script["COMES"] + 1.5)
        assert koi == 0 and dragon > 100 and head[1] > 1 and looks > .85     # out of the water, and turned to you


def test_the_strand_becomes_two_that_are_the_same_and_they_wind_up_into_an_x():
    """A only fits T and G only C. Behind the ring there are two whole strands, before it one. Then they are an X, and live it starts over each time."""
    script = load(EXAMPLES[0].parent / "dna.py").things[0].draw.__globals__
    plan, middle = script["plan"](1.0)["dna"], STILL
    assert all(script["FITS"][script["FITS"][name]] == name != script["FITS"][name] for name in "ATGC")
    high, copy, new, ribbon = (worked_out(plan["p"])[:, 1], *(worked_out(plan[q]) for q in ("copy", "new")), worked_out(plan["pair"]) < 0)

    def seen(t):
        d = script["dna"](t, script["moment"](t), plan, script["camera"](t, middle), middle)
        return np.where(worked_out(d.text) > 0, worked_out(d.col).sum(1), 0), worked_out(d.at)[:, 0]
    assert seen(script["GROWS"] + 1)[0][ribbon & (high > 1)].max() < .01     # it grows from below
    half = (script["OPENS"] + script["OPEN"]) / 2
    for turn in (0, 1, 95):                                                  # the last one is an hour later
        on = turn * script["LOOP"]
        whole, x = seen(script["OPENS"] - .5 + on)
        assert whole[new > .5].max() < .01 and whole[new < .5].mean() > .1
        light, x = seen(half + on)
        ring = script["fork"](script["moment"](half + on))
        done, still = high > ring + 1.9, high < ring - .5
        assert light[still & (new > .5)].max() < .01
        left, right = (light[done & (copy == side)].sum() for side in (-1, 1))
        assert .7 < left / right < 1.4 and light[done & (new > .5)].mean() > .1
        assert x[done & (copy == 1)].mean() - x[done & (copy == -1)].mean() > .3
        assert script["wound"](script["moment"](script["WORDS"] + on), high).min() > .99


def test_the_light_climbs_the_tree_and_after_the_dark_the_star_brings_the_year():
    """The tree grows from the bottom up. The lamps go out and come back from the star down, and only then the year is there, each time."""
    script = load(EXAMPLES[0].parent / "tree.py").things[0].draw.__globals__
    plan, middle = script["plan"](1.0), STILL
    assert script["YEAR"] == "2026"

    def bright(part, t):
        cam = script["camera"](t, middle)
        d = script[part](plan[part], cam, script["now"](t, middle, cam))
        return np.where(worked_out(d.text) > 0, worked_out(d.col).sum(1), 0)
    height = worked_out(plan["tree"]["p"])[:, 1]
    half = bright("tree", script["CLIMB"] + script["CLIMBS"] * .5)
    assert half[height < 1.5].mean() > .1 and half[height > 3].max() < .01
    assert bright("tree", script["STAR"])[height > 3].mean() > .1
    out, fire = script["OUT"], script["FIRE"]
    for turn in (0, 1, 66):                                                  # the last one is an hour later
        t = out + turn * script["ROUND"]
        dark = [float(script["lamps_on"](t + fire - .1, s)) for s in (0.0, .5, 1.0)]
        assert max(dark) < .01 and script["lamps_on"](t + fire + .5, 1.0) > .9 and script["lamps_on"](t + fire + .5, 0.0) < .1
        assert bright("year", t + fire - .1).sum() == 0 and script["star_light"](t + fire + .1) > 2
        assert bright("year", t + fire + 6).mean() > .3


def test_the_drop_wakes_the_eye_and_at_the_bottom_of_its_pupil_is_a_galaxy():
    """The flower opens, the drop wakes the eye, the pupil lets you in, and what you see there is made of the iris. Each time."""
    script = load(EXAMPLES[0].parent / "eye.py").things[0].draw.__globals__
    plan, middle = script["plan"](1.0), STILL
    assert script["WORDS"] == ("you are", "all i see")

    def part(name, t):
        """Where the letters of this part are on the screen, and how bright."""
        state = script["now"](t, middle)
        more = [script["held_petals"](state["open"], t, middle)] if name == "petals" else []
        d = script[f"{name}_now"](plan[name], script["camera"](t, middle), state, *more)
        return worked_out(d.at), np.where(worked_out(d.text) > 0, worked_out(d.col).max(1), 0)
    lands, dive, falling = script["LANDS"], script["DIVE"], script["FALLING"]
    late = script["petal_open"](script["OPENS"] + 1.2)[:9]
    assert np.all(np.diff(late) < 0) and script["petal_open"](script["OPENS"]).max() == 0 and script["petal_open"](lands).min() > .85
    awake = part("iris", 10.5)[1].sum()
    assert part("iris", lands)[1].sum() == part("white", lands)[1].sum() == 0 and script["lift"](lands, middle) == 0 and script["lift"](8, middle) > .95
    for at in script["BLINKS"]:                                              # shut for a moment, and the lid is there instead
        assert part("iris", at + .02)[1].sum() < awake * .05 and script["lift"](at + .5, middle) > .95
        assert (part("lid", at + .02)[1] > .05).sum() > 2 * (part("lid", at + .5)[1] > .05).sum()
    colours = worked_out(plan["iris"]["first"]) > .5                         # the letters the eye itself is made of
    for turn in (0, 1, 69):                                                  # the last one is an hour later
        t = dive + turn * script["ROUND"]
        assert max(script["fallen"](t), script["galaxy_there"](t)) < 1e-9 and script["lift"](t, middle) > .95
        inside = t + falling + 4
        xy, light = part("iris", inside)
        assert script["fallen"](inside) > .99 and script["galaxy_there"](inside) > .99
        assert (light[colours] > .03).mean() > .8 and np.hypot(*xy[light > .03].T).max() < 1.6
        assert part("skin", inside)[1].sum() == part("petals", inside)[1].sum() == 0
        words = [script["words"](q, script["now"](q, middle)).col.max(1) for q in (t + 1, inside + 1)]
        assert words[0].max() == 0 and words[1].min() > .5
        if turn:
            assert script["fallen"](t - 20) == 0 and script["galaxy_there"](t - 20) == 0    # and in between it lets you out


def test_two_sizes_of_letters_share_the_picture_on_the_way():
    from asciimuse import Loose, Stack
    from asciimuse.engine.card import leap, mixed
    for n in (200, 4567, 100_000, 1_300_000):                                 # any part of the letters is spread evenly over all of them
        some = np.arange(n // 4) * leap(n) % n
        assert len(np.unique(some)) == n // 4 and np.ptp(np.histogram(some, 10)[0]) < n / 400 + 6
    old, new = (Stack([Loose(np.zeros((n, 2)), order=i)]) for i, n in enumerate((1000, 3000)))
    assert [len(mixed(old, new, q).packed()) for q in (0, .5, 1)] == [1000, 675 + 2025, 3000]
