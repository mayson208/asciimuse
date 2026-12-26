"""The stage: things built by a Maker stand where they should, are lit from the right side, and the starter works."""
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import asciimuse
from asciimuse import on_card
from asciimuse.commands import main
from asciimuse.commands.tools import still
from asciimuse.craft import blend, colour
from asciimuse.engine.card import Stack
from asciimuse.engine.geo import Loose
from asciimuse.engine.renderer import Renderer
from asciimuse.script.load import load
from asciimuse.stage import Maker, Stage, seen_at

OWL = Path(asciimuse.__file__).parent / "starters" / "owl.py"
MOTES = ("snow", "rain", "dust", "fireflies", "embers", "petals", "leaves", "bubbles")


def test_a_body_is_one_skin():
    """Two balls that overlap: no letter lies inside, all look outward, and the spacing is about that of the letters."""
    kit = Maker(1.0)
    kit.body([("ball", (-.4, 0, 0), .5, "#ff0000"), ("bone", (0, 0, 0), (.8, 0, 0), .4, .2, "#00ff00")], .02)
    a = kit.all()
    ball = np.linalg.norm(a["p"] - [-.4, 0, 0], axis=1)
    h = np.clip(a["p"][:, 0] / .8, 0, 1)
    bone = np.linalg.norm(a["p"] - np.column_stack([h * .8, 0 * h, 0 * h]), axis=1) - (.4 - .2 * h)
    assert np.minimum(ball - .5, bone).min() > -.03 and len(a["p"]) > 800
    alone = a["p"][:, 0] < -.5
    assert ((a["p"] - [-.4, 0, 0])[alone] / ball[alone, None] * a["n"][alone]).sum(1).min() > .97
    red = a["rgb"][:, 0] > .5
    assert red[a["p"][:, 0] < -.4].all() and not red[a["p"][:, 0] > .5].any()


def test_things_throw_shadows_and_corners_are_dark():
    kit = Maker(1.0, eye=(0, 3, 11))
    kit.ground(lambda x, z: 0 * x, "#ffffff", x=(-3, 3), z=(-3, 3))
    kit.ball((0, 1.0, 0), .5, "#ffffff")
    a = kit.done(sun=(1, 1, 0))
    ground = a["hides"] > 1.5
    x, z = a["p"][:, 0], a["p"][:, 2]
    assert a["sun"][ground & (np.hypot(x + 1, z) < .3)].max() < .5           # the sun is on the right, so the shadow falls to the left
    assert a["sun"][ground & (np.hypot(x - 1, z) < .3)].min() > .9
    kit = Maker(1.0, eye=(0, 3, 11))
    kit.ground(lambda x, z: 0 * x, "#ffffff", x=(-3, 3), z=(-3, 3))
    kit.box((0, .5, 0), (.5, .5, .5), "#ffffff")
    a = kit.done()
    edge = (a["hides"] > 1.5) & (np.abs(a["p"][:, 0]) < .4)
    assert a["air"][edge & (np.abs(a["p"][:, 2] - .58) < .08)].mean() < a["air"][edge & (a["p"][:, 2] > 2)].mean() - .15


def test_a_group_turns_round_its_joint():
    kit = Maker(1.0)
    kit.set(group=2)
    kit.pipe([(1, 0, 0), (2, 0, 0)], .05, "#ffffff")
    y = kit.done(hollow=0)
    s = Stage(50, (0, 0), 1.0, eye=(0, 0, 11))
    d = s.solid(y, {2: (((2, np.pi / 2),), (1, 0, 0), (0, 0, 0))})
    seen = d.at[d.text > 0]
    assert abs(seen[:, 0].mean() - 4.6 / 11) < .03 and seen[:, 1].max() > .38 and seen[:, 1].min() > -.03


def test_every_tool_gives_whole_numbers_of_letters():
    kit = Maker(1.0)
    kit.set(born=1.0)
    kit.title("ok", (0, 1, 0), .6, "#ffcc00")
    kit.text("hello", (0, 0, 0), .2, "#ffffff")
    kit.round_text("round and ", 1.0, (0, 0, 0), .15, "#ffffff", lies=True)
    kit.sheet(lambda u, v: np.column_stack([u, v, 0 * u]), "#ff00ff", lambda u, v, p, n: {"keep": u > .5, "sway": .1 * u})
    kit.place((2, 0, -6), 1.0, 2.0).lathe([(.5, 0), (.2, 1)], "#808080", sides=6)
    y = kit.done(sun=(0, 1, 1))
    assert len({len(q) for q in y.values()}) == 1 and all(np.isfinite(q).all() for q in y.values())
    s = Stage(3.0, (.3, .1), 1.0)
    s.lamp((0, 1, 1), "#ffaa00", 2, 1)
    s.fog("#102040", 12, 20)
    layers = [s.solid(y), s.stars(), s.burst((0, 0, 0), 2.5, "#ff0000"), *(s.motes(kind, 40) for kind in MOTES)]
    a = s.picture(layers, give=(0, 1)).packed()
    assert np.isfinite(a).all() and len(a) > 500


def test_new_writes_the_starter_and_never_over_something(tmp_path, capsys):
    file = tmp_path / "mine.py"
    assert not main(["new", str(file)]) and not main(["check", str(file)])
    file.write_text("x = 1\n", encoding="utf-8")
    assert main(["new", str(file)]) == 1 and file.read_text(encoding="utf-8") == "x = 1\n"
    assert "already there" in capsys.readouterr().err


def test_the_owl_wakes_up_and_is_the_same_without_the_card():
    scene = load(OWL)
    r = Renderer.of(scene)
    try:
        early, late = (still(r, scene, t).astype(int) for t in (.9, 13))
        assert late.sum() > early.sum() * 3
        gold = (late[:, :, 0] > 190) & (late[:, :, 2] < 110)
        assert gold[:230].sum() > 3000                                       # the wish at the top
        if r.card:
            r.card = None
            assert np.abs(still(r, scene, 13).astype(int) - late).mean() < .6
    finally:
        r.close()


def test_the_plugin_names_only_what_is_there():
    """Every tool in the guide for Claude has to exist."""
    import re
    text = (Path(__file__).parent.parent / "plugin/skills/make/references/stage.md").read_text(encoding="utf-8")
    for name in set(re.findall(r"kit\.(\w+)\(", text)):
        assert hasattr(Maker, name), name
    for name in set(re.findall(r"\bs\.(\w+)\(", text)):
        assert hasattr(Stage, name), name
    for line in re.findall(r"^from asciimuse\.craft import (.+)$", text, re.MULTILINE):
        assert not [n for n in line.split(", ") if not hasattr(asciimuse.craft, n)]


@pytest.mark.parametrize("value", ["1", "a,b"])
def test_a_wrong_click_is_told_in_plain_words(value, tmp_path, capsys):
    assert main(["look", str(OWL), f"--click={value}", "--out", str(tmp_path / "a.png")]) == 1
    assert "two numbers" in capsys.readouterr().err


def test_far_points_leave_no_gaps():
    """A straight candle from two points and a small foot: its rings lie as far apart as the letters are large."""
    kit = Maker(1.0)
    kit.lathe([(.3, 0), (.2, .05), (.2, 2.0)], "#ffffff")
    high = np.unique(np.round(kit.all()["p"][:, 1], 3))
    assert np.diff(high).max() < kit.size * 1.5


def test_a_plate_has_its_outline_and_two_faces():
    kit = Maker(1.0)
    kit.plate([(-1, -1), (1, -1), (1, 1), (0, 0), (-1, 1)], .2, "#ffffff", at=(0, 0, 1), paint=lambda x, y, p, n: {"light": .5 + .1 * x})
    a = kit.all()
    x, y, z = a["p"].T
    assert not (y > np.abs(x) + .02).any() and np.abs(z - 1).max() < .101
    assert (a["n"][:, 2] > .9).sum() == (a["n"][:, 2] < -.9).sum() > 300
    edge = np.abs(a["n"][:, 2]) < .1
    right = edge & (x > .99) & (y < .9)
    assert a["n"][right][:, 0].min() > .5 and edge.sum() > 100


def test_a_jaw_goes_with_its_head():
    kit = Maker(1.0)
    kit.set(group=2)
    kit.add(np.array([[2.0, 0, 0]]), (0, 0, 1), (1, 0, 0), "#ffffff", hides=0.0)
    y = kit.done(hollow=0)
    quarter = np.pi / 2
    groups = {1: (((2, quarter),), (0, 0, 0), (0, 0, 0)), 2: (((2, quarter),), (1, 0, 0), (0, 0, 0), 1)}
    d = Stage(50, (0, 0), 1.0, eye=(0, 0, 11)).solid(y, groups)
    near = 4.6 / 11                                                          # the jaw goes to (1, 1), and the head takes it to (-1, 1)
    assert np.allclose(d.at[0], (-near, near), atol=.02)
    kit.set(group=9)
    kit.add(np.array([[1.0, 0, 0]]), (0, 0, 1), (1, 0, 0), "#ffffff", hides=0.0)
    d = Stage(50, (0, 0), 1.0, eye=(0, 0, 11)).solid(kit.done(hollow=0), groups)
    assert np.allclose(d.at[1], (near, 0), atol=.02)                          # a group that nobody named stays where it is
    with pytest.raises(ValueError, match="hangs on"):
        Stage(50, (0, 0), 1.0).solid(y, {2: (((2, 1),), (1, 0, 0), (0, 0, 0), 5)})


def test_ground_is_closed_on_a_slope():
    """Seen from the camera, the letters on a steep hill lie as close as on the flat."""
    kit = Maker(1.0, eye=(0, 2, 11))
    kit.ground(lambda x, z: 2.5 * np.exp(-(x ** 2 + z ** 2)), "#ffffff", x=(-2, 2), z=(-1, 3))
    p = kit.all()["p"]
    p = p[(p[:, 2] > .1) & (np.abs(p[:, 0]) < .5) & (p[:, 1] > .5) & (p[:, 1] < 2.2)]            # the side that looks at us
    far = np.linalg.norm(p[:, None] - p[None], axis=2) + 9 * np.eye(len(p))
    assert len(p) > 300 and far.min(0).max() < kit.size * 1.6


def test_a_shape_that_is_no_number_is_told():
    kit = Maker(1.0)
    kit.surface(lambda u, v: np.column_stack([v, (1 - u) ** .8, 0 * u]), "#ffffff", out=(0, 0, 1))      # safe up to the edge
    with pytest.raises(ValueError, match="not numbers"), np.errstate(invalid="ignore"):
        kit.surface(lambda u, v: np.column_stack([v, (.5 - u) ** .8, 0 * u]), "#ffffff", out=(0, 0, 1))


def test_paint_is_never_forgotten():
    kit = Maker(1.0)
    red = lambda u, v, p, n: {"rgb": np.tile([1.0, 0, 0], (len(u), 1))}
    kit.pipe([(0, 0, 0), (1, 0, 0)], .05, "#00ff00", red)
    kit.lathe([(.1, 0), (.1, 1)], "#00ff00", red)
    assert (kit.all()["rgb"][:, 0] == 1).all()


def test_something_far_is_seen_where_it_should_be():
    eye, aim = (2.5, 1.5, 10.5), (0, .3, 0)
    s = Stage(0, (0, 0), 1.0, eye=eye, aim=aim)
    d = s.points([seen_at(0, 0, 25, eye, aim), seen_at(1.4, 2, 25, eye, aim)], "#ffffff")
    unit_ = 4.6 / np.linalg.norm(np.subtract(eye, aim))
    assert np.allclose(np.asarray(d.at)[:, :2], [[0, 0], [1.4 * unit_, 2 * unit_]], atol=.02)


def test_where_a_placed_thing_stands():
    kit = Maker(1.0)
    kit.place((2, 1, -3), .7, 1.5).add(np.array([[.3, .2, .9]]), (0, 0, 1), (1, 0, 0), "#ffffff", tag=4)
    a = kit.all()
    assert np.allclose(a["p"][0], kit.where((.3, .2, .9)), atol=1e-5) and a["tag"][0] == 4


def test_a_backdrop_fills_the_picture_and_leaves_no_trace():
    eye, aim = np.array([3, 2, 10.6]), (0, .3, 0)
    kit = Maker(1.0, eye=eye)
    size, seen = kit.size, []
    kit.backdrop(lambda x, y: seen.append((x, y)) or {"rgb": (.1, .2, .3)}, aim=aim)
    a = kit.all()
    x, y = seen[-1]
    corner = np.argmin(np.hypot(x - 2.8, y - 3))
    assert np.allclose(a["p"][corner], seen_at(x[corner], y[corner], 25.0, eye, aim), atol=.05)
    assert abs(x).max() > 4 and abs(y).max() > 3.5 and kit.size == size and kit.big == 1


def test_a_moon_far_away_gets_letters_that_fit():
    kit = Maker(1.0, eye=(0, 0, 11))
    kit.ball((0, 0, 0), 1, "#ffffff")
    kit.ball((0, 0, -11), 1, "#ffffff")
    size = kit.all()["size"]
    assert size.max() / size.min() == pytest.approx(2, rel=.05)


def test_dark_letters_are_drawn_too():
    kit = Maker(1.0)
    kit.backdrop(lambda x, y: {"rgb": (.01, .01, .01), "glow": 1.0})
    s = Stage(5, (0, 0), 1.0)
    assert len(s.picture([s.solid(kit.done(hollow=0))]).packed()) > 1000          # they used to end in a hard black edge


def test_smoke_comes_and_goes_and_a_splash_goes_up():
    def light(t, **more):
        return np.asarray(Stage(t, (0, 0), 1.0).smoke((0, 0, 0), start=2, stop=4, over=2, **more).col).max()
    assert light(1.9) == 0 and light(3.5) > .1 and light(6.1) == 0 and light(3, under="#ff7020") > .1
    s = Stage(1.3, (0, 0), 1.0, eye=(0, 0, 11))
    assert (np.asarray(s.burst((0, 0, 0), 1, "#ffffff", way=(0, 1, 0), fall=0).at)[:, 1] > -.01).all()
    again = Stage(6.3, (0, 0), 1.0, eye=(0, 0, 11))
    assert np.allclose(again.burst((0, 0, 0), 1, "#ffffff", every=5).at, s.burst((0, 0, 0), 1, "#ffffff").at, atol=1e-4)


def test_fur_stands_off_the_skin_and_not_where_it_is_short():
    kit = Maker(1.0)
    kit.body([("ball", (0, 0, 0), 1.0, "#ffffff")], paint=lambda p, n, who: {"fur": np.where(p[:, 1] > 0, .1, 0.0), "keep": np.abs(p[:, 0]) < .8})
    p = kit.all()["p"]
    far = np.linalg.norm(p, axis=1)
    assert 1.02 < far.max() < 1.12 and far[p[:, 1] < -.15].max() < 1.02


def test_without_an_outline_only_gaps_are_closed():
    front = Loose(np.array([[0.0, 0, 0], [.03, 0, 0]]), .015, np.ones((2, 3)), "#", (0, 0, 0), 2000, True, 9)
    back = Loose(np.array([[.015, 0, 0], [.045, 0, 0], [0, .015, 0], [.2, 0, 0]]), .015, np.ones((4, 3)) * .5, "o", (0, 0, 0), 1000, False, 9)
    left = {line: {round(float(q[0]), 3) for q in Stack([front, back], step=.015, outline=line).packed() if q[6] < .9} for line in (True, False)}
    assert left[True] == {.2} and left[False] == {.2, .045, 0.0}


def test_fire_flares_up_and_is_brightest_at_its_heart():
    def flames(t):
        d = Stage(t, (0, 0), 1.0, eye=(0, 0, 11)).fire((0, 0, 0), 2.0, 1.0, start=1)
        return np.asarray(d.at), np.asarray(d.col).max(1)
    assert flames(.9)[1].max() == 0
    at, light = flames(4)
    low, high = light[at[:, 1] < .06].mean(), light[at[:, 1] > .20].mean()
    assert low > 1.5 * high and at[:, 1].min() > -.01


def test_other_colours_than_it_was_built_with():
    kit = Maker(1.0)
    kit.ball((0, 0, 0), 1.0, "#ff0000", glow=.5, light=0)
    y = kit.done(hollow=0)
    s = Stage(9, (0, 0), 1.0)
    for red in (y["rgb"] * [0, 0, 0] + [0, 0, 1], "#0000ff"):
        col = np.asarray(s.solid(y, rgb=red).col)
        assert col[:, 2].max() > .3 and col[:, 0].max() < .05


def test_a_beam_is_brightest_at_its_lamp_and_in_its_middle():
    d = Stage(1, (0, 0), 1.0, eye=(0, 0, 11)).beam((0, 0, 0), (3, 0, 0), .8)
    at, light = np.asarray(d.at), np.asarray(d.col).max(1)
    middle, side = np.abs(at[:, 1]) < .01, np.abs(at[:, 1]) > .10
    assert light[middle & (at[:, 0] < .1)].min() > 3 * light[middle & (at[:, 0] > .8 * at[:, 0].max())].max() and light[side].max() < light[middle].max() / 4


def test_keep_and_blend_take_one_value_for_all():
    kit = Maker(1.0)
    kit.ball((0, 0, 0), 1.0, "#ffffff", paint=lambda u, v, p, n: {"keep": True})
    all_of_it = len(kit.all()["p"])
    kit.ball((0, 0, 0), 1.0, "#ffffff", paint=lambda u, v, p, n: {"keep": False})
    assert all_of_it > 1000 and len(kit.all()["p"]) == all_of_it
    assert np.allclose(blend(np.zeros((4, 3)), np.ones((4, 3)), .25), .25)


def test_a_closer_look(tmp_path, capsys):
    def picture(*more):
        out = tmp_path / "a.png"
        assert main(["look", "examples/cube.py", "--at", "4", "--out", str(out), *more]) == 0
        return np.asarray(Image.open(out), float)[36:-10, 10:-10]
    whole, near = picture(), picture("--zoom=0,0,2")
    h, w = whole.shape[:2]
    small = np.asarray(Image.fromarray(near.astype("u1")).resize((w // 2, h // 2)), float)
    assert whole.shape == near.shape and np.abs(small - whole[h // 4:h // 4 + h // 2, w // 4:w // 4 + w // 2]).mean() < 6
    several = picture("--at", "4,5", "--zoom=0,0,2")                          # smaller pictures of the same place
    first = np.asarray(Image.fromarray(several[:, :several.shape[1] // 2 - 5].astype("u1")).resize((w, h)), float)
    assert np.abs(first - near).mean() < 8
    assert main(["look", "examples/cube.py", "--zoom", "1,2"]) == 1 and "--zoom needs" in capsys.readouterr().err


def test_odd_input_gets_plain_words():
    with pytest.raises(ValueError, match="not a colour"):
        colour("#zzz")
    assert np.allclose(colour("#f80"), colour("#ff8800"))
    with pytest.raises(ValueError, match="three numbers"):
        Stage(1, (0, 0), 1.0).points(np.zeros((3, 2)), "#ffffff")


def test_colours_in_every_form():
    s = Stage(3.0, (0, 0), 1.0)
    for rgb in ("#ff0000", colour("#ff0000"), [1, 0, 0]):
        assert s.motes("dust", 5, rgb=rgb).col[:, 1:].max() < 1e-6
    y = on_card({"p": np.random.default_rng(1).random((50, 3)), "tint": np.linspace(0, 1, 50)})

    def draw(t, mouse, k):
        s = Stage(t, mouse, k)
        return s.picture([s.points(y["p"], colour("#ff0000") * y["tint"][:, None] + (1 - y["tint"])[:, None] * colour("#00ff00"))])
    assert np.isfinite(draw(1.0, (0, 0), 1.0).packed()).all()


def test_a_crash_while_drawing_names_the_line(tmp_path, capsys):
    script = tmp_path / "bad.py"
    script.write_text("from asciimuse.stage import Stage, perform\n\ndef draw(t, mouse, k):\n    s = Stage(t, mouse, k)\n"
                      "    return s.picture([s.motes('snowflakes')])\n\nscene = perform(draw, None, 5)\nscene.play()\n", encoding="utf-8")
    assert main(["check", str(script)]) == 1
    said = capsys.readouterr().err
    assert "Line 5, in motes()" in said and "Traceback" not in said


def test_the_piece_in_the_readme_works(tmp_path):
    """What people copy first."""
    text = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")
    script = tmp_path / "ball.py"
    script.write_text(text.split("```python\n")[1].split("```")[0], encoding="utf-8")
    assert main(["check", str(script)]) == 0
