"""The toolbox for written-out pieces, and the score sheet."""
from pathlib import Path

import numpy as np
import pytest

from asciimuse import Loose, Stack, on_card
from asciimuse import craft as c
from asciimuse.commands import main
from asciimuse.commands.score import forms, judged
from asciimuse.engine.card import worked_out
from asciimuse.engine.renderer import Renderer
from asciimuse.script.load import load

BLOOM = Path(__file__).parent / "pieces" / "bloom.py"


def ball(u, v):
    """A round form, to know the answers in advance."""
    a, b = u * np.pi - np.pi / 2, v * np.pi / 2
    return np.column_stack([np.cos(a) * np.sin(b), np.sin(a), np.cos(a) * np.cos(b)])


def test_a_surface_knows_which_way_it_faces():
    u, v = (g.ravel() for g in np.meshgrid(np.linspace(.1, .9, 30), np.linspace(-.8, .8, 30)))
    p, n, along = c.surface(ball, u, v, 1e-4)
    assert np.abs(c.dot(n, p)).min() > .999                                   # on a ball that is away from the middle
    assert np.abs(c.dot(along, p)).max() < .01
    front, back = c.facing(np.concatenate([n, -n]))
    assert (front[:, 2] >= 0).all() and back.sum() == len(n)


def test_the_tools_give_the_same_on_the_card():
    u, v, luck = c.sheet(1.0, .9, .3, lambda u: np.sin(np.pi * u))
    here = [u, v, luck]
    there = on_card(tuple(a.astype("f4") for a in here))

    def work(u, v, luck):
        p, n, _ = c.surface(ball, u, v)
        light = c.shade(n) + c.rim(n) + c.veins(u, v) + c.midrib(u, v) + c.fibres(u, v) + c.edge(u, v) + c.follow(2.0, u)
        flat, _ = c.seen(c.turned(p, (0, .4), (1, u)))
        return light, flat, c.hot(c.on(c.ladder(c.WHITE, c.colour("#ff2418")), luck), light), c.pick("leaf", luck)
    for a, b in zip(work(*here), work(*there), strict=True):
        np.testing.assert_allclose(worked_out(b), a, atol=6e-3)


def test_rows_stop_where_a_sheet_is_narrow():
    u, v, _ = c.sheet(1.0, 1.0, .4, lambda u: 1 - u)
    assert 0 < u.min() and u.max() < 1 and np.abs(v).max() == 1
    wide, narrow = (len(np.unique(v[(u > a) & (u < a + .1)])) for a in (.05, .85))
    assert narrow < wide * .5


def test_growing_overshoots_a_little_and_settles():
    k = c.grown(np.linspace(0, 6, 600), 1.0, 1.0)
    assert k[0] == 0 and 1.02 < k.max() < 1.2 and abs(k[-1] - 1) < .01


@pytest.mark.parametrize("card", [False, True])
def test_depth_hides_what_is_behind_but_never_its_own_surface(card):
    x, y = (g.ravel() for g in np.meshgrid(np.arange(-.5, .5, .015), np.arange(-.5, .5, .024)))

    def wall(z, lean, light):
        p = np.column_stack([x, y, z + lean * x])
        n = np.tile(c.unit(np.array([[-lean, 0, 1.0]])), (len(x), 1))
        return c.letters(p, n, np.tile([1., 0, 0], (len(x), 1)), np.tile(light, (len(x), 1)), np.full(len(x), 33), .015)
    stack = Stack([wall(0, 0, [1., 0, 0]), wall(.4, 1.0, [0, 1., 0])])        # a leaning green wall before a red one
    if card:
        r = Renderer()
        if not r.card:
            r.close()
            pytest.skip("this computer has no OpenGL 4.3")
        buf, n = r.card.run(stack)
        a = np.frombuffer(buf.read(n * 48), "f4").reshape(-1, 12)
        a = a[a[:, 10] > .5]
        r.close()
    else:
        a = stack.packed()
    red, green = (a[:, 6] > .5), (a[:, 7] > .5)
    before = a[:, 0] > -.35                                                   # further left the green wall leans behind the red one
    flat, _ = c.seen(np.column_stack([x, y, .4 + x]))                         # where its letters should be on screen
    assert (green & before).sum() == (flat[:, 0] > -.35).sum()                # whole, though it leans
    assert not (red & before).any() and (red & ~before).any()


def test_the_trial_flower_is_the_same_with_and_without_the_card():
    scene = load(BLOOM)
    r = Renderer.of(scene)
    try:
        if not r.card:
            pytest.skip("this computer has no OpenGL 4.3")
        for t in (1.2, 5.0):
            stack = scene.frame(t, 1.0, (0, 0)).loose[0][0]
            here = stack.packed()
            buf, n = r.card.run(stack)
            there = np.frombuffer(buf.read(n * 48), "f4").reshape(-1, 12)
            there = there[there[:, 10] > .5]
            assert len(here) > 3000 and abs(len(here) - len(there)) < len(here) * .02
            assert np.abs(here[:, 6:9].mean(0) - there[:, 6:9].mean(0)).max() < .02
    finally:
        r.close()


def test_loose_letters_accept_near():
    assert Loose(np.zeros((1, 2))).near == 0


def test_the_score_tells_threads_from_speckle():
    y, x = np.mgrid[:600, :600] / 600
    disc = (np.hypot(x - .5, y - .5) < .4)[..., None]
    threads = np.sin(x * 60 + y * 60) * .5 + .5
    speckle = np.kron(np.random.default_rng(1).random((60, 60)), np.ones((10, 10)))
    a, b = ((np.repeat(g[..., None], 3, 2) * disc * 255).astype("u1") for g in (threads, speckle))
    assert forms(a)["flow"] > forms(b)["flow"] + .15
    assert judged([a, a, a])["story"] == 0 < judged([a, b, a])["story"]
    assert forms(np.zeros((90, 90, 3), "u1"))["black"] == 1


def test_the_score_sheet_is_made(tmp_path, capsys):
    out = tmp_path / "s.png"
    assert main(["score", str(BLOOM), "--out", str(out), "--letters", "50"]) == 0
    assert out.exists() and "lines that run together" in capsys.readouterr().out
    assert main(["score", str(BLOOM), "--clip", "no such clip"]) == 1


def test_a_spine_and_a_camera_agree_on_what_is_left_and_near():
    p = c.spline([(0, 0, 0), (-1, .5, 0), (-2, 0, 0)], 21)
    assert np.allclose(p[[0, 10, 20]], [(0, 0, 0), (-1, .5, 0), (-2, 0, 0)], atol=1e-4)
    f, up, side = c.spine(p, np.broadcast_to([0, 1.0, 0], p.shape))
    assert (f[:, 0] > .5).all() and np.allclose(side, [0, 0, 1]) and np.allclose((f * up).sum(1), 0, atol=1e-9)
    xy, near, deep = c.project(np.array([[0, 0, 0], [1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]]), c.camera((0, 0, 5), (0, 0, 0)), 2.5)
    assert np.allclose(xy, [(0, 0), (.5, 0), (0, .5), (0, 0)]) and np.allclose(deep, [5, 5, 5, 4]) and near[3] > near[0]


def test_look_can_save_each_moment_on_its_own_and_go_on_after_the_end(tmp_path):
    script = str(Path(__file__).parents[1] / "examples" / "cube.py")
    main(["look", script, "--each", "--live", "--at", "2,900", "--out", str(tmp_path / "a.png")])
    assert sorted(q.name for q in tmp_path.iterdir()) == ["a_2.png", "a_900.png"]


def test_the_kit_shows_the_outside_of_everything_it_builds():
    """The first koi was inside out: you saw the far wall of its belly instead of its back."""
    kit = c.Kit(.05, sway=0.0)
    middle = np.array([1.0, 2.0, -3.0])
    kit.place(middle, .7, 2.0)
    kit.ball((0, 0, 0), .3, (1, 1, 1))
    kit.lathe([(.0, -.3), (.3, 0), (.0, .3)], (1, 1, 1), sides=6)
    kit.box((0, 0, 0), (.2, .3, .4), (1, 1, 1), sway=.5)
    kit.pipe([(0, -.3, 0), (0, .3, 0)], .1, (1, 1, 1))
    kit.surface(lambda u, v: np.column_stack([.2 * np.sin(u * 9), v * .2, .2 * np.cos(u * 9)]), (1, 1, 1), out=lambda p: p * [1, 0, 1])
    q = kit.all()
    assert ((q["p"] - middle) * q["n"]).sum(1).min() > -1e-3
    assert set(q["sway"]) == {0, .5} and np.allclose(np.linalg.norm(q["n"], axis=1), 1, atol=1e-3)
    with pytest.raises(ValueError, match="does not know"):
        kit.ball((0, 0, 0), .3, (1, 1, 1), sweep=1)
