"""The graphics card has to work out exactly what the Python of a script says."""
from pathlib import Path

import numpy as np
import pytest

from asciimuse import Loose, Stack, look, on_card
from asciimuse.engine.card import worked_out
from asciimuse.engine.renderer import Renderer
from asciimuse.script.load import load

EXAMPLES = Path(__file__).parent.parent / "examples"
TABLE = np.array([.1, .5, .9, .3])


@pytest.fixture(scope="module")
def card():
    r = Renderer()
    if not r.card:
        pytest.skip("this computer has no OpenGL 4.3")
    yield r.card
    r.close()


def drawn(card, stack):
    """What the card made of it: only the letters that are left."""
    buf, n = card.run(stack)
    a = np.frombuffer(buf.read(n * 48), "f4").reshape(-1, 12)
    return a[a[:, 10] > .5]


def sums(x, y, t):
    """Every kind of step a script may use."""
    a = np.sin(x * 3 + t) + np.cos(y) ** 2 - np.exp(-(x / .3) ** 2) + np.abs(y) ** .7 + np.tanh(x) * np.sign(y)
    a = a + np.modf(np.abs(x * 7))[0] + np.floor(y * 3) % 2 + np.rint(x * 4) * .1 + np.hypot(x, y) + np.arctan2(y, x + 3)
    a = a + np.arcsin(np.clip(x, -1, 1)) + np.sqrt(np.maximum(y, 0)) + (-x) % .3 + 2 ** x + 1 / (2 + np.minimum(x, y))
    a = np.where((x > 0) & ~(y > .5) | (x < -.8), a, a * .5)
    return a + look(TABLE, (x * 5).astype(int)) + (x > .2) * .25


def test_every_step_gives_the_same_as_numpy(card):
    x, y = np.random.default_rng(3).uniform(-1, 1, (2, 5000)).astype("f4")
    cx, cy = on_card((x, y))
    lazy = sums(cx, cy, 1.5)
    light = np.array([.5, .7, .9]) * np.ones_like(cx)[:, None]
    out = drawn(card, Stack([Loose(np.column_stack([cx, cy]), lazy, light, 33)]))
    assert len(out) == 5000
    np.testing.assert_allclose(out[:, 9], sums(x, y, 1.5), atol=2e-3)
    np.testing.assert_allclose(worked_out(lazy), sums(x, y, 1.5), atol=2e-3)
    np.testing.assert_allclose(out[:, 6:9], np.tile([.5, .7, .9], (5000, 1)), atol=1e-6)


def test_rows_of_three_give_the_same_as_numpy(card):
    """dot, cross, unit and blend are one step each on the card."""
    from asciimuse.craft import blend, cross, dot, unit
    a, b = np.random.default_rng(4).uniform(-1, 1, (2, 5000, 3)).astype("f4")

    def rows(a, b):
        turned = unit(cross(a, b))
        return blend(turned, np.array([.2, .4, .9]), np.clip(dot(a, b), 0, 1)) + unit(b) * .5 + dot(a, np.array([.1, .2, .3]))[:, None]
    lazy = rows(*on_card((a, b)))
    out = drawn(card, Stack([Loose(lazy, .02, (1, 1, 1), 33)]))
    assert {"dot", "cross", "unit", "blend"} <= {n.op for n in card._steps([lazy.node])}
    np.testing.assert_allclose(out[:, :3], rows(a, b), atol=2e-3)
    np.testing.assert_allclose(worked_out(lazy), rows(a, b), atol=2e-3)


@pytest.mark.parametrize(("name", "t"), [("eye", 1.2), ("eye", 5.2), ("eye", 10.8)])
def test_a_piece_is_the_same_without_the_card(card, name, t):
    scene = load(EXAMPLES / f"{name}.py")
    stack = scene.frame(t, 1080 / 1152, (0, 0)).loose[0][0]
    here, there = stack.packed(), drawn(card, stack)
    assert len(here) > 5000 and abs(len(here) - len(there)) < len(here) * .01
    assert np.abs(here[:, 6:9].mean(0) - there[:, 6:9].mean(0)).max() < .01
    spread = [np.histogram2d(a[:, 0], a[:, 1], 20, [[-1.3, 1.3]] * 2)[0] for a in (here, there)]
    assert np.abs(spread[0] - spread[1]).sum() < len(here) * .02


def test_whole_numbers_and_roots_without_the_card(card):
    n = np.arange(100)
    x, group = (n % 10) / 10 - .5, n // 10

    def make(y):
        row = y["group"] % 3
        c = look(np.array([[1., 0, 0], [0, 1, 0], [0, 0, 1]]), row) * (.5 + np.sqrt(y["x"]))[:, None]
        return y["x"] + np.sqrt(y["x"] - .2), y["x"] * 0, c
    lazy = on_card({"x": x, "group": group})
    a = [worked_out(v) for v in make(lazy)]
    assert all(np.isfinite(v).all() for v in a) and (a[2].argmax(1) == group % 3).all()


def test_a_layer_in_front_hides_what_is_behind(card):
    x, y = (v.ravel().astype("f4") for v in np.meshgrid(np.arange(-.5, .5, .01), np.arange(-.5, .5, .01)))
    red, blue = np.array([1.0, 0, 0]), np.array([0, 0, 1.0])

    def sheet(x, y, colour, order):
        x, y = on_card((x, y))
        return Loose(np.column_stack([x, y]), .01, colour * np.ones_like(x)[:, None], 33, order=order, stamps=True)
    left = x < 0
    stack = Stack([sheet(x, y, blue, 1), sheet(x[left], y[left], red, 50)])
    for a in (stack.packed(), drawn(card, stack)):
        behind = a[a[:, 8] > .5]
        assert (a[:, 6] > .5).sum() == left.sum()
        assert len(behind) > 4000 and behind[:, 0].min() > -.001


@pytest.mark.parametrize("n", [2, 3])
def test_three_letters_are_not_a_colour(card, n):
    x = np.linspace(.1, .5, n).astype("f4")
    c = on_card(x)
    light = np.array([.2, .4, .6]) * (c * x)[:, None]
    out = drawn(card, Stack([Loose(np.column_stack([c, c + x]), .01, light, 33)], cut=0))
    np.testing.assert_allclose(out[:, 1], x * 2, atol=1e-6)
    np.testing.assert_allclose(out[:, 6:9], np.array([.2, .4, .6]) * (x * x)[:, None], atol=1e-6)


def test_mistakes_are_told_in_plain_words():
    x, y = on_card((np.zeros(5), np.zeros(6)))
    with pytest.raises(TypeError, match="np.where"):
        assert x > 0
    with pytest.raises(ValueError, match="different letters"):
        x + y
    with pytest.raises(TypeError, match="np.cumsum does not work"):
        np.cumsum(x)


@pytest.mark.parametrize("name", ["eye"])
def test_no_new_programs_while_it_plays(name):
    """Making a program takes long enough to see the picture halt."""
    scene = load(EXAMPLES / f"{name}.py")
    scene.live = True
    r = Renderer.of(scene)
    try:
        if not r.card:
            pytest.skip("this computer has no OpenGL 4.3")
        r.rehearse(scene)
        ready = r.card.compiled
        for t in np.arange(0, scene.seconds * 1.5, .23):
            for stack, _ in scene.frame(float(t), 1.0, (.3, .2)).loose:
                r.card.prepare(stack)
        assert ready > 5 and r.card.compiled == ready
    finally:
        r.close()
