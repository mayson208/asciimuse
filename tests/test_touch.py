"""Wind from a fast sweep, and an answer to a click. Without a hand nothing changes, and with one nothing jumps."""
from pathlib import Path

import numpy as np
import pytest

from asciimuse import Loose, Stack
from asciimuse.commands.tools import still
from asciimuse.engine.renderer import Renderer
from asciimuse.script.load import load
from asciimuse.script.touch import CALM, CLICKS, FADES, GUSTS, REST, Hand, Touch

EXAMPLES = Path(__file__).parent.parent / "examples"
PIECES = sorted(p.stem for p in EXAMPLES.glob("*.py") if p.stem != "cube")


def sweep(hand, seconds, begin=0.0):
    """Once from left to right in so many seconds."""
    many = round(seconds * 60)
    for i in range(many + 1):
        hand.move(begin + i / 60, -.9 + 1.8 * i / many, 0, 1 / 60)
    return begin + seconds


def test_only_a_fast_sweep_makes_wind():
    slow, fast = Hand(), Hand()
    end = sweep(slow, 1.5)
    assert not slow.at(end, (0, 0)).gusts
    end = sweep(fast, .3)
    felt = fast.at(end + .1, (0, 0))
    assert 4 <= len(felt.gusts) <= GUSTS and all(g[3] > 0 for g in felt.gusts) and felt.wind > .3
    assert abs(fast.at(end + CALM - .35, (0, 0)).wind) < .05 and not fast.at(end + CALM, (0, 0)).gusts


def test_strikes_are_never_close_together():
    """What lights the whole picture may not flash quickly, however fast somebody clicks."""
    hand, seen = Hand(), set()
    for i in range(80):
        t = i * .1
        hand.click(t, 0, 0)
        now = hand.at(t, (0, 0))
        assert len(now.clicks) <= CLICKS and len(now.strikes) == 3
        seen |= {round(t - s[0], 3) for s in now.strikes if s[0] < FADES}
    assert np.diff(sorted(seen)).min() >= REST - 1e-6


def test_the_card_stirs_letters_as_numpy_does():
    r = Renderer()
    if not r.card:
        pytest.skip("this computer has no OpenGL 4.3")
    try:
        at = np.random.default_rng(1).uniform(-1, 1, (4000, 2)).astype("f4")
        stack = Stack([Loose(at, .02, np.full((4000, 3), .5), 33)], give=(.7,))
        stack.touch = Touch((0, 0), [(.2, .1, .1)], [(.15, -.2, 0, .15, .02), (.3, .3, .1, .1, 0)])
        buf, n = r.card.run(stack)
        card = np.frombuffer(buf.read(n * 48), "f4").reshape(-1, 12)
        plain = stack.packed()
        assert len(card) == len(plain) == 4000 and np.abs(plain[:, :2] - at).max() > .03
        np.testing.assert_allclose(card[:, :2], plain[:, :2], atol=4e-3)
        np.testing.assert_allclose(card[:, 6:9], plain[:, 6:9], atol=4e-3)
    finally:
        r.close()


@pytest.mark.parametrize("name", PIECES)
def test_every_piece_answers_and_comes_to_rest(name):
    scene = load(EXAMPLES / f"{name}.py")
    r = Renderer.of(scene)
    try:
        if not r.card:
            pytest.skip("this computer has no OpenGL 4.3")
        t = scene.seconds * .62

        def picture(*hand):
            return still(r, scene, t, Touch((0, 0), *hand)).astype(int)
        rest = picture()
        assert np.array_equal(rest, still(r, scene, t, (0, 0)))
        assert (np.abs(picture([(.3, .1, .2)]) - rest).max(-1) > 40).mean() > .004, "a click has to be seen"
        assert (np.abs(picture((), [(.1, 0, 0, .15, 0)]) - rest).max(-1) > 40).mean() > .002, "wind has to be seen"
        assert np.abs(picture([(FADES - .01, .1, .2)], [(CALM - .01, 0, 0, .19, 0)]) - rest).mean() < .6, "it has to be over before it is forgotten"
    finally:
        r.close()
