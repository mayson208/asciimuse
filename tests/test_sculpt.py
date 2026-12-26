"""Bodies are built from bones. These tests hold the proportions and what the light needs to know."""
import numpy as np
import pytest

from asciimuse.things.sculpt import FINGERS, Form, hand, relief

STRAIGHT = dict.fromkeys(FINGERS, (0, 0, 0))
POINTING = {"index": (-3, 9, 6), "middle": (38, 94, 50), "ring": (46, 95, 50), "little": (50, 90, 45)}
BOX = (-.3, -.75, 2.3, .85)


def test_a_hand_has_human_proportions():
    _, at = hand(STRAIGHT)
    tip = {name: at[name][-1][0] for name in FINGERS}
    assert tip["middle"] == max(tip.values()) and tip["little"] == min(tip.values())
    for name in FINGERS:
        bones = np.linalg.norm(np.diff(at[name], axis=0), axis=1)
        assert bones[0] > bones[1] >= bones[2]                               # every bone is shorter than the one before it
        assert bones[0] == pytest.approx(bones[1] + bones[2], rel=.18)
    assert .95 < tip["middle"] - at["middle"][0][0] < 1.2                    # a middle finger is about as long as the palm


def test_only_the_index_sticks_out_when_it_points():
    form, at = hand(POINTING)
    r = relief(form, BOX, .02)
    beyond = 1.6
    on, who = r.at(np.full(200, beyond), np.linspace(-.7, .8, 200), "hit", "who")
    assert on.any() and set(who[on]) == {[g[0] for g in form.groups].index("index")}
    for name in ("middle", "ring", "little"):
        assert at[name][-1][2] < at[name][0][2] - .3                         # folded to the palm, away from us
        a, b, c = at[name][1:4]
        assert np.dot(b - a, at[name][1] - at[name][0]) < .02 * np.linalg.norm(c - a) + .02


def test_relief_knows_the_shape_of_a_ball():
    ball = Form().group("ball", balls=[((0, 0, 0), (.5, .5, .5))])
    r = relief(ball, (-.6, -.6, .6, .6), .02)
    x, y = np.array([0, .3, 0, .59]), np.array([0, 0, -.3, .59])
    hit, depth, facing = r.at(x, y, "hit", "depth", "facing")
    assert hit.tolist() == [True, True, True, False]
    np.testing.assert_allclose(depth[:3], [.5, .4, .4], atol=.02)
    np.testing.assert_allclose(facing[:3], [[0, 0, 1], [.6, 0, .8], [0, -.6, .8]], atol=.05)
    bx, by, way = r.border(.05)
    np.testing.assert_allclose(np.hypot(bx, by), .5, atol=.03)
    assert np.abs((way * np.column_stack([bx, by])).sum(1)).max() < .06      # the line runs around it


def test_a_line_and_a_shadow_lie_between_two_fingers():
    two = Form().group("palm", bones=[((-1, 0, 0), (-.8, 0, 0), .1, .1)])
    for name, y in (("a", .1), ("b", -.1)):
        two.group(name, bones=[((-.4, y, 0), (.4, y, 0), .1, .1)])
    clear, edge = relief(two, (-.6, -.3, .6, .3), .01).at([0, 0], [0, .1], "open", "edge")
    assert clear[0] < clear[1] - .15 and edge[0] > .5 > edge[1]


def test_turning_keeps_the_form():
    form, _ = hand(POINTING)
    p = np.random.default_rng(2).uniform(-1, 1, (50, 3)).astype("f4")
    c, s = np.cos(.7), np.sin(.7)
    q = np.column_stack([p[:, 0] * c - p[:, 1] * s, p[:, 0] * s + p[:, 1] * c, p[:, 2]]).astype("f4")
    bones = Form([(n, m, b, [], g) for n, m, b, _, g in form.groups])
    np.testing.assert_allclose(bones.turned((2, .7)).distance(q)[0], bones.distance(p)[0], atol=1e-5)
