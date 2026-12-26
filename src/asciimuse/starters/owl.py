"""An owl by a lantern.

A lantern lights up in the dark. Its light finds a stump, and an owl that is asleep on it. The owl opens its eyes, looks round, and
opens its wings, and the fireflies come together and write a wish in the sky. After that it stays and watches your pointer.

Measures: the owl stands near 0 and is about two high. x runs to the right, y up, z towards you.
"""
import numpy as np

from asciimuse import on_card
from asciimuse.craft import bump, chance, cloud, colour, felt, kept, smooth, sparks, spline, touch
from asciimuse.stage import Maker, Stage, perform

#> 0.2 3
SECONDS = 16
# The story, in seconds
LAMP, OWL, WAKES, WINGS, WISH = .6, 2.0, 5.0, 8.2, 9.6

WOOD, BARK, MOSS = colour("#a8703c"), colour("#6a4630"), colour("#4f9a4a")
#> 2.6 1
FEATHER, BELLY, GOLD, BEAK = colour("#8a5a34"), colour("#f0d2a0"), colour("#ffc637"), colour("#ff9a2a")
FIRE, NIGHT = colour("#ffa040"), colour("#5a7fd0")
EYE, SUN = (4.0, 2.4, 10.2), (-.5, .7, .6)                                      # where the camera stands, and where the moon is
LANTERN = np.array([1.62, -1.02, .75])
HEAD, LEFT, RIGHT = 1, 2, 3                                                  # parts that move as one
LID, GLINT = 1, 2


# ---------------------------------------------------------------------------------------------------------------
# Building, once for each size of letters
# ---------------------------------------------------------------------------------------------------------------
#> 4.2 4
def owl(kit):
    def coat(p, n, who):
        """Feathers lie in rows like tiles. The belly is pale, with small marks."""
        side = np.arctan2(p[:, 0], p[:, 2]) * 5
        row = p[:, 1] * 7 + .8 * np.abs((side + .5 * (np.floor(p[:, 1] * 7) % 2)) % 1 - .5) * -1
        tip = 1 - row % 1
        pale = smooth(.25, .5, n[:, 2]) * smooth(.5, .35, np.abs(p[:, 0])) * smooth(1.0, .7, p[:, 1])
        rgb = FEATHER * (1 - pale)[:, None] + BELLY * pale[:, None]
        return {"rgb": rgb, "light": (.62 + .5 * smooth(0, .8, tip)) * smooth(1.0, .84, tip) + .2 - .25 * pale * (chance(np.floor(row), np.floor(side)) > .7)}
    kit.set(born=OWL)
    kit.body([("ball", (0, .15, 0), (.68, .92, .60), FEATHER), ("ball", (0, -.42, .05), (.55, .50, .52), FEATHER)], .10, coat)
    for x in (-.24, .24):                                                    # toes that hold the edge
        for i in range(3):
            kit.pipe(spline([(x + (i - 1) * .1, -.78, .34), (x + (i - 1) * .13, -.80, .60), (x + (i - 1) * .14, -.93, .66)]), .042, BEAK, shine=.4)
    kit.set(born=OWL + .5, group=HEAD)

    def face(p, n, who):
        """Two pale discs with fine rays round the eyes."""
        out = coat(p * [1, .8, 1], n, who)
        far = np.hypot(np.abs(p[:, 0]) - .27, p[:, 1] - 1.32)
        disc = smooth(.36, .31, far) * (p[:, 2] > .2)
        rays = .75 + .25 * np.cos(np.arctan2(p[:, 1] - 1.32, np.abs(p[:, 0]) - .27) * 18)
        out["rgb"] = out["rgb"] * (1 - disc)[:, None] + BELLY * disc[:, None]
        out["light"] = out["light"] * (1 - disc) + disc * rays - .5 * bump(far, .345, .025)
        out["keep"] = (far > .15) | (p[:, 2] < .3)                           # nothing under the eyes, or it shines through the black of them
        return out
    kit.body([("ball", (0, 1.28, .02), (.66, .52, .54), FEATHER), ("bone", (-.42, 1.62, 0), (-.56, 1.98, .02), .15, .02, FEATHER),
              ("bone", (.42, 1.62, 0), (.56, 1.98, .02), .15, .02, FEATHER), ("ball", (-.27, 1.32, .36), (.30, .30, .16), BELLY), ("ball", (.27, 1.32, .36), (.30, .30, .16), BELLY)], .05, face)
    kit.pipe(spline([(0, 1.26, .56), (0, 1.16, .70), (0, 1.02, .66)]), lambda u: .085 * (1 - u) ** .7 + .01, BEAK, shine=.8, light=1.1)
    for side, group in ((-1, LEFT), (1, RIGHT)):                             # wings: three rows of feathers, the lower ones longer
        kit.set(born=OWL + .3, group=group)
        for row, (many, long, wide, back) in enumerate(((7, .95, .10, 0), (6, .62, .11, .035), (5, .36, .12, .07))):
            for i in range(many):
                a = (i + .5) / many
                root = np.array([side * (.60 + .03 * back), .72 - .46 * a, .20 - .42 * a])

                def quill(u, v, root=root, a=a, long=long, wide=wide, back=back, side=side):
                    w = (v - .5) * 2 * wide * np.sin(np.pi * np.clip(u, .02, .98) ** .55) ** .6
                    return root + np.column_stack([side * (.10 * np.sin(u * 2.2) + back), -long * u * (1 - .25 * a), w - .22 * u + .02 * a])
                kit.sheet(quill, FEATHER * (.8 + .2 * row) + BELLY * .10 * row, lambda u, v, p, n: {"light": .45 + .55 * np.abs(np.cos(v * 9)) * (.4 + .6 * u) + .4 * bump(v, .5, .05) + .35 * smooth(.88, .98, u)})


def eyes(kit):
    """In a kit of their own, with finer letters. The lids are always there; draw() says how far down they are."""
    kit.set(born=OWL + .5, group=HEAD)
    for x in (-.27, .27):
        def iris(u, v, p, n, x=x):
            far = np.hypot(p[:, 0] - x, p[:, 1] - 1.32)
            rays = .8 + .2 * np.cos(np.arctan2(p[:, 1] - 1.32, p[:, 0] - x) * 24)
            ring = smooth(.082, .094, far)                                   # 0 in the black of the eye
            return {"rgb": GOLD * ring[:, None] + colour("#050308") * (1 - ring)[:, None], "light": .8 * rays, "glow": .5 * ring * rays * smooth(.20, .15, far)}
        kit.ball((x, 1.32, .47), (.185, .185, .10), GOLD, iris, shine=1.0)
        kit.ball((x + .05, 1.385, .575), .028, "#ffffff", glow=1.0, tag=GLINT)          # the little light that makes an eye alive
        kit.ball((x, 1.32, .45), (.215, .215, .25), FEATHER, lambda u, v, p, n: {"light": .75 + .3 * np.sin(p[:, 1] * 70), "keep": n[:, 2] > -.1}, tag=LID, rim=.2)


def night(kit):
    kit.set(born=1.1)

    def bark(u, v, p, n):
        return {"light": .45 + .55 * np.abs(np.sin(v * 40 + 3 * np.sin(u * 5))), "rgb": BARK * (1 - smooth(.4, .6, cloud(p[:, 0] * 4 + 9, p[:, 1] * 3 + p[:, 2] * 4)))[:, None] + MOSS * smooth(.4, .6, cloud(p[:, 0] * 4 + 9, p[:, 1] * 3 + p[:, 2] * 4))[:, None]}
    kit.lathe([(1.35, -2.0), (1.0, -1.8), (.86, -1.4), (.84, -.92)], BARK, paint=bark)
    kit.lathe([(.84, -.92), (.02, -.90)], WOOD, paint=lambda u, v, p, n: {"light": .55 + .45 * np.cos(np.hypot(p[:, 0], p[:, 2]) * 48)}, out=(0, 1, 0))      # rings of the years

    def grass(x, z):
        return -1.95 + .35 * cloud(x * .6 + 5, z * .6 + 20)
    kit.ground(grass, MOSS, paint=lambda x, z, p, n: {"light": .35 + .5 * chance(x * 31, z * 17), "sign": np.where(chance(x * 7, z * 13) > .55, ord("v") - 32, 0)})
    for i in range(70):                                                      # tall blades that the wind and your hand can bend
        x, z = 6 * chance(i, 1.0) - 3, 4.2 * chance(i, 2.0) - 1.2
        if np.hypot(x, z) > 1.3:
            y, tall, lean = float(grass(x, z)), .35 + .5 * chance(i, 3.0), .5 * (chance(i, 4.0) - .5)
            q = np.linspace(0, 1, int(tall / kit.size / .9))
            kit.add(np.column_stack([x + lean * q ** 2, y + tall * q, z + 0 * q]), (0, .3, 1), (lean * .5, 1, 0), MOSS, light=.5 + 1.1 * q, sign="-", sway=.35 * q ** 1.5, thin=1.0, hides=0.0)
    kit.set(born=LAMP)
    at = LANTERN
    kit.lathe([(.26, -.34), (.27, -.27), (.20, -.25)], "#5a6478", at=at, shine=.6)
    kit.lathe([(.24, .26), (.16, .36), (.05, .44)], "#5a6478", at=at, shine=.6)
    for i in range(4):
        a = i * np.pi / 2 + .5
        kit.pipe([at + (.20 * np.cos(a), -.26, .20 * np.sin(a)), at + (.20 * np.cos(a), .27, .20 * np.sin(a))], .018, "#8a94a8", shine=.6)
    kit.pipe(at + spline([(-.14, .40, 0), (0, .66, 0), (.14, .40, 0)]), .014, "#8a94a8")
    kit.ball(at + (0, -.04, 0), (.075, .15, .075), FIRE, light=.2, glow=1.0, hides=0.0)


@kept
def plan(k):
    kit = Maker(max(k, .42), eye=EYE)
    owl(kit)
    night(kit)
    fine = Maker(max(k, .42) * .55, eye=EYE)
    eyes(fine)
    words = Maker(max(k, .42), eye=EYE)
    words.title("sleep well", (0, 2.55, -.6), .50, GOLD, glow=.7, light=.2)
    return on_card({"scene": kit.done(sun=SUN), "eyes": fine.done(hollow=0), "words": words.done(hollow=0)})


# ---------------------------------------------------------------------------------------------------------------
# One moment, 60 times a second
# ---------------------------------------------------------------------------------------------------------------
def draw(t, mouse, k):
    p, t, mouse = plan(k), float(t), touch(mouse)
    near = 1 - .22 * float(1 - smooth(1.5, 8.5, t))                           # a slow step back
    s = Stage(t, mouse, k, eye=np.array(EYE) * near, aim=(.0, .28 - .5 * (1 - near), 0))
    flame = float(smooth(LAMP, LAMP + .5, t)) * (.88 + .08 * np.sin(t * 9) * np.sin(t * 5.3) + .04 * np.sin(t * 17))
    s.sky(NIGHT, .14)
    s.sun(SUN, "#c4d4ff", .80)
    s.lamp(LANTERN, FIRE, 2.1 * flame, 1.25)
    s.rim(colour("#7aa0ff"), .45)
    s.fog("#0a1430", 13, 20)
    # Awake: it blinks, looks round once, then at the pointer. A click makes it jump and spread its wings
    fright = float(felt(mouse, .10, 1.1, strikes=True).max())
    look_ = .9 * float(bump(t, WAKES + 1.0, .45)) - .9 * float(bump(t, WAKES + 2.1, .45)) + float(smooth(WAKES + 3, WAKES + 4, t)) * .75 * mouse[0]
    spread = max(float(smooth(WINGS, WINGS + .7, t) * smooth(WISH + 2.4, WISH + 1.2, t)), fright)
    flap = spread * (1.05 + .22 * np.sin(t * 7))
    breath = .012 * np.sin(t * 1.8)
    parts = {
        HEAD: (((2, .10 * np.sin(t * .7)), (0, -.22 * mouse[1] * float(smooth(WAKES, WAKES + 1, t)) + .28 * float(smooth(WAKES + .4, WAKES - .3, t))), (1, look_)), (0, .95, 0), (0, breath + .06 * fright, 0)),
        LEFT: (((2, -1.45 * flap - .03), (1, -.35 * flap)), (-.52, .68, .05), (0, breath, 0)), RIGHT: (((2, 1.45 * flap + .03), (1, .35 * flap)), (.52, .68, .05), (0, breath, 0))}
    owl_and_night = s.solid(p["scene"], parts, light=.30 + .70 * smooth(0, 2, t))
    awake = float(smooth(WAKES - .3, WAKES + .5, t) * (1 - bump(t % 4.7, 2.0, .10)))
    edge = 1.09 + .48 * awake                                                # how far down the lids are
    high, tag = p["eyes"]["p"][:, 1], p["eyes"]["tag"]
    gaze = s.solid(p["eyes"], parts, here=np.where(tag == LID, smooth(edge, edge + .02, high), np.where(tag == GLINT, float(edge > 1.45), 1.0)))
    wish = float(smooth(WISH, WISH + 1.8, t))
    words = s.solid(p["words"], here=smooth(0, .12, wish * 1.12 - chance(p["words"]["p"][:, 0] * 7, p["words"]["p"][:, 1] * 9)), glow=.85 + .15 * np.sin(t * 2))
    return s.picture([s.stars(), owl_and_night, gaze, words, s.motes("fireflies", 90, low=-1.6, high=2.6, come=(3, 6)), sparks(mouse, [GOLD, BELLY, FEATHER], k, signs="@%&*", size=.026, fall=.5)],
                     give=(0, .06, .06, .5))


#> 8
scene = perform(draw, plan, SECONDS)
scene.play()
