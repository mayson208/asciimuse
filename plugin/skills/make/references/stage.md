# The tools

Two halves: `plan(k)` builds things once out of letters, `draw(t, mouse, k)` is one moment, 60 times a second. `k` is the letter size, about 1.

```python
import numpy as np
from asciimuse import look, on_card
from asciimuse.craft import bump, chance, cloud, colour, felt, kept, smooth, sparks, spline, touch, turned
from asciimuse.stage import Maker, Stage, perform, seen_at

EYE, SUN = (3, 2, 10.6), (-.5, .7, .6)        # where the camera stands, where the main light comes from

@kept
def plan(k):
    kit = Maker(max(k, .42), eye=EYE)
    kit.ball((0, 0, 0), 1.0, "#ff8030")
    return on_card({"scene": kit.done(sun=SUN)})

def draw(t, mouse, k):
    p, t, mouse = plan(k), float(t), touch(mouse)
    s = Stage(t, mouse, k, eye=EYE, aim=(0, 0, 0))
    s.sky("#5a7fd0", .14); s.sun(SUN, "#fff0d8", .9); s.rim("#7aa0ff", .45)
    return s.picture([s.stars(), s.solid(p["scene"]), s.motes("dust", 120)], give=(0, .1))

scene = perform(draw, plan, seconds=14)        # shape="tall", "wide" or "portrait"; letters=70; ending="dissolve" or "scatter"
scene.play()
```

**Measures.** x right, y up, z towards you. With the camera 11 away you see, around `aim`: tall 5.6 across and 6 high, portrait 4.8 by 6, wide 12 by 6. A subject is 3 to 4 high, or 4 wide. Angles are in radians. For a wide piece give the ground `x=(-9, 9)`. Colours are `"#rrggbb"`, `colour("#rrggbb")`, which is three numbers from 0 to 1 (as light adds up, so not hex / 255: do not pick letters by their colour, give them a `tag`), or `(n, 3)` for one of each letter.

## Maker: building
`kit.set(born=2.0, group=1, sway=.1)` holds for everything after it, until the next `set()`. **Each `set` starts from nothing: repeat `born` when you only change the group.** What is `born` comes together from loose letters in its own colour within a second. For a clean fade instead: `born=-9`, and `here=smooth(2, 3, t)` in `solid`.

| | |
|---|---|
| `kit.body(parts, melt=.05, paint=None)` | **Animals, people, clouds, fruit, anything soft.** Parts melt into each other: `("ball", middle, r or (rx, ry, rz), rgb)`, the same with turns `((2, .5),)` as a fifth, `("bone", from, to, r_from, r_to, rgb)`. **`fur=.08, comb=(-.4, -1, 0)`** gives it real tufts that stand off its outline, for every animal with hair or down; `paint` may return `"fur"` for each letter: short on the face (.03), 0 on nose, eyelids and paws, long on chest and tail |
| `kit.ball(at, r, rgb, paint)` · `kit.box(at, half, rgb, paint, faces="+x-x+y-y+z-z")` | r may be three numbers. `half` is half of each size |
| `kit.pipe(points, r, rgb, r2=None, paint=, ends=True)` | Tails, branches, horns, cables, cylinders. `spline([...])` makes points smooth. For a stripe or suckers on one side of a bent pipe use `n`, not `v`: `v` begins anywhere. r may be `lambda u: ...`. What bends sharply is better made of `body` bones |
| `kit.lathe([(out, height), ...], rgb, paint, at=, sides=0)` | Anything turned: vases, towers, wheels lying down, trunks. `sides=6` for flat sides. From bottom to top |
| `kit.surface(shape, rgb, paint, out="round")` | Any `shape(u, v)` that gives places `(n, 3)`, u and v from 0 to 1. `out`: a direction for open surfaces |
| `kit.sheet(shape, rgb, paint)` | The same for thin things seen from both sides: petals, wings, leaves, sails, flags |
| `kit.ground(height, rgb, x=(-6, 6), z=(-9, 6), paint)` | `height(x, z)`: hills, snow, water, floor. Cliffs and walls are better as a `surface`. `paint(x, z, p, n)` |
| `kit.plate([(x, y), ...], thick, rgb, at=, turns=((1, .4),), paint, edge)` | **Anything flat with an outline:** guitar, key, star, gear, sign, wing of a plane. `spline([...])` makes the outline round. `paint(x, y, p, n)` for its two faces, `edge` is the colour of its side |
| `paint=lambda u, v, p, n: kit.glass(p, n)` | Things you look into: bottles, bowls, hourglasses, bubbles. Only edges and a streak of light stay. It returns a dictionary with its own `keep`; to cut more away: `g = kit.glass(p, n); g["keep"] = g["keep"] & (p[:, 1] > 0)` |
| `kit.backdrop(lambda x, y: {...}, aim=AIM)` | **The sky or wall behind everything,** always square to the camera and larger than the picture. x, y are the measures of the picture: (0, 0) its middle, y 3 its top edge. Returns at least `rgb`; `glow` is .5 when you say nothing. Wide pieces: `wide=16`. Things in front of it get a smaller `far`, `s.stars()` lie just before it, also on a coloured sky. For day that becomes night: `rgb=blend(day, night, k)` in `solid`, for the letters with its `tag` |
| `kit.title("2026", at, high, rgb)` | Big letters built of small ones |
| `kit.text("words", at, high, rgb, way, n)` · `kit.round_text(text, r, at, high, rgb, lies=False)` | Single letters to read. `at` is the middle. `way` is where the line runs, `n` where it looks. Keep `high` above .11, and at least .12 in front of any surface, or it sinks in |
| `kit.add(p, n, way, rgb, ...)` | Your own letters: places, which way each looks, which way it is written (a stalk: `sign="-"` with `way` along it). To fill a surface lay them `kit.size` apart |
| `kit.place(at, turn=0, big=1)` | Everything after it stands there. `kit.place()` goes back. A positive turn brings the front towards +x. Far things get larger letters by themselves, so use it for far things |
| `kit.where(point)` | Where a point stands in the scene after `place`: for the pivot of a group |
| `kit.done(sun=SUN, hollow=1.0)` | One list for `on_card`. Works out shadows (`sun`) and dark corners (`hollow`). Both stay where they were built: things that travel far, and things that glow, go in a kit of their own with `done(hollow=0)` |
| `seen_at(x, y, far, EYE, aim)` | The place that far away that is seen at x, y of the picture, for moons and mountains: (0, 0) the middle, (2.8, 3) the top right corner of a tall one. A ball of r there looks `r * 11 / far` large |

**In `paint`:** `p` are places in the measures of the thing itself: with `at` in it, but before `place`. `n` is which way the surface looks. `u, v`: ball and lathe from one end to the other and round, pipe along and round, box and surface over the face; a box asks once for each face: `n[:, 1] > .5` is its top. Only `body` parts take `turns`; turn other things with `place` or a group. In `body`, `who` is the number of the part in your list that each letter lies on. A `lathe` or `ball` starts its round at +x or +z: use `np.arctan2(p[:, 0] - x, p[:, 2] - z)`, which is 0 at the front.

`paint(u, v, p, n)`, and `paint(p, n, who)` in `body`, returns a dictionary with any of these, each one number or one for each letter:
`rgb` (n, 3) · `light` 0 to 1.2, the pattern: planks, feathers, scales · `glow` shines by itself · `shine` 0 cloth to 1 chrome · `sign` a letter such as `"#"`, or codes (`ord(c) - 32`), 0 lets the light choose · `keep` True or False, cuts holes · `sway` how far wind moves it · `rim` 0 for dark lines and dark flat things that must not catch the light from behind · `tag` any number of your own, read as `y["tag"]` in `draw` · `born` the second it arrives · `hides` 0: does not cover what is behind (built things cover from the start of their fade, `points` and `motes` never do). What lies less than about .06 in front of something does not cover it: sauce on ice, a pupil on an eye. Keep .08 between them, or paint it into the surface underneath.
These also work as extras: `kit.ball(at, 1, rgb, shine=.8, glow=.3)`.

## Stage: one moment
| | |
|---|---|
| `Stage(t, mouse, k, eye, aim, lens=4.6, lean=.16)` | The camera. Move `eye` and `aim` slowly with t. `lean` is how far it follows the pointer |
| `s.sky(rgb, .14)` · `s.sun(way, rgb, .9)` · `s.lamp(at, rgb, power, reach)` · `s.rim(rgb, .45)` · `s.fog(rgb, begin, end)` | Light. The first `sun` throws the shadows, so its way must be the one given to `done()`. Up to six lamps. Fog is measured from the camera |
| `s.solid(y, groups=None, move=None, light=1, glow=1, here=1, rgb=None)` | What you built, lit. `groups={1: (((axis, angle), ...), pivot, shift)}` turns and moves group 1 as one. The first turn in the list happens first. Positive angles: axis 0 nods the front down, 1 turns the front towards +x, 2 tips the top towards -x. A fourth thing is the group it hangs on, for a jaw on a head or a hand on an arm: `2: (turns, pivot, (0, 0, 0), 1)`. Pivots are where things were built. Group 0 is everything without a group: give a body that moves a number of its own. Groups you do not name stay where they are.<br>**A limb of something that stands turned** by `place(AT, T)`: turn back, bend, turn again, `{2: (((1, -T), (0, bend), (1, T)), KNEE)}`, with the pivot worked out once at the top of the script: `KNEE = Maker(1).place(AT, T).where((.3, -.8, .1))`. **A hundred small things** (notes, butterflies, tulips): build each round (0, 0, 0) with its own group number, work out a table of (x, y, z, size) for each in numpy at this moment, and in `move`: `q = look(table, y["group"]); return np.column_stack([p[:, i] * q[:, 3] + q[:, i] for i in range(3)])`. Such a kit gets `done(hollow=0)` and throws no shadow. `move(p, y)` gives new places after the groups have moved (`p` is where the letter is now, `y["p"]` where it was built): waves, swimming, breathing. It does not turn the shading, so darken the back of a wave through `light`; `y["group"]`, `y["luck"]` (0 to 1) can be used in it. `here` fades in, 0 to 1. `rgb=blend(y["rgb"], colour("#d06020"), k)` gives other colours: autumn, dusk, heat.<br>**They multiply what was built:** what shall glow later is built with `glow=1` and gets `glow=0` until then. **They may be one number for each letter,** worked out from `y = p["scene"]`: `y["p"]` places, `y["n"]`, `y["rgb"]`, `y["light"]`, `y["glow"]`, `y["luck"]`, `y["group"]`, `y["born"]`. This is the strongest tool there is: heat that climbs through a dragon, foam on the tops of waves, words that light up letter by letter |
| `s.points(p, rgb, size=.03, signs="*", light=1)` | Loose shining letters in space. `p`, `rgb`, `size` and `light` may be one or one for each letter, from `on_card` or not |
| `s.stars(380, power=1)` · `s.motes(kind, 300)` | kinds: snow, rain, dust, fireflies, embers, petals, leaves, bubbles. With `low=, high=, wide=, rgb=, power=, size=, signs=, come=(from, to)`, and `deep=(-8, -3)` for a range of z, such as rain behind a window |
| `s.burst(at, start, rgb, big=1, many=260, flat=0, way=None, every=None)` | An even ball of sparks at second `start`: a firework, an explosion. `way=(0, 1, 0), fall=1.2` throws it upwards: a splash, a fountain. `every=5` repeats it for ever |
| `s.beam(start, end, wide, rgb, narrow=.05, power=.5)` | A cone of light: lighthouse, headlamp, torch, sun through a window. Fade it with `power` |
| `s.fire(at, high=1.5, wide=.5, rgb="#ff6a1c", start=0)` | Flames with a bright heart and sparks: campfire, torch, engine, candle (`many=700`). It needs a `lamp` in its middle |
| `s.smoke(at, rgb, start=0, stop=1e9, rise=2.6, wide=.9, begin=.15, way=(.15, 1, 0), over=4, under=None)` | Smoke, steam, dust behind a car: soft puffs that rise and grow. `under="#ff7020"` lights it from below. More `many` for a big one |
| `s.picture(layers, give=(...))` | Puts it together. `give` per layer: how much a hand moves it. 0 sky, .05 a house, .5 cloth, 1 petals |

## Small maths (`asciimuse.craft`)
`smooth(a, b, x)` 0 to 1 with a soft step · `bump(x, middle, wide)` a hill · `chance(x, 3.0)` steady luck, 0 to 1 · `cloud(x, y)` soft noise, 0 to 1 · `spline(points)` · `turned(p, (axis, angle), ...)` · `gust(t, place)` wind · `grown(t, start, over)` grows a little too far and settles · `blend(a, b, k)` (k one per letter) · `unit(rows)` · `codes("abc")` · `dot(rows, way)`.

**On the card:** what comes out of `on_card` lives on the graphics card. Ordinary numpy works on it: `+ - * /`, `np.sin`, `np.exp`, `np.where`, `np.clip`, `np.hypot`, `np.column_stack`, `p[:, 0]`, `a[:, None]`, `look(table, i)`. `look` picks rows of a small table, at most 4 columns wide, by a whole number for each letter. Not: slices like `p[:, 0:2]`, loops over letters, `.sum()`, sorting, boolean picking `a[mask]`. Do those in `plan`, before `on_card`.

## The hand
`mouse[0]`, `mouse[1]` go from -1 to 1. `mouse.wind` is a sweep, about -1 to 1. `felt(mouse, rise, fade)` gives how strongly each click is still felt; `.max()` for one number. Add `strikes=True` for anything that lights the whole picture. `sparks(mouse, [colours], k, signs="*+.", fall=.35)` is a layer: put `sparks(...)` in the list for `picture`. Give the piece one answer of its own: it blinks, jumps, rings, lights up.
