<h1 align="center">asciimuse</h1>
<p align="center"><b>Tell Claude Code what you imagine. Get glowing, moving 3D art made of letters.</b><br>
One Python script decides every letter on the screen. It runs live, in its own window.</p>

<p align="center"><img src="docs/media/hero.webp" alt="Three pieces, each growing while its script types itself below" width="900"></p>

## Try it

In [Claude Code](https://claude.com/claude-code):

```
/plugin marketplace add mayson208/asciimuse
/plugin install asciimuse@asciimuse
```

Then say what you see in your head:

```
/asciimuse:make a fox asleep in the snow under northern lights
```

Claude directs it, writes the script, looks at its own pictures, repairs what is wrong, and opens the window. That takes some minutes. Say "slower", "more purple" or "a bigger moon", and it changes that. The first time, it installs the tool as well. Ask for low, medium, high or max effort to choose how much work goes into a piece.

<p align="center"><img src="docs/media/wishes.webp" alt="A bonsai, a toucan, a snow globe, an ice cream sundae, a spider in its web and a game of chess" width="840"><br>
<sub>Made by Claude on medium effort, from one idea each: a bonsai through the seasons, a toucan, a snow globe, a sundae in a neon diner, a spider's web in the dew, a king that falls.</sub></p>

## Without Claude

With [uv](https://docs.astral.sh/uv/getting-started/installation/) and [Git](https://git-scm.com/downloads). uv fetches Python by itself if yours is older than 3.12.

```
uv tool install git+https://github.com/mayson208/asciimuse
asciimuse new owl.py
asciimuse play owl.py
```

<img src="docs/media/owl.webp" alt="An owl on a tree stump beside a lantern" width="300" align="right">

`new` writes a small finished piece, this owl, for you to change. `play` opens the window. Then:

```
asciimuse look owl.py
asciimuse export owl.py
```

`look` saves a sheet of pictures, `export` a video. Both go to a folder `out` where you are, and print where that is. Nothing is ever overwritten by a video.

Update it with `uv tool upgrade asciimuse`, remove it with `uv tool uninstall asciimuse`. It is not on PyPI: a package of that name there is not this one.

<br clear="right">

## What it needs

Windows, macOS or Linux, and a graphics card with OpenGL 3.3 or newer.

- **With OpenGL 4.3**, which nearly every Windows or Linux computer of the last ten years has, the card does the work. On an RTX 4070 all pieces run at 60 frames a second. A weaker computer gets fewer letters by itself.
- **On a Mac** there is no 4.3, and the window shows only a few pictures a second. Videos come out the same there, they only take longer.
- Over a remote desktop or in a virtual machine there is often no graphics card to draw with.

**"asciimuse" is not found?** Run `uv tool update-shell` and open the terminal again.

## Eleven pieces

Each is one script, and nothing in it is a picture or a video. Get the folder with `git clone https://github.com/mayson208/asciimuse`, and `asciimuse play asciimuse/examples` opens all of them.

| | | |
|:-:|:-:|:-:|
| ![A bouquet](docs/media/bouquet.webp) [bouquet.py](examples/bouquet.py) | ![A neon street in the rain](docs/media/city.webp) [city.py](examples/city.py) | ![A chromosome made of DNA](docs/media/dna.webp) [dna.py](examples/dna.py) |
| ![An eye between red petals](docs/media/eye.webp) [eye.py](examples/eye.py) | ![A blue flower under a flower of stars](docs/media/flower.webp) [flower.py](examples/flower.py) | ![A sports car in a tunnel](docs/media/car.webp) [car.py](examples/car.py) |
| ![A haunted house](docs/media/haunted.webp) [haunted.py](examples/haunted.py) | ![A dragon in a koi pond](docs/media/koi.webp) [koi.py](examples/koi.py) | ![A spider lily and its reflection](docs/media/lily.webp) [lily.py](examples/lily.py) |
| ![A phoenix](docs/media/phoenix.webp) [phoenix.py](examples/phoenix.py) | ![A New Year's tree](docs/media/tree.webp) [tree.py](examples/tree.py) | |

## In the window

| | |
|---|---|
| Sweep the mouse over the art | wind |
| Click | the piece answers, each in its own way |
| Up, down | more and smaller letters, or fewer and bigger ones |
| 1 to 5 | another look: glow, code, terminal, words, ink |
| G | all pieces in the folder |
| E | save a video |
| Space, R, Tab, Esc | pause, from the beginning, only the art, close |

A piece grows once and then lives on until you close it. Save the script in an editor, and the window shows the change.

## Videos

`asciimuse export owl.py` makes a tall video for TikTok or Reels, 1080x1920 at 60 frames a second, with the script typing itself under the art. It takes a minute or two and is often 30 to 80 MB. The window can do the same with E.

| | |
|---|---|
| `--size wide` | side by side, 1920x1080. Also `square`, or your own, like `1280x720` |
| `--art-only` | without the script, 1080x1152 |
| `--seconds 40` | longer than the piece: it goes on live |
| `--no-credit` | without "made with asciimuse" |
| `--out clip.mp4` | another name or folder |

Lines such as `#> 2.4 3` in a script say what is typed and when: the next 3 lines, from second 2.4.

## Writing one yourself

```python
import numpy as np
from asciimuse import on_card
from asciimuse.craft import kept, touch
from asciimuse.stage import Maker, Stage, perform

@kept
def plan(k):                                   # built once, out of letters
    kit = Maker(k)
    kit.set(group=1)                           # what turns as one
    kit.ball((0, 0, 0), 1.4, "#ff8030", lambda u, v, p, n: {"light": .5 + .5 * (np.sin(v * 50) > 0)})
    kit.set()
    kit.ground(lambda x, z: -1.4 + 0 * x, "#205040")
    return on_card({"scene": kit.done(sun=(-.5, .7, .6))})

def draw(t, mouse, k):                         # one moment, 60 times a second
    s = Stage(t, touch(mouse), k)
    s.sky("#5a7fd0", .14)
    s.sun((-.5, .7, .6), "#fff0d8", .9)
    s.rim("#7aa0ff", .45)
    turn = {1: (((1, t * .3), (2, .3)), (0, 0, 0))}
    return s.picture([s.stars(), s.solid(plan(k)["scene"], turn), s.motes("snow")])

scene = perform(draw, plan, seconds=14)
scene.play()
```

All tools are on [one page](plugin/skills/make/references/stage.md), and what makes a piece good on [another](plugin/skills/make/references/craft.md).

| | |
|---|---|
| `asciimuse look x.py --at 9` | one moment at full size. `--zoom 0.1,0.4,3` goes three times closer to a place |
| `asciimuse check x.py` | finds mistakes, and warns when it flashes too fast |
| `asciimuse speed x.py` | how long a picture takes |
| `asciimuse undo x.py` | brings the version before back |

A piece is a Python program. Read one you got from a stranger before you run it, as with any program. `check` tells you when a script openly reaches outside Asciimuse, but it is no wall. The gallery never draws a script by itself unless you have opened it, or its whole folder. For that, the tool keeps a list in the folder `.asciimuse` in your home folder.

## Licence

[MIT](LICENSE). The font in it is Cascadia Mono, under the [SIL Open Font License](src/asciimuse/fonts/OFL.txt). What you make with it is yours.
