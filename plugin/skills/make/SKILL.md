---
name: make
description: Makes glowing, moving 3D art out of letters (ASCII art animation) with the asciimuse Python tool, from a description, in its own live window or as a video. Use when someone asks for ASCII art, letter art, an animation made of text or symbols, a new asciimuse piece, or a change to one ("slower", "more purple").
argument-hint: "[what you imagine] [on low|medium|high|max]"
---

# Making a piece

You are the director and the maker. You get an idea, and you write one Python script that decides every letter on the screen. The tool draws it at 60 frames a second.

Read before you write: [stage.md](references/stage.md) (every tool, short) and [craft.md](references/craft.md) (what makes it good, and the mistakes that everyone makes once).

## Set up
Run `asciimuse --help`. If it is not there, install it: `uv tool install git+https://github.com/mayson208/asciimuse` (or `pip install git+https://github.com/mayson208/asciimuse`). Not from PyPI: a package of that name there is not ours. It needs Python 3.12 or newer and a graphics card with OpenGL 3.3, better 4.3.

## 1. Direct (think first, a few lines)
- **The subject.** One thing that fills about 60% of the height. What makes everyone recognise it, even as a black shape? List its three to six telling parts, and give those the most care. If it is a real animal or object, recall its true proportions and write them down as numbers.
- **The world.** Ground, sky or room, something near, something far. Never one object on black.
- **The story, in four lines.** It builds itself up in an order that has a reason. Something happens. A finale turns the subject into something more. Then something that goes on for ever.
- **The light.** One main light with a reason (moon, fire, window, neon), one glow in the opposite colour temperature, a rim of light from behind.
- **Three or four colours,** strong ones. Black stays black.
- **A few words,** if they belong: up to three, that can be read.

If the idea is unclear, choose. Do not ask questions back, unless the person asked to be asked.

## 2. Write
`asciimuse new NAME.py` writes a finished small piece (an owl by a lantern) that uses every tool. Read it once: it is the pattern. Then replace **everything** in it with your own: a new docstring, new measures, new parts.
- Usually 200 to 450 lines. Every line should be something you can see. Short lines where the video types them; elsewhere a long `paint` may be long.
- Do not be shy with detail: eight bodies, a hundred lumps and a village behind them still draw in 7 ms.
- Build in this order: subject, light, ground, background, loose things, words. Check after the subject.
- Only import `asciimuse`, `numpy`, `math` and `random`.

## 3. Look and fix
1. `asciimuse check NAME.py` finds mistakes.
2. `asciimuse look NAME.py --out out/a.png` gives six moments on one sheet. **Open the picture and look at it.** `--at 1,3,6,11,13,16` chooses the moments: always one at second 1.2, where the subject should already begin to be known, one in the finale, one 1.5 seconds before the end (after that it dissolves). `--at 9` alone gives one moment at full size, `--zoom=0.1,0.4,3` goes three times closer to that place: do that for every face. `--click=0.2,0.1` shows a click. `--live --at 30,60` shows what goes on after the end. The camera leans a little to and fro between the moments, as it does with a pointer.
3. Judge it as a stranger would, who does not know the idea:
   - What is it? Say it from the picture alone. If you have to explain, the shape is wrong. Fix shape before anything else.
   - Does anything float, sink into the ground, stick through something, have holes, or get cut off?
   - Is there detail of its own on every surface, and a clear light and dark side?
   - Is the picture filled, or is there a small thing in a black field?
   - Do the last moments differ from the first ones?
4. Write down the two or three worst things. Fix those, and nothing else. Look again.

| Effort | Rounds of look and fix | |
|---|---|---|
| low | 1 | quick ideas |
| **medium** | 2 | **the usual, when nothing was said** |
| high | 4 | pieces to post |
| max | best of 3 drafts, then 6 | say first that this uses a lot of their plan, and wait for a yes |

A round is a look at the whole sheet **and** one full-size moment. A crash or a typo does not count as a round. Something that is plainly broken is always fixed, whatever the level.

## 4. Show
- `asciimuse speed NAME.py`: most pieces take 4 to 8 ms, so there is room for more detail. Above 16 ms, use fewer letters, for example `perform(..., letters=60)`.
- `asciimuse play NAME.py` opens the window. It keeps running, so start it in the background. In it: sweep to make wind, click to touch, E saves a video, G shows other pieces.
- `asciimuse export NAME.py` saves a tall video without the window: the art above, the script typing itself below. `--size wide` puts them beside each other, `--art-only` leaves the script out.
- Say which lines that video types, and when, with a line above them: `#> 2.4 3` means the next 3 lines are typed from second 2.4. Four or five passages, about 15 lines in all, each just before what it makes appears: the times of the story, two or three short functions with a nice first sentence, and `scene = ...` to the end. Lines up to 60 signs read best on a phone.
- Tell the person in two or three sentences what happens in it and what to try with the mouse. If something is still weak, name it. Do not call it perfect.

## Changes
Asked for "slower", "more purple", "bigger moon": change that and nothing else, look once, show again. Slower: multiply `t` by a pace at the top of `draw`, and make `SECONDS` and the times in `#>` longer by the same. More of a colour: light and large surfaces first, and keep the accents. The window reloads by itself when the file is saved. `asciimuse undo NAME.py` brings back the version before.

## Not made
No sexual content, no hate, nothing cruel or false about real people. Protected characters: make your own that fits the mood. Never let the whole picture flash more than three times a second.
