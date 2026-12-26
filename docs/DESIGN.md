# Design notes

How the engine works, for whoever wants to change it.

## The approach
- Things are plain NumPy geometry worked out from the current second, drawn by the graphics card. This keeps custom shapes simple for Python users, and runs on weaker cards better than formula-only rendering.
- Written-out pieces place hundreds of thousands of letters. Their Python is noted down as it runs and turned into a program for the graphics card (`engine/card.py`). Without OpenGL 4.3, NumPy does the same work, slower.
- Picture first, letters second: the scene is drawn small (4 x 8 dots per letter, `cols*4` by `rows*8`), then each cell picks the letter whose *shape* matches best.

## Order of a frame
1. Shadow map (`SHADOW_*`), square, about 1024, straight light around the scene's radius.
2. Scene pass into three float layers: colour, direction + distance, aux (birth progress, birth kind, outline, 1). Sky first (`SKY_FS`, no depth), then `MESH_*`.
3. Dots (`DOTS_*`): second framebuffer with only the colour layer and the shared depth, no depth writing, blending ONE, ONE_MINUS_SRC_ALPHA. solid 0 adds light, solid 1 covers.
4. `SHADE_FS`: outlines from distance and direction jumps, soft corner shadow, exposure.
5. `CELL_FS`, one pixel per letter: average colour + letter number, and aux (birth, kind, tone). Ping-pong with the previous frame; `u_hold` keeps the old letter unless a new one is clearly better.
6. `GLYPH_*`: every letter is its own card (4 points, triangle strip, cols*rows copies), so letters can fly for assemble, shockwaves and scatter.
7. Glow: `DOWN_FS` chain (about 5), `UP_FS` back up, `TRAIL_FS`, then `FINAL_FS` for scanlines, curve, glitch, flash, invert and paper.

## Steadying and "same second, same picture"
Steadying needs the previous frame. A still at second t therefore clears history and first draws a fixed number of earlier frames (start with 8 at 1/60 s). Same request, same picture. Export always runs from the first frame.

## How scripts read
- `Scene(seconds, style, background, ...)`, `scene.add(Thing(...))` returns the thing, `scene.camera.*`, `scene.light(...)`, `scene.mouse.*`, `scene.ending(...)`, `scene.play()`.
- Every Thing takes: at, size, turn, spin, start, over, stop, birth, glow. Unknown options give a plain error with a suggestion (`Mistake`).
- Births: grow (each thing animates its own, otherwise scale from the base), assemble (1, letters fly in), type (2), ignite (3), pour (4), fade (5). Numbers are `u_kind` in the shaders.
- Endings: dissolve (1), scatter (2), freeze, loop. Because every piece starts from nothing, a loop is a quick dissolve back to nothing.
- Units: ground at y = 0, subject about 2 tall, camera about 6 away looking at (0, 1, 0), field of view about 40.
- Camera moves are a list evaluated at second t: orbit, push, travel, shake, whip, hold, cut.
- The scene stores the script line of every call (`thing.line`). The video needs it to link code and art.
- `play()` opens the window when run with `python piece.py`, and does nothing when check, look or export loads the script.
- Videos and stills use a planned mouse path, so they are repeatable.

## Styles
Code (default): `LEVEL_FS` picks a number 1 to 9 per cell, `CODE_FS` lays it over the full picture with grain.
Glow: colour + bloom. Terminal: `u_mono` green, scanlines, curve. Your Words: `u_mode` 1, the person's text fills the cells and brightness carries the picture. Ink: `u_ink`, light paper, no bloom.

## Starting sizes, to be tuned by eye
Art 1080 x 1152 (top 60 percent of the tall video), letters 6 x 12, so 180 x 96. Smaller letters in close-ups.
