# What makes it good

## Shape first
- **It must be known from its outline.** Exaggerate what is typical: long ears, a hooked beak, a wide brim. Turn the subject about 20 to 40 degrees, so it has depth and its face can still be seen.
- **Work out real proportions as numbers** before writing: how many heads high, how long the legs, where the wheels are. Wrong proportions cannot be saved with detail.
- **Bodies are a few big masses that melt,** then small parts on top. For an animal: chest, belly, hips, neck, skull, muzzle, each a ball or bone; four legs of two or three bones each; then ears, tail, paws. `melt` .04 to .12, on a face .025 to .035. Let bones overlap by a third, or a dark ring shows where they meet.
- **Eyes make it alive.** Dark pupil, coloured ring, and one small white light with `glow=1`. Large enough: at least 8 letters across. Cut the skin away under them with `keep`, or it shines through the black.
- **The head gets a third of all your care,** and one full-size look of its own. Seen from the side or half from the side, a muzzle is short and wedge-shaped, the ears stand on the back third of the skull, the brow makes a step. People: eye sockets, nose, lips and hair that covers the skull; if the face is under 12 letters wide, turn the person larger, or let hat or hair hide it.
- **Joints:** the next part begins inside the one before, both equally thick there. An arm that ends in a ball is a doll: give it a hand with a thumb round what it holds.
- Thin things (spokes, fronds, whiskers, strings) at least .045 thick, and fewer of them. Below that they break into dashes.
- **Things stand on something.** Work out the height of the ground at that place, and let feet go in by .02.
- Letters are about .035 wide. A part thinner than .07, or a pattern finer than .15, will be mush. Make it bigger or leave it out. Dark lines (a closed eye, a mouth, stripes) are painted on the surface, not built. For small things full of detail (faces, berries, dew, jewels), a second `Maker(k * .5, eye=EYE)` gives them finer letters; it needs its own `done()` and its own `solid`. Several such makers in one piece are normal.

## Surface
- Every material gets a pattern through `light`: planks and bricks (dark joints one letter wide), scales and feathers (rows, each second one shifted by half), bark and rock (`cloud`), fur and down (`fur=` in `body`; without it an animal looks like an inflated toy), ripples. Between about .45 and 1.1; snow, sand, water and other wide ground not below .7, or its rows come apart into black lines.
- Writing on something light: letters add light, so dark letters on a bright page are not seen. Paint the writing into the surface with a dark `rgb`, or use a strong colour such as `#b01c50`.
- Large even surfaces look like plastic. Mix in a second colour with `cloud`.
- `shine` for wet, metal, glass and eyes. `glow` only for what really gives light, or everything looks like neon.

## Light
- Dark parts are what make the bright parts glow. `sky` stays under .2. Main light .7 to 1.1.
- Put a `lamp` where a glowing thing is, in its colour. A glow that lights nothing around it looks pasted on.
- Warm against cold: orange fire and blue night, pink neon and teal rain.
- White and pale subjects burn out: `light` .7 to .85, `sun` under 1, so that their pattern is seen.
- Floors, tables, snow, ice, everything flat that looks up: `rim=.1`, or the light from behind floods it.
- Where a leg or arm goes into the next part, `rim` 0 through `paint`, or a bright ring makes it look like a doll.
- Dark things (a trunk, a crowd, a black cat) need a lighter colour than you think, about `#40` to `#60`, or only their edge is seen.
- Rays: `s.beam`. Mist and halos: a `sheet` or `surface` with `hides=0, light=0`, a low even `glow`, and fewer and fewer letters towards its edges: `keep=chance(p[:, 0] * 31, p[:, 1] * 37) < falloff`. A full sheet has edges like cardboard. Rays look like confetti in large letters: make them with `Maker(k * .6, eye=EYE)`.
- A coloured sky, a sunset, a wall: `kit.backdrop`, `glow` .3 to .6, two or three colours that run into each other. Dark below the horizon, or it shines through gaps in the ground. `s.fog` takes the colour of the horizon.
- Too dark to recognise is the most common fault. If the subject is not clearly brighter than the ground, raise the main light and darken the ground.

## The picture
- Subject 3 to 4 units high, its middle near the middle of the picture or a little below. Something close by at the bottom edge, something faint far away.
- `eye` a little above the subject for ground scenes, `(2.5, 1.8, 10.6)`; low down for something mighty, `(1.5, -.6, 11)`.
- A black background is not empty: stars, fog, distant hills, windows.
- Everything that matters stays inside x -2.2 to 2.2 (tall), less for what is nearer: the camera leans, and while it steps back the first seconds are closer. Look at seconds 1 to 4 for things that are cut off.
- Letters that lie loose are read as letters: `o` for lamps looks like zeros, `>` for fish stays a `>`. Lights are `*`, `+` and `.`.
- Words stay away from the subject. At the top or the bottom, inside about 4.6 across (a title of n letters is about `n * .75 * high` wide).

## Time
- Give every part its own `born`, spread over the first 3 to 5 seconds, from the reason outward: a lamp, then what it lights. The first thing is `born` at 0, so that at second 1 there is already something to see.
- Shadows are there from the start, also those of things that come later. So build the lowest things first, and never leave a floor empty under a thing that comes last.
- The closing effect takes the last 1.2 seconds. The finale is over before that.
- Movement never stops: breathing, swaying, flicker, a slow camera. Two different speeds, so it never looks like a loop.
- **Three clearly different pictures:** one at a third, one at two thirds, one at the end. Lay the moments side by side: if two of the last three are nearly the same, something is missing. The most common weakness is a second half that stands still.
- The finale is at about two thirds. It changes the picture as a whole: something opens, rises, lights up, turns into something else.
- After the end the piece goes on live. Do not let anything depend on `t` in a way that runs away: use `%` or `sin`, never a thing that keeps growing. For something that comes back: `q = (t - START) % 20`. For an endless road or walk leave the subject where it is, and let the pattern of the ground (`light`) and what stands beside it run past with `%`.

## Mistakes that everyone makes once
- A part is invisible: it was built inside another one, or behind the camera, or `born` is later than you look. A `surface` that is black from the front has its `out` the wrong way round. `out="round"` is for closed things only: a patch, such as a window on a tower, gets the direction it looks in, `out=(np.sin(a), 0, np.cos(a))`.
- `group` with a wrong pivot: the part flies away as it turns. The pivot is the joint, in scene units.
- `done()` needs all parts in one kit so that they throw shadows on each other. A second kit is for things that need their own `here` or `move`.
- Shapes for `surface` get arrays u and v, and must return `(n, 3)`: `np.column_stack([x, y, 0 * u + z])`. A number alone in it is an error.
- A lambda in a loop needs its values kept: `lambda u, v, x=x: ...`.
- Layers that only sometimes exist make the picture halt when they come. Keep them in the list always, dark with `light=0` or `here=0`.
- A fast pattern on a large surface (stripes that rush by) flashes. `check` says so: make it slower, softer or smaller.
- Something that slides or walks takes no shadow along. Darken the ground under it by hand, through `light`: `1 - .6 * np.exp(-((x - here) ** 2 + (z - there) ** 2) / .3)`.
- Many small random things look like dirt. Fewer and bigger.
