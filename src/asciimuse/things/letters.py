"""Characters that a script places itself."""
from typing import ClassVar

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..engine.card import Stack, look, mixed, on_card  # noqa: F401  (for scripts)
from ..engine.kept import kept
from ..engine.letters import FONT
from ..script.thing import Mistake, Thing


def ink(word, wide, tall, size):
    """Where a word has ink: a table of 0 to 255, top row first. For building big words out of small characters."""
    im = Image.new("L", (wide, tall))
    ImageDraw.Draw(im).text((wide / 2, tall / 2), word, 255, font=ImageFont.truetype(str(FONT), size), anchor="mm", stroke_width=size // 40)
    return np.asarray(im)


class Letters(Thing):
    """The script decides every character. Nothing is drawn but what it returns.

    draw(t, mouse, k) gives Loose letters, or a list of them, for second t. mouse is (x, y) from -1 to 1. k is how big
    a character should be: 1 at 50 to 60 letters, more when there are fewer. A row of size .0174 * k just fills up.
    plan is the part that is worked out once for each size, made with @kept from asciimuse.craft. The window then prepares
    the other sizes ahead, so that the letters dial does not stop the picture. finest: k never gets smaller than this.
    """
    options: ClassVar[dict] = {"draw": None, "plan": None, "finest": .25}
    common: ClassVar[dict] = {**Thing.common, "birth": "none"}

    def ready(self):
        if not callable(self.draw):
            raise Mistake("Letters() needs a function that places the characters, like Letters(draw=draw).")
        if self.plan is not None and not isinstance(self.plan, kept):
            raise Mistake("The plan of Letters() needs @kept above it. Import it with: from asciimuse.craft import kept.")
        self.held, self.turning = None, None      # the window can hold on to a size, and go over to another one bit by bit

    def size_of(self, cell):
        """k for characters that are so many dots wide."""
        return max(cell / 8, self.finest)

    def loose(self, t):
        k = self.size_of(self.scene.cell[0]) if self.held is None else self.held
        if self.turning is None:
            return self.draw(t, self.pointer, k)
        to, q = self.turning
        return mixed(self.draw(t, self.pointer, k), self.draw(t, self.pointer, to), q)
