"""The profile of every finished piece: what the score sheet measures at four moments, as it was when the piece was found good.

A finished piece is measured once, after it has been looked at, and written down in profiles.json. From then on a test compares, so a change to the
engine or the toolbox cannot quietly make a finished piece flatter, darker or emptier. Whoever changes a piece on purpose looks at it
first and then writes it down again: uv run python tests/profiles.py dna
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
BOOK = HERE / "profiles.json"
ROOM = {"detail": .02, "flow": .04, "shadow": .06, "body": .06, "hot": .05, "shades": 3, "focus": .5, "black": .05, "story": .08}          # so much may a number differ


def profile(name):
    from asciimuse.commands.score import MOMENTS, judged
    from asciimuse.commands.tools import still
    from asciimuse.engine.renderer import Renderer
    from asciimuse.script.load import load
    scene = load(HERE.parent / "examples" / f"{name}.py")
    r = Renderer.of(scene)
    try:
        return {k: round(v, 4) for k, v in judged([still(r, scene, scene.seconds * q) for q in MOMENTS]).items()}
    finally:
        r.close()


def slipped(now, then):
    """Which numbers are further from the good ones than they may be."""
    return {k: (then[k], now[k]) for k, room in ROOM.items() if abs(now[k] - then[k]) > room}


if __name__ == "__main__":
    book = json.loads(BOOK.read_text(encoding="utf-8")) if BOOK.exists() else {}
    book |= {name: profile(name) for name in sys.argv[1:]}
    BOOK.write_text(json.dumps(dict(sorted(book.items())), indent=1) + "\n", encoding="utf-8", newline="\n")
