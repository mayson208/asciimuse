"""The `asciimuse` command: new, check, look, compare, score, play, export, undo, speed."""
import argparse
import sys

from ..script.thing import Mistake


def main(argv=None):
    p = argparse.ArgumentParser(prog="asciimuse", description="Glowing 3D art made of letters.")
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("new", help="write a small finished piece to start from")
    c.add_argument("script", help="the file to make, like fox.py")
    c = sub.add_parser("check", help="find mistakes in a script without opening a window")
    c.add_argument("script")
    c.add_argument("--trust", action="store_true", help="run it even if it uses more than Asciimuse")
    c = sub.add_parser("look", help="save one sheet with pictures from different moments")
    c.add_argument("script")
    c.add_argument("--at", help="seconds, like 0.5,2,6")
    c.add_argument("--out", help="where to save the picture")
    c.add_argument("--style", help="code, glow, terminal, words or ink")
    c.add_argument("--letters", type=float, help="0 is a few big letters, 100 is a great many tiny ones")
    c.add_argument("--large", action="store_true", help="full size pictures")
    c.add_argument("--each", action="store_true", help="one full size picture for each moment, instead of a sheet")
    c.add_argument("--click", help="as if somebody clicked .3 seconds ago, there: x,y from -1 to 1, write it with =, like --click=-0.2,0.1")
    c.add_argument("--zoom", help="closer: x,y,times, x and y from -1 to 1, up is +1, like --zoom=0.1,0.4,3 for a face")
    c.add_argument("--live", action="store_true", help="as in the window, where the story goes on after its end")
    c = sub.add_parser("compare", help="put a script next to an example picture and measure the difference")
    c.add_argument("script")
    c.add_argument("example", help="the picture to match")
    c.add_argument("--at", type=float, help="which second of the script")
    c.add_argument("--out", help="where to save the picture")
    c = sub.add_parser("score", help="a sheet with four moments, three greys, close-ups and measurements, beside an example clip")
    c.add_argument("script")
    c.add_argument("--clip", help="a video to stand beside, or the name of one in out/base/clips.json")
    c.add_argument("--letters", type=float, help="0 is a few big letters, 100 is a great many tiny ones")
    c.add_argument("--out", help="where to save the picture")
    c = sub.add_parser("play", help="open the art window")
    c.add_argument("script", nargs="?", default="examples", help="a script, or a folder to choose from. Without one: examples")
    c.add_argument("--light", action="store_true", help="a light frame around the art")
    c.add_argument("--letters", type=float, help="0 is a few big letters, 100 is a great many tiny ones")
    c = sub.add_parser("export", help="save a video")
    c.add_argument("script")
    c.add_argument("--out", help="where to save the video: a file, or a folder that is there. Without it: the folder out")
    c.add_argument("--size", help="tall (1080x1920), square (1080x1080), wide (1920x1080), or your own, like 1280x720. "
                                  "Without it: tall, or the shape of the piece with --art-only")
    c.add_argument("--art-only", action="store_true", help="only the art, without the script typing itself")
    c.add_argument("--no-credit", action="store_true", help="leave out the words 'made with asciimuse'")
    c.add_argument("--seconds", type=float, help="how long. Longer than the piece, it goes on live. Without it: the whole piece")
    c.add_argument("--progress", action="store_true", help="write a line for every frame, for other programs")
    c.add_argument("--style", help="code, glow, terminal, words or ink")
    c.add_argument("--letters", type=float, help="0 is a few big letters, 100 is a great many tiny ones")
    c = sub.add_parser("undo", help="bring back the version of a script before the last change")
    c.add_argument("script")
    c = sub.add_parser("speed", help="measure how fast a script draws")
    c.add_argument("script")
    a = p.parse_args(argv)
    from ..script import history
    from ..script.load import explain, readable, where
    from . import tools
    try:
        if a.command not in ("new", "play"):
            readable(a.script)
        said = getattr(tools, a.command)(a) or 0
        if a.command in ("check", "look", "export", "speed") and not said:
            history.keep(a.script)                                           # it worked, so undo can come back to it
        return said
    except Mistake as e:
        print(f"Mistake: {e}", file=sys.stderr)
        return 1
    except Exception as e:
        line = where(e, a.script) if getattr(a, "script", None) else None
        if line is None and isinstance(e, OSError):
            print(f"Mistake: {e.filename or 'A file'} cannot be read or written: {e.strerror or e}.", file=sys.stderr)
            return 1
        if line is None:
            raise
        print(f"Mistake: {line}{explain(e)}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Stopped.", file=sys.stderr)
        return 130
