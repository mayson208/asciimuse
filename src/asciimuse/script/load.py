"""Runs a script and hands back its scene, with mistakes explained in plain words."""
import runpy
import sys
import threading
import tokenize
import traceback
from pathlib import Path

from . import scene as scenes
from .thing import Mistake, closest


def source(path):
    """The text of a script, read the way Python itself reads it: a first line may say in which code it is written."""
    with tokenize.open(path) as f:
        return f.read()


def readable(path):
    """Is this a script at all? A plain word about what is wrong, or nothing."""
    path = Path(path)
    if not path.exists():
        raise Mistake(f"There is no file called {path}.")
    if path.is_dir():
        raise Mistake(f"{path} is a folder, not a script.")
    try:
        text = source(path)
    except (UnicodeDecodeError, SyntaxError):
        text = "\0"
    if "\0" in text:
        raise Mistake(f"{path} is not a text file in UTF-8. Save it again as plain UTF-8 text.")


def load(path):
    path = Path(path)
    readable(path)
    slow = threading.Timer(20, lambda: print("The script has been busy for 20 seconds. If it has a loop without an end, stop with Ctrl+C.", file=sys.stderr))
    slow.daemon = True
    slow.start()
    before, scenes.caught = scenes.caught, []
    try:
        runpy.run_path(str(path), run_name="__main__")
        found = scenes.caught
    except SyntaxError as e:
        raise Mistake(f"Line {e.lineno} cannot be read by Python: {e.msg}.") from None
    except SystemExit:
        if not scenes.caught:
            raise Mistake("The script ends itself before it gets to scene.play().") from None
        found = scenes.caught
    except Exception as e:
        lines = [f.lineno for f in traceback.extract_tb(e.__traceback__) if Path(f.filename) == path]
        where = f"Line {lines[-1]}: " if lines else ""
        raise Mistake(where + explain(e)) from e
    finally:
        slow.cancel()
        scenes.caught = before
    if not found:
        raise Mistake("The script never calls scene.play(), so there is nothing to show.")
    return found[-1]


def where(e, path):
    """For a mistake that only shows while drawing: the line of the script, and which tool it was in. None if the script had no part in it."""
    frames, found = traceback.extract_tb(e.__traceback__), None
    for i, f in enumerate(frames):
        if Path(f.filename).name == Path(path).name and Path(f.filename).resolve() == Path(path).resolve():
            tool = frames[i + 1].name if i + 1 < len(frames) else ""
            found = f"Line {f.lineno}{f', in {tool}()' if tool.isidentifier() else ''}: "
    return found


def explain(e):
    import asciimuse
    names = asciimuse.__all__
    if isinstance(e, NameError) and e.name:
        extra = f" Add it to the import line: from asciimuse import {e.name}." if e.name in names \
            else closest(e.name, names)
        return f"'{e.name}' is not known here.{extra}"
    if isinstance(e, ImportError) and e.name == "asciimuse" and e.name_from:
        return f"Asciimuse has no '{e.name_from}'.{closest(e.name_from, names)}"
    if isinstance(e, AttributeError) and e.obj is not None and e.name:
        can = [n for n in dir(e.obj) if not n.startswith("_")]
        return f"{type(e.obj).__name__} cannot do '{e.name}'.{closest(e.name, can)}"
    return str(e) if isinstance(e, (Mistake, ValueError)) else f"{type(e).__name__}: {e}"
