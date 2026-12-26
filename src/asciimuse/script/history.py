"""Keeps every version of a script that worked, in a .history folder next to it. Which scripts were opened on this computer
is written down in the home folder, because a folder that came from somebody else can bring its own .history."""
import hashlib
import os
from pathlib import Path

from .thing import Mistake


def folder(path):
    path = Path(path).resolve()
    return path.parent / ".history" / path.stem


def versions(path):
    return sorted(folder(path).glob("*.py"))


def _opened():
    return Path(os.environ.get("ASCIIMUSE_HOME") or Path.home() / ".asciimuse") / "opened.txt"


def _mark(text):
    return hashlib.sha256(text).hexdigest()


def opened(path):
    """Did somebody open exactly this script on this computer? Only then may it run without being asked for."""
    try:
        return _mark(Path(path).read_bytes()) in _opened().read_text(encoding="utf-8").split()
    except (OSError, ValueError):
        return False


def remember(path, text=None):
    """Somebody asked for this script."""
    try:
        if not opened(path):
            _opened().parent.mkdir(parents=True, exist_ok=True)
            with _opened().open("a", encoding="utf-8") as f:
                f.write(_mark(Path(path).read_bytes() if text is None else text) + "\n")
    except OSError:
        pass


def keep(path, text=None):
    """Save this version, unless it is the same as the last one. Where nothing can be written there is simply no undo.
    text is what was run, if it is known: a file that has changed since is not kept, its turn comes when it has run."""
    path = Path(path)
    try:
        old, now = versions(path), path.read_bytes()
        if text is not None and text != now:
            return
        text = now
        remember(path, text)
        if old and old[-1].read_bytes() == text:
            return
        folder(path).mkdir(parents=True, exist_ok=True)
        (folder(path) / f"{int(old[-1].stem) + 1 if old else 1:05}.py").write_bytes(text)
    except OSError:
        pass


def undo(path):
    """Bring back the version before the one on disk. What was on disk is kept as .undone, .undone-2 and so on."""
    path = Path(path)
    if not path.exists():
        raise Mistake(f"There is no file called {path}.")
    old, now = versions(path), path.read_bytes()
    if old and old[-1].read_bytes() == now:
        old.pop().unlink()
    if not old:
        raise Mistake("There is no earlier version of this script.")
    n, aside = 1, path.with_suffix(".undone")
    while aside.exists() and aside.read_bytes() != now:
        n += 1
        aside = path.with_suffix(f".undone-{n}")
    aside.write_bytes(now)
    path.write_bytes(old[-1].read_bytes())
    return len(old)
