"""Exporting from the window: what was chosen last time, the export that is running, and the folder it goes to.

The export is a second, unhurried copy of Asciimuse, so the art in the window keeps moving. Every helper starts with -P:
without it Python would run a numpy.py that lies in the current folder.
"""
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from ..export.video import SIGN

CALM = subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 0
SIZES = ("tall", "square", "wide", "window")
LONGEST = 60                                     # what the length slider reaches; the command line goes further
ASK = """import sys, tkinter
from tkinter import filedialog
try:
    import ctypes
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
except Exception:
    pass
top = tkinter.Tk()
top.withdraw()
top.attributes('-topmost', True)
print(filedialog.askdirectory(parent=top, initialdir=sys.argv[1], title='Where should the videos go?') or '')
"""


class Choices:
    """Size, length and folder. Kept beside the pieces, in .history/export.json, from one export to the next."""

    def __init__(self, folder):
        self.file = Path(folder).resolve() / ".history" / "export.json"
        self.size, self.seconds, self.folder = "tall", None, Path("out").resolve()      # no seconds: as long as the piece
        self.code, self.credit = True, True      # the script types itself under the art, and "made with asciimuse"
        try:
            kept = json.loads(self.file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(kept, dict):
            return
        if kept.get("size") in SIZES:
            self.size = kept["size"]
        if type(kept.get("seconds")) is int and 1 <= kept["seconds"] <= LONGEST:
            self.seconds = kept["seconds"]
        self.code, self.credit = (kept.get(n) is not False for n in ("code", "credit"))
        if isinstance(kept.get("folder"), str) and kept["folder"]:
            self.folder = Path(kept["folder"])

    def keep(self):
        try:
            self.file.parent.mkdir(parents=True, exist_ok=True)
            self.file.write_text(json.dumps({"size": self.size, "seconds": self.seconds, "folder": str(self.folder),
                                             "code": self.code, "credit": self.credit}), encoding="utf-8")
        except OSError:
            pass                                 # then they are only remembered while the window is open


class Job:
    """One export. `part` is the unfinished file, `path` the finished one."""

    def __init__(self, command, name):
        self.name, self.done, self.part, self.path, self.said, self.cancelled = name, 0.0, None, None, "", False
        self.run = subprocess.Popen([sys.executable, "-P", "-m", "asciimuse", "export", *command, "--progress"], creationflags=CALM,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace",
                                    env={**os.environ, "PYTHONUTF8": "1"})
        self.listener = threading.Thread(target=self._listen, daemon=True)
        self.listener.start()

    def _listen(self):
        for line in self.run.stdout:
            ours = line.startswith(SIGN)
            word, _, rest = line.removeprefix(SIGN).strip().partition(" ")
            if not ours:                         # the script printed it, or it is a mistake being told
                self.said = line.strip() or self.said
            elif word == "part":
                self.part = Path(rest)
            elif word == "frame":
                now, _, of = rest.partition(" ")
                self.done = int(now) / int(of)
            elif word == "saved":
                self.path = Path(rest)

    @property
    def running(self):
        return self.run.poll() is None or self.listener.is_alive()

    def cancel(self):
        """Stop at once, and take away what was made so far."""
        self.cancelled = True
        self.run.kill()
        self.run.wait()
        self.listener.join(5)
        for _ in range(100):                     # Windows may hold the file for a moment longer
            try:
                if self.part:
                    self.part.unlink(missing_ok=True)
                return
            except OSError:
                time.sleep(.02)


def ask_folder(now):
    """Open the folder window of the system, without waiting for it. The answer is what the program prints."""
    now = next((p for p in (now, *now.parents) if p.is_dir()), Path.home())
    return subprocess.Popen([sys.executable, "-P", "-c", ASK, str(now)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            encoding="utf-8", env={**os.environ, "PYTHONUTF8": "1"})


def reveal(path):
    """Show a file in its folder."""
    if os.name == "nt":                          # the full path: Windows looks in the current folder first
        explorer = str(Path(os.environ.get("SystemRoot", r"C:\Windows")) / "explorer.exe")
        subprocess.Popen(f'"{explorer}" /select,"{path}"' if path.exists() else [explorer, str(path.parent)])
    else:
        subprocess.Popen(["open", "-R", str(path)] if sys.platform == "darwin" else ["xdg-open", str(path.parent)])
