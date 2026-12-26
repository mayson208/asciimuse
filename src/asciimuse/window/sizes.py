"""Going from one size of letters to another without stopping the picture.

A detailed piece needs about a second to work out its letters for a new size. So a helper, a second Python that nobody sees,
works out every size the dial can ask for, the nearest first, and leaves each in a folder. When the dial moves, that size is
read, sent to the graphics card a little each frame, and then the new letters come while the old ones go.
"""
import contextlib
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from ..engine.card import flat, whole
from ..things.letters import Letters

OVER = .55                    # seconds from the old letters to the new ones
NAME = "asciimuse-sizes-"
AHEAD = 4                     # so many sizes are made before anybody touches the dial. All of them take 40 s and 750 MB for a big scene


def planned(scene):
    return [th for th in scene.things if isinstance(th, Letters)]


def only_letters(scene):
    """True when a script places every letter itself. The grid behind them is then empty."""
    return bool(scene.things) and len(planned(scene)) == len(scene.things) and scene.style not in ("code", "words") and not scene._sky and not scene.words


def every_cell(scene):
    """How wide a letter can be on the dial, the nearest to now first."""
    now, cells = scene.letters, {}
    for percent in sorted(range(0, 101, 5), key=lambda v: abs(v - now)):
        scene.set_letters(percent)
        cells[scene.cell[0]] = 1
    scene.set_letters(now)
    return list(cells)


class Sizes:
    """The letters dial of one scene."""

    def __init__(self, path, scene):
        self.path, self.scene, self.things = path, scene, planned(scene)
        self.first = self.now = scene.cell[0]                                 # the size on show, in dots
        self.to, self.q, self.since = None, None, 0.0                         # the size on its way, and how far it is
        self.helper, self.folder, self.reader, self.read = None, None, None, {}
        self.hold()

    @property
    def planned(self):
        return [th for th in self.things if th.plan is not None]

    def hold(self):
        for th in self.things:
            th.held, th.turning = th.size_of(self.now), None

    def start(self):
        """Let the helper begin. It works quietly: everything else on the computer goes first."""
        if self.helper or not self.planned:
            return
        clean_up()
        self.folder = Path(tempfile.mkdtemp(prefix=NAME))
        quiet = {v: "1" for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}
        calm = {"creationflags": subprocess.BELOW_NORMAL_PRIORITY_CLASS | subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}
        self.helper = subprocess.Popen([sys.executable, "-P", "-m", "asciimuse.window.sizes", str(self.path), str(self.folder), *map(str, every_cell(self.scene)[1:])],
                                       stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env={**os.environ, **quiet, "PYTHONUTF8": "1"}, **calm)

    def close(self):
        if self.helper:
            self.helper.kill()
            self.helper.wait()
            self.helper.stdin.close()
        if self.reader:
            self.reader.join()
        if self.folder:
            shutil.rmtree(self.folder, ignore_errors=True)
        self.helper = self.folder = None

    # --- each frame --------------------------------------------------------------------------
    def step(self, dt, card):
        """Move on. Gives True while the picture waits for letters that are still being worked out."""
        want = self.scene.cell[0]
        if self.q is None and want != (self.now if self.to is None else self.to):
            if want == self.now:
                self.to = None
                return False
            self.to, self.since = want, time.perf_counter()
            self.ask(want)
        if self.to is None:
            return False
        if self.q is None:
            if all(th.size_of(self.to) == th.held for th in self.things):     # finer than this piece goes
                self.now, self.to = self.to, None
                return False
            if not self.there():
                return time.perf_counter() - self.since > .4
            if card and not card.early([x for th in self.planned for x in self.arrays(th, self.to)]):
                return False
            self.q = 0.0
        self.q = min(self.q + dt / OVER, 1.0)
        if self.q < 1:
            for th in self.things:
                th.turning = th.size_of(self.to), self.q * self.q * (3 - 2 * self.q)
            return False
        old, self.now, self.to, self.q = self.now, self.to, None, None
        self.hold()
        for th in self.planned:
            if old != self.first and th.size_of(old) not in (th.held, th.size_of(self.first)):       # the first one was made here, so it stays
                if card:
                    card.forget(self.arrays(th, old))
                th.plan.plans.pop(th.size_of(old), None)
        return False

    @staticmethod
    def arrays(th, cell):
        """What of a plan stays on the graphics card."""
        def through(v):
            if isinstance(v, dict):
                v = list(v.values())
            if isinstance(v, (tuple, list)):
                for x in v:
                    yield from through(x)
            elif getattr(getattr(v, "node", None), "op", "") == "stay":
                yield v.node.args[0]
        return list(through(th.plan.plans.get(th.size_of(cell), ())))

    # --- letters from the helper -----------------------------------------------------------------
    def ask(self, cell):
        self.start()
        if self.helper:
            with contextlib.suppress(OSError):                                # it has stopped, so there() makes them itself
                self.helper.stdin.write(f"{cell}\n".encode())
                self.helper.stdin.flush()

    def there(self):
        """Are the letters of the size we go to here? If not, get them."""
        missing = [th for th in self.planned if th.size_of(self.to) not in th.plan.plans]
        if not missing:
            return True
        if self.reader:
            if self.reader.is_alive():
                return False
            self.reader = None
            for th, made in self.read.pop(self.to, {}).items():
                th.plan.plans[th.size_of(self.to)] = made
            self.read = {}
            return all(th.size_of(self.to) in th.plan.plans for th in missing)
        done = self.folder / str(self.to)
        if done.exists():
            self.reader = threading.Thread(target=self.fetch, args=(self.to, done), daemon=True)
            self.reader.start()
        elif self.helper.poll() is not None:                                  # no helper: then the picture has to wait once
            for th in missing:
                th.plan(th.size_of(self.to))
        return False

    def fetch(self, cell, folder):
        out = {}
        for i, th in enumerate(self.planned):
            tree, count = pickle.loads((folder / f"{i}.plan").read_bytes())
            out[th] = whole(tree, [np.load(folder / f"{i}-{j}.npy") for j in range(count)])
        self.read[cell] = out


def clean_up():
    """Folders that were left behind, for instance when the computer was switched off."""
    for old in Path(tempfile.gettempdir()).glob(NAME + "*"):
        with contextlib.suppress(OSError):
            if time.time() - old.stat().st_mtime > 86400:
                shutil.rmtree(old, ignore_errors=True)


def work(path, folder, cells):
    """What the helper does: all sizes one after the other. A size that is asked for goes first."""
    from ..script.load import load
    asked, used, heard = [], [], threading.Event()

    def listen():
        for line in sys.stdin:
            asked.append(int(line))
            used.append(1)
            heard.set()
        os._exit(0)                                                           # the window is gone
    threading.Thread(target=listen, daemon=True).start()
    things = [th for th in planned(load(path)) if th.plan is not None]
    made = 0
    while cells or asked:
        if made >= AHEAD and not used:
            heard.wait()                                                      # the rest only for somebody who uses the dial
        cell = asked.pop() if asked else cells.pop(0)
        if (folder / str(cell)).exists():
            continue
        part = folder / f"{cell}-part"
        part.mkdir()
        for i, th in enumerate(things):
            arrays = []
            tree = flat(th.plan.make(th.size_of(cell)), arrays)
            for j, a in enumerate(arrays):
                np.save(part / f"{i}-{j}.npy", a if a.dtype != np.float64 else a.astype("f4"))
            (part / f"{i}.plan").write_bytes(pickle.dumps((tree, len(arrays))))
        part.rename(folder / str(cell))
        made += 1
        if not cells and not asked:
            threading.Event().wait()


if __name__ == "__main__":
    work(sys.argv[1], Path(sys.argv[2]), [int(v) for v in sys.argv[3:]])
