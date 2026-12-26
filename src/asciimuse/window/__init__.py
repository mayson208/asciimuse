import faulthandler
from pathlib import Path


def _remember(folder):
    """If Python itself or a driver goes down, leave a note of where that was: .history/crash.txt beside the pieces."""
    note = folder / ".history" / "crash.txt"
    try:
        note.parent.mkdir(parents=True, exist_ok=True)
        if note.exists() and note.stat().st_size:
            note.replace(note.with_name("crash-before.txt"))
        faulthandler.enable(note.open("w", encoding="utf-8"))
    except OSError:
        pass


def show(path, look="dark", letters=None):
    """Open the art window. For a folder, it opens with all its pieces to choose from."""
    from ..script import history
    from ..script.thing import Mistake
    from .pieces import pieces
    from .window import Window
    path, choose = Path(path), Path(path).is_dir()
    if choose:
        found = pieces(path)
        if not found:
            raise Mistake(f"There are no pieces in the folder {path}.")
        path = found[0]
        for piece in found:                      # whoever opens a folder asks for all that is in it
            history.remember(piece)
    _remember(path.resolve().parent)
    window = Window(path, look, letters=letters)
    window.show_all(choose)
    window.run()
