"""Asciimuse: describe it, and watch it come alive in letters."""
from . import things as _things
from .engine.geo import Dots, Geo, Loose
from .script.scene import Scene
from .script.thing import Mistake, Thing

globals().update({n: getattr(_things, n) for n in _things.__all__})
__all__ = ["Dots", "Geo", "Loose", "Mistake", "Scene", "Thing"]
__all__ += _things.__all__
