"""The looks. Every number here is a value the last drawing steps read."""
from .engine.colors import color

BASE = {
    "exposure": 1.0, "ao": 0.85, "hold": 0.012, "sharp": 1.5, "floor": 0.05, "gain": 1.15,
    "mixed": 0.06,   # choosing letters
    "fill": 0.20, "lift": 0.8, "ink": 0.0, "mono": (0.0, 0.0, 0.0),                                      # drawing letters
    "glow": 0.32, "cut": 0.35, "keep": 0.86, "trails": 0.18,                                 # glow
    "code": 0.0, "grain": 0.07, "see": 0.62,                                              # numbers on a picture
    "neat": 0.0,                                                                             # big clear letters
    "scan": 0.0, "curve": 0.0, "vig": 0.35}

STYLES = {
    "glow": {"neat": 1.0, "fill": 0.34, "glow": 0.42, "cut": 0.22, "trails": 0.0, "vig": 0.0, "ao": 0.6},
    "code": {"code": 1.0, "glow": 0.10, "cut": 0.6, "trails": 0.0, "vig": 0.25},
    "terminal": {"mono": tuple(float(v) for v in color("#39ff7a")), "scan": 0.35, "curve": 0.035, "fill": 0.05,
                 "glow": 0.5, "sharp": 1.8, "trails": 0.35, "lift": 1.15},
    "words": {"fill": 0.30, "gain": 1.3, "glow": 0.36},
    "ink": {"ink": 1.0, "glow": 0.0, "trails": 0.0, "vig": 0.0, "sharp": 2.0, "fill": 0.85, "gain": 1.0},
}
PAPER = "#f4efe4"
