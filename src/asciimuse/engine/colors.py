"""Colours by name or hex, turned into linear light."""
import difflib

import numpy as np

NAMES = {
    "white": "#ffffff", "cream": "#fff1d6", "black": "#000000", "grey": "#8a8a94", "gray": "#8a8a94",
    "red": "#ff3b3b", "crimson": "#d4143c", "orange": "#ff8a2b", "amber": "#ffb338", "gold": "#ffc94d",
    "yellow": "#ffe95c", "lime": "#b6ff4d", "green": "#4fd16a", "leaf": "#4c9a4a", "forest": "#24663a",
    "teal": "#2bd4b8", "cyan": "#48e5ff", "sky": "#7cc8ff", "blue": "#3d7bff", "navy": "#1a2a6c",
    "indigo": "#5a4bff", "violet": "#9a5bff", "purple": "#b04dff", "lavender": "#c9b3ff",
    "magenta": "#ff3dcb", "pink": "#ff86b8", "rose": "#ff5c8a", "blush": "#ffc2d4", "peach": "#ffb08a",
    "coral": "#ff7a66", "brown": "#7a4a2b", "wood": "#9a6a40", "sand": "#e6cf9c", "stone": "#77757f",
    "ice": "#d4f4ff", "night": "#0b0a14",
}


def color(value) -> np.ndarray:
    """'pink', '#ff86b8' or (r, g, b) from 0 to 1, as linear RGB."""
    if isinstance(value, str):
        text = value.strip().lower()
        if not text.startswith("#"):
            if text not in NAMES:
                near = difflib.get_close_matches(text, NAMES, 1)
                hint = f" Did you mean '{near[0]}'?" if near else ""
                raise ValueError(f"I don't know the colour '{value}'.{hint} You can also use '#ff86b8'.")
            text = NAMES[text]
        text = text[1:]
        if len(text) == 3:
            text = "".join(c * 2 for c in text)
        try:
            srgb = np.array([int(text[i:i + 2], 16) for i in (0, 2, 4)]) / 255
        except ValueError:
            raise ValueError(f"'{value}' is not a colour. Use a name, or a hex code like '#ff86b8'.") from None
    else:
        srgb = np.asarray(value, float)[:3]
    return (srgb ** 2.2).astype("f4")


def mix(a, b, t):
    """Blend two linear colours. t may be an array."""
    t = np.asarray(t, "f4")[..., None]
    return np.asarray(a, "f4") * (1 - t) + np.asarray(b, "f4") * t
