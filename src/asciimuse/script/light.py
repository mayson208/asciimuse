"""Ready-made light and skies. Any part can be replaced in a script."""

# sun: where the light comes from. main: its colour. above, below: soft light from the sky and the ground.
LIGHTS = {
    "studio": {"sun": (0.5, 0.9, 0.7), "main": "#fff0e0", "power": 1.05, "above": "#8fa4e8", "below": "#5a3a6e",
               "soft": 0.36, "rim": "#a9b8ff", "rims": 0.8},
    "day": {"sun": (0.5, 0.75, 0.45), "main": "#fff2d0", "power": 1.25, "above": "#9cc8ff", "below": "#6f8a4a",
            "soft": 0.5, "rim": "#fff4d8", "rims": 0.35},
    "sunset": {"sun": (-0.8, 0.32, -0.25), "main": "#ffa35c", "power": 1.5, "above": "#8a78d8", "below": "#5a2f4e",
               "soft": 0.42, "rim": "#ffb27a", "rims": 1.1},
    "moon": {"sun": (-0.75, 0.6, 0.55), "main": "#9db8ff", "power": 0.8, "above": "#4a5f9e", "below": "#141228",
             "soft": 0.12, "rim": "#8fb0ff", "rims": 0.9},
    "neon": {"sun": (0.3, 0.9, -0.4), "main": "#7a68ff", "power": 0.32, "above": "#35246e", "below": "#5c1450",
             "soft": 0.1, "rim": "#ff5cd0", "rims": 0.7},
}

SKIES = {
    "day": {"top": "#2f7fe0", "low": "#c4ecff", "cloud": "#ffffff", "shade": "#7ea6dc", "clouds": 0.6},
    "sunset": {"top": "#3a3a92", "low": "#ff9a5c", "cloud": "#ffc7a0", "shade": "#8a4f8e", "clouds": 0.5,
               "stars": 0.25},
    "night": {"top": "#050a24", "low": "#1b2b5e", "cloud": "#3a4a7c", "shade": "#0c1230", "clouds": 0.25,
              "stars": 1.0, "moon": 1.0},
    "storm": {"top": "#0b0d1c", "low": "#2a2c48", "cloud": "#4c4f74", "shade": "#0b0c1a", "clouds": 0.85},
    "space": {"top": "#020208", "low": "#06040f", "stars": 1.6},
    "neon": {"top": "#060418", "low": "#4a1160", "cloud": "#5a2a78", "shade": "#120a2a", "clouds": 0.35, "stars": 0.3},
}
SKY_BASE = {"top": "#000000", "low": "#000000", "cloud": "#ffffff", "shade": "#8090b0", "clouds": 0.0, "stars": 0.0,
            "moon": 0.0, "moon_at": (0.35, 0.42, -0.85), "moon_color": "#fff0cf", "scale": 1.0, "aurora": 0.0,
            "drift": 1.0}
