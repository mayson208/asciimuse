"""The guard against pictures that flash too fast."""
import numpy as np

from asciimuse.commands import main
from asciimuse.commands.flashes import MOST, Flashes


def worst(light, part=1.0, rate=30):
    f = Flashes(rate)
    for v in light:
        a = np.full((40, 40), .1)
        a[:int(40 * part)] = v
        f.see(a)
    return f.worst()[0]


def test_it_counts_flashes():
    t = np.arange(90) / 30
    five = np.where((t * 5) % 1 < .5, .9, .1)
    assert 4.5 <= worst(five) <= 5.5
    assert worst(np.where((t * 2) % 1 < .5, .9, .1)) <= 2.5 <= MOST
    assert worst(five, part=.2) == 0                                  # small things may twinkle
    assert worst(np.linspace(0, 1, 90)) <= .5 and worst(np.where(t > 1, .9, .1)) <= .5      # a sunrise, and one bang
    assert worst(.5 + .05 * np.sin(t * 50)) == 0                      # a flame


def test_check_warns(tmp_path, capsys):
    script = tmp_path / "strobe.py"
    script.write_text("import numpy as np\nfrom asciimuse.craft import touch\nfrom asciimuse.stage import Stage, perform\n\n"
                      "def draw(t, mouse, k):\n    s = Stage(t, touch(mouse), k)\n"
                      "    x, y = (a.ravel() for a in np.meshgrid(np.arange(-3, 3, .07), np.arange(-3, 3, .07)))\n"
                      "    return s.picture([s.points(np.column_stack([x, y, 0 * x]), '#ffffff', .1, '#@', light=1.0 if (float(t) * 6) % 1 < .5 else .02)])\n\n"
                      "scene = perform(draw, None, 3)\nscene.play()\n", encoding="utf-8")
    main(["check", str(script)])
    assert "epilepsy" in capsys.readouterr().out
