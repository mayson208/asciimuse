"""The art window: plays a piece, follows the mouse, and reloads when the script is saved."""
import contextlib
import gc
import hashlib
import json
import re
import threading
import time
import traceback
from pathlib import Path

import glfw
import moderngl

from ..commands.tools import strangers
from ..engine.letters import atlas, digits
from ..engine.renderer import Renderer
from ..script import history
from ..script.load import explain, load, source
from ..script.scene import Mouse
from ..script.thing import Mistake
from ..script.touch import Hand
from ..styles import STYLES
from . import frame as fr
from .pieces import paint_all, picture_of, pieces, places
from .saving import LONGEST, Choices, Job, ask_folder, reveal
from .sizes import Sizes, only_letters

VS = """#version 330
uniform vec4 box, part; out vec2 uv;
void main(){ vec2 q=vec2(gl_VertexID&1,gl_VertexID>>1); uv=mix(part.xy,part.zw,q);
  gl_Position=vec4(mix(box.xy,box.zw,q)*2.-1.,0,1); }"""
FS = """#version 330
uniform sampler2D t; uniform float flip, solid, seen; uniform vec4 paint; in vec2 uv; out vec4 o;
void main(){ o=solid>.5 ? paint : texture(t,vec2(uv.x,mix(uv.y,1.-uv.y,flip))); o.a*=seen; }"""
# The glass around the art is the art itself: made tiny, softened, and mirrored outward from its edges.
SMALL = """#version 330
uniform sampler2D t; uniform float soft; uniform vec4 box, part; in vec2 uv; out vec4 o;
void main(){ vec3 c=vec3(0); float n=0.;
  if(soft<.5){ for(int y=0;y<8;y++) for(int x=0;x<8;x++)
    c+=texture(t,uv+(vec2(x,y)-3.5)/8./32.).rgb; o=vec4(c/64.,1); return; }
  for(int y=-6;y<=6;y++) for(int x=-6;x<=6;x++){ float w=exp(-float(x*x+y*y)/14.);
    c+=w*texture(t,uv+vec2(x,y)/32.).rgb; n+=w; }
  o=vec4(c/n,1); }"""
GLASS = """#version 330
uniform sampler2D t; uniform vec4 art; uniform vec3 back; uniform float power; out vec4 o;
void main(){ vec2 u=(gl_FragCoord.xy-art.xy)/art.zw; u=clamp(1.-abs(1.-abs(u)),0.,1.);
  vec2 q=u*32.-.5, f=fract(q); f=f*f*(3.-2.*f); vec3 c=texture(t,(floor(q)+f+.5)/32.).rgb;
  float g=fract(sin(dot(gl_FragCoord.xy,vec2(12.9898,78.233)))*43758.5453)-.5, m=max(max(c.r,c.g),c.b);
  float k=min(1.,.34/max(m,.001)); c*=k; m*=k;
  o=vec4((back.g>.5 ? back*(1.-power*(m-c)) : back+c*power)+g*.012,1); }"""


class Closed(Exception):
    """The window was closed while a piece was being made ready."""


RATE = 60


class Pace:
    """Tells when a computer does not keep up: over some seconds, most pictures come too late. A single hitch does not count."""
    LATE, MANY, STUCK = 1 / 42, 150, 8

    def __init__(self):
        self.times, self.long = [], 0

    def forget(self):
        self.times.clear()
        self.long = 0

    def slow(self, passed):
        if passed > .25:                         # once: the window was moved, or the computer slept. Again and again: it is far too slow
            self.times.clear()
            self.long += 1
            if self.long < self.STUCK:
                return False
            self.forget()
            return True
        self.long = 0
        self.times.append(passed)
        if len(self.times) < self.MANY:
            return False
        late = sum(t > self.LATE for t in self.times[30:]) > .7 * (self.MANY - 30)       # the first ones are still settling
        self.forget()
        return late


def best_cell(width, height, grid):
    """The largest letter that lets the whole picture fit."""
    w = max(min(width // grid[0], height // (grid[1] * 2)), 3)
    return w, w * 2


class Window:
    def __init__(self, path, look="dark", style=None, visible=True, letters=None):
        self.path, self.look, self.style, self.letters = Path(path), look, style, letters
        self.scene, self.error, self.note, self.note_until = None, "", "", 0.0
        self.playing, self.t, self.job, self.halted = True, 0.0, None, False    # halted: a mistake stopped it, not a person
        self.pointer, self.dragging, self.controls = [0.0, 0.0], None, True
        self.follows, self.left_from, self.handover = True, (0.0, 0.0), 1.0      # who leads the pointer: the mouse, or a plan
        self.pace = Pace()                                                    # does this computer keep up?
        self.felt = Hand()                                                    # its sweeps and clicks on the art
        self.warm, self.slide, self.first, self.fresh = {}, None, 0, (set(), 0.0)      # what moves in the panel
        self.over, self.mouse_at = None, (-1.0, -1.0)
        self.pieces, self.kept = pieces(self.path.parent), {}                 # the others here, and how each was left
        self.gallery, self.shows, self.top, self.pick = False, 0.0, 0, 0       # open or not, how far it has appeared, top row, chosen card
        self.asking, self.asks, self.card = False, 0.0, None                   # the export card: open or not, how far it has appeared
        self.choices, self.saved_as, self.last_saved, self.picker = Choices(self.path.parent), None, None, None
        self.looked, self.busy, self.wrote = {}, False, ""                                    # busy: a piece is being made ready
        self.heading, self.veil, self.painter = None, 0.0, None                # the piece we are leaving for, behind a dark veil
        self.text = self.read()
        self.frame_is, self.ready = None, set()
        self.saved = self.stamp()
        self.scene = load(self.path)            # a mistake in the very first load is told in the terminal
        self.scene.live = True
        if letters is not None:
            self.scene.set_letters(letters)
        if style:
            self.scene.set_style(style)
        history.keep(self.path)
        self.sizes = Sizes(self.path, self.scene)
        self._open(visible)
        if self.renderer:
            with contextlib.suppress(Exception):                              # a mistake is told when it is drawn
                self._aside(lambda: self.scene.frame(0.0, 1.0), f"opening {self.path.stem}")
            self._rehearse(self.scene, f"opening {self.path.stem}")
        self._tidy()
        self.say("sweep over it to make wind, click to touch it", 5)

    # --- slow work, without letting go of the window ------------------------------------------
    def _aside(self, work, words, dark=1.0):
        """Do slow work beside the window, which goes on answering. A window that is silent for five seconds is called
        "not responding" by Windows, and looks as if it crashed."""
        out = {}

        def run():
            try:
                out["is"] = work()
            except BaseException as e:           # noqa: BLE001  it is raised again below
                out["wrong"] = e
        helper = threading.Thread(target=run, daemon=True)
        helper.start()
        helper.join(.1)                          # most pieces are ready before anybody notices
        while helper.is_alive():
            if self._wait_a_moment(words, 0.0, dark):
                raise Closed
            helper.join(.03)
        if "wrong" in out:
            raise out["wrong"]
        return out["is"]

    def _rehearse(self, scene, words, dark=1.0):
        """Let the graphics card get to know the piece, see Renderer.rehearse. The first time all of it, and after that only
        the moments that brought something new."""
        note = self.path.resolve().parent / ".history" / "rehearsed" / f"{self.path.stem}.json"
        name, known, found = hashlib.sha1(self.text.encode()).hexdigest(), None, []
        try:
            kept = json.loads(note.read_text(encoding="utf-8"))
            known = [float(t) for t in kept["times"]] if kept["script"] == name else None
        except (OSError, ValueError, KeyError, TypeError):
            pass
        fresh, shown = not (self.renderer.card and self.renderer.card.programs), time.perf_counter()
        for part in self.renderer.rehearsing(scene, known, found):
            if time.perf_counter() - shown > .03:
                if self._wait_a_moment(words, part, dark):
                    return
                shown = time.perf_counter()
        if known is None and fresh and self.renderer.card:
            try:
                note.parent.mkdir(parents=True, exist_ok=True)
                note.write_text(json.dumps({"script": name, "times": found}), encoding="utf-8")
            except OSError:
                pass

    def _wait_a_moment(self, words, part, dark):
        """Listen to Windows, and show that something is being made ready. True when the window was closed."""
        self.busy = True
        try:
            glfw.poll_events()
            if glfw.window_should_close(self.win):
                return True
            if self.w >= 50 and self.h >= 50 and not glfw.get_window_attrib(self.win, glfw.ICONIFIED):
                self.veil = max(self.veil, dark)
                self.paint(self.ctx.screen, waiting=(words, part))
                glfw.swap_buffers(self.win)
        finally:
            self.busy = False
        return False

    @staticmethod
    def _tidy():
        """Python now and then looks through everything it holds for what can go. It need not look through a piece that stays."""
        gc.unfreeze()
        gc.collect()                             # nobody sees it now, later it would be a hitch
        gc.freeze()

    # --- opening -----------------------------------------------------------------------------
    def _open(self, visible):
        if not glfw.init():
            raise Mistake("A window could not be opened on this computer.")
        for k, v in ((glfw.CONTEXT_VERSION_MAJOR, 4), (glfw.CONTEXT_VERSION_MINOR, 3), (glfw.VISIBLE, visible),
                     (glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE), (glfw.OPENGL_FORWARD_COMPAT, True)):
            glfw.window_hint(k, v)
        monitor = glfw.get_primary_monitor()
        if not monitor:
            glfw.terminate()
            raise Mistake("There is no screen to open a window on. asciimuse export makes a video without one.")
        x, y, w, h = glfw.get_monitor_workarea(monitor)
        k = glfw.get_monitor_content_scale(monitor)[0]
        room = h - round(40 * k)                 # the title bar
        panel, bar = round(fr.PANEL * k), round(fr.BAR * k)
        cols, rows = self.grid(w - panel, room - bar)
        cw, ch = best_cell(w - panel, room - bar, (cols, rows))
        size = min(cols * cw + panel, w), min(max(rows * ch + bar, round((fr.LEAST + 160) * k)), room)
        self.win = glfw.create_window(*size, f"asciimuse: {self.path.name}", None, None)
        if not self.win:                         # an older driver: letters are then worked out without the graphics card
            glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
            self.win = glfw.create_window(*size, f"asciimuse: {self.path.name}", None, None)
        if not self.win:
            glfw.terminate()
            raise Mistake("The graphics driver is too old to open the window. It needs OpenGL 3.3, better 4.3. "
                          "Usually a new driver from the maker of the graphics card (NVIDIA, AMD or Intel) solves it.")
        glfw.set_window_pos(self.win, x + (w - size[0]) // 2, y + round(34 * k))
        glfw.make_context_current(self.win)
        rate = glfw.get_video_mode(monitor).refresh_rate or 60
        glfw.swap_interval(min(max(round(rate / RATE), 1), 4))                # 60 pictures a second are enough, also on a screen that can show 240
        self.ctx = moderngl.create_context(require=330)
        self.ctx.gc_mode = "auto"
        self.quad = self.ctx.program(vertex_shader=VS, fragment_shader=FS)
        self.small = self.ctx.program(vertex_shader=VS, fragment_shader=SMALL)
        self.glass = self.ctx.program(vertex_shader=VS, fragment_shader=GLASS)
        self.quad_vao, self.small_vao, self.glass_vao = (
            self.ctx.vertex_array(p, []) for p in (self.quad, self.small, self.glass))
        self.soft = [self.ctx.texture((32, 32), 3, dtype="f2") for _ in range(2)]
        for t in self.soft:
            t.repeat_x = t.repeat_y = False
        self.f_soft = [self.ctx.framebuffer([t]) for t in self.soft]
        for p in (self.quad, self.small, self.glass):
            p["box"].value = 0, 0, 1, 1
        for p in (self.quad, self.small):
            p["part"].value = 0, 0, 1, 1
        self.quad["seen"].value = 1.0
        self.tex, self.renderer = {}, None
        self._size()
        glfw.set_framebuffer_size_callback(self.win, lambda *_: self._size())
        glfw.set_key_callback(self.win, lambda _w, key, _s, act, _m: act != glfw.RELEASE and self.key(key))
        glfw.set_mouse_button_callback(self.win, self._button)
        glfw.set_scroll_callback(self.win, lambda _w, _x, y: self._wheel(y))
        self.hand = glfw.create_standard_cursor(glfw.HAND_CURSOR)

    def _size(self):
        self.w, self.h = glfw.get_framebuffer_size(self.win)
        if self.w < 50 or self.h < 50:           # put away in the taskbar
            return
        self.k = glfw.get_window_content_scale(self.win)[0]
        self.at = at = fr.Layout(self.w, self.h, self.k, self.controls)
        room = at.x, self.h - at.bar
        cols, rows = self.grid(*room)
        cell = best_cell(*room, (cols, rows))
        r = self.renderer
        if r is None:
            self.renderer = Renderer(self.ctx, cols, rows, cell, numbers=self.scene.numbers)
        elif (r.cell, r.cols, r.rows, r.numbers) != (cell, cols, rows, self.scene.numbers):
            r.resize(cols, rows, cell, self.scene.numbers)
        self._get_ready(room)
        # Letters are drawn at their exact size. Only a very small window has to shrink them.
        shrink = min(room[0] / (cols * cell[0]), room[1] / (rows * cell[1]), 1)
        self.aw, self.ah = round(cols * cell[0] * shrink), round(rows * cell[1] * shrink)
        self.ax, self.ay = (room[0] - self.aw) // 2, at.bar + (room[1] - self.ah) // 2
        self._cards()
        self._into_view()
        frame_is = self.w, self.h, self.k, self.controls, self.look
        if frame_is == self.frame_is:            # only the letters changed, so the panel can stay
            return
        self.frame_is, self.draw = frame_is, fr.Pictures(at, self.look)
        self.shown = {}
        self.rows = self.draw.rows(self.text) if at.panel else []
        self.scroll(0)

    def grid(self, width, height):
        """The grid for this window. When a script places every letter itself, only the size of the picture matters. That is then
        the largest that fits, whatever the dial says, so the picture stays where it is while the letters change."""
        scene = self.scene
        if not only_letters(scene):
            return scene.grid
        now, found = scene.letters, []
        for percent in range(40, 101, 5):
            scene.set_letters(percent)
            w, h = best_cell(width, height, scene.grid)
            wide, tall = scene.grid[0] * w, scene.grid[1] * h
            if wide <= width and tall <= height:
                found.append((wide * tall, scene.grid))
        scene.set_letters(now)
        return max(found, key=lambda one: one[0])[1] if found else scene.grid

    def dial_sizes(self, room):
        """Every size of letters and numbers the dial can ask for in this window, the nearest first."""
        scene, now, found = self.scene, self.scene.letters, {}
        for percent in sorted(range(0, 101, 5), key=lambda v: abs(v - now)):
            scene.set_letters(percent)
            grid = self.grid(*room)
            cell = best_cell(*room, grid)
            size = grid[0] * cell[0], grid[1] * cell[1]
            found[atlas, cell] = found[digits, tuple(round(a / b) for a, b in zip(size, scene.numbers, strict=True))] = 1
        scene.set_letters(now)
        return list(found)

    def _get_ready(self, room):
        """Draw the font for those sizes in the background. Drawn at the moment of use, a big one stops the art."""
        sizes = self.dial_sizes(room)
        if set(sizes) == self.ready:
            return
        self.ready = wanted = set(sizes)

        def work():
            for draw, size in sizes:
                if self.ready is not wanted:     # the window changed, or closed
                    return
                draw(*size)
                time.sleep(0.005)
        self.getting_ready = threading.Thread(target=work, daemon=True)
        self.getting_ready.start()

    # --- all pieces ----------------------------------------------------------------------------
    def _cards(self):
        """Put the cards of the gallery, or the export card, among the controls while they are open."""
        at = self.at
        at.boxes = {n: b for n, b in at.boxes.items() if not n.startswith(("piece:", "save:"))}
        self.card = fr.Card(at, "busy" if self.job else "done" if self.saved_as else "ask")
        if self.asking:
            at.boxes |= self.card.boxes
        if self.gallery:
            cards, self.across, over = places(len(self.pieces), (0, 0, at.x, self.h - at.bar), at.p, self.top)
            self.top = min(max(self.top, 0), over)
            at.boxes |= {f"piece:{i}": box for i, box in cards.items()}

    def show_all(self, show):
        """Open or close the gallery. The art goes on behind it."""
        if show:
            self.ask(False)
            self.pieces = pieces(self.path.parent)               # there may be a new one
            self.pick = next((i for i, p in enumerate(self.pieces) if p.stem == self.path.stem), 0)
            if self.painter is None or self.painter.poll() is not None:
                self.painter = paint_all(self.path.parent)
        self.gallery = show and bool(self.pieces)
        self._cards()
        self._into_view()

    def _into_view(self):
        """Scroll the gallery until the chosen card can be seen."""
        while self.gallery and f"piece:{self.pick}" not in self.at.boxes:
            before, self.top = self.top, self.top + (1 if self.pick // self.across > self.top else -1)
            self._cards()
            if self.top == before:
                return

    def go(self, path):
        """Leave for another piece. The art goes dark first, and the new one comes up out of it."""
        self.show_all(False)
        if Path(path) != self.path:
            self.heading = Path(path)
            self.say(f"opening {self.heading.stem}", 5)

    def beside(self, step):
        """The next piece in the folder, or the one before. After the last comes the first."""
        stems = [p.stem for p in self.pieces]
        now = (self.heading or self.path).stem
        if stems:
            self.go(self.pieces[(stems.index(now) + step) % len(stems) if now in stems else 0])

    def open(self, path):
        """Show another piece from its beginning. If it has a mistake, the one on show stays."""
        path = Path(path)
        style, letters = self.kept.get(path, (None, None))

        def make():
            if not history.opened(path) and (odd := strangers(source(path))):
                raise Mistake(f"It also uses {', '.join(odd)}, which can reach outside Asciimuse. Read it first, then: asciimuse play {path.name}")
            scene = load(path)
            scene.live = True
            if letters is not None:
                scene.set_letters(letters)
            if style:
                scene.set_style(style)
            scene.frame(0.0, 1.0)
            return scene
        try:
            scene = self._aside(make, f"opening {path.stem}")
        except Closed:
            return
        except Mistake as e:
            self.say(f"{path.stem} cannot be shown. {e}", 8)
            return
        except Exception as e:                   # noqa: BLE001  a mistake that only shows while drawing
            self.say(f"{path.stem} cannot be shown. {explain(e)}", 8)
            return
        self.kept[self.path] = self.style, self.letters
        self.path, self.scene, self.style, self.letters = path, scene, style, letters
        self._other_scene()
        self.error, self.t, self.playing, self.halted, self.dragging, self.first = "", 0.0, True, False, None, 0
        self._hand_over()
        self.felt.clear()
        self.fresh = set(), 0.0
        self.saved, self.text = self.stamp(), self.read()
        self.rows = self.draw.rows(self.text) if self.at.panel else []
        self._size()                             # it may use another letter size
        if self.renderer:
            self.renderer.forget()
            self._rehearse(scene, f"opening {path.stem}")
        glfw.set_window_title(self.win, f"asciimuse: {path.name}")
        history.keep(path)
        self._tidy()
        self.say("", 0)

    def _other_scene(self):
        self.sizes.close()
        self.sizes = Sizes(self.path, self.scene)

    # --- the script ----------------------------------------------------------------------------
    def stamp(self):
        try:
            return self.path.stat().st_mtime_ns
        except OSError:
            return None

    def read(self):
        try:
            return self.path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""

    def bad_line(self):
        found = re.search(r"[Ll]ine (\d+)", self.error)
        return int(found[1]) if found else 0

    def scroll(self, rows):
        """Move through a script that is longer than the panel."""
        if self.at.panel:
            fits = (self.at.script[3] - self.at.script[1]) // self.at.p(20)
            self.first = min(max(round(self.first + rows), 0), max(len(self.rows) - fits, 0))

    def new_text(self):
        """Show the script as it is now, and light up the lines that changed."""
        old, self.text = self.text.split("\n"), self.read()
        changed = {i for i, ln in enumerate(self.text.split("\n"), 1) if ln not in old}
        self.fresh = changed, time.perf_counter()
        self.rows = self.draw.rows(self.text) if self.at.panel else []
        self.scroll(0)

    def reload(self):
        now = self.stamp()
        if now is None or now == self.saved:
            return
        self.saved = now
        try:
            ran = self.path.read_bytes()
        except OSError:                          # it is being replaced this very moment
            self.saved = None
            return
        self.new_text()
        def make():
            scene = load(self.path)
            scene.live = True
            scene.frame(self.t, 1.0)
            return scene
        try:
            scene = self._aside(make, "reading the script again", 0.0)
        except Closed:
            return
        except Mistake as e:
            self.fail(str(e))
            return
        except Exception as e:                   # noqa: BLE001  a mistake that only shows while drawing
            self.fail(explain(e))
            return
        self.scene, self.error = scene, ""
        self.playing, self.halted = self.playing or self.halted, False
        self.letters = None                      # the script has the last word
        if self.style:
            scene.set_style(self.style)
        self._other_scene()
        self._size()                             # it may use another letter size
        if self.renderer:
            self.renderer.forget()
            self._rehearse(scene, "reading the script again", 0.0)
        history.keep(self.path, ran)
        self.say("reloaded")

    def fail(self, text):
        """Tell the mistake, and bring its line into view."""
        self.error = text
        row = next((i for i, r in enumerate(self.rows) if r[4] == self.bad_line()), None)
        if row is not None:
            self.first = 0
            self.scroll(row - 4)

    def say(self, text, seconds=2.5):
        self.note, self.note_until = text, time.perf_counter() + seconds

    # --- keys and mouse -------------------------------------------------------------------------
    def key(self, key):
        if self.busy:
            if key == glfw.KEY_ESCAPE:
                glfw.set_window_should_close(self.win, True)
            return
        styles = list(STYLES)
        if self.gallery and self._key_in_gallery(key):
            return
        if self.asking and self._key_in_card(key):
            return
        if key == glfw.KEY_SPACE:
            self.do("play")
        elif key == glfw.KEY_R:
            self.do("restart")
        elif key == glfw.KEY_E:
            self.do("export")
        elif key == glfw.KEY_O:
            self.do("save:show")
        elif key == glfw.KEY_F:
            self.do("follow")
            self.say("follows the pointer" if self.follows else "moves by itself")
        elif key == glfw.KEY_L:
            self.do("frame")
        elif key == glfw.KEY_G:
            self.do("pieces")
        elif key in (glfw.KEY_PAGE_UP, glfw.KEY_PAGE_DOWN):
            self.do("next" if key == glfw.KEY_PAGE_DOWN else "previous")
        elif glfw.KEY_1 <= key < glfw.KEY_1 + len(styles):
            self.do("style:" + styles[key - glfw.KEY_1])
        elif key in (glfw.KEY_UP, glfw.KEY_DOWN):
            self.more(10 if key == glfw.KEY_UP else -10)
        elif key == glfw.KEY_TAB:
            self.do("controls")
        elif key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(self.win, True)

    def _key_in_gallery(self, key):
        steps = {glfw.KEY_LEFT: -1, glfw.KEY_RIGHT: 1, glfw.KEY_UP: -self.across, glfw.KEY_DOWN: self.across}
        if key in steps:
            to = self.pick + steps[key]
            self.pick = to if 0 <= to < len(self.pieces) else self.pick
            self._into_view()
        elif key in (glfw.KEY_ENTER, glfw.KEY_KP_ENTER):
            self.go(self.pieces[self.pick])
        elif key == glfw.KEY_ESCAPE:
            self.show_all(False)
        else:
            return False
        return True

    def _key_in_card(self, key):
        """Keys that mean something else while the export card is open."""
        does = {"ask": {glfw.KEY_ENTER: "start", glfw.KEY_KP_ENTER: "start", glfw.KEY_W: "whole", glfw.KEY_D: "folder",
                        glfw.KEY_S: "code", glfw.KEY_M: "credit"},
                "busy": {glfw.KEY_C: "cancel"}, "done": {}}[self.card.step]
        sizes = list(fr.SIZES)
        if key == glfw.KEY_ESCAPE:
            self.ask(False)
        elif key in does:
            self.do("save:" + does[key])
        elif self.card.step == "ask" and key in (glfw.KEY_UP, glfw.KEY_DOWN):
            to = sizes.index(self.choices.size) + (1 if key == glfw.KEY_DOWN else -1)
            self.do("save:size:" + sizes[min(max(to, 0), len(sizes) - 1)])
        elif self.card.step == "ask" and key in (glfw.KEY_LEFT, glfw.KEY_RIGHT):
            self.choices.seconds = min(max(round(self.length) + (1 if key == glfw.KEY_RIGHT else -1), 1), LONGEST)
        else:
            return False
        return True

    def _wheel(self, y):
        if self.busy:
            return
        if self.gallery and self.mouse_at[0] < self.at.x:
            self.top -= 1 if y > 0 else -1
            self._cards()
        else:
            self.scroll(-3 * y)

    def do(self, name, place=0.0):
        if name == "play":
            self.playing, self.halted = not self.playing, False
        elif name == "restart":
            self.t, self.playing = 0.0, True
            self.renderer.reset()
            self._hand_over()
            self.felt.clear()
        elif name == "follow":
            self.follows = not self.follows
            self._hand_over()
        elif name == "frame":
            self.look = "light" if self.look == "dark" else "dark"
            self._size()
        elif name == "controls":
            self.controls = not self.controls
            self._size()
            self.say("" if self.controls else "[tab] brings the controls back", 3)
        elif name == "pieces":
            self.show_all(not self.gallery)
        elif name in ("previous", "next"):
            self.beside(1 if name == "next" else -1)
        elif name and name.startswith("piece:"):
            self.go(self.pieces[int(name[6:])])
        elif name == "letters":
            self.set_letters(round(min(max(place, 0), 1) * 20) * 5)
        elif name == "export":
            self.ask(not self.asking)
        elif name and name.startswith("save:"):
            self._save(name[5:], place)
        elif name and name.startswith("style:"):
            self.style = name[6:]
            self.scene.set_style(self.style)
            self._size()                         # the code look has its own grid
            self.renderer.reset()

    def more(self, step):
        """More and smaller letters, or fewer and bigger ones."""
        self.set_letters(min(max(self.scene.letters + step, 0), 100))
        self.say(f"letters {self.letters:g}")

    def _keep_up(self, passed):
        """On a computer that cannot draw this many letters in time, take fewer. Whoever turns the dial decides, from then on."""
        if self.letters is not None or self.job or not self.playing or self.gallery or self.scene.letters <= 20:
            self.pace.forget()
        elif self.pace.slow(passed):
            to = max(self.scene.letters - 15, 20)
            self.scene.set_letters(to)
            self._size()
            self.say(f"letters {to:g}, so that it runs smoothly here. [up] for more", 6)

    def set_letters(self, percent):
        self.letters = percent
        if percent != self.scene.letters:
            self.scene.set_letters(percent)
            self._size()

    # --- exporting ------------------------------------------------------------------------------
    def ask(self, show):
        """Open or close the export card. A running export goes on either way."""
        if show:
            self.show_all(False)
        elif self.asking:
            self.saved_as = None                 # it has been seen; next time the card asks again
        self.asking = show
        self._cards()

    @property
    def length(self):
        """Seconds of the next video."""
        return self.choices.seconds or self.scene.seconds

    def _save(self, name, place):
        """A control on the export card."""
        if name.startswith("size:"):
            self.choices.size = name[5:]
        elif name == "length":
            self.choices.seconds = round(1 + min(max(place, 0), 1) * (LONGEST - 1))
        elif name == "whole":
            self.choices.seconds = round(min(self.scene.seconds, LONGEST)) if self.choices.seconds is None else None
        elif name == "code":
            self.choices.code = not self.choices.code
        elif name == "credit" and self.choices.code:
            self.choices.credit = not self.choices.credit
        elif name == "folder" and self.picker is None:
            self.picker = ask_folder(self.choices.folder)
        elif name == "start":
            self.export()
        elif name == "cancel" and self.job:
            self.job.cancel()                    # `_heard` tells how it ended
        elif name == "show" and self.last_saved:
            try:
                reveal(self.last_saved)
            except OSError:
                self.say(f"it is here: {self.last_saved}", 8)
        elif name == "again":
            self.saved_as = None
            self._cards()

    def export(self):
        """Start making a video with the choices as they are now, and remember them."""
        if self.job:
            self.say("still exporting the last one")
            return
        now = self.choices
        now.keep()
        size = "x".join(str(v) for v in self.renderer.size) if now.size == "window" else now.size
        command = [str(self.path), "--out", str(now.folder / (self.path.stem + ".mp4")), "--size", size]
        command += ["--seconds", str(now.seconds)] if now.seconds else []
        command += ["--no-credit"] * (not now.credit) if now.code else ["--art-only"]
        command += ["--style", self.style] if self.style else []
        command += ["--letters", str(self.letters)] if self.letters is not None else []
        self.job, self.saved_as = Job(command, self.path.stem), None
        self._cards()
        self.say("making the video, keep watching", 4)

    def _heard(self):
        """See whether the export or the folder window is ready."""
        if self.picker and self.picker.poll() is not None:
            folder, self.picker = (self.picker.stdout.read() or "").strip(), None
            if folder:
                self.choices.folder = Path(folder)
        if self.job and not self.job.running:
            job, self.job = self.job, None
            if job.path:
                self.saved_as = self.last_saved = job.path
                self.say(f"saved {job.path}  [O] opens the folder", 20)
            elif job.cancelled:
                self.say("cancelled, nothing was saved", 5)
            else:
                self.say(f"export failed: {job.said}", 12)
            self._cards()

    def _mouse(self):
        x, y = glfw.get_cursor_pos(self.win)
        ww, wh = glfw.get_window_size(self.win)
        return x * self.w / max(ww, 1), y * self.h / max(wh, 1)

    def _button(self, _win, button, action, _mods):
        if button != glfw.MOUSE_BUTTON_LEFT or self.busy:
            return
        if action == glfw.RELEASE:
            self.dragging = None
            return
        name, place = self.at.hit(*self._mouse())
        x, y = self._mouse()
        if (self.gallery or self.asking) and name is None and x < self.at.x:
            if self.gallery or not self.card.holds(x, y):
                self.show_all(False)             # beside the cards
                self.ask(False)
            return
        if name is None and self.touched(x, y):
            self.felt.click(self.t, *self._place(x, y))
            return
        self.dragging = name if name in ("letters", "save:length") else None
        self.do(name, place)

    def touched(self, x, y):
        """Whether the pointer is on the art, with nothing in between."""
        top = self.h - self.ay - self.ah
        return (self.playing and not (self.gallery or self.asking or self.heading or self.error)
                and self.ax <= x < self.ax + self.aw and top <= y < top + self.ah)

    def _place(self, x, y):
        """A place in the window as a place on the art, -1 to 1 from left to right and from bottom to top."""
        return (x - self.ax) / self.aw * 2 - 1, 1 - (y - (self.h - self.ay - self.ah)) / self.ah * 2

    def _hand_over(self):
        """The pointer leaves from where it is now, and joins its new leader within a second."""
        self.left_from, self.handover = tuple(self.pointer), 0.0

    def _follow(self, dt):
        """Move the pointer smoothly, drag what is held, and warm up what the mouse is over."""
        x, y = self.mouse_at = self._mouse()
        if self.dragging in self.at.boxes:
            a, _, b, _ = self.at.boxes[self.dragging]
            self.do(self.dragging, min(max((x - a) / (b - a), 0), 1))
        over = self.dragging or self.at.hit(x, y)[0]
        if over != self.over:
            self.over = over
            if over and over.startswith("piece:"):
                self.pick = int(over[6:])
            glfw.set_cursor(self.win, self.hand if over else None)
        ease = 1 - 1e-6 ** min(dt, 0.1)
        for name in self.at.boxes:
            now = self.warm.get(name, 0.0)
            self.warm[name] = now + ((name == over) - now) * ease
        row = list(STYLES).index(self.scene.style)
        self.slide = row if self.slide is None else self.slide + (row - self.slide) * ease
        gx, gy = (min(max(a, -1.3), 1.3) for a in self._place(x, y))
        if self.follows and not over and self.touched(x, y):
            self.felt.move(self.t, gx, gy, dt)
        else:
            self.felt.away()
        if not self.follows:
            gx, gy = Mouse.planned(self.t)
        self.handover = min(self.handover + dt, 1.0)
        k = self.handover ** 2 * (3 - 2 * self.handover)
        gx, gy = (a + (b - a) * k for a, b in zip(self.left_from, (gx, gy), strict=True))
        ease = 1 - 0.002 ** min(dt, 0.1)
        self.pointer[0] += (gx - self.pointer[0]) * ease
        self.pointer[1] += (gy - self.pointer[1]) * ease

    # --- drawing --------------------------------------------------------------------------------
    def _image(self, name, key, make):
        """Send a picture to the graphics card, only when it changed."""
        if self.shown.get(name) != key:
            im = make()
            old = self.tex.get(name)
            if old is None or old.size != im.size:
                self.tex[name] = self.ctx.texture(im.size, 4)
                self.tex[name].filter = (moderngl.NEAREST, moderngl.NEAREST)
            self.tex[name].write(im.tobytes(), alignment=1)
            self.shown[name] = key
        return self.tex[name]

    def _quad(self, x, y, w, h):
        self.quad["box"].value = x / self.w, 1 - (y + h) / self.h, (x + w) / self.w, 1 - y / self.h
        self.quad_vao.render(moderngl.TRIANGLE_STRIP, vertices=4)

    def _put(self, tex, x, y, part=1.0, seen=1.0):
        """Draw a picture with its top left at x, y, or only its left `part`."""
        tex.use(0)
        self.quad["seen"].value = seen
        self.quad["solid"].value, self.quad["flip"].value = 0.0, 1.0
        self.quad["part"].value = 0, 0, part, 1
        self._quad(x, y, tex.width * part, tex.height)
        self.quad["seen"].value = 1.0

    def _box(self, x, y, w, h, color, solid=1.0):
        if solid > 0.004:
            self.quad["solid"].value = 1.0
            self.quad["paint"].value = (*fr.rgb(color), solid)
            self._quad(x, y, w, h)

    def _glass(self, target):
        """Fill the window with the soft light of the art, or with black when only the art is shown."""
        if not self.controls:
            target.use()
            self.ctx.viewport = (0, 0, self.w, self.h)
            target.clear()
            return
        self.renderer.t_out.use(0)
        for i in (0, 1):
            self.f_soft[i].use()
            self.small["soft"].value = float(i)
            self.small_vao.render(moderngl.TRIANGLE_STRIP, vertices=4)
            self.soft[i].use(0)
        target.use()
        self.ctx.viewport = (0, 0, self.w, self.h)
        self.glass["art"].value = self.ax, self.ay, self.aw, self.ah
        self.glass["back"].value = fr.rgb(self.draw.c["back"])
        self.glass["power"].value = 0.75
        self.glass_vao.render(moderngl.TRIANGLE_STRIP, vertices=4)

    def paint(self, target, waiting=None):
        """Draw the window. waiting: words, and how far it is, over the last picture while a piece is being made ready."""
        r, at, p = self.renderer, self.at, self.at.p
        if waiting is None:
            r.draw(self.scene.frame(self.t, r.size[0] / r.size[1], self.felt.at(self.t, self.pointer)))
        self.ctx.disable(moderngl.BLEND | moderngl.DEPTH_TEST)
        self._glass(target)
        r.t_out.use(0)
        self.quad["solid"].value, self.quad["flip"].value, self.quad["part"].value = 0.0, 0.0, (0, 0, 1, 1)
        top = self.h - self.ay - self.ah
        self._quad(self.ax, top, self.aw, self.ah)
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        if self.veil > 0:
            self._box(self.ax, top, self.aw, self.ah, "#000000", min(self.veil, 1))
        if waiting:
            words, part = waiting
            wide = min(self.aw - p(24), p(300))
            x, y, tint = self.ax + (self.aw - wide) // 2, top + self.ah // 2, fr.accent(self.scene.style, "dark")
            self._box(x - p(16), y - p(40), wide + p(32), p(64), "#000000", .7)
            im = self._image("waiting", (words, wide), lambda: self.draw.text(words, wide, p(24), "#d8dce8", anchor="lm"))
            self._put(im, x, y - p(30))
            self._box(x, y, wide, max(p(2), 2), tint, .25)
            self._box(x, y, round(wide * part), max(p(2), 2), tint)
        if self.shows > 0.01:
            self._gallery()
        if self.asks > 0.01:
            self._saving()
        note = self.note if time.perf_counter() < self.note_until else ""
        if at.bar:
            self._bar()
        if at.panel:
            self._panel(note)
        elif note:                                           # no panel to say it in
            wide = min(self.aw, p(560))
            im = self._image("say", (note, wide), lambda: self.draw.text(
                note, wide - p(24), p(44), self.draw.c["text"], anchor="lm", rows=2))
            self._box(self.ax, top, wide, p(44), self.draw.c["back"], 0.85)
            self._put(im, self.ax + p(12), top)
        if self.error:
            im = self._image("error", (self.error, self.aw), lambda: self.draw.mistake(self.error, self.aw))
            self._put(im, self.ax, self.h - self.ay - im.height)
        self.ctx.disable(moderngl.BLEND)

    def _gallery(self):
        at, c, p, d = self.at, self.draw.c, self.at.p, self.draw
        tint, seen = fr.accent(self.scene.style, self.look), self.shows
        self._box(0, 0, at.x, self.h - at.bar, c["back"], 0.90 * seen)
        for name, (a, b, e, g) in at.boxes.items():
            if not name.startswith("piece:"):
                continue
            i = int(name[6:])
            path, w, h, y = self.pieces[i], e - a, g - b, b + round((1 - seen) * p(14))
            here, thin = path.stem == self.path.stem, max(p(2), 2)
            if i == self.pick or here:
                self._box(a - thin, y - thin, w + 2 * thin, h - p(30) + 2 * thin, tint if i == self.pick else c["faint"], seen)
            im = self._image(name, (path, w, h, self.look, self._drawn(path)), lambda path=path, i=i, w=w, h=h: d.card(
                path.stem, i + 1, picture_of(path), w, h))
            self._put(im, a, y, seen=seen)

    def _saving(self):
        """The export card, over the art."""
        d, c, card, seen, now = self.draw, self.draw.c, self.card, self.asks, self.choices
        tint, thin, done = fr.accent(self.scene.style, self.look), max(card.p(1), 1), self.job.done if self.job else 0.0
        self._box(card.x, card.y, card.w, card.h, c["back"], 0.94 * seen)
        for y in card.lines:
            self._box(card.x, y, card.w, thin, c["line"], 0.14 * seen)
        for name, (a, b, e, g) in card.boxes.items():
            if name != "save:length":
                self._box(a, b, e - a, g - b, c["line"], 0.08 * self.warm.get(name, 0) * seen)
        if card.step == "ask":
            a, b, e, g = card.boxes["save:size:" + now.size]
            self._box(a, b, e - a, g - b, tint, 0.14 * seen)
            self._box(a, b, card.p(3), g - b, tint, seen)
            a, b, e, g = card.boxes["save:length"]
            k, y = min((self.length - 1) / (LONGEST - 1), 1), (b + g) // 2
            self._box(a, y, e - a, thin, c["dim"], 0.6 * seen)
            self._box(a, y - thin, (e - a) * k, 3 * thin, tint, seen)
            self._handle(a + (e - a) * k, y, self.warm.get("save:length", 0))
        elif card.step == "busy":
            x, y, w = card.bar
            self._box(x, y, w, thin, c["dim"], 0.6 * seen)
            self._box(x, y - card.p(4), w * done, 2 * card.p(4), tint, seen)
        size = tuple(v // 2 * 2 for v in self.renderer.size)
        key = (card.step, card.w, now.size, self.length, now.seconds is None, self.scene.seconds, size,
               str(self.saved_as if card.step == "done" else now.folder), self.job.name if self.job else self.path.stem, int(done * 100), tint, now.code, now.credit)
        self._put(self._image("saving", key, lambda: d.saving(card, *key[2:])), card.x, card.y, seen=seen)

    def _drawn(self, path):
        """Is there a picture of this piece yet? Asked a few times a second at most."""
        now = time.perf_counter()
        if now - self.looked.get("at", 0) > 0.3:
            self.looked = {"at": now, **{p: picture_of(p).exists() for p in self.pieces if p.exists()}}
        return self.looked.get(path, False)

    def _bar(self):
        at, c, p, d = self.at, self.draw.c, self.at.p, self.draw
        tint, y = fr.accent(self.scene.style, self.look), self.h - at.bar
        self._box(0, y, at.x, max(p(1), 1), c["line"], 0.12)
        for name, icon, x in (("play", "pause" if self.playing else "play", p(fr.PAD)),
                              ("restart", "restart", p(fr.PAD + 36))):
            a, b, e, g = at.boxes[name]
            self._box(a, b, e - a, g - b, c["line"], 0.10 * self.warm.get(name, 0))
            im = self._image(name, icon, lambda icon=icon: d.icon(icon, c["text"]))
            self._put(im, x, y + (at.bar - im.height) // 2)
        a, b, e, g = at.boxes["follow"]
        self._box(a, b, e - a, g - b, c["line"], 0.08 * self.warm.get("follow", 0))
        im = self._image("follow", (self.follows, tint), lambda: d.follow(self.follows, e - a, g - b, tint))
        self._put(im, a, b)
        x, wide = p(fr.PAD + 76), p(80)
        if x + wide <= a:                                    # a very narrow window has no room for it
            word = self.state()
            color = c["faint"] if word == "paused" else tint
            self._put(self._image("state", (word, color), lambda: d.state(word, wide, at.bar, color)), x, y)

    def state(self):
        """One quiet word. A script says how long it takes to grow with `seconds`; after that it simply lives on."""
        return "paused" if not self.playing else "growing" if self.t < self.scene.seconds else "live"

    def _handle(self, x, y, warm):
        tall, r, thin = self.at.p(13 + 3 * warm), self.at.p(4 + warm), max(self.at.p(2), 1)
        self._box(round(x) - thin // 2, y - tall, thin, 2 * tall, self.draw.c["text"])
        self._box(round(x) - r, y - r, 2 * r, 2 * r, self.draw.c["text"])

    def _panel(self, note):
        at, c, p, d, scene = self.at, self.draw.c, self.at.p, self.draw, self.scene
        tint, x, w, thin = fr.accent(scene.style, self.look), at.x, self.w - at.x, max(p(1), 1)
        self._box(x, 0, thin, self.h, c["line"], 0.14)
        for y in at.lines:
            self._box(x, y, w, thin, c["line"], 0.14)
        self._box(at.boxes["export"][0], at.boxes["export"][1], thin, p(fr.FOOT), c["line"], 0.14)
        y = at.boxes["style:" + next(iter(STYLES))][1] + (self.slide or 0) * p(fr.ROW)      # slides to the look in use
        self._box(x, y, w, p(fr.ROW), tint, 0.14)
        self._box(x, y, p(3), p(fr.ROW), tint)
        for name, (a, b, e, g) in at.boxes.items():
            if name.startswith("style:") or name in ("frame", "export", "previous", "next"):
                self._box(a, b, e - a, g - b, c["line"], 0.08 * self.warm.get(name, 0))
        cols, rows = scene.numbers if scene.style == "code" else scene.grid
        number = next((i for i, piece in enumerate(self.pieces, 1) if piece.stem == self.path.stem), 1)
        facts = f"{cols} x {rows} letters, piece {number} of {max(len(self.pieces), 1)}"
        self._put(self._image("name", (self.path.stem, tint), lambda: d.name(self.path.stem, tint)), x + p(fr.PAD), p(24))
        for name in ("previous", "next"):
            a, b, e, g = at.boxes[name]
            im = self._image(name, self.look, lambda name=name: d.icon(name, c["text"]))
            self._put(im, (a + e - im.width) // 2, (b + g - im.height) // 2)
        self._put(self._image("panel", scene.style, lambda: d.panel(scene.style)), x, 0)
        self._put(self._image("facts", facts, lambda: d.text(
            facts, w - 2 * p(fr.PAD) - p(60), p(24), c["dim"], 12, "lm")), x + p(fr.PAD), p(88))
        a, b, e, g = at.boxes["letters"]
        k, size, value = scene.letters / 100, (e - a, g - b), f"{scene.letters:g}"
        self._put(self._image("ramp", 0, lambda: d.ramp(*size, c["faint"])), a, b)
        self._put(self._image("filled", tint, lambda: d.ramp(*size, tint)), a, b, k)
        self._handle(a + size[0] * k, (b + g) // 2, self.warm.get("letters", 0))
        im = self._image("value", value, lambda: d.text(value, p(50), size[1], c["text"], 14))
        self._put(im, self.w - p(fr.PAD) - im.width, b)
        a, b, e, g = at.boxes["export"]
        if self.job:
            self._box(a, b, (e - a) * self.job.done, g - b, tint, 0.25)
        word = f"exporting {int(self.job.done * 100)}%" if self.job else "export video"
        self._put(self._image("export", word, lambda: d.button(word, "E", e - a, g - b)), a, b)
        self._script(tint)
        over, words = self.over or "", note or fr.TIPS.get(self.over) or fr.REST
        if not note and over.startswith("style:"):
            words = f"show it in the {over[6:]} look"
        elif not note and self.gallery and (over.startswith("piece:") or not over):
            words = f"open {self.pieces[self.pick].stem}  [enter]   back  [esc]"
        elif not note and over.startswith("save:size:"):
            words = f"{over[10:]}, {fr.SIZES[over[10:]]}  [up] [down]"
        elif not note and self.asking and not over:
            words = "[esc] back to the art"
        im = self._image("say", (words, note, tint), lambda: d.text(
            words, w - 2 * p(fr.PAD), p(fr.SAY), tint if note else c["dim"], anchor="lm", rows=3 if note else 2))
        self._put(im, x + p(fr.PAD), at.lines[3])

    def _script(self, tint):
        x, y, right, end = self.at.script
        tall = self.at.p(20)
        bad, (changed, since) = self.bad_line() if self.error else 0, self.fresh
        fade = max(1 - (time.perf_counter() - since) / 2, 0)
        for i, row in enumerate(self.rows[self.first:self.first + (end - y) // tall]):
            if row[4] == bad:
                self._box(x, y + i * tall, right - x, tall, self.draw.c["error"], 0.2)
            elif row[4] in changed:
                self._box(x, y + i * tall, right - x, tall, tint, 0.3 * fade)
        im = self._image("code", (self.text, self.first, bad), lambda: self.draw.code(self.rows, self.first, bad))
        self._put(im, x, y)

    def step(self, dt):
        """Move on by dt seconds."""
        self._follow(dt)
        self.shows += (self.gallery - self.shows) * (1 - 1e-5 ** min(dt, 0.1))
        self.asks += (self.asking - self.asks) * (1 - 1e-5 ** min(dt, 0.1))
        if self.heading:
            self.veil += dt / 0.12
            if self.veil >= 1.2:                 # one frame of pure black has been on the screen
                path, self.heading, self.veil = self.heading, None, 1.2
                self.open(path)
                return
        elif self.veil > 0:
            self.veil = max(self.veil - dt / 0.30, 0)
        self._heard()
        if self.playing:
            self.t += dt
        if self.sizes.step(dt, self.renderer and self.renderer.card):
            self.say("working out these letters", .3)

    def run(self):
        begin = last = checked = time.perf_counter()
        try:
            while not glfw.window_should_close(self.win):
                now = time.perf_counter()
                away = glfw.get_window_attrib(self.win, glfw.ICONIFIED)
                try:
                    glfw.poll_events()
                    now = time.perf_counter()
                    if now - checked > 0.25:
                        checked = now
                        self.reload()
                        if now - begin > 1.5 and self.t > 4:                  # it has been on for a while: prepare what may be asked next
                            self.sizes.start()
                    self.step(min(now - last, 0.1))
                    if away:
                        self.pace.forget()       # nothing is drawn, so nothing is late
                    else:
                        self._keep_up(now - last)
                except Exception as e:           # noqa: BLE001  nothing may take the window down
                    self._broke(e)
                last = now
                if away:
                    glfw.wait_events_timeout(0.2)
                    continue
                try:
                    self.paint(self.ctx.screen)
                except Mistake as e:
                    self.error, self.playing, self.halted = str(e), False, self.playing or self.halted
                    self.t = 0.0
                except Exception as e:           # noqa: BLE001  the same
                    self._broke(e)
                glfw.swap_buffers(self.win)
                early = .9 / RATE - (time.perf_counter() - now)               # a driver that does not wait for the screen
                if early > 0:
                    time.sleep(early)
        finally:
            self.close()

    def _broke(self, e):
        """Something went wrong that nobody thought of. Say so, write it down, and stay open."""
        self.error, self.playing, self.halted = explain(e), False, self.playing or self.halted
        text = "".join(traceback.format_exception(e))
        if text != self.wrote:                   # it may come back with every picture
            self.wrote = text
            try:
                note = self.path.resolve().parent / ".history" / "errors.txt"
                note.parent.mkdir(parents=True, exist_ok=True)
                with note.open("a", encoding="utf-8") as f:
                    f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {self.path.name} at {self.t:.2f} s\n{text}\n")
            except OSError:
                pass

    def close(self):
        self.ready = None                        # stops the background work
        self.sizes.close()
        gc.unfreeze()
        if self.picker and self.picker.poll() is None:
            self.picker.terminate()
        if self.painter and self.painter.poll() is None:
            self.painter.terminate()
            self.painter.wait()
        self.getting_ready.join()
        # Give everything back while this window's graphics context still exists.
        self.renderer = self.quad_vao = self.small_vao = self.glass_vao = self.quad = self.small = self.glass = None
        self.tex, self.soft, self.f_soft = {}, [], []
        gc.collect()
        self.ctx.release()
        glfw.destroy_window(self.win)
        glfw.terminate()
