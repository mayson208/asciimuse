"""Draws one frame on the graphics card. The order of the steps is explained in docs/DESIGN.md."""
import sys
from dataclasses import dataclass, field

import moderngl
import numpy as np
from PIL import Image

from ..script.thing import Mistake
from ..script.touch import Touch
from . import shaders as S
from .card import Card, Stack
from .letters import ALL, DRAW, RAMPS, atlas, digits

SHADOW_SIZE = 2048
BLOOM_STEPS = 6


@dataclass
class Item:
    """One shape to draw. `key` says when the shape is unchanged, so it is not sent again."""
    owner: object              # whose shape it is
    geo: object                 # Geo, or a function returning one, only called when needed
    key: object
    model: np.ndarray
    uniforms: dict
    shadow: bool = True
    again: bool = False         # the same shape as an item before it, somewhere else
    paint: str | None = None    # its own fragment program, see Thing.paint


@dataclass
class Frame:
    """Everything the renderer needs to know about one moment."""
    time: float
    vp: np.ndarray
    light: np.ndarray
    eye: tuple
    px: float                   # dots per world unit at distance 1, for a picture 1 dot tall
    items: list = field(default_factory=list)
    dots: list = field(default_factory=list)      # (Dots, model matrix)
    loose: list = field(default_factory=list)     # (Loose, model matrix)
    lit: dict = field(default_factory=dict)       # light, fog and wind values
    sky: dict | None = None
    finish: dict = field(default_factory=dict)    # style, ending, waves, flashes
    words: str | None = None


class Mesh:
    def __init__(self, ctx, progs):
        self.ctx, self.progs, self.key, self.count, self.room = ctx, progs, object(), 0, (0, 0)
        self.vbo = self.ibo = None
        self.vaos = []

    def load(self, geo):
        v, i = geo.packed().tobytes(), geo.idx.astype("u4").tobytes()
        self.count = len(geo.idx)
        if not self.count:
            return
        if len(v) > self.room[0] or len(i) > self.room[1]:
            self.free()
            self.room = (int(len(v) * 1.25) // 48 * 48 + 48, int(len(i) * 1.25) // 12 * 12 + 12)
            self.vbo = self.ctx.buffer(reserve=self.room[0], dynamic=True)
            self.ibo = self.ctx.buffer(reserve=self.room[1], dynamic=True)
            main, shadow = self.progs
            self.vaos = [self.ctx.vertex_array(main, self._layout(main), self.ibo),
                         self.ctx.vertex_array(shadow, [(self.vbo, "3f 36x", "in_pos")], self.ibo)]
        else:
            self.vbo.orphan()
            self.ibo.orphan()
        self.vbo.write(v)
        self.ibo.write(i)

    def _layout(self, prog):
        """The parts of a point this program reads. A graphics driver drops the ones it does not use."""
        names = ("in_pos", "in_nrm", "in_col", "in_fx")
        return [(self.vbo, " ".join("3f" if n in prog else "12x" for n in names), *(n for n in names if n in prog))]

    def free(self):
        for x in (*self.vaos, self.vbo, self.ibo):
            if x:
                x.release()
        self.vaos, self.vbo, self.ibo = [], None, None


class Renderer:
    def __init__(self, ctx=None, cols=180, rows=96, cell=(6, 12), detail=None, numbers=None):
        self.ctx = ctx or self._context()
        self.t_shadow, self.fixed_detail = None, detail
        self._programs()
        self._measure(cols, rows, cell, numbers)
        self.meshes = {}
        self.card = Card(self.ctx) if self.ctx.version_code >= 430 else None
        self.card_vao = self.card_buf = None
        self.dots_buf = self.ctx.buffer(reserve=28 * 4096, dynamic=True)
        self._dots_vao()
        self._loose_vao(4096)
        self.words_text, self.words_tex = None, None
        self.reset()

    @staticmethod
    def _context():
        """The graphics card without a window. 4.3 can also work out letters, 3.3 is the least. A Linux computer without a screen has EGL."""
        for more in ({}, {"backend": "egl"}) if sys.platform.startswith("linux") else ({},):
            for least in (430, 330):
                try:
                    return moderngl.create_standalone_context(require=least, **more)
                except Exception:                # noqa: BLE001, S112  each driver has its own way to say no
                    continue
        raise Mistake("The graphics driver of this computer is too old, or missing. Asciimuse needs OpenGL 3.3, better 4.3. "
                      "Usually a new driver from the maker of the graphics card (NVIDIA, AMD or Intel) solves it.")

    def resize(self, cols, rows, cell, numbers=None):
        """Other letters on the same renderer. Its programs and shapes stay, so this is much faster than a new one."""
        for x in (*self.f_cells, *self.f_level, *self.f_bloom, *self.f_trail, self.f_scene, self.f_dots, self.f_nd, self.f_aux,
                  self.f_img, self.f_let, self.f_out, self.depth, *(t for pair in self.t_cells for t in pair), *self.t_level,
                  *self.t_bloom, *self.t_trail, self.t_col, self.t_nd, self.t_aux, self.t_img, self.t_digits, self.t_let,
                  self.t_out, self.t_atlas, self.t_glyph):
            x.release()
        self._measure(cols, rows, cell, numbers)
        self.reset()

    def _measure(self, cols, rows, cell, numbers):
        # Very many letters need fewer dots each: the picture under them is already fine enough.
        self.detail = detail = self.fixed_detail or (1 if cols > 300 else 2)
        self.cols, self.rows, self.cell = cols, rows, cell
        self.size = cols * cell[0], rows * cell[1]
        self.sub = 4 * detail, 8 * detail
        # How many numbers fit across and down in the "code" look.
        self.numbers = numbers or (round(self.size[0] / 17.3), round(self.size[1] / 28.8))
        self.small = cols * self.sub[0], rows * self.sub[1]
        self._targets()

    @classmethod
    def of(cls, scene):
        """A renderer without a window, with the letters this scene asks for."""
        return cls(None, *scene.grid, scene.cell, numbers=scene.numbers)

    # --- setting up -------------------------------------------------------------------------
    def _programs(self):
        p = self.ctx.program
        self.p = {
            "mesh": p(vertex_shader=S.MESH_VS, fragment_shader=S.MESH_FS),
            "shadow": p(vertex_shader=S.SHADOW_VS, fragment_shader=S.SHADOW_FS),
            "dots": p(vertex_shader=S.DOTS_VS, geometry_shader=S.DOTS_GS, fragment_shader=S.DOTS_FS),
            "loose": p(vertex_shader=S.LOOSE_VS, fragment_shader=S.LOOSE_FS),
            "glyph": p(vertex_shader=S.GLYPH_VS, fragment_shader=S.GLYPH_FS)}
        for name in ("sky", "shade", "cell", "sign", "level", "code", "down", "up", "trail", "final"):
            self.p[name] = p(vertex_shader=S.FULL_VS, fragment_shader=getattr(S, name.upper() + "_FS"))
        self.full = {n: self.ctx.vertex_array(self.p[n], [])
                     for n in ("sky", "shade", "cell", "sign", "level", "code", "down", "up", "trail", "final", "glyph")}

    def _painter(self, source):
        if source is None:
            return self.p["mesh"]
        if source not in self.p:
            self.p[source] = self.ctx.program(vertex_shader=S.MESH_VS, fragment_shader=S.PAINT_HEAD + source)
        return self.p[source]

    def _tex(self, size, n=4, kind="f2", smooth=False, data=None):
        t = self.ctx.texture(size, n, data, dtype=kind)
        t.filter = (moderngl.LINEAR, moderngl.LINEAR) if smooth else (moderngl.NEAREST, moderngl.NEAREST)
        t.repeat_x = t.repeat_y = False
        return t

    def _targets(self):
        fbo = self.ctx.framebuffer
        if self.t_shadow is None:                                     # these do not depend on the letter size
            self.t_shadow = self.ctx.depth_texture((SHADOW_SIZE, SHADOW_SIZE))
            self.t_shadow.compare_func = "<="
            self.t_shadow.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self.t_shadow.repeat_x = self.t_shadow.repeat_y = False
            self.f_shadow = fbo(depth_attachment=self.t_shadow)
            big = atlas(32, 64)[0]                                   # for loose letters of any size
            self.t_big = self._tex((big.shape[1], big.shape[0]), 1, "f1", True)
            self.t_big.write(big.tobytes(), alignment=1)
            self.t_big.build_mipmaps()
        self.t_col, self.t_nd, self.t_aux = self._tex(self.small), self._tex(self.small), self._tex(self.small)
        self.depth = depth = self.ctx.depth_renderbuffer(self.small)
        self.f_scene = fbo([self.t_col, self.t_nd, self.t_aux], depth)
        self.f_dots = fbo([self.t_col], depth)
        self.f_nd, self.f_aux = fbo([self.t_nd]), fbo([self.t_aux])
        self.t_img = self._tex(self.small, smooth=True)
        self.f_img = fbo([self.t_img])
        grid = self.cols, self.rows
        self.t_cells = [(self._tex(grid, kind="f4"), self._tex(grid, kind="f4")) for _ in range(2)]
        self.f_cells = [fbo(list(t)) for t in self.t_cells]
        w, h = self.size
        self.t_level = [self._tex(self.numbers) for _ in range(2)]
        self.f_level = [fbo([t]) for t in self.t_level]
        strip = digits(round(w / self.numbers[0]), round(h / self.numbers[1]))
        self.t_digits = self._tex((strip.shape[1], strip.shape[0]), 1, "f1", True)
        self.t_digits.write(strip.tobytes(), alignment=1)
        self.t_let = self._tex(self.size, smooth=True)
        self.f_let = fbo([self.t_let])
        w, h = self.size
        self.t_bloom, self.f_bloom = [], []
        for _ in range(BLOOM_STEPS):
            w, h = max(w // 2, 2), max(h // 2, 2)
            t = self._tex((w, h), smooth=True)
            self.t_bloom.append(t)
            self.f_bloom.append(fbo([t]))
        half = self.t_bloom[0].size
        self.t_trail = [self._tex(half, smooth=True) for _ in range(2)]
        self.f_trail = [fbo([t]) for t in self.t_trail]
        self.t_out = self._tex(self.size, 3, "f1", smooth=True)
        self.f_out = fbo([self.t_out])
        strip, shapes = atlas(*self.cell)
        self.t_atlas = self._tex((strip.shape[1], strip.shape[0]), 1, "f1", True, None)
        self.t_atlas.write(strip.tobytes(), alignment=1)
        self.t_glyph = self._tex((8, len(ALL)), 4, "f4", data=shapes.astype("f4").tobytes())

    def _dots_vao(self):
        self.dots_vao = self.ctx.vertex_array(
            self.p["dots"], [(self.dots_buf, "3f 1f 3f", "in_pos", "in_size", "in_col")])

    def _loose_vao(self, many):
        self.loose_buf = self.ctx.buffer(reserve=44 * many, dynamic=True)
        self.loose_vao = self.ctx.vertex_array(
            self.p["loose"], [(self.loose_buf, "3f 3f 3f 2f/i", "in_at", "in_way", "in_col", "in_kind")])

    def reset(self):
        """Forget earlier frames, so a still does not depend on what was drawn before."""
        self.turn = 0
        for f in (*self.f_cells, *self.f_level, *self.f_trail):
            f.clear()

    def forget(self):
        """Drop every shape, for when a script is loaded again."""
        for m in self.meshes.values():
            m.free()
        self.meshes = {}
        if self.card:
            self.card.another()
        self.reset()

    def close(self):
        self.ctx.release()

    # --- helpers ----------------------------------------------------------------------------
    def put(self, prog, **values):
        for k, v in values.items():
            u = prog.get(k, None)
            if u is None:
                continue
            if isinstance(v, np.ndarray) and v.shape == (4, 4):
                u.write(v.T.astype("f4").tobytes())
            else:
                u.value = tuple(float(x) for x in v) if isinstance(v, np.ndarray) else v

    def bind(self, prog, **textures):
        for i, (k, t) in enumerate(textures.items()):
            t.use(i)
            if k in prog:
                prog[k].value = i

    def run(self, name, target, mode=moderngl.TRIANGLES, count=3, copies=1):
        target.use()
        self.full[name].render(mode, vertices=count, instances=copies)

    # --- drawing ----------------------------------------------------------------------------
    def draw(self, f: Frame):
        ctx = self.ctx
        ctx.disable(moderngl.BLEND | moderngl.CULL_FACE)
        ready = self._shapes(f)
        self._shadow(f, ready)
        self._scene(f, ready)
        self._dots(f)
        self._letters(f)
        self._finish(f)
        self.turn ^= 1

    def _shapes(self, f):
        ready, seen = [], set()
        for it in f.items:
            mesh = self.meshes.get(it.owner)
            if mesh is None:
                mesh = self.meshes[it.owner] = Mesh(self.ctx, (self._painter(it.paint), self.p["shadow"]))
            seen.add(it.owner)
            if not it.again and (it.key is None or it.key != mesh.key):
                geo = it.geo() if callable(it.geo) else it.geo
                if geo is None:
                    mesh.count = 0
                else:
                    mesh.load(geo)
                mesh.key = it.key
            if mesh.count:
                ready.append((it, mesh))
        for k in [k for k in self.meshes if k not in seen]:
            self.meshes.pop(k).free()
        return ready

    def _shadow(self, f, ready):
        self.f_shadow.use()
        self.f_shadow.clear(depth=1.0)
        self.ctx.enable(moderngl.DEPTH_TEST)
        p = self.p["shadow"]
        self.put(p, u_light=f.light)
        for it, mesh in ready:
            if it.shadow:
                self.put(p, u_model=it.model)
                mesh.vaos[1].render(vertices=mesh.count)

    def _scene(self, f, ready):
        self.f_scene.use()
        self.f_scene.clear(0, 0, 0, 1, depth=1.0)
        self.f_nd.clear(0, 0, 0, 1000)
        self.f_aux.clear(1, 0, 0, 1)
        self.f_scene.use()
        if f.sky:
            self.ctx.disable(moderngl.DEPTH_TEST)
            self.put(self.p["sky"], u_inv=np.linalg.inv(f.vp), u_eye=f.eye, u_time=f.time, **f.sky)
            self.run("sky", self.f_scene)
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.t_shadow.use(0)
        for p in {id(m.progs[0]): m.progs[0] for _, m in ready}.values():
            self.put(p, u_shadow=0, u_vp=f.vp, u_light=f.light, u_eye=f.eye, u_time=f.time, **f.lit)
        for it, mesh in ready:
            p = mesh.progs[0]
            self.put(p, u_model=it.model, **it.uniforms)
            mesh.vaos[0].render(vertices=mesh.count)

    def _dots(self, f):
        if not f.dots:
            return
        ctx, p = self.ctx, self.p["dots"]
        self.f_dots.use()
        self.f_dots.depth_mask = False
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
        self.put(p, u_vp=f.vp, u_px=f.px * self.small[1], u_res=self.small, u_least=0.8 * self.detail, **f.lit)
        for d, model in f.dots:
            data = d.packed()
            if not len(data):
                continue
            if data.nbytes > self.dots_buf.size:
                self.dots_vao.release()
                self.dots_buf.release()
                self.dots_buf = ctx.buffer(reserve=int(data.nbytes * 1.5) // 28 * 28, dynamic=True)
                self._dots_vao()
            self.dots_buf.orphan()
            self.dots_buf.write(data.tobytes())
            self.put(p, u_model=model, u_solid=float(d.solid), u_stretch=tuple(float(v) for v in d.stretch))
            self.dots_vao.render(moderngl.POINTS, vertices=len(data))
        self.f_dots.depth_mask = True
        ctx.disable(moderngl.BLEND)

    def _letters(self, f):
        ctx, st = self.ctx, f.finish
        ctx.disable(moderngl.DEPTH_TEST)
        p = self.p["shade"]
        self.bind(p, u_col=self.t_col, u_nd=self.t_nd, u_aux=self.t_aux)
        self.put(p, u_exposure=st["exposure"], u_ao=st["ao"], u_unit=f.px * self.small[1] * 0.12, u_ss=self.detail,
                 u_ink=st["ink"], u_sky=1.0 if f.sky else 0.0, u_neat=st["neat"], u_cell=self.sub)
        self.run("shade", self.f_img)

        # Waves arrive as screen places from -1 to 1, and sizes as parts of the width.
        waves = [(x * .5 + .5, y * .5 + .5, r, k) for x, y, r, k in st.get("waves", ())][:6]
        now, old = self.turn, self.turn ^ 1
        self.coded = bool(st["code"])
        if self.coded:
            self._code(f, st, waves, now, old)
            return
        self._words(f.words)
        if st["neat"]:
            self._signs(f, st, now, old)
        else:
            self._match(f, st, now, old)
        self._cards(f, st, waves, now)

    def _signs(self, f, st, now, old):
        """Big clear letters: a line where one part ends, else a letter as heavy as the light."""
        p = self.p["sign"]
        self.bind(p, u_img=self.t_img, u_nd=self.t_nd, u_aux=self.t_aux, u_paux=self.t_cells[old][1], u_words=self.words_tex)
        self.put(p, u_sub=self.sub, u_steps=10, u_nwords=self.words_tex.width, u_hold=0.12, u_line=1.0,
                 u_ramp=[ALL.index(c) for ramp in RAMPS.values() for row in ramp for c in row], u_draw=[ALL.index(c) for c in DRAW])
        self.run("sign", self.f_cells[now])

    def _match(self, f, st, now, old):
        """The letter whose shape looks most like that part of the picture."""
        p = self.p["cell"]
        self.bind(p, u_img=self.t_img, u_aux=self.t_aux, u_glyph=self.t_glyph, u_prev=self.t_cells[old][0],
                  u_words=self.words_tex)
        self.put(p, u_sub=self.sub, u_n=len(ALL), u_first=0, u_mode=1 if f.words else 0, u_cols=self.cols,
                 u_nwords=self.words_tex.width, u_hold=st["hold"], u_sharp=st["sharp"], u_floor=st["floor"],
                 u_gain=st["gain"], u_mixed=st["mixed"], u_ink=st["ink"])
        self.run("cell", self.f_cells[now])

    def rehearse(self, scene):
        """Go through the whole piece once without drawing. Otherwise the picture halts when a new part begins,
        because the graphics card needs a moment for each new program."""
        for _ in self.rehearsing(scene):
            pass

    def rehearsing(self, scene, known=None, found=None):
        """The same in small steps. Gives how far it is, 0 to 1. known: the only moments worth a look, from an earlier time.
        found: a list that gets those moments."""
        if not self.card:
            return
        try:
            times = np.arange(0, scene.seconds + .1, .1)
            for t in times[::len(times) // 5 + 1]:                           # what only a hand brings: a click, just now and a while ago, and wind
                self._prepare(scene, t, Touch((.1, .1), [(.3, 0, 0), (1.2, .1, .3), (5, -.3, 0)], [(.2, 0, 0, .1, 0)]))
            if known is not None:
                for i, t in enumerate(known):
                    self._prepare(scene, t)
                    yield (i + 1) / len(known)
                return
            count = 0
            for t in (*times[::len(times) // 4 + 1], None, *times):           # first a few looks: does this piece use the card at all?
                if t is None:
                    if not self.card.compiled:
                        return
                    continue
                before = self.card.compiled
                self._prepare(scene, t)
                if found is not None and self.card.compiled > before:
                    found.append(float(t))
                count += 1
                yield min(count / len(times), 1)
        except Exception:                        # noqa: BLE001  a mistake in the script is told when it is drawn
            return

    def _prepare(self, scene, t, pointer=None):
        for many, _ in scene.frame(float(t), self.size[0] / self.size[1], pointer).loose:
            if isinstance(many, Stack):
                self.card.prepare(many)

    def _cards(self, f, st, waves, now):
        ctx = self.ctx
        p = self.p["glyph"]
        self.f_let.use()
        self.f_let.clear(0, 0, 0, 0)
        ctx.enable(moderngl.BLEND)
        if st["ink"]:
            ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA, moderngl.ONE,
                              moderngl.ONE_MINUS_SRC_ALPHA)
        else:
            ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
        waves = [(x * self.cols, y * self.rows, r * self.cols, k) for x, y, r, k in waves]
        self.bind(p, u_cells=self.t_cells[now][0], u_caux=self.t_cells[now][1], u_atlas=self.t_atlas)
        self.put(p, u_grid=(self.cols, self.rows), u_time=f.time, u_end=st.get("end", 0.0), u_endkind=st.get("endkind", 0),
                 u_nw=len(waves), u_nglyph=float(len(ALL)), u_neat=st["neat"], u_fill=st["fill"], u_words=1.0 if f.words else 0.0,
                 u_ink=st["ink"], u_mono=st["mono"], u_lift=st["lift"], u_cellpx=self.cell)
        if waves:
            self.put(p, u_wave=waves + [(0, 0, 0, 0)] * (6 - len(waves)))
        self.run("glyph", self.f_let, moderngl.TRIANGLE_STRIP, 4, self.cols * self.rows)
        self._loose(f, st)
        ctx.disable(moderngl.BLEND)

    def _loose(self, f, st):
        """Letters that lie anywhere. Each is a small card with its own angle."""
        if not f.loose:
            return
        p = self.p["loose"]
        self.f_let.use()
        self.ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
        self.bind(p, u_atlas=self.t_big, u_nd=self.t_nd)
        self.put(p, u_vp=f.vp, u_px=f.px * self.size[1], u_res=self.size, u_nglyph=float(len(ALL)), u_eye=f.eye,
                 u_end=st.get("end", 0.0), u_least=min(self.size[0] / 400, self.cell[0]))
        for many, model in f.loose:
            if self.card and isinstance(many, Stack):
                buf, n = self.card.run(many)
                if buf is not self.card_buf:
                    if self.card_vao:
                        self.card_vao.release()
                    self.card_vao = self.ctx.vertex_array(p, [(buf, "3f 3f 3f 2f 4x/i", "in_at", "in_way", "in_col", "in_kind")])
                    self.card_buf = buf
                self.put(p, u_model=model)
                if n:
                    self.card_vao.render(moderngl.TRIANGLE_STRIP, vertices=4, instances=n)
                continue
            data = many.packed()
            if not len(data):
                continue
            if data.nbytes > self.loose_buf.size:
                self.loose_vao.release()
                self.loose_buf.release()
                self._loose_vao(int(len(data) * 1.5))
            self.loose_buf.orphan()
            self.loose_buf.write(data.tobytes())
            self.put(p, u_model=model)
            self.loose_vao.render(moderngl.TRIANGLE_STRIP, vertices=4, instances=len(data))

    def _code(self, f, st, waves, now, old):
        """The whole picture at full sharpness, with a number for the light in every place."""
        p = self.p["level"]
        self.bind(p, u_img=self.t_img, u_aux=self.t_aux, u_prev=self.t_level[old])
        self.put(p, u_grid=self.numbers)
        self.run("level", self.f_level[now])
        p = self.p["code"]
        self.bind(p, u_img=self.t_img, u_level=self.t_level[now], u_digits=self.t_digits)
        self.put(p, u_grid=self.numbers, u_res=self.size, u_time=f.time, u_grain=st["grain"], u_see=st["see"],
                 u_end=st.get("end", 0.0), u_bg=st["bg"], u_nw=len(waves))
        if waves:
            self.put(p, u_wave=waves + [(0, 0, 0, 0)] * (6 - len(waves)))
        self.run("code", self.f_let)

    def _words(self, text):
        text = text or " "
        if text != self.words_text:
            if self.words_tex:
                self.words_tex.release()
            n = np.array([max(ord(c) - 32, 0) if 32 <= ord(c) < 127 else 0 for c in text], "f4")
            self.words_tex = self._tex((len(n), 1), 1, "f4", data=n.tobytes())
            self.words_text = text

    def _finish(self, f):
        st = f.finish
        p, src = self.p["down"], self.t_let
        for i, (t, fb) in enumerate(zip(self.t_bloom, self.f_bloom, strict=True)):
            self.bind(p, u_t=src)
            self.put(p, u_px=(1 / src.width, 1 / src.height), u_cut=st["cut"] if i == 0 else 0.0)
            self.run("down", fb)
            src = t
        now, old = self.turn, self.turn ^ 1
        p = self.p["trail"]
        self.bind(p, u_now=self.t_bloom[0], u_old=self.t_trail[old])
        self.put(p, u_keep=st["keep"])
        self.run("trail", self.f_trail[now])
        # Back up again: each size is added on top of the next larger one.
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.ONE, moderngl.ONE
        p = self.p["up"]
        for i in range(BLOOM_STEPS - 1, 0, -1):
            t = self.t_bloom[i]
            self.bind(p, u_t=t)
            self.put(p, u_px=(1 / t.width, 1 / t.height), u_k=0.85)
            self.run("up", self.f_bloom[i - 1])
        self.ctx.disable(moderngl.BLEND)
        p = self.p["final"]
        self.bind(p, u_let=self.t_let, u_bloom=self.t_bloom[0], u_trail=self.t_trail[now])
        self.put(p, u_bg=st["bg"], u_glow=st["glow"], u_clear=st["neat"] * .20, u_trails=st["trails"], u_time=f.time, u_scan=st["scan"],
                 u_curve=st["curve"], u_ink=st["ink"], u_vig=st["vig"], u_glitch=st.get("glitch", 0.0),
                 u_flash=st.get("flash", 0.0), u_invert=st.get("invert", 0.0), u_res=self.size)
        self.run("final", self.f_out)

    def picture(self):
        """The finished frame as an array, top row first."""
        w, h = self.size
        return np.frombuffer(self.f_out.read(components=3, alignment=1), "u1").reshape(h, w, 3)[::-1].copy()

    def letters(self):
        """Which letter is in each place, top row first. Used by the tests."""
        if self.coded:
            w, h = self.numbers
            a = np.frombuffer(self.t_level[self.turn ^ 1].read(), "f2").reshape(h, w, 4)
        else:
            a = np.frombuffer(self.t_cells[self.turn ^ 1][0].read(), "f4").reshape(self.rows, self.cols, 4)
        return np.rint(a[::-1, :, 3].astype("f4")).astype(int)

    def lines(self):
        """Which places hold a letter that draws an edge. Only in the glow look."""
        a = np.frombuffer(self.t_cells[self.turn ^ 1][1].read(), "f4").reshape(self.rows, self.cols, 4)
        return a[::-1, :, 2] < -.5

    def drawn(self):
        """The picture before any letters, at the size of the finished frame. Used to check that letters keep it."""
        w, h = self.small
        a = np.frombuffer(self.t_img.read(), "f2").reshape(h, w, 4)[::-1, :, :3].astype("f4")
        a = Image.fromarray((np.clip(a, 0, 1) ** (1 / 2.2) * 255).astype("u1"))
        return np.asarray(a.resize(self.size, Image.Resampling.BOX))
