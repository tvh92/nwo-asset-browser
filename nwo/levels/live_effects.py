"""Drawing of what a running level makes (nwo.games.ps2.live): its water and other drawn effects, particles, point lights and
the objects its code creates, for the "Game vertex light" lighting.

Triangles and particles are blended as the console's ALPHA register says: colour = (A - B) x C + D of the source, the picture
drawn so far, or 0, with C the source's alpha, the picture's (1 here) or a fixed factor. Particles are sorted by depth and
turned to the camera at each draw. ``Effects`` holds one level's frames; until its loop is complete it shows the newest one.
Beside them it steps and draws the effects that are computed as the level is shown (``made``): objects with
``step(ticks, eye, forward)`` and ``frame(eye, forward)``, which gives a frame's arrays, with the camera in the games' axes.
One with ``first`` set is drawn between the scenery and the shrubs and objects (``draw(view, first=True)``), as the game has it:
their see-through texels write no depth, so a sea drawn after them would paint them over. One with ``fogged`` set gets the level's fog,
as the console mixes it in: into the source, before the blending; with a dict there it has that fog of its own. One with ``sees`` is told
the tangents of half the view's angles, across and up.
"""
from __future__ import annotations

import ctypes
import math

import numpy as np

from nwo.levels.vertex_lit import FOG, FOG_UNIFORMS, set_fog

SURFACES, PARTICLES, LIGHTS, OBJECTS = "effects", "particles", "point_lights", "mobys_spawned"   # the zones that switch them
ZONES = (SURFACES, PARTICLES, LIGHTS, OBJECTS)
SPAWNED = "#spawned"      # ends the path of a model drawn for the objects a level creates
FRAME_RATE = 30.0         # frames recorded a second of the game
TICK_RATE, MAX_TICKS = 60.0, 6   # steps a second of the effects that are computed, and the most made up for in one draw
MAX_LIGHTS = 8
CELL, ATLAS = 32, 16      # particle textures lie in one picture, ATLAS x ATLAS cells
SPRITE_HEIGHT = 1.0625    # a sprite is this much taller than wide
VERTEX = """
#version 120
varying vec2 vUV; varying vec2 vMask; varying vec4 vColour; varying float vDepth;
void main() {
    vUV = gl_MultiTexCoord0.xy; vMask = gl_MultiTexCoord0.zw; vColour = gl_Color; vDepth = -(gl_ModelViewMatrix * gl_Vertex).z;
    gl_Position = gl_ModelViewProjectionMatrix * gl_Vertex;
}
"""
FRAGMENT = """
#version 120
varying vec2 vUV; varying vec2 vMask; varying vec4 vColour; varying float vDepth;
uniform sampler2D uTex; uniform int uHasTex;
uniform vec4 uShares;     // the source's share: x + y * C; the picture's: z + w * C
uniform float uFixed;     // C, below 0 the source's alpha, or below -1 the alpha of the layer drawn before it, whose places are in vMask
uniform vec2 uKeep;       // x: the alpha that writes depth; y: 0 draw all, 1 only what writes it, 2 only the rest
""" + FOG + """
void main() {
    vec4 texel = uHasTex != 0 ? texture2D(uTex, vUV) : vec4(128.0 / 255.0, 128.0 / 255.0, 128.0 / 255.0, 1.0);
    vec4 colour = texel * vColour * (255.0 / 128.0);
    if (uKeep.y > 0.5 && (colour.a >= uKeep.x) != (uKeep.y < 1.5)) discard;
    float c = uFixed < -1.5 ? min(texture2D(uTex, vMask).a * vColour.a * (255.0 / 128.0), 255.0 / 128.0) : uFixed < 0.0 ? colour.a : uFixed;
    gl_FragColor = vec4(fogged(min(colour.rgb, vec3(1.0)), vDepth, false) * abs(uShares.x + uShares.y * c), clamp(uShares.z + uShares.w * c, 0.0, 1.0));
}
"""
PARTICLE_FRAGMENT = """
#version 120
varying vec2 vUV; varying vec4 vColour;
uniform sampler2D uTex;
void main() {   // a u from 2 on adds, a u below 0 has no texture
    float adds = step(1.5, vUV.x);
    vec4 texel = vUV.x < 0.0 ? vec4(128.0 / 255.0, 128.0 / 255.0, 128.0 / 255.0, 1.0) : texture2D(uTex, vec2(vUV.x - 2.0 * adds, vUV.y));
    vec4 colour = texel * vColour * (255.0 / 128.0);
    float a = clamp(colour.a, 0.0, 1.0);
    gl_FragColor = vec4(min(colour.rgb, vec3(1.0)) * a, 1.0 - a * (1.0 - adds));
}
"""
GL_COLOR_ARRAY, GL_ADD, GL_REVERSE_SUBTRACT, GL_ONE, GL_SRC_ALPHA, GL_REPEAT, GL_CLAMP_TO_EDGE = 0x8076, 0x8006, 0x800B, 1, 0x302, 0x2901, 0x812F
GL_DYNAMIC_DRAW = 0x88E8


def blend(register):
    """((source x + y C), (picture z + w C)) shares and C (below 0: the source's alpha) of an ALPHA value whose fixed factor
    starts at bit 8, and whether the source is taken away from the picture."""
    a, b, c, d = (register >> shift & 3 for shift in (0, 2, 4, 6))
    shares = [float(d == 0), float((a == 0) - (b == 0)), float(d == 1), float((a == 1) - (b == 1))]
    factor = -1.0 if c == 0 else 1.0 if c == 1 else (register >> 8 & 0xFF) / 128.0
    return tuple(shares), factor, shares[0] + shares[1] < 0


# -- particles -------------------------------------------------------------------------------------------

def atlas(pictures):
    """(pixels (H, W, 4), {particle texture index: (u, v, side) of its place}) of the particle textures of one cell or 2 x 2 cells."""
    side = CELL * ATLAS
    out, places, free = np.zeros((side, side, 4), np.uint8), {}, np.ones((ATLAS, ATLAS), bool)
    for cells in (2, 1):                                  # the large ones first, so that they find room
        spots = ((row, column) for row in range(0, ATLAS, cells) for column in range(0, ATLAS, cells) if free[row, column])
        for index, picture in sorted(pictures.items()):
            if picture.shape[:2] != (CELL * cells, CELL * cells) or (spot := next(spots, None)) is None:
                continue
            row, column = spot
            free[row:row + cells, column:column + cells] = False
            out[row * CELL:(row + cells) * CELL, column * CELL:(column + cells) * CELL] = picture
            places[index] = column / ATLAS, row / ATLAS, cells / ATLAS
    return out, places


def particle_quads(particles, places, eye, forward, right, up, pixel):
    """(positions (n, 4, 3), uvs (n, 4, 2), colours (n, 4, 4) bytes), far to near, of a frame's particles seen by a camera
    given in the same axes. ``pixel``: a screen pixel's size at depth 1, for the lines."""
    eye, forward, right, down = (np.asarray(v, np.float64) for v in (eye, forward, right, -np.asarray(up, np.float64)))
    kind, at = particles["kind"], particles["position"].astype(np.float64)
    with np.errstate(invalid="ignore"):   # a sprite's second end is its velocity or anything else
        end = particles["end"].astype(np.float64)
    long = kind >= 2
    middle = np.where((kind == 3)[:, None], (at + end) / 2, at)
    depth = (middle - eye) @ forward
    near, far = np.where(kind == 2, 0.0, particles["near"]), np.where(kind == 2, 500.0, particles["far"])
    fade = np.clip(np.minimum((far - depth) / 16.0, depth - near), 0.0, 1.0)
    known = np.isin(particles["texture"], list(places)) | (kind == 2)
    with np.errstate(invalid="ignore", over="ignore"):
        good = (fade > 0) & known & (~long | np.isfinite(end).all(axis=1))
        size = particles["size"].astype(np.float64)
        good &= long | np.isfinite(size) & (np.abs(size) < 1e4)
    rows = np.flatnonzero(good)
    if not len(rows):
        return None
    rows = rows[np.argsort(-depth[rows], kind="stable")]
    kind, at, end, z, size = kind[rows], at[rows], end[rows], depth[rows], size[rows]
    turn = particles["turn"][rows] * (2 * math.pi)
    cos, sin = np.cos(turn)[:, None], np.sin(turn)[:, None]
    corners = np.empty((len(rows), 4, 3))
    half = (size * z / (z + 0.5))[:, None]
    a = (cos * right + SPRITE_HEIGHT * sin * down) * half
    b = (-sin * right + SPRITE_HEIGHT * cos * down) * half
    # Flat ones lie in the ground's plane; the games' x and y are the viewer's z and x.
    x, y, flat = np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]), (kind == 1)[:, None]
    a = np.where(flat, (cos * x + sin * y) * size[:, None] / 2, a)
    b = np.where(flat, (-sin * x + cos * y) * size[:, None] / 2, b)
    for k, offset in enumerate((a, b, -b, -a)):
        corners[:, k] = at + offset
    long = np.flatnonzero(kind >= 2)
    if len(long):   # lines and ribbons: across the segment and the view
        across = np.cross(end[long] - at[long], middle[rows][long] - eye)
        length = np.linalg.norm(across, axis=1, keepdims=True)
        across = np.divide(across, length, out=np.zeros_like(across), where=length > 1e-12)
        line = kind[long] == 2
        with np.errstate(invalid="ignore", over="ignore"):
            one = np.where(line, z[long] * pixel / 2, particles["width"][rows][long])
            two = np.where(line, z[long] * pixel / 2, one * particles["width_end"][rows][long])
        for k, (place, width) in enumerate(((at, one), (at, -one), (end, two), (end, -two))):
            corners[long, k] = place[long] + across * np.nan_to_num(width, posinf=0, neginf=0)[:, None]
    colours = np.repeat(particles["colour"][rows][:, None].astype(np.float64), 4, axis=1)
    second = particles["colour_end"][rows][:, None].astype(np.float64)
    colours[long, 2:] = second[long]
    line = kind == 2
    colours[line, 2:, 3] = colours[line, :1, 3]   # a line's second colour has no alpha of its own
    colours[..., 3] *= fade[rows][:, None]
    inset = 0.5 / (CELL * ATLAS)
    cells = np.array([places.get(t, (0.0, 0.0, 1.0 / ATLAS)) for t in particles["texture"][rows].tolist()])
    uvs = cells[:, None, :2] + inset + np.array([[0, 0], [1, 0], [0, 1], [1, 1]]) * (cells[:, None, 2:] - 2 * inset)
    uvs[..., 0] += np.where(particles["blend"][rows] == 0x48, 2.0, 0.0)[:, None]
    uvs[line, :, 0] = -1.0
    return corners.astype(np.float32), uvs.astype(np.float32), np.rint(colours).astype(np.uint8)


def in_rows(frame):
    """The frame with its vertex arrays laid out as OpenGL reads them: picking an array's columns can leave them in columns."""
    return dict(frame, **{name: np.ascontiguousarray(frame[name], kind) for name, kind in (
        ("positions", np.float32), ("uvs", np.float32), ("colours", np.uint8))})


# -- one level's effects -----------------------------------------------------------------------------------

class Effects:
    """The frames of a level, and what of them is in the graphics memory."""

    def __init__(self):
        self.frames, self.looped, self.pictures, self.places, self.sheet = [], False, {}, {}, None
        self.names, self.sheet_name, self.buffers, self.at = {}, 0, {}, 0
        self.made, self.stepped = [], None    # the computed effects, and the level time they stand at
        self.computed = None     # this frame's, between its two draws
        self.objects = {}        # model path -> [per frame: the instances' (n, 16) rows]
        self.groups = {}         # model path -> what computes them, or None

    def add(self, message):
        kind = message[0]
        if kind == "particle_textures":
            self.sheet, self.places = atlas(message[1])
        elif kind == "made":
            self.made, self.stepped = message[1], None
            self.pictures.update(message[2])
        elif kind == "frame":
            self.pictures.update(message[2])
            self.frames = [in_rows(message[1])]
        elif kind == "done":
            self.pictures.update(message[3])
            self.frames, self.looped = [in_rows(f) for f in message[1]] or self.frames, bool(message[1])

    def frame(self, view):
        if not self.frames:
            return None
        self.at = int(view.game_time() * FRAME_RATE) % len(self.frames) if self.looped and len(self.frames) > 1 else 0
        return self.frames[self.at]

    def compute(self, view):
        """The frames of the computed effects that are shown, moved on to the level's time: ([with surfaces], [with particles])."""
        from nwo.levels.viewport import look_vectors
        if not self.made:
            return [], []
        now = view.game_time()
        ticks = 0 if self.stepped is None else round((now - self.stepped) * TICK_RATE)
        if self.stepped is None or not 0 <= ticks <= MAX_TICKS:   # the first draw, a slow one, or a clock that was set
            ticks, self.stepped = min(max(ticks, 0), MAX_TICKS), now
        else:
            self.stepped += ticks / TICK_RATE
        game = lambda v: np.array([-v[1], v[0], v[2]], np.float64)
        eye, forward = game(view._eye), game(look_vectors(view._yaw, view._pitch)[0])
        surfaces, particles = [], []
        for effect in self.made:
            if hidden(view, getattr(effect, "zone", None)):   # it goes with the objects of a zone of its own
                continue
            weather = getattr(effect, "weather", False)
            if hasattr(effect, "level_time"):   # what the placed characters move by
                effect.level_time = now
            if hasattr(effect, "sees"):
                effect.sees = view_tangents(view)
            if hasattr(effect, "emitters"):
                effect.clock = round(self.stepped * TICK_RATE) - ticks
            if hasattr(effect, "hidden"):
                effect.hidden = left_out(view, effect)
            if hasattr(effect, "lights"):   # it lights the level and draws nothing
                effect.step(ticks, eye, forward)
            elif not hidden(view, PARTICLES if weather else SURFACES):
                effect.step(ticks, eye, forward)
                (particles if weather else surfaces).append(dict(in_rows(effect.frame(eye, forward)), first=getattr(effect, "first", False),
                                                                   fogged=getattr(effect, "fogged", False)))
        return surfaces, particles

    def set_objects(self, view, path, rows, group=None):
        """``rows``: per frame the matrices of the instances of model ``path``, their fourth number the row of their light, their
        eighth their alpha and their twelfth 1 for one that adds to the picture. ``group``: gives them at any time instead, by
        ``rows(seconds, eye)``."""
        self.groups[path] = group
        self.objects[path] = [np.ascontiguousarray(r, np.float32).reshape(-1, 16) for r in rows]

    def refresh(self, view):
        """Put the frame's objects in their models' instance buffers. Before the frame's draws and picking."""
        ext = view._ext
        shown = view.show_actors and not hidden(view, OBJECTS)
        if any(self.groups.values()):    # one time for all, since some hang on others
            now, eye = view.game_time(), np.array([-view._eye[1], view._eye[0], view._eye[2]], np.float64)
        for path, frames in self.objects.items():
            model = view._models.get(path)
            if model is None:
                continue
            if path not in self.buffers:
                model["fades"] = True
                name = ctypes.c_uint(0)
                ext["glGenBuffers"](1, ctypes.byref(name))
                ext["glBindBuffer"](view.GL_ARRAY_BUFFER, name.value)
                most = max(map(len, frames), default=0)
                ext["glBufferData"](view.GL_ARRAY_BUFFER, max(1, most) * 64, None, GL_DYNAMIC_DRAW)
                self.buffers[path] = name.value
                model["groups"] = [(name.value, most, False, ())]   # freed with the model
                model["groups_for"], model["groups_version"] = view.zone_state(model), -name.value
                view._draw_list = None
            rows = frames[self.at % len(frames)] if shown and frames else ()
            group = self.groups[path]
            if len(rows) and (hidden(view, getattr(group, "zone", None)) or left_out(view, group).intersection(getattr(group, "owners", ()))):
                rows = ()
            if len(rows) and self.groups[path] is not None:
                rows = np.ascontiguousarray(self.groups[path].rows(now, eye))
            view._cull_counts[self.buffers[path]] = len(rows)
            if len(rows):
                ext["glBindBuffer"](view.GL_ARRAY_BUFFER, self.buffers[path])
                ext["glBufferSubData"](view.GL_ARRAY_BUFFER, 0, rows.nbytes, rows.ctypes.data)
        ext["glBindBuffer"](view.GL_ARRAY_BUFFER, 0)

    def lights(self, view):
        """Those of the frame and of the computed effects: of more than the games have, those whose reach is nearest the camera."""
        if hidden(view, LIGHTS):
            return []
        frame = self.frame(view)
        found = list(frame["lights"]) if frame else []
        for effect in self.made:
            if hasattr(effect, "lights"):
                found += effect.lights()
        if len(found) > MAX_LIGHTS:
            x, y, z = view._eye
            eye = x, z, -y
            found.sort(key=lambda light: math.dist(light[0], eye) - light[1])
        return found[:MAX_LIGHTS]

    # -- drawing ---------------------------------------------------------------------------------------------

    def split(self):
        """Whether some of the surfaces are drawn before the shrubs and objects."""
        return any(getattr(effect, "first", False) for effect in self.made)

    def draw(self, view, first=False):
        """``first``: only what comes before the shrubs and objects; the call without it then draws the rest."""
        from nwo.levels.vertex_lit import _program
        frame = None if first else self.frame(view)
        if first:
            self.computed = self.compute(view)
            surfaces, particles = [shown for shown in self.computed[0] if shown["first"]], []
        elif self.computed is not None:
            (surfaces, particles), self.computed = self.computed, None
            surfaces = [shown for shown in surfaces if not shown["first"]]
        else:
            surfaces, particles = self.compute(view)
        if frame is not None:
            surfaces += [frame] if frame["runs"] and not hidden(view, SURFACES) else []
            particles += [frame] if frame["particles"] is not None and not hidden(view, PARTICLES) else []
        if not surfaces and not particles:
            return
        gl, sh = view._gl, view._shading
        view._ext["glBindVertexArray"](0)
        for target in (view.GL_ARRAY_BUFFER, view.GL_ELEMENT_ARRAY_BUFFER):
            view._ext["glBindBuffer"](target, 0)
        gl.glIsEnabled.restype, gl.glIsEnabled.argtypes = ctypes.c_ubyte, [ctypes.c_uint]
        gl.glColorPointer.argtypes = [ctypes.c_int, ctypes.c_uint, ctypes.c_int, ctypes.c_void_p]
        gl.glDrawArrays.argtypes = [ctypes.c_uint, ctypes.c_int, ctypes.c_int]
        gl.glBlendFunc.argtypes, gl.glDepthMask.argtypes = [ctypes.c_uint, ctypes.c_uint], [ctypes.c_ubyte]
        gl.glDepthFunc.argtypes = [ctypes.c_uint]
        culled = bool(gl.glIsEnabled(view.GL_CULL_FACE))
        gl.glPolygonMode(view.GL_FRONT_AND_BACK, view.GL_FILL)
        gl.glDisable(view.GL_CULL_FACE)
        gl.glEnable(view.GL_BLEND)
        gl.glBlendFunc(GL_ONE, GL_SRC_ALPHA)
        gl.glDepthFunc(0x0203)   # GL_LEQUAL
        arrays = (view.GL_VERTEX_ARRAY, view.GL_TEXTURE_COORD_ARRAY, GL_COLOR_ARRAY)
        sh.glActiveTexture(view.GL_TEXTURE0)
        for name in arrays:
            gl.glEnableClientState(name)
        try:
            if surfaces:
                program, u = _program(view, "level_effects", VERTEX, FRAGMENT, {},
                                      ("uTex", "uHasTex", "uShares", "uFixed", "uKeep", *FOG_UNIFORMS))
                for shown in surfaces:
                    self._surfaces(view, shown, program, u)
            if particles and self.sheet is not None:
                program, u = _program(view, "level_particles", VERTEX, PARTICLE_FRAGMENT, {}, ("uTex",))
                parts = [shown["particles"] for shown in particles]
                self._particles(view, {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}, program, u)   # sorted together
        finally:
            for name in arrays:
                gl.glDisableClientState(name)
            self._equation(view, GL_ADD)
            gl.glBindTexture(view.GL_TEXTURE_2D, 0)
            gl.glDisable(view.GL_BLEND)
            gl.glDepthMask(1)
            gl.glDepthFunc(0x0201)   # GL_LESS, the default
            if culled:
                gl.glEnable(view.GL_CULL_FACE)
            sh.glUseProgram(0)

    @staticmethod
    def _equation(view, mode):
        call = view.__dict__.get("_blend_equation")
        if call is None:
            view._gl.wglGetProcAddress.restype = ctypes.c_void_p
            call = view._blend_equation = ctypes.WINFUNCTYPE(None, ctypes.c_uint)(view._gl.wglGetProcAddress(b"glBlendEquation"))
        call(mode)

    @staticmethod
    def _arrays(view, positions, uvs, colours):
        pointer = lambda a: a.ctypes.data_as(ctypes.c_void_p)
        view._gl.glVertexPointer(3, view.GL_FLOAT, 0, pointer(positions))
        view._gl.glTexCoordPointer(uvs.shape[-1], view.GL_FLOAT, 0, pointer(uvs))
        view._gl.glColorPointer(4, view.GL_UNSIGNED_BYTE, 0, pointer(colours))

    def _picture(self, view, key):
        if key not in self.names:
            from nwo.levels.vertex_lit import _pixels
            picture = self.pictures[key]
            name = self.names[key] = _pixels(view, picture.shape[1], picture.shape[0], picture.tobytes())
            if name:
                self._sampler(view, name, {view.GL_TEXTURE_MIN_FILTER: view.GL_LINEAR, view.GL_TEXTURE_MAG_FILTER: view.GL_LINEAR})
        return self.names[key]

    @staticmethod
    def _sampler(view, name, values):
        view._gl.glBindTexture(view.GL_TEXTURE_2D, name)
        for parameter, value in values.items():
            view._gl.glTexParameteri(view.GL_TEXTURE_2D, parameter, value)

    def _surfaces(self, view, frame, program, u):
        gl, sh = view._gl, view._shading
        sh.glUseProgram(program)
        sh.glUniform1i(u["uTex"], 0)
        set_fog(view, u, frame.get("fogged", False))
        self._arrays(view, frame["positions"], frame["uvs"], frame["colours"])
        bound, state, layered = None, None, frame["uvs"].shape[1] == 4
        for key, register, clamp, keep, first, count in frame["runs"]:
            if (key, clamp) != bound:
                bound = key, clamp
                name = self._picture(view, key) if key else 0
                self._sampler(view, name, {view.GL_TEXTURE_WRAP_S: GL_CLAMP_TO_EDGE if clamp[0] else GL_REPEAT,
                                           view.GL_TEXTURE_WRAP_T: GL_CLAMP_TO_EDGE if clamp[1] else GL_REPEAT} if name else {})
                sh.glUniform1i(u["uHasTex"], 1 if name else 0)
            if register != state:
                state = register
                shares, factor, away = blend(register)
                if layered and register >> 4 & 3 == 1:
                    factor = -2.0
                sh.glUniform4f(u["uShares"], *shares)
                sh.glUniform1f(u["uFixed"], factor)
                self._equation(view, GL_REVERSE_SUBTRACT if away else GL_ADD)
            for part in (1, 2):   # what writes depth, then the rest
                gl.glDepthMask(1 if part == 1 else 0)
                sh.glUniform2f(u["uKeep"], keep / 128.0, float(part))
                gl.glDrawArrays(view.GL_TRIANGLES, first, count)

    def _particles(self, view, particles, program, u):
        from nwo.levels.vertex_lit import _pixels
        from nwo.levels.viewport import FOV_DEGREES, look_vectors
        native = lambda v: (v[0], v[2], -v[1])   # the presentation basis undone
        height = view.frame_size()[1]
        found = particle_quads(particles, self.places, native(view._eye), *map(native, look_vectors(view._yaw, view._pitch)),
                               pixel=2 * math.tan(math.radians(FOV_DEGREES) / 2) / height)
        if found is None:
            return
        gl, sh = view._gl, view._shading
        if not self.sheet_name:
            self.sheet_name = _pixels(view, self.sheet.shape[1], self.sheet.shape[0], self.sheet.tobytes())
            self._sampler(view, self.sheet_name, {view.GL_TEXTURE_MIN_FILTER: view.GL_LINEAR, view.GL_TEXTURE_MAG_FILTER: view.GL_LINEAR})
        positions, uvs, colours = found
        base = np.arange(len(positions), dtype=np.uint32)[:, None] * 4
        tris = (base + np.array([[0, 1, 2, 1, 3, 2]], np.uint32)).ravel()
        sh.glUseProgram(program)
        sh.glUniform1i(u["uTex"], 0)
        self._equation(view, GL_ADD)
        gl.glDepthMask(0)
        gl.glBindTexture(view.GL_TEXTURE_2D, self.sheet_name)
        self._arrays(view, positions, uvs, colours)
        gl.glDrawElements(view.GL_TRIANGLES, tris.size, view.GL_UNSIGNED_INT, tris.ctypes.data_as(ctypes.c_void_p))

    def release(self, view):
        """Free the textures; the objects' buffers go with their models."""
        from nwo.levels.vertex_lit import delete_textures
        delete_textures(view, [*self.names.values(), self.sheet_name])
        self.names, self.sheet_name = {}, 0


def view_tangents(view):
    """The tangents of half the view's angles, across and up, from the projection it draws with."""
    matrix = (ctypes.c_float * 16)()
    view._gl.glGetFloatv(0x0BA7, matrix)   # GL_PROJECTION_MATRIX
    return 1 / (matrix[0] or 1.0), 1 / (matrix[5] or 1.0)


def left_out(view, effect):
    """The classes whose objects do not show now, and so nothing that is theirs. ``effect.belongs``: {class: the zone of its objects}; what
    has a zone of its own goes with that one."""
    belongs = getattr(effect, "belongs", {})
    if not view.show_actors:
        return frozenset(belongs)
    zones = set() if getattr(effect, "zone", None) else {zone for zone in set(belongs.values()) if hidden(view, zone)}
    return frozenset(number for number, zone in belongs.items() if zone in zones)


def hidden(view, zone):
    return any(name.rsplit("/", 1)[-1] == zone for name in view._hidden_zones)
