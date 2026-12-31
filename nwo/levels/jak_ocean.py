"""Drawing of the sea of a Jak and Daxter level (``nwo.games.jak.ocean``) with the "Game vertex light".

The world's ``sea`` is a ``nwo.games.jak.ocean.Sea``. As in the game its opaque part comes first, before the level, and the waves around the
camera last, over what lies under them and without depth. The picture on the surface is computed anew for every frame, since it mirrors
with the camera and moves with the waves.

The game draws a surface in passes: the picture in fog, then the shine added, by the alpha that the picture left in the frame. Here one
draw adds them. A map has no sea under the land of any level; where that is another one than is shown, the sea goes on (``Sea.fill``, ``Sea.edge``),
which is this viewer's choice. The environment picture of the shine is looked up by the direction from the camera: across the view, and toward it.
"""
from __future__ import annotations

from contextlib import contextmanager
import ctypes
import time

import numpy as np

from nwo.games.jak import ocean
from nwo.levels.vertex_lit import FOG, FOG_UNIFORMS, GL_COLOR_ARRAY, GL_REPEAT, _pixels, _program, delete_textures, set_fog

ZONE = "sea"
PICTURE_SECONDS = 0.03       # that a picture on the surface is kept while the clock runs, about two frames of the game
SHINE_REACH = 192.0          # metres to a block of 8 x 8 cells, nearer than which it shines
GL_LINEAR_MIPMAP_LINEAR, GL_GENERATE_MIPMAP = 0x2703, 0x8191
VERTEX = """
#version 120
varying vec2 vUV; varying vec4 vColour; varying vec4 vView;
void main() {
    vUV = gl_MultiTexCoord0.xy; vColour = gl_Color; vView = gl_ModelViewMatrix * gl_Vertex;
    gl_Position = gl_ProjectionMatrix * vView;
    gl_Position.z = min(gl_Position.z, gl_Position.w);   // the horizon is not cut off by the far plane
}
"""
FRAGMENT = """
#version 120
varying vec2 vUV; varying vec4 vColour; varying vec4 vView;   // vView.w goes to 0 at the horizon
uniform sampler2D uTex; uniform sampler2D uShineTex;
uniform vec4 uShine;         // its colour; w: whether there is one
""" + FOG + """
void main() {
    vec4 texel = texture2D(uTex, vUV);
    vec3 colour = fogged(min(texel.rgb * vColour.rgb, vec3(1.0)), -vView.z / max(vView.w, 1e-6), false);
    if (uShine.w > 0.0) {
        vec3 way = normalize(vView.xyz);
        colour += min(texture2D(uShineTex, vec2(0.5) - 0.5 * way.xz).rgb * uShine.rgb, vec3(1.0)) * texel.a;
    }
    gl_FragColor = vec4(colour * vColour.a, vColour.a);
}
"""
UNIFORMS = ("uTex", "uShineTex", "uShine", *FOG_UNIFORMS)


def native_eye(view):
    """The camera's place in the game's axes, metres."""
    x, y, z = view._eye
    return np.array((x, z, -y), np.float64)


def zone_shown(view, zone):
    return not any(name.rsplit("/", 1)[-1] == zone for name in view._hidden_zones)


def replace_pixels(view, data):
    """Fill the bound texture, whose size it has, with RGBA8 ``data``."""
    gl, data = view._gl, np.ascontiguousarray(data)
    gl.glPixelStorei(view.GL_UNPACK_ALIGNMENT, 1)
    gl.glTexSubImage2D.argtypes = [ctypes.c_uint] + [ctypes.c_int] * 5 + [ctypes.c_uint] * 2 + [ctypes.c_void_p]
    gl.glTexSubImage2D(view.GL_TEXTURE_2D, 0, 0, 0, data.shape[1], data.shape[0], 0x1908, view.GL_UNSIGNED_BYTE, data.ctypes.data)


@contextmanager
def client_arrays(view, normals=False):
    """The state for drawing both sides of shapes in this program's memory: (array -> pointer, the type of their triangles)."""
    gl, sh, pointer = view._gl, view._shading, lambda a: ctypes.c_void_p(a.__array_interface__["data"][0])      # the caller keeps the array
    view._ext["glBindVertexArray"](0)
    for target in (view.GL_ARRAY_BUFFER, view.GL_ELEMENT_ARRAY_BUFFER):
        view._ext["glBindBuffer"](target, 0)
    gl.glIsEnabled.restype, gl.glIsEnabled.argtypes = ctypes.c_ubyte, [ctypes.c_uint]
    gl.glColorPointer.argtypes = [ctypes.c_int, ctypes.c_uint, ctypes.c_int, ctypes.c_void_p]
    gl.glBlendFunc.argtypes, gl.glDepthMask.argtypes = [ctypes.c_uint, ctypes.c_uint], [ctypes.c_ubyte]
    culled = bool(gl.glIsEnabled(view.GL_CULL_FACE))
    gl.glPolygonMode(view.GL_FRONT_AND_BACK, view.GL_FILL)
    gl.glDisable(view.GL_CULL_FACE)
    states = (view.GL_VERTEX_ARRAY, view.GL_TEXTURE_COORD_ARRAY, GL_COLOR_ARRAY) + (view.GL_NORMAL_ARRAY,) * normals
    for state in states:
        gl.glEnableClientState(state)
    try:
        yield pointer, view.GL_UNSIGNED_INT
    finally:
        for state in states:
            gl.glDisableClientState(state)
        for unit in (1, 0):
            sh.glActiveTexture(view.GL_TEXTURE0 + unit)
            gl.glBindTexture(view.GL_TEXTURE_2D, 0)
        gl.glDepthMask(1)
        gl.glDisable(view.GL_BLEND)
        if culled:
            gl.glEnable(view.GL_CULL_FACE)
        sh.glUseProgram(0)


class Drawn:
    """What of a sea is in the graphics memory, and this frame's shapes."""

    def __init__(self, view, sea):
        self.sea, self.shown, self.grids, self.near, self.painted = sea, None, {}, None, 0.0
        blank = np.zeros((ocean.PICTURE, ocean.PICTURE, 4), np.uint8)
        self.picture = _pixels(view, ocean.PICTURE, ocean.PICTURE, blank.tobytes())
        height, width = sea.over.shape[:2]
        self.shine = _pixels(view, width, height, np.ascontiguousarray(sea.over).tobytes())
        gl = view._gl
        for name, values in ((self.picture, ((view.GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR), (view.GL_TEXTURE_MAG_FILTER, view.GL_LINEAR),
                                             (view.GL_TEXTURE_WRAP_S, GL_REPEAT), (view.GL_TEXTURE_WRAP_T, GL_REPEAT), (GL_GENERATE_MIPMAP, 1))),
                             (self.shine, ((view.GL_TEXTURE_MIN_FILTER, view.GL_LINEAR), (view.GL_TEXTURE_MAG_FILTER, view.GL_LINEAR)))):
            gl.glBindTexture(view.GL_TEXTURE_2D, name)
            for parameter, value in values:
                gl.glTexParameteri(view.GL_TEXTURE_2D, parameter, value)
        gl.glBindTexture(view.GL_TEXTURE_2D, 0)

    def release(self, view):
        delete_textures(view, [self.picture, self.shine])

    def grid(self, found, level):
        """The corners of the flat parts and the horizon: (positions (n, 4), st, colours), the horizon's triangles."""
        key = id(found), level
        if key not in self.grids:
            places, st, colours = ocean.flat_grid(found)
            around, around_st, tris = ocean.horizon(found, level)
            positions = np.concatenate([np.stack([places[:, 0], np.full(len(places), level), places[:, 1], np.ones(len(places))], 1), around])
            colours = np.concatenate([colours, np.tile(found.far / 128, (len(around), 1))])
            self.grids[key] = ([np.ascontiguousarray(a, np.float32) for a in (
                positions, np.concatenate([st, around_st]), np.hstack([colours, np.ones((len(colours), 1))]))], tris + len(places))
        return self.grids[key]

    def update(self, view):
        """This frame's picture and shapes."""
        from nwo.levels.viewport import look_vectors
        eye, (x, y, z) = native_eye(view), look_vectors(view._yaw, view._pitch)[0]
        forward = x, z, -y
        found, level, flat, near, edge = self.sea.shown(eye)
        heights = self.sea.heights(view.game_time())
        gl = view._gl
        now = time.perf_counter()
        if not view.clock_runs() or now - self.painted >= PICTURE_SECONDS:
            self.painted = now
            gl.glBindTexture(view.GL_TEXTURE_2D, self.picture)
            replace_pixels(view, self.sea.picture(heights, forward))
        shining = np.repeat(np.repeat(ocean.block_distances(found, eye) < SHINE_REACH, ocean.CELLS // 6 * ocean.FINE, 0),
                            ocean.CELLS // 6 * ocean.FINE, 1)
        close = np.repeat(np.repeat(ocean.close_cells(found, eye, level), ocean.FINE, 0), ocean.FINE, 1)
        state = (id(found), level, flat.tobytes(), (shining | close).tobytes())
        if self.shown is None or self.shown[0] != state:
            arrays, around = self.grid(found, level)
            plain = np.concatenate([ocean.flat_tris(flat & ~(shining | close)), around])
            self.shown = state, arrays, [(np.ascontiguousarray(tris, np.uint32), shine) for tris, shine in (
                (plain, False), (ocean.flat_tris(flat & (shining | close)), True))]
        shape = ocean.near_tiles(found, near, eye, level, heights, edge)
        self.near = shape and ([np.ascontiguousarray(a, np.float32) for a in (
            np.hstack([shape["positions"], np.ones((len(shape["positions"]), 1))]), shape["st"], shape["colours"])],
            [(np.ascontiguousarray(shape["tris"], np.uint32), True)])


def sea_of(view):
    """The world's sea when it is shown."""
    sea = (view.world or {}).get("sea")
    return None if sea is None or not zone_shown(view, ZONE) else sea


def draw(view, near=False):
    """The sea's opaque part, or with ``near`` the waves around the camera, which take their shape from the call before."""
    sea = sea_of(view)
    if sea is None:
        return
    record = view.world.get("sea_drawn")
    if record is not None and record.sea is not sea:
        record.release(view)
        record = None
    if record is None:
        record = view.world["sea_drawn"] = Drawn(view, sea)
    if not near:
        record.update(view)
    arrays, runs = (record.near or (None, ())) if near else record.shown[1:]
    if not runs:
        return
    gl, sh = view._gl, view._shading
    program, u = _program(view, "jak_ocean", VERTEX, FRAGMENT, {}, UNIFORMS)
    with client_arrays(view) as (pointer, uint):
        sh.glUseProgram(program)
        sh.glUniform1i(u["uTex"], 0)
        sh.glUniform1i(u["uShineTex"], 1)
        set_fog(view, u)
        for unit, name in ((1, record.shine), (0, record.picture)):
            sh.glActiveTexture(view.GL_TEXTURE0 + unit)
            gl.glBindTexture(view.GL_TEXTURE_2D, name)
        if near:
            gl.glEnable(view.GL_BLEND)
            gl.glBlendFunc(view.GL_ONE, view.GL_ONE_MINUS_SRC_ALPHA)
            gl.glDepthMask(0)
        gl.glVertexPointer(4, view.GL_FLOAT, 0, pointer(arrays[0]))
        gl.glTexCoordPointer(2, view.GL_FLOAT, 0, pointer(arrays[1]))
        gl.glColorPointer(4, view.GL_FLOAT, 0, pointer(arrays[2]))
        for tris, shine in runs:
            if len(tris):
                sh.glUniform4f(u["uShine"], *sea.shine, 1.0 if shine else 0.0)
                gl.glDrawElements(view.GL_TRIANGLES, tris.size, uint, pointer(tris))


def release(view, world):
    """Free the textures of a world's sea; the context is current."""
    record = (world or {}).pop("sea_drawn", None)
    if record:
        record.release(view)
