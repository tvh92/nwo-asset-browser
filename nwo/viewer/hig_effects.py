"""Blending, sphere mapping and glow of the High Impact Games materials (Size Matters, Secret Agent Clank on PSP), for the model view and
the level viewer.

A material's ``hig_effect`` (``nwo.games.hig.hooks.effect``) holds what its file says; the rules below are read from the games'
programs: ``MATERIAL_Activate``, ``ALPHASORT_Render`` and ``RENDEREFFECT_Bloom`` of the PS2 executable of Size Matters, and the PSP
module's display list builder and bloom, which have no names.

- Alpha is the texel's times the vertex's. Blending is on for every material, in display space, and all but the sorted triangles
  write depth. The games draw materials with an alpha test first, then those without one, then the sorted triangles from far to near.
  Here the texels that hide what is behind them come first, for all materials, and the rest is drawn from far to near within each of
  the three groups. The games order objects by the parts of the level instead, which is not decoded.
- PS2: a draw leaves its alpha in the frame, and a glowing material sets the top bit of it as well. The bloom copies the pixels of
  0x82 and up (``ps2_copy``) to 256 x 208 (the frame is 512 x 416), halves and blurs that three times, adds the three to the copy
  and the copy to the frame. PSP: a glowing material writes 0xFF into the frame's stencil and any other 0, and the copy is the
  colour times that: 64 x 64 pixels, five steps of blur, added once. Secret Agent Clank has a bloom of its own on PSP, which is not
  decoded; it is drawn with these numbers. Levels without a bloom: ``nwo.games.hig.scene.glows``.
  The buffers here have the games' size against the picture's height. The games blur a buffer in place, so a tap can read what an
  earlier one wrote; here a pass reads the buffer as it was, which is an approximation.
"""
from __future__ import annotations

import ctypes

import numpy as np

SOLID = 0.996         # alpha from here on hides what is behind it
PSP_LEAST = 8 / 255   # the PSP's alpha test on materials that have the open one
PS2_LINES, PSP_LINES = 208, 64
PS2_ACROSS, PSP_ACROSS = 256 * 3 / 4, 64 * 272 / 480   # buffer pixels across a square picture
PS2_BLUR = 0x2A / 0x80
PS2_ADD, PS2_OUT = 0x30 / 0x80, 0x7D / 0x80   # the last: the buffer's alpha is 0xFF, times the vertices' 0x3F
PSP_STEPS = [(i, (5 - i) * 18 / 255) for i in range(1, 5)]
COLOUR_ATTRIBUTE = 10   # shading.RCRA_COLOUR_ATTRIBUTE: the payload's vertex colours, 128 a whole



def ps2_frame_alpha(texel, vertex):
    """The byte a glowing material leaves in the frame's alpha, from a texture file's alpha byte and a vertex's (0x80 a whole)."""
    texel = 0x80 if texel >= 0xFE else texel >> 1      # TEXMGR_LoadTextureFromMemory
    return texel * (vertex * 0xFC // 0xFF) >> 7 | 0x80   # the colour of a glowing draw, the texture unit, FBA


def ps2_copy(colour, alpha):
    """What the bloom copies of a frame's colour byte: nothing below 0x80 after the vertices' 0x7F, else that much brighter."""
    alpha = alpha * 0x7F >> 7
    return min(255, (colour * 0x7F >> 7) * alpha >> 7) if alpha >= 0x80 else 0


# The rule of one pixel. In: the lit colour, and the alpha of texel and vertex. Out: the colour times its alpha, and the glow mask:
# the frame's alpha on PS2 (``ps2_frame_alpha``) and the stencil on PSP, 0 for what does not glow.
RULE = """
uniform int uBlend;        // 0 alpha, 1 added, 2 subtracted
uniform int uSolid;        // 1: only what hides the picture behind it, 0: only the rest
uniform float uLeast;      // the alpha test
uniform int uCut;          // the PSP draws a material tested at one half without blending
uniform int uCover;        // a target whose alpha is kept: what is added counts as cover
uniform int uGlow;         // 0 no, 1 PS2, 2 PSP
float glowMask(float texel, float vertex) {
    if (uGlow != 1) return uGlow == 0 ? 0.0 : 1.0;
    texel = floor(texel * 255.0 + 0.5);
    texel = texel >= 254.0 ? 128.0 : floor(texel / 2.0);
    return (128.0 + floor(texel * floor(vertex * 128.0 * 252.0 / 255.0 + 0.001) / 128.0)) / 255.0;
}
void effectOutput(vec3 colour, float texel, float vertex) {
    float alpha = clamp(texel * vertex, 0.0, 1.0);
    if (alpha < max(uLeast, 0.002)) discard;
    if (uCut != 0) alpha = 1.0;
    bool solid = uBlend == 0 && alpha >= 0.996;
    if (solid != (uSolid != 0)) discard;
    vec3 lit = colour * alpha;
    gl_FragData[0] = vec4(lit, uBlend == 0 ? alpha : uCover != 0 ? max(lit.r, max(lit.g, lit.b)) : 0.0);
    gl_FragData[1] = vec4(uBlend == 2 ? 1.0 : glowMask(texel, min(vertex, 1.0)), 0.0, 0.0, 1.0);
}
"""
RULE_UNIFORMS = ("uBlend", "uSolid", "uLeast", "uCut", "uCover", "uGlow", "uSphere")
QUAD_VERTEX = """
#version 120
varying vec2 vUV;
void main() { vUV = gl_Vertex.xy * 0.5 + 0.5; gl_Position = vec4(gl_Vertex.xy, 0.0, 1.0); }
"""
# uSize: one pixel of the target; uStep: the distance of a blur tap.
QUADS = {
    # the marked pixels, averaged over the smaller buffer's pixel (``ps2_copy``)
    # behind a model alone stands the viewport's own colour (uBack), which must not glow: the frame's alpha says how much is covered
    "mark": ("uA uB uSize uBack uStencil", "vec3 s = vec3(0.0); for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) { vec2 at = vUV +"
             " (vec2(float(x), float(y)) - 1.5) * 0.25 * uSize; vec4 c = texture2D(uA, at);"
             " vec3 k = max(c.rgb - uBack * (1.0 - c.a), vec3(0.0)); float m = texture2D(uB, at).r;"
             " if (uStencil != 0) { s += k * m; continue; } m = floor(floor(m * 255.0 + 0.5) * 127.0 / 128.0);"
             " if (m >= 128.0) s += min(floor(floor(floor(k * 255.0 + 0.5) * 127.0 / 128.0) * m / 128.0), 255.0) / 255.0; }"
             " gl_FragColor = vec4(s / 16.0, 1.0);"),
    "cover": ("uA", "gl_FragColor = vec4(texture2D(uA, vUV).r < 1.0 ? 1.0 : 0.0);"),
    "half": ("uA", "gl_FragColor = texture2D(uA, vUV) * 0.5;"),
    "blur": ("uA uStep uGain", "gl_FragColor = texture2D(uA, vUV) + uGain * (texture2D(uA, vUV - uStep) + texture2D(uA, vUV + uStep)"
             " + texture2D(uA, vUV - 2.0 * uStep) + texture2D(uA, vUV + 2.0 * uStep));"),
    # two draws of the buffer over itself, moved one way and then the other, each at uGain
    "over": ("uA uStep uGain", "vec4 c = texture2D(uA, vUV); gl_FragColor = mix(mix(c, texture2D(uA, vUV + uStep), uGain),"
             " mix(texture2D(uA, vUV - uStep), c, uGain), uGain);"),
    "sum": ("uA uB uC uD uGain", "gl_FragColor = texture2D(uA, vUV) + uGain * (texture2D(uB, vUV) + texture2D(uC, vUV) + texture2D(uD, vUV));"),
    "show": ("uA uB uC uGain uCover", "vec4 c = texture2D(uA, vUV); vec3 g = texture2D(uB, vUV).rgb * uGain;"
             " if (uCover != 0) { c.a = max(c.a, max(g.r, max(g.g, g.b))); c.rgb = (c.rgb + g) / max(c.a, 0.001); } else c.rgb += g;"
             " gl_FragColor = c; gl_FragDepth = texture2D(uC, vUV).r;"),
}
_TYPES = dict(uA="sampler2D", uB="sampler2D", uC="sampler2D", uD="sampler2D", uSize="vec2", uStep="vec2", uBack="vec3", uGain="float", uCover="int",
              uStencil="int")
GL_FUNC_ADD, GL_FUNC_REVERSE_SUBTRACT, GL_ALWAYS, GL_LESS = 0x8006, 0x800B, 0x0207, 0x0201


def quad_fragment(name):
    names, body = QUADS[name]
    return "\n#version 120\nvarying vec2 vUV;\n" + "".join(f"uniform {_TYPES[n]} {n};\n" for n in names.split()) + f"void main() {{ {body} }}\n"


def linked(view, key, vertex, fragment, attributes, names):
    sh = view._shading
    if key not in sh.programs:
        sh.programs[key] = sh._link(vertex, fragment, attributes, names)
    return sh.programs[key]


def functions(view):
    """The framebuffer entry points (``ModelViewport._hdr_functions``) with draw buffers and blend equations, or None."""
    found = view.__dict__.get("_glow_fns")
    if found is None:
        found = dict(view._hdr_functions() or {})
        for name, arguments in (("glDrawBuffers", (ctypes.c_int, ctypes.c_void_p)), ("glBlendEquation", (ctypes.c_uint,))):
            address = view._gl.wglGetProcAddress(name.encode())
            if not found or not address or address in (1, 2, 3, ctypes.c_void_p(-1).value):
                found = {}
                break
            found[name] = ctypes.WINFUNCTYPE(None, *arguments)(address)
        view._glow_fns = found
    return found or None


# -- the frame with its glow mask ----------------------------------------------------------------------------

class Frame:
    """The viewport's picture so far, copied to textures with a glow mask beside it; ``finish`` adds the glow and puts the
    picture back. The GL objects stay with the viewport until its size changes."""

    def __init__(self, view, psp, background=None):
        """``background``: the colour around a model that stands alone."""
        self.view, self.psp, self.fns, self.background = view, psp, functions(view), background
        gl = view._gl
        gl.glGetIntegerv.argtypes = [ctypes.c_uint, ctypes.c_void_p]
        port, before = (ctypes.c_int * 4)(), ctypes.c_int(0)
        gl.glGetIntegerv(0x0BA2, port)
        gl.glGetIntegerv(view.GL_FRAMEBUFFER_BINDING, ctypes.byref(before))
        self.port, self.before, self.size = tuple(port), before.value, (max(1, port[2]), max(1, port[3]))
        aspect = self.size[0] / self.size[1]
        self.small = (max(8, round(PSP_ACROSS * aspect)), PSP_LINES) if psp else (max(8, round(PS2_ACROSS * aspect)), PS2_LINES)
        kept = view.__dict__.get("_glow_frame")
        if kept is None or kept["key"] != (self.size, psp):
            release(view)
            kept = view._glow_frame = self._create()
        self.kept = kept
        gl.glCopyTexSubImage2D.argtypes = [ctypes.c_uint] + [ctypes.c_int] * 7
        gl.glReadBuffer.argtypes = [ctypes.c_uint]
        if not self.before:
            gl.glReadBuffer(0x0405)   # GL_BACK
        view._shading.glActiveTexture(view.GL_TEXTURE0)
        for name in ("colour", "depth"):
            gl.glBindTexture(view.GL_TEXTURE_2D, kept[name][0])
            gl.glCopyTexSubImage2D(view.GL_TEXTURE_2D, 0, 0, 0, 0, 0, *self.size)
        gl.glBindTexture(view.GL_TEXTURE_2D, 0)
        clear = getattr(view, "_gl_direct", getattr(gl, "_gl", gl)).glClearColor
        self.fns["glBindFramebuffer"](view.GL_FRAMEBUFFER, kept["mask"][1])
        clear(0.0, 0.0, 0.0, 0.0)
        gl.glClear(view.GL_COLOR_BUFFER_BIT)
        if background:
            gl.glDisable(view.GL_DEPTH_TEST)
            gl.glVertex2f.argtypes = [ctypes.c_float] * 2
            gl.glColorMask.argtypes = [ctypes.c_ubyte] * 4
            gl.glColorMask(0, 0, 0, 1)
            self._quad("cover", "colour", ("depth",))
            gl.glColorMask(1, 1, 1, 1)
            gl.glEnable(view.GL_DEPTH_TEST)
            gl.glViewport(*self.port)
        self.fns["glBindFramebuffer"](view.GL_FRAMEBUFFER, kept["frame"])

    def _create(self):
        view, (w, h) = self.view, self.size
        out = dict(key=(self.size, self.psp), made=[], frames=[], depth=(self._texture(w, h, 0x81A6, 0x1902, 0x1405, False), 0))
        out["made"].append(out["depth"][0])
        def image(name, size):
            texture = self._texture(*size, 0x8058, 0x1908, 0x1401)
            out[name] = (texture, self._frame([(0x8CE0, texture)], out), size)
            out["made"].append(texture)
        image("colour", self.size)
        image("mask", self.size)
        small = self.small
        for name in ("a0", "b0") if self.psp else ("a0", "b0", "a1", "b1", "a2", "b2", "a3", "b3"):
            step = int(name[1])
            image(name, (max(1, small[0] >> step), max(1, small[1] >> step)))
        out["frame"] = self._frame([(0x8CE0, out["colour"][0]), (0x8CE1, out["mask"][0]), (0x8D00, out["depth"][0])], out)
        self.fns["glDrawBuffers"](2, (ctypes.c_uint * 2)(0x8CE0, 0x8CE1))
        self.fns["glBindFramebuffer"](view.GL_FRAMEBUFFER, self.before)
        return out

    def _texture(self, w, h, internal, layout, kind, smooth=True):
        view, gl, name = self.view, self.view._gl, ctypes.c_uint(0)
        gl.glGenTextures(1, ctypes.byref(name))
        view._shading.glActiveTexture(view.GL_TEXTURE0)
        gl.glBindTexture(view.GL_TEXTURE_2D, name.value)
        kept = view.GL_LINEAR if smooth else 0x2600
        for parameter, value in ((view.GL_TEXTURE_MIN_FILTER, kept), (view.GL_TEXTURE_MAG_FILTER, kept),
                                 (view.GL_TEXTURE_WRAP_S, 0x812F), (view.GL_TEXTURE_WRAP_T, 0x812F)):
            gl.glTexParameteri(view.GL_TEXTURE_2D, parameter, value)
        gl.glTexImage2D(view.GL_TEXTURE_2D, 0, internal, w, h, 0, layout, kind, None)
        gl.glBindTexture(view.GL_TEXTURE_2D, 0)
        return name.value

    def _frame(self, images, out):
        view, name = self.view, ctypes.c_uint(0)
        self.fns["glGenFramebuffers"](1, ctypes.byref(name))
        out["frames"].append(name.value)
        self.fns["glBindFramebuffer"](view.GL_FRAMEBUFFER, name.value)
        for place, texture in images:
            self.fns["glFramebufferTexture2D"](view.GL_FRAMEBUFFER, place, view.GL_TEXTURE_2D, texture, 0)
        if self.fns["glCheckFramebufferStatus"](view.GL_FRAMEBUFFER) != view.GL_FRAMEBUFFER_COMPLETE:
            raise ValueError("the driver refuses the glow's framebuffer")
        return name.value

    def _quad(self, name, target, textures, **values):
        """Run one full-screen program into an image of the frame (None: the viewport's own framebuffer)."""
        view, gl, sh = self.view, self.view._gl, self.view._shading
        names = QUADS[name][0].split()
        program, u = linked(view, "effect_quad_" + name, QUAD_VERTEX, quad_fragment(name), {}, tuple(names))
        if target is None:
            self.fns["glBindFramebuffer"](view.GL_FRAMEBUFFER, self.before)
            gl.glViewport(*self.port)
        else:
            self.fns["glBindFramebuffer"](view.GL_FRAMEBUFFER, self.kept[target][1])
            gl.glViewport(0, 0, *self.kept[target][2])
        sh.glUseProgram(program)
        for unit, (uniform, texture) in enumerate(zip(("uA", "uB", "uC", "uD"), textures)):
            sh.glActiveTexture(view.GL_TEXTURE0 + unit)
            gl.glBindTexture(view.GL_TEXTURE_2D, self.kept[texture][0])
            sh.glUniform1i(u[uniform], unit)
        for uniform, value in values.items():
            if isinstance(value, tuple):
                (sh.glUniform2f if len(value) == 2 else sh.glUniform3f)(u[uniform], *value)
            else:
                (sh.glUniform1i if _TYPES[uniform] == "int" else sh.glUniform1f)(u[uniform], value)
        gl.glBegin(0x0007)   # GL_QUADS
        for x, y in ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)):
            gl.glVertex2f(x, y)
        gl.glEnd()

    def _glow(self):
        """Fill "a0" with what the bloom adds; the share of it to add."""
        def steps(size):
            return (1 / size[0], 0.0), (0.0, 1 / size[1])
        across, down = steps(self.small)
        self._quad("mark", "a0", ("colour", "mask"), uSize=(across[0], down[1]), uBack=self.background or (0.0, 0.0, 0.0),
                   uStencil=int(self.psp))
        if self.psp:
            source, other = "a0", "b0"
            for step in (across, down):
                for i, share in PSP_STEPS:
                    self._quad("over", other, (source,), uStep=(step[0] * i, step[1] * i), uGain=share)
                    source, other = other, source
            return source, 1.0
        for i in (1, 2, 3):
            a, b = f"a{i}", f"b{i}"
            across, down = steps(self.kept[a][2])
            self._quad("half", a, (f"a{i - 1}",))
            self._quad("blur", b, (a,), uStep=across, uGain=PS2_BLUR)
            self._quad("blur", a, (b,), uStep=down, uGain=PS2_BLUR)
        self._quad("sum", "b0", ("a0", "a1", "a2", "a3"), uGain=PS2_ADD)
        return "b0", PS2_OUT

    def finish(self, glow=True):
        view, gl, sh = self.view, self.view._gl, self.view._shading
        gl.glVertex2f.argtypes = [ctypes.c_float] * 2
        gl.glDepthMask.argtypes, gl.glDepthFunc.argtypes = [ctypes.c_ubyte], [ctypes.c_uint]
        gl.glDisable(view.GL_BLEND)
        gl.glDisable(view.GL_CULL_FACE)
        gl.glPolygonMode(view.GL_FRONT_AND_BACK, view.GL_FILL)
        gl.glDisable(view.GL_DEPTH_TEST)
        source, share = self._glow() if glow else ("a0", 0.0)
        gl.glEnable(view.GL_DEPTH_TEST)
        gl.glDepthMask(1)
        gl.glDepthFunc(GL_ALWAYS)
        self._quad("show", None, ("colour", source, "depth"), uGain=share, uCover=int(bool(getattr(view, "transparent", False))))
        gl.glDepthFunc(GL_LESS)
        for unit in (3, 2, 1, 0):
            sh.glActiveTexture(view.GL_TEXTURE0 + unit)
            gl.glBindTexture(view.GL_TEXTURE_2D, 0)


def release(view):
    kept = view.__dict__.pop("_glow_frame", None)
    if kept:
        fns = functions(view)
        view._gl.glDeleteTextures(len(kept["made"]), (ctypes.c_uint * len(kept["made"]))(*kept["made"]))
        fns["glDeleteFramebuffers"](len(kept["frames"]), (ctypes.c_uint * len(kept["frames"]))(*kept["frames"]))


# -- one material ---------------------------------------------------------------------------------------------

def set_rule(view, u, effect, solid, cover=False):
    sh = view._shading
    sh.glUniform1i(u["uBlend"], effect["blend"])
    sh.glUniform1i(u["uSolid"], int(solid))
    sh.glUniform1i(u["uCover"], int(cover))
    test = effect["test"]
    sh.glUniform1f(u["uLeast"], 0.5 if test == 1 else PSP_LEAST + 1e-4 if effect["psp"] and test == 0 else 0.0)
    sh.glUniform1i(u["uCut"], int(effect["psp"] and test == 1))
    sh.glUniform1f(u["uSphere"], effect["sphere"] / 255)
    sh.glUniform1i(u["uGlow"], 0 if not effect["glow"] else 2 if effect["psp"] else 1)


def set_blend(view, blend, cover=False, straight=False):
    """The blend state of one of the modes 0 alpha, 1 added, 2 subtracted, for every level and sky drawn with stored light too
    (``nwo.levels.vertex_lit``). The shader gives the colour times its alpha, and no alpha for the last two; ``straight``: it gives
    both as they are. False where the driver cannot subtract: leave the draw out."""
    fns, one, less = functions(view), view.GL_ONE, view.GL_ONE_MINUS_SRC_ALPHA
    subtracted, source = blend == 2, view.GL_SRC_ALPHA if straight else one
    colour = one if subtracted or (cover or straight) and blend else less
    if fns is None:
        view._gl.glBlendFunc(source, colour)
        return not subtracted
    fns["glBlendEquation"](GL_FUNC_REVERSE_SUBTRACT if subtracted else GL_FUNC_ADD)
    fns["glBlendFuncSeparate"](source, colour, source, colour if subtracted or straight else less)
    return True


def end_blend(view):
    if functions(view):
        functions(view)["glBlendEquation"](GL_FUNC_ADD)
    view._gl.glDepthMask(1)
    view._gl.glDisable(view.GL_BLEND)


def view_axis(view):
    """(4,) numbers that give a point's depth in the current model view: ``point @ axis[:3] + axis[3]``, larger farther off."""
    found = (ctypes.c_float * 16)()
    view._gl.glGetFloatv.argtypes = [ctypes.c_uint, ctypes.c_void_p]
    view._gl.glGetFloatv(view.GL_MODELVIEW_MATRIX, found)
    return -np.array(found, np.float64).reshape(4, 4)[:, 2]


def far_first(centres, axis):
    return np.argsort(-(centres @ axis[:3]), kind="stable")


# -- the model view ---------------------------------------------------------------------------------------------

def model_sources():
    """(vertex, fragment) of the model view's own program with the pixel rule at its end: lit as the other materials are, or the
    texel alone for unlit ones, times the vertex colour."""
    from nwo.viewer.shading import FRAGMENT, VERTEX
    vertex = _swap(VERTEX, "void main() {", "attribute vec4 aEffectColour; varying vec4 vEffectColour;\n"
                                            "void main() {\n    vEffectColour = aEffectColour * (255.0 / 128.0);")
    fragment = _swap(FRAGMENT, "void sceneOutput(vec4 color){", """
varying vec4 vEffectColour;
uniform int uUnlit; uniform float uSphere;
""" + RULE + """
vec2 effectUV() { return uSphere > 0.0 ? 0.5 + 0.5 * normalize(vNrm).xy : vUV; }
void materialOutput(vec3 lit) {
    vec4 texel = uHasC ? texture2D(uTexC, effectUV()) : vec4(uColor, 1.0);
    vec3 colour = min((uUnlit != 0 ? texel.rgb : lit) * vEffectColour.rgb, vec3(1.0));
    effectOutput(colour, uSphere > 0.0 ? uSphere : texel.a, uSphere > 0.0 ? 1.0 : vEffectColour.a);
}
void sceneOutput(vec4 color){""")
    fragment = _swap(fragment, "gl_FragColor=color;", "materialOutput(color.rgb);")
    return vertex, _swap(fragment, "vec2 materialUV=vUV;", "vec2 materialUV=effectUV();")


def _swap(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"the shading program has {text.count(old)} times {old!r}")
    return text.replace(old, new)


def model_program(view):
    from nwo.viewer import shading as s
    attributes = dict(s.ATTRIBUTES, aRockAlpha=s.ROCK_ALPHA_ATTRIBUTE, aGroundBlend=s.GROUND_BLEND_ATTRIBUTE,
                      aStaticPackedVector=s.STATIC_VECTOR_ATTRIBUTE, aTangent=s.TANGENT_ATTRIBUTE, aUV1=s.UV1_ATTRIBUTE,
                      aEffectColour=COLOUR_ATTRIBUTE)
    if "effect_model" not in view._shading.programs:
        linked(view, "effect_model", *model_sources(), attributes, (*s.OPAQUE_UNIFORMS, *RULE_UNIFORMS, "uUnlit"))
    return view._shading.programs["effect_model"]


def draw_model(view, index_array, batches, skin, level):
    """Draw a model's effect materials over its plain ones. ``batches``: (slot, first triangle, count) of those with an effect."""
    from nwo.viewer import shading as s
    gl, sh, entries = view._gl, view._shading, view._gl_textures or {}
    effects = {b[0]: entries[b[0]]["hig_effect"] for b in batches}
    cover = bool(getattr(view, "transparent", False))
    glows = (view._payload or {}).get("glow", True) and any(e["glow"] for e in effects.values())
    from nwo.app.theme import gl_color
    background = tuple(getattr(gl, "_clear", None) or gl_color("viewport"))[:3]
    frame = Frame(view, next(iter(effects.values()))["psp"], background) if (glows or cover) and functions(view) else None
    program, u = model_program(view)
    sh.glUseProgram(program)
    view._apply_lighting(u)
    sh.glUniform1i(u["uSkin"], int(skin))
    sh.glUniform1i(u["uBoneTex"], s.BONE_TEXTURE_UNIT)
    sh.glUniform1f(u["uBoneWidth"], float(4 * (view._bone_count or 1)))
    sh.glUniform1i(u["uMode"], level)
    sh.glUniform3f(u["uColor"], 0.72, 0.74, 0.78)
    for unit, name in ((0, "uTexC"), (1, "uTexG"), (2, "uTexN"), (s.PICK_TEXTURE_UNIT, "uTexP"), (s.TINT_MASK_TEXTURE_UNIT, "uTexH"),
                       (s.ARCH_SEQUENCE_TEXTURE_UNIT, "uTexSequence"), (s.BNG_DETAIL_TEXTURE_UNIT, "uTexBngDetail"),
                       (s.VEHICLE_PALETTE_TEXTURE_UNIT, "uTexVehicleP2"), (s.TINT_DETAIL_TEXTURE_UNIT, "uTexTintDetail")):
        sh.glUniform1i(u[name], unit)
    gl.glBlendFunc.argtypes, gl.glDepthMask.argtypes = [ctypes.c_uint, ctypes.c_uint], [ctypes.c_ubyte]
    axis = view_axis(view)
    points = np.asarray(view._mesh[0], np.float64)
    faces = np.asarray(view._mesh[1], np.uint32)

    def centres(batch):
        return points[faces[batch[1]:batch[1] + batch[2]]].mean(axis=1)
    depth = {batch: centres(batch).mean(axis=0) @ axis[:3] for batch in batches}
    try:
        for solid in (True, False):
            for batch in sorted(batches, key=lambda b: (effects[b[0]]["stage"], -depth[b])):
                slot, first, count = batch
                effect = effects[slot]
                if solid and effect["blend"] or not solid and not effect["soft"]:
                    continue
                view._apply_material(u, entries[slot], level)
                set_rule(view, u, effect, solid, cover)
                sh.glUniform1i(u["uUnlit"], int(effect["unlit"] and level == 2))
                if solid:
                    gl.glDisable(view.GL_BLEND)
                    gl.glDepthMask(1)
                else:
                    gl.glEnable(view.GL_BLEND)
                    if not set_blend(view, effect["blend"], cover):
                        continue
                    gl.glDepthMask(0 if effect["sorted"] else 1)
                if effect["sorted"] and not solid:
                    order = np.ascontiguousarray(faces[first:first + count][far_first(centres(batch), axis)])
                    buffers = view._buffers()
                    if buffers:
                        buffers["glBindBuffer"](view.GL_ELEMENT_ARRAY_BUFFER, 0)
                    gl.glDrawElements(view.GL_TRIANGLES, order.size, view.GL_UNSIGNED_INT, order.ctypes.data_as(ctypes.c_void_p))
                else:
                    view._draw_range(index_array, first, count)
    finally:
        end_blend(view)
    if frame:
        frame.finish(glows)


# -- the level viewer ---------------------------------------------------------------------------------------------

LEVEL_FRAGMENT = """
#version 130
in vec2 vUV; in vec4 vColour; in float vDepth; flat in vec2 vFade; in vec3 vNormal;
uniform sampler2D uTex; uniform int uHasTex; uniform float uSphere;
FOG
""" + RULE + """
void main() {
    vec4 texel = uHasTex != 0 ? texture(uTex, uSphere > 0.0 ? 0.5 + 0.5 * normalize(vNormal).xy : vUV) : vec4(1.0);
    vec3 colour = fogged(min(texel.rgb * vColour.rgb, vec3(1.0)), vDepth, false);
    effectOutput(colour, uSphere > 0.0 ? uSphere : texel.a, (uSphere > 0.0 ? 1.0 : min(vColour.a, 1.0)) * vFade.x);
}
"""
PLAIN = dict(blend=0, test=0, stage=1, sorted=False, soft=False, unlit=False, glow=False, sphere=0, psp=False)


def level_fragment():
    from nwo.levels.vertex_lit import FOG
    return _swap(LEVEL_FRAGMENT, "FOG\n", FOG)


def level_vertex():
    from nwo.levels.vertex_lit import VERTEX
    text = _swap(VERTEX, "out vec2 vUV;", "out vec2 vUV; out vec3 vNormal;")
    # ``normal`` is the moved one (nwo.levels.level_motion)
    return _swap(text, "    vUV = gl_MultiTexCoord0.xy + uSlide;", "    vUV = gl_MultiTexCoord0.xy + uSlide;\n    vNormal ="
                 " mat3(gl_ModelViewMatrix) * (normal.x * aInst0.xyz + normal.y * aInst1.xyz + normal.z * aInst2.xyz);")


def level_shape(geometry):
    """What a model's geometry keeps on this side for the order of its triangles: (positions, triangles)."""
    return (np.frombuffer(geometry["positions"], np.float32).reshape(-1, 3), np.frombuffer(geometry["indices"], np.uint32).reshape(-1, 3))


def _effect_of(view, key):
    return (view._materials.get(key[0]) or {}).get("hig_effect") or PLAIN


def _placed(view, model, groups):
    """The visible instances of a model's groups: (n, 4, 4) rows."""
    found = []
    for group in groups:
        rows = np.frombuffer(model["instance_rows"][group[0]], np.float32).reshape(-1, 16)
        mask = view._cull_masks.get(group[0])
        found.append(rows if mask is None or len(mask) != len(rows) else rows[mask])
    return np.concatenate(found).reshape(-1, 4, 4)


def _later(view, axis):
    """[(stage, -depth, item, effect, instance rows, track)] of what is see-through, added or subtracted, in drawing order; the
    track is where a moving object is now, or None. A clip's pose is taken as its first frame."""
    from nwo.levels.level_motion import moment, track_matrix
    out = []
    for item in view._draw_list:
        key, model, (first, count), groups = item
        effect = _effect_of(view, key)
        if not effect["soft"] or model.get("rows") is None or model.get("effect_shape") is None:
            continue
        points, faces = model["effect_shape"]
        middles = model.setdefault("effect_middles", {})
        if first not in middles:
            middles[first] = points[faces[first:first + count].reshape(-1)].mean(axis=0)
        rows = _placed(view, model, groups)
        if not len(rows):
            continue
        moving = (model.get("motion") or {}).get("tracks")   # asking for the time keeps the clock running
        tracks = [track_matrix(model["motion"], int(row[0, 3] + 0.5), *moment(view)) if moving else None for row in rows]
        at = np.array([middles[first] if t is None else t[:, :3] @ middles[first] + t[:, 3] for t in tracks])
        far = (np.einsum("ni,nij->nj", at, rows[:, :3, :3]) + rows[:, 3, :3]) @ axis[:3]
        out += [(effect["stage"], -d, item, effect, row, track) for d, row, track in zip(far.tolist(), rows, tracks)]
    return sorted(out, key=lambda row: row[:2])


def _own_vao(view, model):
    """A vertex array object without instance attributes: those are set for each draw. ``_delete_vaos`` frees it with the others."""
    vaos = model.setdefault("vaos", {})
    if "effects" not in vaos:
        gl, ext, name = view._gl, view._ext, ctypes.c_uint(0)
        ext["glGenVertexArrays"](1, ctypes.byref(name))
        vaos["effects"] = name.value
        ext["glBindVertexArray"](name.value)
        for state in (view.GL_VERTEX_ARRAY, view.GL_NORMAL_ARRAY, view.GL_TEXTURE_COORD_ARRAY):
            gl.glEnableClientState(state)
        for buffer, point in (("vbo", lambda: gl.glVertexPointer(3, view.GL_FLOAT, 0, None)), ("nbo", lambda: gl.glNormalPointer(view.GL_FLOAT, 0, None)),
                              ("tbo", lambda: gl.glTexCoordPointer(2, view.GL_FLOAT, 0, None))):
            ext["glBindBuffer"](view.GL_ARRAY_BUFFER, model[buffer])
            point()
    return vaos["effects"]


def draw_level(view):
    """``levels.vertex_lit.draw_level`` for a level of these games."""
    from nwo.levels import level_motion, vertex_lit
    from nwo.viewer.shading import INSTANCE_ATTRIBUTES
    gl, sh, ext = view._gl, view._shading, view._ext
    rows_at = [INSTANCE_ATTRIBUTES[f"aInst{i}"] for i in range(4)]
    effects = {item[0]: _effect_of(view, item[0]) for item in view._draw_list}
    glows = view.glow_enabled and any(e["glow"] for e in effects.values())
    frame = Frame(view, any(e["psp"] for e in effects.values())) if glows and functions(view) else None
    program, u = linked(view, "effect_level", level_vertex(), level_fragment(), {f"aInst{i}": at for i, at in enumerate(rows_at)},
                        (*vertex_lit.UNIFORMS, *RULE_UNIFORMS))
    sh.glUseProgram(program)
    sh.glUniform1i(u["uTex"], 0)
    sh.glUniform1i(u["uRows"], 1)
    sh.glUniform1i(u["uMotion"], level_motion.UNIT)
    sh.glUniform1i(u["uLights"], 0)
    vertex_lit.set_fog(view, u)
    view._begin_attributes()
    gl.glBlendFunc.argtypes, gl.glDepthMask.argtypes = [ctypes.c_uint, ctypes.c_uint], [ctypes.c_ubyte]
    gl.glIsEnabled.restype, gl.glIsEnabled.argtypes = ctypes.c_ubyte, [ctypes.c_uint]
    culled = bool(gl.glIsEnabled(view.GL_CULL_FACE))
    gl.glPolygonMode(view.GL_FRONT_AND_BACK, view.GL_FILL)
    gl.glDisable(view.GL_CULL_FACE)   # both consoles draw both faces
    bound = [None, None, None]        # material, colour rows, vertex array

    def bind(key, model, effect, solid):
        if bound[0] != (key, solid):
            bound[0] = key, solid
            entry = view._materials.get(key[0]) or {}
            texture, slide = entry.get("_c"), entry.get("slide")
            sh.glUniform2f(u["uSlide"], *(slide(view.game_time()) if slide else (0.0, 0.0)))
            sh.glActiveTexture(view.GL_TEXTURE0)
            gl.glBindTexture(view.GL_TEXTURE_2D, texture[0] if texture else 0)
            sh.glUniform1i(u["uHasTex"], 1 if texture else 0)
            set_rule(view, u, effect, solid)
        if bound[1] is not model["rows"]:
            bound[1] = model["rows"]
            sh.glActiveTexture(view.GL_TEXTURE0 + 1)
            gl.glBindTexture(view.GL_TEXTURE_2D, model["rows"]["texture"])
            sh.glUniform1i(u["uVertices"], model["rows"]["vertices"])
            level_motion.bind(view, u, model)
    try:
        for key, model, span, instances in view._draw_list:
            if model.get("rows") is not None and not effects[key]["blend"]:
                bind(key, model, effects[key], True)
                view._draw_span(model, span, instances)
        axis, state = view_axis(view), None
        gl.glEnable(view.GL_BLEND)
        for _stage, _far, (key, model, (first, count), _groups), effect, rows, track in _later(view, axis):
            bind(key, model, effect, False)
            if state != (effect["blend"], effect["sorted"]):
                state = effect["blend"], effect["sorted"]
                gl.glDepthMask(0 if effect["sorted"] else 1)
                if not set_blend(view, effect["blend"]):
                    state = None
                    continue
            vao = _own_vao(view, model)
            if bound[2] != vao:
                bound[2] = view._bound_vao = vao
                ext["glBindVertexArray"](vao)
            for at, row in zip(rows_at, rows.tolist()):
                sh.glVertexAttrib4f(at, *row)
            if effect["sorted"]:
                points, faces = model["effect_shape"]
                tris = faces[first:first + count]
                toward = rows[:3, :3] @ axis[:3]
                order = np.ascontiguousarray(tris[far_first(points[tris].mean(axis=1), toward if track is None else track[:, :3].T @ toward)])
                ext["glBindBuffer"](view.GL_ELEMENT_ARRAY_BUFFER, 0)
                gl.glDrawElements(view.GL_TRIANGLES, order.size, view.GL_UNSIGNED_INT, order.ctypes.data_as(ctypes.c_void_p))
            else:
                ext["glBindBuffer"](view.GL_ELEMENT_ARRAY_BUFFER, model["ibo"])
                gl.glDrawElements(view.GL_TRIANGLES, count * 3, view.GL_UNSIGNED_INT, ctypes.c_void_p(first * 12))
    finally:
        end_blend(view)
        for unit in (level_motion.UNIT, 1, 0):
            sh.glActiveTexture(view.GL_TEXTURE0 + unit)
            gl.glBindTexture(view.GL_TEXTURE_2D, 0)
    if frame:
        ext["glBindVertexArray"](0)
        view._bound_vao = None
        frame.finish()
        gl.glEnable(view.GL_DEPTH_TEST)
    vertex_lit.outline_selected(view)
    if culled:
        gl.glEnable(view.GL_CULL_FACE)
    view._end_attributes()
    sh.glUseProgram(0)
