"""Drawing of levels whose light is stored per vertex and instance (the PS2 games): the "Game vertex light" lighting.

The colour drawn is texture x vertex colour x 2, in display space and without a tonemap, as the console's texture unit
computes it (a byte of 0x80 is 1), then mixed with the fog by camera depth. Texels of at least ``SOLID`` alpha write depth;
softer ones only blend, in a second pass, which stands in for the console's alpha test that keeps colour and drops depth.

A material's ``vertex_lit`` entry and a sky shell name their ``blend`` mode, 0 alpha, 1 added, 2 subtracted, set by
``nwo.viewer.hig_effects.set_blend`` (Secret Agent Clank on PS2 has the last two). Levels whose world names ``effects`` "hig" are drawn there.

A model's colours lie in one RGBA8 texture, row after row of instances: the instance's number rides in the unused fourth
number of its first matrix row (nwo.games.ps2.scene) and the vertex's is gl_VertexID. The functions take the
``LevelViewport``; the world is its loader's dict(fog, background, sky).

The point lights a level's code makes (nwo.levels.live_effects) are added per vertex as the games light their terrain; their ties,
shrubs and mobys take one merged light an object instead, so those differ a little. Moving models: nwo.levels.level_motion.
"""
from __future__ import annotations

import ctypes
import math

from nwo.levels import level_motion

ROW_WIDTH = 4096
SOLID = 0.75
# A PS2 moby's metal layer: chrome or glass over its body (nwo.games.ps2; OpenRAC's docs/engine/systems/MOBY_RENDERING.md 6, and
# ``metal_env`` of rac-rs2, https://github.com/AsobiCodes/rac-rs2, GPL-3.0). The normal looks up a sphere map turned to the
# line from the camera to the object, and the layer fades out between 8 and 24 units. The console pulls it a hair nearer;
# the share here, 0.2%, is this viewer's.
METAL = """
uniform int uMetal; uniform vec4 uSphere;   // the object's centre and radius, in the model's space
void metal(vec3 n, vec4 view) {
    float size = length(aInst0.xyz);
    vec3 at = (gl_ModelViewMatrix * vec4(uSphere.x * aInst0.xyz + uSphere.y * aInst1.xyz + uSphere.z * aInst2.xyz + aInst3.xyz, 1.0)).xyz;
    vec3 c = mat3(gl_ModelViewMatrix) * (n.x * aInst0.xyz + n.y * aInst1.xyz + n.z * aInst2.xyz) / size;
    vec3 d = normalize(at) * vec3(1.0, -1.0, -1.0);   // the console's view: right, down, forward
    c *= vec3(1.0, -1.0, -1.0);
    c = vec3(c.x, d.z * c.y - d.y * c.z, d.y * c.y + d.z * c.z);
    vUV = vec2(d.z * c.x - d.x * c.z, c.y) * 0.5 + 0.5;
    vColour.a *= clamp((24.0 + at.z + uSphere.w * size) / 16.0, 0.0, 1.0);
    vec4 nearer = gl_ProjectionMatrix * vec4(view.xyz * 0.998, 1.0);
    gl_Position.z = nearer.z / nearer.w * gl_Position.w;
}
"""
VERTEX = """
#version 130
in vec4 aInst0; in vec4 aInst1; in vec4 aInst2; in vec4 aInst3;
uniform sampler2D uRows; uniform int uVertices;
uniform int uLights; uniform vec4 uLightAt[8];   // place, radius
uniform vec4 uLightColour[8];                    // w: the share faces turned away get, negative
out vec2 vUV; out vec4 vColour; out float vDepth;
flat out vec2 vFade;     // an object a running level creates: its own alpha, and whether it adds to the picture
uniform vec2 uSlide;     // how far the texture has slid
""" + METAL + level_motion.VERTEX + """
void main() {
    vec3 model = gl_Vertex.xyz, normal = gl_Normal;
    if (uMoves > 0) move(int(aInst0.w + 0.5), model, normal);
    vec3 p = model.x * aInst0.xyz + model.y * aInst1.xyz + model.z * aInst2.xyz + aInst3.xyz;
    int at = int(aInst0.w + 0.5) * uVertices + gl_VertexID;
    vColour = texelFetch(uRows, ivec2(at % 4096, at / 4096), 0) * (255.0 / 128.0);
    if (uLights > 0) {   // the level code's point lights, over the stored light
        vec3 n = normalize(normal.x * aInst0.xyz + normal.y * aInst1.xyz + normal.z * aInst2.xyz);
        for (int i = 0; i < uLights; i++) {
            vec3 to = uLightAt[i].xyz - p;
            float far = length(to);
            if (far >= uLightAt[i].w || far < 1e-6) continue;
            float d = dot(n, to) / far * (1.0 - far / uLightAt[i].w);
            vColour.rgb = min(vColour.rgb + uLightColour[i].rgb * max(d, d * uLightColour[i].w), vec3(255.0 / 128.0));
        }
    }
    vFade = vec2(aInst1.w > 0.0 ? aInst1.w : 1.0, aInst2.w);
    vUV = gl_MultiTexCoord0.xy + uSlide;
    vec4 view = gl_ModelViewMatrix * vec4(p, 1.0);
    vDepth = -view.z;
    gl_Position = gl_ProjectionMatrix * view;
    if (uMetal != 0) metal(normal, view);
}
"""
FOG = """
uniform vec4 uFogColour;   // w: fog on
uniform vec4 uFogRange;    // near, far, share kept near, share kept far
uniform int uFogReciprocal;   // the share goes with 1 / depth, on past far
uniform vec2 uFogPlanes;   // how many planes of fog lie between the depths, 0 for smooth fog; the share each leaves
vec3 fogged(vec3 colour, float depth, bool dimmed) {   // dimmed: planes of fog lie over what was added, instead of a mix
    if (uFogColour.w <= 0.0) return colour;
    float t = clamp((depth - uFogRange.x) / (uFogRange.y - uFogRange.x), 0.0, 1.0);
    if (uFogReciprocal != 0) t = max(1.0 / uFogRange.x - 1.0 / max(depth, 1e-3), 0.0) / (1.0 / uFogRange.x - 1.0 / uFogRange.y);
    float keep = clamp(mix(uFogRange.z, uFogRange.w, t), 0.0, 1.0);
    if (uFogPlanes.x > 0.0) keep = depth < uFogRange.x ? 1.0 : pow(uFogPlanes.y, min(floor(t * uFogPlanes.x) + 1.0, uFogPlanes.x));
    return dimmed ? colour * keep : mix(uFogColour.rgb, colour, keep);
}
"""
FRAGMENT = """
#version 130
in vec2 vUV; in vec4 vColour; in float vDepth; flat in vec2 vFade;
uniform sampler2D uTex; uniform int uHasTex; uniform int uOpaque; uniform int uSoft;
uniform int uMetal;
uniform int uBlend;        // nwo.viewer.hig_effects: 0 alpha, 1 added, 2 subtracted
""" + FOG + """
void main() {
    vec4 texel = uHasTex != 0 ? texture(uTex, vUV) : vec4(1.0);
    float alpha = uOpaque != 0 ? 1.0 : clamp(texel.a * vColour.a, 0.0, 1.0);
    bool add = uBlend != 0 || vFade.y > 0.5;
    bool soft = alpha < 0.75 || vFade.x < 1.0 || add || uMetal != 0;
    alpha *= vFade.x;
    if (soft != (uSoft != 0) || alpha < 0.004) discard;
    vec3 colour = fogged(min(texel.rgb * vColour.rgb, vec3(1.0)), vDepth, uBlend != 0);
    gl_FragColor = vec4(colour * alpha, add ? 0.0 : alpha);
}
"""
SKY_VERTEX = """
#version 120
varying vec2 vUV; varying vec4 vColour;
uniform vec2 uSlide;
void main() { vUV = gl_MultiTexCoord0.xy + uSlide; vColour = gl_Color; gl_Position = gl_ModelViewProjectionMatrix * gl_Vertex; }
"""
SKY_FRAGMENT = """
#version 120
varying vec2 vUV; varying vec4 vColour;
uniform sampler2D uTex; uniform int uHasTex;
void main() { gl_FragColor = uHasTex != 0 ? texture2D(uTex, vUV) * vColour : vColour; }
"""
UNIFORMS = ("uTex", "uRows", "uVertices", "uHasTex", "uOpaque", "uSoft", "uFogColour", "uFogRange",
            "uFogReciprocal", "uFogPlanes", "uBlend", "uLights", "uSlide", "uMetal", "uSphere", *level_motion.UNIFORMS,
            *(f"{name}[{i}]" for name in ("uLightAt", "uLightColour") for i in range(8)))
GL_COLOR_ARRAY, GL_RGBA, GL_RGBA8, GL_NEAREST, GL_CLAMP_TO_EDGE, GL_REPEAT = 0x8076, 0x1908, 0x8058, 0x2600, 0x812F, 0x2901


def _program(view, key, vertex, fragment, attributes, names):
    sh = view._shading
    if key not in sh.programs:
        sh.programs[key] = sh._link(vertex, fragment, attributes, names)
    return sh.programs[key]


def _pixels(view, width, height, data):
    """A new RGBA8 texture without filtering or mips; 0 if the driver rejects it."""
    gl, name = view._gl, ctypes.c_uint(0)
    gl.glGetError()
    gl.glGenTextures(1, ctypes.byref(name))
    gl.glBindTexture(view.GL_TEXTURE_2D, name.value)
    for parameter, value in ((view.GL_TEXTURE_MIN_FILTER, GL_NEAREST), (view.GL_TEXTURE_MAG_FILTER, GL_NEAREST),
                             (view.GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE), (view.GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)):
        gl.glTexParameteri(view.GL_TEXTURE_2D, parameter, value)
    gl.glPixelStorei(view.GL_UNPACK_ALIGNMENT, 1)
    gl.glTexImage2D(view.GL_TEXTURE_2D, 0, GL_RGBA8, width, height, 0, GL_RGBA, view.GL_UNSIGNED_BYTE, data)
    failed = gl.glGetError()
    gl.glBindTexture(view.GL_TEXTURE_2D, 0)
    if failed:
        gl.glDeleteTextures(1, ctypes.byref(name))
        return 0
    return name.value


def rows_texture(view, colours):
    """dict(texture, vertices, soft) of a model's (instances, vertices, 4) colour bytes. ``soft``: some vertex is see-through."""
    import numpy as np
    count = colours.shape[0] * colours.shape[1]
    height = max(1, -(-count // ROW_WIDTH))
    data = np.zeros((height * ROW_WIDTH, 4), np.uint8)
    data[:count] = colours.reshape(-1, 4)
    name = _pixels(view, ROW_WIDTH, height, data.tobytes())
    if not name:
        raise ValueError(f"the driver rejects a {ROW_WIDTH} x {height} colour texture")
    return dict(texture=name, vertices=colours.shape[1], soft=bool((colours[..., 3] < SOLID * 128).any()))


def delete_textures(view, names):
    names = [name for name in names if name]
    if names:
        view._gl.glDeleteTextures(len(names), (ctypes.c_uint * len(names))(*names))


def set_fog(view, u):
    sh, fog = view._shading, view.world.get("fog") if view.fog_enabled else None
    sh.glUniform4f(u["uFogColour"], *(fog["colour"] if fog else (0.0, 0.0, 0.0)), 1.0 if fog else 0.0)
    if fog:
        sh.glUniform4f(u["uFogRange"], fog["near"], fog["far"], fog.get("near_keep", 1.0), fog.get("far_keep", 0.0))
        sh.glUniform2f(u["uFogPlanes"], *fog.get("planes", (0.0, 1.0)))
        sh.glUniform1i(u["uFogReciprocal"], 1 if fog.get("reciprocal") else 0)


def outline_selected(view):
    gl, sh, selected = view._gl, view._shading, view._models.get(view.selected)
    if selected is not None and view._visible_groups(selected):
        if selected.get("motion"):
            program, u = level_motion.pick_program(view)
            sh.glUniform1f(u["uPickCut"], 0.0)
            level_motion.bind(view, u, selected)
            u = dict(uMode=-1, uColor=u["uPickColour"])   # -1: a uniform the program has not
        else:
            program, u = sh.instanced_program()
            sh.glUseProgram(program)
        view._draw_outline(u, selected)
        gl.glPolygonMode(view.GL_FRONT_AND_BACK, view.GL_FILL)


def draw_level(view):
    """Draw the viewport's draw list with the stored light, then outline the selected model."""
    if view.world.get("effects") == "hig":   # materials with their own blend modes, sorted triangles and glow
        from nwo.viewer.hig_effects import draw_level as draw
        return draw(view)
    from nwo.viewer.hig_effects import end_blend, set_blend
    from nwo.viewer.shading import INSTANCE_ATTRIBUTES
    gl, sh = view._gl, view._shading
    names = {name: at for name, at in INSTANCE_ATTRIBUTES.items() if name.startswith("aInst")}
    program, u = _program(view, "vertex_lit", VERTEX, FRAGMENT, names, UNIFORMS)
    sh.glUseProgram(program)
    sh.glUniform1i(u["uTex"], 0)
    sh.glUniform1i(u["uRows"], 1)
    sh.glUniform1i(u["uMotion"], level_motion.UNIT)
    set_fog(view, u)
    lights = view.effects.lights(view) if view.effects else []
    sh.glUniform1i(u["uLights"], len(lights))
    for i, (place, radius, colour, back) in enumerate(lights):
        sh.glUniform4f(u[f"uLightAt[{i}]"], *place, radius)
        sh.glUniform4f(u[f"uLightColour[{i}]"], *colour, back)
    view._begin_attributes()
    gl.glBlendFunc.argtypes = [ctypes.c_uint, ctypes.c_uint]
    gl.glDepthMask.argtypes = [ctypes.c_ubyte]
    gl.glIsEnabled.restype, gl.glIsEnabled.argtypes = ctypes.c_ubyte, [ctypes.c_uint]
    culled = bool(gl.glIsEnabled(view.GL_CULL_FACE))
    gl.glPolygonMode(view.GL_FRONT_AND_BACK, view.GL_FILL)
    gl.glDisable(view.GL_CULL_FACE)   # the console draws both faces
    gl.glEnable(view.GL_BLEND)
    blend = 0
    set_blend(view, blend)
    try:
        for soft in (0, 1):
            sh.glUniform1i(u["uSoft"], soft)
            gl.glDepthMask(0 if soft else 1)
            bound = rows = None
            for key, model, span, instances in view._draw_list:
                light, entry = model.get("rows"), view._materials.get(key[0])
                if light is None:
                    continue
                flags = (entry or {}).get("vertex_lit") or {}
                if not soft and flags.get("metal"):   # it only blends
                    continue
                if soft and not (model.get("fades") or light["soft"] and not flags.get("opaque") or flags.get("soft")):
                    continue
                if blend != flags.get("blend", 0):
                    blend = flags.get("blend", 0)
                    if not set_blend(view, blend):
                        blend = None
                        continue
                if bound != key[0]:
                    bound = key[0]
                    texture = (entry or {}).get("_c")
                    sh.glActiveTexture(view.GL_TEXTURE0)
                    gl.glBindTexture(view.GL_TEXTURE_2D, texture[0] if texture else 0)
                    sh.glUniform1i(u["uHasTex"], 1 if texture else 0)
                    sh.glUniform1i(u["uOpaque"], 1 if flags.get("opaque") else 0)
                    sh.glUniform1i(u["uBlend"], blend)
                    sh.glUniform1i(u["uMetal"], 1 if flags.get("metal") else 0)
                    slide = (entry or {}).get("slide")   # the clock -> the texture's offset
                    sh.glUniform2f(u["uSlide"], *(slide(view.game_time()) if slide else (0.0, 0.0)))
                if rows is not light:
                    rows = light
                    sh.glActiveTexture(view.GL_TEXTURE0 + 1)
                    gl.glBindTexture(view.GL_TEXTURE_2D, light["texture"])
                    sh.glUniform1i(u["uVertices"], light["vertices"])
                    level_motion.bind(view, u, model)
                if flags.get("metal"):
                    sh.glUniform4f(u["uSphere"], *model.get("metal_sphere") or (0.0, 0.0, 0.0, 0.0))
                view._draw_span(model, span, instances)
    finally:
        end_blend(view)
        for unit in (level_motion.UNIT, 1, 0):
            sh.glActiveTexture(view.GL_TEXTURE0 + unit)
            gl.glBindTexture(view.GL_TEXTURE_2D, 0)
    outline_selected(view)
    if culled:
        gl.glEnable(view.GL_CULL_FACE)
    view._end_attributes()
    sh.glUseProgram(0)


def sky_record(view, sky):
    """The sky's shells as client arrays, in drawing order, and its textures."""
    import numpy as np
    textures = []
    for picture in sky["textures"]:
        name = _pixels(view, picture.width, picture.height, picture.rgba().tobytes())
        if name:   # bilinear and clamped, as the games set it
            view._gl.glBindTexture(view.GL_TEXTURE_2D, name)
            for parameter in (view.GL_TEXTURE_MIN_FILTER, view.GL_TEXTURE_MAG_FILTER):
                view._gl.glTexParameteri(view.GL_TEXTURE_2D, parameter, view.GL_LINEAR)
            for parameter in (view.GL_TEXTURE_WRAP_S, view.GL_TEXTURE_WRAP_T) if sky.get("repeat") else ():
                view._gl.glTexParameteri(view.GL_TEXTURE_2D, parameter, GL_REPEAT)
            view._gl.glBindTexture(view.GL_TEXTURE_2D, 0)
        textures.append(name)
    shells = []
    for shell in sky["shells"]:
        if len(shell["positions"]):
            shells.append(dict({k: np.ascontiguousarray(shell[k], np.float32) for k in ("positions", "uvs", "colours")},
                               faces=[(textures[t] if t is not None else 0, np.ascontiguousarray(tris, np.uint32))
                                      for t, tris in shell["faces"].items()],
                               slide=shell.get("slide"), blend=shell.get("blend", 0), fog=shell.get("fog"),
                               radius=float(np.linalg.norm(shell["positions"], axis=1).max())))
    return dict(textures=textures, shells=shells)


def draw_sky(view):
    """The world's sky around the camera: rotation only, no depth, before everything else."""
    from nwo.levels.viewport import BASIS, view_matrix
    from nwo.viewer.hig_effects import end_blend, set_blend
    if view._world_sky is None:
        view._world_sky = sky_record(view, view.world["sky"])
    gl, sh, pointer = view._gl, view._shading, lambda a: a.ctypes.data_as(ctypes.c_void_p)
    program, u = _program(view, "vertex_sky", SKY_VERTEX, SKY_FRAGMENT, {}, ("uTex", "uHasTex", "uSlide"))
    sh.glUseProgram(program)
    sh.glUniform1i(u["uTex"], 0)
    gl.glScalef.argtypes = [ctypes.c_float] * 3
    gl.glBlendFunc.argtypes = [ctypes.c_uint, ctypes.c_uint]
    gl.glDepthMask.argtypes = [ctypes.c_ubyte]
    view._ext["glBindVertexArray"](0)
    view._ext["glBindBuffer"](view.GL_ARRAY_BUFFER, 0)
    view._ext["glBindBuffer"](view.GL_ELEMENT_ARRAY_BUFFER, 0)
    gl.glIsEnabled.restype, gl.glIsEnabled.argtypes = ctypes.c_ubyte, [ctypes.c_uint]
    culled = bool(gl.glIsEnabled(view.GL_CULL_FACE))
    gl.glPolygonMode(view.GL_FRONT_AND_BACK, view.GL_FILL)
    gl.glDisable(view.GL_DEPTH_TEST)
    gl.glDepthMask(0)
    gl.glDisable(view.GL_CULL_FACE)
    gl.glEnable(view.GL_BLEND)
    arrays = (view.GL_VERTEX_ARRAY, view.GL_TEXTURE_COORD_ARRAY, GL_COLOR_ARRAY)
    for name in arrays:
        gl.glEnableClientState(name)
    gl.glColorPointer.argtypes = [ctypes.c_int, ctypes.c_uint, ctypes.c_int, ctypes.c_void_p]
    middle = math.sqrt(view._near * view._far)
    try:
        for shell in view._world_sky["shells"]:
            if shell["fog"] and not view.fog_enabled:
                continue
            if not set_blend(view, shell["blend"], straight=True):
                continue
            gl.glPushMatrix()
            gl.glLoadMatrixf((ctypes.c_float * 16)(*view_matrix((0.0, 0.0, 0.0), view._yaw, view._pitch)))
            gl.glMultMatrixf((ctypes.c_float * 16)(*BASIS))
            gl.glScalef(*(middle / max(shell["radius"], 1e-6),) * 3)   # only a vertex's direction matters
            gl.glVertexPointer(3, view.GL_FLOAT, 0, pointer(shell["positions"]))
            gl.glTexCoordPointer(2, view.GL_FLOAT, 0, pointer(shell["uvs"]))
            gl.glColorPointer(4, view.GL_FLOAT, 0, pointer(shell["colours"]))
            sh.glUniform2f(u["uSlide"], *(shell["slide"](view.game_time()) if shell["slide"] else (0.0, 0.0)))
            for texture, tris in shell["faces"]:
                gl.glBindTexture(view.GL_TEXTURE_2D, texture)
                sh.glUniform1i(u["uHasTex"], 1 if texture else 0)
                gl.glDrawElements(view.GL_TRIANGLES, tris.size, view.GL_UNSIGNED_INT, pointer(tris))
            gl.glPopMatrix()
    finally:
        for name in arrays:
            gl.glDisableClientState(name)
        gl.glBindTexture(view.GL_TEXTURE_2D, 0)
        end_blend(view)
        gl.glEnable(view.GL_DEPTH_TEST)
        if culled:
            gl.glEnable(view.GL_CULL_FACE)
        sh.glUseProgram(0)
