"""Drawing of levels whose light is stored per vertex and instance (the PS2 games): the "Game vertex light" lighting.

The colour drawn is texture x vertex colour x 2, in display space and without a tonemap, as the console's texture unit
computes it (a byte of 0x80 is 1), then mixed with the fog by camera depth. Texels of at least ``SOLID`` alpha write depth;
softer ones only blend, in a last pass, which stands in for the console's alpha test that keeps colour and drops depth. The test
counts an object's own alpha too: one that fades writes depth down to ``SOLID``, in a pass between those two, so that what lies
behind it is there already. (The PS2 games lower the test's bound for a fade by distance only, which nothing here has.)

A material's ``vertex_lit`` entry and a sky shell name their ``blend`` mode, 0 alpha, 1 added, 2 subtracted, set by
``nwo.viewer.hig_effects.set_blend`` (Secret Agent Clank on PS2 has the last two). Levels whose world names ``effects`` "hig" are drawn there.

The entry may also say how its alpha is tested (Jak and Daxter, nwo.games.jak.scene): ``cut``, the alpha below which nothing is drawn and
from which on it is whole; ``solid`` in place of ``SOLID``; and ``after``, for a surface that lies on another of the same shape.

A model's colours lie in one RGBA8 texture, row after row of instances: the instance's number rides in the unused fourth
number of its first matrix row (nwo.games.ps2.scene) and the vertex's is gl_VertexID. The functions take the
``LevelViewport``; the world is its loader's dict(fog, background, sky), in Jak and Daxter with a ``sea`` (nwo.levels.jak_ocean)
and ``pools`` (nwo.levels.jak_pools). A sky shell may name ``turn``, (the clock in seconds,
the direction the camera looks in, Y up) -> the (3, 3) turn of its row vectors, and a sky ``stars``, dict(before: the shell they
are drawn before, at: the clock -> what ``star_quads`` takes). Only these and sliding textures keep a sky redrawing.

A material's ``vertex_lit`` entry may name a ``second`` texture pass (the PS2 ties', nwo.games.ps2.static.Layer): the same triangles
again with another texture, its own colour instead of the light, and coordinates that are stored or follow the view. The
first pass is opaque, so both are drawn in one: picture = first * keep + second * amount, each fogged by itself.

The point lights a level's code makes (nwo.levels.live_effects) are added per vertex to the terrain. A model with a ``light_centre`` (x, y,
z, kind) takes one light merged from those that reach its middle, as the games light ties and shrubs (kind 1) and mobys (2). Moving
models: nwo.levels.level_motion; scenery in the wind: nwo.levels.sway.
"""
from __future__ import annotations

import ctypes
import math
import sys

from nwo.levels import level_motion, sway

ROW_WIDTH = 4096
SOLID = 0.75
# A PS2 moby's metal layer: chrome or glass over its body (nwo.games.ps2; OpenRAC's docs/engine/systems/MOBY_RENDERING.md 6, and
# ``metal_env`` of rac-rs2, https://github.com/AsobiCodes/rac-rs2, GPL-3.0). The normal looks up a sphere map turned to the
# line from the camera to the object, and the layer fades out between 8 and 24 units. The console pulls it a hair nearer;
# the share here, 0.2%, is this viewer's.
METAL = """
uniform int uMetal; uniform vec4 uMetalSphere;   // the object's centre and radius, in the model's space
void metal(vec3 n, vec4 view) {
    float size = length(aInst0.xyz);
    vec3 at = (gl_ModelViewMatrix * vec4(uMetalSphere.x * aInst0.xyz + uMetalSphere.y * aInst1.xyz + uMetalSphere.z * aInst2.xyz + aInst3.xyz, 1.0)).xyz;
    vec3 c = mat3(gl_ModelViewMatrix) * (n.x * aInst0.xyz + n.y * aInst1.xyz + n.z * aInst2.xyz) / size;
    vec3 d = normalize(at) * vec3(1.0, -1.0, -1.0);   // the console's view: right, down, forward
    c *= vec3(1.0, -1.0, -1.0);
    c = vec3(c.x, d.z * c.y - d.y * c.z, d.y * c.y + d.z * c.z);
    vUV = vec2(d.z * c.x - d.x * c.z, c.y) * 0.5 + 0.5;
    vColour.a *= clamp((24.0 + at.z + uMetalSphere.w * size) / 16.0, 0.0, 1.0);
    vec4 nearer = gl_ProjectionMatrix * vec4(view.xyz * 0.998, 1.0);
    gl_Position.z = nearer.z / nearer.w * gl_Position.w;
}
"""
VERTEX = """
#version 130
in vec4 aInst0; in vec4 aInst1; in vec4 aInst2; in vec4 aInst3;
uniform sampler2D uRows; uniform int uVertices;
uniform sampler2D uPalette; uniform int uNumbers;   // above 0: the rows hold numbers of colours in here (nwo.levels.jak_light)
uniform int uLights; uniform vec4 uLightAt[8];   // place, radius
uniform vec4 uLightColour[8];                    // w: the share faces turned away get, negative
uniform vec4 uLightCentre;                       // the model's middle; w: 0 each vertex by itself, 1 a tie or shrub, 2 a moby
out vec2 vUV; out vec4 vColour; out float vDepth;
uniform int uMood; uniform vec3 uMoodAmbient; uniform vec3 uMoodWay[3]; uniform vec3 uMoodColour[3];   // a character of Jak and Daxter: the level's own light
uniform vec2 uMoodGlow;  // what that light is multiplied with, and what is added
flat out vec2 vFade;     // an object a running level creates: its own alpha, and whether it adds to the picture
uniform vec2 uSlide;     // how far the texture has slid
""" + METAL + level_motion.VERTEX + """
void main() {
    vec3 model = gl_Vertex.xyz, normal = gl_Normal;
    if (uMoves > 0) move(int(aInst0.w + 0.5), model, normal);
    vec3 p = model.x * aInst0.xyz + model.y * aInst1.xyz + model.z * aInst2.xyz + aInst3.xyz;
    int at = int(aInst0.w + 0.5) * uVertices + gl_VertexID;
    vec4 row = texelFetch(uRows, ivec2(at % 4096, at / 4096), 0);
    if (uNumbers > 0) {
        ivec3 part = ivec3(row.rgb * 255.0 + 0.5);
        int number = part.r + 256 * part.g + 65536 * part.b;
        row = texelFetch(uPalette, ivec2(number % 4096, number / 4096), 0);
    }
    vColour = row * (255.0 / 128.0);
    if (uMood > 0) {
        vec3 n = normalize(normal.x * aInst0.xyz + normal.y * aInst1.xyz + normal.z * aInst2.xyz), light = uMoodAmbient;
        for (int i = 0; i < 3; i++) light += max(dot(n, uMoodWay[i]), 0.0) * uMoodColour[i];
        vColour.rgb = min(vColour.rgb * (light * uMoodGlow.x + uMoodGlow.y), vec3(255.0 / 128.0));
    }
    if (uLights > 0) {   // the level code's point lights, over the stored light
        vec3 n = normalize(normal.x * aInst0.xyz + normal.y * aInst1.xyz + normal.z * aInst2.xyz);
        vec3 from = p, way = vec3(0.0), sum = vec3(0.0);
        float back = 0.0;
        int reached = 0;
        if (uLightCentre.w > 0.0) {
            from = uLightCentre.xyz;
            if (uMoves > 0) from = carried(int(aInst0.w + 0.5), from);
            from = aInst3.xyz + from.x * aInst0.xyz + from.y * aInst1.xyz + from.z * aInst2.xyz;
        }
        for (int i = 0; i < uLights; i++) {
            vec3 to = uLightAt[i].xyz - from;
            float far = length(to);
            if (far >= uLightAt[i].w || far < 1e-6) continue;
            if (uLightCentre.w > 0.0) {
                float share = 1.0 - far / uLightAt[i].w;
                way += to / far * (uLightCentre.w > 1.5 ? share : 1.0);
                sum += uLightColour[i].rgb * share;
                back += uLightColour[i].w * share;
                reached++;
                continue;
            }
            float d = dot(n, to) / far * (1.0 - far / uLightAt[i].w);
            vColour.rgb = min(vColour.rgb + uLightColour[i].rgb * max(d, d * uLightColour[i].w), vec3(255.0 / 128.0));
        }
        if (reached > 0) {
            if (reached > 1 || uLightCentre.w > 1.5) way = normalize(way + vec3(1e-9));
            float d = dot(n, way);
            vColour.rgb = min(vColour.rgb + sum * max(d, uLightCentre.w > 1.5 ? 0.0 : d * back), vec3((uLightCentre.w > 1.5 ? 255.0 : 243.0) / 128.0));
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
FOG_UNIFORMS = "uFogColour", "uFogRange", "uFogReciprocal", "uFogPlanes"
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
uniform sampler2D uTex; uniform int uHasTex; uniform int uOpaque; uniform int uSoft;   // uSoft: the pass, 0 solid, 2 solid but fading, 1 the rest
uniform int uMetal;
uniform int uBlend;        // nwo.viewer.hig_effects: 0 alpha, 1 added, 2 subtracted
uniform float uCut;        // above 0: less alpha is not drawn, the rest is whole
uniform float uSolid;      // the alpha from which on the solid pass draws
""" + FOG + """
void main() {
    vec4 texel = uHasTex != 0 ? texture(uTex, vUV) : vec4(1.0);
    float alpha = uOpaque != 0 ? 1.0 : clamp(texel.a * vColour.a, 0.0, 1.0);
    if (uCut > 0.0) alpha = alpha < uCut ? 0.0 : 1.0;
    bool add = uBlend != 0 || vFade.y > 0.5;
    alpha *= vFade.x;
    int pass = alpha < uSolid || add || uMetal != 0 ? 1 : vFade.x < 1.0 ? 2 : 0;
    if (pass != uSoft || alpha < 0.004) discard;
    vec3 colour = fogged(min(texel.rgb * vColour.rgb, vec3(1.0)), vDepth, uBlend != 0);
    gl_FragColor = vec4(colour * alpha, add ? 0.0 : alpha);
}
"""
SECOND_KINDS = NORMAL, EYE, SPHERE, STORED, MIRROR = 1, 2, 3, 4, 5   # where the coordinates come from (nwo.games.ps2.static)
SECOND_VERTEX = """
in vec3 aStaticPackedVector;      // the vertex's unit normal, or its coordinates
uniform int uSecond;              // SECOND_KINDS, 0 for none
uniform vec2 uSecondSlide;
out vec2 vUV2;
vec2 secondUV(vec3 normal, vec3 view) {
    if (uSecond == 5) {           // Jak and Daxter's environment maps (nwo.viewer.vertex_tint), of the moved normal
        vec3 back = normalize(view) * vec3(1.0, -1.0, 1.0);
        vec3 turned = normalize(mat3(gl_ModelViewMatrix) * (normal.x * aInst0.xyz + normal.y * aInst1.xyz + normal.z * aInst2.xyz)) * vec3(-1.0, 1.0, -1.0)
                      - vec3(0.0, 0.0, 1.0);
        return vec2(0.5) - 0.5 * (back + turned * dot(back, turned) / min(turned.z, -1e-6)).xy;
    }
    if (uSecond == 4) return aStaticPackedVector.xy + uSecondSlide;
    mat3 turn = mat3(gl_ModelViewMatrix);
    if (uSecond == 3) {           // a sphere map in the class's own axes, which are the games'
        vec3 to = -(gl_ModelViewMatrix[3].xyz * turn) - aInst3.xyz;
        vec3 eye = vec3(dot(to, aInst0.xyz) / dot(aInst0.xyz, aInst0.xyz), dot(to, aInst1.xyz) / dot(aInst1.xyz, aInst1.xyz),
                        dot(to, aInst2.xyz) / dot(aInst2.xyz, aInst2.xyz));
        vec3 r = reflect(normalize(gl_Vertex.xyz - eye), aStaticPackedVector).zxy;
        return vec2(0.5) + vec2(r.x, -r.y) * 0.48 / sqrt(max(2.0 * r.z + 2.0, 1e-4));
    }
    vec3 n = turn * (aStaticPackedVector.x * normalize(aInst0.xyz) + aStaticPackedVector.y * normalize(aInst1.xyz)
                     + aStaticPackedVector.z * normalize(aInst2.xyz));
    if (uSecond == 1) return vec2(0.5) + 0.48 * vec2(n.x, -n.y);
    vec3 to = normalize((gl_ModelViewMatrix * vec4(aInst3.xyz, 1.0)).xyz);   // one direction an instance
    n = reflect(to, n);
    return vec2(0.5) + 0.3 * vec2(n.x, -n.y);
}
"""
SECOND_FRAGMENT = """
in vec2 vUV2;
uniform int uSecond; uniform sampler2D uSecondTex; uniform vec3 uSecondColour; uniform vec3 uMoodShine;
uniform vec3 uSecondShare;        // keep, amount, 1 where the first pass's alpha scales the amount
"""


def _put(text, pairs):
    for old, new in pairs:
        if text.count(old) != 1:
            raise ValueError(f"the shader text holds {old!r} {text.count(old)} times")
        text = text.replace(old, new)
    return text


SCENERY_VERTEX = _put(VERTEX, [("void main() {", SECOND_VERTEX + sway.VERTEX + "void main() {"),
                               ("+ aInst3.xyz;\n", "+ aInst3.xyz;\n    p = swayed(p, aInst3);\n"),
                               ("    vDepth = -view.z;\n", "    vDepth = -view.z;\n    vUV2 = uSecond != 0 ? secondUV(normal, view.xyz) : vec2(0.0);\n")])
SCENERY_FRAGMENT = _put(FRAGMENT, [("void main() {", SECOND_FRAGMENT + "void main() {"), ("""add ? 0.0 : alpha);
""", """add ? 0.0 : alpha);
    if (uSecond != 0) {
        float share = uSecondShare.y * (uSecondShare.z > 0.5 ? texel.a * vColour.a : 1.0);
        vec3 more = fogged(min(texture(uSecondTex, vUV2).rgb * uSecondColour * uMoodShine, vec3(1.0)), vDepth, false);
        gl_FragColor.rgb = gl_FragColor.rgb * uSecondShare.x + more * share;
    }
""")])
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
UNIFORMS = ("uTex", "uRows", "uVertices", "uPalette", "uNumbers", "uHasTex", "uOpaque", "uSoft", "uFogColour", "uFogRange",
            "uFogReciprocal", "uFogPlanes", "uBlend", "uCut", "uSolid", "uLights", "uSlide", "uMetal", "uMetalSphere", "uLightCentre", *level_motion.UNIFORMS,
            "uMood", "uMoodAmbient", "uMoodGlow", *(f"{name}[{i}]" for name in ("uMoodWay", "uMoodColour") for i in range(3)),
            *(f"{name}[{i}]" for name in ("uLightAt", "uLightColour") for i in range(8)))
SECOND_UNIFORMS = ("uMoodShine", "uSecond", "uSecondSlide", "uSecondTex", "uSecondColour", "uSecondShare")
SECOND_UNIT = 3
PALETTE_UNIT = 4
GL_COLOR_ARRAY, GL_RGBA, GL_RGBA8, GL_NEAREST, GL_CLAMP_TO_EDGE, GL_REPEAT = 0x8076, 0x1908, 0x8058, 0x2600, 0x812F, 0x2901
GL_LESS, GL_LEQUAL = 0x0201, 0x0203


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


def rows_texture(view, colours, mix=None):
    """dict(texture, vertices, soft) of a model's (instances, vertices, 4) colour bytes. ``soft``: some vertex is see-through.
    With ``mix`` (nwo.games.jak.live_light.Mix) the texture holds the numbers of its colours."""
    import numpy as np
    count = colours.shape[0] * colours.shape[1]
    height = max(1, -(-count // ROW_WIDTH))
    data = np.zeros((height * ROW_WIDTH, 4), np.uint8)
    if mix is None:
        data[:count] = colours.reshape(-1, 4)
    else:
        from nwo.levels.jak_light import numbers
        data[:count] = numbers(mix).reshape(-1, 4)
    name = _pixels(view, ROW_WIDTH, height, data.tobytes())
    if not name:
        raise ValueError(f"the driver rejects a {ROW_WIDTH} x {height} colour texture")
    return dict(texture=name, vertices=colours.shape[1], soft=bool((colours[..., 3] < SOLID * 128).any()), mix=mix)


def delete_textures(view, names):
    names = [name for name in names if name]
    if names:
        view._gl.glDeleteTextures(len(names), (ctypes.c_uint * len(names))(*names))


def set_fog(view, u, on=True):
    on = on if view.fog_enabled else False
    sh, fog = view._shading, view.world.get("fog") if on else None
    if isinstance(on, dict):   # a fog of its own
        fog = on
    elif on and view.world.get("fog_zones"):   # by where the camera is, in the game's axes
        fog = view.world["fog_zones"].at((-view._eye[1], view._eye[0], view._eye[2]))
    sh.glUniform4f(u["uFogColour"], *(fog["colour"] if fog else (0.0, 0.0, 0.0)), 1.0 if fog else 0.0)
    if fog:
        sh.glUniform4f(u["uFogRange"], fog["near"], fog["far"], fog.get("near_keep", 1.0), fog.get("far_keep", 0.0))
        sh.glUniform2f(u["uFogPlanes"], *fog.get("planes", (0.0, 1.0)))
        sh.glUniform1i(u["uFogReciprocal"], 1 if fog.get("reciprocal") else 0)


def outline_selected(view):
    gl, sh, selected = view._gl, view._shading, view._models.get(view.selected)
    if selected is not None and view._visible_groups(selected):
        if selected.get("motion") or sway.sways(view, selected):
            program, u = level_motion.pick_program(view)
            sh.glUniform1f(u["uPickCut"], 0.0)
            level_motion.bind(view, u, selected)
            u = dict(uMode=-1, uColor=u["uPickColour"])   # -1: a uniform the program has not
        else:
            program, u = sh.instanced_program()
            sh.glUseProgram(program)
        view._draw_outline(u, selected)
        gl.glPolygonMode(view.GL_FRONT_AND_BACK, view.GL_FILL)


def _bind_second(view, u, entry, second):
    """Hand the program a material's second pass, or none."""
    gl, sh, texture = view._gl, view._shading, (entry or {}).get("_second")
    sh.glUniform1i(u["uSecond"], second["kind"] if second and texture else 0)
    if second and texture:
        sh.glActiveTexture(view.GL_TEXTURE0 + SECOND_UNIT)
        gl.glBindTexture(view.GL_TEXTURE_2D, texture[0])
        sh.glUniform3f(u["uSecondColour"], *second["colour"])
        sh.glUniform3f(u["uSecondShare"], second["keep"], second["amount"], 1.0 if second["masked"] else 0.0)
        sh.glUniform2f(u["uSecondSlide"], *(second["slide"](view.game_time()) if second["slide"] else (0.0, 0.0)))
        sh.glActiveTexture(view.GL_TEXTURE0)


def set_mood(view, u, mood):
    """The light on a character of Jak and Daxter, dict(ambient, lights, glow, shine) of nwo.games.jak.scene; None for a model with its own."""
    sh = view._shading
    sh.glUniform1i(u["uMood"], 1 if mood else 0)
    sh.glUniform3f(u["uMoodShine"], *(mood["shine"] if mood else (1.0, 1.0, 1.0)))
    if mood:
        sh.glUniform3f(u["uMoodAmbient"], *mood["ambient"])
        sh.glUniform2f(u["uMoodGlow"], *mood["glow"])
        for i in range(3):
            way, colour = mood["lights"][i] if i < len(mood["lights"]) else ((0.0, 1.0, 0.0), (0.0, 0.0, 0.0))
            sh.glUniform3f(u[f"uMoodWay[{i}]"], *way)
            sh.glUniform3f(u[f"uMoodColour[{i}]"], *colour)


def draw_level(view):
    """Draw the viewport's draw list with the stored light, then outline the selected model."""
    if view.world.get("effects") == "hig":   # materials with their own blend modes, sorted triangles and glow
        from nwo.viewer.hig_effects import draw_level as draw
        return draw(view)
    if any(view.world.get(part) for part in ("sea", "pools", "parts", "around")):
        return draw_with_water(view)
    if view.effects and view.effects.split():   # the level's sea comes before its shrubs and objects
        scenery = {id(model) for path, model in view._models.items() if path.startswith(("terrain/", "ties/"))}
        draw_models(view, [row for row in view._draw_list if id(row[1]) in scenery], last=False)
        try:
            view.effects.draw(view, first=True)
        except Exception as exc:   # as in the viewport: the level stays, its effects are dropped
            print(f"level viewer: effects failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            view.effects.frames, view.effects.made, view.effects.computed = [], [], None
        draw_models(view, [row for row in view._draw_list if id(row[1]) not in scenery])
    else:
        draw_models(view, view._draw_list)


def draw_with_water(view):
    """A level of Jak and Daxter: the flat sea, the level, its pools, the sea's waves near the camera, and its particles (nwo.levels.jak_ocean,
    jak_pools, jak_sparks). Its stored light may change with the clock (jak_light)."""
    from nwo.levels import jak_draw, jak_light, jak_ocean, jak_pools, jak_sparks, jak_world
    prepared = jak_draw.prepare(view)
    drawn = prepared[2] if prepared else jak_world.rows(view)
    jak_light.refresh(view, drawn)

    def scenery(view):
        if prepared:
            jak_draw.draw(view, *prepared[:2], last=not prepared[3])
            if prepared[3]:
                draw_models(view, prepared[3])
        else:
            draw_models(view, drawn)
    for part, paint in (("sea", jak_ocean.draw), (None, scenery), ("pools", jak_pools.draw),
                        ("sea", lambda view: jak_ocean.draw(view, near=True)), ("parts", jak_sparks.draw_parts)):
        try:
            paint(view)
        except Exception as exc:   # as in the viewport: the level stays, its water is dropped
            if part is None:
                raise
            print(f"level viewer: {part} failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            view.world[part] = None


def draw_models(view, drawn, last=True):
    """Draw these rows of the draw list, what writes depth and then the rest, and after the ``last`` the outline."""
    from nwo.viewer.hig_effects import end_blend, set_blend
    from nwo.viewer.shading import INSTANCE_ATTRIBUTES
    gl, sh = view._gl, view._shading
    names = {name: at for name, at in INSTANCE_ATTRIBUTES.items() if name.startswith("aInst") or name == "aStaticPackedVector"}
    program, u = _program(view, "vertex_lit", SCENERY_VERTEX, SCENERY_FRAGMENT, names, UNIFORMS + SECOND_UNIFORMS + sway.UNIFORMS)
    sh.glUseProgram(program)
    sh.glUniform1i(u["uTex"], 0)
    sh.glUniform1i(u["uRows"], 1)
    sh.glUniform1i(u["uMotion"], level_motion.UNIT)
    sh.glUniform1i(u["uSecondTex"], SECOND_UNIT)
    sh.glUniform1i(u["uPalette"], PALETTE_UNIT)
    set_fog(view, u)
    lights = view.effects.lights(view) if view.effects else []
    sh.glUniform1i(u["uLights"], len(lights))
    for i, (place, radius, colour, back) in enumerate(lights):
        sh.glUniform4f(u[f"uLightAt[{i}]"], *place, radius)
        sh.glUniform4f(u[f"uLightColour[{i}]"], *colour, back)
    view._begin_attributes()
    gl.glBlendFunc.argtypes = [ctypes.c_uint, ctypes.c_uint]
    gl.glDepthMask.argtypes = [ctypes.c_ubyte]
    gl.glDepthFunc.argtypes = [ctypes.c_uint]
    gl.glIsEnabled.restype, gl.glIsEnabled.argtypes = ctypes.c_ubyte, [ctypes.c_uint]
    culled = bool(gl.glIsEnabled(view.GL_CULL_FACE))
    gl.glPolygonMode(view.GL_FRONT_AND_BACK, view.GL_FILL)
    gl.glDisable(view.GL_CULL_FACE)   # the console draws both faces
    gl.glEnable(view.GL_BLEND)
    blend, held, mood = 0, {}, None
    set_blend(view, blend)
    set_mood(view, u, None)

    def put(function, name, *values):   # a uniform that only this function sets, when it changes
        if held.get(name) != values:
            held[name] = values
            function(u[name], *values)
    try:
        for soft in (0, 2, 1):
            sh.glUniform1i(u["uSoft"], soft)
            gl.glDepthMask(0 if soft == 1 else 1)
            bound = rows = None
            for key, model, span, instances in drawn:
                light, entry = model.get("rows"), view._materials.get(key[0])
                if light is None:
                    continue
                flags = (entry or {}).get("vertex_lit") or {}
                if soft != 1 and flags.get("metal") or soft == 2 and not model.get("fades"):   # metal only blends
                    continue
                if soft and not (model.get("fades") or light["soft"] and not (flags.get("opaque") or flags.get("cut")) or flags.get("soft")):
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
                    put(sh.glUniform1i, "uHasTex", 1 if texture else 0)
                    put(sh.glUniform1i, "uOpaque", 1 if flags.get("opaque") else 0)
                    put(sh.glUniform1i, "uBlend", blend)
                    put(sh.glUniform1f, "uCut", flags.get("cut", 0.0))
                    gl.glDepthFunc(GL_LEQUAL if flags.get("after") else GL_LESS)
                    put(sh.glUniform1f, "uSolid", flags.get("solid", SOLID))
                    put(sh.glUniform1i, "uMetal", 1 if flags.get("metal") else 0)
                    slide = flags.get("slide") or (entry or {}).get("slide")   # the clock -> the texture's offset
                    put(sh.glUniform2f, "uSlide", *(slide(view.game_time()) if slide else (0.0, 0.0)))
                    if flags.get("second") or held.get("second", True):
                        _bind_second(view, u, entry, flags.get("second"))
                        held["second"] = bool(flags.get("second"))
                if rows is not light:
                    rows = light
                    sh.glActiveTexture(view.GL_TEXTURE0 + 1)
                    gl.glBindTexture(view.GL_TEXTURE_2D, light["texture"])
                    sh.glUniform1i(u["uVertices"], light["vertices"])
                    sh.glUniform1i(u["uNumbers"], 1 if light.get("palette") else 0)
                    if light.get("palette"):
                        sh.glActiveTexture(view.GL_TEXTURE0 + PALETTE_UNIT)
                        gl.glBindTexture(view.GL_TEXTURE_2D, light["palette"])
                    if mood is not model.get("mood"):
                        mood = model.get("mood")
                        set_mood(view, u, mood)
                    level_motion.bind(view, u, model)
                    sh.glUniform4f(u["uLightCentre"], *model.get("light_centre") or (0.0, 0.0, 0.0, 0.0))
                if flags.get("metal"):
                    sh.glUniform4f(u["uMetalSphere"], *model.get("metal_sphere") or (0.0, 0.0, 0.0, 0.0))
                view._draw_span(model, span, instances)
    finally:
        end_blend(view)
        gl.glDepthFunc(GL_LESS)
        for unit in (PALETTE_UNIT, SECOND_UNIT, level_motion.UNIT, 1, 0):
            sh.glActiveTexture(view.GL_TEXTURE0 + unit)
            gl.glBindTexture(view.GL_TEXTURE_2D, 0)
    if last:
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
    shells, stars = [], sky.get("stars")
    for i, shell in enumerate(sky["shells"]):
        if stars and i == stars["before"]:
            shells.append(dict(stars=stars["at"], fog=None))
        if len(shell["positions"]):
            shells.append(dict({k: np.ascontiguousarray(shell[k], np.float32) for k in ("positions", "uvs", "colours")},
                               faces=[(textures[t] if t is not None else 0, np.ascontiguousarray(tris, np.uint32))
                                      for t, tris in shell["faces"].items()],
                               slide=shell.get("slide"), turn=shell.get("turn"), blend=shell.get("blend", 0), fog=shell.get("fog"),
                               radius=float(np.linalg.norm(shell["positions"], axis=1).max())))
    return dict(textures=textures, shells=shells, seen=0.0, laps=0)


def sky_seconds(view, record):
    """The level clock without its return to 0, so that nothing in the sky jumps there. A clock set back by hand starts over."""
    now = view.game_time()
    if now < record["seen"]:
        if not view.animate_time:
            record["laps"] = 0
        elif record["seen"] - now > view.TIME_PERIOD / 2:
            record["laps"] += 1
    record["seen"] = now
    return now + record["laps"] * view.TIME_PERIOD


def star_quads(stars, textures, right, up):
    """A shell of ``stars``, dict(positions (n, 3), half (n,) half diagonals or sizes (n, 2) widths and heights, angles (n,), colours
    (n, 4), textures (n,) numbers in the sky's ``textures``): squares or rectangles facing the view, whose ``right`` and ``up`` are Y up like the positions."""
    import numpy as np
    cos, sin = np.cos(stars["angles"])[:, None], np.sin(stars["angles"])[:, None]
    right, down = np.asarray(right), -np.asarray(up)
    across, along = cos * right + sin * down, cos * down - sin * right
    if "sizes" in stars:   # to the first two corners
        width, height = stars["sizes"].T[..., None] / 2
        a, b = -width * across - height * along, width * across - height * along
    else:
        a, b = stars["half"][:, None] * across, stars["half"][:, None] * along
    places = stars["positions"]
    corners = np.stack([places + a, places + b, places - b, places - a], 1).reshape(-1, 3)
    tris = np.arange(len(places))[:, None] * 4 + (0, 1, 2, 1, 2, 3)
    return dict(positions=np.ascontiguousarray(corners, np.float32), uvs=np.tile(np.float32([(0, 0), (1, 0), (0, 1), (1, 1)]), (len(places), 1)),
                colours=np.ascontiguousarray(np.repeat(stars["colours"], 4, 0), np.float32),
                faces=[(textures[t], np.ascontiguousarray(tris[stars["textures"] == t], np.uint32)) for t in np.unique(stars["textures"])],
                slide=None, turn=None, blend=1, fog=None, radius=float(np.linalg.norm(corners, axis=1).max()))


def draw_sky(view):
    """The world's sky around the camera: no depth, before everything else."""
    from nwo.levels.viewport import BASIS, look_vectors, view_matrix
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
    middle, record = math.sqrt(view._near * view._far), view._world_sky
    forward, right, up = ((x, z, -y) for x, y, z in look_vectors(view._yaw, view._pitch))   # Y up, as BASIS has it
    moving = any(shell.get("stars") or shell["turn"] for shell in record["shells"])
    seconds = sky_seconds(view, record) if moving else 0.0
    try:
        for shell in record["shells"]:
            if shell["fog"] and not view.fog_enabled:
                continue
            if shell.get("stars"):
                shell = star_quads(shell["stars"](seconds), record["textures"], right, up)
            if not set_blend(view, shell["blend"], straight=True):
                continue
            gl.glPushMatrix()
            gl.glLoadMatrixf((ctypes.c_float * 16)(*view_matrix((0.0, 0.0, 0.0), view._yaw, view._pitch)))
            gl.glMultMatrixf((ctypes.c_float * 16)(*BASIS))
            gl.glScalef(*(middle / max(shell["radius"], 1e-6),) * 3)   # only a vertex's direction matters
            if shell["turn"]:
                (a, b, c), (d, e, f), (g, h, i) = shell["turn"](seconds, forward).tolist()
                gl.glMultMatrixf((ctypes.c_float * 16)(a, b, c, 0, d, e, f, 0, g, h, i, 0, 0, 0, 0, 1))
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
