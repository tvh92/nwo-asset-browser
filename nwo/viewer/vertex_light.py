"""The Model tab's "Game vertex light": a PS2 Ratchet & Clank model as the console draws it, with its metal layer.

The rules are those of the level viewer (``nwo.levels.vertex_lit``, ``nwo.games.ps2.world``), here on a model that moves by its
skeleton: two directional lights of a level are added to a colour per vertex, in whole bytes, and the picture is texture x colour x
2 in display space, without a tonemap. ``payload['game_light']`` and the bytes per vertex come from ``nwo.games.ps2.model_light``.

The metal layer (materials with ``metal_layer``) is drawn over the body: a vertex's normal, turned to the line from the camera to
the object, looks up the level's chrome or glass map. In a level it fades out between 8 and 24 units away; here the camera stands
where the picture needs it, so the layer is always whole.
"""
from __future__ import annotations

import ctypes

from nwo.viewer.hig_effects import COLOUR_ATTRIBUTE, linked

KEY = 'vertex_light'
SOLID = 0.75   # nwo.levels.vertex_lit.SOLID: from this alpha on a texel writes depth
VERTEX = """
#version 120
uniform bool uSkin; uniform sampler2D uBoneTex; uniform float uBoneWidth;
attribute vec4 aJoints0; attribute vec4 aJoints1; attribute vec4 aWeights0; attribute vec4 aWeights1;
attribute vec4 aLightBytes;             // a colour, and how it is used: 0 lit, 1 as it is, 2 the metal layer
uniform vec4 uLightColour[2];           // w: the share a face turned away gets, 0 or below
uniform vec3 uLightWay[2];              // the way the light travels, Y up, in the model's axes
uniform vec3 uSphere;                   // the object's middle, in the payload's axes
varying vec2 vUV; varying vec3 vColour;
mat4 boneT(float j) {
    float x = j * 4.0 + 0.5;
    return mat4(texture2DLod(uBoneTex, vec2(x / uBoneWidth, 0.5), 0.0), texture2DLod(uBoneTex, vec2((x + 1.0) / uBoneWidth, 0.5), 0.0),
                texture2DLod(uBoneTex, vec2((x + 2.0) / uBoneWidth, 0.5), 0.0), texture2DLod(uBoneTex, vec2((x + 3.0) / uBoneWidth, 0.5), 0.0));
}
void main() {
    vec4 p = gl_Vertex; vec3 n = gl_Normal;
    if (uSkin && dot(aWeights0, vec4(1.0)) + dot(aWeights1, vec4(1.0)) > 1e-4) {
        mat4 t = boneT(aJoints0.x) * aWeights0.x + boneT(aJoints0.y) * aWeights0.y + boneT(aJoints0.z) * aWeights0.z + boneT(aJoints0.w) * aWeights0.w
               + boneT(aJoints1.x) * aWeights1.x + boneT(aJoints1.y) * aWeights1.y + boneT(aJoints1.z) * aWeights1.z + boneT(aJoints1.w) * aWeights1.w;
        p = gl_Vertex * t; n = (vec4(gl_Normal, 0.0) * t).xyz;
    }
    n = normalize(n);
    vec3 up = vec3(n.x, n.z, -n.y), sum = floor(aLightBytes.rgb * 255.0 + 0.5);   // the payload is in (x, -z, y)
    float use = floor(aLightBytes.a * 255.0 + 0.5);
    if (use != 1.0) {
        for (int i = 0; i < 2; i++) {
            float facing = -dot(up, uLightWay[i]);
            sum += floor((use > 1.5 ? 32.0 * max(facing, 0.0) : 128.0 * max(facing, facing * uLightColour[i].w)) * uLightColour[i].rgb);
        }
        sum = use > 1.5 ? mod(sum, 256.0) : clamp(sum, 0.0, 255.0);
    }
    vColour = sum / 128.0;
    vUV = gl_MultiTexCoord0.xy;
    vec4 view = gl_ModelViewMatrix * p;
    gl_Position = gl_ProjectionMatrix * view;
    if (use > 1.5) {
        vec3 c = mat3(gl_ModelViewMatrix) * n * vec3(1.0, -1.0, -1.0);   // the console's view: right, down, forward
        vec3 d = normalize((gl_ModelViewMatrix * vec4(uSphere, 1.0)).xyz) * vec3(1.0, -1.0, -1.0);
        c = vec3(c.x, d.z * c.y - d.y * c.z, d.y * c.y + d.z * c.z);
        vUV = vec2(d.z * c.x - d.x * c.z, c.y) * 0.5 + 0.5;
        vec4 nearer = gl_ProjectionMatrix * vec4(view.xyz * 0.998, 1.0);
        gl_Position.z = nearer.z / nearer.w * gl_Position.w;
    }
}
"""
FRAGMENT = """
#version 120
varying vec2 vUV; varying vec3 vColour;
uniform sampler2D uTex; uniform bool uHasTex; uniform bool uOpaque; uniform bool uMetal; uniform bool uSoft; uniform float uSolid;
void main() {
    vec4 texel = uHasTex ? texture2D(uTex, vUV) : vec4(1.0);
    float alpha = uOpaque ? 1.0 : clamp(texel.a, 0.0, 1.0);
    if ((alpha < uSolid || uMetal) != uSoft || alpha < 0.004) discard;
    gl_FragColor = vec4(min(texel.rgb * vColour, vec3(1.0)) * alpha, alpha);
}
"""
UNIFORMS = ('uSkin', 'uBoneTex', 'uBoneWidth', 'uLightColour[0]', 'uLightColour[1]', 'uLightWay[0]', 'uLightWay[1]', 'uSphere', 'uTex', 'uHasTex',
            'uOpaque', 'uMetal', 'uSoft', 'uSolid')
GL_ONE, GL_ONE_MINUS_SRC_ALPHA = 1, 0x0303


def shown(view):
    """Whether this frame is drawn in the game's own light: chosen, possible for this model, and in Shaded mode."""
    return bool(view.lighting == getattr(view, 'GAME_LIGHT', None) and (view._payload or {}).get('game_light') and view._mode == 'Shaded'
                and view.__dict__.get('lighting_enabled', True))


def visible(view, batches):
    """``batches`` without the metal layer where it is not drawn by its rule, unless it is all there is."""
    if shown(view):
        return batches
    entries = (view._payload or {}).get('textures') or {}
    return [b for b in batches if not (entries.get(b[0]) or {}).get('metal_layer')] or batches


def draw(view, index_array, batches, skin):
    from nwo.viewer import shading as s
    gl, sh, entries, light = view._gl, view._shading, view._gl_textures or {}, view._payload['game_light']
    program, u = linked(view, KEY, VERTEX, FRAGMENT, dict(s.ATTRIBUTES, aLightBytes=COLOUR_ATTRIBUTE), UNIFORMS)
    sh.glUseProgram(program)
    sh.glUniform1i(u['uSkin'], int(skin))
    sh.glUniform1i(u['uBoneTex'], s.BONE_TEXTURE_UNIT)
    sh.glUniform1f(u['uBoneWidth'], float(4 * (view._bone_count or 1)))
    for i, (colour, way) in enumerate(light['lights'] or [((0.0,) * 4, (0.0, -1.0, 0.0))] * 2):
        sh.glUniform4f(u[f'uLightColour[{i}]'], *colour)
        sh.glUniform3f(u[f'uLightWay[{i}]'], *way)
    x, y, z = light['sphere'][:3] if light.get('sphere') else (0.0, 0.0, 0.0)
    sh.glUniform3f(u['uSphere'], *((x, -z, y) if light.get('sphere') else view._bounds[0]))
    sh.glUniform1i(u['uTex'], 0)
    sh.glUniform1f(u['uSolid'], SOLID)
    sh.glActiveTexture(view.GL_TEXTURE0)
    gl.glBlendFunc.argtypes, gl.glDepthMask.argtypes = [ctypes.c_uint, ctypes.c_uint], [ctypes.c_ubyte]
    try:
        for soft in (False, True):
            sh.glUniform1i(u['uSoft'], int(soft))
            if soft:
                gl.glEnable(view.GL_BLEND)
                gl.glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA)
                gl.glDepthMask(0)
            for slot, first, count in sorted(batches, key=lambda b: bool((entries.get(b[0]) or {}).get('metal_layer'))):
                entry = entries.get(slot) or {}
                metal, texture = bool(entry.get('metal_layer')), entry.get('_c')
                if metal and not (soft and texture):
                    continue
                gl.glBindTexture(view.GL_TEXTURE_2D, texture[0] if texture else 0)
                sh.glUniform1i(u['uHasTex'], int(bool(texture)))
                sh.glUniform1i(u['uOpaque'], int(bool(entry.get('opaque_blend'))))
                sh.glUniform1i(u['uMetal'], int(metal))
                view._draw_range(index_array, first, count)
    finally:
        gl.glDepthMask(1)
        gl.glDisable(view.GL_BLEND)


__all__ = ['draw', 'shown', 'visible']
