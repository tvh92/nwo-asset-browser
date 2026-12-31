"""Drawing of the particles of a Jak and Daxter level: the sparks over its pools (``nwo.games.jak.sparks``), after the pools, and what its
actors launch (``nwo.games.jak.parts``), last.

As OpenGOAL's sprite3_3d shader and Sprite3.cpp do: a flat sprite faces the camera, one with a turn of its own lies in the level. They are
blended or add their light, know no fog, and one that covers less than a pixel of the console's picture is as much fainter; a flat one is then
drawn a pixel large. One close by is drawn at most twice as wide and high as it is far (``max-scale`` in engine/gfx/sprite/sprite.gc, 2048 of a
projection that has 1024 at a depth of 1). Those with a turn come first, and the rest by picture, in the order in which each first turns up.
"""
from __future__ import annotations

import ctypes

import numpy as np

from nwo.levels.jak_ocean import client_arrays, native_eye, zone_shown
from nwo.levels.vertex_lit import GL_CLAMP_TO_EDGE, _program

ZONE = "particles"
CORNERS = np.array(((0, 0), (1, 0), (1, 1), (0, 0), (1, 1), (0, 1)), np.float32)
VERTEX = """
#version 120
varying vec2 vUV; varying vec4 vColour;
uniform float uTurned;   // 1: gl_Normal is the way from the place to the corner, 0: the width, the turn and the height
void main() {            // gl_MultiTexCoord0.z: the sprite's area, or how much of its width lies before its place
    vec4 place = gl_ModelViewMatrix * gl_Vertex;
    vec2 pixels = vec2(192.0, 112.0) * gl_ProjectionMatrix[1][1] / max(-place.z, 1e-3);   // of a metre there, in 4:3 on 512 x 224
    vec2 size = gl_Normal.xz;
    vColour = gl_Color;
    vColour.a *= clamp((uTurned > 0.5 ? gl_MultiTexCoord0.z : size.x * size.y) * pixels.x * pixels.y, 0.0, 1.0);
    if (uTurned > 0.5) {
        place.xyz += mat3(gl_ModelViewMatrix) * gl_Normal;
    } else {
        size = clamp(size, vec2(1.0 / sqrt(pixels.x * pixels.y)), vec2(2.0 * max(-place.z, 1e-3))) * (gl_MultiTexCoord0.xy - vec2(gl_MultiTexCoord0.z, 0.5));
        float s = sin(gl_Normal.y), c = cos(gl_Normal.y);
        place.xy += vec2(c * size.x + s * size.y, s * size.x - c * size.y);      // the picture's first row is above: the console's y goes down
    }
    vUV = gl_MultiTexCoord0.xy;
    gl_Position = gl_ProjectionMatrix * place;
}
"""
FRAGMENT = """
#version 120
varying vec2 vUV; varying vec4 vColour;
uniform sampler2D uTex; uniform float uAdded;
void main() {
    vec4 colour = texture2D(uTex, vUV) * vColour;
    if (colour.a < 0.016) discard;
    colour = min(colour, vec4(1.0));
    gl_FragColor = vec4(colour.rgb * colour.a, uAdded > 0.5 ? 0.0 : colour.a);
}
"""
GL_MODELVIEW_MATRIX, GL_PROJECTION_MATRIX = 0x0BA6, 0x0BA7


def corners(rows, turned):
    """(places, sizes, colours, texture coordinates) of the corners, six a sprite, of the ``rows`` of ``Particles.sprites``."""
    each = rows.astype(np.float32).repeat(6, axis=0)
    uvs = np.tile(CORNERS, (len(rows), 1))
    if not turned:
        return each[:, :3], each[:, 3:6], each[:, 6:10], np.concatenate([uvs, each[:, 10:11]], 1)
    x, y, z = each[:, 10:13].T
    w = np.sqrt(np.abs(1 - x * x - y * y - z * z))
    across, down = (uvs[:, 0] - 0.5) * each[:, 3], (uvs[:, 1] - 0.5) * each[:, 5]
    ways = np.stack([(1 - 2 * (y * y + z * z)) * across + 2 * (x * z + y * w) * down, 2 * (x * y + z * w) * across + 2 * (y * z - x * w) * down,
                     2 * (x * z - y * w) * across + (1 - 2 * (x * x + y * y)) * down], 1)
    return each[:, :3], ways, each[:, 6:10], np.concatenate([uvs, each[:, 3:4] * each[:, 5:6]], 1)


def view_planes(view):
    """(4, 4) of the camera's sides in the game's axes, metres, that look inward."""
    from nwo.levels.viewport import frustum_planes
    projection, modelview = (np.zeros(16, np.float32) for _ in range(2))
    view._gl.glGetFloatv.argtypes = [ctypes.c_uint, ctypes.c_void_p]
    for matrix, name in ((projection, GL_PROJECTION_MATRIX), (modelview, GL_MODELVIEW_MATRIX)):
        view._gl.glGetFloatv(name, matrix.ctypes.data)
    return frustum_planes(projection, modelview)[:4]


def draw_parts(view):
    """The particles of the level's actors; everything else has been drawn."""
    parts = (view.world or {}).get("parts")
    if parts is None or not zone_shown(view, ZONE):
        return
    parts.advance(native_eye(view), view.game_time(), view_planes(view))
    draw(view, [parts])


def draw(view, sparks):
    """The particles of ``sparks``, each with its ``particles`` and ``pictures``."""
    from nwo.levels.jak_pools import upload
    from nwo.viewer.hig_effects import end_blend, set_blend
    held, found, pictures = view.world.setdefault("pools_drawn", {}), {}, {}
    for one in sparks:
        for look, rows in one.particles.sprites().items():
            found.setdefault(look, []).append(rows)
            pictures[look[0]] = one.pictures[look[0]]
    if not found:
        return
    for name in pictures:
        if name not in held:
            held[name] = upload(view, pictures[name], GL_CLAMP_TO_EDGE)
    gl, sh = view._gl, view._shading
    program, u = _program(view, "jak_sparks", VERTEX, FRAGMENT, {}, ("uTex", "uTurned", "uAdded"))
    with client_arrays(view, normals=True) as (pointer, _uint):
        sh.glUseProgram(program)
        sh.glUniform1i(u["uTex"], 0)
        sh.glActiveTexture(view.GL_TEXTURE0)
        gl.glEnable(view.GL_BLEND)
        for look in sorted(found, key=lambda look: not look[3]):
            name, blend, solid, turned = look
            if not set_blend(view, blend):
                continue
            arrays = [np.ascontiguousarray(array, np.float32) for array in corners(np.concatenate(found[look]), turned)]
            places, sizes, colours, uvs = arrays
            gl.glDepthMask(1 if solid else 0)
            sh.glUniform1f(u["uTurned"], float(turned))
            sh.glUniform1f(u["uAdded"], float(blend > 0))
            gl.glBindTexture(view.GL_TEXTURE_2D, held[name])
            gl.glVertexPointer(3, view.GL_FLOAT, 0, pointer(places))
            gl.glNormalPointer(view.GL_FLOAT, 0, pointer(sizes))
            gl.glColorPointer(4, view.GL_FLOAT, 0, pointer(colours))
            gl.glTexCoordPointer(3, view.GL_FLOAT, 0, pointer(uvs))
            gl.glDrawArrays(view.GL_TRIANGLES, 0, len(places))
        end_blend(view)
