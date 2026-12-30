"""Drawing of the sparks over the pools of a Jak and Daxter level (``nwo.games.jak.sparks``), after the pools.

As OpenGOAL's sprite3_3d shader does for flat sprites: they face the camera, add their light to what is there, know no fog, and one that
covers less than a pixel of the console's picture is drawn a pixel large and as much fainter.
"""
from __future__ import annotations

import numpy as np

from nwo.levels.jak_ocean import client_arrays
from nwo.levels.vertex_lit import GL_CLAMP_TO_EDGE, _program

CORNERS = np.array(((0, 0), (1, 0), (1, 1), (0, 0), (1, 1), (0, 1)), np.float32)
VERTEX = """
#version 120
varying vec2 vUV; varying vec4 vColour;
void main() {     // gl_Normal: the width, the turn and the height
    vec4 place = gl_ModelViewMatrix * gl_Vertex;
    vec2 pixels = vec2(192.0, 112.0) * gl_ProjectionMatrix[1][1] / max(-place.z, 1e-3);   // of a metre there, in 4:3 on 512 x 224
    vec2 size = gl_Normal.xz;
    vColour = gl_Color;
    vColour.a *= clamp(size.x * size.y * pixels.x * pixels.y, 0.0, 1.0);
    size = max(size, vec2(1.0 / sqrt(pixels.x * pixels.y))) * (gl_MultiTexCoord0.xy - 0.5);
    float s = sin(gl_Normal.y), c = cos(gl_Normal.y);
    place.xy += vec2(c * size.x + s * size.y, c * size.y - s * size.x);
    vUV = gl_MultiTexCoord0.xy;
    gl_Position = gl_ProjectionMatrix * place;
}
"""
FRAGMENT = """
#version 120
varying vec2 vUV; varying vec4 vColour;
uniform sampler2D uTex;
void main() { gl_FragColor = min(texture2D(uTex, vUV) * vColour, vec4(1.0)); }
"""


def draw(view, sparks):
    """The sparks of the pools that were just drawn."""
    from nwo.levels.jak_pools import upload
    held, found, pictures = view.world.setdefault("pools_drawn", {}), {}, {}
    for one in sparks:
        for name, rows in one.particles.sprites().items():
            found.setdefault(name, []).append(rows)
            pictures[name] = one.pictures[name]
    for name in found:
        if name not in held:
            held[name] = upload(view, pictures[name], GL_CLAMP_TO_EDGE)
    gl, sh = view._gl, view._shading
    program, u = _program(view, "jak_sparks", VERTEX, FRAGMENT, {}, ("uTex",))
    with client_arrays(view, normals=True) as (pointer, _uint):
        sh.glUseProgram(program)
        sh.glUniform1i(u["uTex"], 0)
        sh.glActiveTexture(view.GL_TEXTURE0)
        gl.glEnable(view.GL_BLEND)
        gl.glBlendFunc(view.GL_SRC_ALPHA, view.GL_ONE)
        gl.glDepthMask(0)
        for name, rows in found.items():
            rows = np.concatenate(rows).astype(np.float32).repeat(6, axis=0)
            places, sizes, colours = (np.ascontiguousarray(rows[:, part]) for part in (slice(0, 3), slice(3, 6), slice(6, 10)))
            corners = np.tile(CORNERS, (len(rows) // 6, 1))
            gl.glBindTexture(view.GL_TEXTURE_2D, held[name])
            gl.glVertexPointer(3, view.GL_FLOAT, 0, pointer(places))
            gl.glNormalPointer(view.GL_FLOAT, 0, pointer(sizes))
            gl.glColorPointer(4, view.GL_FLOAT, 0, pointer(colours))
            gl.glTexCoordPointer(2, view.GL_FLOAT, 0, pointer(corners))
            gl.glDrawArrays(view.GL_TRIANGLES, 0, len(rows))
        gl.glDepthMask(1)
