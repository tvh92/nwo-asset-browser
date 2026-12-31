"""Drawing of the pools of a Jak and Daxter level (``nwo.games.jak.pools``) with the "Game vertex light".

The world's ``pools`` are ``nwo.games.jak.pools.Pool`` and ``falls.Fall``; their sparks come last (``jak_sparks``). Like the game's characters they come after the level: first the opaque ones (mud, lava,
dark eco), then the water, the farthest first. Each is the game's two passes in one draw: the picture in the light and the fog, then the shine
added by the alpha the first left in the frame (merc2 and emerc in OpenGOAL's game/graphics/opengl_renderer/shaders). The place in the shine's
picture is the look from the camera, seen from where the surface's normal is straight ahead, and is computed at the vertices as there.
"""
from __future__ import annotations

import numpy as np

from nwo.levels import jak_sparks
from nwo.levels.jak_ocean import client_arrays, native_eye, replace_pixels, zone_shown
from nwo.levels.vertex_lit import FOG, FOG_UNIFORMS, GL_CLAMP_TO_EDGE, GL_REPEAT, _pixels, _program, delete_textures, set_fog

ZONE = "pools"
REST = 300.0                 # metres from which a pool of the one world stands still, without sparks
ROOM = 10.0                  # metres around a pool for its waves and sparks
BLANK = np.zeros((1, 1, 4), np.uint8)
GL_LINEAR_MIPMAP_LINEAR, GL_GENERATE_MIPMAP = 0x2703, 0x8191
VERTEX = """
#version 120
varying vec2 vUV; varying vec4 vColour; varying float vDistance; varying vec2 vShine;
void main() {
    vec4 place = gl_ModelViewMatrix * gl_Vertex;
    vUV = gl_MultiTexCoord0.xy; vColour = gl_Color; vDistance = -place.z;
    // In the game's camera x is to the left and z ahead.
    vec3 back = normalize(place.xyz) * vec3(1.0, -1.0, 1.0);
    vec3 turn = normalize(mat3(gl_ModelViewMatrix) * gl_Normal) * vec3(-1.0, 1.0, -1.0) - vec3(0.0, 0.0, 1.0);
    vec3 seen = back + turn * dot(back, turn) / min(turn.z, -1e-6);
    vShine = 0.5 - 0.5 * seen.xy;
    gl_Position = gl_ProjectionMatrix * place;
}
"""
FRAGMENT = """
#version 120
varying vec2 vUV; varying vec4 vColour; varying float vDistance; varying vec2 vShine;
uniform sampler2D uTex; uniform sampler2D uShineTex;
uniform vec3 uShine;         // its colour, 1 a whole
uniform float uBlended;
""" + FOG + """
void main() {
    vec4 colour = min(texture2D(uTex, vUV) * vColour, vec4(1.0));
    vec3 shine = min(texture2D(uShineTex, vShine).rgb * uShine, vec3(1.0)) * colour.a;
    float cover = mix(1.0, colour.a, uBlended);
    gl_FragColor = vec4(fogged(colour.rgb, vDistance, false) * cover + shine, cover);
}
"""
UNIFORMS = ("uTex", "uShineTex", "uShine", "uBlended", *FOG_UNIFORMS)


def upload(view, pixels, edge):
    height, width = pixels.shape[:2]
    name, gl = _pixels(view, width, height, None), view._gl
    gl.glBindTexture(view.GL_TEXTURE_2D, name)
    for parameter, value in ((view.GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR), (view.GL_TEXTURE_MAG_FILTER, view.GL_LINEAR),
                             (view.GL_TEXTURE_WRAP_S, edge), (view.GL_TEXTURE_WRAP_T, edge), (GL_GENERATE_MIPMAP, 1)):
        gl.glTexParameteri(view.GL_TEXTURE_2D, parameter, value)
    replace_pixels(view, pixels)
    gl.glBindTexture(view.GL_TEXTURE_2D, 0)
    return name


def _textures(view, pool):
    """(picture, shine) of a pool"""
    held = view.world.setdefault("pools_drawn", {})
    out = []
    for pixels, edge in ((pool.picture, GL_REPEAT), (BLANK if pool.shine_picture is None else pool.shine_picture, GL_CLAMP_TO_EDGE)):
        key = id(pixels), edge
        if key not in held:
            held[key] = upload(view, pixels, edge)
        out.append(held[key])
    return out


def rests(view, pool, eye):
    return view.world.get("around") is not None and pool.distance(eye) > REST


def surface(view, pool, eye, seconds):
    """``Pool.surface`` as the driver takes it, kept while the pool rests."""
    held = view.world.setdefault("pools_resting", {})
    if not rests(view, pool, eye):
        held.pop(id(pool), None)
    elif id(pool) in held:
        return held[id(pool)]
    found = [np.ascontiguousarray(a, np.float32) for a in pool.surface(eye, seconds)]
    if rests(view, pool, eye):
        held[id(pool)] = found
    return found


def in_view(view, pools, eye, seconds):
    """The pools of which something can be in the picture. One that is not is left alone, and its sparks catch up when it is again."""
    planes, held = jak_sparks.view_planes(view), view.world.setdefault("pools_reach", {})
    pools = list(pools)
    for pool in pools:
        if id(pool) not in held:
            places = pool.surface(eye, seconds)[0]
            middle = (places.min(0) + places.max(0)) / 2
            held[id(pool)] = middle, float(np.linalg.norm(places - middle, axis=1).max()) + ROOM
    middles, reaches = (np.array([held[id(pool)][part] for pool in pools]) for part in (0, 1))
    inside = (middles @ planes[:, :3].T + planes[:, 3] >= -reaches[:, None]).all(axis=1)
    return [pool for pool, shown in zip(pools, inside.tolist()) if shown]


def draw(view):
    """All pools that are shown; the level has been drawn."""
    pools = (view.world or {}).get("pools")
    if not pools or not zone_shown(view, ZONE):
        return
    eye, seconds = native_eye(view), view.game_time()
    shown = sorted((pool for pool in in_view(view, pools, eye, seconds) if not pool.hidden(eye)), key=lambda pool: (pool.blended, -pool.distance(eye)))
    gl, sh = view._gl, view._shading
    program, u = _program(view, "jak_pools", VERTEX, FRAGMENT, {}, UNIFORMS)
    textures, sparkling = [_textures(view, pool) for pool in shown], []
    with client_arrays(view, normals=True) as (pointer, uint):
        sh.glUseProgram(program)
        sh.glUniform1i(u["uTex"], 0)
        sh.glUniform1i(u["uShineTex"], 1)
        set_fog(view, u)
        for pool, names in zip(shown, textures):
            positions, normals, colours = surface(view, pool, eye, seconds)
            if pool.sparks and not rests(view, pool, eye):
                pool.sparks.advance(pool, eye, seconds, positions, still=not view.clock_free())
                sparkling.append(pool.sparks)
            uvs, tris = np.ascontiguousarray(pool.uvs(seconds), np.float32), np.ascontiguousarray(pool.tris, np.uint32)
            for unit, name in ((1, names[1]), (0, names[0])):
                sh.glActiveTexture(view.GL_TEXTURE0 + unit)
                gl.glBindTexture(view.GL_TEXTURE_2D, name)
            if pool.blended:
                gl.glEnable(view.GL_BLEND)
                gl.glBlendFunc(view.GL_ONE, view.GL_ONE_MINUS_SRC_ALPHA)
            sh.glUniform3f(u["uShine"], *pool.shine_colour(eye))
            sh.glUniform1f(u["uBlended"], float(pool.blended))
            gl.glVertexPointer(3, view.GL_FLOAT, 0, pointer(positions))
            gl.glNormalPointer(view.GL_FLOAT, 0, pointer(normals))
            gl.glTexCoordPointer(2, view.GL_FLOAT, 0, pointer(uvs))
            gl.glColorPointer(4, view.GL_FLOAT, 0, pointer(colours))
            gl.glDrawElements(view.GL_TRIANGLES, tris.size, uint, pointer(tris))
    if sparkling:
        jak_sparks.draw(view, sparkling)


def release(view, world):
    """Free the textures of a world's pools; the context is current."""
    held = (world or {}).pop("pools_drawn", None)
    if held:
        delete_textures(view, list(held.values()))
