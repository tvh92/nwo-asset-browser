"""Drawing of the particles of a Jak and Daxter level: the sparks over its pools (``nwo.games.jak.sparks``), after the pools, and what its
actors launch (``nwo.games.jak.parts``), last.

As OpenGOAL's sprite3_3d shader and Sprite3.cpp do: a flat sprite faces the camera, one with a turn of its own lies in the level. They are
blended or add their light, know no fog, and one that covers less than a pixel of the console's picture is as much fainter; a flat one is then
drawn a pixel large. One close by is drawn at most twice as wide and high as it is far (``max-scale`` in engine/gfx/sprite/sprite.gc, 2048 of a
projection that has 1024 at a depth of 1). Those with a turn come first, and the rest by picture, in the order in which each first turns up.

Before them comes the shimmer of heat (engine/gfx/sprite/sprite-distort.gc and OpenGOAL's sprite_distort shaders): a polygon that faces the camera
and shows a copy of the picture so far, in which a ring around the middle shows what lies nearer to it or further out.
"""
from __future__ import annotations

import ctypes

import numpy as np

from nwo.levels.jak_ocean import client_arrays, native_eye, zone_shown
from nwo.levels.vertex_lit import GL_CLAMP_TO_EDGE, GL_COLOR_ARRAY, GL_RGBA8, _pixels, _program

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
BEND_VERTEX = """
#version 120
varying vec2 vUV;
void main() {            // gl_Normal: the way to the corner, and its ring: 0 the middle, 1 the inner, 2 the outer. gl_MultiTexCoord0: ``Particles.bends``
    vec4 place = gl_ModelViewMatrix * gl_Vertex, middle = gl_ProjectionMatrix * place;
    vec3 radii = gl_MultiTexCoord0.xyz * min(1.0, -place.z / 8.0 / max(gl_MultiTexCoord0.x, 1e-6));      // 128 of the console's 1024 at a depth of 1
    vec2 ways = gl_Normal.z > 1.5 ? radii.xx : gl_Normal.z > 0.5 ? radii.yz : vec2(0.0);
    vec4 shown = gl_ProjectionMatrix * vec4(place.xy + gl_Normal.xy * ways.y, place.zw);
    vUV = shown.xy / shown.w * 0.5 + 0.5;
    gl_Position = gl_ProjectionMatrix * vec4(place.xy + gl_Normal.xy * ways.x, place.zw);
    if (any(greaterThan(abs(middle.xyz), middle.www))) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);           // only with its middle in view
}
"""
BEND_FRAGMENT = """
#version 120
varying vec2 vUV;
uniform sampler2D uPicture;
void main() { gl_FragColor = vec4(texture2D(uPicture, vUV).rgb, 1.0); }
"""
GL_MODELVIEW_MATRIX, GL_PROJECTION_MATRIX = 0x0BA6, 0x0BA7
GL_VIEWPORT = 0x0BA2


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


def polygon(sides):
    """(9 * sides, 3): the triangles of a polygon of two rings; for each corner the way to it, x and y, and its ring."""
    angle = 2 * np.pi * np.arange(sides + 1) / sides
    ways = np.stack([np.sin(angle), -np.cos(angle)], 1)
    a, b, middle = ways[:-1], ways[1:], np.zeros((sides, 2))
    rows = [np.concatenate([way, np.full((sides, 1), ring)], 1) for way, ring in ((a, 2), (b, 2), (a, 1), (b, 2), (a, 1), (b, 1), (a, 1), (b, 1), (middle, 0))]
    return np.stack(rows, 1).reshape(-1, 3).astype(np.float32)


def draw_bends(view, rows):
    """The shimmer of ``rows`` of ``Particles.bends``, all from one copy of the picture so far."""
    gl, sh, held = view._gl, view._shading, view.world.setdefault("pools_drawn", {})
    places, ways, radii = [], [], []
    for sides in np.unique(rows[:, 6]).astype(int):
        some, shape = rows[rows[:, 6] == sides], polygon(sides)
        places.append(some[:, :3].repeat(len(shape), axis=0))
        radii.append(some[:, 3:6].repeat(len(shape), axis=0))
        ways.append(np.tile(shape, (len(some), 1)))
    arrays = [np.ascontiguousarray(np.concatenate(part), np.float32) for part in (places, ways, radii)]
    frame = (ctypes.c_int * 4)()
    gl.glGetIntegerv.argtypes = [ctypes.c_uint, ctypes.c_void_p]
    gl.glGetIntegerv(GL_VIEWPORT, frame)
    if "picture" not in held:
        held["picture"] = _pixels(view, 1, 1, None)
    program, u = _program(view, "jak_bends", BEND_VERTEX, BEND_FRAGMENT, {}, ("uPicture",))
    with client_arrays(view, normals=True) as (pointer, _uint):
        sh.glUseProgram(program)
        sh.glUniform1i(u["uPicture"], 0)
        sh.glActiveTexture(view.GL_TEXTURE0)
        gl.glBindTexture(view.GL_TEXTURE_2D, held["picture"])
        gl.glCopyTexImage2D.argtypes = [ctypes.c_uint, ctypes.c_int, ctypes.c_uint] + [ctypes.c_int] * 5
        gl.glCopyTexImage2D(view.GL_TEXTURE_2D, 0, GL_RGBA8, *frame, 0)
        for parameter in (view.GL_TEXTURE_MIN_FILTER, view.GL_TEXTURE_MAG_FILTER):
            gl.glTexParameteri(view.GL_TEXTURE_2D, parameter, view.GL_LINEAR)
        gl.glDisable(view.GL_BLEND)
        gl.glDepthMask(0)
        gl.glVertexPointer(3, view.GL_FLOAT, 0, pointer(arrays[0]))
        gl.glNormalPointer(view.GL_FLOAT, 0, pointer(arrays[1]))
        gl.glTexCoordPointer(3, view.GL_FLOAT, 0, pointer(arrays[2]))
        gl.glDisableClientState(GL_COLOR_ARRAY)
        gl.glDrawArrays(view.GL_TRIANGLES, 0, len(arrays[0]))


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
    levels = parts if isinstance(parts, list) else [parts]      # a list in the one world
    for one in levels:
        one.advance(native_eye(view), view.game_time(), view_planes(view), still=not view.clock_runs())
    bent = [rows for rows in (one.particles.bends() for one in levels) if len(rows)]
    if bent:
        draw_bends(view, np.concatenate(bent))
    draw(view, levels)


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
