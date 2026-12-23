"""Scenery that sways in the wind, in levels lit per vertex (nwo.levels.vertex_lit): the rule of the PS2 games.

The rule follows OpenRAC (https://github.com/OpenRAC/OpenRAC, ``port/assets/geometry/shrub.cpp`` ``wind_sway`` and
``docs/engine/formats/SHRUB_SKY.md``, MIT, Copyright (c) 2026 Krystof "Lynder063" Malinda). The same instructions, constants and
sine table are in the level programs of all four games.

A model leans by a share of its own height: a gust plus a smaller circle, both from a table of 256 sines stepped once a
frame. Mode 1 is half as strong as mode 2. It fades out with the distance from the camera and is gone after 77 units.
Every step repeats after 512 frames, so nothing jumps where the viewer's clock starts again (1024 seconds, at 50 or 60 frames).

The fourth number of an instance matrix's last row, 1 otherwise, holds the mode and the phase (``code``). The level's world names
what sways: ``sway``: dict(rate: frames a second, models: {path}).
"""
from __future__ import annotations

PHASES = 512
REACH = 6000.0   # the distance squared at which nothing moves
UNIFORMS = ("uSway",)
VERTEX = """
uniform int uSway;     // the frame, -1 where nothing sways
float swaySine(int i) {
    float a = -127.0 * sin(float(i & 255) * 0.0245436926);
    return sign(a) * floor(abs(a) + 0.005) / 128.0;
}
vec3 swayed(vec3 p, vec4 origin) {   // Y up; the games' x is z here and their y is x
    int code = int(origin.w + 0.5) - 1, mode = code / 512, phase = code % 512;
    if (uSway < 0 || mode == 0) return p;
    vec3 to = gl_ModelViewMatrix[3].xyz * mat3(gl_ModelViewMatrix) + origin.xyz;   // from the camera
    float k = 1.0 - dot(to, to) / 6000.0;
    if (k <= 0.0) return p;
    int u = phase * 67 + uSway, w = phase * 123 + uSway * mode;
    float gust = (swaySine(u) * swaySine(u / 2) * 0.2 + 0.8) * 0.1;
    vec2 lean = vec2(swaySine(w + 64) * 0.02 + gust, swaySine(w / 2) * 0.02) * k * (mode == 1 ? 0.5 : 1.0);
    float height = p.y - origin.y;
    return p + vec3(lean.y * height, 0.0, lean.x * height);
}
"""


def code(mode, phase):
    """An instance's fourth number: ``mode`` 0 (still), 1 or 2."""
    return 1.0 + mode * PHASES + phase % PHASES if mode else 1.0


def sways(view, model):
    return model["path"] in ((view.world or {}).get("sway") or {}).get("models", ())


def bind(view, u, model):
    """Hand the bound program the wind's frame. Only a swaying model asks for the clock, so other levels stay idle."""
    frame = int(view.game_time() * view.world["sway"]["rate"] + 1e-3) if sways(view, model) else -1
    view._shading.glUniform1i(u["uSway"], frame)
