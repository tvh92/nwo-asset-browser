"""The sky of Jak and Daxter: its roof, two layers of clouds, the sun and what lies under the horizon, for the level viewer's sky.

Follows goal_src/jak1/engine/gfx/sky/sky-tng.gc (``sky-roof-polygons``, ``sky-tng-setup-cloud-layer``, ``render-sky-tng``,
``make-sky-textures``, ``update-sky-tng-data``) and ``group-sun`` in engine/gfx/mood/weather-part.gc (ISC, Copyright (c) 2020-2026
OpenGOAL Team). The colours come from the level's own textures, eight for the times of the day, and its mood (``goal.py``).

Only a direction counts in it; places are in the game's axes, Y up. Not here: the stars, the green sun and the moon of the night.
"""
from __future__ import annotations

import math

import numpy as np

ROOF, APEX = 10000.0, 2500.0     # metres: the corners on the horizon, the point overhead
CLOUDS = ((0.0, 0.0, (20, 20, 20), (16, 32)),               # sines of the inner and the outer square's turn, colour of 128 a whole,
          (0.05584, 0.01396, (20, 20, 30), (-21, 42)))      # the slide in 65536ths of the texture for a sixtieth of a second
OUTER, INNER = 22.0, 2.0         # half sides of the clouds' squares: on the horizon, and overhead at height 1
FIRST, LAST = -4.0, 5.0          # texture coordinates of the outer square
CLOUD_QUADS = ((0, 1, 9, 8), (1, 2, 10, 9), (2, 3, 11, 10), (3, 0, 8, 11), (8, 9, 5, 4), (9, 10, 6, 5), (10, 11, 7, 6), (11, 8, 4, 7), (4, 5, 6, 7))
# The sun's sprites: width and height in metres, share of its colour, turn in degrees for a sixtieth of a second.
SUN = ((1200.0, 1200.0, 1.0, 0.0), (2800.0, 2200.0, 0.25, -0.05), (2200.0, 2800.0, 0.25, 0.05))
SUN_TEXTURES = 'textures/effects/middot', 'textures/effects/starflash2'


class Picture:
    """What the level viewer's sky asks of a texture."""

    def __init__(self, pixels):
        self.pixels = pixels
        self.height, self.width = pixels.shape[:2]

    def rgba(self):
        return self.pixels


def _whole(colours):
    """An RGBA picture without holes from (h, w, 3) numbers."""
    return Picture(np.dstack([np.clip(colours, 0, 255).astype(np.uint8), np.full(colours.shape[:2], 255, np.uint8)]))


def textures(level):
    """([the eight sky textures], the clouds) of an FR3 level, stored pixels; KeyError without them."""
    found = {}
    for texture in level.textures:
        base, _dash, number = texture.name.rpartition('-')
        if base.endswith('-sky') and number.isdigit():
            found[int(number)] = texture.pixels
        elif texture.name.endswith('-clouds'):
            found['clouds'] = texture.pixels
    if len(found) < 9:
        raise KeyError('the level has not all of its sky textures')
    return [found[i] for i in range(8)], found['clouds']


def roof_picture(skies, weights):
    """The mix of the sky textures, with its edge repeated once around it: the viewer's sky repeats textures, and the game clamps this one."""
    mixed = sum(np.floor(sky[..., :3].astype(np.float32) * math.floor(share * 128 + 0.5) / 128) for sky, share in zip(skies, weights) if share)
    return _whole(np.pad(mixed, ((1, 1), (1, 1), (0, 0)), 'edge'))


def _shell(positions, uvs, colours, faces, **more):
    return dict(positions=np.array(positions, np.float32), uvs=np.array(uvs, np.float32), colours=np.array(colours, np.float32), faces=faces, **more)


def pyramid(height, texture, colour, size):
    """Four triangles from the horizon to a point over or under the camera. ``size``: of the texture without its added edge."""
    corners = [(0, 0, -ROOF), (ROOF, 0, 0), (0, 0, ROOF), (-ROOF, 0, 0), (0, height, 0)]
    uvs = (np.array([(0, 0), (1, 0), (1, 1), (0, 1), (0.5, 0.5)]) * size + 1) / (size + 2)
    return _shell(corners, uvs, [(*colour, 1.0)] * 5, {texture: np.array([(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)])})


def cloud_layer(inner, outer, colour, slide, texture):
    """The nine quads of a layer. They fade out toward the horizon and are added to what is behind them."""
    points = np.zeros((12, 9))      # x, y, z, s, t, r, g, b, a
    signs = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)])
    for first, half, sine, height, alpha in ((0, OUTER, outer, 0.0, 0.0), (4, INNER, inner, 1.0, 1.0)):
        x, z = (signs * half).T
        cosine = math.sqrt(1 - sine ** 2)
        points[first:first + 4, 0], points[first:first + 4, 1], points[first:first + 4, 2] = x * cosine + z * sine, height, z * cosine - x * sine
        points[first:first + 4, 3:5] = FIRST + (signs * half + OUTER) / (2 * OUTER) * (LAST - FIRST)
        points[first:first + 4, 5:] = [c / 128 for c in colour] + [alpha]
    points[8:] = (points[:4] + points[4:8]) / 2
    points[8:, 8] = 1.0
    quads = np.array(CLOUD_QUADS)
    rate = [step * 60 / 65536 for step in slide]
    return _shell(points[:, :3], points[:, 3:5], points[:, 5:], {texture: np.concatenate([quads[:, (0, 1, 2)], quads[:, (0, 2, 3)]])},
                  blend=1, slide=lambda seconds: tuple(step * seconds % 1 for step in rate))


def sun_sprites(sun, first):
    """The clock -> what ``vertex_lit.star_quads`` takes. ``first``: the number of the first of ``SUN_TEXTURES``."""
    place, colour, alpha = sun

    def at(seconds):
        return dict(positions=np.array([place] * len(SUN)), sizes=np.array([row[:2] for row in SUN]),
                    angles=np.radians([row[3] * 60 * seconds % 360 for row in SUN]),
                    colours=np.array([(*(c * row[2] for c in colour), alpha) for row in SUN]), textures=np.array([first, first + 1, first + 1]))
    return at


def read_sky(level, light, picture):
    """The level viewer's sky of an FR3 level in this ``goal.Light``. ``picture``: a texture's path -> its RGBA pixels, alpha 255 a whole."""
    skies, clouds = textures(level)
    pictures = [roof_picture(skies, light.sky_weights), _whole(clouds[..., :3])]
    shells = [pyramid(APEX, 0, (1.0, 1.0, 1.0), skies[0].shape[0])]
    shells += [cloud_layer(*layer, 1) for layer in CLOUDS]
    shells.append(pyramid(-ROOF, None, light.below, 1))
    sky = dict(textures=pictures, shells=shells, repeat=True)
    if light.sun:
        sky['stars'] = dict(before=3, at=sun_sprites(light.sun, len(pictures)))
        pictures += [Picture(picture(path)) for path in SUN_TEXTURES]
    return sky
