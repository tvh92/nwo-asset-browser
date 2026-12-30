"""The picture Jak II draws while it runs for the skull gems of the metal heads.

Follows goal_src/jak2/engine/gfx/texture/texture-anim-tables.gc (``*skull-gem-texture-anim-array*``) and texture-anim.gc (ISC,
Copyright (c) 2020-2026 OpenGOAL Team). Pictures are (height, width, 4) uint8 with the PS2's alpha, 128 opaque.
"""
from __future__ import annotations

import numpy as np

GEM = 'skull-gem-dest'                  # the stand-in the game draws the gem's picture over
GEM_LAYERS = ('skull-gem-alpha-00', 'skull-gem-alpha-01', 'skull-gem-alpha-02')
GEM_SLOT = 14                           # of OpenGOAL's animated textures: the FR3 draws name it -(14 + 1)
GEM_SIZE = 32
GEM_TICKS, TICKS = 300.0, 300.0         # the length of its loop, and what the game counts in a second
# Of each layer: its colour, and the middle of the part of its picture that shows, at the start and at the end of the loop.
GEM_MOVES = (((1.0, 1.0, 1.0), (0.5, 0.0), (0.5, 1.0)),
             ((0.6, 0.6, 0.6), (2.0, 1.0), (0.0, 0.0)),
             ((0.6, 0.6, 0.6), (0.0, 0.0), (2.0, 2.0)))


def sample(picture, x, y, wrap):
    """The picture (floats) between its texels at the places ``x``, ``y``, 0 to 1 across it. ``wrap``: whether it repeats, or
    (across, down)."""
    wrap_x, wrap_y = wrap if isinstance(wrap, tuple) else (wrap, wrap)
    height, width = picture.shape[:2]
    x, y = np.asarray(x) * width - 0.5, np.asarray(y) * height - 0.5
    left, top = np.floor(x).astype(int), np.floor(y).astype(int)
    across, down = (x - left)[..., None], (y - top)[..., None]

    def texel(column, row):
        return picture[row % height if wrap_y else row.clip(0, height - 1), column % width if wrap_x else column.clip(0, width - 1)]
    return ((texel(left, top) * (1 - across) + texel(left + 1, top) * across) * (1 - down)
            + (texel(left, top + 1) * (1 - across) + texel(left + 1, top + 1) * across) * down)


def _grid(size):
    at = (np.arange(size) + 0.5) / size
    return np.meshgrid(at, at)


def gem(layers, seconds=0.0, size=GEM_SIZE):
    """The skull gem's picture: its three ``layers``, sliding over each other, added up."""
    x, y = _grid(size)
    share, total = seconds * TICKS % GEM_TICKS / GEM_TICKS, np.zeros((size, size, 3))
    for picture, (colour, start, end) in zip(layers, GEM_MOVES, strict=True):
        middle = np.add(np.multiply(start, 1 - share), np.multiply(end, share))
        found = sample(picture.astype(np.float64), x + middle[0] - 0.5, y + middle[1] - 0.5, wrap=True)
        total += found[..., :3] * colour * np.minimum(found[..., 3:] / 128, 1)
    return np.dstack([np.clip(np.rint(total), 0, 255), np.full((size, size), 128)]).astype(np.uint8)
