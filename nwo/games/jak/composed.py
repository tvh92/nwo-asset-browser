"""The pictures the games draw while they run: the eyes of the characters, and in Jak II the skull gems of the metal heads.

Follows engine/gfx/foreground/eye.gc (``render-eyes``, ``merc-eye-anim``) for the eyes, which is the same in both games but for its
size, and goal_src/jak2/engine/gfx/texture/texture-anim-tables.gc (``*skull-gem-texture-anim-array*``) and texture-anim.gc for the
gems (ISC, Copyright (c) 2020-2026 OpenGOAL Team). Pictures are (height, width, 4) uint8 with the PS2's alpha, 128 opaque.
"""
from __future__ import annotations

import numpy as np

EYE_SIZE = 128                          # of a side; the games draw 32, and 64 in Jak II's films
OPEN = (0.0, 0.0, 0.0, 1.0, 1.0, 1.0)   # an eye without a clip that moves it, as ``anim.eyes`` gives it
GEM = 'skull-gem-dest'                  # the stand-in the game draws the gem's picture over
GEM_LAYERS = ('skull-gem-alpha-00', 'skull-gem-alpha-01', 'skull-gem-alpha-02')
GEM_SLOT = 14                           # of OpenGOAL's animated textures: the FR3 draws name it -(14 + 1)
# Jak's skin and hair by those numbers: pictures the game mixes from a normal and a dark one (``*darkjak-texture-anim-array*``, and
# oracle-texture.gc and intro-texture.gc in goal_src/jak2/levels). The stored picture of the name is the normal one.
SKIN = {0: 'jakbsmall-eyebrow', 1: 'jakbsmall-face', 2: 'jakbsmall-finger', 3: 'jakbsmall-hair',
        4: 'jak-orig-arm-formorph', 5: 'jak-orig-eyebrow-formorph', 7: 'jak-orig-finger-formorph',
        8: 'jakb-facelft', 9: 'jakb-facert', 10: 'jakb-hairtrans',
        13: 'jakb-eyebrow'}             # told by its triangles, which are those of number 5 on the same head
DARK, DARK_MODEL = '-dark', 'darkjak-highres'   # the ending of the dark pictures, and the model that turns dark in its films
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


def ahead(track):
    """The two states of eyes that look ahead with open lids: the sizes and the turn to each other that a clip's ``anim.eyes`` has.
    A model at rest plays no clip, so this is the viewer's choice."""
    middle = np.median(track, axis=0)
    turn, height = (middle[1, 0] - middle[0, 0]) / 2, middle[:, 1].mean()
    return tuple((side * turn, height, 0.0, *middle[number, 3:]) for number, side in enumerate((-1, 1)))


def eye(iris, pupil, lid, state=OPEN, right=False, size=EYE_SIZE):
    """An eye's picture. ``state``: one eye of ``anim.eyes``. The first texel of the iris's picture is the white; the lid is
    drawn over all of its rectangle, turned over for the right eye. A lid under 0 leaves the eye to blink, and is open here."""
    x, y = _grid(size)
    across, down, shut, iris_size, pupil_size, lid_size = state
    out = np.empty((size, size, 3))
    out[:] = iris[0, 0, :3]

    def square(picture, scale):
        """(which pixels, their colours) of a picture around the middle of the iris."""
        u, v = (x - 0.5 - across) / max(scale, 1e-6) + 0.5, (y - 0.5 - down) / max(scale, 1e-6) + 0.5
        inside = (u >= 0) & (u < 1) & (v >= 0) & (v < 1)
        return inside, sample(picture.astype(np.float64), u[inside], v[inside], wrap=False)
    inside, colour = square(iris, iris_size)
    out[inside] = colour[:, :3]
    inside, colour = square(pupil, pupil_size)
    cover = np.minimum(colour[:, 3:] / 128, 1)
    out[inside] = colour[:, :3] * cover + out[inside] * (1 - cover)
    top = (1 + shut if shut < 0 else shut) - 1
    v = (y - top) / max(lid_size, 1e-6)
    inside = (v >= 0) & (v < 1)
    out[inside] = sample(lid.astype(np.float64), (1 - x if right else x)[inside], v[inside], wrap=False)[:, :3]
    return np.dstack([np.clip(np.rint(out), 0, 255), np.full((size, size), 128)]).astype(np.uint8)
