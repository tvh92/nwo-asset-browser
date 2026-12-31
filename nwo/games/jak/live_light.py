"""The stored light of Jak and Daxter's levels that changes with the clock and the camera: now that of the Lost Precursor City.

Follows ``update-mood-sunken``, ``update-mood-light`` and ``update-mood-caustics`` in goal_src/jak1/engine/gfx/mood/mood.gc, ``set-fade!`` in
engine/gfx/mood/time-of-day.gc and what calls it in levels/sunken/sunken-water.gc (ISC, Copyright (c) 2020-2026 OpenGOAL Team). The numbers of
their calls are read from the install.

A level's vertices name colours of which eight palettes hold a version. Here the first two are the hour's, one is of lamps that swell and fade,
four are of light that ripples through water, each in turn, and one is of the electrified water nearest to the camera that switches on and off.
Water that is always deadly lights nothing. A vertex keeps the number of its colour, and the viewer mixes the palettes anew for a picture.
"""
from __future__ import annotations

import math

import numpy as np

from nwo.games.jak.goal import parse

STEPS = 60                   # a second
BRIGHTEST = 1.993            # of a fade
WATER_FADE = 'levels/sunken/sunken-water.gc'
MOODS = ('update-mood-sunken',)


def _calls(form, found):
    """{function: its arguments} of the calls in a form."""
    if isinstance(form, list) and form:
        if isinstance(form[0], str):
            found.setdefault(form[0], form[1:])
        for part in form:
            _calls(part, found)
    return found


class LiveLight:
    """The weights of a level's palettes. ``pools``: its ``pools.Pool``."""

    def __init__(self, folder, light, pools):
        form = next(form for form in parse((folder / 'engine/gfx/mood/mood.gc').read_text(encoding='utf-8')) if form[:2] == ['defun', light.mood])
        calls = _calls(form, {})
        _mood, palette, _state, _clock, middle, reach, _hour, ahead = calls['update-mood-light']
        self.lamps = int(palette), float(middle), float(reach), int(ahead)
        self.ripples = int(calls['update-mood-caustics'][1])
        water = _calls(parse((folder / WATER_FADE).read_text(encoding='utf-8')), {})['set-fade!']
        self.water = int(water[1])
        self.pools = [pool for pool in pools if getattr(pool, 'period', None)]
        # ``update-mood-palette`` rounds the mix of two snapshots to 64ths.
        self.hour = [math.floor(weight * 64 + 0.5) / 64 for weight in light.weights]

    def weights(self, eye, seconds):
        """For a camera at ``eye``, metres."""
        frame, out = int(seconds * STEPS), list(self.hour)
        palette, middle, reach, ahead = self.lamps
        out[palette] = middle + reach * math.cos((frame + ahead & 255) / 128 * 2 * math.pi)
        turn, share = frame >> 3 & 3, (frame & 7) / 8
        out[self.ripples + (turn - 1 & 3)], out[self.ripples + turn] = 1 - share, share
        if self.pools:
            pool = min(self.pools, key=lambda pool: float(np.linalg.norm(pool.place - eye)))
            out[self.water] = min(max(pool.danger(seconds), 0.0), BRIGHTEST)
        return tuple(out)


def read_live(folder, light, pools):
    """The ``LiveLight`` of a level, None for one whose light stands still here."""
    return LiveLight(folder, light, pools) if light.mood in MOODS else None


class Mix:
    """The colours of a model, by number: which of a tree's, times what, or a whole one for a decal."""

    light = None      # the ``LiveLight`` it follows

    def __init__(self, palettes, keys, mix):
        """``palettes``: (8, colours, 4) bytes; ``keys``: (vertices, 5) of a colour's number, 0 or a tint of three bytes, 1 for a whole one."""
        rows, self.index = np.unique(keys, axis=0, return_inverse=True)
        self.index = self.index.reshape(-1).astype(np.int64)
        self.palettes, self.tints, self.whole, self.mix = palettes[:, rows[:, 0]], rows[:, 1:4], rows[:, 4] > 0, mix

    def colours(self, weights):
        """(colours, 4) bytes"""
        return self.mix(self.palettes, weights, self.tints, self.whole)
