"""How a level lights a model shown by itself: what ``nwo.viewer.vertex_light`` draws the Model tab's "Game vertex light" with.

A moby is lit as its first placement in the level it is read from: that one's light set and colour, and the lights turned as it
stands there. What no level places (Ratchet, Clank, what they hold) takes set 0 and the colour most placed mobys of the level
have, which is what the running Up Your Arsenal gives them (read from its objects in levels 1, 4 and 9); for the other three
games that is assumed. A tie or shrub has the finished colours of its first instance.

Each vertex gets four bytes: a colour, and in the last how to use it (``LIT``: the lights are added to it while the model moves;
``FIXED``: it is the colour, as of what glows; ``METAL``: the metal layer's own sum).
"""
from __future__ import annotations

from collections import Counter
import struct

import numpy as np

from nwo.games.ps2 import moby, world
from nwo.games.ps2.mesh import AXES

LIT, FIXED, METAL = 0, 1, 2
SHARED = (0x80, 0x80, 0x80)   # a level that places no moby


def _level(source, asset_reference):
    """The level a model is read from, else the disc's first: the models of global files belong to none."""
    if asset_reference[0] in ('level', 'hand', 'scene', 'mission'):
        return asset_reference[1]
    return min(source.index['levels'])


def _lights(sets, select, columns):
    """((colour and back factor), (direction, Y up, in the model's own axes)) of a set's two lights."""
    chosen = world._selected(sets, select)
    axes = np.eye(3) if columns is None else columns[:3, :3] / np.maximum(np.linalg.norm(columns[:3, :3], axis=1, keepdims=True), 1e-12)
    return [(tuple(map(float, colour)), tuple(map(float, (axes @ along[:3])[list(AXES)]))) for colour, along in (chosen[:2], chosen[2:])]


def _usual(placed):
    """The colour most of a level's mobys on light set 0 have."""
    plain = placed.colours[placed.select == 0] if len(placed.numbers) else ()
    return Counter(map(tuple, np.asarray(plain).tolist())).most_common(1)[0][0] if len(plain) else SHARED


def describe(source, row, asset, parts):
    """(the light, [each part's (V, 4) bytes]): dict(level, placed, lights, sphere), or (None, None) where it cannot be told."""
    from nwo.games.ps2 import scene
    number = _level(source, row['references'][0])
    try:
        lit = source.remember(('light', number), lambda: world.World(source.level(number)))
        placed = lit.mobys() if asset.kind == 'moby' else lit.ties() if asset.kind == 'tie' else lit.shrubs()
    except (ValueError, IndexError, KeyError, struct.error) as error:
        source.log('warning', message=f'the light of {source.level_name(number)}: {error}')
        return None, None
    own = np.flatnonzero(placed.numbers == row['number']) if row['kind'] == asset.kind else ()
    first = int(own[0]) if len(own) else None
    columns = None if first is None else placed.columns[first]
    light = dict(level=source.level_name(number), placed=first is not None, lights=[], sphere=None)
    if asset.kind != 'moby':
        colours = []
        for part in parts:
            count = len(part['positions'])
            found = np.full((count, 4), 0x80, np.uint8) if part.get('light') is None else world.lit_static(
                part['light'], np.eye(4) if first is None else columns, 0 if first is None else int(placed.select[first]),
                None if first is None else placed.colours[first], lit.sets)
            colours.append(np.column_stack([found[:, :3], np.full(count, FIXED, np.uint8)]))
        return light, colours
    colour = _usual(placed) if first is None else placed.colours[first]
    light['lights'] = _lights(lit.sets, 0 if first is None else int(placed.select[first]), columns)
    if any(p['role'] == 'metal' for p in parts):
        light['sphere'] = scene.moby_look(asset, source.game, moving=False)[0].sphere
    glow = scene.GLOWS.get(row['number']) if source.game == 'rac1' and asset.packets is None else None
    found = []
    for part in parts:
        values = np.zeros((len(part['positions']), 4), np.uint8)
        values[:, :3] = colour
        if part['role'] == 'metal':
            values[:] = (world.METAL_GREY,) * 3 + (METAL,)
        elif 'glow' in part:
            values[part['glow'][0]] = (*(glow or part['glow'][1]), FIXED)
        found.append(values)
    return light, found


def note(light):
    """The sentence of a model's notes that says which light it is shown in."""
    return ('Game vertex light: as its first placement in ' if light['placed'] else
            'Game vertex light: not placed by a level, so lit as what the code makes in ') + light['level']


__all__ = ['FIXED', 'LIT', 'METAL', 'describe', 'note']
