"""What the liquids and the weather of Ratchet & Clank's levels are made of, read from the disc without running the game: the
settings of the pools and the rain that ``effects`` draws.

A level's program holds the tables of its liquids in its data, and its code sets the rest when the level starts. The places of
the tables and the numbers the code sets follow Lombyte's decompilation of this very disc
(https://github.com/lombyte-project/Lombyte, GPL-3.0: ``src/overlays/`` and ``config/us/levels/functions.tsv``); the comments
name its files. They fit one build only, so ``Program`` checks a level's program against ``BUILDS`` first. Where a table's rows are
filled in by the objects a level places, those are read from its gameplay file.

Everything is in the games' axes (Z up).
"""
from __future__ import annotations

import hashlib
import math
import struct
import zlib

import numpy as np

from nwo.games.ps2 import gs, world

# {level: the CRC-32 of its program} on the disc of Ratchet & Clank (USA), SCUS-971.99.
BUILDS = {1: 0x52C1916A, 5: 0xFC6103B6, 7: 0x481229D5, 8: 0x15FBA582, 11: 0xEC566235, 12: 0x4DD2876F, 13: 0x6BF0BEB8, 14: 0x07362F9E}
EFFECT_TABLE, EFFECT_BANK = 0x58, 0x68   # core index: the effect textures and where their pictures start in the core
PARTICLE_LISTS, HEIGHT_MAP = 0x6C, 0xA4  # core index: the pictures each kind of particle takes; the height map for the weather
PVARS, PVAR_DATA, PVAR_INDEX = 0x54, 0x58, 0x58          # the gameplay file's object settings, and which of them an object has
SPIN = (1.57079637, -1.57079637, 0.02, -0.031, 0.03)     # shared/props/pool_init_tiles.c: how a pool's surface wobbles
REFLECTION, CLOCK, SUN = 0.9, 0.1, 0.57735               # each pool class: the reflection's scale, a tick's part of a step
NEVER = 1e9


class Program:
    """A level's program as data: never run. ValueError where it is not the build the tables' places are known for."""

    def __init__(self, level):
        code = level.section('overlay')
        if level.game != 'rac1' or zlib.crc32(code) != BUILDS.get(level.number):
            raise ValueError('the places of its liquids are known for another build of the level')
        self.level, self.parts, at = level, [], 0
        while at + 16 <= len(code):
            where, size = struct.unpack_from('<2I', code, at)
            if not size or at + 16 + size > len(code):
                break
            self.parts.append((where, code[at + 16:at + 16 + size]))
            at += 16 + size

    def bytes(self, at, size):
        for where, data in self.parts:
            if where <= at and at + size <= where + len(data):
                return data[at - where:at - where + size]
        raise ValueError(f'the level program has no data at 0x{at:X}')

    def array(self, at, kind, count):
        return np.frombuffer(self.bytes(at, np.dtype(kind).itemsize * count), kind)

    def words(self, at, form):
        return struct.unpack('<' + form, self.bytes(at, struct.calcsize('<' + form)))


class Pictures:
    """A level's effect textures, by the name of what they show; ``named`` holds those asked for."""

    def __init__(self, level):
        self.level, self.named, self.known = level, {}, {}
        self.bank = struct.unpack_from('<i', level.index, EFFECT_BANK)[0]
        self.table = level.table(EFFECT_TABLE, 16)

    def stored(self, number):
        """(width, height, index bytes, palette bytes) of effect texture ``number``."""
        if not 0 <= number < len(self.table):
            raise ValueError(f'the level has no effect texture {number}')
        palette, pixels, width, height = struct.unpack('<4i', self.table[number])
        core, bank = self.level.core, self.bank
        return width, height, core[bank + pixels:bank + pixels + width * height], core[bank + palette:bank + palette + gs.PALETTE_BYTES]

    def name(self, picture):
        """The name of an (height, width, 4) RGBA picture, as ``live.picture_key`` gives it."""
        key = f'{picture.shape[1]}x{picture.shape[0]}_{hashlib.md5(picture.tobytes()).hexdigest()[:16]}'
        self.named.setdefault(key, picture)
        return key

    def __call__(self, number):
        if number not in self.known:
            self.known[number] = self.name(gs.picture(*self.stored(number)).rgba())
        return self.known[number]


def objects(gameplay):
    """[dict(number, position, rotation, scale, settings)] of the objects a level places, in the table's order;
    ``settings``: the bytes its class reads."""
    word, size, number, position, _colour = world._MOBYS['rac1']
    table, data = (struct.unpack_from('<i', gameplay, at)[0] for at in (PVARS, PVAR_DATA))
    found = []
    for row in world._table(gameplay, word, size):
        row, own = row.tobytes(), b''
        index = struct.unpack_from('<i', row, PVAR_INDEX)[0]
        if index >= 0 and table > 0:
            offset, length = struct.unpack_from('<2i', gameplay, table + index * 8)
            own = gameplay[data + offset:data + offset + length]
        place = struct.unpack_from('<6f', row, position)
        found.append(dict(number=struct.unpack_from('<i', row, number)[0], scale=struct.unpack_from('<f', row, number + 4)[0],
                          position=place[:3], rotation=place[3:], settings=own))
    return found


# -- pools -------------------------------------------------------------------------------------------------

TILE = 0x1190    # a pool tile's record
# {level: (its tiles, how many, their masks: the 4 x 4 parts that are shown)}: l01/mobys/pool_tiles_and_effects.c, l05, l07 and
# l13 water; the tiles of the other two levels are made by the objects that stand for them.
TILES = {1: (0x1E34C0, 21, 0x1FA590), 5: (0x1D6880, 48, 0x20B380), 7: (0x1DCE40, 36, 0x204680), 13: (0x1D9BC0, 22, 0x1F1E20)}
WATER = {5: (831,), 7: (902, 941, 943, 944, *range(948, 956), 958, 961, 962, *range(967, 972)), 11: (1158,), 12: (19,), 13: (1263, 1393)}
MOVED = {11: (20, 0x38, 0x39, 0.03), 12: (17, 0x2B, None, 0.05)}   # tiles, reflection and surface textures, a drop's depth


def _neighbours(places, slip=False):
    """Per tile the tile at y - 1, x - 1, y + 1, x + 1, then (-x, -y), (+x, -y), (-x, +y), (+x, +y), or -1, as each level's
    search finds them. ``slip``: Rilgar's search never looks at y for the last four, and takes the last tile it meets."""
    out = np.full((len(places), 8), -1)
    near = lambda a, b: abs(a - b) < 0.1
    for i, (x, y) in enumerate(places):
        for k, other in enumerate(places):
            dx, dy = x - other[0], y - other[1]
            if k == i:
                continue
            if near(dx, 0):
                places_in = [0] * near(dy, 16) + [2] * near(dy, -16)
            elif near(dy, 0):
                places_in = [1] * near(dx, 16) + [3] * near(dx, -16)
            elif slip:
                places_in = [5] * near(dx, 16) + [6] * near(dx, -16)
            else:
                places_in = ([4] * near(dy, 16) + [6] * near(dy, -16) if near(dx, 16)
                             else [5] * near(dy, 16) + [7] * near(dy, -16) if near(dx, -16) else [])
            out[i, places_in] = k
    return out


def _stored_tiles(program):
    """The tiles a level's program holds: [dict] with their textures and strengths, not shown yet."""
    at, count, _masks = TILES[program.level.number]
    found = []
    for i in range(count):
        x, y, z, *near, reflection, surface, two, one, _mask = program.words(at + i * TILE, '3f8B2I2BH')
        found.append(dict(index=i, position=[x, y, z], neighbours=[-1 if n == 0xFF else n for n in near], mask=0,
                          textures=(surface, reflection), strengths=(one, two), odds=NEVER, amount=0.0, flat=0,
                          step=(-0.0016, -0.0016), stirred=True))
    return found


def _novalis(program, _placed):
    """l01/mobys/pool_tiles_and_effects.c, class 751: seven groups of tiles."""
    tiles = _stored_tiles(program)
    first, count, odds = (program.words(at, '7i') for at in (0x1FA5E8, 0x1FA608, 0x1FA628))
    masks = program.array(TILES[1][2], '<u4', len(tiles)).tolist()
    for group in range(7):
        for k in range(first[group], first[group] + count[group]):
            tiles[k].update(mask=masks[k], odds=odds[group], amount=-0.05)
    for k in range(13, 17):
        tiles[k]['step'] = (-0.0016, 0.0)
    tiles[15]['flat'] = 8
    return tiles


def _rilgar(program, placed):
    """l05/mobys/water.c, class 831: pools whose level a switch moves, and the flood before it rises."""
    tiles = _stored_tiles(program)
    masks = program.array(TILES[5][2], '<u2', len(tiles)).tolist()
    for thing in placed:
        high, low, raised, floods, timed, index = struct.unpack_from('<2f4i', thing['settings'])
        if not 0 <= index < len(tiles):
            continue
        height, amount, odds = thing['position'][2], -0.05, 200
        if floods:
            amount, odds = -0.01, 50
        elif timed < 0:
            height += 4.5 if raised else 0.0
        else:
            height = low
        tiles[index].update(mask=0 if floods and not low < height < high else masks[index], odds=odds, amount=amount)
        tiles[index]['position'][2] = height
    near = _neighbours([t['position'][:2] for t in tiles], slip=True)
    for tile, found in zip(tiles, near.tolist()):   # what the search does not find stays as stored
        tile['neighbours'] = [a if a >= 0 else b for a, b in zip(found, tile['neighbours'])]
        tile['stirred'] = False
    return tiles


def _umbris(program, placed):
    """l07/mobys/water.c. The objects that hold the water are switched on as Ratchet goes; here they all are."""
    tiles = _stored_tiles(program)
    masks = program.array(TILES[7][2], '<u2', len(tiles)).tolist()
    for thing in placed:
        high, low, raised, floods, _volume, index = struct.unpack_from('<2f4i', thing['settings'])
        if not 0 <= index < len(tiles):
            continue
        # A pool goes to its height as soon as the level runs.
        height = thing['position'][2] if floods else high if raised else low
        tiles[index].update(mask=0 if floods and not low < height < high else masks[index], strengths=(0x40, 0x40))
        if not floods:
            tiles[index].update(odds=200, amount=-0.05)
        tiles[index]['position'][2] = height
    for tile, near in zip(tiles, _neighbours([t['position'][:2] for t in tiles]).tolist()):
        tile['neighbours'] = near
    return tiles


def _placed_tiles(program, placed):
    """l11/mobys/water_tile.c and l12/mobys/water_tile.c: a tile an object, in the objects' order."""
    count, reflection, surface, depth = MOVED[program.level.number]
    tiles = []
    for i, thing in enumerate(placed[:count]):
        second = surface if surface is not None else struct.unpack_from('<i', thing['settings'], 4)[0] + 0x28
        tiles.append(dict(index=i, position=list(thing['position']), mask=0xFFFF, textures=(second, reflection),
                          strengths=(0x44, 0x1C), odds=200, amount=-depth, flat=0, step=(-0.0016, -0.0016), stirred=False))
    for tile, near in zip(tiles, _neighbours([t['position'][:2] for t in tiles]).tolist()):
        tile['neighbours'] = near
    return tiles


def _oltanis_orbit(program, placed):
    """l13/mobys/gemlik_bobbing_pool_tile.c: tiles that rise and sink."""
    tiles = _stored_tiles(program)
    masks = program.array(TILES[13][2], '<u2', len(tiles)).tolist()
    for thing in placed:
        top, bottom, angle, speed, index = struct.unpack_from('<4fi', thing['settings'])
        if 0 <= index < len(tiles):
            half = (top - bottom) / 2
            tiles[index].update(mask=masks[index], strengths=(0x40, 0x60), odds=200, amount=-0.05,
                                bob=(bottom + half, half, math.radians(angle), math.radians(speed) / 60))
    for tile, near in zip(tiles, _neighbours([t['position'][:2] for t in tiles]).tolist()):
        tile['neighbours'] = near
    return tiles


POOLS = {1: _novalis, 5: _rilgar, 7: _umbris, 11: _placed_tiles, 12: _placed_tiles, 13: _oltanis_orbit}


def pools(program, placed, pictures, sun):
    """``effects.Water``'s settings of a level, or None. ``sun``: the direction of the level's first light."""
    make = POOLS.get(program.level.number)
    if make is None:
        return None
    classes = WATER.get(program.level.number, ())
    tiles = make(program, [thing for thing in placed if thing['number'] in classes and thing['settings']])
    for tile in tiles:
        tile.update(radius=1.0, scroll=[0.0, 0.0, *tile.pop('step'), *SPIN], heights=np.zeros((2, 16, 16), np.float32))
        textures, strengths = tile.pop('textures'), tile.pop('strengths')
        tile['layers'] = [(pictures(n), 0x64 | fixed << 8) for n, fixed in zip(textures, strengths)] if tile['mask'] else []
    along = math.hypot(sun[0], sun[1]) or 1.0
    return dict(tiles=tiles, scale=REFLECTION, clock=CLOCK, light=[sun[0] / along * SUN, sun[1] / along * SUN, -SUN])


# -- rain --------------------------------------------------------------------------------------------------

RAIN, SNOWS = 1400, (12,)     # the class that makes the weather, and the level where it makes snow
STREAK, SPLASH = 0, 1         # kinds of particle


def particle_textures(level, kind, count):
    """The numbers of the first ``count`` particle textures of a ``kind`` of particle."""
    index = level.index
    start = struct.unpack_from('<i', index, PARTICLE_LISTS)[0]
    kinds, _pad, data = struct.unpack_from('<3i', index, start)
    if start <= 0 or not 0 <= kind < kinds:
        raise ValueError(f'the level lists no particles of kind {kind}')
    at = start + (struct.unpack_from('<i', index, start + 16 + kind * 4)[0] or data)
    return list(index[at:at + count])


def rain(level, placed):
    """``effects.Rain``'s settings of a level, or None."""
    at = struct.unpack_from('<i', level.index, HEIGHT_MAP)[0]
    if level.number in SNOWS or at <= 0 or not any(thing['number'] == RAIN for thing in placed):
        return None
    stride, rows, low, high = struct.unpack_from('<2i2f', level.core, at)
    if not 0 < stride <= 4096 or not 0 < rows <= 4096 or at + 16 + stride * rows > len(level.core):
        raise ValueError('its height map does not fit its core')
    return dict(stride=stride, low=low, high=high, rows=level.core[at + 16:at + 16 + stride * rows],
                streaks=particle_textures(level, STREAK, 2), splashes=particle_textures(level, SPLASH, 10))


# -- a level -----------------------------------------------------------------------------------------------

def supported(level):
    return level.game == 'rac1' and level.number in BUILDS


def settings(level, sun):
    """({'water': ..., 'rain': ...}, {name: RGBA picture}) for ``effects.made``."""
    program, pictures = Program(level), Pictures(level)
    placed = objects(level.gameplay())
    return dict(water=pools(program, placed, pictures, sun), rain=rain(level, placed)), pictures.named
