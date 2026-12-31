"""What the liquids and the weather of Ratchet & Clank's levels are made of, read from the disc without running the game: the
settings of the water, lava and rain that ``effects`` draws.

A level's program holds the tables of its liquids in its data, and its code sets the rest when the level starts. The places of
the tables and the numbers the code sets follow Lombyte's decompilation of this very disc
(https://github.com/lombyte-project/Lombyte, GPL-3.0: ``src/overlays/`` and ``config/us/levels/functions.tsv``); the comments
name its files. The seas also follow OpenRAC (https://github.com/OpenRAC/OpenRAC, GPL-3.0-or-later). The tables fit one build
only, so ``Program`` checks a level's program against ``BUILDS`` first. Where a table's rows are filled in by the objects a level
places, those are read from its gameplay file.

Everything is in the games' axes (Z up).
"""
from __future__ import annotations

import hashlib
import math
import struct
import zlib

import numpy as np

from nwo.games.ps2 import effects, gs, world

# {level: the CRC-32 of its program} on the disc of Ratchet & Clank (USA), SCUS-971.99.
BUILDS = {0: 0x701FC3B2, 1: 0x52C1916A, 2: 0x80E4B768, 3: 0xA432B0B6, 4: 0x3EBF3E57, 5: 0xFC6103B6, 6: 0xF30A4806, 7: 0x481229D5,
          8: 0x15FBA582, 9: 0xD32291F2, 10: 0xE9369B1D, 11: 0xEC566235, 12: 0x4DD2876F, 13: 0x6BF0BEB8, 14: 0x07362F9E,
          15: 0xEA528C7A, 16: 0x9D461233, 17: 0x729F7300, 18: 0x9624D452}
EFFECT_TABLE, EFFECT_BANK = 0x58, 0x68   # core index: the effect textures and where their pictures start in the core
PARTICLE_LISTS, HEIGHT_MAP = 0x6C, 0xA4  # core index: the pictures each kind of particle takes; the height map for the weather
PVARS, PVAR_DATA, PVAR_INDEX = 0x54, 0x58, 0x58          # the gameplay file's object settings, and which of them an object has
GROUP = 0x48                                             # an object's group in its row
MISSION, LOAD, FAR = 0x04, 0x08, 0x20   # and its mission, when it is there and from how far it is drawn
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

    def frame(self, number):
        """The same for a picture the program mixes with the next one itself: it takes the colours in their stored order, where
        the console's own drawing swaps some, and nothing of it is see-through."""
        width, height, pixels, palette = self.stored(number)
        picture = np.frombuffer(palette, np.uint8).reshape(256, 4)[np.frombuffer(pixels, np.uint8)].reshape(height, width, 4).copy()
        picture[..., 3] = 255
        return self.name(picture)

    def __call__(self, number):
        if number not in self.known:
            self.known[number] = self.name(gs.picture(*self.stored(number)).rgba())
        return self.known[number]


def objects(gameplay):
    """[dict(number, position, rotation, scale, colour, select, group, mission, load, far, settings)] of the objects a level places, in the
    table's order; ``mission``: -1 for none, ``load``: when it is there, ``far``: from how far it is drawn, ``settings``: the bytes its class reads."""
    word, size, number, position, colour = world._MOBYS['rac1']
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
                          position=place[:3], rotation=place[3:], settings=own, group=struct.unpack_from('<i', row, GROUP)[0],
                          mission=struct.unpack_from('<i', row, MISSION)[0], load=struct.unpack_from('<i', row, LOAD)[0],
                          far=struct.unpack_from('<i', row, FAR)[0],
                          colour=tuple(value & 0xFF for value in struct.unpack_from('<3i', row, colour)),
                          select=world.moby_select(struct.unpack_from('<i', row, colour + 12)[0])))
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


# -- strips, falls and an ocean --------------------------------------------------------------------------------

# Novalis' running water: (its strips' records, how many, whether they swell), of classes 676, 678, 761 and 1225.
# l01/scroll_layers.c and l01/scroll_layer.h, FUN_L01_00262618 for what happens to a vertex.
STRIPS = (0x1E2FC0, 8, False), (0x1E3380, 2, False), (0x1FBC80, 4, True), (0x202D80, 3, True)
STRIP, RAISED = 0x60, 0x1FBC80    # a record's size; the strips whose second heights the code makes when they are first drawn


def strips(program, pictures):
    """``effects.Strips``'s settings of Novalis, or None."""
    if program.level.number != 1:
        return None
    found = []
    for at, count, swell in STRIPS:
        for i in range(count):
            where = at + i * STRIP
            vertices, uvs, _bounds, size = program.words(where, '4I')
            first, second, sway, turn, *moves = program.words(where + 0x10, '3fi4f')
            colour, one, two, *fixed = program.words(where + 0x30, '4s2I2B')
            vertices = program.array(vertices, '<f4', size * 4).reshape(-1, 4).copy()
            if at == RAISED:
                lift = np.where((np.arange(size) // 2 + np.arange(size) + i) % 2, 0.05, -0.05)
                vertices[:, 2], vertices[:, 3] = vertices[:, 2] - 0.45 + lift, vertices[:, 2] - 0.45 - lift
            found.append(dict(vertices=vertices, uvs=program.array(uvs, '<f4', size * 2).reshape(-1, 2), colour=tuple(colour), sway=sway,
                              turn=turn, swell=swell, moves=[[m * first for m in moves[:2]], [m * second for m in moves[2:]]],
                              passes=[(pictures(n), 0x64 | f << 8) for n, f in zip((one, two), fixed)]))
    return found


# Falls and running water: shared/rendering/effects/draw_scrolled_mesh_batch.c with l08/mobys/layered_mesh_effect.c (class 600) and
# batalia_textured_effect.c (1649), l11/mobys/layered_scroll_effect.c and distance_faded_scroll_effect.c, and
# l12/mobys/scrolling_texture_layers.c (1901). Per effect: (its place, (near, far)) of what fades, or None, and its sheets: how many
# strips, the tables of their sizes, vertices, uvs and colours, what the colours are scaled by, and the passes over them: (texture,
# blend, where its fixed factor is, where its speed is, or None for the one that swings, where v starts, whether it fades).
SHEETS = {
    8: ((0x161DC0, (20.0, 84.0), (
        (13, (0x1E2858, 0x1E8268, 0x1E82A0, 0x1E8310), (0.5, 0.5, 0.65, 0.5),
         ((0x3A, 0x44, 0x161DD0, 0x1DB500, 0.0, False), (0x3B, 0x62, 0x161DD4, None, 0.0, True), (0x3B, 0x68, 0x161DD8, 0x1DB510, 0.0, True))),
        (11, (0x1DDF40, 0x1E2798, 0x1E27C8, 0x1E2828), (0.25, 0.25, 0.25, 1.0),
         ((0x3C, 0x48, 0x161DF0, 0x161DE0, 0.0, False), (0x3C, 0x48, 0x161DF4, 0x161DE8, 0.4, False))),
        (8, (0x1DB518, 0x1DDEC0, 0x1DDEE0, 0x1DDF20), (0.5, 0.5, 0.5, 1.0), ((0x3D, 0x48, 0x161E00, 0x161DF8, 0.0, False),)))),
        (0x162380, (20.0, 84.0), (
            (8, (0x1F4C60, 0x1F84C8, 0x1F84E8, 0x1F8528), (0.5, 0.5, 0.65, 0.5),
             ((0x3A, 0x64, 0x162390, 0x1EF790, 0.0, False), (0x3B, 0x62, 0x162394, None, 0.0, True),
              (0x3B, 0x68, 0x162398, 0x1EF7A0, 0.0, True))),
            (6, (0x1F01C8, 0x1F4C00, 0x1F4C18, 0x1F4C48), (0.25, 0.25, 0.25, 1.0),
             ((0x3C, 0x48, 0x1623B0, 0x1623A0, 0.0, False), (0x3C, 0x48, 0x1623B4, 0x1623A8, 0.4, False))),
            (2, (0x1623C8, 0x1623D0, 0x1623D8, 0x1623E8), (0.5, 0.5, 0.5, 1.0), ((0x3D, 0x48, 0x1623C0, 0x1623B8, 0.0, False),))))),
    11: ((0x1624E8, (15.0, 35.0), (
        (4, (0x162530, 0x162540, 0x162550, 0x162570), (0.7, 1.0, 0.9, 0.5),
         ((0x2C, 0x44, 0x1624F8, 0x1F14D0, 0.0, False), (0x29, 0x68, 0x1624FC, None, 0.0, True), (0x29, 0x62, 0x1624FC, 0x1F14E0, 0.0, True))),
        (8, (0x1F9A78, 0x1FF6D0, 0x1FF6F0, 0x1FF730), (0.25, 0.25, 0.25, 0.7),
         ((0x2A, 0x48, 0x162518, 0x162508, 0.0, False), (0x2A, 0x48, 0x16251C, 0x162510, 0.4, False))),
        (11, (0x1F4978, 0x1F99B8, 0x1F99E8, 0x1F9A48), (0.5, 0.5, 0.5, 1.0), ((0x2B, 0x48, 0x162528, 0x162520, 0.0, False),)))),
        (0x1625B8, (80.0, 100.0), (
            (17, (0x207900, 0x215148, 0x215190, 0x215220), (0.7, 1.0, 0.9, 0.5),
             ((0x2C, 0x44, 0x1625C8, 0x200710, 0.0, False), (0x29, 0x68, 0x1625CC, None, 0.0, True),
              (0x29, 0x62, 0x1625CC, 0x200720, 0.0, True))),
            (9, (0x200728, 0x207860, 0x207888, 0x2078D8), (0.25, 0.25, 0.25, 0.7),
             ((0x2A, 0x48, 0x1625E8, 0x1625D8, 0.0, False), (0x2A, 0x48, 0x1625EC, 0x1625E0, 0.4, False))),
            (5, (0x215268, 0x2176F8, 0x217710, 0x217740), (0.5, 0.5, 0.5, 1.0), ((0x2B, 0x48, 0x1625F8, 0x1625F0, 0.0, False),))))),
    12: ((None, None, (
        (10, (0x1FBD10, 0x2059E0, 0x205A08, 0x205A58), (0.1, 0.6, 0.4, 0.5), ((0x2C, 0x64, 0x7F, 0x1620D8, 0.0, False),)),
        (5, (0x205A80, 0x208A98, 0x208AB0, 0x208AE0), (0.1, 0.5, 0.4, 0.5),
         ((0x2F, 0x64, 0x7F, 0x1620E0, 0.0, False), (0x30, 0x68, 0x1620D4, 0x1620E8, 0.0, False))))),),
}
SWING = 0.52, 0.62, 0.06    # shared: how the pass without a speed of its own goes to and fro


def sheets(program, pictures):
    """``effects.Sheets``'s settings of a level, or None."""
    found = []
    for middle, reach, parts in SHEETS.get(program.level.number, ()):
        fade = (program.words(middle, '3f'), *reach) if reach else None
        for count, tables, scale, passes in parts:
            counts, *places = (program.array(at, '<u4', count).tolist() for at in tables)
            vertices, uvs, colours = (np.concatenate([program.array(at, kind, n * width).reshape(-1, width) for at, n in zip(table, counts)])
                                      for table, (kind, width) in zip(places, (('<f4', 3), ('<f4', 2), ('u1', 4))))
            shown = np.empty_like(colours)
            shown[:, :3], shown[:, 3] = [int(s * 255) for s in scale[:3]], colours[:, 3] * np.float32(scale[3])
            layers = []
            for texture, blend, fixed, speed, start, fades in passes:
                fixed = program.words(fixed, 'i')[0] if fixed > 0xFF else fixed
                layer = dict(texture=pictures(texture), blend=blend | (fixed & 0xFF) << 8, start=(0.0, start), fades=fades,
                             keep=0 if program.level.number == 12 else effects.NO_DEPTH)
                layer.update(dict(swing=SWING) if speed is None else dict(rate=program.words(speed, '2f')))
                layers.append(layer)
            found.append(dict(vertices=vertices, uvs=uvs, colours=shown, counts=counts, passes=layers, fade=fade))
    return found or None


# {level: (the strips of its frozen lakes, how many, their two textures)}: shared/rendering/effects/draw_textured_effect_list.c
ICE = {12: (0x1F5480, 47, (0x2C, 0x2D)), 14: (0x1F5F80, 19, (0x2E, 0x2F))}


def ice(program, pictures):
    """``effects.Ice``'s settings of a level, or None. In Hoven the game draws them only while Ratchet is near."""
    if program.level.number not in ICE:
        return None
    at, count, textures = ICE[program.level.number]
    rows = [program.words(at + i * 0x20 + 0x10, '4i') for i in range(count)]
    vertices, uvs, normals = (np.concatenate([program.array(row[k], '<f4', row[3] * width).reshape(-1, width) for row in rows])
                              for k, width in ((0, 3), (1, 2), (2, 3)))
    return dict(vertices=vertices, uvs=uvs, normals=normals, counts=[row[3] for row in rows], textures=[pictures(n) for n in textures])


RESERVOIR, SURFACE, CURVE = 384, 0x1F5B20, 0x161A24         # l12/mobys/water_reservoir.c: its class, a slice's corners, its top's bend


def reservoirs(program, placed, pictures):
    """``effects.Reservoirs``'s settings of Hoven, or None: they stand full, as they do until a switch empties them."""
    things = [thing for thing in placed if thing['number'] == RESERVOIR] if program.level.number == 12 else []
    if not things:
        return None
    corners, bend = program.array(SURFACE, '<f4', 16).reshape(4, 4)[:, :3], program.words(CURVE, 'f')[0]
    slices = []
    for i in range(8):
        a, b = -0.4 + i * 0.1, -0.3 + i * 0.1
        part = corners.astype(np.float64)
        part[:, 1] = a, b, a, b
        part[:2, 2] = math.cos(a * bend), math.cos(b * bend)
        slices.append(part)
    slices, places = np.concatenate(slices), []
    for thing in things:
        turned = world.euler_columns(np.array([thing['position']]), np.array([thing['rotation']]), np.ones(1))[0]
        places.append(slices @ turned[:3, :3] + thing['position'] + (0, 0, 3.0))
    return dict(texture=pictures(0x10), blend=0x8044, colours=[tuple(c) for c in program.words(0x161A1C, '4s4s')],
                turn=math.radians(program.words(0x1619CC, 'f')[0]) / 60, places=places)


OCEAN = 1111                                                # shared/props/ocean_pokitaru.c
WAVES = {11: (0x161DF8, 0x1D9AF0), 16: (0x161C50, 0x1D8A10)}  # where its waves' scales and speeds are


RACE_SEA = {16: 76.0}        # l16/mobys/gadgetron_ceo.c: how low the sea stands while the hoverboard race runs


def ocean(program, placed, pictures):
    """``effects.Ocean``'s settings of a level, or None."""
    thing = next((t for t in placed if t['number'] == OCEAN and len(t['settings']) >= 0x30), None)
    if program.level.number not in WAVES or thing is None:
        return None
    near, middle, sky, inner, outer, level, cell, kind, under, rise, ahead, high = struct.unpack_from('<4s4s4s4s4s2fi4f', thing['settings'])
    speeds, drifts = WAVES[program.level.number]
    speeds, drifts = program.words(speeds, '2f'), program.array(drifts, '<f4', 4).reshape(2, 2).tolist()
    return dict(level=level, under=under, near=tuple(near), middle=tuple(middle), sky=tuple(sky), inner=tuple(inner), outer=tuple(outer),
                cell=cell, rise=rise, ahead=ahead, high=high, flat=pictures(0x16), race=RACE_SEA.get(program.level.number),
                waves=[(pictures(kind + 0x28 + k), speeds[k], drifts[k]) for k in range(2)])


# -- Going Commando's open seas ----------------------------------------------------------------------------

# {class: its update function in the USA v2.00 level program it was read from}; the classes have the same code in every level.
OPEN_SEAS = {2583: 'level 1, 0x3BCDD8', 2366: 'level 6, 0x404680', 4789: 'level 9, 0x3819A0'}
OPEN_WAVES = (2.0, (0.04, 0.04)), (3.0, (0.0, -0.04))   # speed and drift of the two layers, alike in the programs of all nine levels
NO_DEPTH = effects.NO_DEPTH
SWAMP = dict(near=(0x30, 0x30, 0x10, 0x80), middle=(0x06, 0x10, 0x0C, 0x80), inner=(0x60, 0x60, 0x10, 0x50), outer=(0x60, 0x60, 0x10, 0),
             ahead=224.0)                                 # class 2583 sets these over what the disc stores
WIDE = {16: dict(wide=2, near_side=175.0)}                 # what class 2366 does in this level only
LOW = {13: 88.0}                                          # its class leaves it out while Ratchet is under this height, in this level only
PVARS_2, BOXES_2 = 0x5C, 0x68                             # the gameplay file's settings (their table, then their bytes) and its boxes


def part_heights(level, part):
    """(lowest, highest) of the terrain of ``part`` of a level that is loaded in parts, then of the others; () for one in a piece."""
    if len(level.entry.chunks) < 2:
        return ()
    own = world.World(level)
    names = {0: 'terrain', **{chunk: f'terrain_chunk_{chunk}' for chunk, _sector, _count in level.entry.chunks if chunk}}
    ranges = {}
    for name, block in own.terrain_blocks():
        heights = np.reshape(world.terrain(block, own.sets, level.game)[0]['positions'], (-1, 3))[:, 1]   # in the viewer's axes
        ranges[name] = float(heights.min()), float(heights.max())
    mine = ranges.pop(names.get(part), None)
    return (mine, *ranges.values()) if mine else ()


def placed(level):
    """(class, its settings) of the mobys of a level of Going Commando that have settings."""
    gameplay = level.gameplay()
    word, size, number, *_rest = world._MOBYS['rac2']
    table, data = struct.unpack_from('<2i', gameplay, PVARS_2)
    for row in world._table(gameplay, word, size):
        row = row.tobytes()
        kind, index = struct.unpack_from('<i', row, number)[0], struct.unpack_from('<i', row, 0x68)[0]
        if index >= 0:
            offset, length = struct.unpack_from('<2i', gameplay, table + index * 8)
            yield kind, gameplay[data + offset:data + offset + length]


def later_objects(level):
    """What ``objects`` gives, of a level of Going Commando: also each one's ``index`` in the table and its ``mission``, -1 for none."""
    gameplay = level.gameplay()
    word, size, number, place, colour = world._MOBYS['rac2']
    table, data = struct.unpack_from('<2i', gameplay, PVARS_2)
    found = []
    for i, row in enumerate(world._table(gameplay, word, size)):
        row, settings = row.tobytes(), b''
        at = struct.unpack_from('<i', row, 0x68)[0]
        if at >= 0:
            offset, length = struct.unpack_from('<2i', gameplay, table + at * 8)
            settings = gameplay[data + offset:data + offset + length]
        numbers = struct.unpack_from('<6f', row, place)
        found.append(dict(index=i, number=struct.unpack_from('<i', row, number)[0], mission=struct.unpack_from('<i', row, 4)[0], position=numbers[:3],
                          rotation=numbers[3:], scale=struct.unpack_from('<f', row, number + 4)[0], settings=settings,
                          group=struct.unpack_from('<i', row, GROUP_2)[0], colour=tuple(v & 0xFF for v in struct.unpack_from('<3i', row, colour)),
                          select=world.moby_select(struct.unpack_from('<i', row, colour + 12)[0])))
    return found


def open_seas(level):
    """([``effects.OpenSea``'s settings], {name: RGBA picture}) of a level of Going Commando."""
    if level.game != 'rac2':
        return [], {}
    gameplay, pictures, found = level.gameplay(), Pictures(level), []
    boxes = world._table(gameplay, BOXES_2, 0x80)
    box = lambda i: np.frombuffer(boxes[i].tobytes(), '<f4', 16).reshape(4, 4)[:, :3].astype(float)
    for kind, own in placed(level):
        if kind not in OPEN_SEAS:
            continue
        near, middle, sky, inner, outer, height, cell, texture, under, rise, ahead = struct.unpack_from('<4s4s4s4s4s2fi3f', own)
        sea = dict(near=tuple(near), middle=tuple(middle), sky=tuple(sky), inner=tuple(inner), outer=tuple(outer), level=height, cell=cell,
                   under=max(under, LOW.get(level.number, under)), rise=rise, ahead=ahead, haze=False, wide=1, near_side=87.0, solid=NO_DEPTH, deep=NO_DEPTH, lift=None,
                   bob=0.1, heights=(), flat=pictures(0x16),
                   waves=[(pictures(texture + 0x3F + k), speed, drift) for k, (speed, drift) in enumerate(OPEN_WAVES)])
        words = lambda at, count: [i for i in struct.unpack_from(f'<{count}i', own, at) if 0 <= i < len(boxes)]
        hides, lower = [], []
        if kind == 2583:
            sea.update(SWAMP, haze=True, deep=0, lift=0.0)
            hides, lower = words(0x30, 2), words(0x40, 8)
        elif kind == 2366:
            sea.update(bob=struct.unpack_from('<f', own, 0x3C)[0], solid=0x10 if near[3] & 0x80 else NO_DEPTH,
                       heights=part_heights(level, struct.unpack_from('<i', own, 0x38)[0]))
            sea.update(WIDE.get(level.number, {}))
            hides = words(0x30, 2)
        else:
            sea.update(bob=struct.unpack_from('<f', own, 0x34)[0], solid=0x10 if struct.unpack_from('<i', own, 0x38)[0] else NO_DEPTH, lift=0.05,
                       heights=part_heights(level, struct.unpack_from('<i', own, 0x30)[0]))
            hides, lower = words(0x40, 4), words(0x50, 4)
        found.append(dict(sea, hides=[box(i) for i in hides], lower=[(box(i), float(box(i)[3][2]) + 0.15) for i in lower]))
    return found, pictures.named


VAT, CORNER, GROUP_2 = 4959, 4400, 0x58      # a liquid between corners and one of those; which group an object is in


def vats(level):
    """([``effects.Vats``' settings], {name: RGBA picture}) of a level of Going Commando. The game draws each only while the player is in
    an area of its own. ``bubble``: (size, alpha, spin, life, how many ticks apart, pull) of what rises from it, or None."""
    if level.game != 'rac2':
        return [], {}
    pictures, objects, found = Pictures(level), later_objects(level), []
    for o in objects:
        if o['number'] != VAT:
            continue
        words, numbers = struct.unpack_from('<40i', o['settings']), struct.unpack_from('<40f', o['settings'])
        corners = {}
        for other in objects:
            if other['number'] == CORNER and other['group'] == o['group']:
                at = struct.unpack_from('<i', other['settings'], 0x14)[0]
                corners[at if 0 <= at < 4 else 0] = other['position']
        flags = words[19]
        if len(corners) < 4 or flags & 4:
            continue
        found.append(dict(corners=[corners[i][:2] for i in range(4)], level=corners[0][2], rise=numbers[6], ticks=words[7] if words[7] > 0 else 20,
                          high=words[3], low=words[4], wave=numbers[13], turns=(numbers[14], numbers[15], 1 / numbers[12]), shade=numbers[9],
                          tile=numbers[10], sway=numbers[11], still=(bool(flags & 1), bool(flags & 2)), texture=pictures(words[18] + 0x3F),
                          bubble=None if flags & 8 else (numbers[30], words[31], words[29], words[32], words[33], numbers[34])))
    return found, pictures.named


# -- seas and lava ------------------------------------------------------------------------------------------

# The liquid grids: OpenRAC's docs/engine/systems/WORLD_ANIMATION.md, section 4, and port/game/rac1-pal/hand/level_liquid_grid.c
# (GPL-3.0-or-later), with Lombyte's shared/rendering/build_interpolated_dma_packet.c and draw_textured_grid.c. A block is
# BLOCK x BLOCK cells, drawn as one strip of ZIGZAG vertices. Per level: where the strips' order is (the blocks' texture places
# follow it), and per grid its record, what the texture places are scaled by, and its fixed blend factor.
GRID, BLOCK, ZIGZAG, ORDER = '4f2f2HI4f4B2IH2B', 7, 124, 0x100
GRIDS = {2: (0x1CB400, [(at, 1 / 6, 0x80) for at in (0x1F3C00, 0x1F3CD0, 0x1F3D30, 0x1F3D90, 0x1F3DD0, 0x1F3E10, 0x1F3C60)]),   # l02 ocean_aridia.c
         3: (0x1CAF00, [(0x1DC1A0, 2 / 3, 0x20)]),                          # shared/mobys/moby_draw_callback_update.c, class 994
         5: (0x1CB280, [(0x211B20, 1.0, 0x80)]),                            # l05/mobys/ocean_rilgar.c, class 879
         7: (0x1CAE80, [(0x208560, 2 / 3, 0x80), (0x1D3400, 2 / 3, 0x80)]), # l07/mobys/ocean_umbris.c, 1018, and moby_draw_registration_update.c, 460
         8: (0x1CB600, [(0x1D7060, 2 / 3, 0x80)]),                          # l08/mobys/water_surface.c, 327
         9: (0x1CAF80, [(0x1FC740, 1.0, 0x80)]),                            # l09/draw_level09_textured_surfaces.c, 317
         14: (0x1CB500, [(0x1E9C60, 2 / 3, 0x40)])}                         # l14/mobys/audio_stream_callback_keeper.c, 1260
HIDDEN = {5: (879, 8), 7: (1018, 1)}     # the class whose first settings name boxes; from inside one the level's first grid is not drawn
BOBS = {5: (59.5, 0.25)}                 # ocean_rilgar.c: its middle height and how far it goes from there
ARIDIA = dict(near=0.0, far=260080 / world.UNITS, near_keep=1.0, far_keep=0.0, colour=(15, 15, 25))   # ocean_aridia.c's own fog
BOXES = 0x60                             # the gameplay file's boxes
FALLS, PIECES = (0x1F3080, 0x6C), (0x1F63C0, 10)   # Gaspar's lava falls and pieces of lava between the grid's


def grid(program, pictures, at, scale, fixed, order, places):
    """One of ``effects.Seas``'s settings."""
    (x, y, z, _reach, wide, deep, columns, rows, _packet, near, far, near_keep, far_keep, *colour, ticks, colours, shown, first, count,
     _fixed) = program.words(at, GRID)
    across, down = -(-columns // BLOCK), -(-rows // BLOCK)
    block = np.flatnonzero(program.array(shown, 'u1', across * down))
    tint = program.array(colours, 'u1', across * down * 0x200).reshape(-1, 0x200)[block, 0x10:].reshape(len(block), ZIGZAG, 4)
    row, column = np.divmod(order // 8, BLOCK + 1)
    vertices = np.empty((len(block), ZIGZAG, 3))
    vertices[..., 0] = x + ((block % across)[:, None] * BLOCK + column) * wide
    vertices[..., 1] = y + ((block // across)[:, None] * BLOCK + row) * deep
    vertices[..., 2] = z
    triangles = effects.strips([ZIGZAG])
    corners = order[triangles].reshape(-1, 3)
    triangles = triangles.reshape(-1, 3)[(corners != np.roll(corners, 1, 1)).all(1)].ravel()   # without those that only lead on
    fog = dict(colour=tuple(colour), near=near / world.UNITS, far=far / world.UNITS, near_keep=near_keep / 255, far_keep=far_keep / 255)
    return dict(vertices=vertices[:, triangles].reshape(-1, 3), uvs=[np.tile(places[triangles] * scale, (len(block), 1))],
                colours=tint[:, triangles].reshape(-1, 4), frames=[pictures.frame(first + k) for k in range(count)], ticks=ticks,
                fixed=[fixed / 0x80], speeds=[0.0], fog=fog, bob=0.0, hides=[], solid=False)


def _gaspar(program, pictures, lava):
    """The lava falls of Gaspar, and the pieces of lava in the grid's hole. The game draws the pieces in one colour and with a smaller
    texture than the grid's, which shows as a straight edge around them; here they go on with what the grid has around the hole."""
    falls, (at, count) = [], FALLS
    for i in range(count):
        points, uvs, _none, strips, *starts = program.words(at + i * 0x40 + 0x10, '4I16h')
        total = starts[strips]
        falls.append((program.array(points, '<f4', total * 3).reshape(-1, 3), program.array(uvs, '<f4', total * 2).reshape(-1, 2),
                      np.diff(starts[:strips + 1]).tolist()))
    counts = [n for *_, sizes in falls for n in sizes]
    order, place = effects.strips(counts), np.concatenate([np.arange(n) for n in counts])
    tint = (place * 0x89 & 0xF) * 0x20200 + 0x80787070
    points, uvs = (np.concatenate([fall[k] for fall in falls])[order] for k in (0, 1))
    found = [dict(lava, vertices=points, uvs=[uvs, uvs + (0, 0.5)], colours=tint.astype('<u4').view('u1').reshape(-1, 4)[order],
                  frames=lava['frames'], ticks=20, fixed=[1.0, 0x60 / 0x80], speeds=[-1 / 2048, -2 / 2048], fog=None, solid=True)]
    points, counts, (at, count) = [], [], PIECES
    for i in range(count):
        where, _places, _none, size = program.words(at + i * 0x20 + 0x10, '4I')
        points.append(program.array(where, '<f4', size * 3).reshape(-1, 3))
        counts.append(size)
    points = np.concatenate(points)
    found.append(dict(lava, **{name: value[effects.strips(counts)] if name != 'uvs' else [value[effects.strips(counts)]]
                               for name, value in _continued(lava, points).items()}))
    return found


def _continued(lava, points):
    """``points`` (n, 3) with the texture places and colours that the grid ``lava`` would have there: a block holds a whole number of
    repeats, so the places go on evenly from its first corner's; a colour is the mean of the grid's, the nearest counting the most."""
    flat, places = lava['vertices'][:, :2], lava['uvs'][0]
    around, rows = np.unique(flat, axis=0, return_index=True)
    cell = np.array([np.diff(np.unique(axis)).min() for axis in flat.T])
    weights = 1 / np.maximum(np.linalg.norm(points[:, None, :2] - around[None], axis=2), 1e-3) ** 4
    colours = weights @ lava['colours'][rows].astype(np.float64) / weights.sum(1, keepdims=True)
    return dict(vertices=points, uvs=places.min(0) + (points[:, :2] - flat.min(0)) / (cell * BLOCK) * np.ptp(places, axis=0),
                colours=np.round(colours).astype(np.uint8))


def seas(program, gameplay, placed, pictures):
    """``effects.Seas``'s settings of a level, or None."""
    number = program.level.number
    if number not in GRIDS:
        return None
    at, records = GRIDS[number]
    order, places = program.array(at, '<u2', ZIGZAG), program.array(at + ORDER + 16, '<f4', ZIGZAG * 2).reshape(-1, 2)
    found = [grid(program, pictures, *record, order, places) for record in records]
    if number in HIDDEN:
        owner, count = HIDDEN[number]
        boxes = world._table(gameplay, BOXES, 0x80)
        for thing in placed:
            if thing['number'] == owner:
                named = struct.unpack_from(f'<{count}i', thing['settings'])
                found[0]['hides'] = [np.frombuffer(boxes[k].tobytes(), '<f4', 16).reshape(4, 4)[:, :3].astype(float) for k in named if k >= 0]
    if number in BOBS:
        middle, found[0]['bob'] = BOBS[number]
        found[0]['vertices'][:, 2] = middle
    if number == 2:
        found = [dict(one, fog=ARIDIA) for one in found]
    return found + (_gaspar(program, pictures, found[0]) if number == 9 else [])


# -- rain --------------------------------------------------------------------------------------------------

RAIN, CURTAIN, SNOWS = 1400, 1629, (12,)     # the classes that make the weather and more of it round a place, and the level where it makes snow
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


def height_map(level):
    """The height map a level keeps for its weather, or None."""
    at = struct.unpack_from('<i', level.index, HEIGHT_MAP)[0]
    if at <= 0:
        return None
    stride, rows, low, high = struct.unpack_from('<2i2f', level.core, at)
    if not 0 < stride <= 4096 or not 0 < rows <= 4096 or at + 16 + stride * rows > len(level.core):
        raise ValueError('its height map does not fit its core')
    return dict(stride=stride, low=low, high=high, rows=level.core[at + 16:at + 16 + stride * rows])


def rain(level, placed):
    """``effects.Rain``'s settings of a level, or None."""
    ground = height_map(level) if any(thing['number'] == RAIN for thing in placed) else None
    if level.number in SNOWS or ground is None:
        return None
    curtains = []
    for thing in (thing for thing in placed if thing['number'] == CURTAIN):
        reach, outer, inner, clear, count, fall, _slowest, depth, spread = struct.unpack_from('<4fi4f', thing['settings'], 4)
        curtains.append((*thing['position'], reach, outer, inner, clear, count, fall, depth, spread))
    return dict(ground, streaks=particle_textures(level, STREAK, 2), splashes=particle_textures(level, SPLASH, 10), curtains=curtains)


PUFFS, PUFF, PUFF_SPEED = 1425, 0x22, 0x162198   # l15/mobys/puff_emitter.c: its class, its kind of particle, where their speed is


def puffs(program, placed):
    """``effects.Puffs``'s settings of the fifteenth level, or None."""
    places = [(*thing['position'], struct.unpack_from('<f', thing['settings'])[0]) for thing in placed if thing['number'] == PUFFS]
    if program.level.number != 15 or not places:
        return None
    return dict(places=places, speed=program.words(PUFF_SPEED, 'f')[0], texture=particle_textures(program.level, PUFF, 1)[0])


# -- a level -----------------------------------------------------------------------------------------------

# {level: the functions that draw, or make the particles of, what ``settings`` gives besides pools and rain}: a recording leaves them out.
DRAWN = {1: (0x2F60F8, 0x2F6150, 0x2FEB28, 0x309BF8), 2: (0x2EA048,), 3: (0x2DC990,), 5: (0x316070,), 7: (0x2F8038, 0x30D420),
         8: (0x2DA0D0, 0x2F0DC8, 0x309030, 0x3085F0), 9: (0x2EF750,), 11: (0x30A908, 0x31DB50, 0x31E930), 12: (0x2ECAC0, 0x30BE68, 0x2E71B0),
         14: (0x303350, 0x3088B0, 0x307A28), 15: (0x2EB928,), 16: (0x2DE3C0,)}


def drawn_here(level):
    """Whether a level's program is the build whose places are known."""
    return supported(level) and zlib.crc32(level.section('overlay')) == BUILDS[level.number]


def drawn(level):
    """Where a level's program draws what is drawn from the disc instead."""
    return DRAWN.get(level.number, ()) if drawn_here(level) else ()


def supported(level):
    return level.game == 'rac1' and level.number in BUILDS


def settings(level, sun):
    """({'water': ..., 'rain': ..., one of ``effects.SURFACES``: ...}, {name: RGBA picture}) for ``effects.made``."""
    program, pictures = Program(level), Pictures(level)
    gameplay = level.gameplay()
    placed = objects(gameplay)
    return dict(water=pools(program, placed, pictures, sun), rain=rain(level, placed), strips=strips(program, pictures),
                sheets=sheets(program, pictures), reservoirs=reservoirs(program, placed, pictures),
                ocean=ocean(program, placed, pictures), seas=seas(program, gameplay, placed, pictures),
                puffs=puffs(program, placed), ice=ice(program, pictures)), pictures.named
