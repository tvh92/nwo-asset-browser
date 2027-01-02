"""A PS2 level as a scene: its terrain, what it places where, how it is lit, its fog and its sky.

Written from OpenRAC (https://github.com/OpenRAC/OpenRAC, MIT, Copyright (c) 2026 Krystof "Lynder063" Malinda):
``extractor/terrain.py``, ``lighting.py``, ``gc_tie_colours.py``, ``sky.py``, ``mobys.py`` and ``docs/engine/``, whose light
passes credit ReRAC (https://github.com/re-rac/rerac, ISC, Copyright (c) 2026 ReRAC contributors); and from Wrench
(https://github.com/chaoticgd/wrench, GPL-3.0-or-later, by chaoticgd and contributors): ``src/engine/tfrag_low.cpp``,
``sky.cpp`` and ``src/instancemgr/``. Deadlocked's light scales and its wider 5-bit colours are findings documented by
Map-O-Matic (https://github.com/badger41/ratchet-map-o-matic); no code of it is used.

The games light no pixel. When a level loads they add two directional lights to a stored colour per terrain vertex, per
light slot of a tie and per normal of a shrub, and draw texture x colour, where the byte 0x80 is 1. Mobys are lit the same
way each frame. This module computes those colours in floating point; the console truncates, so a byte can differ by one or
two. What a running level adds is in ``live``; what its code changes on placed objects is not applied.

Vectors are the games' (Z up) until ``to_y_up``; ``rows`` gives the viewer's Y-up row-vector instance matrices.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import struct

import numpy as np

from nwo.games.ps2 import gs, wad
from nwo.games.ps2.mesh import AXES, angle_normals, to_y_up
from nwo.games.ps2.sky import animate
from nwo.games.ps2.static import clamps

UNITS = 1024.0
METAL_GREY = 0x70   # what every light is added to on a metal layer
FRAGMENT = 0x40
STROW, STCYCL, STMOD, V3_16, V4_32, V4_16, V4_8 = 0x30, 0x01, 0x05, 0x69, 0x6C, 0x6D, 0x6E
_SIZES = {V3_16: 6, V4_32: 16, V4_16: 8, V4_8: 4}
LIGHT_SETS, STORED_SETS = 16, 12
STATIC_LIMIT = 243   # the brightest byte of a lit tie or shrub (terrain and mobys: 255)
SHELLS, SKY_TEXTURES = 8, 256

# Where the instance file keeps the light sets, ties, shrubs and the ties' colours, the size of a tie record and its light
# selector. Ratchet & Clank's tie records hold their colours; Deadlocked's instance file is the art instances.
_STATIC = {'rac1': (0x04, 0x34, 0x3C, None, 0xE0, 0xD0), 'rac2': (0x04, 0x34, 0x40, 0x94, 0x60, 0x50),
           'rac3': (0x04, 0x34, 0x40, 0x94, 0x60, 0x50), 'rac4': (0x00, 0x08, 0x14, 0x20, 0x60, 0x50)}
# The moby table's place, the record size, and the class number's, the position's and the colour's place in a record.
_MOBYS = {'rac1': (0x44, 0x78, 0x18, 0x30, 0x64), 'rac2': (0x4C, 0x88, 0x28, 0x40, 0x74),
          'rac3': (0x4C, 0x88, 0x28, 0x40, 0x74), 'rac4': (0x30, 0x70, 0x10, 0x28, 0x5C)}


# -- light -----------------------------------------------------------------------------------------------

def light_sets(data, at):
    """(16, 4, 4): each set's colour A (w its back factor), direction A, colour B and direction B. A level stores at most
    12; the others add nothing."""
    sets, start = np.zeros((LIGHT_SETS, 4, 4)), struct.unpack_from('<i', data, at)[0]
    if start > 0:
        count = min(struct.unpack_from('<i', data, start)[0], STORED_SETS)
        if count > 0:
            sets[:count] = np.frombuffer(data, '<f4', count * 16, start + 16).reshape(count, 4, 4)
    return np.where(np.isfinite(sets), sets, 0.0)


def _selected(sets, select):
    """The set a selector names: bits 0-3, or where bits 8-15 are set the blend of bits 0-3 and 4-7 by them / 256."""
    found, share = sets[select & 0xF].copy(), (select >> 8 & 0xFF) / 256.0
    if share:
        found = found * (1 - share) + sets[select >> 4 & 0xF] * share
        for direction in found[1::2]:
            length = np.linalg.norm(direction[:3])
            direction[:3] /= length if length > 1e-9 else 1.0
    return found


def lit(sets, select, normals, base, limit=255):
    """``base`` (n, 3) bytes plus the selected set's two lights on unit ``normals`` (n, 3), in the games' axes. A direction
    is the way the light travels; a face turned away gets the light times the back factor's size (it is 0 or below)."""
    colour_a, along_a, colour_b, along_b = _selected(sets, select)
    out = np.array(base, np.float64)
    for colour, along in ((colour_a, along_a), (colour_b, along_b)):
        facing = -(normals @ along[:3])
        out += np.floor(128.0 * np.maximum(facing, facing * colour[3])[:, None] * colour[:3])
    return np.clip(out, 0, limit)


def unpack_5551(values, replicate=False):
    """(n, 4) bytes of 5:5:5:1 colours; ``replicate`` repeats the high bits in the low ones (Deadlocked's ties)."""
    values = np.asarray(values, np.int64)
    channels = np.stack([values & 31, values >> 5 & 31, values >> 10 & 31], -1)
    rgb = channels << 3 | (channels >> 2 if replicate else 0)
    return np.concatenate([rgb, (values >> 15)[..., None] << 7], -1)


# -- terrain ---------------------------------------------------------------------------------------------

def _span(data, at, size):
    if at < 0 or size < 0 or at + size > len(data):
        raise ValueError(f'range 0x{at:X}+0x{size:X} runs past the terrain')
    return data[at:at + size]


def _packets(data):
    """[(VIF command, count, data)] of a command list, without the commands that only set the VIF up."""
    found, at = [], 0
    while at + 4 <= len(data):
        word = struct.unpack_from('<I', data, at)[0]
        command, count = word >> 24, (word >> 16) & 0xFF or 256
        if command in _SIZES:
            size = _SIZES[command] * count
        elif command == STROW:
            size = 16
        elif command in (0, STCYCL, STMOD):
            size = 0
        else:
            raise ValueError(f'unexpected VIF command 0x{command:02X}')
        if size:
            found.append((command, count, _span(data, at + 4, size)))
        at += 4 + (size + 3 & ~3)
    return found


def _strips(indices, strips, materials, faces):
    """Add the triangles of a fragment's strips to ``faces`` {setup: [(a, b, c)]}. A strip is (count, flag, setup's quadword,
    pad), signed; a negative count (plus 128) may switch the setup, and 0 ends the list."""
    at, material = 0, None
    for count, _flag, setup, _pad in struct.iter_unpack('<4b', strips):
        if not count:
            return
        if count < 0 and setup >= 0:
            material = setup // 5
        count &= 0x7F
        if material is None or not 0 <= material < materials or at + count > len(indices):
            raise ValueError('unexpected terrain strip')
        strip = indices[at:at + count]
        faces.setdefault(material, []).extend(zip(strip, strip[1:], strip[2:]))
        at += count
    raise ValueError('terrain strip list does not end')


def _fragment(data, table, header, game):
    """One fragment at its highest detail: dict(positions, normals, uvs, base, select, scales (per vertex), faces
    {texture: triangles}, clamps {texture: (S, T)})."""
    start = table + struct.unpack_from('<I', header, 0x10)[0]
    shared, middle, fine, _setup, end = struct.unpack_from('<5H', header, 0x16)
    finest = shared + header[0x22] * 16   # the common, LOD-1 and LOD-0+1 lists; the LOD-0 list follows
    common = _packets(_span(data, start + shared, middle - shared))
    if [p[0] for p in common] != [V4_16, V4_32, STROW, V4_16, STROW, V3_16]:
        raise ValueError('unexpected terrain VIF program')
    vu = struct.unpack('<20H', common[0][2])
    setups, materials = common[1][2], header[0x28]
    if len(setups) != materials * 80:
        raise ValueError('unexpected terrain setups')
    origin = np.array(struct.unpack_from('<3i', common[4][2]), np.float64)
    positions, infos = [common[5][2]], [common[3][2]]
    strips = indices = None
    for stage, piece in enumerate((_span(data, start + fine, finest - fine), _span(data, start + finest, end - finest))):
        count, more = vu[2 + stage * 2:4 + stage * 2]   # vertices with a position, then further ones on known positions
        packets = _packets(piece)
        placed, added = ([p for p in packets if p[0] == kind] for kind in (V3_16, V4_16))
        if sum(p[1] for p in placed) != count or sum(p[1] for p in added) != count + more:
            raise ValueError('unexpected terrain refinement')
        positions += [p[2] for p in placed]
        infos += [p[2] for p in added]
        if stage == 1:
            bytes_ = [p[2] for p in packets if p[0] == V4_8]
            if len(bytes_) < 2:
                raise ValueError('terrain fragment without strips')
            strips, indices = bytes_[:2]
    positions = np.frombuffer(b''.join(positions), '<i2').reshape(-1, 3)
    infos = np.frombuffer(b''.join(infos), '<i2').reshape(-1, 4)
    owner = infos[:, 3] // 2
    if len(positions) > header[0x3C] or (owner < 0).any() or (owner >= len(positions)).any():
        raise ValueError('a terrain vertex names no position')
    raw_faces, faces, wraps = {}, {}, {}
    _strips(indices, strips, materials, raw_faces)
    for setup, tris in raw_faces.items():
        tris = np.array(tris, np.int64).reshape(-1, 3)
        if len(tris) and tris.max() >= len(infos):
            raise ValueError('a terrain strip names no vertex')
        texture = struct.unpack_from('<I', setups, setup * 80)[0]
        faces.setdefault(texture, []).append(tris)
        wraps[texture] = clamps(setups[setup * 80:setup * 80 + 80])
    at = start + struct.unpack_from('<H', header, 0x30)[0] + 16   # past the origin
    record = np.dtype([('position', '<u2'), ('azimuth', 'u1'), ('elevation', 'u1'), ('colour', '<u2'), ('select', '<u2')])
    lights = np.frombuffer(_span(data, at, header[0x3C] * 8), record)[owner]
    whole = struct.unpack_from('<b', header, 0x34)[0]
    # Deadlocked's records start with an unknown byte and a scale (0x80 is 1) instead of the position's offset.
    scales = (lights['position'] >> 8) / 128.0 if game == 'rac4' else np.ones(len(lights))
    uvs = infos[:, :2] / 4096.0
    uvs[uvs < 0] /= 2   # a negative coordinate is stored doubled: only so do fragments agree along the edges they share
    return dict(positions=(origin + positions[owner]) / UNITS, normals=angle_normals(lights['azimuth'], lights['elevation']),
                uvs=uvs, base=unpack_5551(lights['colour']),
                select=np.full(len(lights), whole & 0xF) if whole >= 0 else lights['select'].astype(np.int64),
                scales=scales, faces={k: np.concatenate(v) for k, v in faces.items()}, clamps=wraps)


def terrain(data, sets, game):
    """(part, notes) of a terrain block at its highest detail: positions, normals and uvs as ``mesh.assemble`` takes them,
    ``colours`` (V, 4) bytes as the game lights them at level load, faces {texture: (T, 3)}, clamps. None without any."""
    table, count = struct.unpack_from('<2I', data)
    fragments, failed = [], []
    for i in range(count):
        try:
            fragments.append(_fragment(data, table, _span(data, table + i * FRAGMENT, FRAGMENT), game))
        except (ValueError, struct.error) as error:
            failed.append(f'terrain fragment {i} is left out: {error}')
    if not fragments:
        return None, failed
    joined = {k: np.concatenate([f[k] for f in fragments]) for k in ('positions', 'normals', 'uvs', 'base', 'select', 'scales')}
    colours = joined['base'].astype(np.float64)
    for select in np.unique(joined['select']).tolist():
        rows = joined['select'] == select
        colours[rows, :3] = lit(sets, select, joined['normals'][rows], colours[rows, :3])
    colours[:, :3] = np.floor(colours[:, :3] * joined['scales'][:, None])
    faces, wraps, base = {}, {}, 0
    for fragment in fragments:
        for texture, tris in fragment['faces'].items():
            faces.setdefault(texture, []).append(tris + base)
            wraps[texture] = fragment['clamps'][texture]
        base += len(fragment['positions'])
    return dict(name='terrain', role='body', positions=to_y_up(joined['positions']), normals=to_y_up(joined['normals']),
                uvs=joined['uvs'], colours=np.clip(colours, 0, 255).astype(np.uint8),
                faces={k: np.concatenate(v) for k, v in sorted(faces.items())}, clamps=wraps), failed


# -- placements ------------------------------------------------------------------------------------------

def rows(matrices):
    """(n, 16) Y-up row-vector matrices of the games' (n, 4, 4) matrices given as their columns: x' = x M in the viewer."""
    m, order = np.asarray(matrices, np.float64).reshape(-1, 4, 4), list(AXES)
    out = np.zeros((len(m), 4, 4))
    out[:, :3, :3] = m[:, order][:, :, order]
    out[:, 3, :3], out[:, 3, 3] = m[:, 3][:, order], 1.0
    return out.reshape(-1, 16)


def euler_columns(position, rotation, scale):
    """(n, 4, 4) columns of Rz Ry Rx times the scale, at the position."""
    (cx, cy, cz), (sx, sy, sz) = np.cos(rotation).T, np.sin(rotation).T
    zero = np.zeros_like(cx)
    out = np.stack([cz * cy, sz * cy, -sy, zero, cz * sy * sx - sz * cx, sz * sy * sx + cz * cx, cy * sx, zero,
                    cz * sy * cx + sz * sx, sz * sy * cx - cz * sx, cy * cx, zero, zero, zero, zero, zero + 1],
                   -1).reshape(-1, 4, 4)
    out[:, :3] *= np.asarray(scale)[:, None, None]
    out[:, 3, :3] = position
    return out


@dataclass(frozen=True)
class Placed:
    """The instances of one kind, in table order. ``columns`` (n, 4, 4) are the games' matrices as columns; ``select`` their
    light set selectors; ``colours`` (n, 3) a shrub's or moby's own colour, or per tie its slots' (S, 4)."""
    numbers: np.ndarray
    columns: np.ndarray
    select: np.ndarray
    colours: object
    missions: np.ndarray | None = None


def _table(data, word, size):
    """(n, size) bytes of an instance table: a count, 12 bytes, then the records."""
    start = struct.unpack_from('<i', data, word)[0]
    if start <= 0:
        return np.zeros((0, size), np.uint8)
    count = struct.unpack_from('<i', data, start)[0]
    if count < 0 or start + 16 + count * size > len(data):
        raise ValueError(f'instance table at 0x{start:X} does not fit its file')
    return np.frombuffer(data, np.uint8, count * size, start + 16).reshape(count, size)


def _field(table, at, kind, count=1):
    size = np.dtype(kind).itemsize * count
    return np.ascontiguousarray(table[:, at:at + size]).view(kind).reshape(len(table), count)


def _matrices(table):
    columns = _field(table, 0x10, '<f4', 16).reshape(-1, 4, 4).astype(np.float64)
    if not np.isfinite(columns).all():
        raise ValueError('an instance matrix is not finite')
    columns[:, 3, 3] = 1.0   # the games store 0.01 or 0 here
    return columns


def _tie_colours(data, word):
    """{tie instance: its colour entry's u16 words}: a base colour and a shift, then a 5:5:5:1 colour a light slot."""
    at, found = struct.unpack_from('<i', data, word)[0], {}
    while 0 < at and at + 4 <= len(data):
        index, count = struct.unpack_from('<hH', data, at)
        if index < 0:
            break
        found[index] = np.frombuffer(_span(data, at + 4, count * 2), '<u2')
        at += 4 + 2 * count
    return found


def _entry_colours(entry, game):
    base = np.array([entry[0] & 0xFF, entry[0] >> 8, entry[1] & 0xFF, 0x80], np.int64)
    colours = unpack_5551(entry[2:], replicate=game == 'rac4') >> (int(entry[1]) >> 8 & 0x3F)
    return np.minimum(base + colours, 255)


def ties(data, game):
    word, size, select = _STATIC[game][1], _STATIC[game][4], _STATIC[game][5]
    table = _table(data, word, size)
    if game == 'rac1':
        colours = list(unpack_5551(_field(table, 0x50, '<u2', 64)))
    else:
        entries = _tie_colours(data, _STATIC[game][3])
        colours = [_entry_colours(entries[i], game) if len(entries.get(i, ())) > 2 else None for i in range(len(table))]
    return Placed(_field(table, 0, '<i4')[:, 0], _matrices(table), _field(table, select, '<i4')[:, 0], colours)


def shrubs(data, game):
    table = _table(data, _STATIC[game][2], 0x70)
    return Placed(_field(table, 0, '<i4')[:, 0], _matrices(table), _field(table, 0x60, '<i4')[:, 0],
                  _field(table, 0x50, '<i4', 3) & 0xFF)


# Ratchet & Clank's classes that set a colour of their own when the level starts, for each part of it, as Lombyte's decompilation has them:
# shared/props/swingshot_versatarget.c and lamp.c; on level 13 linked_switch_group.c, forcefield.c and controller_linked_gate.c.
RECOLOURED = {None: {758: 0xC0, 803: 0xC0, 823: 0x80}, 13: {231: 0x80, 404: 0x80, 405: 0x80, 674: 0x80, 677: 0x80, 680: 0x80}}


def recoloured(placed, number):
    """``placed`` with the colours that the classes of level ``number`` of Ratchet & Clank set themselves."""
    colours = placed.colours.copy()
    for oclass, value in {**RECOLOURED[None], **RECOLOURED.get(number, {})}.items():
        colours[placed.numbers == oclass] = value
    return replace(placed, colours=colours)


def mobys(data, game):
    """The level's mobys, their light selectors as ``moby_select`` gives them."""
    word, size, number, position, colour = _MOBYS[game]
    table = _table(data, word, size)
    place = _field(table, position, '<f4', 6).astype(np.float64)
    columns = euler_columns(place[:, :3], place[:, 3:], _field(table, number + 4, '<f4')[:, 0])
    if not np.isfinite(columns).all():
        raise ValueError('a moby is placed at no finite position')
    return Placed(_field(table, number, '<i4')[:, 0], columns, moby_select(_field(table, colour + 12, '<i4')[:, 0]),
                  _field(table, colour, '<i4', 3) & 0xFF, _field(table, 4, '<i4')[:, 0] if game != 'rac1' else None)


def lit_static(light, columns, select, colours, sets, white=None):
    """(V, 4) vertex colour bytes of one tie or shrub instance. ``light``: the class's (``static._part``); ``colours``: the
    instance's (S, 4) slot colours or one (3,) colour. A tie without colours takes ``white``."""
    slots = len(light['normals'])
    base = np.zeros((slots, 4))
    if colours is None:
        base[:] = 0x80 if white is None else white
    elif np.ndim(colours) == 1:
        base[:, :3], base[:, 3] = colours, 0x80
    else:
        count = min(slots, len(colours))
        base[:count] = colours[:count]
    axes = columns[:3, :3] / np.maximum(np.linalg.norm(columns[:3, :3], axis=1, keepdims=True), 1e-12)
    out = np.zeros((light['weights'].shape[1], 4))
    out[:slots] = base
    out[:slots, :3] = lit(sets, select, light['normals'] @ axes, base[:, :3], STATIC_LIMIT)
    if light.get('scales') is not None:
        out[:slots, :3] = np.floor(out[:slots, :3] * light['scales'][:, None])
    if light.get('flat') is not None:   # the class's own colour, in the last slot
        out[-1] = light['flat']
    return np.clip(light['weights'] @ out, 0, 255).astype(np.uint8)


def moby_select(word):
    """The selector ``_selected`` takes, from a moby's: byte 0 names its light set, byte 1 a second and byte 2 the second's
    share / 256 (Ratchet & Clank copies the placed word to the moby whole). No disc places a moby with a share: the games
    set one only while they run."""
    return word & 0xF | (word >> 8 & 0xF) << 4 | (word >> 16 & 0xFF) << 8


def lit_moby(normals, columns, select, colour, sets, metal=None, glow=None):
    """(V, 4) vertex colour bytes of a moby whose posed ``normals`` (V, 3) are unit vectors in the games' axes. ``metal``:
    a mask of its metal layer's vertices, which start from a fixed grey, take a quarter of each light and none from behind,
    and keep a sum's low byte. ``glow``: (a mask, the colour) of what no light falls on (``moby.parts``)."""
    axes = columns[:3, :3] / np.maximum(np.linalg.norm(columns[:3, :3], axis=1, keepdims=True), 1e-12)
    out = np.full((len(normals), 4), 0x80, np.uint8)
    out[:, :3] = lit(sets, select, normals @ axes, np.broadcast_to(np.asarray(colour, np.float64), (len(normals), 3)))
    if metal is not None and metal.any():
        colour_a, along_a, colour_b, along_b = _selected(sets, select)
        shine = np.full((int(metal.sum()), 3), METAL_GREY, np.int64)
        for light, along in ((colour_a, along_a), (colour_b, along_b)):
            facing = np.maximum(-(normals[metal] @ axes @ along[:3]), 0)
            shine += np.floor(32.0 * facing[:, None] * light[:3]).astype(np.int64)
        out[metal, :3] = shine & 0xFF
    if glow is not None:
        out[glow[0], :3] = glow[1]
    return out


# -- fog and sky -----------------------------------------------------------------------------------------

def settings(data):
    """The level settings' dict(background, fog): the colour behind the sky (0-1, None where the level sets none), and
    dict(colour, near, far, near_keep, far_keep): the share of a surface's own colour kept at two camera depths (model
    units), linear between them and level outside; None where the level has none."""
    at = struct.unpack_from('<i', data, 0)[0]
    if at <= 0:
        return dict(background=None, fog=None)
    *colours, near, far, near_keep, far_keep = struct.unpack_from('<6i4f', data, at)
    background, colour = ([c / 255.0 for c in rgb] if all(0 <= c <= 255 for c in rgb) else None
                          for rgb in (colours[:3], colours[3:]))
    fog = None
    if colour and np.isfinite([near, far, near_keep, far_keep]).all() and far > near and min(near_keep, far_keep) < 255:
        fog = dict(colour=colour, near=near / UNITS, far=far / UNITS, near_keep=float(np.clip(near_keep / 255.0, 0, 1)),
                   far_keep=float(np.clip(far_keep / 255.0, 0, 1)))
    return dict(background=background, fog=fog)


def sky(data, game):
    """dict(textures [``gs.Picture``], shells): the sky's shells in the order they are drawn, each blended over the last and
    centred on the camera: dict(positions (V, 3) Y up, uvs, colours (V, 4) with 1 as full, faces {texture or None: tris}), in the
    later two games with ``spin`` (three start angles, what a tick adds to each; units in ``nwo.games.ps2.sky``)."""
    shells, textures = struct.unpack_from('<h', data, 6)[0], struct.unpack_from('<h', data, 0xC)[0]
    if not 0 <= shells <= SHELLS or not 0 <= textures <= SKY_TEXTURES:
        raise ValueError('unexpected sky header')
    table, base = struct.unpack_from('<2i', data, 0x10)
    pictures = []
    for i in range(textures):
        palette, pixels, width, height = struct.unpack_from('<4i', data, table + i * 16)
        pictures.append(gs.picture(width, height, data[base + pixels:base + pixels + max(width * height, 0)],
                                   data[base + palette:base + palette + gs.PALETTE_BYTES], game == 'rac4'))
    offsets, later = struct.unpack_from(f'<{shells}i', data, 0x20), game in ('rac3', 'rac4')
    found = [_shell(data, at, textures, later) for at in offsets]
    for shell, at in zip(found, offsets if later else ()):
        spin = struct.unpack_from('<6h', data, at + 4)
        shell['spin'] = spin[:3], spin[3:]
    return dict(textures=pictures, shells=found)


def _shell(data, at, textures, short):
    """A shell of clusters. Bit 0 of its flags: coloured per vertex and untextured, else textured with an alpha a vertex.
    The later two games store the counts as s16."""
    clusters, flags = struct.unpack_from('<2h' if short else '<2i', data, at)
    if not 0 <= clusters <= 0x4000:
        raise ValueError('unexpected sky cluster count')
    positions, uvs, colours, faces, base = [], [], [], {}, 0
    for i in range(clusters):
        start, count, tris, vertex_at, extra_at, face_at = struct.unpack_from('<i5h', data, at + 0x20 + i * 0x20)
        vertices = np.frombuffer(data, '<i2', count * 4, start + vertex_at).reshape(-1, 4)
        if flags & 1:
            uvs.append(np.zeros((count, 2)))
            colours.append(np.frombuffer(data, np.uint8, count * 4, start + extra_at).reshape(-1, 4) / (255.0, 255.0, 255.0, 128.0))
        else:
            uvs.append(np.frombuffer(data, '<i2', count * 2, start + extra_at).reshape(-1, 2) / 4096.0)
            colours.append(np.stack([np.ones(count)] * 3 + [vertices[:, 3] / 128.0], -1))
        positions.append(vertices[:, :3])
        for *corners, texture in np.frombuffer(data, np.uint8, tris * 4, start + face_at).reshape(-1, 4).tolist():
            if max(corners) >= count or (texture != 0xFF and texture >= textures):
                raise ValueError('unexpected sky face')
            faces.setdefault(None if texture == 0xFF or flags & 1 else texture, []).append([base + c for c in corners])
        base += count
    if not base:
        return dict(positions=np.zeros((0, 3)), uvs=np.zeros((0, 2)), colours=np.zeros((0, 4)), faces={})
    return dict(positions=to_y_up(np.concatenate(positions)) / UNITS, uvs=np.concatenate(uvs),
                colours=np.clip(np.concatenate(colours), 0, 1), faces={k: np.array(v, np.int64) for k, v in faces.items()})


# -- the level -------------------------------------------------------------------------------------------

class World:
    """What a ``level.Level`` places and how it is lit."""

    def __init__(self, level):
        self.level, self.game = level, level.game
        if self.game == 'rac4':
            self.gameplay, self.instances = level.section('gameplay_core'), level.section('art_instances')
        else:
            self.gameplay = self.instances = level.gameplay()
        self.sets = light_sets(self.instances, _STATIC[self.game][0])
        self.settings = settings(self.gameplay)

    def terrain_blocks(self):
        """[(name, block)]: the core's terrain, then the chunks the later games stream while Ratchet moves."""
        found, at = [], struct.unpack_from('<i', self.level.index, 0x08)[0]
        if at >= 0 and self.level.bounds and at < len(self.level.core):
            found.append(('terrain', self.level.block(at)))
        for chunk, sector, count in self.level.entry.chunks:
            if chunk:   # chunk 0 is the core's
                raw = self.level.disc.image.sectors(sector, count)
                tfrags = struct.unpack_from('<i', raw)[0]
                if tfrags > 0:
                    found.append((f'terrain_chunk_{chunk}', wad.unpack(raw[tfrags:])))
        return found

    def ties(self):
        return ties(self.instances, self.game)

    def shrubs(self):
        return shrubs(self.instances, self.game)

    def mobys(self):
        placed = mobys(self.gameplay, self.game)
        if self.game in ('rac2', 'rac3'):
            from nwo.games.ps2 import later     # which needs this module first
            return later.recoloured(placed, self.level)
        return recoloured(placed, self.level.number) if self.game == 'rac1' else placed

    def sky(self):
        """The level's ``sky`` with what moves in it (``nwo.games.ps2.sky.animate``), or None."""
        at = struct.unpack_from('<i', self.level.index, 0x10)[0]
        return animate(self.level, sky(self.level.block(at), self.game)) if at > 0 else None
