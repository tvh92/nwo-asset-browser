"""Ties (level pieces) and shrubs (small scenery) of the PS2 games.

Written from Wrench (https://github.com/chaoticgd/wrench, GPL-3.0-or-later, by chaoticgd and contributors):
``src/engine/tie.h/.cpp`` and ``src/engine/shrub.h/.cpp``. The ties' normals, which the later games reach through the
class's lighting remap, and the opaque blend setting follow OpenRAC's notes (https://github.com/OpenRAC/OpenRAC,
``extractor/ties.py``, ``gc_tie_colours.py`` and ``shrubs.py``, MIT, Copyright (c) 2026 Krystof "Lynder063" Malinda).

A packet holds the parts of one GS packet, each with the quadword it is written to; replaying the writes in address order
gives the strips and the texture of each. A tie material's setup takes 6 quadwords, a shrub's 5, a strip's tag 1 and a
vertex 3. Only the ties' highest level of detail is read, and not Going Commando's second texture pass.
"""
from __future__ import annotations

import struct

import numpy as np

from nwo.games.ps2.mesh import angle_normals, to_y_up

CLAMP_1, ALPHA_1 = 0x08, 0x42
NO_TEXTURE = 0xFF
SHRUB_NORMALS = 24
# Offsets in the tie class header: packet count, texture count, material setups, normals.
_TIE = {'rac1': (0x20, 0x23, 0x2C, 0x0C)}
_TIE_LATER = (0x0C, 0x0F, 0x1C, 0x34)
FLAT_SLOT = 511
STCYCL, STMOD, V4_32, V4_16 = 0x01, 0x05, 0x6C, 0x6D


def _span(data, at, size):
    if at < 0 or size < 0 or at + size > len(data):
        raise ValueError(f'range 0x{at:X}+0x{size:X} runs past the class')
    return data[at:at + size]


def _scale(value):
    if not np.isfinite(value) or value <= 0:
        raise ValueError('unexpected class scale')
    return value / 1024.0


def clamps(setup):
    """(S, T): whether the CLAMP_1 quadword of a material's setup keeps the texture from repeating on each axis."""
    for at in range(0, len(setup) - 15, 16):
        low, high, register = struct.unpack_from('<iiB', setup, at)
        if register == CLAMP_1:
            return low & 3 == 1, high & 3 == 1
    return False, False


def _part(name, positions, normals, uvs, faces, scale, light=None, clamped=None):
    """``light``: how a level lights the class (``world.lit_static``): dict(normals (S, 3) in the game's axes, weights (V, S)),
    a vertex's colour being the weighted mean of the colours of the class's light slots."""
    if not positions:
        raise ValueError('the class has no vertices')
    positions, normals = to_y_up(positions) * scale, to_y_up(normals)
    missing = np.linalg.norm(normals, axis=1) < 1e-6
    if missing.any():   # vertices on the class's flat colour store no normal: they take their faces'
        tris = np.array([t for rows in faces.values() for t in rows], np.int64).reshape(-1, 3)
        p = positions[tris]
        cross = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        cross[1::2] *= -1   # a strip's faces alternate; a sign is all that is lost where they do not
        for corner in range(3):
            own = missing[tris[:, corner]]
            normals[tris[own, corner]] = cross[own]
    return dict(name=name, role='body', positions=positions, normals=normals,
                uvs=np.array(uvs, np.float64).reshape(-1, 2) / 4096.0, joints=None, weights=None, faces=faces,
                light=light, clamps=clamped or {})


def _strip(vertices, faces):
    faces += [tuple(vertices[i:i + 3]) for i in range(len(vertices) - 2)]


# -- ties ------------------------------------------------------------------------------------------------

def _slot_terms(data):
    """Per vertex of the highest detail, in packet order: ((light slot, weight), ...) from the class's lighting remap."""
    at = struct.unpack_from('<I', data, 0x34)[0] + struct.unpack_from('<H', data, 0x2A)[0]
    sizes, at, cache = _span(data, at, 32), at + 32, []
    for size in sizes:
        if not size:
            break
        chunk, at = _span(data, at, size * 16), at + size * 16
        lengths = struct.unpack_from('<8H', chunk)
        found, q = [()] * (lengths[6] * 4), 16
        for i in range(q, q + lengths[0], 4):
            source, target = struct.unpack_from('<2H', chunk, i)
            found[target >> 2] = ((source >> 2, 1),)
        q += lengths[0]
        for first, second, length in ((1, 1, lengths[1]), (1, 3, lengths[2])):   # weights of the two packed slots
            for i in range(q, q + length, 4):
                word = struct.unpack_from('<I', chunk, i)[0]
                found[(word & 0x3FFC) >> 2] = (((word >> 23) & 0x1FF, first), ((word >> 14) & 0x1FF, second))
            q += length
        for i in range(q, q + lengths[3], 8):
            a, b, c, target = struct.unpack_from('<4H', chunk, i)
            found[target >> 2] = ((a >> 2, 2), (b >> 2, 1), (c >> 2, 1))
        q += lengths[3]
        for i in range(q, q + lengths[4], 8):
            word, d, target = struct.unpack_from('<I2H', chunk, i)
            found[target >> 2] = (((word >> 2) & 0x1FF, 1), ((word >> 11) & 0x1FF, 1), ((word >> 20) & 0x1FF, 1), (d >> 2, 1))
        cache += found
    table = struct.unpack_from('<I', data)[0]
    terms, at = [], 0
    for packet in range(data[0x0C]):
        count = data[table + 16 * packet + 10]
        terms += cache[at:at + count]
        at += (count + 3) // 4 * 4
    return terms


def _later_normals(data, game):
    """(one normal per vertex of the highest detail, in packet order; the class's light slots) (Going Commando on)."""
    records, count = struct.unpack_from('<IH', data, 0x34)
    records += 16 if game == 'rac4' else 0   # Deadlocked has a 16-byte header here (measured, meaning unknown)
    codes = np.frombuffer(_span(data, records, count * 8), np.uint8).reshape(-1, 8)
    slots, terms = angle_normals(codes[:, 6], codes[:, 7]), _slot_terms(data)
    # The class's flat colour, when it has one, takes the last slot; otherwise a class of 512 slots lights that slot too.
    flat = tuple(data[0x4C:0x50]) if struct.unpack_from('<H', data, 0x3C)[0] & 0x10 else None
    rows = [sum((slots[s] * w for s, w in row if s < count and (s != FLAT_SLOT or flat is None)), np.zeros(3)) for row in terms]
    weights = np.zeros((len(terms), FLAT_SLOT + 1), np.float32)
    for vertex, row in enumerate(terms):
        for slot, weight in row:
            weights[vertex, slot] += weight / sum(w for _s, w in row)
    # Deadlocked: bit 0 of the header's second word scales every lit slot by a byte of its record (Map-O-Matic's finding).
    scaled = game == 'rac4' and struct.unpack_from('<I', data, records - 16 + 4)[0] & 1
    light = dict(normals=slots, weights=weights, flat=flat, scales=codes[:, 5] / 128.0 if scaled else None)
    return np.array(rows).reshape(-1, 3), light


def _opaque(setup):
    """Whether a material setup's ALPHA_1 draws the source colour whatever the texels' alpha."""
    low, high, register = struct.unpack_from('<iiB', setup, 64)
    if register != ALPHA_1:
        return False
    a, b, c, d = (low >> shift & 3 for shift in (0, 2, 4, 6))
    return (a == b and d == 0) or (c == 2 and high & 0xFF == 0x80 and a == 0 and b == d)


def tie(data, game):
    """(parts, notes, texture slots drawn opaque) of a tie class."""
    packets_at, textures_at, setups_at, normals_at = _TIE.get(game, _TIE_LATER)
    _span(data, 0, 0x70)
    table, scale = struct.unpack_from('<I', data)[0], _scale(struct.unpack_from('<f', data, 0x40)[0])
    materials = data[textures_at]
    setups = _span(data, struct.unpack_from('<I', data, setups_at)[0], materials * 80)
    opaque = frozenset(i for i in range(materials) if _opaque(setups[i * 80:i * 80 + 80]))
    notes, stored, light = [], None, None
    try:
        if game == 'rac1':
            at = struct.unpack_from('<I', data, normals_at)[0]
            stored = np.frombuffer(data, '<i2', min(64, (len(data) - at) // 8) * 4, at).reshape(-1, 4)[:, :3].astype(float)
        else:
            stored, light = _later_normals(data, game)
    except (ValueError, IndexError, struct.error):
        notes.append('The class\'s stored normals do not decode; faces keep the strips\' order')
    positions, normals, uvs, faces, base, passes, used = [], [], [], {}, 0, 0, []
    for number in range(data[packets_at]):
        entry = _span(data, table + number * 16, 16)
        start = table + struct.unpack_from('<I', entry)[0]
        control = _span(data, start, max(entry[8] * 16, 0x2C))
        targets, sources = struct.unpack_from('<4i', control), struct.unpack_from('<4i', control, 16)
        strips = [struct.unpack_from('<4B', control, 0x2C + i * 4) for i in range(control[0x23])]
        packed = _span(data, start + entry[8] * 16, entry[9] * 16)
        plain = (control[0x28] - 4) // 2
        if plain < 0:
            raise ValueError(f'packet {number}: unexpected vertex sizes')
        raw = [struct.unpack_from('<3hH3hH', packed, i * 16) for i in range(plain)]
        for at in range(plain * 16, len(packed) - 23, 24):
            raw.append(struct.unpack_from('<3h', packed, at + 8) + struct.unpack_from('<H', packed, at + 6)
                       + struct.unpack_from('<3hH', packed, at + 16))
        if game == 'rac1':   # a light slot byte for each plain vertex, then the first of four for each extended one
            lights = _span(data, start + entry[10] * 16, entry[11] * 4)
            extended = (plain + 3) // 4 * 4
            rows = [lights[i] & 0x3F if i < plain else lights[extended + 4 * (i - plain)] & 0x3F for i in range(len(raw))]
        else:
            rows = range(base, base + len(raw))
            base += entry[10]
            passes += bool(entry[11])
        writes = {}
        for row, vertex in zip(rows, raw):
            for address in {vertex[3], vertex[7]} - {0}:
                writes[address] = (vertex, row)
        address, shader, strip, open_, slot = 6, 1, 0, [], sources[0] // 80
        while writes or strip < len(strips):
            if strip < len(strips) and strips[strip][2] == address:
                _strip(open_, faces.setdefault(slot, []))
                open_ = []
                strip, address = strip + 1, address + 1
            elif address in writes:
                vertex, row = writes.pop(address)
                open_.append(len(positions))
                positions.append(vertex[:3])
                uvs.append(vertex[4:6])
                normals.append(stored[row] if stored is not None and row < len(stored) else (0.0, 0.0, 0.0))
                used.append(row)
                address += 3
            elif shader < 4 and targets[shader - 1] == address:
                _strip(open_, faces.setdefault(slot, []))
                open_, slot, shader, address = [], sources[shader] // 80, shader + 1, address + 6
            else:
                raise ValueError(f'packet {number}: nothing is written to quadword {address}')
        _strip(open_, faces.setdefault(slot, []))
    if any(not 0 <= slot < materials for slot, tris in faces.items() if tris):
        raise ValueError('a strip names no material of the class')
    if passes:
        notes.append('The class has a second texture pass, which is not drawn')
    if game == 'rac1' and stored is not None:   # a row is the light slot itself
        light = dict(normals=stored / 32768.0, weights=(np.array(used)[:, None] == np.arange(len(stored))).astype(np.float32))
    elif light is not None:
        weights, rows = light['weights'], np.array(used, np.int64)
        light['weights'] = np.where((rows < len(weights))[:, None], weights[np.minimum(rows, len(weights) - 1)], 0.0)
    clamped = {i: clamps(setups[i * 80:i * 80 + 80]) for i in range(materials)}
    return [_part('body', positions, normals, uvs, faces, scale, light, clamped)], notes, opaque


# -- shrubs ----------------------------------------------------------------------------------------------

def _unpacks(data):
    at, found = 0, []
    while at + 4 <= len(data) and len(found) < 3:
        word = struct.unpack_from('<I', data, at)[0]
        command, count, at = word >> 24, (word >> 16) & 0xFF or 256, at + 4
        if command in (V4_32, V4_16):
            size = count * (16 if command == V4_32 else 8)
            found.append((command, _span(data, at, size)))
            at += size
        elif command not in (0, STCYCL, STMOD):
            raise ValueError(f'unexpected VIF command 0x{command:02X}')
    if [c for c, _d in found] != [V4_32, V4_16, V4_16]:
        raise ValueError('unexpected VIF program')
    return [d for _c, d in found]


def shrub(data, game):
    """(parts, notes, texture slots drawn opaque) of a shrub class."""
    _span(data, 0, 0x40)
    scale, count = _scale(struct.unpack_from('<f', data, 0x20)[0]), struct.unpack_from('<h', data, 0x28)[0]
    table = _span(data, struct.unpack_from('<i', data, 0x2C)[0], SHRUB_NORMALS * 8)
    stored = np.frombuffer(table, '<i2').reshape(-1, 4)[:, :3].astype(float)
    positions, normals, uvs, faces, used, clamped = [], [], [], {}, [], {}
    for number in range(count):
        offset, size = struct.unpack_from('<2i', data, 0x40 + number * 8)
        control, first, second = _unpacks(_span(data, offset, size))
        materials, tags, vertices, _at = struct.unpack_from('<4i', control)
        if min(materials, tags, vertices) < 0 or vertices * 8 > min(len(first), len(second)):
            raise ValueError(f'packet {number}: unexpected counts')
        kinds = {}
        for i in range(tags):
            low, target = struct.unpack_from('<Q4xi', control, 16 + i * 16)
            kinds[target] = low >> 47 & 7   # the GS primitive: 3 a triangle list, 4 a strip
        setups = {}
        for i in range(materials):
            at = 16 + tags * 16 + i * 64
            slot = struct.unpack_from('<i', control, at + 48)[0]
            setups[struct.unpack_from('<i', control, at + 12)[0]] = slot
            clamped[slot] = clamps(control[at:at + 64])
        address, slot, kind, open_ = 0, None, None, []

        def close():
            if open_:
                if slot is None or not 0 <= slot < 16 or kind not in (3, 4):
                    raise ValueError(f'packet {number}: vertices before their material or tag')
                target = faces.setdefault(slot, [])
                if kind == 4:
                    _strip(open_, target)
                else:
                    target.extend(tuple(open_[i:i + 3]) for i in range(0, len(open_) - 2, 3))
        v = 0
        while v < vertices or address in kinds or address in setups:
            if address in kinds:
                close()
                open_, kind, address = [], kinds[address], address + 1
            elif address in setups:
                close()
                open_, slot, address = [], setups[address], address + 5
            else:
                x, y, z, target = struct.unpack_from('<4h', first, v * 8)
                if target == address - 3 and v:   # short packets repeat their last vertex
                    break
                if target != address:
                    raise ValueError(f'packet {number}: nothing is written to quadword {address}')
                s, t, _q, normal = struct.unpack_from('<4h', second, v * 8)
                if normal & 0x7FFF >= SHRUB_NORMALS:
                    raise ValueError(f'packet {number}: unexpected normal')
                open_.append(len(positions))
                positions.append((x, y, z))
                uvs.append((s, t))
                normals.append(stored[normal & 0x7FFF])
                used.append(normal & 0x7FFF)
                v, address = v + 1, address + 3
        close()
    light = dict(normals=stored / 32768.0, weights=(np.array(used)[:, None] == np.arange(SHRUB_NORMALS)).astype(np.float32))
    return [_part('body', positions, normals, uvs, faces, scale, light, clamped)], [], frozenset()
