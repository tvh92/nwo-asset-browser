"""Ties (level pieces) and shrubs (small scenery) of the PS2 games.

Written from Wrench (https://github.com/chaoticgd/wrench, GPL-3.0-or-later, by chaoticgd and contributors):
``src/engine/tie.h/.cpp`` and ``src/engine/shrub.h/.cpp``. The ties' normals, which the later games reach through the
class's lighting remap, and the opaque blend setting follow OpenRAC's notes (https://github.com/OpenRAC/OpenRAC,
``extractor/ties.py``, ``gc_tie_colours.py`` and ``shrubs.py``, MIT, Copyright (c) 2026 Krystof "Lynder063" Malinda).

A packet holds the parts of one GS packet, each with the quadword it is written to; replaying the writes in address order
gives the strips and the texture of each. A tie material's setup takes 6 quadwords, a shrub's 5, a strip's tag 1 and a
vertex 3. Only the ties' highest level of detail is read.

From Going Commando on a tie packet can be drawn twice (``Layer``). Where its second texture pass is stored follows the
ratchet3-pc-remaster project (``port/uyafmt/src/tie.rs``, GPL-3.0) and OpenRAC's ``ties.py``; what its data means per game was
read from the three games' level programs, which also move some textures by a matrix the packet names.
"""
from __future__ import annotations

from collections import namedtuple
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
# How a second pass gets its texture coordinates: from the normal against the view, from the view reflected at the normal,
# from the same in the class's own axes, or stored ones.
NORMAL, EYE, SPHERE, STORED = 1, 2, 3, 4

# What a packet adds to its plain first pass. ``slot``: the second pass's material, None without one; ``kind``: the source of its
# coordinates; ``colour``: (r, g, b), 128 for 1, instead of the lit vertex colours; (``keep``, ``amount``, ``masked``): the
# picture is first pass * keep + second pass * amount, with ``masked`` times the first pass's alpha. ``slide`` and ``own_slide``: the
# number of the matrix that moves the second and the first pass's texture, 0 for none.
Layer = namedtuple('Layer', 'slot kind colour keep amount masked slide own_slide')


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


def _part(name, positions, normals, uvs, faces, scale, light=None, clamped=None, layered=None):
    """``light``: how a level lights the class (``world.lit_static``): dict(normals (S, 3) in the game's axes, weights (V, S)),
    a vertex's colour being the weighted mean of the colours of the class's light slots. ``layered``: None or, for a tie with
    a ``Layer``, dict(faces {(slot, Layer or None): triangles}, vectors (V, 3)): per vertex a unit normal, Y-up, or for
    ``STORED`` coordinates (S, T, 0)."""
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
                light=light, clamps=clamped or {}, layered=layered)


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


def _blended(setup):
    """(keep, amount, masked) of a second pass's ALPHA_1 (``Layer``)."""
    low, high, register = struct.unpack_from('<iiB', setup, 64)
    a, b, c, d = (low >> shift & 3 for shift in (0, 2, 4, 6))
    if register == ALPHA_1:
        if a == b and d == 0:
            return 0, 1.0, False
        if a == 0 and b == 2 and c in (1, 2) and d in (1, 2):   # the texture times the frame's alpha or a constant
            return int(d == 1), 1.0 if c == 1 else (high & 0xFF) / 128.0, c == 1
    raise ValueError(f'its blending 0x{low:X} is unknown')


def _signed(words, shift, bits):
    return ((words >> shift & (1 << bits) - 1) ^ 1 << bits - 1) - (1 << bits - 1)


def _second(data, start, entry, vertices, setups, game):
    """([a ``Layer`` per material slot of the packet], (V, 3) vectors) of a packet that has a second pass or a moving texture,
    else None."""
    flags, shaders = entry[14], entry[4]
    normal, eye, sphere, stored, own, shift = (1, 0, 0, 4, 2, 2) if game == 'rac2' else (0, 2, 4, 16, 1, 4)
    slide = flags >> shift
    if not entry[11]:
        if not flags & own or not slide:
            return None
        return [Layer(None, 0, (128, 128, 128), 1, 0.0, False, 0, slide)] * shaders, None
    kind = next((k for bit, k in ((normal, NORMAL), (eye, EYE), (sphere, SPHERE), (stored, STORED)) if flags & bit), None)
    if kind is None:
        raise ValueError(f'its flags 0x{flags:X} are unknown')
    at = start + entry[11] * 16
    slots = [offset // 80 for offset in struct.unpack_from(f'<{shaders}i', data, at)]
    colour, counts = struct.unpack_from('<4I', data, at + 16), struct.unpack_from('<2I', data, at + 32)
    if sum(counts) != vertices or max(colour) > 255 or not all(0 <= s and s * 80 < len(setups) for s in slots):
        raise ValueError('its sizes do not fit the packet')
    body = _span(data, at + 48, entry[15] * (32 if kind == SPHERE else 16))
    if kind == STORED:
        vectors = np.zeros((entry[15] * 4, 3))
        vectors[:, :2] = np.frombuffer(body, '<i2').reshape(-1, 2) / 4096.0
    elif kind == SPHERE:   # four rough positions, which the real ones replace here, then four normals, axis by axis
        vectors = to_y_up(np.frombuffer(body, np.int8).reshape(-1, 2, 4, 4)[:, 1, :3].transpose(0, 2, 1).reshape(-1, 3))
    else:
        words = np.frombuffer(body, '<u4').astype(np.int64)
        vectors = to_y_up(np.stack([_signed(words, 0, 11), _signed(words, 11, 11), 2 * _signed(words, 22, 10)], -1))
    if len(vectors) < vertices:
        raise ValueError('its data is short')
    if kind != STORED:
        vectors = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)
    layers = [Layer(slot, kind, colour[:3], *_blended(setups[slot * 80:slot * 80 + 80]), slide if kind == STORED else 0, 0)
              for slot in slots]
    return layers, vectors


def centre(kind, data, game):
    """The middle of a Ratchet & Clank class's bounding sphere, in Y-up model units."""
    at, scale = (0x30, 0x40) if kind == 'tie' else (0x00, 0x20)
    unit = struct.unpack_from('<f', data, scale)[0]
    return tuple(float(v) for v in to_y_up([struct.unpack_from('<3f', data, at)])[0] * unit)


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
    positions, normals, uvs, faces, base, used = [], [], [], {}, 0, []
    split, vectors, unread = {}, [], set()   # the faces again, apart where a layer is; a vector per vertex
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
        layers, own = [None] * 4, None
        if game != 'rac1':
            try:
                layers, own = _second(data, start, entry, len(raw), setups, game) or (layers, own)
            except (ValueError, struct.error) as error:
                unread.add(str(error))
        writes = {}
        for i, (row, vertex) in enumerate(zip(rows, raw)):
            for address in {vertex[3], vertex[7]} - {0}:
                writes[address] = (vertex, row, i)
        address, shader, strip, open_, slot = 6, 1, 0, [], sources[0] // 80

        def close():
            _strip(open_, faces.setdefault(slot, []))
            _strip(open_, split.setdefault((slot, layers[shader - 1]), []))
        while writes or strip < len(strips):
            if strip < len(strips) and strips[strip][2] == address:
                close()
                open_ = []
                strip, address = strip + 1, address + 1
            elif address in writes:
                vertex, row, i = writes.pop(address)
                vectors.append((0.0, 0.0, 0.0) if own is None else own[i])
                open_.append(len(positions))
                positions.append(vertex[:3])
                uvs.append(vertex[4:6])
                normals.append(stored[row] if stored is not None and row < len(stored) else (0.0, 0.0, 0.0))
                used.append(row)
                address += 3
            elif shader < 4 and targets[shader - 1] == address:
                close()
                open_, slot, shader, address = [], sources[shader] // 80, shader + 1, address + 6
            else:
                raise ValueError(f'packet {number}: nothing is written to quadword {address}')
        close()
    if any(not 0 <= slot < materials for slot, tris in faces.items() if tris):
        raise ValueError('a strip names no material of the class')
    if any(layer and layer.slot is not None for _slot, layer in split):
        notes.append('The class has a second texture pass, a reflection or a second picture, which only the level viewer draws')
    notes += [f'A second texture pass of the class does not decode: {error}' for error in sorted(unread)]
    layered = dict(faces=split, vectors=np.array(vectors)) if any(layer for _slot, layer in split) else None
    if game == 'rac1' and stored is not None:   # a row is the light slot itself
        light = dict(normals=stored / 32768.0, weights=(np.array(used)[:, None] == np.arange(len(stored))).astype(np.float32))
    elif light is not None:
        weights, rows = light['weights'], np.array(used, np.int64)
        light['weights'] = np.where((rows < len(weights))[:, None], weights[np.minimum(rows, len(weights) - 1)], 0.0)
    clamped = {i: clamps(setups[i * 80:i * 80 + 80]) for i in range(materials)}
    return [_part('body', positions, normals, uvs, faces, scale, light, clamped, layered)], notes, opaque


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
