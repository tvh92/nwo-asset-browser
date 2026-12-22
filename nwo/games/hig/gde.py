"""The games' models (GDE): materials, texture references, skeleton and the four drawn mesh kinds, for both platforms.

Read from the functions the PS2 executable of Size Matters names (``LOADER_LoadGdeFile``, ``SKIN_DrawMesh``,
``GDEMESH_RenderTieMeshImmediate``, ``GDEMESH_RenderStaticMeshSimple``, ``MATERIAL_Activate``, ``ANIM_CreateOutputMatrices``). The headers are
the same on both platforms. A PSP batch is a list of the console's own graphics commands over a vertex array whose layout a VTYPE
word gives; a PS2 batch is a list of VIF unpacks, one triangle strip per GIF tag. Models are Y-up, in metres after scaling.
"""
from __future__ import annotations

import hashlib
import struct

import numpy as np

PS2, PSP = 0x10001, 0x10011
LEVEL, SKIN, SHRUB, TIE, DEFORM = 0x10000000, 0x10000001, 0x10000003, 0x10000004, 0x10000006
KINDS = {LEVEL: 'level', SKIN: 'skin', SHRUB: 'shrub', TIE: 'tie', DEFORM: 'deform'}
VERSIONS = {(PS2, LEVEL): 3, (PSP, LEVEL): 4, (PS2, SKIN): 2, (PSP, SKIN): 12, (PS2, SHRUB): 2, (PSP, SHRUB): 2,
            (PS2, TIE): 3, (PSP, TIE): (4, 5)}   # 4: the December 2006 build
MATERIAL = 0xF8
SKELETON_TAG, NO_PARENT = 0x44444444, 0xFF
SKIN_LODS, SKELETONS = 6, 3
BOX = 12                 # triangles
CENTIMETRE = 0.01        # the static kinds' unit
# Material flags (``MATERIAL_Activate``): GLOW marks the pixels the bloom picks up, CODE_SCROLL takes the texture's offset from two bytes
# of the object, which its own code moves every frame. ``test`` is the alpha test: 0 passes every alpha on PS2 and those above 8/255 on
# PSP, 1 from half on, others have none. ``blend`` is 0 for alpha blending, 1 additive, 2 subtractive.
TRANSPARENT, GLOW, UNLIT, CODE_COLOUR, CODE_SCROLL = 1, 4, 8, 0x20, 0x40
SORTED_TEST = 18      # the ``test`` of the materials whose triangles are in the sorted tables (``_transparent``), except on skins
SPHERE_MAPPED = 0x10  # in the byte at 0xA7, which only the PSP's display lists read
UNPACKED = {0x60: 4, 0x61: 2, 0x64: 8, 0x65: 4, 0x66: 2, 0x68: 12, 0x69: 6, 0x6A: 3, 0x6C: 16, 0x6D: 8, 0x6E: 4}


def header(data):
    """dict(version, kind, materials [dict], textures [signature], mesh, skeleton) of a model."""
    if len(data) < 0x40:
        raise ValueError('not a GDE model')
    version, kind, count, at, textures, references, _w, mesh, skeleton = struct.unpack_from('<9I', data)
    if version not in (PS2, PSP) or kind not in KINDS:
        raise ValueError(f'not a GDE model (version 0x{version:X}, kind 0x{kind:X})')
    if at + count * MATERIAL > len(data) or references + textures * 20 > len(data) or mesh + 16 > len(data):
        raise ValueError('the GDE header points past the end of the file')
    materials = []
    for i in range(count):
        base = at + i * MATERIAL
        name = data[base:base + 0x60].split(b'\0')[0].decode('latin-1')
        flags, passes, used = struct.unpack_from('<2IH', data, base + 0x68)
        materials.append(dict(name=name or f'material_{i}', flags=flags, passes=passes,
                              slots=list(struct.unpack_from(f'<{min(used, 8)}H', data, base + 0x74)),
                              blend=data[base + 0xA4], test=data[base + 0xA5], psp=version == PSP,
                              sorted=data[base + 0xA5] == SORTED_TEST and kind in (LEVEL, TIE),
                              sphere=data[base + 0xA6] if version == PSP and data[base + 0xA7] & SPHERE_MAPPED else 0))
    return dict(version=version, kind=kind, materials=materials, mesh=mesh, skeleton=skeleton,
                skeletons=struct.unpack_from(f'<{SKIN_LODS}I', data, 0x20),
                textures=[struct.unpack_from('<I', data, references + 20 * i)[0] for i in range(textures)])


# -- triangles --------------------------------------------------------------------------------------------

class _Mesh:
    """Vertices and triangles of one level of detail as they are decoded."""

    def __init__(self):
        self.rows, self.colours, self.faces, self.count = [], [], {}, 0

    def add(self, material, positions, normals, uvs, joints=None, weights=None, kind=4, colours=None):
        n, base = len(positions), self.count
        if kind == 4:
            i = np.arange(max(n - 2, 0))
            tris = np.stack([i, i + 1, i + 2], axis=1)
            tris[1::2, :2] = tris[1::2, 1::-1]
        elif kind == 3:
            tris = np.arange(n // 3 * 3).reshape(-1, 3)
        else:
            raise ValueError(f'primitive {kind} is not a triangle list or strip')
        self.rows.append((positions, normals, uvs, joints, weights))
        self.colours.append(np.ones((n, 4)) if colours is None else colours)
        self.faces.setdefault(material, []).append(tris + base)
        self.count += n

    def part(self, name, role):
        if not self.rows:
            return None
        skinned = self.rows[0][3] is not None
        joined = [np.concatenate([r[i] for r in self.rows]) if i < 3 or skinned else None for i in range(5)]
        faces = {m: np.concatenate(t) for m, t in sorted(self.faces.items())}
        bare = ~joined[1].any(axis=1)
        if bare.any():
            joined[1] = np.where(bare[:, None], _derived_normals(joined[0], np.concatenate(list(faces.values()))), joined[1])
        return dict(name=name, role=role, positions=joined[0], normals=joined[1], uvs=joined[2], joints=joined[3],
                    weights=joined[4], colours=np.concatenate(self.colours), faces=faces, derived_normals=bool(bare.any()))


def _derived_normals(positions, tris):
    """Area-weighted normals of the triangles around each point (vertices at one place share theirs); the strips' winding is
    the stored normals' wherever a file has both."""
    _points, place = np.unique(positions, axis=0, return_inverse=True)
    place, p, total = place.reshape(-1), positions[tris], np.zeros((len(_points), 3))
    cross = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    for corner in range(3):
        np.add.at(total, place[tris[:, corner]], cross)
    return (total / np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-12))[place]


# -- PSP vertices -------------------------------------------------------------------------------------------

def psp_layout(vtype):
    """(numpy dtype, weight count) of a VTYPE word (PSP GE): weights, texture coordinates, colour, normal, position."""
    if vtype >> 11 & 3 or vtype >> 18 & 7 or vtype >> 23 & 1:
        raise ValueError(f'vertex type 0x{vtype:X} is indexed, morphed or in screen space')
    fields, at, largest = [], 0, 1

    def add(name, code, form, size, count):
        nonlocal at, largest
        at = -(-at // size) * size
        fields.append((name, form, count, at))
        at, largest = at + size * count, max(largest, size)
    weights = (vtype >> 14 & 7) + 1 if vtype >> 9 & 3 else 0
    if weights:
        add('weight', *_field(vtype >> 9 & 3, 'u'), weights)
    if vtype & 3:
        add('uv', *_field(vtype & 3, 'u'), 2)
    colour = vtype >> 2 & 7
    if colour:
        if colour < 4:
            raise ValueError(f'vertex type 0x{vtype:X} has an unknown colour format')
        add('colour', colour, '<u4' if colour == 7 else '<u2', 4 if colour == 7 else 2, 1)
    if vtype >> 5 & 3:
        add('normal', *_field(vtype >> 5 & 3, 'i'), 3)
    if not vtype >> 7 & 3:
        raise ValueError(f'vertex type 0x{vtype:X} has no position')
    add('position', *_field(vtype >> 7 & 3, 'i'), 3)
    size = -(-at // largest) * largest
    return np.dtype(dict(names=[f[0] for f in fields], formats=[(f[1], (f[2],)) for f in fields],
                         offsets=[f[3] for f in fields], itemsize=size)), weights


def _field(code, sign):
    return (code, *{1: (f'{sign}1', 1), 2: (f'<{sign}2', 2), 3: ('<f4', 4)}[code])


def _unit(values):
    """Fixed-point components as the GE reads them: 8 bit in 128ths, 16 bit in 32768ths."""
    scale = {1: 128.0, 2: 32768.0, 4: 1.0}[values.dtype.itemsize]
    return values.astype(np.float64) / scale


def psp_colours(words, form, gain=1.0):
    """(V, 4) of 16-bit vertex colours, with 1 leaving a texture as it is. The games set the format when they draw, whatever the
    file's vertex type says: 4444, but 5551 for the level geometry's materials with an alpha test."""
    v = words.reshape(-1).astype(np.uint32)
    if form == 5551:
        return np.stack([(v & 31) / 31 * gain, (v >> 5 & 31) / 31 * gain, (v >> 10 & 31) / 31 * gain, np.ones(len(v))], axis=1)
    return np.stack([(v & 15) / 15 * gain, (v >> 4 & 15) / 15 * gain, (v >> 8 & 15) / 15 * gain, (v >> 12) / 15], axis=1)


def _vertices(data, at, count, layout):
    if at < 0 or at + count * layout.itemsize > len(data):
        raise ValueError('a vertex batch passes the end of the file')
    return np.frombuffer(data, layout, count, at)


def _psp_static(data, mesh, material, vtype, scale, uv_scale, commands, size, vertices, colour=(4444, 1.0)):
    """Draw a command list over a vertex array; the vertex address runs on from one primitive to the next. Returns it."""
    layout, _weights = psp_layout(vtype)
    for word, in struct.iter_unpack('<I', data[commands:commands + size]):
        if word >> 24 == 0x0B:
            break
        if word >> 24 != 4:   # filler between primitives
            continue
        count = word & 0xFFFF
        rows = _vertices(data, vertices, count, layout)
        vertices += count * layout.itemsize
        normals = _unit(rows['normal']) if 'normal' in layout.names else np.zeros((count, 3))
        colours = psp_colours(rows['colour'], *colour) if 'colour' in layout.names else None
        mesh.add(material, _unit(rows['position']) * scale, normals, _unit(rows['uv']) * uv_scale, kind=word >> 16 & 7,
                 colours=colours)
    return vertices


# -- PS2 batches ---------------------------------------------------------------------------------------------

def strips(data, at, size):
    """[{address: (operation, unsigned, raw values)}] of a VIF list: one dict per GIF tag, which starts a new strip."""
    found, end = [], at + size
    if end > len(data):
        raise ValueError('a batch passes the end of the file')
    while at + 4 <= end:
        code, = struct.unpack_from('<I', data, at)
        at += 4
        operation = code >> 24 & 0x7F
        if operation < 0x60:
            if operation not in (0, 1, 0x11, 0x13, 0x14, 0x17):
                raise ValueError(f'VIF command 0x{operation:02X} is not expected in a batch')
            continue
        if operation not in UNPACKED:
            raise ValueError(f'VIF unpack 0x{operation:02X} is not supported')
        length, address = UNPACKED[operation] * (code >> 16 & 0xFF), code & 0x3FF
        if at + length > end:
            raise ValueError('a VIF unpack passes the end of its batch')
        if address == 0:
            found.append({})
        if not found:
            raise ValueError('a batch does not start with a GIF tag')
        found[-1][address] = (operation, bool(code & 0x4000), data[at:at + length])
        at += -(-length // 4) * 4
    for strip in found:
        count, = struct.unpack_from('<I', strip[0][2])
        strip['count'] = count & 0x7FFF
    return found


def _ps2_static(data, mesh, material, scale, uv_scale, at, size):
    for strip in strips(data, at, size):
        count = strip.pop('count')
        uvs = positions = normals = colours = None
        for address, (operation, unsigned, raw) in sorted(strip.items()):
            if address == 0:
                continue
            if operation == 0x65:
                uvs = np.frombuffer(raw, '<i2').reshape(-1, 2) / 1024.0
            elif operation in (0x69, 0x6D):
                positions = np.frombuffer(raw, '<i2').reshape(-1, 3 if operation == 0x69 else 4)[:, :3] / 32768.0
            elif operation == 0x6E and unsigned:
                colours = np.frombuffer(raw, np.uint8).reshape(-1, 4) / 128.0
            elif operation == 0x6E:
                normals = np.frombuffer(raw, np.int8).reshape(-1, 4)[:, :3] / 127.0
        if uvs is None or positions is None or not len(uvs) == len(positions) == count:
            raise ValueError('a static strip has no positions or texture coordinates')
        mesh.add(material, positions * scale, np.zeros((count, 3)) if normals is None else normals, uvs * uv_scale,
                 colours=colours)


# -- transparent triangles -------------------------------------------------------------------------------------

SORTED = {PSP: np.dtype(dict(names=['uv', 'colour', 'normal', 'position'], formats=[('<u2', 2), '<u2', ('i1', 3), ('<f4', 3)],
                             offsets=[0, 4, 6, 12], itemsize=24)),
          PS2: np.dtype(dict(names=['uv', 'colour', 'position'], formats=[('<f4', 2), ('<f4', 4), ('<f4', 3)],
                             offsets=[0, 16, 32], itemsize=48))}
# The texture scale of a kind's solid vertices, on top of the console's own. Measured: the same meshes on both platforms, and
# neighbouring batches, whose coordinates differ by whole repeats only with these.
STORED_UV = {(PSP, TIE): 16, (PSP, LEVEL): 16, (PSP, SHRUB): 1, (PS2, TIE): 1, (PS2, LEVEL): 4, (PS2, SHRUB): 1}
LEVEL_GAIN = 2.0     # the PSP draws level geometry with its texture unit's colour doubling on
SORTED_UV = 2048.0   # the PSP vertices' texture coordinates a whole


def _transparent(data, mesh, version, count, table, gain=1.0):
    """The triangles the game sorts back to front: loose ones with float positions, and a table of their centres."""
    layout = SORTED[version]
    for i in range(count):
        triangles, _run, material, _centres, vertices = struct.unpack_from('<2H3I', data, table + 32 * i + 16)
        rows = _vertices(data, vertices, triangles * 3, layout)
        uvs = rows['uv'] / SORTED_UV if version == PSP else rows['uv'].astype(np.float64)
        normals = _unit(rows['normal']) if version == PSP else np.zeros((len(rows), 3))
        colours = psp_colours(rows['colour'], 4444, gain) if version == PSP else rows['colour'] / 128.0
        mesh.add(material, rows['position'].astype(np.float64) * CENTIMETRE, normals, uvs, kind=3, colours=colours)


# -- mesh kinds ----------------------------------------------------------------------------------------------

def _bone_numbers(data, head, lod, joint_count):
    """The bone of the main skeleton behind each bone number of a skin's level of detail, or None where they are the same. A
    hero skin has a smaller skeleton for its lower levels, with a table that gives the smaller one's bone of each main bone;
    of the main bones that share one, the one with its bind is taken. The six slots are two sets of three levels, and a level
    uses the skeleton of its place in the set: with it, and only with it, the vertices lie at their bones."""
    offsets = head['skeletons'][0], head['skeletons'][lod % SKELETONS]
    if not offsets[1] or offsets[0] == offsets[1]:
        return None
    (_t, count, main), (_t, fewer, small, _rest, _w, table) = (struct.unpack_from(form, data, at) for form, at in
                                                               (('<3I', offsets[0]), ('<6I', offsets[-1])))
    if not table:
        return None
    if not 0 < fewer <= count == joint_count or table + count > len(data) or max(main + 80 * count, small + 80 * fewer) > len(data):
        raise ValueError('a smaller skeleton is not valid')
    binds, own = (np.stack([np.frombuffer(data, '<f4', 16, at + 80 * j) for j in range(n)]) for at, n in ((main, count), (small, fewer)))
    shared, numbers = np.frombuffer(data, np.uint8, count, table), []
    for bone in range(fewer):
        members = np.flatnonzero(shared == bone)
        if not len(members):
            raise ValueError(f'bone {bone} of a smaller skeleton stands for no bone')
        numbers.append(int(members[np.abs(binds[members] - own[bone]).max(1).argmin()]))
    return numbers


def _skin(data, head, joint_count):
    at, psp = head['mesh'], head['version'] == PSP
    u_scale, v_scale, scale = struct.unpack_from('<3f', data, at + 8)
    streams = struct.unpack_from(f'<{SKIN_LODS}I', data, at + 0x18)
    base, = struct.unpack_from('<I', data, at + 0x38)
    parts = []
    for lod, stream in enumerate(streams):
        if not stream:
            continue
        mesh, material, slots, layout, weights, vertices = _Mesh(), 0, {}, None, 0, base
        numbers = _bone_numbers(data, head, lod, joint_count)
        while True:
            word, = struct.unpack_from('<I', data, stream)
            stream += 4
            command, value = word >> 24, word & 0xFFFFFF
            if command == 0xFE:
                break
            if command == 0xFC:
                material = value & 0xF
            elif command in (0xFA, 0xFB):
                bone = value & 0xFFFF
                if numbers is not None:
                    bone = numbers[bone] if bone < len(numbers) else joint_count
                slots[value >> 16] = bone
            elif command == 0x12 and psp:
                layout, weights = psp_layout(value)
            elif command == 0xFD and psp:
                vertices = base + value
            elif command == 4 and psp:
                if layout is None or not weights:
                    raise ValueError('a skinned batch has no bone weights')
                rows = _vertices(data, vertices, value & 0xFFFF, layout)
                vertices += len(rows) * layout.itemsize
                raw = np.rint(_unit(rows['weight']) * 256)
                mesh.add(material, _unit(rows['position']) * scale, _unit(rows['normal']), _unit(rows['uv']) * (u_scale, v_scale),
                         *_bound(raw, slots, joint_count), kind=value >> 16 & 7)
            elif command == 1 and not psp and value:
                _count, _z, size, offset = struct.unpack_from('<4I', data, value)
                for strip in strips(data, offset, size):
                    _ps2_skin(mesh, material, strip, scale, slots, joint_count)
        parts.append(mesh.part(f'lod_{lod}', 'body' if lod == 0 else 'low'))
    return parts


def _bound(raw, slots, joint_count):
    """(joints, weights) with eight columns: the weight columns are matrix slots, which hold bone numbers."""
    count = raw.shape[1]
    table = np.array([slots.get(i, 0) for i in range(count)])
    if (raw[:, [i for i in range(count) if i not in slots]] > 0).any() or (raw.any(axis=0) & (table >= joint_count)).any():
        raise ValueError('a vertex is bound to a bone that is not loaded')
    total = raw.sum(axis=1, keepdims=True)
    if (np.abs(total - 256) > 12).any():
        raise ValueError('bone weights do not add up to one')
    joints, weights = np.zeros((len(raw), 8), np.int64), np.zeros((len(raw), 8))
    weights[:, :count] = raw * 256.0 / total
    joints[:, :count] = np.where(raw > 0, table, 0)
    return joints, weights


def _ps2_skin(mesh, material, strip, scale, slots, joint_count):
    """Six weights a vertex: four bytes, and two shorts behind the texture coordinates."""
    count = strip.pop('count')
    if set(strip) != {0, 1, 2, 3, 5} or [strip[k][0] for k in (1, 2, 3, 5)] != [0x6E, 0x6E, 0x6D, 0x69]:
        raise ValueError('a skinned strip has an unknown layout')
    first, normals = (np.frombuffer(strip[k][2], np.int8).reshape(-1, 4) for k in (1, 2))
    uvs = np.frombuffer(strip[3][2], '<i2').reshape(-1, 4)
    positions = np.frombuffer(strip[5][2], '<u2').reshape(-1, 3)
    if not len(first) == len(normals) == len(uvs) == len(positions) == count:
        raise ValueError('a skinned strip has rows missing')
    raw = np.rint(np.concatenate([first, uvs[:, 2:]], axis=1) * (256 / 127))
    mesh.add(material, (positions.astype(np.float64) - 0x4000) / 0x4000 * scale, normals[:, :3] / 127.0, uvs[:, :2] / 1024.0,
             *_bound(raw, slots, joint_count))


def _tie(data, head):
    at, psp, parts = head['mesh'], head['version'] == PSP, []
    version, lods = struct.unpack_from('<2I', data, at)
    batch = 16 if psp and version > 4 else 12
    for lod in range(lods):
        row, mesh = at + 8 + (0x30 if psp else 0x24) * lod, _Mesh()
        vtype, scale, uv_scale = struct.unpack_from('<I2f', data, row)
        uv_scale *= STORED_UV[head['version'], TIE]
        count, table = struct.unpack_from('<2I', data, row + (0x18 if psp else 0xC))
        vertices, = struct.unpack_from('<I', data, row + 0x10)
        for i in range(count):
            _n, material, _group, size, offset = struct.unpack_from('<H2B2I', data, table + batch * i)
            if psp:
                vertices = _psp_static(data, mesh, material, vtype, scale * CENTIMETRE, uv_scale, offset, size, vertices)
            else:
                _ps2_static(data, mesh, material, scale * CENTIMETRE, uv_scale, offset, size)
        _transparent(data, mesh, head['version'], *struct.unpack_from('<2I', data, row + (0x20 if psp else 0x14)))
        parts.append(mesh.part(f'lod_{lod}', 'body' if lod == 0 else 'low'))
    return parts


def _shrub(data, head):
    at, mesh = head['mesh'], _Mesh()
    vtype, scale, uv_scale = struct.unpack_from('<I2f', data, at + 4)
    uv_scale *= STORED_UV[head['version'], SHRUB]
    size, offset, _z, _length, vertices = struct.unpack_from('<5I', data, at + 0x24)
    if head['version'] == PSP:
        _psp_static(data, mesh, 0, vtype, scale * CENTIMETRE, uv_scale, offset, size, vertices)
    else:
        _ps2_static(data, mesh, 0, scale * CENTIMETRE, uv_scale, offset, size)
    return [mesh.part('lod_0', 'body')]


def _level(data, head):
    """A level's own geometry: batches per material and group, each with its bounds."""
    at, psp, mesh = head['mesh'], head['version'] == PSP, _Mesh()
    scale, uv_scale, vtype, count, table = struct.unpack_from('<2f3I', data, at + 4)
    scale, uv_scale = scale * 32768 * CENTIMETRE, uv_scale * STORED_UV[head['version'], LEVEL]
    for i in range(count):
        material, groups, group_table = struct.unpack_from('<2HI', data, table + 8 * i)
        tested = material < len(head['materials']) and head['materials'][material]['test'] < 2
        colour = 5551 if tested else 4444, LEVEL_GAIN
        for g in range(groups):
            _mask, batches, batch_table, clear, clear_table = struct.unpack_from('<2H3I', data, group_table + 16 * g)
            for b in range(batches):
                if psp:
                    size, _length, offset, _z, vertices = struct.unpack_from('<2H3I', data, batch_table + 40 * b + 4)
                    _psp_static(data, mesh, material, vtype, scale, uv_scale, offset, size, vertices, colour)
                else:
                    _flags, size, offset = struct.unpack_from('<2HI', data, batch_table + 24 * b)
                    _ps2_static(data, mesh, material, scale, uv_scale, offset, size)
            _transparent(data, mesh, head['version'], clear, clear_table, LEVEL_GAIN)
    return [mesh.part('lod_0', 'body')]


def least_alpha(part, slot):
    """The lowest alpha among the vertices of one material's triangles."""
    tris = part['faces'].get(slot)
    return 1.0 if tris is None or not len(tris) else float(part['colours'][tris.reshape(-1), 3].min())


def _detail_levels(found):
    """The different meshes among a model's levels of detail, the finest first. Some slots of a skin hold the mesh of
    another slot, or a box that stands for one the game loads from another file."""
    def triangles(part):
        return sum(len(t) for t in part['faces'].values())
    most, kept = max(map(triangles, found), default=0), []
    for part in sorted(found, key=triangles, reverse=True):
        box = triangles(part) == BOX and most > 4 * BOX and len(part['positions']) == 2 * BOX
        if not box and not any(np.array_equal(part['positions'], other['positions']) for other in kept):
            kept.append(part)
    return [dict(part, name=f'lod_{i}', role='body' if i == 0 else 'low') for i, part in enumerate(kept)]


def parts(data, joint_count=0):
    """(parts for ``ps2.mesh.assemble``, keyed by material number; the header) of a model."""
    head = header(data)
    if head['kind'] == DEFORM:
        raise ValueError('deformable meshes are not decoded')
    version, = struct.unpack_from('<I', data, head['mesh'])
    known = VERSIONS[head['version'], head['kind']]
    if version not in (known if isinstance(known, tuple) else (known,)):
        raise ValueError(f'{KINDS[head["kind"]]} mesh version {version} is not supported')
    try:
        found = _skin(data, head, joint_count) if head['kind'] == SKIN else {
            TIE: _tie, SHRUB: _shrub, LEVEL: _level}[head['kind']](data, head)
    except struct.error:
        raise ValueError('the mesh points past the end of the file') from None
    found = _detail_levels([part for part in found if part is not None])
    for part in found:
        for slot in part['faces']:
            if slot >= len(head['materials']):
                raise ValueError(f'the mesh names material {slot} of {len(head["materials"])}')
    return found, head


def skeleton(data):
    """dict(joints [{index, parent, name}], inverse_binds, binds, helpers) of a skinned model, or None. A stored matrix is the
    inverse bind for row vectors, in the units the vertices are stored in (the mesh's scale turns both into metres); the
    parent's number follows it. The files name no bone."""
    head = header(data)
    at = head['skeleton']
    if not at or head['kind'] != SKIN:
        return None
    scale, = struct.unpack_from('<f', data, head['mesh'] + 0x10)
    tag, count, table = struct.unpack_from('<3I', data, at)
    if tag != SKELETON_TAG or not 0 < count < NO_PARENT or table + count * 80 > len(data):
        raise ValueError('the skeleton header is not valid')
    rows = np.frombuffer(data, np.dtype([('matrix', '<f4', (4, 4)), ('tag', '<u4'), ('parent', 'u1'), ('rest', 'u1', (11,))]), count, table)
    inverse = rows['matrix'].astype(np.float64).transpose(0, 2, 1)
    inverse[:, :3, 3] *= scale
    if not np.isfinite(inverse).all() or (np.abs(np.linalg.det(inverse[:, :3, :3])) < 1e-12).any():
        raise ValueError('a skeleton matrix is singular')
    parents = [-1 if p == NO_PARENT else int(p) for p in rows['parent']]
    for j, parent in enumerate(parents):
        if parent >= j:
            raise ValueError(f'bone {j} names parent {parent}')
    return dict(joints=[dict(index=j, parent=p, name=f'joint_{j:03d}') for j, p in enumerate(parents)],
                inverse_binds=inverse, binds=np.linalg.inv(inverse), helpers={})


def skeleton_digests(data, found):
    """(digest of the parents, digest of the parents and the rest pose) of a ``skeleton``, or None: which models share one."""
    if found is None:
        return None
    parents = bytes(j['parent'] + 1 for j in found['joints'])
    return hashlib.sha1(parents).hexdigest(), hashlib.sha1(parents + (found['binds'].round(3) + 0.0).tobytes()).hexdigest()
