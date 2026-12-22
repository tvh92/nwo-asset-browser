"""Old-engine (Tools of Destruction, Quest for Booty) ties: the static, instanced scenery models of a level.

Ported from ReLunacy (https://github.com/VELD-Dev/ReLunacy, GPL-3.0), by NefariousTechSupport, VELD-Dev and
contributors: ``Loading/Objects/Tie.cs``, ``Loading/Objects/TieMetadata.cs`` (``TieMetadataOld``),
``Loading/Meshes/TieMesh.cs`` and ``Loading/Readers/TieReader.cs`` (``ReadTiesOld``, ``ConvertTie``).

A tie is one 0x80-byte record of main.dat section 0x3400: +0x00 mesh array pointer, +0x0F u8 mesh count, +0x14 vertex
buffer start and +0x18 its size (bytes into vertices.dat section 0x9000), +0x20 float x, y, z scale, +0x64 name pointer
(0 in the retail game). A mesh (0x40): +0x00 u32 first index (u16 indices in vertices.dat section 0x9100, local to the
mesh's vertices), +0x04 u16 first vertex in the tie's buffer, +0x08 u16 vertex count, +0x12 u16 index count, +0x28 u16
material (main.dat 0x5000 index), +0x2A u16 second material of a two-layer mesh (0xFFFF: none). Vertices are
VertexFormat0; the scale is per axis, so normals are divided and tangents multiplied by it before normalising.

New engine (A Crack in Time and later, ``TieMetadataNew``): each tie is its own IGHW in ties.dat, with the same 0x3400
record (its name at +0x64), its vertices in section 0x3000 and indices in 0x3200. A mesh's material is the byte at +0x2A,
an index into the tie's u64 material ids (section 0x5600); when every mesh has 0 there and the byte at +0x26 holds
in-range, not all zero numbers, +0x26 is the index (ReLunacy ``ResolveNewShaderIndices``). Normals are not rescaled.
"""
from __future__ import annotations

import numpy as np

from nwo.common import sha
from nwo.games.luna.geometry import FORMAT0, SCHEMA, mesh_dict, normalised, packed_vectors, triangles, uvs_of

TIES, TIE_SIZE, MESH_SIZE = 0x3400, 0x80, 0x40
WIDE_TIE_SIZE = 0x90   # All 4 One and later: four more words after +0x80, the fields above unmoved
VERTICES, INDICES = 0x9000, 0x9100
NEW_VERTICES, NEW_INDICES = 0x3000, 0x3200


def count(main):
    return main.section(TIES).count if TIES in main else 0


def record(main, index):
    section = main.section(TIES)
    if section.length not in (TIE_SIZE, WIDE_TIE_SIZE):
        raise ValueError(f'{main.label}: section 0x{TIES:X} stride 0x{section.length:X}, expected 0x80 or 0x90')
    if not 0 <= index < section.count:
        raise IndexError(f'Tie {index} outside the {section.count} ties')
    at = section.offset + index * section.length
    meshes_at = main.u32(at)
    mesh_count = main.unpack('B', at + 0x0F)[0]
    buffer_start, buffer_size = main.unpack('II', at + 0x14)
    scale = main.unpack('3f', at + 0x20)
    name_at = main.u32(at + 0x64)
    rows = []
    for number in range(mesh_count):
        m = meshes_at + number * MESH_SIZE
        first_index = main.u32(m)
        first_vertex = main.u16(m + 4)
        vertex_count = main.u16(m + 8)
        index_count = main.u16(m + 0x12)
        material, second = main.unpack('HH', m + 0x28)
        rows.append(dict(first_index=first_index, first_vertex=first_vertex, vertex_count=vertex_count,
                         index_count=index_count, material=material, second_material=second,
                         raw=bytes(main.data[m:m + MESH_SIZE])))
    return dict(index=index, record=at, meshes=rows, buffer_start=buffer_start, buffer_size=buffer_size,
                scale=scale, name=main.string(name_at) if name_at else '')


def _vertices(level, rec, m):
    file = level.vertices
    base = file.section(VERTICES).offset + rec['buffer_start'] + m['first_vertex'] * FORMAT0.itemsize
    if base + m['vertex_count'] * FORMAT0.itemsize > len(file.data):
        raise ValueError('Tie vertices run past vertices.dat')
    return np.frombuffer(file.data, FORMAT0, m['vertex_count'], base)


def _indices(level, m):
    file = level.vertices
    base = file.section(INDICES).offset + m['first_index'] * 2
    if base + m['index_count'] * 2 > len(file.data):
        raise ValueError('Tie indices run past vertices.dat')
    return np.frombuffer(file.data, '>u2', m['index_count'], base)


def new_materials(rec, material_count):
    """Each mesh's material number of a new-engine tie (+0x2A, or +0x26 under ResolveNewShaderIndices' rule)."""
    first = [m['raw'][0x2A] for m in rec['meshes']]
    alternate = [m['raw'][0x26] for m in rec['meshes']]
    if (material_count >= 2 and rec['meshes'] and all(v == 0 for v in first)
            and all(v < material_count for v in alternate) and any(alternate)):
        return alternate
    return first


def _payload_array(payload, sid, dtype, count, start):
    section = payload.section(sid)
    base = section.offset + start
    if base + count * np.dtype(dtype).itemsize > section.offset + section.size:
        raise ValueError(f'Tie data runs past section 0x{sid:X}')
    return np.frombuffer(payload.data, dtype, count, base)


def decode_new(payload, materials, as_arrays=True, label='tie'):
    """The decoded-model dict of a new-engine tie IGHW (``materials`` called with the mesh's local material number)."""
    from nwo.games.luna.moby import material_ids
    rec = record(payload, 0)
    numbers = new_materials(rec, len(material_ids(payload)))
    for m, number in zip(rec['meshes'], numbers):
        m['material'], m['second_material'] = number, 0xFFFF
    decoded = _assemble(
        rec, label, materials, as_arrays, old=False,
        vertices=lambda m: _payload_array(payload, NEW_VERTICES, FORMAT0, m['vertex_count'],
                                          rec['buffer_start'] + m['first_vertex'] * FORMAT0.itemsize),
        indices=lambda m: _payload_array(payload, NEW_INDICES, '>u2', m['index_count'], m['first_index'] * 2))
    decoded['tie_name'] = rec['name']
    return decoded


def decode(level, index, materials, as_arrays=True, label=None):
    """The decoded-model dict of tie ``index`` (``materials`` as for moby.decode)."""
    rec = record(level.main, index)
    label = label or f'{level.name}/tie {index}'
    decoded = _assemble(rec, label, materials, as_arrays, old=True, vertices=lambda m: _vertices(level, rec, m),
                        indices=lambda m: _indices(level, m))
    decoded.update(tie_index=index, level=level.name)
    return decoded


def vertex_light(records):
    """(n, 4) float32 per vertex of an old-engine tie: half the baked light multiplier (0 to 2) and the vertex alpha, both
    packed in the int16 after the position, then ones. ReLunacy's ``VertexFormat0.cs``, from the retail vertex programs:
    fract(|w| / 32768) x 2 and fract(|w| / 128)."""
    packed = np.abs(records['attr'].astype(np.int32))
    out = np.ones((len(packed), 4), np.float32)
    out[:, 0], out[:, 1] = packed % 32768 / 32768.0, packed % 128 / 128.0
    return out


def _assemble(rec, label, materials, as_arrays, old, vertices, indices):
    scale = np.array(rec['scale'], np.float64)
    if not np.all(np.isfinite(scale)) or np.any(scale == 0):
        raise ValueError(f'{label} has an invalid scale {rec["scale"]}')
    out, table, notes = [], {}, []
    for number, m in enumerate(rec['meshes']):
        if not m['vertex_count'] or not m['index_count']:
            continue
        records = vertices(m)
        tris = triangles(indices(m), m['vertex_count'], f'{label} mesh {number}')
        positions = records['xyz'].astype(np.float64) * scale
        bend = scale if old else 1.0   # the old engine corrects normals and tangents for the per-axis scale
        normals = normalised(packed_vectors(records['normal']) / bend, np.array([0.0, 1.0, 0.0]))
        tangents = normalised(packed_vectors(records['tangent']) * bend, np.array([1.0, 0.0, 0.0]))
        material = table.get(m['material'])
        if material is None:
            material = table[m['material']] = dict(materials(m['material']), index=len(table))
        if m['second_material'] != 0xFFFF:
            notes.append(f'Mesh {number}: two-layer mesh; its second material ({m["second_material"]}) and blend mask '
                         'are not drawn')
        out.append(mesh_dict(number, positions, normals, tangents, uvs_of(records), tris, material,
                             as_arrays=as_arrays, raw_record_hex=m['raw'].hex(),
                             **(dict(vertex_light=vertex_light(records)) if old else {})))
    if not out:
        raise ValueError(f'{label} has no drawable meshes')
    from nwo.games.luna.geometry import looks
    return dict(schema=SCHEMA, game='luna', kind='tie', source=label,
                source_units=dict(position=f'int16 * {tuple(rec["scale"])!r} (tie record +0x20)'),
                packed_normal='signed 11:11:10 (ReLunacy PackedNormal)',
                vertex_count=sum(m['vertex_count'] for m in out), index_count=sum(m['index_count'] for m in out),
                mesh_record_count=len(rec['meshes']), selected_mesh_count=len(out),
                materials=sorted(table.values(), key=lambda m: m['index']), joints=[], skeleton_joint_count=0,
                joint_count=0, locators=[], looks=looks([], len(rec['meshes']), 'mesh'), meshes=out, section_sizes={},
                unsupported_sections=[], unread_sections={}, notes=notes, _skeleton=None)


def geometry_hash(level, index):
    rec = record(level.main, index)
    parts = [repr(rec['scale']).encode()]
    for m in rec['meshes']:
        parts.append(m['raw'][4:0x14])   # vertex window and counts (the first index is a level position)
        if m['vertex_count']:
            parts.append(_vertices(level, rec, m).tobytes())
        if m['index_count']:
            parts.append(_indices(level, m).tobytes())
    return sha(b''.join(parts))
