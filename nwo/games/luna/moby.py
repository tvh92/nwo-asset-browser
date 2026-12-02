"""Old-engine (Tools of Destruction, Quest for Booty) mobys: the animated and interactive models of a level.

Ported from ReLunacy (https://github.com/VELD-Dev/ReLunacy, GPL-3.0), by NefariousTechSupport, VELD-Dev and
contributors: ``Loading/Objects/OldMoby.cs``, ``Loading/Objects/Moby.cs``, ``Loading/Objects/MobyBangle.cs``,
``Loading/Meshes/MobyMesh.cs``, ``Loading/Objects/MobySkeleton.cs``, ``MobySkeletonReader.cs``, ``MobyBone.cs`` and
``Loading/Readers/MobyReader.cs`` (``ConvertMoby``, ``ExtractSkinData``, ``ConvertSkeleton``).

A moby prototype is one 0xC0-byte record of main.dat section 0xD100 (the level's mobys, by index):
+0x00 bounding sphere, +0x14 u16 bone count, +0x16 u16 clip count, +0x18 u16 bangle count, +0x20 skeleton pointer,
+0x24 clip list pointer, +0x28 bangle array pointer, +0x34 index buffer offset, +0x38 vertex buffer offset, +0x3C float
scale, +0x68 and +0x6C u32 the last bangle number, +0x70 u64 the default bangle mask (bit n: bangle n shown when the
moby spawns). Pointers are main.dat offsets. A buffer offset with the top bit set is in vertices.dat (section 0x9000 for
vertices, 0x9100 for indices); otherwise it is an offset in textures.dat (RSX local memory).
A bangle (8 bytes) is a mesh array pointer and a mesh count; a bangle is a part the game shows or hides. A mesh (0x40):
+0x00 first index (in u16 indices), +0x04 vertex byte offset in the moby's buffer, +0x08 u16 material (main.dat 0x5000
index), +0x0A u16 vertex count, +0x0C u8 palette size, +0x0D u8 vertex format (0 or 1), +0x12 u16 index count, +0x20
pointer to the mesh's joint palette (u16 skeleton joints that the vertices' local bone numbers index).
The skeleton (0x1C): u16 joint count, u16 root, joint array pointer (8 bytes each: u16 flags, s16 parent, u16 child,
u16 sibling), pointers to the world bind matrices and their inverses (4x4 float, row-vector convention), the scale,
rotation and translation shift bytes, and a pointer to the quantised reference translations.

New engine (A Crack in Time and later, ``Loading/Objects/NewMoby.cs``): each moby is its own IGHW in mobys.dat (found
through assetlookup.dat). Its 0x100-byte section 0xD100 record has +0x18 u16 bangle count, +0x1C u16 joint count, +0x24
bangle array pointer, +0x28 skeleton pointer, +0x50 u64 animset id, +0x70 float scale, +0x98 u64 default bangle mask
and +0xB0 u64 id; section 0xD200 is
its name, 0x5600 its material ids (u64, which mesh material numbers index), 0xE200 its vertices and 0xE100 its indices.
Bangles, meshes, vertices and the skeleton are laid out as in the old engine, with pointers into the moby's own IGHW.
"""
from __future__ import annotations

import numpy as np

from nwo.common import sha
from nwo.games.luna.geometry import (FORMAT0, FORMAT1, SCHEMA, looks, mesh_dict, normalised, packed_vectors,
                                     triangles, uvs_of)

MOBYS, MOBY_SIZE = 0xD100, 0xC0
VERTICES, INDICES = 0x9000, 0x9100
MESH_SIZE, BANGLE_SIZE = 0x40, 8
IN_VERTICES_DAT = 0x80000000


def count(main):
    return main.section(MOBYS).count if MOBYS in main else 0


def record(main, index):
    start, total = main.records(MOBYS, MOBY_SIZE)
    if not 0 <= index < total:
        raise IndexError(f'Moby {index} outside the level\'s {total} mobys')
    at = start + index * MOBY_SIZE
    sphere = main.unpack('4f', at)
    bones, clips, bangles = main.unpack('HHH', at + 0x14)
    skeleton, clip_list, bangle_array = main.unpack('III', at + 0x20)
    index_offset, vertex_offset = main.unpack('II', at + 0x34)
    scale = main.unpack('f', at + 0x3C)[0]
    mask = main.unpack('Q', at + 0x70)[0]
    return dict(index=index, record=at, sphere=sphere, bone_count=bones, clip_count=clips, bangle_count=bangles,
                skeleton=skeleton, clip_list=clip_list, bangles=bangle_array, index_offset=index_offset,
                vertex_offset=vertex_offset, scale=scale, bangle_mask=mask)


def meshes(main, rec):
    """[(bangle, mesh number, fields)] of every mesh of a moby, in bangle order."""
    rows = []
    for bangle in range(rec['bangle_count']):
        pointer, mesh_count = main.unpack('II', rec['bangles'] + bangle * BANGLE_SIZE)
        for number in range(mesh_count):
            at = pointer + number * MESH_SIZE
            first_index, vertex_offset, material, vertex_count = main.unpack('IIHH', at)
            palette_size, vertex_format = main.unpack('BB', at + 0x0C)
            index_count = main.unpack('H', at + 0x12)[0]
            palette = main.u32(at + 0x20)
            rows.append((bangle, number, dict(first_index=first_index, vertex_offset=vertex_offset, material=material,
                                              vertex_count=vertex_count, palette_size=palette_size,
                                              vertex_format=vertex_format, index_count=index_count, palette=palette,
                                              raw=bytes(main.data[at:at + MESH_SIZE]))))
    return rows


def _buffer(level, offset, length, section):
    if not length:
        return b''
    if offset & IN_VERTICES_DAT:
        file = level.vertices
        base = file.section(section).offset + (offset & ~IN_VERTICES_DAT)
        if base + length > len(file.data):
            raise ValueError('Moby buffer runs past vertices.dat')
        return bytes(file.data[base:base + length])
    return level.read('textures.dat', offset, length)


def buffers(level, rec, rows):
    """(vertex bytes, index bytes) of a moby: each read up to the end of its last mesh."""
    vertex_end = max((m['vertex_offset'] + m['vertex_count'] * (FORMAT1 if m['vertex_format'] else FORMAT0).itemsize
                      for _b, _n, m in rows), default=0)
    index_end = max(((m['first_index'] + m['index_count']) * 2 for _b, _n, m in rows), default=0)
    return (_buffer(level, rec['vertex_offset'], vertex_end, VERTICES),
            _buffer(level, rec['index_offset'], index_end, INDICES))


def skeleton(main, rec):
    """The moby's skeleton: joints (index, parent, name, flags), world binds and inverse binds (4x4, column vectors), or
    None for a moby without one."""
    pointer = rec['skeleton']
    if not pointer:
        return None
    count_, root, joints_at, binds_at, inverse_at = main.unpack('HHIII', pointer)
    shifts = main.unpack('BBB', pointer + 0x10)
    if count_ != rec['bone_count']:
        raise ValueError(f'Skeleton holds {count_} joints, the moby record says {rec["bone_count"]}')
    if not count_:
        return None
    joints = []
    for i in range(count_):
        flags, parent, child, sibling = main.unpack('HhHH', joints_at + 8 * i)
        if parent >= count_ or parent < -1:
            raise ValueError(f'Joint {i} has parent {parent} outside the skeleton')
        joints.append(dict(index=i, parent=parent, name=f'joint_{i:03d}', flags=flags, child=child, sibling=sibling))
    # ReLunacy requires exactly one root; new-engine skeletons (Ratchet in A Crack in Time) have several. The rig only
    # needs every parent before its children.
    if not any(j['parent'] < 0 for j in joints) or any(j['parent'] >= j['index'] for j in joints):
        raise ValueError('Skeleton joints are not ordered parent first from a root')

    def matrices(at):
        raw = np.frombuffer(main.data, '>f4', count_ * 16, at).astype(np.float64).reshape(count_, 4, 4)
        return np.transpose(raw, (0, 2, 1))   # row-vector (translation in the last row) -> column-vector
    reference_at = main.u32(pointer + 0x14)
    reference = (np.frombuffer(main.data, '>i2', count_ * 3, reference_at).astype(np.int64).reshape(count_, 3)
                 if reference_at else np.zeros((count_, 3), np.int64))
    return dict(joints=joints, root=root, binds=matrices(binds_at), inverse_binds=matrices(inverse_at),
                shifts=dict(scale=shifts[0], rotation=shifts[1], translation=shifts[2]),
                reference_translations=reference, has_reference_translations=bool(reference_at))


def _skin(rec_mesh, records, palette, joint_count):
    """(per-vertex [(joint, weight)] lists, (n, 4) joints, (n, 4) weights) of a skinned mesh, or None."""
    n = len(records)
    if not len(palette):
        return None
    if rec_mesh['vertex_format'] == 1:
        local = records['bones'].astype(np.int64)
        raw = records['weights'].astype(np.int64)
    else:
        attr = records['attr'].astype(np.int64)
        local = np.abs(np.trunc((attr + 1) / 3.0)).astype(np.int64)[:, None]
        local = np.concatenate([local, np.zeros((n, 3), np.int64)], axis=1)
        raw = np.zeros((n, 4), np.int64)
        raw[:, 0] = 255
    valid = (raw > 0) & (local < len(palette))
    joints = np.where(valid, palette[np.clip(local, 0, len(palette) - 1)], 0)
    valid &= joints < joint_count
    weights = np.where(valid, raw, 0)
    lists = []
    for v in range(n):
        row = [(int(joints[v, k]), weights[v, k] / 255.0) for k in range(4) if weights[v, k]]
        total = sum(w for _j, w in row)
        lists.append([(j, w / total) for j, w in row] if total > 0 else [])
    return lists, joints, weights


NEW_RECORD, NEW_NAME, NEW_MATERIALS, NEW_VERTICES, NEW_INDICES = 0xD100, 0xD200, 0x5600, 0xE200, 0xE100


def record_new(payload):
    """The 0xD100 record of a new-engine moby's own IGHW, in ``record``'s shape (no clip list: clips are in its
    animset)."""
    at = payload.section(NEW_RECORD).offset
    sphere = payload.unpack('4f', at)
    bangles = payload.u16(at + 0x18)
    bones = payload.u16(at + 0x1C)
    bangle_array, skeleton_at = payload.unpack('II', at + 0x24)
    animset = payload.unpack('Q', at + 0x50)[0]
    scale = payload.unpack('f', at + 0x70)[0]
    tuid = payload.unpack('Q', at + 0xB0)[0]
    mask = payload.unpack('Q', at + 0x98)[0]
    name = payload.string(payload.section(NEW_NAME).offset, 512) if NEW_NAME in payload else ''
    return dict(index=0, record=at, sphere=sphere, bone_count=bones, clip_count=0, bangle_count=bangles,
                skeleton=skeleton_at, clip_list=0, bangles=bangle_array, index_offset=0, vertex_offset=0, scale=scale,
                animset=animset, tuid=tuid, name=name, bangle_mask=mask)


def material_ids(payload):
    """The u64 material ids a new-engine moby's or tie's meshes index (section 0x5600)."""
    if NEW_MATERIALS not in payload:
        return []
    section = payload.section(NEW_MATERIALS)
    return list(payload.unpack(f'{section.count}Q', section.offset)) if section.count else []


def buffers_new(payload):
    return (bytes(payload.bytes(NEW_VERTICES)) if NEW_VERTICES in payload else b'',
            bytes(payload.bytes(NEW_INDICES)) if NEW_INDICES in payload else b'')


def decode_new(payload, materials, as_arrays=True, label='moby'):
    """The decoded-model dict of a new-engine moby IGHW (``materials`` as for ``decode``, called with the mesh's local
    material number)."""
    rec = record_new(payload)
    rows = meshes(payload, rec)
    if not rows:
        raise ValueError(f'{label} has no meshes')
    vertex_data, index_data = buffers_new(payload)
    decoded = _assemble(payload, rec, rows, vertex_data, index_data, materials, as_arrays, label,
                        f'int16 * {rec["scale"]!r} (moby record +0x70)')
    decoded.update(moby_name=rec['name'], animset=rec['animset'], tuid=rec['tuid'])
    return decoded


def decode(level, index, materials, as_arrays=True, label=None):
    """The decoded-model dict of moby ``index``. ``materials(shader index) -> material dict`` names each mesh's
    material (index, path, name) and builds the model's material table."""
    main = level.main
    rec = record(main, index)
    label = label or f'{level.name}/moby {index}'
    rows = meshes(main, rec)
    if not rows:
        raise ValueError(f'{label} has no meshes')
    vertex_data, index_data = buffers(level, rec, rows)
    decoded = _assemble(main, rec, rows, vertex_data, index_data, materials, as_arrays, label,
                        f'int16 * {rec["scale"]!r} (moby record +0x3C)')
    decoded.update(moby_index=index, level=level.name)
    return decoded


def _assemble(main, rec, rows, vertex_data, index_data, materials, as_arrays, label, units):
    """The decoded-model dict from a moby's record, mesh rows and buffers (``main``: the IGHW its pointers address)."""
    skel = skeleton(main, rec)
    joint_count = len(skel['joints']) if skel else 0
    scale = rec['scale']
    out_meshes, table, notes = [], {}, []
    for number, (bangle, mesh_number, m) in enumerate(rows):
        if not m['vertex_count'] or not m['index_count']:
            continue
        if m['vertex_format'] not in (0, 1):
            notes.append(f'Mesh {number}: vertex format {m["vertex_format"]} is not decoded')
            continue
        fmt = FORMAT1 if m['vertex_format'] else FORMAT0
        end = m['vertex_offset'] + m['vertex_count'] * fmt.itemsize
        if end > len(vertex_data):
            raise ValueError(f'{label} mesh {number} runs past its vertex buffer')
        records = np.frombuffer(vertex_data, fmt, m['vertex_count'], m['vertex_offset'])
        idx = np.frombuffer(index_data, '>u2', m['index_count'], m['first_index'] * 2)
        tris = triangles(idx, m['vertex_count'], f'{label} mesh {number}')
        positions = records['xyz'].astype(np.float64) * scale
        normals = normalised(packed_vectors(records['normal']), np.array([0.0, 1.0, 0.0]))
        tangents = normalised(packed_vectors(records['tangent']), np.array([1.0, 0.0, 0.0]))
        palette = np.zeros(0, np.int64)
        if m['palette_size'] and m['palette']:
            palette = np.frombuffer(main.data, '>u2', m['palette_size'], m['palette']).astype(np.int64)
        skin = _skin(m, records, palette, joint_count) if joint_count else None
        material = table.get(m['material'])
        if material is None:
            material = table[m['material']] = dict(materials(m['material']), index=len(table))
        out_meshes.append(mesh_dict(number, positions, normals, tangents, uvs_of(records), tris, material,
                                    weights=skin[0] if skin else None, skin=skin[1:] if skin else None,
                                    as_arrays=as_arrays, bangle=bangle, bangle_mesh=mesh_number,
                                    vertex_format=m['vertex_format'], raw_record_hex=m['raw'].hex()))
    if not out_meshes:
        raise ValueError(f'{label} has no drawable meshes')
    joints = [dict(index=j['index'], parent=j['parent'], name=j['name']) for j in skel['joints']] if skel else []
    by_bangle = {}
    for mesh in out_meshes:
        by_bangle.setdefault(mesh['bangle'], []).append(mesh['index'])
    # The game shows or hides each bangle at run time (armour sets, heads, LOD stand-ins); the record's mask is the
    # set a spawned moby starts with, the first look when it leaves any bangle out.
    model_looks = looks([(f'bangle {b}', members) for b, members in sorted(by_bangle.items())], len(rows), 'bangle',
                        default=default_bangles(rec, by_bangle))
    return dict(schema=SCHEMA, game='luna', kind='moby', source=label, looks=model_looks,
                source_units=dict(position=units),
                packed_normal='signed 11:11:10 (ReLunacy PackedNormal)', vertex_count=sum(m['vertex_count'] for m in out_meshes),
                index_count=sum(m['index_count'] for m in out_meshes), mesh_record_count=len(rows),
                selected_mesh_count=len(out_meshes), materials=sorted(table.values(), key=lambda m: m['index']),
                joints=joints, skeleton_joint_count=joint_count, joint_count=joint_count, locators=[],
                meshes=out_meshes, bangle_count=rec['bangle_count'], clip_count=rec['clip_count'],
                section_sizes={}, unsupported_sections=[], unread_sections={}, notes=notes, _skeleton=skel)


def default_bangles(rec, by_bangle):
    """The mesh numbers of the bangles the record's default mask shows, or None when it shows every bangle that has
    meshes (or none of them, or the record has no mask)."""
    mask = rec.get('bangle_mask') or 0
    shown = sorted(m for b, members in by_bangle.items() if b < 64 and mask >> b & 1 for m in members)
    every = sum(len(members) for members in by_bangle.values())
    return shown if 0 < len(shown) < every else None


def geometry_hash(level, index):
    """A digest of a moby's record fields, meshes and buffers: equal digests in two levels are the same model."""
    main = level.main
    rec = record(main, index)
    rows = meshes(main, rec)
    vertex_data, index_data = buffers(level, rec, rows)
    parts = [repr((rec['bone_count'], rec['bangle_count'], rec['scale'], rec['sphere'])).encode()]
    # The material number (+0x08) and the palette pointer (+0x20) are level positions, not geometry.
    parts += [m['raw'][:0x08] + m['raw'][0x0A:0x20] for _b, _n, m in rows]
    parts += [vertex_data, index_data]
    return sha(b''.join(parts))
