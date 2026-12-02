"""Old-engine vertex formats and the decoded-model dict shared by mobys and ties.

Ported from ReLunacy (https://github.com/VELD-Dev/ReLunacy, GPL-3.0), by NefariousTechSupport, VELD-Dev and
contributors: ``Loading/Vertices/VertexFormat0.cs``, ``VertexFormat1.cs`` and ``PackedNormal.cs``.

VertexFormat0 (0x14 bytes, big-endian): int16 x, y, z, int16 attribute (a bone code on mobys, baked light scale and
vertex alpha on ties), half u, v, packed normal, packed tangent. VertexFormat1 (0x1C, skinned): int16 x, y, z, int16
(vertex alpha on the new engine, unconfirmed on the old), 4 bone bytes, 4 weight bytes (/255), half u, v, packed normal,
packed tangent. A packed vector is signed 11:11:10 (x bits 0-10, y 11-21, z 22-31), each lane divided by its largest
magnitude (1023, 1023, 511).
"""
from __future__ import annotations

import numpy as np

SCHEMA = 'nwo-luna-model-v1'
FORMAT0 = np.dtype([('xyz', '>i2', 3), ('attr', '>i2'), ('uv', '>f2', 2), ('normal', '>u4'), ('tangent', '>u4')])
FORMAT1 = np.dtype([('xyz', '>i2', 3), ('attr', '>i2'), ('bones', 'u1', 4), ('weights', 'u1', 4), ('uv', '>f2', 2),
                    ('normal', '>u4'), ('tangent', '>u4')])
assert FORMAT0.itemsize == 0x14 and FORMAT1.itemsize == 0x1C


def _signed(value, bits):
    value = value.astype(np.int64)
    return np.where(value >= 1 << (bits - 1), value - (1 << bits), value)


def packed_vectors(words):
    """(n, 3) float64 unit vectors of packed signed 11:11:10 words (degenerate ones become +Y)."""
    words = np.asarray(words, np.uint32)
    x = _signed(words & 0x7FF, 11) / 1023.0
    y = _signed((words >> 11) & 0x7FF, 11) / 1023.0
    z = _signed((words >> 22) & 0x3FF, 10) / 511.0
    v = np.stack([x, y, z], axis=1)
    return v


def normalised(v, fallback):
    length = np.linalg.norm(v, axis=1, keepdims=True)
    out = np.where(length > 1e-6, v / np.maximum(length, 1e-12), fallback)
    return out


def triangles(indices, vertex_count, label):
    """(m, 3) int64 triangle list of a mesh's index buffer (old-engine meshes are triangle lists)."""
    indices = np.asarray(indices, np.int64)
    if len(indices) % 3:
        raise ValueError(f'{label}: {len(indices)} indices is not a triangle list')
    if len(indices) and (indices.min() < 0 or indices.max() >= vertex_count):
        raise ValueError(f'{label}: indices fall outside its {vertex_count} vertices')
    return indices.reshape(-1, 3)


def mesh_dict(index, positions, normals, tangents, uvs, tris, material, weights=None, skin=None, as_arrays=True,
              **extra):
    """One mesh in the decoded-model schema the viewer and the exporters read (see games/rcra/model.py)."""
    count = len(positions)
    signs = np.ones(count)
    if not as_arrays:
        def rows(a):
            return [tuple(r) for r in np.asarray(a).tolist()]
        positions, normals, tangents, uvs = rows(positions), rows(normals), rows(tangents), rows(uvs)
        tris, signs = np.asarray(tris).tolist(), signs.tolist()
    skin_extra = {}
    if skin is not None:
        skin_extra = dict(skin_joint_array=skin[0], skin_weight_array=skin[1])
    return dict(**skin_extra, **extra,
                index=index, first_vertex=0, first_index=0, index_count=len(tris) * 3, vertex_count=count, flags=0,
                material_index=material['index'] if material else 0, triangles=tris, positions=positions,
                normals=normals, uv0=uvs, uv1=None, colors=None, tangents=tangents, tangent_signs=signs,
                tangent_w=signs, packed_normals=None, raw_vectors=None, uv0_secondary_packed=None,
                static_vector_eligible=False, weights=weights if weights is not None else [None] * count,
                unweighted_vertices=0 if weights is not None else count, skinned=weights is not None,
                material=material, index_base='local', memberships=[dict(look=0, lod=0)])


def looks(groups, mesh_count, label, default=None):
    """Browser looks over named mesh groups: look 0 holds every mesh, then one look per group (one LOD each).
    ``groups`` is [(name, [mesh indices])]. ``default`` (mesh indices): the game's own default set, which then comes
    first, before every mesh."""
    rows = []
    if default:
        rows.append(dict(index=0, name=f'default {label}s', source='record default mask',
                         lods=[dict(index=0, start=min(default), count=len(default), meshes=list(default))]))
    rows.append(dict(index=len(rows), name=f'all {label}s', source='all groups',
                     lods=[dict(index=0, start=0, count=mesh_count, meshes=list(range(mesh_count)))]))
    if len(groups) > 1:
        for name, members in groups:
            rows.append(dict(index=len(rows), name=name, source=label,
                             lods=[dict(index=0, start=min(members), count=len(members), meshes=list(members))]))
    return rows


def uvs_of(records):
    """(n, 2) float64 UV0, V flipped for the Blender convention like the other games' decoders."""
    uv = records['uv'].astype(np.float64)
    return np.stack([uv[:, 0], 1.0 - uv[:, 1]], axis=1)
