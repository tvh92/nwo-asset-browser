"""Mesh pieces the PS2 class decoders share, and the decoded-model dict the viewer and the exporters read.

The games are Z-up with a moby's front along +X; the viewer and the exports are Y-up with the front along +Z, so a vector
(x, y, z) becomes (y, z, x): a rotation, applied to every position, normal, joint and key.
"""
from __future__ import annotations

import numpy as np

SCHEMA = 'nwo-ps2-model-v1'
UNTEXTURED, CHROME, GLASS = -1, -2, -3   # texture slots a packet names besides the class's own 0..15
AXES = (1, 2, 0)


def to_y_up(vectors):
    return np.asarray(vectors, np.float64).reshape(-1, 3)[:, AXES]


def angle_normals(azimuth, elevation):
    """Unit normals of angles in 256ths of a turn."""
    a, e = np.asarray(azimuth) * (np.pi / 128), np.asarray(elevation) * (np.pi / 128)
    return np.stack([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)], axis=1)


def oriented(tris, positions, normals):
    """Triangles without zero-area ones, each turned to face its vertices' stored normals: the strips keep no winding (the
    games draw both faces)."""
    tris = np.asarray(tris, np.int64).reshape(-1, 3)
    if not len(tris):
        return tris
    p = positions[tris]
    cross = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    keep = np.einsum('ij,ij->i', cross, cross) > 1e-24
    flip = np.einsum('ij,ij->i', cross, normals[tris].sum(axis=1)) < 0
    tris = np.where(flip[:, None], tris[:, ::-1], tris)
    return tris[keep]


def _tangents(positions, normals, uvs, tris):
    """Per-vertex unit tangents along +U. The games store none; the materials have no normal map, so nothing is lit by
    them, but the model schema carries them."""
    total = np.zeros_like(positions)
    if len(tris):
        p, t = positions[tris], uvs[tris]
        e1, e2, d1, d2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
        area = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
        safe = np.where(np.abs(area) > 1e-12, area, np.inf)[:, None]
        face = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) / safe
        for corner in range(3):
            np.add.at(total, tris[:, corner], face)
    total -= normals * np.einsum('ij,ij->i', total, normals)[:, None]
    length = np.linalg.norm(total, axis=1, keepdims=True)
    axis = np.where(np.abs(normals[:, :1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
    fallback = np.cross(normals, axis)
    fallback /= np.maximum(np.linalg.norm(fallback, axis=1, keepdims=True), 1e-12)
    return np.where(length > 1e-9, total / np.maximum(length, 1e-12), fallback)


def mesh_dict(index, part, slot, tris, material, as_arrays, joint_count):
    """One mesh of the decoded-model schema: the triangles of ``part`` (a decoded packet list) that use one texture slot,
    with only their vertices."""
    used, local = np.unique(tris, return_inverse=True)
    tris = local.reshape(-1, 3)
    positions, normals, uvs = part['positions'][used], part['normals'][used], part['uvs'][used]
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.where(length > 1e-6, normals / np.maximum(length, 1e-12), [[0.0, 1.0, 0.0]])
    tangents = _tangents(positions, normals, uvs, tris)
    count = len(used)
    colours = part.get('vertex_colour')   # a High Impact Games model's (nwo.viewer.hig_effects), 1 a whole
    signs, weights, extra = np.ones(count), None, {}
    if joint_count and part.get('joints') is not None:
        joints, raw = part['joints'][used], part['weights'][used]
        weights = [[(int(j), w / 256.0) for j, w in zip(js, ws) if w] for js, ws in zip(joints.tolist(), raw.tolist())]
        slots = ((0, 0), (0, 8 - joints.shape[1]))   # the viewer takes eight joints a vertex
        extra = dict(skin_joint_array=np.pad(joints, slots), skin_weight_array=np.pad(raw / 256.0, slots))
    uv_blender = np.stack([uvs[:, 0], 1.0 - uvs[:, 1]], axis=1)   # V up, as the other games' decoders give it
    if not as_arrays:
        positions, normals, tangents, uv_blender = ([tuple(r) for r in a.tolist()]
                                                    for a in (positions, normals, tangents, uv_blender))
        tris, signs = tris.tolist(), signs.tolist()
    return dict(**extra, index=index, first_vertex=0, first_index=0, index_count=len(tris) * 3, vertex_count=count,
                flags=0, material_index=material['index'], triangles=tris, positions=positions, normals=normals,
                uv0=uv_blender, uv1=None, colors=None, tangents=tangents, tangent_signs=signs, tangent_w=signs,
                packed_normals=None, raw_vectors=None, uv0_secondary_packed=None, static_vector_eligible=False,
                weights=weights if weights is not None else [None] * count,
                unweighted_vertices=0 if weights is not None else count, skinned=weights is not None, material=material,
                index_base='local', vertex_colour=None if colours is None else colours[used],
                light_bytes=part['light_bytes'][used] if part.get('light_bytes') is not None else None, memberships=[dict(look=0, lod=0)], part=part['name'], texture_slot=slot)


def _lod(index, meshes):
    return dict(index=index, start=min(meshes), count=len(meshes), meshes=list(meshes))


def assemble(kind, label, parts, materials, as_arrays=True, joints=(), notes=(), units=''):
    """The decoded-model dict of ``parts``: dicts of name, role ('body', 'low', 'bangle', 'metal'), positions, normals, uvs
    (V down), joints and weights ((n, 3) arrays, weights in 256ths, or None) and faces {texture slot: triangles}.
    ``materials(slot) -> {'path', 'name'}`` names a slot's material."""
    table, meshes, members = {}, [], []
    for part in parts:
        mine = []
        for slot, tris in part['faces'].items():
            tris = oriented(tris, part['positions'], part['normals'])
            if not len(tris):
                continue
            info = materials(slot)
            material = table.setdefault(info['path'], dict(info, index=len(table)))
            mine.append(len(meshes))
            meshes.append(mesh_dict(len(meshes), part, slot, tris, material, as_arrays, len(joints)))
        if mine:
            members.append((part['name'], part['role'], mine))
    if not meshes:
        raise ValueError(f'{label} has no drawn triangles')
    looks = []

    def add(name, *lods):
        looks.append(dict(index=len(looks), name=name, source='class packet lists',
                          lods=[_lod(i, lod) for i, lod in enumerate(lods) if lod]))
    body = [m for _n, role, ms in members if role == 'body' for m in ms]
    low = [m for _n, role, ms in members if role == 'low' for m in ms]
    bangles = [(n, ms) for n, role, ms in members if role == 'bangle']
    metal = [m for _n, role, ms in members if role == 'metal' for m in ms]
    if body:
        add('body', body, low)
    if bangles:
        if body:
            add('body and every bangle', body + [m for _n, ms in bangles for m in ms])
        for name, ms in bangles:
            add(name, ms)
    if metal:
        add('metal layer', metal)
    return dict(schema=SCHEMA, game='ps2', kind=kind, source=label, looks=looks, source_units=dict(position=units),
                packed_normal='azimuth and elevation bytes' if kind == 'moby' else 'int16 vectors',
                vertex_count=sum(m['vertex_count'] for m in meshes), index_count=sum(m['index_count'] for m in meshes),
                mesh_record_count=len(meshes), selected_mesh_count=len(meshes),
                materials=sorted(table.values(), key=lambda m: m['index']), joints=list(joints),
                skeleton_joint_count=len(joints), joint_count=len(joints), locators=[], meshes=meshes, section_sizes={},
                unsupported_sections=[], unread_sections={}, notes=list(notes))
