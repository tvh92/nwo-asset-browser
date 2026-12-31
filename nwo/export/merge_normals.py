"""One normal for vertices that share a place on a round surface (the PS2 games).

Their packets store a vertex again wherever a strip, a joint set or a texture seam ends, often with another normal than its twin's.
On the console that hardly shows; under Blender's lights it draws creases over round shapes, such as the blimp of Ratchet & Clank.
Vertices at one place get one normal where the faces that meet there bend less than ``LIMIT``; sharper edges keep theirs. Only
normals change: positions, UVs, weights, triangles and vertex counts stay as stored.
"""
from __future__ import annotations

import numpy as np

LIMIT = 44.0        # degrees between neighbouring faces; under the 45 of an eight-sided prism, whose edges are meant
GRID = 2e4          # places are compared in this share of the model's size
SAME = 0.9999       # cosine from which normals already agree


def _unit(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-12)


def merged(positions, normals, triangles, limit=LIMIT):
    """(new unit normals, how many vertices got another one) of one mesh."""
    positions, normals = np.asarray(positions, np.float64), _unit(np.asarray(normals, np.float64))
    triangles = np.asarray(triangles, np.int64).reshape(-1, 3)
    if not len(triangles):
        return normals, 0
    corners = positions[triangles]
    faces = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])     # as long as twice the face's area
    around = np.zeros_like(positions)
    for corner in range(3):
        np.add.at(around, triangles[:, corner], faces)
    around = _unit(around)
    used = np.unique(triangles)
    size = max(float(np.ptp(positions[used], axis=0).max()), 1e-12)
    _places, where = np.unique(np.round(positions[used] / size * GRID).astype(np.int64), axis=0, return_inverse=True)
    order = np.argsort(where.reshape(-1), kind='stable')
    starts = np.flatnonzero(np.diff(where.reshape(-1)[order])) + 1
    result, least = normals.copy(), np.cos(np.radians(limit))
    for twins in np.split(used[order], starts):
        if len(twins) < 2 or (normals[twins] @ normals[twins].T).min() > SAME:
            continue
        near = around[twins] @ around[twins].T >= least
        left = set(range(len(twins)))
        while left:                                       # neighbours of neighbours too, so a round surface stays one
            group, edge = set(), {left.pop()}
            while edge:
                group |= edge
                edge = {b for a in edge for b in left if near[a, b]}
                left -= edge
            total = normals[twins[sorted(group)]].sum(axis=0)
            if len(group) > 1 and np.linalg.norm(total) > 0.5:
                result[twins[sorted(group)]] = _unit(total)
    return result, int(((result * normals).sum(axis=1) < SAME).sum())


def merge_parts(parts, groups):
    """Merge the normals of an export's parts in place and return how many vertices changed. ``groups`` names each part's
    surface: meshes of one surface that only differ in texture are smoothed over their seam, a metal layer or a lower
    detail over the same place is not mixed in."""
    changed = 0
    for group in dict.fromkeys(groups):
        rows = [p['arrays'] for p, g in zip(parts, groups) if g == group and p['arrays']['normals'] is not None]
        if not rows:
            continue
        firsts = np.cumsum([0] + [len(a['positions']) for a in rows])
        normals, count = merged(np.concatenate([a['positions'] for a in rows]), np.concatenate([a['normals'] for a in rows]),
                                np.concatenate([np.asarray(a['triangles'], np.int64) + first for a, first in zip(rows, firsts)]))
        changed += count
        if count:
            for a, first, last in zip(rows, firsts, firsts[1:]):
                a['normals'] = normals[first:last].astype(np.float32)
    return changed
