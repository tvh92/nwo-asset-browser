"""The check of whole levels for ``nwo.games.hig.inspect --verify``: each is loaded as the level viewer loads it."""
from __future__ import annotations

from collections import Counter
from importlib import import_module
import queue
import threading

import numpy as np

from nwo.games.hig import bog

SHEAR = 1e-3      # the cosine two axes of a placement may keep
MARGIN = 0.25     # of the level geometry's size, around it


def placements(source, level):
    """{zone: (n, 4, 4) matrices} of a level's gameplay file."""
    gameplay = bog.Bog(source._data(level['gameplay']))
    found = {zone: [thing.matrix for thing in gameplay.statics(kind)] for zone, kind in (('ties', 'tie'), ('shrubs', 'shrub'))}
    found['mobys'] = [moby.matrix for moby in gameplay.mobys() if moby.placed]
    return {zone: np.array(rows).reshape(-1, 4, 4) for zone, rows in found.items()}


def sheared(matrices):
    """How many placements have axes that are not at right angles."""
    axes = matrices[:, :3, :3]
    axes = axes / np.maximum(np.linalg.norm(axes, axis=2, keepdims=True), 1e-12)
    turned = np.abs(axes @ axes.transpose(0, 2, 1) - np.eye(3))
    return int((turned.max(axis=(1, 2)) > SHEAR).sum()) if len(matrices) else 0


def check(source, path):
    """(counts, notes) of a level; raises where it does not load."""
    scene = import_module(source.LEVELS)
    out, shapes, row, notes = queue.Queue(), {}, Counter(), []
    scene.load_level(source, path, out, threading.Event())
    while not out.empty():
        event = out.get()
        if event[0] == 'fatal' or event[0] == 'error' and 'holds no model' not in event[2] and 'is not decoded' not in event[2]:
            raise ValueError(' '.join(event[1:]))
        if event[0] == 'error':
            notes.append(event[2])
            row['level_unresolved_statics'] += int(event[2].split()[0])
        elif event[0] == 'model':
            shapes[event[1]] = event[2]
            row['level_instances'] += len(event[2]['instance_colours'])
        elif event[0] == 'actor_summary':
            for reason, count in event[1]['reasons'].items():
                row[f'level_mobys_left_out: {reason}'] += count
            row['level_mobys_drawn'] += event[1]['resolved']
        elif event[0] == 'world':
            row['levels_with_fog'] += event[1]['fog'] is not None
            row['levels_with_sky'] += event[1]['sky'] is not None
        elif event[0] == 'done':
            row['levels_loaded'] += 1
    for shape in shapes.values():
        if shape['instance_colours'].shape[1:] != (len(shape['positions']) // 3, 4):
            raise ValueError('a model has no colour for each vertex of each instance')
    level = scene.find_level(source, path)
    found, bounds = getattr(scene, 'placements', placements)(source, level), None
    every = np.concatenate(list(found.values()))
    ground = [entry for entry in source.index['models'] if any(r in entry['references'] for r in level['geometry'])]
    if ground and ground[0]['path'] in shapes:
        low, high = (np.array(side) for side in shapes[ground[0]['path']]['bounds'])
        margin = MARGIN * np.linalg.norm(high - low)
        bounds = low - margin, high + margin
    for zone, matrices in found.items():
        row[f'level_{zone}'] += len(matrices)
    row['level_sheared'] += sheared(every)
    if bounds is not None and len(every):
        inside = ((every[:, 3, :3] >= bounds[0]) & (every[:, 3, :3] <= bounds[1])).all(axis=1)
        row['level_inside_the_ground_box'] += int(inside.sum())
        row['level_outside_the_ground_box'] += int((~inside).sum())
    return row, notes
