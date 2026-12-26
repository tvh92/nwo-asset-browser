"""Rift Apart level zones: the models a ``.zone`` places, and the groups that make one object of many of them.

A zone is a toc header (36 bytes) and a DAT1 with the section tags of the 2016 zones (``levels.zone_format``), but other
records:

    0xC6A5905E  u64[n] asset ids of the placed models, then u32[n] offsets of their paths
    0x6987F172  u32[m] offsets of the instance records inside 0x06ABCAB2
    0x06ABCAB2  instance records, 0x140 bytes each:
        +0x000  float32[16]  4x4 matrix, row vectors (rows 0-2 = local axes with scale, row 3 = translation)
        +0x040  float32[7]   bounds in model space: centre xyz, radius, half extents xyz
        +0x100  u64          instance id
        +0x108  u64          group id: the instances of one placed object share it; 0 = placed on its own
        +0x110  u16          index into the model list (the u16 after it is another field, mostly 0)
        +0x134  u32          first material override row, 0xFFFFFFFF if none
    0xE4158AC3  material override rows: u32 0, u32 CRC-32 of the material slot name, u64 replacement material id. No count
                is stored with an instance: its rows run to the next row some instance starts at, or to the end.

The other fields are not decoded. All 9,046 installed zones read, and on a sample 98% of the override rows name a
material slot of the model they fall to (the rest name slots the model no longer has, as in the 2016 zones).

Large objects, such as the Sargasso flagships and the prison ship's hull, exist only as such a group: no model file holds
them. ``assemblies`` finds the groups a model is part of, and ``placements`` returns one in its own frame."""
from collections import Counter, namedtuple
import struct

import numpy as np

from nwo.games.rcra.toc import sections

HEADER = 36
HEAP, OFFSETS, MODELS, OVERRIDES = 0x06ABCAB2, 0x6987F172, 0xC6A5905E, 0xE4158AC3
RECORD = 0x140
NONE = 0xFFFFFFFF

# model: asset id; matrix: 4x4, column vectors; bounds: as stored; overrides: ((slot name crc32, material asset id), ...)
Instance = namedtuple('Instance', 'model group matrix bounds overrides')


def decode_zone(data):
    """[Instance] of a zone asset, in file order ([] for a zone that places no models)."""
    data = bytes(data)
    if data[HEADER:HEADER + 4] != b'1TAD':
        raise ValueError('Not a Rift Apart zone (no DAT1 at +36)')
    table, body = sections(data[HEADER:]), data[HEADER:]
    if any(not table.get(tag, (0, 0))[1] for tag in (HEAP, OFFSETS, MODELS)):
        return []
    at, size = table[MODELS]
    if size % 12:
        raise ValueError('Zone model list is not a multiple of 12 bytes')
    models = struct.unpack_from(f'<{size // 12}Q', body, at)
    heap, heap_size = table[HEAP]
    offsets = struct.unpack_from(f'<{table[OFFSETS][1] // 4}I', body, table[OFFSETS][0])
    if any(offset + RECORD > heap_size for offset in offsets):
        raise ValueError('Zone instance record outside its section')
    rows = []
    if OVERRIDES in table:
        at, size = table[OVERRIDES]
        rows = [struct.unpack_from('<IQ', body, at + 16 * i + 4) for i in range(size // 16)]
    firsts = [struct.unpack_from('<I', body, heap + offset + 0x134)[0] for offset in offsets]
    starts = sorted({first for first in firsts if first != NONE} | {len(rows)})
    ends = dict(zip(starts, starts[1:]))
    out = []
    for offset, first in zip(offsets, firsts):
        record = heap + offset
        group, model = struct.unpack_from('<QH', body, record + 0x108)
        if model >= len(models):
            raise ValueError(f'Zone instance names model {model} of {len(models)}')
        matrix = np.frombuffer(body, '<f4', 16, record).reshape(4, 4).T.astype(np.float64)
        out.append(Instance(models[model], group, matrix, struct.unpack_from('<7f', body, record + 0x40),
                            tuple(rows[first:ends[first]]) if first in ends else ()))
    return out


def _rotation(matrix):
    """The proper rotation of a placement: its axes without scale, a mirrored one with its x axis turned back."""
    linear = matrix[:3, :3] / np.maximum(np.linalg.norm(matrix[:3, :3], axis=0), 1e-12)
    if np.linalg.det(linear) < 0:
        linear[:, 0] *= -1
    return linear


def group_frame(instances):
    """The object's own frame, which the level turns and moves. No file stores it, so it is a presentation choice: the axes
    of the largest part, with the one nearest the level's up as y, at the middle of the parts' bounds."""
    largest = max(instances, key=lambda i: i.bounds[3] * np.linalg.norm(i.matrix[:3, 0]))
    axes = _rotation(largest.matrix)
    column = int(np.argmax(np.abs(axes[1])))
    up = axes[:, column] * (1 if axes[1, column] >= 0 else -1)
    side = axes[:, 2 if column != 2 else 1]
    frame = np.eye(4)
    frame[:3, :3] = np.stack((np.cross(up, side), up, side), axis=1)
    corners = []
    for instance in instances:
        centre, half = np.asarray(instance.bounds[:3]), np.asarray(instance.bounds[4:])
        box = centre + half * [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
        corners.append((box @ instance.matrix[:3, :3].T + instance.matrix[:3, 3]) @ frame[:3, :3])
    corners = np.concatenate(corners)
    frame[:3, 3] = frame[:3, :3] @ ((corners.min(axis=0) + corners.max(axis=0)) / 2)
    return frame


def placements(source, zone, group):
    """The instances of ``group`` (its id) in the zone at path ``zone``, their matrices in the group's own frame."""
    keys = [key for key in source.resolve(zone) if source.entries[key]['type'] == 'zone']
    if len(keys) != 1:
        raise ValueError(f'{zone} is not one zone of this archive')
    found = [instance for instance in decode_zone(source.asset_data(keys[0])) if instance.group == group]
    if not found:
        raise ValueError(f'{zone} has no group {group:016x}')
    inverse = np.linalg.inv(group_frame(found))
    return [instance._replace(matrix=inverse @ instance.matrix) for instance in found]


def assemblies(source, model_path):
    """The placed groups a model is part of, largest first: [dict(zone, group, parts, copies)]. Zones come from the dag; those
    the install does not hold are skipped. Groups of the same parts are one row, ``copies`` counting them."""
    from nwo.games.rcra.clip_library import dag_index
    from nwo.levels.zone_format import path_crc64
    index = dag_index(source)
    model = path_crc64(model_path)
    found = {}
    for user in sorted(index.users.get(index.by_path.get(model_path.replace('\\', '/').lower()), ()), key=lambda i: index.paths[i]):
        zone = index.paths[user]
        if not zone.endswith('.zone') or not source.resolve(zone):
            continue
        groups = {}
        for instance in decode_zone(source.asset_data(source.resolve(zone)[0])):
            if instance.group:
                groups.setdefault(instance.group, []).append(instance)
        for group, instances in groups.items():
            if len(instances) < 2 or all(instance.model != model for instance in instances):
                continue
            contents = tuple(sorted(Counter((i.model, i.overrides) for i in instances).items()))
            if contents in found:
                found[contents]['copies'] += 1
            else:
                found[contents] = dict(zone=zone, group=group, parts=len(instances), copies=1)
    return sorted(found.values(), key=lambda row: (-row['parts'], row['zone'], row['group']))
