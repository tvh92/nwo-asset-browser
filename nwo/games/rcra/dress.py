"""Dress a Rift Apart model (nwo.games.setup.ModelSetup): the paint of its palette materials, and attached models.

Paint. The palette graphs (hero_armor_palette, enm_faction_palette and their variants) read their colours from 32x1 palette
textures at four material constants, PAINT_KEYS. An actor's ``OverrideColorIDConstants`` component holds a ``ColorID`` and
sets all four to it (RiftApart.exe 0x140501460, vtable 0x142EFC000: SetMaterialConstant(key, float ColorID) for each key),
and level zones store the ColorID of the characters they place. ``PaintedSource`` is the archive with those constants
replaced in the model's materials, so every translation, export and cache reads the painted material like any other.

Attached models. The game parents a prop to a locator or joint of the character. Here its meshes join the character's, placed
at that point's rest transform and weighted to its joint, so they follow every clip and export. A prop with a skeleton
stands in its rest pose or in one frame of one of its own clips: its own animation does not play.

Assemblies. Some objects exist only as models a level zone places together (``rcra.zones``). ``assemble`` replaces the
model with that whole object, every part at its place with the materials the level gives it."""
import struct

import numpy as np

from nwo.common import sha
from nwo.games.rcra import material as rmat
from nwo.games.rcra.shaders import PAINT_KEYS
from nwo.games.rcra.toc import sections



def with_parameters(data, values):
    """The material asset ``data`` with float parameters ``values`` {key: value} set, adding the records it lacks (their
    graph's default applies there). The serialized section is rewritten at the end of the container."""
    table = sections(data[36:])
    if rmat.SERIALIZED not in table:
        return data
    offset, size = table[rmat.SERIALIZED]
    section = bytearray(data[36 + offset:36 + offset + size])
    count, base = struct.unpack_from('<2I', section, 4)
    missing = dict(values)
    for i in range(count):
        at, width, key = struct.unpack_from('<HHI', section, 40 + 8 * i)
        if key in missing:
            if width != 4:
                raise ValueError('Material parameter 0x%08X is not one float' % key)
            struct.pack_into('<f', section, base + at, missing.pop(key))
    if missing:
        end = 40 + 8 * count
        grown = 8 * len(missing)
        words = list(struct.unpack_from('<8I', section, 0))
        words[1] += len(missing)
        for i in (2, 4, 6, 7):   # value start, value end (the switches' start), texture start and end
            words[i] += grown
        tail = bytes(section[end:]) + b'\0' * (-(len(section) + grown) % 4)
        first = end + grown + len(tail) - words[2]
        if first + 4 * len(missing) > 0xFFFF:
            raise ValueError('Material parameter block is too large to extend')
        records = b''.join(struct.pack('<HHI', first + 4 * n, 4, key) for n, key in enumerate(missing))
        section = bytearray(struct.pack('<8I', *words) + bytes(section[32:end]) + records + tail
                            + struct.pack('<%df' % len(missing), *missing.values()))
        struct.pack_into('<I', section, 0, len(section))
    out = bytearray(data)
    out += b'\0' * (-len(out[36:]) % 16)
    start = len(out) - 36
    out += section
    entries = struct.unpack_from('<H', out, 36 + 12)[0]
    for i in range(entries):
        at = 36 + 16 + 12 * i
        if struct.unpack_from('<I', out, at)[0] == rmat.SERIALIZED:
            struct.pack_into('<II', out, at + 4, start, len(section))
    return bytes(out)


def _paint_materials(source, materials):
    """{material key: (graph parameter offsets, material bytes)} of the materials that read all four palette constants."""
    found = {}
    for material in materials:
        try:
            key = rmat._material_key(source, material['path']) if material.get('path') else None
            if key is None or key in found:
                continue
            data = source.asset_data(key)
            for graph in rmat._graphs(source, key):
                graph_key = graph if graph in source.entries else source.resolve(graph)[0]
                offsets, defaults = rmat.graph_layout(source.asset_data(graph_key))[1:]
                if set(PAINT_KEYS) <= set(offsets):
                    found[key] = (offsets, defaults, data)
                    break
        except (ValueError, KeyError, OSError, IndexError, struct.error):
            continue
    return found


def paint_info(source, materials):
    """{'own': sorted ColorIDs the materials themselves hold, 'count': colours in their palettes, 'materials': how many}, or
    None for a model without palette materials."""
    from nwo.games.rcra.texture import texture_size
    source = getattr(source, '_base', source)   # a painted view: what the materials hold themselves
    painted = _paint_materials(source, [m for m in materials if not m.get('prop')])
    if not painted:
        return None
    own, count = set(), 0
    for offsets, defaults, data in painted.values():
        values = rmat.material_parameters(data)
        for key in PAINT_KEYS:
            at = offsets[key] // 4
            own.add(int(values[key][0] if key in values else defaults[at] if at < len(defaults) else 0))
        for _slot, path in rmat.material_slots(data):
            try:
                width, height = texture_size(source, path)[:2]
            except (ValueError, KeyError, OSError, TypeError):
                continue
            if height == 1:
                count = max(count, width)
    return dict(own=sorted(own), count=count or 32, materials=len(painted))


class PaintedSource:
    """The archive ``source`` with ColorID ``paint`` in the palette materials among ``materials``. Everything else, caches on
    disk included, is the archive's own; in-memory results a reader keeps on its source stay on this one."""

    def __init__(self, source, materials, paint):
        self._base = source
        values = dict.fromkeys(PAINT_KEYS, float(paint))
        self._painted = {key: with_parameters(data, values) for key, (_o, _d, data) in _paint_materials(source, materials).items()}

    @property
    def painted_keys(self):
        return set(self._painted)

    def __getattr__(self, name):
        if name.startswith('__') or name in ('_base', '_painted'):
            raise AttributeError(name)
        return getattr(self._base, name)

    def asset_data(self, key):
        return self._painted[key] if key in self._painted else self._base.asset_data(key)

    def bytes(self, key, *args, **kwargs):
        if key in self._painted:
            return self._painted[key], sha(self._painted[key])
        return self._base.bytes(key, *args, **kwargs)


def _rotation(degrees):
    x, y, z = np.radians(np.asarray(degrees, np.float64))
    cx, sx, cy, sy, cz, sz = np.cos(x), np.sin(x), np.cos(y), np.sin(y), np.cos(z), np.sin(z)
    return (np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1.0]]) @ np.array([[cy, 0, sy], [0, 1.0, 0], [-sy, 0, cy]])
            @ np.array([[1.0, 0, 0], [0, cx, -sx], [0, sx, cx]]))


def posed(mesh, matrices):
    """``mesh`` (either decode form) with its vertices, normals and tangents moved by the skin ``matrices`` (native axes)."""
    positions = np.asarray(mesh['positions'], np.float64).reshape(-1, 3)
    skin = np.zeros((len(positions), 4, 4))
    if mesh.get('skin_joint_array') is not None:
        joints, weights = np.asarray(mesh['skin_joint_array']), np.asarray(mesh['skin_weight_array'], np.float64)
        for column in range(joints.shape[1]):
            skin += matrices[joints[:, column]] * weights[:, column, None, None]
    else:
        for row, influences in enumerate(mesh.get('weights') or ()):
            for joint, weight in influences or ():
                skin[row] += matrices[joint] * weight
    total = skin[:, 3, 3]
    skin[total <= 0] = np.eye(4)
    skin /= skin[:, 3, 3][:, None, None]
    linear = skin[:, :3, :3]
    turn = lambda key: np.einsum('nij,nj->ni', linear, np.asarray(mesh[key], np.float64).reshape(-1, 3))   # noqa: E731
    return dict(mesh, positions=np.einsum('nij,nj->ni', linear, positions) + skin[:, :3, 3], normals=turn('normals'),
                tangents=turn('tangents'))


def _model_key(source, path):
    keys = [key for key in source.resolve(path) if source.entries[key]['type'] == 'model']
    if len(keys) != 1:
        raise ValueError(f'{path} is not one model of this archive')
    return keys[0]


def _clip_library(source, data, path):
    from nwo.games.rcra.clip_library import animation_library
    return animation_library(source, data, path).with_cinematic()


def prop_clips(source, path):
    return _clip_library(source, source.asset_data(_model_key(source, path)), path).labels()


def _clip_matrices(source, data, prop):
    """Native-axis skin matrices of the prop's clip at its frame."""
    from nwo.viewer.animation import BASIS
    library = _clip_library(source, data, prop.path)
    labels = library.labels()
    if prop.clip not in labels:
        raise ValueError(f"{prop.name} has no clip '{prop.clip}'")
    frames = library.pose(labels.index(prop.clip))['frames']
    basis = np.asarray(BASIS, np.float64)
    return basis.T @ np.asarray(frames[min(max(prop.frame, 0), len(frames) - 1)], np.float64) @ basis


def _merge_notes(decoded, part):
    if part.get('undrawn_materials'):
        decoded['undrawn_materials'] = {**(decoded.get('undrawn_materials') or {}), **part['undrawn_materials']}
    notes = decoded.setdefault('material_notes', {})
    for path, rows in (part.get('material_notes') or {}).items():
        notes.setdefault(path, []).extend(row for row in rows if row not in notes.get(path, ()))


def _placed_materials(source, materials, overrides):
    """{slot index: material row} of a part, with the materials its level placement puts in its slots."""
    from nwo.levels.zone_format import name_crc32
    rows = {}
    for i, material in enumerate(materials):
        key = overrides.get(name_crc32(material.get('name') or ''))
        entry = source.entries.get('%016x' % key) if key else None
        rows[material.get('index', i)] = dict(material, path=entry['path']) if entry else dict(material)
    return rows


def assemble(source, decoded, assembly, as_arrays):
    """Replace ``decoded``'s geometry with the whole object ``assembly`` (games.setup.Assembly): each part's first look at its
    highest LOD, in its rest pose, at its place in the object. The result is static: it has no joints, locators or clips.
    Returns notes on parts left out; raises ValueError when nothing can be shown."""
    from nwo.formats.native_model import _selected_meshes
    from nwo.games.rcra.effects import _mesh
    from nwo.games.rcra.model import decode_for_viewer
    from nwo.games.rcra.zones import placements
    placed = placements(source, assembly.zone, assembly.group)
    parts, left_out, materials, meshes = {}, {}, {}, []
    first = max([m['index'] for m in decoded['meshes']] + [decoded['mesh_record_count'] - 1]) + 1
    info = dict(undrawn_materials={}, material_notes={})
    for instance in placed:
        if instance.model not in parts:
            parts[instance.model] = None
            key = '%016x' % instance.model
            path = key
            try:
                path = source.entries[key]['path']   # KeyError: not in this install
                part = decode_for_viewer(source, key, path, as_arrays)[0]
                chosen = set(_selected_meshes(part['looks'], part['mesh_record_count'], 'Highest', 0))
                parts[instance.model] = part, [mesh for mesh in part['meshes'] if mesh['index'] in chosen]
                _merge_notes(info, part)
            except (ValueError, KeyError, OSError, struct.error) as error:
                left_out[instance.model] = f'{path}: {error}'
        if parts[instance.model] is None:
            continue
        part, own = parts[instance.model]
        slots = _placed_materials(source, part['materials'], dict(instance.overrides))
        for mesh in own:
            row = slots.get((mesh.get('material') or {}).get('index')) or dict(name='', path=None)
            material = materials.setdefault(row.get('path') or row.get('name'), dict(row, index=len(materials)))
            made = _mesh(mesh, instance.matrix, first + len(meshes), material, None, as_arrays)
            made.pop('morphs', None)
            if np.linalg.det(instance.matrix[:3, :3]) < 0:   # a mirrored part: its triangles and tangent frames turn over
                triangles = np.ascontiguousarray(np.asarray(made['triangles'])[:, ::-1])
                signs = -np.asarray(made['tangent_signs'])
                w = -np.asarray(made['tangent_w'])
                made.update(triangles=triangles if as_arrays else triangles.tolist(),
                            tangent_signs=signs if as_arrays else signs.tolist(), tangent_w=w if as_arrays else w.tolist())
            made['prop'] = part['source']
            meshes.append(made)
    if not meshes:
        raise ValueError('none of its parts has geometry')
    indices = [mesh['index'] for mesh in meshes]
    for look in decoded['looks']:
        for level in look['lods']:
            if level['count']:
                level['meshes'] = list(indices)
    decoded.update(meshes=meshes, materials=list(materials.values()), joints=[], locators=[], joint_count=0,
                   skeleton_joint_count=0, shapes=[], **info)
    return [f'Part left out: {reason}' for reason in left_out.values()]


def attach_prop(source, decoded, worlds, prop, as_arrays):
    """Add ``prop``'s meshes and materials to ``decoded`` in every LOD of every look. Raises ValueError with the reason."""
    from nwo.formats.native_model import _selected_meshes
    from nwo.games.rcra.effects import _attach_matrix, _mesh
    from nwo.games.rcra.model import decode_for_viewer, with_variants
    matrix, joint = _attach_matrix(decoded, worlds, prop.point)
    if matrix is None:
        raise ValueError(f'the model has no attach point {prop.point}')
    part, data = decode_for_viewer(source, _model_key(source, prop.path), prop.path, as_arrays)
    looks = with_variants(part['looks'], part['look_groups'])
    chosen = set(_selected_meshes(looks, part['mesh_record_count'], 'Highest', prop.look))
    skinning = _clip_matrices(source, data, prop) if prop.clip else None
    place = np.eye(4)
    place[:3, :3], place[:3, 3] = _rotation(prop.rotation) * float(prop.scale), prop.offset
    placed = matrix @ place
    slots = {m.get('index', i): m for i, m in enumerate(part['materials'])}
    next_slot = max([m.get('index', i) for i, m in enumerate(decoded['materials'])] + [-1]) + 1
    next_mesh = max([m['index'] for m in decoded['meshes']] + [decoded['mesh_record_count'] - 1]) + 1
    materials, added = {}, []
    for mesh in part['meshes']:
        if mesh['index'] not in chosen:
            continue
        slot = (mesh.get('material') or {}).get('index')
        if slot not in materials:
            materials[slot] = dict(slots.get(slot) or dict(name=prop.name, path=None), index=next_slot + len(materials), prop=True)
        made = _mesh(posed(mesh, skinning) if skinning is not None else mesh, placed, next_mesh + len(added),
                     materials[slot], joint, as_arrays)
        made.pop('morphs', None)   # the blend shapes are the prop's own, not the character's
        made['prop'] = prop.path
        added.append(made)
    if not added:
        raise ValueError(f'{prop.name} has no geometry in look {prop.look}')
    decoded['materials'] = list(decoded['materials']) + list(materials.values())
    decoded['meshes'] = list(decoded['meshes']) + added
    indices = [mesh['index'] for mesh in added]
    for look in decoded['looks']:
        for level in look['lods']:
            if level['count']:
                level['meshes'] = list(level['meshes']) + indices
    _merge_notes(decoded, part)


def dress(source, decoded, data, setup, as_arrays):
    """Apply ``setup`` to a decoded model and return the archive its materials are read from. ``decoded['setup_notes']``
    says why a prop was left out."""
    from nwo.games.rcra.effects import joint_rest_worlds
    notes = decoded['setup_notes'] = []
    if setup.assembly is not None:
        try:
            notes += assemble(source, decoded, setup.assembly, as_arrays)
        except (ValueError, KeyError, OSError, struct.error) as error:
            notes.append(f'Not assembled: {setup.assembly.text()}: {error}')
    own = list(decoded['materials'])
    if setup.props:
        worlds = joint_rest_worlds(data, len(decoded.get('joints') or []))
        for prop in setup.props:
            try:
                attach_prop(source, decoded, worlds, prop, as_arrays)
            except (ValueError, KeyError, OSError, struct.error) as error:
                notes.append(f'Not attached: {prop.text()}: {error}')
    if setup.paint is None:
        return source
    painted = PaintedSource(source, own, setup.paint)
    if not painted.painted_keys:
        notes.append(f'Paint {setup.paint} not applied: the model has no palette materials.')
        return source
    return painted
