"""The ``Game`` hooks of Secret Agent Clank on PS2: model decode, the labelled texture preview and the rig.

Textures, texture export and the exported material maps are the PS2 reader's (``nwo.games.ps2.hooks``), as for the other High Impact
Games discs."""
from __future__ import annotations

import numpy as np

from nwo.games.hig import hooks as hig
from nwo.games.hig import san, san_anim
from nwo.games.ps2 import hooks as ps2
from nwo.games.ps2 import mesh
from nwo.games.ps2.hooks import Ps2Rig

CODEC = 'san-cooked'
LIMITATION = ('Preview: the texture only, lit by the viewer. The game\'s vertex colours, blending, reflections and '
              'scrolling are not drawn. A material the game blends has its texels under half alpha cut out.')
HIDDEN = {'Clank': 'group_5'}   # his hat, which ``CLANK_PostUpdate`` and the skin screen hide
BLENDS = {san.ALPHA: 'by its alpha', san.ADD: 'additively', san.SUBTRACT: 'subtractively'}

load_texture, texture_header, texture_paths = hig.load_texture, hig.texture_header, hig.texture_paths
export_textures = hig.export_textures
model_texture_list, effect_preview, list_models = hig.model_texture_list, hig.effect_preview, hig.list_models


def parts(scene, model):
    """([part for ``ps2.mesh.assemble``], [the parts' numbers of each level of detail]) of a model; faces are keyed by the place of
    the material in ``san_source.material_numbers``."""
    from nwo.games.hig.san_source import _drawn, material_numbers
    places = {number: i for i, number in enumerate(material_numbers(scene, model))}
    found, levels = [], []
    for level, shape in enumerate(_drawn(scene, model)):
        groups = {}
        for part in shape.parts:
            if part.size:
                groups.setdefault(part.group, []).append((places[part.material], san.decode(scene.data, part)))
        levels.append([])
        for group, rows in sorted(groups.items()):
            levels[-1].append(len(found))
            role = 'low' if level else 'body' if not group or 0 not in groups and group == min(groups) else 'bangle'
            found.append(_joined(rows, f'lod_{level}' if level else f'group_{group}' if group else 'body', role))
    return found, levels


def _joined(rows, name, role):
    positions, count, faces = np.concatenate([row['positions'] for _slot, row in rows]), 0, {}
    for slot, row in rows:
        faces.setdefault(slot, []).append(row['faces'] + count)
        count += len(row['positions'])
    faces = {slot: np.concatenate(tris) for slot, tris in sorted(faces.items())}
    blank = [np.zeros((len(row['positions']), 3)) if row['normals'] is None else row['normals'] for _slot, row in rows]
    normals, derived = np.concatenate(blank), False
    bare = ~normals.any(axis=1)
    if bare.any():
        from nwo.games.hig.gde import _derived_normals
        normals, derived = np.where(bare[:, None], _derived_normals(positions, np.concatenate(list(faces.values()))), normals), True
    white = [np.ones((len(row['positions']), 4)) if row['colours'] is None else row['colours'] for _slot, row in rows]
    skinned = all(row['joints'] is not None for _slot, row in rows)
    return dict(name=name, role=role, positions=positions, normals=normals, uvs=np.concatenate([row['uvs'] for _slot, row in rows]),
                joints=np.concatenate([row['joints'] for _slot, row in rows]) if skinned else None,
                weights=np.concatenate([row['weights'] for _slot, row in rows]) if skinned else None, colours=np.concatenate(white),
                baked=np.concatenate([np.full(len(row['positions']), row['colours'] is not None) for _slot, row in rows]),
                faces=faces, derived_normals=derived)


def skeleton(model):
    """The ``mesh.assemble`` skeleton of a model's bones, or None. Unlike the PSP game's, the bones have names."""
    if not model.bones:
        return None
    binds = np.stack([bone.matrix.T for bone in model.bones])
    return dict(joints=[dict(index=i, parent=bone.parent, name=bone.name or f'joint_{i:03d}') for i, bone in enumerate(model.bones)],
                inverse_binds=np.linalg.inv(binds), binds=binds, helpers={})


def decode_model(source, model_id, source_path, as_arrays):
    """(decoded, data): the decoded-model dict of a model and its stored bytes."""
    row = source.model(model_id)
    scene, model = source.scene_model(row['references'][0])
    bones = skeleton(model)
    joints = [dict(j, flags=0) for j in bones['joints']] if bones else []
    found, levels = parts(scene, model)

    def material(slot):
        path = source.material_path(row, slot)
        return dict(path=path, name=path.rsplit('/', 1)[-1][3:])
    notes, used = [], sorted({slot for part in found for slot in part['faces']})
    infos = {slot: row['materials'][slot] for slot in used}

    def named(slots):
        return ', '.join(dict.fromkeys(material(slot)['name'] for slot in slots))
    missing = [slot for slot in used if infos[slot]['texture'] and row['textures'][slot] is None]
    bare = [slot for slot in used if not infos[slot]['texture']]
    if missing:
        notes.append(f'The disc does not hold the texture of {named(missing)}; drawn grey')
    if bare:
        notes.append(f'{named(bare)}: no texture; the game draws the colours of its material or vertices. Drawn grey')
    if any(part['derived_normals'] for part in found):
        notes.append('Some of this model\'s vertices store no normal (the game gives them baked colours); derived from the triangles')
    for blend, how in BLENDS.items():
        slots = [slot for slot in used if infos[slot]['blend'] == blend]
        if slots:
            notes.append(f'The game blends {named(slots)} {how}; the preview does not')
    decoded = mesh.assemble(row['kind'], source_path, found, material, as_arrays=as_arrays, joints=joints, notes=notes, units='metres')
    if len(decoded['looks']) > 1:   # the game hides none of a new object's groups, so all of them come first
        body, every, *rest = decoded['looks']
        name, hidden = 'body and every group', HIDDEN.get(model.name)
        if hidden:   # the other looks still have it
            meshes = [i for i in every['lods'][0]['meshes'] if decoded['meshes'][i]['part'] != hidden]
            name, every = f'body and groups, without {hidden}', dict(every, lods=[mesh._lod(0, meshes)])
        decoded['looks'] = [dict(every, name=name), body, *rest]
        for i, look in enumerate(decoded['looks']):
            look['index'] = i
        decoded['notes'].append('The numbered groups are parts the game shows and hides, such as an upgrade or an outfit')
    decoded['looks'][0]['lods'] = _lods(decoded, found, levels)
    files = sorted({source.label(r) for r in row['references']})
    data, digest = source.bytes(model_id)
    decoded.update(game='hig', packed_normal='int16 vectors', platform='PS2', packed_sha256=digest, source_sha256=digest, codec=CODEC,
                   levels=files, undrawn_materials={}, material_notes={})
    if len(files) > 1:
        decoded['notes'].append(f'The same model is in {len(files)} files of the disc; read from {source.label(row["references"][0])}.')
    return decoded, data


def _lods(decoded, found, levels):
    """The levels of detail of the first look: its own meshes, then those of each coarser level."""
    first = decoded['looks'][0]['lods'][0]['meshes']
    names = [{found[i]['name'] for i in level} for level in levels[1:]]
    rows = [first, *([m['index'] for m in decoded['meshes'] if m['part'] in own] for own in names)]
    return [mesh._lod(i, row) for i, row in enumerate(row for row in rows if row)]


def _tint(source, material):
    keys = source.resolve(material['path']) if material.get('path') else []
    return source.entries[keys[0]]['ps2']['tint'] if keys else None


def material_textures(source, materials, cache, translations=None, hd=False):
    result = ps2.material_textures(source, materials, cache, translations, hd)
    for material in materials:
        tint, entry = _tint(source, material), result[material['index']]
        if tint and entry['_c'] is not None:
            pixels = np.frombuffer(entry['_c']['pixels'], np.uint8).reshape(-1, 4) * (np.array((*tint, 255)) / 255)
            entry['_c'] = dict(entry['_c'], pixels=np.rint(pixels).astype(np.uint8).tobytes())
    return result


def material_maps(source, material, cache, map_cache=None):
    out, tint = ps2.material_maps(source, material, cache, map_cache), _tint(source, material)
    if tint and out['base'] is not None:
        out['base_factor'] = [(c / 255) ** 2.2 for c in tint]   # the factor is linear, the game's colour is not
        out['notes'].append('the game multiplies the texture with a colour of the material')
    return out


def material_rules(source, materials, translations=None):
    return {m['path']: dict(graphs=[], rule_kind=hig.RULE_KIND, rule=None, native_limitations=[LIMITATION])
            for m in materials if m.get('path')}


class SanRig(Ps2Rig):
    """``AnimationLibrary`` of a skinned model. What starts a clip is code and not decoded."""

    def __init__(self, source, model, rows=()):
        super().__init__(skeleton(model), source)
        self.bones, self.rest = model.bones, san_anim.rest(model.bones)
        for row in rows:
            self.clips.append(dict(animset=row['file'], offset=row['number'], size=None, name=row['name'], source='animset',
                                   seconds=row['seconds'], digest=row['digest'], reference=row['reference'], loops=row['loops']))
        self.animset_data = {name: b'' for name in dict.fromkeys(c['animset'] for c in self.clips)}

    def clip_kind(self, clip, frames):
        return 'absolute skeletal', 'bones the clip leaves out keep the bind pose'

    def _sample(self, index):
        from nwo.viewer.animation import NotPlayable
        found = self._sampled.pop(index, None)
        if found is None:
            row = self.clips[index]
            try:
                data = self.source._data(row['reference'])
                clip = san_anim.read(data)
                found = (Looped(row['loops']), float(san_anim.RATE), *san_anim.pose(data, clip, self.bones, self.rest))
            except ValueError as error:
                raise NotPlayable(f"'{row['name']}' does not decode: {error}") from None
        self._sampled[index] = found
        while len(self._sampled) > self.KEPT:
            self._sampled.pop(next(iter(self._sampled)))
        return found


class Looped:
    """What the checks ask of a sampled clip."""

    def __init__(self, loops):
        self.loops = loops


def animation_library(source, model_bytes, model_path, clips=True):
    """The rig of a skinned model and its clips (``clips=False``: the rig only)."""
    keys = source.resolve(model_path)
    if not keys:
        raise KeyError(model_path)
    row = source.model(keys[0])
    _scene, model = source.scene_model(row['references'][0])
    if not model.bones:
        raise ValueError(f'{model_path} has no skeleton')
    return SanRig(source, model, source.clip_rows(row) if clips else ())
