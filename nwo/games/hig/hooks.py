"""The ``Game`` hooks of the High Impact Games titles: model decode, the labelled texture preview and the rig.

Textures, texture export and the exported material maps are the PS2 reader's (``nwo.games.ps2.hooks``): the source keeps
its entries in the same shape."""
from __future__ import annotations

from nwo.games.hig import gde
from nwo.games.hig.clips import HigRig, clip_rows
from nwo.games.ps2 import hooks as ps2
from nwo.games.ps2 import mesh

CODEC = 'hig-wad'
RULE_KIND = 'hig preview'
LIMITATION = ('Preview: the texture only, lit by the viewer. The games\' own vertex colours, blending, scrolling and glow are not '
              'drawn. A material the games alpha-test has its texels under half alpha cut out; one they blend is drawn solid.')
PLATFORM = {gde.PSP: 'PSP', gde.PS2: 'PS2'}

load_texture, texture_header, texture_paths = ps2.load_texture, ps2.texture_header, ps2.texture_paths
export_textures, material_textures = ps2.export_textures, ps2.material_textures
model_texture_list, effect_preview, list_models = ps2.model_texture_list, ps2.effect_preview, ps2.list_models


def decode_model(source, model_id, source_path, as_arrays):
    """(decoded, data): the decoded-model dict of a GDE file and its bytes."""
    row = source.model(model_id)
    data, digest = source.bytes(model_id)
    skeleton = gde.skeleton(data)
    joints = [dict(j, flags=0) for j in skeleton['joints']] if skeleton else []
    parts, head = gde.parts(data, len(joints))

    def material(slot):
        path = source.material_path(row, slot)
        return dict(path=path, name=path.rsplit('/', 1)[-1][3:])
    notes, used = [], sorted({slot for part in parts for slot in part['faces']})
    infos = {slot: source.entries[source.resolve(source.material_path(row, slot))[0]]['ps2'] for slot in used}
    missing = [material(slot)['name'] for slot in used if infos[slot]['missing']]
    if missing:
        notes.append(f'The disc does not hold the texture of {", ".join(missing)}; drawn grey')
    if any(part['derived_normals'] for part in parts):
        notes.append('Some of this model\'s vertices store no normal (the game lights them with vertex colours); derived from the triangles')
    for slot in used:
        if infos[slot]['variants']:
            others = ', '.join(t.rsplit('/', 1)[-1] for t in infos[slot]['variants'])
            notes.append(f'{material(slot)["name"]} lists more textures the game can show: {others}')
    decoded = mesh.assemble(row['kind'], source_path, parts, material, as_arrays=as_arrays, joints=joints, notes=notes,
                            units='metres')
    files = sorted({source.label(r) for r in row['references']})
    look, = decoded['looks']   # each part is a level of detail of its own
    levels = [[m['index'] for m in decoded['meshes'] if m['part'] == part['name']] for part in parts]
    look['lods'] = [mesh._lod(i, rows) for i, rows in enumerate(rows for rows in levels if rows)]
    effects = {gde.UNLIT: 'unlit', gde.GLOW: 'glowing', gde.CODE_COLOUR: 'coloured by the game\'s code', gde.REFLECTION: 'a reflection'}
    for flag, text in effects.items():
        names = [material(slot)['name'] for slot in used if infos[slot]['flags'] & flag]
        if names:
            decoded['notes'].append(f'The game draws {", ".join(names)} as {text}; the preview does not' if flag == gde.REFLECTION
                                    else f'{", ".join(names)}: {text} in the game, not in the preview')
    decoded.update(game='hig', packed_normal='int8 vectors', platform=PLATFORM[head['version']], packed_sha256=digest,
                   source_sha256=digest, codec=CODEC, levels=files, undrawn_materials={}, material_notes={})
    if len(files) > 1:
        decoded['notes'].append(f'The same model is in {len(files)} files of the disc; read from {source.label(row["references"][0])}.')
    return decoded, data


def material_rules(source, materials, translations=None):
    return {m['path']: dict(graphs=[], rule_kind=RULE_KIND, rule=None, native_limitations=[LIMITATION])
            for m in materials if m.get('path')}


def material_maps(source, material, cache, map_cache=None):
    out = ps2.material_maps(source, material, cache, map_cache)
    out['notes'] = [note.replace('PS2 material:', 'Preview material:') for note in out['notes']]
    return out


def animation_library(source, model_bytes, model_path, clips=True):
    """The rig of a skinned model and its clips (``clips=False``: the rig only)."""
    keys = source.resolve(model_path)
    if not keys:
        raise KeyError(model_path)
    data = source.asset_data(keys[0])
    skeleton = gde.skeleton(data)
    if skeleton is None:
        raise ValueError(f'{model_path} has no skeleton')
    return HigRig(source, skeleton, data, clip_rows(source.index, source.model(keys[0]), source.label) if clips else ())
