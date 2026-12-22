"""The ``Game`` hooks of the High Impact Games titles: model decode, the labelled texture preview and the rig.

Textures, texture export and the exported material maps are the PS2 reader's (``nwo.games.ps2.hooks``): the source keeps
its entries in the same shape."""
from __future__ import annotations

import numpy as np

from nwo.games.hig import gde
from nwo.games.hig.clips import HigRig
from nwo.games.ps2 import hooks as ps2
from nwo.games.ps2 import mesh

CODEC = 'hig-wad'
SOLID = 0.996   # alpha from here on is opaque (``nwo.viewer.hig_effects.SOLID``)
RULE_KIND = 'hig preview'
LIMITATION = ('Preview: the texture, lit by the viewer. Blending, unlit and sphere-mapped materials and the glow follow the game, with the '
              'vertex colours of those materials; the other vertex colours, the levels\' light and scrolling textures are not drawn.')
PLATFORM = {gde.PSP: 'PSP', gde.PS2: 'PS2'}

load_texture, texture_header, texture_paths = ps2.load_texture, ps2.texture_header, ps2.texture_paths
export_textures = ps2.export_textures
model_texture_list, effect_preview, list_models = ps2.model_texture_list, ps2.effect_preview, ps2.list_models


def blend_mode(info):
    """0 alpha, 1 added, 2 subtracted (``nwo.viewer.hig_effects.set_blend``)."""
    return info['blend'] if info['blend'] in (1, 2) else 0


def effect(info, texture, least_alpha=1.0):
    """How the games draw a material, for ``nwo.viewer.hig_effects``: ``stage`` 1 are the materials with an alpha test, 2 those
    without, 3 the sorted triangles; ``soft``: some of it lets the picture behind through. ``least_alpha``: of its vertices."""
    texels = 255 if texture is None else int(np.frombuffer(texture['pixels'], np.uint8)[3::4].min())
    blend, test = blend_mode(info), min(info['test'], 2)
    sphere, ordered = info.get('sphere', 0), bool(info.get('sorted'))
    soft = blend > 0 or (sphere < 255 if sphere else texels / 255 * least_alpha < SOLID)
    return dict(blend=blend, test=test, sorted=ordered, stage=3 if ordered else 1 if test < 2 else 2, soft=soft,
                unlit=bool(info['flags'] & gde.UNLIT), glow=bool(info['flags'] & gde.GLOW), sphere=sphere, psp=bool(info.get('psp')),
                least_alpha=least_alpha)


def is_cut_out(found, texture):
    """Whether the preview's plain cut-out draws a material as the game does: every texel is there or not, or the PSP tests it at
    one half, which turns its blending off."""
    if texture is None or found['least_alpha'] < SOLID or found['blend'] or found['sphere'] or not ps2.cut_out(texture, share=0.0):
        return False
    alpha = np.frombuffer(texture['pixels'], np.uint8)[3::4]
    return found['psp'] and found['test'] == 1 or found['test'] < 2 and not ((alpha > 0) & (alpha < 255)).any()


def material_textures(source, materials, cache, translations=None, hd=False):
    """``ps2.hooks.material_textures`` with ``hig_effect`` on the materials the viewer's plain drawing does not cover."""
    result = ps2.material_textures(source, materials, cache, translations, hd)
    for material in materials:
        entry = result[material['index']]
        try:
            info = ps2._material(source, material.get('path'))
        except KeyError:
            continue
        found = effect(info, entry['_c'], material.get('least_alpha', 1.0))
        cut = is_cut_out(found, entry['_c'])
        if found['unlit'] or found['glow'] or found['sphere'] or found['soft'] and not cut:
            entry.pop('alpha_cut', None)
            entry['hig_effect'] = found
    return result


def decode_model(source, model_id, source_path, as_arrays):
    """(decoded, data): the decoded-model dict of a GDE file and its bytes."""
    row = source.model(model_id)
    data, digest = source.bytes(model_id)
    skeleton = gde.skeleton(data)
    joints = [dict(j, flags=0) for j in skeleton['joints']] if skeleton else []
    parts, head = gde.parts(data, len(joints))

    def material(slot):
        path = source.material_path(row, slot)
        return dict(path=path, name=path.rsplit('/', 1)[-1][3:], least_alpha=min(gde.least_alpha(part, slot) for part in parts))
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
    decoded = mesh.assemble(row['kind'], source_path, [dict(part, vertex_colour=part['colours']) for part in parts], material, as_arrays=as_arrays, joints=joints, notes=notes,
                            units='metres')
    files = sorted({source.label(r) for r in row['references']})
    look, = decoded['looks']   # each part is a level of detail of its own
    levels = [[m['index'] for m in decoded['meshes'] if m['part'] == part['name']] for part in parts]
    look['lods'] = [mesh._lod(i, rows) for i, rows in enumerate(rows for rows in levels if rows)]
    for flag, text in {gde.CODE_COLOUR: 'coloured', gde.CODE_SCROLL: 'moved over the model'}.items():
        names = [material(slot)['name'] for slot in used if infos[slot]['flags'] & flag]
        if names:
            decoded['notes'].append(f'{", ".join(names)}: {text} by the game\'s code, not in the preview')
    decoded.update(game='hig', packed_normal='int8 vectors', platform=PLATFORM[head['version']], packed_sha256=digest,
                   source_sha256=digest, codec=CODEC, glowing=any(infos[slot]['flags'] & gde.GLOW for slot in used), levels=files, undrawn_materials={}, material_notes={})
    if len(files) > 1:
        decoded['notes'].append(f'The same model is in {len(files)} files of the disc; read from {source.label(row["references"][0])}.')
    return decoded, data


def material_rules(source, materials, translations=None):
    return {m['path']: dict(graphs=[], rule_kind=RULE_KIND, rule=None, native_limitations=[LIMITATION])
            for m in materials if m.get('path')}


def material_maps(source, material, cache, map_cache=None):
    """``ps2.hooks.material_maps`` with what glTF can hold of the game's drawing: ``alpha_mode`` BLEND and the vertex colours for what
    is blended, ``unlit``, and ``extras`` with the rest, which the .blend is built from (``nwo.export.hig_blender``)."""
    out = ps2.material_maps(source, material, cache, map_cache)
    out['notes'] = ['Preview material: the texture, how the game blends it and the vertex colours of blended and unlit materials; '
                    'the game\'s lighting is not carried' if note.startswith('PS2 material:') else note for note in out['notes']]
    try:
        info = ps2._material(source, material.get('path'))
    except KeyError:
        return out
    texture = ps2._cached(source, cache, info['texture']) if info['texture'] else None
    found = effect(info, texture, material.get('least_alpha', 1.0))
    see_through = found['soft'] and not is_cut_out(found, texture)
    if see_through and texture is not None:
        from nwo.export.models import _convert_maps
        out.update({k: v for k, v in _convert_maps(texture, None, None, dict(base_alpha=True)).items() if k == 'base'}, png={})
    if see_through:
        out['alpha_mode'] = 'BLEND'
    out['unlit'] = found['unlit']
    out['vertex_colours'] = bool(see_through or found['unlit'] or found['glow'])
    extras = dict(nwo_blend=('alpha', 'additive', 'subtractive')[found['blend']]) if see_through else {}
    extras.update({name: True for name, on in (('nwo_unlit', found['unlit']), ('nwo_glow', found['glow'])) if on})
    if found['sphere']:
        extras['nwo_sphere_map'] = found['sphere'] / 255
        out['notes'].append('The PSP maps this texture by the direction a point faces (a sphere map); the export has the stored coordinates')
    if found['blend']:
        out['notes'].append(f'The game draws this material {"added to" if found["blend"] == 1 else "subtracted from"} the picture; glTF has no '
                            'such mode, so it is blended by its alpha. The .blend adds it')
    if found['glow']:
        out['notes'].append('The game puts a glow around this material, which is not exported')
    if extras:
        out['extras'] = extras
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
    return HigRig(source, skeleton, data, source.clip_rows(source.model(keys[0])) if clips else ())
