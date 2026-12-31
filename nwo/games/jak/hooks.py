"""The ``Game`` hooks of Jak and Daxter and Jak II: static model decode, textures, the labelled texture preview and the level list.

Characters are read as OpenGOAL's decompiler/level_extractor/fr3_to_gltf.cpp reads them (ISC, Copyright (c) 2020-2026
OpenGOAL Team).
"""
from __future__ import annotations

import numpy as np

from nwo.games.jak import composed, draw_mode, fr3
from nwo.games.jak.source import COMMON, EYES
from nwo.games.ps2 import hooks as ps2
from nwo.games.ps2 import mesh

CODEC = 'opengoal-fr3'
RULE_KIND = 'jak preview'
LIMITATION = ('Jak preview: the texture times each vertex\'s own colour, as in the game (a decal is the texture alone), lit by '
              'the viewer. A shine is added after the light, in the colour the model gives it under a neutral sky. The '
              'game\'s lights are not drawn, blended surfaces are drawn solid, and the alpha of the vertices only '
              'weakens a shine. Texels that are nearly see-through are cut out, except on surfaces with a '
              'shine, where the alpha is its strength.')

# The archive surface is the one the PS2 games' texture code reads.
load_texture, texture_paths = ps2.load_texture, ps2.texture_paths
export_textures = ps2.export_textures


def texture_header(source, path):
    if path.startswith(EYES):
        size = composed.EYE_SIZE
        return dict(format=29, width=size, height=size, sd_width=size, sd_height=size, hd_width=0, hd_height=0, mips=1, srgb=True,
                    cubemap=False, array_size=1, location='composed')
    return ps2.texture_header(source, path)


# -- materials -------------------------------------------------------------------------------------------
# A material is a texture drawn in one mode: ``materials/<page>/<name>/<mode>``, the mode in hexadecimal, with ``-cut`` behind it
# where the alpha of the texture cuts holes, or ``+<colour>+<page>+<name>`` of its shine: rrggbb, 80 a whole, and the picture.
CUT = '-cut'
SKY = 96             # of 128: the mood's colour for a shine, a neutral choice: what Jak II sets indoors (update-mood-interior in
                     # mood.gc); Jak 1's moods give 0 to 128 for each part, once time-of-day.gc has halved them
CUT_BELOW = 0.128    # merc2.frag discards a pixel under this alpha, 1 a whole


def material_path(texture, mode, cut=False, shine=None):
    """``shine``: ((r, g, b) bytes, texture path)."""
    more = '+{:02x}{:02x}{:02x}+'.format(*shine[0]) + shine[1].split('/', 1)[1].replace('/', '+') if shine else CUT if cut else ''
    return f'materials/{texture.split("/", 1)[1] if texture else "untextured"}/{mode:08x}{more}'


def _material(path):
    """(texture path or None, ``DrawMode`` or None) of a material path."""
    if not path or not path.startswith('materials/'):
        raise KeyError(path)
    tail, mode = path[len('materials/'):].rsplit('/', 1)
    return None if tail == 'untextured' else f'textures/{tail}', draw_mode.decode(int(mode[:8], 16))


def shine_of(path):
    """((r, g, b), 1 a whole, texture path) of a material's shine, or None."""
    parts = path.rsplit('/', 1)[-1].split('+')
    if len(parts) != 4:
        return None
    return tuple(value / 128 for value in bytes.fromhex(parts[1])), f'textures/{parts[2]}/{parts[3]}'


def cuts(source, name, number, effect):
    """Whether the alpha of a character's effect cuts holes. Where it has a shine the alpha says how strong that is, and Jak 1 sets
    ``ignore-alpha`` (goal_src/jak1/engine/gfx/foreground/bones.gc). Jak II has a bit for it in every other effect. The alpha test in
    the draw mode is on for the effects with a shine alone, and OpenGOAL's merc renderer does not read it."""
    if effect.envmap:
        return False
    if source.game == 'jak1':
        return True
    effects = source.art.effects.get(name, ())
    return number < len(effects) and not effects[number].solid


def shine_colour(source, name, number):
    """The bytes of an effect's shine close by, or None: its strength, times its colour, times the sky's unless it says not to
    (foreground.gc, bones.gc)."""
    effects = source.art.effects.get(name, ())
    if number >= len(effects) or effects[number].shine is None:
        return None
    _change, strength, tint = effects[number].shine
    sky = 1.0 if effects[number].own_tint else SKY / 128
    return tuple(int(min(max(strength, 0.0), 1.0) * sky * part) for part in tint)


# -- models ----------------------------------------------------------------------------------------------

def _drawn(source, stem, model, slot):
    """The texture path of a picture Jak II draws while it runs, by OpenGOAL's number of it, or None: the skull gem, or Jak's skin
    and hair, dark on the model that is Dark Jak. They are in the model's level file or in the common one."""
    if slot == composed.GEM_SLOT:
        return f'textures/programmer/{composed.GEM}'
    name = composed.SKIN.get(slot)
    if name is None:
        return None
    if model.startswith(composed.DARK_MODEL):
        name += composed.DARK
    for file in dict.fromkeys((stem, COMMON)):
        number = next((i for i, texture in enumerate(source.level(file).textures) if texture.name == name), None)
        if number is not None:
            return _names(source, file)[number]
    return None


def _parts(source, stem, level, model, lod, names):
    """One part for each effect of a character: its triangles by material."""
    merc = level.merc
    for number, effect in enumerate(model.effects):
        faces, colour = {}, shine_colour(source, model.name, number) if effect.envmap else None
        shine = (colour, names[effect.envmap_texture]) if colour and any(colour) and effect.envmap_texture < len(names) else None
        for draw in effect.draws:
            tris = merc.triangles(draw)
            if len(tris):
                a, b, c = (merc.vertices['position'][tris[:, i]] for i in range(3))
                cross = np.cross(b - a, c - a)
                tris = tris[(cross != 0).any(axis=1)]   # strips are joined by triangles without area
            if not len(tris):
                continue
            texture = None
            if draw.eye != fr3.NO_EYE:
                texture = source.eye_path(stem, model.name, bool(draw.eye & 1))
            if texture:
                pass
            elif 0 <= draw.texture < len(level.textures):
                texture = names[draw.texture]
            elif source.game == 'jak2' and draw.texture < 0:
                texture = _drawn(source, stem, model.name, -draw.texture - 1)
            path = material_path(texture, draw.mode, cuts(source, model.name, number, effect), shine)
            faces.setdefault(path, []).append(tris)
        if not faces:
            continue
        faces = {path: np.concatenate(rows).astype(np.int64) for path, rows in faces.items()}
        used = np.unique(np.concatenate(list(faces.values())))
        local = np.zeros(int(used.max()) + 1, np.int64)
        local[used] = np.arange(len(used))
        vertices = merc.vertices[used]
        yield dict(name=f'lod{lod}_part{number}', positions=vertices['position'].astype(np.float64) / fr3.METRE,
                   normals=vertices['normal'].astype(np.float64), uvs=vertices['uv'].astype(np.float64), joints=None,
                   weights=None, faces={path: local[rows] for path, rows in faces.items()},
                   # merc2.vert and .frag: texture x vertex colour x light x 2, so 1 is a whole (128 as stored).
                   vertex_colour=vertices['rgba'].astype(np.float64) / 128,
                   bones=(vertices['matrices'], vertices['weights']))


def _names(source, stem):
    """The texture path of every texture number of a level file."""
    level = source.level(stem)
    names = []
    for number, texture in enumerate(level.textures):
        base = f'textures/{texture.page}/{texture.name}'
        held = next((path for path in (f'{base}@{stem}', base) if path in source.by_path
                     and stem in source.entries[source.by_path[path][0]]['ps2']['levels']), None)
        names.append(held or base)
    return names


def decode_model(source, model_id, source_path, as_arrays):
    """(decoded, data): the decoded-model dict of a character, at rest, and its vertex bytes."""
    row = source.model(model_id)
    materials, meshes, lods, envmap, eyes, missing, shapes, gem, skin = {}, [], [], False, False, False, False, False, False
    for lod, stem, number in row['lods']:
        level = source.level(stem)
        model, mine = level.merc.models[number], []
        envmap = envmap or any(e.envmap for e in model.effects)
        for eye in {d.eye for e in model.effects for d in e.draws if d.eye != fr3.NO_EYE}:
            eyes, missing = True, missing or source.eye_path(stem, model.name, bool(eye & 1)) is None
        shapes = shapes or any(e.has_moving for e in model.effects)
        slots = {-d.texture - 1 for e in model.effects for d in e.draws if source.game == 'jak2' and d.texture < 0}
        gem = gem or composed.GEM_SLOT in slots
        skin = skin or model.name.startswith(('jak', 'darkjak')) and not slots.isdisjoint(composed.SKIN)
        for part in _parts(source, stem, level, model, lod, _names(source, stem)):
            for path, tris in part['faces'].items():
                texture, _mode = _material(path)
                name = texture.rsplit('/', 1)[-1] if texture else 'untextured'
                if any(m['name'] == name and m['path'] != path for m in materials.values()):
                    name = f'{name}_{path.rsplit("/", 1)[-1].replace("+", "_")}'
                material = materials.get(path) or materials.setdefault(path, dict(path=path, name=name, index=len(materials)))
                mine.append(len(meshes))
                meshes.append(mesh.mesh_dict(len(meshes), part, path, tris, material, as_arrays, 0))
        if mine:
            for index in mine:
                meshes[index]['memberships'] = [dict(look=0, lod=len(lods))]
            lods.append(mesh._lod(len(lods), mine))
    if not meshes:
        raise ValueError(f'{source_path} has no drawn triangles')
    notes = ['At rest: its skeleton and animations are read but not shown yet']
    if envmap:
        notes.append('Its shine has the colour of the model under a neutral sky; the game\'s follows the level and the time of day')
    if eyes:
        notes.append('The game composes the eyes while it runs; the stored eye texture is drawn' if missing else
                     'The eyes are composed as in the game and look ahead; there its animations move them')
    if gem:
        notes.append('Its skull gem is still: the game slides the layers of its picture over each other')
    if skin:
        notes.append('Shown as Dark Jak: the game mixes his skin and hair from a normal and a dark picture'
                     if model.name.startswith(composed.DARK_MODEL) else
                     'Shown with his normal skin and hair: the game mixes in dark pictures when he turns into Dark Jak')
    if shapes:
        notes.append('Its blend shapes (facial and body shapes) are not applied')
    data, digest = source.bytes(model_id)
    decoded = dict(schema=mesh.SCHEMA, game=source.game, kind='merc', source=source_path,
                   looks=[dict(index=0, name='body', source='levels of detail', lods=lods)],
                   source_units=dict(position='metres'), packed_normal='float32 vectors',
                   vertex_count=sum(m['vertex_count'] for m in meshes), index_count=sum(m['index_count'] for m in meshes),
                   mesh_record_count=len(meshes), selected_mesh_count=len(meshes),
                   materials=sorted(materials.values(), key=lambda m: m['index']), joints=[], skeleton_joint_count=0,
                   joint_count=0, locators=[], meshes=meshes, section_sizes={}, unsupported_sections=[], unread_sections={},
                   notes=notes, packed_sha256=digest, source_sha256=digest, codec=CODEC, levels=list(row['levels']),
                   undrawn_materials={}, material_notes={})
    if len(row['levels']) > 1:
        decoded['notes'].append(f'The same model is in {len(row["levels"])} level files; read from {row["lods"][0][1]}.')
    return decoded, data


def list_models(source, progress=None):
    from nwo.app.batch import PipelineModelCandidate
    rows = [PipelineModelCandidate(model_id=key, archive_path=source.entries[key]['path'],
                                   no_geometry=not source.model(key)['drawn'])
            for key in source.ids_of_type('model')]
    if progress is not None:
        progress(1.0)
    return rows


# -- levels ----------------------------------------------------------------------------------------------

def level_paths(source):
    from nwo.games.jak import one_world
    return [*source.levels, *one_world.paths(source)]


# -- the viewer's material preview -----------------------------------------------------------------------

def material_textures(source, materials, cache, translations=None, hd=False):
    from nwo.viewer.textures import ROLES
    result = {}
    for material in materials:
        entry = {role: None for role in ROLES}
        entry.update(k=0.0, g_mode='colored', self_lit='c_alpha', spec=1.0, gloss=1.0, ps2_preview=True)
        try:
            texture, mode = _material(material.get('path'))
        except (KeyError, ValueError):
            texture, mode = None, None
        if texture:
            entry['_c'] = ps2._cached(source, cache, texture)
            if material['path'].endswith(CUT) and entry['_c'] is not None:
                entry['alpha_cut'] = CUT_BELOW
            entry['vertex_tint'] = mode is None or not mode.decal
            entry['unlit'] = not entry['vertex_tint']
            shine = shine_of(material['path'])
            if shine:
                entry['_shine'] = ps2._cached(source, cache, shine[1])
                if entry['_shine'] is not None:
                    entry['shine'] = (*shine[0], 0.5 / entry['_shine']['width'])
        if translations is not None and material.get('path'):
            translations[material['path']] = None
        result[material['index']] = entry
    return result


def model_texture_list(source, materials):
    rows = {}
    for material in materials:
        try:
            path = _material(material.get('path'))[0]
        except (KeyError, ValueError):
            continue
        shine = shine_of(material['path'])
        for path, suffix in ((path, '_c'), (shine and shine[1], '_shine')):
            if path:
                row = rows.setdefault(path, dict(path=path, suffix=suffix, materials=[], via_graph=False))
                if material['name'] not in row['materials']:
                    row['materials'].append(material['name'])
    return list(rows.values())


def material_rules(source, materials, translations=None):
    return {m['path']: dict(graphs=[], rule_kind=RULE_KIND, rule=None, native_limitations=[LIMITATION])
            for m in materials if m.get('path')}


def effect_preview(source, data, source_path=''):
    return None
