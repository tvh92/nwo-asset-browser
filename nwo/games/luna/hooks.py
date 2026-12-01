"""The ``Game`` hooks of the PS3 Luna-engine games: model decode, textures, the labelled material preview, export maps and
the skeleton for a rig export.

Ported from ReLunacy (https://github.com/VELD-Dev/ReLunacy, GPL-3.0), by NefariousTechSupport, VELD-Dev and
contributors, for the skeleton: ``Loading/Readers/MobyReader.cs`` (``ConvertSkeleton``: the world bind and its inverse).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from nwo.games.luna import material as materials_mod
from nwo.games.luna import moby as moby_mod
from nwo.games.luna import texture as texture_mod
from nwo.games.luna import tie as tie_mod
from nwo.games.luna.source import parse_path

CODEC = 'luna-psarc'
ROLE_SUFFIX = {'albedo': '_c', 'normal': '_n', 'expensive': '_g', 'detail': '_d'}


# -- materials -------------------------------------------------------------------------------------------

def _texture_names(source, level_name):
    """{main.dat descriptor offset: texture path} of a level (memoized on the source)."""
    cache = source.__dict__.setdefault('_luna_texture_names', {})
    names = cache.get(level_name)
    if names is None:
        main = source.level(level_name).main
        names = cache[level_name] = {d.record: source.texture_path(level_name, d.ordinal)
                                     for d in texture_mod.descriptors(main)}
    return names


def material_info(source, path):
    """The material record of a 'materials/<level>/<n>' path, with its texture paths per slot."""
    level_name, index = parse_path(path, 'materials')
    rec = materials_mod.record(source.level(level_name).main, index)
    names = _texture_names(source, level_name)
    rec['texture_paths'] = {slot: names.get(ref) for slot, ref in rec['textures'].items() if ref}
    named = source.material_names.get(level_name, {}).get(index)   # debug.dat's name, where the game ships one
    base = materials_mod.material_name(rec, names)
    rec['name'] = (named if rec['mode'] == 0 else f'{named} · {rec["mode_name"]}') if named else base
    return rec


def _material_namer(source, level_name):
    def name(index):
        path = source.material_path(level_name, index)
        try:
            return dict(path=path, name=material_info(source, path)['name'])
        except (KeyError, IndexError, ValueError):
            return dict(path=path, name=f'material {index:04d}')
    return name


# -- models ----------------------------------------------------------------------------------------------

def decode_model(source, model_id, source_path, as_arrays):
    """(decoded, data): the decoded-model dict of a moby or tie (its first level's copy) and its record bytes."""
    info = source.model(model_id)
    level_name, index = info['occurrences'][0]
    level = source.level(level_name)
    decoder = moby_mod.decode if info['kind'] == 'moby' else tie_mod.decode
    decoded = decoder(level, index, _material_namer(source, level_name), as_arrays=as_arrays, label=source_path)
    data, digest = source.bytes(model_id)
    decoded.update(packed_sha256=digest, source_sha256=digest, codec=CODEC, levels=[lv for lv, _i in info['occurrences']],
                   undrawn_materials={}, material_notes={})
    skeleton = decoded.pop('_skeleton', None)
    if skeleton is not None:
        source.__dict__.setdefault('_luna_skeletons', {})[source_path] = skeleton
    if len(info['occurrences']) > 1:
        decoded['notes'] = decoded.get('notes', []) + [f'The same model is in {len(info["occurrences"])} levels; '
                                                       f'read from {level_name}.']
    return decoded, data


def list_models(source, progress=None):
    from nwo.app.batch import PipelineModelCandidate
    rows = [PipelineModelCandidate(model_id=key, archive_path=source.entries[key]['path'], no_geometry=False)
            for key in source.ids_of_type('model')]
    if progress is not None:
        progress(1.0)
    return rows


# -- textures --------------------------------------------------------------------------------------------

def _descriptor(source, path):
    level_name, ordinal = parse_path(path, 'textures')
    main = source.level(level_name).main
    rows = texture_mod.descriptors(main)
    if not 0 <= ordinal < len(rows):
        raise KeyError(path)
    return level_name, rows[ordinal], texture_mod.stream_refs(main).get(ordinal)


def read_texture(source, path, hd=False):
    level_name, desc, stream = _descriptor(source, path)
    level = source.level(level_name)
    resident = texture_mod.resident_reader(level.main)

    def level_read(name, offset, length):
        return resident(offset, length) if name == 'main.dat#9650' else level.read(name, offset, length)
    use_stream = stream if (hd and stream and level.has('texstream.dat')) else None
    texture = texture_mod.decode(desc, level_read, use_stream)
    texture['path'] = path
    return texture


def _with_gl(texture):
    from nwo.viewer import textures
    fmt = texture['format']
    if fmt not in textures.GL_COMPRESSED and fmt not in textures.GL_UNCOMPRESSED:
        raise ValueError(f'Texture format {fmt} is not previewable')
    texture.update(gl_format=textures.GL_COMPRESSED.get(fmt), gl_pixel_format=textures.GL_UNCOMPRESSED.get(fmt))
    return texture


def load_texture(source, path, hd=False):
    return _with_gl(read_texture(source, path, hd))


def as_srgb(texture):
    """A copy read through sRGB decoding (the preview's albedo: ToD lights in gamma space, see material.LIMITATION)."""
    if texture is None or texture.get('srgb'):
        return texture
    srgb = {28: 29, 71: 72, 74: 75, 77: 78}.get(texture['format'])
    if srgb is None:
        return texture
    return _with_gl(dict(texture, format=srgb, srgb=True))


def texture_header(source, path):
    _level, desc, stream = _descriptor(source, path)
    return texture_mod.header(desc, bool(stream))


def texture_paths(source):
    return sorted(source.entries[k]['path'] for k in source.ids_of_type('texture'))


def export_textures(source, paths, folder, formats, flip=False, progress=None):
    """'texture' writes the 32-byte RSX descriptor; 'dds' and 'png' the largest top mip (as decoded: remapped
    channels come out as RGBA8)."""
    from nwo.viewer.textures import dds_bytes, to_image
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    results = []
    for number, path in enumerate(paths, 1):
        name = path.replace('textures/', '').replace('/', '_')
        row = dict(path=path, files=[], error=None)
        try:
            if 'texture' in formats:
                key = source.resolve(path)[0]
                target = folder / f'{name}.rsxtex'
                target.write_bytes(source.asset_data(key))
                row['files'].append(str(target))
            if 'dds' in formats or 'png' in formats:
                texture = read_texture(source, path, hd=True)
                if 'dds' in formats:
                    target = folder / f'{name}.dds'
                    target.write_bytes(dds_bytes(texture['width'], texture['height'], texture['format'], texture['pixels']))
                    row['files'].append(str(target))
                if 'png' in formats:
                    image = to_image(texture)
                    if flip:
                        from PIL import Image
                        image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                    target = folder / f'{name}.png'
                    image.save(target)
                    row['files'].append(str(target))
        except Exception as error:   # one bad texture must not stop the rest
            row['error'] = f'{type(error).__name__}: {error}'
        results.append(row)
        if progress:
            progress(number, len(paths), path)
    return results


# -- the viewer's material preview -----------------------------------------------------------------------

def _cached(source, cache, path, srgb=False, hd=True):
    key = (path + '#srgb') if srgb else path
    if key not in cache:
        try:
            texture = load_texture(source, path, hd=hd)
            cache[key] = as_srgb(texture) if srgb else texture
        except (ValueError, KeyError, IndexError, OSError) as error:
            cache[key] = None
            source.log('warning', message=f'{path}: {error}')
    return cache[key]


def material_textures(source, materials, cache, translations=None, hd=False):
    """Material slot -> the viewer entry: '_c' (albedo, read as sRGB) and '_n' (normal map) from the material's record,
    every other role None, neutral parameters."""
    from nwo.viewer.textures import ROLES
    result = {}
    for material in materials:
        entry = {role: None for role in ROLES}
        entry.update(k=0.0, g_mode='colored', self_lit='c_alpha', spec=1.0, gloss=1.0, luna_preview=True)
        if material.get('path'):
            try:
                info = material_info(source, material['path'])
            except (KeyError, IndexError, ValueError):
                info = None
            if info is not None:
                for slot, role in materials_mod.PREVIEW_ROLES.items():
                    path = info['texture_paths'].get(slot)
                    if path:
                        entry[role] = _cached(source, cache, path, srgb=(role == '_c'), hd=hd)
            if translations is not None:
                translations[material['path']] = None
        result[material['index']] = entry
    return result


def model_texture_list(source, materials):
    rows = {}
    for material in materials:
        if not material.get('path'):
            continue
        try:
            info = material_info(source, material['path'])
        except (KeyError, IndexError, ValueError):
            continue
        for slot, path in info['texture_paths'].items():
            if not path:
                continue
            row = rows.setdefault(path, dict(path=path, suffix=ROLE_SUFFIX[slot], materials=[], via_graph=False))
            if info['name'] not in row['materials']:
                row['materials'].append(info['name'])
    return list(rows.values())


def material_rules(source, materials, translations=None):
    rules = {}
    for material in materials:
        path = material.get('path')
        if not path or path in rules:
            continue
        detail = ''
        try:
            info = material_info(source, path)
            detail = (f' This material: {info["mode_name"]} mode'
                      + (f', features {", ".join(info["features"])}' if info['features'] else '')
                      + (f', textures {", ".join(f"{s} {p.rsplit("/", 1)[-1]}" for s, p in info["texture_paths"].items() if p)}'
                         if info['texture_paths'] else ', no textures') + '.')
        except (KeyError, IndexError, ValueError):
            pass
        rules[path] = dict(graphs=[], rule_kind=materials_mod.RULE_KIND, rule=None,
                           native_limitations=[materials_mod.LIMITATION + detail])
    return rules


def effect_preview(source, data, source_path=''):
    return None


# -- export ----------------------------------------------------------------------------------------------

def material_maps(source, material, cache, map_cache=None):
    """export.models.material_maps's dict: the albedo (as sRGB) as base colour and the normal map, fully rough and
    non-metallic, opaque."""
    from nwo.export.models import _convert_maps, material_name
    out = dict(name=material_name(material, material.get('index', 0)), base=None, mr=None, normal=None, emissive=None,
               emissive_strength=0.0, alpha_mode='OPAQUE', alpha=1.0, double_sided=False, notes=[], sources={})
    if not material.get('path'):
        out['notes'].append('no material record; neutral grey')
        out['base_factor'] = [0.5, 0.5, 0.5]
        return out
    try:
        info = material_info(source, material['path'])
    except (KeyError, IndexError, ValueError) as error:
        out['notes'].append(f'material unreadable: {error}')
        out['base_factor'] = [0.5, 0.5, 0.5]
        return out
    tex = {}
    for slot, role in materials_mod.PREVIEW_ROLES.items():
        path = info['texture_paths'].get(slot)
        if path:
            tex[role] = _cached(source, cache, path, srgb=(role == '_c'), hd=True)
            if tex[role] is not None:
                out['sources'][role] = path
    key = (info['texture_paths'].get('albedo'), info['texture_paths'].get('normal'), 'luna')
    entry = map_cache.get(key) if map_cache is not None else None
    if entry is None:
        entry = _convert_maps(tex.get('_c'), None, tex.get('_n'), {})
        entry['png'] = {}
        if map_cache is not None:
            map_cache.put(key, entry)
    for name in ('base', 'mr', 'normal', 'emissive', 'emissive_strength', 'png'):
        out[name] = entry[name]
    if tex.get('_c') is None:
        out['base_factor'] = [0.8, 0.8, 0.8]
        out['notes'].append('no albedo texture: white-grey placeholder')
    out['notes'] += [n for n in entry['notes'] if not n.startswith('no _g texture')]
    out['notes'].append(f'PS3 old-engine {info["mode_name"]} material: albedo and normal map only; the game\'s '
                        'fragment program (gloss, reflection, detail, baked light, blending) is not carried')
    return out


# -- skeleton --------------------------------------------------------------------------------------------

def _decompose(matrix):
    """(scale, rotation xyzw, translation) lists of one affine 4x4 (export.models.decompose)."""
    from nwo.export.models import decompose
    translation, quat, scale = decompose(matrix)
    return [float(x) for x in scale], [float(x) for x in quat], [float(x) for x in translation]


def _rest_rows(skeleton):
    """Joint rows (the local rest transform of each joint: its parent's inverse world bind times its world bind)."""
    rows = []
    binds = skeleton['binds']
    for joint in skeleton['joints']:
        parent = joint['parent']
        local = np.linalg.inv(binds[parent]) @ binds[joint['index']] if parent >= 0 else binds[joint['index']]
        scale, quat, translation = _decompose(local)
        rows.append(dict(name=joint['name'], hash=f'0x{joint["index"]:08X}', parent=parent, flags=joint['flags'],
                         scale=scale, rotation_xyzw=quat, translation=translation))
    return rows


def _library_base():
    from nwo.viewer.animation import AnimationLibrary
    return AnimationLibrary


class LunaAnimationLibrary(_library_base()):
    """``AnimationLibrary`` over an old-engine PS3 moby: its rig and its 0xF000 clips (nwo.games.luna.animation).

    The rows are the local rest transforms of the world binds and ``inverse`` the stored inverse binds. Clip worlds
    leave a joint with flag bit 0 out of its parent's scale ('segment_scale_compensation_bit0'), as ReLunacy's player
    does; additive/partial clips are listed but not played (their composition is not decoded)."""

    def __init__(self, skeleton, main=None, record=None, clips=True):
        self.rows = _rest_rows(skeleton)
        self.inverse = [np.array(m) for m in skeleton['inverse_binds']]
        self.names = {int(r['hash'], 16): r['name'] for r in self.rows}
        self.inheritance = self.rest_inheritance = 'full'
        self.clips, self.animset_data, self.retarget, self._kinds = [], {}, {}, {}
        self.skeleton, self.main, self._frames = skeleton, main, {}
        self.rest_scales = np.array([r['scale'] for r in self.rows], np.float64)
        if not clips or main is None or record is None:
            return
        from nwo.games.luna import animation
        seen = {}
        for clip in animation.moby_clips(main, record):
            seconds = clip['frames'] / clip['fps'] if clip['fps'] > 0 else None
            self.clips.append(dict(animset='moby', offset=clip['pointer'], size=None, name=clip['name'],
                                   seconds=seconds, source='animset', record=clip,
                                   duplicate=clip['pointer'] in seen))
            seen.setdefault(clip['pointer'], len(self.clips) - 1)
        self.animset_data = {'moby': b''} if self.clips else {}
        # ReLunacy's player reads joint flag bit 0 as "does not inherit its parent's scale" (not confirmed in the game).
        if any(r['flags'] & 1 for r in self.rows):
            self.inheritance = 'segment_scale_compensation_bit0'

    def _reference_frame(self, clip):
        """The clip's reference pose (no frame tracks) as sampled rows."""
        from nwo.games.luna import animation
        q, t, s = animation.decode(self.main, clip, self.skeleton, self.rest_scales, reference_only=True)[0]
        return self._rows(q, t, s)

    def _rows(self, q, t, s):
        return [dict(hash=r['hash'], rotation_xyzw=q[j].tolist(), translation=t[j].tolist(), scale=s[j].tolist())
                for j, r in enumerate(self.rows)]

    def clip_notes(self):
        return ['duplicate' if c['duplicate'] else 'unplayable' if c['record']['additive'] else None
                for c in self.clips]

    def clip_kind(self, clip, frames):
        return ('relative/additive-style layer' if clip['record']['additive'] else 'absolute skeletal'), 'clip flags'

    def clip_frames(self, index, root_motion=False, base=None):
        from nwo.games.luna import animation
        from nwo.viewer.animation import NotPlayable
        entry = self.clips[index]
        clip = entry['record']
        if clip['additive']:
            raise NotPlayable(f"'{entry['name']}' is an additive/partial clip; its composition is not decoded")
        frames = self._frames.get(index)
        if frames is None:
            try:
                sampled = animation.decode(self.main, clip, self.skeleton, self.rest_scales)
            except ValueError as error:
                raise NotPlayable(str(error)) from None
            frames = self._frames[index] = [self._rows(q, t, s) for q, t, s in sampled]
        meta = dict(sample_rate_fps=clip['fps'] or 30.0, frame_count=clip['frames'], looping=clip['looping'])
        return dict(name=entry['name'], metadata=meta), 'absolute skeletal', frames

    def with_cinematic(self, *_args, **_kwargs):
        return self

    def with_performances(self):
        return self


def animation_library(source, model_bytes, model_path, clips=True):
    """The rig and clips of a moby (``clips=False``: the rig only)."""
    key = source.resolve(model_path)
    if not key:
        raise KeyError(model_path)
    info = source.model(key[0])
    if info['kind'] != 'moby':
        raise ValueError(f'{model_path} is a tie: it has no skeleton')
    level_name, index = info['occurrences'][0]
    main = source.level(level_name).main
    record = moby_mod.record(main, index)
    skeleton = moby_mod.skeleton(main, record)
    if skeleton is None:
        raise ValueError(f'{model_path} has no skeleton')
    return LunaAnimationLibrary(skeleton, main, record, clips=clips)
