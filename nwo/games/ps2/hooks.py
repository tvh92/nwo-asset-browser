"""The ``Game`` hooks of the PS2 games: model decode, textures, the labelled texture preview, export maps and the rig."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from nwo.games.ps2 import anim, mesh, moby, model_light, static

CODEC = 'ps2-wad'
ALPHA_CUT = 0.5
SOLID_SHARE = 0.1   # below this share of solid texels a texture is a see-through one, not a cut-out
RULE_KIND = 'ps2 preview'
METAL = ('chrome', 'glass')   # the names of the metal layers' maps
LIMITATION = ('PS2 preview: the texture only, lit by the viewer. The games light each vertex from the level\'s own light sets and '
              'blend in display space, which only Game vertex light draws. Texels under half alpha are cut out where a texture has both kinds, '
              'which stands in for the games\' alpha test and blending. A mostly see-through texture is drawn solid.')


# -- materials -------------------------------------------------------------------------------------------

def _material(source, path):
    keys = source.resolve(path) if path else []
    entry = source.entries[keys[0]] if keys else None
    if entry is None or entry['type'] != 'material':
        raise KeyError(path)
    return entry['ps2']


def _namer(source, textures, opaque=frozenset()):
    def name(slot):
        texture = textures.get(slot)
        if texture is None:
            return dict(path='materials/untextured', name='untextured')
        tail = texture.split('/', 1)[1] + ('_opaque' if slot in opaque else '')
        return dict(path=f'materials/{tail}', name=tail.replace('/', '_'))
    return name


# -- models ----------------------------------------------------------------------------------------------

def decode_model(source, model_id, source_path, as_arrays):
    """(decoded, data): the decoded-model dict of a class and its bytes."""
    row, asset = source.model(model_id), source.asset(model_id)
    skeleton, opaque = None, frozenset()
    if asset.kind == 'moby':
        parts, notes = moby.parts(asset.blob, source.game, asset.packets)
        try:
            skeleton = rig(source, row, asset)[0]
        except ValueError as error:
            notes.append(f'The skeleton does not decode ({error}); the model is shown without it')
        if skeleton and skeleton['helpers']:
            parts = [_onto_scale_joints(part, skeleton['helpers']) for part in parts]
    else:
        parts, notes, opaque = getattr(static, asset.kind)(asset.blob, source.game)
    joints = [dict(j, flags=0) for j in skeleton['joints']] if skeleton else []
    if asset.kind == 'moby' and not joints:
        parts = [dict(p, joints=None, weights=None) for p in parts]
    bare = {slot for part in parts for slot in part['faces'] if slot >= 0 and slot not in asset.textures}
    if bare:
        notes.append(f'Texture slots {", ".join(map(str, sorted(bare)))} hold no texture on the disc: the game binds one while '
                     'it runs')
    if asset.packets is not None:
        notes.append('An armour pack holds packets only; it is drawn on Ratchet\'s own skeleton')
    light = None
    if as_arrays:   # the viewer's "Game vertex light"
        light, colours = model_light.describe(source, row, asset, parts)
        if light:
            parts = [dict(p, light_bytes=c) for p, c in zip(parts, colours)]
            notes.append(model_light.note(light))
    decoded = mesh.assemble(asset.kind, source_path, parts, _namer(source, asset.textures, opaque), as_arrays=as_arrays,
                            joints=joints, notes=notes, units='1/1024 of the class scale')
    data, digest = source.bytes(model_id)
    levels = sorted({source.level_name(r[1]) for r in row['references'] if r[0] in ('level', 'hand', 'scene', 'mission')})
    decoded.update(packed_sha256=digest, source_sha256=digest, codec=CODEC, levels=levels, undrawn_materials={},
                   material_notes={}, joint_count=len(joints))
    if light:
        metal = [m['index'] for m in decoded['meshes'] if m['part'] == 'metal layer']
        decoded.update(game_light=light, metal_meshes=metal if any(look['name'] == 'body' for look in decoded['looks']) else [])
    if len(levels) > 1:
        decoded['notes'].append(f'The same model is in {len(levels)} levels; read from {source.level_name(row["references"][0][1])}.')
    return decoded, data


def _onto_scale_joints(part, helpers):
    """The part with the vertices of a joint that has a scale joint (``anim.rig``) bound to that one."""
    table = np.arange(256)
    table[list(helpers)] = list(helpers.values())
    return dict(part, joints=np.where(part['weights'] > 0, table[part['joints']], part['joints']))


def list_models(source, progress=None):
    from nwo.app.batch import PipelineModelCandidate
    rows = [PipelineModelCandidate(model_id=key, archive_path=source.entries[key]['path'],
                                   no_geometry=not source.model(key)['drawn'])
            for key in source.ids_of_type('model')]
    if progress is not None:
        progress(1.0)
    return rows


# -- textures --------------------------------------------------------------------------------------------

def load_texture(source, path, hd=False):
    """The viewer's texture dict: RGBA8 read as sRGB (the games work in display space)."""
    from nwo.viewer import textures
    pixels = source.picture(path).rgba()
    height, width = pixels.shape[:2]
    return dict(path=path, width=width, height=height, format=29, pixels=pixels.tobytes(), srgb=True, array_size=1,
                full_size=(width, height), mips=1, cubemap=False, notes=[], gl_format=None,
                gl_pixel_format=textures.GL_UNCOMPRESSED[29])


def texture_header(source, path):
    keys = source.resolve(path)
    if not keys or source.entries[keys[0]]['type'] != 'texture':
        raise KeyError(path)
    info = source.entries[keys[0]]['ps2']
    return dict(format=29, width=info['width'], height=info['height'], sd_width=info['width'], sd_height=info['height'],
                hd_width=0, hd_height=0, mips=1, srgb=True, cubemap=False, array_size=1, location=info['locator'][0])


def texture_paths(source):
    return sorted(source.entries[k]['path'] for k in source.ids_of_type('texture'))


def export_textures(source, paths, folder, formats, flip=False, progress=None):
    """'texture' writes the stored palette and index bytes; 'dds' and 'png' the decoded RGBA8 picture."""
    from nwo.viewer.textures import dds_bytes, to_image
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    results = []
    for number, path in enumerate(paths, 1):
        name, row = path.replace('textures/', '', 1).replace('/', '_'), dict(path=path, files=[], error=None)
        try:
            texture = load_texture(source, path)
            if 'texture' in formats:
                target = folder / f'{name}.{getattr(source, "TEXTURE_SUFFIX", "ps2tex")}'
                target.write_bytes(source.asset_data(source.resolve(path)[0]))
                row['files'].append(str(target))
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
        except Exception as error:   # noqa: BLE001 - one bad texture must not stop the rest
            row['error'] = f'{type(error).__name__}: {error}'
        results.append(row)
        if progress:
            progress(number, len(paths), path)
    return results


# -- the viewer's material preview -----------------------------------------------------------------------

def _cached(source, cache, path):
    if path not in cache:
        try:
            cache[path] = load_texture(source, path)
        except (ValueError, KeyError, IndexError, OSError) as error:
            cache[path] = None
            source.log('warning', message=f'{path}: {error}')
    return cache[path]


def cut_out(texture, opaque=False, share=SOLID_SHARE):
    """Whether the preview cuts a texture's see-through texels: at least ``share`` of its texels are solid, and others
    are not."""
    if texture is None or opaque:
        return False
    alpha = np.frombuffer(texture['pixels'], np.uint8)[3::4]
    solid = alpha >= 255 * ALPHA_CUT
    return bool(solid.any() and solid.mean() >= share and not solid.all())


def material_textures(source, materials, cache, translations=None, hd=False):
    from nwo.viewer.textures import ROLES
    result = {}
    for material in materials:
        entry = {role: None for role in ROLES}
        entry.update(k=0.0, g_mode='colored', self_lit='c_alpha', spec=1.0, gloss=1.0, ps2_preview=True)
        try:
            info = _material(source, material.get('path'))
        except KeyError:
            info = None
        if info is not None and info['texture']:
            entry['_c'] = _cached(source, cache, info['texture'])
            entry.update(opaque_blend=bool(info['opaque']), metal_layer=info['texture'].rsplit('/', 1)[-1] in METAL)
            if cut_out(entry['_c'], info['opaque'], info.get('solid_share', SOLID_SHARE)):
                entry['alpha_cut'] = ALPHA_CUT
        if translations is not None and material.get('path'):
            translations[material['path']] = None
        result[material['index']] = entry
    return result


def model_texture_list(source, materials):
    rows = {}
    for material in materials:
        try:
            path = _material(source, material.get('path'))['texture']
        except KeyError:
            continue
        if path:
            row = rows.setdefault(path, dict(path=path, suffix='_c', materials=[], via_graph=False))
            if material['name'] not in row['materials']:
                row['materials'].append(material['name'])
    return list(rows.values())


def material_rules(source, materials, translations=None):
    return {m['path']: dict(graphs=[], rule_kind=RULE_KIND, rule=None, native_limitations=[LIMITATION])
            for m in materials if m.get('path')}


def effect_preview(source, data, source_path=''):
    return None


# -- export ----------------------------------------------------------------------------------------------

def material_maps(source, material, cache, map_cache=None):
    """export.models.material_maps's dict: the texture as base colour, fully rough and non-metallic."""
    from nwo.export.models import _convert_maps, material_name
    out = dict(name=material_name(material, material.get('index', 0)), base=None, mr=None, normal=None, emissive=None,
               emissive_strength=0.0, alpha_mode='OPAQUE', alpha=1.0, double_sided=True, notes=[], sources={}, png={})
    try:
        info = _material(source, material.get('path'))
    except KeyError:
        info = None
    texture = _cached(source, cache, info['texture']) if info is not None and info['texture'] else None
    if texture is None:
        out['notes'].append('no texture; neutral grey')
        out['base_factor'] = [0.5, 0.5, 0.5]
        return out
    cut = cut_out(texture, info['opaque'], info.get('solid_share', SOLID_SHARE))
    key = (info['texture'], cut, 'ps2')
    entry = map_cache.get(key) if map_cache is not None else None
    if entry is None:
        entry = _convert_maps(texture, None, None, dict(base_alpha=True) if cut else {})
        entry['png'] = {}
        if map_cache is not None:
            map_cache.put(key, entry)
    for name in ('base', 'mr', 'normal', 'emissive', 'emissive_strength', 'png'):
        out[name] = entry[name]
    out['sources']['_c'] = info['texture']
    if cut:
        out['alpha_mode'] = 'MASK'   # glTF's default cut-off is one half, as the preview's
    out['notes'].append('PS2 material: the texture only; the game\'s vertex lighting and blending are not carried')
    return out


# -- rig -------------------------------------------------------------------------------------------------

def _library_base():
    from nwo.viewer.animation import AnimationLibrary
    return AnimationLibrary


def rig(source, row, asset):
    """(skeleton, own, shared) of a moby model: its ``anim.rig``, its class's sequences [(slot, offset, Sequence or the error
    text)] and the index rows of those it shares. The scale joints depend on every sequence, so all are read. The
    skeleton is None for a class without one."""
    def build():
        skeleton = moby.skeleton(asset.blob, source.game)
        if skeleton is None:
            return None, [], []
        joints, own, split = skeleton['joints'], [], set()
        for slot, at in anim.sequence_offsets(asset.blob):
            try:
                sequence = anim.read(asset.blob, at, len(joints), source.game, skeleton['inherits'])
                split.update(anim.own_joints(sequence, joints))
            except ValueError as error:
                sequence = str(error)
            own.append((slot, at, sequence))
        shared = source.shared_sequences(row, len(joints))
        split.update({j for clip in shared for j in clip['own']} & {j['parent'] for j in joints})
        return anim.rig(skeleton, split), own, shared
    return source.remember(('rig', row['key']), build)


class Ps2Rig(_library_base()):
    """``AnimationLibrary`` of a moby: its skeleton, its class's sequences and those it shares (Ratchet's are stored apart
    from his class). The games name no sequence; a clip is called by its slot. Which slot the game plays when is decided by
    its code and is not decoded."""
    KEPT = 4   # sampled clips kept

    def __init__(self, skeleton, source=None, own=(), shared=()):
        from nwo.games.luna.hooks import _rest_rows
        joints = [dict(j, flags=0) for j in skeleton['joints']]
        self.rows = _rest_rows(dict(skeleton, joints=joints))
        self.inverse = [np.array(m) for m in skeleton['inverse_binds']]
        self.names = {int(r['hash'], 16): r['name'] for r in self.rows}
        self.inheritance = self.rest_inheritance = 'full'
        self.clips, self.animset_data, self.retarget, self._kinds = [], {}, {}, {}
        self.skeleton, self.source, self._sampled = skeleton, source, {}
        for slot, at, sequence in own:
            read = not isinstance(sequence, str)
            self.clips.append(dict(animset='class', offset=at, size=None, name=f'seq_{slot:02d}', source='animset',
                                   seconds=anim.seconds(sequence) if read else None, sequence=sequence,
                                   digest=anim.digest(sequence) if read else None))
        for clip in shared:
            self.clips.append(dict(animset='shared', offset=0, size=None, name=clip['name'], source='animset',
                                   seconds=clip['seconds'], sequence=None, digest=clip['digest'],
                                   reference=clip['reference']))
        self.animset_data = {name: b'' for name in dict.fromkeys(c['animset'] for c in self.clips)}

    def labels(self):
        return [c['name'] for c in self.clips]

    def clip_notes(self):
        seen, notes = set(), []
        for clip in self.clips:
            notes.append('unplayable' if clip['digest'] is None else 'duplicate' if clip['digest'] in seen else None)
            seen.add(clip['digest'])
        return notes

    def clip_kind(self, clip, frames):
        return 'absolute skeletal', 'a sequence holds every joint'

    def _sample(self, index):
        """(sequence, frames per second, rotations, translations, scales) of a clip, on this rig."""
        from nwo.viewer.animation import NotPlayable
        found = self._sampled.pop(index, None)
        if found is None:
            clip = self.clips[index]
            sequence = clip['sequence']
            try:
                if isinstance(sequence, str):
                    raise ValueError(sequence)
                if sequence is None:
                    data, at = self.source.shared_sequence(clip['reference'])
                    joints = len(self.skeleton['joints']) - len(self.skeleton['helpers'])
                    sequence = anim.read(data, at, joints, self.source.game, self.skeleton['inherits'])
                found = (sequence, *anim.pose(sequence, self.skeleton))
            except ValueError as error:
                raise NotPlayable(f"'{clip['name']}' does not decode: {error}") from None
        self._sampled[index] = found
        while len(self._sampled) > self.KEPT:
            self._sampled.pop(next(iter(self._sampled)))
        return found

    def clip_frames(self, index, root_motion=False, base=None):
        sequence, fps, q, t, s = self._sample(index)
        hashes = [r['hash'] for r in self.rows]
        frames = [[dict(hash=h, rotation_xyzw=a, translation=b, scale=c) for h, a, b, c in zip(hashes, *row)]
                  for row in zip(q.tolist(), t.tolist(), s.tolist())]
        meta = dict(sample_rate_fps=fps, frame_count=len(frames), looping=sequence.loops)
        return dict(name=self.clips[index]['name'], metadata=meta), 'absolute skeletal', frames

    def pose(self, index, root_motion=False, base=None):
        """``AnimationLibrary.pose``, computed for all frames at once."""
        from nwo.viewer.animation import BASIS
        _sequence, fps, q, t, s = self._sample(index)
        parents = [r['parent'] for r in self.rows]
        skin = BASIS @ (anim.worlds(q, t, s, parents) @ np.stack(self.inverse)) @ BASIS.T
        return dict(name=self.clips[index]['name'], kind='absolute skeletal', fps=fps, frames=list(skin.astype(np.float32)),
                    joint_count=len(self.rows), base=None, weight=None, layer=False)

    def with_cinematic(self, *_args, **_kwargs):
        return self

    def with_performances(self):
        return self


def animation_library(source, model_bytes, model_path, clips=True):
    """The rig and clips of a moby (``clips=False``: the rig only)."""
    keys = source.resolve(model_path)
    if not keys:
        raise KeyError(model_path)
    asset = source.asset(keys[0])
    skeleton, own, shared = rig(source, source.model(keys[0]), asset) if asset.kind == 'moby' else (None, (), ())
    if skeleton is None:
        raise ValueError(f'{model_path} has no skeleton')
    return Ps2Rig(skeleton, source, own, shared) if clips else Ps2Rig(skeleton)
