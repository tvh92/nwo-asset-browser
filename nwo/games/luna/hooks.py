"""The ``Game`` hooks of the PS3 Luna-engine games: model decode, textures, the labelled material preview, export maps and
the skeleton for a rig export.

Ported from ReLunacy (https://github.com/VELD-Dev/ReLunacy, GPL-3.0), by NefariousTechSupport, VELD-Dev and
contributors, for the skeleton: ``Loading/Readers/MobyReader.cs`` (``ConvertSkeleton``: the world bind and its inverse).
"""
from __future__ import annotations

import struct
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


class Binding:
    """The RSX registers of a texture binding (a material's copy of the texture's descriptor)."""

    def __init__(self, address, control0, control1, filter_):
        self.address, self.control0, self.control1, self.filter = address, control0, control1, filter_

    @property
    def key(self):
        return (self.address, self.control1)


def _new_material_info(source, level_name, index):
    from nwo.games.luna.newlevel import MODES
    material = source.new_level(level_name).material(index)
    paths, bindings = {}, {}
    for slot, (_source_path, ordinal, binding) in material['slots'].items():
        if ordinal is None:
            continue
        paths[slot] = source.texture_path(level_name, ordinal)
        if binding is not None:
            bindings[slot] = Binding(binding.address, binding.control0, binding.control1, binding.filter)
    name = material['name'] or f'material {index:04d}'
    mode_name = MODES.get(material['mode'], f'mode {material["mode"]}')
    return dict(index=index, name=name if material['mode'] == 0 else f'{name} \u00b7 {mode_name}', mode=material['mode'],
                mode_name=mode_name, texture_paths=paths, bindings=bindings, double_sided=material['double_sided'],
                features=[f'shader class 0x{material["klass"]:02X}'] if material['klass'] else [], textures={})


def material_info(source, path):
    """The material record of a 'materials/<level>/<n>' path, with its texture paths per slot."""
    level_name, index = parse_path(path, 'materials')
    if source.engine == 'new':
        return _new_material_info(source, level_name, index)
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
    if source.engine == 'new':
        decoded = _decode_new(source, info, level_name, index, as_arrays, source_path)
    else:
        level = source.level(level_name)
        decoder = moby_mod.decode if info['kind'] == 'moby' else tie_mod.decode
        namer = _material_namer(source, level_name)
        decoded = decoder(level, index, lambda number: dict(namer(number), model_kind=info['kind']), as_arrays=as_arrays,
                          label=source_path)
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


def _decode_new(source, info, level_name, index, as_arrays, label):
    from nwo.games.luna import newlevel
    level = source.new_level(level_name)
    sid = newlevel.MOBYS if info['kind'] == 'moby' else newlevel.TIES
    payload = level.asset(sid, index)
    ids = moby_mod.material_ids(payload)
    namer = _material_namer(source, level_name)

    def material(local):
        number = level.index_of(newlevel.MATERIALS, ids[local]) if local < len(ids) else None
        if number is None:
            return dict(path='', name=f'missing material {local}')
        return dict(namer(number), model_kind=info['kind'])
    decoder = moby_mod.decode_new if info['kind'] == 'moby' else tie_mod.decode_new
    decoded = decoder(payload, material, as_arrays=as_arrays, label=label)
    decoded['level'] = level_name
    return decoded


def list_models(source, progress=None):
    from nwo.app.batch import PipelineModelCandidate
    rows = [PipelineModelCandidate(model_id=key, archive_path=source.entries[key]['path'],
                                   no_geometry=bool(source.model(key).get('empty')))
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


def _stored_binding(source, level_name, ordinal):
    raw = source.index['levels'][level_name].get('bindings', {}).get(ordinal)
    return Binding(*raw) if raw else None


def read_texture(source, path, hd=False, binding=None):
    """A texture's top mip. On the new engine ``binding`` gives the RSX registers (remap, gamma) to read it with;
    without one, the first material binding of the texture."""
    if source.engine == 'new':
        level_name, ordinal = parse_path(path, 'textures')
        texture = source.new_level(level_name).texture(ordinal, binding or _stored_binding(source, level_name, ordinal))
        texture['path'] = path
        return texture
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


def load_texture(source, path, hd=False, binding=None):
    return _with_gl(read_texture(source, path, hd, binding))


def as_srgb(texture):
    """A copy read through sRGB decoding (the preview's albedo: ToD lights in gamma space, see material.LIMITATION)."""
    if texture is None or texture.get('srgb'):
        return texture
    srgb = {28: 29, 71: 72, 74: 75, 77: 78}.get(texture['format'])
    if srgb is None:
        return texture
    return _with_gl(dict(texture, format=srgb, srgb=True))


def texture_header(source, path):
    if source.engine == 'new':
        level_name, ordinal = parse_path(path, 'textures')
        meta = source.new_level(level_name).texture_meta()[ordinal]
        desc = texture_mod.new_descriptor(meta, None, ordinal)
        streamed = ordinal in set(source.index['levels'][level_name]['streamed'])
        return dict(format=desc.format, rsx_format=desc.format, width=desc.width, height=desc.height,
                    sd_width=desc.width, sd_height=desc.height, hd_width=desc.width if streamed else 0,
                    hd_height=desc.height if streamed else 0, mips=desc.mips, linear=desc.linear,
                    location='highmips.dat' if streamed else 'textures.dat', srgb=False, cubemap=False, array_size=1)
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

def _cached(source, cache, path, srgb=False, hd=True, binding=None):
    key = ((path + '#srgb') if srgb else path) + (f'#{binding.key}' if binding is not None else '')
    if key not in cache:
        try:
            texture = load_texture(source, path, hd=hd, binding=binding)
            cache[key] = as_srgb(texture) if srgb else texture
        except (ValueError, KeyError, IndexError, OSError) as error:
            cache[key] = None
            source.log('warning', message=f'{path}: {error}')
    return cache[key]


def _program_receipt(source, path, moby=True):
    """The viewer receipt of a material whose fragment program can be read (nwo.viewer.luna_glsl): one it carries itself, or
    a Tools of Destruction one from the decrypted executable. None for any other material. Raises
    programs.ProgramError when a program cannot be read or translated."""
    from nwo.games.luna import newlevel, programs
    from nwo.viewer import luna_glsl
    if source.engine != 'new':
        return _executable_receipt(source, path, 'moby' if moby else 'tie')
    level_name, index = parse_path(path, 'materials')
    payload = source.new_level(level_name).asset(newlevel.MATERIALS, index)
    program = programs.probe_program(payload)
    if program is None:
        return None
    translated = programs.translate(program)
    info = material_info(source, path)
    layouts = {}
    for unit, slot in luna_glsl.SLOT_OF_UNIT.items():
        binding = info['bindings'].get(slot)
        if unit not in translated['units'] or binding is None or not info['texture_paths'].get(slot):
            continue
        gamma = [bool((binding.address >> (20 + k)) & 1) for k in range(3)]    # ADDRESS: gamma-decoded channels
        layouts[unit] = dict(biased=(binding.address >> 12) & 0xF == 1,        # ADDRESS: texels expanded to [-1, 1]
                             gamma=[False] * 3 if all(gamma) else gamma)       # all three: the upload is sRGB
    return luna_glsl.receipt(translated, programs.constants(payload), layouts, moby)


def _executable_receipt(source, path, kind):
    from nwo.games.luna import programs
    from nwo.viewer import luna_tod
    found = _executable_inputs(source, path, kind)
    if found is None:
        return None
    program, constants, layouts = found
    return luna_tod.receipt(programs.translate(program), constants, layouts, kind)


def _executable_inputs(source, path, kind):
    """(parsed program, material.shader_constants, {unit: layout} of its bound textures) of a Tools of Destruction material,
    or None without the decrypted executable or a program for its features."""
    from nwo.games.luna import programs
    from nwo.viewer import luna_tod
    table = source.executable_programs()
    if table is None:
        return None
    level_name, index = parse_path(path, 'materials')
    main = source.level(level_name).main
    constants = materials_mod.shader_constants(main, index)
    program = table.program(constants['features'], constants['mode'] != 0, kind)
    if program is None:
        return None
    units = programs.translate(program)['units']
    refs, layouts = materials_mod.record(main, index)['textures'], {}
    for unit, slot in luna_tod.SLOT_OF_UNIT.items():
        if unit in units and refs[slot] and not (unit == 2 and luna_tod.default_mask(constants, kind)):
            address, = main.unpack('I', refs[slot] + 8)
            layouts[unit] = dict(biased=(address >> 12) & 0xF == 1, gamma=[bool(address >> (20 + k) & 1) for k in range(3)])
    return program, constants, layouts


def _program_textures(source, receipt, info, cache, hd):
    """{unit: texture} of a receipt, each read with its own binding (one texture can be bound two ways), or None when one
    cannot be read."""
    from nwo.viewer.luna_glsl import SLOT_OF_UNIT
    textures = {}
    if 'bindings' not in info:      # the old engine keeps the registers in the texture's own record
        for unit in receipt['layouts']:
            path = info['texture_paths'].get(SLOT_OF_UNIT[unit])
            texture = _cached(source, cache, path, hd=hd) if path else None
            if texture is None:
                return None
            wrap = texture.get('sampler') or {}
            textures[unit] = dict(texture, path=path, sampler=dict(address=(wrap.get('wrap_s', 1), wrap.get('wrap_t', 1))))
        return textures
    for unit in receipt['layouts']:
        path, binding = info['texture_paths'][SLOT_OF_UNIT[unit]], info['bindings'][SLOT_OF_UNIT[unit]]
        texture = _cached(source, cache, path, hd=hd, binding=binding)
        if texture is None:
            return None
        textures[unit] = dict(texture, path=f'{path}#{binding.key}',
                              sampler=dict(address=(binding.address & 0xF, (binding.address >> 8) & 0xF)))
    return textures


def material_textures(source, materials, cache, translations=None, hd=False):
    """Material slot -> the viewer entry: '_c' (albedo, read as sRGB) and '_n' (normal map) from the material's record,
    every other role None, neutral parameters. A material that carries its own fragment programs also gets them translated
    (``native_translation``), which the viewer draws instead while its native translation is on."""
    from nwo.games.luna.programs import ProgramError
    from nwo.viewer.luna_glsl import forward_rule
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
                        entry[role] = _cached(source, cache, path, srgb=(role == '_c'), hd=hd,
                                              binding=info.get('bindings', {}).get(slot))
            receipt = textures = None
            if info is not None:
                try:
                    receipt = _program_receipt(source, material['path'], material.get('model_kind') != 'tie')
                    textures = _program_textures(source, receipt, info, cache, hd) if receipt else None
                except (ProgramError, ValueError, KeyError, IndexError, struct.error) as error:
                    source.log('warning', message=f'{material["path"]}: own program not drawn: {error}')
            if textures is not None:
                entry['native_translation'], entry['native_textures'] = receipt, textures
                rule = forward_rule(receipt)
                if rule:
                    entry['forward'] = rule
            if translations is not None:
                translations[material['path']] = receipt if textures is not None else None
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
            row = rows.setdefault(path, dict(path=path, suffix=ROLE_SUFFIX.get(slot, '_' + slot), materials=[],
                                             via_graph=False))
            if info['name'] not in row['materials']:
                row['materials'].append(info['name'])
    return list(rows.values())


def material_rules(source, materials, translations=None):
    rules = {}
    gamma = materials_mod.NEW_ENGINE_GAMMA if source.engine == 'new' else materials_mod.OLD_ENGINE_GAMMA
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
        receipt = (translations or {}).get(path)
        if receipt:
            rules[path] = dict(graphs=[], rule_kind=materials_mod.PROGRAM_RULE_KIND, rule=None,
                               native_limitations=[' '.join(receipt['limitations']) + detail])
            continue
        rules[path] = dict(graphs=[], rule_kind=materials_mod.RULE_KIND, rule=None,
                           native_limitations=[materials_mod.LIMITATION + gamma + _executable_note(source) + detail])
    return rules


def _executable_note(source):
    """How to get the game's own shaders for Tools of Destruction while its executable is still encrypted."""
    if source.game_id != 'rcf_tod' or source.executable_programs() is not None:
        return ''
    return (' The 3D view can draw the game\'s own shader once the executable is decrypted: in RPCS3, Utilities > Decrypt '
            'PS3 Binaries on USRDIR/EBOOT.BIN, which writes EBOOT.elf beside it.')


def effect_preview(source, data, source_path=''):
    return None


# -- export ----------------------------------------------------------------------------------------------

def blender_materials(source, materials, folder):
    from nwo.games.luna.blender_export import blender_materials as build
    return build(source, materials, folder)


def _baked_maps(source, material, cache, map_cache):
    from nwo.games.luna.blender_export import baked_maps
    key = (material['path'], material.get('model_kind'), 'luna program')
    entry = map_cache.get(key) if map_cache is not None else None
    if entry is None:
        entry = baked_maps(source, material, cache)
        if map_cache is not None and entry is not None:
            map_cache.put(key, entry)
    return entry


def material_maps(source, material, cache, map_cache=None):
    """export.models.material_maps's dict: maps baked from the game's own program where its executable can be read
    (blender_export.baked_maps), else the albedo (as sRGB) as base colour and the normal map, fully rough and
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
    try:
        baked = _baked_maps(source, material, cache, map_cache)
    except (KeyError, IndexError, ValueError) as error:
        baked = None
        out['notes'].append(f'the game\'s own shader is not carried: {error}')
    if baked is not None:
        return dict(out, **dict(baked, notes=out['notes'] + baked['notes']))
    tex = {}
    for slot, role in materials_mod.PREVIEW_ROLES.items():
        path = info['texture_paths'].get(slot)
        if path:
            tex[role] = _cached(source, cache, path, srgb=(role == '_c'), hd=True,
                                binding=info.get('bindings', {}).get(slot))
            if tex[role] is not None:
                out['sources'][role] = path
    key = (info['texture_paths'].get('albedo'), info['texture_paths'].get('normal'), 'luna')
    entry = map_cache.get(key) if map_cache is not None else None
    if entry is None:
        entry = _convert_maps(tex.get('_c'), None, tex.get('_n'), {})
        if source.engine != 'new' and entry['normal'] is not None:     # green points down the rows, in glTF up them
            entry['normal'][..., 1] = 255 - entry['normal'][..., 1]
        entry['png'] = {}
        if map_cache is not None:
            map_cache.put(key, entry)
    for name in ('base', 'mr', 'normal', 'emissive', 'emissive_strength', 'png'):
        out[name] = entry[name]
    if tex.get('_c') is None:
        out['base_factor'] = [0.8, 0.8, 0.8]
        out['notes'].append('no albedo texture: white-grey placeholder')
    out['notes'] += [n for n in entry['notes'] if not n.startswith('no _g texture')]
    out['notes'].append(f'PS3 {info["mode_name"]} material: albedo and normal map only; the game\'s '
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


def clip_rate(fps):
    """A clip's frame rate as the simplest fraction within two float32 steps of the stored float (11.379310607910156 ->
    330/29, 20.76923179626465 -> 270/13). The new-engine games store rates such as 330/29 as float32, some rounded by a
    step; read as written they have no common timeline clock (pipeline.timeline takes the least common multiple of the
    clips' rates). The change is below 3e-7 of the rate, so no timing moves."""
    from fractions import Fraction
    import math
    if not fps or fps <= 0:
        return 30.0
    tolerance = 2 * math.ulp(float(fps)) * (1 << 29)   # two float32 steps (24-bit mantissa, float64 ulp scaled)
    for limit in (1, 10, 100, 1000, 10000):
        simple = Fraction(fps).limit_denominator(limit)
        if abs(float(simple) - fps) <= tolerance:
            return float(simple)
    return float(fps)


def blend_rows(base, over, weights):
    """Sampled rows ``over`` blended onto ``base`` per joint by ``weights`` (0 keeps the base row, 1 takes ``over``'s):
    rotations slerped along the shorter arc, translations and scales lerped."""
    out = []
    for j, (b, o) in enumerate(zip(base, over)):
        w = float(weights[j])
        if w <= 0.0:
            out.append(dict(b, hash=o['hash']))
            continue
        if w >= 1.0:
            out.append(o)
            continue
        qb, qo = np.array(b['rotation_xyzw'], np.float64), np.array(o['rotation_xyzw'], np.float64)
        dot = float(qb @ qo)
        if dot < 0.0:
            qo, dot = -qo, -dot
        if dot > 0.9995:
            q = qb + (qo - qb) * w
        else:
            theta = np.arccos(min(dot, 1.0))
            q = (np.sin((1 - w) * theta) * qb + np.sin(w * theta) * qo) / np.sin(theta)
        q /= np.linalg.norm(q)
        mix = (lambda a, c: (np.array(a) * (1 - w) + np.array(c) * w).tolist())
        out.append(dict(hash=o['hash'], rotation_xyzw=q.tolist(), translation=mix(b['translation'], o['translation']),
                        scale=mix(b['scale'], o['scale'])))
    return out


def _library_base():
    from nwo.viewer.animation import AnimationLibrary
    return AnimationLibrary


class LunaAnimationLibrary(_library_base()):
    """``AnimationLibrary`` over a PS3 moby: its rig and its 0xF000 clips (nwo.games.luna.animation).

    The rows are the local rest transforms of the world binds and ``inverse`` the stored inverse binds. Clip worlds
    leave a joint with flag bit 0 out of its parent's scale ('segment_scale_compensation_bit0'), as ReLunacy's player
    does. A clip with flag bit 1 is partial: its control block's per-joint byte is a weight (byte / 255; the old engine
    and A Crack in Time store only 0 and 255, the later games also tenths such as 127 and 178), and the joints it
    weights hold absolute local poses. It plays as 'partial absolute skeletal' on the rest pose, or over a base clip
    (``clip_frames`` ``base``): each joint goes from the base towards the partial by its weight (rotations slerped,
    translations and scales lerped; the game's own blend formula is not decoded). Which base the game plays a partial
    over is decided at run time and is not decoded."""

    def __init__(self, skeleton, main=None, clip_records=(), clips=True):
        self.rows = _rest_rows(skeleton)
        self.inverse = [np.array(m) for m in skeleton['inverse_binds']]
        self.names = {int(r['hash'], 16): r['name'] for r in self.rows}
        self.inheritance = self.rest_inheritance = 'full'
        self.clips, self.animset_data, self.retarget, self._kinds = [], {}, {}, {}
        self.skeleton, self.main, self._frames = skeleton, main, {}
        self.rest_scales = np.array([r['scale'] for r in self.rows], np.float64)
        if not clips or main is None:
            return
        seen = {}
        for clip in clip_records:
            seconds = clip['frames'] / clip_rate(clip['fps']) if clip['fps'] > 0 else None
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

    def labels(self):
        """The clip names, numbered where one name repeats (Into the Nexus has two different 'qwark_stand_idle'): the
        clip list and the exports' timelines tell clips apart by label."""
        names = [c['name'] for c in self.clips]
        seen, labels = {}, []
        for name in names:
            seen[name] = seen.get(name, 0) + 1
            labels.append(name if names.count(name) == 1 else f'{name} ({seen[name]})')
        return labels

    def clip_notes(self):
        notes = []
        for c in self.clips:
            if c['duplicate']:
                notes.append('duplicate')
            elif c['record']['additive']:
                notes.append('partial' if self._weights(c) is not None else 'unplayable')
            else:
                notes.append(None)
        return notes

    def clip_kind(self, clip, frames):
        return ('partial absolute skeletal' if clip['record']['additive'] else 'absolute skeletal'), 'clip flags'

    def _sampled(self, index):
        """(frames, joint weights or None) of clip ``index`` as stored; weights (J,) in 0..1 for a partial clip."""
        from nwo.games.luna import animation
        from nwo.viewer.animation import NotPlayable
        cached = self._frames.get(index)
        if cached is None:
            entry = self.clips[index]
            try:
                sampled, blend = animation.decode(self.main, entry['record'], self.skeleton, self.rest_scales, partial=True)
            except ValueError as error:
                raise NotPlayable(str(error)) from None
            weights = blend / 255.0 if entry['record']['additive'] else None
            if weights is not None and not weights.any():
                raise NotPlayable(f"'{entry['name']}' is a partial clip that weights no joint")
            cached = self._frames[index] = ([self._rows(q, t, s) for q, t, s in sampled], weights)
        return cached

    def _weights(self, entry):
        """A partial clip's joint weights (None when it weights no joint or does not decode)."""
        try:
            return self._sampled(self.clips.index(entry))[1]
        except Exception:   # noqa: BLE001 - listed as unplayable; the full decode says why
            return None

    def clip_frames(self, index, root_motion=False, base=None):
        from nwo.viewer.animation import NotPlayable
        entry = self.clips[index]
        clip = entry['record']
        frames, weights = self._sampled(index)
        fps = clip_rate(clip['fps'])
        meta = dict(sample_rate_fps=fps, frame_count=clip['frames'], looping=clip['looping'])
        decoded = dict(name=entry['name'], metadata=meta, layer=weights is not None)
        if weights is None:
            return decoded, 'absolute skeletal', frames
        under = [[dict(r) for r in self.rows]] * len(frames)
        if base is not None:
            base_entry = self.clips[base]
            if base_entry['record']['additive']:
                raise NotPlayable(f"'{base_entry['name']}' is itself a partial clip; a partial plays over a full clip")
            base_frames = self._sampled(base)[0]
            base_fps = clip_rate(base_entry['record']['fps'])
            # Both clips run on one clock from their first frame; the base loops under a longer partial.
            under = [base_frames[round(i / fps * base_fps) % len(base_frames)] for i in range(len(frames))]
            decoded.update(base=base_entry['name'], weight=1.0)
        return decoded, 'partial absolute skeletal', [blend_rows(b, f, weights) for b, f in zip(under, frames)]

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
    from nwo.games.luna import animation
    level_name, index = info['occurrences'][0]
    if source.engine == 'new':
        from nwo.games.luna import newlevel
        level = source.new_level(level_name)
        payload = level.asset(newlevel.MOBYS, index)
        record = moby_mod.record_new(payload)
        skeleton = moby_mod.skeleton(payload, record)
        if skeleton is None:
            raise ValueError(f'{model_path} has no skeleton')
        animset = level.index_of(newlevel.ANIMSETS, record['animset']) if record['animset'] else None
        if animset is None or not clips:
            return LunaAnimationLibrary(skeleton, clips=False)
        file = level.asset(newlevel.ANIMSETS, animset)
        return LunaAnimationLibrary(skeleton, file, animation.animset_clips(file), clips=clips)
    main = source.level(level_name).main
    record = moby_mod.record(main, index)
    skeleton = moby_mod.skeleton(main, record)
    if skeleton is None:
        raise ValueError(f'{model_path} has no skeleton')
    return LunaAnimationLibrary(skeleton, main, animation.moby_clips(main, record), clips=clips)
