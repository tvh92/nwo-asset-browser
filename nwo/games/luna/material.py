"""Old-engine (Tools of Destruction, Quest for Booty) materials and the labelled viewer preview built from them.

Ported from ReLunacy (https://github.com/VELD-Dev/ReLunacy, GPL-3.0), by NefariousTechSupport, VELD-Dev and
contributors: ``Loading/Shaders/ShaderMetadata.cs`` (``ShaderMetadataOld``), ``Loading/Shaders/RenderingMode.cs`` and
``Loading/TextureShaderLoader.cs`` (``LoadShadersOld``).

A material is one 0x80-byte record of main.dat section 0x5000 (meshes name it by index): four texture references
(main.dat offsets of 0x5200 descriptors, 0 for none) at +0x00 albedo, +0x04 normal, +0x08 "expensive" (gloss and
reflection data) and +0x0C detail; +0x10 the feature byte (ReLunacy's measured bits: 0x01 parallax, 0x02 gloss, 0x04
reflection, 0x08 normal map, 0x10 detail map) and +0x11 the rendering mode (0 opaque, 1 overlay, 2 additive, 3 scunge,
4 cutout, 5 soft edge, 6 blended, 7 baked only, 8 lit only; the blend behind each is read from the new engine's EBOOT
and not confirmed for this game).

The game's fragment programs are in its executable, not the level files. Without them the preview draws only the albedo and
the normal map, labelled as such; Tools of Destruction's mobys draw with them once the executable is decrypted
(executable.py).
"""
from __future__ import annotations

import math

MATERIALS, MATERIAL_SIZE = 0x5000, 0x80
SLOTS = ('albedo', 'normal', 'expensive', 'detail')
MODES = {0: 'opaque', 1: 'overlay', 2: 'additive', 3: 'scunge', 4: 'cutout', 5: 'soft edge', 6: 'blended',
         7: 'baked only', 8: 'lit only'}
FEATURES = ((0x01, 'parallax'), (0x02, 'gloss'), (0x04, 'reflection'), (0x08, 'normal map'), (0x10, 'detail map'))
PREVIEW_ROLES = {'albedo': '_c', 'normal': '_n'}
RULE_KIND = 'ps3 preview'
PROGRAM_RULE_KIND = 'ps3 program'   # drawn with the game's own fragment program (programs.py, executable.py)
LIMITATION = ('PS3 preview: albedo and normal map only. The game\'s fragment programs live in its executable, not '
              'the level files, so gloss, reflection, parallax, detail maps, baked lighting and the blend mode are not '
              'drawn.')
OLD_ENGINE_GAMMA = (' The old engine lights in gamma space (its samplers decode no sRGB), so the preview reads the albedo '
                    'as sRGB to show it as stored.')
NEW_ENGINE_GAMMA = (' Each texture is read with the RSX registers of the material\'s binding: the albedo bindings decode '
                    'R, G and B from sRGB.')


def count(main):
    return main.section(MATERIALS).count if MATERIALS in main else 0


def record(main, index):
    start, total = main.records(MATERIALS, MATERIAL_SIZE)
    if not 0 <= index < total:
        raise IndexError(f'Material {index} outside the level\'s {total} materials')
    at = start + index * MATERIAL_SIZE
    refs = main.unpack('4I', at)
    flags, mode, klass = main.unpack('BBB', at + 0x10)
    return dict(index=index, record=at, textures=dict(zip(SLOTS, refs)), flags=flags, mode=mode, klass=klass,
                mode_name=MODES.get(mode, f'mode {mode}'),
                features=[name for bit, name in FEATURES if flags & bit])


def shader_constants(main, index):
    """The values a Tools of Destruction moby's program takes from a material: patch groups 1 to 3 (+0x30, +0x40, +0x50) and
    the state the draw reads. +0x58 is also the detail map's tiling, which the vertex program gets."""
    at = record(main, index)['record']
    features, mode, _klass, flags = main.unpack('4B', at + 0x10)
    values = [v if math.isfinite(v) else 0.0 for v in main.unpack('12f', at + 0x30)]
    return dict(features=features, mode=mode, two_sided=bool(flags & 0x02), default_mask=bool(flags & 0x08),
                groups={1: values[0:4], 2: values[4:8], 3: values[8:12]}, detail_tiling=values[10])


def material_name(rec, texture_names):
    """'<albedo texture name> · <mode>' or 'material <n>' when it has no albedo."""
    albedo = texture_names.get(rec['textures']['albedo'])
    base = albedo.rsplit('/', 1)[-1] if albedo else f'material {rec["index"]:04d}'
    return base if rec['mode'] == 0 else f'{base} · {rec["mode_name"]}'
