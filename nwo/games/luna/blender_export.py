"""Tools of Destruction's own shaders in the model exports: Blender recipes and maps baked for the portable formats.

``blender_materials`` is the ``Game.blender_materials`` hook: each material's recipe (nwo.games.luna.recipe) and its textures
as PNGs of the stored values, in a JSON file nwo.export.blender_convert hands to nwo.export.luna_blender. ``baked_maps``
evaluates the portable recipe over UV0 into the glTF maps. Both need the game's decrypted executable; without it, and for the
other PS3 games, the exports keep the labelled albedo and normal preview (hooks.material_maps).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from nwo.games.luna import recipe as recipes
from nwo.games.rcra import bake

SCHEMA = 'nwo-ps3-materials-v1'
FILE = 'ps3_materials.json'
MAX_SIZE = 2048             # of a baked map's side
DIELECTRIC = 0.04           # glTF's fixed reflectance, which the game's surfaces without a highlight do not have
BAKE_NOTE = ('PS3 {mode} material: the maps are baked from the game\'s own shader (base colour with its detail map, glow, '
             'highlight, normal). Parallax is left out and the highlight is fitted to glTF\'s metal and roughness; the game\'s '
             'lights, lightmaps, reflection cubes and fog are not carried.')
ADDITIVE_NOTE = 'additive blending, which glTF does not have: drawn see-through where the added light is dark'


def translate(source, material, portable):
    """(recipe, blend, constants, {unit: texture path}) of a material, or None without the game's executable. Raises
    ValueError (programs.ProgramError) when its program is not carried."""
    from nwo.games.luna import hooks
    from nwo.viewer import luna_glsl, luna_tod
    kind = 'tie' if material.get('model_kind') == 'tie' else 'moby'
    found = hooks._executable_inputs(source, material['path'], kind)
    if found is None:
        return None
    program, constants, layouts = found
    paths = hooks.material_info(source, material['path'])['texture_paths']
    recipe = recipes.build(program, constants, layouts, kind, portable)
    mode = constants['mode']
    blend = 'cutout' if mode == 4 else 'blended' if mode == luna_tod.SOFT_EDGE else luna_glsl.BLENDS.get(mode, 'opaque')
    return recipe, blend, constants, {unit: paths[luna_tod.SLOT_OF_UNIT[unit]] for unit in layouts}


def _texture(source, cache, path):
    from nwo.games.luna import hooks
    texture = hooks._cached(source, cache, path)
    if texture is None:
        raise ValueError(f'{path} cannot be read')
    return texture


# -- Blender ---------------------------------------------------------------------------------------------

def _unit_image(source, cache, path, folder, written):
    """The image row (rcra_blender.load_images) of a texture, written once per export as a PNG of its stored values."""
    if path not in written:
        from nwo.viewer.textures import to_image
        texture = _texture(source, cache, path)
        image = to_image(texture).convert('RGBA')
        target = folder / (hashlib.sha256(path.encode()).hexdigest()[:20] + '.png')
        folder.mkdir(parents=True, exist_ok=True)
        image.save(target, compress_level=1)
        wrap = texture.get('sampler') or {}
        written[path] = dict(path=str(target), colourspace='Non-Color', kind='png',
                             sampler=dict(filter=1, address=[wrap.get('wrap_s', 1), wrap.get('wrap_t', 1)]))
    return written[path]


def blender_materials(source, materials, folder):
    """Write FILE for {glTF material name: material dict}; returns (path, {name: why it keeps the glTF material}), or None
    when the game's executable cannot be read."""
    if source.executable_programs() is None:
        return None
    folder = Path(folder)
    entries, errors, cache, written = {}, {}, {}, {}
    for name, material in materials.items():
        try:
            if not material.get('path'):
                raise ValueError('no material record')
            recipe, blend, constants, textures = translate(source, material, portable=False) or (None,) * 4
            if recipe is None:
                raise ValueError('no program for its features')
            images = {str(unit): _unit_image(source, cache, path, folder / 'textures' / 'units', written)
                      for unit, path in textures.items()}
            entries[name] = dict(material=material['path'], recipe=recipe, blend=blend, images=images,
                                 double_sided=constants['two_sided'], limitations=[recipes.LIMITATION])
        except (ValueError, KeyError, IndexError) as error:
            errors[name] = str(error)
    target = folder / FILE
    target.write_text(json.dumps(dict(schema=SCHEMA, materials=entries)), encoding='utf-8')
    return target, errors


# -- portable maps ---------------------------------------------------------------------------------------

class _Sampler(bake.Sampler):
    """bake.Sampler over this game's textures: the stored values, wrapping (glTF readers wrap the baked map too)."""

    def __init__(self, source, textures, cache):
        super().__init__(source, textures, {})
        self.shared = cache

    def texture(self, binding):
        with self.lock:
            path = self.textures[binding]
            self.read.add(path)
            return path, _texture(self.source, self.shared, path)

    def point(self, binding):
        return False

    def texels(self, binding, index):
        from nwo.viewer.textures import to_image
        path, texture = self.texture(binding)
        with self.lock:
            if path not in self.cache:
                data = np.asarray(to_image(texture).convert('RGBA'), np.float32) / 255.0
                self.cache[path] = np.ascontiguousarray(data.reshape(-1, 4).T), data.shape[:2]
            return self.cache[path]


def baked_maps(source, material, cache):
    """The map fields of export.models.material_maps's dict for a material, baked; None without the game's executable."""
    from nwo.export.models import _linear_to_srgb, _srgb_to_linear, _u8, spec_gloss_to_metal_rough
    found = translate(source, material, portable=True)
    if found is None:
        return None
    recipe, blend, constants, textures = found
    sampler = _Sampler(source, {str(unit): path for unit, path in textures.items()}, cache)
    used = {n['binding'] for n in recipe['nodes'] if n['op'] == 'sample'}
    sizes = {b: sampler.size(b) for b in used}
    size = tuple(max([s[k] for b, s in sizes.items() if b != '3'] or [1]) for k in (0, 1))
    if '3' in used:     # a tiled detail map: twice the resolution, up to the detail's own
        tiling = max(abs(constants['detail_tiling']), 1.0)
        size = tuple(min(MAX_SIZE, max(s, min(2 * s, int(d * tiling)))) for s, d in zip(size, sizes['3']))
    size = tuple(min(MAX_SIZE, s) for s in size)
    terms = bake.bake(recipe, list(recipe['terms']), sampler, size)

    def colour(name):
        return np.nan_to_num(np.stack([terms[f'{name}.{lane}'] for lane in 'rgb'], axis=-1))
    out = dict(base=None, mr=None, normal=None, emissive=None, emissive_strength=0.0, alpha_mode='OPAQUE', png={},
               double_sided=constants['two_sided'], sources={f'unit {u}': p for u, p in textures.items()},
               notes=[BAKE_NOTE.format(mode=blend)])
    base, specular, emission = colour('base'), colour('specular'), colour('emission')
    rough, scale = recipe['roughness'], recipes.lobe(constants, 'tie' if material.get('model_kind') == 'tie' else 'moby')[1]
    if specular.max() > 0:
        f0 = np.clip(_srgb_to_linear(specular) * scale, 0.0, 1.0)
        linear, metallic = spec_gloss_to_metal_rough(_srgb_to_linear(base), f0)
        # Below glTF's fixed reflectance the surface goes fully rough, which hides a highlight the game does not have.
        shine = np.clip(f0.max(axis=-1) / DIELECTRIC, 0.0, 1.0)
        out['base'] = _u8(_linear_to_srgb(linear))
        out['mr'] = _u8(np.stack([np.ones_like(metallic), 1.0 + (rough - 1.0) * shine, metallic], axis=-1))
    else:
        out['base'] = _u8(base)     # display values are what an sRGB texture stores
        out['mr'] = np.broadcast_to(np.uint8([255, 255, 0]), (4, 4, 3)).copy()
    if emission.max() >= 1 / 255:
        out['emissive'], out['emissive_strength'] = _u8(emission), 1.0
    if 'normal.x' in terms:         # y down the texture's rows here, up them in glTF
        normal = np.stack([terms['normal.x'], -terms['normal.y'], terms['normal.z']], axis=-1)
        out['normal'] = _u8(np.nan_to_num(normal) * 0.5 + 0.5)
    if blend != 'opaque':
        alpha = np.nan_to_num(terms['alpha'])
        if blend == 'additive':
            alpha = alpha * np.maximum(base, emission).max(axis=-1)
            out['notes'].append(ADDITIVE_NOTE)
        out['base'] = np.concatenate([out['base'], _u8(alpha)[..., None]], axis=-1)
        out['alpha_mode'] = 'MASK' if blend == 'cutout' else 'BLEND'
    return out
