"""Ratchet & Clank: Rift Apart (Steam PC build): detection and registration.

The reader itself lives in ``nwo.games.rcra``; ``open_source`` imports it only when a Rift Apart
folder is opened, so a build without it still detects the game and says what is missing.
"""
from __future__ import annotations

from pathlib import Path
import struct

from nwo.common import extended
from nwo.games.base import Game, GameUnavailable

TOC_MAGIC = 0x34E89035


def detect(folder) -> bool:
    """An install folder: ``toc`` starting with u32 0x34E89035, a ``dag`` file and a ``d/`` folder."""
    folder = Path(folder).expanduser()
    try:
        with open(extended(folder / 'toc'), 'rb') as f:
            head = f.read(4)
    except OSError:
        return False
    return (len(head) == 4 and struct.unpack('<I', head)[0] == TOC_MAGIC
            and Path(extended(folder / 'dag')).is_file() and Path(extended(folder / 'd')).is_dir())


def open_source(folder, output, log):
    try:
        from nwo.games.rcra.source import RcraSource
    except ModuleNotFoundError as error:
        if error.name not in ('nwo.games.rcra', 'nwo.games.rcra.source'):
            raise
        raise GameUnavailable('Rift Apart reader not installed') from error
    return RcraSource(Path(folder).expanduser().resolve(), output, log)


def decode_model(source, model_id, source_path, as_arrays):
    """decode_for_viewer, with the visual effects the model's actors start (rcra.effects.attach). The export decode (not
    ``as_arrays``) leaves out the nodes that face the view, which a file has no view for."""
    from nwo.games.rcra.model import decode_for_viewer
    decoded, data = decode_for_viewer(source, model_id, source_path, as_arrays)
    from nwo.games.rcra.effects import attach
    try:
        attach(source, decoded, data, source_path, as_arrays=as_arrays, facing_view=as_arrays)
    except (ValueError, KeyError, OSError, struct.error) as error:
        decoded.setdefault('effects', []).append(dict(error=str(error)))
    return decoded, data


def model_looks(source, model_id, source_path):
    """The model's named looks from its look sections, without decoding the geometry (rcra.model.read_looks)."""
    from nwo.games.rcra.model import read_looks
    return read_looks(source.bytes(model_id)[0])


def material_textures(source, materials, cache, translations=None, hd=False):
    from nwo.games.rcra.material import material_textures as read
    return read(source, materials, cache, translations, hd=hd)


def model_texture_list(source, materials):
    from nwo.games.rcra.material import model_texture_list as read
    return read(source, materials)


def material_rules(source, materials, translations=None):
    from nwo.games.rcra.material import material_rules as rules
    return rules(source, materials, translations)


def effect_preview(source, data, source_path=''):
    from nwo.games.rcra.material import effect_preview as preview
    return preview(source, data, source_path)


def texture_header(source, path):
    from nwo.games.rcra.texture import texture_header as read
    return read(source, path)


def texture_paths(source):
    from nwo.games.rcra.texture import archive_textures
    return sorted(row['path'] for row in archive_textures(source))


def load_texture(source, path, hd=False):
    """The Textures tab's texture: float and 16-bit data formats come as their RGBA8 conversion (rcra.unit_texture),
    or raise with the range that keeps them out. The viewer's materials call rcra.texture.load_texture directly and
    upload those formats as float."""
    from nwo.games.rcra import unit_texture
    from nwo.games.rcra.texture import load_texture as load, read_top_mip
    from nwo.viewer.textures import MIN_PREVIEW_SIZE
    try:
        return load(source, path, hd=hd)
    except ValueError:
        texture = read_top_mip(source, path, full=hd and MIN_PREVIEW_SIZE > 0)
        if not unit_texture.is_data(texture['format']):
            raise
        return unit_texture.as_rgba8(texture)


def export_textures(source, paths, folder, formats, flip=False, progress=None):
    from nwo.games.rcra.texture import export_textures as export
    return export(source, paths, folder, formats, flip, progress)


def list_models(folder, output, progress=None):
    """Every model in the install as app.batch.PipelineModelCandidate records, sorted by path (read in-process
    from the toc and dag index; ``output`` is not written)."""
    from nwo.app.batch import PipelineModelCandidate
    source = open_source(folder, GAME.cache_dir() / 'source_preview', lambda *_a, **_k: None)
    try:
        rows = sorted((source.entries[key]['path'], key, _no_geometry(source.asset_header(key)))
                      for key in source.ids_of_type('model'))
    finally:
        close = getattr(source, 'close', None)
        if close is not None:
            close()
    if progress is not None:
        progress(1.0)
    return [PipelineModelCandidate(model_id=key, archive_path=path, no_geometry=empty) for path, key, empty in rows]


def _no_geometry(header):
    """True for a model whose toc header names no streamed sections. In the install these are exactly the 24 models
    without a vertex or mesh section (rcra.model.geometry_free_note), so the browser can tell them apart without reading
    the archives."""
    return header is not None and struct.unpack_from('<I', header, 8)[0] == 0


def animation_library(source, model_bytes, model_path, clips=True):
    from nwo.games.rcra.clip_library import animation_library as build
    return build(source, model_bytes, model_path, clips)


def material_maps(source, material, cache, map_cache=None):
    from nwo.games.rcra_export import material_maps as maps
    return maps(source, material, cache, map_cache)


def blender_materials(source, materials, folder):
    from nwo.games.rcra.blender_export import blender_materials as build
    return build(source, materials, folder)


def blender_translation_units(source, materials, folder):
    from nwo.games.rcra.blender_export import translation_units
    # An effect mesh's material (its per-draw values in 'draw') is translated in blender_materials, not by the workers.
    return translation_units(source, [m['path'] for m in materials.values() if m.get('path') and not m.get('draw')],
                             folder)


# Browse, models, textures, glTF export, and skeletal animation with root motion and face performances (viewer
# playback and export).
GAME = Game(id='rcra', title='Rift Apart', detect=detect, open_source=open_source,
            capabilities=frozenset({'models', 'textures', 'export', 'animation', 'root_motion', 'face_performances',
                                    'layer_partners', 'vertex_animation', 'atmospheres'}),
            hooks=dict(decode_model=decode_model, material_textures=material_textures, model_texture_list=model_texture_list,
                       material_rules=material_rules, effect_preview=effect_preview, texture_header=texture_header,
                       texture_paths=texture_paths, load_texture=load_texture, export_textures=export_textures,
                       material_maps=material_maps, list_models=list_models, animation_library=animation_library,
                       blender_materials=blender_materials, blender_translation_units=blender_translation_units,
                       model_looks=model_looks),
            display_tonemap='Game (Rift Apart)')
