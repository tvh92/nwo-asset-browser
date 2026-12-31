"""The PS2 Ratchet & Clank games: detection and registration.

The reader lives in ``nwo.games.ps2`` (written from Wrench, GPL-3.0-or-later, and OpenRAC's notes, MIT; see docs/ps2.md).
It reads a disc image in place: the image file itself, or a folder that holds the image of one of the four games.
"""
from __future__ import annotations

from pathlib import Path

from nwo.games.base import Game

TITLES = {'rac1': 'Ratchet & Clank (PS2)', 'rac2': 'Going Commando', 'rac3': 'Up Your Arsenal', 'rac4': 'Deadlocked'}


def discs(path):
    """{game: [image path]} of the PS2 games a picked file or folder holds."""
    from nwo.games.ps2.disc import find_images
    found = {}
    for image, identity in find_images(path):
        found.setdefault(identity.game, []).append(image)
    return found


def several(path):
    """The names of the disc images in a folder that holds more than one of them, else []: one source is one disc."""
    from nwo.games import hig_game
    images = [image.name for found in (discs(path), hig_game.discs(path)) for images in found.values() for image in images]
    return images if len(images) > 1 else []


def _image(game, folder):
    found = discs(folder)
    images = [image for rows in found.values() for image in rows]
    if len(images) != 1 or game not in found:
        return None
    from nwo.games import hig_game
    return images[0] if images[0] == Path(folder) or not hig_game.discs(folder) else None


def _hook(name):
    def call(*args, **kwargs):
        from nwo.games.ps2 import hooks
        return getattr(hooks, name)(*args, **kwargs)
    call.__name__ = name
    return call


HOOKS = ('decode_model', 'material_textures', 'model_texture_list', 'material_rules', 'effect_preview', 'texture_header',
         'texture_paths', 'load_texture', 'export_textures', 'material_maps', 'animation_library')


def _level_hook(name):
    def call(*args, **kwargs):
        from nwo.games.ps2 import scene
        return getattr(scene, name)(*args, **kwargs)
    call.__name__ = name
    return call


def _record(game):
    holder = {}

    def open_source(folder, output, log):
        from nwo.games.ps2.source import Ps2Source
        image = _image(game, Path(folder).expanduser().resolve())
        if image is None:
            raise ValueError(f'{folder} holds no single {TITLES[game]} disc image')
        return Ps2Source(image, output, log, cache_dir=holder['game'].cache_dir(), game_id=holder['game'].id)

    def list_models(folder, output, progress=None):
        source = open_source(folder, output, lambda *_a, **_k: None)
        try:
            return _hook('list_models')(source, progress)
        finally:
            source.close()

    # Models, textures, skeletal animation, export and levels in the level viewer. The Model tab's lighting is a preview.
    holder['game'] = Game(id=f'ps2_{game}', title=TITLES[game], detect=lambda folder: _image(game, folder) is not None,
                          open_source=open_source, capabilities=frozenset({'models', 'textures', 'export', 'animation', 'levels', 'merge_normals'}),
                          hooks=dict(list_models=list_models, **{name: _hook(name) for name in HOOKS},
                                     **{name: _level_hook(name) for name in ('level_paths', 'load_level')}),
                          display_tonemap='Khronos PBR Neutral')
    return holder['game']


GAME_RAC1, GAME_RAC2, GAME_RAC3, GAME_RAC4 = (_record(game) for game in TITLES)
