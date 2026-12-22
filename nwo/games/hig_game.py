"""The High Impact Games titles, Size Matters (PSP, PS2) and Secret Agent Clank (PSP): detection and registration.

The reader lives in ``nwo.games.hig`` (see docs/hig.md). It reads a disc image in place: the image file itself, or a folder
that holds that one image.
"""
from __future__ import annotations

from pathlib import Path

from nwo.games.base import Game

TITLES = {'sm_ps2': 'Size Matters (PS2)', 'sm_psp': 'Size Matters (PSP)', 'sac_psp': 'Secret Agent Clank (PSP)'}
UNREAD = {'sac_ps2': 'Secret Agent Clank (PS2)'}


def discs(path):
    """{game: [image path]} of the titles a picked file or folder holds, those of ``UNREAD`` too."""
    from nwo.games.hig.disc import find_images
    found = {}
    for image, identity in find_images(path):
        found.setdefault(identity.game, []).append(image)
    return found


def _image(game, folder):
    found = discs(folder)
    images = [image for rows in found.values() for image in rows]
    if len(images) != 1 or game not in found:
        return None
    from nwo.games import ps2_game
    return images[0] if images[0] == Path(folder) or not ps2_game.discs(folder) else None


def _hook(name):
    def call(*args, **kwargs):
        from nwo.games.hig import hooks
        return getattr(hooks, name)(*args, **kwargs)
    call.__name__ = name
    return call


HOOKS = ('decode_model', 'material_textures', 'model_texture_list', 'material_rules', 'effect_preview', 'texture_header',
         'texture_paths', 'load_texture', 'export_textures', 'material_maps', 'animation_library')


def _level_hook(name):
    def call(*args, **kwargs):
        from nwo.games.hig import scene
        return getattr(scene, name)(*args, **kwargs)
    call.__name__ = name
    return call


def _record(game):
    holder = {}

    def open_source(folder, output, log):
        from nwo.games.hig.source import HigSource
        image = _image(game, Path(folder).expanduser().resolve())
        if image is None:
            raise ValueError(f'{folder} holds no single {TITLES[game]} disc image')
        return HigSource(image, output, log, cache_dir=holder['game'].cache_dir(), game_id=holder['game'].id)

    def list_models(folder, output, progress=None):
        source = open_source(folder, output, lambda *_a, **_k: None)
        try:
            return _hook('list_models')(source, progress)
        finally:
            source.close()

    # Models, textures, export and levels in the level viewer. The Model tab's lighting is a preview; the clips are not decoded.
    holder['game'] = Game(id=f'hig_{game}', title=TITLES[game], detect=lambda folder: _image(game, folder) is not None,
                          open_source=open_source, capabilities=frozenset({'models', 'textures', 'export', 'levels'}),
                          hooks=dict(list_models=list_models, **{name: _hook(name) for name in HOOKS},
                                     **{name: _level_hook(name) for name in ('level_paths', 'load_level')}),
                          display_tonemap='Khronos PBR Neutral')
    return holder['game']


GAME_SM_PS2, GAME_SM_PSP, GAME_SAC_PSP = (_record(game) for game in TITLES)
