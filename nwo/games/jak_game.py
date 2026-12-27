"""Jak and Daxter through a user's own OpenGOAL install: detection and registration.

The reader lives in ``nwo.games.jak``. It reads the game data folder of an install (``<install>/active/jak1/data``) in place
and writes nothing there; the folder above it (``active/jak1``) and the install folder are taken as well. OpenGOAL itself
extracts the game from the user's disc, so a disc image is not read.
"""
from __future__ import annotations

from importlib import import_module
from pathlib import Path

from nwo.games.base import Game

TITLE = 'Jak and Daxter'
# OpenGOAL's other games, which it installs the same way but this build cannot read yet.
OTHERS = {'jak2': 'Jak II', 'jak3': 'Jak 3', 'jakx': 'Jak X'}


def _candidates(folder):
    folder = Path(folder).expanduser()
    return folder, folder / 'data', folder / 'active' / 'jak1' / 'data'


def data_folder(folder) -> Path | None:
    """Jak 1's game data folder at or under a picked folder; None when it holds none."""
    return next((path for path in _candidates(folder) if (path / 'out/jak1/fr3/GAME.fr3').is_file()), None)


def problem(folder) -> str | None:
    """Why a folder that is recognisably OpenGOAL's cannot be opened; None for any other folder."""
    folder = Path(folder).expanduser()
    for game, title in OTHERS.items():
        if any((path / f'out/{game}/fr3/GAME.fr3').is_file()
               for path in (folder, folder / 'data', folder / 'active' / game / 'data')):
            return (f'{folder} holds {title} (OpenGOAL), which this build cannot read yet. Of the Jak games, '
                    f'{TITLE} is supported.')
    if any((path / 'goal_src/jak1').is_dir() or (path / 'iso_data/jak1').is_dir() for path in _candidates(folder)) \
            or (folder / 'active' / 'jak1').is_dir():
        return (f'{folder} is an OpenGOAL folder without the game data of {TITLE}. Install the game in OpenGOAL first, '
                'then pick <install>/active/jak1/data.')
    return None


def _hook(name, module='hooks'):
    def call(*args, **kwargs):
        return getattr(import_module(f'nwo.games.jak.{module}'), name)(*args, **kwargs)
    call.__name__ = name
    return call


HOOKS = ('decode_model', 'material_textures', 'model_texture_list', 'material_rules', 'effect_preview', 'texture_header',
         'texture_paths', 'load_texture', 'export_textures', 'level_paths')
LEVEL_HOOKS = ('load_level',)


def open_source(folder, output, log):
    from nwo.games.jak.source import JakSource
    data = data_folder(folder)
    if data is None:
        raise ValueError(problem(folder) or f'{folder} holds no {TITLE} game data')
    return JakSource(data, output, log, cache_dir=GAME.cache_dir())


def list_models(folder, output, progress=None):
    source = open_source(folder, output, lambda *_a, **_k: None)
    try:
        return _hook('list_models')(source, progress)
    finally:
        source.close()


# Static models and textures. Skeletons and clips are read (``JakSource.rig``) but not shown; export is not there yet.
GAME = Game(id='jak1', title=TITLE, detect=lambda folder: data_folder(folder) is not None, open_source=open_source,
            capabilities=frozenset({'models', 'textures', 'levels'}),
            hooks=dict(list_models=list_models, **{name: _hook(name) for name in HOOKS},
                       **{name: _hook(name, 'scene') for name in LEVEL_HOOKS}),
            display_tonemap='Khronos PBR Neutral', output_in_documents=True)
