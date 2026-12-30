"""Jak and Daxter and Jak II through a user's own OpenGOAL install: detection and registration.

The reader lives in ``nwo.games.jak``. It reads the game data folder of an install (``<install>/active/jak1/data`` or
``jak2``) in place and writes nothing there; the folder above it (``active/jak1``) and the install folder are taken as well, the
install folder for the first of the games in it. OpenGOAL itself extracts the game from the user's disc, so a disc image
is not read.
"""
from __future__ import annotations

from importlib import import_module
from pathlib import Path

from nwo.games.base import Game

TITLE, TITLE_2 = 'Jak and Daxter', 'Jak II'
# OpenGOAL's other games, which it installs the same way but this build cannot read yet.
OTHERS = {'jak3': 'Jak 3', 'jakx': 'Jak X'}


def _candidates(folder, game):
    folder = Path(folder).expanduser()
    return folder, folder / 'data', folder / 'active' / game / 'data'


def data_folder(folder, game='jak1') -> Path | None:
    """The data folder of ``game`` at or under a picked folder; None when it holds none."""
    return next((path for path in _candidates(folder, game) if (path / f'out/{game}/fr3/GAME.fr3').is_file()), None)


def problem(folder) -> str | None:
    """Why a folder that is recognisably OpenGOAL's cannot be opened; None for any other folder."""
    folder = Path(folder).expanduser()
    for game, title in OTHERS.items():
        if any((path / f'out/{game}/fr3/GAME.fr3').is_file()
               for path in (folder, folder / 'data', folder / 'active' / game / 'data')):
            return (f'{folder} holds {title} (OpenGOAL), which this build cannot read yet. Of the Jak games, '
                    f'{TITLE} and {TITLE_2} are supported.')
    for game in ('jak1', 'jak2'):
        if any((path / f'goal_src/{game}').is_dir() or (path / f'iso_data/{game}').is_dir() for path in _candidates(folder, game)) \
                or (folder / 'active' / game).is_dir():
            return (f'{folder} is an OpenGOAL folder without the game data of {TITLE} or {TITLE_2}. Install the game in OpenGOAL '
                    'first, then pick <install>/active/jak1/data or <install>/active/jak2/data.')
    return None


def _hook(name, module='hooks'):
    def call(*args, **kwargs):
        return getattr(import_module(f'nwo.games.jak.{module}'), name)(*args, **kwargs)
    call.__name__ = name
    return call


HOOKS = ('decode_model', 'material_textures', 'model_texture_list', 'material_rules', 'effect_preview', 'texture_header',
         'texture_paths', 'load_texture', 'export_textures', 'level_paths')
LEVEL_HOOKS = ('load_level',)


def _open(record):
    def open_source(folder, output, log):
        from nwo.games.jak.source import JakSource
        game = record()
        data = data_folder(folder, game.id)
        if data is None:
            raise ValueError(problem(folder) or f'{folder} holds no {game.title} game data')
        return JakSource(data, output, log, cache_dir=game.cache_dir(), game=game.id)
    return open_source


def _list(open_source):
    def list_models(folder, output, progress=None):
        source = open_source(folder, output, lambda *_a, **_k: None)
        try:
            return _hook('list_models')(source, progress)
        finally:
            source.close()
    return list_models


open_jak1, open_jak2 = _open(lambda: GAME), _open(lambda: GAME_2)
# Static models and textures. Skeletons and clips are read (``JakSource.rig``) but not shown; export is not there yet.
GAME = Game(id='jak1', title=TITLE, detect=lambda folder: data_folder(folder) is not None, open_source=open_jak1,
            capabilities=frozenset({'models', 'textures', 'levels'}),
            hooks=dict(list_models=_list(open_jak1), **{name: _hook(name) for name in HOOKS},
                       **{name: _hook(name, 'scene') for name in LEVEL_HOOKS}),
            display_tonemap='Khronos PBR Neutral', output_in_documents=True)
# Its levels are read (``fr3.py``), but their light is in other tables than Jak 1's, so the level viewer has none of them yet.
GAME_2 = Game(id='jak2', title=TITLE_2, detect=lambda folder: data_folder(folder, 'jak2') is not None, open_source=open_jak2,
              capabilities=frozenset({'models', 'textures'}),
              hooks=dict(list_models=_list(open_jak2), **{name: _hook(name) for name in HOOKS if name != 'level_paths'}),
              display_tonemap='Khronos PBR Neutral', output_in_documents=True)
