"""Ratchet & Clank Future: Tools of Destruction (PS3): detection and registration.

The reader lives in ``nwo.games.luna`` (ported from ReLunacy, GPL-3.0; see docs/ps3.md). It reads an RPCS3 install
(``dev_hdd0/game/<title id>``) or a disc copy (``PS3_GAME``) in place.
"""
from __future__ import annotations

from pathlib import Path

from nwo.games.base import Game, GameUnavailable

# Tools of Destruction's title IDs (PSN and disc releases).
TOD_TITLE_IDS = frozenset({'NPUA80965', 'NPEA00385', 'BCUS98127', 'BCES00052', 'BCJS30014', 'BCAS20023', 'BCKS10018'})
OTHER_LUNA_TITLES = {'Quest for Booty': 'Quest for Booty', 'Crack in Time': 'A Crack in Time',
                     'All 4 One': 'All 4 One', 'Full Frontal Assault': 'Full Frontal Assault',
                     'Into the Nexus': 'Into the Nexus'}


def _title(folder):
    from nwo.games.luna.layout import locate
    try:
        return locate(folder)
    except OSError:
        return None


def _old_engine(title):
    from nwo.games.luna.level import Level
    level = Level(title.usrdir, title.levels[0])
    try:
        return level.old_engine
    except (OSError, ValueError):
        return False
    finally:
        level.close()


def detect(folder) -> bool:
    """A PS3 title folder (or its USRDIR / a disc's PS3_GAME) holding Tools of Destruction's level archives."""
    title = _title(folder)
    if title is None:
        return False
    if title.title_id in TOD_TITLE_IDS or 'tools of destruction' in title.title.lower():
        return True
    if any(name.lower() in title.title.lower() for name in OTHER_LUNA_TITLES):
        return False
    return not title.title and _old_engine(title)   # no PARAM.SFO: an old-engine level layout


def other_title(folder):
    """The name of a PS3 Luna-engine game this build cannot open yet, or None."""
    title = _title(folder)
    if title is None:
        return None
    for needle, name in OTHER_LUNA_TITLES.items():
        if needle.lower() in title.title.lower():
            return name
    return None


def open_source(folder, output, log):
    try:
        from nwo.games.luna.source import LunaSource
    except ModuleNotFoundError as error:
        if not (error.name or '').startswith('nwo.games.luna'):
            raise
        raise GameUnavailable('PS3 reader not installed') from error
    return LunaSource(Path(folder).expanduser().resolve(), output, log, cache_dir=GAME.cache_dir(), game_id=GAME.id)


def _hook(name):
    def call(*args, **kwargs):
        from nwo.games.luna import hooks
        return getattr(hooks, name)(*args, **kwargs)
    call.__name__ = name
    return call


def list_models(folder, output, progress=None):
    source = open_source(folder, output, lambda *_a, **_k: None)
    try:
        return _hook('list_models')(source, progress)
    finally:
        source.close()


# Browse, the 3D model view with clip playback, the Textures tab and model export (with skeletons, skin weights and
# clips). Materials are a labelled albedo + normal preview; additive clips, levels and the game's shaders are not
# decoded yet.
GAME = Game(id='rcf_tod', title='Tools of Destruction', detect=detect, open_source=open_source,
            capabilities=frozenset({'models', 'textures', 'export', 'animation'}),
            hooks=dict(list_models=list_models,
                       **{name: _hook(name) for name in ('decode_model', 'material_textures', 'model_texture_list',
                                                         'material_rules', 'effect_preview', 'texture_header',
                                                         'texture_paths', 'load_texture', 'export_textures',
                                                         'material_maps', 'animation_library')}),
            display_tonemap='Khronos PBR Neutral')
