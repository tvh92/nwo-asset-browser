"""The PS3 Ratchet & Clank Future games (Insomniac's "Luna" engine): detection and registration.

The reader lives in ``nwo.games.luna`` (ported from ReLunacy, GPL-3.0; see docs/ps3.md). It reads an RPCS3 install
(``dev_hdd0/game/<title id>``) or a disc copy (``PS3_GAME``) in place. Tools of Destruction and Quest for Booty (the old
engine), A Crack in Time, All 4 One, Full Frontal Assault and Into the Nexus (the new engine) are supported.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from nwo.games.base import Game, GameUnavailable


@dataclass(frozen=True)
class Title:
    id: str
    title: str
    title_ids: frozenset
    needle: str             # a lower-case fragment of PARAM.SFO's TITLE
    levels: frozenset       # level folder names that identify the game without a PARAM.SFO
    classes: str            # class-name table in nwo/games/luna/data ('' for none: the new engine names its assets)
    new_engine: bool = False


TOD = Title('rcf_tod', 'Tools of Destruction',
            frozenset({'NPUA80965', 'NPEA00385', 'BCUS98127', 'BCES00052', 'BCJS30014', 'BCAS20023', 'BCKS10018'}),
            'tools of destruction', frozenset({'cobalia', 'kerchu city', 'metropolis', 'zordoom prison'}), 'tod.classes')
QFB = Title('rcf_qfb', 'Quest for Booty', frozenset({'NPUA80145', 'NPEA00088', 'NPJA00052', 'NPHA80034'}),
            'quest for booty', frozenset({'treasure_island', 'npc_island', 'viper_caverns'}), 'qfb.classes')
ACIT = Title('rcf_acit', 'A Crack in Time',
             frozenset({'NPUA80966', 'BCUS98124', 'BCES00511'}),
             'crack in time', frozenset({'axiom_city', 'zolar_forest', 'great_clock_a', 'krell_canyon'}), '', new_engine=True)
A4O = Title('rcf_a4o', 'All 4 One', frozenset({'NPUA80695', 'NPEA00356', 'BCUS98243', 'BCES01141'}), 'all 4 one',
            frozenset({'crumbler', 'luminopolis', 'terawatt', 'polar_sea'}), '', new_engine=True)
ITN = Title('rcf_itn', 'Into the Nexus', frozenset({'NPUA80908'}), 'into the nexus',
            frozenset({'haunted_city', 'prison_transport', 'vendra_homeworld', 'swamp_wasteland'}), '', new_engine=True)
FFA = Title('rcf_ffa', 'Full Frontal Assault', frozenset({'NPUA80642'}), 'full frontal assault',
            frozenset({'acid_refinery_pvp', 'jungle_ruins_pre', 'phoenix_ph1', 'plasma_harvester_pre'}), '', new_engine=True)
TITLES = (TOD, QFB, ACIT, A4O, FFA, ITN)
# Luna-engine games this build cannot read (none since Full Frontal Assault).
OTHER_LUNA_TITLES = {}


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


def matches(spec, folder) -> bool:
    """A PS3 title folder (or its USRDIR / a disc's PS3_GAME) holding ``spec``'s level archives."""
    title = _title(folder)
    if title is None:
        return False
    if title.title_id in spec.title_ids or spec.needle in title.title.lower():
        return True
    if title.title:
        return False
    # No PARAM.SFO: the game's own level names on an old-engine layout.
    return bool(spec.levels & set(title.levels)) and _old_engine(title) != spec.new_engine


def other_title(folder):
    """The name of a PS3 Luna-engine game this build cannot open yet, or None."""
    title = _title(folder)
    if title is None:
        return None
    for needle, name in OTHER_LUNA_TITLES.items():
        if needle.lower() in title.title.lower():
            return name
    return None


def _hook(name):
    def call(*args, **kwargs):
        from nwo.games.luna import hooks
        return getattr(hooks, name)(*args, **kwargs)
    call.__name__ = name
    return call


HOOKS = ('decode_model', 'material_textures', 'model_texture_list', 'material_rules', 'effect_preview', 'texture_header',
         'texture_paths', 'load_texture', 'export_textures', 'material_maps', 'animation_library',
         'blender_materials')


def _record(spec):
    holder = {}

    def open_source(folder, output, log):
        try:
            from nwo.games.luna.source import DATA, LunaSource
        except ModuleNotFoundError as error:
            if not (error.name or '').startswith('nwo.games.luna'):
                raise
            raise GameUnavailable('PS3 reader not installed') from error
        game = holder['game']
        return LunaSource(Path(folder).expanduser().resolve(), output, log, cache_dir=game.cache_dir(), game_id=game.id,
                          classes_file=DATA / spec.classes if spec.classes else None)

    def list_models(folder, output, progress=None):
        source = open_source(folder, output, lambda *_a, **_k: None)
        try:
            return _hook('list_models')(source, progress)
        finally:
            source.close()

    # Browse, the 3D model view with clip playback, the Textures tab and model export (with skeletons, skin weights and
    # clips). Materials are a labelled albedo + normal preview; additive clips, levels and the game's shaders are not
    # decoded yet.
    holder['game'] = Game(id=spec.id, title=spec.title, detect=lambda folder: matches(spec, folder),
                          open_source=open_source, capabilities=frozenset({'models', 'textures', 'export', 'animation'}),
                          hooks=dict(list_models=list_models, **{name: _hook(name) for name in HOOKS}),
                          display_tonemap='Khronos PBR Neutral')
    return holder['game']


GAME_TOD = _record(TOD)
GAME_QFB = _record(QFB)
GAME_ACIT = _record(ACIT)
GAME_A4O = _record(A4O)
GAME_ITN = _record(ITN)
GAME_FFA = _record(FFA)
GAME = GAME_TOD   # the first PS3 game; kept for callers that name one
