"""Supported games and the folder -> game detection (the game seam; see ``base.Game``)."""
from __future__ import annotations

from pathlib import Path

from nwo.games.base import APP_TITLE, CAPABILITIES, Game, GameUnavailable
from nwo.games import jak_game
from nwo.games.hig_game import GAME_SAC_PS2 as SAC_PS2, GAME_SAC_PSP as SAC_PSP, GAME_SM_PS2 as SM_PS2, GAME_SM_PSP as SM_PSP
from nwo.games.jak_game import GAME as JAK1, GAME_2 as JAK2
from nwo.games.luna_game import (GAME_A4O as RCF_A4O, GAME_ACIT as RCF_ACIT, GAME_FFA as RCF_FFA, GAME_ITN as RCF_ITN,
                                 GAME_QFB as RCF_QFB, GAME_TOD as RCF_TOD)
from nwo.games.ps2_game import GAME_RAC1 as RAC1, GAME_RAC2 as RAC2, GAME_RAC3 as RAC3, GAME_RAC4 as RAC4
from nwo.games.rc2016 import GAME as RC2016
from nwo.games.rcra_game import GAME as RCRA

__all__ = ['APP_TITLE', 'CAPABILITIES', 'GAMES', 'Game', 'GameUnavailable', 'JAK1', 'JAK2', 'RAC1', 'RAC2', 'RAC3', 'RAC4',
           'RC2016', 'RCF_A4O', 'RCF_ACIT', 'RCF_FFA', 'RCF_ITN', 'RCF_QFB', 'RCF_TOD', 'RCRA', 'SAC_PS2', 'SAC_PSP', 'SM_PS2', 'SM_PSP',
           'SOURCE_PICKER_TITLE', 'by_id', 'detect', 'open_source']

GAMES = (RC2016, RCRA, RCF_TOD, RCF_QFB, RCF_ACIT, RCF_A4O, RCF_FFA, RCF_ITN, RAC1, RAC2, RAC3, RAC4, SM_PS2, SM_PSP, SAC_PSP,
         SAC_PS2, JAK1, JAK2)
# Detection order: the checks that read a few files first; R&C 2016's walk for its archive root last.
_DETECT_ORDER = (RCRA, JAK1, JAK2, RCF_TOD, RCF_QFB, RCF_ACIT, RCF_A4O, RCF_FFA, RCF_ITN, RAC1, RAC2, RAC3, RAC4, SM_PS2, SM_PSP,
                 SAC_PSP, SAC_PS2, RC2016)
SOURCE_PICKER_TITLE = ('Choose a game folder (R&C 2016 extracted archive, Rift Apart install, PS3 title folder, PS2/PSP disc image '
                       'folder or OpenGOAL data folder)')


def by_id(game_id: str) -> Game:
    for game in GAMES:
        if game.id == game_id:
            return game
    raise KeyError(game_id)


def detect(folder) -> Game:
    """The game a picked folder holds; ValueError naming the supported games when none matches."""
    for game in _DETECT_ORDER:
        if game.detect(folder):
            return game
    from nwo.games.luna_game import other_title
    other = other_title(folder)
    if other:
        raise ValueError(f'{folder} holds {other} (PS3), which this build cannot read yet. Of the PS3 games, '
                         'Tools of Destruction, Quest for Booty, A Crack in Time, All 4 One, Full Frontal Assault and '
                         'Into the Nexus are supported.')
    opengoal = jak_game.problem(folder)
    if opengoal:
        raise ValueError(opengoal)
    from nwo.games.ps2_game import several
    images = several(folder)
    if images:
        raise ValueError(f'{folder} holds more than one disc image ({", ".join(images)}). Pick one of them with '
                         'Disc image…')
    names = ' or '.join(game.title for game in GAMES)
    raise ValueError(f'{folder} is not a supported game folder. Pick the folder of {names}: the extracted '
                     'R&C 2016 PS4 archive (the CUSA folder), the Rift Apart install (the folder with toc, dag and d), '
                     'the PS3 title folder (an RPCS3 dev_hdd0/game/<title id> folder, or a disc copy\'s PS3_GAME), a PS2 or '
                     'PSP disc image (.iso), or for Jak and Daxter or Jak II the data folder of its OpenGOAL '
                     'install (<install>/active/jak1/data or jak2/data).')


def open_source(folder, output, log):
    """(game, source) for a game folder. A relative ``output`` is a folder under the game's cache_dir()."""
    game = detect(folder)
    output = Path(output)
    if not output.is_absolute():
        output = game.cache_dir() / output
    return game, game.open_source(folder, output, log)
