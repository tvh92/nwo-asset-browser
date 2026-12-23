"""The kinds the level viewer sorts a PS2 level's placed mobys into, each a zone of its own.

``data/<game>.kinds`` lists the classes that are characters or crates, with where that is known from. Every other class is part
of the level. The files on the discs make no such difference, so the rule is this browser's own:

- characters: Ratchet, Clank, the people and robots he meets, and whatever attacks him: enemies, their craft, guns and mines;
- crates: crates and what lies about to be picked up: bolts, ammo, nanotech, gadgets, weapons;
- hidden_at_start (Ratchet & Clank only, by ``hidden.py`` and not by class): what the game hides when the level starts and shows
  later, of whatever kind;
- mobys: the rest. Doors, machines, lamps, traffic, animals that only decorate, an arena's audience, empty turrets and vehicles,
  and every class that is not clear.
"""
from __future__ import annotations

import re

from nwo.games.ps2.source import DATA

MOBYS, CHARACTERS, CRATES = 'mobys', 'characters', 'crates'
HIDDEN = 'hidden_at_start'
OFF = (CHARACTERS, CRATES, HIDDEN)   # what a level opens without


def load(game):
    """{class number: CHARACTERS or CRATES} of a game."""
    text = (DATA / f'{game}.kinds').read_text(encoding='utf-8')
    return {int(number): kind for kind, number in re.findall(rf'^({CHARACTERS}|{CRATES})\.(\d+)=', text, re.MULTILINE)}


def zone(kind, mission):
    """The zone of a moby. A mission (-1: none) has a zone of its own for its parts of the level; the characters of all missions
    share one, and so do their crates."""
    if mission < 0:
        return kind
    return f'{MOBYS}_mission_{mission:02d}' if kind == MOBYS else f'{kind}_missions'


def starts_off(name):
    """Whether a zone of ``zone`` is switched off until it is asked for."""
    return name in OFF or name.split('_')[0] in OFF
