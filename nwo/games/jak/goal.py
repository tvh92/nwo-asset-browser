"""Tables in OpenGOAL's GOAL source (``goal_src/jak1``), read from the user's install when a level is opened: the time of day.

Follows goal_src/jak1/engine/gfx/mood/mood-tables.gc (the tables), mood.gc (``update-mood-palette``, ``update-mood-fog``,
``update-mood-quick`` and each level's function) and engine/level/level-info.gc (ISC, Copyright (c) 2020-2026 OpenGOAL Team). The
tables are game data: nothing of them is kept here.

A level has eight snapshots of its light. A table says for every hour which two are mixed, and how far at its start and end.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

METRE = 4096.0
SNAPSHOTS = 8
NOON = 12.0
_TOKEN = re.compile(r'"(?:[^"\\]|\\.)*"|;[^\n]*|#\|.*?\|#|[()\']|[^\s()\'";]+', re.S)
# The levels whose function does not ask for the hour: (the snapshot of the palettes, that of the fog). The final boss's is the one
# before its film; the lamps, lava and fades that a function adds while the level runs are not in it.
FIXED = {'update-mood-finalboss': (5, 3), **{f'update-mood-{name}': (0, 0) for name in (
    'jungleb', 'maincave', 'darkcave', 'robocave', 'lavatube', 'citadel')}}


def parse(text):
    """The forms of a source text as nested lists of strings; quote marks are left out."""
    stack = [[]]
    for token in _TOKEN.findall(text):
        if token[0] == ';' or token.startswith('#|') or token == "'":
            continue
        if token == '(':
            stack.append([])
        elif token == ')':
            if len(stack) < 2:
                raise ValueError('a bracket too many in the GOAL source')
            form = stack.pop()
            stack[-1].append(form)
        else:
            stack[-1].append(token)
    if len(stack) != 1:
        raise ValueError('the GOAL source ends inside a form')
    return stack[0]


def fields(form):
    """{name: value} of the ``:name value`` pairs of a ``(new 'static 'type ...)`` form."""
    return {name[1:]: value for name, value in zip(form, form[1:]) if isinstance(name, str) and name[0] == ':'}


def _records(form):
    """The fields of the records in the inline array that a table's only field holds."""
    (array,) = fields(form).values()
    return [fields(record) for record in array if isinstance(record, list)]


def _vector(form):
    found = fields(form) if form else {}
    return tuple(float(found.get(axis, 0)) for axis in 'xyzw')


@dataclass(frozen=True)
class Light:
    """A level's light at one time of day."""
    weights: tuple        # how much each of the eight palettes counts
    fog: dict | None      # the level viewer's fog (nwo.levels.vertex_lit)
    sky: bool             # the game draws a sky there


def mix(hours, time):
    """{snapshot: share} at ``time`` in hours, from a table's 24 records."""
    row, part = hours[int(time) % 24], time % 1
    first, second = int(row.get('snapshot1', 0)), int(row.get('snapshot2', 0))
    share = float(row.get('morph-start', 0)) * (1 - part) + float(row.get('morph-end', 0)) * part
    return {first: 1.0} if first == second else {first: 1 - share, second: share}


def _fog(table, shares):
    rows = [(_vector(table[i].get('fog-color')), _vector(table[i].get('fog-dists')), share) for i, share in shares.items()]
    colour, dists = ([sum(row[kind][i] * row[2] for row in rows) for i in range(4)] for kind in (0, 1))
    if dists[1] <= dists[0]:
        return None
    # Distances in game units, then the share of the picture that is left at each, of 255.
    return dict(colour=tuple(c / 255 for c in colour[:3]), near=dists[0] / METRE, far=dists[1] / METRE, near_keep=dists[2] / 255,
                far_keep=dists[3] / 255)


class Moods:
    """The moods of the levels, from the ``goal_src/jak1`` folder of an install."""

    def __init__(self, folder):
        engine = Path(folder) / 'engine'
        self.tables, self.moods, self.levels = {}, {}, {}
        for form in parse((engine / 'gfx/mood/mood-tables.gc').read_text(encoding='utf-8')):
            if form[0] == 'define' and form[2][:1] == ['new']:
                self.tables[form[1]] = form[2]
            elif form[0] == 'set!' and form[1][0] == '->' and len(form[1]) == 3 and isinstance(form[2], str):
                self.moods.setdefault(form[1][1], {})[form[1][2]] = form[2]
        for form in parse((engine / 'level/level-info.gc').read_text(encoding='utf-8')):
            if form[0] == 'define' and isinstance(form[2], list) and 'level-load-info' in form[2]:
                found = fields(form[2])
                self.levels[found['name']] = found

    def light(self, level, time=NOON):
        """The ``Light`` of a level by its name; KeyError when the source does not know it."""
        info = self.levels[level]
        mood = self.moods[info['mood']]
        fixed = FIXED.get(info['mood-func'])
        if fixed:
            palettes, fogs = ({number: 1.0} for number in fixed)
        else:
            palettes, fogs = (mix(_records(self.tables[mood[name]]), time) for name in ('palette-interp', 'fog-interp'))
        return Light(tuple(palettes.get(i, 0.0) for i in range(SNAPSHOTS)), _fog(_records(self.tables[mood['mood-fog-table']]), fogs),
                     info.get('sky') == '#t')
