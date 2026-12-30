"""Tables in OpenGOAL's GOAL source (``goal_src/jak1``), read from the user's install when a level is opened: the time of day.

Follows goal_src/jak1/engine/gfx/mood/mood-tables.gc (the tables and the ``light-kit`` functions), mood.gc (``update-mood-palette``, ``update-mood-fog``,
``update-mood-sky-texture``, ``update-mood-quick`` and each level's function), engine/gfx/sky/sky.gc (the sun's place) and
engine/level/level-info.gc (ISC, Copyright (c) 2020-2026 OpenGOAL Team). The
tables are game data: nothing of them is kept here.

A level has eight snapshots of its light. A table says for every hour which two are mixed, and how far at its start and end.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from pathlib import Path
import re

METRE = 4096.0
SNAPSHOTS = 8
NOON = 12.0
_TOKEN = re.compile(r'"(?:[^"\\]|\\.)*"|;[^\n]*|#\|.*?\|#|[()\']|[^\s()\'";]+', re.S)
# The levels whose function does not ask for the hour: (the snapshot of the palettes, that of the fog, the sky and the sun). The final boss's is the one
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
    sky_weights: tuple = (1.0,) + (0.0,) * 7   # how much each of the eight sky textures counts
    below: tuple = (0.0, 0.0, 0.0)             # the sky's colour under the horizon
    ambient: tuple = (1.0, 1.0, 1.0)           # the light on characters and the sea ...
    lights: tuple = ()                         # ... and its directions: ((x, y, z) towards it, (r, g, b))
    shine: tuple = (0.0, 0.0, 0.0)             # the colour of environment maps, 1 a whole
    sun: tuple | None = None                   # ((x, y, z) from the camera in metres, (r, g, b), alpha), None without one
    ocean: str | None = None                   # the name of its sea's map (nwo.games.jak.ocean)
    motes: tuple = (1.0, 1.0, 1.0)             # what the particles that take the mood's colour are multiplied with (prt-color)
    mood: str | None = None                    # the function that sets it (nwo.games.jak.live_light)


def _settings(form, names, found):
    """Collect in ``found`` what a function sets in the parts of its first argument: {(part, part, ...): value}, or the values after the call's
    first argument for ``update-light-kit``, whose key has its name in front. ``names``: {local name: its parts}."""
    if not isinstance(form, list) or not form:
        return

    def parts(path):
        return (*names[path[1]], *path[2:]) if isinstance(path, list) and path[:1] == ['->'] and path[1] in names else None
    head = form[0]
    if head == 'let':
        inner = {row[0]: parts(row[1]) for row in form[1]}
        names = {**names, **{name: value for name, value in inner.items() if value}}
        for part in form[2:]:
            _settings(part, names, found)
    elif head == 'set!' and parts(form[1]) and isinstance(form[2], str):
        found[parts(form[1])] = form[2]
    elif head == 'set-vector!' and parts(form[1]):
        found.update({(*parts(form[1]), axis): value for axis, value in zip('xyzw', form[2:])})
    elif head == 'update-light-kit' and form[1] in names:
        found[(head, *names[form[1]])] = form[3]
    elif isinstance(head, list) or head not in ('set!', 'set-vector!', 'update-light-kit'):
        for part in form:
            _settings(part, names, found)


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


def _lerp(a, b, t):
    return tuple(x + (y - x) * t for x, y in zip(a, b))


def _blend(rows):
    """The mix of [(vector, share)]."""
    return tuple(sum(vector[i] * share for vector, share in rows) for i in range(3))


class Moods:
    """The moods of the levels, from the ``goal_src/jak1`` folder of an install."""

    def __init__(self, folder):
        engine = Path(folder) / 'engine'
        self.folder, self.tables, self.moods, self.levels, self.orbit, computed = Path(folder), {}, {}, {}, None, []
        self.kits = {}     # {mood: the function that sets its groups of lights}
        functions = {}
        for form in parse((engine / 'gfx/mood/mood-tables.gc').read_text(encoding='utf-8')):
            if form[0] == 'define' and form[2][:1] == ['new']:
                self.tables[form[1]] = form[2]
            elif form[0] == 'set!' and form[1][0] == '->' and len(form[1]) == 3 and isinstance(form[2], str):
                self.moods.setdefault(form[1][1], {})[form[1][2]] = form[2]
            elif form[0] == 'defun':
                functions[form[1]] = form
            elif len(form) == 2 and form[0] in functions and form[0].endswith('light-kit'):
                self.kits[form[1]] = functions[form[0]]
            elif form[0] in ('update-mood-erase-color', 'update-mood-erase-color2', 'vector4-lerp!'):
                computed.append(form)
        for form in parse((engine / 'level/level-info.gc').read_text(encoding='utf-8')):
            if form[0] == 'define' and isinstance(form[2], list) and 'level-load-info' in form[2]:
                found = fields(form[2])
                self.levels[found['name']] = found

        self._below = {}   # {(fog table, snapshot): colour} of those that the source computes
        try:
            self._compute(computed)
        except (KeyError, IndexError, ValueError, OSError):
            pass           # black under the horizon, which the sea or the ground hides nearly everywhere
        try:
            for form in parse((engine / 'gfx/sky/sky.gc').read_text(encoding='utf-8')):
                if form[:3] == ['sky-set-orbit', '*sky-parms*', '0']:
                    self.orbit = tuple(float(value) for value in form[3:7])   # its noon, tilt and rise in degrees, distance
        except (OSError, ValueError):
            pass           # no sun

    def _below_horizon(self, table, snapshot):
        found = self._below.get((table, snapshot))
        return found or _vector(_records(self.tables[table])[snapshot].get('erase-color'))[:3]

    def _compute(self, forms):
        """The colours under the horizon that mood-tables.gc computes: ``update-mood-erase-color`` and what follows it."""
        if not forms:
            return
        far = next(_vector(fields(form[2])['far-color']) for form in parse((self.folder / 'engine/gfx/ocean/ocean-tables.gc').read_text(
            encoding='utf-8')) if form[:2] == ['define', '*ocean-map-village2*'])[:3]

        def lit(reference):
            row = _records(self.tables[reference[1]])[int(reference[3])]
            ambient, light, up = _vector(row.get('amb-color')), _vector(row.get('lgt-color')), _vector(row.get('direction'))[1]
            return tuple(2 * far[i] * (ambient[i] + light[i] * up) for i in range(3))
        for form in forms:
            target = form[1][1], int(form[1][3])
            if form[0] == 'vector4-lerp!':
                a, b = (self._below_horizon(reference[1], int(reference[3])) for reference in form[2:4])
                self._below[target] = _lerp(a, b, float(form[4]))
                continue
            colour = lit(form[2]) if len(form) == 3 else _lerp(lit(form[2]), lit(form[3]), 0.5)
            fog = _records(self.tables[target[0]])[target[1]]
            self._below[target] = _lerp(colour, _vector(fog.get('fog-color')), (255 - _vector(fog.get('fog-dists'))[3]) / 255)

    def _sun(self, info, time, colour):
        """The sun as ``sky-make-sun-data`` places it and time-of-day.gc shows it."""
        fade = float(info.get('sun-fade', 0))
        if not self.orbit or not fade or not 6.25 <= time < 18.75:
            return None
        noon, tilt, rise, far = self.orbit
        angle, tilt, rise = math.radians((time - noon) * 15), math.radians(tilt), math.radians(rise)
        side, up = math.sin(angle) * far, math.cos(angle) * far
        lean = up * math.sin(tilt)
        return ((-(lean * math.cos(rise) - side * math.sin(rise)), up * math.cos(tilt), -(side * math.cos(rise) + lean * math.sin(rise))),
                tuple(value / 128 for value in colour), fade)

    def group(self, level, number, light):
        """The ``Light`` of what an entity's ``light-index`` puts in another of the level's groups of lights: its own directions, and a share
        of the level's ambient light. KeyError for a group that is not set by plain numbers."""
        info, found = self.levels[level], {}
        _settings(self.kits[info['mood']], {'arg0': ()}, found)
        name = info['mood-func']
        for form in parse((self.folder / 'engine/gfx/mood/mood.gc').read_text(encoding='utf-8')):
            if form[:2] == ['defun', name]:
                _settings(form, {'arg0': ()}, found)
        group = 'light-group', str(number)

        def vector(*path):
            return tuple(float(found[(*group, *path, axis)]) for axis in 'xyz')
        lights = []
        for part in ('dir0', 'dir1', 'dir2'):
            level_of = float(found[(*group, part, 'levels', 'x')])
            lights.append((vector(part, 'direction'), tuple(value * level_of for value in vector(part, 'color'))))
        share = float(found[('update-light-kit', *group)])
        return replace(light, ambient=tuple(value * share for value in light.ambient), lights=tuple(lights))

    def light(self, level, time=NOON):
        """The ``Light`` of a level by its name; KeyError when the source does not know it."""
        info = self.levels[level]
        mood = self.moods[info['mood']]
        fixed = FIXED.get(info['mood-func'])
        if fixed:
            palettes, fogs = ({number: 1.0} for number in fixed)
            skies = fogs
        else:
            palettes, fogs, skies = (mix(_records(self.tables[mood[name]]), time) if name in mood else {0: 1.0}
                                     for name in ('palette-interp', 'fog-interp', 'sky-texture-interp'))

        def rows(name, field, shares):
            table = _records(self.tables[mood[name]]) if name in mood else [{}] * SNAPSHOTS
            return [(_vector(table[i].get(field)), share) for i, share in shares.items()]
        lights = tuple((direction[:3], tuple(value * share for value in colour[:3])) for (direction, share), (colour, _share)
                       in zip(rows('mood-lights-table', 'direction', palettes), rows('mood-lights-table', 'lgt-color', palettes)))
        ambient = _blend(rows('mood-lights-table', 'amb-color', palettes))
        motes = _blend(rows('mood-lights-table', 'prt-color', palettes))
        if not any(motes):      # ``update-mood-prt-color``
            motes = tuple(0.75 * value + 0.25 * more for value, more in zip(ambient, _blend(rows('mood-lights-table', 'lgt-color', palettes))))
        ocean = info.get('ocean')
        return Light(tuple(palettes.get(i, 0.0) for i in range(SNAPSHOTS)), _fog(_records(self.tables[mood['mood-fog-table']]), fogs),
                     info.get('sky') == '#t', tuple(skies.get(i, 0.0) for i in range(SNAPSHOTS)),
                     tuple(value / 255 for value in _blend([(self._below_horizon(mood['mood-fog-table'], i), share) for i, share in fogs.items()])),
                     ambient, lights,
                     tuple(value / 255 for value in _blend(rows('mood-sun-table', 'env-color', skies))),
                     self._sun(info, time, _blend(rows('mood-sun-table', 'sun-color', skies))),
                     ocean if isinstance(ocean, str) and ocean.startswith('*') else None, motes, info['mood-func'])
