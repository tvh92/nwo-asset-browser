"""What each type of actor in Jak and Daxter looks like while it waits: its model, the clip it plays, its size and where it is turned to.

Read from the GOAL source of the install when a level is opened (goal_src/jak1: the ``deftype``, ``defskelgroup``, ``init-from-entity!`` and
``defstate`` forms of engine/common-obs and levels; ISC, Copyright (c) 2020-2026 OpenGOAL Team). An actor's setup names a skeleton group and the
state it goes to; that state's code names the clip and says whether it runs. Nothing of those files is kept here.

The tables below are hand translations of setups that decide by more than that: by the actor's own settings, its level or chance. It is
always the start of the game, as for the particles (``parts.py``): who is not there yet is left out.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np

from nwo.games.jak.goal import METRE, fields, parse

NOTHING = re.compile(r'part$|cam$|^camera|-water$|-lava$|^mud$|^water-|^dark-eco-pool$|^eco$|^ecovent$|^vent|^sequence|controller$|^target-start$|-master$')
PEOPLE = frozenset({'process-taskable'})
CREATURES = frozenset({'yakow', 'flutflut', 'seagullflock', 'pelican', 'villa-starfish', 'sunkenfisha', 'muse', 'evilplant'})
ENEMIES = frozenset({
    'nav-enemy', 'bully', 'driller-lurker', 'flying-lurker', 'gnawer', 'junglesnake', 'lurkerworm', 'mother-spider', 'plunger-lurker', 'puffer',
    'quicksandlurker', 'swamp-bat', 'yeti', 'balloonlurker', 'plant-boss', 'ogreboss', 'ogreboss-village2', 'robotboss', 'citb-robotboss',
    'robber', 'spider-egg', 'ram'})
# Who is not there, or not to be seen, when the game starts or as long as nobody comes near.
HIDDEN = {
    'assistant-bluehut': 'comes later in the story', 'assistant-firecanyon': 'comes later in the story', 'assistant-lavatube-end': 'comes later in the story',
    'assistant-lavatube-start': 'comes later in the story', 'assistant-villagec': 'comes later in the story', 'bird-lady-beach': 'comes later in the story',
    'evilbro': 'is in a film', 'evilsis': 'is in a film', 'flutflut-bluehut': 'comes later in the story', 'sage-finalboss': 'comes later in the story',
    'ice-cube': 'forms when Jak is near', 'junglesnake': 'hides until Jak is near', 'lurkerworm': 'hides until Jak is near',
    'mother-spider': 'hides until Jak is near', 'quicksandlurker': 'hides until Jak is near', 'sharkey': 'hides until someone swims',
    'yeti': 'rises when Jak is near', 'exit-chamber-dummy': 'comes later in the story', 'seagullflock': 'flies about', 'swamp-bat': 'flies about',
    'pelican': 'flies about', 'villa-starfish': 'makes starfish', 'peeper': 'hides until Jak is near', 'med-res-level': 'is a level seen from afar',
    'swingpole': 'has no model', 'launcher': 'has no model', 'plat-eco-finalboss': 'comes later in the story', 'ecoclaw': 'comes later in the story',
    'silodoor': 'comes later in the story', 'warpgate': 'has no model of its own', 'swamp-rat-nest': 'has no model of its own',
    'power-left': 'comes later in the story', 'power-right': 'comes later in the story'}
HIDDEN.update({kind: 'has no model of its own' for kind in (
    'boat-fuelcell', 'cave-trap', 'caveflamepots', 'citb-chains', 'citb-drop-plat', 'gorge-start', 'lavaspoutdrip', 'reflector-end', 'reflector-origin',
    'slide-control', 'snow-ball', 'spider-vent', 'sunken-pipegame', 'wheel')})
CRATES = {'crate': None, 'barrel': "'barrel", 'swamp-barrel': "'barrel", 'bucket': "'bucket", 'pickup-spawner': None}
BRIDGES = 'ropebridge-32', 'ropebridge-36', 'ropebridge-52', 'ropebridge-70', 'snow-bridge-36', 'vil3-bridge-36'      # in the order of their tunings
BUZZER = 8                   # of a pickup-type
BY_LEVEL = {'plat': {'jungleb': '*plat-jungleb-sg*', 'sunken': '*plat-sunken-sg*', 'sunkenb': '*plat-sunken-sg*', None: '*plat-sg*'},
            'launcherdoor': {'maincave': '*launcherdoor-maincave-sg*', None: '*launcherdoor-sg*'},
            'cavespatula': {'darkcave': '*cavespatula-darkcave-sg*', None: '*cavespatula-sg*'}}
ANY_OF = {'sunkenfisha': ('*sunkenfisha-red-yellow-sg*', '*sunkenfisha-yellow-blue-sg*', '*sunkenfisha-yellow-eye-sg*')}
# What stands in the first frame of its clip until something happens, though its code plays one.
WAITING = frozenset({'swampgate', 'swamp-spike', 'blue-eco-charger', 'jungle-elevator', 'sunken-elevator', 'mayorgears', 'pistons', 'happy-plant'})
# (what its light is multiplied with, what is added), of ``draw color-mult`` and ``color-emissive``.
GLOWS = {'*crate-darkeco-sg*': (0.8, 0.2), '*fuel-cell-sg*': (0.5, 0.5)}


@dataclass(frozen=True)
class Look:
    """The model of a type of actor. ``clip`` is a name, a place in the art group, or None for the skeleton's first one."""
    group: str               # the art group's file, without ``-ag``
    model: str               # the finest level of detail
    clip: str | int | None
    runs: bool               # whether the clip plays; else its first frame stands
    glow: tuple = (1.0, 0.0)


def walk(form):
    """Every list in a form, itself first."""
    if isinstance(form, list):
        yield form
        for part in form:
            yield from walk(part)


def _clip(name):
    if name is None or name == '-1':
        return None
    return int(name) if re.fullmatch(r'\d+', name) else name.removesuffix('-ja')


class Catalogue:
    """The types of a ``goal_src/jak1`` folder."""

    def __init__(self, folder):
        self.parents, self.methods, self.states, self.groups, self.functions, self.records, self._looks, self._ropes = {}, {}, {}, {}, {}, {}, {}, {}
        folder = Path(folder)
        for path in sorted([*(folder / 'levels').rglob('*.gc'), *(folder / 'engine').rglob('*.gc')]):
            for form in parse(path.read_text(encoding='utf-8')):
                if not isinstance(form, list) or len(form) < 3:
                    continue
                head, name = form[0], form[1] if isinstance(form[1], str) else None
                if head == 'deftype':
                    self.parents[name] = form[2][0] if form[2] else None
                elif head == 'defskelgroup':
                    self.groups[name] = form
                elif head == 'defmethod' and isinstance(form[2], list) and form[2] and isinstance(form[2][0], list):
                    self.methods[name, form[2][0][1]] = form
                elif head == 'defstate' and form[2]:
                    self.states[name, form[2][0]] = form
                elif head in ('defbehavior', 'defun'):
                    self.functions[name] = form
                elif head == 'define' and 'ropebridge' in name:
                    self._ropes[name] = form[2]
                elif head == 'define' and isinstance(form[2], list) and any(isinstance(part, str) and part.endswith('-info') for part in form[2][:3]):
                    self.records[name] = form[2]

    def chain(self, kind):
        """A type and those it derives from, the nearest first."""
        out = []
        while kind in self.parents and kind not in out:
            out.append(kind)
            kind = self.parents[kind]
        return out

    def is_a(self, kind, kinds):
        return not kinds.isdisjoint(self.chain(kind))

    def _find(self, table, name, kind):
        return next((table[name, one] for one in self.chain(kind) if (name, one) in table), None)

    def setup(self, kind):
        """The methods and functions that run when an actor of a type is made."""
        todo, seen = ['init-from-entity!'], set()
        while todo:
            name = todo.pop(0)
            if name in seen:
                continue
            seen.add(name)
            form = self._find(self.methods, name, kind) or self.functions.get(name)
            if form is None:
                continue
            yield form
            for call in walk(form[3:]):
                if call and isinstance(call[0], str) and (call[0] in self.functions and 'init' in call[0] or len(call) > 1 and call[1] == 'this'):
                    todo.append(call[0])

    def skeletons(self, kind):
        """The skeleton groups that a type's setup names."""
        return list(dict.fromkeys(part for form in self.setup(kind) for call in walk(form[3:]) for part in call
                                  if isinstance(part, str) and part in self.groups))

    def first_state(self, kind):
        """The state that a type's setup goes to, as far as it is written there: the last one that is no error and no end."""
        found = None
        for form in self.setup(kind):
            for call in walk(form[3:]):
                if call and call[0] in ('go', 'go-virtual') and len(call) > 1:
                    name = call[1][2] if isinstance(call[1], list) and len(call[1]) > 2 else call[1]
                    if isinstance(name, str) and not re.search('error|die|dead|broken|gone|hidden|fuel-cell$|give-cell', name) \
                            and self._find(self.states, name, kind):
                        found = name
        return found

    def acts(self, kind, state=None):
        """(the clip that a state plays, or None where it names none; whether it runs)."""
        form = self._find(self.states, state or self.first_state(kind) or '', kind)
        if form is None:
            return None, False
        parts = {form[i]: form[i + 1] for i in range(3, len(form) - 1) if form[i] in (':code', ':trans', ':enter')}
        code = parts.get(':code')
        rows = [call for part in (code, parts.get(':trans')) if isinstance(part, list) for call in walk(part)
                if call and call[0] in ('ja', 'ja-no-eval') and ':chan' not in call]
        clip = next((call[call.index(':group!') + 1] for call in rows if ':group!' in call), None)
        runs = any(':num!' in call and isinstance(step := call[call.index(':num!') + 1], list) and step[0] in ('loop!', 'seek!')
                   and (len(step) < 2 or step[1] == 'max' or step[0] == 'loop!') for call in rows)
        return clip if isinstance(clip, str) else None, runs

    def look(self, name, clip=None, runs=True):
        """The ``Look`` of a skeleton group."""
        form = self.groups[name]
        return Look(form[2].lower(), form[5][0][0].removesuffix('-mg'), _clip(clip) if clip is not None else _clip(form[4]), runs, GLOWS.get(name, (1.0, 0.0)))

    def looks(self, kind, level, lump):
        """The ``Look``s that an actor may have, by its type, its level's name and its settings; () for one that shows nothing. An actor
        with several has one by chance."""
        if NOTHING.search(kind) or kind in HIDDEN:
            return ()
        if kind in CRATES:
            return (self.look(self.crate(kind, lump), runs=False),)
        if kind == 'ropebridge':
            return (self.look(self._bridge(str(lump.get('art-name', 'ropebridge-32')).strip('\'"'))),)
        if kind not in self.parents:
            raise KeyError(f'the source has no type {kind}')
        key = kind, level if kind in BY_LEVEL else None
        if key not in self._looks:
            self._looks[key] = self._read(kind, level)
        return self._looks[key]

    def _read(self, kind, level):
        names = ANY_OF.get(kind)
        if names is None and kind in BY_LEVEL:
            names = BY_LEVEL[kind].get(level, BY_LEVEL[kind][None]),
        if names is None and self.is_a(kind, frozenset({'plat'})):
            skeleton = self._find(self.methods, 'get-unlit-skel', kind)
            names = [part for call in walk(skeleton) for part in call if isinstance(part, str) and part in self.groups][:1]
        names = names or self.skeletons(kind)[:1]
        if not names:
            raise KeyError(f'{kind} names no skeleton')
        state = 'idle' if self.is_a(kind, PEOPLE) else 'nav-enemy-idle' if self.is_a(kind, frozenset({'nav-enemy'})) else None
        clip, runs = self.acts(kind, state)
        return tuple(self.look(name, clip, kind not in WAITING and (runs or clip is None and self.is_a(kind, PEOPLE))) for name in names)

    def crate(self, kind, lump):
        """``params-init`` and ``art-init`` of a crate: iron ones are those with a scout fly."""
        look = CRATES[kind] or lump.get('crate-type', "'wood")
        fly = (lump.get('eco-info') or (0,))[0] == BUZZER
        if look in ("'wood", "'iron"):
            look = "'iron" if fly else "'wood"
        return f'*crate-{look[1:]}-sg*'

    def bridges(self):
        """{art group: (points (n, 2) of (height, distance), the length of a board, that of the bridge)} of the rope bridges at rest, metres."""
        out = {}
        rows = [fields(row) for row in walk(self._ropes.get('*ropebridge-tunings*', [])) if 'ropebridge-tuning' in row and ':rest-state' in row]
        for name, row in zip(BRIDGES, rows):
            state = self._ropes[row['rest-state']]
            points = [(float(found.get('x', 0)), float(found.get('y', 0))) for found in (fields(form) for form in state if isinstance(form, list))]
            out[name] = np.array(points) / METRE, float(row['normal-board-len']) / METRE, float(row['bridge-end-to-end-len']) / METRE
        return out

    def _bridge(self, name):
        found = next((group for group, form in self.groups.items() if form[2] == name or group.strip('*') == f'{name}-sg'), None)
        if found is None:
            raise KeyError(f'the source has no bridge {name}')
        return found

    def zone(self, kind):
        """What an actor is: 'enemies', 'characters' or 'objects'."""
        if self.is_a(kind, PEOPLE | CREATURES):
            return 'characters'
        return 'enemies' if self.is_a(kind, ENEMIES) else 'objects'


def number(value, default=0.0):
    """A setting that the level's file holds alone or in a list."""
    value = value[0] if isinstance(value, list) and value else value
    return float(value) if isinstance(value, (int, float)) else default


def metres(value, default=0.0):
    return number(value, default * METRE) / METRE
