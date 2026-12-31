"""The particles of Jak and Daxter: the game's particle system, and the sparks over its dark eco and electrified water.

Follows goal_src/jak1/engine/gfx/sprite/sparticle/sparticle-h.gc, sparticle-launcher-h.gc, sparticle-launcher.gc and sparticle.gc, the console
programs beside them (game/mips2c/jak1_functions/sparticle.cpp and sparticle_launcher.cpp: ``sp_launch_particles_var``, ``sp_process_block_2d``
and ``sp_process_block_3d``), the turns in engine/math/matrix.gc and quaternion.gc, and what launches the sparks of pools in
engine/common-obs/dark-eco-pool.gc, generic-obs.gc (``part-tracker``) and levels/sunken/sunken-water.gc (ISC, Copyright (c) 2020-2026
OpenGOAL Team). The tables of the particles are game data, read from the install when a level is opened.

A table that asks for what is not here is refused with its reason. The game draws lots; so does this, from a seed, so the particles are of
the same kind as in the game but never the same ones. All of a level move at once, in arrays. Inside, lengths are in game units, 60 steps a second.
The particles that a level's own actors launch are in ``parts.py``. The drawing is ``nwo.levels.jak_sparks``.
"""
from __future__ import annotations

import re

import numpy as np

from nwo.games.jak.goal import METRE, parse

TURN = 65536.0
RADIANS = 2 * np.pi / TURN
TICKS = 5                    # of the game's 300 in a second, in a step
STEPS = 60                   # a second
CATCH_UP = 150               # steps done at most at once, and before the first picture: as long as a burst lasts
AT_ONCE = 4                  # steps that a pool behind the clock does for one picture while the clock runs, so that the view does not halt
MOST = 8192                  # particles at once, this viewer's bound; the console had 1,920 flat ones and 256 with a turn of their own
FILES = ('engine/common-obs/dark-eco-pool.gc', 'engine/common-obs/collectables-part.gc')
WATER_FILE, WATER_SPARK = 'levels/sunken/sunken-water.gc', 1736
ECO_BURST, ECO_REACH = 'group-dark-eco-pool-nasty', 100.0     # metres from which no part of it is launched
ECO_CHANCE = 16              # a burst in so many steps
ECO_SKIP, WATER_SKIP, ASKED = 256, 128, 100      # every so manieth vertex of a pool is asked for, so many at most
UNITS = {'meters': METRE, 'degrees': TURN / 360, 'seconds': 300}
# A particle's flags: gone without size, colour, alpha; how it is blended; circles; bends the picture; writes depth; takes the mood's colour; its turns.
SHRINKS, DARK, FADES, ADDS, TAKES, ERASES, ORBITS, BENDS, SOLID, TINTED = 1, 2, 4, 8, 16, 32, 128, 256, 512, 4096
OWN_PULL, ALONG_Z, TURN_LEFT, TURN_RIGHT, SET_TURN = 1 << 16, 1 << 17, 1 << 18, 1 << 19, 1 << 20
FLAG_NAMES = {'ready-to-launch': 64, 'aux-list': BENDS, 'level0': 1 << 10, 'level1': 1 << 11, 'use-global-acc': OWN_PULL, 'launch-along-z': ALONG_Z,
              'left-multiply-quat': TURN_LEFT, 'right-multiply-quat': TURN_RIGHT, 'set-conerot': SET_TURN}

# The columns of a particle: what the tables set, in their order, and then what the program keeps.
FIELDS = ('x', 'y', 'z', 'scale-x', 'rot-x', 'rot-y', 'rot-z', 'scale-y', 'r', 'g', 'b', 'a', 'omega', 'vel-x', 'vel-y', 'vel-z', 'scalevel-x',
          'rotvel-x', 'rotvel-y', 'rotvel-z', 'scalevel-y', 'fade-r', 'fade-g', 'fade-b', 'fade-a', 'accel-x', 'accel-y', 'accel-z', 'friction',
          'timer', 'flags', 'userdata', 'func', 'next-time', 'next-launcher')
LAUNCH = ('launchrot-x', 'launchrot-y', 'launchrot-z', 'conerot-x', 'conerot-y', 'conerot-z', 'conerot-radius', 'rotate-y', 'num')     # of the launch alone
KEPT = ('radius', 'cx', 'cy', 'cz', 'qx', 'qy', 'qz', 'qw', 'sx', 'sy', 'sz', 'sw', 'ox', 'oy', 'oz', 'ow')     # centre; turn, turn in a step, turn of the circle
AT = {name: i for i, name in enumerate((*FIELDS, *KEPT))}
DRAWN = {name: i for i, name in enumerate((*FIELDS, *LAUNCH))}
OWN = len(FIELDS)
MOVING = [AT[name] for name in ('x', 'y', 'z', 'scale-x', 'rot-z', 'scale-y', 'r', 'g', 'b', 'a')]
RATES = [AT[name] for name in ('vel-x', 'vel-y', 'vel-z', 'scalevel-x', 'rotvel-z', 'scalevel-y', 'fade-r', 'fade-g', 'fade-b', 'fade-a')]
PLACE, SPEED, PULL, CENTRE = (slice(AT[first], AT[first] + 3) for first in ('x', 'vel-x', 'accel-x', 'cx'))
ROT, SPIN, LIGHT, FADE = (slice(AT[first], AT[first] + 3) for first in ('rot-x', 'rotvel-x', 'r', 'fade-r'))
QUAT, SPIN_QUAT, CIRCLE = (slice(AT[first], AT[first] + 4) for first in ('qx', 'sx', 'ox'))
COLOUR = slice(AT['r'], AT['a'] + 1)
EMITTER = np.dtype([('place', float, 3), ('bounds', float, 4), ('always', bool), ('local', bool), ('clock', np.int64), ('left', np.int64)])
STATE = np.dtype([('emitter', np.int64), ('number', np.int64), ('launcher', np.int64), ('binding', np.int64), ('near', float), ('falloff', float),
                  ('period', np.int64), ('length', np.int64), ('offset', np.int64), ('since', np.int64), ('rest', float), ('parent', np.int64), ('first', np.int64),
                  *((name, bool) for name in ('prompt', 'again', 'eager', 'solid', 'alive', 'active', 'launched'))])
NEVER = -1 << 40
BENT = None, 0, False, False  # the look of what bends the picture
SIDES = 3, 11                # of its polygon, at least and at most
GROUP_FLAGS = {'use-local-clock', 'always-draw', 'unknown-bit-01'}
ITEM_FLAGS = {'is-3d', 'bit1', 'start-dead', 'launch-asap', 'bit6'}


# -- the tables ----------------------------------------------------------------------------------------

def _whole(text):
    return int(text[2:], {'#b': 2, '#x': 16}[text[:2]]) if text[0] == '#' else int(text)


def _number(form):
    """(value, whether it is a whole number in the table)"""
    if isinstance(form, list):
        value = float(form[1]) * UNITS[form[0]]
        return (int(value), True) if form[0] == 'seconds' else (value, False)
    return (_whole(form), True) if form[0] == '#' else (float(form), '.' not in form)


class Launcher:
    """A ``defpart``: how the fields of a new particle are drawn by lot: ``base + times * lot * span``, and which copy another. ``follows``: the
    numbers of the launchers that a function of the particle launches, each with whether its sprites have a turn of their own."""

    def __init__(self, number, form):
        count = len(DRAWN)
        self.number, self.texture, self.follows, self.func, self.birth = number, None, None, None, None
        self.base, self.span, self.times, self.steps = np.zeros(count), np.zeros(count), np.ones(count), np.zeros(count, bool)
        self.has, self.source = np.zeros(count, bool), np.arange(count)
        for name, *values in form:
            name = name[1:]
            if name == 'texture':
                if len(values[0]) != 2:
                    raise ValueError(f'particle {number} names its texture by number')
                self.texture = f'textures/{values[0][1]}/{values[0][0]}'
            elif name == 'sound':
                pass
            elif name == 'func':
                self.func = values[0]
            elif name == 'birth-func':
                self.birth = values[0]
            elif name not in DRAWN:
                raise ValueError(f'the field {name} is not known')
            else:
                self._field(DRAWN[name], name, values)
        self.flags = int(self.base[AT['flags']])
        if self.flags & ERASES and not self.flags & (ADDS | TAKES):
            raise ValueError('its way of blending is not known')

    def _field(self, at, name, values):
        self.has[at] = True
        if name == 'flags':
            self.base[at] = sum(FLAG_NAMES[bit] if bit in FLAG_NAMES else 1 << int(bit.removeprefix('bit')) for bit in values[0])
        elif values[0] == ':copy':
            self.source[at] = self.source[DRAWN[values[1]]]
        else:
            numbers = [_number(value) for value in values]
            value, whole = numbers[0]
            span, whole_span = numbers[1] if len(numbers) > 1 else (0, False)
            self.base[at], self.steps[at] = value, whole or len(numbers) == 3 and whole_span
            self.span[at] = span + 1 if len(numbers) == 3 and whole_span and not whole and span else span
            self.times[at] = numbers[2][0] if len(numbers) == 3 else 1


class Item:
    """A ``sp-item`` of a group."""

    def __init__(self, form):
        named = dict(zip(form[2::2], form[3::2]))
        self.launcher, self.binding = int(form[1]), int(named.pop(':binding', 0))
        self.flags, self.hours = set(named.pop(':flags', ())), _whole(named.pop(':hour-mask', '0'))      # the hours in which it rests
        self.fade_after, self.falloff_to, self.period, self.length, self.offset = (
            _number(named.pop(name, '0'))[0] for name in (':fade-after', ':falloff-to', ':period', ':length', ':offset'))
        if named or self.flags - ITEM_FLAGS:
            raise ValueError(f'a group of particles asks for {[*named, *(self.flags - ITEM_FLAGS)]}')


class Group:
    """A ``defpartgroup``."""

    def __init__(self, form):
        named = dict(zip(form[2::2], form[3::2]))
        self.name, self.items = form[1], [Item(row) for row in named[':parts']]
        self.duration, self.flags = _number(named.get(':duration', '3000'))[0], set(named.get(':flags', ()))
        self.bounds = np.array([float(value) for value in named[':bounds'][1:5]]) * METRE       # x, y, z, radius
        if self.flags - GROUP_FLAGS:
            raise ValueError(f'a group of particles asks for {[*(self.flags - GROUP_FLAGS)]}')


class Tables:
    """The particles in files of a ``goal_src/jak1`` folder; a form is parsed when it is asked for."""

    def __init__(self, folder, names):
        self.forms, self.launchers, self.numbers, self.order, self._followers = {}, {}, {}, [], {}
        # The functions of particles by their number; (texture, blend, solid, whether it has a turn of its own), without a texture for one that bends the picture.
        self.funcs, self.looks = [None], []
        self._stack = None
        for name in names:
            text = (folder / name).read_text(encoding='utf-8')
            starts = [found.start() for found in re.finditer(r'^\(', text, re.M)] + [len(text)]
            for start, end in zip(starts, starts[1:]):
                found = re.match(r'\((defpartgroup|defpart|defun)\s+([^\s()]+)', text[start:end])
                if found:
                    self.forms[found[1], found[2]] = text[start:end]

    def form(self, kind, name):
        text = self.forms[kind, str(name)]
        return parse(text)[0]

    def launcher(self, number):
        found = self.launchers.get(number)
        if found is None:
            if ('defpart', str(number)) not in self.forms:
                raise ValueError('its launcher is not in the source')
            form = self.form('defpart', number)
            found = self.launchers[number] = Launcher(number, form[3] if len(form) > 3 else [])
        return found

    def group(self, name):
        return Group(self.form('defpartgroup', name))

    def index(self, number):
        """The row of a launcher in the arrays of ``stack``, with those that follow it; ValueError for what is not known."""
        if number in self.numbers:
            return self.numbers[number]
        launcher = self.launcher(number)
        followers = [int(launcher.base[AT['next-launcher']])] if launcher.has[AT['next-launcher']] else []
        if launcher.func is not None:
            launcher.follows = self._follows(launcher.func)
            followers += [other for other, _solid in launcher.follows]
        if launcher.birth is not None and launcher.birth not in BIRTHS:
            raise ValueError(f'the function {launcher.birth} is not known')
        self.numbers[number] = len(self.order)
        self.order.append(launcher)
        try:
            for other in followers:
                self.index(other)
        except ValueError:
            for other in self.order[self.numbers[number]:]:
                del self.numbers[other.number]
            del self.order[self.order.index(launcher):]
            raise
        self._stack = None
        return self.numbers[number]

    def _follows(self, name):
        """[(launcher, whether its sprites have a turn of their own)]: what a function that ends a falling particle launches in its place."""
        if name in self._followers:
            return self._followers[name]
        if name in FUNCTIONS:
            return []
        if not name.startswith(('check-drop-level', 'check-water-level')) or ('defun', name) not in self.forms:
            raise ValueError(f'the function {name} is not known')
        found = []

        def look(form):
            if isinstance(form, list) and form:
                if form[0] == 'launch-particles':
                    number = next(part[2] for part in form if isinstance(part, list) and part[:2] == ['->', '*part-id-table*'])
                    found.append((int(number), '*sp-particle-system-3d*' in form))
                for part in form:
                    look(part)
        look(self.form('defun', name))
        self._followers[name] = found
        return found

    def stack(self):
        """The arrays of all launchers so far: (base, span, times, steps, has, source), each (launchers, fields)."""
        if self._stack is None:
            rows = []
            for one in self.order:
                base = one.base.copy()
                if one.has[AT['next-launcher']]:
                    base[AT['next-launcher']] = self.numbers[int(base[AT['next-launcher']])] + 1
                if one.func is not None:
                    if one.func not in self.funcs:
                        self.funcs.append(one.func)
                    base[AT['func']] = self.funcs.index(one.func)
                has = one.has.copy()
                has[AT['func']] = one.func is not None
                rows.append((base, one.span, one.times, one.steps, has, one.source))
            self._stack = tuple(np.stack(column) for column in zip(*rows))
        return self._stack

    def look(self, launcher, solid):
        """The number of a launcher's look; ValueError for one that a sprite cannot have."""
        one = self.order[launcher]
        if one.flags & BENDS:
            if solid:
                raise ValueError('it bends the picture and has a turn of its own')
            if BENT not in self.looks:
                self.looks.append(BENT)
            return self.looks.index(BENT)
        if one.texture is None:
            raise ValueError('it has no picture')
        if not solid and one.has[AT['rot-x']] and (one.base[AT['rot-x']] not in (0, 4) or one.span[AT['rot-x']]):
            raise ValueError('its corners lie in a way that is not known')
        blend = 1 if one.flags & ADDS else 2 if one.flags & TAKES else 0
        look = one.texture, blend, bool(one.flags & SOLID), bool(solid)
        if look not in self.looks:
            self.looks.append(look)
        return self.looks.index(look)


# -- turns ---------------------------------------------------------------------------------------------

def turned(vectors, angles):
    """(n, 3) ``vectors`` turned about x, then y, then z (``matrix-rotate-xyz!``) by (n, 3) ``angles`` in the game's unit."""
    out = np.array(vectors, float)
    for (a, b), angle in zip(((1, 2), (2, 0), (0, 1)), np.asarray(angles, float).T):
        if angle.any():
            s, c = np.sin(angle * RADIANS), np.cos(angle * RADIANS)
            out[:, a], out[:, b] = out[:, a] * c - out[:, b] * s, out[:, a] * s + out[:, b] * c
    return out


def euler(angles):
    """(n, 4) quaternions, w last, of (n, 3) angles (``quaternion-zxy!``)."""
    half = np.asarray(angles) * RADIANS / 2
    (sx, sy, sz), (cx, cy, cz) = np.sin(half).T, np.cos(half).T
    return np.stack([sx * cy * cz + cx * sy * sz, cx * sy * cz - sx * cy * sz, cx * cy * sz - sx * sy * cz, cx * cy * cz + sx * sy * sz], 1)


def multiplied(a, b):
    """``quaternion*!``"""
    (ax, ay, az, aw), (bx, by, bz, bw) = a.T, b.T
    return np.stack([aw * bx + bw * ax + ay * bz - az * by, aw * by + bw * ay + az * bx - ax * bz, aw * bz + bw * az + ax * by - ay * bx,
                     aw * bw - ax * bx - ay * by - az * bz], 1)


def carried(quaternions, vectors):
    """(n, 3) vectors turned by quaternions."""
    way = quaternions[:, :3]
    t = 2 * np.cross(way, vectors)
    return vectors + quaternions[:, 3:] * t + np.cross(way, t)


def upright(quaternions):
    """As the game keeps them: x, y and z, with a w that is not negative and makes the length 1."""
    out = quaternions * np.where(quaternions[:, 3:] < 0, -1, 1)
    out[:, 3] = np.sqrt(np.maximum(1 - (out[:, :3] ** 2).sum(1), 0))
    return out


def wrapped(angles):
    """Angles as the 16 bits with a sign that the game keeps."""
    return (np.trunc(angles).astype(np.int64) + 32768 & 65535) - 32768


# -- the functions that particles name -----------------------------------------------------------------

def _copy_colour(self, at, parents, turns):
    self.rows[at, LIGHT], self.rows[at, QUAT] = self.rows[parents, LIGHT], upright(turns)


def _copy_rot_colour(self, at, parents):
    half = self.rows[parents, AT['rot-z']] * RADIANS / 2
    zero = np.zeros(len(at))
    _copy_colour(self, at, parents, multiplied(np.stack([zero, np.sin(half), zero, np.cos(half)], 1), self.rows[at, QUAT]))


def _copy_two_rot_colour(self, at, parents):
    sides = np.where(self.toggle + np.arange(len(at)) & 1, -1, 1)
    self.toggle += len(at)
    angles = np.stack([np.zeros(len(at)), self.rows[parents, AT['rot-z']], wrapped(16384 + sides * self.rows[parents, AT['scale-x']])], 1)
    _copy_colour(self, at, parents, euler(angles))


def _copy_omega(self, at, parents):
    self.rows[at, AT['rot-z']], self.rows[at, AT['next-time']] = self.rows[at, AT['omega']] - 16384, self.rows[parents, AT['next-time']]
    self.rows[at, AT['scale-x']] = 163.85638 * self.rows[parents, AT['next-time']]


def _random_next_time(self, at, _parents):
    self.rows[at, AT['next-time']] = np.trunc(self.lots.random(len(at)) * self.rows[at, AT['userdata']])


def _user_from_height(self, at, _parents):
    self.rows[at, AT['userdata']] += self.rows[at, AT['y']]


BIRTHS = {'birth-func-copy-rot-color': _copy_rot_colour, 'birth-func-copy2-rot-color': _copy_two_rot_colour,
          'birth-func-copy-omega-to-z': _copy_omega, 'birth-func-random-next-time': _random_next_time, 'birth-func-y->userdata': _user_from_height}


def _bob(self, rows, at, tick):
    rows[:, AT['y']] = self.emitters['place'][self.emitter[at], 1] - 2048 * np.sin(218.45334 * (tick % 300) * RADIANS)


def _track(self, rows, at, _tick):
    rows[:, PLACE] = self.emitters['place'][self.emitter[at]]


def _stay(_self, rows, _at, _tick):
    rows[:, AT['next-time']] = 2 * TICKS       # it goes over to its next launcher when it is told to fade, which never happens here


def _moon(_self, rows, _at, _tick):
    rows[:, AT['rot-z']] = wrapped(rows[:, AT['omega']] - 16384)


FUNCTIONS = {'bird-bob-func': _bob, 'snow-bird-bob-func': _bob, 'tra-bird-bob-func': _bob,
             'sparticle-track-root-prim': _track, 'eco-fadeout': _stay,
             'sparticle-seagull-moon': _moon, 'sparticle-snow-birds-moon': _moon, 'tra-sparticle-seagull-moon': _moon}


# -- the system ----------------------------------------------------------------------------------------

class Particles:
    """All the particles of one place or level, and the groups that launch them (``sparticle-launch-control``)."""

    def __init__(self, tables, seed=0, tint=(1.0, 1.0, 1.0), hour=12):
        self.tables, self.lots, self.tint, self.hour, self.toggle, self.loose = tables, np.random.default_rng(seed), np.array(tint), hour, 0, {}
        self.rows, self.live = np.zeros((64, len(AT))), np.zeros(64, bool)
        self.look, self.emitter, self.bound, self.parent, self.parent_serial, self.serial = (np.full(64, -1, np.int64) for _ in range(6))
        self.new, self.circles, self.next_serial = np.zeros(64, bool), np.zeros(64, bool), 1
        self.emitters, self.states = np.zeros(0, EMITTER), np.zeros(0, STATE)

    def lot(self):
        return self.lots.random()

    # -- groups

    def add(self, group, place, refused=None):
        """Start a group at a place in game units; its number. ``refused`` is called with an item that is not known and why, and it is left out;
        without it the ValueError goes on."""
        number, rows = len(self.emitters), []
        for item in reversed(group.items):      # the game launches the last first, and a picture launched first is drawn below the others
            try:
                launcher = self.tables.index(item.launcher)
                self.tables.look(launcher, 'is-3d' in item.flags)
                for one in self._after(launcher):
                    for other, solid in one.follows or ():
                        self.tables.look(self.tables.index(other), solid)
            except ValueError as problem:
                if refused is None:
                    raise
                refused(item, problem)
                continue
            if item.hours >> self.hour & 1 and not item.flags & {'launch-asap', 'bit6'}:
                continue
            rows.append((number, item.launcher, launcher, item.binding, item.fade_after or np.inf, item.falloff_to, item.period, item.length, item.offset,
                         NEVER, 0.0, -1, item.offset, bool(item.flags & {'launch-asap', 'bit6'}), 'bit6' in item.flags, 'bit1' in item.flags, 'is-3d' in item.flags,
                         *('start-dead' not in item.flags,) * 2, False))
        emitter = np.array([(place, group.bounds, 'always-draw' in group.flags, 'use-local-clock' in group.flags, 0, group.duration)], EMITTER)
        self.emitters, self.states = np.concatenate([self.emitters, emitter]), np.concatenate([self.states, np.array(rows, STATE)])
        return number

    def _after(self, launcher):
        """The launchers that a particle of one goes through."""
        out = []
        while self.tables.order[launcher] not in out:
            out.append(self.tables.order[launcher])
            if out[-1].has[AT['next-launcher']]:
                launcher = self.tables.index(int(out[-1].base[AT['next-launcher']]))
        return out

    def prune(self):
        """Forget the groups whose time is over; their particles live on."""
        keep = self.emitters['left'] > self.emitters['clock']
        if keep.all():
            return
        kept = keep[self.states['emitter']]
        emitters, states = (np.append(np.where(rows, np.cumsum(rows) - 1, -1), -1) for rows in (keep, kept))
        self.emitter, self.bound = emitters[self.emitter], states[self.bound]
        self.emitters, self.states = self.emitters[keep], self.states[kept]
        self.states['emitter'] = emitters[self.states['emitter']]

    def restart(self, which):
        """Bring these groups back to their beginning, without particles."""
        states, own = self.states, which[self.states['emitter']]
        states['active'][own], states['launched'][own], states['offset'][own], states['since'][own], states['rest'][own], states['parent'][own] = (
            states['alive'][own], False, states['first'][own], NEVER, 0, -1)
        self.emitters['clock'][which] = 0
        gone = np.flatnonzero(self.live & np.append(which, False)[self.emitter])
        self.live[gone], self.bound[gone] = False, -1

    # -- new particles

    def _draw(self, launchers):
        """((n, fields) values, whether each is in the table, where each is copied from)"""
        base, span, times, steps, has, source = (table[launchers] for table in self.tables.stack())
        lots = self.lots.random(base.shape) * span
        return base + times * np.where(steps, np.trunc(lots), lots), has, source

    def spawn(self, eye, tick, seen=None):
        """A step of the groups that are ``seen`` (all without it) for a camera at ``eye``, in game units, from the clock ``tick`` on."""
        states, emitters = self.states, self.emitters
        if seen is None:
            seen = np.ones(len(emitters), bool)
        which = np.flatnonzero(states['active'] & seen[states['emitter']])
        start = np.where(emitters['local'], emitters['clock'], tick)
        emitters['clock'][seen] += TICKS
        if not len(which):
            return
        rows = states[which]
        begin = start[rows['emitter']]
        far = np.linalg.norm(emitters['place'] - eye, axis=1)[rows['emitter']]
        rate = 1 - np.divide(far, rows['falloff'], out=np.zeros(len(rows)), where=rows['falloff'] != 0)
        go, end = far < rows['near'], begin + TICKS
        timed = np.flatnonzero((rows['period'] != 0) & ~rows['prompt'] & go)
        if len(timed):
            one = rows[timed]
            first, last = ((clock[timed] + one['offset']) % one['period'] for clock in (begin, end))
            length = one['length']
            within = np.where(first < length, np.where(last < length, TICKS, length - first), np.where(last < length, last, 0)) / TICKS
            resting = (first >= length) & (last >= length)
            early = resting & one['eager'] & (end[timed] - one['since'] >= one['period'])
            states['offset'][which[timed[early]]] = (one['period'] - last)[early]
            rate[timed] *= np.where(early, 1, within)
            go[timed[resting & ~early]] = False
        go = np.where(rows['prompt'], ~rows['launched'] | rows['again'], go)
        states['since'][which[go]], states['launched'][which[go]] = end[go], True
        chosen = np.flatnonzero(go & (rate > 0))
        if not len(chosen):
            return
        which, rows = which[chosen], rows[chosen]
        total = rows['rest'] + self._draw(rows['launcher'])[0][:, DRAWN['num']] * rate[chosen]
        count = np.maximum(total.astype(np.int64), 0)
        states['rest'][which] = total - count
        if count.any():
            many = np.repeat(np.arange(len(which)), count)
            which, rows = which[many], rows[many]
            parents = rows['parent']
            places = np.where((parents >= 0)[:, None], self.rows[parents, PLACE], emitters['place'][rows['emitter']])
            self._new(rows['launcher'], places, rows['solid'], rows['emitter'], which)

    def launch(self, number, places, solid=False, emitters=None):
        """Launch particles at places, (n, 3) in game units, by no group."""
        launcher = self.tables.index(number)
        launchers = np.full(len(places), launcher)
        total = np.cumsum(self._draw(launchers)[0][:, DRAWN['num']]) + self.loose.get(launcher, 0.0)
        if len(total):
            count = np.diff(np.trunc(total).astype(np.int64), prepend=0)
            self.loose[launcher] = float(total[-1] % 1)
            many = np.repeat(np.arange(len(places)), count)
            self._new(launchers[many], np.asarray(places)[many], np.full(len(many), solid), None if emitters is None else emitters[many])

    def _slots(self, count):
        """The numbers of ``count`` free particles, fewer when there are ``MOST``."""
        free = np.flatnonzero(~self.live)
        if len(free) < count and len(self.live) < MOST:
            size = min(max(len(self.live), count), MOST - len(self.live))
            for name in ('rows', 'live', 'look', 'emitter', 'bound', 'parent', 'parent_serial', 'serial', 'new', 'circles'):
                old = getattr(self, name)
                setattr(self, name, np.concatenate([old, np.zeros((size, *old.shape[1:]), old.dtype)]))
            free = np.flatnonzero(~self.live)
        return free[:count]

    def _new(self, launchers, places, solid, emitters=None, states=None):
        """``sp-launch-particles-var``"""
        at = self._slots(len(launchers))
        count = len(at)
        if not count:
            return
        launchers, places, solid = launchers[:count], places[:count], solid[:count]
        emitters = np.full(count, -1) if emitters is None else emitters[:count]
        states = np.full(count, -1) if states is None else states[:count]
        drawn, _has, source = self._draw(launchers)
        drawn = np.take_along_axis(drawn, source, 1)
        rows = np.zeros((count, len(AT)))
        rows[:, :OWN] = drawn[:, :OWN]
        flags = rows[:, AT['flags']].astype(np.int64)
        rows[~solid, AT['rot-z']] = wrapped(rows[~solid, AT['rot-z']])
        rows[:, LIGHT] = np.where((flags & BENDS > 0)[:, None], rows[:, LIGHT], np.minimum(rows[:, LIGHT], 255))     # there they are lengths
        held = states >= 0
        parents = np.where(held, self.states['parent'][states], -1) if len(self.states) else np.full(count, -1)
        orbits = held & (flags & ORBITS > 0)
        if orbits.any():
            way, half = rows[orbits, AT['x']] * RADIANS, rows[orbits, AT['y']] * RADIANS / 2
            rows[orbits, AT['radius']] = rows[orbits, AT['z']]
            rows[orbits, CIRCLE] = np.stack([np.cos(way) * np.sin(half), np.zeros(len(way)), -np.sin(way) * np.sin(half), np.cos(half)], 1)
            rows[orbits, CENTRE] = places[orbits]
        # ``sp-adjust-launch``
        named = {name: drawn[:, DRAWN[name]] for name in ('conerot-radius', 'rotate-y')}
        launchrot, cone = (drawn[:, DRAWN[name]:DRAWN[name] + 3] for name in ('launchrot-x', 'conerot-x'))
        rows[:, SPEED] = turned(turned(rows[:, SPEED], launchrot), cone)
        reach = np.zeros((count, 3))
        reach[np.arange(count), np.where(flags & ALONG_Z, 2, 1)] = named['conerot-radius']
        rows[:, PLACE] += turned(reach, cone)
        about = np.stack([np.zeros(count), named['rotate-y'], np.zeros(count)], 1)
        rows[:, PLACE], rows[:, SPEED] = turned(rows[:, PLACE], about), turned(rows[:, SPEED], about)
        own = np.where((flags & OWN_PULL > 0)[:, None], 0, about)
        rows[:, PULL] = turned(rows[:, PULL], own)
        faces = (flags & SET_TURN > 0) & (named['rotate-y'] != 0)
        rows[faces, AT['rot-y']] = 16384 + named['rotate-y'][faces]
        if solid.any():
            rows[solid, QUAT] = upright(euler(rows[solid, ROT]))
            rows[solid, SPIN] *= TICKS
            rows[solid, SPIN_QUAT] = euler(rows[solid, SPIN])
        self.rows[at] = rows
        self.live[at], self.new[at], self.circles[at], self.emitter[at], self.bound[at], self.parent[at] = True, True, orbits, emitters, -1, parents
        self.serial[at] = np.arange(self.next_serial, self.next_serial + count)
        self.next_serial += count
        self.parent_serial[at] = np.where(parents >= 0, self.serial[parents], -1)
        for launcher, own in set(zip(launchers.tolist(), solid.tolist())):
            self.look[at[(launchers == launcher) & (solid == own)]] = self.tables.look(launcher, own)
        for i in np.flatnonzero(held & (self.states['binding'][states] != 0) if held.any() else held):
            state = self.states[states[i]]
            free = np.flatnonzero((self.states['emitter'] == state['emitter']) & (self.states['number'] == state['binding']) & ~self.states['active'])
            if len(free):
                self.states['active'][free[0]], self.states['parent'][free[0]], self.bound[at[i]] = True, at[i], free[0]
        turning = np.flatnonzero((parents >= 0) & held)
        turning = turning[self._solid(parents[turning])]
        if len(turning):      # ``sp-rotate-system``: launched by a particle that has a turn
            quat = self.rows[parents[turning], QUAT]
            for part in (PLACE, SPEED):
                self.rows[at[turning], part] = carried(quat, self.rows[at[turning], part])
            pulled = flags[turning] & OWN_PULL == 0
            self.rows[at[turning[pulled]], PULL] = carried(quat[pulled], self.rows[at[turning[pulled]], PULL])
        self.rows[at, PLACE] += places
        for launcher in set(launchers.tolist()):
            birth = self.tables.order[launcher].birth
            if birth is not None:
                mine = np.flatnonzero(launchers == launcher)
                BIRTHS[birth](self, at[mine], parents[mine])
        tinted = at[flags & TINTED > 0]
        self.rows[tinted, LIGHT] *= self.tint
        self.rows[tinted, FADE] *= self.tint

    def _solid(self, slots):
        """Which particles have a turn of their own."""
        looks = np.array([look[3] for look in self.tables.looks] or [False])
        return looks[self.look[slots]] if len(slots) else np.zeros(0, bool)

    # -- a step

    def _free(self, at):
        self.live[at] = False
        bound = self.bound[at]
        bound = bound[bound >= 0]
        self.states['active'][bound], self.states['launched'][bound] = False, False
        self.bound[at] = -1

    def _again(self, rows, solid):
        """``sp-relaunch-setup-fields``: particles that go over to their next launcher, (n, columns)."""
        drawn, has, source = self._draw(rows[:, AT['next-launcher']].astype(np.int64) - 1)
        rows[:, AT['next-launcher']] = 0
        tinted = rows[:, AT['flags']].astype(np.int64) & TINTED > 0
        old = rows[:, QUAT].copy()
        rows[np.ix_(solid, range(ROT.start, ROT.stop))] = 0
        full = np.concatenate([rows[:, :OWN], np.zeros((len(rows), len(LAUNCH)))], 1)
        full = np.take_along_axis(np.where(has, drawn, full), source, 1)[:, :OWN]
        for part in (LIGHT, FADE):
            full[:, part] *= np.where(has[:, part] & tinted[:, None], self.tint, 1)
        rows[:, :OWN] = np.where(has[:, :OWN], full, rows[:, :OWN])
        if solid.any():
            flags, quat = rows[solid, AT['flags']].astype(np.int64)[:, None], euler(rows[solid, ROT])
            quat = np.where(flags & TURN_LEFT, multiplied(old[solid], quat), np.where(flags & TURN_RIGHT, multiplied(quat, old[solid]), quat))
            rows[solid, QUAT] = upright(quat)
            rows[solid, SPIN] *= TICKS
            rows[solid, SPIN_QUAT] = euler(rows[solid, SPIN])
        return rows

    def _ended(self, name, rows, at):
        """The functions that end a particle at a height and launch others there: [(launcher, solid, places, emitters)]."""
        low = rows[:, AT['y']] < rows[:, AT['userdata']]
        if name == 'check-water-level-drop':
            low &= rows[:, AT['vel-y']] < 0
        rows[low, AT['timer']] = 0
        places = rows[low, PLACE]
        places[:, 1] = rows[low, AT['userdata']]
        return [(number, solid, places, self.emitter[at[low]]) for number, solid in self.tables._follows(name)] if low.any() else []

    def step(self, tick=0, only=None):
        """A sixtieth of a second for all particles (``sp-process-block-2d`` and ``-3d``), or for those of ``only`` these groups."""
        moving = self.live if only is None else self.live & np.append(only, False)[self.emitter]
        at = np.flatnonzero(moving)
        timer = self.rows[at, AT['timer']]
        over = timer == 0
        if over.any():
            self._free(at[over])
            at = at[~over]
        if not len(at):
            return
        rows, solid, after = self.rows[at], self._solid(at), []
        self.new[at] = False
        rows[:, AT['timer']] = np.where(rows[:, AT['timer']] < 0, rows[:, AT['timer']], np.maximum(rows[:, AT['timer']] - TICKS, 0))
        called = rows[:, AT['func']].astype(np.int64)
        for number in set(called[called > 0].tolist()):
            mine, name = np.flatnonzero(called == number), self.tables.funcs[number]
            some = rows[mine]
            if name in FUNCTIONS:
                FUNCTIONS[name](self, some, at[mine], tick)
            else:
                after += self._ended(name, some, at[mine])
            rows[mine] = some
        waits = rows[:, AT['next-launcher']] != 0
        rows[waits, AT['next-time']] -= TICKS
        due = np.flatnonzero(waits & (rows[:, AT['next-time']] < np.where(solid, 0, 1)))
        if len(due):
            rows[due] = self._again(rows[due], solid[due])
        rows[:, SPEED] += rows[:, PULL]
        friction = rows[:, AT['friction']]
        rows[:, SPEED] *= np.where(friction == 0, 1.0, friction)[:, None]
        spin = rows[solid, AT['rot-z']]
        rows[:, MOVING] += rows[:, RATES] * TICKS
        rows[:, COLOUR] = np.maximum(rows[:, COLOUR], 0)
        if solid.any():
            rows[solid, AT['rot-z']] = spin
            rows[solid, QUAT] = upright(multiplied(rows[solid, QUAT], rows[solid, SPIN_QUAT]))
        circling = np.flatnonzero(self.circles[at])
        if len(circling):
            rows[circling] = self._circle(rows[circling], at[circling], rows, at)
        self.rows[at] = rows
        flags = rows[:, AT['flags']].astype(np.int64)
        gone = (flags & FADES > 0) & (rows[:, AT['a']] <= 0) | (flags & DARK > 0) & ~rows[:, LIGHT].any(axis=1) \
            | (flags & SHRINKS > 0) & (np.minimum(rows[:, AT['scale-x']], rows[:, AT['scale-y']]) < 0)
        if gone.any():
            self._free(at[gone])
        for number, own, places, emitters in after:
            self.launch(number, places, own, emitters)

    def _circle(self, some, slots, rows, at):
        """``sp-orbiter``: around another particle, or where that was last."""
        parents = self.parent[slots]
        there = (parents >= 0) & self.live[parents] & (self.serial[parents] == self.parent_serial[slots])
        where = np.full(len(self.live), -1)
        where[at] = np.arange(len(at))
        now = where[parents]
        some[there, CENTRE] = np.where((now >= 0)[:, None], rows[now, PLACE], self.rows[parents, PLACE])[there]
        some[:, AT['omega']] += some[:, AT['vel-x']] * TICKS
        some[:, AT['radius']] += some[:, AT['vel-z']] * TICKS
        angle, tilt = some[:, AT['omega']] * RADIANS, some[:, AT['vel-y']] * RADIANS / 2
        s, c, zero = np.sin(angle), np.cos(angle), np.zeros(len(some))
        if tilt.any():
            turn = multiplied(np.stack([np.sin(tilt) * c, zero, np.sin(tilt) * s, np.cos(tilt)], 1), some[:, CIRCLE])
            some[:, CIRCLE] = turn / np.linalg.norm(turn, axis=1, keepdims=True)
        some[:, PLACE] = some[:, CENTRE] + carried(some[:, CIRCLE], np.stack([s, zero, c], 1) * some[:, [AT['radius']]])
        return some

    def sprites(self):
        """{(picture, blend, solid, whether it has a turn): (n, 11) or, with one, (n, 13)}: the place, width, turn and height in metres and radians,
        the colour, a whole 1, and how much of its width lies before its place, or the quaternion's x, y and z."""
        shown = np.flatnonzero(self.live & ~self.new & (self.rows[:, AT['a']] >= 1))
        out = {}
        for look in dict.fromkeys(self.look[shown].tolist()):
            if self.tables.looks[look] == BENT:
                continue
            rows = self.rows[shown[self.look[shown] == look]]
            made = rows[:, MOVING] / (*(METRE,) * 4, TURN / 2 / np.pi, METRE, 128, 128, 128, 128)
            made[:, 6:] = (rows[:, COLOUR].astype(np.int64) & 255) / 128
            more = rows[:, QUAT][:, :3] if self.tables.looks[look][3] else np.where(rows[:, [AT['rot-x']]] == 4, 0, 0.5)
            out[self.tables.looks[look]] = np.concatenate([made, more], 1)
        return out


    def bends(self):
        """(n, 7) of what bends the picture: the place, the radii of the outer ring, of the inner one and of what the inner one shows, metres, and
        the number of sides."""
        if BENT not in self.tables.looks:
            return np.zeros((0, 7))
        rows = self.rows[self.live & ~self.new & (self.look == self.tables.looks.index(BENT))]
        sides = np.trunc(rows[:, AT['rot-x']])
        sides = np.where((sides < SIDES[0]) | (sides > SIDES[1]), np.where(sides == 0, 0, SIDES[1]), sides)      # without sides it is not drawn
        return np.concatenate([rows[:, PLACE] / METRE, rows[:, LIGHT] / METRE, sides[:, None]], 1)[sides > 0]


# -- the sparks of pools -------------------------------------------------------------------------------

class PoolSparks:
    """The sparks of one pool; a subclass says what is launched in a step."""

    def __init__(self, tables, pictures, seed=0):
        self.seed, self.tables, self.pictures = seed, tables, pictures       # {name in ``Launcher.texture``: RGBA8, alpha 255 a whole}
        self.reset()

    def reset(self):
        self.particles, self.done = Particles(self.tables, self.seed), None
        self.near = False

    def advance(self, pool, eye, seconds, places, still=True):
        """Bring the sparks to the time ``seconds``. ``places``: (n, 3) of the pool's vertices then, metres.
        ``still``: the clock stands still, so a pool that comes near is shown as if the camera had been there.
        While it runs, sparks that are far behind, of a pool that comes into view, catch up over some pictures."""
        now = int(seconds * STEPS)
        near = pool.distance(np.asarray(eye)) < ECO_REACH
        if self.done is not None and (now < self.done or still and now == self.done and near and not self.near):
            self.reset()
        self.near = near
        first = now - CATCH_UP if self.done is None else max(self.done, now - CATCH_UP)
        last = now if still else min(now, first + AT_ONCE)
        for step in range(first, last):
            self.particles.step(step * TICKS)
            self.launch(pool, eye, step / STEPS, places)
        self.done = last

    def launch(self, pool, eye, seconds, places):
        raise NotImplementedError


class EcoSparks(PoolSparks):
    def launch(self, pool, eye, seconds, places):
        lot, metres = self.particles.lot, np.asarray(eye)
        asked = places[int(lot() * ECO_SKIP)::ECO_SKIP][:ASKED]
        if int(lot() * ECO_CHANCE) == 0 and len(asked):
            place = asked[int(lot() * len(asked))]
            if np.linalg.norm(place - metres) < ECO_REACH:
                self.particles.add(self.tables.group(ECO_BURST), place * METRE)
        self.particles.spawn(metres * METRE, int(seconds * 300))
        self.particles.prune()


class WaterSparks(PoolSparks):
    def launch(self, pool, eye, seconds, places):
        if pool.deadly_at(seconds):
            tick = int(seconds * 300)
            self.particles.launch(WATER_SPARK, places[13 * (tick & 127) & 127::WATER_SKIP][:ASKED] * METRE)


def read_sparks(source, kind, held, seed=0):
    """The sparks of a new pool of a kind (``pools.KINDS``), None for one without. ``held`` keeps the tables for a level's next pool."""
    make, names = {'dark-eco-pool': (EcoSparks, FILES), 'sunken-water': (WaterSparks, (WATER_FILE,))}.get(kind, (None, ()))
    if make is None:
        return None
    if make not in held:
        tables = Tables(source.moods.folder, names)
        first = [item.launcher for item in tables.group(ECO_BURST).items] if make is EcoSparks else [WATER_SPARK]
        for number in first:
            tables.look(tables.index(number), False)
        held[make] = tables, {look[0]: source.picture(look[0]).rgba() for look in tables.looks}
    return make(*held[make], seed)
