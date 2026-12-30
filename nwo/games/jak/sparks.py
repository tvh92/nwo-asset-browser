"""The sparks over the dark eco and the electrified water of Jak and Daxter: a part of the game's particle system.

Follows goal_src/jak1/engine/gfx/sprite/sparticle/sparticle-launcher-h.gc, sparticle-launcher.gc and sparticle.gc, the console programs beside
them (game/mips2c/jak1_functions/sparticle.cpp and sparticle_launcher.cpp: ``sp_launch_particles_var``, ``sp_process_block_2d``), and what
launches them in engine/common-obs/dark-eco-pool.gc, generic-obs.gc (``part-tracker``) and levels/sunken/sunken-water.gc (ISC, Copyright (c)
2020-2026 OpenGOAL Team). The tables of the particles are game data, read from the install when a level is opened.

Read is what these sparks use: flat sprites that add their light. A table that asks for more is refused. The game draws lots; so does this,
from a seed, so the sparks are of the same kind as in the game but never the same ones. Inside, lengths are in game units, 60 steps a second.
The drawing is ``nwo.levels.jak_sparks``.
"""
from __future__ import annotations

import math
import random

import numpy as np

from nwo.games.jak.goal import METRE, parse

TURN = 65536.0
TICKS = 5                    # of the game's 300 in a second, in a step
STEPS = 60                   # a second
CATCH_UP = 150               # steps done at most at once, and before the first picture: as long as a burst lasts
FILES = ('engine/common-obs/dark-eco-pool.gc', 'engine/common-obs/collectables-part.gc')
WATER_FILE, WATER_SPARK = 'levels/sunken/sunken-water.gc', 1736
ECO_BURST, ECO_REACH = 'group-dark-eco-pool-nasty', 100.0     # metres from which no part of it is launched
ECO_CHANCE = 16              # a burst in so many steps
ECO_SKIP, WATER_SKIP, ASKED = 256, 128, 100      # every so manieth vertex of a pool is asked for, so many at most
UNITS = {'meters': METRE, 'degrees': TURN / 360, 'seconds': 300}
FADES, DARK, SHRINKS, ADDS, ORBITS = 4, 2, 1, 8, 128      # of a particle's flags: gone without alpha, colour, size; adds its light; circles
ACTIVE, LAUNCHED = 1, 2

# The columns of a particle, by the names in the tables, and then what the program keeps.
COLUMNS = ('x', 'y', 'z', 'scale-x', 'rot-z', 'scale-y', 'r', 'g', 'b', 'a', 'omega', 'vel-x', 'vel-y', 'vel-z', 'scalevel-x', 'rotvel-z',
           'scalevel-y', 'fade-r', 'fade-g', 'fade-b', 'fade-a', 'accel-x', 'accel-y', 'accel-z', 'friction', 'timer', 'flags', 'next-time',
           'next-launcher')
AT = {name: i for i, name in enumerate((*COLUMNS, 'radius', 'new', 'cx', 'cy', 'cz', 'axis-x', 'axis-z', 'angle'))}
LAUNCH_ONLY = {'texture', 'num', 'conerot-x', 'conerot-y', 'conerot-z', 'conerot-radius'}
MOVING = [AT[name] for name in ('x', 'y', 'z', 'scale-x', 'rot-z', 'scale-y', 'r', 'g', 'b', 'a')]
RATES = [AT[name] for name in ('vel-x', 'vel-y', 'vel-z', 'scalevel-x', 'rotvel-z', 'scalevel-y', 'fade-r', 'fade-g', 'fade-b', 'fade-a')]
PLACE, SPEED, PULL, CENTRE = (slice(AT[first], AT[first] + 3) for first in ('x', 'vel-x', 'accel-x', 'cx'))
COLOUR = slice(AT['r'], AT['a'] + 1)


def _number(form):
    """(value, whether it is a whole number in the table)"""
    if isinstance(form, list):
        value = float(form[1]) * UNITS[form[0]]
        return (int(value), True) if form[0] == 'seconds' else (value, False)
    return float(form), '.' not in form


class Launcher:
    """A ``defpart``: how the fields of a new particle are drawn by lot."""

    def __init__(self, number, form):
        self.number, self.texture, self.count, self.rows = number, None, 0.0, {}
        for name, *values in form:
            name = name[1:]
            if name == 'texture':
                self.texture = f'textures/{values[0][1]}/{values[0][0]}'
            elif name not in AT and name not in LAUNCH_ONLY:
                raise ValueError(f'particle {number} asks for {name}')
            elif name == 'flags':
                self.rows[name] = 'set', sum(1 << int(bit.removeprefix('bit')) for bit in values[0])
            elif values[0] == ':copy':
                self.rows[name] = 'copy', values[1]
            else:
                self.rows[name] = 'lot', *(_number(value) for value in values)

    def draw(self, lot):
        """{field: value}"""
        out = {}
        for name, (kind, *values) in self.rows.items():
            if kind == 'set':
                out[name] = values[0]
            elif kind == 'copy':
                out[name] = out[values[0]]
            else:
                value, whole = values[0]
                span = values[1] if len(values) > 1 else (0.0, False)
                times = values[2] if len(values) > 2 else (1.0, False)
                if len(values) == 3 and span[1] and not whole:
                    value += times[0] * int(lot() * (span[0] + 1))
                elif span[0]:
                    value += times[0] * (int(lot() * span[0]) if whole else lot() * span[0])
                out[name] = value
        return out


class Item:
    """A ``sp-item`` of a group."""

    def __init__(self, form):
        named = dict(zip(form[2::2], form[3::2]))
        self.launcher, self.binding = int(form[1]), int(named.pop(':binding', 0))
        self.flags = set(named.pop(':flags', ()))
        self.fade_after, self.falloff_to, self.period, self.length = (
            _number(named.pop(name, '0'))[0] for name in (':fade-after', ':falloff-to', ':period', ':length'))
        if named or self.flags - {'start-dead', 'launch-asap'}:
            raise ValueError(f'a group of particles asks for {[*named, *self.flags]}')


class Tables:
    """The particles that the pools launch, from a ``goal_src/jak1`` folder."""

    def __init__(self, folder, names):
        self.launchers, self.groups = {}, {}
        for name in names:
            for form in parse((folder / name).read_text(encoding='utf-8')):
                if form[0] == 'defpart':
                    self.launchers[int(form[1])] = form[3]
                elif form[0] == 'defpartgroup':
                    self.groups[form[1]] = form

    def launcher(self, number):
        found = self.launchers[number]
        if not isinstance(found, Launcher):
            found = self.launchers[number] = Launcher(number, found)
        return found

    def group(self, name):
        """(its items, the ticks that it launches for)"""
        form = self.groups[name]
        named = dict(zip(form[2::2], form[3::2]))
        return [Item(row) for row in named[':parts']], _number(named.get(':duration', '3000'))[0]


def turned(vector, x, y, z):
    """``vector`` turned about x, then y, then z (``matrix-rotate-xyz!``), the angles in the game's unit."""
    out = list(vector)
    for (a, b), angle in (((1, 2), x), ((2, 0), y), ((0, 1), z)):
        if angle:
            s, c = math.sin(angle / TURN * 2 * math.pi), math.cos(angle / TURN * 2 * math.pi)
            out[a], out[b] = out[a] * c - out[b] * s, out[a] * s + out[b] * c
    return out


class _State:
    """An item of a running group (``sparticle-launch-state``)."""

    def __init__(self, item):
        self.item, self.flags, self.parent, self.rest = item, 0 if 'start-dead' in item.flags else ACTIVE, None, 0.0


class Burst:
    """A running group (``sparticle-launch-control``) at a place."""

    def __init__(self, items, duration, place):
        self.states, self.left, self.place, self.clock = [_State(item) for item in items], duration, np.array(place), 0


class Particles:
    def __init__(self, tables, seed=0):
        self.tables, self.lot = tables, random.Random(seed).random
        self.rows, self.live = np.zeros((64, len(AT))), np.zeros(64, bool)
        self.bound, self.parents, self.pictures, self.serial, self.next_serial = {}, {}, {}, np.zeros(64, np.int64), 1

    def launch(self, number, place, state=None, burst=None, rate=1.0, rest=0.0):
        """Launch a particle's number of times ``rate``; returns what is left for the next time."""
        launcher = self.tables.launcher(number)
        rest += launcher.draw(self.lot).get('num', 0.0) * rate
        while int(rest):
            self._one(launcher, place, state, burst)
            rest -= 1
        return rest

    def _one(self, launcher, place, state, burst):
        free = np.flatnonzero(~self.live)
        if not len(free):
            size = len(self.live)
            self.rows, self.live = np.concatenate([self.rows, np.zeros_like(self.rows)]), np.concatenate([self.live, np.zeros(size, bool)])
            self.serial, free = np.concatenate([self.serial, np.zeros(size, np.int64)]), [size]
        at, drawn = int(free[0]), launcher.draw(self.lot)
        row = self.rows[at]
        row[:] = 0
        for name, value in drawn.items():
            if name in AT:
                row[AT[name]] = value
        flags = int(row[AT['flags']])
        if not flags & ADDS or launcher.texture is None:
            raise ValueError(f'particle {launcher.number} is not a sprite that adds its light')
        row[COLOUR] = np.minimum(row[COLOUR], (255, 255, 255, np.inf))
        cone = [drawn.get(f'conerot-{axis}', 0.0) for axis in 'xyz']
        if flags & ORBITS and state is not None:
            if row[AT['vel-y']]:
                raise ValueError(f'particle {launcher.number} tilts its circle')
            tilt = row[AT['x']] / TURN * 2 * math.pi
            row[AT['axis-x']], row[AT['axis-z']] = math.cos(tilt), -math.sin(tilt)
            row[AT['angle']], row[AT['radius']], row[CENTRE] = row[AT['y']] / TURN * 2 * math.pi, row[AT['z']], place
            self.parents[at] = state.parent
        else:
            row[SPEED] = turned(row[SPEED], *cone)
        row[PLACE] += turned((0.0, drawn.get('conerot-radius', 0.0), 0.0), *cone) + np.asarray(place)
        row[AT['new']] = 1
        self.live[at], self.serial[at], self.pictures[at] = True, self.next_serial, launcher.texture
        self.next_serial += 1
        if state is not None and state.item.binding:
            for other in burst.states:
                if other.item.launcher == state.item.binding and not other.flags & ACTIVE:
                    other.flags |= ACTIVE
                    other.parent, self.bound[at] = (at, self.serial[at]), other
                    break

    def spawn(self, burst, eye):
        """One step of a group."""
        before, burst.clock = burst.clock, burst.clock + TICKS
        far = float(np.linalg.norm(burst.place - eye))
        for state in reversed(burst.states):
            item = state.item
            if not state.flags & ACTIVE:
                continue
            place = burst.place if state.parent is None else self.rows[state.parent[0], PLACE]
            rate = 1 - far / item.falloff_to if item.falloff_to else 1.0
            if 'launch-asap' in item.flags:
                if state.flags & LAUNCHED:
                    continue
            elif item.fade_after and far >= item.fade_after:
                continue
            elif item.period:
                start, end = before % item.period, burst.clock % item.period
                if start < item.length:
                    rate *= (TICKS if end < item.length else item.length - start) / TICKS
                elif end < item.length:
                    rate *= end / TICKS
                else:
                    continue
            state.flags |= LAUNCHED
            if rate > 0:
                state.rest = self.launch(item.launcher, place.copy(), state, burst, rate, state.rest)

    def _free(self, at):
        self.live[at] = False
        self.parents.pop(at, None)
        state = self.bound.pop(at, None)
        if state is not None:
            state.flags = 0

    def step(self):
        """A sixtieth of a second for all particles (``sp_process_block_2d``)."""
        at = np.flatnonzero(self.live)
        timer = self.rows[at, AT['timer']]
        for gone in at[timer == 0]:
            self._free(gone)
        at = at[timer != 0]
        if not len(at):
            return
        rows = self.rows[at]
        rows[:, AT['new']] = 0
        rows[:, AT['timer']] = np.where(rows[:, AT['timer']] < 0, rows[:, AT['timer']], np.maximum(rows[:, AT['timer']] - TICKS, 0))
        waits = rows[:, AT['next-launcher']] != 0
        rows[waits, AT['next-time']] -= TICKS
        for i in np.flatnonzero(waits & (rows[:, AT['next-time']] <= 0)):
            number, rows[i, AT['next-launcher']] = int(rows[i, AT['next-launcher']]), 0
            for name, value in self.tables.launcher(number).draw(self.lot).items():
                rows[i, AT[name]] = value
        rows[:, SPEED] += rows[:, PULL]
        friction = rows[:, AT['friction']]
        rows[:, SPEED] *= np.where(friction == 0, 1.0, friction)[:, None]
        rows[:, MOVING] += rows[:, RATES] * TICKS
        rows[:, COLOUR] = np.maximum(rows[:, COLOUR], 0)
        self.rows[at] = rows
        self._circle(at)
        flags = rows[:, AT['flags']].astype(np.int64)
        gone = (flags & FADES > 0) & (rows[:, AT['a']] <= 0) | (flags & DARK > 0) & ~rows[:, COLOUR][:, :3].any(axis=1) \
            | (flags & SHRINKS > 0) & (np.minimum(rows[:, AT['scale-x']], rows[:, AT['scale-y']]) < 0)
        for i in at[gone]:
            self._free(i)

    def _circle(self, at):
        """``sp-orbiter``: around another particle, or where that was last."""
        for i in at:
            if i not in self.parents:
                continue
            row, parent = self.rows[i], self.parents[i]
            if parent is not None and self.live[parent[0]] and self.serial[parent[0]] == parent[1]:
                row[CENTRE] = self.rows[parent[0], PLACE]
            row[AT['omega']] += row[AT['vel-x']] * TICKS
            row[AT['radius']] += row[AT['vel-z']] * TICKS
            angle = row[AT['omega']] / TURN * 2 * math.pi
            spoke = np.array((math.sin(angle), 0.0, math.cos(angle))) * row[AT['radius']]
            axis, s, c = np.array((row[AT['axis-x']], 0.0, row[AT['axis-z']])), math.sin(row[AT['angle']]), math.cos(row[AT['angle']])
            row[PLACE] = row[CENTRE] + spoke * c + np.cross(axis, spoke) * s + axis * (axis @ spoke) * (1 - c)

    def sprites(self):
        """{picture: (n, 10): the place, width, turn and height in metres and radians, the colour, a whole 1}"""
        shown = np.flatnonzero(self.live & (self.rows[:, AT['a']] > 0) & (self.rows[:, AT['new']] == 0))
        out = {}
        for i in shown:
            out.setdefault(self.pictures[i], []).append(i)
        return {name: self.rows[at][:, MOVING] / (*(METRE,) * 4, TURN / 2 / math.pi, METRE, 128, 128, 128, 128) for name, at in out.items()}


class PoolSparks:
    """The sparks of one pool; a subclass says what is launched in a step."""

    def __init__(self, tables, pictures, seed=0):
        self.seed, self.tables, self.pictures = seed, tables, pictures       # {name in ``Launcher.texture``: RGBA8, alpha 255 a whole}
        self.reset()

    def reset(self):
        self.particles, self.bursts, self.done = Particles(self.tables, self.seed), [], None
        self.near = False

    def advance(self, pool, eye, seconds, places):
        """Bring the sparks to the time ``seconds``. ``places``: (n, 3) of the pool's vertices then, metres."""
        now = int(seconds * STEPS)
        near = pool.distance(np.asarray(eye)) < ECO_REACH
        if self.done is not None and (now < self.done or now == self.done and near and not self.near):     # the latter: a clock that stands still
            self.reset()
        self.near = near
        first = now - CATCH_UP if self.done is None else max(self.done, now - CATCH_UP)
        for step in range(first, now):
            self.particles.step()
            self.launch(pool, eye, step / STEPS, places)
        self.done = now

    def launch(self, pool, eye, seconds, places):
        raise NotImplementedError


class EcoSparks(PoolSparks):
    def launch(self, pool, eye, seconds, places):
        lot, metres = self.particles.lot, np.asarray(eye)
        asked = places[int(lot() * ECO_SKIP)::ECO_SKIP][:ASKED]
        if int(lot() * ECO_CHANCE) == 0 and len(asked):
            place = asked[int(lot() * len(asked))]
            if np.linalg.norm(place - metres) < ECO_REACH:
                self.bursts.append(Burst(*self.tables.group(ECO_BURST), place * METRE))
        for burst in self.bursts:
            self.particles.spawn(burst, metres * METRE)
        self.bursts = [burst for burst in self.bursts if burst.clock < burst.left]


class WaterSparks(PoolSparks):
    def launch(self, pool, eye, seconds, places):
        if pool.deadly_at(seconds):
            tick = int(seconds * 300)
            for place in places[13 * (tick & 127) & 127::WATER_SKIP][:ASKED]:
                self.particles.launch(WATER_SPARK, place * METRE)


def read_sparks(source, kind, held, seed=0):
    """The sparks of a new pool of a kind (``pools.KINDS``), None for one without. ``held`` keeps the tables for a level's next pool."""
    make, names = {'dark-eco-pool': (EcoSparks, FILES), 'sunken-water': (WaterSparks, (WATER_FILE,))}.get(kind, (None, ()))
    if make is None:
        return None
    if make not in held:
        tables = Tables(source.moods.folder, names)
        first = [item.launcher for item in tables.group(ECO_BURST)[0]] if make is EcoSparks else [WATER_SPARK]
        pictures = {name: source.picture(name).rgba() for name in {tables.launcher(number).texture for number in first}}
        held[make] = tables, pictures
    return make(*held[make], seed)
