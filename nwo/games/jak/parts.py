"""The particles that stand in Jak and Daxter's levels: smoke, embers, bubbles, falls and birds, launched by the ``part-spawner`` actors, and those
of the vents and clusters of eco.

Follows goal_src/jak1/engine/common-obs/generic-obs.gc (``part-spawner``: its group is the actor's ``art-name``, and it launches while its bounds
are in view), the ``spawn`` method in engine/gfx/sprite/sparticle/sparticle-launcher.gc, and the kinds that the levels' own ``*-part.gc`` and
rolling-obs.gc derive from it; for the others ``vent``, ``eco-collectable`` and ``eco`` in engine/common-obs/collectables.gc
(ISC, Copyright (c) 2020-2026 OpenGOAL Team). The tables are game data, read from the install when a level is opened.

The distances in the tables count, as on the console; OpenGOAL ignores them unless its setting "PS2 particles" is on. An item of a group that
asks for what ``sparks.py`` does not know is left out and counted with its reason. A ``launcher`` shows its rays only while Jak carries blue
eco, so here it has none. The drawing is ``nwo.levels.jak_sparks``.
"""
from __future__ import annotations

from collections import Counter
import re

import numpy as np

from nwo.games.jak.goal import METRE
from nwo.games.jak.sparks import AT, BENT, CATCH_UP, STEPS, TICKS, Particles, Tables

NOTICED = 8                  # of the shortest reach in a group: how far a camera moves before the group is run anew while the clock stands still
LONGEST = 600                # steps that a group new to a picture has run before it, at most
AT_ONCE = 8                  # steps done at most for one picture while the clock runs
FARTHEST = 300.0             # metres past its bounds from which a group without a reach of its own is left out in the one world
ECO = {1: 'yellow', 2: 'red', 3: 'blue', 4: 'green'}      # of a ``pickup-type``
VENTS = {'ecovent': 'blue', 'ventblue': 'blue', 'ventred': 'red', 'ventyellow': 'yellow'}       # without a kind of its own (``fact-info``)
ECO_MIDDLE = 3276.8 / METRE  # an eco cluster's height over its place
VENT_BLOCKED, ECO_BLOCKED = 1, 1 << 18       # of an actor's options
SHUT = 'it is shut at the start of the game'
_KIND = re.compile(r'\(deftype\s+(\S+)\s+\(part-spawner\)')


class Parts:
    """The part-spawners of a level."""

    def __init__(self, tables, pictures, placed, seed=0, tint=(1.0, 1.0, 1.0)):
        """``placed``: [(a ``sparks.Group``, its place in metres)]"""
        self.tables, self.pictures, self.placed, self.seed, self.tint = tables, pictures, placed, seed, tint
        self.skipped, self.done = [], None                # (the group's number, why) of each item that is left out
        self.reset(lambda number, problem: self.skipped.append((number, str(problem))))
        states = self.particles.states
        self.drawn = np.unique(states['emitter'])         # the groups of which something is shown
        self.ages = np.zeros(len(placed), np.int64)
        for number, launcher in zip(states['emitter'], states['launcher']):
            for one in self.particles._after(launcher):
                own = one.base[AT['timer']] + one.span[AT['timer']] * one.times[AT['timer']] if one.has[AT['timer']] else 0
                self.ages[number] = max(self.ages[number], LONGEST if own < 0 else min(own // TICKS + 1, LONGEST))
        rows = self.particles.emitters
        self.spheres = np.concatenate([(rows['place'] + rows['bounds'][:, :3]) / METRE, rows['bounds'][:, 3:] / METRE], 1)
        self.always = rows['always'] | (rows['bounds'][:, 3] == 0)
        self.reach = np.zeros(len(placed))                # game units from which on no item launches
        reach = np.minimum(states['near'], np.where(states['falloff'] > 0, states['falloff'], np.inf))
        np.maximum.at(self.reach, states['emitter'], reach)
        self.notices = np.full(len(placed), np.inf)
        np.minimum.at(self.notices, states['emitter'], reach / NOTICED)

    def reset(self, refused=None):
        self.particles, self.done = Particles(self.tables, self.seed, self.tint), None
        for number, (group, place) in enumerate(self.placed):
            self.particles.add(group, np.asarray(place) * METRE, lambda _item, problem, number=number: refused and refused(number, problem))
        self.running, self.ran_at = np.zeros(len(self.placed), bool), np.full(len(self.placed), np.inf)

    def seen(self, planes):
        """Which groups are in view, by (n, 4) planes that look inward in the game's axes, metres."""
        inside = self.spheres[:, :3] @ planes[:, :3].T + planes[:, 3] >= -self.spheres[:, 3:]
        return inside.all(axis=1) | self.always

    def near(self, eye):
        """Whether a camera at ``eye``, metres, is where any group launches."""
        places = self.spheres[self.drawn]
        reach = np.minimum(self.reach[self.drawn] / METRE, FARTHEST) + places[:, 3]
        return bool((np.linalg.norm(places[:, :3] - eye, axis=1) < reach).any())

    def advance(self, eye, seconds, planes, still=True):
        """Bring the particles to the time ``seconds`` for a camera at ``eye``, metres. The groups in the first picture, and those that come into
        view or much nearer while the clock stands ``still``, have run before: as long as their particles live. Else a group starts when it comes into view.
        A clock that runs can give two pictures the same step; nothing happens between those."""
        now, seen, eye = int(seconds * STEPS), self.seen(planes), np.asarray(eye) * METRE
        if self.done is not None and now < self.done:
            self.reset()
        if not still:       # of a level that was out of reach: it starts, or goes on, from here
            self.done = now if self.done is None else max(self.done, now - AT_ONCE)
            if not self.particles.live.any() and not (seen & (np.linalg.norm(self.particles.emitters['place'] - eye, axis=1) < self.reach)).any():
                self.done, self.running = now, seen
        if self.done is None or now == self.done:
            if not still:
                return
            far = np.linalg.norm(self.particles.emitters['place'] - eye, axis=1)
            moved = np.abs(far - self.ran_at) > self.notices
            seen &= far < self.reach
            fresh = seen & (~self.running | moved)
            if fresh.any():
                self.ran_at[fresh] = far[fresh]
                self.particles.restart(fresh)
                for step in range(now - int(self.ages[fresh].max()), now):
                    self.particles.step(step * TICKS, fresh)
                    self.particles.spawn(eye, step * TICKS, fresh)
            self.running |= seen
        else:
            for step in range(max(self.done, now - CATCH_UP), now):
                self.particles.step(step * TICKS)
                self.particles.spawn(eye, step * TICKS, seen)
            self.running = seen
        self.done = now


def files(folder):
    """(the kinds of actors that are part-spawners, the files with tables of particles) of a ``goal_src/jak1`` folder."""
    kinds, names = {'part-spawner'}, []
    for path in sorted([*(folder / 'levels').rglob('*.gc'), *(folder / 'engine/common-obs').glob('*.gc')]):
        text = path.read_text(encoding='utf-8')
        kinds.update(_KIND.findall(text))
        if '(defpart' in text:
            names.append(path.relative_to(folder).as_posix())
    return kinds, names


def launches(actor, kinds):
    """(the name of the group that an actor launches, None without a name; its height over its place, metres), None for an actor that launches
    nothing known here. ValueError for one that is shut: here it is always the start of the game."""
    kind, lump = actor.get('etype'), actor.get('lump') or {}
    options, eco = lump.get('options') or 0, ECO.get((lump.get('eco-info') or (0,))[0])
    if kind in kinds:
        name = lump.get('art-name')
        return name[0] if isinstance(name, list) and name else name, 0.0
    if kind in VENTS:
        if options & VENT_BLOCKED or 'alt-actor' in lump:
            raise ValueError(SHUT)
        return f'group-part-vent-{eco or VENTS[kind]}-active', 0.0
    if kind == 'eco' and eco:
        if options & ECO_BLOCKED:
            raise ValueError(SHUT)
        return f'group-eco-{eco}', ECO_MIDDLE
    return None


def read_parts(source, stem, light, rows, held=None):
    """(``Parts`` or None without any, {why: number of actors of which something is left out}, number of actors) for the actors ``rows`` of a level file.
    ``held`` keeps the tables for the next level."""
    held = {} if held is None else held
    if 'files' not in held:
        held['files'] = files(source.moods.folder)
    kinds, names = held['files']
    count, why, asked, placed = 0, Counter(), [], []
    for actor in rows:
        try:
            found = launches(actor, kinds)
        except ValueError as problem:
            found = None
            why[str(problem)] += 1
            count += 1
        if found is not None:
            asked.append((actor, *found))
    count += len(asked)
    if not asked:
        return None, why, count
    if 'tables' not in held:
        held['tables'] = Tables(source.moods.folder, names)
    tables, groups = held['tables'], {}
    for actor, name, up in asked:
        if name not in groups:
            try:
                groups[name] = tables.group(name)
            except (KeyError, ValueError) as problem:
                groups[name] = 'it names no group' if name is None else f'the source has no {name}' if isinstance(problem, KeyError) else str(problem)
        if isinstance(groups[name], str):
            why[groups[name]] += 1
        else:
            x, y, z = actor['trans'][:3]
            placed.append((groups[name], (x, y + up, z)))
    if not placed:
        return None, why, count
    found = Parts(tables, {}, placed, tint=light.motes)
    why.update(reason for _number, reason in set(found.skipped))
    for look in tables.looks:
        if look == BENT:
            continue
        found.pictures.setdefault(look[0], source.picture(look[0]).rgba())
    return found, why, count
