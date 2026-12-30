"""The particles that stand in Jak and Daxter's levels: smoke, embers, bubbles, falls and birds, launched by the ``part-spawner`` actors.

Follows goal_src/jak1/engine/common-obs/generic-obs.gc (``part-spawner``: its group is the actor's ``art-name``, and it launches while its bounds
are in view), the ``spawn`` method in engine/gfx/sprite/sparticle/sparticle-launcher.gc, and the kinds that the levels' own ``*-part.gc`` and
rolling-obs.gc derive from it (ISC, Copyright (c) 2020-2026 OpenGOAL Team). The tables are game data, read from the install when a level is opened.

The distances in the tables count, as on the console; OpenGOAL ignores them unless its setting "PS2 particles" is on. An item of a group that
asks for what ``sparks.py`` does not know is left out and counted with its reason. The drawing is ``nwo.levels.jak_sparks``.
"""
from __future__ import annotations

from collections import Counter
import re

import numpy as np

from nwo.games.jak.goal import METRE
from nwo.games.jak.sparks import AT, CATCH_UP, STEPS, TICKS, Particles, Tables

NOTICED = 8                  # of the shortest reach in a group: how far a camera moves before the group is run anew while the clock stands still
LONGEST = 600                # steps that a group new to a picture has run before it, at most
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

    def advance(self, eye, seconds, planes):
        """Bring the particles to the time ``seconds`` for a camera at ``eye``, metres. The groups in the first picture, and those that come into
        view or much nearer while the clock stands still, have run before: as long as their particles live. Else a group starts when it comes into view."""
        now, seen, eye = int(seconds * STEPS), self.seen(planes), np.asarray(eye) * METRE
        if self.done is not None and now < self.done:
            self.reset()
        if self.done is None or now == self.done:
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


def read_parts(source, stem, light, rows):
    """(``Parts`` or None without any, {why: number of actors of which something is left out}, number of actors) for the actors ``rows`` of a level file."""
    kinds, names = files(source.moods.folder)
    actors, why, placed = [row for row in rows if row.get('etype') in kinds], Counter(), []
    if not actors:
        return None, why, 0
    tables, groups = Tables(source.moods.folder, names), {}
    for actor in actors:
        name = (actor.get('lump') or {}).get('art-name')
        name = name[0] if isinstance(name, list) and name else name
        if name not in groups:
            try:
                groups[name] = tables.group(name)
            except (KeyError, ValueError) as problem:
                groups[name] = 'it names no group' if name is None else f'the source has no {name}' if isinstance(problem, KeyError) else str(problem)
        if isinstance(groups[name], str):
            why[groups[name]] += 1
        else:
            placed.append((groups[name], actor['trans'][:3]))
    if not placed:
        return None, why, len(actors)
    found = Parts(tables, {}, placed, tint=light.motes)
    why.update(reason for _number, reason in set(found.skipped))
    for look in tables.looks:
        found.pictures.setdefault(look[0], source.picture(look[0]).rgba())
    return found, why, len(actors)
