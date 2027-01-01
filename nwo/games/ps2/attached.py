"""The objects that the code of Up Your Arsenal's levels makes as they start: the upper half of a soldier, what an enemy holds, and the parts that
stand where a level does not list them.

Measured in the running levels (USA disc, SCUS_973.53). What goes with a point of another's model takes its place and its turn, to a thousandth of a
unit (``HELD``). What stays where it is made is in ``data/rac3.starts`` (``makes``).
"""
from __future__ import annotations


import numpy as np

from nwo.games.ps2 import ambient, anim, kinds, later, moby, spawned, world

# {the class placed by the level: (the class its code makes, the point of the first that it goes with[, its size where that is not the first's])}
HELD = {5669: (5648, 0), 7682: (5648, 0), 6886: (6593, 0), 5785: (5787, 0), 7679: (7680, 0), 5861: (6478, 0), 6969: (7310, 4, 1.0)}


class Frames(spawned.Moving):
    """``Moving`` that also gives how the points are turned. ``idle``: (sequence, whether it runs) of those that ``found`` says nothing of."""

    def __init__(self, level, number, rows, points, things, idle=None):
        super().__init__(level, number, rows, points, things)
        self.idle = idle if idle and idle[0] in self.offsets else (min(self.offsets), True)

    def frames(self, slot):
        """((F, P, 4, 3): the axes and the place of each point in the model, in the games' axes, the ticks of all)."""
        if slot not in self.kept:
            keys = anim.read(self.blob, self.offsets[slot], len(self.skeleton['joints']), self.game, self.skeleton['inherits'])
            rig = anim.rig(self.skeleton, anim.own_joints(keys, self.skeleton['joints']))
            _fps, q, t, s = anim.pose(keys, rig)
            worlds = anim.worlds(q, t, s, [j['parent'] for j in rig['joints']])[:, self.joints]
            back = np.argsort(moby.AXES)
            turns = worlds[..., :3, :3][..., back, :][..., back].swapaxes(-1, -2)
            self.kept[slot] = np.concatenate([turns, worlds[..., None, :3, 3][..., back]], -2), max(keys.ticks, 1.0)
        return self.kept[slot]

    def played(self, what, clock):
        if getattr(what, 'plays', None) is None:
            return self.pose(self.idle[0], clock * ambient.TICK * self.idle[1])
        return super().played(what, clock)

    def __call__(self, clock, on=None):
        """(n, P, 4, 3): where the points are in the level; their axes are one long."""
        places, axes = self.where(clock * ambient.TICK)
        on = np.arange(len(self.rows)) if on is None else on
        own = np.stack([self.played(self.found.get(self.rows[k]), clock) for k in on])
        out = np.einsum('npij,njk->npik', own, axes[on])
        out[:, :, 3] += places[on, None]
        size = np.linalg.norm(out[:, :, :3], axis=-1, keepdims=True)
        out[:, :, :3] /= np.maximum(size, 1e-9)
        return out


class Held(spawned.Group):
    """What goes with a point of each of ``things``, which are of one class."""

    def __init__(self, level, things, idle, zone):
        number, (made, point, *size) = things[0]['number'], HELD[things[0]['number']]
        self.frames, self.zone = Frames(level, number, [o['index'] for o in things], [point], things, idle), zone
        self.sizes = np.array([size[0] if size else o['scale'] for o in things])[:, None, None]
        found = self.frames.found
        self.moves = self.frames.idle[1] or any(isinstance(found.get(o['index']), ambient.Moves) for o in things)
        super().__init__(made, self.at(0.0, None)[0], things)
        blob = level.block(next(row[1] for row in level.classes('moby') if row[0] == made))
        self.slot, self.paces = self.frames.idle, np.ones(len(things))      # it plays the sequence of the same number, if it has it
        if self.slot[0] not in dict(anim.sequence_offsets(blob)):
            self.slot = None

    def at(self, clock, _eye):
        found = self.frames(clock)[:, 0]
        found[:, :3] *= self.sizes
        there = np.isfinite(found).all(axis=(1, 2))
        return np.where(there[:, None, None], found, 0.0), there.astype(float)


class Standing(spawned.Group):
    """Objects of one class that stay where they are made. ``rows``: (size, x, y, z and the turns about X, Y and Z) of each."""

    def __init__(self, number, slot, rows, zone):
        rows = np.array(rows, np.float64)
        super().__init__(number, world.euler_columns(rows[:, 1:4], rows[:, 4:], rows[:, 0])[:, :, :3])
        self.slot, self.zone = (slot, True), zone
        self.paces = np.ones(len(rows))


def made(level):
    """[``spawned.Group``] of a level of Up Your Arsenal, one for each class and each zone of the viewer."""
    if level.game != 'rac3':
        return []
    there = {number for number, start, *_rest in level.classes('moby') if start > 0}
    starts, known, groups = later.starts(level), kinds.load(level.game), {}
    for o in later.Room(level).objects:
        if o['number'] in HELD and o['number'] in there and HELD[o['number']][0] in there:
            groups.setdefault((o['number'], later.zone(level, o, known)), []).append(o)
    found = [Held(level, things, starts.idles.get(number), zone) for (number, zone), things in sorted(groups.items())]
    return found + [Standing(number, slot, rows, kinds.zone(known.get(number, kinds.MOBYS), -1))
                    for (number, slot), rows in sorted(starts.makes.items()) if number in there]


__all__ = ['HELD', 'Held', 'Standing', 'made']
