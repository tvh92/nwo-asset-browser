"""What the objects of Going Commando's levels give off: sparks, rays, smoke and jets, made as the level is shown and without running it.

Read as disassembly from the level programs of the USA disc (v2.00); the comments give the level and the address of each function. The
kinds of particle move as Ratchet & Clank's do, so ``particles`` moves them. As there, every object does what it does whose particles
could be seen, and what waits for the player does nothing.
"""
from __future__ import annotations

import struct
import types

import numpy as np

from nwo.games.ps2 import ambient, anim, kinds, liquids, moby, moby_motion, particles, spawned
from nwo.games.ps2.effects import TICK

RED, YELLOW, BLUE = (0xCF0000FF, 0x000000CF), (0x6000FFFF, 0x00000080), (0xEFFF7F4F, 0x00FF0000)    # the first and the last colour of a jet
ALWAYS = 0xFFFFFFFF               # -1, in settings: nothing to wait for


def columns(o, found):
    """(4, 4): where an object is when the level starts. ``found``: ``ambient.movements`` of the level."""
    what = found.get(o['index'])
    return ambient._columns(o) if what is None else what.columns()


class Fixed(particles.Emitter):
    """Objects that stay where they are; ``axes`` are one long."""

    def __init__(self, level, things):
        found = ambient.movements(level)[0]
        self.stand = np.array([columns(o, found) for o in things])
        super().__init__(self.stand[:, 3, :3])
        self.axes = spawned.unit(self.stand[:, :3, :3])


class Crystals(Fixed):
    """Class 4551 (level 19, 0x4245A0): four turning rays above a crystal, all in step, and sparks that stray from it."""

    reach, ABOVE, COLOURS = 64.0, 1.5, (0x40FF4040, 0x10FF4040)

    def __init__(self, level, things):
        super().__init__(level, things)
        self.places = self.places + self.axes[:, 2] * self.ABOVE

    def tick(self, e, on):
        time = e.now & 255
        turns = np.array([time, 255 - time, time * 2, 255 - time * 2]) & 255
        shares = np.abs(0.5 - (255 - (time + 20 * np.arange(4) & 255)) / 255)
        away = particles.along(self.places[on] - e.eye, 1)[:, None] * (particles.BEHIND + particles.APART * np.arange(4))[:, None]
        e.make(59, len(on) * 4, colour=np.tile(particles.tween(*self.COLOURS, shares), len(on)), life=2, size=np.tile(np.arange(3, 7), len(on)) * particles.UNIT,
               position=(self.places[on][:, None] + away).reshape(-1, 3), far=64, near=0.25, texture=e.pictures(particles.RAY_LIST)[0], spin=np.tile(turns, len(on)))
        now = on[e.random.integers(0, 4, len(on)) == 0]
        sparkle(e, self.places[now], (0x50804040, 0x40804040), (1.0, 0.6))


def sparkle(e, places, colours, sizes):
    """A bright spark and three that stray from it."""
    speed = particles.strays(e, len(places), TICK, 2 * TICK)
    particles.glints(e, places, speed, colours[0], 60, sizes[0])
    for _ in range(3):
        speed = speed + particles.strays(e, len(places), 0, 0.333 * TICK)
        particles.glints(e, places, speed, colours[1], 60, sizes[1])


class Bolts(particles.Rays):
    """Class 1134, the Platinum Bolt (level 20, 0x3C0A88 and 0x3C0F10): the rays and sparks of Ratchet & Clank's gold bolt in other colours, about the
    middle of its model as it turns."""

    def __init__(self, level, things):
        super().__init__(things, colours=(0x50807070, 0x20404020))
        self.where = ambient.Where(things, ambient.movements(level)[0])
        blob = level.block(next(start for number, start, *_rest in level.classes('moby') if number == ambient.BOLT))
        offsets = dict(anim.sequence_offsets(blob))
        y, z, x, _radius = moby_motion.sphere(blob, offsets[min(offsets)], moby.header(blob)['scale'])
        self.middle = np.array([x, y, z])

    def tick(self, e, on):
        places, axes = self.where(e.now)
        self.places = places + self.middle @ axes
        super().tick(e, on)
        sparkle(e, self.places[on[e.random.integers(0, 40, len(on)) == 0]], (0x50808080, 0x40807070), (0.5, 0.3))


class Nodes(Fixed):
    """Class 803, the Swingshot Node (level 9, 0x39D618): soft lights that go through it, from one side and from the other in turn. The game
    turns the node to its camera; here it stays as the level places it."""

    reach = 64.0

    def tick(self, e, on):
        if e.now & 1:
            side = self.axes[on, 1] * (-1 if e.now & 4 else 1)
            particles.glints(e, self.places[on] + side, side * (-2 / 30), 0x60408080, 30, 1.25)


class Jointed(particles.Emitter):
    """Objects that give something off at points of their model, which plays its clip."""

    def __init__(self, level, things, points):
        super().__init__([o['position'] for o in things])
        reader = types.SimpleNamespace(level=level)
        self.points = [spawned.Joints(reader, things, point) for point in points]
        self.axes = particles.turned([o['rotation'] for o in things])


class Tanks(Jointed):
    """Class 3260, the Megacorp Hover Tank (level 9, 0x3EAF10): three jets below it and two behind."""

    reach = 320.0

    def __init__(self, level, things):
        super().__init__(level, things, range(3, 8))

    def tick(self, e, on):
        r, count = e.random, len(on)
        for point, spots in enumerate(self.points, 3):
            below = point >= 5
            way = np.tile((0.0, 0.0, 1.0), (count, 1)) if below else self.axes[on, 0]
            places, speeds = spots(e.now * TICK)[on], way * -r.uniform(4.5, 5.5, (count, 1)) * TICK
            colours, life, size = (RED, (18, 23), 180 if below else 50) if e.now & 1 else (YELLOW, (20, 25), 350 if below else 100)
            particles.trails_of(e, places, speeds, *colours, r.integers(*life, count), size, -10)
            size = r.integers(20, 91, count) if below else r.integers(10, 26, count)
            particles.trails_of(e, places, speeds, *BLUE, r.integers(10, 16, count), size, -size)


class Smoking(Jointed):
    """Class 4092 (level 3, 0x41F680): two puffs of smoke a tick, which sink."""

    reach = 224.0

    def __init__(self, level, things):
        super().__init__(level, things, (4,))

    def tick(self, e, on):
        r, count = e.random, len(on)
        for life in (5, 10):          # the second keeps the life its kind starts with, but goes by the first one's
            p = e.make(23, count, colour=0xFF204080, life=life, size=105000.0, far=224, blend=particles.ADDED,
                       position=self.points[0](e.now * TICK)[on] + (0, 0, 0.1) + r.uniform(-0.1, 0.1, (count, 3)))
            p.w[:, 8], p.i[:, 9], p.b[:, 0x2A], p.b[:, 0x2B] = 0xDF204080, 2, 0xDF, 5
            p.b[:, 0x28] = r.integers(-16, 17, count) & 255
            p.f[:, 11], p.f[:, 14] = r.uniform(0.9, 1.0, count), -0.02


class Sparking(Fixed):
    """Class 2198 (level 3, 0x3C26E8): now and then twelve sparks that fly from it and fall."""

    SPOT, WAY, SPEEDS, PULL, EVERY = (0.5, 0.15, 0.6), (1.0, 0.3, 0.1), (2.0, 4.0), 15.0, (20, 41)

    def __init__(self, level, things):
        super().__init__(level, things)
        self.side = np.ones(len(things))
        self.wait = np.random.default_rng(len(things)).integers(1, self.EVERY[1], len(things))

    def tick(self, e, on):
        now, r = self.due(on), e.random
        if not len(now):
            return
        self.wait[now] = r.integers(*self.EVERY, len(now))
        self.side[now] *= -1
        many, count = np.repeat(now, 12), len(now) * 12
        x, y, z = spawned.unit(np.array(self.WAY))
        ends = [np.column_stack([np.full(count, x), y * side * self.side[many], np.full(count, z)]) * speed * TICK for side, speed in zip((1, -1), self.SPEEDS)]
        turn = self.axes[many]
        speed = np.einsum('nj,njk->nk', ends[0] + (ends[1] - ends[0]) * r.random((count, 1)), turn)
        times = [(ticks * share).astype(np.int64) for share in [r.uniform(0.7, 1.3, count)] for ticks in (10, 40, 10)]
        first = np.column_stack([speed, r.uniform(0.1, 0.2, count)])
        second = first - np.outer(sum(times) * self.PULL * TICK * TICK, (0, 0, 1, 0))
        particles.sparks(e, self.places[many] + np.einsum('j,njk->nk', np.array(self.SPOT), turn), first, second,
                         [particles.tween(0x80000080, 0x80008080, r.random(count)), particles.tween(0x00000080, 0x00008080, r.random(count))], times, 0x1003C)


GIVERS = {4551: Crystals, 1134: Bolts, 803: Nodes, 3260: Tanks, 4092: Smoking, 2198: Sparking}


def waits(o):
    """Whether a Swingshot Node hides until something is done."""
    return o['number'] == 803 and len(o['settings']) >= 0x40 and {*struct.unpack_from('<I', o['settings'], 0x30), *struct.unpack_from('<I', o['settings'], 0x3C)} != {ALWAYS}


def made(level):
    """[the particles that the objects of a level of Going Commando give off], or []. They go with the zones of the viewer that the objects are in."""
    if level.game != 'rac2':
        return []
    known, groups = kinds.load(level.game), {}
    for o in liquids.later_objects(level):
        if o['number'] in GIVERS and not waits(o):
            groups.setdefault((o['number'], kinds.zone(known.get(o['number'], kinds.MOBYS), o['mission'])), []).append(o)
    if not groups:
        return []
    found, lists = [], {}
    for (number, zone), things in sorted(groups.items()):
        emitter = GIVERS[number](level, things)
        emitter.number = number, zone
        found.append(emitter)

    def pictures(kind):
        if kind not in lists:
            lists[kind] = liquids.particle_textures(level, kind, 10)
        return lists[kind]
    out = particles.Particles(found, pictures)
    out.belongs = {emitter.number: emitter.number[1] for emitter in found}
    return [out]


__all__ = ['GIVERS', 'made']
