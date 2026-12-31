"""The objects Ratchet & Clank's levels make when they start, besides those their gameplay files place: where they stand and how they
move, without running the game.

Written by hand from Lombyte's decompilation of this very disc (https://github.com/lombyte-project/Lombyte, GPL-3.0); the
comments name its files, from ``src/overlays/``. Left out: what is there only in a fight, by what the player does or in a cutscene,
and characters, crates, pickups and what they carry.

``made(level)`` gives ``Group``s, one per class and maker. ``Group.at(clock, eye)`` gives where its objects are at the level's time.
An object hangs on the object that makes it where the gameplay file places that one: the viewer does not move the makers along
their paths. Where the game copies Ratchet's light and colour, an object takes its maker's here. ``owners``: the classes of the
characters a group belongs to, for leaving it out with them.
"""
from __future__ import annotations

import collections
import math
import struct

import numpy as np

from nwo.games.ps2 import anim, effects, liquids, moby, moby_motion, world

GADGEBOT = 857
WHITE = (0x40, 0x40, 0x40)               # the colour of an object that is given none
MIRROR = np.array([1.0, -1.0, 1.0])      # flag 0x8000: the model's second axis turned around


def unit(vectors):
    length = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return np.divide(vectors, length, out=np.zeros_like(vectors, float), where=length > 0)


def on_ground(r, things, up=1.0, down=4.0):
    """[(object, its place put on the ground below it)] of objects whose code does so when they start. ``r``: ``glows.Reader``."""
    found = []
    for thing in things:
        x, y, z = thing['position']
        ground = r.collision.highest(x, y, z + up, z - down) if r.collision else None
        found.append((thing, (x, y, z if ground is None else ground)))
    return found


def matrix(place, rotation, scale=1.0, mirrored=False):
    """(4, 3): the axes, a row each, and the place."""
    out = world.euler_columns(np.array([place], np.float64), np.array([rotation], np.float64), np.array([scale]))[0, :, :3]
    if mirrored:
        out[:3] *= MIRROR[:, None]
    return out


def whole(matrices):
    """(..., 4, 3) matrices with their fourth column."""
    return np.concatenate([matrices, np.broadcast_to(np.array([[0.0], [0], [0], [1]]), (*matrices.shape[:-1], 1))], -1)


def own(thing, scale=1.0):
    return matrix(thing['position'], thing['rotation'], scale)


def shared(level, name, make):
    """What two makers of a level's effects ask for, made once, so that they go together."""
    kept = level.__dict__.setdefault('shared', {})
    if name not in kept:
        kept[name] = make()
    return kept[name]


# -- joints ------------------------------------------------------------------------------------------------

POINTS = 0x1C                            # a class's points: a count and an offset each to (u16 joints, u16, the joints down to it)


def point_joint(blob, point):
    """The joint a point of a class sits on."""
    at = struct.unpack_from('<i', blob, POINTS)[0]
    if at <= 0 or not 0 <= point < struct.unpack_from('<i', blob, at)[0]:
        raise ValueError(f'the class has no point {point}')
    at = struct.unpack_from('<i', blob, at + 4 + point * 4)[0]
    return blob[at + 3 + struct.unpack_from('<H', blob, at)[0]]


class Joints:
    """Where a point of objects of one class is as they move: the sequence the viewer shows them in (``moby_motion``), at its
    clock."""

    def __init__(self, r, things, point, blob=None):
        number, level = things[0]['number'], r.level
        if blob is None:
            blob = level.block(next(row[1] for row in level.classes('moby') if row[0] == number))
        skeleton, joint = moby.skeleton(blob, level.game), point_joint(blob, point)
        self.matrices = np.stack([own(thing, thing['scale']) for thing in things])
        self.rate, offsets = 0.0, dict(anim.sequence_offsets(blob))
        if offsets:
            slot, whose = moby_motion.choice(level.game, number, sorted(offsets), True)
            keys = anim.read(blob, offsets[slot], len(skeleton['joints']), level.game, skeleton['inherits'])
            rig = anim.rig(skeleton, anim.own_joints(keys, skeleton['joints']))
            fps, q, t, s = anim.pose(keys, rig)
            frames = anim.worlds(q, t, s, [j['parent'] for j in rig['joints']])[:, joint]
            if whose == moby_motion.ASSUMED and not moby_motion.closes(keys, skeleton['scale'] / moby.UNITS):
                frames = frames[:1]
            self.rate = fps
        else:
            frames = skeleton['binds'][None, joint]
        back = np.argsort(moby.AXES)                         # from the viewer's axes to the games', a row an axis
        self.turns, self.places = frames[:, :3, :3][:, back][:, :, back].transpose(0, 2, 1), frames[:, :3, 3][:, back]

    def _now(self, values, clock):
        at = clock * self.rate % len(values)
        first = int(at)
        return values[first] + (values[(first + 1) % len(values)] - values[first]) * (at - first)

    def __call__(self, clock):
        """The point's (n, 3) places."""
        return self._now(self.places, clock) @ self.matrices[:, :3, :3] + self.matrices[:, 3, :3]

    def frames(self, clock):
        """Its (n, 4, 3) matrices, their axes one long."""
        turn = unit(self._now(self.turns, clock) @ self.matrices[:, :3, :3])
        return np.concatenate([turn, self(clock)[:, None]], 1)


class Moving:
    """Where points of placed objects of one class are as ``ambient.movements`` has the objects move and ``walkers.Playing`` says what
    they play; one that says nothing plays its first sequence. ``rows``: which of the level's objects, ``things``: these themselves;
    ``offsets``: how far from each point along its joint's own axes, in the games' order."""

    def __init__(self, level, number, rows, points, things=None, offsets=None):
        from nwo.games.ps2 import ambient
        blob = level.block(next(row[1] for row in level.classes('moby') if row[0] == number))
        self.found = ambient.movements(level)[0]
        if things is None:
            objects = liquids.objects(level.gameplay())
            things = [dict(objects[i], index=i) for i in rows]
        self.rows, self.where = rows, ambient.Where(things, self.found)
        self.blob, self.game, self.skeleton = blob, level.game, moby.skeleton(blob, level.game)
        self.joints, self.offsets, self.kept = [point_joint(blob, point) for point in points], dict(anim.sequence_offsets(blob)), {}
        self.beside = np.zeros((len(points), 3)) if offsets is None else np.array(offsets, np.float64)[:, moby.AXES]

    def frames(self, slot):
        """((F, P, 3) places in the model, the ticks of all) of a sequence."""
        if slot not in self.kept:
            keys = anim.read(self.blob, self.offsets[slot], len(self.skeleton['joints']), self.game, self.skeleton['inherits'])
            rig = anim.rig(self.skeleton, anim.own_joints(keys, self.skeleton['joints']))
            _fps, q, t, s = anim.pose(keys, rig)
            worlds = anim.worlds(q, t, s, [j['parent'] for j in rig['joints']])[:, self.joints]
            places = worlds[..., :3, 3] + np.einsum('fpij,pj->fpi', worlds[..., :3, :3], self.beside)
            self.kept[slot] = places[:, :, np.argsort(moby.AXES)], max(keys.ticks, 1.0)
        return self.kept[slot]

    def pose(self, slot, at):
        frames, ticks = self.frames(slot)
        place = at / ticks % 1.0 * len(frames)
        low = int(place) % len(frames)
        return frames[low] + (frames[(low + 1) % len(frames)] - frames[low]) * (place % 1.0)

    def played(self, what, clock):
        plays, tick = getattr(what, 'plays', None), (clock + getattr(what, 'start', 0.0)) * 60
        if plays is None:
            return self.pose(min(self.offsets), clock * 60)
        if isinstance(plays, tuple):
            return self.pose(plays[0], plays[1] + tick * plays[2])
        first, last = what.span

        def held(row):
            slot, at, before, share = plays[row]
            now = self.pose(slot, at)
            return now if before < 0 else held(before) * (1 - share) + now * share
        return held(min(first + int(tick % (last - first)), len(plays) - 1))

    def __call__(self, clock, on=None):
        """(n, P, 3). ``on``: the numbers of those asked for, all without it."""
        places, axes = self.where(clock * 60)
        on = np.arange(len(self.rows)) if on is None else on
        return np.stack([self.played(self.found.get(self.rows[k]), clock) for k in on]) @ axes[on] + places[on, None]


# -- groups --------------------------------------------------------------------------------------------------

class Group:
    """Objects of class ``number``: ``matrices`` (n, 4, 3) in the games' axes, over the class's own scale; ``colours`` and
    ``selects`` say how each is lit."""

    moves, owners = False, ()
    paces = None        # how fast each plays its sequence, for a class that keeps moving
    starts = lasts = None   # for each when it starts, as a share of the sequence, and how many seconds that takes at pace 1

    def __init__(self, number, matrices, makers=None):
        self.number, self.matrices = number, np.asarray(matrices, np.float64).reshape(-1, 4, 3)
        count = len(self.matrices)
        makers = [makers[k * len(makers) // count] for k in range(count)] if makers else [None] * count
        self.colours = [maker['colour'] if maker else WHITE for maker in makers]
        self.selects = [maker['select'] if maker else 0 for maker in makers]

    def at(self, _clock, _eye):
        """(matrices, alphas)."""
        return self.matrices, np.ones(len(self.matrices))

    def rows(self, clock, eye):
        """What the viewer keeps of each object, as ``live_effects.Effects.set_objects`` takes it."""
        matrices, alphas = self.at(clock, eye)
        found = world.rows(whole(matrices))
        found[:, 3], found[:, 7], found[:, 11] = np.arange(len(found)), alphas, 0.0
        return found.astype(np.float32)


class Turning(Group):
    """shared/props/energy_sphere.c: they turn about the three axes at once."""

    moves, RATES = True, np.radians([580.0, 180.0, 140.0])

    def __init__(self, number, places, scale, seed=1):
        self.places, self.scale = np.array(places, np.float64), scale
        self.turns = np.random.default_rng(seed).uniform(-math.pi, math.pi, (len(places), 3))
        super().__init__(number, self.at(0.0, None)[0])

    def at(self, clock, _eye):
        found = world.euler_columns(self.places, self.turns + self.RATES * clock, np.full(len(self.places), self.scale))[:, :, :3]
        return found, np.ones(len(found))


class Gunners(Group):
    """l13/mobys/blarg_gunner.c: who sits in each Blarg turret, as large as that, and plays its idle at a pace of its own."""

    owners = (29,)

    def __init__(self, things, seed=1):
        super().__init__(36, [own(thing, 1.5) for thing in things], things)
        random = np.random.default_rng(seed)
        self.paces, self.starts = random.uniform(0.8, 1.2, len(things)), random.random(len(things))


class Treads(Group):
    """l05/mobys/extermitank.c, classes 872 and 873: the wheels of each tank on one side, which go with it."""

    moves, owners = True, (625,)

    def __init__(self, number, things, where):
        super().__init__(number, [own(thing) for thing in things], things)
        self.where = where

    def at(self, clock, _eye):
        places, axes = self.where(clock * 60)
        found = np.nan_to_num(np.concatenate([axes, places[:, None]], 1))
        return found, np.isfinite(places[:, 0]).astype(float)


class Halos(Group):
    """shared/vendor/vendor.c: what hovers above a vendor and grows as the camera, which stands for Ratchet, comes near."""

    moves = True
    OPEN, SHUT, RATE, SIZE, HIGH = (16.0, 8.0), (18.0, 10.0), 6.0, 2.5, 2.95

    def __init__(self, things):
        super().__init__(1143, [matrix(np.add(thing['position'], (0, 0, self.HIGH)), (0, 0, 0)) for thing in things])
        self.near, self.size, self.clock = np.zeros(len(things), bool), np.zeros(len(things)), None
        self.places = np.array([thing['position'] for thing in things])

    def at(self, clock, eye):
        away = np.stack([np.linalg.norm((self.places - eye)[:, :2], axis=1), np.abs(self.places[:, 2] - eye[2])], -1)
        self.near = np.where(self.near, (away <= self.SHUT).all(1), (away <= self.OPEN).all(1))
        gone = 0.0 if self.clock is None else min(max(clock - self.clock, 0.0), 0.1)
        self.clock = clock
        self.size = np.clip(self.size + np.where(self.near, self.RATE, -self.RATE) * gone, 0.0, 1.0)
        found = self.matrices.copy()
        found[:, :3] *= np.maximum(self.size, 1e-4)[:, None, None] * self.SIZE
        return found, (self.size > 0).astype(float)


class Movers(Group):
    """l03/mobys/path_mover_spawner.c, path_mover.c: a row that moves along a path, a new one at its start every 2.9 units."""

    moves, SPEED, APART = True, 3.0, 2.9

    def __init__(self, number, paths, makers):
        self.paths = []
        for path in paths:
            step = np.linalg.norm(path[1] - path[0])
            way = path[-1] - path[0]
            count = max(1, math.ceil((len(path) - 2) * step / self.APART))
            self.paths.append((path, step, count, matrix((0, 0, 0), (0, 0, math.atan2(way[1], way[0])))[:3]))
        self.counts = [count for _path, _step, count, _turn in self.paths]
        super().__init__(number, self.at(0.0, None)[0])
        self.colours = [maker['colour'] for maker, count in zip(makers, self.counts) for _ in range(count)]
        self.selects = [maker['select'] for maker, count in zip(makers, self.counts) for _ in range(count)]

    def at(self, clock, _eye):
        found, shown = [], []
        for path, step, count, turn in self.paths:
            along = (np.arange(count) * self.APART + clock * self.SPEED % self.APART) / step
            first = np.minimum(along.astype(int), len(path) - 2)
            places = path[first] + (path[first + 1] - path[first]) * (along - first)[:, None]
            found.append(np.concatenate([np.broadcast_to(turn, (count, 3, 3)), places[:, None]], 1))
            shown.append(along < len(path) - 2)
        return np.concatenate(found), np.concatenate(shown).astype(float)


class Swarms(Group):
    """l04/mobys/butterfly_swarm.c: butterflies that follow the invisible middle of their swarm, which moves along a path while one of
    them is near it. They keep apart and stay above the ground; the game also turns them away from walls, which is left out."""

    moves = True
    TICKS, MOST = 60.0, 6
    NEAR, APART, PUSH, LEAN, FLAT = 10.0, 1.0, 1.694, 0.003, 1.056
    CATCH, FLOOR = 3.0, 0.25                                # how near its middle starts to move; how high over the ground

    def __init__(self, r, makers, seed=1):
        random = self.random = np.random.default_rng(seed)
        self.collision, self.counts, self.paths, self.legs, speeds, middles = r.collision, [], [], [], [], []
        for maker in makers:
            count, _set, _angle, radius, way = struct.unpack_from('<2i2fi', maker['settings'], 0x90)
            if way < 0:
                raise ValueError('a swarm without a path')
            self.counts.append(count)
            self.paths.append(path(r.gameplay, way))
            middles.append(maker['position'])
            speeds += [radius * 7.753 / 1800] * count
        self.of, self.middles, total = np.repeat(np.arange(len(makers)), self.counts), np.array(middles, np.float64), sum(self.counts)
        self.legs, self.clock = [0] * len(makers), None
        pace = (random.uniform(0.6, 1.2, total) + 1.0) * 0.5
        self.paces = pace * 2.0 - 1.0
        self.speed, self.turn = np.array(speeds) * pace, np.array(speeds) * pace * 0.05 * pace
        self.pull = np.array(self.counts)[self.of] * 2.073
        spread = unit(random.normal(size=(total, 3))) * random.uniform(0.6, 0.9, (total, 1))
        self.places, self.going, self.lean = self.middles[self.of] + spread, np.zeros((total, 3)), np.zeros((total, 3))
        self.left, self.sizes = np.zeros(total, int), random.uniform(0.7, 1.3, total)
        self.yaws, self.ticks = random.uniform(-math.pi, math.pi, total), 0
        super().__init__(85, self._matrices())
        self.colours, self.selects = [makers[k]['colour'] for k in self.of], [makers[k]['select'] for k in self.of]

    def _matrices(self):
        turns = np.stack([self.yaws * 0, self.yaws * 0, self.yaws], -1)
        return world.euler_columns(self.places, turns, self.sizes)[:, :, :3]

    def _lead(self):
        """Move the middles along their paths."""
        for k, way in enumerate(self.paths):
            nearest = np.linalg.norm((self.places[self.of == k] - self.middles[k])[:, :2], axis=1).min(initial=self.CATCH)
            leg = self.legs[k]
            start, end = way[leg], way[(leg + 1) % len(way)]
            step = unit(end - start)
            along = float((self.middles[k] - start) @ step) + self.CATCH - nearest
            if along > np.linalg.norm(end - start):
                along -= np.linalg.norm(end - start)
                leg = self.legs[k] = (leg + 1) % len(way)
                start, step = way[leg], unit(way[(leg + 1) % len(way)] - way[leg])
            self.middles[k] = start + step * along

    def _tick(self):
        self._lead()
        away = self.places[:, None] - self.places[None]
        far = np.linalg.norm(away, axis=-1)
        near = (self.of[:, None] == self.of) & (far <= self.NEAR) & ~np.eye(len(far), dtype=bool)
        close = near & (far < self.APART)
        toward = self.middles[self.of] - self.places
        force = toward * (np.linalg.norm(toward, axis=1) ** 2 * self.pull)[:, None]
        force += (away * np.where(near, self.PUSH / np.maximum(far, 1e-3) ** 3, 0.0)[..., None]).sum(1)
        steer = unit(force) * self.turn[:, None]
        steer[:, 2] /= self.FLAT
        self.left -= 1
        new = np.flatnonzero(self.left <= 0)
        self.left[new] = self.random.integers(45, 90, len(new))
        self.lean[new] = self.random.uniform(-self.LEAN / 2, self.LEAN / 2, (len(new), 3))
        steer += self.lean
        for k in np.flatnonzero(close.any(1)):
            steer[k] = unit(away[k, close[k].argmax()]) * self.turn[k]
        self.going = unit(self.going + steer) * self.speed[:, None]
        self.going[:, 2] /= self.FLAT
        self.places = self.places + self.going
        self.yaws = np.arctan2(self.going[:, 1], self.going[:, 0]) + math.pi
        self.ticks += 1
        if self.collision and self.ticks % 4 == 0:
            for place in self.places:
                ground = self.collision.highest(place[0], place[1], place[2] + 1.0, place[2] - self.FLOOR)
                if ground is not None and place[2] < ground + self.FLOOR:
                    place[2] = ground + self.FLOOR

    def at(self, clock, _eye):
        if self.clock is None or not 0 <= clock - self.clock <= self.MOST / self.TICKS:
            self.clock = clock
        while clock - self.clock >= 1 / self.TICKS:
            self._tick()
            self.clock += 1 / self.TICKS
        return self._matrices(), np.ones(len(self.places))


class Fall:
    """How one falling asteroid ends (update_falling_asteroid): on what stands in its way, on the ground, or in the lava, where it
    sinks. Times are ticks after it appeared. ``rings``: (tick, place, velocity, turn, scale) of what the lava throws up,
    ``pieces``: (class, place, velocity, scale, turns) of the ten fragments, both None where there are none."""

    AHEAD, AWRY, LAVA, FREE = 25.0, 5.0, 25.0, 26.5         # how far it looks, how far beside its way, the lava, what lies above it
    SLOWS, TRAIL, PIECES = 0.9, 10, 10

    def __init__(self, random, collision, source, aim, pace, scale, scales):
        self.source, self.way = source, unit(aim - source)
        self.step, self.lava, end = self.way * pace, aim[2] == self.LAVA, np.linalg.norm(aim - source) / pace
        self.sinks, struck, rings = [], self._struck(random, collision, end) if collision else None, []
        self.struck, self.aim = struck is not None, aim
        if struck is not None:
            tick = struck
        elif not self.lava:
            tick = int(end) + 1
        else:
            tick = max(math.ceil((source[2] - self.LAVA - 2) / -self.step[2]), 1)
            place, slow = source + self.step * (tick - 1), 1.0
            while True:
                place = place + self.step * slow
                self.sinks.append(place)
                rings.append((tick, place, self.step * slow, 5))
                slow *= self.SLOWS
                if place[2] < self.LAVA or len(self.sinks) > 200:
                    break
                tick += 1
            tick, slow = int(tick), slow
        self.sinking, self.end = tick - len(self.sinks) + 1, tick
        self.gone = tick + 1 if self.lava else tick + 2
        self.pieces = self.rings = None
        if self.lava:
            place, step = self.at(tick), self.step * self.SLOWS ** len(self.sinks)
            rings += [(tick + k, place + step * k, step, 2) for k in range(1, self.TRAIL + 1)]
            self.rings = self._rings(random, rings, scale)
        if struck is not None or aim[2] > self.FREE:
            count, spread = self.PIECES, random.uniform(-2.0, 2.0, (self.PIECES, 3))
            kinds = random.integers(0, len(scales), count)
            self.pieces = (kinds, self.at(tick) + spread, (unit(spread) * 50 / 60 + self.step) * 0.3,
                           scale * random.uniform(0.125, 0.25, count) / np.asarray(scales)[kinds], random.uniform(-3.0, 3.0, (count, 2)) * math.pi / 180)

    def _struck(self, random, collision, end):
        """The tick at which it meets something above the lava, or None."""
        ticks = np.arange(1, int(end) + 1)
        places = self.source + self.step * ticks[:, None]
        near = (places[:, 2] < 100) & (places[:, 0] < 500) & (places[:, 1] < 500)
        ticks, places = ticks[near], places[near] + random.uniform(-self.AWRY, self.AWRY, (int(near.sum()), 3))
        for first in range(0, len(ticks), 8):
            starts = places[first:first + 8]
            ends = starts + self.way * self.AHEAD
            tris = collision.around(np.maximum(np.minimum(starts, ends).min(0), 0), np.maximum(starts, ends).max(0))
            if not len(tris):
                continue
            own = np.repeat(np.arange(len(starts)), len(tris))
            shares = effects.shares(starts, ends - starts, np.tile(tris, (len(starts), 1, 1)), own)
            hit = (shares < 1) & (starts[:, 2] + (ends - starts)[:, 2] * shares > self.FREE)
            if hit.any():
                return int(ticks[first + int(hit.argmax())])
        return None

    @staticmethod
    def _rings(random, rings, scale):
        """spawn_radially_scattered_moby"""
        count = [row[3] for row in rings]
        ticks, places, steps = (np.repeat(np.array([row[k] for row in rings], np.float64), count, axis=0) for k in range(3))
        total = len(ticks)
        around, out = random.uniform(-math.pi, math.pi, total), random.uniform(4.0, 12.0, total) * scale
        beside = np.stack([np.cos(around), np.sin(around), np.zeros(total)], -1)
        apart = np.abs(wrapped(np.arctan2(steps[:, 1], steps[:, 0]) - around))
        going = (beside * (apart / 60)[:, None] + unit(steps) * ((math.pi - apart) ** 2 * 0.25 / 60)[:, None]) * 0.35 * (1, 1, 0)
        spots = np.column_stack([places[:, :2], np.full(total, Fall.LAVA)]) + beside * out[:, None] + steps
        return ticks, spots, going, np.arctan2(going[:, 1], going[:, 0]), (math.pi - apart) * 2 + 1

    def at(self, tick):
        """Where it is; between two ticks somewhere between them."""
        if not self.sinks or tick <= self.sinking - 1:
            return self.source + self.step * tick
        track = [self.source + self.step * (self.sinking - 1), *self.sinks]
        at = min(tick - self.sinking + 1, len(track) - 1)
        first = min(int(at), len(track) - 2)
        return track[first] + (track[first + 1] - track[first]) * (at - first)


class Asteroids:
    """l09/mobys/asteroid.c: rocks that drift along a path in the sky, which moves with the camera, and rocks that fall. The game makes
    a new one somewhat at random as one goes; here one starts every ``EVERY`` seconds in the mean, from a table of ``FALLING`` rows of
    ``CYCLES`` flights each."""

    CLASSES, DRIFTING, FALLING, CYCLES = (263, 264, 265, 266), 50, 23, 32
    REACH, EVERY, LOW = 100.0, 40 / 60, 25.0        # how far one is drawn at most, how often one falls, where the lava is
    MIDDLE, HEIGHT = 256.0, 100.0
    PIECES, SPREAD, SLOWER, FALLS = 24, 63, 0.98, 20 / 3600   # rows for a class's fragments, how many ticks they last, their speed

    def __init__(self, r, maker, seed=1):
        random, n = np.random.default_rng(seed), self.DRIFTING
        self.maker, self.seed, self.collision, self.gameplay_scales = maker, seed, r.collision, class_scales(r, self.CLASSES)
        way = self.way = path(r.gameplay, struct.unpack_from('<i', maker['settings'], 0x10)[0])
        self.lengths = np.linalg.norm(np.diff(way, axis=0), axis=1)
        self.ends = np.concatenate([[0.0], np.cumsum(self.lengths)])
        self.centre = np.array([*way.mean(0)[:2], way[0][2] - 10.0])
        aside = random.uniform(-30.0, 30.0, n)
        first, last, whole_way = way[1] - way[0], way[-1] - way[-2], way[-1] - way[0]
        flat = np.cross(first, last) * (1, 1, 0)
        self.off = unit(flat)[None] * aside[:, None] + unit(np.cross(flat, whole_way))[None] * random.uniform(0.0, 5.0, (n, 1))
        self.speed, self.start = aside / 20 + 10, random.uniform(0.0, self.ends[-2], n)
        self.sizes = random.uniform(0.4, 0.85, n) * (aside / 100 + 1)
        self.offset = random.uniform(0.0, 1.0, self.FALLING)
        self.kinds = random.integers(0, len(self.CLASSES), n + self.FALLING)
        self.spins = np.concatenate([random.uniform(-0.3, 0.3, (n, 2)), random.uniform(-0.9, 0.9, (self.FALLING, 2))]) * math.pi / 180
        self.falls, self.clock, self.found = {}, None, None

    def fall(self, row, cycle):
        """(``Fall``, its size over its class's) of a flight."""
        if (row, cycle) not in self.falls:
            random = np.random.default_rng((self.seed, row, cycle))
            around, out, size = random.uniform(-math.pi, math.pi), random.uniform(0.0, 250.0), random.uniform(0.5, 1.0)
            aim = np.array([math.cos(around) * out + self.MIDDLE, math.sin(around) * out + self.MIDDLE, self.HEIGHT])
            source = aim + (1000 + random.uniform(-100, 100), 500 + random.uniform(-100, 100), random.uniform(200, 250))
            ground = self.collision.highest(aim[0], aim[1], self.HEIGHT + 0.5, 0.0) if self.collision else None
            aim[2] = max(self.LOW, ground if ground is not None else self.LOW)
            scale = size * self.gameplay_scales[self.kinds[self.DRIFTING + row]]
            self.falls[row, cycle] = Fall(random, self.collision, source, aim, random.uniform(110.0, 130.0) / 60, scale, self.gameplay_scales), size
        return self.falls[row, cycle]

    def flights(self, clock):
        """[(row, the time its flight began, its ``Fall``, its size)] now."""
        turn = self.FALLING * self.EVERY
        for row, offset in enumerate(self.offset.tolist()):
            cycle = math.floor(clock / turn + offset)
            yield row, (cycle - offset) * turn, *self.fall(row, cycle % self.CYCLES)

    def all(self, clock, eye):
        """(matrices, alphas) of every rock: those that drift, those that fall, and ``PIECES`` of each class for the fragments."""
        eye = self.centre if eye is None else np.asarray(eye, np.float64)
        key = clock, *eye
        if self.clock == key:
            return self.found
        gone = (self.start + self.speed * clock) % self.ends[-1]
        leg = np.clip(np.searchsorted(self.ends, gone, 'right') - 1, 0, len(self.lengths) - 1)
        share = (gone - self.ends[leg]) / self.lengths[leg]
        drifting = self.way[leg] + (self.way[leg + 1] - self.way[leg]) * share[:, None] + self.off + eye - self.centre
        n, own, count = self.DRIFTING, self.DRIFTING + self.FALLING, self.PIECES * len(self.CLASSES)
        places, turns, sizes, alphas = np.zeros((own + count, 3)), np.zeros((own + count, 3)), np.zeros(own + count), np.zeros(own + count)
        turned = self.spins * clock * 60
        places[:n], sizes[:n], turns[:own, 0], turns[:n, 1] = drifting, self.sizes, turned[:, 0], turned[:n, 1]
        turns[n:own, 1] = turned[n:, 0] + self.spins[n:, 1]            # its second turn follows the first, one step apart
        alphas[:n] = np.where(leg == 0, share, np.where(leg == len(self.lengths) - 1, 1 - share, 1.0))
        used = [0] * len(self.CLASSES)
        for row, began, fall, size in self.flights(clock):
            tick = (clock - began) * 60
            if tick < fall.gone:
                places[n + row], sizes[n + row], alphas[n + row] = fall.at(tick), size, 1.0
            after = tick - fall.end
            if fall.pieces and 0 <= after <= self.SPREAD:
                kinds, starts, going, bulk, spins = fall.pieces
                bulk = bulk * min(self.REACH / max(np.linalg.norm(fall.at(fall.end) - eye), 1e-6), 1.0)   # of the rock as it was drawn
                left, slow = self.SLOWER ** after, self.SLOWER / (1 - self.SLOWER)
                moved = going * slow * (1 - left)
                moved[:, 2] -= self.FALLS / (1 - self.SLOWER) * (after - slow * (1 - left))
                for k, kind in enumerate(kinds.tolist()):
                    if used[kind] < self.PIECES:
                        at = own + kind * self.PIECES + used[kind]
                        used[kind] += 1
                        places[at], sizes[at], alphas[at] = starts[k] + moved[k], bulk[k], (127 - 2 * after) / 128
                        turns[at] = spins[k, 0] * after, spins[k, 0] * after + spins[k, 1], 0.0
        way = places[n:] - eye
        far = np.linalg.norm(way, axis=1)
        drawn = (far > self.REACH) & ((places[n:, 2] > self.LOW + 2) | (np.arange(len(way)) >= self.FALLING))
        near = np.where(drawn, self.REACH / np.maximum(far, 1e-6), 1.0)     # a far one is drawn nearer and smaller
        places[n:], sizes[n:] = eye + way * near[:, None], sizes[n:] * near
        self.clock, self.found = key, (world.euler_columns(places, turns, sizes)[:, :, :3], alphas)
        return self.found


def class_scales(r, numbers):
    """The scales of classes themselves."""
    starts = {row[0]: row[1] for row in r.level.classes('moby')}
    return [moby.header(r.level.block(starts[number]))['scale'] for number in numbers]


class Rocks(Group):
    """The asteroids of one class, and the fragments of it."""

    moves = True

    def __init__(self, asteroids, kind):
        own = len(asteroids.kinds)
        self.asteroids = asteroids
        self.which = np.concatenate([np.flatnonzero(asteroids.kinds == kind), own + np.arange(asteroids.PIECES) + kind * asteroids.PIECES])
        super().__init__(asteroids.CLASSES[kind], self.at(0.0, None)[0])
        self.colours = [(0x80,) * 3 if k < asteroids.DRIFTING else colour for k, colour in zip(self.which, self.colours)]

    def at(self, clock, eye):
        matrices, alphas = self.asteroids.all(clock, eye)
        return matrices[self.which], alphas[self.which]


class Rings(Group):
    """l09/mobys/drifting_moby.c: what the lava throws up around a sinking asteroid. One lasts as long as its sequence, ``LASTS``
    ticks. The rows play that sequence over and over, each from a moment of its own, and a ring takes one that is just starting."""

    moves = True
    LASTS, MOMENTS, EACH = 118, 59, 5
    SLOWER = 0.98

    def __init__(self, asteroids):
        count = self.MOMENTS * self.EACH
        self.asteroids, self.taken, self.falls = asteroids, [None] * count, {}
        self.lasts, self.paces = self.LASTS / 60, np.ones(count)
        self.starts = np.repeat(np.arange(self.MOMENTS), self.EACH) / self.MOMENTS     # of its sequence's length, when one starts
        super().__init__(417, np.zeros((count, 4, 3)))

    def _take(self, moment):
        """A free row that starts at a moment (ticks) or shortly after, and when that is."""
        first = math.ceil(moment / self.LASTS * self.MOMENTS - 1e-6)
        for later in range(self.MOMENTS // 4):
            starts = (first + later) * self.LASTS / self.MOMENTS
            for k in range(self.EACH):
                row = (first + later) % self.MOMENTS * self.EACH + k
                if self.taken[row] is None or self.taken[row][0] + self.LASTS <= starts + 1e-6:
                    return row, starts
        return None, 0.0

    def at(self, clock, _eye):
        now = {}
        for row, began, fall, _size in self.asteroids.flights(clock):
            if fall.rings and began * 60 + fall.rings[0][0] <= clock * 60 <= began * 60 + fall.rings[0][-1] + self.LASTS * 1.5:
                now[row, round(began, 3)] = began, fall.rings
        for key in [key for key in self.falls if key not in now]:
            del self.falls[key]
        self.taken = [row if row and row[3] in now else None for row in self.taken]
        for key, (began, rings) in now.items():
            for at in range(self.falls.get(key, 0), len(rings[0])):
                if began * 60 + rings[0][at] > clock * 60 + 2:
                    break
                self.falls[key] = at + 1
                row, starts = self._take(began * 60 + rings[0][at])
                if row is not None:
                    self.taken[row] = starts, rings, at, key
        rows = [(k, *row) for k, row in enumerate(self.taken) if row and row[0] <= clock * 60 < row[0] + self.LASTS]
        found, alphas = np.zeros((len(self.taken), 4, 3)), np.zeros(len(self.taken))
        if rows:
            which = np.array([row[0] for row in rows])
            old = clock * 60 - np.array([row[1] for row in rows])
            spots, going, yaws, sizes = (np.stack([row[2][k][row[3]] for row in rows]) for k in (1, 2, 3, 4))
            gone = (1 - self.SLOWER ** old) / (1 - self.SLOWER)
            found[which] = world.euler_columns(spots + going * gone[:, None], np.stack([yaws * 0, yaws * 0, yaws], -1), sizes)[:, :, :3]
            alphas[which] = 1.0
        return found, alphas


class Vessels(Group):
    """l15/mobys/poison_vessel_spawner.c, poison_vessel.c, conveyor_belt.c: what falls on the two belts. The game's own code brings a
    vessel no further than the gap before the next belt, where it stands until the one behind it touches it and it bursts."""

    moves = True
    TOP, HALF, PACE, TOUCH, EACH = 0.5, 2.0, 2.5, 60, 2     # a belt's height and half its length; how long after the next one comes

    def __init__(self, r, makers, belts):
        every, falls = (float(r.array(at, '<f4', 1)[0]) for at in (0x16207C, 0x161FBC))
        self.every, self.lanes, self.firsts = every * 60, [], []
        places, count = np.array([belt['position'] for belt in belts]), np.arange(1, 121)
        for maker in makers:
            start = np.array(maker['position'], np.float64)
            under = int(np.linalg.norm(places - start, axis=1).argmin())
            turn = belts[under]['rotation'][2] + math.pi / 2
            way = np.array([math.cos(turn), math.sin(turn), 0.0])
            ahead = (places - places[under]) @ way
            beside = np.linalg.norm(places - places[under] - ahead[:, None] * way, axis=1)
            room = min(ahead[(ahead > 1) & (beside < 1)], default=2 * self.HALF) - self.HALF - (start - places[under]) @ way
            drop = np.minimum(falls / 3600 * count * (count + 1) / 2, start[2] - places[under][2] - self.TOP)
            landed = int((drop < drop[-1]).sum()) + 1
            self.lanes.append((start, np.concatenate([[0.0], drop]), landed, way, room))
            self.firsts.append(max(struct.unpack_from('<f', maker['settings'], 4)[0] * 60 - 2, -1.0))
        self.ends = np.array([start + way * room - (0, 0, drop[-1]) for start, drop, _landed, way, room in self.lanes])
        super().__init__(1257, np.zeros((len(makers) * self.EACH, 4, 3)))

    def at(self, clock, _eye):
        found, alphas = np.zeros((len(self.lanes) * self.EACH, 4, 3)), np.zeros(len(self.lanes) * self.EACH)
        for k, ((start, drop, landed, way, room), first) in enumerate(zip(self.lanes, self.firsts)):
            newest = math.floor((clock * 60 - first) / self.every)
            for born in range(max(newest - 1, 0), newest + 1):
                age = clock * 60 - first - born * self.every
                if age < self.every + self.TOUCH:
                    down = np.interp(age, np.arange(len(drop)), drop)
                    row = k * self.EACH + born % self.EACH
                    found[row] = matrix(start + way * min(max(age - landed, 0.0) * self.PACE / 60, room) - (0, 0, down), (0, 0, 0))
                    alphas[row] = 1.0
        return found, alphas


    def bursts(self, tick):
        """[(the belt, the number of its last burst, how many ticks ago that was, where)], none for a belt without one yet."""
        found = []
        for k, (first, end) in enumerate(zip(self.firsts, self.ends)):
            number, since = divmod(tick - first - self.every - self.TOUCH, self.every)
            if number >= 0:
                found.append((k, int(number), since, end))
        return found


class Flashes(Group):
    """rendering/effects/glow_particle.c, class 112: the glowing balls of an explosion, which open, turn and fade. ``vessels``: what
    tells of the explosions, as ``Vessels`` does; ``balls``: (size, how long, colour, alpha, how far away the camera must be)."""

    moves = True

    def __init__(self, vessels, balls=None):
        self.vessels, self.balls = vessels, balls or self.sized(2.0, 1.0, 4.0)
        self.turns = np.random.default_rng(1).uniform(-math.pi, math.pi, (len(vessels.ends), 16, len(self.balls), 3))
        super().__init__(112, np.zeros((len(vessels.ends) * len(self.balls), 4, 3)))
        self.colours = [ball[2] for ball in self.balls] * len(vessels.ends)

    @staticmethod
    def sized(size, small, near):
        """The balls of rendering/effects/spawn_explosion.c."""
        return ((size, 16, (150, 150, 150), 0x20, near), (size, 22, (127, 127, 80), 0x20, near), (size, 30, (127, 127, 0), 0x30, 0.0),
                (small, 27, (255, 255, 255), 0x20, 0.0))

    def at(self, clock, eye):
        found, alphas = np.zeros((len(self.matrices), 4, 3)), np.zeros(len(self.matrices))
        for lane, number, since, place in self.vessels.bursts(clock * 60):
            for k, (size, life, _colour, most, near) in enumerate(self.balls):
                left = life - 4 - since                        # its first four ticks are skipped
                if left > 0 and np.linalg.norm(place - eye) >= near:
                    row = lane * len(self.balls) + k
                    found[row] = matrix(place, self.turns[lane, number % 16, k] + since * math.pi / 60, size * (since + 3) / life)
                    alphas[row] = most * min(left / (life // 2), 1.0) / 128
        return found, alphas


class Shards(Group):
    """rendering/effects/debris.c, class 122: the piece of an explosion of ``Vessels`` that flies past a camera within 14 units."""

    moves, NEAR, FALLS, MOST = True, 14.0, 14.6 / 3600, 10 / 60

    def __init__(self, vessels, seed=1):
        self.vessels, self.random, self.flights = vessels, np.random.default_rng(seed), {}
        super().__init__(122, np.zeros((len(vessels.ends), 4, 3)))
        self.colours = [(0x7F,) * 3] * len(vessels.ends)

    def _flight(self, place, eye):
        """(speed, ticks, size, turns a tick), or None."""
        r, away = self.random, np.linalg.norm(eye - place)
        if away >= self.NEAR:
            return None
        speed = unit(r.uniform(-1, 1, 3)) * away / 5 / 60 + unit(eye - place + (0, 0, away / 2)) * away * 2 / 60
        speed *= min(self.MOST / max(np.linalg.norm(speed), 1e-9), 1.0)
        return speed, r.integers(60, 91), r.uniform(0.5, 0.75), r.uniform(math.tau, 2 * math.tau, 2) / 60

    def at(self, clock, eye):
        found, alphas = np.zeros((len(self.matrices), 4, 3)), np.zeros(len(self.matrices))
        for lane, number, since, place in self.vessels.bursts(clock * 60):
            if self.flights.get(lane, (None,))[0] != number:
                self.flights[lane] = number, self._flight(place, np.asarray(eye, np.float64)) if since < 6 else None
            flight = self.flights[lane][1]
            if flight and since < flight[1]:
                speed, life, size, turns = flight
                spot = place + speed * since - (0, 0, self.FALLS * since * (since - 1) / 2)
                found[lane] = matrix(spot, (*(turns * since), 0.0), size * min((life - since) / (life // 4), 1.0))
                alphas[lane] = 1.0
        return found, alphas


class Tankers(Group):
    """l11/mobys/oil_tanker_front.c: the eight parts that each flying tanker draws along its path. ``front`` is where the tanker itself
    is, an object that the gameplay file places."""

    moves = True
    PARTS, SIZE = 8, 2.0

    def __init__(self, r, makers):
        self.ways = [path(r.gameplay, struct.unpack_from('<i', maker['settings'], 0xEC)[0]) for maker in makers]
        self.clock = self.found = None
        self.step, self.behind, self.apart = (float(v) for v in r.array(0x162320, '<f4', 3))
        super().__init__(1265, self.at(0.0, None)[0], makers)

    @staticmethod
    def _pose(way, leg, share):
        """The place and turn at a share of a leg of a path, turning into the next leg's direction."""
        a, b, c = (way[(leg + k) % len(way)] for k in range(3))
        heading = lambda p, q: (math.atan2(p[1] - q[1], p[0] - q[0]), math.atan2(q[2] - p[2], math.hypot(q[0] - p[0], q[1] - p[1])))
        (yaw, pitch), (yaw_next, pitch_next) = heading(a, b), heading(b, c)
        ease = lambda one, two: one + (two - one + math.pi) % math.tau * share - math.pi * share
        return a + (b - a) * share, (0.0, ease(pitch, pitch_next), ease(yaw, yaw_next))

    def front(self, tanker, clock):
        """(place, turn) of a tanker, in the order of the objects of class 1264."""
        gone = clock * 60 * self.step
        return self._pose(self.ways[tanker], int(gone) % len(self.ways[tanker]), gone % 1.0)

    def at(self, clock, _eye):
        if self.clock == clock:
            return self.found
        found = []
        for k, way in enumerate(self.ways):
            place, turn = self.front(k, clock)
            holder, leg = matrix(place, turn), int(clock * 60 * self.step) % len(way)
            for _part in range(self.PARTS):
                hook = holder[3] + holder[0] * self.behind
                far = np.linalg.norm(way - hook, axis=1)
                for _leg in range(len(way)):            # back along the path to the leg that is this far behind
                    start, end = far[leg], far[(leg + 1) % len(way)]
                    if end <= self.apart < start:
                        break
                    leg = (leg - 1) % len(way)
                share = min(max((start - self.apart) / max(start - end, 1e-6), 0.0), 1.0)
                holder = matrix(*self._pose(way, leg, share))
                sized = holder.copy()
                sized[:3] *= self.SIZE
                found.append(sized)
        self.clock, self.found = clock, (np.stack(found), np.ones(len(found)))
        return self.found


class Fronts(Group):
    """The tankers themselves, which fly ahead of their parts from the start of the level on."""

    moves = True

    def __init__(self, parts, makers):
        self.parts, self.sizes = parts, [maker['scale'] for maker in makers]
        super().__init__(1264, self.at(0.0, None)[0], makers)
        self.paces = np.ones(len(makers))

    def at(self, clock, _eye):
        found = np.stack([matrix(*self.parts.front(k, clock)) for k in range(len(self.sizes))])
        found[:, :3] *= np.array(self.sizes)[:, None, None]
        return found, np.ones(len(found))


class Drips(Group):
    """l11/mobys/oil_tanker_link.c, bubble.c: what the tankers' parts lose, which falls and dissolves in the sea. The game lets only
    parts in view drip; here the nearest to the camera go first, up to ``MOST`` drips at a time."""

    moves = True
    TICKS, MOST, BEHIND = 60.0, 64, 6

    def __init__(self, r, parts, sea, seed=1):
        self.random, self.parts, self.sea, self.clock, self.last = np.random.default_rng(seed), parts, sea, None, None
        self.odds, self.offset = int(r.array(0x162340, '<i4', 1)[0]), np.array(r.array(0x162350, '<f4', 3), np.float64)
        self.least, self.most, self.scatter = (float(v) for v in r.array(0x162360, '<f4', 3))
        self.falls, self.sinks, self.slows, self.enters = (float(v) for v in r.array(0x162400, '<f4', 4))
        self.places, self.going, self.turns = (np.zeros((self.MOST, 3)) for _ in range(3))
        self.sizes, self.wet = np.zeros(self.MOST), np.zeros(self.MOST, bool)      # a size of 0 is a free one
        self.news = collections.deque(maxlen=256)       # ('falls', 'enters' or 'sinks', place, speed) for ``particles.Drippings``
        self.sparks, self.ticks = int(r.array(0x162410, '<i4', 1)[0]), 0
        super().__init__(1524, self._matrices())

    def _matrices(self):
        return world.euler_columns(self.places, self.turns, self.sizes)[:, :, :3]

    def _tick(self, matrices, moved, eye):
        second, sinks = self.TICKS, self.wet & (self.sizes > 0)
        high = np.flatnonzero((self.sizes > 0) & ~self.wet & (self.places[:, 2] > self.sea + 3))
        self.ticks += 1
        self.news += [('falls', self.places[k].copy(), self.going[k].copy()) for k in high if self.random.integers(0, self.sparks) == 0]
        if self.ticks & 3 == 0:
            self.news += [('sinks', self.places[k].copy(), None) for k in np.flatnonzero(sinks)]
        self.going[:, 2] -= np.where(self.wet, self.sinks, self.falls) / second ** 2
        enters = (self.sizes > 0) & ~self.wet & (self.places[:, 2] < self.sea)
        self.going[enters] *= self.enters
        self.news += [('enters', self.places[k].copy(), None) for k in np.flatnonzero(enters)]
        self.sizes = np.where(self.wet, np.maximum(self.sizes - 1 / second, 0.0), self.sizes)
        self.wet |= enters
        self.places += self.going
        pace = np.linalg.norm(self.going[:, :2], axis=1)
        self.going[:, :2] *= (np.maximum(pace - self.slows / second ** 2, 0.0) / np.maximum(pace, 1e-9))[:, None]
        drips = np.flatnonzero(self.random.integers(0, self.odds, len(matrices)) == 0)
        if eye is not None:
            drips = drips[np.argsort(np.linalg.norm(matrices[drips, 3] - eye, axis=1))]
        free = np.flatnonzero(self.sizes <= 0)[:len(drips)]
        for k, part in zip(free, drips):
            around, over = self.random.uniform(-math.pi, math.pi, 2)
            way = np.array([math.cos(around) * math.sin(over), math.sin(around) * math.sin(over), math.cos(over)])
            self.places[k] = matrices[part, 3] + self.offset @ unit(matrices[part, :3])
            self.going[k] = moved[part] + way * self.random.uniform(0.0, self.scatter / second) - (0, 0, 2 / second)
            self.turns[k] = self.random.uniform(-math.pi, math.pi), 0.0, self.random.uniform(-math.pi, math.pi)
            self.sizes[k], self.wet[k] = self.random.uniform(self.least, self.most), False

    def at(self, clock, eye):
        if self.clock is None or not 0 <= clock - self.clock <= self.BEHIND / self.TICKS:
            self.clock, self.last = clock, None
        ticks = int((clock - self.clock) * self.TICKS + 1e-6)
        if ticks or self.last is None:
            matrices = self.parts.at(clock, eye)[0]
            moved = np.zeros((len(matrices), 3)) if self.last is None else (matrices[:, 3] - self.last) / ticks
            for _ in range(ticks):
                self._tick(matrices, moved, eye)
            self.last, self.clock = matrices[:, 3].copy(), self.clock + ticks / self.TICKS
        return self._matrices(), np.ones(self.MOST)


class Pools:
    """l01/mobys/pool_tiles_and_effects.c, class 751, but for its water: what drips from the cave's ceiling into the pools, one drop
    every 5 to 20 seconds while the camera is in the first or last of the pools' boxes, and in which box the camera is.
    falling_splash_moby.c, class 787, tells how a drop falls, sinks and dwindles; grow_and_fade_out.c, class 775, is its ring."""

    SIZE, RING, FALLS, SINKS, LASTS, BEHIND = 0.2, 2.0, 15 / 3600, 0.8 / 3600, 120, 30

    def __init__(self, r, thing, falls, seed=1):
        self.random, self.falls, self.tick = np.random.default_rng(seed), falls, None
        self.boxes = [r.boxes([box])[0] for box in struct.unpack_from('<7i', thing['settings'])]
        self.sources = r.array(0x1FA650, '<f4', 20).reshape(5, 4)[:, :3].astype(float)
        self.water = [r.collision.highest(*place, 0.0) for place in self.sources] if r.collision else []
        self.wait, self.within, self.drop, self.ring = 0, -1, None, None
        self.news = collections.deque(maxlen=16)                # where a drop met the water, for ``particles.Pooling``

    def _tick(self):
        r = self.random
        if self.ring:
            self.ring = (self.ring[0], self.ring[1] * 1.025, self.ring[2] - 3) if self.ring[2] >= 7 else None
        if self.drop:
            drop = self.drop
            drop['speed'] -= drop['pull']
            drop['turn'][0] += drop['spin']
            low = drop['place'][2] + drop['speed']
            if not drop['wet'] and low <= drop['water'] < drop['place'][2]:
                where = np.array([*drop['place'][:2], drop['water']])
                self.falls.append((where[:2], 0.5, -0.35))
                self.news.append(where)
                self.ring = matrix(where, (0, 0, r.uniform(-math.pi, math.pi))), self.RING, 0x70
                drop.update(wet=True, spin=0.0, speed=-1.5 / 60, pull=self.SINKS, left=self.LASTS)
            drop['place'][2] = low
            drop['size'] *= 0.99 if drop['wet'] else 1.0
            drop['left'] -= 1
            if drop['left'] <= 0:
                self.drop = None
        if self.within in (0, 6) and self.water:
            self.wait -= 1
            if self.wait <= 0:
                k, self.wait = int(r.integers(0, len(self.sources))), int(r.integers(300, 1201))
                self.drop = dict(place=self.sources[k] + (*r.uniform(-0.15, 0.15, 2), 0), turn=np.array([0, 0, r.uniform(-math.pi, math.pi)]),
                                 water=self.water[k] or -math.inf, speed=-1 / 60, pull=self.FALLS, spin=r.uniform(0.0031416, 0.0628319),
                                 size=self.SIZE, left=self.LASTS, wet=False)

    def step(self, clock, eye):
        now, eye = int(clock * 60 + 1e-6), np.asarray(eye, np.float64)
        self.within = max((k for k, box in enumerate(self.boxes) if np.abs(np.linalg.solve(box[:3].T, eye - box[3])).max() <= 1), default=-1)
        if self.tick is None or not 0 <= now - self.tick <= self.BEHIND:
            self.tick = now
        while self.tick < now:
            self.tick += 1
            self._tick()


class PoolDrop(Group):
    moves = True

    def __init__(self, pools):
        self.pools = pools
        super().__init__(787, np.zeros((1, 4, 3)))

    def at(self, clock, eye):
        self.pools.step(clock, eye)
        drop = self.pools.drop
        return (matrix(drop['place'], drop['turn'], drop['size'])[None], np.ones(1)) if drop else (self.matrices, np.zeros(1))


class PoolRing(Group):
    moves = True

    def __init__(self, pools):
        self.pools = pools
        super().__init__(775, np.zeros((1, 4, 3)))
        self.colours = [(0x28, 0x28, 0x46)]

    def at(self, clock, eye):
        self.pools.step(clock, eye)
        if not self.pools.ring:
            return self.matrices, np.zeros(1)
        place, size, alpha = self.pools.ring
        return np.concatenate([place[:3] * size, place[3:]])[None], np.array([alpha / 128])


class Wire:
    """l10/mobys/path_spark_emitter.c, class 947: the runs of a spark along a wire and the rests between them, and the balls it leaves
    (path_spark_effect.c, class 1090). All of it follows from the time, so that the light (``lights.Runner``), the balls and the glows
    around them (``particles.Glowing``) go together. A tick or two that the game's spark waits at the end by chance is left out."""

    SPEED, REST, LIFE = 5 / 60, 120, 119       # the game's 10 / (5 / 60) ticks come out just below 120

    def __init__(self, points, number=0):
        self.points, self.number, self.kept = points, number, {}
        self.apart = np.linalg.norm(points[1] - points[0])
        self.ticks = math.ceil((len(points) - 1) * self.apart / self.SPEED)

    def along(self, distances):
        """path_sample_at_distance: the places that far along, which counts every piece as long as the first."""
        at = np.clip(np.asarray(distances) / self.apart, 0, len(self.points) - 1)
        first = np.minimum(at.astype(int), len(self.points) - 2)
        way = self.points[first + 1] - self.points[first]
        over = (at - first)[..., None] * self.apart / np.maximum(np.linalg.norm(way, axis=-1, keepdims=True), 1e-9)
        return self.points[first] + way * np.where(at[..., None] < len(self.points) - 1, over, 1.0)

    def run(self, tick):
        """(the number of the run, how many ticks it has gone on: more than ``ticks`` in the rest after it)."""
        turn, since = divmod(tick - 2, self.ticks + self.REST)
        return turn, since + 1

    def births(self, turn):
        """The balls of a run: (the ticks of it at which they start, what a tick leaves of their speed)."""
        if turn not in self.kept:
            random = np.random.default_rng((self.number, turn & 0xFFFFFFFF))
            ticks, slows = np.arange(1, self.ticks + 1), random.uniform(0.97, 0.999, self.ticks)
            odd = (turn * (self.ticks + self.REST) + 1 + ticks) % 2 == 1
            shown = odd & (random.integers(0, 2, self.ticks) == 0)
            self.kept = {turn: (ticks[shown], slows[shown])}
        return self.kept[turn]


def wires(r):
    """The ``Wire``s of a level; ``r``: anything with its ``level``, ``placed`` and ``gameplay``."""
    if r.level.number != 10:
        return []
    ways = [struct.unpack_from('<i', thing['settings'])[0] for thing in r.placed if thing['number'] == 947]
    return [Wire(path(r.gameplay, way), k) for k, way in enumerate(ways) if way >= 0]


class Balls(Group):
    """l10/mobys/path_spark_effect.c, class 1090: they run on after the spark ever slower, grow, and shrink in their last second."""

    moves, MOST, GROWN = True, 60, 0.5          # one of two ticks can start one, and it lives for 119

    def __init__(self, wires):
        self.wires = wires
        super().__init__(1090, np.zeros((self.MOST * len(wires), 4, 3)))
        self.colours = [(0x7F, 0x40, 0)] * len(self.matrices)

    def at(self, clock, _eye):
        tick = round(clock * 60)
        found = np.zeros((len(self.wires), self.MOST, 4, 3))
        for wire, rows in zip(self.wires, found):
            turn, since = wire.run(tick)
            starts, slows = wire.births(turn)
            ages = since - starts + 1
            living = (ages > 0) & (ages < wire.LIFE)
            starts, slows, ages = starts[living], slows[living], ages[living]
            places = wire.along(wire.SPEED * (starts + (1 - slows ** ages) / (1 - slows)))
            half, quarter = wire.LIFE // 2, wire.LIFE // 4
            sizes = self.GROWN * np.minimum(np.minimum(ages, wire.LIFE - quarter * 3 - 1) / quarter,
                                            np.where(wire.LIFE - ages < half, (wire.LIFE - ages) / half, 9))
            turns = np.random.default_rng(tick & 0xFFFFFFFF).uniform(-math.pi, math.pi, places.shape)
            rows[:len(places)] = world.euler_columns(places, turns, sizes)[:, :, :3]
        found = found.reshape(-1, 4, 3)
        return found, np.full(len(found), 0.5)


class Hoops(Group):
    """l03/mobys/red_ship_1.c, shared/rendering/effects/parent_following_effect.c: what Metropolis' ships of classes 75 and 119 throw
    behind them, one every 13 ticks when they are slower than 40 units a second and within 90 units of the camera. It keeps to its
    ship, falls back, turns, grows and fades. ``where``: as ``particles.Flying`` has it; ``point``: from where on a ship,
    in its own units. Its colour changes in steps here, once for each ring that follows."""

    moves = True
    LIFE, EVERY, FAST, NEAR, SCALE, GROWS, FALLS, TURNS = 50, 13, 40 / 60, 90.0, 0.15, 1.02, 2.5 / 60, math.radians(300) / 60
    COLOURS = {75: ((0xA0, 0x30, 0), (0xA0, 0x90, 0)), 119: ((0x40, 0xA0, 0), (0x80, 0xA0, 0))}     # as it starts and as it ends

    def __init__(self, number, count, where, point, seed=1):
        self.where, self.point, self.many = where, np.asarray(point, np.float64), math.ceil(self.LIFE / self.EVERY)
        self.turns = np.random.default_rng((seed, number)).uniform(-math.pi, math.pi, (count, 64))
        super().__init__(235, np.zeros((count * self.many, 4, 3)))
        first, last = np.array(self.COLOURS[number], float)
        steps = [first + (last - first) * min(self.EVERY * (k + 0.5) / self.LIFE, 1) for k in range(self.many)]
        self.colours = [tuple(int(v) for v in step) for step in steps] * count

    def rings(self, places, axes, ages, turns):
        """(matrices, alphas) of rings of these ages behind ships at ``places``, whose first axes are ``axes``."""
        ahead = unit(axes)
        behind = ahead * (1, 1, -1) * (self.FALLS * ages)[:, None]      # the game takes the ship's pitch the other way around here
        rotations = np.stack([turns + self.TURNS * ages, -np.arcsin(np.clip(ahead[:, 2], -1, 1)), np.arctan2(ahead[:, 1], ahead[:, 0])], -1)
        return (world.euler_columns(places - behind, rotations, self.SCALE * self.GROWS ** ages)[:, :, :3], 1 - ages / self.LIFE)

    def at(self, clock, eye):
        tick, count = round(clock * 60), len(self.turns)
        places, axes = (np.asarray(v, np.float64) for v in self.where(tick))
        paced = np.linalg.norm(places - self.where(tick - 1)[0], axis=1)
        starts = np.arange(count) * 5 % self.EVERY                      # not all at one time
        born, since = np.divmod((tick - starts)[:, None], self.EVERY)
        born, ages = born - np.arange(self.many), (since + np.arange(self.many) * self.EVERY).ravel()
        shown = (paced < self.FAST) & (np.linalg.norm(places - eye, axis=1) < self.NEAR)
        shown = np.repeat(shown, self.many) & (ages > 0) & (ages < self.LIFE)
        found, alphas = np.zeros((len(ages), 4, 3)), np.zeros(len(ages))
        spots = np.repeat(places + np.einsum('j,njk->nk', self.point, axes), self.many, 0)[shown]
        turns = self.turns[np.arange(count)[:, None], born % self.turns.shape[1]].ravel()
        found[shown], alphas[shown] = self.rings(spots, np.repeat(axes[:, 0], self.many, 0)[shown], ages[shown], turns[shown])
        return found, alphas


class Flight:
    """l08/mobys/gunship.c, shrub.c and heavy_gunship.c: a ship that goes round its path from the start of the level on, always
    straight for the next point until it is near it. ``turning``: (acceleration, top speed) in degrees a second for one that turns
    with a weight of its own; the others turn over the length of a leg."""

    NEAR = 0.5

    def __init__(self, way, speed, turning=None):
        step, place, point = speed / 60, np.array(way[0]), 0
        places, yaws, laps = [place[None]], [], []
        heading = lambda a, b: math.atan2(b[1] - a[1], b[0] - a[0])
        yaw, turn = heading(way[0], way[1]), 0.0
        yaws.append([yaw])
        for _lap in range(2):                                  # the second starts as every later one does
            laps.append(sum(map(len, places)))
            for _leg in range(len(way)):
                goal, after = way[(point + 1) % len(way)], way[(point + 2) % len(way)]
                far = np.linalg.norm(goal - place)
                ticks = max(math.ceil((far - self.NEAR) / step + 1e-9), 0) + 1
                gone = np.minimum(np.arange(1, ticks + 1) * step, far)
                leg = place + (goal - place) * (gone / max(far, 1e-9))[:, None]
                if turning is None:
                    this, then = heading(way[point], goal), heading(goal, after)
                    left = (far - np.concatenate([[0.0], gone[:-1]])) / np.linalg.norm(goal - way[point])
                    yaws.append(then + wrapped(this - then) * left)
                else:
                    most, brake, found = math.radians(turning[1]) / 60, math.radians(turning[0]) / 3600, []
                    for x, y in np.concatenate([place[None], leg[:-1]])[:, :2].tolist():
                        yaw, turn = approach(yaw, turn, math.atan2(goal[1] - y, goal[0] - x), brake, most)
                        found.append(yaw)
                    yaws.append(found)
                places.append(leg)
                place, point = leg[-1], (point + 1) % len(way)
        self.places, self.yaws, self.lap = np.concatenate(places), np.concatenate(yaws), laps[1]

    def at(self, clock):
        """(place, yaw)."""
        tick, count = max(clock, 0.0) * 60, len(self.places)
        if tick >= count - 1:
            tick = self.lap + (tick - self.lap) % (count - 1 - self.lap)
        first, share = int(tick), tick % 1.0
        place = self.places[first] + (self.places[first + 1] - self.places[first]) * share
        return place, self.yaws[first] + wrapped(self.yaws[first + 1] - self.yaws[first]) * share


def wrapped(angle):
    return (angle + math.pi) % math.tau - math.pi


def approach(angle, speed, target, weight, most):
    """math/interpolation/advance_accelerated_scalar.c for an angle: one tick of (angle, speed) toward ``target``."""
    far, toward = wrapped(target - angle), lambda value, goal, step: min(value + step, goal) if value < goal else max(value - step, goal)
    if speed * far < 0 or far == 0:
        speed = toward(speed, 0.0, weight)
        return angle + speed, speed
    stop = speed * speed / weight / 2
    if abs(far) < stop:
        speed = toward(speed, 0.0, weight if stop < abs(far) + abs(speed) else weight * 1.1)
    else:
        speed = toward(speed, math.copysign(min(math.sqrt(2 * weight * abs(far)), most), far), weight)
    return angle + (speed if abs(speed) < abs(far) else far), speed


RINGS = lambda first, on: {first + k: (443, on, 0, k + 2, False) for k in range(8)}


class Gunship:
    """l08/mobys/gunship.c, shrub.c, heavy_gunship.c: a flying gunship and its parts. Some of them turn, and carry the rest. The big
    one's gun looks at the camera, which stands for Ratchet."""

    SPIN = math.radians(30.0)
    # {class: {part: (class, the part it hangs on, its own point, that part's point, mirrored)}}; part 0 is the ship.
    LINKS = {
        444: {3: (449, 0, 0, 2, False), 1: (450, 0, 0, 3, False), 2: (450, 0, 0, 4, True), 7: (448, 0, 0, 0, False), 8: (448, 0, 1, 1, False),
              9: (448, 8, 1, 0, False), 5: (445, 9, 0, 0, False), 6: (442, 7, 1, 1, False), 4: (441, 6, 0, 0, False),
              **RINGS(10, 7), **RINGS(18, 8), **RINGS(26, 9)},
        462: {3: (448, 0, 1, 0, False), 1: (445, 0, 0, 2, False), 2: (442, 0, 1, 1, False), 4: (441, 2, 0, 0, False), **RINGS(5, 3)},
        463: {3: (448, 0, 0, 0, False), 1: (445, 0, 0, 2, False), 2: (442, 3, 1, 1, False), 4: (441, 2, 0, 0, False),
              5: (464, 0, 0, 1, False), 6: (464, 0, 0, 1, True), 7: (465, 2, 0, 0, False), 8: (465, 2, 0, 0, True), **RINGS(9, 3)}}
    TURNS = {444: {7: 1, 8: -1, 9: 1}, 462: {3: 1}, 463: {3: 1}}
    SIZES = {462: {1: 0.75}, 463: {1: 0.75}}
    LOOKS = {444: 3}
    FLIGHTS = {444: (0x161C38, 0x161C44), 462: (0x161D24, None), 463: (0x161D34, None)}   # its speed, and how it turns

    def __init__(self, r, ship):
        number = self.number = ship['number']
        self.links, self.turns, self.sizes = self.LINKS[number], self.TURNS[number], self.SIZES.get(number, {})
        speed, turning = self.FLIGHTS[number]
        self.flight = Flight(path(r.gameplay, struct.unpack_from('<i', ship['settings'], 0x44)[0]), float(r.array(speed, '<f4', 1)[0]),
                             None if turning is None else r.array(turning, '<f4', 2).tolist())
        points = {(link[0], link[2]) for link in self.links.values()}
        points |= {(number if link[1] == 0 else self.links[link[1]][0], link[3]) for link in self.links.values()}
        zero = dict(position=(0, 0, 0), rotation=(0, 0, 0), settings=b'')
        self.local = {(own_number, point): Joints(r, [dict(zero, number=own_number, scale=ship['scale'] if own_number == number else 1.0)],
                                                  point)(0.0)[0] for own_number, point in points}
        self.ship, self.clock, self.found = ship, None, None

    def parts(self, clock, eye):
        """{part: its (4, 3) matrix}, the ship itself among them."""
        key = clock, *(() if eye is None else eye)
        if self.found and self.clock == key:
            return self.found
        place, yaw = self.flight.at(clock)
        found, turned = {0: matrix(place, (0.0, 0.0, yaw), self.ship['scale'])}, {}
        for part, (number, on, point, at, mirrored) in self.links.items():
            holder = found[on]
            holding = self.local[self.number if on == 0 else self.links[on][0], at] @ unit(holder[:3]) + holder[3]
            turn = (0.0, 0.0, yaw)
            if part in self.turns:
                turn = (self.turns[part] * self.SPIN * clock, 0.0, yaw)
            elif part == self.LOOKS.get(self.number) and eye is not None:
                turn = (0.0, 0.0, math.atan2(eye[1] - holding[1], eye[0] - holding[0]))
            if (turn, mirrored) not in turned:
                turned[turn, mirrored] = matrix((0, 0, 0), turn, mirrored=mirrored)
            frame = turned[turn, mirrored].copy()
            frame[:3] *= self.sizes.get(part, 1.0)
            frame[3] = holding - self.local[number, point] @ frame[:3]
            found[part] = frame
        self.clock, self.found = key, found
        return found


class Parts(Group):
    """The gunships' parts of one class, or the ships themselves."""

    moves = True

    def __init__(self, number, ships):
        self.which = [(ship, part) for ship in ships for part in (0, *ship.links) if (ship.links[part][0] if part else ship.number) == number]
        super().__init__(number, self.at(0.0, None)[0])
        self.colours, self.selects = ([ship.ship[key] for ship, _part in self.which] for key in ('colour', 'select'))
        self.paces = np.ones(len(self.which)) if number in Gunship.LINKS else None

    def at(self, clock, eye):
        return np.stack([ship.parts(clock, eye)[part] for ship, part in self.which]), np.ones(len(self.which))


# -- what each level makes --------------------------------------------------------------------------------

def still(number, makers, place):
    """[a group that stands still]: ``place(maker)`` gives one matrix or a list of them."""
    found = [np.asarray(place(maker), np.float64).reshape(-1, 4, 3) for maker in makers]
    return [Group(number, np.concatenate(found), [maker for maker, some in zip(makers, found) for _ in some])] if found else []


def halos(r):
    things = r.objects(11)
    return [Halos(things)] if things else []


def pads(r):
    """shared/enemies/gadgebot_spawn_pad.c and gadgebot_spawn_container.c: under and around a gadgebot that waits."""
    things = [dict(thing, position=place) for thing, place in on_ground(r, r.objects(GADGEBOT))]
    place = lambda thing: matrix(thing['position'], (0, 0, thing['rotation'][2]))
    found = still(303, things, place) + still(302, things, place)
    for group in found:
        group.owners = (GADGEBOT,)
    return found


def wheels(r):
    """shared/props/group_rotator.c: the seven other parts of a wheel of eight."""
    def place(thing):
        x, y, z = thing['rotation']
        found = [own(dict(thing, rotation=(x + math.radians(45 * k), y, z))) for k in range(1, 8)]
        for part in found:
            part[3] += part[2] * 3.109
        return found
    return still(1021, r.objects(1021), place)


def drawbridge(r):
    """l06/mobys/drawbridge.c: its two rows of rails and the plates between them, all out and unfolded."""
    def row(turn, along):
        def place(thing):
            base, (x, y, z) = own(thing), thing['rotation']
            return [matrix(base[3] + np.array([ahead - 0.49, side, 0.0]) @ base[:3], (x - math.copysign(math.pi / 2, side), y + turn, z))
                    for side in (2.0, -2.0) for ahead in along(side)]
        return place
    return (still(1029, r.objects(1028), row(0.0, lambda _side: range(20, 0, -1)))
            + still(1030, r.objects(1028), row(-math.pi / 2, lambda side: range(20 if side > 0 else 19, 0, -2))))


def spheres(r):
    """shared/props/energy_sphere_holder.c"""
    places = [np.add(thing['position'], (0, 0, 0.85)) for thing in r.objects(1038)]
    return [Turning(1040, places, 3.0)] if places else []


def doors(r):
    """l06/mobys/split_door.c: the other half of a door, which stands open where its settings name no box to open it."""
    apart = float(r.array(0x161F20, '<f4', 1)[0]) if r.number == 6 else 0.0

    def place(thing):
        found = own(thing)
        box, mode = struct.unpack_from('<2i', thing['settings'])
        if box < 0 and mode != 2:
            found[3] -= found[2] * apart
        return found
    return still(1055, r.objects(1054), place)


def teleporters(r):
    """shared/props/teleporter.c, l11/mobys/teleporter.c: the three leaves of a teleporter, shut."""
    def place(thing):
        found, (x, _y, z) = [], thing['rotation']
        for k in range(3):
            leaf = matrix(thing['position'], (x, math.radians(-20.0), z + k * math.tau / 3))
            leaf[3] += leaf[0] * -1.2 + (0, 0, -0.4)
            found.append(leaf)
        return found
    return still(315, r.objects(318 if r.number == 11 else 1135), place)


def halves(r):
    """l11/mobys/link_triggered_moby_motion.c: the second of a pair, turned over."""
    def place(thing):
        (x, y, z), size = thing['rotation'], struct.unpack_from('<f', thing['settings'], 0xC)[0]
        return matrix(np.add(thing['position'], (0, 0, size * 1.9)), (x + math.pi, y, z), size)
    return still(1159, r.objects(1159), place) if r.number == 11 else []


def grid(r):
    """l11/mobys/child_grid_controller.c: four fans of six, shut."""
    if r.number != 11:
        return []
    ahead, aside, down = r.array(0x161F40, '<f4', 3).astype(float)

    def place(thing):
        base, found = own(thing), []
        for row in range(4):
            for column in range(6):
                angle, sign = math.radians((column - 2.5) * 15.0), 1 if row & 1 else -1
                angle += sign * math.radians(90.0)
                angle = sign * min(sign * angle, math.radians(45.0))
                turn = (thing['rotation'][0], thing['rotation'][1], thing['rotation'][2] + (0.0 if row & 1 else math.pi) + angle)
                part = matrix((0, 0, 0), turn)
                part[3] = base[3] + base[0] * (ahead if row < 2 else -ahead) - part[1] * down + base[1] * aside * sign
                found.append(part)
        return found
    return still(1207, r.objects(1157), place)


def gates(r):
    """l11/mobys/two_door_gate.c: the two doors, shut."""
    place = lambda thing: [matrix(np.add(thing['position'], (0, 0, -4.0)), (0, math.radians(-90.0), thing['rotation'][2]), mirrored=side)
                           for side in (False, True)]
    return still(1247, r.objects(1248), place) if r.number == 11 else []


def bars(r):
    """l11/mobys/pokitaru_paired_rotation.c: the mirrored half, turned out of the way like the other (``ambient.turned_bar``)."""
    place = lambda thing: matrix(thing['position'], np.subtract(thing['rotation'], (0, 0, 0.20769417)), mirrored=True)
    return still(65, r.objects(65) if r.number == 11 else [], place)


def shields(r):
    """l13/mobys/forcefield_tower.c, hit_proxy.c"""
    return [Group(1632, [matrix(place, (0, 0, 0), 2.7) for place in places + (0, 0, 0.6)]) for places in tops(r)]


def tops(r):
    """[where the glows of the forcefield towers are, half a unit above their first points]"""
    things = r.objects(170) if r.number == 13 else []
    return [Joints(r, things, 0)(0.0) + (0, 0, 0.5)] if things else []


def column(r):
    """l14/mobys/unfolding_column.c: its hinge."""
    def place(thing):
        found = own(thing)
        return matrix(found[3] + found[0] * 0.48, np.add(thing['rotation'], (0, 3.176, 0)))   # swung down, seen in the running game
    return [Group(1396, group.matrices) for group in still(1396, r.objects(1395) if r.number == 14 else [], place)]


def locks(r):
    """l18/mobys/thruster_pack_lock_green.c"""
    if r.number != 18:
        return []
    things = [dict(thing, position=place) for thing, place in on_ground(r, r.objects(583), 1.5)]
    turned = lambda thing, turn: matrix(thing['position'], np.add(thing['rotation'], (0, 0, turn)), 2.0)
    found = still(1771, things, lambda thing: turned(thing, 0.0)) + still(1776, things, lambda thing: [turned(thing, 0.0), turned(thing, math.pi)])
    return [Group(group.number, group.matrices) for group in found]


def stands(r):
    """l09/mobys/turret_base.c"""
    found = still(324, r.objects(1201), own) if r.number == 9 else []
    for group in found:
        group.owners = (1201,)
    return found


PATHS = 0x70                             # the gameplay file's paths


def path(gameplay, index):
    """The (n, 3) points of a path of the gameplay file."""
    start = struct.unpack_from('<i', gameplay, PATHS)[0]
    count, data = struct.unpack_from('<2i', gameplay, start)
    if not 0 <= index < count:
        raise ValueError(f'the level has no path {index}')
    at = start + data + struct.unpack_from('<i', gameplay, start + 16 + index * 4)[0]
    points = struct.unpack_from('<i', gameplay, at)[0]
    return np.frombuffer(gameplay, '<f4', points * 4, at + 16).reshape(-1, 4)[:, :3].astype(np.float64)


def balls(r):
    found = wires(r)
    return [Balls(found)] if found else []


def hoops(r, moving):
    """The ``Hoops`` of the ships that ``moving`` tells of: {class: ``where`` of ``particles.Flying``}."""
    found = []
    for number in Hoops.COLOURS if r.number == 3 else ():
        things = r.objects(number)
        if things and number in moving:
            found.append(Hoops(number, len(things), moving[number], Joints(r, things[:1], 0).places[0]))
    return found


def treads(r, moving):
    things = r.objects(625) if r.number == 5 else []
    return [Treads(number, things, moving[625]) for number in (872, 873)] if things and 625 in moving else []


def gunners(r):
    things = r.objects(29) if r.number == 13 else []
    return [Gunners(things)] if things else []


def movers(r):
    things = [thing for thing in r.objects(899) if struct.unpack_from('<i', thing['settings'])[0] >= 0] if r.number == 3 else []
    return [Movers(898, [path(r.gameplay, struct.unpack_from('<i', thing['settings'])[0]) for thing in things], things)] if things else []


def rails(r):
    """l02/mobys/transport_pod.c: the pod's two rails, out above and below it."""
    if r.number != 2:
        return []

    def place(up, turn):
        def one(thing):
            above, below = r.boxes(struct.unpack_from('<2i', thing['settings'], 0x60))
            return matrix((*below[3][:2], above[3][2] + up), (0, 0, thing['rotation'][2] + turn))
        return one
    return still(1057, r.objects(713), place(2.0, -1.955)) + still(1058, r.objects(713), place(-4.0, -2.374))   # turns: seen in the running game


def vessels(r):
    things = r.objects(1394) if r.number == 15 else []
    return [Vessels(r, things, r.objects(1250))] if things else []


def explosions(r):
    return [kind(found) for found in vessels(r) for kind in (Flashes, Shards)]


def gunships(r):
    ships = [Gunship(r, thing) for thing in r.objects(*Gunship.LINKS)] if r.number == 8 else []
    return [Parts(number, ships) for number in sorted({ship.number for ship in ships} | {link[0] for ship in ships for link in ship.links.values()})]


def cannon(r):
    """l08/mobys/batalia_cannon.c: the guns and the mount of the cannon nobody sits in."""
    if r.number != 8:
        return []
    offsets = np.stack([r.array(at, '<f4', 3) for at in (0x161B10, 0x161B20, 0x161BF0)])
    hung = lambda thing, which: [np.vstack([own(thing)[:3], own(thing)[3] + offsets[k] @ own(thing)[:3]]) for k in which]
    return still(566, r.objects(440), lambda thing: hung(thing, (0, 1))) + still(1808, r.objects(440), lambda thing: hung(thing, (2,)))


def swarms(r):
    things = r.objects(86) if r.number == 4 else []
    return [Swarms(r, things)] if things else []


def rocks(r):
    """[the ``Asteroids``]: the first asteroid makes the others."""
    things = [thing for thing in r.objects(265) if struct.unpack_from('<i', thing['settings'], 0x10)[0] >= 0] if r.number == 9 else []
    return [Asteroids(r, things[0])] if things else []


def asteroids(r):
    return [group for found in rocks(r) for group in (*(Rocks(found, kind) for kind in range(len(found.CLASSES))), Rings(found))]


def tankers(r):
    things = r.objects(1264) if r.number == 11 else []
    if not things:
        return []
    parts = Tankers(r, things)
    return [parts, Fronts(parts, things), *drips(r)]


def drips(r):
    """[the ``Drips``], one for the drops and their splashes."""
    things = r.objects(1264) if r.number == 11 else []
    sea = liquids.ocean(r.program, r.placed, lambda *_: None) if things else None
    return [shared(r.level, 'drips', lambda: Drips(r, Tankers(r, things), sea['level']))] if sea else []


def pools(r):
    """[the ``Pools`` of a level]"""
    def make(thing):
        return Pools(r, thing, shared(r.level, 'falls', lambda: collections.deque(maxlen=64)))
    return [shared(r.level, 'pools', lambda: make(thing)) for thing in (r.objects(751)[:1] if r.number == 1 else [])]


def dripping(r):
    return [group for own in pools(r) for group in (PoolDrop(own), PoolRing(own))]


def ship(r):
    """Ratchet's ship, where the level's settings (OpenRAC, port/assets/world/gameplay.h) have it land. Which of his three ships that is,
    the saved game says: here the green one up to Umbris, the red one from Batalia and the purple one from Oltanis. Veldin's stands
    at a corner of the level, out of sight, because the one he builds there is a placed object."""
    at = struct.unpack_from('<i', r.gameplay, 0)[0] + 0x2C
    *place, yaw = struct.unpack_from('<4f', r.gameplay, at)
    if place[0] <= 0 or place == [20, 20, 20]:
        return []
    found = Group(531 if r.number < 8 else 532 if r.number < 14 else 533, matrix(place, (0, 0, yaw)))
    found.stands = dict(position=place, rotation=(0, 0, yaw), scale=1.0)
    return [found]


def replaced(level):
    """The classes of placed objects that a group here draws instead, where it takes them."""
    return frozenset({8: (*Gunship.LINKS, 435), 11: (1264,)}.get(level.number, ()) if liquids.supported(level) else ())


MAKERS = (halos, bars, pads, wheels, drawbridge, spheres, doors, teleporters, halves, grid, gates, shields, column, locks, stands, movers,
          gunships, cannon, rails, vessels, explosions, swarms, asteroids, tankers, balls, dripping, ship, gunners)


def made(level, reader, moving=None):
    """([``Group``], notes) of a level; ``reader``: its ``glows.Reader``; ``moving``: as ``particles.made`` has it."""
    from nwo.games.ps2 import attacks
    found, notes = [], []
    if liquids.supported(level):
        for make in (*MAKERS, hoops, treads, *attacks.MAKERS):
            try:
                found += make(reader) if make in MAKERS else make(reader, moving or {})
            except (ValueError, IndexError, KeyError, StopIteration, struct.error) as error:
                notes.append(f'{make.__name__} left out: {error}')
    return found, notes
