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

import math
import struct

import numpy as np

from nwo.games.ps2 import anim, liquids, moby, moby_motion, world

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

    def __init__(self, r, things, point):
        number, level = things[0]['number'], r.level
        start = next(row[1] for row in level.classes('moby') if row[0] == number)
        blob = level.block(start)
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


# -- groups --------------------------------------------------------------------------------------------------

class Group:
    """Objects of class ``number``: ``matrices`` (n, 4, 3) in the games' axes, over the class's own scale; ``colours`` and
    ``selects`` say how each is lit."""

    moves, owners = False, ()
    paces = None        # how fast each plays its sequence, for a class that keeps moving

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


class Asteroids:
    """l09/mobys/asteroid.c: rocks that drift along a path in the sky, which moves with the camera, and rocks that fall. The game makes
    a new one somewhat at random as one goes; here each goes through the same turns again, with other places for the falling ones."""

    CLASSES, DRIFTING, FALLING, CYCLES = (263, 264, 265, 266), 50, 23, 32
    REACH, EVERY, LOW = 100.0, 40 / 60, 25.0        # how far one is drawn at most, how often one falls, where the lava is
    MIDDLE, HEIGHT = 256.0, 100.0

    def __init__(self, r, maker, seed=1):
        random, n, self.maker = np.random.default_rng(seed), self.DRIFTING, maker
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
        # The falling ones: a table of flights, each rock going through its own row of it.
        shape = (self.FALLING, self.CYCLES)
        around, out = random.uniform(-math.pi, math.pi, shape), random.uniform(0.0, 250.0, shape)
        aim = np.stack([np.cos(around) * out + self.MIDDLE, np.sin(around) * out + self.MIDDLE, np.full(shape, self.HEIGHT)], -1)
        self.source = aim + np.stack([1000 + random.uniform(-100, 100, shape), 500 + random.uniform(-100, 100, shape), random.uniform(200, 250, shape)], -1)
        for spot in aim.reshape(-1, 3):
            ground = r.collision.highest(spot[0], spot[1], self.HEIGHT + 0.5, 0.0) if r.collision else None
            spot[2] = max(self.LOW, ground if ground is not None else self.LOW)
        self.flight, pace = aim - self.source, random.uniform(110.0, 130.0, shape)
        self.lasts = np.linalg.norm(self.flight, axis=-1) / pace
        self.bulk, self.offset = random.uniform(0.5, 1.0, shape), random.uniform(0.0, 1.0, self.FALLING)
        total = n + self.FALLING
        self.kinds = random.integers(0, len(self.CLASSES), total)
        self.spins = np.concatenate([random.uniform(-0.3, 0.3, (n, 2)), random.uniform(-0.9, 0.9, (self.FALLING, 2))]) * math.pi / 3
        self.clock = self.found = None

    def all(self, clock, eye):
        """(matrices, alphas) of every rock."""
        eye = self.centre if eye is None else np.asarray(eye, np.float64)
        key = clock, *eye
        if self.clock == key:
            return self.found
        gone = (self.start + self.speed * clock) % self.ends[-1]
        leg = np.clip(np.searchsorted(self.ends, gone, 'right') - 1, 0, len(self.lengths) - 1)
        share = (gone - self.ends[leg]) / self.lengths[leg]
        drifting = self.way[leg] + (self.way[leg + 1] - self.way[leg]) * share[:, None] + self.off + eye - self.centre
        alphas = np.where(leg == 0, share, np.where(leg == len(self.lengths) - 1, 1 - share, 1.0))
        turn = self.FALLING * self.EVERY
        at = clock / turn + self.offset
        row, flown = np.arange(self.FALLING), at % 1.0 * turn
        cycle = at.astype(int) % self.CYCLES
        lasts = self.lasts[row, cycle]
        falling = self.source[row, cycle] + self.flight[row, cycle] * np.minimum(flown / lasts, 1.0)[:, None]
        size, way = self.bulk[row, cycle], falling - eye
        far = np.linalg.norm(way, axis=1)
        drawn = (far > self.REACH) & (falling[:, 2] > self.LOW + 2)
        near = np.where(drawn, self.REACH / np.maximum(far, 1e-6), 1.0)     # a far one is drawn nearer and smaller
        turned = self.spins * clock * 60 / 60
        turns = np.stack([turned[:, 0], turned.sum(1), turned[:, 0] * 0], -1)
        found = world.euler_columns(np.concatenate([drifting, eye + way * near[:, None]]), turns, np.concatenate([self.sizes, size * near]))[:, :, :3]
        self.clock, self.found = key, (found, np.concatenate([alphas, (flown < lasts).astype(float)]))
        return self.found


class Rocks(Group):
    """The asteroids of one class."""

    moves = True

    def __init__(self, asteroids, kind):
        self.asteroids, self.which = asteroids, np.flatnonzero(asteroids.kinds == kind)
        super().__init__(asteroids.CLASSES[kind], self.at(0.0, None)[0])
        self.colours = [(0x80,) * 3 if k < asteroids.DRIFTING else colour for k, colour in zip(self.which, self.colours)]

    def at(self, clock, eye):
        matrices, alphas = self.asteroids.all(clock, eye)
        return matrices[self.which], alphas[self.which]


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
        super().__init__(1524, self._matrices())

    def _matrices(self):
        return world.euler_columns(self.places, self.turns, self.sizes)[:, :, :3]

    def _tick(self, matrices, moved, eye):
        second = self.TICKS
        self.going[:, 2] -= np.where(self.wet, self.sinks, self.falls) / second ** 2
        enters = (self.sizes > 0) & ~self.wet & (self.places[:, 2] < self.sea)
        self.going[enters] *= self.enters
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


class Rings(Group):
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


class Gunship:
    """l08/mobys/gunship.c: the parts of the gunship. Three of them turn, and carry the rest. The one with the gun looks at the
    camera, which stands for Ratchet."""

    SPIN = math.radians(30.0)
    # (class, the part it hangs on, its own point, that part's point, mirrored); part 0 is the ship.
    LINKS = {3: (449, 0, 0, 2, False), 1: (450, 0, 0, 3, False), 2: (450, 0, 0, 4, True), 7: (448, 0, 0, 0, False), 8: (448, 0, 1, 1, False),
             9: (448, 8, 1, 0, False), 5: (445, 9, 0, 0, False), 6: (442, 7, 1, 1, False), 4: (441, 6, 0, 0, False),
             **{first + k: (443, on, 0, k + 2, False) for first, on in ((10, 7), (18, 8), (26, 9)) for k in range(8)}}
    TURNS = {7: 1, 8: -1, 9: 1}

    def __init__(self, r, ship):
        points = {(number, point) for number, _on, point, _at, _m in self.LINKS.values()}
        points |= {(ship['number'] if on == 0 else self.LINKS[on][0], at) for _n, on, _p, at, _m in self.LINKS.values()}
        self.local, zero = {}, dict(position=(0, 0, 0), rotation=(0, 0, 0), settings=b'')
        for number, point in points:
            self.local[number, point] = Joints(r, [dict(zero, number=number, scale=ship['scale'] if number == ship['number'] else 1.0)], point)(0.0)[0]
        self.ship = ship
        self.clock, self.found = None, None

    def parts(self, clock, eye):
        """{part: its (4, 3) matrix}."""
        if self.found and self.clock == (clock, *(() if eye is None else eye)):
            return self.found
        yaw, found, turned = self.ship['rotation'][2], {0: own(self.ship)}, {}
        for part, (number, on, point, at, mirrored) in self.LINKS.items():
            holder = found[on]
            holding = self.local[self.ship['number'] if on == 0 else self.LINKS[on][0], at] @ holder[:3] + holder[3]
            turn = (0.0, 0.0, yaw)
            if part in self.TURNS:
                turn = (self.TURNS[part] * self.SPIN * clock, 0.0, yaw)
            elif part == 3 and eye is not None:
                turn = (0.0, 0.0, math.atan2(eye[1] - holding[1], eye[0] - holding[0]))
            if (turn, mirrored) not in turned:
                turned[turn, mirrored] = matrix((0, 0, 0), turn, mirrored=mirrored)
            frame = turned[turn, mirrored].copy()
            frame[3] = holding - self.local[number, point] @ frame[:3]
            found[part] = frame
        self.clock, self.found = (clock, *(() if eye is None else eye)), found
        return found


class Parts(Group):
    """The gunship's parts of one class."""

    moves = True

    def __init__(self, number, gunship):
        self.gunship, self.which = gunship, [part for part, link in gunship.LINKS.items() if link[0] == number]
        super().__init__(number, self.at(0.0, None)[0], [gunship.ship])

    def at(self, clock, eye):
        parts = self.gunship.parts(clock, eye)
        return np.stack([parts[k] for k in self.which]), np.ones(len(self.which))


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
    """l06/mobys/drawbridge.c: its rows of plates, drawn in. The twenty rails of each side stand in one place, so one is given."""
    def rails(thing):
        base = own(thing)
        return [np.vstack([base[:3], base[3] + np.array([-0.49, side, 0.0]) @ base[:3]]) for side in (2.0, -2.0)]

    def plates(thing):
        base, found = own(thing), []
        for k in range(10):
            least = -0.6 + (4 - k) * 0.25
            for side, along in ((2.0, max(-2.0 * k, least)), (-2.0, max(-2.0 * k - 1.0, least))):
                found.append(np.vstack([base[:3], base[3] + np.array([-0.49 + along, side, 0.0]) @ base[:3]]))
        return found
    return still(1029, r.objects(1028), rails) + still(1030, r.objects(1028), plates)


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
    """l11/mobys/pokitaru_paired_rotation.c: the mirrored half, until the two turn."""
    return still(65, r.objects(65) if r.number == 11 else [], lambda thing: own(thing) * np.array([*MIRROR, 1.0])[:, None])


def shields(r):
    """l13/mobys/forcefield_tower.c, hit_proxy.c"""
    things = r.objects(170) if r.number == 13 else []
    if not things:
        return []
    places = Joints(r, things, 0)(0.0) + (0, 0, 1.1)
    return [Group(1632, [matrix(place, (0, 0, 0), 2.7) for place in places])]


def column(r):
    """l14/mobys/unfolding_column.c: its hinge."""
    def place(thing):
        found = own(thing)
        found[3] += found[0] * 0.48
        return found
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
    return still(324, r.objects(1201), own) if r.number == 9 else []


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


def rings(r, moving):
    """The ``Rings`` of the ships that ``moving`` tells of: {class: ``where`` of ``particles.Flying``}."""
    found = []
    for number in Rings.COLOURS if r.number == 3 else ():
        things = r.objects(number)
        if things and number in moving:
            found.append(Rings(number, len(things), moving[number], Joints(r, things[:1], 0).places[0]))
    return found


def movers(r):
    things = [thing for thing in r.objects(899) if struct.unpack_from('<i', thing['settings'])[0] >= 0] if r.number == 3 else []
    return [Movers(898, [path(r.gameplay, struct.unpack_from('<i', thing['settings'])[0]) for thing in things], things)] if things else []


def gunship(r):
    things = r.objects(444) if r.number == 8 else []
    if not things:
        return []
    ship = Gunship(r, things[0])
    return [Parts(number, ship) for number in sorted({link[0] for link in ship.LINKS.values()})]


def swarms(r):
    things = r.objects(86) if r.number == 4 else []
    return [Swarms(r, things)] if things else []


def asteroids(r):
    """The first asteroid makes the others."""
    things = [thing for thing in r.objects(265) if struct.unpack_from('<i', thing['settings'], 0x10)[0] >= 0] if r.number == 9 else []
    if not things:
        return []
    rocks = Asteroids(r, things[0])
    return [Rocks(rocks, kind) for kind in range(len(rocks.CLASSES))]


def tankers(r):
    things = r.objects(1264) if r.number == 11 else []
    if not things:
        return []
    parts = Tankers(r, things)
    sea = liquids.ocean(r.program, r.placed, r.picture)
    return [parts, Fronts(parts, things), *([Drips(r, parts, sea['level'])] if sea else [])]


def replaced(level):
    """The classes of placed objects that a group here draws instead, where it takes them."""
    return frozenset({1264}) if liquids.supported(level) and level.number == 11 else frozenset()


MAKERS = (halos, bars, pads, wheels, drawbridge, spheres, doors, teleporters, halves, grid, gates, shields, column, locks, stands, movers,
          gunship, swarms, asteroids, tankers, balls)


def made(level, reader, moving=None):
    """([``Group``], notes) of a level; ``reader``: its ``glows.Reader``; ``moving``: as ``particles.made`` has it."""
    found, notes = [], []
    if liquids.supported(level):
        for make in (*MAKERS, rings):
            try:
                found += make(reader, moving or {}) if make is rings else make(reader)
            except (ValueError, IndexError, KeyError, StopIteration, struct.error) as error:
                notes.append(f'{make.__name__} left out: {error}')
    return found, notes
