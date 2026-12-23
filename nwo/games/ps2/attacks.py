"""What ships of Ratchet & Clank (2002) levels drop from the level's start on, written by hand: the bombs of Novalis' jet, with the debris
they shake from the ceilings, and the rockets of Batalia.

Follows Lombyte (R&C 1 decompiled, GPL-3.0; https://github.com/lombyte-project/Lombyte), ``src/overlays``; each part names its file
there. The objects are ``spawned.Group``s; ``particles`` makes the fire and smoke of the same flights. Places are in the games' axes,
times in ticks of the level's time.
"""
from __future__ import annotations

import collections
import math
import struct

import numpy as np

from nwo.games.ps2 import effects, spawned
from nwo.games.ps2.spawned import Group, matrix

TICK = effects.TICK


def way_of(step):
    """The rotation of something that flies along ``step``."""
    return np.array([0.0, -math.atan2(step[2], math.hypot(step[0], step[1])), math.atan2(step[1], step[0])])


class Course:
    """The way of a ship that flies a closed path: compute_path_node_tangent and evaluate_cubic_hermite_segment of
    shared/rendering/effects/spawn_type_10_particle.c, at one speed (units a tick), from the start of the level on. Its first stretch
    skips a point, as in the game."""

    PARTS = 20

    def __init__(self, points, start, tension, bias, speed):
        if np.linalg.norm(points[0] - points[-1]) < 0.5:
            points = points[:-1]
        count = self.count = len(points)
        before, after = points - np.roll(points, 1, 0), np.roll(points, -1, 0) - points
        tangents = before * ((1 - tension) * (1 + bias) / 2) + after * ((1 - tension) * (1 - bias) / 2)
        most = 1.1 * np.minimum(np.linalg.norm(before, axis=1), np.linalg.norm(after, axis=1))
        tangents *= np.minimum(most / np.maximum(np.linalg.norm(tangents, axis=1), 1e-9), 1.0)[:, None]
        first = int(np.argmin(np.linalg.norm(points - start, axis=1)))
        self.first = 0 if first == count - 1 else first
        order = [self.first, *range(self.first + 2, self.first + count + 3)]         # once round and back at the second point
        t = np.arange(self.PARTS)[:, None] / self.PARTS
        a, b, c, d = 2 * t**3 - 3 * t**2 + 1, t**3 - 2 * t**2 + t, t**3 - t**2, 3 * t**2 - 2 * t**3
        legs = [a * points[i % count] + b * tangents[i % count] + c * tangents[j % count] + d * points[j % count] for i, j in zip(order, order[1:])]
        self.places = np.concatenate([*legs, points[[order[-1] % count]]])
        self.ends = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(self.places, axis=0), axis=1))]) / speed
        self.nodes = {node % count: float(self.ends[k * self.PARTS]) for k, node in enumerate(order[:-1])}   # when it is at each point
        self.nodes.pop(self.first, None)
        self.again = float(self.ends[self.PARTS])            # from here on the way repeats
        self.lap = float(self.ends[-1]) - self.again

    def at(self, tick):
        """(place, rotation without the roll)."""
        if tick > self.ends[-1]:
            tick = self.again + (tick - self.again) % self.lap
        place, ahead = (np.array([np.interp(when, self.ends, self.places[:, k]) for k in range(3)]) for when in (tick, tick + 1))
        return place, way_of(ahead - place)


Shot = collections.namedtuple('Shot', 'began end place step')      # its first and last tick, where it started, its way a tick


class Bombs:
    """l01/mobys/bomber_jet.c, class 688, and shared/enemies/bomber_jet_projectile.c, class 686: at four points of its path the jet
    drops a bomb on one of the places its settings name for that point. ``where``: where the jets are at a tick, as
    ``particles.Flying`` has it, or None. The game looks whether the camera sees the target, and slows the jet far from the camera;
    neither is done here."""

    SPEED, AFTER = 160 / 60, 200

    def __init__(self, r, thing, row, where=None, seed=1):
        own = thing['settings']
        tension, bias, speed = struct.unpack_from('<3f', own, 0xF4)
        way = spawned.path(r.gameplay, struct.unpack_from('<i', own, 0x74)[0])
        self.course = Course(way, np.array(thing['position']), tension, bias, speed * 2)
        self.scale, self.row, self.where, self.seed, self.cache = thing['scale'], row, where, seed, {}
        self.guns = [spawned.Joints(r, [dict(thing, position=(0, 0, 0), rotation=(0, 0, 0))], k)(0.0)[0] for k in (0, 1)]
        stops = np.flatnonzero(self._fourth(r.gameplay, struct.unpack_from('<i', own, 0x74)[0]) == 1.0)[:4].tolist()
        targets = np.array(struct.unpack_from('<16i', own, 0x190)).reshape(4, 4)
        self.drops = sorted((self.course.nodes[stop], [box[3] for box in r.boxes(names)]) for stop, names in zip(stops, targets.tolist()) if max(names) >= 0)
        laps = getattr(where, 'laps', None)
        if laps is not None and laps[row] > 0:
            self.course.lap = float(laps[row])             # or the bombs would fall behind the jet, lap by lap
        self.shaken = [k for k in struct.unpack_from('<8i', own, 0x1D0) if k >= 0]
        self.ends = [None]

    @staticmethod
    def _fourth(gameplay, index):
        start = struct.unpack_from('<i', gameplay, spawned.PATHS)[0]
        at = start + struct.unpack_from('<i', gameplay, start + 4)[0] + struct.unpack_from('<i', gameplay, start + 16 + index * 4)[0]
        return np.frombuffer(gameplay, '<f4', struct.unpack_from('<i', gameplay, at)[0] * 4, at + 16).reshape(-1, 4)[:, 3]

    def _shot(self, number):
        if number not in self.cache:
            lap, which = divmod(number, len(self.drops))
            when, targets = self.drops[which]
            began = math.ceil(when + lap * self.course.lap)
            aim = targets[int(np.random.default_rng((self.seed, number)).integers(0, len(targets)))]
            gun = self.guns[1 - number % 2]                    # by turns, the second first
            if self.where is None:
                place, turn = self.course.at(began)
                gun = gun @ matrix((0, 0, 0), turn)[:3] + place
            else:
                places, axes = self.where(began)
                gun = gun / self.scale @ np.asarray(axes[self.row]) + places[self.row]
            far = float(np.linalg.norm(aim - gun))
            self.cache[number] = Shot(began, began + max(math.ceil(far / self.SPEED) - 1, 1), gun, (aim - gun) / far * self.SPEED), aim
        return self.cache[number]

    def shots(self, tick):
        """[(number, ``Shot``, where it bursts)] that fly or burst around a tick."""
        found = []
        if tick >= 0 and self.drops:
            number = (int(max(tick - self.AFTER, 0) // self.course.lap)) * len(self.drops)
            while True:
                shot, aim = self._shot(number)
                if shot.began > tick:
                    break
                if tick < shot.end + self.AFTER:
                    found.append((number, shot, aim))
                number += 1
            for old in [old for old in self.cache if old < number - 16]:
                del self.cache[old]
        return found

    def bursts(self, tick):
        """[(0, the bomb's number, ticks since it burst, where)]"""
        return [(0, number, tick - shot.end, aim) for number, shot, aim in self.shots(tick) if tick >= shot.end]


class Falling(Group):
    """The bombs, class 686."""

    moves, SIZE = True, 0.25

    def __init__(self, bombs):
        self.bombs = bombs
        super().__init__(686, np.zeros((4, 4, 3)))

    def at(self, clock, _eye):
        found, alphas = np.zeros((4, 4, 3)), np.zeros(4)
        for number, shot, _aim in self.bombs.shots(clock * 60):
            if clock * 60 < shot.end:
                found[number % 4] = matrix(shot.place + shot.step * (clock * 60 - shot.began + 1), way_of(shot.step), self.SIZE)
                alphas[number % 4] = 1.0
        return found, alphas


# The glows of a bomb: (size, how long, colour, alpha, how far away the camera must be, which one).
BOMB_GLOWS = ((32.0, 15, (127, 127, 127), 0x20, 9.0), (32.0, 24, (127, 127, 127), 0x20, 9.0), (32.0, 20, (127, 127, 0), 0x30, 0.0),
              (16.0, 19, (255, 255, 255), 0x20, 0.0), (30.0, 15, (127, 127, 127), 0x20, 100.0), (30.0, 24, (127, 127, 127), 0x20, 100.0),
              (30.0, 20, (127, 127, 0), 0x30, 100.0), (15.0, 19, (255, 255, 255), 0x20, 100.0))


class Rubble:
    """l01/mobys/rising_debris_emitter.c, class 700, and shared/props/rock.c, classes 696 to 698: dust and stones from a ceiling for one
    to three seconds after a bomb. Only where the camera is in the emitter's box; in the game Ratchet must be in it too. A stone
    falls through what it meets in its first 0.75 seconds, then bounces until it lies still, and falls to dust."""

    CLASSES, MOST, FREE, SIZE = (696, 697, 698), 12, 45, 0.05
    PULL, REST, LEAP = 9.8 * TICK * TICK, 0.5 * TICK, 30

    def __init__(self, r, bombs, seed=1):
        self.random, self.bombs, self.collision, self.tick, self.found = np.random.default_rng(seed), bombs, r.collision, None, None
        self.vents = []
        for index in bombs.shaken:
            thing = r.placed[index] if index < len(r.placed) else None
            if thing and thing['number'] == 700:
                box, height = struct.unpack_from('<if', thing['settings'], 8)
                self.vents.append((r.boxes([box]), np.array(thing['position']) + (0, 0, height)))
        self.left, self.idle = np.zeros(len(self.vents), int), np.zeros(len(self.vents), int)
        self.news = collections.deque(maxlen=256)              # ('dust', where) and ('ends', where, speed) for ``particles.Dust``
        count = self.count = self.MOST * len(self.CLASSES)
        self.places, self.speeds, self.turns = (np.zeros((count, 3)) for _ in range(3))
        self.spins, self.age, self.lasts = np.zeros(count), np.zeros(count, int), np.zeros(count, int)    # ``lasts`` 0: a free one

    @staticmethod
    def _in(eye, boxes):
        return any((np.abs(np.linalg.solve(box[:3].T, eye - box[3])) <= 1).all() for box in boxes)

    def _fall(self, k):
        r, old = self.random, self.places[k].copy()
        self.speeds[k, 2] -= self.PULL
        step = self.speeds[k].copy()
        self.places[k] += step
        self.turns[k, 2] += self.spins[k]
        self.age[k] += 1
        low = (self.places[k] < 2).any()
        if self.age[k] >= self.FREE and self.collision and not low:
            tris = self.collision.around(np.minimum(old, self.places[k]), np.maximum(old, self.places[k]))
            share, out = effects.faces(old[None], step[None], tris, np.zeros(len(tris), int)) if len(tris) else (np.ones(1), None)
            if share[0] < 1:
                aside = r.uniform(-math.pi, math.pi, 2)
                pace = r.uniform(0, 1, 2) * abs(step[2]) * 0.35
                self.speeds[k] = (step - out[0] * 2 * (step @ out[0])) * r.uniform(0.07, 0.13) + (math.cos(aside[0]) * pace[0], math.sin(aside[1]) * pace[1], 0)
                self.places[k], self.turns[k] = old + step * share[0] + out[0] * 0.1, r.uniform(-math.pi, math.pi, 3)
                self.spins[k] = -math.copysign(r.uniform(math.pi / 2, math.tau) * TICK, self.spins[k])
        if low:
            self.lasts[k] = 0
        elif self.age[k] >= self.lasts[k] or self.age[k] >= self.FREE and np.linalg.norm(self.speeds[k]) < self.REST:
            self.news.append(('ends', self.places[k].copy(), self.speeds[k].copy()))
            self.lasts[k] = 0

    def _tick(self, tick, eye):
        r = self.random
        if any(shot.end == tick for _number, shot, _aim in self.bombs.shots(tick)):
            for k, (boxes, _place) in enumerate(self.vents):
                if self.left[k] == 0 and self.idle[k] == 0 and self._in(eye, boxes):
                    self.left[k] = r.integers(60, 181)
        for k in np.flatnonzero(self.lasts):
            self._fall(k)
        self.idle = np.maximum(self.idle - 1, 0)
        for k in np.flatnonzero(self.left):
            self.left[k] -= 1
            if self.left[k] == 0:
                self.idle[k] = 120
            place = self.vents[k][1]
            self.news += [('dust', place), ('dust', place)]
            kind = r.integers(0, len(self.CLASSES))
            free = np.flatnonzero(self.lasts[kind * self.MOST:(kind + 1) * self.MOST] == 0)
            if r.integers(0, 100) < 5 and len(free):
                at, turn = kind * self.MOST + free[0], r.uniform(-math.pi, math.pi)
                away = r.uniform(0, 0.25)
                self.places[at] = place + (math.cos(turn) * away, math.sin(turn) * away, 0)
                self.speeds[at] = *(r.uniform(-0.5, 0.5, 2) * TICK), 0.0
                self.turns[at], self.spins[at] = r.uniform(-math.pi, math.pi, 3), r.uniform(math.pi / 2, math.tau) * TICK * r.choice((-1, 1))
                self.age[at], self.lasts[at] = 0, r.integers(180, 301)

    def step(self, clock, eye):
        now = int(clock * 60 + 1e-6)
        if self.tick is None or not 0 <= now - self.tick <= self.LEAP:
            self.tick = now
        while self.tick < now:
            self.tick += 1
            self._tick(self.tick, np.asarray(eye, np.float64))


class Stones(Group):
    """The stones of one class."""

    moves = True

    def __init__(self, rubble, kind):
        self.rubble, self.own = rubble, slice(kind * rubble.MOST, (kind + 1) * rubble.MOST)
        super().__init__(rubble.CLASSES[kind], np.zeros((rubble.MOST, 4, 3)))

    def at(self, clock, eye):
        rubble = self.rubble
        rubble.step(clock, eye)
        there = (rubble.lasts[self.own] > 0).astype(float)
        found = spawned.world.euler_columns(rubble.places[self.own], rubble.turns[self.own], np.full(rubble.MOST, rubble.SIZE))[:, :, :3]
        return found * there[:, None, None], there


def bombs(r, moving=None):
    """[the ``Bombs`` of the jets that fly from the start]. One with a box waits for Ratchet to be in it."""
    things = r.objects(688) if r.number == 1 else []
    where = (moving or {}).get(688)
    return [spawned.shared(r.level, f'bombs {row}', lambda row=row, thing=thing: Bombs(r, thing, row, where)) for row, thing in enumerate(things)
            if struct.unpack_from('<i', thing['settings'], 0x170)[0] < 0]


def rubble(r, moving=None):
    return [spawned.shared(r.level, f'rubble {k}', lambda own=own: Rubble(r, own)) for k, own in enumerate(bombs(r, moving))]


def bombing(r, moving=None):
    found = [group for own in bombs(r, moving) for group in (Falling(own), spawned.Flashes(own, BOMB_GLOWS))]
    return found + [Stones(own, kind) for own in rubble(r, moving) for kind in range(len(Rubble.CLASSES))]


class Rockets:
    """l08/mobys/gunship.c, shrub.c and heavy_gunship.c, classes 444, 462 and 463, and rocket.c, class 435: each of the flying ships
    fires a rocket every five to ten seconds, which bends down and any way it likes. It meets nothing (the game's test for that is
    empty) and bursts where it leaves the level: mostly under the ground. One near Ratchet would burst there; none does here."""

    PART, POINT, SPEED, TURN, SIZE, MOST, LIMITS, AFTER = 4, 1, 20 * TICK, math.radians(30) * TICK, 0.75, 1800, (5.0, 500.0), 300

    def __init__(self, r, ships, seed=1):
        zero = dict(position=(0, 0, 0), rotation=(0, 0, 0), settings=b'', scale=1.0)
        self.ships, self.muzzles = [spawned.Gunship(r, ship) for ship in ships], {}
        for ship in self.ships:
            number = ship.links[self.PART][0]
            self.muzzles[number] = spawned.Joints(r, [dict(zero, number=number)], self.POINT)(0.0)[0]
        self.randoms = [np.random.default_rng((seed, lane)) for lane in range(len(ships))]
        self.fired, self.kept = [[] for _ in ships], {}         # when each ship fires, and {(ship, shot): its flight}
        self.ends = [None] * len(ships)

    def _flight(self, lane, number):
        """(first tick, places, rotations) of a rocket."""
        if (lane, number) not in self.kept:
            began, pitch, yaw = self.fired[lane][number]
            ship, ticks = self.ships[lane], np.arange(1, self.MOST + 1)
            part = ship.parts(began * TICK, None)[self.PART]
            place = self.muzzles[ship.links[self.PART][0]] @ part[:3] + part[3]
            start = math.atan2(part[0, 1], part[0, 0])
            aside = (yaw - start + math.pi) % math.tau - math.pi
            yaws, downs = start + math.copysign(1, aside) * np.minimum(ticks * self.TURN, abs(aside)), np.minimum(ticks * self.TURN, pitch)
            steps = np.stack([np.cos(yaws) * np.cos(downs), np.sin(yaws) * np.cos(downs), -np.sin(downs)], -1) * self.SPEED
            places = place + np.cumsum(steps, 0)
            out = ((places < self.LIMITS[0]) | (places > self.LIMITS[1])).any(axis=1)
            last = int(np.argmax(out)) if out.any() else self.MOST - 1
            self.kept[lane, number] = began, places[:last + 1], np.stack([ticks * math.tau * TICK, downs, yaws], -1)[:last + 1]
        return self.kept[lane, number]

    def flights(self, tick):
        """[(ship, number, ticks since it started, places, rotations)] of those that fly or burst around a tick."""
        found = []
        for lane, (random, fired) in enumerate(zip(self.randoms, self.fired)):
            while not fired or fired[-1][0] <= tick:
                fired.append(((fired[-1][0] if fired else 0) + int(random.uniform(300, 600)), random.uniform(math.radians(15), math.radians(30)),
                              random.uniform(-math.pi, math.pi)))
            for number in range(len(fired) - 1, -1, -1):
                began = fired[number][0]
                if began > tick:
                    continue
                if tick - began > self.MOST + self.AFTER:
                    self.kept.pop((lane, number), None)
                    break
                _began, places, turns = self._flight(lane, number)
                if tick - began < len(places) + self.AFTER:
                    found.append((lane, number, tick - began, places, turns))
        return found

    def bursts(self, tick):
        return [(lane, number, since - len(places), places[-1]) for lane, number, since, places, _turns in self.flights(tick) if since >= len(places)]


class Flying(Group):
    """The rockets of the ships."""

    moves, EACH = True, 7           # the most of one ship at a time: 1,800 ticks at 300 each, and one more

    def __init__(self, rockets):
        self.rockets, count = rockets, len(rockets.ships) * self.EACH
        super().__init__(435, np.zeros((count, 4, 3)))
        self.colours = [(0x80, 0x40, 0x50)] * count

    def at(self, clock, _eye):
        found, alphas = np.zeros((len(self.matrices), 4, 3)), np.zeros(len(self.matrices))
        for lane, number, since, places, turns in self.rockets.flights(clock * 60):
            if since < len(places):
                row = lane * self.EACH + number % self.EACH
                found[row], alphas[row] = matrix(places[int(since)], turns[int(since)], self.rockets.SIZE), 1.0
        return found, alphas


class Blast:
    """One explosion, as ``spawned.Flashes`` and the like ask for it."""

    def __init__(self, tick, place, parts, balls):
        self.tick, self.place, self.parts, self.balls, self.ends = tick, place, parts, balls, [place]

    def bursts(self, tick):
        return [(0, 0, tick - self.tick, self.place)] if self.tick <= tick < self.tick + 300 else []


class Raid:
    """rocket.c again: the placed rocket that Ratchet's start sets off, once, nine ticks after the level's. It flies its path and blows up
    the shuttle at the end of it, which the viewer leaves standing."""

    SPEED, WAIT, PIECES = 25 * TICK, 9, 30
    SPINS, FALLS, FADES = math.radians(240) * TICK, 10.8 * TICK * TICK, 21

    def __init__(self, r, thing, shuttle, seed=1):
        way = spawned.path(r.gameplay, struct.unpack_from('<i', thing['settings'], 0x64)[0])
        place, self.places = way[0].copy(), []
        for point in way[1:]:
            while np.linalg.norm(place - point) >= 0.5:
                place = place + spawned.unit(point - place) * self.SPEED
                self.places.append(place)
        self.places, self.thing, random = np.array(self.places), thing, np.random.default_rng(seed)
        end = self.end = self.WAIT + len(self.places)
        box, = r.boxes([struct.unpack_from('<i', thing['settings'], 0x88)[0]])
        self.blasts = [Blast(end, np.array(shuttle['position']), (50, 60, 60), spawned.Flashes.sized(12.0, 8.0, 9.0)),
                       Blast(end, self.places[-1], (30, 20, 20), spawned.Flashes.sized(6.0, 4.0, 9.0))]
        count = self.PIECES
        self.kinds, self.starts = random.integers(782, 784, count), random.uniform(-1, 1, (count, 3)) @ box[:3] + box[3]
        away = self.starts - self.places[-1]
        away[:, :2] *= (random.uniform(12, 15, count) / np.maximum(np.linalg.norm(away[:, :2], axis=1), 1e-9))[:, None]
        away[:, 2] = random.uniform(6, 18, count)
        self.speeds, self.turns, self.spins = away * TICK, random.uniform(-math.pi, math.pi, (count, 3)), random.uniform(-self.SPINS, self.SPINS, (count, 3))
        self.lasts = random.uniform(60, 90, count).astype(int)

    def rocket(self, tick):
        """The matrix of the rocket, or None once it is gone."""
        since = int(tick) - self.WAIT
        if since < 0:
            return matrix(self.places[0], self.thing['rotation'])
        if since >= len(self.places) - 1:
            return None
        return matrix(self.places[since], way_of(self.places[since + 1] - self.places[since]))


class Placed(Group):
    """The rockets that the gameplay file places: at the start of their paths, but for the one of ``Raid``."""

    moves = True

    def __init__(self, r, things, raids):
        self.still = [matrix(spawned.path(r.gameplay, struct.unpack_from('<i', thing['settings'], 0x64)[0])[0], thing['rotation']) for thing in things]
        self.raids = {things.index(raid.thing): raid for raid in raids}
        super().__init__(435, self.still, things)
        self.paces = np.ones(len(things))

    def at(self, clock, _eye):
        found = [self.raids[k].rocket(clock * 60) if k in self.raids else own for k, own in enumerate(self.still)]
        return np.array([np.zeros((4, 3)) if one is None else one for one in found]), np.array([float(one is not None) for one in found])


class Pieces(Group):
    """shared/enemies/blarg_gun.c, classes 782 and 783: what flies off the shuttle. The game's pieces are points that meet nothing."""

    moves = True

    def __init__(self, raid, number):
        self.raid, self.own = raid, np.flatnonzero(raid.kinds == number)
        super().__init__(number, np.zeros((len(self.own), 4, 3)))

    def at(self, clock, _eye):
        raid, own, since = self.raid, self.own, clock * 60 - self.raid.end
        left = np.where((since >= 0) & (since < raid.lasts[own] + raid.FADES), 1.0, 0.0)
        alphas = left * np.minimum(1 - (since - raid.lasts[own] + 1) * 6 / 128, 1.0)
        places = raid.starts[own] + raid.speeds[own] * since - np.outer(np.full(len(own), since * (since + 1) / 2 * raid.FALLS), (0, 0, 1))
        found = spawned.world.euler_columns(places, raid.turns[own] + raid.spins[own] * since, np.ones(len(own)))[:, :, :3]
        return found * left[:, None, None], alphas


def rockets(r):
    """[the ``Rockets`` of a level's ships]"""
    ships = r.objects(*spawned.Gunship.LINKS) if r.number == 8 else []
    return [spawned.shared(r.level, 'rockets', lambda: Rockets(r, ships))] if ships else []


def raids(r):
    """[the ``Raid`` of each placed rocket that Ratchet is near enough to at the start]; the others wait for him."""
    found = []
    for k, thing in enumerate(r.objects(435) if r.number == 8 else []):
        shuttle = next((other for other in r.objects(424) if other['group'] == thing['group']), None)
        if shuttle:
            found.append(spawned.shared(r.level, f'raid {k}', lambda thing=thing, shuttle=shuttle: Raid(r, thing, shuttle)))
    return found


def shooting(r, _moving=None):
    found = [group for own in rockets(r) for group in (Flying(own), spawned.Flashes(own, spawned.Flashes.sized(3.0, 2.0, 9.0)), spawned.Shards(own))]
    raided = raids(r)
    if raided:
        found.append(Placed(r, r.objects(435), raided))
    for raid in raided:
        found += [Pieces(raid, number) for number in (782, 783)]
        found += [group for blast in raid.blasts for group in (spawned.Flashes(blast, blast.balls), spawned.Shards(blast))]
    return found


MAKERS = (bombing, shooting)
