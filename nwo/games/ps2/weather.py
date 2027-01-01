"""The weather of Going Commando's levels: the rain of Oozla and Gorn, the snow of Grelbin and that of Siberius. It surrounds the
camera, so it is computed while the level is shown.

Read as disassembly from the level programs of the USA disc (v2.00); the comments give the level and the address of each function. Class
1400 makes rain or, in some levels, snow by the rules of Ratchet & Clank's (``effects.Rain``). Class 4844 is Siberius' own. The game
makes fewer drops while its frames take long, which is left out. Up Your Arsenal's level 19 has the snow of class 1400 too, over no height map.
"""
from __future__ import annotations

import math
import struct

import numpy as np

from nwo.games.ps2 import effects, liquids, world
from nwo.games.ps2.effects import TICK, _ORDER

RAIN, FLURRY = 1400, 4844
SNOWS = (12, 19)                  # where class 1400 makes snow: level 1, 0x39A900
OPEN = (15,)                      # a level whose drops are not stopped at its edges: level 1, 0x3282B8
DROP, SPLASH, RING, FLAKE, SOFT = 0, 1, 45, 73, 96      # kinds of particle
AREAS = 0x98                      # the gameplay file's areas
NOWHERE = 1023.0                  # the ground's height where the map has none


class Heights:
    """The height map of a level's weather: 256 x 256 cells, 255 for none (level 1, 0x31C630). It belongs to the first part of a level
    that is loaded in parts; ``off`` while the camera is at another."""

    SIZE, HEAD = 256, 64

    def __init__(self, data):
        self.x, self.y, self.z = struct.unpack_from('<3f', data)
        self.wide, self.deep, self.step = struct.unpack_from('<3f', data, 0x30)
        self.map = np.frombuffer(data, np.uint8, self.SIZE ** 2, self.HEAD).reshape(self.SIZE, self.SIZE)
        self.off = False

    def __call__(self, points):
        x, y = (points[:, 0] - self.x) / self.wide, (points[:, 1] - self.y) / self.deep
        inside = (x >= 0) & (x < self.SIZE) & (y >= 0) & (y < self.SIZE) & (not self.off)
        found = self.map[np.where(inside, y, 0).astype(np.int64), np.where(inside, x, 0).astype(np.int64)]
        return np.where(inside & (found != 255), self.z + found * self.step, NOWHERE)


class Nowhere:
    """The heights of a level that keeps none: flakes fall until they are well below the camera."""

    step, off = 0.0, False

    def __call__(self, points):
        return np.full(len(points), -NOWHERE)


def heights(level):
    """``Heights`` of a level, or None."""
    at = struct.unpack_from('<i', level.index, liquids.HEIGHT_MAP)[0]
    if at <= 0:
        return None
    if at + Heights.HEAD + Heights.SIZE ** 2 > len(level.core):
        raise ValueError('its height map does not fit its core')
    return Heights(level.core[at:at + Heights.HEAD + Heights.SIZE ** 2])


def flat(count, **fields):
    """Particles without a length, as ``Rain.frame`` gives them; what ``fields`` leaves out is nought."""
    full = lambda name, kind, *shape: np.broadcast_to(np.asarray(fields.get(name, 0), kind).reshape((-1, *shape)), (count, *shape))
    place = np.reshape(fields['position'], (-1, 3))[:, _ORDER].astype(np.float32)
    return dict(kind=full('kind', np.uint8), texture=full('texture', np.uint8), blend=full('blend', np.uint8), colour=full('colour', np.uint8, 4),
                turn=full('turn', np.float32), near=full('near', np.float32), far=full('far', np.float32), size=full('size', np.float32),
                colour_end=np.zeros((count, 4), np.uint8), position=place, width=full('width', np.float32), end=place, width_end=full('width_end', np.float32))


def coloured(rgb, alpha):
    return np.column_stack([np.tile(np.asarray(rgb, np.uint8), (len(alpha), 1)), np.asarray(alpha, np.uint8)])


def alone(particles):
    return dict(effects.surface(np.zeros((0, 3)), np.zeros((0, 2)), np.zeros((0, 4), np.uint8), []), particles=particles)


class Rain(effects.Rain):
    """Class 1400 (level 1, 0x39A900). ``settings``: ``ground``: ``Heights``, ``streaks`` and ``splashes`` as there, ``ring``: the texture of the
    rings on water, ``parts``: (lowest, highest) of the terrain of the first part of the level, then of the others, ``open``: whether drops
    go on past the level's edges. ``sea``: ``effects.OpenSea`` the rings ride on, if any."""

    EDGE, SPLASH_SIZE, SPLASH_BLEND, RAISED = 1024, 63000 / 210000, 0x44, 0.2      # 0x3284B8
    WATER = (0, 3, 4)                    # what a face is made of where a drop makes a ring: 0x31C778
    RINGS = dict(position=np.zeros((0, 3)), speed=np.zeros((0, 2)), size=np.zeros(0), life=np.zeros(0, np.int64), turn=np.zeros(0))
    GROWTH, FADE = 5250 / 210000, 4      # what a ring grows a tick, and the ticks to a step of its alpha

    def __init__(self, settings, collision=None, seed=1):
        super().__init__(settings, collision, seed)
        self.parts, self.sea, self.ring = settings['parts'], None, settings['ring']
        self.rings, self.met = dict(self.RINGS), []
        if settings['open']:
            self.EDGE = math.inf

    def _ground(self, settings):
        return settings['ground']

    def _met(self, x, y, start):
        found = self.collision.first(x, y, start, start - 2 * self.ground.step - 2)
        if found is not None and found[1] < 128 and found[1] & 31 in self.WATER:
            self.met.append((x, y, found[0] + 0.61))
            return None
        return found and found[0]

    def _fall(self, eye, drift):
        super()._fall(eye, drift)
        r = self.rings                                                        # 0x32FB18
        r = dict(r, position=r['position'] + np.pad(r['speed'], ((0, 0), (0, 1))), size=r['size'] + self.GROWTH, life=r['life'] - 1, turn=r['turn'] + 1 / 256)
        r = {name: value[r['life'] > 0] for name, value in r.items()}
        if self.met:                                                          # 0x32F9B8
            count, random = len(self.met), self.random
            way, speed = random.uniform(-math.pi, math.pi, count), random.uniform(0.0015, 0.0025, count)
            new = dict(position=np.array(self.met), speed=np.column_stack([np.cos(way) * speed, np.sin(way) * speed]), size=random.uniform(0.4, 0.6, count),
                       life=random.integers(0x14, 0x1A, count) * self.FADE, turn=random.integers(0, 256, count) / 256)
            r = {name: np.concatenate([value, new[name]]) for name, value in r.items()}
            self.met = []
        self.rings = r

    def tick(self, eye, forward):
        self.ground.off = effects.elsewhere(self.parts, eye[2])
        super().tick(eye, forward)

    def step(self, ticks, eye, forward):
        before = self.eye
        if before is None or np.linalg.norm(np.asarray(eye) - before) > effects.LEAP * max(ticks, 1):
            self.rings = dict(self.RINGS)
        super().step(ticks, eye, forward)

    def frame(self, eye, forward):
        drawn, r = super().frame(eye, forward), self.rings
        place, height = r['position'].copy(), self.sea.height(eye) if self.sea is not None else None
        if height is not None:
            place[:, 2] = height + 0.02
        rings = flat(len(place), kind=1, texture=self.ring, blend=0x48, colour=coloured((0x80,) * 3, -(-r['life'] // self.FADE)), turn=r['turn'],
                     near=0.25, far=64.0, size=r['size'], position=place)
        drawn['particles'] = {name: np.concatenate([value, rings[name]]) for name, value in drawn['particles'].items()}
        return drawn


class Snow(Rain):
    """Class 1400 in the levels where it makes snow; its flakes are made by 0x332F80 and moved by 0x3330E8 of level 1. They melt where
    they land. ``settings`` as ``Rain``'s, with the pictures of the flakes as ``streaks``."""

    WIND, SPREAD, CALM, COUNT = 2.5 * TICK, TICK, (10, 20), (2, 1)
    FALL, SLOW, GRAVITY, EDGE = 5.0, 0.2, 0.5 * TICK * TICK, 512

    def __init__(self, settings, collision=None, seed=1):
        super().__init__(settings, collision, seed)
        self.drops['turn'] = np.zeros(0)

    def _drops(self, eye, places, fall, far):
        turns, self.drops = self.drops.pop('turn'), self.drops
        before = len(turns)
        super()._drops(eye, places, fall, far)
        self.drops['end'] = self.drops['position'].copy()                     # a flake has no length
        self.drops['turn'] = np.concatenate([turns, self.random.integers(0, 256, len(self.drops['far']) - before) / 256])

    def _splashes(self, _eye, _places):
        pass

    def frame(self, _eye, _forward):
        d = self.drops
        far = d['far'] > 0
        return alone(flat(len(far), texture=self.streaks[far.astype(int)], blend=0x48, colour=coloured((0xFF,) * 3, np.where(far, 0x0D, 0x20)), turn=d['turn'],
                          near=1.0, far=64.0, size=np.where(far, 0.5, 0.12), position=d['position']))


class Flurry:
    """Class 4844 (level 7, 0x379D50; its flakes are made by 0x337A30 and moved by 0x337BC0): flakes that sway across the picture and go
    along with a camera that moves. ``settings``: ``textures``: the two pictures, ``speeds``: the most a flake goes sideways and about how
    fast it falls, a second, ``boxes``: (4, 3) matrices, no flake starts inside one."""

    weather = True   # drawn with the particles
    FILL = 420       # ticks until as many flakes fall as will

    def __init__(self, settings, seed=1):
        self.random, self.s, self.time, self.before = np.random.default_rng(seed), settings, 0, None
        self.away = [np.linalg.inv(np.transpose(box[:3])) for box in settings['boxes']]
        self._clear()

    def _clear(self):
        self.flakes = {name: np.zeros((0, 3) if name in ('position', 'speed') else 0) for name in
                       ('position', 'speed', 'alpha', 'most', 'size', 'turn', 'spin', 'period', 'texture')}

    def _more(self, eye, forward):
        random = self.random
        if random.integers(0, 2) == 0:
            return
        disc = lambda radius: (lambda way, far: np.array([math.cos(way) * far, math.sin(way) * far, 0.0]))(
            random.uniform(-math.pi, math.pi), radius * (1 - random.random() ** 2))
        place = eye + disc(15.0) + (0, 0, 7) + forward * 4
        if any(np.abs(turn @ (place - box[3])).max() <= 1 for turn, box in zip(self.away, self.s['boxes'])):
            return
        side, fall = self.s['speeds']
        speed = disc(side * TICK)
        speed[2] = -fall * TICK * random.uniform(0.8, 1.2)
        new = dict(position=place, speed=speed, alpha=0, most=random.integers(0x20, 0x51), size=random.uniform(0.1, 0.24), turn=random.integers(0, 255),
                   spin=random.choice((-2, 2)), period=1 << random.integers(6, 11), texture=self.s['textures'][random.integers(0, 2)])
        self.flakes = {name: np.concatenate([value, np.reshape(new[name], (1, *value.shape[1:]))]) for name, value in self.flakes.items()}

    def tick(self, eye, forward):
        self.time += 1
        at = eye + forward * 4
        self._more(eye, forward)
        f, moved = self.flakes, at - self.before if self.before is not None else np.zeros(3)
        self.before = at
        low = f['position'][:, 2] - eye[2] < -7
        f['most'] = f['most'] - low
        f['alpha'] = np.where(low, f['most'], np.minimum(f['alpha'] + 1, f['most']))
        f = {name: value[f['most'] > 0] for name, value in f.items()}
        f['turn'] = f['turn'] + f['spin']
        flat_way = math.hypot(forward[0], forward[1]) or 1.0
        left = np.array([-forward[1], forward[0], 0.0]) / flat_way
        sway = np.sin(self.time % f['period'] / f['period'] * 2 * math.pi) * TICK
        f['position'] = f['position'] + f['speed'] + moved * min(np.linalg.norm(moved) * 4, 1.0) + sway[:, None] * left
        self.flakes = f

    def step(self, ticks, eye, forward):
        """``ticks`` more, the camera moving evenly to ``eye``."""
        eye, forward = np.asarray(eye, np.float64), np.asarray(forward, np.float64)
        end = eye + forward * 4
        if self.before is None or np.linalg.norm(end - self.before) > effects.LEAP * max(ticks, 1):
            self.before, ticks = None, max(ticks, self.FILL)
            self._clear()
        start = end if self.before is None else self.before
        for i in range(ticks):
            self.tick(start + (end - start) * ((i + 1) / ticks) - forward * 4, forward)

    def frame(self, _eye, _forward):
        f = self.flakes
        return alone(flat(len(f['alpha']), texture=f['texture'], blend=0x48, colour=coloured((0x80,) * 3, f['alpha']), turn=f['turn'] % 256 / 256, near=0.5,
                          far=480.0, size=f['size'], position=f['position']))


def area_boxes(gameplay, index):
    """The boxes of one of a gameplay file's areas, (4, 3) matrices."""
    at = struct.unpack_from('<i', gameplay, AREAS)[0]
    count, _paths, lists = struct.unpack_from('<3i', gameplay, at + 4)
    if not 0 <= index < count:
        return []
    row = at + 4 + 0x20 + index * 0x30
    many, first = struct.unpack_from('<h', gameplay, row + 0x12)[0], struct.unpack_from('<i', gameplay, row + 0x20)[0]
    table = world._table(gameplay, liquids.BOXES_2, 0x80)
    numbers = struct.unpack_from(f'<{many}i', gameplay, at + 4 + lists + first)
    return [np.frombuffer(table[i].tobytes(), '<f4', 16).reshape(4, 4)[:, :3].astype(float) for i in numbers]


def made(level):
    """The weather of a level of Going Commando or Up Your Arsenal: [] or one of the classes above."""
    if level.game == 'rac3':
        if not any(kind == RAIN for kind, _own in liquids.placed(level)):
            return []
        none = dict(splashes=[0], ring=0, parts=(), open=False)
        return [Snow(dict(none, ground=Nowhere(), streaks=liquids.particle_textures(level, FLAKE, 2)))]
    if level.game != 'rac2':
        return []
    for kind, own in liquids.placed(level):
        pictures = lambda number, count: liquids.particle_textures(level, number, count)
        if kind == FLURRY:
            side, fall = 1.5, 2.5                                             # it sets these itself
            return [Flurry(dict(textures=[pictures(FLAKE, 1)[0], pictures(SOFT, 1)[0]], speeds=(side, fall),
                                boxes=area_boxes(level.gameplay(), struct.unpack_from('<i', own, 16)[0])))]
        if kind == RAIN:
            snow, ground = level.number in SNOWS, heights(level)
            if ground is None:
                return []
            settings = dict(ground=ground, streaks=pictures(FLAKE if snow else DROP, 2), splashes=pictures(SPLASH, 9), ring=pictures(RING, 1)[0],
                            parts=liquids.part_heights(level, 0), open=level.number in OPEN)
            return [(Snow if snow else Rain)(settings, effects.Collision(level.block(struct.unpack_from('<i', level.index, 0x14)[0])))]
    return []
