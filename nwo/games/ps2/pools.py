"""The liquids of Up Your Arsenal: pools along a path of the gameplay file (class 6576) and a sea without an end (class 2366).

Read as disassembly from the level programs of the USA disc (SCUS_973.53): the pools from level 28 (0x3905D8 and the function that draws one,
0x390BF8), the sea from level 24 (0x31F3A8 and 0x31F750). The classes have the same code in every level. Both lay two pairs of texture layers
over a flat colour: the first layer of a pair only writes its alpha to the picture, and the second is added by as much of that as there is. Here
one draw does both, with four texture places a vertex: the second layer's, then the first's.

The third liquid of the game, class 2871, is drawn by a program of the console's vector unit and is not here.
"""
from __future__ import annotations

import math
import struct

import numpy as np

from nwo.games.ps2 import effects, liquids
from nwo.games.ps2.effects import TICK

POOL, SEA = 6576, 2366
FLAT, ADD, MASKED = 0x8044, 0x8048, 0x8058     # blending, as the console's ALPHA register with its fixed factor at bit 8
FLAT_TEXTURE, TEXTURES = 0x16, 0x64            # effect textures: the one of the flat colour, and the first a liquid's number counts from
SOLID = 0x10                                   # the alpha from which a flat colour writes depth, where it does
MOST = 4                                       # layers
TILES = (2.0, 3.0, 4.0, 5.0), (4.0, 5.0, 2.0, 3.0)          # of each layer; the second row with two pairs
DRIFTS = (((0.04, 0.04), (0.04, -0.04), (0.03, 0.03), (0.03, -0.03)), ((0.02, -0.05), (0.02, 0.05), (0.04, 0.0175), (0.04, -0.0175)))
POOL_TILE = 80.0                               # units a pool's texture would take with a tile of 1
LIMITS, STRENGTHS, SPREADS = (64.0, 64.0, 16.0, 16.0), (2.0, 2.0, 1.4, 1.4), (1.25, 1.25, 0.9, 0.9)     # the sea's layers by height
ROWS = 5                                       # the sea's waves: ROWS x ROWS cells around the camera
NOT_DRAWN = (5,)                               # the levels in which the sea's function returns at once
MADE_UP = (35,)                                # those whose code writes the points of its pool's path itself


def layers(count):
    """How many layers a liquid whose settings say ``count`` has."""
    return max(0, min(count * 2, MOST))


def pairs(paired, count):
    """[(the layer that masks or None, the one that is drawn)]."""
    return [(k, k + 1) for k in range(0, count - 1, 2)] if paired else [(None, k) for k in range(count)]


class Drift:
    """Where the layers of a liquid's texture are. ``s``: ``speed``, ``wander``: how far it strays, ``veer``: what the direction of that turns by a
    layer of a tick, ``flow``: (u, v) a tick, ``count`` and ``paired``."""

    def __init__(self, s, random=None):
        two = s['paired'] and s['count'] >= 3
        self.s, self.angle, self.ways = s, s.get('angle', 0.0), np.array(DRIFTS[two][:s['count']]).reshape(-1, 2)
        self.places = np.zeros((s['count'], 2)) if random is None else random.random((s['count'], 2))
        self.turns = np.where(np.arange(s['count']) % 2, -1.0, 1.0)

    def step(self, ticks):
        s = self.s
        for _ in range(int(ticks)):
            self.places += self.ways * s['speed'] * TICK + s['flow']
            if s['wander']:
                angles = self.turns * (self.angle + s['veer'] * np.arange(1, s['count'] + 1))       # it turns on after each layer
                self.angle = math.remainder(self.angle + s['veer'] * s['count'], 2 * math.pi)
                self.places += self.ways * s['wander'] * np.stack([np.cos(angles), np.sin(angles)], 1)
        self.places %= 1.0


class Pools:
    """The pools of a level. ``settings``: ``pools``' first result."""

    fogged = False      # the game puts the fog away while it draws one, but for level 28

    def __init__(self, settings, fogged=False, solid=False):
        self.all, self.level_time, self.fogged, self.first = settings, 0.0, fogged, solid
        self.drifts = [Drift(s) for s in settings]

    def step(self, ticks, _eye, _forward):
        for drift in self.drifts:
            drift.step(ticks)

    @staticmethod
    def rises(s, time):
        """How far above its path one stands at a tick."""
        return s['bob'] * (1 + math.sin(s['phase'] + s['rate'] * time)) if s['bob'] else 0.0

    @staticmethod
    def spots(s, time):
        """(n, 2): the places on the ground that the textures go by, from the pool's middle."""
        flat = s['points'][:, :2]
        if not s['spin']:
            return flat - s['middle']
        ticks = int(s['ticks'])
        turn = (int(time) % ticks / s['ticks'] * 2 * math.pi - math.pi) * math.copysign(1.0, s['spin'])
        x, y = ((flat - s['centre']) * s['stretch']).T
        return np.stack([x * math.cos(turn) + y * math.sin(turn), y * math.cos(turn) - x * math.sin(turn)], 1) + s['centre'] - s['middle']

    def frame(self, _eye, _forward):
        time, positions, uvs, colours, runs, first = self.level_time / TICK, [], [], [], [], 0
        for s, drift in zip(self.all, self.drifts):
            order, spots = effects.strips([len(s['points'])]), self.spots(s, time)
            points = (s['points'] + (0, 0, self.rises(s, time)))[order]
            tiles, count = TILES[s['paired'] and s['count'] >= 3], len(order)
            place = lambda k: spots * (tiles[k] / POOL_TILE) + drift.places[k]
            parts = [(s['flat'], FLAT, effects.NO_DEPTH if s['solid'] is None else s['solid'], np.zeros((len(spots), 4)), s['base'])]
            for mask, k in pairs(s['paired'], s['count']):
                both = np.hstack([place(k), place(k if mask is None else mask)])
                parts.append((s['textures'][k], ADD if mask is None else MASKED, effects.NO_DEPTH, both, s['tint']))
            for texture, blend, keep, where, colour in parts:
                positions.append(points)
                uvs.append(where[order])
                colours.append(colour[order])
                runs.append((texture, blend, (0, 0), keep, first, count))
                first += count
        if not positions:
            return effects.surface(np.zeros((0, 3)), np.zeros((0, 4)), np.zeros((0, 4), np.uint8), [])
        return effects.surface(np.concatenate(positions), np.concatenate(uvs), np.concatenate(colours), runs)


class Sea:
    """A sea around the camera. ``settings``: ``seas``' first result."""

    first = True            # drawn before the objects

    def __init__(self, settings, seed=1, fogged=False):
        self.s, self.time, self.eye, self.fogged = settings, 0, None, fogged
        self.drift = Drift(settings, np.random.default_rng(seed))
        cell, at = settings['cell'], np.arange(ROWS + 1) - ROWS / 2
        grid = [(x, y + up) for row, y in enumerate(at[:-1]) for x in (at[::-1] if row % 2 else at) for up in (0, 1)]
        self.grid, self.order = np.array(grid) * cell, effects.strips([len(grid)])
        near = 1 - np.minimum(np.linalg.norm(self.grid, axis=1) / (cell * ROWS / 2), 1.0)
        self.near = 2 * near - near ** 2

    def step(self, ticks, eye, _forward):
        s, eye = self.s, np.asarray(eye, np.float64)
        moved = eye - self.eye if self.eye is not None else np.zeros(3)
        self.eye, self.time = eye, self.time + ticks
        tiles = np.array(TILES[s['paired'] and s['count'] >= 3][:s['count']])
        self.drift.places += moved[:2] * (tiles * 1.5 / (5 * s['cell']))[:, None]       # so that the waves stay where they are
        self.drift.step(ticks)

    def height(self, eye):
        """How high it is now for a camera at ``eye``, or None where it is not drawn."""
        s, inside = self.s, lambda box: np.abs(np.linalg.solve(np.transpose(box[:3]), np.subtract(eye, box[3]))).max() <= 1
        if eye[2] <= s['under'] or effects.elsewhere(s['heights'], eye[2]) or any(map(inside, s['hides'])):
            return None
        return s['level'] + math.sin(self.time % 360 * 0.017444445 - 3.14) * s['bob']

    def frame(self, eye, forward):
        s, eye = self.s, np.asarray(eye, np.float64)
        level = self.height(eye)
        if level is None:
            return effects.surface(np.zeros((0, 3)), np.zeros((0, 4)), np.zeros((0, 4), np.uint8), [])
        ahead = np.array(forward[:2], np.float64)
        ahead = ahead / np.linalg.norm(ahead) if np.linalg.norm(ahead) > 1e-6 else np.array([1.0, 0.0])
        side = np.array([-ahead[1], ahead[0]])
        behind, wide = (100, 300) if eye[2] - s['level'] > 200 else (75, 87)
        near, far = (np.array([[*(eye[:2] + ahead * along + side * across * sign), level] for sign in (-1, 1)])
                     for along, across in ((-behind, wide), (s['ahead'], 500)))
        share, turn = np.repeat(np.arange(0, 12, 2) / 10, 2), np.arange(12) % 2
        order = effects.strips([12])
        positions, colours = [(near[turn] + (far - near)[turn] * share[:, None])[order]], [effects.tween(s['near'], s['middle'], share)[order]]
        uvs, runs, first = [np.zeros((len(order), 4))], [(s['flat'], FLAT, (0, 0), s['solid'] or effects.NO_DEPTH, 0, len(order))], len(order)
        away = max(abs(eye[2] - level), 10.0)
        lift = max(away * s['cell'] * 2e-5 * 1.05, 0.15) if s['solid'] else max(away * s['cell'] * 2e-5, 0.125)
        lift = -lift if eye[2] < level else lift
        tiles = TILES[s['paired'] and s['count'] >= 3]
        place = lambda k: self.grid * (tiles[k] / (s['cell'] * ROWS / 2)) + self.drift.places[k]
        for mask, k in pairs(s['paired'], s['count']):
            if LIMITS[k] < away:
                continue
            strength = min(max((1 - away / LIMITS[k]) * STRENGTHS[k], 0.0), 1.0)
            order = self.order
            positions.append(np.column_stack([self.grid * SPREADS[k] + eye[:2], np.full(len(self.grid), level + lift)])[order])
            colours.append(effects.tween(s['outer'], s['inner'], self.near * strength)[order])
            uvs.append(np.hstack([place(k), place(k if mask is None else mask)])[order])
            runs.append((s['textures'][k], ADD if mask is None else MASKED, (0, 0), effects.NO_DEPTH, first, len(order)))
            first += len(order)
        return effects.surface(np.concatenate(positions), np.concatenate(uvs), np.concatenate(colours), runs)


def _textures(pictures, number, paired, count):
    return [pictures(number + TEXTURES + (0 if paired else k)) for k in range(count)]


def faded(colour, count, ends):
    """(count, 4) bytes: a pool's colour at each point; over ``ends`` pairs of points at both ends it goes to nought."""
    share, at = np.ones(count), np.arange(count)
    if ends:
        share = np.where(at <= 2 * ends, at // 2 / ends, np.where(at >= count - 2 * ends, (count - at - 1) // 2 / ends, 1.0))
    return effects.tween((*colour[:3], 0), colour, share)


def pools(level):
    """([``Pools``' settings], {name: RGBA picture}) of a level of Up Your Arsenal."""
    if level.game != 'rac3' or level.number in MADE_UP:
        return [], {}
    from nwo.games.ps2 import later      # which needs this package's effects first
    room, pictures, found = later.Room(level), liquids.Pictures(level), []
    for o in room.objects:
        if o['number'] != POOL:
            continue
        own = o['settings']
        words, numbers = struct.unpack_from('<40i', own), struct.unpack_from('<40f', own)
        points = room.path(words[15])[:, :3]
        if len(points) < 3:
            continue
        base, tint, count = tuple(own[:4]), tuple(own[8:12]), layers(words[5])
        middle = (points[:, :2].min(0) + points[:, :2].max(0)) / 2
        found.append(dict(index=o['index'], points=points, middle=middle, paired=bool(words[4]), count=count, speed=numbers[9], wander=numbers[10],
                          veer=numbers[11], angle=numbers[12], flow=np.array(numbers[21:23]) * TICK, spin=numbers[16],
                          ticks=360 / abs(numbers[16]) / TICK if numbers[16] else 0.0, centre=np.array(o['position'][:2]) if words[17] else middle,
                          stretch=1 / np.array(numbers[18:20]) if numbers[16] else np.ones(2), base=faded(base, len(points), words[23]),
                          tint=faded(tint, len(points), words[23]), solid=SOLID if base[3] & 0x80 and not words[23] else None,
                          bob=int(words[36] / 2), phase=numbers[37], rate=math.radians(numbers[39]),
                          flat=pictures(FLAT_TEXTURE), textures=_textures(pictures, words[6], words[4], count)))
    return found, pictures.named


def seas(level):
    """([``Sea``'s settings], {name: RGBA picture}) of a level of Up Your Arsenal."""
    if level.game != 'rac3' or level.number in NOT_DRAWN:
        return [], {}
    from nwo.games.ps2 import later, world
    room, pictures, found = later.Room(level), liquids.Pictures(level), []
    boxes = world._table(room.gameplay, liquids.BOXES_2, 0x80)
    for o in room.objects:
        if o['number'] != SEA:
            continue
        own = o['settings']
        words, numbers, count = struct.unpack_from('<28i', own), struct.unpack_from('<28f', own), layers(struct.unpack_from('<i', own, 0x14)[0])
        near = tuple(own[:4])
        found.append(dict(near=near, middle=tuple(own[4:8]), inner=tuple(own[8:12]), outer=tuple(own[12:16]), paired=bool(words[4]), count=count,
                          cell=min(numbers[6], 32.0), level=numbers[8], under=numbers[9], ahead=numbers[10], bob=numbers[12], solid=SOLID if near[3] & 0x80 else None,
                          heights=liquids.part_heights(level, words[13]), speed=numbers[16], wander=numbers[17], veer=numbers[18], flow=np.zeros(2),
                          hides=[np.frombuffer(boxes[i].tobytes(), '<f4', 16).reshape(4, 4)[:, :3].astype(float) for i in words[14:16] if 0 <= i < len(boxes)],
                          flat=pictures(FLAT_TEXTURE), textures=_textures(pictures, words[7], words[4], count)))
    return found, pictures.named


FOGGED = 28        # the one level in which the game keeps its fog over them


def made(level):
    """([the level's ``Sea`` and ``Pools``], {name: RGBA picture})."""
    (own, pictures), (wide, more) = pools(level), seas(level)
    fogged = level.number == FOGGED
    found = [Sea(s, fogged=fogged) for s in wide]
    for solid in (True, False):         # the game draws those that are seen through after the rest
        if some := [s for s in own if (s['solid'] is not None) == solid]:
            found.append(Pools(some, fogged, solid))
    return found, {**pictures, **more}


__all__ = ['POOL', 'SEA', 'Pools', 'Sea', 'faded', 'made', 'pools', 'seas']
