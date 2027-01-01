"""The liquids of Up Your Arsenal: pools along a path of the gameplay file (class 6576), a sea without an end (class 2366) and a rolling one
(class 2871).

Read as disassembly from the level programs of the USA disc (SCUS_973.53): the pools from level 28 (0x3905D8 and the function that draws one,
0x390BF8), the sea from level 24 (0x31F3A8 and 0x31F750). The classes have the same code in every level. Both lay two pairs of texture layers
over a flat colour: the first layer of a pair only writes its alpha to the picture, and the second is added by as much of that as there is. Here
one draw does both, with four texture places a vertex: the second layer's, then the first's.

The rolling sea is read from level 9 (0x312550, 0x312830, 0x312B90, 0x312C50 and 0x313120) and from the program of the console's vector unit that
makes its points (at 0x116070): eight waves move them, a picture of the sky is placed by the reflection of the view, and a texture that lies flat,
lit by their slope, is laid over it.
"""
from __future__ import annotations

import math
import struct

import numpy as np

from nwo.games.ps2 import effects, liquids
from nwo.games.ps2.effects import TICK

POOL, SEA, ROLLING = 6576, 2366, 2871
FLAT, ADD, MASKED = 0x8044, 0x8048, 0x8058     # blending, as the console's ALPHA register with its fixed factor at bit 8
FLAT_TEXTURE, TEXTURES = 0x16, 0x64            # effect textures: the one of the flat colour, and the first a liquid's number counts from
SOLID = 0x10                                   # the alpha from which a flat colour writes depth, where it does
MOST = 4                                       # layers
TILES = (2.0, 3.0, 4.0, 5.0), (4.0, 5.0, 2.0, 3.0)          # of each layer; the second row with two pairs
DRIFTS = (((0.04, 0.04), (0.04, -0.04), (0.03, 0.03), (0.03, -0.03)), ((0.02, -0.05), (0.02, 0.05), (0.04, 0.0175), (0.04, -0.0175)))
POOL_TILE = 80.0                               # units a pool's texture would take with a tile of 1
LIMITS, STRENGTHS, SPREADS = (64.0, 64.0, 16.0, 16.0), (2.0, 2.0, 1.4, 1.4), (1.25, 1.25, 0.9, 0.9)     # the sea's layers by height
ORDER = np.array([0, 2, 1, 3, 6, 4, 5, 7])      # the rolling sea's waves by direction, from one side to the other
NEAR_ROWS, MIDDLE_ROWS, FAR_ROWS = 50, 50, 5    # its rows of points, 1, 2 and 200 units apart: the short waves die down over the first, the long ones over the second
COLUMNS = 33, 129                               # its points a row: the game's, and the most here, as the window shows more than the console's screen
BARE = 16                                       # a texture of less than this share is left out
ROWS = 5                                       # the sea's waves: ROWS x ROWS cells around the camera
NOT_DRAWN = (5,)                               # the levels in which the sea's function returns at once
RISING = 35                                    # the level whose code writes the points of its pool's path itself: slime that rises after Ratchet
CLIMB, DROWNED = 0.8 * TICK, 545               # how far it does a tick, and the tick he drowns at where he stands still; the level then starts again
MIDDLE, FLOOR, LEAST = 50.456, 56.0133, 54.549 # where it is across, its height at first, and the most its lower end rises to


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
    def points(s, time):
        """The points of one's path at a tick."""
        if not s.get('climbs'):
            return s['points']
        rise, points = time % DROWNED * CLIMB, s['points'].copy()
        points[:, 2] += rise
        top, low = points[-7, 2], min(points[-1, 2], LEAST)      # the fall at its edge gets longer
        points[-8:, 2] = top + (low - top) * np.repeat(np.arange(4), 2) / 3
        return points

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
            points = (self.points(s, time) + (0, 0, self.rises(s, time)))[order]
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
        s = self.s
        if eye[2] <= s['under'] or effects.elsewhere(s['heights'], eye[2]) or any(_inside(box, eye) for box in s['hides']):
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


class RollingSea:
    """A sea of eight waves, drawn where the camera sees it. ``settings``: ``rolling_seas``' first result."""

    first = True
    sees = (0.55, 0.32)     # the tangents of half the view's angles, across and up; the viewer sets its own

    def __init__(self, settings):
        self.s, self.time = settings, 0
        s = settings
        rank, short, long = np.arange(8), *s['lengths']
        between = math.sqrt(short * long)
        turned = np.radians(s['way'] + s['spread'] * 45 * (ORDER - 3.5))
        lengths = np.where(rank < 4, long + (between - long) * s['mix'] * rank * 0.2916666, short + (between - short) * s['mix'] * (7 - rank) * 0.2916666)
        self.heights, self.phases = lengths * s['steep'], rank * math.pi / 4
        self.ways = np.stack([np.cos(turned), np.sin(turned)], 1) * (2 * math.pi / lengths)[:, None]
        self.rates = -np.sqrt(4 * math.pi * s['pace'] ** 2 / (long + lengths[3]) * 2 * math.pi / lengths)        # a second
        self.most = self.heights.sum()
        bright = max(s['colour'])
        self.contrast = s['contrast'] * ((255 - bright) / 128 if bright >= 128 else 1.0) / np.linalg.norm(self.heights @ np.abs(self.ways))
        ahead, steps = np.arange(NEAR_ROWS), np.arange(MIDDLE_ROWS)
        self.rows = np.concatenate([ahead, NEAR_ROWS + 2 * steps, NEAR_ROWS + 2 * MIDDLE_ROWS + 200 * np.arange(FAR_ROWS)]).astype(float)
        self.fades = np.zeros((len(self.rows), 2))      # of the long and of the short waves
        self.fades[:NEAR_ROWS] = np.stack([np.ones(NEAR_ROWS), 1 - ahead / NEAR_ROWS], 1)
        self.fades[NEAR_ROWS:NEAR_ROWS + MIDDLE_ROWS, 0] = 1 - steps / MIDDLE_ROWS
        self.orders, self.fogged = {}, s['fog']

    def step(self, ticks, _eye, _forward):
        self.time += ticks

    def waves(self, spots, fades):
        """((n,) heights, (n, 2) the x and y of the normals, whose z is 1) at places on the ground, with the shares (n, 2) left of the waves."""
        turns = spots @ self.ways.T + self.rates * (self.time * TICK) + self.phases
        strength = np.repeat(fades, 4, axis=1) * self.heights
        return (np.sin(turns) * strength).sum(1), -(np.cos(turns) * strength) @ self.ways

    def look(self, spots, normals, eye, ahead):
        """((n, 2) the flat texture's places, (n,) its light, (n, 2) the reflection's places). ``ahead``: the camera's direction on the ground."""
        s = self.s
        flow = self.time * TICK * s['speed'] * np.array([math.cos(s['flow']), math.sin(s['flow'])])
        x, y = (spots - flow).T
        full = np.column_stack([normals, np.ones(len(normals))])
        view = np.column_stack([eye[:2] - spots, np.full(len(spots), eye[2] - s['level'])])
        size = (full ** 2).sum(1)
        away = full * (view * full).sum(1)[:, None] - view * (size / 2)[:, None]
        over = 2 * away[:, 2] + np.linalg.norm(view, axis=1) * size
        return np.column_stack([-y, x]) / s['tile'], 1 + self.contrast * (normals @ ahead), away[:, :2] / np.maximum(over, 1e-9)[:, None]

    def grid(self, eye, forward):
        """((rows, columns, 2) the places of the points that fill the view, the camera's direction on the ground), or None where it sees none."""
        across, up = self.sees
        flat, down = math.hypot(forward[0], forward[1]), -forward[2]
        ahead = np.array(forward[:2], np.float64) / flat if flat > 1e-6 else np.array([1.0, 0.0])
        above, lowest = max(eye[2] - self.s['level'] - self.most, 0.05), down + up * flat        # of the ray through the lower edge
        if lowest <= 1e-6:
            return None
        rows = above * (flat - up * down) / lowest + self.rows
        wide = np.maximum(across * (above * down + rows * flat), 0.0) + 1.0
        columns = int(np.clip(math.ceil(wide[0] * 4) + 1, *COLUMNS))
        side = np.array([-ahead[1], ahead[0]])
        return eye[:2] + rows[:, None, None] * ahead + (wide[:, None] * np.linspace(-1, 1, columns))[..., None] * side, ahead

    def frame(self, eye, forward):
        s, eye = self.s, np.asarray(eye, np.float64)
        unseen = eye[2] <= s['level'] or effects.elsewhere(s['heights'], eye[2]) or any(_inside(box, eye) for box in s['hides'])
        if unseen or (found := self.grid(eye, forward)) is None:
            return effects.surface(np.zeros((0, 3)), np.zeros((0, 2)), np.zeros((0, 4), np.uint8), [])
        (spots, ahead), columns = found, found[0].shape[1]
        spots, fades = spots.reshape(-1, 2), np.repeat(self.fades, columns, axis=0)
        heights, normals = self.waves(spots, fades)
        flat, light, mirrored = self.look(spots, normals, eye, ahead)
        if columns not in self.orders:
            corner = (np.arange(len(self.rows) - 1)[:, None] * columns + np.arange(columns - 1)).ravel()
            near = corner[:, None] + np.array([0, 1, columns, 1, columns + 1, columns])
            self.orders[columns] = near[::-1].ravel(), near.ravel()
        # The reflection writes no depth, so it goes from far to near; what is laid over it does, and goes from near to far.
        back, order = self.orders[columns]
        count, points = len(order), np.column_stack([spots, s['level'] + heights])
        lit = np.column_stack([np.clip(np.outer(light, s['colour']), 0, 255), np.full(len(light), 128)]).astype(np.uint8)[order]
        over = np.tile(np.array([*s['shine'], 128], np.uint8), (count, 1))
        runs = [(s['mirror'], s['cover'], (0, 0), effects.NO_DEPTH, 0, count), (s['texture'], s['blend'], (0, 0), 0, count, count)]
        return effects.surface(np.concatenate([points[back], points[order]]), np.concatenate([mirrored[back], flat[order]]), np.concatenate([over, lit]), runs)


def _inside(box, eye):
    return np.abs(np.linalg.solve(np.transpose(box[:3]), np.subtract(eye, box[3]))).max() <= 1


def _textures(pictures, number, paired, count):
    return [pictures(number + TEXTURES + (0 if paired else k)) for k in range(count)]


def faded(colour, count, ends):
    """(count, 4) bytes: a pool's colour at each point; over ``ends`` pairs of points at both ends it goes to nought."""
    share, at = np.ones(count), np.arange(count)
    if ends:
        share = np.where(at <= 2 * ends, at // 2 / ends, np.where(at >= count - 2 * ends, (count - at - 1) // 2 / ends, 1.0))
    return effects.tween((*colour[:3], 0), colour, share)


def slime():
    """(32, 3): the path of level 35's pool as its code has it at first: level from the back to an edge, a quarter round, and a fall. Measured."""
    turn = np.arange(9) * math.pi / 16
    along = np.concatenate([108 - np.arange(4) / 2, 96 - np.arange(9) * 0.5625, np.full(3, 91.5)])
    height = FLOOR - np.concatenate([np.zeros(4), 4.5 * (1 - np.cos(turn)), 4.5 + np.arange(1, 4) * 0.9611])
    half = np.where(np.arange(16) < 4, 17.091, 12.091)
    return np.stack([np.stack([MIDDLE + side * half, along, height], 1) for side in (-1, 1)], 1).reshape(-1, 3)


def pools(level):
    """([``Pools``' settings], {name: RGBA picture}) of a level of Up Your Arsenal."""
    if level.game != 'rac3':
        return [], {}
    from nwo.games.ps2 import later      # which needs this package's effects first
    room, pictures, found = later.Room(level), liquids.Pictures(level), []
    for o in room.objects:
        if o['number'] != POOL:
            continue
        own = o['settings']
        words, numbers = struct.unpack_from('<40i', own), struct.unpack_from('<40f', own)
        points = slime() if level.number == RISING else room.path(words[15])[:, :3]
        if len(points) < 3:
            continue
        base, tint, count = tuple(own[:4]), tuple(own[8:12]), layers(words[5])
        middle = (points[:, :2].min(0) + points[:, :2].max(0)) / 2
        found.append(dict(index=o['index'], points=points, climbs=level.number == RISING, middle=middle, paired=bool(words[4]), count=count, speed=numbers[9], wander=numbers[10],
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


def rolling_seas(level):
    """([``RollingSea``'s settings], {name: RGBA picture}) of a level of Up Your Arsenal."""
    if level.game != 'rac3':
        return [], {}
    from nwo.games.ps2 import later, world
    room, pictures, found = later.Room(level), liquids.Pictures(level), []
    boxes = world._table(room.gameplay, liquids.BOXES_2, 0x80)
    for o in room.objects:
        if o['number'] != ROLLING:
            continue
        own = o['settings']
        words, numbers, shown = struct.unpack_from('<26i', own), struct.unpack_from('<26f', own), lambda number: pictures(number + TEXTURES) if number >= 0 else None
        found.append(dict(index=o['index'], texture=shown(words[0] if own[0x33] >= BARE else -1), mirror=shown(words[1]), pace=numbers[2], steep=numbers[3],
                          lengths=numbers[4:6], way=numbers[6], spread=numbers[7], mix=numbers[8], tile=numbers[9], flow=math.radians(numbers[10]), speed=numbers[11],
                          colour=tuple(own[0x30:0x33]), blend=(0x68 if own[0x39] else 0x64) | own[0x33] << 8, shine=tuple(own[0x34:0x37]), cover=0x64 | own[0x37] << 8,
                          fog=dict(colour=tuple(v / 255 for v in own[0x3A:0x3D]), near=numbers[16], far=numbers[17], near_keep=1 - own[0x3D] / 100, far_keep=1 - own[0x3E] / 100),
                          contrast=numbers[18], level=numbers[19], heights=liquids.part_heights(level, words[20]),
                          hides=[np.frombuffer(boxes[i].tobytes(), '<f4', 16).reshape(4, 4)[:, :3].astype(float) for i in words[21:23] if 0 <= i < len(boxes)]))
    return found, pictures.named


FOGGED = 28        # the one level in which the game keeps its fog over them


def made(level):
    """([the level's ``Sea``, ``RollingSea`` and ``Pools``], {name: RGBA picture})."""
    (own, pictures), (wide, more), (rolling, most) = pools(level), seas(level), rolling_seas(level)
    fogged = level.number == FOGGED
    found = [Sea(s, fogged=fogged) for s in wide] + [RollingSea(s) for s in rolling]
    for solid in (True, False):         # the game draws those that are seen through after the rest
        if some := [s for s in own if (s['solid'] is not None) == solid]:
            found.append(Pools(some, fogged, solid))
    return found, {**pictures, **more, **most}


__all__ = ['POOL', 'ROLLING', 'SEA', 'Pools', 'RollingSea', 'Sea', 'faded', 'made', 'pools', 'rolling_seas', 'seas']
