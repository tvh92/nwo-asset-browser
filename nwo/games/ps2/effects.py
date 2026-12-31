"""Effects of Ratchet & Clank's levels written out by hand, so that they run on without end and follow the viewer's camera where a
recording (``live``) repeats and shows what the start of the level shows: its water, falls and rain.

The rules follow Lombyte's decompilation (https://github.com/lombyte-project/Lombyte, GPL-3.0): ``props/pool_set_scale.c``,
``rendering/render_water_grids.c``, ``rendering/effects/ground_particle_scatter.c``, ``spawn_span_particle.c`` and
``register_part_types.c``, and the disassembly of the parts it leaves as such. The collision grid follows OpenRAC's notes
(https://github.com/OpenRAC/OpenRAC, ``docs/engine/formats/COLLISION.md``, MIT), which credit ReRAC and Wrench. What differs a
level (the tiles, their textures and strengths, the height map) is read from the disc by ``liquids``; for a build of the game
whose tables it does not know, from the running level (``runtime.Program.own_effects``).

Everything is in the games' axes (Z up) and steps in ticks of 1/60 s; ``frame`` gives what ``live_effects`` draws, in the
viewer's.
"""
from __future__ import annotations

import collections
import math
import struct

import numpy as np

from nwo.games.ps2.mesh import AXES

TICK = 1 / 60
_ORDER = list(AXES)
SIDE, CELLS = 17, 16       # a tile's vertices and cells a side; a cell is one unit

# -- pool water ------------------------------------------------------------------------------------------

DAMPED, DAMPING = 0.16, 15 / 16   # heights from here on lose a part each step, lower ones none
AMBIENT, CONTRAST = 0.573, 4.25
STIRRED = 2.0, 0.2         # the radius and height of the drops a level's water starts with
WARM_UP = 30 * 60          # ticks run before the first frame: a level's water starts out flat


def _borders(neighbours):
    """(tiles, 19, 19) places in the flattened heights, with one 0 after them, of each tile's rows and columns -1 to 17.
    ``neighbours``: the tile at y - 1, x - 1, y + 1, x + 1, then (-x, -y), (+x, -y), (-x, +y), (+x, +y), or -1."""
    count = len(neighbours)
    out = np.full((count, 19, 19), count * CELLS * CELLS)
    side = {-1: slice(0, 1), 0: slice(1, 17), 1: slice(17, 19)}
    own = {-1: np.array([15]), 0: np.arange(16), 1: np.array([0, 1])}
    order = ((0, -1), (-1, 0), (0, 1), (1, 0), (-1, -1), (1, -1), (-1, 1), (1, 1))
    for tile in range(count):
        for (x, y), other in (((0, 0), tile), *zip(order, neighbours[tile])):
            if other >= 0:
                out[tile, side[y], side[x]] = other * CELLS * CELLS + own[y][:, None] * CELLS + own[x]
    return out


def _triangles(mask):
    """The vertices (row * SIDE + column) of the triangles of a tile's shown 4 x 4 parts, in the order of the game's strips."""
    out = []
    for part in range(16):
        if mask >> part & 1:
            top, left = part // 4 * 4, part % 4 * 4
            for row in range(top, top + 4):
                for column in range(left, left + 4):
                    a = row * SIDE + column
                    out += [a, a + SIDE, a + 1, a + SIDE, a + 1, a + SIDE + 1]
    return np.array(out, np.int64)


def wave_step(now, before, borders):
    """The next heights of all tiles (n, 16, 16) from the last two."""
    h = np.append(now.ravel(), 0.0)[borders]
    total = sum(h[:, 1 + a:17 + a, 1 + b:17 + b] for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b)
    new = total * 0.25 - before
    return np.where(np.abs(new) < DAMPED, new, new * DAMPING)


def splash(heights, shown, tile, x, y, radius, amount):
    """Add a drop at (x, y) cells from the tile's corner to its ``heights``; the game starts from the ``shown`` ones."""
    rows, columns = (np.arange(max(0, int(v - radius)), min(15, int(v + radius)) + 1) for v in (y, x))
    square = (columns - x) ** 2 + (rows[:, None] - y) ** 2
    at = np.ix_([tile], rows, columns)
    heights[at] = shown[at] + amount / np.sqrt(np.maximum(square, 1.0))


def stir(heights, tile, x, y, radius, amount):
    """The drops a level starts with: they are not added, and a higher wave stays."""
    before = heights[tile].copy()
    heights[tile] = 0
    splash(heights, np.zeros_like(heights), tile, x, y, radius, amount)
    heights[tile] = np.where(np.abs(before) > np.abs(heights[tile]), before, heights[tile])


def water_look(heights, corners, eye, light, scale):
    """The place in the reflection's picture (n, 17, 17, 2) and the brightness (1 as full) of the tiles' vertices, seen from
    ``eye``. ``heights``: (n, 19, 19) with borders; ``corners``: the world places of the first vertices."""
    middle = heights[:, 1:18, 1:18]
    n = np.stack([heights[:, 1:18, 2:19] - heights[:, 1:18, 0:17], heights[:, 2:19, 1:18] - heights[:, 0:17, 1:18],
                  np.full_like(middle, -2.0)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    away = np.empty_like(n)
    away[..., 0] = corners[:, None, None, 0] + np.arange(SIDE) - eye[0]
    away[..., 1] = corners[:, None, None, 1] + np.arange(SIDE)[:, None] - eye[1]
    away[..., 2] = corners[:, None, None, 2] + middle - eye[2]
    away /= np.maximum(np.linalg.norm(away, axis=-1, keepdims=True), 1e-9)
    facing = (away * n).sum(-1, keepdims=True)
    seen = np.where(facing < 0, -away, 2 * facing * n - away)
    bright = np.clip((n @ light - AMBIENT) * CONTRAST + AMBIENT, 0, 1) + 0.5
    return seen[..., :2] * scale * 0.5 + 0.5, bright


class Water:
    """The pools of a level. ``settings``: ``light`` (3), ``scale`` of the reflection, ``clock`` (the share of a wave's step a tick
    makes) and ``tiles``: dict(position, neighbours, mask, flat, scroll, layers [(texture key, blend)] * 2, odds, radius, amount,
    heights (2, 16, 16): the last and the ones before), and maybe stirred (True: two large drops fall when the level starts) and bob
    (middle, half the way, angle, angle a tick): the tile rises and sinks."""

    def __init__(self, settings, seed=1):
        tiles = [t for t in settings['tiles'] if t['mask']]
        places = {t['index']: i for i, t in enumerate(tiles)}
        self.random = np.random.default_rng(seed)
        self.light, self.scale, self.clock = np.array(settings['light']), settings['scale'], settings['clock']
        self.corners = np.array([t['position'] for t in tiles], np.float64) - (8, 8, 0)
        self.borders = _borders([[places.get(k, -1) for k in t['neighbours']] for t in tiles])
        self.now, self.before = (np.array([t['heights'][k] for t in tiles], np.float64) for k in (0, 1))
        self.scroll = np.array([t['scroll'] for t in tiles], np.float64)
        self.odds, self.radius, self.amount = (np.array([t[k] for t in tiles], np.float64) for k in ('odds', 'radius', 'amount'))
        for i, t in enumerate(tiles):
            if t.get('stirred'):
                for x, y in self.random.uniform(2, 14, (2, 2)):
                    stir(self.now, i, x, y, *STIRRED)
        self.bob = np.array([t.get('bob') or (t['position'][2], 0, 0, 0) for t in tiles], np.float64).T
        self.falls = None              # (x, y, radius, amount) of what else falls in, for whoever knows
        self.time = 1.0 - self.clock   # the first tick makes a step
        self.shown = self.now
        self.flat = np.zeros((len(tiles), SIDE, SIDE), bool)
        for i, t in enumerate(tiles):
            for bit, edge in enumerate((np.s_[i, 0], np.s_[i, :, 16], np.s_[i, 16], np.s_[i, :, 0])):
                if t['flat'] >> bit & 1:
                    self.flat[edge] = True
        row, column = np.divmod(np.arange(SIDE * SIDE), SIDE)
        self.grid, self.second = np.stack([column, row], -1) / 4.0, (row + column) % 2 == 1
        groups = {}
        for i, t in enumerate(tiles):
            groups.setdefault(tuple(t['layers']), []).append(_triangles(t['mask']) + i * SIDE * SIDE)
        self.vertices, self.runs, first = [], [], 0
        for layers, parts in groups.items():
            part = np.concatenate(parts)
            self.vertices.append(part)
            for layer, (key, blend) in enumerate(layers):
                self.runs.append((layer, (key, blend, (0, 0), 0x60, first, len(part))))
            first += len(part)
        self.vertices = np.concatenate(self.vertices)
        for _ in range(WARM_UP):
            self.tick()

    def tick(self):
        for tile in np.flatnonzero(self.random.random(len(self.odds)) * self.odds < 1):
            x, y = self.random.uniform(4, 12, 2)
            splash(self.now, self.shown, tile, x, y, self.radius[tile], self.amount[tile])
        while self.falls:
            place, *drop = self.falls.popleft()
            cells = np.subtract(place, self.corners[:, :2])
            for tile in np.flatnonzero(((cells >= 0) & (cells < 16)).all(axis=1))[:1]:
                splash(self.now, self.shown, tile, *cells[tile], *drop)
        if self.time >= 1.0 - self.clock - 1e-6:
            self.time = self.clock
            self.now, self.before = wave_step(self.now, self.before, self.borders), self.now
            self.shown = self.before
        else:
            self.shown = self.before + (self.now - self.before) * self.time
        self.time += self.clock
        s = self.scroll   # u, v, their steps, two turns, their steps, the size of the turns
        s[:, 0:2] = (s[:, 0:2] + s[:, 2:4]) % 1.0
        s[:, 4:6] = (s[:, 4:6] + s[:, 6:8]) % (2 * math.pi)
        middle, half, angle, turn = self.bob
        self.corners[:, 2] = middle + np.cos(angle) * half
        self.bob[2] = (angle + turn) % (2 * math.pi)

    def step(self, ticks, _eye, _forward):
        for _ in range(ticks):
            self.tick()

    def surface(self, eye):
        """(positions, the surface's uvs, the reflection's uvs, brightness bytes) of the tiles' vertices, seen from ``eye``."""
        h = np.append(self.shown.ravel(), 0.0)[self.borders]
        place, bright = water_look(h, self.corners, np.asarray(eye, np.float64), self.light, self.scale)
        positions = np.empty((len(h), SIDE, SIDE, 3))
        positions[..., 0] = self.corners[:, None, None, 0] + np.arange(SIDE)
        positions[..., 1] = self.corners[:, None, None, 1] + np.arange(SIDE)[:, None]
        positions[..., 2] = self.corners[:, None, None, 2] + np.where(self.flat, 0.0, h[:, 1:18, 1:18])
        s = self.scroll
        turns = [s[:, None, 0:2] + np.stack([np.cos(s[:, k]), np.sin(s[:, k])], -1)[:, None] * s[:, None, 8:9] for k in (4, 5)]
        uvs = self.grid + np.where(self.second[None, :, None], turns[1], turns[0])
        return positions.reshape(-1, 3), uvs.reshape(-1, 2), place.reshape(-1, 2), np.floor(bright * 128).ravel().astype(np.uint8)

    def frame(self, eye, _forward):
        positions, *uvs, bright = self.surface(eye)
        at, count = self.vertices, len(self.vertices)
        colours = np.zeros((count, 4), np.uint8)
        colours[:, :3] = bright[at, None]
        positions = positions[at][:, _ORDER].astype(np.float32)
        return dict(positions=np.concatenate([positions, positions]), uvs=np.concatenate([uv[at] for uv in uvs]).astype(np.float32),
                    colours=np.concatenate([colours, colours]),
                    runs=[(*state[:4], state[4] + layer * count, state[5]) for layer, state in self.runs], particles=None)


# -- strips, falls and an ocean --------------------------------------------------------------------------------

NO_DEPTH = 1024            # an alpha no vertex reaches: nothing of the surface is written to the depth buffer


def strips(counts):
    """The vertices of the triangles of strips that follow each other, (triangles * 3)."""
    ends = np.cumsum([0, *counts])
    return np.concatenate([np.arange(a, b - 2)[:, None] + (0, 1, 2) for a, b in zip(ends[:-1], ends[1:])]).ravel()


def tween(a, b, share):
    """Colours between two (4,) byte colours, ``share`` (n,) of the way."""
    return np.clip(np.asarray(a) + (np.asarray(b, np.float64) - a) * np.reshape(share, (-1, 1)), 0, 255).astype(np.uint8)


def surface(positions, uvs, colours, runs):
    """What ``frame`` gives, of vertices in the games' axes."""
    return dict(positions=np.ascontiguousarray(positions[:, _ORDER], np.float32), uvs=np.asarray(uvs, np.float32), colours=colours,
                runs=runs, particles=None)


class Strips:
    """Strips of running water with two moving textures, whose vertices sway. ``settings``: [dict(vertices (n, 4): x, y and two
    heights, uvs (n, 2), colour (4,), passes [(texture key, blend)] * 2, moves (2, 2): what a tick adds to each pass's uvs, sway:
    how far a texture goes about its place, turn: a sway's steps a tick, swell: True where the heights take turns)]."""

    def __init__(self, settings):
        self.time, self.layers, first = 0, [], 0
        for one in settings:
            vertices = np.asarray(one['vertices'], np.float64)
            order = strips([len(vertices)])
            words = vertices[:, :2].astype('<f4').view('<u4').astype(np.int64)
            phase = ((words.sum(1) & 0xFFFFFFFF) >> 16 & 0xFF) << 6
            self.layers.append((one, vertices, order, phase))
            first += len(order)
        self.count = first
        self.colours = np.concatenate([np.tile(np.array(one['colour'], np.uint8), (2 * len(order), 1)) for one, _v, order, _p in self.layers])
        self.runs, first = [], 0
        for one, _vertices, order, _phase in self.layers:
            for key, blend in one['passes']:
                self.runs.append((key, blend, (0, 0), 0x60, first, len(order)))
                first += len(order)

    def step(self, ticks, _eye, _forward):
        self.time += ticks

    def frame(self, _eye, _forward):
        positions, uvs = [], []
        for one, vertices, order, phase in self.layers:
            turns = self.time * one['turn']
            swell = math.sin(((self.time & 0x3F) - 32) * math.pi / 32) * 0.5 + 0.5 if one['swell'] else 0.0
            place = np.column_stack([vertices[:, :2], vertices[:, 2] * swell + vertices[:, 3] * (1 - swell)])[order]
            angle = (phase + turns << 3 & 0xFFF) * (2 * math.pi / 4096) - math.pi
            sway = np.stack([np.sin(angle), np.cos(angle)], 1) * one['sway']
            for move, sign in zip(one['moves'], (1, -1)):
                positions.append(place)
                uvs.append((one['uvs'] + np.array(move) * self.time % 1.0 + sway * sign)[order])
        return surface(np.concatenate(positions), np.concatenate(uvs), self.colours, self.runs)


class Sheets:
    """Falls and running water in strips that several moving textures pass over. ``settings``: [dict(vertices (n, 3), uvs (n, 2),
    colours (n, 4), counts: the vertices of each strip, passes [dict(texture, blend, keep, start (2,), rate (2,): uvs a second)],
    fade: None or (a place, near, far))]. A pass may have a swing (two turns a second, how far) for its rate, and ``fades``: its blend's
    fixed factor goes with the camera's distance from the fade's place."""

    fogged = True      # by the packet of FUN_L00_001fde98: its PRIM, 0x7C, has the fog on

    def __init__(self, settings):
        self.time, self.sheets = 0, []
        for one in settings:
            order = strips(one['counts'])
            self.sheets.append((one, one['uvs'][order]))
        orders = [(one, strips(one['counts'])) for one in settings for _ in one['passes']]
        self.positions = np.concatenate([one['vertices'][order] for one, order in orders])[:, _ORDER].astype(np.float32)
        self.colours = np.concatenate([one['colours'][order] for one, order in orders])

    def step(self, ticks, _eye, _forward):
        self.time += ticks

    def frame(self, eye, _forward):
        seconds, uvs, runs, first = self.time * TICK, [], [], 0
        for one, base in self.sheets:
            shown = 255
            if one['fade']:
                middle, near, far = one['fade']
                away = math.dist(eye, middle)
                shown = int(min(max((far - away) / (far - near), 0.0), 1.0) * 255)
            for part in one['passes']:
                if part.get('swing'):
                    *turns, size = part['swing']
                    move = np.array([math.sin(t * seconds * math.pi) * size for t in turns])
                else:
                    move = (np.array(part['start']) + np.array(part['rate']) * seconds) % 1.0
                blend = part['blend']
                if part.get('fades'):
                    blend = blend & 0xFF | ((blend >> 8) * shown >> 8) << 8
                uvs.append(base + move)
                if not part.get('fades') or blend >> 8:
                    runs.append((part['texture'], blend, (0, 0), part['keep'], first, len(base)))
                first += len(base)
        return dict(positions=self.positions, uvs=np.concatenate(uvs).astype(np.float32), colours=self.colours, runs=runs, particles=None)


class Ice:
    """Frozen lakes: shared/rendering/effects/draw_textured_effect_list.c, with OpenRAC's port of the two functions that it leaves as
    disassembly (rac1-ntsc/hand/functional, FUN_L12_002667fc and FUN_L01_0021fa98). Strips are drawn with their own picture and then,
    half through, with one that mirrors the surroundings. ``settings``: dict(vertices, uvs, normals, counts: the vertices of each strip,
    textures (2,))."""

    fogged = True      # as Sheets

    def __init__(self, settings):
        order = strips(settings['counts'])
        self.places, self.uvs, self.normals = (np.asarray(settings[k], np.float64)[order] for k in ('vertices', 'uvs', 'normals'))
        self.positions = np.concatenate([self.places] * 2)[:, _ORDER].astype(np.float32)
        self.colours, count = np.full((2 * len(order), 4), 0x80, np.uint8), len(order)
        own, mirrored = settings['textures']
        self.runs = [(own, 0x64 | 0x80 << 8, (0, 0), 0, 0, count), (mirrored, 0x64 | 0x40 << 8, (0, 0), 0, count, count)]

    def step(self, _ticks, _eye, _forward):
        pass

    def frame(self, eye, _forward):
        view = self.places - np.asarray(eye, np.float64)
        view *= 0.45 / np.maximum(np.linalg.norm(view, axis=1, keepdims=True), 1e-9)
        along = (view * self.normals).sum(1, keepdims=True)
        mirrored = np.where(along > 0, -view, 2 * along * self.normals - view)
        return dict(positions=self.positions, uvs=np.concatenate([self.uvs, mirrored[:, :2] + 0.5]).astype(np.float32),
                    colours=self.colours, runs=self.runs, particles=None)


def over(shares):
    """The alphas with which layers drawn over each other come to ``shares`` (layers, n) of the whole."""
    rest = 1 - np.cumsum(shares[::-1], 0)[::-1] + shares
    return np.where(rest > 1e-9, shares / np.maximum(rest, 1e-9), 1.0)


class Seas:
    """Seas, lava and lava falls: still surfaces whose texture turns into the next of a row, and that fade to a colour with depth.
    ``settings``: [dict(vertices (n, 3) of triangles, uvs [(n, 2)], colours (n, 4), frames: texture keys, ticks: how long one lasts, fixed: how
    much of what lies behind it each of its layers covers, one a ``uvs``, speeds: what a tick adds to each layer's v, fog: None or
    dict(colour, near, far, near_keep, far_keep), bob: how far it rises and sinks, hides: [(3 axes and a place)] of boxes: it is not
    drawn while the camera is in one)].

    The game mixes the two textures first; here each is drawn over the other, with alphas that come to the same."""

    def __init__(self, settings):
        self.time, self.parts = 0, []
        for one in settings:
            vertices, count = one['vertices'], len(one['vertices'])
            layers = [(uvs, fixed, speed) for uvs, fixed, speed in zip(one['uvs'], one['fixed'], one['speeds'])]
            passes = 3 if one['fog'] else 2
            uvs = np.concatenate([uv for uv, *_ in layers for _ in range(passes)]).astype(np.float32)
            colours = np.concatenate([one['colours']] * passes * len(layers))
            colours[:, 3] = 0
            if one['fog']:
                for k in range(len(layers)):
                    colours[(3 * k + 2) * count:(3 * k + 3) * count, :3] = one['fog']['colour']
            positions = np.concatenate([vertices] * passes * len(layers))[:, _ORDER].astype(np.float32)
            self.parts.append((one, layers, passes, count, positions, uvs, colours))

    def step(self, ticks, _eye, _forward):
        self.time += ticks

    def frame(self, eye, forward):
        out, runs, first = [], [], 0
        for one, layers, passes, count, positions, uvs, colours in self.parts:
            if any(np.abs(np.linalg.solve(np.transpose(box[:3]), np.subtract(eye, box[3]))).max() <= 1 for box in one['hides']):
                continue
            step, share = divmod(self.time, one['ticks'])
            share, frames = share / one['ticks'], one['frames']
            pair = [frames[step % len(frames)], frames[(step + 1) % len(frames)]]
            clear = np.ones(1)
            if one['fog']:
                fog = one['fog']
                depth = (one['vertices'] - np.asarray(eye, np.float64)) @ np.asarray(forward, np.float64)
                clear = fog['near_keep'] + (fog['far_keep'] - fog['near_keep']) * np.clip((depth - fog['near']) / (fog['far'] - fog['near']), 0, 1)
            positions, uvs, colours = positions.copy(), uvs.copy(), colours.copy()
            if one['bob']:
                positions[:, _ORDER.index(2)] += math.sin(self.time % 360 * 0.017444444 - 3.14) * one['bob']
            for k, (_uvs, fixed, speed) in enumerate(layers):
                shares = [fixed * (1 - share) * clear, fixed * share * clear, fixed * (1 - clear)][:passes]
                at = k * passes * count
                uvs[at:at + passes * count, 1] += self.time * speed % 1.0
                keep = 0 if fixed > 0.75 else NO_DEPTH   # weaker ones are drawn with a test that their vertices' alpha of 0 fails
                keep = 0 if k or one['solid'] else keep
                for i, alpha in enumerate(over(np.array(shares))):
                    colours[at + i * count:at + (i + 1) * count, 3] = np.round(alpha * 128)
                    if alpha.max() > 0:
                        runs.append(((*pair, None)[i], 0x44, (0, 0), keep, first + at + i * count, count))
            first += len(positions)
            out.append((positions, uvs, colours))
        if not out:
            return surface(np.zeros((0, 3)), np.zeros((0, 2)), np.zeros((0, 4), np.uint8), [])
        positions, uvs, colours = (np.concatenate(a) if len(out) > 1 else a[0] for a in zip(*out))
        return dict(positions=positions, uvs=uvs, colours=colours, runs=runs, particles=None)


class Reservoirs:
    """Bodies of water that glow and dim. ``settings``: ``texture``, ``blend``, ``colours`` (2, 4), ``turn``: radians a tick, and
    ``places``: [(vertices of strips of four (n, 3))]."""

    def __init__(self, settings, seed=1):
        random = np.random.default_rng(seed)
        self.angles = random.uniform(-math.pi, math.pi, len(settings['places']))   # each starts at a turn of its own
        self.turn, self.pair = settings['turn'], settings['colours']
        order = strips([4] * (len(settings['places'][0]) // 4))
        self.each, self.positions = len(order), np.concatenate([place[order] for place in settings['places']])
        self.uvs = np.full((len(self.positions), 2), 0.5)
        self.runs = [(settings['texture'], settings['blend'], (0, 0), 0x60, 0, len(self.positions))]

    def step(self, ticks, _eye, _forward):
        self.angles = (self.angles + ticks * self.turn) % (2 * math.pi)

    def frame(self, _eye, _forward):
        colours = tween(*self.pair, (np.sin(self.angles) + 1) * 0.5)
        return surface(self.positions, self.uvs, np.repeat(colours, self.each, 0), self.runs)


class Ocean:
    """An ocean without an end: a flat colour ahead of the camera and waves around it. ``settings``: ``level``, ``under`` (it is not
    drawn from below here), ``near``, ``middle``, ``sky`` (4,): the flat colours, ``inner``, ``outer`` (4,): the waves', ``cell``: a
    wave cell's size, ``rise``: the haze behind it ends this far below the camera, ``ahead``: how far it goes, ``high``: the waves are
    gone at this height above it, ``flat``: its texture, ``waves``: [(texture, speed, (u, v) a second)] * 2, ``race``: where it stands
    during a race, or None. That is shown to a camera under the usual height, where only the race goes."""

    fogged = True      # as Sheets

    def __init__(self, settings):
        self.s, self.time, self.eye = settings, 0, None
        self.moves = np.zeros((2, 2))

    def step(self, ticks, eye, _forward):
        s, eye = self.s, np.asarray(eye, np.float64)
        moved = eye - self.eye if self.eye is not None else np.zeros(3)
        self.eye, self.time = eye, self.time + ticks
        for k, (_texture, speed, drift) in enumerate(s['waves']):   # the waves stay behind as the camera goes, though not quite
            self.moves[k] = (self.moves[k] + moved[:2] * (2 * speed / (5 * s['cell'])) + np.array(drift) * TICK * ticks) % 1.0

    def frame(self, eye, forward):
        s, eye = self.s, np.asarray(eye, np.float64)
        empty = surface(np.zeros((0, 3)), np.zeros((0, 2)), np.zeros((0, 4), np.uint8), [])
        if eye[2] <= s['under']:
            return empty
        stands = s['race'] if s.get('race') is not None and eye[2] < s['level'] else s['level']
        level = stands + math.sin(self.time % 360 * 0.017444445 - 3.14) * 0.25
        ahead = np.array(forward[:2], np.float64)
        ahead = ahead / np.linalg.norm(ahead) if np.linalg.norm(ahead) > 1e-6 else np.array([1.0, 0.0])
        side = np.array([-ahead[1], ahead[0]])
        corner = lambda along, across, z: np.array([*(eye[:2] + ahead * along + side * across), z])
        near, far = ([corner(along, sign * across, level) for sign in (-1, 1)] for along, across in ((-75, 87), (s['ahead'], 750)))
        share = np.repeat(np.arange(0, 12, 2) / 10, 2)
        vertices = np.array([near[i % 2] + (far[i % 2] - near[i % 2]) * share[i] for i in range(12)])
        positions, colours, order = [vertices], [tween(s['near'], s['middle'], share)], [strips([12])]
        flat = 30
        if stands < eye[2] - s['rise']:
            above = [p * (1, 1, 0) + (0, 0, eye[2] - s['rise']) for p in far]
            positions.append(np.array([far[0], above[0], far[1], above[1]]))
            colours.append(np.array([s['middle'], s['sky']] * 2, np.uint8))
            order.append(12 + strips([4]))
            flat += 6
        uvs, runs, count = [np.zeros((sum(map(len, positions)), 2))], [(s['flat'], 0x8044, (0, 0), NO_DEPTH, 0, flat)], flat
        strength = min(1 - (eye[2] - level) / s['high'], 1.0)
        if strength >= 0:
            inner, outer = (tween((0, 0, 0, 0), s[name], strength)[0] for name in ('inner', 'outer'))
            cell, steps = s['cell'], np.arange(-2, 2)
            y, x = (a.ravel() for a in np.meshgrid(steps, steps, indexing='ij'))
            grid = np.stack([x[:, None] + (0, 0, 1, 1), y[:, None] + (0, 1, 0, 1)], -1).reshape(-1, 2) * cell
            place = np.column_stack([grid + eye[:2] + 1.0, np.full(len(grid), level)])
            away = np.minimum(np.linalg.norm(place[:, :2] - eye[:2], axis=1) / (cell * 2), 1.0)
            for (texture, speed, _drift), move in zip(s['waves'], self.moves):
                order.append(sum(map(len, positions)) + strips([4] * 16))
                positions.append(place)
                colours.append(tween(inner, outer, away))
                uvs.append(grid / (cell * 2) * speed + move)
                runs.append((texture, 0x8048, (0, 0), NO_DEPTH, count, 96))
                count += 96
        order = np.concatenate(order)
        return surface(np.concatenate(positions)[order], np.concatenate(uvs)[order], np.concatenate(colours)[order], runs)


def elsewhere(heights, height):
    """Whether a camera at ``height`` is nearer to another part of a level than to the first: ``heights``: the (lowest, highest) of each."""
    away = [max(low - height, height - high, 0.0) for low, high in heights]
    return bool(away) and away[0] > min(away)


class OpenSea(Ocean):
    """Going Commando's sea, swamp or lava without an end, after the draw and update functions of its three classes in the level
    programs (USA v2.00, read as disassembly): ``Ocean`` with waves that do not weaken with height. ``settings``: as there without
    ``high`` and ``race``, and ``bob``: how far it rises and sinks, ``wide`` and ``near_side``: how wide its flat part is, ``haze``: whether
    there is a band behind it, ``solid``: the alpha from which its flat colour is written to the depth buffer, or ``NO_DEPTH``, ``deep``:
    the same of the waves, ``lift``: how far each layer of waves lies over the one before, or None where that goes with the camera's
    height, ``hides``: boxes as ``Seas``', ``lower``: [(box, level)]: where it stands while the camera is in the box, ``heights``:
    (lowest, highest) of the part of the level it belongs to, then of the other parts: it shows while the camera is nearest to its own."""

    fogged = False     # the game puts the fog away while it draws one

    def stands(self, eye):
        """Its middle height for a camera at ``eye``, or None where it is not drawn."""
        s = self.s
        inside = lambda box: np.abs(np.linalg.solve(np.transpose(box[:3]), np.subtract(eye, box[3]))).max() <= 1
        if eye[2] <= s['under'] or elsewhere(s['heights'], eye[2]) or any(map(inside, s['hides'])):
            return None
        return next((level for box, level in s['lower'] if inside(box)), s['level'])

    def height(self, eye):
        """How high it is now for a camera at ``eye``, or None."""
        level = self.stands(eye)
        return None if level is None else level + math.sin(self.time % 360 * 0.017444445 - 3.14) * self.s['bob']

    def frame(self, eye, forward):
        s, eye = self.s, np.asarray(eye, np.float64)
        level = self.height(eye)
        if level is None:
            return surface(np.zeros((0, 3)), np.zeros((0, 2)), np.zeros((0, 4), np.uint8), [])
        ahead = np.array(forward[:2], np.float64)
        ahead = ahead / np.linalg.norm(ahead) if np.linalg.norm(ahead) > 1e-6 else np.array([1.0, 0.0])
        side = np.array([-ahead[1], ahead[0]])
        near, far = (np.array([[*(eye[:2] + ahead * along + side * across * sign), level] for sign in (-1, 1)])
                     for along, across in ((-75 * s['wide'], s['near_side']), (s['ahead'], 750 * s['wide'])))
        share = np.repeat(np.arange(0, 12, 2) / 10, 2)
        turn = np.arange(12) % 2
        positions, colours, order = [near[turn] + (far - near)[turn] * share[:, None]], [tween(s['near'], s['middle'], share)], [strips([12])]
        runs, count = [(s['flat'], 0x8044, (0, 0), s['solid'], 0, 30)], 30
        if s['haze'] and eye[2] - s['rise'] > level:
            above = far * (1, 1, 0) + (0, 0, eye[2] - s['rise'])
            positions.append(np.array([far[0], above[0], far[1], above[1]]))
            colours.append(np.array([s['middle'], s['sky']] * 2, np.uint8))
            order.append(12 + strips([4]))
            runs.append((s['flat'], 0x8044, (0, 0), NO_DEPTH, 30, 6))
            count += 6
        uvs, cell = [np.zeros((sum(map(len, positions)), 2))], s['cell']
        y, x = (a.ravel() for a in np.meshgrid(np.arange(-2, 2), np.arange(-2, 2), indexing='ij'))
        grid = np.stack([x[:, None] + (0, 0, 1, 1), y[:, None] + (0, 1, 0, 1)], -1).reshape(-1, 2) * cell
        for k, ((texture, speed, _drift), move) in enumerate(zip(s['waves'], self.moves)):
            lift = max(max(eye[2] - level, 10.0) * cell * 2e-5, 0.125) if s['lift'] is None else s['lift'] * (k + 1)
            place = np.column_stack([grid + eye[:2] + 1.0, np.full(len(grid), level + lift)])
            order.append(sum(map(len, positions)) + strips([4] * 16))
            positions.append(place)
            colours.append(tween(s['inner'], s['outer'], np.minimum(np.linalg.norm(place[:, :2] - eye[:2], axis=1) / (cell * 2), 1.0)))
            uvs.append(grid / (cell * 2) * speed + move)
            runs.append((texture, 0x8048, (0, 0), s['deep'], count, 96))
            count += 96
        order = np.concatenate(order)
        return surface(np.concatenate(positions)[order], np.concatenate(uvs)[order], np.concatenate(colours)[order], runs)


class Vats:
    """Going Commando's liquids between four corners, class 4959 (level 14, 0x3907C0): 8 x 8 points that wave but at the edges, with a texture
    that sways. ``settings``: [dict(corners (4, 2) in the order the game goes round them, level, rise: how far it goes up, ticks: how long
    that takes, high, low: how long it stays, wave: its height, turns: a point's place in the wave (a column, a row, a tick), shade: what
    slows the colour's change, tile, sway: of the texture, still: (columns, rows) whether those edges keep still, texture)]."""

    fogged = False
    SIDE = 8

    def __init__(self, settings, seed=1):
        random, count = np.random.default_rng(seed), self.SIDE ** 2
        self.all, self.level_time = settings, 0.0
        self.paces = np.stack([random.uniform(0.5, 2.0, count), random.uniform(0.002, 0.006, count)])     # one set of waves for all
        self.column, self.row = np.arange(count) % self.SIDE, np.arange(count) // self.SIDE
        edge = lambda at: (at == 0) | (at == self.SIDE - 1)
        u, v = self.column[:, None] / (self.SIDE - 1), self.row[:, None] / (self.SIDE - 1)
        self.places, self.waves = [], []
        for s in settings:
            a, b, c, d = np.asarray(s['corners'], np.float64)
            near, far = a + (b - a) * u, d + (c - d) * u
            self.places.append(near + (far - near) * v)
            self.waves.append(np.where(edge(self.column) & s['still'][0] | edge(self.row) & s['still'][1], 0.0, s['wave']))
        corner = np.array([y * self.SIDE + x for y in range(self.SIDE - 1) for x in range(self.SIDE - 1)])
        self.order = (corner[:, None] + (0, 1, self.SIDE, 1, self.SIDE, self.SIDE + 1)).ravel()

    def step(self, _ticks, _eye, _forward):
        pass

    @staticmethod
    def stands(s, time):
        """(how far above its lowest place one stands at a tick, how far it goes in one)."""
        if not s['rise']:
            return 0.0, 0.0
        ticks, at = s['ticks'], time % (2 * s['ticks'] + s['high'] + s['low'])
        down = at >= ticks + s['high']
        share = min((at - (ticks + s['high']) if down else at) / ticks, 1.0)
        gone = 2 * share ** 2 if share < 0.5 else 1 - 2 * (1 - share) ** 2
        speed = 4 * s['rise'] / ticks * min(share, 1 - share)
        return (s['rise'] * (1 - gone), -speed) if down else (s['rise'] * gone, speed)

    def heights(self, k, time):
        """(64,) of the points of one."""
        s = self.all[k]
        column, row, tick = s['turns']
        wave = np.sin(2 * math.pi * np.modf(self.column * column + self.row * row + time * tick)[0])
        return s['level'] + self.stands(s, time)[0] + wave * self.waves[k]

    def frame(self, _eye, _forward):
        time, side = self.level_time / TICK, self.SIDE
        sway = np.concatenate([np.zeros(side), np.sin(2 * math.pi * np.modf(time * self.paces[1])[0])])     # nought before the first
        near = lambda column, row: sway[side + np.fmod(self.row + row, side) * side + np.fmod(self.column + column, side)]
        about = lambda c, r: near(c, r) + near(c + 1, r) + near(c - 1, r) + near(c, r + 1) + near(c, r - 1)
        moved = np.stack([about(0, 0), about(4, 4)], 1)
        positions, uvs, colours, runs = [], [], [], []
        for k, s in enumerate(self.all):
            shade = (48 * np.cos(2 * math.pi * np.modf(time * self.paces[0] / s['shade'])[0]) + 80).astype(np.uint8)
            positions.append(np.column_stack([self.places[k], self.heights(k, time)])[self.order])
            uvs.append((np.stack([self.column, self.row], 1) * s['tile'] + moved * s['sway'])[self.order])
            colours.append(np.stack([np.full(len(shade), 128, np.uint8), shade, shade, np.full(len(shade), 128, np.uint8)], 1)[self.order])
            runs.append((s['texture'], 0x88, (0, 0), 0, k * len(self.order), len(self.order)))
        return surface(np.concatenate(positions), np.concatenate(uvs), np.concatenate(colours), runs)


# -- the ground ------------------------------------------------------------------------------------------

class Collision:
    """A level's collision grid: cells of 4 units, found by z, then y, then x."""

    def __init__(self, data):
        self.data, self.cells, self.kinds = data, {}, {}
        self.base = struct.unpack_from('<i', data)[0]

    def _node(self, at, index, item):
        """The entry for cell ``index`` of a table (first cell, count, entries), 0 for none."""
        first, count = struct.unpack_from('<hH', self.data, at)
        if not 0 <= index - first < count:
            return 0
        return struct.unpack_from(item, self.data, at + 4 + (index - first) * struct.calcsize(item))[0]

    def cell(self, x, y, z):
        """The triangles (n, 3, 3) of a cell, or None."""
        key = x, y, z
        if key not in self.cells:
            at = self._node(self.base, z, '<H') * 4
            for index in (y, x):
                at = at and self._node(self.base + at, index, '<I')
            self.cells[key] = self._leaf(self.base + (at >> 8), key) if at else None
        return self.cells[key]

    def _leaf(self, at, key):
        faces, vertices, quads = struct.unpack_from('<HBB', self.data, at)
        words = np.frombuffer(self.data, '<i4', vertices, at + 4)
        points = np.stack([words << 22 >> 22, words << 12 >> 22, words >> 20], -1) / (16, 16, 64) + np.array(key) * 4 + 2
        rows = np.frombuffer(self.data, np.uint8, faces * 4, at + 4 + vertices * 4).reshape(-1, 4)
        rows, kinds = rows[:, :3], rows[:, 3]
        self.kinds[key] = np.concatenate([kinds, kinds[:quads]])
        last = np.frombuffer(self.data, np.uint8, quads, at + 4 + vertices * 4 + faces * 4)
        tris = np.concatenate([rows, np.stack([rows[:quads, 0], rows[:quads, 2], last], -1)])
        return points[tris] if len(tris) else None

    def highest(self, x, y, top, bottom):
        """The height of the first face a line down from ``top`` to ``bottom`` meets, or None."""
        found = self.first(x, y, top, bottom)
        return found and found[0]

    def first(self, x, y, top, bottom):
        """(the height, the byte that says what it is made of) of that face, or None."""
        for z in range(int(top // 4), int(bottom // 4) - 1, -1):
            key = int(x // 4), int(y // 4), z
            tris = self.cell(*key)
            if tris is None:
                continue
            a, u, v = tris[:, 0], tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]
            area = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
            with np.errstate(divide='ignore', invalid='ignore'):
                s = ((x - a[:, 0]) * v[:, 1] - (y - a[:, 1]) * v[:, 0]) / area
                t = (u[:, 0] * (y - a[:, 1]) - u[:, 1] * (x - a[:, 0])) / area
                height = a[:, 2] + s * u[:, 2] + t * v[:, 2]
                hit = (area < 0) & (s >= 0) & (t >= 0) & (s + t <= 1) & (height <= top) & (height >= bottom)
            if hit.any():
                best = np.flatnonzero(hit)[height[hit].argmax()]
                return float(height[best]), int(self.kinds[key][best])
        return None

    def around(self, low, high):
        """The triangles (n, 3, 3) of the cells a box reaches into."""
        (x, y, z), (u, v, w) = (np.floor(np.asarray(corner) / 4).astype(int).tolist() for corner in (low, high))
        found = []
        for k in range(z, w + 1):
            layer = self._node(self.base, k, '<H') * 4
            for j in range(y, v + 1) if layer else ():
                if self._node(self.base + layer, j, '<I'):
                    found.extend(self.cell(i, j, k) for i in range(x, u + 1))
        return np.concatenate([np.zeros((0, 3, 3)), *(tris for tris in found if tris is not None)])


def shares(starts, ways, triangles, owners):
    """Per line from ``starts`` along ``ways`` (n, 3) the share of the way at which it meets the first of its triangles, 1 where it
    meets none. ``owners``: the line each of the (m, 3, 3) ``triangles`` belongs to."""
    return faces(starts, ways, triangles, owners)[0]


def faces(starts, ways, triangles, owners):
    """The same, and the (n, 3) direction out of the triangle, of length 1, nought where there is none."""
    a, u, v = triangles[:, 0], triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    off, way, first = starts[owners] - a, ways[owners], np.ones(len(starts))
    normal, turned = np.cross(u, v), np.cross(off, way)
    along = (normal * way).sum(1)
    with np.errstate(divide='ignore', invalid='ignore'):
        share, s, t = -(normal * off).sum(1) / along, -(v * turned).sum(1) / along, (u * turned).sum(1) / along
        hit = (along > 0) & (s >= 0) & (t >= 0) & (s + t <= 1) & (share >= 0) & (share <= 1)
    np.minimum.at(first, owners[hit], share[hit])
    out, met = np.zeros((len(starts), 3)), np.flatnonzero(hit)
    met = met[share[met] == first[owners[met]]]
    out[owners[met]] = -normal[met] / np.linalg.norm(normal[met], axis=1, keepdims=True)
    return first, out


class Ground:
    """The height map a level keeps for its weather: a byte a unit, 0 the highest."""

    def __init__(self, stride, low, high, rows):
        self.low, self.high = low, high
        self.map = np.frombuffer(rows, np.uint8).reshape(-1, stride)
        self.step = (high - low) / 256

    def __call__(self, points):
        x, y = (np.clip(points[:, k].astype(np.int64), 0, self.map.shape[1 - k] - 1) for k in (0, 1))
        return self.low + (self.high - self.low) * (1 - self.map[y, x] / 255.0)


# -- rain --------------------------------------------------------------------------------------------------

GRAVITY = 9.8 * TICK * TICK
ABOVE, BELOW = 10.0, 5.0   # drops start this far above the camera, and are followed to this far below it
FALL, SPREAD, WIND = 18.0, 2 * TICK, 5 * TICK
LIFE = 27                  # ticks a splash lasts
SPLASH_SIZE = 31500 / 210000
LEAP = 4.0                 # a camera that moves further in a tick was put there: the drops do not go with it
FILL = 90                  # ticks until as many drops fall as will


class Rain:
    """Rain around the camera. ``settings``: ``stride``, ``low``, ``high`` and ``rows`` of the height map, ``streaks`` and
    ``splashes``: the numbers of their particle textures; ``curtains``: rings of long drops, each (x, y, z, how near the camera must
    be, the outer and inner radius, how near the camera none fall, how many a tick, their speed, how far they fall, their spread)
    of shared/rendering/effects/radial_particle_emitter.c."""

    weather = True   # drawn with the particles
    WIND, SPREAD, CALM, COUNT = WIND, SPREAD, (2, 10), (4, 4)   # the wind's strength, a drop's own, seconds between winds, drops a tick
    FALL, SLOW, GRAVITY = FALL, 0.15, GRAVITY
    EDGE, SPLASH_SIZE, RAISED = 512, SPLASH_SIZE, 0.1           # where the level ends; how far a splash lies above the ground
    SPLASH_BLEND = 0x48

    def __init__(self, settings, collision=None, seed=1):
        self.random, self.collision = np.random.default_rng(seed), collision
        self.ground = self._ground(settings)
        self.streaks, self.pictures = (np.array(settings[k], np.uint8) for k in ('streaks', 'splashes'))
        self.eye, self.wait, self.curtains = None, 0.0, settings.get('curtains', ())
        self.drops = dict(position=np.zeros((0, 3)), end=np.zeros((0, 3)), speed=np.zeros((0, 3)), ground=np.zeros(0),
                          far=np.zeros(0, np.int64))        # ``far``: 0 a short drop, 1 a wide one, 2 a curtain's
        self.splashes = dict(position=np.zeros((0, 3)), life=np.zeros(0, np.int64), alpha=np.zeros(0, np.int64))

    def _ground(self, settings):
        return Ground(*(settings[k] for k in ('stride', 'low', 'high', 'rows')))

    def _weather(self):
        """Another wind, and an amount that goes with it."""
        self.wind, self.wait = self.random.uniform(-self.WIND, self.WIND, 2), self.random.uniform(*self.CALM)
        self.count = int(math.hypot(*self.wind) / math.hypot(self.WIND, self.WIND) * self.COUNT[1] + self.COUNT[0])

    def _around(self, eye, forward, ahead, radius, count):
        """Places above the camera; both coordinates are drawn on their own, as the game does."""
        turns, sizes = self.random.uniform(0, 2 * math.pi, (count, 2)), self.random.uniform(0, radius, (count, 2))
        out = np.empty((count, 3))
        out[:, 0] = eye[0] + forward[0] * ahead + np.cos(turns[:, 0]) * sizes[:, 0]
        out[:, 1] = eye[1] + forward[1] * ahead + np.sin(turns[:, 1]) * sizes[:, 1]
        out[:, 2] = eye[2] + ABOVE
        return out

    def _drops(self, eye, places, fall, far):
        ground = self.ground(places)
        good = ground < eye[2] + ABOVE
        places, ground, fall, far = places[good], ground[good], fall[good], far[good]
        speed = np.empty_like(places)
        speed[:, :2] = self.wind + self.random.uniform(-self.SPREAD, self.SPREAD, (len(places), 2))
        speed[:, 2] = -fall * TICK
        size = np.where(far, self.random.uniform(1.0, 5.0, len(far)), self.random.uniform(0.01, 1.0, len(far)))
        end = places + speed * (size / np.linalg.norm(speed, axis=1))[:, None]
        new = dict(position=places, end=end, speed=speed, ground=np.maximum(ground, eye[2] - BELOW), far=far.astype(np.int64))
        self.drops = {k: np.concatenate([v, new[k]]) for k, v in self.drops.items()}

    def _curtain(self, eye, x, y, z, reach, outer, inner, clear, count, fall, depth, spread):
        if math.hypot(eye[0] - x, eye[1] - y) >= reach:
            return
        r = self.random
        turns, sizes = r.uniform(-math.pi, math.pi, count), r.uniform(inner, outer, count)
        places = np.stack([x + np.cos(turns) * sizes, y + np.sin(turns) * sizes, np.full(count, z)], 1)
        places = places[np.hypot(places[:, 0] - eye[0], places[:, 1] - eye[1]) > clear]
        count = len(places)
        speed = np.concatenate([self.wind + r.uniform(-spread, spread, (count, 2)) * TICK, np.full((count, 1), -fall * TICK)], 1)
        end = places + speed * (r.uniform(20.0, 30.0, count) / np.linalg.norm(speed, axis=1))[:, None]
        new = dict(position=places, end=end, speed=speed, ground=np.full(count, z - depth), far=np.full(count, 2))
        self.drops = {k: np.concatenate([v, new[k]]) for k, v in self.drops.items()}

    def _met(self, x, y, start):
        """The height a drop splashes at, or None."""
        return self.collision.highest(x, y, start, start - 2 * self.ground.step)

    def _splashes(self, eye, places):
        top = self.ground(places) + self.ground.step
        hits = []
        for (x, y, _z), start in zip(places, top):
            if start < eye[2] + BELOW and self.collision is not None:
                height = self._met(x, y, start)
                if height is not None:
                    hits.append((x, y, height))
        if hits:
            hits = np.array(hits)
            alpha = (np.hypot(hits[:, 0] - eye[0], hits[:, 1] - eye[1]) / 60 * 191 + 64).astype(np.int64) & 255
            new = dict(position=hits + (0, 0, self.RAISED), life=np.full(len(hits), LIFE), alpha=alpha)
            self.splashes = {k: np.concatenate([v, new[k]]) for k, v in self.splashes.items()}

    def _fall(self, eye, drift):
        d = self.drops
        x, y, z = d['position'].T
        alive = (z >= d['ground']) & (np.minimum(x, y) >= 0) & (np.maximum(x, y) <= self.EDGE)
        d = {k: v[alive] for k, v in d.items()}
        cell = d['end'][:, :2].astype(np.int64)
        step = d['speed'] + drift
        d['end'], d['position'] = d['end'] + step, d['position'] + step
        moved = (cell != d['end'][:, :2].astype(np.int64)).any(axis=1) & (d['far'] < 2)         # a curtain's fall as far as they do
        d['ground'][moved] = np.maximum(self.ground(d['end'][moved]), eye[2] - BELOW)
        d['speed'][:, 2] -= self.GRAVITY
        alive = ~moved | (d['end'][:, 2] >= d['ground'])
        self.drops = {k: v[alive] for k, v in d.items()}
        self.splashes['life'] = self.splashes['life'] - 1
        alive = self.splashes['life'] > 0
        self.splashes = {k: v[alive] for k, v in self.splashes.items()}

    def tick(self, eye, forward):
        eye = np.asarray(eye, np.float64)
        drift = eye - self.eye if self.eye is not None else np.zeros(3)
        if np.linalg.norm(drift) > LEAP:
            drift = np.zeros(3)
        self.eye = eye
        self.wait -= TICK
        if self.wait <= 0:
            self._weather()
        more = int(self.count * 1.4)
        places = self._around(eye, forward, 16, 18, self.count)
        away = np.hypot(places[:, 0] - eye[0], places[:, 1] - eye[1])
        self._drops(eye, places, np.maximum(0.5, self.FALL - np.maximum(away - 8, 0) * self.SLOW), away > 8)
        self._drops(eye, self._around(eye, forward, 0, 8, more), np.full(more, self.FALL), np.zeros(more, bool))
        self._splashes(eye, self._around(eye, forward, 30, 30, more))
        self._splashes(eye, self._around(eye, forward, 4, 8, more // 2))
        for curtain in self.curtains:
            self._curtain(eye, *curtain)
        self._fall(eye, drift)

    def step(self, ticks, eye, forward):
        """``ticks`` more, the camera moving evenly to ``eye``; it looks along ``forward``."""
        if self.eye is None or np.linalg.norm(np.asarray(eye) - self.eye) > LEAP * max(ticks, 1):
            self.eye, ticks = None, max(ticks, FILL)
            self.drops, self.splashes = ({k: v[:0] for k, v in d.items()} for d in (self.drops, self.splashes))
        start = np.asarray(eye, np.float64) if self.eye is None else self.eye
        for i in range(ticks):
            self.tick(start + (np.asarray(eye) - start) * ((i + 1) / ticks), forward)

    def frame(self, _eye, _forward):
        d, s = self.drops, self.splashes
        drops, splashes = len(d['far']), len(s['life'])
        both = lambda a, b, kind: np.concatenate([np.broadcast_to(np.asarray(a, kind), (drops, *np.shape(a)[1:])),
                                                  np.broadcast_to(np.asarray(b, kind), (splashes, *np.shape(b)[1:]))])
        each = lambda a, b, kind=np.float32: both(np.reshape(a, (-1, 1))[:, 0], np.reshape(b, (-1, 1))[:, 0], kind)
        alpha = np.where(d['far'] > 0, 0xD, 0x14)
        colour, colour_end = np.empty((drops + splashes, 4), np.uint8), np.zeros((drops + splashes, 4), np.uint8)
        colour[:drops, :3], colour[:drops, 3] = 0x60, alpha >> 2
        colour_end[:drops, :3], colour_end[:drops, 3] = (0x70, 0x70, 0x90), alpha
        colour[drops:, :3], colour[drops:, 3] = (0x70, 0x70, 0x90), s['life'] * s['alpha'] // LIFE
        picture = np.minimum((LIFE - s['life']) * 9 // LIFE, len(self.pictures) - 1)
        particles = dict(kind=each(3, 0, np.uint8), texture=each(self.streaks[np.minimum(d['far'], 1)], self.pictures[picture], np.uint8),
                         blend=each(0x44, self.SPLASH_BLEND, np.uint8), colour=colour, turn=each(0, 0xA0 / 256), near=each(1.0, 0.5),
                         far=each(192.0, 128.0), size=each(0, self.SPLASH_SIZE), colour_end=colour_end,
                         position=both(d['position'], s['position'], np.float32)[:, _ORDER], width=each(np.array([0.015, 0.5, 1.0])[d['far']], 0),
                         end=both(d['end'], s['position'], np.float32)[:, _ORDER], width_end=each(1.0, 0))
        return dict(positions=np.zeros((0, 3), np.float32), uvs=np.zeros((0, 2), np.float32), colours=np.zeros((0, 4), np.uint8),
                    runs=[], particles=particles)


# -- puffs -------------------------------------------------------------------------------------------------

PUFF_GROWTH, PUFF_FADE = 840 / 210000, 14        # how much a puff grows a tick; the ticks it fades over


class Puffs:
    """Puffs of smoke that rise from a few places. ``settings``: ``texture``, ``speed``: units a second, and ``places``: [(x, y, z,
    the height a puff stops at)]."""

    weather = True   # drawn with the particles

    def __init__(self, settings, seed=1):
        self.random, self.texture, self.speed = np.random.default_rng(seed), settings['texture'], settings['speed']
        self.places = np.array(settings['places'], np.float64)
        self.puffs = {name: np.zeros((0, 3) if name in ('position', 'speed') else 0) for name in
                      ('position', 'speed', 'top', 'size', 'grown', 'life', 'alpha', 'turn', 'sway', 'sway_step', 'sway_size')}

    def _more(self):
        random = self.random
        made = self.places[random.integers(0, 2, len(self.places)) == 0]   # each place has one every other tick
        count, draw = len(made), lambda low, high: random.uniform(low, high, len(made))
        speed = np.zeros((count, 3))
        speed[:, 2] = draw(0.75, 1.5) * self.speed * TICK
        new = dict(position=made[:, :3], speed=speed, top=made[:, 3], size=np.full(count, 5250 / 210000), life=random.integers(70, 141, count),
                   grown=draw(0.06, 0.12) * draw(0.75, 1.25), alpha=np.full(count, 0x88), turn=random.integers(-10, 11, count) / 256 + 0.5,
                   sway=draw(-math.pi, math.pi), sway_step=draw(1.7453293, 6.981317) * TICK, sway_size=draw(0.5, 1.4) * TICK)
        self.puffs = {name: np.concatenate([old, new[name]]) for name, old in self.puffs.items()}

    def tick(self, forward):
        self._more()
        p = self.puffs
        p['life'] = p['life'] - 1
        p = {name: value[p['life'] > 0] for name, value in p.items()}
        high = p['position'][:, 2]
        above = high > p['top']
        p['speed'][above, 2] = 0
        ending = above | (p['top'] < high + 52 * TICK) & (self.random.integers(0, 20, len(high)) == 0)
        p['life'] = np.where(ending, np.minimum(p['life'], PUFF_FADE - 2), p['life'])
        p['alpha'] = np.where(p['life'] < PUFF_FADE, p['alpha'] * p['life'] // PUFF_FADE, p['alpha'])
        p['size'] = np.minimum(p['size'] + PUFF_GROWTH, p['grown'])
        p['speed'][:, :2] *= 0.97
        p['position'] = p['position'] + p['speed']
        p['speed'][:, 2] += np.clip(1.3 * TICK - p['speed'][:, 2], -5 * TICK * TICK, 5 * TICK * TICK)
        p['sway'] = p['sway'] + p['sway_step']
        flat = np.hypot(forward[0], forward[1]) or 1.0                     # they sway across the picture
        away = np.sin(p['sway']) * p['sway_size']
        p['position'][:, 0] -= forward[1] / flat * away
        p['position'][:, 1] += forward[0] / flat * away
        self.puffs = p

    def step(self, ticks, _eye, forward):
        for _ in range(ticks):
            self.tick(forward)

    def frame(self, _eye, _forward):
        p, count = self.puffs, len(self.puffs['life'])
        full = lambda value, kind=np.float32: np.full(count, value, kind)
        colour = np.full((count, 4), 0xA0, np.uint8)
        colour[:, 3] = p['alpha']
        place = p['position'][:, _ORDER].astype(np.float32)
        particles = dict(kind=full(0, np.uint8), texture=full(self.texture, np.uint8), blend=full(0x44, np.uint8), colour=colour,
                         turn=p['turn'].astype(np.float32), near=full(1.0), far=full(128.0), size=p['size'].astype(np.float32),
                         colour_end=np.zeros((count, 4), np.uint8), position=place, width=full(0), end=place, width_end=full(0))
        return dict(surface(np.zeros((0, 3)), np.zeros((0, 2)), np.zeros((0, 4), np.uint8), []), particles=particles)


SURFACES = (('ocean', Ocean), ('seas', Seas), ('strips', Strips), ('sheets', Sheets), ('reservoirs', Reservoirs),
            ('ice', Ice))
# What a level draws before its shrubs and mobys, by its name in ``SURFACES``: the frame function (Lombyte's
# rendering/debug/draw_debug_profiler.c) runs four lists of draw callbacks, one after the ties, one after the shrubs, one after
# the mobys and one after the particles. These are put in the first; all other surfaces here come after the mobys.
FIRST = {2: ('seas',), 5: ('seas',), 7: ('seas',), 9: ('seas',), 12: ('sheets', 'ice'), 14: ('ice',)}


def made(settings, level=None):
    """The effects of a level's ``settings`` (``liquids.settings``, ``runtime.Program.own_effects``); ``level``: its files, for the
    collision grid."""
    found = [kind(settings[name]) for name, kind in SURFACES if settings.get(name)]
    for effect in found:
        effect.first = level is not None and isinstance(effect, tuple(dict(SURFACES)[name] for name in FIRST.get(level.number, ())))
    if settings.get('water') and any(t['mask'] for t in settings['water']['tiles']):
        found.append(Water(settings['water']))
        if level is not None:
            from nwo.games.ps2 import spawned
            found[-1].falls = spawned.shared(level, 'falls', lambda: collections.deque(maxlen=64))
    if settings.get('puffs'):
        found.append(Puffs(settings['puffs']))
    if settings.get('rain'):
        collision = None
        if level is not None:
            collision = Collision(level.block(struct.unpack_from('<i', level.index, 0x14)[0]))
        found.append(Rain(settings['rain'], collision))
    return found
