"""Effects of Ratchet & Clank 1's levels that the game makes only close to an object, or only while it draws the object. A level run
from its start never makes them, so a recording lacks them: they are written from the code alone and compared with it, the camera put
beside each. In the terms of ``glows``, which draws them with its own; distances at which the game stops them are left out.

The formulas follow Lombyte (https://github.com/lombyte-project/Lombyte, GPL-3.0), a decompilation of the game; each part names its file. All numbers
are read from the level's program on the disc.
"""
import math
import struct

import numpy as np

from nwo.games.ps2 import effects, glows, liquids, particles, spawned
from nwo.games.ps2.glows import ADDED, BLENDED, SPRITE_UVS, TICK, UP, columns, quads, rgba, sprites, unit
from nwo.games.ps2.level import own_ships


def turned(vectors, axis, angle):
    """``vectors`` turned round ``axis``."""
    axis = unit(np.asarray(axis, np.float64))
    return vectors * math.cos(angle) + np.cross(axis, vectors) * math.sin(angle) + axis * (vectors @ axis)[..., None] * (1 - math.cos(angle))


def either(random, low, high, count=None):
    """randf_sym: numbers of a size from ``low`` to ``high``, up or down."""
    return random.uniform(low, high, count) * random.choice((-1.0, 1.0), count)


class Orbs(glows.Part):
    """shared/props/red_orb.c: the glow of the red lamps, which come and go."""

    RATE, NEARER = math.pi, 0.5

    def __init__(self, places, phases, size, alpha, colours, texture):
        self.places, self.phases, self.size, self.alpha, self.colours, self.texture = places, phases, size, alpha, colours, texture

    def batches(self, eye, _forward):
        colours = effects.tween(*self.colours, np.sin(self.phases + self.clock * self.RATE) * 0.5 + 0.5)
        colours[:, 3] = self.alpha
        yield sprites(self.places, eye, self.size, colours, self.texture, self.NEARER)


class Scanners(glows.Part):
    """l14/mobys/blarg_heavy_interceptor.c on patrol: a cone of light from its lamp, of two halves that are mirrored and turn to the camera,
    a glow at the lamp and one on the ground. ``ways``: its movements, with ``aims``; ``bones``: its first two points, the
    lamp's arm and the lamp, which turns round the arm; ``fades``: which vertices of the cone shimmer, and from where."""

    def __init__(self, ways, bones, vertices, colours, fades, uvs, numbers, sizes, spot, textures):
        self.ways, self.bones, self.vertices, self.colours, self.fades, self.uvs = ways, bones, vertices, colours, fades, uvs
        (self.size, self.ahead, self.apart), self.sizes, self.spot, self.textures = numbers, sizes, spot, textures
        self.order = effects.strips([len(vertices)])

    def batches(self, eye, _forward):
        lamps, ways, spots, colours = [], [], [], self.colours.copy()
        shimmer = (self.fades - 0x11 + int(self.clock / TICK) // 2) % 0x80 + 0x11
        colours[:, 3] = np.where(self.fades != 0, np.where(shimmer > 0x50, 0xA0 - shimmer, shimmer), colours[:, 3])
        for way in self.ways:
            at = np.array([(way.start + self.clock) % way.seconds])
            place, turn, scale = way.place(at)
            aim, axes = way.aims(at)[0], particles.turned(turn[0])[0]
            base, arm = place[0] + self.bones[0] @ axes * scale, (self.bones[1] - self.bones[0]) * scale
            ahead = aim - base
            yaw = math.atan2(ahead[1], ahead[0])
            lamp = base + turned(arm, UP, yaw)
            lamps.append(lamp)
            ways.append(unit(aim - lamp))
            spots.append(aim)
        lamps, ways, spots = np.array(lamps), np.array(ways), np.array(spots) + (0, 0, 0.01)
        across = unit(np.cross(ways, lamps - eye))
        up = np.cross(across, ways)
        for sign in (1, -1):
            cones = np.einsum('vk,nkj->nvj', self.vertices, np.stack([ways, across * sign, up * sign], 1)) + lamps[:, None]
            yield (cones[:, self.order].reshape(-1, 3), np.tile(self.uvs[self.order], (len(lamps), 1)), np.tile(colours[self.order], (len(lamps), 1)),
                   self.textures[0], ADDED, (1, 1), effects.NO_DEPTH)
        yield (*sprites(lamps + ways * self.ahead, eye, self.size, rgba(0x7F7F7F7F), self.textures[1])[:6], effects.NO_DEPTH)
        towards, (wide, limits) = eye - spots, np.array(self.sizes).T
        far = np.linalg.norm(towards, axis=1)
        spots = spots + unit(towards) * np.maximum(np.minimum(far - self.apart, limits), 0)[:, None]
        flat = np.array([(-1, 1, 0), (-1, -1, 0), (1, 1, 0), (1, -1, 0)])
        yield quads(spots[:, None] + flat * wide[:, None, None], SPRITE_UVS, self.spot, self.textures[1], ADDED, (0, 0), effects.NO_DEPTH)


class Flashers(glows.Part):
    """shared/vehicles/background_ship_1.c and _2.c: lights that flash once a second on ships; nothing without a ``where``."""

    RATE, ALPHA, LEAST = math.tau, 0x30, 0x80

    def __init__(self, ways, number, count, points, size, nearer, colours, texture):
        self.ways, self.number, self.points, self.size, self.nearer, self.colours, self.texture = ways, number, points, size, nearer, colours, texture
        self.phases = np.random.default_rng(number).uniform(0, math.tau, count)

    def batches(self, eye, _forward):
        where = self.ways.get(self.number)
        if where is None:
            return
        places, axes = where(int(self.clock / TICK + 1e-6))
        colours = effects.tween(*self.colours, np.clip(np.sin(self.phases + self.clock * self.RATE) * 4 - 3, 0, 1))
        on = np.flatnonzero((colours[:, 0] > self.LEAST) & np.isfinite(places[:, 0]))
        if len(on):
            colours[:, 3] = self.ALPHA
            spots = (places[on, None] + np.einsum('kj,njl->nkl', self.points, axes[on])).reshape(-1, 3)
            yield sprites(spots, eye, self.size, np.repeat(colours[on], len(self.points), 0), self.texture, self.nearer)


class Gates(glows.Part):
    """l05/mobys/electric_gate.c: five beams one above the other, each an inner and an outer one, that pulse in turn."""

    def __init__(self, matrices, inner, outer, uvs, colours, texture):
        rows = np.arange(1, 6)[:, None, None] * UP
        self.corners = [np.concatenate([(one + rows) @ m[:3, :3] + m[3, :3] for m in matrices]) for one in (inner, outer)]
        self.count, self.uvs, self.colours, self.texture = len(matrices), uvs, colours, texture

    def batches(self, _eye, _forward):
        share = np.sin((self.time & 63) / 63 * 6.28318 + np.arange(5) * 1.2566371) * 0.5 + 0.5
        for corners, pair in zip(self.corners, self.colours):
            yield quads(corners, self.uvs, np.tile(effects.tween(*pair, share), (self.count, 1)), self.texture, ADDED)


class Fences(glows.Part):
    """l12/mobys/jittered_quad_layers.c: five bands one above the other, in six pieces that shake each tick."""

    LAYERS, FROM, PIECES = 5, -3, 6

    def __init__(self, matrices, corners, uvs, colour, texture, seed=1):
        self.matrices, self.corners, self.uvs, self.colour, self.texture = matrices, corners, uvs, colour, texture
        self.random = np.random.default_rng(seed)
        self._shake()

    def _shake(self):
        size = (len(self.matrices), self.LAYERS)
        self.ends = np.arange(self.PIECES + 1) + self.FROM + self.random.uniform(-0.2, 0.2, (*size, self.PIECES + 1))
        self.ends[..., 0], self.along = self.FROM, self.random.uniform(-0.5, 0.5, size)

    def step(self, ticks, eye, forward):
        super().step(ticks, eye, forward)
        if ticks:
            self._shake()

    def batches(self, _eye, _forward):
        corners = np.broadcast_to(self.corners, (*self.along.shape, self.PIECES, 4, 3)).copy()
        corners[..., :2, 1], corners[..., 2:, 1] = self.ends[..., :-1, None], self.ends[..., 1:, None]
        corners[..., 2] += np.arange(1, self.LAYERS + 1)[:, None, None]
        placed = np.concatenate([own.reshape(-1, 3) @ m[:3, :3] + m[3, :3] for own, m in zip(corners, self.matrices)]).reshape(-1, 4, 3)
        moved = np.stack([self.along, self.along * 0], -1)[:, :, None, None] + self.uvs
        yield quads(placed, np.repeat(moved, self.PIECES, 2).reshape(-1, 4, 2), self.colour, self.texture, ADDED)


class Links(glows.Part):
    """l12/mobys/oscillating_target_link.c: two bundles of four strands between two posts that slide to and fro."""

    LIFE, HOT, FLOW, WANDER = 45, 22, 2.0, 0.4

    def __init__(self, ways, pairs, counts, places, colours, texture, seed=1):
        """``pairs``: per beam the rows of its post and of the other in the class's order, whose ``places`` stand still without a
        ``where``."""
        self.ways, self.pairs, self.places, self.colours, self.texture = ways, pairs, places, colours, texture
        self.random, self.left = np.random.default_rng(seed), np.array([0, 11, 23, 34])
        self.strands = [np.zeros((2, 4, count, 3)) for count in counts]             # where each point has strayed to, and its step
        for _ in range(self.LIFE + 1):
            self._tick()

    def _tick(self):
        new = self.left == 0
        for off, drift in self.strands:
            off += drift
            for strand in np.flatnonzero(new):
                count = off.shape[1]
                shake = unit(self.random.normal(size=(count, 3))) * self.random.uniform(0, self.WANDER * TICK, (count, 1))
                off[strand], drift[strand, 1:-1] = 0, (shake[:-2] + shake[1:-1] + shake[2:]) * 0.333
        self.left = np.where(new, self.LIFE, self.left - 1)

    def step(self, ticks, eye, forward):
        super().step(ticks, eye, forward)
        for _ in range(ticks):
            self._tick()

    def batches(self, _eye, _forward):
        where = self.ways.get(1259)
        places = self.places if where is None else where(int(self.clock / TICK + 1e-6))[0]
        late = self.left - self.HOT
        share = np.where(late > 0, late / (self.LIFE - self.HOT), 1 - self.left / self.HOT)
        tint = effects.tween(*self.colours, share)
        for (one, other), (off, _drift) in zip(self.pairs, self.strands):
            start, end, count = places[one], places[other], off.shape[1]
            way = end - start
            turn = math.atan2(way[1], way[0])
            ahead = np.array([math.cos(turn), math.sin(turn), 0.0])
            frame = np.array([ahead, np.cross(UP, ahead), UP])
            points = off + np.arange(count)[:, None] * (np.linalg.norm(way) / count) * np.eye(3)[0]
            scroll = self.time * TICK * self.FLOW % 1.0 + (np.arange(count - 1) + 1) * 0.25 % 1.0
            u, v = np.stack([scroll, scroll, scroll + 0.25, scroll + 0.25], 1), np.broadcast_to([0.0, 1.0, 0.0, 1.0], (count - 1, 4))
            uvs, colours = np.tile(np.stack([u, v], -1), (4, 1, 1)), np.repeat(tint, count - 1, 0)
            for root, side in ((end, np.diag([-1.0, -1.0, 1.0])), (start, np.eye(3))):          # one from each end
                placed = points @ (side @ frame) + root
                corners = np.stack([placed[:, :-1] - UP * 0.05, placed[:, :-1] + UP * 0.05, placed[:, 1:] - UP * 0.05, placed[:, 1:] + UP * 0.05], 2)
                yield quads(corners.reshape(-1, 4, 3), uvs, colours, self.texture, ADDED)


class Chain(glows.Beams):
    """l06/mobys/switchable_beam_barrier.c: ``glows.Beams`` that lie still, four above each other."""

    TURN = 0.0


class Rings(glows.Part):
    """shared/props/grindrail_barrier.c: a ring of thirty bands that turns, brighter in three places that run round, and four discs."""

    COUNT, TURN, ROUND = 30, math.radians(30.0), 1.0

    def __init__(self, things, ring, disc, colours, speeds, textures):
        self.things, self.ring, self.disc, self.colours, self.speeds, self.textures = things, ring, disc, colours, np.radians(speeds), textures

    def _placed(self, corners, thing, angles):
        turns = np.array([(angle, *thing['rotation'][1:]) for angle in angles])
        return np.concatenate([corners @ columns(dict(thing, rotation=turn))[:3, :3] + thing['position'] for turn in turns]).reshape(-1, 4, 3)

    def batches(self, _eye, _forward):
        now, step = self.time * TICK, np.arange(self.COUNT) / self.COUNT
        base, bright, disc = self.colours
        for thing in self.things:
            turn, phase, *discs = struct.unpack_from('<6f', thing['settings'], 8)
            phase = (phase + now * self.ROUND + step * 3) % 1.0
            tint = np.repeat(base[None, None], self.COUNT, 0).repeat(4, 1)
            tint[:, :2] = effects.tween(bright, base, np.where(phase > 0.5, 2 - 2 * phase, 2 * phase))[:, None]
            corners, uvs = self.ring
            yield quads(self._placed(corners * thing['scale'], thing, turn + now * self.TURN + step * math.tau), uvs, tint, self.textures[0], BLENDED)
            corners, uvs = self.disc
            yield quads(self._placed(corners, thing, np.array(discs) + now * self.speeds), uvs, disc, self.textures[1], BLENDED)


class Shocks:
    """Where shared/props/electric_water.c, class 655, has its arc at a tick: between two places that follow each other in the line of
    them nearest to the camera, others each tick. The game shows it from within ``boxes`` only, and never pauses."""

    def __init__(self, lines, boxes):
        self.lines, self.boxes = lines, boxes

    def at(self, now, eye):
        if self.boxes and not glows.inside(eye, self.boxes):
            return None
        line = min(self.lines, key=lambda line: np.linalg.norm(line[0] - eye))
        first = int(np.random.default_rng((655, max(now, 0))).integers(0, len(line) - 1))
        return line[first], line[first + 1]


def shocks(level, gameplay, placed):
    """[the ``Shocks`` of a level], made once."""
    def make():
        found = []
        for own in (thing['settings'] for thing in placed if thing['number'] == 655):
            lines = [[box[3] for box in glows.boxes(gameplay, line)] for line in struct.iter_unpack('<8i', own[0x90:0xF0])]
            if any(len(line) > 1 for line in lines):
                found.append(Shocks([line for line in lines if len(line) > 1], glows.boxes(gameplay, struct.unpack_from('<i', own, 0x124))))
        return found
    return spawned.shared(level, 'shocks', make)


class Arcs(glows.Part):
    """shared/props/electric_water.c and draw_beam_and_arc_two_pass_quads: an arc of two bands of 20 points that winds from one place
    to another, with two short arcs at each of its ends."""

    POINTS, LEAN, STRAY = 20, math.radians(10.0), 0.15
    LIVES, PEAKS = (8, 4, 8, 4), (4, 2, 4, 2)          # how many ticks a short arc lives, and how many are left when it is brightest
    WIDE, WHITE, RED = 0.05, 0x7F7F7F, 0x7F2020

    def __init__(self, shocks, textures):
        self.shocks, self.textures = shocks, textures

    def points(self, now, start, end):
        """(the first band's points, the second's)."""
        random, count = np.random.default_rng((1, now)), self.POINTS
        size = np.linalg.norm(end - start) * 0.05
        step = turned(unit(end - start), np.cross(end - start, UP), self.LEAN) * size
        spots, sides = [start], np.zeros((count + 2, 3))
        second = [start]
        for i in range(1, count):
            yaw, pitch = random.uniform(-math.pi, math.pi, 2)
            stray = np.array([math.cos(yaw) * math.cos(pitch), math.sin(yaw) * math.cos(pitch), math.sin(pitch) * 0.5]) * size
            step = unit(step + (stray - step) * self.STRAY) * size
            wave = 0.03 * math.sin(now * 0.34906584 + i * 0.017453292) + either(random, 0, 0.1)
            spot = spots[-1] + step + wave * UP
            left = end - spot
            far = np.linalg.norm(left)
            if far:
                share = 0.5 if i >= 16 else 0.1
                size = far if i == 19 else far / (19 - i) if i >= 16 else size
                step = step + (left / far * size - step) * share
            if i < 10:
                phase, ahead = i * 0.9948376 - now * 0.80285144, spot - spots[-1]
                turn = math.atan2(ahead[1], ahead[0]) + math.pi / 2
                swing = 0.5 * math.cos(phase)
                rise = 0.8 * math.sin(now * 0.05235988 + i * 0.20943952) * math.sin(phase) + either(random, 0, 0.1)
                sides[i] = math.cos(turn) * swing, math.sin(turn) * swing, rise
            spots.append(spot)
            second.append(spot + (sides[i] if i < 10 else sides[21 - i] if i > 11 else 0))
        return np.array(spots), np.array(second)

    def short(self, k, now, eye):
        """(the five points from its root on, how bright it is) of a short arc."""
        life = self.LIVES[k]
        born, age = now - now % life, now % life
        found = self.shocks.at(born, eye)
        if found is None or not age:
            return None, 0
        random = np.random.default_rng((2 + k, born))
        ahead = turned(unit(found[1] - found[0]), np.cross(found[1] - found[0], UP), self.LEAN)
        across, bend = unit(np.cross(ahead, UP)), either(random, math.radians(30), math.radians(60))
        step = turned(turned(ahead * (0.4 if k < 2 else 0.5), across, random.uniform(-math.radians(60), math.radians(10))), UP, bend)
        root = found[0 if k < 2 else 1]
        steps, spot, side = [step], root + step, 1.0
        for _ in range(3):
            step = turned(step, spot - eye, random.uniform(math.radians(10), math.radians(55)) * side)
            spot, side = spot + step, -side
            steps.append(step)
        steps = np.array(steps) + either(random, 0, 0.1, (life, 4, 3))[:age].sum(0)
        return np.concatenate([np.zeros((1, 3)), np.cumsum(steps, 0)]), int((1 - abs(self.PEAKS[k] - (life - age)) / 15) * 32)

    def bands(self, points, eye, first, second, wide, longer, moved):
        """The two passes over a line of points: a thin white one, and a wide red one whose pieces reach over their ends. ``moved``: how far
        the white one's texture has run."""
        count = len(points)
        sides = unit(np.cross(np.diff(points, axis=0), points[:-1] - eye)) * self.WIDE
        ends = np.stack([points[:-1] + sides, points[:-1] - sides], 1)
        def tints(colour, alpha, pieces):
            tint = np.repeat(rgba(colour | alpha << 24)[None, None], pieces, 0).repeat(4, 1)
            tint[0, :2, 3] = tint[-1, 2:, 3] = 0
            return tint
        yield quads(np.concatenate([ends[:-1], ends[1:]], 1), SPRITE_UVS - (moved, 0), tints(self.WHITE, first, count - 2), self.textures[0], ADDED)
        starts, stops = points[:-1] - eye, points[1:] - eye
        one, two = (np.linalg.norm(v, axis=1, keepdims=True) for v in (starts, stops))
        most = np.maximum(one, two)
        starts, stops = starts * (most / np.maximum(one, 1e-6)), stops * (most / np.maximum(two, 1e-6))
        way = stops - starts
        starts, stops = starts - way * longer, stops + way * longer
        side = unit(np.cross(-starts, way)) * wide
        yield quads(np.stack([starts + side, starts - side, stops + side, stops - side], 1) + eye, SPRITE_UVS, tints(self.RED, second, count - 1),
                    self.textures[1], ADDED)

    def batches(self, eye, _forward):
        now = round(self.clock / TICK)
        found = self.shocks.at(now, eye)
        if found is None:
            return
        moved, (first, second) = now * 0.3 % 8.0, self.points(now, *found)
        yield from self.bands(first, eye, 0x80, 0x40, 0.4, 0.9, moved)
        yield from self.bands(second, eye, 0x10, 0x20, 0.3, 0.1, moved)
        for k in range(4):
            points, bright = self.short(k, now, eye)
            if bright > 0:
                yield from self.bands(points + found[0 if k < 2 else 1], eye, bright, bright, 0.3, 0.2, moved)
        size = 0.1 + either(np.random.default_rng((9, now)), 0, 0.025)
        yield sprites(found[0][None], eye, size, rgba(0x307F7F7F), self.textures[2], 0.3)


class Fans(glows.Part):
    """l17/mobys/fleet_rotating_radial_effect.c: three blades of light that turn under water, in two layers that run apart. In the game
    they are there while Ratchet swims; here while the camera is in ``boxes``, where the water is."""

    RATE, EDGES = 0.125, np.array([0.0, -1.0, 1.0, 0.0])

    def __init__(self, things, speeds, boxes, shape, uvs, runs, colour, texture):
        self.things, self.speeds, self.boxes, self.uvs, self.runs, self.colour, self.texture = things, speeds, boxes, uvs, runs, colour, texture
        self.radius, spread, base = shape
        self.blades = np.array([[self.spot(base + blade * 120 + edge * spread, self.radius if k else 0.0) for k, edge in enumerate(self.EDGES)]
                                for blade in range(3)])

    @staticmethod
    def spot(degrees, radius):
        return np.array([0.0, math.cos(math.radians(degrees)), math.sin(math.radians(degrees))]) * radius

    def matrix(self, k, ticks):
        turn = self.things[k]['rotation']
        return columns(dict(self.things[k], rotation=(turn[0] + math.radians(self.speeds[k]) * ticks * TICK, *turn[1:])))

    def near(self, eye):
        return glows.inside(eye, self.boxes)

    def batches(self, eye, _forward):
        if not self.near(eye):
            return
        run, now = self.time * self.RATE * TICK % 1.0, self.clock / TICK
        placed = np.concatenate([self.blades @ m[:3, :3] + m[3, :3] for m in (self.matrix(k, now) for k in range(len(self.things)))])
        for across, along in self.runs:
            yield quads(placed, self.uvs + (run * across, run * along), self.colour, self.texture, ADDED)


# -- what they are made of, read from the disc -----------------------------------------------------------------------------------

# {level: (the function that draws them, half a glow's width, its alpha)}
ORBS = {0: (0x2DF3D8, 1.0, 0x20), 2: (0x2EAAD8, 1.2, 0x38), 5: (0x3199C8, 1.2, 0x38), 18: (0x2EC9E0, 1.0, 0x20)}


def orbs(r):
    """Class 1060; those without a group have no glow."""
    things = [thing for thing in r.objects(1060) if thing['group'] >= 0]
    if not things or r.number not in ORBS:
        return {}
    function, size, alpha = ORBS[r.number]
    return {function: [Orbs(np.array([thing['position'] for thing in things]),
                            np.radians([struct.unpack_from('<f', thing['settings'])[0] for thing in things]),
                            size, alpha, (rgba(0x404070), rgba(0x202020)), r.picture(0xB))]}


# {level: ((the class, the function, where its two colours are), ...)}, and {class: (its first point, how many, half a glow's width,
# how much nearer it is drawn)}.
FLASHERS = {2: ((1212, 0x2EC308, 0x161F74), (1213, 0x2ECC68, 0x161FC8)), 9: ((1212, 0x305C10, 0x161CE0), (1213, 0x306570, 0x161D34))}
FORMS = {1212: (3, 3, 0.9, 0.45), 1213: (2, 6, 1.2, 0.57)}            # Orxon's 1973 have no group, and so no lights


def flashers(r):
    found = {}
    for number, function, at in FLASHERS.get(r.number, ()):
        things, (first, count, size, nearer) = r.objects(number), FORMS[number]          # all of them have a group
        if things:
            points = particles.Reader(r.level).joints(number, first + count)[first:]
            found[function] = [Flashers(spawned.shared(r.level, 'ways', dict), number, len(things), points, size, nearer,
                                        [rgba(c) for c in r.words(at, 'I')] + [rgba(c) for c in r.words(at + 4, 'I')], r.picture(0xB))]
    return found


def gates(r):
    """Class 838."""
    things = r.objects(838) if r.number == 5 else []
    if not things:
        return {}
    outer, faint, inner, dim = (rgba(c) for c in r.words(0x161D3C, '4I'))
    return {0x30DE90: [Gates([columns(thing) for thing in things], r.vectors(0x20B7A0, 4), r.vectors(0x20B760, 4), r.places(0x20B740, 4),
                             ((inner, dim), (outer, faint)), r.picture(0x13))]}


def fences(r):
    """Class 1345."""
    things = r.objects(1345) if r.number == 12 else []
    if not things:
        return {}
    return {0x308350: [Fences([columns(thing) for thing in things], r.vectors(0x1FB730, 4), r.places(0x1FB6D0, 4), rgba(r.words(0x161F90, 'I')[0]),
                              r.picture(0xE))]}


def links(r):
    """Class 1259. A post whose settings say so has no beam: the other of its pair has."""
    things = r.objects(1259) if r.number == 12 else []
    rows = {id(thing): row for row, thing in enumerate(things)}
    pairs, counts = [], []
    for thing in things:
        target, shown, count = (struct.unpack_from('<i', thing['settings'], at)[0] for at in (0x2314, 0x2320, 0x232C))
        if shown and target >= 0 and id(r.placed[target]) in rows:
            pairs.append((rows[id(thing)], rows[id(r.placed[target])]))
            counts.append(count)
    if not pairs:
        return {}
    return {0x3028C8: [Links(spawned.shared(r.level, 'ways', dict), pairs, counts, np.array([thing['position'] for thing in things]),
                             [rgba(c) for c in r.words(0x161DEC, '2I')], r.picture(0xE))]}


def chain(r):
    """Class 1123: those that wait for another barrier to open are left out."""
    things = [thing for thing in r.objects(1123) if struct.unpack_from('<i', thing['settings'], 0xF10)[0] == -1] if r.number == 6 else []
    if not things:
        return {}
    scale, = r.words(0x162208, 'f')
    lifts = (np.arange(4) * 1.7 + 0.6)[:, None] * UP / scale
    beams = Chain(things, lifts, r.vectors(0x1FE890, 4), scale, r.words(0x162204, 'f')[0], [rgba(c) for c in r.words(0x1621E0, '2I')],
                  r.picture(0xE), ADDED)
    beams.bars = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]]) @ beams.bars               # these lie along x
    return {0x305170: [beams]}


# {level: (the class, the function, where the colours are, the speeds, the ring's uvs)}
RINGS = {16: (1443, 0x2E58D8, 0x161E18, 0x161E08, 0x1D9780), 18: (1890, 0x2FB018, 0x1625A0, 0x162590, 0x1EFC10)}


def rings(r):
    number, function, colours, speeds, at = RINGS.get(r.number, (None,) * 5)
    things = r.objects(number) if number else []
    if not things:
        return {}
    bright, base, disc = (rgba(c) for c in r.words(colours, '3I'))
    return {function: [Rings(things, (r.vectors(at + 0x40, 4), r.places(at, 4)), (r.vectors(at + 0x80, 4), r.places(at + 0x20, 4)),
                             (base, bright, disc), r.words(speeds, '4f'), [r.picture(n) for n in (0x10, 0x14)])]}


ARCS = {15: 0x2D8710, 17: 0x2D6D88}


def arcs(r):
    """Class 655."""
    found = shocks(r.level, r.gameplay, r.placed) if r.number in ARCS else []
    return {ARCS[r.number]: [Arcs(own, [r.picture(n) for n in (0xE, 0x10, 0xB)]) for own in found]} if found else {}


# Where each level's program draws the glass of Ratchet's ship and of its likes.
CANOPIES = {0: 0x2935B8, 1: 0x2A70A8, 2: 0x292D28, 3: 0x27FF00, 4: 0x2844B0, 5: 0x2BBD08, 6: 0x2A06B0, 7: 0x2BA260, 8: 0x29B940, 9: 0x2AFF08,
            10: 0x2840B8, 11: 0x2B64B0, 12: 0x2A9E40, 13: 0x29D9C8, 14: 0x299960, 15: 0x281500, 16: 0x28C490, 17: 0x28B818, 18: 0x293160}


def glass(r):
    """The glass over the cockpits. The executable keeps the meshes of four: of Veldin's ship, class 530, and of Ratchet's three
    that follow it. l07/mobys/purple_ship.c, class 529, has the last one's too: three ships in Umbris."""
    if r.number not in CANOPIES:
        return {}
    word = lambda at, kind: r.words(at + kind * 4, 'I')[0]
    ships = [(3, thing, None) for thing in r.objects(529)] if r.number == 7 else []
    if r.only is None or r.only(-1):
        blobs = spawned.shared(r.level, 'own ships', lambda: {number: blob for number, blob, _pictures in own_ships(r.level.disc)})
        ships += [(group.number - 530, dict(number=group.number, **group.stands), blobs[group.number]) for group in spawned.ship(r)]
    parts = []
    for kind, thing, blob in ships:
        count, faces = word(0x1605F0, kind), word(0x160600, kind)
        mesh = (r.vectors(word(0x160620, kind), count), r.vectors(word(0x160610, kind), count), r.pairs(word(0x160630, kind), faces), None, None, None)
        parts.append(glows.Glass(mesh, [spawned.Joints(r, [thing], 0, blob).frames(0.0)[0]], r.picture(0x15), BLENDED, rgba(word(0x1605E0, kind))))
    return {CANOPIES[r.number]: parts} if parts else {}


def fans(level, r=None):
    """The ``Fans`` of a level, class 669, made once."""
    def make():
        reader = r or glows.Reader(level, None)
        things, water = reader.objects(669), reader.objects(655)
        if level.number != 17 or not things or not water:
            return None
        words, turn = reader.words, reader.words(0x161B78, 'f')[0]
        shape = (words(0x161B84, 'f')[0], words(0x161B80, 'f')[0], words(0x161B7C, 'f')[0])
        (one, two), (three, four) = words(0x161BC8, '2f'), words(0x161BC0, '2f')
        return Fans(things, [struct.unpack_from('<f', thing['settings'])[0] * turn for thing in things],
                    reader.boxes(struct.unpack_from('<12i', water[0]['settings'], 0x20)), shape, reader.places(0x1D3F70, 4),
                    ((one, three), (two, four)), rgba(words(0x161BB8, 'I')[0]), r and r.picture(0x28))
    return spawned.shared(level, 'fans', make)


def swept(r):
    found = fans(r.level, r) if r.number == 17 else None
    if found is None:
        return {}
    found.texture = r.picture(0x28)                                  # of whoever draws them
    return {0x2D7CF0: [found]}


def scanners(r):
    """Class 8, but for the one that only draws the lights of its group."""
    if r.number != 14:
        return {}
    from nwo.games.ps2 import ambient
    room, things = ambient.Room(r.level), {id(thing) for thing in r.objects(8)}
    rows = [i for i, thing in enumerate(r.placed) if id(thing) in things]
    for i in rows:
        room.movement(i)
    found = [(r.placed[i], room.found[i]) for i in rows if hasattr(room.found.get(i), 'aims')]
    if not found:
        return {}
    count, (size, ahead, apart), sizes = r.words(0x161418, 'i')[0], r.words(0x161474, '3f'), [struct.unpack_from('<2f', thing['settings'], 0x214) for thing, _way in found]
    part = Scanners([way for _thing, way in found], particles.Reader(r.level).joints(8, 2), r.vectors(0x1D7A60, count, 3),
                    r.array(0x1D80C8, 'u1', count * 4).reshape(-1, 4), r.array(0x1D8210, '<i4', count), r.places(0x1D7E38, count),
                    (size, ahead, apart), sizes, rgba(r.words(0x161480, 'I')[0]), (r.picture(0x16), r.picture(0xB)))
    part.owners = (8,)
    return {0x2AEE28: [part], 0x2AE260: []}


class Antennas(glows.Part):
    """shared/enemies/sentrybot.c, class 44: the glow at the ends of a Sentry-bot's three antennas, in the colour that pulses while
    nothing alarms it."""

    owners, PULSE, SIZE, AHEAD = (44,), 170, 0.2, 0.08

    def __init__(self, level, rows, texture):
        self.level, self.rows, self.texture, self.points = level, rows, texture, None

    def batches(self, eye, _forward):
        if self.points is None:
            self.points = spawned.Moving(self.level, 44, self.rows, (4, 5, 6))
        places = self.points(self.clock).reshape(-1, 3)
        places = places[np.isfinite(places).all(1)]
        yield glows.sprites(places, eye, self.SIZE, pulsing(self.clock), self.texture, self.AHEAD)


# draw_sentrybot_effect_quads of the levels with Sentry-bots.
ANTENNAS = {15: 0x29ABA8, 17: 0x2A2AA8}


def antennas(r):
    rows = [i for i, thing in enumerate(r.placed) if thing['number'] == 44 and (r.only is None or r.only(i))]
    return {ANTENNAS[r.number]: [Antennas(r.level, rows, r.picture(0xB))]} if rows and r.number in ANTENNAS else {}


class Halos(glows.Part):
    """Glows at points of robots, as they move. ``spots``: (size, how much nearer to the camera, what gives its colour at a time) for each
    point of ``points``, a ``spawned.Moving`` that ``make`` gives; ``below``: how far under them they are; ``ground``: (size, how much
    nearer at the most, how far from the camera at the least, colour) of a flat one at the robots' feet, or None."""

    def __init__(self, number, make, spots, texture, below=0.0, ground=None):
        self.owners, self.make, self.points = (number,), make, None
        self.spots, self.texture, self.below, self.ground = spots, texture, np.array((0, 0, below)), ground

    def batches(self, eye, _forward):
        if self.points is None:
            self.points = self.make()
        found = self.points(self.clock) - self.below
        there = np.isfinite(found).all((1, 2))
        for k, (size, nearer, colour) in enumerate(self.spots):
            yield sprites(found[there, k], eye, size, colour(self.clock), self.texture, nearer)
        if self.ground and there.any():
            size, most, least, colour = self.ground
            feet = self.points.where(self.clock / TICK)[0][there] + (0, 0, 0.01)
            towards = eye - feet
            feet = feet + unit(towards) * np.clip(np.linalg.norm(towards, axis=1) - least, 0, most)[:, None]
            flat = np.array([(-1, 1, 0), (-1, -1, 0), (1, 1, 0), (1, -1, 0)]) * size
            yield quads(feet[:, None] + flat, SPRITE_UVS, colour, self.texture, ADDED, (0, 0), effects.NO_DEPTH)


def robots(level, number, only, points, offsets=None):
    """(the rows of a class's shown objects, what makes their ``spawned.Moving``)"""
    rows = [i for i, thing in enumerate(liquids.objects(level.gameplay())) if thing['number'] == number and (only is None or only(i))]
    return rows, lambda: spawned.Moving(level, number, rows, points, offsets=offsets)


# l00/mobys/veldin_robot_enemy.c, the Electroid: the class, the point its ball of light is at, and how far below that.
ELECTROID = 1440, 1, 0.333


def electroids(r):
    """draw_veldin_robot_effect_quad; the sparks in it are ``particles.Sparkling``."""
    number, point, below = ELECTROID
    rows, make = robots(r.level, number, r.only, (point,)) if r.number == 0 else ((), None)
    return {0x2E1C78: [Halos(number, make, [(0.2, 0.0, steady(0x80FFFFFF))], r.picture(0xB), below)]} if rows else {}


def steady(word):
    colour = rgba(word)
    return lambda _clock: colour


# shared/enemies/plasmabot.c: the class, and per level draw_plasmabot_effect_quads, draw_plasmabot_glow_quad and where their numbers are.
PLASMABOT, PLASMABOTS = 28, {14: (0x2B2928, 0x2B3A20, 0x1614A8), 15: (0x296710, 0x297808, 0x161388)}


def plasmabots(r):
    """The ball of light at its foot, the lamps on its antenna and its chest, its two eyes, and the light on the ground."""
    if r.number not in PLASMABOTS:
        return {}
    function, below, at = PLASMABOTS[r.number]
    chest, ahead, x, y, z, nearer, size = r.words(at, '7f')
    flat, most, least = r.words(at + 0x50, '3f')
    rows, make = robots(r.level, PLASMABOT, r.only, (1, 6, 7, 2, 2), [(0, 0, 0), (0, 0, 0), (chest, 0, 0), (x, y, z), (x, -y, z)])
    if not rows:
        return {}
    eyes = (size, nearer, steady(0x40FF2020))
    spots = [(0.4, 0.5, steady(0x80FFFFFF)), (0.2, 0.0, steady(0x202020FF)), (0.2, ahead, steady(0x4020FF20)), eyes, eyes]
    return {function: [Halos(PLASMABOT, make, spots, r.picture(0xB), ground=(flat, most, least, rgba(r.words(at + 0x5C, 'I')[0])))], below: []}


def pulsing(clock):
    """The colour of the lamps of Sentry-bots and Robomutts that nothing alarms."""
    pulse = math.sin(clock / TICK % Antennas.PULSE / Antennas.PULSE * 2 * math.pi - math.pi)
    return np.array([50 + 20 * pulse, 180 + 70 * pulse, 20 + 10 * pulse, 0x30], np.uint8)


ROBOMUTT = 1382


def robomutts(r):
    """l17/mobys/robot_dog.c: draw_three_moby_effect_quads."""
    rows, make = robots(r.level, ROBOMUTT, r.only, (1, 2, 3)) if r.number == 17 else ((), None)
    return {0x2F0448: [Halos(ROBOMUTT, make, [(0.2, 0.08, pulsing)] * 3, r.picture(0xB))]} if rows else {}


MAKERS = (antennas, electroids, plasmabots, robomutts, orbs, flashers, gates, fences, links, chain, rings, arcs, glass, swept, scanners)
