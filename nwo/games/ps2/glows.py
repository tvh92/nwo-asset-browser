"""What the objects of Ratchet & Clank's levels draw besides their models: glows, beams, sparks, ripples, reflections and belts,
made as the level is shown, without running the game.

Written by hand from Lombyte's decompilation of this very disc (https://github.com/lombyte-project/Lombyte, GPL-3.0); the
comments name its files, from ``src/overlays/``. In the game an object's update sets how it moves and asks for a function that
draws it; here a class does both, and the functions at the end read what it needs from the disc: the tables in the level's
program (``liquids.Program``, so for one build only) and the objects its gameplay file places. Nothing loops: all of it goes on
with the viewer's clock.

A part gives batches: (positions of triangles, uvs, colours, texture key, blend, clamp, keep) in the games' axes (Z up), as the
runs of ``live_effects`` have them. What the game does as Ratchet comes near happens here as the camera does.
"""
from __future__ import annotations

import math
import struct

import numpy as np

from nwo.games.ps2 import effects, liquids, spawned, world

TICK = effects.TICK
KEEP = 0x60                                      # the alpha from which these are written to the depth buffer
ADDED, BLENDED = 0x8048, 0x8044                  # ALPHA: the source times its alpha added to, or blended with, the picture
CORNERS = np.array([0, 1, 2, 1, 3, 2])           # the triangles of a quad, whose corners go like a strip's


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def rgba(value):
    """The bytes of a colour the game writes as one number."""
    return np.array([value >> shift & 0xFF for shift in (0, 8, 16, 24)], np.uint8)


def quads(corners, uvs, colours, texture, blend, clamp=(0, 0), keep=KEEP):
    """The batch of quads: corners (n, 4, 3); uvs (4, 2) or (n, 4, 2); colours (4,), (n, 4) one a quad, or (n, 4, 4)."""
    count = len(corners)
    colours = np.asarray(colours)
    if colours.ndim == 2:
        colours = colours[:, None]
    return (corners[:, CORNERS].reshape(-1, 3), np.broadcast_to(uvs, (count, 4, 2))[:, CORNERS].reshape(-1, 2),
            np.broadcast_to(colours, (count, 4, 4))[:, CORNERS].reshape(-1, 4), texture, blend, clamp, keep)


FACING = np.array([(-1.0, 1.0), (-1.0, -1.0), (1.0, 1.0), (1.0, -1.0)])      # a sprite's corners across and up, and their uvs
SPRITE_UVS = np.array([(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)])
UP = np.array([0.0, 0.0, 1.0])


def facing(places, eye):
    """The axes (toward the camera, across, up), each (n, 3), of flat things at ``places`` that turn to the camera."""
    ahead = unit(eye - places)
    across = unit(np.cross(ahead, UP))
    return ahead, across, np.cross(across, ahead)


def sprites(places, eye, sizes, colours, texture, offset=0.0):
    """The batch of glows that face the camera: shared/rendering/effects/draw_textured_effect_strip.c. ``offset``: how much nearer to
    it they are drawn."""
    ahead, across, up = facing(places, eye)
    sizes = np.broadcast_to(sizes, len(places))[:, None, None]
    corners = (places + ahead * offset)[:, None] + sizes * (across[:, None] * FACING[:, :1] + up[:, None] * FACING[:, 1:])
    return quads(corners, SPRITE_UVS, colours, texture, ADDED, (1, 1))


def between(starts, ends, eye, wide, end_wide):
    """The corners (n, 4, 3) of quads from ``starts`` to ``ends`` that turn their flat side to the camera, half ``wide`` and
    ``end_wide`` across."""
    way = starts - ends
    one, two = unit(np.cross(starts - eye, way)) * wide, unit(np.cross(ends - eye, way)) * end_wide
    return np.stack([starts - one, starts + one, ends - two, ends + two], 1)


def inside(eye, boxes):
    """Whether ``eye`` is in one of ``boxes``: (4, 3) matrices of a cube from -1 to 1."""
    return any(np.abs(np.linalg.solve(np.transpose(box[:3]), eye - box[3])).max() <= 1 for box in boxes)


def sphere_map(towards, normals):
    """Texture places (n, 2), 0 to 1, of what (n, 3) directions see in a surface with these normals."""
    seen = unit(towards - 2 * (towards * normals).sum(-1, keepdims=True) * normals)
    seen[:, 2] += 1
    return seen[:, :2] / np.maximum(2 * np.linalg.norm(seen, axis=-1, keepdims=True), 1e-9) + 0.5


class Glows:
    """All parts of a level as one effect of ``effects``' kind."""

    level_time = None             # the viewer's level time in seconds, which the placed characters move by
    hidden = frozenset()          # classes whose own effects are not drawn, for leaving characters and crates out

    def __init__(self, parts):
        self.parts = parts

    def step(self, ticks, eye, forward):
        for part in self.parts:
            part.step(ticks, eye, forward)

    def frame(self, eye, forward):
        eye, forward = np.asarray(eye, np.float64), np.asarray(forward, np.float64)
        shown = [part for part in self.parts if not self.hidden.intersection(part.owners)]
        for part in shown:
            part.clock = part.time * TICK if self.level_time is None else self.level_time
        found = [batch for part in shown for batch in part.batches(eye, forward) if len(batch[0])]
        if not found:
            return effects.surface(np.zeros((0, 3)), np.zeros((0, 2)), np.zeros((0, 4), np.uint8), [])
        runs, first = [], 0
        for batch in found:
            state, count = batch[3:], len(batch[0])
            if runs and runs[-1][:4] == state:
                runs[-1] = (*state, runs[-1][4], runs[-1][5] + count)
            else:
                runs.append((*state, first, count))
            first += count
        return effects.surface(*(np.concatenate([batch[k] for batch in found]) for k in range(3)), runs)


class Part:
    time, clock, owners = 0, 0.0, ()     # ``owners``: the classes of the characters or crates it belongs to

    def step(self, ticks, _eye, _forward):
        self.time += ticks


# -- meshes ------------------------------------------------------------------------------------------------

class Mesh(Part):
    """Quads that stand still. ``layers``: [(texture, blend, colour, what of the camera's yaw and pitch is added to the uvs)];
    ``faces``: (centres, normals) of quads that show one side, or None; ``boxes``: it is drawn only from inside one, or None;
    ``drift``: what a second adds to u."""

    def __init__(self, corners, uvs, layers, faces=None, boxes=None, drift=0.0):
        self.corners, self.uvs, self.layers, self.faces, self.boxes, self.drift = corners, uvs, layers, faces, boxes, drift

    def batches(self, eye, forward):
        if self.boxes is not None and not inside(eye, self.boxes):
            return
        corners, uvs = self.corners, self.uvs
        if self.faces is not None:
            centres, normals = self.faces
            shown = ((centres - eye) * normals).sum(1) <= 0
            corners, uvs = corners[shown], uvs[shown]
        look = np.array([math.atan2(forward[1], forward[0]), math.asin(max(-1.0, min(1.0, -forward[2])))])
        for texture, blend, colour, follows in self.layers:
            yield quads(corners, uvs + look * follows + (self.time * TICK * self.drift % 1.0, 0), colour, texture, blend)


class Mirrors(Part):
    """Strips that show a picture of their surroundings, as seen in them. ``repeats``: how often the picture goes round; ``away``:
    the game looks from the surface instead of at it; ``drift``: what a second adds to u and v."""

    def __init__(self, vertices, normals, colours, counts, texture, blend, repeats, away=False, drift=0.0):
        self.order = effects.strips(counts)
        self.vertices, self.normals, self.away = np.asarray(vertices, np.float64), unit(np.asarray(normals, np.float64)), away
        self.colours, self.state, self.repeats, self.drift = colours[self.order], (texture, blend, (0, 0), KEEP), repeats, drift
        self.positions = self.vertices[self.order]

    def batches(self, eye, _forward):
        towards = unit(self.vertices - eye) * (-1 if self.away else 1)
        uvs = sphere_map(towards, self.normals) * self.repeats + self.time * TICK * self.drift % 1.0
        yield (self.positions, uvs[self.order], self.colours, *self.state)


class Glass(Part):
    """Quads that show their surroundings while the camera is near: shared/enemies/gadgebot_spawn_container.c and
    shared/vehicles/veldin_ship.c. ``mesh``: vertices and normals, the quads' (vertex, uv) numbers, the uvs of one seen from afar and
    the quads' centres and normals, the last two None for one that is drawn whole. ``columns``: the matrices it is drawn with."""

    NEAR = 16.0

    def __init__(self, mesh, columns, texture, blend, colour):
        self.mesh, self.columns, self.state, self.colour = mesh, columns, (texture, blend), colour

    def batches(self, eye, _forward):
        vertices, normals, faces, uvs, centres, facings = self.mesh
        for matrix in self.columns:
            turn, place = matrix[:3, :3], matrix[3, :3]
            placed, corners = vertices @ turn + place, faces
            if centres is not None:
                corners = faces[((centres @ turn + place - eye) * (facings @ turn)).sum(1) <= 0]
            if uvs is None or (np.abs(place - eye)[:2] < self.NEAR).all():
                # The game leaves the normals a tenth long, so the picture hardly depends on them.
                around, short = unit(placed - eye), unit(normals @ turn) * 0.1
                seen = unit(around - 2 * (around * short).sum(-1, keepdims=True) * short)
                high = np.sqrt(np.maximum(2 * (seen[:, 2:] + 1), 1e-9))
                places = (seen[:, :2] / (2 * high) + 0.5)[corners[..., 0]]
            else:
                places = uvs[corners[..., 1]]
            yield quads(placed[corners[..., 0]], places, self.colour, *self.state)


class Ripples(Part):
    """l15 and l17/mobys/radial_ripple_mesh.c: strips around a middle that rise and sink with their distance from it, drawn twice
    with a texture that goes two ways."""

    WAVE = 8.0

    def __init__(self, place, vertices, scale, uvs, counts, colour, texture, blend, height, period, rate, ways):
        self.vertices, self.uvs, self.order = np.array(vertices, np.float64), uvs, effects.strips(counts)
        self.around = np.linalg.norm(self.vertices[:, :2], axis=1) % self.WAVE / self.WAVE * 2 * math.pi
        self.vertices *= scale
        self.place, self.height, self.period, self.rate, self.ways = np.asarray(place, np.float64), height, period, rate, ways
        self.colours = np.broadcast_to(colour, (len(self.order), 4))
        self.state = texture, blend, (0, 0), KEEP

    def batches(self, _eye, _forward):
        seconds = self.time * TICK
        positions = self.vertices + self.place
        positions[:, 2] += self.height * np.sin(self.around + 2 * math.pi * seconds / self.period)
        for way in self.ways:
            yield (positions[self.order], self.uvs[self.order] + np.fmod(seconds * self.rate * way, 1.0), self.colours, *self.state)


class Field(Part):
    """l18/mobys/trespasser_barrier.c: a fence of four quads that spread and fade in turn, in three layers."""

    STEP, RATE = 0.25, 2.0

    def __init__(self, columns, corners, uvs, colours, layer, spread, texture, blend):
        self.columns, self.corners, self.uvs, self.colours = columns, corners, uvs, colours
        self.layer, self.spread, self.state = layer, spread, (texture, blend)

    def batches(self, _eye, _forward):
        turns = np.arange(4) * self.STEP
        phase = (turns + self.time * TICK * self.RATE) % 1.0
        corners = np.repeat(self.corners[None], 4, 0)
        corners[..., 2] += np.outer(phase, (-1, 1, -1, 1)) * self.spread
        uvs = self.uvs + np.stack([turns, turns * 0], -1)[:, None]
        colours = effects.tween(*self.colours, phase)
        for matrix in self.columns:
            placed = corners @ matrix[:3, :3] + matrix[3, :3]
            for k in range(1, 4):
                yield quads(placed + (0, 0, self.layer * k), uvs, colours, *self.state)


class Beams(Part):
    """l06/mobys/beam_barrier.c and draw_beam_barrier_segment.c: gates of nine turning bars, each of four strands that wander off
    their line and start over. The game keeps one set of strands for all gates."""

    TURN, FLOW, WANDER, POINTS = math.radians(5.0), 2.0, 0.4, 30
    LIFE, HOT = 45, 22          # ticks a strand lives, and how many of them it takes to change colour

    def __init__(self, things, offsets, turns, scale, length, colours, texture, blend, seed=1):
        self.random = np.random.default_rng(seed)
        self.things, self.offsets, self.scale, self.length, self.colours, self.state = things, offsets, scale, length, colours, (texture, blend)
        self.bars = world.euler_columns(np.zeros((len(turns), 3)), turns, np.ones(len(turns)))[:, :3, :3]
        self.points, self.drift = np.zeros((4, self.POINTS, 3)), np.zeros((4, self.POINTS, 3))
        self.points[..., 1] = np.arange(self.POINTS) * (length / self.POINTS) - length / 2
        self.left = np.array([0, 11, 23, 34])
        for _ in range(self.LIFE + 1):
            self._tick()

    def _tick(self):
        for strand in range(4):
            if self.left[strand] == 0:
                self.points[strand][:, ::2] = 0
                shake = unit(self.random.normal(size=(self.POINTS, 3))) * self.random.uniform(0, self.WANDER * TICK, (self.POINTS, 1))
                self.drift[strand, 1:-1] = (shake[:-2] + shake[1:-1] + shake[2:]) * 0.333
                self.points[strand][:, 1] = np.arange(self.POINTS) * (self.length / self.POINTS) - self.length / 2
                self.left[strand] = self.LIFE
            else:
                self.points[strand] += self.drift[strand]
                self.left[strand] -= 1

    def step(self, ticks, eye, forward):
        super().step(ticks, eye, forward)
        for _ in range(ticks):
            self._tick()

    def batches(self, _eye, _forward):
        half = self.points + np.array([(0, 0, -0.05), (0, 0, 0.05)])[:, None, None]             # (2, 4, points, 3)
        corners = np.stack([half[0][:, :-1], half[1][:, :-1], half[0][:, 1:], half[1][:, 1:]], 2)[::-1]
        along = (self.time * TICK * self.FLOW % 1.0) + (np.arange(self.POINTS) + 1) * 0.25
        low, high = np.stack([along, along * 0], -1), np.stack([along, along * 0 + 1], -1)
        uvs = np.stack([low[:-1], high[:-1], low[1:], high[1:]], 1)
        late = self.left - self.HOT
        share = np.where(late > 0, late / (self.LIFE - self.HOT), 1 - self.left / self.HOT)
        colours = np.repeat(effects.tween(*self.colours, share)[::-1], self.POINTS - 1, 0)
        for thing in self.things:
            turn = (thing['rotation'][0] + self.time * TICK * self.TURN, *thing['rotation'][1:])
            matrix = columns(dict(thing, rotation=turn), self.scale)[:3, :3]
            bars = self.bars @ matrix
            placed = (corners.reshape(-1, 3) @ bars + (self.offsets @ matrix + thing['position'])[:, None]).reshape(-1, 4, 3)
            yield quads(placed, np.tile(uvs, (4 * len(bars), 1, 1)), np.tile(colours, (len(bars), 1)), *self.state)


class Strikes:
    """When and where shared/props/electric_beam.c, class 1224, has its beams strike: for a time one after another, then none for a
    time. Each strike comes from the beam's number and the time alone, so that the beam drawn here and the sparks of
    ``particles.Beams`` are of the same one. ``things``: a beam's settings each; ``boxes``: along whose second axis they go."""

    POINTS, STILL, MOVING, TURNS = 32, (3, 28), 23, 15        # points; the first and last that stray; those that move; ticks of the second colour

    def __init__(self, things, boxes, numbers):
        self.boxes = np.stack([boxes[struct.unpack_from('<i', own)[0]] for own in things])
        self.on, self.off, self.first = np.array([struct.unpack_from('<2h4xi', own, 4) for own in things], int).T
        self.low, self.high, self.stray, self.speed = numbers
        self.lengths = np.linalg.norm(self.boxes[:, :3], axis=2)
        self.kept = {}

    @staticmethod
    def _strays(random, shape, low, high):
        """random_vector: vectors of a length between two, in any direction."""
        turn, over = random.uniform(-math.pi, math.pi, (2, *shape))
        ways = np.stack([np.cos(turn) * np.sin(over), np.sin(turn) * np.sin(over), np.cos(over)], -1)
        return ways * random.uniform(low, high, (*shape, 1))

    def _strike(self, random, k, ticks):
        """start_electric_beam_pulse: (points and branches (48, 3), what a tick adds to them, the points the branches start at); of
        the 48 the last 16 are the branches' four points each. In the games' axes."""
        count, (first, last) = self.POINTS, self.STILL
        path, moves = np.zeros((2, count, 3))
        path[first:last + 1] = self._strays(random, (last + 1 - first,), 0, self.stray)
        moves[first:last + 1] = self._strays(random, (last + 1 - first,), 0, self.speed * TICK)
        path[:, 1] += (0.5 - np.arange(count) / (count - 1)) * 2 * self.lengths[k, 1]
        for row in (path, moves):
            row[1:-1] = (row[:-2] + row[1:-1] + row[2:]) * 0.333
        starts = random.uniform(np.arange(4) * 6, np.arange(1, 5) * 6).astype(int) + 4
        ways, steps = self._strays(random, (4,), self.stray, self.stray), self._strays(random, (4, 4), 0, self.speed * TICK)
        apart = ways[:, None] + self._strays(random, (4, 4), 0, 0.1)
        apart[:, 0], steps[:, 0] = 0, moves[starts]
        moves[self.MOVING:] = 0
        steps[:, 0] = moves[starts]
        branches = path[starts][:, None] + np.cumsum(apart, 1)
        turn = self.boxes[k, :3] / self.lengths[k, :, None]
        found = np.concatenate([path, branches.reshape(-1, 3)]) @ turn + self.boxes[k, 3]
        return dict(ticks=ticks, points=found, moves=np.concatenate([moves, steps.reshape(-1, 3)]) @ turn, starts=starts)

    def at(self, k, tick):
        """(a strike, how many ticks it has gone) of beam ``k``, or None between two."""
        turn, since = divmod(tick - int(self.first[k]) - 1, int(self.on[k] + self.off[k]))
        if self.kept.get(k, (None,))[0] != turn:
            random, strikes, at = np.random.default_rng((k, turn & 0xFFFFFFFF)), [], 0
            while at < self.on[k]:
                strikes.append((at, self._strike(random, k, int(random.integers(self.low, self.high + 1)))))
                at += strikes[-1][1]['ticks']
            self.kept[k] = turn, strikes
        for start, strike in self.kept[k][1]:
            if 0 <= since - start < strike['ticks']:
                return strike, since - start
        return None


def strikes(program, gameplay):
    """The ``Strikes`` of Oltanis, and nothing for another level."""
    things = [thing['settings'] for thing in liquids.objects(gameplay) if thing['number'] == 1224]
    boxes = [np.frombuffer(box.tobytes(), '<f4', 16).reshape(4, 4)[:, :3].astype(float) for box in world._table(gameplay, liquids.BOXES, 0x80)]
    return Strikes(things, boxes, (*program.words(0x1620BC, '2i'), *program.words(0x1620FC, '2f')))


class Bolts(Part):
    """shared/props/electric_beam.c, class 1224: the bands of ``Strikes``, each a line of quads that turn to the camera with four
    short branches. The game draws them up to 52 units from its camera; here they show from afar as well."""

    WIDE = 0.1

    def __init__(self, strikes, colours, uvs, texture):
        self.strikes, self.colours, self.texture = strikes, colours, texture
        self.uvs = np.concatenate([uvs + (k % 4 * 0.25, 0) for k in (*range(31), *[0, 1, 2] * 4)]).reshape(-1, 4, 2)

    def corners(self, points, eye):
        """The quads (43, 4, 3) of a strike's 48 points."""
        sides = np.zeros_like(points)
        inner = np.r_[1:31, [k + n for k in range(32, 48, 4) for n in (1, 2)]]
        sides[inner] = unit(np.cross(points[inner] - eye, points[inner + 1] - points[inner - 1])) * self.WIDE
        ends = sides.copy()
        ends[32::4] = sides[33::4]                 # a branch is as wide at its root as at the next point
        first = np.r_[:31, [k + n for k in range(32, 48, 4) for n in range(3)]]
        a, b, one, two = points[first], points[first + 1], ends[first], ends[first + 1]
        return np.stack([a - one, a + one, b - two, b + two], 1)

    def batches(self, eye, _forward):
        tick, turns = round(self.clock / TICK), self.strikes.TURNS
        for k in range(len(self.strikes.on)):
            strike, gone = self.strikes.at(k, tick) or (None, 0)
            left = strike['ticks'] - gone - 1 if strike else 0
            if left <= 0:
                continue
            first, second, last = self.colours
            colour = (effects.tween(second, first, [(left - turns) / (strike['ticks'] - turns)]) if left > turns else
                      effects.tween(last, second, [left / turns]))[0]
            yield quads(self.corners(strike['points'] + strike['moves'] * (gone + 1), eye), self.uvs, colour, self.texture, ADDED)


class Sparks(Part):
    """shared/props/updraft_vent.c and linked_spark_emitter.c: six pairs of quads one behind the other, whose texture circles; they
    add to the picture and take from it in turn."""

    def __init__(self, columns, first, second, uvs, colours, divisors, cosines, texture, blends, side):
        self.columns, self.colours, self.texture, self.blends = columns, colours, texture, blends
        steps = np.arange(len(colours))[:, None, None] * 0.1 * np.eye(3)[side]
        self.first, self.second, self.uvs = first + steps, second + steps, uvs
        self.divisors, self.cosines, self.limits = divisors, cosines, (divisors * 360).astype(int)

    def batches(self, _eye, _forward):
        angle = np.radians(self.time % self.limits / self.divisors - 180.0)
        moved = self.uvs[None] + (np.where(self.cosines, np.cos(angle), np.sin(angle)) * 0.125)[:, None]
        # The second quad stretches the place of two corners of the first.
        other = np.stack([moved[:, 1], moved[:, 1] + (0, 0.125), moved[:, 3], moved[:, 3] + (0, 0.125)], 1)
        ends = np.array([1, 0, 1, 0], np.uint8)[:, None]
        for k, colour in enumerate(self.colours):
            both = np.concatenate([self.first[k], self.second[k]])
            corners = np.concatenate([both @ matrix[:3, :3] + matrix[3, :3] for matrix in self.columns]).reshape(-1, 4, 3)
            count = len(self.columns)
            yield quads(corners, np.tile(np.stack([moved[k], other[k]]), (count, 1, 1)),
                        np.tile(np.stack([colour * (ends | 1), colour * ends]), (count, 1, 1)), self.texture, self.blends[k & 1])


class Belts(Part):
    """l16/mobys/conveyor_belt.c: the light that runs along the belts. ``boxes``: the (4, 3) matrices of the boxes they fill."""

    SPEED, PULSE = -4.0 * TICK, 120

    def __init__(self, boxes, corners, uvs, moving, colours, colour, textures, blend):
        self.moving, self.colours, self.textures, self.blend = moving, colours, textures, blend
        placed, ends = [], []
        for box in boxes:
            length = np.linalg.norm(box[0]) * 2.001
            count, step = int(length) + 2, 2.0 / length
            strip = np.repeat(corners[None], count, 0)
            strip[..., 0] += np.arange(count)[:, None] * step - np.array([step, step, 0, 0])
            placed.append(strip @ box[:3] + box[3])
            end = np.ones((count, 4, 1), np.uint8)
            end[0, :2] = end[-1, 2:] = 0                 # they fade out at both ends
            ends.append(end)
        self.corners, self.ends = np.concatenate(placed), np.concatenate(ends)
        self.uvs, self.colour = uvs, self.ends * colour

    def batches(self, _eye, _forward):
        share = math.sin(self.time % self.PULSE / self.PULSE * 2 * math.pi - math.pi) * 0.5 + 0.5
        yield quads(self.corners, self.uvs, self.ends * effects.tween(*self.colours, [share])[0], self.textures[0], self.blend)
        yield quads(self.corners, self.moving - (self.time * self.SPEED % 1.0, 0), self.colour, self.textures[1], self.blend)


class Lasers(Part):
    """l17/mobys/fleet_beam.c: beams that reach to the first wall, some of which go to and fro. ``beams``: [(place, direction, the
    place it goes to, its own for one that stays, and its speed)]."""

    REACH, BEHIND, BREATH = 13.0, 0.2, 29 / 0.5      # the last: its model's first clip lasts 29 frames, half a frame a tick
    START = 2                                        # and has played for so long when the level starts

    def __init__(self, beams, collision, uvs, colour, texture, blend):
        self.uvs, self.colour, self.state = uvs, colour, (texture, blend)
        self.places, self.ways, targets, self.speeds = (np.array(column, np.float64) for column in zip(*beams))
        self.go, self.ways = targets - self.places, self.ways * self.REACH
        walls = []
        for ends in zip(self.places, targets, self.places + self.ways, targets + self.ways):
            walls.append(collision.around(np.min(ends, 0) - 0.1, np.max(ends, 0) + 0.1) if collision else np.zeros((0, 3, 3)))
        self.walls, self.whose = np.concatenate(walls), np.repeat(np.arange(len(walls)), [len(w) for w in walls])

    def reaches(self, time):
        """Where the beams start and end."""
        far = np.linalg.norm(self.go, axis=1)
        gone = time * TICK * self.speeds / np.maximum(far, 1e-6) % 2.0
        places = self.places + self.go * np.minimum(gone, 2.0 - gone)[:, None]
        return places - self.ways * (self.BEHIND / self.REACH), places + self.ways * effects.shares(places, self.ways, self.walls, self.whose)[:, None]

    def batches(self, eye, _forward):
        starts, ends = self.reaches(self.time)
        wide = 0.09 - 0.02 * math.cos((self.time + self.START) / self.BREATH * 2 * math.pi)
        yield quads(between(starts, ends, eye, wide, wide), self.uvs, self.colour, *self.state)


class Backdrop(Part):
    """l17/mobys/fleet_backdrop.c: the beam far behind the fleet, and the light that turns where it ends."""

    FLIPS = np.array([-0.5 * math.pi, -math.pi, 0.0, 0.5 * math.pi])      # which corner of the turning picture is where

    def __init__(self, places, ends, widths, end_widths, colour, uvs, speeds, sides, colours, turns, rates, textures):
        self.places, self.ends, self.widths, self.end_widths, self.colour, self.uvs = places, ends, widths, end_widths, colour, uvs
        self.speeds, self.sides, self.colours, self.turns, self.rates, self.textures = speeds, sides, colours, turns, rates, textures

    def batches(self, eye, _forward):
        many, seconds = len(self.places), self.time * TICK    # every backdrop moves what they all share on
        for place, end, end_width in zip(self.places, self.ends, self.end_widths):
            for width, speed, texture in zip(self.widths, self.speeds, self.textures):
                corners = between(place[None], end[None], eye, width, end_width)
                yield quads(corners, self.uvs + (2 * many * seconds * speed % 1.0, 0), self.colour, texture, ADDED, keep=effects.NO_DEPTH)
            half = self.sides[:, None] / 2
            x, z = half * (-1, -1, 1, 1), half * (1, -1, 1, -1)
            corners = np.stack([end[0] + x, np.full_like(x, end[1] + 1000.0), end[2] + z], -1)
            turn = (np.arange(len(half)) * 25.0 + self.turns * 0.1 * seconds * many)[:, None] + self.FLIPS
            swing = self.rates * seconds * many % 2.0
            colours = np.concatenate([effects.tween(*pair, [share]) for pair, share in zip(self.colours, np.minimum(swing, 2 - swing))])
            yield quads(corners, np.stack([np.sin(turn), np.cos(turn)], -1) * 0.5 + 0.5, colours, self.textures[2], ADDED,
                        keep=effects.NO_DEPTH)


class Vendors(Part):
    """shared/vendor/vendor.c: the four lights of a Gadgetron vendor, and the light and the ring above it, which open as the camera
    comes near and close as it goes."""

    OPEN, SHUT, STEP = (16.0, 8.0), (18.0, 10.0), 0.1       # how near across and in height; how much it opens a tick
    AROUND, HIGH, SIZE = 1.1, 0.59, 0.1333                  # the lights

    def __init__(self, things, vertices, uvs, colours, corners, textures):
        self.places = np.array([thing['position'] for thing in things], np.float64)
        angle = np.arange(4) * math.pi / 2 - math.pi
        ring = np.stack([np.cos(angle) * self.AROUND, np.sin(angle) * self.AROUND, np.full(4, self.HIGH)], -1)
        self.lights = np.concatenate([ring @ columns(thing)[:3, :3] + thing['position'] for thing in things])
        self.beam, self.uvs, self.colours, self.textures = vertices[corners], uvs[corners], colours[corners], textures
        self.near, self.size = np.zeros(len(things), bool), np.zeros(len(things))

    def step(self, ticks, eye, forward):
        super().step(ticks, eye, forward)
        away = np.stack([np.linalg.norm((self.places - eye)[:, :2], axis=1), np.abs(self.places[:, 2] - eye[2])], -1)
        self.near = np.where(self.near, (away <= self.SHUT).all(1), (away <= self.OPEN).all(1))
        self.size = np.clip(self.size + np.where(self.near, self.STEP, -self.STEP) * ticks, 0, 1)

    def batches(self, eye, forward):
        turns = self.time * len(self.places)                # each vendor moves on what they share
        yield from self.beams(forward, turns * 0.01 % 1.0)
        light = np.array([0, 0, int(math.sin(turns * 0.05) * 48) + 96, 0x80], np.uint8)
        yield sprites(self.lights, eye, self.SIZE, light, self.textures[2])

    def beams(self, forward, ring):
        """The light and the ring above each that is open."""
        yaw = math.atan2(forward[1], forward[0])
        axes = np.array([(math.cos(yaw), math.sin(yaw), 0), (-math.sin(yaw), math.cos(yaw), 0), (0, 0, 1)])
        for place, size in zip(self.places, self.size):
            if size > 0:
                wide = np.array([size, size, 1.0])
                yield quads(self.beam @ axes * wide + place, self.uvs + (0, ring), self.colours, self.textures[0], 0x4044)
                half = ring * 1.2 * size
                corners = np.array([(x * half, y * half, ring * 1.4 + (1.1 if x < 0 else 0.9)) for y in (-1, 1) for x in (-1, 1)])
                yield quads((corners @ axes + place)[None], SPRITE_UVS[:, ::-1], np.array([128, 128, 128, int((1 - ring) * 128)], np.uint8),
                            self.textures[1], 0x4044)


class Locks(Vendors):
    """shared/props/bot_door_lock.c, class 1302: the light and the ring above a lock that Gadgetbots open, as a vendor's. In the game
    the number of bots it wants hangs in it while Clank is played: ``particles.Numbers``."""

    OPEN, SHUT, STEP, WIDEST = 32.0, 36.0, 2 * TICK, 0.75

    def __init__(self, things, vertices, uvs, colours, corners, textures):
        self.places = np.array([thing['position'] for thing in things], np.float64)
        self.beam, self.uvs, self.colours, self.textures = vertices[corners], uvs[corners], colours[corners], textures
        self.near, self.size = np.ones(len(things), bool), np.full(len(things), self.WIDEST)

    def step(self, ticks, eye, forward):
        Part.step(self, ticks, eye, forward)
        away = np.linalg.norm(self.places - eye, axis=1)
        self.size = np.clip(self.size + self.STEP * ticks * ((away < self.OPEN) * 1.0 - (away > self.SHUT)), 0, self.WIDEST)

    def batches(self, _eye, forward):
        yield from self.beams(forward, self.time * 0.01 % 1.0)


class Ships(Part):
    """l05/mobys/scenery_ship.c, class 79: the three glows of each ship behind Rilgar and the three bands it trails, of five pieces of
    four ticks each. ``ways``: where ``particles.made`` puts the function that tells where the ships are (``particles.Flying``);
    without it nothing shows. The game stops the ships and draws none while the camera is at x below 55."""

    WEST, FAR, PIECES, HIGH, SIZE, NEARER, PULSE = 55.0, 532.0, 5, 0.15, 0.45, 0.4, 1.9198622
    BANDS = np.array([(-1.2, 0.4, 0.45), (-1.5, 0.0, -0.3), (-1.2, -0.4, 0.45)])      # from the middle, not scaled with the ship
    GLOWS, UVS = (rgba(0x301E1EB4), rgba(0x301EB41E)), np.array([(0.0, 0.5), (1.0, 0.5), (0.0, 0.5), (1.0, 0.5)])

    def __init__(self, count, ways, points, colours, textures):
        self.ways, self.points, self.colours, self.textures = ways, points, colours, textures
        self.phases = np.random.default_rng(1).uniform(0, math.tau, count)

    def batches(self, eye, _forward):
        where = self.ways.get(79)
        if where is None or eye[0] < self.WEST:
            return
        now = int(self.clock / TICK + 1e-6)
        places, axes = where(now)
        with np.errstate(invalid='ignore'):
            on = np.flatnonzero(np.linalg.norm(places - eye, axis=1) < self.FAR)            # one that is not there has no number
        if not len(on):
            return
        glows = (places[on, None] + np.einsum('kj,njl->nkl', self.points, axes[on])).reshape(-1, 3)
        pulse = np.sin(self.phases[on] + self.clock * self.PULSE) * 0.5 + 0.5
        yield sprites(glows, eye, self.SIZE, np.repeat(effects.tween(*self.GLOWS, pulse), 3, 0), self.textures[1], self.NEARER)
        # A point is laid down every four ticks and goes along with the ship until the next.
        since, bands = now % 4, []
        for back in range(self.PIECES + 1):
            when = now if back == 0 else now - since - 1 - (back - 1) * 4
            spots, turns = (places, axes) if back == 0 else where(when)
            bands.append(spots[on, None] + self.BANDS @ unit(turns[on]))
        bands = np.array(bands)                              # (points back, ships, bands, 3)
        apart = np.linalg.norm(np.diff(bands, axis=0), axis=-1) < 32                      # not across a jump
        lift, share = np.array([0, 0, self.HIGH]), self.PIECES + (now + 3) % 4 / (self.PIECES * 4)
        for piece in range(self.PIECES):
            new, old = bands[piece][apart[piece]], bands[piece + 1][apart[piece]]
            corners = np.stack([old + lift, old - lift, new + lift, new - lift], 1)
            colours = effects.tween(*self.colours, np.minimum(np.array([piece + 1, piece + 1, piece, piece]) / share, 1))
            yield quads(corners, self.UVS, np.broadcast_to(colours, (len(corners), 4, 4)), self.textures[0], ADDED)


def ball_phases(count):
    """Where in their bobbing a level's nanotech balls start; ``particles.Orbits`` goes with them."""
    return np.random.default_rng(1).uniform(0, math.pi, count)


class Balls(Part):
    """shared/pickups/nanotech_ball.c: the balls in the nanotech crates."""

    owners = (501,)

    BOB, SWING, SIZE, HALO = 0.06, math.radians(2.0), 0.3, 1.125

    def __init__(self, things, ball, halo, shine, textures):
        self.places = np.array([thing['position'] for thing in things], np.float64)
        self.turns = np.stack([columns(thing)[:3, :3] for thing in things])
        self.phases = ball_phases(len(things))
        (vertices, uvs, colours), strips, self.textures = ball, [(0, 148), (146, 109), (254, 36)], textures
        order = np.concatenate([effects.strips([count]) + first for first, count in strips])
        self.ball = vertices[order], uvs[order], colours[order]
        self.halo = halo * (self.SIZE * np.array([1, 1, self.HALO, self.HALO])[:, None])
        self.shine = shine

    def batches(self, eye, _forward):
        swing = np.sin(self.phases + self.time * self.SWING)
        middles = self.places + (0, 0, 0.5) + swing[:, None] * self.BOB * UP
        ahead = unit(eye - middles)
        across = unit(np.cross(self.turns[:, 2], ahead))
        axes = np.stack([ahead, across, np.cross(ahead, across)], 1)
        count = len(middles)
        tint = np.zeros((count, 4, 4), np.uint8)
        tint[:, :2, :3], tint[:, :2, 3] = (0x20, 0x20, 0x80), (swing * 64 + 128).astype(int)[:, None]
        corners = (self.halo.reshape(-1, 3) @ axes + middles[:, None]).reshape(-1, 4, 3)
        yield quads(corners, np.array([(0.5, 0.5), (0.5, 0.5), (0.5, 1.0), (0.5, 1.0)]), np.repeat(tint, len(self.halo), 0),
                    self.textures[1], ADDED, keep=effects.NO_DEPTH)
        corners = (self.shine.reshape(-1, 3) @ self.turns + self.places[:, None]).reshape(-1, 4, 3)
        away = (corners - eye)[..., ::2]                    # across and up; the game leaves out how far
        yield quads(corners, np.fmod(unit(away) + 0.5, 8.0), np.array([0x7F, 0x7F, 0x7F, 0x10], np.uint8), self.textures[2], BLENDED,
                    keep=effects.NO_DEPTH)
        vertices, uvs, colours = self.ball
        yield ((vertices @ axes + middles[:, None]).reshape(-1, 3), np.tile(uvs, (count, 1)), np.tile(colours, (count, 1)),
               self.textures[0], BLENDED, (0, 0), effects.NO_DEPTH)


class Lights(Part):
    """shared/props/breakable_lamp.c: a glow at the top of each lamp; some flicker."""

    def __init__(self, places, sizes, colours, flickers, texture, seed=1):
        self.places, self.sizes, self.colours, self.flickers, self.texture = places, sizes, colours, flickers, texture
        self.random = np.random.default_rng(seed)

    def batches(self, eye, _forward):
        colours = self.colours
        if self.flickers.any():
            colours = colours.copy()
            colours[self.flickers & (self.random.integers(0, 8, len(colours)) == 0), 3] >>= 1
        yield sprites(self.places, eye, self.sizes, colours, self.texture, -0.1)


class Searchlights(Part):
    """shared/props/lamp.c: the two beams of a lamp that swings, each of ten quads that widen and fade. ``ways``: how the lamps move
    (``walkers.Nods``); ``shade``: where on a lamp its shade hangs, in its own axes."""

    QUADS = 10

    def __init__(self, ways, shade, first, second, uvs, colours, texture):
        self.ways, self.shade, self.uvs, self.texture = ways, shade, uvs, texture
        steps = (np.arange(self.QUADS)[:, None] + (0, 1, 0, 1)) * 0.1
        side, up = np.array([1, 1, -1, -1]), np.arange(self.QUADS)[:, None] * np.ones(4)
        shift = lambda wide, high: np.stack([steps * wide * side, steps * 0, up * high], -1)
        self.corners = np.concatenate([first + shift(8.0, 10.0), second + shift(6.0, 12.0)])
        self.colours = np.tile(effects.tween(*colours, steps.ravel()).reshape(-1, 4, 4), (2, 1, 1))

    def batches(self, eye, _forward):
        places, turns = np.zeros((2, len(self.ways), 3))
        for k, way in enumerate(self.ways):
            at = np.array([(way.start + self.clock) % way.seconds])
            columns = way.sample(at)[0]
            places[k], turns[k] = self.shade @ columns[:3, :3] + columns[3, :3], (0, way.nods(at)[0], way.place(at)[1][0, 2])
        up = world.euler_columns(places, turns, np.ones(len(turns)))[:, 2, :3]
        across = np.cross(unit(eye - places), up)
        axes = np.stack([across, np.cross(up, across), up], 1)
        for frame, place in zip(axes, places):
            yield quads(self.corners @ frame + place, self.uvs, self.colours, self.texture, ADDED)


class Fires(Part):
    """shared/props/particle_spawner_smoke_fire.c: what these draw themselves: flames that rise, spread and go out in a box, others that
    stand, and the bed below them. Their smoke is made of particles. ``fires``: a dict each."""

    FADE, FULL, REPEAT, DRIFT = 60, 127, 8.0, 0.0025

    def __init__(self, fires, tables, seed=1):
        random = self.random = np.random.default_rng(seed)
        self.fires, self.tables = fires, tables
        self.places = np.array([fire['place'] for fire in fires], np.float64)
        self.boxes = np.stack([fire['box'] for fire in fires])
        counts, extras = (np.array([fire[name] for fire in fires]) for name in ('count', 'extra'))
        self.owner = np.concatenate([np.repeat(np.arange(len(fires)), n) for n in (counts, extras)])
        total, self.count = len(self.owner), int(counts.sum())              # first those that come and go, then those that stand
        self.order = np.concatenate([np.arange(n) for n in counts]) + 1
        self.at, self.flip = random.uniform(-1, 1, (total, 3)), random.integers(0, 2, total) == 1
        self.wide, self.high, self.speed, self.scroll = np.zeros((4, total))
        self.rise, self.stay, self.fall = np.zeros((3, self.count), int)
        self.ranges = {name: np.array([fire[name] for fire in fires], np.float64).T for name in ('wide', 'high', 'speed')}
        self._new(np.arange(self.count))
        self.rise[:] = 0
        rest, own = slice(self.count, None), self.owner[self.count:]
        reach, tall = (np.array([fire[name] for fire in fires], np.float64)[own] for name in ('reach', 'tall'))
        self.wide[rest], self.high[rest] = random.uniform(reach, reach + 2.0), random.uniform(tall, tall + 4.0)
        self.speed[rest] = random.uniform(0.003, 0.005, len(own))
        self.runs = [(texture, np.flatnonzero([fires[k]['textures'][0] == texture for k in self.owner]))
                     for texture in dict.fromkeys(fire['textures'][0] for fire in fires)]

    def _new(self, rows):
        self.at[rows] = self.random.uniform(-1, 1, (len(rows), 3))
        for name, (low, high) in self.ranges.items():
            getattr(self, name)[rows] = self.random.uniform(low[self.owner[rows]], high[self.owner[rows]])
        self.scroll[rows], self.rise[rows], self.fall[rows], self.stay[rows] = 0, self.FADE, 0, self.order[rows] * self.FADE

    def step(self, ticks, eye, forward):
        super().step(ticks, eye, forward)
        for _ in range(ticks):
            self.scroll = np.fmod(self.scroll - self.speed, self.REPEAT)
            rising, falling = self.rise > 0, (self.rise == 0) & (self.fall > 0)
            staying = ~rising & ~falling
            self.rise[rising] -= 1
            self.stay[staying] -= 1
            self.fall[staying & (self.stay <= 0)] = self.FADE
            self.fall[falling] -= 1
            out = np.flatnonzero(falling & (self.fall == 0))
            if len(out):
                self._new(out)
                self.flip[out] = self.random.integers(0, 2, len(out)) == 1

    def batches(self, eye, _forward):
        quad, quad_uvs, bed, mesh, faces, bed_uvs, mesh_uvs, lit = self.tables
        fires, own, none = self.fires, self.owner, effects.NO_DEPTH
        _ahead, across, up = facing(self.places, eye)
        across = -across
        boxes = self.boxes[own]
        middles = (self.at[:, None] @ boxes[:, :3])[:, 0] + boxes[:, 3]
        sides, ups = (np.where(self.flip, -1.0, 1.0)[:, None] * across[own] * self.wide[:, None]), up[own] * self.high[:, None]
        placed = lambda rows, points: middles[rows, None] + sides[rows, None] * points[:, 1:2] + ups[rows, None] * points[:, 2:]
        alpha = np.where(self.rise > 0, self.FULL * (1 - self.rise / self.FADE), np.where(self.fall > 0, self.fall / self.FADE * self.FULL, self.FULL))
        tints = np.array([fire['colour'] for fire in fires], np.uint8)
        shades = np.zeros((len(fires), 12, 4), np.uint8)
        shades[..., :3] = np.array([fire['mesh_colour'] for fire in fires])[:, None]
        shades[..., 3] = lit * np.array([fire['mesh_alpha'] for fire in fires])[:, None]
        flat = lambda values, rows: values[:, faces[rows]].reshape(-1, 4, values.shape[-1])
        for texture, rows in self.runs:                      # the game draws them without depth, the flames first
            come, stand = rows[rows < self.count], rows[rows >= self.count]
            colours = np.zeros((len(come), 4, 4), np.uint8)
            colours[..., :3], colours[..., 3] = tints[own[come], None], alpha[come, None].astype(int) * np.array([0, 1, 0, 1])
            moved = np.stack([self.scroll, self.scroll * 0], -1)[:, None]
            yield quads(placed(come, quad), quad_uvs - moved[come], colours, texture, ADDED, keep=none)
            if len(stand):
                uvs = mesh_uvs + moved[stand]
                yield quads(flat(placed(stand, mesh), slice(2, 4)), flat(uvs, slice(2, 4)), flat(shades[own[stand]], slice(2, 4)), texture,
                            BLENDED, keep=none)
        shades[..., 3] = lit * 0xFF
        uvs = bed_uvs - (self.time * self.DRIFT % 1.0, 0)
        for k, fire in enumerate(fires):
            if fire['bed']:
                points = self.boxes[k, 3] - UP * fire['deep'] + across[k] * bed[:, 1:2] * fire['reach'] + up[k] * bed[:, 2:] * fire['tall']
                yield quads(points[faces], uvs[faces], shades[k][faces], fire['textures'][1], BLENDED, keep=none)


class Screens(Part):
    """l08/mobys/flickering_mesh_effect.c, class 671: Batalia's screens of fire, each an arch over which a texture climbs. Their embers
    and smoke are made of particles. The game can also wave a sheet; the settings of these ask for none. ``sheets``: per screen its
    quads (n, 4, 3), their uvs, their colours, its place, and what moves the uvs: a rate, a swing and that swing's pace for u and v."""

    FAR, FADE = 255.0, 20.0         # units from the camera at which they are gone, and over which they go

    def __init__(self, sheets, texture):
        self.sheets, self.texture = sheets, texture

    def batches(self, eye, _forward):
        ticks = self.clock / TICK
        for corners, uvs, colours, place, moves in self.sheets:
            shown = min(max((self.FAR - np.linalg.norm(eye - place)) / self.FADE, 0.0), 1.0)
            if shown > 0:
                moved = [(rate * ticks + swing * math.sin(pace * ticks)) % 1.0 for rate, swing, pace in moves]
                yield quads(corners, uvs + moved, (colours * (1, 1, 1, shown)).astype(np.uint8), self.texture, ADDED)


class Lightning(Part):
    """l14/mobys/path_lightning_controller.c: every few seconds an arc with three branches from the sky to a point of a path that the
    camera sees."""

    POINTS, BRANCH, GROW, WAIT, REACH = 40, 16, 10, 180, 350.0
    WIDE, THIN, GLOW = 5.0, 0.5, 4.0            # half its width at the top and at the ground, and how much wider the outer light is

    def __init__(self, path, textures, colours, seed=1):
        self.random, self.path, self.textures, self.colours = np.random.default_rng(seed), path, textures, colours
        self.left, self.wait, self.hits = 0, 1, []      # ``hits``: where it met the ground, a tick each, for ``particles.Crackles``

    def _strike(self, eye, forward):
        random = self.random
        way = self.path + (0, 0, 10.0) - eye
        far = np.linalg.norm(way, axis=1)
        seen = np.flatnonzero((far < 255.0) & (way @ forward > 0.7 * far))[:5]
        if not len(seen):
            return
        self.end = self.path[random.choice(seen)]
        self.top = np.array([*(self.end[:2] + random.uniform(0, 20, 2) * random.choice((-1, 1), 2)), self.REACH])
        along = np.arange(self.POINTS) * np.linalg.norm(self.top - self.end) / self.POINTS
        off = np.zeros(self.POINTS)
        for i in range(self.POINTS - 1):
            off[i] = np.clip((off[i - 1] if i else 0) + random.uniform(0, 3) * random.choice((-1, 1)), -8, 8)
        self.points, self.ages = np.stack([along, along * 0, off], -1), -(self.GROW * np.arange(self.POINTS) // self.POINTS)
        self.life = self.left = int(random.integers(56, 91))
        self.pulse, self.fade, side = 0, 0, random.choice((-1.0, 1.0))
        self.branches = []
        for _ in range(3):
            start, angle, steps = int(random.integers(5, 23)), random.uniform(math.radians(30), math.radians(80)) * side, []
            for k in range(self.BRANCH):
                if k:
                    step = math.radians(random.uniform(0, 40) * random.choice((-1, 1)))
                    angle += step if abs(angle + step) <= math.radians(80) and angle * (angle + step) > 0 else -step
                size = random.uniform(1, 10)
                steps.append((size * math.cos(angle), 0, size * math.sin(angle)))
            self.branches.append((start, np.cumsum(steps, 0)))
            side = -side

    def step(self, ticks, eye, forward):
        super().step(ticks, eye, forward)
        for _ in range(ticks):
            if self.left == 0:
                self.wait -= 1
                if self.wait <= 0:
                    self._strike(eye, forward)
                continue
            self.left -= 1
            self.ages = np.minimum(self.ages + 1, self.GROW)
            share = np.maximum(np.arange(self.POINTS) - 35, 0) / 5
            self.points[:, 2] *= 1 - share
            if self.left < self.life - self.GROW:
                flash = 0
                if self.life > 60 and self.pulse < 20:                  # a long one flares up again
                    flash = int(math.sin(self.pulse * math.pi / 10) * 128) & 0xFF
                    self.pulse += 1
                self.fade = flash + int(255 - self.left / (self.life - self.GROW) * 255)
                if self.fade < 50:
                    self.hits = [*self.hits[-9:], self.end]
            if self.left == 0:
                self.wait = self.WAIT

    def _narrow(self, share):
        """How wide it is at a share of the way down."""
        return self.WIDE + (self.THIN - self.WIDE) * (2 * share - share ** 2)

    def _ribbon(self, points, sides, alphas):
        """The two lights along ``points``."""
        for wide, texture, colour, share in ((1.0, self.textures[0], self.colours[0], 1), (self.GLOW, self.textures[1], self.colours[1], 2)):
            one, two = points + sides * wide, points - sides * wide
            tint = np.empty((len(points), 4), np.uint8)
            tint[:, :3], tint[:, 3] = colour[:3], alphas // share
            yield quads(np.stack([one[:-1], two[:-1], one[1:], two[1:]], 1), SPRITE_UVS,
                        np.stack([tint[:-1], tint[:-1], tint[1:], tint[1:]], 1), texture, ADDED)

    def batches(self, eye, _forward):
        if self.left == 0:
            return
        way = unit(self.end - self.top)
        across = unit(np.cross(way, (1.0, 0, 0)))
        frame = np.array([way, across, np.cross(across, way)])
        alphas = np.clip((np.maximum(self.ages, -self.GROW) * 255 // self.GROW) - self.fade, 0, 255)
        placed = self.points @ frame + self.top
        placed[-1] = self.end
        placed[0] = placed[1]
        rows = np.maximum(np.arange(self.POINTS) - 1, 0)
        alphas[-1] = 0
        yield from self._ribbon(placed, np.cross(unit(eye - placed), way) * self._narrow(rows / self.POINTS)[:, None], alphas)
        for start, steps in self.branches:
            points = np.concatenate([self.points[start][None], self.points[start] + steps]) @ frame + self.top
            age = np.minimum(self.ages[start:start + 1].repeat(self.BRANCH), self.GROW)
            age[1:] = self.ages[start + 1:start + self.BRANCH]
            shown = np.clip(age * 255 // self.GROW - self.fade, 0, 255)
            widths = self._narrow(start / self.POINTS) * 0.75 * 0.95 ** np.maximum(np.arange(self.BRANCH) - 1, 0)
            yield from self._ribbon(points[:-1], frame[2] * widths[:, None], shown)     # the branches do not turn to the camera


# -- what the parts are made of, read from the disc ----------------------------------------------------------

def boxes(gameplay, indices):
    """The (4, 3) matrices of the gameplay file's boxes of these numbers; a negative one names none."""
    table = world._table(gameplay, liquids.BOXES, 0x80)
    return [np.frombuffer(table[k].tobytes(), '<f4', 16).reshape(4, 4)[:, :3].astype(float) for k in indices if 0 <= k < len(table)]


class Reader:
    """A level's program, its placed objects and its pictures. ``only``: which rows of the objects' table ``objects`` gives."""

    only = None

    def __init__(self, level, pictures):
        self.level, self.number, self.program, self.picture = level, level.number, liquids.Program(level), pictures
        self.gameplay = level.gameplay()
        self.placed = liquids.objects(self.gameplay)
        self.array, self.words = self.program.array, self.program.words
        at = struct.unpack_from('<i', level.index, 0x14)[0]
        self.collision = effects.Collision(level.block(at)) if at > 0 else None

    def objects(self, *numbers):
        return [thing for i, thing in enumerate(self.placed) if thing['number'] in numbers and (self.only is None or self.only(i))]

    def boxes(self, indices):
        """The (4, 3) matrices of the gameplay file's boxes of these numbers; a negative one names none."""
        return boxes(self.gameplay, indices)

    def vectors(self, at, count, width=4):
        return self.array(at, '<f4', count * width).reshape(-1, width)[:, :3].astype(np.float64)

    def places(self, at, count):
        return self.array(at, '<f4', count * 2).reshape(-1, 2).astype(np.float64)

    def pairs(self, at, count):
        """Per quad its four corners' (vertex, uv) numbers."""
        return self.array(at, '<i2', count * 8).reshape(-1, 4, 2).astype(np.int64)

    def strips(self, counts, tables, count):
        """What a table of tables holds, for ``count`` strips: (sizes, [their arrays joined, for each (place, kind, width)])."""
        sizes = self.array(counts, '<i4', count).tolist()
        joined = [np.concatenate([self.array(where, kind, size * width).reshape(-1, width)
                                  for where, size in zip(self.array(at, '<u4', count).tolist(), sizes)]) for at, kind, width in tables]
        return sizes, joined


def columns(thing, scale=1.0):
    """The matrix that places an object, its axes ``scale`` long."""
    return world.euler_columns(np.array([thing['position']], np.float64), np.array([thing['rotation']], np.float64), np.array([scale]))[0]


# Strips that mirror: l16/mobys/reflection_mesh.c, _pair.c, _trio.c, _trio_b.c, l17/reflection_strips.c and
# l01/mobys/environment_mapped_meshes.c. Per level: the texture, the blend, the repeats and drift, the sign of the stored normals, and
# per function (where the strips' sizes, places, normals and colours are, how many strips, whether it looks from the surface).
MIRRORS = {
    1: (0x28, 0x2064, 2, 0.025, -1, {0x30F0E0: ((0x202EA0, 0x208108, 0x208138, 0x208150), 5, False)}),
    16: (0x29, 0x4064, 2, 0.0, 1, {0x2E8D40: ((0x161EF0, 0x161F00, 0x161F20, 0x161F30), 3, False),
                                   0x2E9270: ((0x161F40, 0x161F60, 0x161F70, 0x161F78), 1, False),
                                   0x2E97A0: ((0x161F90, 0x161F98, 0x161FA8, 0x161FB0), 2, False),
                                   0x2E9CE0: ((0x161FB8, 0x161FC8, 0x161FE8, 0x161FF8), 3, False),
                                   0x2E9FE8: ((0x162008, 0x162018, 0x162038, 0x162048), 3, False)}),
    17: (0x30, 0x2064, 4, 0.0, 1, {0x2F5690: ((0x1623F0, 0x1623F8, 0x162408, 0x162410), 2, False),
                                   0x2F59A8: ((0x162420, 0x162440, 0x162450, 0x162458), 1, False),
                                   0x2F5CC0: ((0x162460, 0x162468, 0x162478, 0x162480), 2, False),
                                   0x2F5FD8: ((0x162490, 0x1624B0, 0x1624C0, 0x1624C8), 1, True),
                                   0x2F62F0: ((0x1624D0, 0x1624D8, 0x1624E8, 0x1624F0), 2, True),
                                   0x2F6608: ((0x162500, 0x162520, 0x162530, 0x162538), 1, False)})}


def mirrors(r):
    if r.number not in MIRRORS:
        return {}
    texture, blend, repeats, drift, sign, meshes = MIRRORS[r.number]
    found = {}
    for function, ((counts, places, normals, colours), count, away) in meshes.items():
        sizes, (vertices, normals, colours) = r.strips(counts, ((places, '<f4', 3), (normals, '<f4', 3), (colours, 'u1', 4)), count)
        found[function] = [Mirrors(vertices, normals * sign, colours, sizes, r.picture(texture), blend, repeats, away, drift)]
    return found


# l15 and l17/mobys/radial_ripple_mesh.c. {level: {function: (class, its strips' sizes, vertices and uvs, how many strips or 0 where
# the vertices stand there themselves, the scale, the period, how fast the texture goes)}}
RIPPLES = {15: {0x2EAC90: (1408, 0x162080, 0x1620C0, 0x1620D0, 3, 1.0, 1.14, 0.1), 0x2EB108: (1409, 0x162120, 0x1DDBA0, 0x1DDED0, 0, 1.0, 1.14, 0.025),
                0x2EDBE0: (1565, 0x1621B0, 0x1DE860, 0x1DEA88, 0, 0.5, 2.0, 0.1), 0x2EDFC0: (1567, 0x162220, 0x1DF100, 0x1DF520, 0, 1.1, 2.0, 0.1)},
           17: {0x2F04D0: (1405, 0x162210, 0x162230, 0x162238, 2, 1.0, 1.14, 0.1), 0x2F0948: (1406, 0x162280, 0x1DBE20, 0x1DC250, 0, 1.0, 1.14, 0.025),
                0x2F0D08: (1407, 0x1622E0, 0x1DCEE0, 0x1DD100, 0, 1.0, 1.14, 0.025), 0x2F10C8: (1426, 0x162340, 0x1DD760, 0x1DD980, 0, 1.0, 1.14, 0.025)}}
RIPPLE_WAYS = {15: 0x162108, 17: 0x162268}


def ripples(r):
    found = {}
    for function, (number, counts, vertices, uvs, count, scale, period, rate) in RIPPLES.get(r.number, {}).items():
        if count:
            sizes, (vertices, uvs) = r.strips(counts, ((vertices, '<f4', 3), (uvs, '<f4', 2)), count)
        else:
            sizes = r.array(counts, '<i4', 1).tolist()
            vertices, uvs = r.vectors(vertices, sizes[0], 3), r.places(uvs, sizes[0])
        ways = r.array(RIPPLE_WAYS[r.number], '<f4', 4).reshape(2, 2)
        found[function] = [Ripples(thing['position'], vertices, scale, uvs, sizes, (0x40,) * 4, r.picture(0x2D), BLENDED,
                                   0.1, period, rate, ways) for thing in r.objects(number)]
    return found


# l06/mobys/dual_texture_meshes.c and breakable_window.c: (quads, vertices and how many, corners, uvs and how many, normals, centres).
HUNDREDTH = 0.01
PANES = {0x2FD460: (58, 0x1EED30, 0x1EF310, 0x1EF6B0, 0x1EFBE0, 0x1F0560), 0x2FD1A0: (50, 0x1F0900, 0x1F1220, 0x1F1540, None, None),
         0x2FD748: (864, 0x1DBFF0, 0x1DF6F0, 0x1E2CF0, 0x1E4A30, 0x1EB730), 0x300720: (96, 0x1F77B0, 0x1F7EB0, 0x1F84B0, 0x1FA2F0, 0x1FAFF0),
         0x300958: (96, 0x1FB5F0, 0x1FBCF0, 0x1FC2F0, 0x1FD4F0, 0x1FE1F0)}
PANE_VOLUMES = {0x2FD1A0: 0, 0x2FD748: 0x40}     # where class 1062's settings name the boxes a mesh is drawn from
WINDOW_LIFT = 2.8


def panes(r):
    if r.number != 6:
        return {}
    keeper, windows = r.objects(1062), r.objects(1083)
    # A window's first setting tells which of the two meshes it is.
    drawn = {function: keeper for function in (0x2FD460, 0x2FD1A0, 0x2FD748)}
    drawn[0x300720] = [w for w in windows if struct.unpack_from('<i', w['settings'])[0] != 0]
    drawn[0x300958] = [w for w in windows if struct.unpack_from('<i', w['settings'])[0] == 0]
    sheen, second = r.picture(0x15), r.picture(0x2A)
    found = {}
    for function, owners in drawn.items():
        if not owners:
            continue
        count, vertices, pairs, uvs, normals, centres = PANES[function]
        pairs, window = r.pairs(pairs, count), function >= 0x300000
        scale, lift = 1.0 if normals is None else HUNDREDTH, (0, 0, WINDOW_LIFT * window)
        corners = r.vectors(vertices, pairs[..., 0].max() + 1)[pairs[..., 0]] * scale + lift
        faces = None if normals is None else (r.vectors(centres, count) * HUNDREDTH + lift, r.vectors(normals, count))
        layers = [(sheen, BLENDED, rgba(0x20202020), 0.0 if window else 0.5)] + ([] if window else [(second, BLENDED, rgba(0x60FFFFFF), 0.0)])
        boxes = None
        if function in PANE_VOLUMES:
            boxes = r.boxes(struct.unpack_from('<4i', owners[0]['settings'], PANE_VOLUMES[function]))
        found[function] = [Mesh(corners, r.places(uvs, pairs[..., 1].max() + 1)[pairs[..., 1]], layers, faces, boxes)]
    return found


# l18/mobys/lift.c: per kind of mesh the function, quads, vertices, corners and uvs. A lift stands at the height its settings name.
LIFTS = {0: (0x2F2970, 22, 0x1DB030, 0x1DB240, 0x1DB3A0), 1: (0x2F2620, 25, 0x1DA3C0, 0x1DA610, 0x1DA7A0),
         2: (0x2F27C8, 38, 0x1DA8D0, 0x1DAC20, 0x1DAE80)}


def lifts(r):
    found = {}
    for thing in r.objects(1402) if r.number == 18 else ():
        high, low, raised, _a, _b, kind = struct.unpack_from('<2f4i', thing['settings'])
        function, count, vertices, pairs, uvs = LIFTS[kind]
        pairs = r.pairs(pairs, count)
        corners = r.vectors(vertices, pairs[..., 0].max() + 1)[pairs[..., 0]] + (0, 0, 0.0 if raised else low - high)
        found.setdefault(function, []).append(Mesh(corners, r.places(uvs, pairs[..., 1].max() + 1)[pairs[..., 1]],
                                                   [(r.picture(0x2B), BLENDED, rgba(0x40505050), 0.0)], drift=0.05))
    return found


def fields(r):
    """l18/mobys/trespasser_barrier.c, class 1392."""
    things = r.objects(1392) if r.number == 18 else []
    if not things:
        return {}
    layer, spread = r.words(0x1622D0, '2f')
    return {0x2F1FD8: [Field([columns(thing) for thing in things], r.vectors(0x1DA370, 4), r.places(0x1DA350, 4),
                             [rgba(c) for c in r.words(0x1622C8, '2I')], layer, spread, r.picture(0xE), ADDED)]}


def containers(r):
    """shared/enemies/gadgebot_spawn_container.c, class 302: one on the ground at each gadgebot, class 857."""
    base = {6: (0x2D8738, 0x1D3290), 10: (0x2BD280, 0x1D2F90)}.get(r.number)
    if base is None:
        return {}
    function, at = base
    faces = r.pairs(at + 0x390, 42)
    mesh = (r.vectors(at, 57), r.vectors(at + 0xAA0, 57), faces, r.places(at + 0x630, faces[..., 1].max() + 1),
            r.vectors(at + 0xE30, 42), r.vectors(at + 0x800, 42))
    found = [columns(dict(thing, position=place, rotation=(0.0, 0.0, thing['rotation'][2])))
             for thing, place in spawned.on_ground(r, r.objects(spawned.GADGEBOT))]
    glass = Glass(mesh, found, r.picture(0x29), 0x2064, rgba(0x80808080))
    glass.owners = (spawned.GADGEBOT,)
    return {function: [glass]}


def beams(r):
    """l06/mobys/beam_barrier.c, class 1035."""
    things = r.objects(1035) if r.number == 6 else []
    if not things:
        return {}
    scale, = r.words(0x161E0C, 'f')
    return {0x2F6DD0: [Beams(things, r.vectors(0x1DAFD0, 9), r.vectors(0x1DB060, 9), scale, r.words(0x161E08, 'f')[0],
                             [rgba(c) for c in r.words(0x161DF0, '2I')], r.picture(0xE), ADDED)]}


def bolts(r):
    """shared/props/electric_beam.c, class 1224."""
    if r.number != 14 or not r.objects(1224):
        return {}
    colours, uvs = [rgba(c) for c in r.words(0x1620F0, '3I')], r.places(0x1E5FD0, 4)
    return {0x301FA8: [Bolts(strikes(r.program, r.gameplay), colours, uvs, r.picture(r.words(0x1620DC, 'i')[0]))]}


# shared/props/updraft_vent.c (class 1378) and linked_spark_emitter.c (class 78): (the class, which way its layers lie, the function,
# its colours, divisors, cosines, uvs, first and second quad).
SPARKS = {10: ((1378, 1, 0x2E91B8, 0x1DA250, 0x1DA270, 0x1DA2B0, 0x1DA2F0, 0x1DA350, 0x1DA310),),
          15: ((78, 0, 0x2A3138, 0x1CE230, 0x1CE250, 0x1CE290, 0x1CE2D0, 0x1CE330, 0x1CE2F0),),
          17: ((1378, 1, 0x2E9798, 0x1D98A0, 0x1D98C0, 0x1D9900, 0x1D9940, 0x1D99A0, 0x1D9960),
               (78, 0, 0x2A8808, 0x1CE4B0, 0x1CE4D0, 0x1CE510, 0x1CE550, 0x1CE5B0, 0x1CE570))}


def sparks(r):
    found = {}
    for number, side, function, colours, divisors, cosines, uvs, first, second in SPARKS.get(r.number, ()):
        rows = lambda at, kind: r.array(at, kind, 12).reshape(6, 2)
        placed = []
        for thing in r.objects(number):
            matrix = columns(thing)
            if number == 1378:                   # a vent's settings say how wide and high it is
                wide, high = struct.unpack_from('<2f', thing['settings'])
                matrix[:3] *= np.array([wide, 1.0, high])[:, None]
            placed.append(matrix)
        if placed:
            found[function] = [Sparks(placed, r.vectors(first, 4), r.vectors(second, 4), r.places(uvs, 4), r.array(colours, 'u1', 24).reshape(6, 4),
                                      rows(divisors, '<f4').astype(np.float64), rows(cosines, '<i4') != 0, r.picture(0x2C), (0x8068, 0x80A1), side)]
    return found


def belts(r):
    """l16/mobys/conveyor_belt.c, class 471."""
    boxes = r.boxes(struct.unpack_from('<i', thing['settings'], 0x60)[0] for thing in r.objects(471)) if r.number == 16 else []
    if not boxes:
        return {}
    start, end, colour = map(rgba, r.words(0x1619A8, '3I'))
    return {0x2C9CD0: [Belts(boxes, r.vectors(0x1D3030, 4), r.places(0x1D2FF0, 4), r.places(0x1D3010, 4), (start, end), colour,
                             (r.picture(0x13), r.picture(0x10)), BLENDED)]}


def ribbons(r):
    """l16/mobys/linked_pair_ribbons.c, class 552: four bands between the two posts of a group that stand as high."""
    things, pairs = r.objects(552) if r.number == 16 else [], []
    for k, one in enumerate(things):
        other = next((j for j, t in enumerate(things) if j != k and t['group'] == one['group']
                      and abs(t['position'][2] - one['position'][2]) < 0.1), None)
        if other is not None and not any(k in pair or other in pair for pair in pairs):
            pairs.append((k, other))
    if not pairs:
        return {}
    base, corners = r.vectors(0x1D3170, 4), []
    lift, step = r.words(0x1619F8, '2f')
    for one, other in pairs:
        start = np.array(things[one]['position'])
        way = np.array(things[other]['position']) - start
        frame = np.array([way, np.cross(way, (0, 0, 1)), (0, 0, 1)])
        corners += [base @ frame + start + (0, 0, lift + step * k) for k in range(4)]
    return {0x2CF7A8: [Mesh(np.array(corners), r.places(0x1D31B0, 4)[None], [(r.picture(0x13), ADDED, rgba(0x60D02020), 0.0)])]}


def lasers(r):
    """l17/mobys/fleet_beam.c, class 99."""
    things = r.objects(99) if r.number == 17 else []
    if not things:
        return {}
    found = []
    for thing in things:
        _volume, box, speed = struct.unpack_from('<2if', thing['settings'], 0x40)
        other = struct.unpack_from('<i', thing['settings'], 0x68)[0]
        target = r.boxes([box])[0][3] if box >= 0 else np.array(r.placed[other]['position']) if other >= 0 else thing['position']
        found.append((np.array(thing['position']), columns(thing)[0, :3], target, speed))
    return {0x2A95B8: [Lasers(found, r.collision, r.places(0x1E6320, 4), rgba(0x80243278), r.picture(0xE), ADDED)]}


def backdrop(r):
    """l17/mobys/fleet_backdrop.c, class 1772."""
    things = r.objects(1772) if r.number == 17 else []
    if not things:
        return {}
    near, more, share = r.words(0x1623D0, '3f')
    places, ends, widths = [], [], []
    for thing in things:
        width, yaw = (struct.unpack_from('<f', thing['settings'], at)[0] for at in (0x28, 0x44))
        turn, place = thing['rotation'][2], np.array(thing['position'])
        x = place[0] + ((near + more) * math.cos(turn) + near * math.cos(yaw)) / share - 300.0
        places.append(place)
        ends.append(np.array([x, -8000.0, place[2]]))
        widths.append(width)
    floats = lambda at, count: r.array(at, '<f4', count).astype(np.float64)
    pictures = [r.picture(n) for n in (*r.array(0x1DE088, '<i4', 2).tolist(), 0x2F)]
    colours = np.stack([r.array(at, 'u1', 20).reshape(5, 4) for at in (0x1DE010, 0x1DE028)], 1)
    return {0x2F32F0: [Backdrop(places, ends, floats(0x1DE0B8, 2), widths, rgba(r.words(0x1623B8, 'I')[0]), r.places(0x1E6FA0, 4),
                                floats(0x1623C0, 2), floats(0x1DDFF8, 5), colours, floats(0x1DDFE0, 5), floats(0x1DE070, 5), pictures)]}


# {level: (the vendor's function, its tables)}: shared/vendor/vendor.c, class 11.
VENDORS = {1: (0x2BA9C0, 0x1D77E0), 2: (0x2A4F78, 0x1CBDE0), 3: (0x295500, 0x1CB8E0), 4: (0x297248, 0x1CB960), 5: (0x2CEF48, 0x1CBC60),
           6: (0x2B2030, 0x1CBF60), 7: (0x2CE150, 0x1CB860), 8: (0x2ADB20, 0x1CBFE0), 9: (0x2C3250, 0x1CB960), 10: (0x295F28, 0x1CBC60),
           11: (0x2C8F28, 0x1CC1E0), 12: (0x2BCA00, 0x1CBC60), 13: (0x2B12A0, 0x1CBAE0), 14: (0x2AF098, 0x1D86D0), 15: (0x292E80, 0x1CBDE0),
           16: (0x29DEA8, 0x1CBC60), 17: (0x29D198, 0x1CC0E0), 18: (0x2A4AE0, 0x1CC1E0)}


def vendors(r):
    things = r.objects(11)
    if not things or r.number not in VENDORS:
        return {}
    function, at = VENDORS[r.number]
    return {function: [Vendors(things, r.vectors(at, 9), r.places(at + 0x90, 9), r.array(at + 0xD8, 'u1', 36).reshape(9, 4),
                               r.array(at + 0x100, '<i4', 16).reshape(4, 4), [r.picture(n) for n in (0x18, 0x1B, 0xB)])]}


def ships(r):
    things = r.objects(79) if r.number == 5 else []
    if not things:
        return {}
    from nwo.games.ps2 import particles
    ways = spawned.shared(r.level, 'ways', dict)
    own = Ships(len(things), ways, particles.Reader(r.level).joints(79, 3), [rgba(c) for c in r.words(0x161408, '2I')], (r.picture(0x13), r.picture(0xB)))
    return {0x2D6F48: [own], 0x2D7920: []}


LOCKS = {6: (0x307578, 0x1FE8D0), 10: (0x2E7520, 0x1DA110)}              # {level: (the lock's function, its tables)}


def locks(r):
    things = [thing for thing in r.objects(1302) if struct.unpack_from('<i', thing['settings'])[0] != -1]
    if not things or r.number not in LOCKS:
        return {}
    function, at = LOCKS[r.number]
    return {function: [Locks(things, r.vectors(at, 9), r.places(at + 0x90, 9), r.array(at + 0xD8, 'u1', 36).reshape(9, 4),
                             r.array(at + 0x100, '<i4', 16).reshape(4, 4), [r.picture(n) for n in (0x18, 0x1B)])]}


# {level: (the ball's function, its tables)}: shared/pickups/nanotech_ball.c, class 806. A nanotech crate, class 501, makes one.
BALLS = {0: (0x2D9810, 0x1E14C0), 1: (0x301C00, 0x1FBE20), 2: (0x2E4280, 0x1D3F90), 3: (0x2D2B20, 0x1D2D90), 4: (0x2DB9A0, 0x1D3BD0),
         5: (0x30B820, 0x1D3130), 6: (0x2E80C0, 0x1D5680), 7: (0x304180, 0x1D75A0), 8: (0x2FB390, 0x1E9F60), 9: (0x2FAAC0, 0x200940),
         10: (0x2CBC00, 0x1D4740), 11: (0x301F58, 0x1D4310), 12: (0x2F9A70, 0x1F5CE0), 13: (0x2FC650, 0x1D4340), 14: (0x2F5B70, 0x1E07F0),
         15: (0x2DD048, 0x1D3D10), 16: (0x2D83C0, 0x1D3230), 17: (0x2DB4F0, 0x1D4030), 18: (0x2E39A0, 0x1D4370)}


def balls(r):
    things = r.objects(501)
    if not things or r.number not in BALLS:
        return {}
    function, at = BALLS[r.number]
    shorts = lambda place, count: r.array(place, '<i2', count * 4).reshape(count, 4).astype(int)
    return {function: [Balls(things, (r.vectors(at, 290), r.places(at + 0x1220, 290), r.array(at + 0x1B30, 'u1', 1160).reshape(-1, 4)),
                             r.vectors(at + 0x1FC0, 96)[shorts(at + 0x25C0, 32)], r.vectors(at + 0x26C0, 16)[shorts(at + 0x27C0, 4)],
                             [r.picture(n) for n in (0x15, 0xB, 0x15)])]}


LAMPS = {5: 0x31CF58, 14: 0x308150}      # shared/props/breakable_lamp.c, class 1511


def lamps(r):
    things = r.objects(1511)
    if not things or r.number not in LAMPS:
        return {}
    colours = np.array([[*thing['settings'][0x6C:0x70]] for thing in things], np.uint8)
    return {LAMPS[r.number]: [Lights(np.array([columns(thing)[2, :3] * 4.0 + thing['position'] for thing in things]),
                                     np.array([struct.unpack_from('<f', thing['settings'], 0x70)[0] for thing in things]), colours,
                                     np.array([thing['settings'][0x67] != 0 for thing in things]), r.picture(0xB))]}


SEARCHLIGHTS = {5: (0x30C220, 0x1D67B0), 7: (0x3048B0, 0x1DAC20)}        # shared/props/lamp.c, class 823


def searchlights(r):
    things = r.objects(823)
    if not things or r.number not in SEARCHLIGHTS:
        return {}
    from nwo.games.ps2 import ambient, particles
    (function, at), found, own = SEARCHLIGHTS[r.number], ambient.movements(r.level)[0], {id(thing) for thing in things}
    ways = [found[i] for i, thing in enumerate(r.placed) if id(thing) in own]
    return {function: [Searchlights(ways, particles.Reader(r.level).joints(823, 1)[0], r.vectors(at + 0x20, 4), r.vectors(at + 0x60, 4),
                                    r.places(at, 4), (rgba(0x40807070), rgba(0x804040)), r.picture(0x13))]}


FIRES = {0: (0x2D73E8, 0x1E11A0, 0x1619A8), 1: (0x2FE080, 0x1FA840, 0x161CA0), 14: (0x2F3448, 0x1E04D0, 0x161D40)}


def fires(r):
    """shared/props/particle_spawner_smoke_fire.c, class 760."""
    if r.number not in FIRES:
        return {}
    function, at, lit = FIRES[r.number]
    pairs = lambda place: r.array(place, '<f4', 24).reshape(12, 2).astype(np.float64)
    tables = (r.vectors(at, 4), r.places(at + 0x40, 4), r.vectors(at + 0x60, 12), r.vectors(at + 0x120, 12),
              r.array(at + 0x1E0, '<i4', 24).reshape(6, 4), pairs(at + 0x240)[:, ::-1], pairs(at + 0x2A0)[:, ::-1], r.array(lit, 'u1', 12).astype(int))
    found = []
    for thing in r.objects(760):
        q = thing['settings']
        count, box = struct.unpack_from('<hi', q, 2)
        if box < 0:
            continue
        box, floats = r.boxes([box])[0], struct.unpack_from('<6f', q, 8)
        extra, smokes = struct.unpack_from('<2h', q, 0x40)
        size = np.linalg.norm(box[:3], axis=1)
        found.append(dict(place=thing['position'], box=box, count=count, extra=extra, speed=floats[:2], wide=floats[2:4], high=floats[4:6],
                          colour=[*q[0x3C:0x3F]], bed=not smokes, reach=max(size[:2]), tall=struct.unpack_from('<f', q, 0x4C)[0],
                          deep=size[2] / 2, mesh_alpha=q[0x5C], mesh_colour=[*q[0x5D:0x60]],
                          textures=[r.picture(n + 0x28) for n in struct.unpack_from('<2i', q, 0x54)]))
    return {function: [Fires(found, tables)]} if found else {}


def screens(r):
    """l08/mobys/flickering_mesh_effect.c, class 671."""
    sheets, textures = [], set()
    for thing in r.objects(671) if r.number == 8 else ():
        own = thing['settings']
        wide, high, nx, ny, flags, texture, frames = struct.unpack_from('<2f2BH2B', own)
        waves, (left, right) = struct.unpack_from('<4f', own, 0x1C) + struct.unpack_from('<2f', own, 0x78), struct.unpack_from('<2f', own, 0x80)
        if max(map(abs, waves)) > 1e-3 or left or right or frames > 1 or not flags & 1:
            raise ValueError('a screen of fire waves or changes its picture')
        across, down = np.meshgrid(np.linspace(0, 1, nx + 1), np.linspace(0, 1, ny + 1))
        arch = np.sqrt(np.maximum(np.sin(across * math.pi), 0))
        foot = np.array([(wide * (across - 0.5)).ravel(), np.zeros(across.size), ((0.01 + high * arch) * (1 - down)).ravel()]).T
        by_u, by_v = struct.unpack_from('<2f', own, 0x158)
        strength = (1 - by_u + by_u * arch ** 3) * (1 - by_v + by_v * down)
        with np.errstate(divide='ignore'):
            alphas = own[0x13] // np.clip(np.floor(1 / strength), 1, 1e6)
        red, blue, green = own[0x10:0x13]
        colours = np.concatenate([np.full((across.size, 3), (red, green, blue)), alphas.reshape(-1, 1)], 1)
        counts, moves = struct.unpack_from('<2f', own, 0x70), struct.unpack_from('<6f', own, 0x40)
        uvs = np.stack([across.ravel() / (counts[0] or 1), down.ravel() / (counts[1] or 1)], -1)
        first = (np.arange(nx) + np.arange(ny)[:, None] * (nx + 1)).ravel()
        faces, place = first[:, None] + (0, 1, nx + 1, nx + 2), np.array(thing['position'])
        sheets.append((foot[faces] @ columns(thing)[:3, :3] + place, uvs[faces], colours[faces], place, (moves[:3], moves[3:])))
        textures.add(texture)
    return {0x2F5E58: [Screens(sheets, r.picture(textures.pop()))]} if sheets else {}


def arcs(r):
    """[the ``Lightning`` of a level], one for the arc and its sparks."""
    things = r.objects(684) if r.number == 14 else []

    def make():
        path = spawned.path(r.gameplay, struct.unpack_from('<i', things[0]['settings'])[0])
        return Lightning(path, (None, None), (rgba(0x7F7F7F), rgba(0x7F4040)))
    return [spawned.shared(r.level, 'lightning', make)] if things else []


def lightning(r):
    """l14/mobys/path_lightning_controller.c, class 684."""
    found = arcs(r)
    for arc in found:
        arc.textures = r.picture(0x2D), r.picture(0x2C)         # of whoever draws it
    return {0x2EDC18: found} if found else {}


def ship(r):
    """shared/vehicles/veldin_ship.c, class 530: the glass of Ratchet's ship."""
    things = r.objects(530) if r.number == 0 else []
    if not things:
        return {}
    faces = r.array(0x1DEE10, '<i2', 74 * 12).reshape(74, 4, 3).astype(int)
    frames = [spawned.Joints(r, [thing], 0).frames(0.0)[0] for thing in things]
    return {0x2D19B0: [Glass((r.vectors(0x1DE7B0, 102), r.vectors(0x1DF9A0, 102), faces, None, None, None), frames, r.picture(0x15), BLENDED,
                             rgba(0x50807060))]}


MAKERS = (mirrors, ripples, panes, lifts, fields, containers, beams, bolts, sparks, belts, ribbons, lasers, backdrop, vendors, locks, ships, balls, lamps,
          searchlights, fires, screens, lightning, ship)


def parts(level, pictures, only=None):
    """({function: the parts drawn instead of it}, notes) of a level."""
    r, found, notes = Reader(level, pictures), {}, []
    r.only = only
    from nwo.games.ps2 import nearby
    for make in (*MAKERS, *nearby.MAKERS):
        try:
            found.update(make(r))
        except (ValueError, IndexError, KeyError, StopIteration, struct.error) as error:
            notes.append(f'{make.__name__} left out: {error}')
    return found, notes


def made(level, only=None):
    """([the ``Glows`` of a level], {name: RGBA picture}, notes). ``only``: as ``Reader`` has it."""
    pictures = liquids.Pictures(level)
    found, notes = parts(level, pictures, only)
    return [Glows([part for group in found.values() for part in group])] if found else [], pictures.named, notes


def drawn(level):
    """Where a level's program draws what is drawn here instead."""
    if not liquids.supported(level):
        return ()
    try:
        return tuple(parts(level, liquids.Pictures(level))[0])
    except ValueError:                   # another build of the level
        return ()
