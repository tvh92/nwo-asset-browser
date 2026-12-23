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

    def __init__(self, parts):
        self.parts = parts

    def step(self, ticks, eye, forward):
        for part in self.parts:
            part.step(ticks, eye, forward)

    def frame(self, eye, forward):
        eye, forward = np.asarray(eye, np.float64), np.asarray(forward, np.float64)
        found = [batch for part in self.parts for batch in part.batches(eye, forward) if len(batch[0])]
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
    time = 0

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


class Containers(Part):
    """shared/enemies/gadgebot_spawn_container.c: the glass of the boxes the gadgebots stand in. It shows its surroundings when
    the camera is near."""

    NEAR = 16.0

    def __init__(self, mesh, columns, texture, blend, colour):
        self.mesh, self.columns, self.state, self.colour = mesh, columns, (texture, blend), colour

    def batches(self, eye, _forward):
        vertices, normals, faces, uvs, centres, facing = self.mesh
        for matrix in self.columns:
            turn, place = matrix[:3, :3], matrix[3, :3]
            world_vertices = vertices @ turn + place
            shown = ((centres @ turn + place - eye) * (facing @ turn)).sum(1) <= 0
            corners = faces[shown]
            if (np.abs(place - eye)[:2] < self.NEAR).all():
                # The game leaves the normals a tenth long, so the picture hardly depends on them.
                around = unit(world_vertices - eye)
                short = unit(normals @ turn) * 0.1
                seen = unit(around - 2 * (around * short).sum(-1, keepdims=True) * short)
                high = np.sqrt(np.maximum(2 * (seen[:, 2:] + 1), 1e-9))
                places = (seen[:, :2] / (2 * high) + 0.5)[corners[..., 0]]
            else:
                places = uvs[corners[..., 1]]
            yield quads(world_vertices[corners[..., 0]], places, self.colour, *self.state)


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
    place it goes to or None, its speed)]."""

    REACH, BEHIND, BREATH = 13.0, 0.2, 29 / 0.5      # the last: its model's first clip lasts 29 frames, half a frame a tick
    START = 2                                        # and has played for so long when the level starts

    def __init__(self, beams, collision, uvs, colour, texture, blend):
        self.beams, self.collision, self.uvs, self.colour, self.state = beams, collision, uvs, colour, (texture, blend)
        self.still = [target is None and self.end(place, way) for place, way, target, _speed in beams]

    def end(self, place, way):
        share = self.collision.line(place, place + way * self.REACH) if self.collision else None
        return place + way * self.REACH * (1.0 if share is None else share)

    def batches(self, eye, _forward):
        starts, ends = [], []
        for (place, way, target, speed), end in zip(self.beams, self.still):
            if target is not None:
                far = np.linalg.norm(target - place)
                gone = self.time * TICK * speed / max(far, 1e-6) % 2.0
                place = place + (target - place) * min(gone, 2.0 - gone)
                end = self.end(place, way)
            starts.append(place - way * self.BEHIND)
            ends.append(end)
        if not starts:
            return
        starts, ends = np.array(starts), np.array(ends)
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


# -- what the parts are made of, read from the disc ----------------------------------------------------------

class Reader:
    """A level's program, its placed objects and its pictures."""

    def __init__(self, level, pictures):
        self.level, self.number, self.program, self.picture = level, level.number, liquids.Program(level), pictures
        self.gameplay = level.gameplay()
        self.placed = liquids.objects(self.gameplay)
        self.array, self.words = self.program.array, self.program.words
        at = struct.unpack_from('<i', level.index, 0x14)[0]
        self.collision = effects.Collision(level.block(at)) if at > 0 else None

    def objects(self, *numbers):
        return [thing for thing in self.placed if thing['number'] in numbers]

    def boxes(self, indices):
        """The (4, 3) matrices of the gameplay file's boxes of these numbers; a negative one names none."""
        table = world._table(self.gameplay, liquids.BOXES, 0x80)
        return [np.frombuffer(table[k].tobytes(), '<f4', 16).reshape(4, 4)[:, :3].astype(float) for k in indices if 0 <= k < len(table)]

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
    return {function: [Containers(mesh, found, r.picture(0x29), 0x2064, rgba(0x80808080))]}


def beams(r):
    """l06/mobys/beam_barrier.c, class 1035."""
    things = r.objects(1035) if r.number == 6 else []
    if not things:
        return {}
    scale, = r.words(0x161E0C, 'f')
    return {0x2F6DD0: [Beams(things, r.vectors(0x1DAFD0, 9), r.vectors(0x1DB060, 9), scale, r.words(0x161E08, 'f')[0],
                             [rgba(c) for c in r.words(0x161DF0, '2I')], r.picture(0xE), ADDED)]}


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
        for thing in r.objects(number):
            size = (1.0, 1.0, 1.0)
            if number == 1378:
                wide, high = struct.unpack_from('<2f', thing['settings'])
                size = wide, 1.0, high
            found.setdefault(function, []).append(Sparks(
                [columns(thing)], r.vectors(first, 4) * size, r.vectors(second, 4) * size, r.places(uvs, 4),
                r.array(colours, 'u1', 24).reshape(6, 4), rows(divisors, '<f4').astype(np.float64), rows(cosines, '<i4') != 0,
                r.picture(0x2C), (0x8068, 0x80A1), side))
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
        target = r.boxes([box])[0][3] if box >= 0 else np.array(r.placed[other]['position']) if other >= 0 else None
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


MAKERS = mirrors, ripples, panes, lifts, fields, containers, beams, sparks, belts, ribbons, lasers, backdrop
