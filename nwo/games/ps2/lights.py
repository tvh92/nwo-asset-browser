"""The point lights that the objects of Ratchet & Clank's levels hold while nobody plays, made without running the game.

Written by hand from Lombyte's decompilation of this very disc (https://github.com/lombyte-project/Lombyte, GPL-3.0); the
comments name its files, from ``src/overlays/``. Their settings are in the gameplay file. A light is (place, radius, colour, how
much of it falls on what faces away), as the game's bank has it.

The game has eight, given to who asks first; an object asks when Ratchet or the camera is near, and gives its light back when they
leave. Here every object holds its light all the time, under its own rules for the camera, and ``live_effects`` gives the eight
to those whose reach is nearest to it.

Everything is in the games' axes (Z up) and steps in ticks of 1/60 s, as in ``effects``.
"""
from __future__ import annotations

import math
import struct

import numpy as np

from nwo.games.ps2 import attacks, glows, liquids, particles, spawned, world
from nwo.games.ps2.effects import TICK, _ORDER


def inside(eye, box):
    """Whether ``eye`` is in a box: the (4, 3) matrix of a cube from -1 to 1."""
    return box is None or np.abs(np.linalg.solve(np.transpose(box[:3]), eye - box[3])).max() <= 1


class Flicker:
    """shared/props/flickering_point_light.c, class 1504: goes from one of a few colours to another in a time of its choice, while
    the camera is within ``reach`` of it in the ground's plane. ``box``: where the camera must be, or None."""

    def __init__(self, place, colours, times, reach, radius, back, box, random):
        self.place, self.colours, self.times, self.reach, self.radius, self.back, self.box = place, colours, times, reach, radius, back, box
        self.random, self.old, self.new, self.left, self.length, self.late = random, 0, 0, 0, 1, False

    def tick(self, eye):
        away = math.hypot(*(self.place - eye)[:2])
        if away >= self.reach or not inside(eye, self.box):
            return None
        self.left -= 1
        if self.left <= 0:
            self.length = self.left = int(self.random.integers(self.times[0], self.times[1] + 1))
            self.old, self.late = self.new, not self.late
            self.new = (self.new + int(self.random.integers(1, len(self.colours)))) % len(self.colours)
        share = math.sin((self.length - self.left) / self.length * math.pi / 2 + (math.pi / 2 if self.late else 0))
        share = 1 - share if self.late else share
        colour = self.colours[self.old] + (self.colours[self.new] - self.colours[self.old]) * share
        return self.place, self.radius, colour * min(1.0, (self.reach - away) / (self.reach / 4)), self.back


class Runner:
    """l10/mobys/path_spark_emitter.c, class 947: a spark that runs along a wire, and again two seconds later."""

    RADIUS, COLOUR = 3.0, np.array([1.0, 1.0, 0.5])

    def __init__(self, wire):
        self.wire, self.now = wire, 0

    def tick(self, _eye):
        since = self.wire.run(self.now)[1]
        return (self.wire.along(since * self.wire.SPEED), self.RADIUS, self.COLOUR, 0.0) if 1 <= since <= self.wire.ticks else None


class Flashes:
    """rendering/effects/explosion_light.c, class 639, as an explosion of ``spawned.Vessels`` sets it off: each colour rises to its most,
    then falls. ``numbers``: per colour where it starts, its most and its least, and what it gains and loses a tick, in hundredths."""

    LASTS = 60

    def __init__(self, vessels, lane, numbers, above, radius=7.0):
        self.vessels, self.lane, self.above, self.radius, self.now = vessels, lane, above, radius, 0
        value, rising, self.colours = numbers[:, 0] / np.float32(100), np.ones(3, bool), []
        most, least, gain, loss = numbers[:, 1:].T / np.float32(100)
        for _ in range(self.LASTS):
            self.colours.append(value.astype(float))
            value = np.where(rising, value + gain, value - loss)
            top = rising & (value >= most)
            value, rising = np.maximum(np.where(top, most, value), least), rising & ~top

    def tick(self, _eye):
        for lane, _number, since, place in self.vessels.bursts(self.now):
            if lane == self.lane and since < self.LASTS and self.colours[int(since)].any():
                return place + self.above, self.radius, self.colours[int(since)], 0.0
        return None


class Shocks:
    """shared/props/electric_water.c, class 655: the light of the sparks over electric water, each tick at another place of the line
    of them that is nearest to the camera. The game starts them again every two seconds without a pause; it shows them only from
    within ``box``."""

    RADIUS, COLOUR = 8.0, np.array([1.0, 1.0, 0.5])

    def __init__(self, lines, box, random):
        self.lines, self.box, self.random = lines, box, random

    def tick(self, eye):
        if not inside(eye, self.box):
            return None
        line = min(self.lines, key=lambda line: np.linalg.norm(line[0] - eye))
        return line[int(self.random.integers(0, len(line) - 1))], self.RADIUS, self.COLOUR, 0.0


class Lights:
    """The lights of a level as one effect of ``effects``' kind, which draws nothing."""

    def __init__(self, sources):
        self.sources, self.lit, self.level_time = sources, [], None     # the viewer's level time in seconds

    def step(self, ticks, eye, _forward):
        end = round((self.level_time or 0.0) / TICK)
        for now in range(end - ticks + 1, end + 1):
            for source in self.sources:
                source.now = now
            self.lit = [light for light in (source.tick(eye) for source in self.sources) if light]

    def frame(self, _eye, _forward):
        return dict(particles.NOTHING, particles=None)

    def lights(self):
        """[(place in the viewer's axes, radius, colour, back factor)]."""
        return [(np.asarray(place)[_ORDER].tolist(), float(radius), np.asarray(colour).tolist(), float(back))
                for place, radius, colour, back in self.lit]


def made(level):
    """[the lights of a level], or []."""
    if not liquids.supported(level):
        return []
    liquids.Program(level)   # the classes are these in the known build only
    gameplay, random, found = level.gameplay(), np.random.default_rng(1), []
    boxes = None

    def box(number):
        nonlocal boxes
        if boxes is None:
            boxes = world._table(gameplay, liquids.BOXES, 0x80)
        return np.frombuffer(boxes[number].tobytes(), '<f4', 16).reshape(4, 4)[:, :3].astype(float)
    for thing in liquids.objects(gameplay):
        number, own, place = thing['number'], thing['settings'], np.array(thing['position'])
        if number == 1504:
            count = struct.unpack_from('<i', own, 0x58)[0]
            within, _holder = struct.unpack_from('<2i', own, 0x80)
            if 2 <= count <= 4:   # as the game: one alone does nothing
                colours = np.frombuffer(own, '<f4', count * 4).reshape(-1, 4)[:, :3] / 256
                found.append(Flicker(place, colours, struct.unpack_from('<2i', own, 0x50), *struct.unpack_from('<2f', own, 0x5C),
                                     struct.unpack_from('<f', own, 0x4C)[0], box(within) if within >= 0 else None, random))
        elif number == 655:
            lines = [[box(k)[3] for k in line if k >= 0] for line in struct.iter_unpack('<8i', own[0x90:0xF0])]
            within = struct.unpack_from('<i', own, 0x124)[0]
            if any(len(line) > 1 for line in lines):
                found.append(Shocks([line for line in lines if len(line) > 1], box(within) if within >= 0 else None, random))
    found += [Runner(wire) for wire in spawned.wires(particles.Reader(level))]
    if level.number in FLASH:
        r, at = glows.Reader(level, None), FLASH[level.number]
        numbers, above = r.array(at + 0x11, 'u1', 15).reshape(3, 5).astype(np.float32), r.array(at, '<f4', 3).astype(float)
        bursting = [(vessels, 7.0) for vessels in spawned.vessels(r)] + [(own, 15.0) for own in attacks.rockets(r)]
        bursting += [(blast, 15.0) for raid in attacks.raids(r) for blast in raid.blasts]
        found += [Flashes(source, lane, numbers, above, radius) for source, radius in bursting for lane in range(len(source.ends))]
    return [Lights(found)] if found else []


FLASH = {8: 0x1B0A50, 15: 0x1B0850}     # default_explosion_flash_descriptor in a level's program

# {level: the functions of these classes}: a recording leaves them out, class 655's aside, which draws its sparks as well.
MADE = {1: (0x30B618,), 6: (0x308868,)}


def drawn(level):
    """Where a level's program holds the lights that are made here."""
    return MADE.get(level.number, ()) if liquids.drawn_here(level) else ()
