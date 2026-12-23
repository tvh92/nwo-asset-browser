"""The particles of Ratchet & Clank's levels, made as the level is shown and without running the game: the engine that moves them,
and the objects that give them off while nobody plays.

Written by hand from Lombyte's decompilation of this very disc (https://github.com/lombyte-project/Lombyte, GPL-3.0); the
comments name its files, from ``src/overlays/``. OpenRAC's notes (https://github.com/OpenRAC/OpenRAC,
``docs/engine/systems/PARTICLES.md``) describe the pool and its records. An update function here does to all particles of a kind
what the game's does to one, on records laid out as the game's, so the two can be compared bit by bit. What an object gives off is
read from the disc: its settings in the gameplay file, and the numbers its class keeps in the level's program (``liquids.Program``,
so for one build only).

The game gives off particles near its camera, and in view of it. Here a camera flies about, so every object does whose particles
could be seen: within the distance at which they have faded out, and in any direction. More than ``LIMIT`` at once draw in that
distance. Ratchet himself is nowhere: what waits for him does nothing.

Everything is in the games' axes (Z up) and steps in ticks of 1/60 s, as in ``effects``.
"""
from __future__ import annotations

import math
import struct

import numpy as np

from nwo.games.ps2 import liquids, world
from nwo.games.ps2.effects import TICK, _ORDER

UNIT = 210000.0                # a particle's stored size for one unit
LIMIT = 6000                   # living particles from which on the emitters furthest away stop; the game's pool holds 2048
MARGIN = 16.0                  # emitters start this much before their particles come in sight
JUMP, WARM_UP = 40.0, 150      # a camera moved further than this was put there: the ticks run at once, so particles are there
FLAT = 1                       # the draw kind of a quad in the ground's plane; 0 faces the camera
ADDED, BLENDED = 0x44, 0x48    # as the game stores them: 0x44 adds to the picture
NOTHING = dict(positions=np.zeros((0, 3), np.float32), uvs=np.zeros((0, 2), np.float32), colours=np.zeros((0, 4), np.uint8), runs=[])


# -- the game's small functions -------------------------------------------------------------------------------------

def timer(values):
    """Count timers down in place; which of them ran out. One that stands at 0 runs out at once."""
    out = values <= 1
    values[:] = np.maximum(values, 1) - 1
    return out


def tween(a, b, share):
    """The colours (numbers of four bytes) a ``share`` of the way from ``a`` to ``b``, rounded down."""
    a, b, out = np.asarray(a, np.uint32), np.asarray(b, np.uint32), 0
    for shift in (0, 8, 16, 24):
        one, two = ((x >> np.uint32(shift) & np.uint32(255)).astype(np.float32) for x in (a, b))
        byte = (one + (two - one) * np.asarray(share, np.float32)).astype(np.int32) & 255
        out = out | byte.astype(np.uint32) << np.uint32(shift)
    return out


def unpack(words):
    """(n, 3) velocities from the numbers of four bytes they are packed in: three with a common scale."""
    parts = words[:, None] >> np.array([0, 8, 16, 24], np.uint32) & 255
    return ((parts[:, :3].astype(np.float32) - 127) * (parts[:, 3:].astype(np.float32) * np.float32(0.0001))).astype(np.float32)


def pack(vectors):
    scale = np.clip((np.abs(vectors).max(axis=1) * 10000 / 63).astype(np.int64), 1, 255)
    parts = (vectors / (scale[:, None] * 0.0001) + 127).astype(np.int64) & 255
    return (parts[:, 0] | parts[:, 1] << 8 | parts[:, 2] << 16 | scale << 24).astype(np.uint32)


def along(vectors, lengths):
    """The vectors at other lengths."""
    size = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.where(size > 0, size, 1) * np.reshape(lengths, (-1, 1))


def turned(rotations):
    """(n, 3, 3) rows of the matrices of an object's rotation: a vector times one is that vector on the object."""
    rotations = np.reshape(rotations, (-1, 3))
    return world.euler_columns(np.zeros_like(rotations), rotations, np.ones(len(rotations)))[:, :3, :3]


def alpha(colours, values):
    return colours & np.uint32(0xFFFFFF) | (np.asarray(values).astype(np.int64) & 255).astype(np.uint32) << np.uint32(24)


# -- the records ----------------------------------------------------------------------------------------------------

class Rows:
    """Particles of one kind as the game keeps them, 16 words each. ``b``, ``h``, ``i`` and ``f`` are the same memory as bytes, halves,
    whole numbers and floats."""

    def __init__(self, words):
        self.w = np.ascontiguousarray(words, '<u4').reshape(-1, 16)
        self.b, self.h, self.i, self.f = (self.w.view(kind) for kind in ('u1', '<i2', '<i4', '<f4'))

    def __len__(self):
        return len(self.w)

    colour = property(lambda self: self.w[:, 1])
    spin = property(lambda self: self.b[:, 8])
    life = property(lambda self: self.h[:, 5])
    size = property(lambda self: self.f[:, 3])
    position = property(lambda self: self.f[:, 4:7])


def reach(byte):
    """The distance at which particles with this byte 9 have faded out."""
    return min((byte >> 4) * 32.0, 500.0)


# -- how each kind moves: rendering/effects/ update_three_phase_effect_particle.c, particles.c, register_part_types.c ----------------
# A function changes the rows of its kind and gives which of them are over.

def splash(p, e):
    """Kind 1, update_timed_effect_particle: a drop's splash, whose picture and alpha follow its age."""
    p.colour[:] = alpha(p.colour, p.life.astype(np.int64) * p.i[:, 8] // 27)
    over = timer(p.life)
    pictures = np.array(e.pictures(1), np.uint8)
    p.b[:, 2] = pictures[np.minimum((27 - p.life.astype(np.int64)) * 9 // 27, len(pictures) - 1)]
    return over


def phases(p, colours):
    """What kinds 2 and 71 share: (how far each has moved, its colour, whether it is in its third part, what is left of the part).
    First ``colours[0]`` comes in, then it goes over to ``colours[1]``, then that goes out."""
    first, second = p.h[:, 24] != 0, (p.h[:, 24] == 0) & (p.h[:, 25] != 0)
    length = np.where(first, p.h[:, 24], np.where(second, p.h[:, 25], p.h[:, 26]))
    left = (p.life / np.maximum(length, 1)).astype(np.float32)
    one, two = unpack(p.w[:, 8]), unpack(p.w[:, 9])
    step = np.where(first[:, None], one, np.where(second[:, None], two + (one - two) * left[:, None], two))
    start, end = colours
    clear = np.uint32(0xFFFFFF)
    colour = np.where(first, tween(start & clear, start, 1 - left), np.where(second, tween(end, start, left), tween(end & clear, end, left)))
    return first, second, left, step, colour


def next_phase(p, first, second):
    due = timer(p.life)
    for now, word in ((first & due, 24), (second & due, 25)):
        p.h[now, word] = 0
        p.life[now] = p.h[now, word + 1]
    return due & ~first & ~second


def spark(p, e):
    """Kind 2, update_three_phase_effect_particle: sparks, smoke, gas."""
    p.spin[:] += e.tick & 1
    first, second, left, step, colour = phases(p, (p.w[:, 10], p.w[:, 11]))
    p.position[:] += step
    one, two = p.h[:, 27].astype(np.float32), p.h[:, 28].astype(np.float32)
    p.size[:] = np.where(first, one, np.where(second, (one - two) * left + two, two)) * 1000
    p.colour[:] = colour
    return next_phase(p, first, second)


def seeking(p, _e):
    """Kind 71, update_three_phase_motion_alpha_fade_particle, away from Ratchet: near him it changes colour and goes to him."""
    p.spin[:] += _e.tick & 1
    first, second, _left, step, colour = phases(p, (p.w[:, 10], p.w[:, 10]))
    p.position[:] += step
    p.colour[:] = colour
    return next_phase(p, first, second)


def driven(p, e):
    """Kind 6, update_colliding_effect_particle: what class 27 makes, by the settings of the object it came from. None on the disc
    asks for the function's collisions (1) or for a pull that turns with the object (0x8000)."""
    s, data = e.sources[p.i[:, 11]], p.b
    flags = s.view('<u4')[:, 0x70 // 4]
    has = lambda bit: flags & bit != 0
    p.position[:] += p.f[:, 8:11]
    shade, colour = has(2), 0
    for k in range(3):
        value = (data[:, 4 + k].astype(np.int32) << 8 | data[:, 0x38 + k]).astype(np.float32) / np.float32(65535)
        value += np.where(data[:, 0x3B] & 0x10 << k, -1, 1) * s[:, 0x4C // 4 + k]
        for bit, at, over in ((0x100, 0x64, np.greater), (0x10, 0x58, np.less)):
            edge = s[:, at // 4 + k]
            past = over(value, edge)
            value = np.where(past, edge, value)
            data[:, 0x3B] ^= np.where(shade & past & has(bit << k), 0x10 << k, 0).astype(np.uint8)
        data[shade, 0x38 + k] = ((value * np.float32(65535)).astype(np.int32) & 255)[shade]
        colour = colour | ((value * np.float32(255)).astype(np.int32) & 255) << 8 * k
    fade = (p.f[:, 12] * np.float32(255)).astype(np.int32) & 255
    whole = (colour | fade << 24).astype(np.uint32)
    p.colour[:] = np.where(shade, whole, np.where(has(4), alpha(p.colour, fade), p.colour))
    value = p.f[:, 12] + np.where(data[:, 0x3B] & 0x80, -1, 1) * s[:, 0x38 // 4]
    for bit, at, over in ((0x800, 0x48, np.greater), (0x80, 0x44, np.less)):
        edge = s[:, at // 4]
        past = over(value, edge)
        value = np.where(past, edge, value)
        data[:, 0x3B] ^= np.where(has(4) & past & has(bit), 0x80, 0).astype(np.uint8)
    p.f[:, 12] = np.where(has(4), value, p.f[:, 12])
    p.spin[:] = (p.f[:, 13] * np.float32(255)).astype(np.int64) & 255
    pulled = p.f[:, 8:11] + s[:, :3]
    speed = np.linalg.norm(pulled, axis=1)
    pulled = np.where((speed > s[:, 0x40 // 4])[:, None], along(pulled, s[:, 0x40 // 4]), pulled)
    p.f[:, 8:11] = np.where(has(8)[:, None], pulled, p.f[:, 8:11])
    p.size[:] = np.minimum(np.maximum(p.size + s[:, 0x30 // 4], s[:, 0x74 // 4]), s[:, 0x78 // 4])
    p.f[:, 13] += s[:, 0x34 // 4]
    out = ((p.position < s[:, 4:7]) | (p.position > s[:, 8:11])).any(axis=1)
    return timer(p.life) | out | (p.f[:, 12] <= 0)


def ageing(p, _e):
    """Kinds 41 and 59, tick_finite_effect_particle_lifetime and update_timed_hero_relative_particle: they stay where they are."""
    return timer(p.life)


def drifting(p, _e):
    """Kind 60, update_moving_hero_relative_alpha_fade_particle, not tied to Ratchet."""
    p.position[:] += p.f[:, 8:11]
    out = ((p.position < 2) | (p.position > 1021)).any(axis=1)
    over = timer(p.life) | out
    left = p.life.astype(np.float32)
    p.colour[:] = tween(p.colour & np.uint32(0xFFFFFF), p.colour, (left - 1) / np.maximum(left, 1))
    return over


UPDATES = {1: splash, 2: spark, 6: driven, 41: ageing, 59: ageing, 60: drifting, 71: seeking}


# -- the engine -----------------------------------------------------------------------------------------------------

class Particles:
    """All particles of a level. ``emitters``: what gives them off; ``pictures(kind)``: the particle textures of a kind."""

    weather = True   # drawn with the particles

    def __init__(self, emitters, pictures, seed=1):
        self.random, self.tick, self.pictures = np.random.default_rng(seed), 0, pictures
        self.emitters, self.living, self.new = emitters, {}, {}
        self.sources = np.zeros((0, 32), np.float32)
        self.eye, self.share = None, 1.0
        for emitter in emitters:
            emitter.start(self)

    def __len__(self):
        return sum(map(len, self.living.values()))

    def make(self, kind, count, *, colour, life, size, position, far, near=1.0, blend=ADDED, texture=None, spin=0, draw=0):
        """``count`` new particles of a kind, with the fields all kinds share; their rows, for the others."""
        rows = Rows(np.zeros((count, 16), '<u4'))
        rows.b[:, 0], rows.b[:, 1], rows.b[:, 3] = kind, draw, blend
        rows.b[:, 2] = self.pictures(kind)[0] if texture is None else texture
        rows.b[:, 9] = int(near * 4) + int(far // 32) * 16
        rows.colour[:], rows.size[:], rows.position[:] = colour, size, position
        rows.spin[:], rows.life[:] = spin, life
        self.new.setdefault(kind, []).append(rows.w)
        return rows

    def _move(self, forward):
        self.tick += 1
        for emitter in self.emitters:
            away = np.linalg.norm(emitter.places - self.eye, axis=1)
            on = np.flatnonzero(away < emitter.reach * self.share + MARGIN)
            if len(on):
                emitter.tick(self, on)
        new, self.new = self.new, {}
        for kind, parts in new.items():
            old = self.living.get(kind)
            self.living[kind] = Rows(np.concatenate(([old.w] if old is not None else []) + parts))
        for kind, rows in list(self.living.items()):
            with np.errstate(invalid='ignore', over='ignore', divide='ignore'):
                over = UPDATES[kind](rows, self)
            if over.any():
                self.living[kind] = Rows(rows.w[~over])
            if not len(self.living[kind]):
                del self.living[kind]
        count = len(self)
        if count > LIMIT:
            self.share *= 0.98
        elif count < LIMIT * 0.8:
            self.share = min(1.0, self.share * 1.01)

    def step(self, ticks, eye, forward):
        eye = np.asarray(eye, np.float64)
        if self.eye is None or np.linalg.norm(eye - self.eye) > JUMP:
            ticks = max(ticks, WARM_UP)
        self.eye = eye
        for _ in range(ticks):
            self._move(forward)

    def frame(self, _eye, _forward):
        rows = Rows(np.concatenate([r.w for r in self.living.values()]) if self.living else np.zeros((0, 16), '<u4'))
        b, f = rows.b, rows.f
        with np.errstate(invalid='ignore'):
            particles = dict(kind=b[:, 1] & 3, texture=b[:, 2], blend=b[:, 3], colour=b[:, 4:8], turn=b[:, 8] / 256.0, near=(b[:, 9] & 15) / 4.0,
                             far=np.minimum((b[:, 9] >> 4) * 32.0, 500.0), size=f[:, 3] / UNIT, colour_end=b[:, 12:16],
                             position=f[:, 4:7][:, _ORDER], width=f[:, 7], end=f[:, 8:11][:, _ORDER], width_end=f[:, 11])
        return dict(NOTHING, particles=particles)


class Emitter:
    """The objects of one class with one set of numbers. ``tick`` gets the numbers of those near enough to the camera."""

    reach = 128.0

    def __init__(self, places, rotations=None):
        self.places = np.asarray(places, np.float64).reshape(-1, 3)
        self.axes = turned(rotations) if rotations is not None else None
        self.wait = np.zeros(len(self.places), np.int64)

    def start(self, engine):
        """Before the first tick."""

    def due(self, on):
        """Those of ``on`` whose timer runs out now."""
        out = timer(left := self.wait[on])
        self.wait[on] = left
        return on[out]


# -- class 27: l01/mobys/spark_particle_emitter.c -------------------------------------------------------------------------

FULL = 0xD8   # bytes of its settings


class Driven(Emitter):
    """An emitter whose particles are described by its own settings alone: Novalis's fires and falls of dust."""

    def __init__(self, things):
        super().__init__([t['position'] for t in things], [t['rotation'] for t in things])
        self.rotations = np.array([t['rotation'] for t in things])
        self.raw = np.array([np.frombuffer(t['settings'][:FULL], '<f4') for t in things])
        self.words = self.raw.view('<u4')
        self.bytes = self.words[:, 0xC4 // 4:0xC4 // 4 + 1].copy().view(np.uint8)
        self.reach = max(reach(kind >> 5 << 4) for kind in self.bytes[:, 2].tolist())

    def start(self, engine):
        self.first = len(engine.sources)
        engine.sources = np.concatenate([engine.sources, self.raw[:, :32]])
        self.pictures = [engine.pictures(k)[0] for k in self.bytes[:, 3].tolist()]

    def tick(self, e, on):
        idle = self.wait[on] > 0
        self.wait[on[idle]] -= 1
        for k in on[~idle].tolist():
            self.wait[k] = self.bytes[k, 1]
            self.give(e, k, int(self.bytes[k, 0]))

    def give(self, e, k, count):
        s, r = self.raw[k], e.random
        flags, spread, ranges = int(self.words[k, 0x70 // 4]), np.abs(s[0xCC // 4:0xD8 // 4]), s[0x90 // 4:0x9C // 4]
        velocity = s[0x80 // 4:0x8C // 4]
        # The second is between -spread y and spread z in the game too.
        away = r.uniform([-spread[0], -spread[1], -spread[2]], [spread[0], spread[2], spread[2]], (count, 3))
        if flags & 0x2000:
            away = away @ self.axes[k]
        if flags & 0x1000:
            angles = np.radians(r.uniform(-1, 1, (count, 3)) * ranges)
            if flags & 0x4000:   # the last two go on from the first, as the game's do
                turn = angles[:, 0] + self.rotations[k, 0]
                angles = np.stack([turn, turn + self.rotations[k, 1], turn + self.rotations[k, 2]], -1)
            speed = np.einsum('k,nkj->nj', velocity, turned(angles))
        else:
            speed = velocity + (ranges - velocity) * r.random((count, 3))
            if flags & 0x4000:
                speed = speed @ self.axes[k]
        size = r.uniform(s[0xA8 // 4], s[0xAC // 4], count)
        spin = r.uniform(s[0xA0 // 4], s[0xA4 // 4], count)
        red, green, blue, fade = s[0xB0 // 4:0xC0 // 4].tolist()
        kind = int(self.bytes[k, 2])
        colour = sum((int(v * 255) & 255) << shift for v, shift in ((red, 0), (green, 8), (blue, 16), (fade, 24)))
        p = e.make(6, count, colour=colour, life=int(self.words[k, 0xC0 // 4]), size=size, position=self.places[k] + away,
                   far=(kind >> 5) * 32, blend=BLENDED if kind & 1 else ADDED, texture=self.pictures[k], spin=(spin * 255).astype(np.int64) & 255)
        p.f[:, 8:11], p.i[:, 11], p.f[:, 12], p.f[:, 13] = speed, self.first + k, fade, spin
        for n, v in enumerate((red, green, blue)):
            p.b[:, 0x38 + n] = int(v * 65535) & 255


# -- sparks: rendering/effects/spawn_spark.c, and the classes that call it ---------------------------------------------------

SPARK, SPARK_LIST = 2, 23


def sparks(e, places, first, second, colours, times, options=-1):
    """spawn_spark: ``first`` and ``second`` (n, 4) are a velocity and a size, before and after; ``colours`` two of (n,) numbers;
    ``times`` three of (n,) ticks: coming in, going over, going out. ``options``: a kind whose first texture to take, 0x10000 with
    blending."""
    count = len(places)
    size = [(v[:, 3] * 210).astype(np.int64) for v in (first, second)]
    picture = e.pictures(SPARK_LIST if options == -1 else options & 0xFFFF)[0]
    p = e.make(SPARK, count, colour=colours[0], life=times[0], size=0, position=places, far=128,
               blend=BLENDED if options != -1 and options & 0x10000 else ADDED, texture=picture, spin=e.random.integers(0, 255, count))
    p.w[:, 8], p.w[:, 9], p.w[:, 10], p.w[:, 11] = pack(first[:, :3]), pack(second[:, :3]), *colours
    p.h[:, 24], p.h[:, 25], p.h[:, 26], p.h[:, 27], p.h[:, 28] = *times, *size


class Jet:
    """A shape of spark: ``numbers`` as a class keeps them. ``give`` makes one a row of ``at``, along ``front``."""

    def __init__(self, numbers):
        (*self.speeds, self.vary, self.span, self.middle, self.last, self.slack), rest = numbers
        self.sizes, self.colours = (rest[0:2], rest[2:4]), (rest[4:6], rest[6:8])

    def _ways(self, e, count):
        return lambda spread: 1 + e.random.uniform(-spread, spread, count)

    def _make(self, e, at, first, second, span=None, options=-1):
        r, count = e.random, len(at)
        for vector, size in zip((first, second), self.sizes):
            vector[:, 3] = r.uniform(*size, count)
        vary, span = self._ways(e, count), self.span if span is None else span
        sparks(e, at, first, second, [tween(*pair, r.random(count)) for pair in self.colours],
               [(span * r.random(count) + 1).astype(np.int64), *((n * vary(self.slack)).astype(np.int64) for n in (self.middle, self.last))],
               options)


class Puff(Jet):
    """One that rises: 3 speeds (forward, up later, sideways later), how much they vary, the ticks and how much those vary, the
    sizes, the colours."""
    FORM = '4f3i5f4I'

    @classmethod
    def read(cls, program, at):
        w = program.words(at, cls.FORM)
        return cls((w[:8], w[8:]))

    def give(self, e, at, front, side, span=None):
        count, vary = len(at), self._ways(e, len(at))
        forward, up, lateral = self.speeds
        first, second = np.zeros((count, 4)), np.zeros((count, 4))
        first[:, :3] = along(front, forward * vary(self.vary) * TICK)
        second[:, 2] = up * vary(self.vary) * TICK
        second[:, :3] += along(side, e.random.uniform(-lateral, lateral, count) * TICK)
        self._make(e, at, first, second, span)


class Spray(Jet):
    """One that falls: 3 speeds (forward, later, down later), how much they vary, the most they stray, then as ``Puff``; then the
    ticks between two and the picture."""
    FORM = '5f3i5f4I3i'

    @classmethod
    def read(cls, program, at):
        w = program.words(at, cls.FORM)
        spray = cls(((*w[:4], *w[5:9]), w[9:17]))
        spray.stray, spray.every, spray.options = w[4], w[17:19], w[19]
        return spray

    def give(self, e, at, front):
        count, vary = len(at), self._ways(e, len(at))
        forward, later, down = self.speeds
        first, second = np.zeros((count, 4)), np.zeros((count, 4))
        first[:, :3] = along(front, forward * vary(self.vary) * TICK) + strays(e, count, 0, self.stray * TICK)
        second[:, :3] = along(first[:, :3], later * vary(self.vary) * TICK)
        second[:, 2] -= down * TICK
        self._make(e, at, first, second, options=self.options)

    def often(self, emitter, e, on):
        """Give one, or now and then five to nine, for each of ``on`` whose time it is."""
        now = emitter.due(on)
        if len(now):
            emitter.wait[now] = e.random.uniform(*self.every, len(now)).astype(np.int64)
            many = np.where(e.random.integers(0, 7, len(now)) != 0, 1, e.random.integers(5, 10, len(now)))
            now = np.repeat(now, many)
            self.give(e, emitter.places[now], emitter.axes[now, 0])


def strays(e, count, low, high):
    """random_vector: (count, 3) vectors of a length from ``low`` to ``high`` in any direction."""
    round_, over = e.random.uniform(-math.pi, math.pi, (2, count))
    return np.stack([np.cos(round_) * np.sin(over), np.sin(round_) * np.sin(over), np.cos(over)], -1) * e.random.uniform(low, high, (count, 1))


class Vents(Emitter):
    """l02/mobys/smoke_vent.c, class 1479: smoke and sparks from a pipe. ``changing``: its puffs come in slowly for two or three
    seconds, then quickly."""

    def __init__(self, things, spray, puff, changing=False):
        super().__init__([t['position'] for t in things], [t['rotation'] for t in things])
        self.spray, self.puff, self.changing = spray, puff, changing
        self.change, self.span = np.zeros(len(things), np.int64), np.zeros(len(things), np.int64)

    def tick(self, e, on):
        if self.changing:
            out = timer(left := self.change[on])
            self.change[on] = left
            now = on[out]
            self.change[now] = e.random.uniform(120, 180, len(now)).astype(np.int64)
            self.span[now] = np.where(self.span[now] < 21, 30, 10)
        self.spray.often(self, e, on)
        now = on if self.changing else on[e.random.integers(0, 4, len(on)) == 0]
        if len(now):
            self.puff.give(e, self.places[now], self.axes[now, 0], self.axes[now, 1], self.span[now] if self.changing else None)


class Cables(Emitter):
    """l06/mobys/spark_emitter.c, class 1512: loose ends that spray sparks, or let puffs of them go with a burst now and then."""

    def __init__(self, things, spray, puff):
        super().__init__([t['position'] for t in things], [t['rotation'] for t in things])
        self.spray, self.puff = spray, puff
        self.puffs = np.array([t['settings'][:4] != bytes(4) for t in things])

    def tick(self, e, on):
        self.spray.often(self, e, on[~self.puffs[on]])
        on = on[self.puffs[on]]
        now = self.due(on)
        self.wait[now] = e.random.uniform(60, 120, len(now)).astype(np.int64)
        now = np.concatenate([np.repeat(now, 5), np.setdiff1d(on, now)[e.random.integers(0, 4, len(on) - len(now)) == 0]])
        if len(now):
            self.puff.give(e, self.places[now], self.axes[now, 0], self.axes[now, 1])


class Gas(Emitter):
    """l06/mobys/toxic_gas_vent.c, class 911: gas that turns from side to side, or comes and goes."""

    def __init__(self, things, numbers):
        super().__init__([t['position'] for t in things])
        self.rotations = np.array([t['rotation'] for t in things])
        self.numbers = numbers
        own = np.array([struct.unpack_from('<i6f', t['settings'], 0x60) for t in things])
        self.swings, self.wide, self.on, self.off = own[:, 0] != 0, np.radians(own[:, 1]), own[:, 4], own[:, 5]
        with np.errstate(divide='ignore', invalid='ignore'):
            self.turn = np.where(self.swings, 2 * math.pi / own[:, 2] * TICK, 0)
        self.phase = np.radians(own[:, 3])
        self.open = self.swings.copy()
        self.wait[:] = np.where(self.swings, 0, self.off + own[:, 6] * 60)   # the first wait takes these seconds for ticks, as the game

    def tick(self, e, on):
        now = self.due(on[~self.swings[on]])
        self.open[now] ^= True
        self.wait[now] = np.where(self.open[now], self.on[now], self.off[now]) * 60
        on = on[self.open[on]]
        if not len(on):
            return
        speed, _range, size, later, one, two, *times, up, slow, stray = self.numbers
        rotations = self.rotations[on]
        rotations[:, 2] += self.wide[on] * np.sin(self.phase[on])
        self.phase[on] += self.turn[on]
        on, rotations = np.repeat(on, 2), np.repeat(rotations, 2, axis=0)
        r, count = e.random, len(on)
        first, second = np.empty((count, 4)), np.empty((count, 4))
        first[:, :3], first[:, 3] = turned(rotations)[:, 0] * speed * TICK, size
        second[:, :3], second[:, 3] = first[:, :3] * slow + strays(e, count, 0, stray * TICK), later
        second[:, 2] += (up - speed * slow * turned(rotations)[:, 0, 2]) * TICK
        life, fade = (r.uniform(*times[k:k + 2], count) for k in (0, 2))
        life[::2], fade[::2] = np.maximum(life[::2], r.uniform(*times[:2], count // 2)), np.maximum(fade[::2], times[2])
        colours = [np.full(count, c, np.uint32) for c in (one, two)]
        sparks(e, self.places[on] + first[:, :3] * r.random((count, 1)), first, second, colours,
               [life.astype(np.int64), fade.astype(np.int64), np.full(count, times[4])], 0x30)


class Directed(Emitter):
    """shared/props/directional_spark_emitter.c, class 648: smoke that goes the way its settings say."""

    def __init__(self, things):
        super().__init__([t['position'] for t in things], [t['rotation'] for t in things])
        rows = [struct.unpack_from('<2I4i8f', t['settings']) for t in things]
        self.colours = np.array([row[:2] for row in rows], np.uint32)
        self.times, self.every = (np.array([row[a:b] for row in rows]) for a, b in ((2, 5), (5, 6)))
        self.speeds, self.sizes, self.aside = (np.array([row[a:b] for row in rows]) for a, b in ((6, 10), (10, 12), (12, 14)))

    def tick(self, e, on):
        now = self.due(on)
        if not len(now):
            return
        self.wait[now] = self.every[now, 0]
        r, count, vectors = e.random, len(now), []
        for k, more in ((0, 0.2), (1, 0.5)):
            vector = np.empty((count, 4))
            more_or_less = lambda: 1 + more * r.random((count, 1))
            vector[:, :3] = (self.axes[now, 0] * self.speeds[now, 2 * k:2 * k + 1] * more_or_less()
                             + self.axes[now, 1] * self.aside[now, k:k + 1] * r.uniform(-1, 1, (count, 1))) * TICK
            vector[:, 2] += (self.speeds[now, 2 * k + 1:2 * k + 2] * more_or_less())[:, 0] * TICK
            vector[:, 3] = self.sizes[now, k]
            vectors.append(vector)
        times = (self.times[now] * (1 + 0.2 * r.random((count, 3)))).astype(np.int64)
        sparks(e, self.places[now] + r.uniform(-0.05, 0.05, (count, 3)), *vectors, self.colours[now].T, times.T)


class Points(Emitter):
    """l10/mobys/configurable_particle_emitter.c, class 1544: smoke that rises from points, or drops that fall to the ground from
    them. ``rise``, ``lift``, ``stray``: the first speed, and the second; ``fall``: a drop's pull and the share of its fall it is
    seen; ``heights``: per point the height of the ground, which the game takes for how high the point hangs. ``spells``: the ticks it goes on, and those it stops, or None."""

    def __init__(self, places, rise, lift, stray, sizes, times, slack, colours, every, spells=None, options=-1, fall=None, heights=None):
        super().__init__(places)
        self.rise, self.lift, self.stray, self.sizes, self.times, self.slack = rise, lift, stray, sizes, times, slack
        self.colours, self.every, self.spells, self.options, self.fall, self.heights = colours, every, spells, options, fall, heights
        self.spell = np.zeros(len(self.places), np.int64)

    def tick(self, e, on):
        r = e.random
        if self.spells:
            spell = self.spell[on]
            quiet, spell = spell < 0, np.where(spell < 0, spell + 1, np.maximum(spell - 1, 0))
            for now, sign, times in ((quiet & (spell == 0), 1, self.spells[0]), (~quiet & (spell == 0), -1, self.spells[1])):
                spell[now] = sign * r.uniform(*times, now.sum()).astype(np.int64)
            on, spell, self.spell[on] = on, spell, spell
            on = on[spell > 0]
        now = self.due(on)
        if not len(now):
            return
        count = len(now)
        self.wait[now] = r.uniform(*self.every, count).astype(np.int64)
        share, first, second = r.uniform(1 - self.slack, 1 + self.slack, count), np.zeros((count, 4)), np.zeros((count, 4))
        times = [np.full(count, t) * share for t in self.times]
        first[:, 2] = self.rise * TICK
        second[:, :3] = strays(e, count, 0, self.stray * TICK)
        second[:, 2] += self.lift * TICK
        if self.fall:
            pull, part = self.fall
            times[1] = np.sqrt(2 * self.heights[now] / (pull * TICK * TICK)) * part * share
            second[:, 2] -= pull * TICK * TICK * np.floor(times[1])
        first[:, 3], second[:, 3] = (r.uniform(*size, count) for size in self.sizes)
        sparks(e, self.places[now], first, second, [tween(*pair, r.random(count)) for pair in self.colours],
               [t.astype(np.int64) for t in times], self.options)


# -- what a level has ----------------------------------------------------------------------------------------------------

def paths(gameplay):
    """[(n, 4) points] of the paths of a gameplay file."""
    at = struct.unpack_from('<i', gameplay, 0x70)[0]
    count, data = struct.unpack_from('<2i', gameplay, at)
    found = []
    for k in range(count):
        path = at + data + struct.unpack_from('<i', gameplay, at + 16 + 4 * k)[0]
        found.append(np.frombuffer(gameplay, '<f4', 4 * struct.unpack_from('<i', gameplay, path)[0], path + 16).reshape(-1, 4))
    return found


def points(r, things):
    """``Points`` of class 1544."""
    spots, ways = {0: [], 1: [], 2: []}, paths(r.gameplay)
    for thing in things:
        mode, path = struct.unpack_from('<2i', thing['settings'])
        if mode in spots:
            spots[mode] += [thing['position']] if path == -1 else ways[path][:32, :3].tolist()
    found, words = [], r.program.words
    for mode, at in ((0, 0x161F68), (2, 0x161FBC)):
        if spots[mode]:
            w = words(at, '7f3if4I2i')
            found.append(Points(spots[mode], *w[:3], (w[3:5], w[5:7]), w[7:10], w[10], (w[11:13], w[13:15]), w[15:17],
                                (words(at + 0x44, '2i'), words(at + 0x4C, '2i')) if mode == 0 else None))
    if spots[1]:
        w = words(0x162000, '6f2if4I2i4iif')
        heights = [r.height(spot) for spot in spots[1]]
        spots[1] = [spot for spot, height in zip(spots[1], heights) if height]
        found.append(Points(spots[1], 0, 0, w[1], (w[2:4], w[4:6]), (w[6], 0, w[7]), w[8], (w[9:11], w[11:13]), w[13:15],
                            (w[15:17], w[17:19]), w[19], (w[0], w[20]), np.array([h for h in heights if h])))
    return found


def vents(r, things):
    modes = [t['settings'][0] for t in things]
    groups = ((0, 0x1620C8, 0x162088, False), (1, 0x162118, 0x162048, True))
    return [Vents([t for t, m in zip(things, modes) if m == mode], Spray.read(r.program, spray), Puff.read(r.program, puff), changing)
            for mode, spray, puff, changing in groups if mode in modes]


def cables(r, things):
    """Those that do not wait to be set off."""
    return [Cables([t for t in things if t['settings'][4:8] == bytes(4)], Spray.read(r.program, 0x162330), Puff.read(r.program, 0x1622F0))]


# {level: {class: what makes its emitters}}
SHARED = {}
GIVERS = {1: {27: lambda r, t: [Driven(t)]}, 2: {1479: vents},
          6: {1512: cables, 911: lambda r, t: [Gas(t, r.program.words(0x161CEC, '4f2I5i3f'))]},
          8: {648: lambda r, t: [Directed(t)]}, 10: {648: lambda r, t: [Directed(t)], 1544: points}}


class Reader:
    """What the makers of emitters ask of a level."""

    def __init__(self, level):
        self.level, self.program, self.gameplay = level, liquids.Program(level), level.gameplay()
        self.placed, self.lists, self.ground = liquids.objects(self.gameplay), {}, None

    def pictures(self, kind):
        if kind not in self.lists:
            self.lists[kind] = liquids.particle_textures(self.level, kind, 10)
        return self.lists[kind]

    def height(self, spot):
        """The height of the ground under a place, or None."""
        from nwo.games.ps2 import effects
        if self.ground is None:
            self.ground = effects.Collision(self.level.block(struct.unpack_from('<i', self.level.index, 0x14)[0]))
        found = self.ground.highest(spot[0], spot[1], spot[2] + 0.5, spot[2] - 100)
        return found


def made(level):
    """[the particles of a level], or []."""
    if not liquids.supported(level):
        return []
    r, found = Reader(level), []
    for number, giver in {**SHARED, **GIVERS.get(level.number, {})}.items():
        things = [t for t in r.placed if t['number'] == number]
        if things:
            for emitter in giver(r, things):
                if len(emitter.places):
                    emitter.number = number
                    found.append(emitter)
    return [Particles(found, r.pictures)] if found else []
