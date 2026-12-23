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

from nwo.games.ps2 import effects, liquids, world
from nwo.games.ps2.effects import TICK, _ORDER

UNIT = 210000.0                # a particle's stored size for one unit
LIMIT = 6000                   # living particles from which on the emitters furthest away stop; the game's pool holds 2048
MOST = 8000                    # and from which on no new ones are made, as when the game's pool is full
MARGIN = 16.0                  # emitters start this much before their particles come in sight
JUMP, WARM_UP = 40.0, 150      # a camera moved further than this was put there: the ticks run at once, so particles are there
SPLATTERS = 14                 # one in so many of Orxon's drops splashes high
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


def some(random, pair, count):
    """``count`` numbers between two, of which the first may be the higher."""
    return pair[0] + (pair[1] - pair[0]) * random.random(count)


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


def smoking(p, _e):
    """Kind 23, update_moving_spinning_fade_in_out_effect_particle, as class 760 makes it: half a second to come in (3), then its
    life to go out (2)."""
    p.spin[:] += p.b[:, 0x28]
    p.position[:] += p.f[:, 12:15]
    p.size[:] *= p.f[:, 11]
    out, whole, most = p.i[:, 9] == 2, p.b[:, 0x2B].astype(np.int64), p.b[:, 0x2A].astype(np.float64)
    over = timer(p.life) & out
    gone = whole - p.life
    fade = np.where(out, p.life / np.maximum(whole, 1), np.minimum(gone / 30, 1))
    p.colour[:] = alpha(p.w[:, 8], (most * fade).astype(np.int64))
    turn = ~out & (gone >= 30)
    p.i[turn, 9] = 2
    p.b[turn, 0x2B] -= 30
    return over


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


def shrinking(p, _e):
    """Kind 15, update_shrinking_effect_particle_with_gravity_and_secondary_spawns, for those that leave no trail."""
    over, whole = timer(p.life), np.maximum(p.h[:, 28], 1).astype(np.float32)
    left = p.life / whole
    p.size[:] = p.life * p.f[:, 15] / whole
    p.colour[:] = tween(p.w[:, 13], p.w[:, 12], left)
    p.position[:] += p.f[:, 8:11]
    p.f[:, 10] -= np.float32(TICK * TICK * 14.6)
    p.f[:, 8:11] *= np.float32(0.96)
    return over


PULLS = np.array([4.8, 24.5, 9.8, -0.24], np.float32) * np.float32(TICK * TICK)


def debris(p, e):
    """Kind 16, update_fading_debris_particle_with_landing_spawn: what falls to a floor, or rises (3) as steam does."""
    over, whole = timer(p.life), np.maximum(p.h[:, 28], 1).astype(np.float32)
    colour = tween(p.w[:, 13], p.w[:, 12], p.life / whole)
    fade = (colour >> np.uint32(24)).astype(np.int64)
    fade = np.where(p.life < 6, fade * p.life // 6, fade)
    away = np.linalg.norm(p.position - e.eye, axis=1)
    fade = np.where(away < 8, (fade * (away - 4) * 0.25).astype(np.int64), fade)
    p.colour[:] = alpha(colour, fade)
    p.position[:] += p.f[:, 8:11]
    p.f[:, 10] -= PULLS[p.h[:, 29] & 3]
    p.spin[:] += 1
    return over | (away < 4) | (p.position[:, 2] < p.f[:, 11])


def rippling(p, _e):
    """Kind 45, update_moving_resizing_height_snapped_alpha_fade_particle, away from water: a ring that grows and goes out."""
    p.position[:] += p.f[:, 8:11]
    out = ((p.position < 2) | (p.position > 1021)).any(axis=1)
    p.size[:] += p.f[:, 12]
    p.spin[:] += 1
    p.life[:] -= 1
    next_step = p.life == 0
    p.life[next_step] = 4
    p.colour[next_step] -= np.uint32(0x1000000)
    return out | (p.colour >> np.uint32(24) == 0)


def bursting(p, e):
    """Kind 64, update_gravity_floor_burst_particle: a drop that falls to its floor and splashes there; Orxon's leave a ring and
    steam too."""
    falls = timer(p.life)
    p.f[falls, 10] -= p.f[falls, 13]
    p.position[:] += p.f[:, 8:11]
    p.spin[:] += 2
    down = p.position[:, 2] < p.f[:, 12]
    if down.any():
        splatter(Rows(p.w[down]), e)
    return down


def splatter(p, e):
    r, count = e.random, len(p)
    high = r.integers(0, SPLATTERS, count) == 0
    p.position[:, 2] = p.f[:, 12]
    speed = p.f[:, 8:11].astype(np.float64)
    aside, up = r.uniform(1, 3.5, (count, 2)), r.uniform(1, 1.5, count)
    aside_low, up_low = r.uniform(-5, 5, (count, 2)) * TICK, r.uniform(0.5, 1, count)
    speed[:, :2] = np.where(high[:, None], speed[:, :2] * aside, speed[:, :2] + aside_low)
    speed[:, 2] *= -np.where(high, up, up_low)
    life = np.where(high, r.integers(60, 121, count), r.integers(30, 61, count))
    q = e.make(15, count, colour=p.colour, life=life, size=p.size * np.where(high, 0.5, 0.25), position=p.position, far=320,
               blend=p.b[:, 3], texture=p.b[:, 2], spin=r.integers(0, 256, count))
    q.f[:, 8:11], q.w[:, 12], q.w[:, 13], q.h[:, 28], q.f[:, 15] = speed, p.colour, p.w[:, 14], life, q.size
    clear = p.colour & np.uint32(0xFFFFFF)
    ring = r.integers(0, 19, count) == 0
    if ring.any():
        rings(e, p.position[ring] + (0, 0, 0.1), alpha(clear[ring], r.integers(0x34, 0x3A, ring.sum())), 0.05, 10500)
    steam = r.integers(0, 9, count) == 0
    if steam.any():
        count = int(steam.sum())
        dark = np.uint32(0x7F000000)
        rising = along(np.concatenate([r.uniform(-1, 1, (count, 2)), np.zeros((count, 1))], 1), r.uniform(1.5, 3, count) * TICK)
        rising[:, 2] = 3 * TICK
        steams(e, p.position[steam] - (0, 0, 1.5), rising, tween(dark, dark | clear[steam], r.uniform(0.25, 1, count)),
               tween(0, 0x5F00, r.uniform(0.5, 1, count)), r.uniform(420000, 630000, count), r.integers(90, 151, count), 3)


def rings(e, places, colours, size, growth):
    """spawn_moving_resizing_height_snapped_alpha_fade_particle, without water to stay on."""
    count, r = len(places), e.random
    p = e.make(45, count, colour=colours, life=4, size=size * UNIT, position=places, far=64, near=0.5, blend=BLENDED,
               spin=r.integers(0, 256, count), draw=FLAT)
    way, speed = r.uniform(-math.pi, math.pi, count), r.uniform(0.0015, 0.0025, count)
    p.f[:, 8], p.f[:, 9], p.f[:, 12] = np.cos(way) * speed, np.sin(way) * speed, growth
    return p


def steams(e, places, speeds, first, last, sizes, life, form):
    """mine_debris."""
    count = len(places)
    p = e.make(16, count, colour=first, life=life, size=sizes, position=places, far=128, spin=e.random.integers(0, 256, count),
               texture=e.pictures(16)[0 if form == 3 else form])
    p.f[:, 8:11], p.f[:, 11], p.w[:, 12], p.w[:, 13] = speeds, np.asarray(places)[:, 2] - 0.5, first, last
    p.h[:, 28], p.h[:, 29], p.f[:, 15] = life, form, sizes


def snowflake(p, e):
    """Kind 73, update_gravity_ground_culled_particle. ``e.snow`` is what the snow knows of the ground and the camera."""
    weather, place = e.snow, p.position.copy()
    out = ((place[:, :2] < 0) | (place[:, :2] > 512)).any(axis=1)
    down = place[:, 2] < p.f[:, 11]
    go = ~(out | down)
    p.position[go] += p.f[go, 8:11] + weather.drift
    moved = go & (place[:, :2].astype(np.int64) != p.position[:, :2].astype(np.int64)).any(axis=1)
    if moved.any():
        p.f[moved, 11] = np.maximum(weather.ground(p.position[moved]), weather.floor)
        down |= moved & (p.position[:, 2] < p.f[:, 11])
    p.f[:, 10] -= np.float32(0.5 * TICK * TICK)
    weather.land(e, p.position[down & ~out])
    return out | down


def blowing(p, _e):
    """Kind 77, update_moving_lifetime_scaled_alpha_particle."""
    left = p.life / np.maximum(p.f[:, 11], 1)
    p.colour[:] = alpha(np.uint32(0x808080), (left * 38).astype(np.int64))
    p.spin[:] = (left * 33).astype(np.int64)
    p.position[:] += p.f[:, 8:11]
    return timer(p.life)


UPDATES = {1: splash, 2: spark, 15: shrinking, 16: debris, 23: smoking, 41: ageing, 45: rippling, 59: ageing, 60: drifting, 64: bursting, 71: seeking,
           73: snowflake, 77: blowing}


# -- the engine -----------------------------------------------------------------------------------------------------

class Particles:
    """All particles of a level. ``emitters``: what gives them off; ``pictures(kind)``: the particle textures of a kind."""

    weather = True   # drawn with the particles

    def __init__(self, emitters, pictures, seed=1):
        self.random, self.tick, self.pictures = np.random.default_rng(seed), 0, pictures
        self.emitters, self.living, self.new = emitters, {}, {}
        self.eye, self.share = None, 1.0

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
        self.forward = np.asarray(forward, np.float64)
        for emitter in self.emitters:
            on = emitter.near(self.eye, self.share)
            if len(on):
                emitter.tick(self, on)
        new, self.new, room = self.new, {}, MOST - len(self)
        for kind, parts in new.items():
            old, added = self.living.get(kind), np.concatenate(parts)[:max(room, 0)]
            room -= len(added)
            self.living[kind] = Rows(added if old is None else np.concatenate([old.w, added]))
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

    def near(self, eye, share):
        """The numbers of those whose particles could be seen."""
        return np.flatnonzero(np.linalg.norm(self.places - eye, axis=1) < self.reach * share + MARGIN)

    def due(self, on):
        """Those of ``on`` whose timer runs out now."""
        out = timer(left := self.wait[on])
        self.wait[on] = left
        return on[out]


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
            vector[:, 3] = some(r, size, count)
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
            emitter.wait[now] = some(e.random, self.every, len(now)).astype(np.int64)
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
        life, fade = (some(r, times[k:k + 2], count) for k in (0, 2))
        life[::2], fade[::2] = np.maximum(life[::2], some(r, times, count // 2)), np.maximum(fade[::2], times[2])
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
                spell[now] = sign * some(r, times, now.sum()).astype(np.int64)
            on, spell, self.spell[on] = on, spell, spell
            on = on[spell > 0]
        now = self.due(on)
        if not len(now):
            return
        count = len(now)
        self.wait[now] = some(r, self.every, count).astype(np.int64)
        share, first, second = r.uniform(1 - self.slack, 1 + self.slack, count), np.zeros((count, 4)), np.zeros((count, 4))
        times = [np.full(count, t) * share for t in self.times]
        first[:, 2] = self.rise * TICK
        second[:, :3] = strays(e, count, 0, self.stray * TICK)
        second[:, 2] += self.lift * TICK
        if self.fall:
            pull, part = self.fall
            times[1] = np.sqrt(2 * self.heights[now] / (pull * TICK * TICK)) * part * share
            second[:, 2] -= pull * TICK * TICK * np.floor(times[1])
        first[:, 3], second[:, 3] = (some(r, size, count) for size in self.sizes)
        sparks(e, self.places[now], first, second, [tween(*pair, r.random(count)) for pair in self.colours],
               [t.astype(np.int64) for t in times], self.options)


# -- rays, and the sparks of what has them: rendering/effects/particles.c, spawn_timed_hero_relative_particle ----------------------

TURNS, STEPS = np.array([-1, -2.25, 1.25, 2.5]), np.arange(63, 256, 64)   # how the four rays turn, and where they are in their cycle
CYCLE, BEHIND, APART = 255, 0.3, 0.1
YELLOW, BLUE = (0x4040FFFF, 0x1040FFFF), (0x40FF4040, 0x10208080)
RAY_LIST = 0x35


def glints(e, places, speeds, colour, life, size):
    """spawn_moving_hero_relative_alpha_fade_particle, not tied to Ratchet."""
    p = e.make(60, len(places), colour=colour, life=life, size=size * UNIT, position=places, far=64, near=0.25, blend=BLENDED,
               spin=e.random.integers(0, 255, len(places)))
    p.f[:, 8:11] = speeds


class Rays(Emitter):
    """The four turning rays behind a gold bolt, a gadget or an infobot (shared/pickups/), and behind the ball of an energy sphere
    holder. ``above``: how far above the object's place they are, which the game may lift and make to bob; it stays where the
    gameplay file has it here."""

    reach = 64.0

    def __init__(self, things, above=0.0, sizes=(2.5, 3.0, 3.0, 2.5), colours=YELLOW, sparks=None):
        super().__init__(np.array([t['position'] for t in things]) + (0, 0, above))
        self.sizes, self.colours, self.sparks = np.array(sizes), colours, sparks
        self.turn, self.left = np.random.default_rng(len(things)).integers(0, 255, (len(things), 4)).astype(float), np.tile(STEPS, (len(things), 1))

    def tick(self, e, on):
        turn = self.turn[on] + TURNS
        self.turn[on] = turn = turn - np.where(turn >= 255, 255, np.where(turn <= 0, -255, 0))
        out = timer(left := self.left[on])
        left[out] = CYCLE
        self.left[on] = left
        away = along(self.places[on] - e.eye, 1)[:, None] * (BEHIND + APART * np.arange(4))[:, None]
        e.make(59, len(on) * 4, colour=tween(*self.colours, np.abs(0.5 - (CYCLE - left) / CYCLE)).ravel(), life=2,
               size=np.tile(self.sizes, len(on)) * UNIT, position=(self.places[on][:, None] + away).reshape(-1, 3), far=64, near=0.25,
               texture=e.pictures(RAY_LIST)[0], spin=turn.ravel().astype(np.int64) & 255)
        if self.sparks:
            self.sparks(self, e, on)


def bolt_sparks(rays, e, on):
    """spawn_gold_bolt_particles: a bright one and three that stray from it, now and then."""
    now = on[e.random.integers(0, 40, len(on)) == 0]
    if len(now):
        speed = strays(e, len(now), TICK, 2 * TICK)
        glints(e, rays.places[now], speed, 0x50408080, 60, 0.5)
        for _ in range(3):
            speed = speed + strays(e, len(now), 0, 0.333 * TICK)
            glints(e, rays.places[now], speed, 0x40408080, 60, 0.3)


def ball_sparks(rays, e, on):
    """update_energy_sphere_holder_beam_effects: sparks that go through the ball, from above and from below in turn."""
    if e.tick & 3 == 3:
        side = np.array([0, 0, -1.0 if e.tick & 4 else 1.0])
        glints(e, rays.places[on] + side * 0.9, side * (-2 / 20), 0x30FF3040, 20, 0.5)


class Targets(Emitter):
    """shared/props/swingshot_versatarget.c, class 803: sparks that cross a target the Swingshot can pull, along its second axis."""

    reach = 64.0

    def tick(self, e, on):
        if e.tick & 1:
            way = along(self.axes[on, 1], -1.0 if e.tick & 4 else 1.0)
            glints(e, self.places[on] + way, way * (-2 / 30), 0x60408080, 30, 1.25)


# -- others --------------------------------------------------------------------------------------------------------------

class Drops(Emitter):
    """l10/mobys/directional_particle_emitter.c, class 1240: lava that falls to a floor."""

    reach = 96.0

    def __init__(self, things, numbers):
        super().__init__([t['position'] for t in things])
        self.own = np.array([struct.unpack_from('<3fi2f', t['settings']) for t in things])
        self.turn = np.array([t['rotation'] for t in things])
        self.numbers = numbers

    def tick(self, e, on):
        now = np.repeat(on, self.own[on, 3].astype(int))
        first, last, fast, slow, pull, thin = self.numbers
        floor, size, life, _count, wide, high = self.own[now].T
        r, count, clear = e.random, len(now), last & 0xFF000000
        few = r.integers(0, 100, count) < thin
        across, turn, lean = self.turn[now, 2] + math.pi / 2, self.turn[now, 2], -self.turn[now, 1]
        away = np.stack([np.cos(across) * r.uniform(-wide, wide), np.sin(across) * r.uniform(-wide, wide), r.uniform(-high, high)], -1)
        speed = r.uniform(slow, fast, (count, 3)).max(axis=1) * TICK * np.where(few, r.uniform(0.5, 1.5, count), 1)
        way = np.stack([np.cos(turn) * np.cos(lean), np.sin(turn) * np.cos(lean), np.sin(lean)], -1) * speed[:, None]
        places = self.places[now] + away
        near = np.hypot(*(places - e.eye)[:, :2].T) < 80
        p = e.make(64, count, colour=tween(first, last, r.uniform(0.5, 1, count)), life=(life * 60).astype(np.int64),
                   size=size * np.where(few, r.uniform(0.24, 0.36, count), r.uniform(0.8, 1.2, count)) * UNIT, position=places,
                   far=96, texture=e.pictures(64)[1], spin=r.integers(0, 255, count))
        p.b[:, 9] = np.where(near, 0x31, 0x21)
        p.b[:, 3] = np.where(few, BLENDED, ADDED)
        p.f[:, 8:11], p.f[:, 12], p.f[:, 13] = way, floor, pull * TICK * TICK
        p.w[:, 14] = tween(last, clear, r.uniform(0.25, 0.5, count))


class Scanners(Emitter):
    """l10/mobys/gadgebot_telepot_pad.c, class 1301: rings that come down over a pad once a second."""

    reach = 64.0

    def tick(self, e, on):
        if e.tick % 60 == 0:
            places = np.repeat(self.places[on], 16, axis=0)
            places[:, 2] += 1.8 + np.tile(np.arange(16), len(on)) / 160
            rings(e, places, 0x1EFF7F40, 0, 315000 * TICK).f[:, 8:11] = 0, 0, -1.5 * TICK


class Foam(Emitter):
    """l08/mobys/effect_emitter.c, class 1641: spray along a line. Its speed does not turn with the object, as in the game."""

    def __init__(self, things):
        super().__init__([t['position'] for t in things], [t['rotation'] for t in things])
        self.own = np.array([struct.unpack_from('<4xf4xf2i4f', t['settings']) for t in things])

    def tick(self, e, on):
        now = np.repeat(on, self.own[on, 3].astype(int))
        wide, size, life, _count, *speeds = self.own[now].T
        r, count = e.random, len(now)
        away = np.stack([np.full(count, -1.0), r.uniform(-wide, wide), np.zeros(count)], -1)
        p = e.make(77, count, colour=0x50504040, life=life, size=size * UNIT, near=0.5, far=128, blend=BLENDED, spin=0xA0,
                   position=self.places[now] + np.einsum('nk,nkj->nj', away, self.axes[now]))
        p.f[:, 9], p.f[:, 10], p.f[:, 11] = r.uniform(*speeds[:2]) * TICK, r.uniform(*speeds[2:]) * TICK, life


class Smoke(Emitter):
    """shared/props/particle_spawner_smoke_fire.c, class 760: the smoke of those that smoke."""

    reach = 224.0

    def __init__(self, things, boxes, numbers):
        super().__init__([t['position'] for t in things])
        self.boxes, self.numbers = boxes, numbers
        self.own = np.array([struct.unpack_from('<3f2h2i', t['settings'], 0x20) for t in things])

    def tick(self, e, on):
        jitter, growth, times, low, high, shade = self.numbers
        now = np.repeat(on, times)
        rise, small, large, faint, dense, short, long = self.own[now].T
        r, count = e.random, len(now)
        corner = np.concatenate([r.uniform(-1, 1, (count, 2)), np.ones((count, 2))], 1)
        places = np.einsum('nk,nkj->nj', corner, self.boxes[now]) + (0, 0, 0.5) + r.uniform(-jitter, jitter, (count, 3))
        most, life = r.integers(faint, dense + 1), r.integers(short, long + 1)
        p = e.make(23, count, colour=alpha(np.full(count, shade, np.uint32), most | 0x20), life=life, size=r.uniform(small, large),
                   position=places, far=224, blend=np.where(r.integers(0, 2, count), ADDED, BLENDED))
        p.w[:, 8], p.i[:, 9], p.b[:, 0x2A], p.b[:, 0x2B] = shade, 3, most, life
        p.b[:, 0x28] = r.integers(low, high + 1, count) * np.where(r.integers(0, 2, count), 1, -1) & 255
        p.f[:, 11] = r.uniform(1, growth, count)
        p.f[:, 12:14], p.f[:, 14] = r.uniform(-0.25, 0.25, (count, 2)) * TICK, rise * TICK


class Veils(Emitter):
    """shared/props/linked_spark_emitter.c, class 78: the field of sparks that closes a way, 10 units wide and 5 high."""

    def tick(self, e, on):
        on = np.repeat(on, 16)
        r, count, axes = e.random, len(on), self.axes[on]
        turn = lambda v: np.einsum('nk,nkj->nj', v, axes)
        away = np.stack([r.uniform(-0.25, 0.25, count), r.uniform(-5, 5, count), r.uniform(0, 5, count)], -1)
        first, second = (along(turn(np.stack([np.zeros(count), *r.uniform(-5, 5, (2, count))], -1)), 1 / 30) for _ in range(2))
        colour = 0x60006000 + (r.integers(0, 16, count) + 0x20 << 16) + (r.integers(0, 32, count) << 8) + r.integers(0, 32, count) + 0x60
        p = e.make(71, count, colour=colour, life=7, size=0.125 * UNIT, position=self.places[on] + turn(away), far=128,
                   spin=r.integers(0, 255, count))
        p.w[:, 8], p.w[:, 9], p.w[:, 10], p.w[:, 11] = pack(first), pack(second), colour, 0x60808080
        p.h[:, 24], p.h[:, 25], p.h[:, 26] = 7, 15, 7


class Snow(Emitter):
    """rendering/effects/ground_particle_scatter.c, class 1400, as it is in Hoven: ``effects.Rain``'s other form."""

    WIND, SPREAD, FALL, SLOW = 2.5 * TICK, TICK, 5.0, 0.2

    def __init__(self, settings, collision):
        super().__init__([(0, 0, 0)])
        self.ground, self.collision = effects.Ground(*(settings[k] for k in ('stride', 'low', 'high', 'rows'))), collision
        self.calm, self.eye, self.drift = 0.0, None, np.zeros(3)

    def near(self, eye, _share):
        return np.zeros(1, np.int64)

    def tick(self, e, _on):
        r, e.snow = e.random, self
        moved = e.eye - self.eye if self.eye is not None else np.zeros(3)
        self.drift, self.eye = moved if np.linalg.norm(moved) < effects.LEAP else np.zeros(3), e.eye
        self.floor = e.eye[2] - 5
        self.calm -= TICK
        if self.calm <= 0:
            self.wind, self.calm = r.uniform(-self.WIND, self.WIND, 2), r.uniform(10, 20)
            self.count = int(math.hypot(*self.wind) / math.hypot(self.WIND, self.WIND) + 2)
        more = int(self.count * 1.4)
        ahead = np.append(e.forward[:2], 0) * 16
        for count, middle, wide in ((self.count, e.eye + ahead, 18), (more, e.eye, 8)):
            places = np.tile(middle, (count, 1))
            places[:, :2] += np.stack([np.cos(r.uniform(0, 2 * math.pi, count)), np.sin(r.uniform(0, 2 * math.pi, count))], -1) * r.uniform(0, wide, (count, 2))
            places[:, 2] = e.eye[2] + effects.ABOVE
            ground = self.ground(places)
            good = ground < places[:, 2]
            places, ground = places[good], ground[good]
            away = np.hypot(*(places - e.eye)[:, :2].T) if wide > 8 else np.zeros(len(places))
            for far in (False, True):
                these = np.flatnonzero((away > 8) == far)
                if len(these):
                    p = e.make(73, len(these), colour=0xDFFFFFF if far else 0x20FFFFFF, life=55, size=(0.5 if far else 0.12) * UNIT,
                               position=places[these], far=64, blend=BLENDED, texture=e.pictures(73)[int(far)], spin=r.integers(0, 256, len(these)))
                    p.f[:, 8:10] = self.wind + r.uniform(-self.SPREAD, self.SPREAD, (len(these), 2))
                    p.f[:, 10] = -np.maximum(self.FALL - np.maximum(away[these] - 8, 0) * self.SLOW, 0.5) * TICK
                    p.f[:, 11] = np.maximum(ground[these], self.floor)

    def land(self, e, places):
        """spawn_ground_contact_effect_particle: a flake that comes down on something."""
        tops, hits = self.ground(places) + self.ground.step, []
        for (x, y, _z), top in zip(places, tops):
            height = self.collision.highest(x, y, top, top - 2 * self.ground.step) if top < e.eye[2] + 5 else None
            if height is not None:
                hits.append((x, y, height + 0.1))
        if hits:
            hits = np.array(hits)
            fade = (np.hypot(*(hits - e.eye)[:, :2].T) / 60 * 191 + 64).astype(np.int64) & 255
            p = e.make(1, len(hits), colour=alpha(np.full(len(hits), 0x907070, np.uint32), fade), life=27, size=0.15 * UNIT, position=hits,
                       near=0.5, far=128, blend=BLENDED, spin=0xA0)
            p.w[:, 8] = fade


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
        found.append(Points(spots[1], 0, 0, w[1], (w[2:4], w[4:6]), (w[6], 0, w[7]), w[8], (w[9:11], w[11:13]), w[13:15],
                            (w[15:17], w[17:19]), w[19], (w[0], w[20]), np.array([r.height(spot) for spot in spots[1]])))
    return found


def vents(r, things):
    modes = [t['settings'][0] for t in things]
    groups = ((0, 0x1620C8, 0x162088, False), (1, 0x162118, 0x162048, True))
    return [Vents([t for t, m in zip(things, modes) if m == mode], Spray.read(r.program, spray), Puff.read(r.program, puff), changing)
            for mode, spray, puff, changing in groups if mode in modes]


def cables(r, things):
    """Those that do not wait to be set off."""
    return [Cables([t for t in things if t['settings'][4:8] == bytes(4)], Spray.read(r.program, 0x162330), Puff.read(r.program, 0x1622F0))]


def waiting(r, things):
    """The infobots that stand somewhere: not those that others carry, or that come along a path."""
    standing = lambda s: (s[0] or s[1]) and s[2] == -1 and s[3] == -1
    return [Rays(found)] if (found := [t for t in things if standing(
        [struct.unpack_from('<i', t['settings'], at)[0] for at in (0, 0xB0, 0x50, 0x70)])]) else []


def targets(_r, things):
    """Those that are there from the start: that no mission and no object holds back."""
    found = [t for t in things if struct.unpack_from('<i8xi', t['settings'], 0x30) == (-1, -1)]
    return [Targets([t['position'] for t in found], [t['rotation'] for t in found])] if found else []


def snow(r, _things):
    if r.level.number not in liquids.SNOWS:
        return []
    return [Snow(liquids.height_map(r.level), r.collision())]


def rays(**options):
    return lambda _r, things: [Rays(things, **options)]


def smoke(r, things):
    found = [t for t in things if struct.unpack_from('<h', t['settings'], 0x42)[0] and struct.unpack_from('<i', t['settings'], 4)[0] >= 0]
    if not found:
        return []
    boxes = world._table(r.gameplay, liquids.BOXES, 0x80)
    boxes = [np.frombuffer(boxes[struct.unpack_from('<i', t['settings'], 4)[0]].tobytes(), '<f4', 16).reshape(4, 4)[:, :3] for t in found]
    return [Smoke(found, np.array(boxes, np.float64), r.program.words(0x1619B4, '2f3iI'))]


def standing(kind):
    return lambda _r, things: [kind([t['position'] for t in things], [t['rotation'] for t in things])]


# What makes a class's emitters: of the classes every level may have, and per level of its own.
SHARED = {1134: rays(sparks=bolt_sparks), 750: waiting, 803: targets, 78: standing(Veils), 1400: snow,
          1038: rays(above=0.85, sizes=(1.75, 2.25, 2.25, 1.75), colours=BLUE, sparks=ball_sparks),
          470: rays(above=0.1, sizes=(3.5, 4.2, 4.2, 3.5)), 1290: rays(), 1354: rays(above=0.1, sizes=(2.0, 2.5, 2.5, 2.0)),
          1120: rays(above=0.25), **dict.fromkeys((18, 1005, 1016, 1388, 1428), rays(above=0.5))}
directed = lambda _r, things: [Directed(things)]
GIVERS = {0: {760: smoke}, 2: {1479: vents}, 6: {1512: cables, 911: lambda r, t: [Gas(t, r.program.words(0x161CEC, '4f2I5i3f'))]},
          8: {648: directed, 1641: lambda _r, t: [Foam(t)]},
          10: {648: directed, 1544: points, 1240: lambda r, t: [Drops(t, r.program.words(0x161EF0, '2I3fi'))], 1301: standing(Scanners)}}


class Reader:
    """What the makers of emitters ask of a level."""

    def __init__(self, level):
        self.level, self.program, self.gameplay = level, liquids.Program(level), level.gameplay()
        self.placed, self.lists, self.ground = liquids.objects(self.gameplay), {}, None

    def pictures(self, kind):
        if kind not in self.lists:
            self.lists[kind] = liquids.particle_textures(self.level, kind, 10)
        return self.lists[kind]

    def collision(self):
        if self.ground is None:
            self.ground = effects.Collision(self.level.block(struct.unpack_from('<i', self.level.index, 0x14)[0]))
        return self.ground

    def height(self, spot):
        """The height of the ground under a place, 0 where there is none, as the game has it."""
        found = self.collision().highest(spot[0], spot[1], spot[2] + 0.5, 0.01)
        return found or 0.0


# {level: the functions that give off what is made here}: a recording leaves them out. Where a class does more, that is only the
# function that makes the particles.
MADE = {0: (0x272F68, 0x26D000), 1: (0x288410, 0x3089F0), 2: (0x2E0450, 0x2EF020, 0x274530, 0x2EBA88), 3: (0x2D0BD8, 0x261458, 0x2DDED8),
        4: (0x2D9A58, 0x265A30, 0x2E2C88), 5: (0x3098D8, 0x29D258, 0x31A9B0), 6: (0x2E6270, 0x2F3AD8, 0x308C68, 0x281DF8,
        0x3060F8, 0x2F7628), 7: (0x302238, 0x29B3F8, 0x31C340), 8: (0x2F5830, 0x308C90, 0x27D448, 0x3040C0), 9: (0x2F8C70,
        0x291A80, 0x303040), 10: (0x2C74B8, 0x2C9590, 0x2E5BE0, 0x2BE858, 0x2EA1F0, 0x265FB0, 0x2DE630, 0x2D98F0), 11: (0x300010,
        0x2983A0, 0x30C480), 12: (0x308BE0, 0x28B8A8, 0x300B00), 13: (0x2FA708, 0x27EB58, 0x3046A0), 14: (0x2F2CB8, 0x27ABF8,
        0x300968), 15: (0x2DB100, 0x262888, 0x2E54C0, 0x2647F0), 16: (0x2D6378, 0x26E3A8, 0x2DFF38), 17: (0x26CA50, 0x2E4D48,
        0x26E978, 0x2E3A30), 18: (0x2E19D8, 0x274FD8, 0x2ED990)}


def drawn(level):
    """Where a level's program makes the particles that are made here."""
    return MADE.get(level.number, ()) if liquids.drawn_here(level) else ()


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
