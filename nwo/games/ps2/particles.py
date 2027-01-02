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

from nwo.games.ps2 import anim, effects, glows, liquids, moby, spawned, world
from nwo.games.ps2.effects import TICK, _ORDER
from nwo.games.ps2.mesh import AXES

UNIT = 210000.0                # a particle's stored size for one unit
LIMIT = 6000                   # living particles from which on the emitters furthest away stop; the game's pool holds 2048
MOST = 8000                    # and from which on no new ones are made, as when the game's pool is full
MARGIN = 16.0                  # emitters start this much before their particles come in sight
JUMP, WARM_UP = 40.0, 150      # a camera moved further than this was put there: the ticks run at once, so particles are there
SPLATTERS = 14                 # one in so many of Orxon's drops splashes high
FLAT = 1                       # the draw kind of a quad in the ground's plane; 0 faces the camera
BLENDED, ADDED = 0x44, 0x48    # as the game stores them, the GS's ALPHA: 0x48 adds to the picture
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


def about_axes(ways, angles):
    """(n, 3, 3): what turns row vectors about the unit vectors ``ways`` by ``angles``."""
    cos, sin, (x, y, z) = np.cos(angles)[:, None, None], np.sin(angles)[:, None, None], ways.T
    none = np.zeros_like(x)
    cross = np.stack([none, z, -y, -z, none, x, y, -x, none], -1).reshape(-1, 3, 3)
    return cos * np.eye(3) + sin * cross + (1 - cos) * ways[:, :, None] * ways[:, None, :]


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


def exhaust(p, _e):
    """Kind 22, FUN_L00_00267b10, which Lombyte has as machine code only: smoke that grows and rises. Written from
    what it makes of 3,000 records."""
    over = timer(p.life)
    left = p.life / np.maximum(p.i[:, 14], 1)
    ends = (p.b[:, 0x33].astype(float) * left + p.b[:, 0x37] * (1 - left)) * np.minimum(p.life / 8, 1)   # the last eight ticks fade
    p.colour[:] = alpha(tween(p.w[:, 13], p.w[:, 12], left), ends)
    p.spin[:] += 1
    p.size[:] += p.f[:, 15]
    p.position[:] += p.f[:, 8:11]
    p.f[:, 10] += p.f[:, 11]
    return over


GROWTH, FLAMES = 260000 / 18, 12   # of a flame, a tick; the list its pictures are in


def flame(p, e):
    """Kind 40, update_splitting_effect_particle_with_collision_response_and_fade: grows until its time is up, then breaks in two
    again and again while it shrinks. One that meets a wall crawls on along it, twice as large at first, and shrinks as well."""
    r, waiting = e.random, p.life > 0
    out = np.flatnonzero(timer(p.life) & waiting)
    if len(out):
        count, spread = len(out), p.size[out] / 900000
        p.b[out, 0x38] |= 0x88
        p.size[out] *= 0.8
        speed, lowest = p.f[out, 8:11], np.array([-1, -1, -1])
        strayed = lambda: speed * (r.uniform(0.5, 0.7, count)[:, None] + r.uniform(lowest * 0.2, (0.2, 0.2, 0), (count, 3)))
        moved = lambda: p.position[out] + r.uniform(-1, 1, (count, 3)) * spread[:, None]
        flames(e, moved(), strayed(), 0x88, 2, p.size[out])
        share = r.uniform(0.5, 0.7, count)[:, None]
        p.f[out, 8:11] = speed * share * (1 + r.uniform(lowest * 0.2, (0.2, 0.2, 0), (count, 3)))
        p.position[out] = moved()
    first = e.pictures(FLAMES)[0]
    p.b[:, 2] = first + (p.life + p.h[:, 27] + (p.b[:, 2].astype(np.int64) - first) & 7)
    if e.collision is not None:
        stopped, places, out = met(e.collision, p.position, p.f[:, 8:11])
        speed = p.f[stopped, 8:11]
        p.f[stopped, 8:11] = (speed - 2 * (speed * out).sum(1, keepdims=True) * out) * 0.02
        p.position[stopped] = places + out * 0.055 - p.f[stopped, 8:11]      # which is added below
        p.size[stopped] *= np.where((p.size[stopped] < 200000) & (p.b[stopped, 0x38] & 8 == 0), 2, 1)
        p.b[stopped, 0x38] |= 8
    p.position[:] += p.f[:, 8:11]
    ending = p.b[:, 0x38] & 8 != 0
    p.h[:, 27] += ending.astype(np.int16)
    age = np.maximum(p.h[:, 27], 1)
    p.size[:] += np.where(ending, -1.25 * GROWTH, GROWTH)
    p.colour[:] = alpha(p.colour, np.where(ending, 0.08 / (age / 7 + 1), 0.08) * 256)
    p.f[:, 10] += np.where(ending, 0.016, 0.008)
    p.f[:, 8:10] *= np.where(ending, 0.95, 1)[:, None]
    p.f[:, 12] += np.where(p.b[:, 0x38] & 1, 0.01, -0.01) / np.where(ending, age, 1)
    p.f[:, 12] += np.where(p.f[:, 12] < 0, 1, np.where(p.f[:, 12] > 1, -1, 0))
    p.spin[:] = (p.f[:, 12] * 256).astype(np.int64) & 255
    return p.size <= 0


def met(collision, places, ways):
    """What of (n, 3) ``places`` meets a wall on its way: (their numbers, where, the directions out of the wall)."""
    starts, ways = places.astype(np.float64), ways.astype(np.float64)
    cells, whose = np.unique(np.floor(starts / 4).astype(int), axis=0, return_inverse=True)
    shares, out = np.ones(len(starts)), np.zeros((len(starts), 3))
    for k in range(len(cells)):
        own = np.flatnonzero(whose.ravel() == k)
        ends = np.concatenate([starts[own], starts[own] + ways[own]])
        walls = collision.around(ends.min(0), ends.max(0))
        if len(walls):
            shares[own], out[own] = effects.faces(starts[own], ways[own], np.tile(walls, (len(own), 1, 1)), np.repeat(np.arange(len(own)), len(walls)))
    stopped = np.flatnonzero(out.any(1))
    return stopped, (starts + ways * shares[:, None])[stopped], out[stopped]


def flames(e, places, speeds, flags, life, size=10000.0):
    count = len(places)
    turn = e.random.uniform(-math.pi, math.pi, count)
    p = e.make(40, count, colour=0x14B2B2B2, life=life, size=size, position=places, far=128,
               texture=e.pictures(FLAMES)[0] + e.random.integers(0, 8, count), spin=(turn * 256).astype(np.int64) & 255)
    p.f[:, 8:11], p.f[:, 12], p.b[:, 0x38] = speeds, turn, flags


def glowing(p, _e):
    """Kind 43, update_accelerating_fade_in_out_effect_particle: half a second to come in; its life counts up."""
    p.life[:] += 1
    age, whole = p.life.astype(np.float32), p.h[:, 28].astype(np.float32)
    over, left = p.life > p.h[:, 28], 1 - age / np.maximum(whole, 1)
    fade = np.where(age < 30, age / 30, 1 - (age - 30) / np.maximum(whole - 30, 1))
    colour = p.b[:, 0x34:0x37].astype(np.float32) - left[:, None] * np.array([0.001, 0.0011, 0.00111], np.float32)
    p.b[:, 4:7] = np.maximum(colour, 0).astype(np.int64)
    p.b[:, 7] = (p.b[:, 0x37] * fade).astype(np.int64) & 255
    p.spin[:] += 1
    p.position[:] += p.f[:, 8:11]
    p.f[:, 10] += np.float32(0.0005)
    return over


def following(p, e):
    """Kind 26, update_source_attached_fading_effect_particle: a glow around an object. The objects here are ``spawned.Balls``, whose
    way along their wire is kept in words the game leaves unused."""
    over = timer(p.h[:, 18])
    left, whole = p.h[:, 18].astype(np.int64), p.i[:, 10]
    p.colour[:] = np.where(left < whole // 5, alpha(p.colour, p.i[:, 11] * left // np.maximum(whole // 3, 1)), p.colour)
    p.f[:, 12] += p.f[:, 13]
    p.f[:, 13] *= p.f[:, 14]
    for number in np.unique(p.i[:, 8]).tolist():
        own = p.i[:, 8] == number
        p.position[own] = e.wires[number].along(p.f[own, 12])
    return over


def smoking(p, _e):
    """Kind 23, update_moving_spinning_fade_in_out_effect_particle. As class 760 makes it: half a second to come in (3), then its
    life to go out (2). As a platform of Hoven does: ten ticks to come in (0), and twenty to go out (1)."""
    p.spin[:] += p.b[:, 0x28]
    p.position[:] += p.f[:, 12:15]
    p.size[:] *= p.f[:, 11]
    mode, whole, most = p.i[:, 9].copy(), p.b[:, 0x2B].astype(np.int64), p.b[:, 0x2A].astype(np.float64)
    ran = timer(p.life)
    gone = whole - p.life
    fade = np.where(mode == 2, p.life / np.maximum(whole, 1), np.minimum(gone / 30, 1))
    quick = np.where(mode == 1, p.life * (127 / 20), np.where(ran, 127, (10 - p.life) * 9.6 + 32))
    p.colour[:] = alpha(p.w[:, 8], np.where(mode < 2, quick, most * fade).astype(np.int64))
    full = (mode == 0) & ran
    p.i[full, 9], p.life[full] = 1, 20
    turn = (mode == 3) & (gone >= 30)
    p.i[turn, 9] = 2
    p.b[turn, 0x2B] -= 30
    return ran & ((mode == 1) | (mode == 2))


def flaring(p, e):
    """Kind 21, update_shrinking_effect_particle_with_secondary_spawns: shrinks and goes from one colour to another, and falls a
    little. The first ones leave another every second tick, and all slow down when they leave none."""
    over = timer(p.life)
    share = p.life / np.maximum(p.h[:, 28], 1).astype(np.float32)
    p.size[:], p.colour[:] = share * p.f[:, 15], tween(p.w[:, 13], p.w[:, 12], share)
    p.position[:] += p.f[:, 8:11]
    p.f[:, 10] -= np.float32(0.001)
    leaves = (p.h[:, 29] != 0) & (e.tick & 1 == 1)
    out = np.flatnonzero(leaves & ~over)
    if len(out):
        r, speed, count = e.random, p.f[out, 8:11], len(out)
        ways = along(r.uniform(-1, 1, (count, 3)), np.linalg.norm(speed, axis=1) * r.uniform(0.21, 0.25, count)) + speed
        flares(e, p.position[out], ways * r.uniform(0.75, 0.95, (count, 1)), p.colour[out], p.w[out, 13], r.integers(15, 21, count), 0, p.size[out])
    p.f[~leaves, 8:11] *= np.float32(0.96)
    return over


def flares(e, places, speeds, first, last, life, leaves, size=10000.0):
    p = e.make(21, len(places), colour=first, life=life, size=size, position=places, far=320, blend=ADDED,
               spin=e.random.integers(0, 256, len(places)))
    p.f[:, 8:11], p.w[:, 12], p.w[:, 13], p.h[:, 28], p.h[:, 29], p.f[:, 15] = speeds, first, last, life, leaves, size


def dancing(p, e):
    """Kind 69, update_mode_controlled_rotating_alpha_fade_particle, of mode 0: turns to and fro while it goes out."""
    p.position[:] += p.f[:, 8:11]
    turn = p.spin + (e.random.uniform(-64, 64, len(p))).astype(np.int64)
    p.spin[:] = np.where(turn > 255, turn - 255, turn) & 255
    over = timer(p.life)
    p.colour[:] = alpha(p.colour, p.life * p.f[:, 12] * p.h[:, 26])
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


def shrinking(p, e):
    """Kind 15, update_shrinking_effect_particle_with_gravity_and_secondary_spawns: falls, shrinks and slows down. One that leaves
    others behind does so every second tick, and does not slow down then."""
    over, whole = timer(p.life), np.maximum(p.h[:, 28], 1).astype(np.float32)
    left = p.life / whole
    p.size[:] = p.life * p.f[:, 15] / whole
    p.colour[:] = tween(p.w[:, 13], p.w[:, 12], left)
    p.position[:] += p.f[:, 8:11]
    p.f[:, 10] -= np.float32(TICK * TICK * 14.6)
    leaves = (p.h[:, 29] != 0) & (e.tick & 1 == 1)
    out = np.flatnonzero(leaves & ~over)
    if len(out):
        r, speed, count = e.random, p.f[out, 8:11], len(out)
        ways = along(r.uniform(-1, 1, (count, 3)), np.linalg.norm(speed, axis=1) * r.uniform(0.15, 0.25, count)) + speed
        falling(e, p.position[out], ways * r.uniform(0.75, 0.95, (count, 1)), p.colour[out], p.w[out, 13], r.integers(15, 31, count),
                p.size[out], blend=p.b[out, 3], texture=p.b[out, 2])
    p.f[~leaves, 8:11] *= np.float32(0.96)
    return over


def falling(e, places, speeds, first, last, life, size, leaves=0, blend=ADDED, texture=None):
    """spawn_shrinking_effect_particle_with_gravity_and_secondary_spawns"""
    p = e.make(15, len(places), colour=first, life=life, size=size, position=places, far=320, blend=blend, texture=texture,
               spin=e.random.integers(0, 256, len(places)))
    p.f[:, 8:11], p.w[:, 12], p.w[:, 13], p.h[:, 28], p.h[:, 29], p.f[:, 15] = speeds, first, last, life, leaves, size


def puffing_up(p, e):
    """Kind 8, update_animated_fading_effect_particle: grows, goes through the pictures of its list, and fades in its last six
    ticks."""
    p.position[:] += p.f[:, 8:11]
    over, whole, left = timer(p.life), np.maximum(p.i[:, 14], 1), p.life.astype(np.int64)
    p.size[:] += p.f[:, 15]
    p.colour[:] = tween(p.w[:, 13], p.w[:, 12], (left / whole).astype(np.float32))
    p.colour[:] = np.where(left < 6, alpha(p.colour, left * (p.colour >> np.uint32(24)) // 6), p.colour)
    pictures = np.array(e.pictures(8), np.uint8)
    p.b[:, 2] = pictures[np.minimum((whole - left) * 10 // whole, len(pictures) - 1)]
    return over


def blazing(p, e):
    """Kind 11, update_branching_and_fading_effect_particle, for those given no flags or ``SLOWLY``: a cloud of fire that opens and slows down, sets
    off five more when a sixth of its time is over, and so do these; then it goes over to its last colour and out, those that
    add to the picture after a quarter of that."""
    p.spin[:] += 1
    over, opens = np.zeros(len(p), bool), p.b[:, 0x39] & 1 == 0
    q = Rows(p.w[opens])
    if len(q):
        r, whole = e.random, q.b[:, 0x3B].astype(np.float32)
        q.position[:] += q.f[:, 8:11]
        q.f[:, 8:11] *= np.float32(0.8)
        out = np.flatnonzero((q.life == (whole * np.float32(0.85)).astype(np.int64)) & (q.b[:, 0x3A] < 2))
        if len(out):
            out = np.repeat(out, 5)
            blazes(e, q.position[out], q.f[out, 8:11], q.w[out, 12], q.w[out, 13], (whole[out] * r.uniform(0.9, 1.1, len(out))).astype(np.int64),
                   q.f[out, 15], q.f[out, 11] * r.uniform(0.85, 1.0, len(out)), q.b[out, 0x3A] + 1, q.b[out, 0x39])
        x, left = q.f[:, 15], q.life.astype(np.float32)          # in single precision, whose rounding shows here
        by = (whole * 8 - whole * 3 * x) / (x * 8 * x + x * 8)
        square = (whole * 3 + by * 8 * x) / (x * -8)
        root = np.sqrt(by * by - square * 4 * (whole - left))
        q.size[:] = np.maximum((-by + root) / (square + square), (-by - root) / (square + square))
        away = np.linalg.norm(q.position - e.eye, axis=1)
        q.size[:] *= np.where(away < 10, away * 0.075 + 0.25, 1)
        q.colour[:] = tween(q.w[:, 13], q.w[:, 12], left / whole)
        done = timer(q.life)
        life = r.integers(q.b[done, 0x3B].astype(np.int64) * 2, q.b[done, 0x3B].astype(np.int64) * 3 + 1)
        life = life * np.where(q.b[done, 0x39] & SLOWLY, 5, 1) & 255
        q.w[done, 12], q.w[done, 13] = q.w[done, 13], np.where(q.b[done, 3] == ADDED, 0, 0xF2F3F3F)
        q.b[done, 0x39], q.b[done, 0x3B], q.life[done] = q.b[done, 0x39] | 1, life, life
        p.w[opens] = q.w
    q = Rows(p.w[~opens])
    if len(q):
        whole, left = q.b[:, 0x3B].astype(np.float32), q.life.astype(np.int64)
        later, turns = (whole * np.float32(0.75)).astype(np.int64) + 1, (whole * np.float32(0.25)).astype(np.int64) + 1
        q.f[:, 10] += np.float32(TICK * TICK * 3)
        q.position[:] += q.f[:, 8:11]
        q.f[:, 8:11] *= np.float32(0.98)
        going, adds = left > later, q.b[:, 3] == ADDED
        q.colour[:] = np.where(going, tween(q.w[:, 13], q.w[:, 12], ((left - later) / turns).astype(np.float32)),
                               np.where(adds, q.colour, alpha(q.colour, left * 15 // later)))
        q.life[~going & adds] = 0
        over[~opens] = timer(q.life)
        p.w[~opens] = q.w
    return over


SLOWLY = 8                # a flag of kind 11: it goes out over a time five times as long, of which the game keeps the low byte


def blazes(e, places, speeds, first, last, life, size, pace, turn=0, flags=0):
    """FUN_L00_0026a9f0: ``pace``: how fast each strays from its speed; ``turn``: how many it follows from."""
    count, r = len(places), e.random
    p = e.make(11, count, colour=first, life=life, size=0, position=places, far=320, spin=r.integers(0, 256, count),
               blend=np.where(r.integers(0, 100, count) < 20, BLENDED, ADDED))
    p.f[:, 8:11] = speeds + along(r.uniform(-1, 1, (count, 3)), np.broadcast_to(pace, count))
    p.f[:, 11], p.f[:, 15], p.w[:, 12], p.w[:, 13] = np.multiply(pace, 0.75), size, first, last
    p.b[:, 0x39], p.b[:, 0x3A], p.b[:, 0x3B] = flags, turn, life


# The colours of fire, as it starts and as it ends: burst_first_color_palette and burst_second_color_palette, the same in every level.
HOT = np.array((0x4F008FFF, 0x4F008FFF, 0x4F007FFF, 0x4F006FFF, 0x2FFFFFFF, 0x2FFFFFFF), np.uint32)
BURNT = np.array((0x2F005F7F, 0x2F004F7F, 0x2F003F7F, 0x2F00004F, 0x2F000000, 0x3F000000), np.uint32)


def explosion(e, place, embers, clouds, smokes, scale=1.0):
    """rendering/effects/spawn_explosion.c, the particles of it; its glows, debris and light are ``spawned.Flashes``,
    ``spawned.Shards`` and ``lights.Flashes``."""
    r, away = e.random, float(np.linalg.norm(e.eye - place))
    at = lambda count: np.tile(place, (count, 1))
    turn, rise = r.uniform(-math.pi, math.pi, embers), r.uniform(math.radians(15), math.radians(80), embers)
    ways = np.stack([np.cos(turn) * np.cos(rise), np.sin(turn) * np.cos(rise), np.sin(rise)], -1) * (r.uniform(7, 10.5, (embers, 1)) * TICK * scale)
    falling(e, at(embers), ways + (0, 0, 3 * TICK), 0x4F007FFF, 0x1F00007F, r.integers(60, 121, embers), 40000 * scale, 1)
    count = clouds if away >= clouds * 2 else int(away) // 2
    if count:
        pace, up = (r.uniform(8, 10, count) - max(7 - away, 0)) * TICK * scale, np.array([0, 0, 8 * TICK * scale])
        blazes(e, at(count), up, r.choice(HOT, count), r.choice(BURNT, count), r.integers(15, 21, count), 400000 * scale, pace)
        blazes(e, at(count), up, 0x7FFFFFFF, 0xFFFFFF, r.integers(5, 11, count), 400000 * scale, pace * 0.5)
    billows(e, at(smokes), r.integers(30, 46, smokes), scale)


def billows(e, places, life, scale):
    """The puffs of fire of an explosion, by spawn_particle_alt_9768."""
    r, count = e.random, len(places)
    first, last = r.choice(HOT, count), r.choice(BURNT, count)
    p = e.make(8, count, colour=first, life=life, size=0, position=places, far=320, blend=ADDED)
    p.f[:, 8:11] = along(r.uniform(-1, 1, (count, 3)), r.uniform(0, 3, count) * TICK * scale)
    p.w[:, 12], p.w[:, 13], p.i[:, 14], p.f[:, 15] = first, last, life, 200000 / life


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
    p = e.make(45, count, colour=colours, life=4, size=size * UNIT, position=places, far=64, near=0.5, blend=ADDED,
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


def trailing(p, _e):
    """Kind 4, update_damped_effect_particle: grows, slows down and goes from one colour to another."""
    whole, left = np.maximum(p.i[:, 15], 1), p.life.astype(np.int64)
    p.size[:] = (p.h[:, 28].astype(np.int64) * (whole - left) // whole + p.h[:, 29]) * 1000.0
    p.f[:, 8:11] *= np.float32(0.98)
    p.position[:] += p.f[:, 8:11]
    p.spin[:] += 1
    p.colour[:] = tween(p.w[:, 13], p.w[:, 12], (left / whole).astype(np.float32))
    return timer(p.life)


def carried(p, e):
    """Kind 74 of Going Commando (level 25, 0x349DB0): as ``trailing``, but it moves in the axes of the object that gave it, ``e.carrier``'s."""
    first, last, growth, size, whole = (np.array(values)[p.i[:, 15]] for values in zip(*e.carrier.jets))
    left = p.life.astype(np.int64)
    p.size[:] = (growth * (whole - left) // whole + size) * 1000.0
    p.f[:, 8:11] *= np.float32(0.98)
    p.f[:, 12:15] += p.f[:, 8:11]
    places, axes = e.carrier.at(e.now)
    own = p.i[:, 11]
    p.position[:] = places[own] + np.einsum('nk,nkj->nj', p.f[:, 12:15], axes[own])
    p.spin[:] += 1
    p.colour[:] = tween(last, first, (left / whole).astype(np.float32))
    return timer(p.life)


def trails_of(e, places, speeds, first, last, life, size, growth, blend=ADDED):
    """spawn_effect"""
    count = len(places)
    p = e.make(4, count, colour=first, life=life, size=0, position=places, far=320, blend=blend, spin=e.random.integers(0, 256, count))
    p.f[:, 8:11], p.w[:, 12], p.w[:, 13], p.h[:, 28], p.h[:, 29], p.i[:, 15] = speeds, first, last, growth, size, life


def swelling(p, _e):
    """Kind 5, update_scalar_and_fade_effect_particle: grows, and fades in its last six ticks."""
    over = timer(p.i[:, 8])
    p.size[:] += p.f[:, 9]
    left = p.i[:, 8].astype(np.int64)
    p.colour[:] = np.where(left < 6, alpha(p.colour, left * 127 // 6), p.colour)
    return over


def crackling(p, _e):
    """Kind 53, update_moving_size_alpha_tween_particle: it flares up in five ticks and goes out over the rest, falling."""
    whole, left = p.h[:, 20].astype(np.float32), p.life.astype(np.float32)
    first, last, most = p.f[:, 8], p.f[:, 9], p.b[:, 0x2B].astype(np.float32)
    half, early = (first + last) * 0.5, whole - left < 6
    p.spin[:] += p.b[:, 0x2A]
    share = np.where(early, (whole - left) / 5, left / np.maximum(whole - 6, 1))
    p.size[:] = np.where(early, last + (half - last) * share, first + (half - first) * share)
    p.colour[:] = alpha(p.colour, np.where(early, most + (most // 2 - most) * share, most // 2 * share))
    p.position[:] += p.f[:, 11:14]
    p.f[:, 13] -= p.f[:, 14]
    return ((p.position < 2) | (p.position > 1021)).any(axis=1) | timer(p.life)


def spraying(p, e):
    """Kind 35, update_ballistic_effect_particle_with_contact_spawns: a drop that flies up and falls; every other one looks for water,
    and ends in a ring there. ``f[11]``, which the game leaves unused, has the water's height here."""
    old = p.position[:, 2].copy()
    p.position[:] += p.f[:, 8:11]
    met_ = (p.i[:, 12] == 1) & (old >= p.f[:, 11]) & (p.position[:, 2] < p.f[:, 11])
    if met_.any():
        places = p.position[met_].astype(np.float64)
        places[:, 2] = p.f[met_, 11]
        rings(e, places, (e.random.integers(0x14, 0x1A, len(places)) << 24 | 0x808080).astype(np.uint32), 0.2, 5250)
    p.f[:, 10] -= p.f[:, 15]
    p.spin[:] += 2
    p.i[:, 13] -= 1
    fades = (p.i[:, 13] <= 0) | (p.position[:, 2] < p.f[:, 14])
    p.b[fades, 7] -= 16                       # from 0x80 down, past nought
    return met_ | fades & (p.b[:, 7] >= 0x80)


def sprays(e, places, speeds, sea):
    """FUN_L00_0026f548, as what drips into water asks for it."""
    r, count = e.random, len(places)
    p = e.make(35, count, colour=0x80808080, life=0, size=r.uniform(10500, 16800, count), position=places, far=32, near=0.5)
    p.f[:, 8:11], p.f[:, 11], p.f[:, 14], p.f[:, 15] = speeds, sea, np.asarray(places)[:, 2], r.uniform(10.5, 18, count) * TICK * TICK
    p.i[:, 12], p.i[:, 13] = r.integers(0, 2, count), r.integers(90, 121, count)


def widening(p, _e):
    """Kind 46, update_expanding_rotating_alpha_fade_particle: a ring on water that grows, turns ever slower and goes out."""
    p.position[:] += p.f[:, 8:11]
    p.size[:] += 5880
    p.f[:, 13] *= np.float32(0.98)
    p.f[:, 12] += p.f[:, 13]
    p.spin[:] = p.f[:, 12].astype(np.int64) & 255
    p.life[:] -= 1
    out = p.life == 0
    p.life[out] = 1
    p.colour[out] -= np.uint32(0x1000000)
    return p.colour >> np.uint32(24) == 0


def foaming(p, _e):
    """Kind 56, update_expanding_damped_rgb_fading_particle: foam that widens where it is and darkens away."""
    p.f[:, 8:11] *= np.float32(0.975)
    p.position[:] += p.f[:, 8:11]
    p.size[:] += 6300
    left = p.b[:, 4].astype(np.int64) - 4
    over = left <= 0
    p.b[:, 4:7], p.b[:, 7] = np.where(over, p.b[:, 4], left)[:, None], np.where(over, p.b[:, 7], 0x60)
    return over


def pulsing(p, _e):
    """Kind 57, update_expanding_alpha_pulse_particle: foam that widens, turns ever slower, comes up and goes out."""
    p.position[:] += p.f[:, 8:11]
    p.size[:] += 5880
    p.f[:, 13] *= np.float32(0.98)
    p.f[:, 12] += p.f[:, 13]
    p.spin[:] = p.f[:, 12].astype(np.int64) & 255
    p.life[:] -= 1
    left = p.life.astype(np.int64)
    p.colour[:] = (np.where(left > 0x40, 0x80 - left, left) << 24 | 0x808080).astype(np.uint32)
    return left <= 0


def bubbling(p, e):
    """Kind 34, update_swaying_and_fading_effect_particle: a bubble that sways, across the view, up to the surface."""
    over, r, near = timer(p.life), e.random, 1.3 * 40 * TICK
    above, close = p.position[:, 2] > p.f[:, 12], p.f[:, 12] < p.position[:, 2] + near
    p.f[above, 10] = 0
    ends = above | close & (r.integers(0, 20, len(p)) == 0)
    p.life[ends] = np.minimum(p.life[ends], 12)
    left = p.life.astype(np.int64)
    p.colour[:] = np.where(left < 14, alpha(p.colour, (p.colour >> np.uint32(24)).astype(np.int64) * left // 14), p.colour)
    p.size[:] = np.minimum(p.size + 840, p.f[:, 11])
    p.f[:, 8:10] *= np.float32(0.97)
    p.position[:] += p.f[:, 8:11]
    p.f[:, 10] += np.clip(1.3 * TICK - p.f[:, 10], -5 * TICK * TICK, 5 * TICK * TICK)
    p.f[:, 13] += p.f[:, 14]
    across = np.array([-e.forward[1], e.forward[0]]) / max(math.hypot(*e.forward[:2]), 1e-6)
    p.position[:, :2] += across * (np.sin(p.f[:, 13]) * p.f[:, 15])[:, None]
    return over


def orbiting(p, _e):
    """Kind 62, update_mode_controlled_alpha_fade_particle: one that a nanotech ball leaves goes out by the same step each tick; one of
    its eight lights (``life`` 1 here) is made anew each tick."""
    lights = p.h[:, 17] == 1
    left = (p.colour >> np.uint32(24)).astype(np.int64) - p.h[:, 16]
    over = np.where(lights, timer(p.h[:, 18]), left <= 0)
    p.colour[:] = alpha(p.colour, np.maximum(left, 0))
    return over


def running(p, _e):
    """Kind 79, update_moving_fading_particle: goes straight on and fades."""
    p.position[:] += p.f[:, 8:11]
    over = timer(p.life)
    left = p.life.astype(np.float32)
    p.colour[:] = tween(p.colour & np.uint32(0xFFFFFF), p.colour, (left - 1) / np.maximum(left, 1))
    return over


def bubble(p, _e):
    """Kind 98 of Going Commando (level 14, 0x34AFC0): fades, shrinks and turns as it goes, faster and faster."""
    over = timer(p.life)
    p.b[:, 7] += p.b[:, 0x34]
    p.position[:] += p.f[:, 8:11]
    p.spin[:] += p.b[:, 0x35]
    p.size[:] += p.f[:, 12]
    p.f[:, 10] -= p.f[:, 11]
    return over


class Streak:
    """What kind 86 of Up Your Arsenal goes through: colours, sizes (a thousand of them make the stored size) and the ticks that go with each."""

    def __init__(self, colours, sizes, times, life):
        self.colours, self.sizes, self.times, self.life = np.array(colours, np.uint32), np.array(sizes, np.float64), np.array(times), life

    def at(self, ages):
        """(the colours, the stored sizes) after so many ticks."""
        key = np.clip(np.searchsorted(self.times, ages, 'left') - 1, 0, len(self.times) - 2)
        share = (ages - self.times[key]) / (self.times[key + 1] - self.times[key])
        return tween(self.colours[key], self.colours[key + 1], share), (self.sizes[key] + (self.sizes[key + 1] - self.sizes[key]) * share) * 1000


def darting(p, e):
    """Kind 86 of Up Your Arsenal (level 13, 0x44C2D0): a streak of a jet, which goes through its ``Streak`` (``e.streaks``) and turns."""
    p.position[:] += p.f[:, 8:11]
    p.spin[:] += p.b[:, 0x38]
    for which in np.unique(p.i[:, 12]):
        own, streak = p.i[:, 12] == which, e.streaks[which]
        p.colour[own], p.size[own] = streak.at(streak.life - p.life[own].astype(np.int64))
    return timer(p.life)


def fading(p, _e):
    """Kind 117 of Up Your Arsenal: fades evenly, and may shrink as evenly."""
    over = timer(p.life)
    share = p.life / np.maximum(p.h[:, 30], 1)
    p.position[:] += p.f[:, 8:11]
    p.size[:] = p.f[:, 14] + (p.f[:, 13] - p.f[:, 14]) * share
    p.colour[:] = alpha(p.colour, p.h[:, 31] * share)
    p.f[:, 12] += p.f[:, 11]
    p.spin[:] = p.f[:, 12].astype(np.int64) & 255
    return over


def draining(p, e):
    """Kind 120 of Up Your Arsenal: a streak from a ring to its middle, ``e.drain``'s. Its inner end leaves first; both are coloured by
    how far they have come."""
    over, drain = timer(p.life), e.drain
    left, own = p.life.astype(np.float64), p.i[:, 12]
    outer = np.minimum(drain.RADIUS, p.f[:, 14] * left)
    inner = np.maximum(drain.RADIUS - p.f[:, 14] * (p.i[:, 15] - left), 0.0)
    way = np.einsum('nk,nkj->nj', np.column_stack([np.sin(p.f[:, 13]), np.cos(p.f[:, 13])]), drain.turned[own, :2])
    p.position[:] = drain.rings[own] + way * outer[:, None]
    p.f[:, 8:11] = drain.rings[own] + way * inner[:, None]
    p.f[:, 7], p.f[:, 11] = drain.WIDE * left / p.i[:, 15], drain.WIDE * 2
    p.colour[:], p.w[:, 3] = (tween(*drain.colours, 1 - far / drain.RADIUS) for far in (outer, inner))
    return over


UPDATES = {1: splash, 2: spark, 4: trailing, 5: swelling, 6: driven, 8: puffing_up, 11: blazing, 15: shrinking, 16: debris, 21: flaring, 22: exhaust, 23: smoking, 26: following,
           34: bubbling, 35: spraying, 40: flame, 43: glowing, 41: ageing, 45: rippling, 46: widening, 53: crackling, 56: foaming, 57: pulsing,
           59: ageing, 60: drifting, 62: orbiting, 64: bursting, 69: dancing, 71: seeking, 73: snowflake, 74: carried, 77: blowing, 79: running, 86: darting, 98: bubble,
           117: fading, 120: draining}


# -- the engine -----------------------------------------------------------------------------------------------------

class Particles:
    """All particles of a level. ``emitters``: what gives them off; ``pictures(kind)``: the particle textures of a kind."""

    weather = True   # drawn with the particles

    def __init__(self, emitters, pictures, seed=1):
        self.random, self.tick, self.pictures = np.random.default_rng(seed), 0, pictures
        self.emitters, self.living, self.new = emitters, {}, {}
        self.eye, self.share, self.sources = None, 1.0, np.zeros((0, 32), np.float32)
        self.collision = None         # the level's ``effects.Collision``, where an emitter's particles need it
        self.now, self.clock = 0, 0   # the tick of the level's time that is made, and that of the last step's end
        self.hidden = frozenset()     # the classes that give nothing now: those whose objects the viewer does not show
        for emitter in emitters:
            emitter.start(self)

    def __len__(self):
        return sum(map(len, self.living.values()))

    def make(self, kind, count, *, colour, life, size, position, far, near=1.0, blend=BLENDED, texture=None, spin=0, draw=0):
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
            on = emitter.near(self.eye, self.share) if emitter.number not in self.hidden else ()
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
        self.clock += ticks
        if self.eye is None or np.linalg.norm(eye - self.eye) > JUMP:
            ticks = max(ticks, WARM_UP)
        self.eye = eye
        for self.now in range(self.clock - ticks + 1, self.clock + 1):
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

    reach, number = 128.0, None   # ``number``: the class

    def start(self, engine):
        pass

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


def sparks(e, places, first, second, colours, times, options=-1, far=128, near=1.0):
    """spawn_spark: ``first`` and ``second`` (n, 4) are a velocity and a size, before and after; ``colours`` two of (n,) numbers;
    ``times`` three of (n,) ticks: coming in, going over, going out. ``options``: a kind whose first texture to take, 0x10000 to
    add."""
    count = len(places)
    size = [(v[:, 3] * 210).astype(np.int64) for v in (first, second)]
    picture = e.pictures(SPARK_LIST if options == -1 else options & 0xFFFF)[0]
    p = e.make(SPARK, count, colour=colours[0], life=times[0], size=0, position=places, far=far, near=near,
               blend=ADDED if options != -1 and options & 0x10000 else BLENDED, texture=picture, spin=e.random.integers(0, 255, count))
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
    p = e.make(60, len(places), colour=colour, life=life, size=size * UNIT, position=places, far=64, near=0.25, blend=ADDED,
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


class Orbits(Emitter):
    """shared/pickups/nanotech_ball.c, class 806: the eight lights that circle each ball of a nanotech crate, class 501, and their
    trails, which last longer within 10 units. All balls' lights circle together, each ball's turned its own way."""

    COLOUR, STEP, SPIN, RADIUS, TRAIL, LIGHT = 0x7F7F4040, math.radians(4.0), 4, 0.25, 10000.0, 60000.0
    CLOSE, LONG, SHORT = 10.0, 40, 5

    def __init__(self, things, seed=1):
        super().__init__([thing['position'] for thing in things])
        self.phases, random = glows.ball_phases(len(things)), np.random.default_rng(seed)
        turn, rise = random.uniform(0, 2 * math.pi, len(things)), random.uniform(-math.pi / 2, math.pi / 2, len(things))
        ways = np.stack([np.cos(turn) * np.cos(rise), np.sin(turn) * np.cos(rise), np.sin(rise)], -1)
        self.turns = about_axes(ways, random.uniform(math.pi / 4, math.pi / 2, len(things)) * random.choice((-1, 1), len(things)))
        one, two, three = turned([things[0]['rotation']])[0]
        self.first = np.array([one, two, three, *map(glows.unit, (one + three, one + two, two - three, one - three, one - two))])
        about = np.array([three, one, two, *map(np.cross, self.first[3:], (two, three, one, two, three))])
        self.beside = np.cross(about / np.linalg.norm(about, axis=1, keepdims=True), self.first)

    def spots(self, tick, on):
        """(n, 8, 3): the lights of some balls."""
        angle = (tick * self.STEP) % (2 * math.pi)
        around = (self.first * math.cos(angle) + self.beside * math.sin(angle)) * self.RADIUS
        rise = 0.5 + np.sin(self.phases[on] + tick * glows.Balls.SWING) * glows.Balls.BOB
        return around @ self.turns[on] + self.places[on][:, None] + rise[:, None, None] * np.array([0, 0, 1.0])

    def tick(self, e, on):
        spots = self.spots(e.now, on)
        life = np.repeat(np.where(np.linalg.norm((self.places[on] - e.eye)[:, :2], axis=1) > self.CLOSE, self.SHORT, self.LONG), 8)
        for mode, size, spin in ((0, self.TRAIL, e.random.integers(0, 255, len(life))), (1, self.LIGHT, e.now * self.SPIN & 255)):
            p = e.make(62, len(life), colour=self.COLOUR, life=life, size=size, position=spots.reshape(-1, 3), far=128, blend=ADDED,
                       texture=e.pictures(62)[mode], spin=spin)
            p.h[:, 16], p.h[:, 17], p.h[:, 18] = 0 if mode else 127 // life, mode, 2


class Targets(Emitter):
    """shared/props/swingshot_versatarget.c, class 803: sparks that cross a target the Swingshot can pull, along its second axis."""

    reach = 64.0

    def tick(self, e, on):
        if e.tick & 1:
            way = along(self.axes[on, 1], -1.0 if e.tick & 4 else 1.0)
            glints(e, self.places[on] + way, way * (-2 / 30), 0x60408080, 30, 1.25)


# -- what flies: its places come from outside ------------------------------------------------------------------------------

FULL = 0xD8   # bytes of class 27's settings


def puffs(e, places, speeds, first, last, life, size):
    """spawn_effect_particle_with_target_scalar: smoke that grows to five times its size, from one colour to another."""
    p = e.make(22, len(places), colour=first, life=life, size=size * 0.2, position=places, far=224, spin=e.random.integers(0, 256, len(places)))
    p.f[:, 8:11], p.f[:, 11], p.f[:, 15] = speeds, 1.24 * TICK * TICK, size * 0.8 / life
    p.w[:, 12], p.w[:, 13], p.i[:, 14] = first, last, life


class Flying(Emitter):
    """What objects that move trail behind them. ``where(tick)``: the places (n, 3) and matrix rows (n, 3, 3) with the scale, as
    ``turned`` gives them, of all objects of the class in the gameplay file's order at a tick of the level's time; a place of an
    object that is not there is not a number. ``spots`` (k, 3): from where on an object, in its own units."""

    def __init__(self, count, where, spots):
        super().__init__(np.full((count, 3), np.nan))
        self.where, self.spots, self.when = where, np.reshape(spots, (-1, 3)), None

    def tick(self, e, on):
        """``near`` has no time, so whose turn it is is settled here."""
        places, axes = self.where(e.now)
        old = self.places if self.when == e.now - 1 else self.where(e.now - 1)[0]
        self.places, self.when = np.asarray(places, np.float64), e.now
        self.moved = self.places - old
        far = np.linalg.norm(self.places - e.eye, axis=1)
        on = np.flatnonzero((far < self.reach * e.share + MARGIN) & (np.linalg.norm(self.moved, axis=1) < 8))   # not one that starts anew
        if len(on):
            self.give(e, on, self.places[on, None] + np.einsum('kj,njl->nkl', self.spots, np.asarray(axes)[on]))

    def near(self, _eye, _share):
        return self.places


class Trails(Flying):
    """The sparks behind ships, one a tick from each spot: l08/mobys/path_following_moby.c, class 438, and
    shared/vehicles/background_ship_1.c and _2.c, classes 1212, 1213 and 1973, whose 15 numbers have one layout. ``size``: a
    divisor of theirs."""

    def __init__(self, count, where, spots, numbers, reach, size=1.0):
        super().__init__(count, where, spots)
        self.shares, self.stray, self.span, self.numbers, self.size = numbers[:2], numbers[2], numbers[3:6], numbers[6:], size
        self.reach = self.far = reach

    def give(self, e, on, places):
        moved, r = np.repeat(self.moved[on], len(self.spots), 0), e.random
        count, slack, sizes, colours = len(moved), self.numbers[0], self.numbers[1:5], self.numbers[5:]
        first, second = (np.concatenate([moved * share, np.zeros((count, 1))], 1) for share in self.shares)
        second[:, :3] += strays(e, count, *sorted((0, self.stray * TICK)))
        first[:, 3], second[:, 3] = some(r, sizes[:2], count) / self.size, some(r, sizes[2:], count) / self.size
        longer = lambda ticks: (ticks * r.uniform(1 - slack, 1 + slack, count)).astype(np.int64)
        sparks(e, places.reshape(-1, 3), first, second, [tween(*colours[:2], r.random(count)), tween(*colours[2:], r.random(count))],
               [(self.span[0] * r.random(count) + 1).astype(np.int64), longer(self.span[1]), longer(self.span[2])], far=self.far, near=2.0)


class Puffing(Flying):
    """l03/mobys/red_ship_1.c, update_moby_emitter_effects: the smoke of Metropolis' traffic. ``every``: None for each tick, else
    the ticks between two bursts of those slower than 40 units a second. ``share`` of the ship's speed goes along."""

    FORMS = {116: (2, 1, None, 84.0, 0.15, 0.35, 20, 84000, 0x8040C0F0),   # joints, a joint, ticks, reach, stray, share, life, size, colour
             118: (1, 15, (7, 20), 90.0, 1.2, 0.5, 45, 168000, 0x80808080),
             **dict.fromkeys((115, 117, 120, 132), (1, 10, (7, 20), 75.0, 0.6, 0.7, 35, 105000, 0x80808080))}

    def __init__(self, count, where, spots, form):
        super().__init__(count, where, spots)
        _joints, self.many, self.every, self.reach, self.stray, self.share, self.life, self.size, self.colour = form

    def give(self, e, on, places):
        if self.every:
            out = np.isin(on, self.due(on))
            self.wait[on[out]] = e.random.integers(self.every[0], self.every[1] + 1, out.sum())
            out &= (np.linalg.norm(self.moved[on], axis=1) < 40 * TICK) & (np.linalg.norm(self.places[on] - e.eye, axis=1) < self.reach)
            on, places = on[out], places[out]
        spots = np.repeat(places.reshape(-1, 3), self.many, 0)
        if len(spots):
            along_ = np.repeat(self.moved[on] * self.share, self.many * len(self.spots), 0)
            puffs(e, spots, strays(e, len(spots), self.stray * TICK, self.stray * TICK) + along_, self.colour, 0x808080, self.life, self.size)


class Driven(Emitter):
    """l01/mobys/spark_particle_emitter.c, class 27: particles described by the settings of their emitter alone."""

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
                   far=(kind >> 5) * 32, blend=ADDED if kind & 1 else BLENDED, texture=self.pictures[k], spin=(spin * 255).astype(np.int64) & 255)
        p.f[:, 8:11], p.i[:, 11], p.f[:, 12], p.f[:, 13] = speed, self.first + k, fade, spin
        for n, v in enumerate((red, green, blue)):
            p.b[:, 0x38 + n] = int(v * 65535) & 255


class Jets(Flying):
    """shared/vehicles/gunship.c: a jet of class 660 takes its class 27 along at its first joint and turns its flow away from its
    middle. ``driven``: the ``Driven`` with those of each jet in turn."""

    def __init__(self, count, where, spots, driven):
        super().__init__(count, where, spots)
        self.driven, self.reach = driven, driven.reach

    def start(self, engine):
        self.driven.start(engine)

    def give(self, e, on, places):
        self.driven.places[on], self.driven.raw[on, 0x80 // 4:0x8C // 4] = places[:, 0], along(places[:, 0] - self.places[on], 1.0)
        self.driven.words[on, 0x70 // 4] |= 0x1000
        self.driven.tick(e, on)


class Traffic(Flying):
    """l16/mobys/path_walker.c, classes 1667, 1669 and 1671: the haze behind the ships around Kalebo III, from each every other tick.
    ``turns``: 0 or 1 per ship, by its place among all objects."""

    BEHIND, SPAN, LIFE = 0.5, 75.0, 35

    def __init__(self, count, where, turns, words):
        super().__init__(count, where, (0, 0, 0))
        self.turns, self.reach = np.array(turns), self.SPAN
        self.first, self.last, self.share, self.stray, self.size = words

    def give(self, e, on, places):
        own = (self.turns[on] == e.now % 2) & (np.linalg.norm(self.places[on] - e.eye, axis=1) < self.SPAN)
        on, count = on[own], int(own.sum())
        if not count:
            return
        ahead = along(np.asarray(self.where(e.now)[1])[on, 0], 1.0)
        around, over = e.random.uniform(-math.pi, math.pi, (2, count))
        aside = np.stack([np.cos(around) * np.cos(over), np.sin(around) * np.cos(over), np.sin(over)], -1) * self.stray * TICK
        speeds = ahead * (np.linalg.norm(self.moved[on], axis=1) * self.share)[:, None] + aside
        puffs(e, self.places[on] - ahead * self.BEHIND, speeds, self.first, self.last, self.LIFE, self.size * UNIT)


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
        p.b[:, 3] = np.where(few, ADDED, BLENDED)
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
        p = e.make(77, count, colour=0x50504040, life=life, size=size * UNIT, near=0.5, far=128, blend=ADDED, spin=0xA0,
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
                   position=places, far=224, blend=np.where(r.integers(0, 2, count), BLENDED, ADDED))
        p.w[:, 8], p.i[:, 9], p.b[:, 0x2A], p.b[:, 0x2B] = shade, 3, most, life
        p.b[:, 0x28] = r.integers(low, high + 1, count) * np.where(r.integers(0, 2, count), 1, -1) & 255
        p.f[:, 11] = r.uniform(1, growth, count)
        p.f[:, 12:14], p.f[:, 14] = r.uniform(-0.25, 0.25, (count, 2)) * TICK, rise * TICK


class Torches(Emitter):
    """l10/mobys/timed_effect_emitter.c, class 702: flames that blow for a time and rest for a time."""

    def __init__(self, things, collision=None):
        super().__init__([t['position'] for t in things], [t['rotation'] for t in things])
        self.collision = collision
        self.speeds, self.times = np.zeros(len(things)), np.zeros((len(things), 2), int)
        for k, thing in enumerate(things):
            self.speeds[k], *self.times[k] = struct.unpack_from('<f2i', thing['settings'])
        self.blows = np.zeros(len(things), bool)

    def start(self, engine):
        engine.collision = self.collision

    def tick(self, e, on):
        blowing_ = on[self.blows[on]]
        now = self.due(on)
        self.wait[now] = self.times[now, np.where(self.blows[now], 1, 0)]
        self.blows[now] ^= True
        if len(blowing_):
            speed = self.axes[blowing_, 2] * (self.speeds[blowing_] * 3 * TICK)[:, None]
            for step in range(3):
                flames(e, self.places[blowing_] + speed * 0.33 * step, speed, 0x40, 18)


class Burning(Emitter):
    """l08/mobys/flickering_mesh_effect.c, class 671: the embers and the smoke along the foot of a screen of fire, which
    ``glows.Screens`` draws. Its settings ask for no light in this game's levels."""

    reach = 224.0

    def __init__(self, things):
        super().__init__([t['position'] for t in things], [t['rotation'] for t in things])
        self.own = [t['settings'] for t in things]
        self.ember, self.puff = np.zeros((2, len(things)), np.int16)

    def _spots(self, r, at, own, spread, apart):
        """Where a new one starts, and how high it is in the arch."""
        part = r.uniform(-1, 1) * spread
        part = r.uniform(-abs(part), abs(part)) if own == 'puff' else r.uniform(min(part, 0), max(part, 0))
        arch = math.sqrt(abs(math.cos(part * math.pi)))
        width = struct.unpack_from('<f', self.own[at])[0] / 2
        return part, arch, self.places[at] + self.axes[at, 0] * part * width + self.axes[at, 2] * (apart[0] + arch * apart[1])

    def tick(self, e, on):
        r = e.random
        for at in on.tolist():
            own = self.own[at]
            f = lambda place, form: struct.unpack_from('<' + form, own, place)
            if timer(self.ember[at:at + 1])[0]:
                life, count, self.ember[at] = f(0xF0, 'h2B')
                for _ in range(count):
                    part, _arch, spot = self._spots(r, at, 'ember', *f(0xF4, 'f'), f(0xFC, '2f'))
                    (wide, high), size = f(0xDC, '2f'), r.uniform(*f(0xE4, '2f'))
                    p = e.make(43, 1, colour=0, life=0, size=size, position=spot, far=128, blend=ADDED, spin=r.integers(0, 256))
                    p.f[:, 8:11] = r.uniform(-wide, wide), r.uniform(-wide, wide), r.uniform(0, high)
                    p.b[:, 0x34:0x38], p.h[:, 28] = [*own[0xEC:0xEF], int(own[0xEF] * part) & 255], life
            if timer(self.puff[at:at + 1])[0]:
                low, high_, count, self.puff[at] = f(0x11C, '2h2B')
                for _ in range(count):
                    _part, arch, spot = self._spots(r, at, 'puff', *f(0x124, 'f'), f(0x12C, '2f'))
                    (wide, high), size, life, share = f(0x104, '2f'), r.uniform(*f(0x10C, '2f')), r.integers(low, high_ + 1), f(0x128, 'f')[0]
                    first, second = f(0x114, '2I')
                    puffs(e, spot[None], np.array([r.uniform(-wide, wide), r.uniform(-wide, wide), r.uniform(0, high)])[None]
                          * (1 - share + arch * share), first, second, life, size)


class Beams(Emitter):
    """shared/props/electric_beam.c, class 1224: the sparks that fly off a beam as it strikes, from the points of the beam that
    ``glows.Bolts`` draws."""

    reach, MARGIN = 80.0, 0.0
    ENDS = (35, 39)              # the last points of the first two branches

    def __init__(self, strikes, colours, width, pictures):
        super().__init__(strikes.boxes[:, 3])
        self.strikes, self.colours, self.width, self.pictures = strikes, colours, width, pictures

    def tick(self, e, on):
        r, spots, ways, first, pictures = e.random, [], [], [], []
        for k in on.tolist():
            strike, gone = self.strikes.at(k, e.now) or (None, 0)
            if strike and gone == 0:
                points = [*range(0, self.strikes.POINTS, 8), *self.ENDS]
                spots.append(strike['points'][points])
                ways.append(strike['moves'][points])
                first += [k >> 1 for k in points[:4]] + (strike['starts'][:2] >> 1).tolist()
                pictures += [*r.choice(self.pictures, 4), self.pictures[1], self.pictures[1]]
        if not spots:
            return
        spots, count, pictures = np.concatenate(spots), len(first), np.array(pictures)
        ways, times = np.concatenate([np.concatenate(ways), np.full((count, 1), self.width)], 1), r.integers(20, 30, count)
        for kind in np.unique(pictures).tolist():
            own = pictures == kind
            sparks(e, spots[own], ways[own], ways[own], [np.full(own.sum(), c, np.uint32) for c in self.colours],
                   [np.array(first)[own], np.full(own.sum(), 15), times[own]], kind)


class Glowing(Emitter):
    """l10/mobys/path_spark_emitter.c, class 947: the glows around the balls that a spark leaves on its wire."""

    reach = 224.0

    def __init__(self, wires):
        super().__init__([wire.points.mean(0) for wire in wires])
        self.wires = wires

    def start(self, engine):
        engine.wires = self.wires

    def tick(self, e, on):
        for k in on.tolist():
            wire = self.wires[k]
            turn, since = wire.run(e.now)
            starts, slows = wire.births(turn)
            new = starts == since
            if new.any():
                p = e.make(26, 1, colour=0x1F4F7F7F, life=0, size=126000.0, position=wire.along(since * wire.SPEED)[None], far=224,
                           blend=ADDED, spin=e.random.integers(0, 256))
                p.i[:, 8], p.h[:, 18], p.i[:, 10], p.i[:, 11] = k, wire.LIFE, wire.LIFE, 0x1F
                p.f[:, 12], p.f[:, 13], p.f[:, 14] = since * wire.SPEED, wire.SPEED, slows[new]


class Towers(Emitter):
    """l13/mobys/forcefield_tower.c, class 170: glows that swell at the top of a tower that stands."""

    reach = 320.0

    def tick(self, e, on):
        r = e.random
        on = on[r.integers(0, 9, len(on)) == 0]
        if len(on):
            count, life = len(on), r.integers(40, 80, len(on))
            red, green, blue = r.integers(0, 64, count), r.integers(0, 64, count), r.integers(0, 256, count) & 0x2F
            p = e.make(5, count, colour=(0x7F000000 | blue << 16 | green << 8 | red).astype(np.uint32), life=0, size=0, position=self.places[on],
                       far=320, blend=ADDED)
            p.i[:, 8], p.f[:, 9] = life, r.uniform(900000, 1800000, count) / life


class Boards(Emitter):
    """shared/vehicles/hoverboard.c, class 439: a glow a tick at one of a board's two points in turn, as long as it stands."""

    reach = 320.0

    def __init__(self, places, colours):
        super().__init__(places[:, 0])
        self.points, self.colours = places, colours

    def tick(self, e, on):
        trails_of(e, self.points[on, e.tick & 1], 0, *self.colours, e.random.integers(10, 14, len(on)), 15, 15)


class Crackles(Emitter):
    """l14/mobys/path_lightning_controller.c, class 684: the sparks where the arc of ``glows.Lightning`` meets the ground."""

    reach, PAIRS = 224.0, 3

    def __init__(self, arc, numbers):
        super().__init__([(0, 0, 0)])
        self.arc, self.numbers = arc, numbers

    def near(self, _eye, _share):
        return np.zeros(1, np.int64)

    def tick(self, e, _on):
        slow, fast, fall, small, large = self.numbers
        r, hits, self.arc.hits = e.random, self.arc.hits, []
        for place in hits:
            for _ in range(self.PAIRS):
                size, side = r.uniform(small, large), int(r.choice((-1, 1)))
                turn, rise = r.uniform(-math.pi, math.pi), r.uniform(math.radians(20), math.radians(88))
                way = np.array([math.cos(turn) * math.cos(rise), math.sin(turn) * math.cos(rise), math.sin(rise)]) * r.uniform(slow, fast)
                place += r.uniform(0, 0.15, 3) * r.choice((-1, 1), 3)      # the arc's own end, which strays with it
                for colour, spin, first, last, turns in ((0x7F7F2020, 0, 0.1, 1.0, side), (0x7F7F7F7F, 0x20, 0.07, 0.7, -side)):
                    p = e.make(53, 1, colour=colour, life=60, size=size * first * UNIT, position=place + (0, 0, 0.05), far=224, blend=ADDED,
                               spin=spin)
                    p.f[:, 8], p.f[:, 9], p.h[:, 20], p.b[:, 0x2A] = size * first * UNIT, size * last * UNIT, 60, turns & 255
                    p.b[:, 0x2B], p.f[:, 11:14], p.f[:, 14] = 0x7F, way, fall


class Sparkling(Emitter):
    """The sparks in the ball of light at a robot's foot, one a tick: update_veldin_robot_effects and update_plasmabot_visual_effects. The
    larger ones that these make as well go to another of the robot's own numbers; a picture of the game has none at the ball."""

    reach, EVERY = 224.0, 4       # ``EVERY``: ticks between two looks at where the balls are

    def __init__(self, count, make, below=0.0):
        super().__init__(np.zeros((count, 3)))
        self.make, self.points, self.below, self.left, self.on = make, None, np.array((0, 0, below)), 0, np.zeros(0, np.int64)

    def near(self, eye, share):
        self.points, self.left = self.points or self.make(), self.left - 1
        return np.zeros(1, np.int64) if self.left < 0 else self.on       # ``tick`` looks which are near

    def tick(self, e, _on):
        if self.left < 0:
            self.places, self.left = self.points.where(e.now)[0], self.EVERY - 1
            self.on = np.flatnonzero(np.linalg.norm(self.places - e.eye, axis=1) < self.reach * e.share + MARGIN)
            self.balls = self.points(e.now * TICK, self.on)[:, 0] - self.below if len(self.on) else self.places[self.on]
        r, count = e.random, len(self.on)
        life = r.integers(10, 31, count)
        p = e.make(69, count, colour=0x7F7F7F7F, life=life, size=r.uniform(6000, 32000, count), far=224, blend=ADDED,
                   position=self.balls, spin=r.integers(0, 256, count))
        p.f[:, 8:11], p.f[:, 12], p.h[:, 26] = along(r.normal(size=(count, 3)), r.uniform(0.005, 0.03, count)), 1 / life, 0x7F


class Shocking(Emitter):
    """shared/props/electric_water.c, class 655: what flares up at both ends of ``nearby.Arcs`` each tick."""

    def __init__(self, shocks):
        super().__init__([(0, 0, 0)])
        self.shocks = shocks

    def near(self, _eye, _share):
        return np.zeros(1, np.int64)

    def tick(self, e, _on):
        found, r = self.shocks.at(e.now, e.eye), e.random
        if found is None:
            return
        ahead = found[1] - found[0]
        # A tenth of a unit a tick along the arc, out of its way by what the game's two turns add.
        turn, rise = math.atan2(ahead[1], ahead[0]) + r.uniform(math.radians(30), math.radians(60)) * r.choice((-1, 1)), r.uniform(-math.radians(20), math.radians(70))
        way = np.array([math.cos(turn) * math.cos(rise), math.sin(turn) * math.cos(rise), math.sin(rise)]) * self.SPEED
        one, two = r.uniform(0.2, 0.6), r.uniform(0.15, 3.0)
        spin = lambda: int(r.integers(1, 9) * r.choice((-1, 1)))
        side = spin()
        for place, colour, life, first, last, turns, speed in ((found[0], 0x7F7F2020, 15, one * 0.3, one, side, way),
                                                               (found[0], 0x307F7F7F, 15, one * 0.15, one * 0.5, -side, way),
                                                               (found[1], 0x7F7F2020, 12, two * 0.1, two, spin(), way * 0)):
            p = e.make(53, 1, colour=colour, life=life, size=first * UNIT, position=place, far=224, blend=ADDED)
            p.f[:, 8], p.f[:, 9], p.h[:, 20], p.b[:, 0x2A] = first * UNIT, last * UNIT, life, turns & 255
            p.b[:, 0x2B], p.f[:, 11:14], p.f[:, 14] = colour >> 24, speed, 0

    SPEED = 0.09


class Sweeping(Emitter):
    """l17/mobys/fleet_rotating_radial_effect.c, class 669: sparks along the edges of ``nearby.Fans``."""

    reach, MANY, LIFE = 48.0, 8, 4

    def __init__(self, fans, colour, size):
        super().__init__([thing['position'] for thing in fans.things])
        self.fans, self.colour, self.size = fans, colour, size
        self.ends = fans.blades[:, 1:3].reshape(-1, 3)

    def tick(self, e, on):
        if not len(on) or not self.fans.near(e.eye):
            return
        for k in on:
            out = np.repeat(self.ends @ self.fans.matrix(k, e.now)[:3, :3], self.MANY, 0)
            r, count = e.random, len(out)
            life, inward = np.maximum(r.uniform(self.LIFE * 0.5, self.LIFE, count).astype(np.int64), 1), r.integers(0, 2, count) == 0
            way = np.where(inward[:, None], -out, out)
            places = self.places[k] + np.where(inward[:, None], out, 0) + way * r.uniform(0, 0.9, (count, 1))
            glints(e, places, along(way, r.uniform(10 * TICK, self.fans.radius / (life * 4))), self.colour, life, self.size)


class Running(Emitter):
    """l17/mobys/fleet_beam.c, class 99: the lights that run along a beam from its end, and those that fly off there. The game makes
    them once Ratchet is in the beam's box. It also makes seven a tick that should run from the beam's start, but leaves out where the beam
    is as it places them, so they are never seen."""

    reach, MANY, SIZE, COLOUR = 32.0, 8, 42000.0, 0x604040FF

    def __init__(self, beams):
        super().__init__(beams.places)
        self.beams = beams

    def tick(self, e, on):
        if not len(on):
            return
        r, (starts, ends) = e.random, self.beams.reaches(e.now)
        way = np.repeat((starts - ends)[on], self.MANY, 0)
        count, long = len(way), np.linalg.norm(way, axis=1)
        self.give(e, np.repeat(ends[on], self.MANY, 0) + way * r.uniform(0, 0.9, (count, 1)), along(way, r.uniform(-10 * TICK, long / 20)),
                  r.integers(2, 7, count))
        off = along((starts - ends)[on], r.uniform(0.5 * TICK, TICK, len(on))) + r.uniform(-0.01, 0.01, (len(on), 3))
        self.give(e, ends[on], off, r.integers(2, 7, len(on)) * 4)

    def give(self, e, spots, ways, life):
        p = e.make(79, len(spots), colour=self.COLOUR, life=life, size=self.SIZE, position=spots, far=64, near=0.25, blend=ADDED,
                   texture=e.pictures(53)[0], spin=e.random.integers(0, 255, len(spots)))
        p.f[:, 8:11] = ways


class Drippings(Emitter):
    """l11/mobys/bubble.c, class 1524: the sparks of what drips from the tankers, its splash in the sea and the bubbles as it
    dissolves. ``spawned.Drips`` tells of each."""

    def __init__(self, drips, r):
        super().__init__([(0, 0, 0)])
        self.drips, words = drips, r.program.words
        self.bubble, *self.bubbles = words(0x162414, 'f2I')
        self.rings, (self.stray, *self.lift) = words(0x162420, '2I'), words(0x162428, '3f')
        self.sizes, self.first, self.second, self.times = words(0x162434, '2f'), words(0x16243C, '2I'), words(0x162444, '2I'), words(0x16244C, '3i')

    def near(self, _eye, _share):
        return np.zeros(1, np.int64)

    def tick(self, e, _on):
        r, news, sea = e.random, list(self.drips.news), self.drips.sea
        self.drips.news.clear()
        for what in ('falls', 'enters', 'sinks'):
            rows = [row[1:] for row in news if row[0] == what]
            if not rows:
                continue
            places, count = np.array([row[0] for row in rows]), len(rows)
            if what == 'falls':
                first, second = np.zeros((count, 4)), np.zeros((count, 4))
                first[:, :3], first[:, 3] = strays(e, count, 0, self.stray * TICK) + [row[1] for row in rows], self.sizes[0]
                second[:, 2], second[:, 3] = r.uniform(*self.lift, count) * TICK, self.sizes[1]
                sparks(e, places, first, second, [tween(*pair, r.random(count)) for pair in (self.first, self.second)],
                       [(n * r.uniform(0.8, 1.2, count)).astype(np.int64) for n in self.times], far=128)
                continue
            if what == 'enters':
                turn, fast = r.uniform(-math.pi, math.pi, count * 8), r.uniform(0, 6, count * 8)
                sprays(e, np.repeat(places, 8, 0), np.stack([np.cos(turn) * fast, np.sin(turn) * fast, r.uniform(3, 6.5, count * 8)], -1) * TICK, sea)
            else:
                rise = strays(e, count, 0, TICK)
                rise[:, 2] = np.abs(rise[:, 2])
                bubbles(e, places, rise, tween(*self.bubbles, r.random(count)), self.bubble, sea)
            each = 4 if what == 'enters' else 1
            spots = np.repeat(places, each, 0) + strays(e, count * each, 1, 1)
            spots[:, 2] = sea + 0.05
            p = e.make(46, len(spots), colour=tween(*self.rings, r.random(len(spots))), life=r.uniform(30, 90, len(spots)).astype(np.int64),
                       size=r.uniform(3, 6, len(spots)) * UNIT, position=spots, far=128, blend=ADDED, draw=FLAT)
            p.f[:, 12] = r.uniform(0, 256, len(spots))
            p.f[:, 13] = np.where(np.arange(len(spots)) % each == 0, 1.0, -1.0)


def bubbles(e, places, speeds, colours, size, sea):
    """FUN_L00_0026f080"""
    r, count = e.random, len(places)
    p = e.make(34, count, colour=colours, life=r.integers(70, 141, count), size=5250, position=places, far=128,
               spin=r.integers(-10, 11, count) + 128)
    p.f[:, 8:11], p.f[:, 11], p.f[:, 12], p.f[:, 13] = speeds, r.uniform(0.75, 1.25, count) * size, sea, r.uniform(-math.pi, math.pi, count)
    p.f[:, 14], p.f[:, 15] = np.radians(r.uniform(100, 400, count)) * TICK, r.uniform(0.5, 1.4, count) * TICK


class Numbers(Emitter):
    """shared/props/bot_door_lock.c, class 1302: how many Gadgetbots a lock wants, in its light (``glows.Locks``). Only while Clank
    is the one who is played, as from the start of Orxon."""

    reach, OPEN, SHUT, HIGH, SIZE, BOB, SWAYS, BEATS = 36.0, 32.0, 36.0, 2.75, 0.5, 0.025, 2.5, 2.0

    def __init__(self, things, random=None):
        super().__init__([thing['position'] for thing in things])
        self.shown, self.phases = np.zeros(len(things), bool), (random or np.random.default_rng(1)).uniform(0, math.tau, (len(things), 2))
        self.digits = []                       # per lock (the digit, how far it stands to the side)
        for thing in things:
            count, turn = struct.unpack_from('<i', thing['settings'], 0x10)[0], thing['rotation'][2] + math.pi / 2
            aside = np.array([math.cos(turn), math.sin(turn), 0])
            self.digits.append([(count, aside * 0)] if count < 10 else [(count // 10, aside * -0.4), (count % 10, aside * 0.15)])

    def near(self, _eye, _share):
        return np.arange(len(self.places))

    def tick(self, e, on):
        away = np.linalg.norm(self.places - e.eye, axis=1)
        self.shown = np.where(self.shown, away <= self.SHUT, away < self.OPEN)
        for k in np.flatnonzero(self.shown):
            sways, beats = (math.cos(phase + math.tau * e.now * TICK / period) for phase, period in zip(self.phases[k], (self.SWAYS, self.BEATS)))
            beat = int(36 * beats)
            colour = 0x20000000 | (int(beat / 3) + 13) << 16 | (int(beat / 2) + 120) << 8 | (beat + 150)
            for digit, aside in self.digits[k]:
                e.make(41, 1, colour=colour, life=4, size=self.SIZE * UNIT, position=self.places[k] + aside + (0, 0, self.HIGH + self.BOB * sways),
                       far=96, blend=ADDED, texture=e.pictures(41)[digit + 2], spin=0xA0)


class Pooling(Emitter):
    """l01/mobys/pool_tiles_and_effects.c, class 751: the splash of a drop in the pools, and the foam at the foot of a fall, from
    within the box of its pool. ``spawned.Pools`` tells of both."""

    FOOT, reach = (178.0, 176.0, 39.0), 64.0

    def __init__(self, pools, r):
        super().__init__([self.FOOT])
        self.pools, self.waves = pools, r.program.array(0x1FA6A0, 'u1', 20) / 20

    def near(self, _eye, _share):
        return np.zeros(1, np.int64)

    def tick(self, e, _on):
        r = e.random
        while self.pools.news:
            place = self.pools.news.popleft()
            turn, fast = r.uniform(-math.pi, math.pi, 16), r.uniform(0, 3, 16)
            sprays(e, np.tile(place, (16, 1)), np.stack([np.cos(turn) * fast, np.sin(turn) * fast, r.uniform(3, 6.5, 16)], -1) * TICK, place[2])
        if self.pools.within != 5 or np.linalg.norm(e.eye - self.places[0]) >= self.reach * e.share + MARGIN:
            return
        along_ = float(self.waves[e.now % 20])
        p = e.make(57, 1, colour=int(r.integers(0, 16)) << 25 | 0x808080, life=0x80, size=UNIT, far=64, near=3, blend=ADDED, draw=FLAT,
                   position=(177 + r.uniform(-0.6, 0.6), 176 - 11 * along_ + r.uniform(-0.1, 0.1), 39))
        p.f[:, 8], p.f[:, 12], p.f[:, 13] = 0.02, r.uniform(0, 256), r.uniform(0.4, 0.5)
        shares = np.flatnonzero(r.integers(0, 32, 20) == 0) * 0.05
        count = len(shares)
        if count:
            grey = r.integers(0, 16, count) * 2 + 0x60
            spots = np.stack([178 + r.uniform(-0.6, 0.6, count), 176 - 11 * shares + r.uniform(-0.1, 0.1, count), 39 - r.uniform(0, 0.2, count)], -1)
            e.make(56, count, colour=(grey << 16 | grey << 8 | grey | 0x40000000).astype(np.uint32), life=0, size=r.uniform(4, 10, count),
                   position=spots, far=64, blend=ADDED, spin=r.integers(0, 256, count))


class Bursts(Emitter):
    """l15/mobys/poison_vessel.c, class 1257: a vessel that the next one touches bursts. ``spawned.Vessels`` tells when and where."""

    reach = 320.0

    def __init__(self, vessels):
        super().__init__(vessels.ends)
        self.vessels = vessels

    def tick(self, e, on):
        for lane, _number, since, place in self.vessels.bursts(e.now):
            if lane in on and 0 <= since < 1:
                explosion(e, place, 3, 3, 5)


class Everywhere(Emitter):
    """What gives particles wherever ``source`` says at the time."""

    reach = 320.0

    def __init__(self, source):
        super().__init__([(0, 0, 0)])
        self.source = source

    def near(self, _eye, _share):
        return np.zeros(1, np.int64)

    def seen(self, e, place):
        return np.linalg.norm(place - e.eye) < self.reach * e.share + MARGIN


class Bombing(Everywhere):
    """shared/enemies/bomber_jet_projectile.c, class 686: the two glows of a bomb that falls, its trail of fire and smoke, and its burst.
    ``attacks.Bombs`` tells of the bombs."""

    GLOWS = ((0x2F4F7F7F, 420000), (0x4F6F7F7F, 210000))
    TRAILS = ((0x6F00AFFF, 0xFF, (30, 45), (80, 140), ADDED), (0x1FFFFFFF, 0x4F4F4F, (60, 120), (200, 300), BLENDED))
    SCALE, CLOUDS, SMOKES, SPARKS = 8, 5, 5, 40

    def tick(self, e, _on):
        r = e.random
        for number, shot, aim in self.source.shots(e.now):
            if e.now <= shot.end:
                ways, place = np.repeat(shot.step[None], 4, 0), shot.place + shot.step * (e.now - shot.began + 1)
                if self.seen(e, place):
                    speeds = along(r.uniform(-1, 1, (4, 3)), r.uniform(0.5, 1, 4) * TICK) - along(ways, r.uniform(0.1, 1, 4) * TICK)
                    for first, last, life, growth, blend in self.TRAILS:
                        trails_of(e, place + ways * r.uniform(0, 1, (4, 1)), speeds, first, last, r.integers(life[0], life[1] + 1, 4) // 2, 80,
                                  r.integers(growth[0], growth[1] + 1, 4) // 2, blend)
                    if e.now < shot.end:
                        for k, (colour, size) in enumerate(self.GLOWS):      # each for this tick alone
                            e.make(59, 1, colour=colour, life=2, size=size, position=place, far=224, blend=ADDED, texture=e.pictures(26)[0],
                                   spin=(number * 101 + k * 57) & 255)
            if e.now == shot.end and self.seen(e, aim):
                self.burst(e, aim, shot.step * -0.55)

    def burst(self, e, place, step):
        r, away, at = e.random, float(np.linalg.norm(e.eye - place)), lambda count: np.tile(place, (count, 1))
        count = self.CLOUDS if away >= self.CLOUDS * 2 else int(away) // 2
        if count:
            pace, size = (r.uniform(8, 10, count) - max(7 - away, 0)) * TICK * self.SCALE, 400000 * self.SCALE
            blazes(e, at(count), step, r.choice(HOT, count), r.choice(BURNT, count), r.integers(30, 41, count) // 2, size, pace, 0, SLOWLY)
            blazes(e, at(count), step, 0x7FFFFFFF, 0xFFFFFF, r.integers(10, 21, count) // 2, size, pace * 0.5, 0, SLOWLY)
        billows(e, at(self.SMOKES), r.integers(15, 21, self.SMOKES) // 2, self.SCALE)
        ways = along(r.uniform(-1, 1, (self.SPARKS, 3)), r.uniform(10, 40, self.SPARKS) * TICK) + step
        falling(e, at(self.SPARKS), ways, 0x4F007FFF, 0x1F00007F, r.integers(90, 151, self.SPARKS) // 2, 105000, 1)


class Explosions(Everywhere):
    """The explosions, ``parts`` of embers, clouds and smokes, that ``source`` tells of."""

    def __init__(self, source, parts):
        super().__init__(source)
        self.parts = parts

    def tick(self, e, _on):
        for _lane, _number, since, place in self.source.bursts(e.now):
            if since == 0 and self.seen(e, place):
                explosion(e, place, *self.parts)


class Raiding(Everywhere):
    """l08/mobys/rocket.c, class 435: the fire and smoke behind the rocket of ``attacks.Raid``."""

    def tick(self, e, _on):
        raid, r = self.source, e.random
        since = e.now - raid.WAIT
        if 0 <= since < len(raid.places) and self.seen(e, raid.places[since]):
            for first, last, life, growth, blend in ((0x6F00AFFF, 0xFF, (30, 46), (40, 71), ADDED), (0x1FFFFFFF, 0x4F4F4F, (60, 121), (100, 151), BLENDED)):
                trails_of(e, raid.places[since:since + 1], along(r.uniform(-1, 1, (1, 3)), 2 * TICK), first, last, r.integers(*life, 1), 40,
                          r.integers(*growth, 1), blend)


class Dust(Everywhere):
    """The dust of ``attacks.Rubble``: what comes from a ceiling, and what a stone that lies still falls to."""

    def tick(self, e, _on):
        r, news = e.random, list(self.source.news)
        self.source.news.clear()
        places = np.array([row[1] for row in news if row[0] == 'dust']).reshape(-1, 3)
        count = len(places)
        if count:
            out, turn, forms = r.uniform(0, 0.25, count), r.uniform(-math.pi, math.pi, count), r.integers(0, 3, count)
            speeds = np.stack([*r.uniform(-0.5, 0.5, (2, count)), r.uniform(0, 3, count) + out * 8], -1) * TICK
            spots = places + np.stack([np.cos(turn) * out, np.sin(turn) * out, np.zeros(count)], -1)
            for form in np.unique(forms).tolist():
                own = forms == form
                steams(e, spots[own], speeds[own], 0x0F081020, 0x00081020, r.uniform(70000, 140000, own.sum()), 180, form)
        for _what, place, speed in (row for row in news if row[0] == 'ends'):
            spots = place + along(r.uniform(-1, 1, (40, 3)), r.uniform(0, 0.5, 40))
            puffs(e, spots, along(r.uniform(-1, 1, (40, 3)), r.uniform(0, 0.5, 40) * TICK) + speed, 0x1F0C1820, 0x81020, r.integers(20, 61, 40),
                  r.uniform(70000, 140000, 40))


class Impacts(Emitter):
    """l09/mobys/asteroid.c, update_falling_asteroid: the fire where an asteroid ends on something, and in the two ticks after that
    if it does not lie over the lava. ``spawned.Asteroids`` tells when and where."""

    reach, SPLASHES = 320.0, 26.5             # an aim lower than this is no ground to strike

    def __init__(self, asteroids):
        super().__init__([(0, 0, 0)])
        self.asteroids = asteroids

    def near(self, _eye, _share):
        return np.zeros(1, np.int64)          # any of them may end anywhere

    def tick(self, e, _on):
        for _row, began, fall, _size in self.asteroids.flights(e.now * TICK):
            since = e.now - math.ceil(began / TICK + fall.end - 1e-6)
            if not 0 <= since <= 2 or (fall.lava if since else not (fall.struck or fall.aim[2] > self.SPLASHES)):
                continue
            # One that has passed its aim turns back to it, and passes it again in the tick after.
            step = -fall.step if since == 1 and not fall.struck else fall.step
            place = fall.at(fall.end) + (step * since if fall.struck else step * (since == 1))
            away = np.linalg.norm(place - e.eye)
            if away >= self.reach * e.share + MARGIN:
                continue
            count, spread, share, size = (3, 1, 0.25, 1200000) if since else (8, 0, 0.1, 400000) if fall.struck else (8, 3, 0.5, 1200000)
            r = e.random
            blazes(e, place + r.uniform(-spread, spread, (count, 3)), step * share, r.choice(HOT, count), r.choice(BURNT, count),
                   r.integers(15, 21, count), size, (r.uniform(8, 10, count) - max(7 - away, 0)) * TICK)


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
                   texture=e.pictures(0x35)[0], spin=r.integers(0, 255, count))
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
                               position=places[these], far=64, blend=ADDED, texture=e.pictures(73)[int(far)], spin=r.integers(0, 256, len(these)))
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
                       near=0.5, far=128, blend=ADDED, spin=0xA0)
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


def jets(r, where):
    """Those of class 660 whose class 27 is among the objects; a jet names it by its number."""
    flying = [t for t in r.placed if t['number'] == 660]
    held = [r.placed[struct.unpack_from('<i', t['settings'], 0x140)[0]] for t in flying]
    if any(t['number'] != 27 for t in held):
        raise ValueError('a jet names no emitter')
    return Jets(len(flying), where, r.joints(660, 1), Driven(held))


def trails(number, at, spots, reach, size=1.0, other=None):
    """``at``: where the 15 numbers are; ``other``: where the speeds and colours are, where a level has its own."""
    def make(r, where):
        w = r.program.words(at, '3f3i5f4I')
        if other:
            v = r.program.words(other, '3f4I')
            w = (*v[:3], *w[3:11], *v[3:])
        return Trails(sum(t['number'] == number for t in r.placed), where, spots if isinstance(spots, tuple) else r.joints(number, spots), w, reach, size)
    return make


def shocking(r, _things):
    from nwo.games.ps2 import nearby
    return [Shocking(own) for own in nearby.shocks(r.level, r.gameplay, r.placed)]


def sweeping(r, _things):
    from nwo.games.ps2 import nearby
    found = nearby.fans(r.level)
    return [Sweeping(found, r.program.words(0x161B94, 'I')[0], r.program.words(0x161B8C, 'f')[0])] if found else []


def sparkling(number, point, below=0.0):
    def make(r, _things):
        from nwo.games.ps2 import nearby
        rows, points = nearby.robots(r.level, number, r.only, (point,))
        return [Sparkling(len(rows), points, below)]
    return make


def told(_r, _where):
    """For a class whose effects ``glows`` draws: ``made`` tells it where they are."""
    return []


def traffic(number):
    def make(r, where):
        turns = [index % 2 for index, thing in enumerate(r.placed) if thing['number'] == number]
        return Traffic(len(turns), where, turns, r.program.words(0x161E98, '2I3f'))
    return make


def puffing(number):
    form = Puffing.FORMS[number]
    return lambda r, where: Puffing(sum(t['number'] == number for t in r.placed), where, r.joints(number, form[0]), form)


def bombing(r, where):
    from nwo.games.ps2 import attacks
    reader, moving = glows.Reader(r.level, None), {688: where}
    return [*(Bombing(own) for own in attacks.bombs(reader, moving)), *(Dust(own) for own in attacks.rubble(reader, moving))]


def rockets(r, _things):
    from nwo.games.ps2 import attacks
    reader = glows.Reader(r.level, None)
    raids = attacks.raids(reader)
    return [*(Explosions(own, (15, 10, 10)) for own in attacks.rockets(reader)), *(Raiding(raid) for raid in raids),
            *(Explosions(blast, blast.parts) for raid in raids for blast in raid.blasts)]


# What the ships of a level trail, once something tells where they are: {level: {class: its maker}}.
FLYING = {1: {660: jets, 688: bombing}, 2: {1212: trails(1212, 0x161F84, 3, 192), 1213: trails(1213, 0x161FD8, 2, 192)},
          3: {number: puffing(number) for number in Puffing.FORMS}, 5: {79: told}, 8: {438: trails(438, 0x161A48, (-2.3, 0, 0.3), 288)},
          9: {1212: trails(1212, 0x161CF0, 3, 192), 1213: trails(1213, 0x161D44, 2, 192)},
          10: {1973: trails(1973, 0x162074, 2, 192, 1.5, 0x1620B0)}, 12: {1259: told}, 16: {number: traffic(number) for number in (1667, 1669, 1671)}}

ALONE = {688}            # those whose way is known here as well


def beams(r, _things):
    words = r.program.words
    return [Beams(glows.strikes(r.program, r.gameplay), words(0x162108, '2I'), words(0x162114, 'f')[0], words(0x16211C, '2i'))]


def bursts(r, _things):
    return [Bursts(vessels) for vessels in spawned.vessels(glows.Reader(r.level, None))]


def impacts(r, _things):
    return [Impacts(rocks) for rocks in spawned.rocks(glows.Reader(r.level, None))]


def towers(r, _things):
    return [Towers(places) for places in spawned.tops(glows.Reader(r.level, None))]


def boards(r, things):
    points = r.joints(439, 2)
    places = np.stack([points * t['scale'] @ turned(t['rotation'])[0] + t['position'] for t in things])
    return [Boards(places, r.program.words({5: 0x16190C, 16: 0x161968}[r.level.number], '2I'))]


def crackles(r, _things):
    return [Crackles(arc, r.program.words(0x161CA0, '5f')) for arc in glows.arcs(glows.Reader(r.level, None))]


def pooling(r, _things):
    return [Pooling(pools, r) for pools in spawned.pools(glows.Reader(r.level, None))]


def drippings(r, _things):
    return [Drippings(drips, r) for drips in spawned.drips(glows.Reader(r.level, None))]


def standing(kind):
    return lambda _r, things: [kind([t['position'] for t in things], [t['rotation'] for t in things])]


# What makes a class's emitters: of the classes every level may have, and per level of its own.
SHARED = {501: lambda _r, things: [Orbits(things)], 1134: rays(sparks=bolt_sparks), 750: waiting, 803: targets, 78: standing(Veils), 1400: snow,
          1038: rays(above=0.85, sizes=(1.75, 2.25, 2.25, 1.75), colours=BLUE, sparks=ball_sparks),
          470: rays(above=0.1, sizes=(3.5, 4.2, 4.2, 3.5)), 1290: rays(), 1354: rays(above=0.1, sizes=(2.0, 2.5, 2.5, 2.0)),
          1120: rays(above=0.25), **dict.fromkeys((18, 1005, 1016, 1388, 1428), rays(above=0.5))}

directed = lambda _r, things: [Directed(things)]
GIVERS = {0: {760: smoke, 1440: sparkling(1440, 1, 0.333)}, 1: {751: pooling}, 2: {1479: vents}, 6: {1512: cables, 911: lambda r, t: [Gas(t, r.program.words(0x161CEC, '4f2I5i3f'))]},
          5: {439: boards},
          8: {648: directed, 1641: lambda _r, t: [Foam(t)], 671: lambda _r, t: [Burning(t)], 435: rockets},
          9: {265: impacts},
          10: {947: lambda r, _t: [Glowing(spawned.wires(r))], 702: lambda r, t: [Torches(t, r.collision())], 648: directed, 1544: points, 1240: lambda r, t: [Drops(t, r.program.words(0x161EF0, '2I3fi'))], 1301: standing(Scanners), 1302: lambda _r, t: [Numbers([x for x in t if struct.unpack_from('<i', x['settings'])[0] != -1])]},
          11: {1264: drippings}, 13: {170: towers}, 14: {1224: beams, 684: crackles, 28: sparkling(28, 1)}, 15: {1394: bursts, 655: shocking, 28: sparkling(28, 1)}, 17: {655: shocking, 669: sweeping, 99: lambda r, _t: [Running(glows.lasers(glows.Reader(r.level, lambda _n: None))[0x2A95B8][0])]},
          16: {439: boards}}


class Reader:
    """What the makers of emitters ask of a level. ``only``: which rows of the objects' table give something off, as ``made`` has it."""

    only = None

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

    def joints(self, number, count):
        """(count, 3) places on a class of the points the game's moby_point_position numbers, in the first frame of its first
        sequence and in the game's axes. The table that the class's word at 0x1C leads to has a chain of joints for each: how
        many, a half unread here, the joints from the root; the last is the point's."""
        blob = self.level.block(next(start for own, start, *_ in self.level.classes('moby') if own == number))
        table, offsets = struct.unpack_from('<i', blob, 0x1C)[0], dict(anim.sequence_offsets(blob))
        if table <= 0 or struct.unpack_from('<i', blob, table)[0] < count:
            raise ValueError(f'class {number} has no {count} points')
        picked = [blob[at + 3 + struct.unpack_from('<H', blob, at)[0]] for at in struct.unpack_from(f'<{count}i', blob, table + 4)]
        skeleton = moby.skeleton(blob, 'rac1')
        keys = anim.read(blob, offsets[min(offsets)], len(skeleton['joints']), 'rac1', skeleton['inherits'])
        rig = anim.rig(skeleton, anim.own_joints(keys, skeleton['joints']))
        _fps, q, t, s = anim.pose(keys, rig)
        return anim.worlds(q[:1], t[:1], s[:1], [j['parent'] for j in rig['joints']])[0, picked, :3, 3][:, np.argsort(AXES)]

    def height(self, spot):
        """The height of the ground under a place, 0 where there is none, as the game has it."""
        found = self.collision().highest(spot[0], spot[1], spot[2] + 0.5, 0.01)
        return found or 0.0


# {level: the functions that give off what is made here}: a recording leaves them out. Where a class does more, that is only the
# function that makes the particles.
MADE = {0: (0x272F68, 0x26D000), 1: (0x288410, 0x3089F0, 0x2F68A0, 0x2FFCD0, 0x287B00, 0x287C80), 2: (0x2E0450, 0x2EF020, 0x274530, 0x2EBA88), 3: (0x2D0BD8, 0x261458, 0x2DDED8),
        4: (0x2D9A58, 0x265A30, 0x2E2C88), 5: (0x3098D8, 0x29D258, 0x31A9B0, 0x2F87A8), 6: (0x2E6270, 0x2F3AD8, 0x308C68, 0x281DF8,
        0x3060F8, 0x2F7628), 7: (0x302238, 0x29B3F8, 0x31C340), 8: (0x2F5830, 0x2DD3C0, 0x2DE3E0, 0x308C90, 0x27D448, 0x3040C0), 9: (0x2F8C70,
        0x291A80, 0x303040, 0x2EB970), 10: (0x2C7A20, 0x2634E8, 0x2C74B8, 0x2C9590, 0x2E5BE0, 0x2BE858, 0x2EA1F0, 0x265FB0, 0x2DE630, 0x2D98F0, 0x2DD270), 11: (0x300010,
        0x2983A0, 0x30C480, 0x31AE68, 0x31B098, 0x294450), 12: (0x308BE0, 0x28B8A8, 0x300B00, 0x2E3948), 13: (0x2FA708, 0x27EB58, 0x3046A0, 0x275578), 14: (0x2F2CB8, 0x27ABF8,
        0x300968, 0x3017F8, 0x2EE6B0), 15: (0x2DB100, 0x262888, 0x2E54C0, 0x2647F0, 0x2E7F68), 16: (0x2E7A30, 0x2D6378, 0x26E3A8, 0x2DFF38, 0x2C7788), 17: (0x26CA50, 0x2E4D48,
        0x26E978, 0x2E3A30), 18: (0x2E19D8, 0x274FD8, 0x2ED990)}


# The same for what ships trail. It is left out for ships that stand as well: the recording has them somewhere on their way.
TRAILED = {1: (0x2BD100,), 2: (0x2ECA30, 0x2ED420), 3: (0x29CAA8,), 8: (0x2DEC90,), 9: (0x306338, 0x306D28), 10: (0x2EC348,)}


def drawn(level):
    """Where a level's program makes the particles that are made here."""
    balls = [at - 0xE20 for at, _mesh in [glows.BALLS[level.number]]] if level.number in glows.BALLS else ()      # nanotech_ball_update
    return (*MADE.get(level.number, ()), *TRAILED.get(level.number, ()), *balls) if liquids.drawn_here(level) else ()


def made(level, moving=None, only=None):
    """[the particles of a level], or []. ``moving``: {class: ``where`` of ``Flying``} for the ships that move, which then trail
    what they do in the game; without it they trail nothing. ``only``: which rows of the table give something off."""
    if not liquids.supported(level):
        return []
    r, found = Reader(level), []
    r.only = only
    for number, giver in {**SHARED, **GIVERS.get(level.number, {})}.items():
        things = [t for i, t in enumerate(r.placed) if t['number'] == number and (only is None or only(i))]
        if things:
            for emitter in giver(r, things):
                if len(emitter.places):
                    emitter.number = number
                    found.append(emitter)
    for number, maker in FLYING.get(level.number, {}).items():
        where = (moving or {}).get(number)
        if where:
            spawned.shared(level, 'ways', dict)[number] = where
        if (where or number in ALONE and (moving is not None or only is None)) and any(t['number'] == number for t in r.placed):
            given = maker(r, where)
            for emitter in given if isinstance(given, list) else [given]:
                emitter.number = number
                found.append(emitter)
    return [Particles(found, r.pictures)] if found else []
