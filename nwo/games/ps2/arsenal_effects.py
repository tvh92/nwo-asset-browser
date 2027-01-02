"""What the objects of Up Your Arsenal's levels give off while nobody plays, made as the level is shown and without running it: sparks, rays, jets,
flames, drains, and the point lights of two Vid-Comics.

Read from the level programs of the USA disc (SCUS_973.53); each rule names the level and the function it is from, and its particles were compared
with those of the running levels. What the game draws at random is random here too, between the same limits. ``trails`` has the ships.
As with the earlier games, every object does what it does whose particles could be seen, in any direction; where the game goes by how far
Ratchet is, it goes by the camera here.
"""
from __future__ import annotations

import math
import struct

import numpy as np

from nwo.games.ps2 import ambient, anim, arsenal, emitters, kinds, later, lights, liquids, moby, particles, spawned
from nwo.games.ps2.effects import TICK
from nwo.games.ps2.mesh import AXES

UNIT = particles.UNIT


class Going(particles.Emitter):
    """Objects where their movements have them. ``give`` gets the tick's (places, axes one long) of those that are near."""

    def __init__(self, level, things):
        super().__init__([o['position'] for o in things])
        self.where = ambient.Where(things, ambient.movements(level)[0])

    def near(self, _eye, _share):
        return np.arange(len(self.places))               # they move: ``tick`` looks which are near

    def at(self, tick):
        places, axes = self.where(tick)
        return places, spawned.unit(axes)

    def tick(self, e, _on):
        places, axes = self.at(e.now)
        with np.errstate(invalid='ignore'):
            on = np.flatnonzero(np.linalg.norm(places - e.eye, axis=1) < self.reach * e.share + particles.MARGIN)
        if len(on):
            self.give(e, on, places[on], axes[on])


def on_it(places, axes, spot):
    """A point of each object, from its own axes."""
    return places + np.einsum('k,nkj->nj', np.asarray(spot, np.float64), axes)


# -- what is to be picked up -----------------------------------------------------------------------------------

class Bolts(emitters.Bolts):
    """Class 1134, the Titanium Bolt (level 5, 0x330580 and 0x3309F8): Going Commando's Platinum Bolt with fainter rays, and sparks in every tick."""

    def __init__(self, level, things):
        super().__init__(level, things)
        self.colours = 0x08807070, 0x05404020

    def tick(self, e, on):
        places, axes = self.where(e.now)
        self.places = places + self.middle @ axes
        particles.Rays.tick(self, e, on)
        emitters.sparkle(e, self.places[on], (0x50808080, 0x40807070), (0.5, 0.3), 30)


class Boots(Going):
    """Class 8057, the Charge Boots (level 5, 0x3DB6E8): the same sparks without the rays."""

    reach, MIDDLE = 64.0, (0.228, -0.002, 0.116)

    def give(self, e, _on, places, axes):
        emitters.sparkle(e, on_it(places, axes, self.MIDDLE), (0x50808080, 0x40807070), (0.5, 0.3), 30)


class Trophy(Going):
    """Class 7507, the plumber's trophy (level 5, 0x3CE510): four rays that turn in step, and now and then a spark. The other trophies give
    nothing off."""

    reach, MIDDLE, COLOURS, SIZES = 64.0, (0.0, 0.0, 0.5), (0x30007070, 0x10202020), (1.5, 2.0, 2.5, 3.0)

    def give(self, e, _on, places, axes):
        places, time, count = on_it(places, axes, self.MIDDLE), e.now & 255, len(places)
        turns = np.array([time, 255 - time, time * 2, 255 - time * 2]) & 255
        shares = np.abs(0.5 - (255 - (time + 20 * np.arange(4) & 255)) / 255)
        away = particles.along(places - e.eye, 1)[:, None] * (particles.BEHIND + particles.APART * np.arange(4))[:, None]
        e.make(59, count * 4, colour=np.tile(particles.tween(*self.COLOURS, shares), count), life=2, size=np.tile(self.SIZES, count) * UNIT,
               position=(places[:, None] + away).reshape(-1, 3), far=64, near=0.25, texture=e.pictures(59)[0], spin=np.tile(turns, count))
        emitters.sparkle(e, places[e.random.integers(0, 4, count) == 0], (0x30707070, 0x30007070), (1.0, 0.6))


# -- robots' jets ------------------------------------------------------------------------------------------------

class Darts(Going):
    """Jets of five short streaks a tick and nozzle (kind 86; its maker is 0x44C120 in level 13). ``STREAKS``: what they go through, ``SPEEDS``: units a
    second along ``nozzles``' ways. Each is made up to a tick of its way out."""

    reach, EACH = 320.0, 5

    def start(self, engine):
        engine.__dict__.setdefault('streaks', [])
        self.first = len(engine.streaks)
        engine.streaks += self.STREAKS

    def nozzles(self, _e, _on, places, axes):
        """[(places, ways one long, which of ``STREAKS``)]."""
        raise NotImplementedError

    def give(self, e, on, places, axes):
        r = e.random
        for from_, ways, which in self.nozzles(e, on, places, axes):
            there = np.flatnonzero(np.isfinite(from_).all(1) & np.isfinite(ways).all(1))
            count, streak = len(there) * self.EACH, self.STREAKS[which]
            share, many = r.random(count), np.repeat(there, self.EACH)
            speeds = ways[many] * (share * r.uniform(*self.SPEEDS, count) * TICK)[:, None]
            colours, sizes = streak.at(share)
            p = e.make(86, count, colour=colours, life=streak.life - (share > 0.5), size=sizes, position=from_[many] + speeds, far=320, near=0.0,
                       blend=np.where(r.random(count) < 0.5, particles.BLENDED, particles.ADDED), texture=e.pictures(86)[0], spin=r.integers(0, 256, count))
            p.f[:, 8:11], p.i[:, 12], p.b[:, 0x38] = speeds, self.first + which, r.integers(-1, 2, count) & 255


class Scoutbots(Darts):
    """Class 7132 (level 5, 0x3C0C98): one jet straight down."""

    STREAKS, SPEEDS = (particles.Streak((0xAA0040AA, 0x400020AA, 0x00000060), (30, 60, 100), (0, 2, 4), 4),), (5.0, 7.0)

    def nozzles(self, _e, _on, places, axes):
        return [(on_it(places, axes, (0.0, 0.0, 0.6)), -axes[:, 2], 0)]


class Tyhrranoids(Darts):
    """Class 6969, the green four-eyed one (level 13, 0x3AC018): three jets of the pack (class 7310) that its code hangs on its point 4, a quarter
    larger than it is."""

    PACK, LARGER, POINT, ASIDE, SPEEDS = 7310, 1.25, 4, 0.5, (15.0, 16.0)
    COLOURS, TIMES = (0xAA00AAAA, 0x400060AA, 0x00000060), (0, 2, 4)
    STREAKS = particles.Streak(COLOURS, (90, 130, 300), TIMES, 4), particles.Streak(COLOURS, (40, 65, 300), TIMES, 4)

    def __init__(self, level, things):
        super().__init__(level, things)
        blob = level.block(next(row[1] for row in level.classes('moby') if row[0] == self.PACK))
        frame = moby.skeleton(blob, level.game)['binds'][moby.listed_joint(blob, 0)]
        back = np.argsort(AXES)
        turn, middle = frame[:3, :3][back][:, back].T, frame[:3, 3][back] * self.LARGER
        spots = [middle, middle + self.ASIDE * turn[0], middle - self.ASIDE * turn[0], middle - turn[2]]
        self.points = spawned.Moving(level, things[0]['number'], [o['index'] for o in things], [self.POINT] * 4, things, spots)

    def nozzles(self, e, on, _places, _axes):
        spots = self.points(e.now * TICK, on)
        way = spawned.unit(spots[:, 3] - spots[:, 0])
        return [(spots[:, k], way, int(k > 0)) for k in range(3)]


class HoverBots(Going):
    """Class 6598 (level 8, 0x3A5990): the jet of Going Commando's Hover Tank, straight down from a quarter of a unit below its point 1."""

    reach, POINT, BELOW = 320.0, 1, (0.0, 0.0, -0.25)

    def __init__(self, level, things):
        super().__init__(level, things)
        self.points = spawned.Moving(level, things[0]['number'], [o['index'] for o in things], [self.POINT], things)

    def give(self, e, on, places, _axes):
        r, count = e.random, len(places)
        places, speeds = self.points(e.now * TICK, on)[:, 0] + self.BELOW, np.outer(r.uniform(2.5, 3.5, count) * TICK, (0, 0, -1))
        colours, life, size = (emitters.RED, (18, 23), 160) if e.now & 1 else (emitters.YELLOW, (20, 25), 210)
        particles.trails_of(e, places, speeds, *colours, r.integers(*life, count), size, -10)
        size = r.integers(20, 91, count)
        particles.trails_of(e, places, speeds, *emitters.BLUE, r.integers(10, 16, count), size, -size)


# -- the Vid-Comics ------------------------------------------------------------------------------------------------

class Skulls(Going):
    """Class 5705 (level 31, 0x349230): blue and green flames in the plane of the picture, which the skull leaves behind as it leaps. The further out one
    is made, the bluer it is and the sooner it is over."""

    reach, RATE, OUT = 128.0, 5.1, 0.75

    def give(self, e, on, places, _axes):
        r, before = e.random, self.at(e.now - 1)[0][on]
        many = np.repeat(np.arange(len(on)), math.floor(self.RATE) + (r.random(len(on)) < self.RATE % 1))
        count, share, way = len(many), r.random(len(many)), r.uniform(-math.pi, math.pi, len(many))
        spots = places[many] + np.column_stack([np.cos(way), np.zeros(count), np.sin(way)]) * (share * self.OUT)[:, None]
        colours, whole = particles.tween(0x8080FF00, 0x80FF0000, np.sqrt(share)), (r.integers(40, 81, count) * (1 - 0.1 * share)).astype(int)
        fades(e, spots, (np.nan_to_num(places - before) * (0.3, 0, 0.3))[many], colours, whole, 0.4, 0.0, r.uniform(-3, 3, count), particles.ADDED, 1)


def fades(e, places, speeds, colours, whole, first, last, turns, blend, picture):
    """Kind 117: fades over its life, from one size to another, turning by ``turns`` a tick. ``picture``: which of the kind's."""
    p = e.make(117, len(places), colour=colours, life=whole - 1, size=first * UNIT, position=places + speeds, far=128, blend=blend, texture=e.pictures(117)[picture])
    p.f[:, 8:11], p.f[:, 11], p.f[:, 12] = speeds, turns, e.random.integers(0, 256, len(places))
    p.f[:, 13], p.f[:, 14], p.h[:, 30], p.h[:, 31] = first * UNIT, last * UNIT, whole, colours >> np.uint32(24)


class Drains(Going):
    """Classes 5589 and 7292 (level 34, 0x34B598 and 0x34B8D0): streaks that run from a ring to its middle and light up on the way, and a dark blot above
    it that sinks in. ``KINDS``: {class: (the point of its model, the colours outside and inside)}."""

    reach, RADIUS, WIDE = 64.0, 1.2, 0.2
    KINDS = {5589: (0, 0x000008, 0x00308C), 7292: (1, 0x140000, 0x603060)}

    def __init__(self, level, things):
        super().__init__(level, things)
        point, outside, inside = self.KINDS[things[0]['number']]
        self.colours, self.blot = (0x80000000 | outside, 0x80000000 | inside), 0x40000000 | outside
        self.turned = self.at(0)[1]
        self.rings = spawned.Moving(level, things[0]['number'], [o['index'] for o in things], [point], things)(0.0)[:, 0]

    def start(self, engine):
        engine.drain = self

    def give(self, e, on, _places, _axes):
        r, count = e.random, len(on) * 6
        whole, tail = np.maximum(r.integers(15, 61, count) // 4, 1) * 4, 0.6 + 0.3 * r.random(count)
        p = e.make(120, count, colour=self.colours[0], life=whole - 1, size=0, position=np.repeat(self.rings[on], 6, 0), far=64, near=0.5, draw=3, texture=e.pictures(120)[9])
        p.i[:, 12], p.f[:, 13], p.f[:, 14], p.i[:, 15] = np.repeat(on, 6), r.uniform(-math.pi, math.pi, count), (self.RADIUS + tail) / whole, whole
        whole = r.integers(10, 21, len(on))
        sinks = self.turned[on, 2]
        fades(e, self.rings[on] + 0.5 * sinks, sinks * (-0.5 / (whole + 2))[:, None], np.full(len(on), self.blot, np.uint32), whole, 2.1, 2.1,
              r.uniform(-1, 1, len(on)), particles.BLENDED, 12)


# -- machines --------------------------------------------------------------------------------------------------------

class JumpPads(Going):
    """Class 2489 (level 11, 0x33C658): orange and yellow lights that rise from it, one every other tick."""

    reach = 64.0

    def give(self, e, _on, places, axes):
        r = e.random
        now = np.flatnonzero(r.random(len(places)) < 0.5)
        way, far, count = r.uniform(-math.pi, math.pi, len(now)), r.uniform(0.1, 0.75, len(now)), len(now)
        spots = np.column_stack([np.cos(way) * far, np.sin(way) * far, np.zeros(count)])
        p = e.make(60, count, colour=np.where(r.random(count) < 0.5, 0x70002080, 0x7000FFFF).astype(np.uint32), life=r.integers(30, 91, count),
                   size=r.uniform(0.1, 0.3, count) * UNIT, position=places[now] + np.einsum('nk,nkj->nj', spots, axes[now]), far=64, near=0.25,
                   blend=particles.ADDED, spin=r.integers(0, 255, count))
        p.f[:, 8:11] = axes[now, 2] * r.uniform(1, 4, count)[:, None] * TICK


def crackles(e, places, speeds, colour, first, last, spins, whole=40):
    """Kind 53 (its maker is 0x43DEB0 in level 11): flares up from ``last`` in five ticks and goes out at ``first``."""
    p = e.make(53, len(places), colour=colour, life=whole, size=first * UNIT, position=places + (0, 0, 0.05), far=64, near=0.0, blend=particles.ADDED)
    p.f[:, 8], p.f[:, 9], p.h[:, 20], p.b[:, 0x2A] = first * UNIT, last * UNIT, whole, np.asarray(spins) & 255
    p.b[:, 0x2B], p.f[:, 11:14] = np.asarray(colour, np.uint32) >> np.uint32(24), speeds


class Satellites(Going):
    """Class 7080 (level 11, 0x3A5130): twice a flash in the same place three units from it, every tenth tick."""

    reach = 64.0

    def give(self, e, _on, places, _axes):
        if e.now % 10 == 7:
            spots = places + particles.strays(e, len(places), 3, 3)
            crackles(e, spots, 0.0, 0xFFFF0707, 6.0, 0.0, 3)
            crackles(e, spots, 0.0, 0x9F7F7F7F, 3.0, 0.0, -3)


class Fields(Going):
    """The force fields, classes 6775 (level 19, 0x3AAE68 and 0x3AB728) and 7415 (level 11, 0x3B2968): ten specks a tick on the edges of the box that
    their settings name, which drift to its middle; fewer from 24 units on, none from 48. Those that are off (0xC) give none."""

    reach, MOST, NEAR, FAR = 48.0, 10, 24.0, 48.0
    OPENED = {(9, 1054), (9, 1055)}        # which something else switches off as the level starts: measured
    EDGES = np.array([[[side if k == axis else (-1, 1)[corner >> ((k - axis) % 3 - 1) & 1] for k in range(3)] for side in (-1, 1)]
                      for axis in range(3) for corner in range(4)], np.float64)

    @classmethod
    def on(cls, level, o):
        return not struct.unpack_from('<i', o['settings'], 0xC)[0] and (level.number, o['index']) not in cls.OPENED

    def __init__(self, level, things):
        super().__init__(level, things)
        room = later.Room(level)
        self.boxes = np.stack([room.box(struct.unpack_from('<i', o['settings'], 0)[0], arsenal.CUBOIDS_3)[0][:, :3] for o in things])
        self.colours = np.array([0x80802020 if o['number'] == 6775 else 0x80000000 | int.from_bytes(o['settings'][0x1C:0x1F], 'little') for o in things], np.uint32)

    def at(self, _tick):
        return self.boxes[:, 3], self.boxes[:, :3]

    def give(self, e, on, places, _axes):
        r, far = e.random, ((places - e.eye) ** 2).sum(1)
        share = np.clip(1 - (far - self.NEAR ** 2) / (self.FAR ** 2 - self.NEAR ** 2), 0, 1)
        many = np.repeat(on, (share * self.MOST).astype(int))
        count = len(many)
        first, last = np.moveaxis(self.EDGES[r.integers(0, 12, count)], 1, 0)
        spots = np.einsum('nk,nkj->nj', first + (last - first) * r.random((count, 1)), self.boxes[many, :3])
        speeds = -spots * (r.uniform(0, 0.2, count) * r.uniform(0, 0.1, count))[:, None]
        crackles(e, self.boxes[many, 3] + spots, speeds, self.colours[many], 0.1, r.uniform(0.5, 1.0, count), r.integers(-10, 11, count))


class Signals(Going):
    """Class 7583 (level 19, 0x3CD2B8), where its sparks start: a light that is made anew each tick in another size, in the colour of its settings (0x10) or, without one,
    in red, green or blue by chance. The sparks between its ends are not drawn. Class 7588 has arcs too, but the lights at their ends are over in the tick
    that makes them, so they never show."""

    reach = 64.0

    def __init__(self, level, things):
        super().__init__(level, things)
        self.colours = np.zeros(len(things), np.uint32)
        for k, o in enumerate(things):
            red, green, blue, strength = struct.unpack_from('<4i', o['settings'], 0x10)
            self.colours[k] = strength << 24 | blue << 16 | green << 8 | red or 0xDD000000 | 255 << 8 * int(np.random.default_rng(o['index']).integers(3))

    def give(self, e, on, places, _axes):
        first, last = e.random.uniform(1, 2, (2, len(places)))
        crackles(e, places, 0.0, self.colours[on], first, last, 0, 2)


GIVERS = {1134: Bolts, 8057: Boots, 7507: Trophy, 7132: Scoutbots, 6969: Tyhrranoids, 6598: HoverBots, 5705: Skulls, 5589: Drains, 7292: Drains, 2489: JumpPads,
          7080: Satellites, 6775: Fields, 7415: Fields, 7583: Signals}
UNSEEN = (6775, 7415, 7583)       # their own models are never drawn; what they give off is there all the same


def made(level):
    """[the particles that the objects of a level of Up Your Arsenal give off], or []. They go with the zones of the viewer that the objects are in."""
    if level.game != 'rac3':
        return []
    known, groups = kinds.load(level.game), {}
    for o in liquids.later_objects(level):
        number = o['number']
        if number not in GIVERS or GIVERS[number] is Fields and not Fields.on(level, o):
            continue
        zone = kinds.zone(known.get(number, kinds.MOBYS), o['mission']) if number in UNSEEN else later.zone(level, o, known)
        groups.setdefault((number, zone), []).append(o)
    for (number, _slot), rows in later.starts(level).makes.items():      # which the level's code makes
        if number in GIVERS:
            groups[number, kinds.zone(known.get(number, kinds.MOBYS), -1)] = [
                dict(index=-1, number=number, position=tuple(row[1:4]), rotation=tuple(row[4:7]), scale=row[0], settings=b'') for row in rows]
    found, lists = [], {}
    for (number, zone), things in sorted(groups.items()):
        emitter = GIVERS[number](level, things)
        emitter.number = number, zone
        found.append(emitter)

    def pictures(kind):
        if kind not in lists:
            lists[kind] = liquids.particle_textures(level, kind, 13)
        return lists[kind]
    if not found:
        return []
    out = particles.Particles(found, pictures)
    out.belongs = {emitter.number: emitter.number[1] for emitter in found}
    return [out]


# -- point lights ----------------------------------------------------------------------------------------------------

def mixed(first, second, share):
    """The console's blend of two colours: (3,) with 128 a whole."""
    a, b = (np.array([colour >> shift & 0xFF for shift in (0, 8, 16)], np.float64) for colour in (first, second))
    return np.trunc(a + (b - a) * share) / 128


def cosine(angle):
    """The console's (0x3E4430 in level 31), which folds an angle once only: past three quarters of a turn it drifts off, and the lights that
    are fed a whole turn show it."""
    x = angle + math.pi / 2
    x = max(min(x, math.pi - x), -math.pi - x)
    s = x * x
    return x * (1 + s * (-0.16666656732559204 + s * (0.008333025500178337 + s * (-0.00019807413627859205 + s * 2.601886990305502e-06))))


class Aerial:
    """The light on the aerial of class 5700 (levels 31 and 36, 0x348078 in 31): at the second of the joints the class lists, orange to yellow in
    127 ticks and a radius of 2 to 3 in 100."""

    COLOURS, COLOUR_LAP, SIZE_LAP, JOINT = (0x0080FF, 0x00FFFF), 127, 100, 1

    def __init__(self, room, o):
        level = room.level
        blob = level.block(next(start for number, start, _word, _slots in level.classes('moby') if number == o['number']))
        skeleton, slot = moby.skeleton(blob, level.game), later.starts(level).idles[o['number']][0]
        keys = anim.read(blob, dict(anim.sequence_offsets(blob))[slot], len(skeleton['joints']), level.game, skeleton['inherits'])
        rig = anim.rig(skeleton, anim.own_joints(keys, skeleton['joints']))
        fps, q, t, s = anim.pose(keys, rig)
        spots = anim.worlds(q, t, s, [joint['parent'] for joint in rig['joints']])[:, moby.listed_joint(blob, self.JOINT), :3, 3]
        columns = ambient._columns(o)
        self.spots, self.rate = spots[:, np.argsort(AXES)] @ columns[:3, :3] + columns[3, :3], fps / TICK

    def tick(self, _eye):
        clock, at = self.now + arsenal.STARTED, self.now * self.rate % len(self.spots)
        low = int(at)
        spot = self.spots[low] + (self.spots[(low + 1) % len(self.spots)] - self.spots[low]) * (at - low)
        colour, size = (cosine(clock % lap / lap * math.tau) * 0.5 + 0.5 for lap in (self.COLOUR_LAP, self.SIZE_LAP))
        return spot, 2 + size, mixed(*self.COLOURS, colour), 0.0


class Leaping:
    """The light above each skull (class 5705, 0x348C88 in level 31): blue with a green that comes and goes twice a leap. The game gives one only to
    those in the picture, and has eight lights in all."""

    COLOURS, RADIUS, LIFT = (0xFF9900, 0xFFFF00), 6.0, 0.75

    def __init__(self, room, o):
        self.leap = arsenal.Leap(room, o)

    def tick(self, _eye):
        ticks = np.array([self.now + self.leap.start])
        place, share = self.leap.place(ticks)[0][0], float(self.leap.share(ticks)[0][0])
        return place + (0, 0, self.LIFT), self.RADIUS, mixed(*self.COLOURS, math.sin(4 * math.pi * share) * 0.5 + 0.5), 0.0


def point_lights(level):
    """[the lights of a level of Up Your Arsenal], or []."""
    if level.game != 'rac3':
        return []
    room = later.Room(level)
    found = [LIGHTS[o['number']](room, o) for o in liquids.later_objects(level) if o['number'] in LIGHTS]
    return [lights.Lights(found)] if found else []


LIGHTS = {5700: Aerial, 5705: Leaping}


__all__ = ['GIVERS', 'made', 'point_lights']
