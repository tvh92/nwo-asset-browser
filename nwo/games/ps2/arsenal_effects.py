"""What the objects of Up Your Arsenal's levels give off while nobody plays, made as the level is shown and without running it: sparks, rays, jets,
flames, drains, and the point lights of two Vid-Comics.

Measured on the USA disc (SCUS_973.53): every particle the running objects made was followed through its life, and the numbers here are those of
the rules that fit them. What the game draws at random is random here too, within the limits that were seen. ``trails`` has the ships.
As with the earlier games, every object does what it does whose particles could be seen.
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
    """Class 1134, the Titanium Bolt: Going Commando's Platinum Bolt with fainter rays, and sparks in every tick."""

    def __init__(self, level, things):
        super().__init__(level, things)
        self.colours = 0x08807070, 0x04404020

    def tick(self, e, on):
        places, axes = self.where(e.now)
        self.places = places + self.middle @ axes
        particles.Rays.tick(self, e, on)
        emitters.sparkle(e, self.places[on], (0x50808080, 0x40807070), (0.5, 0.3), 30)


class Boots(Going):
    """Class 8057, the Charge Boots: the same sparks without the rays."""

    reach, MIDDLE = 64.0, (0.228, -0.002, 0.116)

    def give(self, e, _on, places, axes):
        emitters.sparkle(e, on_it(places, axes, self.MIDDLE), (0x50808080, 0x40807070), (0.5, 0.3), 30)


class Trophy(Going):
    """Class 7507, the plumber's trophy: four rays that turn in step, and now and then a spark. The other trophies give nothing off."""

    reach, MIDDLE, COLOURS, SIZES = 64.0, (0.0, 0.02, 0.497), (0x30007070, 0x10202020), (1.5, 2.0, 2.5, 3.0)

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
    """Jets of five short streaks a tick and nozzle. ``NOZZLES``: (where, the size at first and what a tick adds), ``WAY``: where they go,
    ``LENGTHS``: how far a jet reaches, between two limits, ``COLOUR`` and ``LESS``: the colour before its first tick and what each takes off."""

    reach, EACH = 320.0, 5

    def give(self, e, _on, places, axes):
        r, count = e.random, len(places)
        way = np.einsum('k,nkj->nj', np.array(self.WAY), axes)
        for spot, size, grows in self.NOZZLES:
            from_, ways = (np.repeat(values, self.EACH, 0) for values in (on_it(places, axes, spot), way))
            share = r.random(count * self.EACH)
            speeds = ways * (share * np.repeat(r.uniform(*self.LENGTHS, count), self.EACH) / 2)[:, None]
            late = share > 0.5                            # what starts further out is a tick older
            p = e.make(86, len(share), colour=np.uint32(self.COLOUR) - self.LESS * late.astype(np.uint32), life=4 - late, size=(size + grows * (late - 1.0)) * UNIT,
                       position=from_ + speeds, far=320, near=0.0, blend=np.where(r.random(len(share)) < 0.5, particles.BLENDED, particles.ADDED),
                       texture=e.pictures(86)[0], spin=r.integers(0, 256, len(share)))
            p.f[:, 8:11], p.f[:, 12], p.w[:, 13] = speeds, grows * UNIT, self.LESS


class Scoutbots(Darts):
    """Class 7132: one jet straight down."""

    NOZZLES, WAY, LENGTHS = (((0.0, 0.0, 0.6), 0.1429, 0.0714),), (0.0, 0.0, -1.0), (0.168, 0.2303)
    COLOUR, LESS = 0xDF0050AA, 0x35001000


class Tyhrranoids(Darts):
    """Class 6969, the green four-eyed one: three jets at its back."""

    NOZZLES = (((-0.5526, 0.182, 1.3116), 0.4286, 0.0952), ((-0.562, -0.314, 1.2491), 0.1905, 0.0595), ((-0.5432, 0.678, 1.3741), 0.1905, 0.0595))
    WAY, LENGTHS = (-0.693, 0.1031, -0.7135), (0.505, 0.5317)
    COLOUR, LESS = 0xDF00CFAA, 0x35002500


class HoverBots(Going):
    """Class 6598: the jet of Going Commando's Hover Tank, straight down."""

    reach, SPOT = 320.0, (0.0, 0.0, 0.92)

    def give(self, e, _on, places, axes):
        r, count = e.random, len(places)
        places, speeds = on_it(places, axes, self.SPOT), np.outer(r.uniform(2.5, 3.5, count) * TICK, (0, 0, -1))
        colours, life, size = (emitters.RED, (18, 23), 160) if e.now & 1 else (emitters.YELLOW, (20, 25), 210)
        particles.trails_of(e, places, speeds, *colours, r.integers(*life, count), size, -10)
        size = r.integers(20, 91, count)
        particles.trails_of(e, places, speeds, *emitters.BLUE, r.integers(10, 16, count), size, -size)


# -- the Vid-Comics ------------------------------------------------------------------------------------------------

class Skulls(Going):
    """Class 5705: blue and green flames in the plane of the picture, which the skull leaves behind as it leaps."""

    reach = 128.0

    def give(self, e, on, places, _axes):
        r, many = e.random, np.repeat(np.arange(len(on)), np.where(e.random.random(len(on)) < 0.1, 6, 5))
        count, before = len(many), self.at(e.now - 1)[0][on]
        rise = np.nan_to_num((places - before)[:, 2]) * 0.3
        way, far, whole = r.uniform(-math.pi, math.pi, count), r.uniform(0, 0.75, count), r.integers(36, 80, count)
        spots = places[many] + np.column_stack([np.cos(way) * far, np.zeros(count), np.sin(way) * far])
        colours = particles.tween(0x80FF0000, 0x807FFF00, 1 - np.sqrt(r.random(count)))
        fades(e, spots, np.outer(rise[many], (0, 0, 1)), colours, whole, 0.4, 0.0, r.uniform(0, 6, count), particles.ADDED, 1)


def fades(e, places, speeds, colours, whole, first, last, turns, blend, picture):
    """Kind 117: fades over its life, from one size to another, turning by ``turns`` a tick. ``picture``: which of the kind's."""
    p = e.make(117, len(places), colour=colours, life=whole - 1, size=first * UNIT, position=places + speeds, far=128, blend=blend, texture=e.pictures(117)[picture])
    p.f[:, 8:11], p.f[:, 11], p.f[:, 12] = speeds, turns, e.random.integers(0, 256, len(places))
    p.f[:, 13], p.f[:, 14], p.h[:, 30], p.h[:, 31] = first * UNIT, last * UNIT, whole, colours >> np.uint32(24)


class Drains(Going):
    """Classes 5589 and 7292: streaks that run from a ring to its middle and light up on the way, and a dark blot above it that sinks in.
    ``MIDDLES``: {class: (the middle; the height of the ring and of the blot; the colours at the ring and in the middle; the blot's)}."""

    reach, RADIUS, WIDE = 64.0, 1.2, 0.2
    MIDDLES = {5589: ((0.3201, 0.3747), -0.0811, 0.419, (0x80000008, 0x8000308C), 0x40000008),
               7292: ((0.4203, 0.484), -0.0702, 0.4298, (0x80140000, 0x80603060), 0x40140000)}

    def __init__(self, level, things):
        super().__init__(level, things)
        self.middle, low, high, self.colours, self.blot = self.MIDDLES[things[0]['number']]
        places, self.turned = self.at(0)
        self.rings, self.blots = (on_it(places, self.turned, (*self.middle, height)) for height in (low, high))

    def start(self, engine):
        engine.drain = self

    def give(self, e, on, _places, _axes):
        r, count = e.random, len(on) * 6
        whole, share = 4 * np.round(r.uniform(3, 15, count)).astype(int), r.uniform(0.5715, 0.6667, count)
        p = e.make(120, count, colour=self.colours[0], life=whole - 1, size=0, position=np.repeat(self.rings[on], 6, 0), far=64, near=0.5, draw=3, texture=e.pictures(120)[9])
        p.i[:, 12], p.f[:, 13], p.f[:, 14], p.i[:, 15] = np.repeat(on, 6), r.uniform(-math.pi, math.pi, count), self.RADIUS / (share * whole), whole
        whole = r.integers(10, 21, len(on))
        speeds = np.einsum('n,nj->nj', -0.5 / (whole + 2), self.turned[on, 2])
        fades(e, self.blots[on], speeds, np.full(len(on), self.blot, np.uint32), whole, 2.1, 2.1, r.uniform(-1, 1, len(on)), particles.BLENDED, 12)


# -- machines --------------------------------------------------------------------------------------------------------

class JumpPads(Going):
    """Class 2489: orange and yellow lights that rise from it."""

    reach = 64.0

    def give(self, e, _on, places, axes):
        r = e.random
        now = np.flatnonzero(r.random(len(places)) < 0.52)
        way, far, count = r.uniform(-math.pi, math.pi, len(now)), r.uniform(0.1, 0.75, len(now)), len(now)
        spots = np.column_stack([np.cos(way) * far, np.sin(way) * far, np.zeros(count)])
        p = e.make(60, count, colour=np.where(r.random(count) < 0.5, 0x70002080, 0x7000FFFF).astype(np.uint32), life=r.integers(30, 91, count),
                   size=r.uniform(0.1, 0.3, count) * UNIT, position=places[now] + np.einsum('nk,nkj->nj', spots, axes[now]), far=64, near=0.25,
                   blend=particles.ADDED, spin=r.integers(0, 255, count))
        p.f[:, 8:11] = axes[now, 2] * r.uniform(1, 4, count)[:, None] * TICK


def crackles(e, places, speeds, colour, first, last, spins):
    """Kind 53, forty ticks long: flares up from ``last`` and goes out at ``first``."""
    p = e.make(53, len(places), colour=colour, life=40, size=last * UNIT, position=places, far=64, near=0.0, blend=particles.ADDED, spin=e.random.integers(0, 256, len(places)))
    p.f[:, 8], p.f[:, 9], p.h[:, 20], p.b[:, 0x2A] = first * UNIT, last * UNIT, 40, np.asarray(spins) & 255
    p.b[:, 0x2B], p.f[:, 11:14] = colour >> 24, speeds


class Satellites(Going):
    """Class 7080: twice a flash in the same place around it, every tenth tick."""

    reach = 64.0

    def give(self, e, _on, places, _axes):
        if e.now % 10 == 7:
            spots = places + particles.along(e.random.normal(size=(len(places), 3)), e.random.uniform(2.95, 3.05, len(places)))
            crackles(e, spots, 0.0, 0xFFFF0707, 6.0, 0.0, 3)
            crackles(e, spots, 0.0, 0x9F7F7F7F, 3.0, 0.0, -3)


class Fields(Going):
    """The force fields: specks along their edges, mostly in the corners, which drift to the middle. ``FIELDS``: {(level, class): (specks a tick,
    the field's lowest and highest corner in its own axes, colour, how far its middle is from its place)}, for those that did so in the running game."""

    reach = 64.0
    FIELDS = {(8, 6775): (8, (-0.1824, -4.4459, -4.5077), (0.2099, 4.4459, 4.6039), 0x80802020, (2.957, 2.181, 2.167)),
              (11, 7415): (4, (-0.0869, -2.8015, -3.456), (0.1052, 2.8069, 3.5541), 0x80802010, (0.311, 0.146, 0.035))}

    def __init__(self, level, things):
        super().__init__(level, things)
        self.each, *corners, self.colour, self.off = self.FIELDS[level.number, things[0]['number']]
        self.corners = np.array(corners)

    def give(self, e, _on, places, axes):
        r, many = e.random, np.repeat(np.arange(len(places)), self.each)
        count, (low, high) = len(many), self.corners
        ends = np.where(r.random((count, 3)) < 0.5, low, high)
        free, kind = r.uniform(low, high, (count, 3)), r.integers(0, 3, count)        # 0: along z, 1: along y, 2: a corner
        ends[kind == 0, 2], ends[kind == 1, 1] = free[kind == 0, 2], free[kind == 1, 1]
        ways = -ends * (0.0194 * r.random(count) * r.random(count))[:, None]
        spots, speeds = (np.einsum('nk,nkj->nj', values, axes[many]) for values in (ends, ways))
        crackles(e, places[many] + self.off + spots, speeds, self.colour, 0.1, r.uniform(0.5, 1.0, count), r.integers(-10, 11, count))


class Signals(Going):
    """Level 19's red lights (class 7583), which flicker in size, and the blue ones (7588); the game draws a second blue one below each, which is
    left out. ``LAMPS``: {class: (where it is from the object, sizes, colour)}."""

    LAMPS = {7583: ((0.0, 0.0, 0.05), (1.0, 2.0), 0xDD0000FF), 7588: ((-0.17, -0.065, 0.045), (1.0, 1.0), 0x88FF0000)}
    reach = 64.0

    def __init__(self, level, things):
        super().__init__(level, things)
        self.lamp, self.upright = self.LAMPS[things[0]['number']], things[0]['number'] == 7583     # which turns under its light

    def give(self, e, _on, places, axes):
        spot, sizes, colour = self.lamp
        e.make(59, len(places), colour=colour, life=2, size=e.random.uniform(*sizes, len(places)) * UNIT, far=64, near=0.0,
               position=places + spot if self.upright else on_it(places, axes, spot), blend=particles.ADDED, texture=e.pictures(53)[0])


GIVERS = {1134: Bolts, 8057: Boots, 7507: Trophy, 7132: Scoutbots, 6969: Tyhrranoids, 6598: HoverBots, 5705: Skulls, 5589: Drains, 7292: Drains, 2489: JumpPads,
          7080: Satellites, 6775: Fields, 7415: Fields, 7583: Signals, 7588: Signals}
UNSEEN = (6775, 7415, 7583, 7588)       # their own models are never drawn; what they give off is there all the same


def made(level):
    """[the particles that the objects of a level of Up Your Arsenal give off], or []. They go with the zones of the viewer that the objects are in."""
    if level.game != 'rac3':
        return []
    known, groups = kinds.load(level.game), {}
    for o in liquids.later_objects(level):
        number = o['number']
        if number not in GIVERS or GIVERS[number] is Fields and (level.number, number) not in Fields.FIELDS:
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
