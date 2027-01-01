"""What the ships of Going Commando and Up Your Arsenal trail: a band of light and halos behind each engine of the ships in the background, and the exhaust of the fighters
of level 25.

Read as disassembly from the level programs of the USA disc (v2.00); the comments give the level and the address of each function. The numbers of
the first are those of level 9: the band 0x3C89B8 and 0x2E9E78, the halos 0x3C7DA0, 0x33C290 and their update. All stay with the ship
as it moves, so nothing is left behind in the air. Up Your Arsenal has the same functions: level 1 (SCUS_973.53), the bands 0x3B9A98 and 0x408090,
the halos 0x3B8B10; the points were read from its running ships.
"""
from __future__ import annotations

import struct

import numpy as np

from nwo.games.ps2 import ambient, effects, glows, kinds, later, liquids, particles, weather

BAND, HALO, JET = 23, 89, 74        # the bands' texture; the kinds of particle of a halo and of a fighter's exhaust
REACHES = dict(rac2=0x90, rac3=0xA0)   # in a ship's settings: from how far the first halo, the second and the band are drawn
SCROLL = -0.1                       # what a tick adds to a band's place in its texture
WHITE_BLUE, BLUE, ORANGE, GREEN = (0x60804040, 0x00204090), (0x605696FF, 0x000000C0), (0x60804020, 0x00C00000), (0x6096FF56, 0x0000C000)    # a band's colours, at the ship and at its end


def pair(x, y, z):
    return (x, y, z), (x, -y, z)


# {class: (where its bands start, on a ship of scale 1; per band half its width and its length; its colours)} (0x3C8A18 to 0x3C97F0)
BANDS = {2480: (((-1.76, 0.724, 0.87), (-1.76, -0.724, 0.87), (-2.7, 0.0, -0.634)), ((0.8, 5.0),) * 3, WHITE_BLUE),
         2487: (((-3.4, 0.0, 0.802), (-3.4, 0.0, -0.899)), ((1.0, 7.0),) * 2, BLUE),
         2837: (((-2.425, 3.3643, 0.93), (-2.425, -3.005, 0.93)), ((1.0, 7.0),) * 2, BLUE),
         4939: (pair(-0.293, 0.222, -0.149), ((0.3, 2.1),) * 2, WHITE_BLUE), 4733: (pair(-0.165, 0.7, -0.161), ((0.4, 4.0),) * 2, BLUE),
         4747: (pair(-0.003, 0.843, -0.303), ((0.4, 3.0),) * 2, BLUE), 4928: (pair(-0.215, 2.132, -0.319), ((1.0, 7.0),) * 2, BLUE),
         4752: ((*pair(-0.823, 0.698, -0.219), (-1.376, 0.0, 0.208)), ((0.4, 3.0),) * 2 + ((0.6, 4.5),), ORANGE),
         # Up Your Arsenal's
         6776: (pair(-3.75, 2.6, 2.0), ((1.0, 7.0),) * 2, GREEN), 7303: (pair(-3.7, -1.7, 4.0), ((1.0, 7.0),) * 2, BLUE),
         7572: ((*pair(-5.0, 5.5, 4.5), *pair(-5.0, 5.5, 2.0)), ((2.4, 10.0),) * 4, BLUE), 7238: (((-1.6, 0.0, -0.15),), ((0.3, 2.1),), WHITE_BLUE),
         7245: (pair(-1.9, 0.84, -0.2), ((0.4, 3.0),) * 2, BLUE)}
# {class: (where its halos are; the size and colour of the first and of the second)} (0x3C6CB8 and 0x3C7DA0)
UNIT = particles.UNIT
HALOS = {2480: ((*pair(-2.1, 0.75, 0.86), (-3.0, 0.0, -0.67)), (756000 / UNIT, 0x40804040), (777000 / UNIT, 0x20804040)),
         2487: (((-3.718, 0.0, 0.777), (-3.718, 0.0, -0.899)), (756000 / UNIT, 0x405696FF), (777000 / UNIT, 0x205696FF)),
         2837: (((-2.425, 3.3643, 0.93), (-2.425, -3.005, 0.93)), (756000 / UNIT, 0x405696FF), (777000 / UNIT, 0x205696FF)),
         4939: (pair(-0.293, 0.222, -0.149), (340200 / UNIT, 0x40804040), (194250 / UNIT, 0x20804040)),
         2835: (pair(0.0, 0.808, 0.0), (756000 / UNIT, 0x40804040), (777000 / UNIT, 0x20804040)),
         4733: (pair(-0.165, 0.7, -0.161), (294000 / UNIT, 0x40202080), (231000 / UNIT, 0x205696FF)),
         4752: ((*pair(-0.823, 0.698, -0.219), (-1.376, 0.0, 0.208)), (1.0, 0x40804020), (1.0, 0x20905010)),
         6776: (pair(-3.75, 2.6, 2.0), (756000 / UNIT, 0x4096FF56), (777000 / UNIT, 0x2096FF56)),
         7303: (pair(-3.7, -1.7, 4.0), (756000 / UNIT, 0x405696FF), (777000 / UNIT, 0x205696FF)),
         7572: ((*pair(-5.0, 5.5, 4.5), *pair(-5.0, 5.5, 2.0)), (5.4, 0x40202080), (5.55, 0x205696FF)),
         7238: (((-1.6, 0.0, -0.15),), (340200 / UNIT, 0x40804040), (194250 / UNIT, 0x20804040))}


class Fleet:
    """The ships of one zone of the viewer whose classes are in ``table``, and where each of their ``spots`` is."""

    def __init__(self, level, things, table):
        self.where, self.ships, spots = ambient.Where(things, ambient.movements(level)[0]), [], []
        for k, o in enumerate(things):
            for number, spot in enumerate(table[o['number']][0]):
                self.ships.append((k, number))
                spots.append(np.multiply(spot, o['scale']))
        self.owners, self.spots = np.array([k for k, _number in self.ships]), np.array(spots, np.float64)

    def __call__(self, clock):
        """(the ships' places, their axes one long, the spots), a row a spot; not a number for a ship that is not there."""
        places, axes = self.where(clock * ambient.TICK)
        places, axes = places[self.owners], glows.unit(axes)[self.owners]
        return places, axes, places + np.einsum('nk,nkj->nj', self.spots, axes)


class Bands:
    """The bands: flat, one end at an engine and the other as far behind the ship, turned to the camera about the ship's length."""

    def __init__(self, level, things, texture, zone):
        self.fleet, self.texture, self.zone, self.level_time, self.time = Fleet(level, things, BANDS), texture, zone, 0.0, 0
        rows = [(things[k], number) for k, number in self.fleet.ships]
        self.sizes = np.array([np.multiply(BANDS[o['number']][1][number], o['scale']) for o, number in rows])
        self.colours = np.array([[glows.rgba(colour) for colour in BANDS[o['number']][2] for _side in range(2)] for o, _number in rows])
        self.far = np.array([struct.unpack_from('<i', o['settings'], REACHES[level.game] + 8)[0] for o, _number in rows], np.float64)

    def step(self, ticks, _eye, _forward):
        self.time += ticks

    def frame(self, eye, _forward):
        places, axes, starts = self.fleet(self.level_time)
        eye = np.asarray(eye, np.float64)
        with np.errstate(invalid='ignore'):
            on = np.linalg.norm(places - eye, axis=1) < self.far
        back, starts, (wide, long) = -axes[on, 0], starts[on], self.sizes[on].T
        side, ends = glows.unit(np.cross(eye - places[on], back)) * wide[:, None], starts + back * long[:, None]
        u = self.time * SCROLL % 8.0
        batch = glows.quads(np.stack([starts - side, starts + side, ends - side, ends + side], 1), np.array([(u, 0), (u, 1), (u + 1, 0), (u + 1, 1)]),
                            self.colours[on], self.texture, glows.ADDED)
        count = len(batch[0])
        return effects.surface(*batch[:3], [(*batch[3:], 0, count)] if count else [])


class Halos:
    """The halos: two on each engine, drawn towards the camera, the first only from nearer."""

    weather, TOWARDS = True, (0.5, 0.6)   # drawn with the particles; how far each lies towards the camera

    def __init__(self, level, things, textures, zone, seed=1):
        self.fleet, self.textures, self.zone, self.level_time = Fleet(level, things, HALOS), textures, zone, 0.0
        rows = [things[k] for k, _number in self.fleet.ships]
        self.sizes = np.array([[HALOS[o['number']][1 + k][0] * o['scale'] for k in range(2)] for o in rows])
        self.colours = np.array([[glows.rgba(HALOS[o['number']][1 + k][1]) for k in range(2)] for o in rows])
        self.far = np.array([struct.unpack_from('<2i', o['settings'], REACHES[level.game]) for o in rows], np.float64)
        self.random, self.spins = np.random.default_rng(seed), np.zeros(len(rows))

    def step(self, ticks, _eye, _forward):
        if ticks:
            self.spins = self.random.integers(0, 255, len(self.spins)) / 256

    def frame(self, eye, forward):
        _places, _axes, spots = self.fleet(self.level_time)
        eye, parts = np.asarray(eye, np.float64), []
        ways = eye - spots
        away = np.linalg.norm(ways, axis=1)
        turns = (np.trunc((-ways @ np.asarray(forward, np.float64)) * 6) % 256 / 256, self.spins)      # the first turns as one nears it
        for k, towards in enumerate(self.TOWARDS):
            with np.errstate(invalid='ignore'):
                on = away < self.far[:, k]
            reach = self.far[on, k] // 32 * 32
            parts.append(weather.flat(int(on.sum()), texture=self.textures[k], blend=0x48, colour=self.colours[on, k], turn=turns[k][on], near=1.0,
                                      far=reach, size=self.sizes[on, k], position=spots[on] + ways[on] * (towards / np.maximum(away[on], 1e-6))[:, None]))
        return weather.alone({name: np.concatenate([part[name] for part in parts]) for name in parts[0]})


def fleets(level, table):
    """[(zone, the ships of ``table``'s classes in it)]."""
    zones, known, starts = {}, kinds.load(level.game), later.starts(level)
    for o in liquids.later_objects(level):
        if o['number'] in table and len(o['settings']) >= REACHES[level.game] + 12:
            zones.setdefault(later.zone(level, o, known), []).append(dict(o, scale=o['scale'] * starts.sizes.get(o['index'], 1.0)))
    return sorted(zones.items())


def bands(level):
    """([``Bands`` of a level, one for each zone of the viewer with such ships], {name: RGBA picture})."""
    found = fleets(level, BANDS) if level.game in REACHES else []
    if not found:
        return [], {}
    pictures = liquids.Pictures(level)
    texture = pictures(BAND)
    return [Bands(level, things, texture, zone) for zone, things in found], pictures.named


def halos(level):
    """[``Halos``] of a level, as ``bands``."""
    found = fleets(level, HALOS) if level.game in REACHES else []
    textures = liquids.particle_textures(level, HALO, 2) if found else None
    return [Halos(level, things, textures, zone) for zone, things in found]


# -- the fighters of level 25 --------------------------------------------------------------------------------------

FIGHTER = 2391
# first and last colour, growth and size, ticks (0x1AFB98)
JETS = (0xCF0000FF, 0x000000CF, -20, 60, 10), (0x6000FFFF, 0x00000080, -20, 60, 12), (0xEFFF7F4F, 0x00FF0000, -40, 40, 8)


class Exhaust(particles.Emitter):
    """Class 2391 (level 25, 0x3CA6C0): three puffs a tick from behind it, which stay in the ship's own axes (``particles.carried``)."""

    jets, reach, BEHIND, STRAY, SPEEDS = JETS, 100.0, 0.3, 0.1, (12 / ambient.TICK, 16 / ambient.TICK)

    def __init__(self, level, things):
        super().__init__([o['position'] for o in things])
        self.where = ambient.Where(things, ambient.movements(level)[0])

    def at(self, tick):
        places, axes = self.where(tick)
        return places, glows.unit(axes)

    def near(self, _eye, _share):
        return self.places                               # they move: ``tick`` looks which are near

    def start(self, engine):
        engine.carrier = self

    def tick(self, e, _on):
        self.places, axes = self.at(e.now)
        on = np.flatnonzero(np.linalg.norm(self.places - e.eye, axis=1) < self.reach * e.share)
        r, count = e.random, len(on)
        for k, (first, _last, _growth, size, life) in enumerate(self.jets):
            spots = np.einsum('nj,nkj->nk', r.uniform(-self.STRAY, self.STRAY, (count, 3)), axes[on]) - (self.BEHIND, 0, 0)
            p = e.make(JET, count, colour=first, life=life, size=size * 1000.0, position=self.places[on] + np.einsum('nk,nkj->nj', spots, axes[on]), far=320,
                       blend=particles.ADDED, spin=r.integers(0, 256, count))
            p.f[:, 8], p.i[:, 11], p.f[:, 12:15], p.i[:, 15] = -r.uniform(*self.SPEEDS, count), on, spots, k


__all__ = ['BANDS', 'HALOS', 'Bands', 'Exhaust', 'Halos', 'bands', 'halos']
