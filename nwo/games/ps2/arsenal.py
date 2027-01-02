"""How the placed objects of an Up Your Arsenal level move by themselves while nobody plays: the counterpart of ``later``'s rules, which it follows.

Paths, boxes, speeds, heights and waits are the level's own, at the places the running objects showed them in their settings (USA disc,
SCUS_973.53); the swings and turns are fitted to the running objects, to about a thousandth of a unit. ``movers`` has what turns whole groups.
Where the game starts a movement at the same point each time, so does the rule; where that differs by object it is random, from a fixed seed.
"""
from __future__ import annotations

import math
import struct

import numpy as np

from nwo.games.ps2 import ambient, later

TICK, TURN = ambient.TICK, ambient.TURN
CUBOIDS_3 = 0x68                    # the gameplay file's word that points to its cuboids
X, Y, UP, ROLL, NOD, YAW = range(6)
BOLT_LIKE = (1134, *range(7501, 7510))      # the Titanium Bolt and the trophies


def _int(o, at):
    return struct.unpack_from('<i', o['settings'], at)[0]


def _float(o, at):
    return struct.unpack_from('<f', o['settings'], at)[0]


def spot(room, index):
    """The middle of a cuboid."""
    return room.box(index, CUBOIDS_3)[0][3, :3]


def eased(x):
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(x, 0, 1))


def _stays(o, positions):
    return positions, np.repeat(np.array([o['rotation']], np.float64), len(positions), 0), o['scale']


def between(o, first, last, go, wait, start=0.0):
    """From one place to another and back, ``go`` seconds each way, with a ``wait`` at both."""
    seconds, way = 2 * (go + wait), np.subtract(last, first)

    def place(times):
        share = eased(times / go) - eased((times - go - wait) / go)
        return _stays(o, np.asarray(first, np.float64) + share[:, None] * way)
    return ambient.Moves(seconds, place, start % seconds)


# -- platforms ---------------------------------------------------------------------------------------------

def platform(room, o):
    """The platforms of the Vid-Comics, five classes with the same settings: what it does (0x168), the cuboid it goes to (0x16C), the ticks it
    takes (0x17C), those it is ahead (0x188) and those it waits at both ends (0x18C)."""
    kind = _int(o, 0x168)
    if kind not in (4, 5):
        # one that bobs while nobody stands on it; a byte tells them from those that lie still
        return swings((UP, 0.05, 0.7853982, 0.0), off=(0, 0, 0.25 if o['number'] == 6585 else 0.0))(room, o) if kind == 1 and not o['settings'][0x1B0] else None
    there, go, ahead = spot(room, _int(o, 0x16C)), _int(o, 0x17C) / TICK, _int(o, 0x188) / TICK
    if kind == 4:
        return between(o, o['position'], there, go, _int(o, 0x18C) / TICK, ahead)
    wait, here = _int(o, 0x190) / TICK, np.array(o['position'], np.float64)
    seconds = go + 2 * wait         # one way only: it waits, and is back at its start, where it waits again

    def place(times):
        return _stays(o, here + np.clip(times / go, 0, 1)[:, None] * (there - here))
    return ambient.Moves(seconds, place, ahead % seconds, [(go + wait, go + wait)] if math.dist(here, there) > 1e-3 else [])


def shock_field(room, o):
    """Class 6336 (level 3): to its cuboid (0x2C) and back, ten seconds each way; every other one starts there (the cuboid 0x24 is missing with the
    upper one of a pair, so the order in the level tells)."""
    mine = [t['index'] for t in room.objects if t['number'] == o['number']]
    at = mine.index(o['index']) % 8
    return between(o, o['position'], spot(room, _int(o, 0x2C)), 10.0, 0.0, 10.0 if at in (2, 3, 5, 6) else 0.0)


def emitter(room, o):
    """Class 6798 (levels 19, 23 and 27), which holds one end of a beam: to and fro between two cuboids in the seconds its settings give."""
    first, last, seconds = _int(o, 0x20), _int(o, 0x24), _int(o, 4)
    if _int(o, 0) or _int(o, 0x18) != 4 or first < 0 or last < 0 or first == last or seconds <= 0:
        return None
    return between(o, spot(room, first), spot(room, last), seconds / 2, 0.0)


def bridge(room, o):
    """Class 7416 (level 19): to its cuboid (0x130) and back, five units a second (0x134) with a wait of three seconds (0x138) at both ends. It stops
    half a unit before each."""
    here, there = np.array(o['position'], np.float64), spot(room, _int(o, 0x130))
    way = (there - here) / np.linalg.norm(there - here)
    first, last = here + 0.83 * way, there - 0.8 * way
    go, wait = np.linalg.norm(last - first) / _float(o, 0x134), _float(o, 0x138)

    def place(times):
        share = np.clip(times / go, 0, 1) - np.clip((times - go - wait) / go, 0, 1)
        return _stays(o, first + share[:, None] * (last - first))
    return ambient.Moves(2 * (go + wait), place)


def piston(_room, o):
    """Class 5570 (level 30): falls by its height (0x18) in so many ticks (4), lies (0xC), rises (8) and waits (0x10); 0x14 is how far ahead it is."""
    fall, rise, low, high, ahead, height = _int(o, 4), _int(o, 8), _int(o, 0xC), _int(o, 0x10), _int(o, 0x14), _float(o, 0x18)
    lap = fall + rise + low + high

    def place(times):
        ticks = times * TICK
        rows = np.repeat(np.array([o['position']], np.float64), len(times), 0)
        rows[:, 2] += height * (eased((ticks - fall - low) / rise) - eased(ticks / fall))
        return _stays(o, rows)
    return ambient.Moves(lap / TICK, place, (ahead + fall + low + 32.5) % lap / TICK)      # measured: where the first of them is at the start


class Leap:
    """Class 5705 (levels 31 and 36, 0x348980 in 31): leaps up to its height (0x24) in so many ticks (0x38), then rests (0x3C); 0x34 is how
    far ahead it is. Where a cuboid is named (0x20) it leaps there and then again, from its start once more or back (0x28)."""

    def __init__(self, room, o):
        self.height, self.ahead, self.up, self.rest = _float(o, 0x24), _int(o, 0x34), _int(o, 0x38), _int(o, 0x3C)
        self.first = self.last = np.array(o['position'], np.float64)
        self.twice, self.back = _int(o, 0x20) >= 0, bool(_int(o, 0x28))
        if self.twice:
            self.last = np.array(spot(room, _int(o, 0x20)), np.float64)
        self.lap = (self.up + self.rest) * (2 if self.twice else 1)
        self.start = (self.ahead + STARTED) % self.lap

    def share(self, ticks):
        """(how much of a leap is over, whether it rests, whether it is the second leap)."""
        at = np.mod(ticks, self.lap)
        second = at >= self.up + self.rest
        at = at - second * (self.up + self.rest)
        return np.clip(at / self.up, 0, 1), at >= self.up, second

    def place(self, ticks):
        """(places, turns about the first axis)."""
        share, rests, second = self.share(ticks)
        ending = np.where(second & self.back, 0.0, 1.0)            # the share that stands for the end of the way
        along = np.where(second & self.back, 1 - share, share)
        rows = self.first + along[:, None] * (self.last - self.first)
        rows[:, 1] = np.where(second ^ rests, self.last[1], self.first[1])      # the code moves it across only between two leaps
        rows[:, 2] += 4 * self.height * along * (1 - along)
        if self.twice:
            rows = np.where((rests & second)[:, None], self.first, rows)
        last = ending + (1 - 2 * ending) / self.up                 # resting it keeps the turn of the leap's last tick
        return rows, math.pi / 4 * np.sin(3 * TURN * np.where(rests, last, along))


STARTED = 1     # the level's clock when the browser's begins


def leaper(room, o):
    leap = Leap(room, o)

    def place(times):
        rows, tilt = leap.place(times * TICK)
        turns = np.repeat(np.array([o['rotation']], np.float64), len(times), 0)
        turns[:, 0] = tilt
        return rows, turns, o['scale']
    gone = [(at / TICK,) * 2 for at in (leap.up + leap.rest, leap.lap)] if leap.twice and not leap.back else []
    return ambient.Moves(leap.lap / TICK, place, leap.start / TICK, gone)


# -- along paths ---------------------------------------------------------------------------------------------

def bird(room, o):
    """Class 1564 (levels 2 and 17): as in the games before, its path, lift and place on it 0x20 bytes further on."""
    index = _int(o, 0x70)
    if index < 0:
        return None
    points = room.path(index)
    closed = abs(np.linalg.norm(points[0, :3] - points[1, :3]) - np.linalg.norm(points[0, :3] - points[-1, :3])) < 0.1
    return ambient.along(points, 6, _float(o, 0x78), o['scale'], loop=closed, nod=0.5, lift=_float(o, 0x74))


CAR_SPEED, TOW = 10.0, 4.0        # units a second; units (0x1DE0F8 and 0x1DE0FC)


def car(room, o):
    """Class 7049 (level 23, 0x3A4ED0): drawn round its path by a point four units ahead that goes ten units a second; its settings say how far
    along the path that is at the start."""
    points = room.path(_int(o, 0))[:, :3]
    ends = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    lap = ends[-1] / CAR_SPEED * TICK
    ticks = np.arange(2 * math.ceil(lap) + 2)
    way = np.mod(_float(o, 4) + ticks * CAR_SPEED / TICK, ends[-1])
    ahead = np.stack([np.interp(way, ends, points[:, k]) for k in range(3)], -1)
    x, y, z = ahead[0] - (TOW, 0, 0)
    rows = []
    for to_x, to_y, to_z in ahead.tolist():
        dx, dy, dz = to_x - x, to_y - y, to_z - z
        keeps = 1 - TOW / max(math.sqrt(dx * dx + dy * dy + dz * dz), 1e-6)
        x, y, z = x + dx * keeps, y + dy * keeps, z + dz * keeps
        rows.append((x, y, z, 0.0, 0.0, math.atan2(dy, dx)))
    rows = np.array(rows)
    return ambient.along_ticks(rows[:, :3], rows[:, 3:], lap, 2 * lap, o['scale'])


# -- on the spot ----------------------------------------------------------------------------------------------

swings = later.swings


def trophy(_room, o):
    """A Titanium Bolt, or a trophy: as Going Commando's Platinum Bolt, but a trophy bobs less, about a height of its own (``Starts.places``)."""
    return ambient.bolt(o) if o['number'] == 1134 else ambient.bolt(o, lift=0.0, swing=0.25, pace=80.0)


def lying(nod, rate, lift):
    """What is to be picked up and stands on its side, above its place."""
    return lambda room, o: swings(turns=((ROLL, rate),), off=(0, 0, lift))(room, dict(o, rotation=(0.0, nod, o['rotation'][2])))


def turns_by_settings(_room, o):
    """Class 7034 (level 23): as many degrees a second as its settings say, from where they say."""
    return ambient.spins(o, math.radians(_float(o, 0)), 2, rotation=np.add(o['rotation'], (0, 0, math.radians(_float(o, 4)))))


def hand(_room, o):
    """Class 3741 (level 16), a hand of the clock: a sixtieth of a turn each second, in a jerk."""
    def place(times):
        turns = np.repeat(np.array([o['rotation']], np.float64), len(times), 0)
        whole = np.floor(times)
        turns[:, 0] += TURN / 60 * (whole + np.clip((times - whole) * TICK / 3, 0, 1))
        return np.repeat(np.array([o['position']], np.float64), len(times), 0), turns, o['scale']
    return ambient.Moves(60.0, place)


def glass(room, o):
    """Class 6971 (level 11): sways along its own upright axis by 0.03 units."""
    up = ambient._columns(dict(o, scale=1.0))[2, :3]

    def place(times):
        return _stays(o, np.array(o['position']) + np.outer(0.03 * np.sin(0.7853982 * times), up))
    return ambient.Moves(8.0, place)


SHIPS = later.SHIPS_3
PICKED = swings((UP, 0.25, 1.3962634, 0.0), turns=((YAW, 1.0471976),))
RULES = {
    **dict.fromkeys(SHIPS, later.ship), 1564: bird, 7049: car, **dict.fromkeys(BOLT_LIKE, trophy),
    **dict.fromkeys((5559, 5957, 6583, 6585, 6895, 6934), platform), 6336: shock_field, 6798: emitter, 7416: bridge, 5570: piston, 5705: leaper,
    # up and down
    5639: swings((UP, 0.05, 0.7853982, 0.0), off=(0, 0, 2.0)), 6342: swings((UP, 0.057, 0.7853982, 0.0)),
    5653: swings((UP, 0.025, 0.7853982, -2.3164), (ROLL, 0.025, 0.5235988, -0.7018), (NOD, 0.025, 1.0471976, 2.1259)),
    5745: swings((UP, 0.1, 3.0, 0.0), (ROLL, 0.025, 2.4, -math.pi / 2), (NOD, 0.025, 2.4, 0.0)),
    6598: swings((UP, 0.15, 3.4906585, math.pi)), 6834: swings((UP, 0.25, math.pi, math.pi)), 6956: swings((UP, 0.25, 2.6179939, math.pi)),
    7270: swings((UP, 0.3, 1.8849556, 0.0)), 7315: swings((UP, 0.75, 1.0471976, 0.0)), 7788: swings((UP, 0.2, 2.0943951, math.pi)), 6971: glass,
    4942: PICKED, 7972: PICKED,
    # round and round
    **dict.fromkeys((758, 803), swings(turns=((YAW, math.pi),))), 7375: swings(turns=((YAW, TURN),)), 6463: swings(turns=((YAW, 0.7539822),)),
    7034: turns_by_settings, 7065: swings(turns=((NOD, 0.2513274),)), 7878: swings(turns=((NOD, 2.4),)), 7879: swings(turns=((NOD, -2.4),)),
    5694: swings(turns=((ROLL, 3.8397244),)), **dict.fromkeys((6988, 7280), swings(turns=((YAW, 4.5378561),))),
    8011: lying(-math.pi / 2, 4.1887902, 1.0), 8057: lying(math.pi / 2, math.pi, 1.0), 8058: lying(math.pi / 2, 4.5378561, 0.5), 3741: hand,
}

__all__ = ['BOLT_LIKE', 'RULES', 'SHIPS']
