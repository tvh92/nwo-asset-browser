"""How the enemies and animals of Up Your Arsenal move while Ratchet is far away: the counterpart of ``roamers``, whose mover they use.

Read from the level programs of the USA disc (SCUS_973.53); each rule names its level and update function, and its numbers were compared with the
settings of the running objects. Nearly all of them do one of two things between rests: they stray about their place (``strays``) or go to and fro
on the path their settings name (``marches``). Which of them go by themselves is measured: the ``roams`` lines of ``data/rac3.starts``.

Where the game draws at random so does the rule, between the same limits but from a fixed seed. The game lets them run into walls and slide
along; here a place behind a wall is not chosen, and one that cannot go on turns home. As in ``roamers``, what comes round nearest to its start is closed into a repeat.
"""
from __future__ import annotations

import math
import struct

import numpy as np

from nwo.games.ps2 import later, walkers, weather
from nwo.games.ps2.ambient import TURN, approach, wrapped
from nwo.games.ps2.roamers import SPIN, SPIN2, STEP, STEP2, Mover, Roamer, _own, _path, _set, _yaw
from nwo.games.ps2.walkers import _free, around, begun, heading

FACES, NEAR = math.radians(20), 0.5     # what the mover of most of them starts with (level 5, 0x450B60's record)
CLOSE = 0.75                            # one that strays takes another place this near to the one it goes to


class Goer(Mover):
    """The mover of Up Your Arsenal (level 5, 0x44FAA0): Going Commando's. ``bob``: (units, radians a second) it rises and sinks by, and ``rock``
    (radians, two rates) it rocks by, as in ``later.swings``; ``banks``: it leans into its turns (level 2, 0x3A1AB8)."""
    LEAN, FULL, TAKES = math.radians(70), 0.1, 0.3

    def __init__(self, room, o, most, gain, turn, spin, faces=FACES, near=NEAR, rise=(0.5, 1.0), home=None, flies=False, trail=False, bob=None, rock=None, banks=False):
        super().__init__(room, o['position'], _yaw(o), gain * STEP2, most * STEP, turn * SPIN2, spin * SPIN, faces=faces, near=near, step=rise,
                         home=home, flies=flies, trail=trail)
        self.bob, self.rock, self.banks, self.roll, self.clock = bob, rock, banks, 0.0, 0
        self.starts = room.random(o).uniform(0, TURN, 3)

    def row(self):
        time, (bob, slow, fast) = self.clock * STEP, self.starts
        self.clock += 1
        lift, roll, nod = 0.0, self.roll, 0.0
        if self.bob:
            lift = self.bob[0] * math.sin(self.bob[1] * time + bob)
        if self.rock:
            size, one, two = self.rock
            roll, nod = (size * math.sin(one * time + slow) * part(two * time + fast) for part in (math.sin, math.cos))
        return self.x, self.y, self.z + lift, roll, nod, self.yaw

    def strides(self, goal):
        """A tick the way it faces, towards ``goal`` only as far as its speed goes."""
        self.step(goal, self.yaw - heading(goal[0] - self.x, goal[1] - self.y), turns=False)
        if self.banks:
            side = self.vy * math.cos(self.yaw) - self.vx * math.sin(self.yaw)
            self.roll += (self.LEAN * min(side / self.FULL, 1.0) - self.roll) * self.TAKES

    def left(self, goal):
        dz = goal[2] - self.z if self.flies else 0.0
        return math.sqrt((goal[0] - self.x) ** 2 + (goal[1] - self.y) ** 2 + dz * dz)


def rests(me, idles, over):
    """It plays one of ``idles`` to its last key frame, after the ticks its pose takes to go over to it. One may be (sequence, first tick, last tick)."""
    idle = idles[me.random.integers(len(idles))]
    slot, first, last = idle if isinstance(idle, tuple) else (idle, 0, walkers.plays_out(me.room, me.o['number'], idle))
    me.mover.stop()
    me.track.blend(slot, over, first, again=True)
    yield from me.waits(over + last - first)


def within(room, index):
    """Whether a place is in an area of the level (level 2, 0x42A3B0): in one of the paths or boxes it names, and not outside its ball. None without."""
    if index < 0:
        return None
    gameplay = room.gameplay
    at = struct.unpack_from('<i', gameplay, weather.AREAS)[0] + 4
    count, lists = struct.unpack_from('<2i', gameplay, at)
    if index >= count:
        return None
    row = at + 0x20 + index * 0x30
    x, y, _z, reach = struct.unpack_from('<4f', gameplay, row)
    many, first = struct.unpack_from('<h', gameplay, row + 0x10)[0], struct.unpack_from('<i', gameplay, row + 0x1C)[0]
    outlines = [room.path(number)[:, :2] for number in struct.unpack_from(f'<{many}i', gameplay, at + lists + first)]
    boxes = [(box[3], np.linalg.inv(box[:3])) for box in weather.area_boxes(gameplay, index)]

    def inside(spot):
        if math.hypot(spot[0] - x, spot[1] - y) > reach:
            return False
        return any(walkers._within(*spot[:2], outline) for outline in outlines) or \
            any((np.abs(((np.array(spot) - middle) @ turned)[:2]) <= 1).all() for middle, turned in boxes)
    return inside


# -- straying ------------------------------------------------------------------------------------------------------

def strays(walk, idles, goer, turn, first, again, lasts, over=10, area=None):
    """One that goes to a random place ``first`` units from its own, turns on to another, ``again`` units from it, whenever it is near, and after
    ``lasts`` ticks plays one of ``idles``. It goes the way it faces and turns by ``turn`` (a gain, a brake, a most; degrees a second squared and a
    second). ``area``: where its settings name the area it stays in: a place outside becomes its own. Without ``idles`` it never rests. One on scenery that the
    level's collision leaves out, such as a lift, stays where it is."""
    gain, brake, most = turn[0] * SPIN2, turn[1] * SPIN2, turn[2] * SPIN

    def rule(room, o):
        flies, reach = goer.get('flies', False), max(first[1], again[1])
        if not flies and walkers.Floor(room, 1.0, 2.0)(*o['position']) is None:
            return walkers.stands(o, idles[0])
        mover = Goer(room, o, home=None if flies else (*o['position'], reach + 2), **goer)
        me = Roamer(room, o, mover, walk)
        inside = within(room, _set(o, area)) if area is not None else None
        over_ground = me.home[2] + (0.0 if flies else 0.5)

        def place(limits):
            def drawn():
                dx, dy = around(me.random, *limits)
                spot = me.home[0] + dx, me.home[1] + dy, over_ground
                return spot if inside is None or inside(spot) else (*me.home[:2], over_ground)
            return _free(room, (*me.home[:2], over_ground), reach, drawn)

        def life():
            turning = 0.0
            while True:
                goal = place(first)
                for _tick in range(me.random.integers(lasts[0], lasts[1] + 1) if idles else 1 << 30):
                    mover.strides(goal)
                    to = heading(goal[0] - mover.x, goal[1] - mover.y)
                    mover.yaw, turning = approach(mover.yaw, turning, mover.yaw + wrapped(to - mover.yaw), gain, brake, most)
                    if math.hypot(goal[0] - mover.x, goal[1] - mover.y) < CLOSE:
                        goal = place(again)
                    elif mover.blocked:
                        goal = (*me.home[:2], over_ground)
                    yield
                yield from rests(me, idles, over)
                me.track.blend(walk, 10)
        return me.run(life(), 2700).repeat(low=1200, high=2600)
    return rule


# -- on a path -----------------------------------------------------------------------------------------------------

def marches(walk, idles, path, goer, over=10, back=10):
    """One that goes along a path (level 5, 0x451110) from the end that is nearer to it, and at the other plays one of ``idles``, or turns at once without any.
    It makes for a place a few units ahead on the line to the next point, so that it slows down at the ends only, and takes the point after it once it
    has come past one. ``over``: the ticks its pose goes over to the rest, or the least and the most, and ``back`` from it."""
    def rule(room, o):
        points = _path(room, o, path)
        mover = Goer(room, o, trail=not goer.get('flies'), **goer)
        me, last, ahead = Roamer(room, o, mover, walk, 0.0), len(points) - 1, mover.near * 10 + 1
        flat = 3 if mover.flies else 2

        def leg(node, end, way):
            while node != end:
                spot, before = points[node], points[node - way] if 0 <= node - way <= last else np.array([mover.x, mover.y, mover.z])
                line = (spot - before)[:flat]
                line = line / max(np.linalg.norm(line), 1e-9)
                past = float(line @ spot[:flat]) - mover.near
                share = min(mover.left(points[end]), ahead) / max(mover.left(spot), 1e-6)
                here = mover.x, mover.y, mover.z
                mover.step([a + (float(b) - a) * share for a, b in zip(here, spot)])
                if past <= float(line @ np.array([mover.x, mover.y, mover.z])[:flat]):
                    node += way
                yield
            while mover.left(points[end]) > mover.near:
                mover.step(points[end])
                yield
            yield

        def life():
            while True:
                from_first = mover.left(points[0]) < mover.left(points[last])
                yield from leg(*((0, last, 1) if from_first else (last, 0, -1)))
                me.mark()
                if idles:
                    yield from rests(me, idles, over if isinstance(over, int) else me.random.integers(*over))
                    me.track.blend(walk, back)
        me.run(life(), 14000, 4)
        if len(me.marks) < 4:
            raise ValueError('it does not get along its path')
        return begun(me.repeat(me.marks[1], me.marks[-1]), o['position'])
    return rule


def either(path, on_it, without):
    """``on_it`` for one whose settings name a path, ``without`` for the others."""
    return lambda room, o: (on_it if _set(o, path) >= 0 else without)(room, o)


# -- all of them ---------------------------------------------------------------------------------------------------

HOVERS = (later.UP, 0.3, math.pi, 0.0)                                        # level 13, 0x3ACE60


def many_eyed(room, o):
    """Class 6969 (level 13, 0x3AA178): goes to and fro on a path (0x384), or floats on its spot (sequences 0 and 24). The one that has a path to fly
    in on (0x380, level 16) stays at its start while nobody is near."""
    if room.starts.plays.get(o['index'], room.starts.idles.get(o['number'], (2,))[0]) != 2:
        return later.swings(HOVERS)(room, o)
    return marches(2, (), 0x384, dict(most=3.5, gain=28, turn=1440, spin=720, faces=math.radians(25), near=0.02))(room, o)


SOLDIER = dict(most=2.6, gain=16, near=0.1, rise=(0.4, 1.0))
AMOEBOID = dict(most=6, gain=28, turn=2880, spin=1440, rise=(0.65, 1.0))
SAUCER = dict(most=4, turn=1440, spin=720, flies=True, bob=(0.19, math.radians(150)), rock=(math.radians(9), math.radians(10), math.radians(50)))     # level 9, 0x3ACB88

ROAMS = {
    # level 5, 0x3BEE80; it counts two ticks at a time
    7132: strays(3, (1,), dict(most=2.5, gain=8, turn=1440, spin=720, rise=(1.0, 1.0)), (260, 260, 60), (4, 8), (2, 6), (150, 265)),
    # level 1, 0x34FC70
    5821: strays(3, (1, 2), dict(most=1.5, gain=5.5, turn=260, spin=360), (260, 260, 100), (2, 6), (2, 6), (300, 530), area=0x33C),
    # level 2, 0x347610
    5805: either(0xA54, marches(5, (1, 2), 0xA54, dict(SOLDIER, turn=1440, spin=1440)),
                 strays(5, (1, 2), dict(SOLDIER, turn=260, spin=360), (260, 260, 80), (2, 5), (2, 6), (300, 530), area=0xB00)),
    # level 8, 0x39DA40 and 0x399688
    6505: strays(0, (1,), dict(most=2, gain=8, turn=1440, spin=720, rise=(1.25, 1.5)), (720, 720, 360), (4, 8), (2, 6), (300, 530), area=0x254),
    6503: strays(0, (4,), dict(most=4, gain=16, turn=1440, spin=720, rise=(1.0, 1.25)), (720, 720, 360), (4, 8), (2, 6), (300, 530)),
    # level 4, 0x362A20 and 0x362AE0
    5861: marches(2, (1,), 0x300, dict(most=2, gain=6, turn=1440, spin=720, rise=(1.0, 2.0)), over=(4, 12)),
    # level 1, 0x39F150
    6306: either(0x2F8, marches(8, (2,), 0x2F8, AMOEBOID, over=15), strays(8, (2,), AMOEBOID, (600, 360, 360), (6, 9), (6, 9), (400, 530), over=15, area=0x2FC)),
    # level 5, 0x355090
    5669: marches(4, (), 0x390, dict(most=2.6, gain=30, turn=3000, spin=500, faces=math.radians(50), rise=(1.25, 2.1875))),
    # level 9, 0x3AAA70
    6317: either(0x300, marches(0, (1,), 0x300, dict(SAUCER, gain=6), over=15), strays(0, (1,), dict(SAUCER, gain=3), (360, 180, 100), (9, 11), (9, 11), (700, 830), over=15, area=0x304)),
    # level 6, 0x349B48
    5657: marches(6, ((1, 42, 122),), 0x950, dict(most=2, gain=8, turn=720, spin=720, rise=(0.5, 1.5)), over=4, back=12),
    6969: many_eyed,
    # level 2, 0x3A1BA8; its bobbing 0x3A3110
    6619: strays(1, (), dict(most=6, gain=16, turn=800, spin=1000, flies=True, bob=(0.1, math.radians(200)), banks=True), (800, 800, 1000), (1, 3), (1, 3), None, area=0x300),
}
RULES = {number: _own(rule) for number, rule in ROAMS.items()}

__all__ = ['RULES']
