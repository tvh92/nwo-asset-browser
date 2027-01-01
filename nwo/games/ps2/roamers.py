"""How the enemies and animals of Going Commando move while Ratchet is far away or unnoticed: they roam about their place, go to and fro on a
path, swim, flutter and fly. What they do once they notice him is left out.

Read as disassembly from the level programs of the USA disc (v2.00); each rule names its level and update function. Nearly all of them move with
the same few functions: a mover with its settings (``Mover``: MOVE, GOTO and their like), Ratchet & Clank's wandering (``wander``) and errands that
a class writes out itself. Numbers that were not found in the code but taken from the running levels say so. Which of a level's objects go by
themselves at all was measured too: the ``roams`` lines of ``data/rac2.starts``. The others of these classes wait for something.

As in ``walkers`` the steps are run 60 a second from a fixed seed and what comes round nearest to its start is closed into a repeat, which is the
browser's: in the game they go on at random. The game lets them run into walls and turn there; here a place behind a wall is not chosen.
"""
from __future__ import annotations

import math
import struct

import numpy as np

from nwo.games.ps2 import ambient, walkers
from nwo.games.ps2.ambient import TICK, TURN, approach, spring_turn, wrapped
from nwo.games.ps2.walkers import CHECK, Floor, Track, Walls, _free, _set, around, begun, heading, repeats

STEP, STEP2 = 1 / TICK, 1 / TICK ** 2
BOXES, BALLS, AREAS = 0x68, 0x6C, 0x98                        # the gameplay file's words that point to its boxes, its balls and its areas
SPIN, SPIN2 = math.pi / 180 * STEP, math.pi / 180 * STEP2     # degrees a second, and a second squared, in ticks


class Mover:
    """MOVE (level 4, 0x345758) and GOTO: it turns to where it goes with a gain and a most, and while it faces it within ``faces`` its velocity
    goes over to the most it may be there and still stop ``near`` it. The velocity, not the way it faces, is what carries it.
    ``trail``: it goes on over ground of any height, along its path."""

    def __init__(self, room, at, yaw, gain, most, turn, spin, brake=None, turn_brake=None, faces=math.pi / 6, near=0.2, step=(0.5, 0.5), home=None, flies=False, trail=False):
        self.x, self.y, self.z, self.yaw = (*(float(v) for v in at[:3]), float(yaw))
        self.gain, self.most, self.turn, self.spin = gain, most, turn, spin
        self.brake, self.turn_brake = brake or gain, turn_brake or turn
        self.faces, self.near, self.flies, self.trail, self.goal_z = faces, near, flies, trail, 0.0
        self.vx = self.vy = self.vz = self.vt = self.rise = 0.0
        self.tick, self.blocked, self.far = 0, False, 0.0
        self.floor, self.deep = None if flies else Floor(room, *step, home), Floor(room, 1.0, 10.0) if trail else None
        if not flies:
            ground = (self.deep or Floor(room, 1.0, 2.0))(self.x, self.y, self.z)
            self.z = self.z if ground is None else ground

    def row(self):
        return self.x, self.y, self.z, 0.0, 0.0, self.yaw

    def speed(self):
        return math.hypot(self.vx, self.vy)

    def step(self, goal, way=0.0, turns=True):
        """A tick towards ``goal``; ``way``: how far beside it. True once it is there."""
        dx, dy = goal[0] - self.x, goal[1] - self.y
        dz = goal[2] - self.z if self.flies else 0.0
        self.far = far = math.sqrt(dx * dx + dy * dy + dz * dz)
        if self.trail:
            self.goal_z = (goal[2] - self.z) / max(far, 1.0)
        angle = math.atan2(dy, dx) + way
        if turns and far > 1e-6:
            self.yaw, self.vt = approach(self.yaw, self.vt, self.yaw + wrapped(angle - self.yaw), self.turn, self.turn_brake, self.spin)
        arrived, wx, wy, wz = far <= self.near, 0.0, 0.0, 0.0
        if not arrived and (not turns or abs(wrapped(angle - self.yaw)) <= self.faces):
            speed = min(self.most, math.sqrt(2 * (far - self.near) * self.brake))
            flat = math.hypot(dx, dy) / far
            wx, wy, wz = math.cos(angle) * speed * flat, math.sin(angle) * speed * flat, dz / far * speed
        self._go(wx, wy, wz)
        return arrived

    def rest(self):
        """A tick on the spot: it brakes."""
        self._go(0.0, 0.0, 0.0)

    def stop(self):
        self.vx = self.vy = self.vz = self.vt = 0.0

    def _go(self, wx, wy, wz):
        ex, ey, ez = wx - self.vx, wy - self.vy, wz - self.vz
        size = math.sqrt(ex * ex + ey * ey + ez * ez)
        if size > 0:
            most = self.gain if wx * self.vx + wy * self.vy + wz * self.vz > 0 or not (self.vx or self.vy or self.vz) else self.brake
            share = min(1.0, most / size)
            self.vx, self.vy, self.vz = self.vx + ex * share, self.vy + ey * share, self.vz + ez * share
        if self.floor is not None:
            speed = math.hypot(self.vx, self.vy)
            if self.tick % CHECK == 0 and speed > 0:
                ahead = max(speed * CHECK, 0.1) / speed
                ground = self.floor(self.x + self.vx * ahead, self.y + self.vy * ahead, self.z)
                if ground is None and self.trail:       # the path's own height, where the ground is more than a step away
                    ground = self.deep(self.x + self.vx * ahead, self.y + self.vy * ahead, self.z)
                    ground = self.z + (self.goal_z * speed * CHECK if ground is None else max(-0.6, min(0.6, ground - self.z)))
                self.blocked, self.rise = ground is None, 0.0 if ground is None else (ground - self.z) / CHECK
            self.tick += 1
            if self.blocked:
                self.vx = self.vy = 0.0
                return
            self.vz = self.rise if speed else 0.0
        self.x, self.y, self.z = self.x + self.vx, self.y + self.vy, self.z + self.vz


class Roamer:
    """One of them: what moves it, what it plays and its random numbers. What it does is a generator that takes one step of both a tick."""

    def __init__(self, room, o, mover, slot, at=None):
        self.room, self.o, self.mover, self.random = room, o, mover, room.random(o)
        self.home, self.rows, self.marks = (mover.x, mover.y, mover.z), [], []
        length = walkers.lasts(room, o['number'], slot)
        self.track = Track(room, o['number'], slot, self.random.uniform(0, length) if at is None else at)

    def run(self, life, ticks, ends=0):
        """``ticks`` of it, or until it has marked ``ends`` places in its life."""
        for _step in life:
            self.rows.append(self.mover.row())
            self.track.step()
            if len(self.rows) >= ticks or ends and len(self.marks) >= ends:
                break
        return self

    def any(self, *slots):
        return int(slots[self.random.integers(len(slots))])

    def mark(self):
        self.marks.append(len(self.rows))

    def waits(self, ticks):
        for _tick in range(int(ticks)):
            self.mover.rest()
            yield

    def round(self, least=0):
        """Until what it plays has come round."""
        tick = 0
        while not (self.track.wrapped and tick >= max(least, 1)):
            self.mover.rest()
            yield
            tick += 1

    def repeat(self, first=0, last=None, low=900, high=1600):
        ground = None if self.mover.floor is None else (self.mover.floor, 0.0)
        return repeats(self.rows, self.track, self.o['scale'], first, last, low, high, ground, walks=True)


def _yaw(o):
    return float(o['rotation'][2])


# -- errands: it waits, goes somewhere near its place, waits ----------------------------------------------------

def errands(gain, most, turn, spin, idles, wait, walk, reach, ends, over=(20, 10), brake=None, near=0.5, faces=math.pi / 6, pace=None, area=None, first=None, ticks=1700):
    """``idles``: which it plays while it waits; one that is not the last plays a round and goes over to that (``None`` in ``wait``: a round of it).
    ``reach``: how far from its place it goes; ``ends``: (the ticks a walk lasts at least, at most); ``over``: the ticks a pose goes over to the
    walk and back; ``pace``: (the speed the walk was made for, the most it is hurried or slowed); ``area``: where its settings name the path it
    stays within."""
    def rule(room, o):
        outline = room.path(_set(o, area)) if area is not None and _set(o, area) >= 0 else None
        mover = Mover(room, o['position'], _yaw(o), gain, most, turn, spin, brake, near=near, faces=faces, home=(*o['position'], reach[1] + 1))
        me = Roamer(room, o, mover, idles[-1])

        def place():
            for _try in range(20):
                dx, dy = around(me.random, *reach)
                spot = me.home[0] + dx, me.home[1] + dy, me.home[2] + 0.5
                if outline is None or walkers._within(*spot[:2], outline):
                    return spot
            return *me.home[:2], me.home[2] + 0.5

        def life():
            if first:
                yield from me.waits(me.random.integers(*first))
            while True:
                goal = _free(room, (*me.home[:2], me.home[2] + 0.5), reach[1], place)
                me.track.blend(walk, over[0])
                for tick in range(ends[1]):
                    arrived = mover.step(goal)
                    if pace:
                        me.track.pace = min(max(mover.speed() / pace[0], 1 / pace[1]), pace[1])
                    yield
                    if arrived and tick >= ends[0]:
                        break
                me.track.pace = 1.0
                mover.stop()
                me.track.blend(me.any(*idles), over[1])
                if wait is None:
                    yield from me.round()
                    continue
                for _tick in range(me.random.integers(wait[0], wait[1] + 1)):
                    yield
                    if len(idles) > 2 and me.track.slot != idles[-1] and me.track.wrapped:
                        me.track.blend(idles[-1], over[0])
                if len(idles) > 2 and me.track.slot != idles[-1]:
                    yield from me.round()
                    me.track.blend(idles[-1], over[0])
        return me.run(life(), ticks).repeat()
    return rule


# -- wandering ---------------------------------------------------------------------------------------------------

def wander(me, speed, turn, radius, limits=(60, 150)):
    """WANDER (level 4, 0x3459C0) and its likeness on the mover (level 1, 0x319858): a function for a tick of it. It turns 45 to 150 degrees to a
    side every ``limits`` ticks, and home when it is ``radius`` from it or cannot go on. ``speed``: gives the units a tick it wants to go."""
    mover, random, (hx, hy, _z) = me.mover, me.random, me.home
    target, left = mover.yaw, 0

    def step():
        nonlocal target, left
        if left <= 0:
            target += random.choice((-1, 1)) * random.uniform(math.pi / 4, 5 * math.pi / 6)
            left = random.integers(limits[0], limits[1] + 1)
        else:
            mover.yaw += max(-turn, min(turn, wrapped(target - mover.yaw)))
            left -= 1
        wanted = speed()
        mover._go(math.cos(mover.yaw) * wanted, math.sin(mover.yaw) * wanted, 0.0)
        if mover.blocked or math.hypot(mover.x - hx, mover.y - hy) > radius:
            target, left = heading(hx - mover.x, hy - mover.y), random.integers(30, 91)
    return step


def wanders(walk, idles, most, turn, radius, waits, over=12, first=None, gain=None, stops=20, pause=None, pace=1.0, rise=0.35, again=None, ticks=1700):
    """One that wanders for ``waits`` ticks, stands for a round of one of ``idles`` (or for ``pause`` ticks), and so on. ``gain``: what its speed
    goes up and down by a tick, down from ``stops`` ticks before the end; ``again``: what it wanders at after a turn."""
    def rule(room, o):
        slots = walk(o) if callable(walk) else walk
        mover = Mover(room, o['position'], _yaw(o), gain, most, turn, turn, step=(rise, 0.25), home=(*o['position'], radius + 2))
        me = Roamer(room, o, mover, slots, 0.0)
        now = 0.0

        def life():
            nonlocal now
            left = me.random.integers(*(first or waits))
            step = wander(me, lambda: now, turn, radius)
            me.track.pace = pace
            while True:
                for tick in range(left, 0, -1):
                    now = walkers.toward(now, most if tick > stops else 0.0, gain)
                    step()
                    yield
                now = 0.0
                mover.stop()
                me.track.blend(me.any(*idles), over, again=idles == (slots,))
                yield from (me.round() if pause is None else me.waits(pause))
                left = me.random.integers(waits[0], waits[1] + 1)
                me.track.blend(slots, over, pace=pace)
        return me.run(life(), ticks).repeat()
    return rule


STRIDERS = 309, 336, 337


def armoured(room, o):
    """Class 2466 (level 1, 0x3B6C80): wanders and waits for three seconds and a round; in the running level an odd number
    gives another walk (``STRIDERS``, measured). Those that lie under the
    ground at first go on there with one sequence and wait for a round of it. (Which those are: what they play in ``data/rac2.starts``.)"""
    if o['index'] not in room.starts.plays:
        return wanders(4, (4,), 3 * STEP, 120 * SPIN, 5.0, (120, 400), 0, (0, 121), 6 * STEP2)(room, o)
    return wanders(8 if o['index'] in STRIDERS else 19, (0, 1), 3 * STEP, 120 * SPIN, 5.0, (120, 400), 30, (0, 121), 6 * STEP2, pause=180)(room, o)


def patient(room, o):
    """Classes 3776 and 3809 (level 18, 0x42A3F8 and 0x429FD8): four seconds of wandering, three of standing; one with a path goes along it and back,
    and stops as ``paces`` has it with ``rests``."""
    most, gain, spin, turn = (_set(o, at, 'f') for at in (0x3C0, 0x3C4, 0x3D0, 0x3D4))
    if _set(o, 0x36C) >= 0:
        return paces(2, (0, 1), 0x36C, most * STEP, gain * STEP2, turn * SPIN2, spin * SPIN, over=10, near=0.5, rests=900)(room, o)
    mover = Mover(room, o['position'], _yaw(o), gain * STEP2, most * STEP, turn * SPIN2, spin * SPIN, home=(*o['position'], 6))
    me = Roamer(room, o, mover, 2)

    def life():
        step = wander(me, lambda: most * STEP, 0.05, 3.0)
        while True:
            for _tick in range(240):
                step()
                yield
            me.track.blend(me.any(0, 1), 10)
            yield from me.waits(180)
            me.track.blend(2, 10)
    return me.run(life(), 1700).repeat()


# -- on a path ---------------------------------------------------------------------------------------------------

def _path(room, o, at):
    index = _set(o, at)
    points = room.path(index)[:, :3] if index >= 0 else None
    if points is None or len(points) < 2:
        raise ValueError('it has no path')
    return points


def paces(walk, idles, path, most, gain, turn, spin, over=10, near=0.5, first=None, about=None, starts=True, rests=0, rise=(0.6, 0.6), flies=False):
    """One that goes along a path to its end, waits for a round of one of ``idles``, or not at all without any, and goes back. ``about``: (the sequence of a turn, its gain, turn
    and spin): after the wait it turns about with that, already on its way. ``rests``: it stops only at the first end it comes to after so many
    ticks: the running ones stood for a round when the level started and then went to and fro without a stop for the twenty seconds measured."""
    def rule(room, o):
        points = _path(room, o, path)
        mover = Mover(room, points[0] if starts else o['position'], _yaw(o), gain, most, turn, spin, near=near, step=rise, trail=not flies, flies=flies)
        if starts:
            mover.yaw = heading(*(points[1] - points[0])[:2])
        me, last = Roamer(room, o, mover, walk, 0.0), len(points) - 1
        node = 0 if starts else int(np.linalg.norm(points - me.home, axis=1).argmin())

        def life():
            nonlocal node
            way, rested, side = 1 if node < last else -1, -rests, 0
            while True:
                while True:
                    arrived = mover.step(points[node])
                    yield
                    if arrived:
                        if not 0 <= node + way <= last:
                            break
                        node += way
                way = -way
                node += way
                if rests and (len(me.rows) - rested < rests or way == -side):
                    continue
                rested, side = len(me.rows), way
                me.mark()
                if not idles:
                    continue
                me.track.blend(me.any(*idles), over)
                yield from me.round()
                if about:
                    slot, *pace = about
                    kept = mover.gain, mover.turn, mover.turn_brake, mover.brake, mover.spin
                    mover.gain, mover.turn, mover.spin = pace
                    mover.brake, mover.turn_brake = mover.gain, mover.turn
                    me.track.blend(slot, 7)
                    while not me.track.wrapped:
                        if mover.step(points[node]) and 0 <= node + way <= last:
                            node += way
                        yield
                    mover.gain, mover.turn, mover.turn_brake, mover.brake, mover.spin = kept
                me.track.blend(walk, 0 if about else over)
        ends = 3 if rests else 4
        me.run(life(), 14000, ends)
        if len(me.marks) < ends:
            raise ValueError('it does not get along its path')
        return begun(me.repeat(me.marks[1], me.marks[-1]), o['position'])
    return rule


def rounds(slot, path, most, gain, turn, spin, near, weave=(0, 0), brake=None):
    """One that goes round a path without a stop, some degrees beside the straight way to each point. The game draws those for each; here the ones
    on a path share four."""
    def rule(room, o):
        if _set(o, path) < 0:
            return None
        points = _path(room, o, path)
        ways = [side * (weave[0] + (weave[1] - weave[0]) * share) for side in (-1, 1) for share in (0.25, 0.75)] if weave[1] else [0.0]
        way = ways[int(room.random(o).integers(len(ways)))]
        key = 'rounds', _set(o, path), o['number'], way
        if key not in room.kept:
            room.kept[key] = lap(room, o, points, way)
        first = room.kept[key]
        found = walkers.Walks(first.seconds, first.place)
        found.plays, found.span = first.plays, first.span
        return begun(found, o['position'])

    def lap(room, o, points, way):
        mover = Mover(room, points[0], heading(*(points[1] - points[0])[:2]), gain, most, turn, spin, brake, near=min(near, 0.5), step=(0.6, 0.6), trail=True)
        me, node = Roamer(room, o, mover, slot, 0.0), 1

        def life():
            nonlocal node
            while True:
                mover.step(points[node], math.radians(way))
                yield
                if mover.far < near:
                    node = (node + 1) % len(points)
                    if node == 1:
                        me.mark()
        me.run(life(), 20000, 2)
        if len(me.marks) < 2:
            raise ValueError('it does not get round its path')
        return me.repeat(me.marks[0], me.marks[1])
    return rule


SOLDIER = dict(most=4 * STEP, gain=8 * STEP2, turn=240 * SPIN2, spin=360 * SPIN, near=0.5)
ABOUT = 480 * STEP2, 2000 * SPIN2, 2400 * SPIN     # how it turns about: units and degrees a second squared, degrees a second


def carried(link, slots, rule):
    """One that is carried by another (its settings name it at ``link``) and plays what goes with that: ``slots`` {the other's: its own}."""
    def made(room, o):
        bearer = _set(o, link)
        if bearer < 0:
            return rule(room, o) if rule else None
        other = room.movement(bearer)
        if not isinstance(other, walkers.Walks) or isinstance(other.plays, tuple):
            return None
        found = walkers.Walks(other.seconds, other.place, other.start)
        first, last = math.floor(other.span[0]), math.ceil(other.span[1])
        track, rows = Track(room, o['number'], slots[other.plays[first][0]], 0.0), []
        for slot, at, from_, _share in other.plays[first:last + 1]:
            track.blend(slots[slot], 10 if from_ >= 0 else 0)
            track.step()
            rows.append(track.rows[-1])
        found.plays, found.span = rows, (0, last - first)
        return found
    return made


def guard(room, o):
    """The Megacorp Trooper's legs, class 3343 (level 9, 0x3F8398 and 0x3F90E0), and class 3889 (level 12, 0x416310), which has the same code: along
    the first path of its settings at two units a second, and back.
    The code steers for a point a little ahead on the path; here it is the next point."""
    points = _path(room, o, 0x2B4)
    if np.linalg.norm(points[0] - points[-1]) < 0.5:
        return rounds(12, 0x2B4, 2 * STEP, 10 * STEP2, 1440 * SPIN2, 720 * SPIN, 0.5)(room, o)
    return paces(12, (0, 1), 0x2B4, 2 * STEP, 10 * STEP2, 1440 * SPIN2, 720 * SPIN, over=15, near=0.4, rests=900)(room, o)


def strolls(room, o):
    """Class 3007 (level 12, 0x3E3838): from one point of its path to the next, five seconds of rest at each. It keeps its height. How fast it
    speeds up and slows down (three units a second squared) is measured."""
    points = _path(room, o, 0x158)
    mover = Mover(room, o['position'], _yaw(o), 3 * STEP2, 32 * STEP, 0.00174533, 0.20944, flies=True, near=0.2, faces=0.05)
    me = Roamer(room, o, mover, 0, 0.0)

    def life():
        node = 0
        while True:
            if node == 0:
                me.mark()
            me.track.blend(0, 20)
            yield from me.waits(150)
            node = (node + 1) % len(points)
            me.track.blend(1, 20)
            while not mover.step((*points[node, :2], mover.z)):
                yield
            mover.stop()
    me.run(life(), 20000, 3)
    return me.repeat(me.marks[1], me.marks[2])


def roves(room, o):
    """Class 4457 (level 12, 0x4257D8): to one of the points of its path that it can see, three seconds or more of rest, another."""
    points = _path(room, o, 0x298)
    mover = Mover(room, o['position'], _yaw(o), 4 * STEP2, 4 * STEP, 180 * SPIN2, 360 * SPIN, near=0.05, step=(1.0, 1.0))
    me = Roamer(room, o, mover, 0)
    centre = points.mean(0) + (0, 0, 0.5)
    walls = Walls(room, centre, float(np.linalg.norm(points - centre, axis=1).max()) + 1)

    def life():
        node = int(np.linalg.norm(points - o['position'], axis=1).argmin())
        while True:
            me.track.blend(me.any(0, 1), 10)
            yield from me.waits(180)
            seen = [i for i in range(len(points)) if i != node and walls.clear(points[node] + (0, 0, 1), points[i] + (0, 0, 1))]
            node = me.any(*seen) if seen else node
            me.track.blend(4, 10)
            for _tick in range(900):
                if mover.step(points[node]):
                    break
                yield
            mover.stop()
    return me.run(life(), 4500).repeat(high=3600)


SPOTS = (558.67, 396.90), (559.02, 405.33), (562.38, 408.13), (565.80, 394.59), (558.37, 404.37)


def pioneer(room, o):
    """Class 2492 (level 2, 0x3CBA00): from place to place without a rest. The game takes them from its map of where one can walk, which is not
    read here: these are the five it went to in the running level."""
    mover = Mover(room, o['position'], _yaw(o), 4 * STEP2, 4 * STEP, 180 * SPIN2, 360 * SPIN, near=0.2, step=(1.0, 1.0))
    me = Roamer(room, o, mover, 4, 0.0)

    def life():
        while True:
            for k, spot in enumerate(SPOTS):
                if k == 0:
                    me.mark()
                while not mover.step(spot):
                    if mover.blocked:
                        break
                    yield
                yield
    me.run(life(), 9000, 3)
    if len(me.marks) < 3:
        raise ValueError('it does not get round')
    return me.repeat(me.marks[1], me.marks[2])


def runner(room, o):
    """Class 3828 (level 18, 0x3F9510): along its path at 7.5 units a second; every three seconds it stops one time in four and plays a round of two
    sequences."""
    points = _path(room, o, 0x714)
    mover = Mover(room, o['position'], _yaw(o), 15 * STEP2, 7.5 * STEP, 1440 * SPIN2, 720 * SPIN, near=0.5, trail=True)
    me = Roamer(room, o, mover, 6)
    node = int(np.linalg.norm(points - o['position'], axis=1).argmin())

    def life():
        nonlocal node
        while True:
            me.track.blend(me.any(6, 7), 10)
            tick = 0
            while tick % 180 or not tick or me.random.integers(4):
                mover.step(points[node])
                if mover.far < 4:
                    node = (node + 1) % len(points)
                tick += 1
                yield
            for slots in ((4, 5), (2, 3)):
                me.track.blend(me.any(*slots), 10)
                yield from me.round()
    return me.run(life(), 7200).repeat(low=1800, high=6500)


def glider(room, o):
    """Class 2375 (levels 6, 9 and 12; level 6, 0x404C60): three units a second the way it faces, a unit below its path, to one random point after
    another; a new one within three units of it or after ten seconds."""
    points, random, (x, y, _z) = _path(room, o, 0x50), room.random(o), o['position']
    z, yaw, turning, rows = float(points[0, 2]) - 1, _yaw(o), 0.0, []
    node, left, track = int(random.integers(len(points))), 600, Track(room, o['number'], 1)
    for _tick in range(4000):
        rows.append((x, y, z, 0.0, 0.0, yaw))
        track.step()
        to = heading(points[node, 0] - x, points[node, 1] - y)
        yaw, turning = approach(yaw, turning, yaw + wrapped(to - yaw), 0.000872665, 0.000872665, 0.0523599)
        x, y, left = x + math.cos(yaw) * 0.05, y + math.sin(yaw) * 0.05, left - 1
        if math.hypot(points[node, 0] - x, points[node, 1] - y) < 3 or left <= 0:
            node, left = (node + int(random.integers(len(points)))) % len(points), 600
    return repeats(rows, track, o['scale'], high=3600)


def spinner(room, o):
    """Class 4093 (level 3, 0x41F9B0): goes round its path at up to four units a second and spins at 225 degrees a second."""
    points = _path(room, o, 0x280)
    mover = Mover(room, points[0], _yaw(o), 4 * STEP2, 4 * STEP, 1.0, 1.0, near=0.05, trail=True)
    rows, marks, node = [], [], 1
    for _tick in range(9000):
        rows.append(mover.row())
        if mover.step(points[node], turns=False):
            node = (node + 1) % len(points)
            if node == 1:
                marks.append(len(rows))
                if len(marks) == 2:
                    break
    if len(marks) < 2:
        raise ValueError('it does not get round its path')
    rows = np.array(rows[marks[0]:marks[1] + 1])
    rows[-1] = rows[0]
    seconds = (len(rows) - 1) / TICK
    rows[:, 5] = _yaw(o) + np.arange(len(rows)) / (len(rows) - 1) * max(1, round(225 * seconds / 360)) * TURN
    return walkers.whole(rows, None, o['scale'])


def shuttle(room, o):
    """Class 2591 (level 11, 0x3D7778): to and fro between the first and the last point of its path, speeding up for half the time its settings give
    and slowing down for the other half, with the wait they give."""
    points, (travel, wait) = _path(room, o, 0), (_set(o, at, 'f') for at in (4, 8))
    ends = np.concatenate([[0.0], np.arange(1, len(points)) / (len(points) - 1)])
    travel, wait = math.ceil(travel * 60) / TICK, int(wait * 60) / TICK

    def place(times):
        def eased(x):
            x = np.clip(x, 0, 1)
            return np.where(x < 0.5, 2 * x * x, 1 - 2 * (1 - x) ** 2)
        along = eased((times - wait) / travel) - eased((times - 2 * wait - travel) / travel)
        rows = np.stack([np.interp(along, ends, points[:, k]) for k in range(3)], -1)
        return rows, np.repeat(np.array([o['rotation']], np.float64), len(times), 0), o['scale']
    return ambient.Moves(2 * (wait + travel), place)


# -- slow, swimming and fluttering ---------------------------------------------------------------------------------

def creeper(room, o):
    """Class 3709 (level 12, 0x407B18): a quarter of a unit a second, straying to the sides, for 400 to 600 ticks; else it stands and plays one of
    three sequences after another, or a fourth."""
    mover = Mover(room, o['position'], _yaw(o), 1.0, 0.25 * STEP, 1.0, 1.0, step=(0.7, 0.25), home=(*o['position'], 5))
    me = Roamer(room, o, mover, 0)

    def life():
        speed = 0.0
        while True:
            for _tick in range(me.random.integers(120, 601)):
                if me.track.wrapped:
                    me.track.blend(int(me.random.choice((0, 4, 1), p=(0.2, 0.3, 0.5))), 10)
                yield
            if me.random.integers(2):
                me.track.blend(2, 10, pace=0.75)
                for _tick in range(me.random.integers(400, 601)):
                    target = mover.yaw + math.radians(me.random.uniform(-30, 30))
                    if mover.blocked:
                        target = mover.yaw + math.radians(me.random.uniform(20, 135))
                    speed, mover.yaw = spring_turn(speed, mover.yaw, target, 0.000145444, 0.000436332, 0.01309)
                    mover._go(math.cos(mover.yaw) * mover.most, math.sin(mover.yaw) * mover.most, 0.0)
                    yield
                mover.stop()
            else:
                me.track.blend(3, 10)
                yield from me.waits(me.random.integers(180, 361))
            me.track.blend(me.any(0, 1), 10)
    return me.run(life(), 4200).repeat(low=1800, high=3900)


TIDE, EBB = 5.0, 720     # the water rises and sinks (class 4054): five units about its middle in twelve seconds, as measured


def swimmer(room, o):
    """Class 4070 (level 6, 0x45BBC8): swims halfway between the bottom and the surface, three to seven units a second, five to eight seconds any way
    it can, then back to the box its settings name, where it rests for one to three."""
    outline, middle = _path(room, o, 0x100), room.box(_set(o, 0x104), BOXES)[0]
    (x, y, z), yaw = o['position'], _yaw(o)
    top = float(room.objects[_set(o, 0x108)]['position'][2]) + TIDE
    centre, inside = middle[3, :3], np.linalg.inv(middle)
    random, side = room.random(o), math.radians(random_side(room, o) * 20)
    floor, walls = Floor(room, 0.0, 40.0), Walls(room, centre, float(np.linalg.norm(outline[:, :2] - centre[:2], axis=1).max()) + 8)
    track, rows, v, turning, heads, left, resting = Track(room, 4070, 0), [], 0.0, 0.0, yaw, int(random.integers(0, 120)), True
    ground = floor(x, y, top)
    level = deep = ((z if ground is None else ground) + top) / 2
    z = level + TIDE / 2           # from the first tick on: the level places it on the bottom

    def free(angle):
        spot = x + math.cos(angle) * 5.2, y + math.sin(angle) * 5.2, z
        return walkers._within(*spot[:2], outline) and walls.clear((x, y, z), spot)
    for tick in range(5400):
        rows.append((x, y, z, 0.0, 0.0, yaw))
        track.step()
        if tick % 8 == 0:
            ground = floor(x, y, top)
            deep = deep if ground is None else (ground + top) / 2
        level += max(-1.5 * STEP, min(1.5 * STEP, deep - level))
        z = level + TIDE / 2 * math.cos(tick / EBB * TURN)
        left = max(0, left - 1)
        if resting:
            v *= 0.95
            if not left:
                resting, left, heads = False, int(random.integers(300, 500)), random.uniform(-math.pi, math.pi)
                track.blend(1, 10)
        else:
            turning, yaw = spring_turn(turning, yaw, heads, 0.000484814, 0.00126052, 0.0290888)
            if left and tick % CHECK == 0 and not free(yaw):
                heads = next((angle for angle in (yaw + side * k for k in range(1, 19)) if free(angle)), heading(centre[0] - x, centre[1] - y))
            elif not left:
                heads = heading(centre[0] - x, centre[1] - y)
                if (np.abs((np.array([x, y, centre[2], 1.0]) @ inside)[:2]) < 1).all():
                    resting, left = True, int(random.integers(60, 180))
                    track.blend(0, 10)
            off = abs(wrapped(heads - yaw))
            v = min(0.116667, max(0.05, v + (0.00166667 if off < math.radians(12) else -0.00111111 if off > math.pi / 6 else 0.0)))
        x, y = x + math.cos(yaw) * v, y + math.sin(yaw) * v
    whole = min((k * EBB for k in (3, 4, 5, 6)), key=lambda ticks: math.dist(rows[ticks][:2], rows[0][:2]))
    return repeats(rows, track, o['scale'], low=whole, high=whole + 1)


def random_side(room, o):
    return -1 if room.random(dict(o, index=o['index'] + 7919)).integers(2) else 1


REACH_4095 = 30     # units, in the middle of the 21 to 42 that those of 4095 have in the running level


def _nearest(spot, points):
    """The place on a ring of points that is nearest to one."""
    a = points[:, :2]
    way = np.roll(a, -1, 0) - a
    share = np.clip(((spot - a) * way).sum(1) / np.maximum((way * way).sum(1), 1e-9), 0, 1)
    found = a + way * share[:, None]
    return tuple(found[np.linalg.norm(found - spot, axis=1).argmin()].tolist())


def flutter(area, bounds, slot=3, reach=None, most=8.0, gain=30.0, spin=120.0):
    """Classes 2633 (level 1, 0x3BFE10 and 0x3BF460) and 4095 (level 8, 0x424F78 and 0x424618): to one place after another about their
    own, never at rest: a new one every half to one and a half seconds, as far away as the area that their settings name at ``area`` reaches, and two units
    (``None``: as measured). One outside the path they name at ``bounds`` becomes the point of that path that is nearest to their place. They speed up to four to nine units a second, another speed every one to two
    seconds, and turn by at most 120 degrees a second, so that they mostly sweep past. The game also lifts them a little over what is below and lets them push each other aside; here
    they keep their height."""
    def rule(room, o):
        random, (hx, hy, z), far = room.random(o), o['position'], reach or REACH_4095
        if area is not None and _set(o, area) >= 0:
            start = struct.unpack_from('<i', room.gameplay, AREAS)[0] + _set(o, area) * 48
            far = int(struct.unpack_from('<f', room.gameplay, start + 0x30)[0] + 2)
        outline = room.path(_set(o, bounds)) if bounds is not None and _set(o, bounds) >= 0 else None
        edge = _nearest((hx, hy), outline) if outline is not None else None
        walls = Walls(room, (hx, hy, z), min(far * 1.5, 30) + 4)
        x, y, yaw, v, turning, left, goal, rows, top, lasts = hx, hy, _yaw(o), 0.0, 0.0, 0, (hx, hy), [], most * STEP, 0
        track = Track(room, o['number'], slot, random.uniform(0, walkers.lasts(room, o['number'], slot)))
        for tick in range(3600):
            rows.append((x, y, z, 0.0, 0.0, yaw))
            track.step()
            if left <= 0:
                goal, left = (hx + math.cos(random.uniform(-math.pi, math.pi)) * far, hy + math.sin(random.uniform(-math.pi, math.pi)) * far), random.integers(30, 91)
                if outline is not None and not walkers._within(*goal, outline):
                    goal = edge
            if lasts <= 0:
                top, lasts = most * STEP * random.uniform(0.5, 1.1), random.integers(60, 111)
            left, lasts = left - 1, lasts - 1
            to = heading(goal[0] - x, goal[1] - y)
            v = min(top, v + gain * STEP2 * min(1.0, math.hypot(goal[0] - x, goal[1] - y)))
            turning, yaw = spring_turn(turning, yaw, to, spin * 4.84814e-06, 3 * spin * 4.84814e-06, spin * SPIN)
            ax, ay = math.cos(yaw), math.sin(yaw)
            if tick % CHECK == 0 and not walls.clear((x, y, z), (x + ax * (v * CHECK + 0.8), y + ay * (v * CHECK + 0.8), z)):
                v, goal, left = 0.0, (hx, hy), 30
                yaw += max(-0.35, min(0.35, wrapped(heading(hx - x, hy - y) - yaw)))
                continue
            x, y = x + ax * v, y + ay * v
        return repeats(rows, track, o['scale'], high=3300)
    return rule


def ambler(room, o):
    """Class 2502 (level 8, 0x3DB3C0, 0x3DA100 and 0x3DA490): goes up to eight units to somewhere within the path its settings name, two units a
    second, for three to six seconds, and stands for one or so."""
    index = _set(o, 0x428)
    outline = room.path(index) if index >= 0 else None
    mover = Mover(room, o['position'], _yaw(o), 8 * STEP2, 2 * STEP, 120 * SPIN2, 90 * SPIN, near=0.1, home=(*o['position'], 9))
    me = Roamer(room, o, mover, 9)

    def life():
        while True:
            one = mover.x, mover.y, mover.z + 0.5

            def place():
                a, b = me.random.uniform(-math.pi, math.pi, 2)
                spot = mover.x + math.cos(a) * 8, mover.y + math.sin(b) * 8, mover.z + 0.5
                return spot if outline is None or walkers._within(*spot[:2], outline) else (*me.home[:2], me.home[2] + 0.5)
            goal = _free(room, one, 9.0, place)
            me.track.blend(9, 10)
            for _tick in range(me.random.integers(180, 361)):
                there = mover.step(goal)
                me.track.pace = min(1.5, mover.speed() * 30 + 0.01)
                yield
                if there:
                    break
            me.track.pace = 1.0
            me.track.blend(me.any(0, 1), 10)
            yield from me.waits(me.random.integers(30, 91))
            yield from me.round()
    return me.run(life(), 1700).repeat()


# -- the ships of level 25 -----------------------------------------------------------------------------------------

MOST, NUDGE, SHOVE, BANKS = 0.416667, 0.02, 0.1, 1.41372     # units a tick and a tick squared; radians


def spaceship(room, o):
    """Classes 2391 and 2428 (level 25, 0x377278, 0x377A58, 0x377820 and 0x3783A0): each starts anywhere in the level's ball of space and flies to one
    random place in it after another, a new one within a unit of it or after five seconds, at about half its most speed, leaning into its turns.
    Those that go for Ratchet leave that; here none does."""
    ball, random = room.box(0, BALLS)[0], room.random(o)
    centre, reach = ball[3, :3].tolist(), float(ball[0, 0])
    if 'space' not in room.kept:
        room.kept['space'] = Walls(room, centre, reach)
    walls, roll, yaw, left, rows = room.kept['space'], 0.0, _yaw(o), 0, []

    def within(spot):
        out = [a - b for a, b in zip(spot, centre)]
        share = min(1.0, reach / max(math.hypot(*out), 1e-6))
        return [b + a * share for a, b in zip(out, centre)]

    def goal_from(p):
        for _try in range(8):
            a, b = random.uniform(-math.pi, math.pi, 2)
            spot = within((centre[0] + math.cos(a) * random.uniform(0, reach), centre[1] + math.sin(b) * random.uniform(0, reach), p[2] + random.uniform(-64, 64)))
            if walls.clear(p, spot):
                return spot
        return centre
    turn, up = random.uniform(-math.pi, math.pi, 2)
    far = random.uniform(0, reach)
    p = [centre[0] + far * math.cos(up) * math.cos(turn), centre[1] + far * math.cos(up) * math.sin(turn), centre[2] + far * math.sin(up)]
    goal, v, pull = p, [0.0] * 3, [0.0] * 3
    for _tick in range(3600):
        p = [p[0] + v[0], p[1] + v[1], p[2] + v[2]]
        if math.dist(p, centre) > reach:
            p = within(p)
        if left <= 0 or math.hypot(goal[0] - p[0], goal[1] - p[1]) < 1:
            goal, left = goal_from(p), 300
        left -= 1
        speed, away = math.hypot(*v), NUDGE / max(math.dist(goal, p), 1e-6)
        over = (speed - MOST / 2) / MOST
        brakes = math.copysign(min(SHOVE, max(NUDGE, abs(over))), over) / speed if speed else 0.0
        pull = [a + (g - at) * away - b * brakes for a, g, at, b in zip(pull, goal, p, v)]
        size = math.hypot(*pull)
        if size > NUDGE * MOST:
            pull = [a * (NUDGE * MOST / size) for a in pull]
        v = [a + b for a, b in zip(v, pull)]
        speed = math.hypot(*v)
        if speed > MOST:
            v = [a * (MOST / speed) for a in v]
        before, yaw = yaw, math.atan2(v[1], v[0])
        roll = max(-BANKS, min(BANKS, roll * 0.98 - wrapped(yaw - before) * SHOVE * BANKS * 8))
        rows.append((*p, roll, -math.atan2(v[2], math.hypot(v[0], v[1])), yaw))
    return repeats(rows, None, o['scale'], first=60, low=1500, high=3500)


# -- all of them -----------------------------------------------------------------------------------------------------

_PATROL = dict(most=2.75 * STEP, gain=5.5 * STEP2, turn=780 * SPIN2, spin=1020 * SPIN)
ROAMS = {
    3504: errands(18 * STEP2, 4 * STEP, 720 * SPIN2, 1440 * SPIN, (1, 0, 0, 0), (60, 120), 6, (2, 5), (31, 181), (20, 10), 24 * STEP2, pace=(4 * STEP, 3)),
    3472: errands(4 * STEP2, 2 * STEP, 1440 * SPIN2, 1440 * SPIN, (1, 0, 0, 0), (60, 120), 7, (2, 5), (31, 181), (20, 20), 24 * STEP2, pace=(5 * STEP, 1.75), area=0x234),
    3369: errands(3 * STEP2, 3 * STEP, 360 * SPIN2, 360 * SPIN, (2,), None, 8, (0, 5), (0, 181), (20, 20)),
    4020: errands(4 * STEP2, 2 * STEP, 180 * SPIN2, 360 * SPIN, (0, 1), (300, 500), 15, (3, 5), (31, 601), (10, 20), near=1.0),
    4022: wanders(7, (0, 1, 2), 2.5 * STEP, 0.05, 2.0, (120, 500), first=(120, 701), gain=7 * STEP2, pace=0.8),
    2952: wanders(9, (0, 1), 2.5 * STEP, 0.05, 2.0, (120, 500), first=(120, 701), gain=7 * STEP2, pace=0.8),
    2827: wanders(8, (4, 2), 3 * STEP, 0.05, 3.0, (120, 700), first=(120, 701), gain=3 * STEP2, pace=1.0),
    2859: wanders(6, (0, 1), 4 * STEP, 0.05, 5.0, (180, 440), 9, gain=8 * STEP2, pause=120),
    4088: carried(0x280, {4: 3, 5: 4, 15: 23}, wanders(13, (10,), 2.45 * STEP, 0.05, 6.0, (120, 700), first=(120, 701), gain=3 * STEP2)),
    2466: armoured, 3776: patient, 3809: patient,
    2234: paces(5, (4,), 0x2CC, about=(15, *ABOUT), starts=False, **SOLDIER), 3335: paces(5, (4,), 0x29C, about=(14, *ABOUT), starts=False, **SOLDIER),
    3317: carried(0x270, {4: 3, 5: 4, 14: 10}, paces(16, (13,), 0x54C, near=0.5, starts=False, **_PATROL)), 3318: paces(4, (1,), 0x54C, near=0.5, starts=False, **_PATROL),
    3889: guard, 3343: guard, 3007: strolls, 4457: roves, 2492: pioneer, 3828: runner, 2375: glider, 4093: spinner, 2591: shuttle,
    2921: rounds(4, 0x278, 3 * STEP, 6 * STEP2, 720 * SPIN2, 360 * SPIN, 3.0, (15, 30)),
    3709: creeper, 4070: swimmer, 2633: flutter(0x294, 0x210), 4095: flutter(None, 0x190), 2502: ambler,
}
def _own(rule):
    """``rule`` for those that go by themselves in the running level."""
    return lambda room, o: rule(room, o) if o['index'] in room.starts.roams else None


RULES = {**{number: _own(rule) for number, rule in ROAMS.items()}, 2391: spaceship, 2428: spaceship}

__all__ = ['RULES', 'Mover', 'Roamer']
