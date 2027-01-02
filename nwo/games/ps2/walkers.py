"""How the enemies and other characters of Ratchet & Clank (2002) move while Ratchet is far away: they roam around their place, patrol
a path, hover and turn. What they do once they notice him is left out.

The rules are hand translations of the classes' update functions as Lombyte (GPL-3.0) decompiled them for the same disc; each names its
file under ``src/overlays``. They run the class's own steps, 60 a second, for as long as it takes to come back close to where it began,
and spread what is left of the way over the last seconds, so that the movement repeats without a jump. That repeat is the browser's: in the
game the characters roam at random for ever. Every random number stays in the game's range and is drawn from the object's own seed. All of
them move here as if in view; some stand still in the game until the camera sees them.

``Track`` follows which sequence plays at each tick and how a change blends, as ``blend_moby_animation`` does. ``Walks`` is a movement of
``ambient`` that plays them, ``Stands`` an object that stays and plays another sequence than its class's first.
"""
from __future__ import annotations

import math
import struct

import numpy as np

from nwo.games.ps2 import ambient, anim, moby, world
from nwo.games.ps2.ambient import TICK, TURN, Moves, Still, approach, spring_turn, wrapped

STEP, STEP2 = 1 / TICK, 1 / TICK ** 2   # the games' frame_time and its square
CLIP_RATE = 15.0       # keys a second of a clip made for one object
JOIN = 10              # ticks in which such a clip runs back into its start
CHECK = 4              # ticks between two looks at the ground ahead


# -- what plays --------------------------------------------------------------------------------------------

def lasts(room, number, slot):
    """The ticks a sequence of a class takes at its own pace."""
    return _sequences(room, number).get(slot, (60.0, 0))[0]


def keys(room, number, slot):
    """How many key frames it has."""
    return _sequences(room, number).get(slot, (60.0, 0))[1]


def plays_out(room, number, slot):
    """The ticks to its last key frame, where Up Your Arsenal takes it as over."""
    return _sequences(room, number).get(slot, (60.0, 0, 60.0))[2]


def _sequences(room, number):
    """{slot: (ticks, key frames, the ticks to the last of them)} of a class."""
    if ('sequences', number) not in room.kept:
        lengths = room.kept['sequences', number] = {}
        start = next((start for n, start, *_more in room.level.classes('moby') if n == number), 0)
        if start > 0:
            blob = room.level.block(start)
            game = room.level.game
            skeleton = moby.skeleton(blob, game)
            for own, at in anim.sequence_offsets(blob):
                read = anim.read(blob, at, len(skeleton['joints']), game, skeleton['inherits'])
                lengths[own] = max(read.ticks, 1.0), len(read.steps), float(sum(read.steps[:-1]))
    return room.kept['sequences', number]


class Track:
    """The sequences a simulated object plays, a row a tick: [slot, ticks into it, the row a blend starts from, how much of the new]."""

    def __init__(self, room, number, slot, at=0.0, pace=1.0):
        self.room, self.number, self.rows = room, number, []
        self.slot, self.at, self.pace, self.wrapped = slot, at, pace, False
        self.length, self.left, self.over, self.from_ = lasts(room, number, slot), 0, 0, -1

    def blend(self, slot, over, at=0.0, pace=1.0, again=False):
        """``blend_moby_animation``: hold the pose, go over to key time ``at`` of ``slot`` in ``over`` ticks, play on from there."""
        if slot == self.slot and not again:
            return
        self.slot, self.at, self.pace, self.length = slot, at, pace, lasts(self.room, self.number, slot)
        self.from_, self.left, self.over = len(self.rows) - 1, over if self.rows else 0, max(over, 1)
        self.wrapped = False

    def step(self):
        """One tick; ``wrapped`` says whether the sequence came to its end in it."""
        self.wrapped = False
        if self.left:
            self.left -= 1
        else:
            self.at += self.pace
            if not 0 <= self.at < self.length:
                self.at %= self.length
                self.wrapped = True
        self.rows.append((self.slot, self.at, self.from_ if self.left else -1, 1 - self.left / max(self.over, 1)))


class Playing:
    """The part of ``Walks`` and ``Stands`` that says which sequences they play: ``plays`` is (slot, ticks into it, pace) or, for one
    that changes, a ``Track``'s rows, of which ticks ``span`` are repeated."""
    plays, span = None, (0, 0)

    def slots(self):
        if self.plays is None:
            return set()
        return {self.plays[0]} if isinstance(self.plays, tuple) else {row[0] for row in self.plays[:math.ceil(self.span[1]) + 1]}

    def act(self, motion, instance, look):
        """Let an instance of a ``level_motion.Motion`` play them. ``look.others``: {slot: (its frames, its ticks)}."""
        if isinstance(self.plays, tuple):
            slot, at, pace = self.plays
            frames, ticks = look.others[slot]
            if slot not in motion.clips:
                motion.clip(slot, frames, len(frames) * TICK / ticks)
            motion.play(instance, slot, (at + getattr(self, 'start', 0.0) * TICK * pace) / ticks % 1.0)
            motion.speed(instance, pace)
        else:
            frames = self.frames(look)
            motion.clip(('own', instance), frames, len(frames) * TICK / (self.span[1] - self.span[0]))
            motion.play(instance, ('own', instance), getattr(self, 'start', 0.0) / getattr(self, 'seconds', 1.0) % 1.0)

    def frames(self, look):
        """(F, J, 3, 4) joint matrices over the span, blended as the ticks say; the last ones run into the first."""
        first, last = self.span
        count = max(2, round((last - first) * CLIP_RATE / TICK))
        held = {}

        def pose(row):
            slot, at, held_at, share = self.plays[row]
            frames, ticks = look.others[slot]
            place = at / ticks * len(frames)
            low = int(place) % len(frames)
            now = frames[low] + (frames[(low + 1) % len(frames)] - frames[low]) * (place - int(place))
            if held_at < 0:
                return now
            if held_at not in held:
                held[held_at] = pose(held_at)
            return held[held_at] + (now - held[held_at]) * share
        ticks = first + np.arange(count) * (last - first) / count
        out = np.stack([pose(min(round(tick), len(self.plays) - 1)) for tick in ticks])
        near = np.clip(1 - (last - ticks) / JOIN, 0, 1)
        for i in np.flatnonzero(near):
            out[i] += (out[0] - out[i]) * near[i]
        return out


class Walks(Playing, Moves):
    """A movement that also says what its object plays."""


class Turns(Walks):
    """One whose code turns joints on top of the one pose it plays. ``joints``: numbered as in the skeleton, each hanging on the one before
    it; ``axes``: what each turns about, in the games' axes; ``angles``: (times, their places) -> (n, joints) radians."""
    joints, axes = (), ()

    def act(self, motion, instance, look):
        frames = self.frames(look)
        motion.clip(('own', instance), frames, len(frames) / self.seconds)
        motion.play(instance, ('own', instance), self.start / self.seconds % 1.0)

    def frames(self, look):
        slot, _at, _pace = self.plays
        count = max(2, round(self.seconds * CLIP_RATE))
        out = np.repeat(look.others[slot][0][:1], count, 0)
        back = np.argsort(moby.AXES)                        # from the viewer's axes to the games'
        angles = self.angles(self.seconds * np.arange(count) / count, look.places[list(self.joints)][:, back])
        for joint, axis, turned in reversed(list(zip(self.joints, self.axes, angles.T))):      # the outer one last, as it carries the other
            turn = _about(axis, turned)[:, moby.AXES][:, :, moby.AXES]
            middle = look.places[joint]
            hangs = [i for i, own in enumerate(look.used) if joint in _down_to(look.parents, own)]
            out[:, hangs] = np.einsum('nij,nkjl->nkil', turn, out[:, hangs])
            out[:, hangs, :, 3:] += (middle - turn @ middle)[:, None, :, None]
        return out


class Nods(Turns):
    """One of whose joints nods about Y. ``nods``: times -> (n,) radians."""
    axes, nods = (1,), None

    def angles(self, times, _places):
        return self.nods(times)[:, None]


class Aims(Turns):
    """One with a joint on another that turn so that the second's front looks at a point: the first about Z, the second about Y.
    ``aims``: times -> (n, 3) the points."""
    axes, aims = (2, 1), None

    def angles(self, times, places):
        """(n, 2) radians about Z and Y. ``places``: of the two joints on the object, in the games' axes."""
        positions, rotations, scales = self.place(times)
        turn = world.euler_columns(np.zeros_like(positions), rotations, np.ones(len(positions)))[:, :3, :3]
        ahead = np.einsum('nij,nj->ni', turn, self.aims(times) - positions) / np.reshape(scales, (-1, 1))
        yaw = np.arctan2(*(ahead - places[0])[:, 1::-1].T)
        arm = places[1] - places[0]
        lamp = places[0] + np.stack([arm[0] * np.cos(yaw) - arm[1] * np.sin(yaw), arm[0] * np.sin(yaw) + arm[1] * np.cos(yaw), 0 * yaw + arm[2]], -1)
        ahead = ahead - lamp
        return np.stack([yaw, -np.arctan2(ahead[:, 2], np.hypot(ahead[:, 0], ahead[:, 1]))], -1)


def _about(axis, angles):
    """(n, 3, 3) matrices, for columns, that turn about X, Y or Z."""
    out, (a, b) = np.tile(np.eye(3), (len(angles), 1, 1)), ((axis + 1) % 3, (axis + 2) % 3)
    out[:, a, a] = out[:, b, b] = np.cos(angles)
    out[:, b, a], out[:, a, b] = np.sin(angles), -np.sin(angles)
    return out


def _down_to(parents, joint):
    """A joint and all that it hangs on."""
    out = []
    while joint >= 0:
        out.append(joint)
        joint = parents[joint]
    return out


class Stands(Playing, Still):
    """One that stays, but plays a sequence of its own."""


def stands(o, slot, at=0.0, pace=1.0, scale=None, position=None, rotation=None):
    found = Stands(tuple(o['position'] if position is None else position), tuple(o['rotation'] if rotation is None else rotation),
                   o['scale'] if scale is None else scale)
    found.plays = slot, at, pace
    return found


def slots(found, rows):
    """The sequences that the objects at ``rows`` of the level's table play beside their class's."""
    return sorted(set().union(*(found[i].slots() for i in rows if isinstance(found.get(i), Playing))))


def acts(found, rows):
    """{which instance of its model: what says what it plays}"""
    return {at: found[i] for at, i in enumerate(rows) if isinstance(found.get(i), Playing) and found[i].plays is not None}


# -- repeating ---------------------------------------------------------------------------------------------

def recurrence(parts, first, low, high):
    """The tick from ``first`` + ``low`` to ``first`` + ``high`` at which all ``parts`` [(rows (n, 6), a ``Track`` or None)] are most
    like at ``first``: near, turned alike, going the same way and playing the same."""
    high = min(high, min(len(rows) for rows, _track in parts) - 2 - first)
    at = np.arange(first + min(low, high - 1), first + high)
    cost = np.zeros(len(at))
    for rows, track in parts:
        off = np.linalg.norm(rows[at, :3] - rows[first, :3], axis=1)
        turned = np.abs(np.mod(rows[at, 3:] - rows[first, 3:] + math.pi, TURN) - math.pi).sum(axis=1)
        speed = np.linalg.norm((rows[at + 1, :3] - rows[at, :3]) - (rows[first + 1, :3] - rows[first, :3]), axis=1)
        own = off + turned + speed * 20
        if track is not None:
            playing = np.array([row[0] for row in track.rows])
            own += 3.0 * (playing[at] != playing[first])
        cost = np.maximum(cost, own)
    return int(at[np.argmin(cost + 1e-3 * (at - at[0]) / TICK)])


def closed(rows, first, last, over=240, walks=False):
    """Rows ``first`` .. ``last`` with what is missing at the end to be back at the start spread over the last ``over`` ticks. ``walks``: over
    twice as many, and in them over the way it goes, so that it does not slide while it stands."""
    out = np.array(rows[first:last + 1], np.float64)
    out[:, 3:] = np.unwrap(out[:, 3:], axis=0)
    over = min(over, (last - first) // 3)
    left = out[0] - out[-1]
    left[3:] = np.mod(left[3:] + math.pi, TURN) - math.pi
    share = np.clip((np.arange(len(out)) - (len(out) - 1 - over)) / over, 0, 1)
    if walks:
        steps = np.linalg.norm(np.diff(out[:, :2], axis=0, prepend=out[:1, :2]), axis=1)
        steps[:max(0, len(out) - 2 * over)] = 0
        if steps.sum() > 2 * np.linalg.norm(left[:2]):
            share = np.cumsum(steps) / steps.sum()
    out += left * (share * share * (3 - 2 * share))[:, None]
    return out


def repeats(rows, track=None, scale=1.0, first=0, last=None, low=900, high=2400, ground=None, walks=False):
    """The ``Walks`` of simulated ``rows`` (x, y, z and the turns about X, Y and Z, a row a tick). It repeats ticks ``first`` to
    ``last``; without ``last``, the best of ``low`` .. ``high`` ticks later. ``ground``: (``Floor``, height over it) for one that walks
    on the ground: found anew where the repeat moved it. ``walks``: as ``closed`` has it."""
    rows = np.asarray(rows, np.float64)
    if last is None:
        last = recurrence([(rows, track)], first, low, high)
    out = closed(rows, first, last, walks=walks)
    if ground:
        floor, lift = ground
        at = np.append(np.arange(0, len(out) - 1, CHECK), len(out) - 1)
        heights = floor.many(out[at, :3] - (0, 0, lift)) + lift
        heights = np.where(np.isnan(heights), out[at, 2], heights)
        heights[-1] = heights[0]
        out[:, 2] = np.interp(np.arange(len(out)), at, heights)
    made = ambient.along_ticks(out[:, :3], out[:, 3:], 0, len(out) - 1, scale)
    found = Walks(made.seconds, made.place)
    if track is not None:
        found.plays, found.span = _settled(track, first, last), (first, last)
    return begun(found, rows[0, :3]) if first else found


def begun(found, spot):
    """A movement that starts where it passes nearest to a place, that which the level's start gives its object."""
    times = np.arange(0, found.seconds, 0.05)
    found.start = float(times[np.linalg.norm(found.place(times)[0] - np.array(spot, np.float64), axis=1).argmin()])
    return found


def _settled(track, first, last):
    """(slot, ticks into it, pace) where the span holds one sequence at one pace, else the rows."""
    rows = track.rows[first:last + 1]
    slot, at, _from, _share = rows[0]
    if any(row[0] != slot or row[2] >= 0 for row in rows):
        return track.rows
    length = lasts(track.room, track.number, slot)
    paces = {round((b[1] - a[1]) % length, 5) for a, b in zip(rows, rows[1:])}
    return track.rows if len(paces) > 1 else (slot, at, paces.pop() if paces else 1.0)


def whole(rows, track=None, scale=1.0):
    """The ``Walks`` of rows that end where they begin."""
    rows = np.array(rows, np.float64)
    made = ambient.along_ticks(rows[:, :3], rows[:, 3:], 0, len(rows) - 1, scale)
    found = Walks(made.seconds, made.place)
    if track is not None:
        found.plays, found.span = _settled(track, 0, len(rows) - 1), (0, len(rows) - 1)
    return found


# -- the game's helpers ------------------------------------------------------------------------------------

class Floor:
    """The ground a character may step on: at most ``up`` higher and ``down`` lower than where it is. Asked for one spot it answers for
    the middle of a square of ``GRAIN`` units and half a unit of height, which it keeps; ``many`` is exact. ``home`` (a place, how far from it): nor may there be a
    wall between the two, half a unit above the ground."""
    GRAIN = 0.25

    def __init__(self, room, up, down, home=None):
        if 'ground' not in room.kept:
            room.ground((0.0, 0.0, 0.0))      # reads the level's collision
        self.grid, self.up, self.down = room.kept.get('ground'), up, down
        self.known = {} if home else room.kept.setdefault(('floor', up, down), {})
        self.home = home and (home[0], home[1], home[2] + 0.5)
        self.walls = home and Walls(room, home[:3], home[3])

    def __call__(self, x, y, z):
        if self.grid is None:
            return None
        key = round(x / self.GRAIN), round(y / self.GRAIN), round(z * 2)
        if key not in self.known:
            at = key[0] * self.GRAIN + 1e-3, key[1] * self.GRAIN + 1e-3
            found = self.grid.highest(*at, z + self.up, z - self.down)
            self.known[key] = found if found is None or not self.home or self.walls.clear(self.home, (*at, found + 0.5)) else None
        return self.known[key]

    def many(self, spots):
        """(n,) heights under (n, 3) spots, not a number where there is no ground to step on."""
        out = np.full(len(spots), np.nan)
        if self.grid is None:
            return out
        x, y, top, bottom = spots[:, 0], spots[:, 1], spots[:, 2] + self.up, spots[:, 2] - self.down
        cells = np.floor(spots[:, :2] / 4).astype(int)
        for cell in np.unique(cells, axis=0):
            own = np.flatnonzero((cells == cell).all(axis=1))
            layers = range(int(bottom[own].min() // 4), int(top[own].max() // 4) + 1)
            tris = [found for found in (self.grid.cell(int(cell[0]), int(cell[1]), k) for k in layers) if found is not None]
            if not tris:
                continue
            tris = np.concatenate(tris)
            a, u, v = tris[:, 0], tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]
            area = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
            up = area < 0                     # it faces up
            a, u, v, area = a[up], u[up], v[up], area[up]
            dx, dy = x[own, None] - a[:, 0], y[own, None] - a[:, 1]
            s, t = (dx * v[:, 1] - dy * v[:, 0]) / area, (u[:, 0] * dy - u[:, 1] * dx) / area
            height = a[:, 2] + s * u[:, 2] + t * v[:, 2]
            hit = (s >= 0) & (t >= 0) & (s + t <= 1) & (height <= top[own, None]) & (height >= bottom[own, None])
            out[own] = np.where(hit.any(axis=1), np.where(hit, height, -np.inf).max(axis=1, initial=-np.inf), np.nan)
        return out


class Walls:
    """The faces within ``reach`` of a place. ``clear``: whether none is between two spots."""

    def __init__(self, room, centre, reach):
        Floor(room, 0, 0)
        grid, centre = room.kept.get('ground'), np.array(centre, np.float64)
        tris = np.zeros((0, 3, 3)) if grid is None else grid.around(centre - reach, centre + reach)
        u, v = tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]
        normal = np.cross(u, v) if len(tris) else u
        size = np.linalg.norm(normal, axis=1)
        keep = size > 1e-9
        self.normal, self.offset, self.a = normal[keep], (normal * tris[:, 0]).sum(1)[keep], tris[keep, 0]
        self.over_u = np.cross(v[keep], normal[keep]) / size[keep, None] ** 2 if keep.any() else normal[keep]
        self.over_v = np.cross(normal[keep], u[keep]) / size[keep, None] ** 2 if keep.any() else normal[keep]

    def clear(self, one, two):
        before, after = self.normal @ np.array(one, np.float64) - self.offset, self.normal @ np.array(two, np.float64) - self.offset
        through = np.flatnonzero(before * after < 0)
        if not len(through):
            return True
        share = (before[through] / (before[through] - after[through]))[:, None]
        hits = np.array(one) + share * np.subtract(two, one) - self.a[through]
        u, v = (hits * self.over_u[through]).sum(1), (hits * self.over_v[through]).sum(1)
        return not ((u >= 0) & (v >= 0) & (u + v <= 1)).any()


def _free(room, one, reach, propose):
    """``propose`` until a place it gives can be reached from ``one`` in a straight line; ``one`` itself where eight are not. The game lets
    its characters run into the wall and turn there."""
    key = ('walls', reach, *(round(float(v), 1) for v in one))
    walls = room.kept[key] = room.kept.get(key) or Walls(room, one, reach)
    for _try in range(8):
        spot = propose()
        if walls.clear(one, spot):
            return spot
    return tuple(one)


def turned(speed, angle, target, gain, brake, most):
    """(speed, angle) after a tick of ``approach_angle``: ``approach`` over the shorter way round."""
    angle, speed = approach(angle, speed, angle + wrapped(target - angle), gain, brake, most)
    return speed, angle


def toward(value, target, step):
    """approach_value"""
    return value + max(-step, min(step, target - value))


def heading(x, y):
    return math.atan2(y, x)


def around(random, low, high):
    """An offset (x, y) at a random angle, ``low`` to ``high`` away."""
    angle, radius = random.uniform(-math.pi, math.pi), random.uniform(low, high)
    return math.cos(angle) * radius, math.sin(angle) * radius


def _set(o, at, layout='i'):
    return struct.unpack_from('<' + layout, o['settings'], at)[0]


def _placed(o):
    return (*(float(v) for v in o['position']), float(o['rotation'][2]))


class Walker:
    """shared/mobys/ground_move_control.h and its step: turns to a point like a spring, speeds up while it faces it, brakes near it, and
    does not take a step onto ground that is much higher or lower. ``step`` is True once it is there or cannot go on."""

    def __init__(self, room, x, y, z, yaw, most, spring, up=0.5, down=0.5, gain=0.3, brake=0.3, faces=math.pi / 2, near=0.1):
        self.x, self.y, self.z, self.yaw, self.v, self.vt = x, y, z, yaw, 0.0, 0.0
        self.most, self.spring, self.gain, self.brake, self.faces, self.near = most, spring, gain, brake, faces, near
        self.floor, self.tick, self.blocked = Floor(room, up, down), 0, False

    def step(self, x, y):
        dx, dy = x - self.x, y - self.y
        far, target = math.hypot(dx, dy), heading(dx, dy)
        self.vt, self.yaw = self.spring(self.vt, self.yaw, target)
        faces = abs(wrapped(target - self.yaw)) < self.faces
        if faces and far >= 10 * self.v:
            self.v = min(self.most, self.v + self.gain * min(1.0, far))
        else:
            self.v -= self.v * self.brake
        self.v = min(self.v, far)
        self.advance()
        return far < self.near or self.blocked

    def advance(self):
        ax, ay = math.cos(self.yaw), math.sin(self.yaw)
        if self.tick % CHECK == 0:
            ahead = max(self.v * CHECK, 0.1)
            ground = self.floor(self.x + ax * ahead, self.y + ay * ahead, self.z)
            self.blocked = ground is None
            if ground is not None:
                self.rise = (ground - self.z) / CHECK
        self.tick += 1
        if not self.blocked:
            self.x, self.y, self.z = self.x + ax * self.v, self.y + ay * self.v, self.z + self.rise

    def row(self):
        return self.x, self.y, self.z, 0.0, 0.0, self.yaw


def springs(strength, damping, most):
    return lambda speed, angle, target: spring_turn(speed, angle, target, strength, damping, most)


def paced(gain, most):
    return lambda speed, angle, target: turned(speed, angle, target, gain, gain, most)


# -- those that roam on the ground -------------------------------------------------------------------------

def roams(room, o, track, speed, turn, radius, limits, step, scale, ticks=2000, brisk=None):
    """shared/mobys/update_object_wander_movement.c: walks on, now and then turning 45 to 150 degrees, and back to its place when it is
    ``radius`` from it or cannot go on. ``limits``: the least and most ticks between two turns. ``brisk``: gives the speed a tick from
    the last one and the ticks left."""
    random, (hx, hy, z, yaw) = room.random(o), _placed(o)
    floor = Floor(room, step, step, (hx, hy, z, radius + 1))
    ground = floor(hx, hy, z)
    x, y, z, target, left, rows, rise = hx, hy, z if ground is None else ground, yaw, 0, [], 0.0
    pace, blocked = speed, False
    for tick in range(ticks):
        rows.append((x, y, z, 0.0, 0.0, yaw))
        track.step()
        if left <= 0:
            target += random.choice((-1, 1)) * random.uniform(math.pi / 4, 2.6179938)
            left = random.integers(limits[0], max(limits[1], limits[0] + 1))
        else:
            off = wrapped(target - yaw)
            yaw += max(-turn, min(turn, off))
            left -= 1
        if brisk:
            pace = brisk(pace, left)
        ax, ay = math.cos(yaw), math.sin(yaw)
        if tick % CHECK == 0:
            ahead = floor(x + ax * max(pace * CHECK, 0.1), y + ay * max(pace * CHECK, 0.1), z)
            blocked = ahead is None
            rise = 0.0 if blocked else (ahead - z) / CHECK
        if not blocked:
            x, y, z = x + ax * pace, y + ay * pace, z + rise
        if blocked or math.hypot(x - hx, y - hy) > radius:
            if blocked or left > 90 or abs(wrapped(target - heading(hx - x, hy - y))) > 0.5:
                target, left = heading(hx - x, hy - y), random.integers(30, 91)
    return repeats(rows, track, scale, ground=(floor, 0.0))


def horny_toad(room, o):
    """shared/enemies/horny_toad.c. One with a path waits at its start; one with a thing to follow sits and faces it."""
    random, scale = room.random(o), 0.75
    if _set(o, 0x1E8) >= 0:
        if _set(o, 0x1E4) < 0 <= _set(o, 0x1EC):
            x, y, *_rest = (b - a for a, b in zip(o['position'], room.objects[_set(o, 0x1EC)]['position']))
            return stands(o, 2, scale=scale, rotation=(0.0, 0.0, heading(x, y)))
        return stands(o, 1, scale=scale)
    track = Track(room, 749, 4, random.uniform(0, 5) / max(keys(room, 749, 4), 6) * lasts(room, 749, 4), random.uniform(0.92, 1.08))
    near = math.hypot(o['position'][0] - 150, o['position'][1] - 127) < 5
    return roams(room, o, track, 2.0 * STEP, 2.9670596 * STEP, 0.75 if near else 1.5, (_set(o, 0x26C, 'h'), _set(o, 0x26E, 'h')), 0.5, scale)


def anklebiter(room, o):
    """l12/mobys/hoven_anklebiter.c: walks at 2.5 units a second, and stops for the last third of a second before each turn."""
    track = Track(room, 238, 15, 0.0, 0.8)
    _height, _speed, turn, radius = struct.unpack_from('<4f', o['settings'], 0x1E0)
    low, high = struct.unpack_from('<2h', o['settings'], 0x1FC)
    if not 0 < low <= high:
        low, high = 30, 90
    return roams(room, o, track, 0.0, turn, radius, (low, high), 0.25, o['scale'],
                 brisk=lambda speed, left: toward(speed, 2.5 * STEP if left > 20 else 0.0, 7 * STEP2))


def frog(room, o):
    """shared/enemies/frog.c: hops to a place 0.5 to 2 units from its home, another every 45 to 75 ticks. Only while in view. Not
    one that waits to follow a path, or that lives only once the level's water has changed."""
    if _set(o, 0x1F8) >= 0 or _set(o, 0x242, 'h'):
        return None
    random, (hx, hy, z, yaw) = room.random(o), _placed(o)
    floor, rise, blocked, rows = Floor(room, 0.5, 0.5, (hx, hy, z, 3)), 0.0, False, []
    ground = floor(hx, hy, z)
    x, y, z, gx, gy, left = hx, hy, z if ground is None else ground, hx, hy, 0
    speed, track = _set(o, 0x1E4, 'f') * STEP, Track(room, 827, 4, random.uniform(0, lasts(room, 827, 4)))
    for tick in range(2600):
        rows.append((x, y, z, 0.0, 0.0, yaw))
        track.step()
        if left <= 0 or math.hypot(gx - x, gy - y) < 0.05:
            dx, dy = around(random, 0.5, 2.0)
            gx, gy, left = hx + dx, hy + dy, int(random.uniform(45, 75))
        left -= 1
        yaw += 0.1 * wrapped(heading(gx - x, gy - y) - yaw)
        ax, ay = math.cos(yaw) * speed, math.sin(yaw) * speed
        if tick % CHECK == 0:
            ahead = floor(x + ax * CHECK, y + ay * CHECK, z)
            blocked = ahead is None
            rise = 0.0 if blocked else (ahead - z) / CHECK
        if not blocked:
            x, y, z = x + ax, y + ay, z + rise
    return repeats(rows, track, o['scale'], ground=(floor, 0.0))


def puffoid(room, o):
    """l11/mobys/puffoid.c: idles; after each round of its idle two times in three goes to a place 1 to 3 units from its home, and may stop
    after each round of its jump. It gets on only while it is in the air, keys 8 to 22. Only while in view."""
    if _set(o, 0x238) != 0 or _set(o, 0x254) >= 0:
        return None
    random, (x, y, z, yaw) = room.random(o), _placed(o)
    floor = Floor(room, 0.5, 0.5, (x, y, z, 4))
    ground = floor(x, y, z)
    walker = Walker(room, x, y, z if ground is None else ground, yaw, room.words(0x1622FC)[0] * STEP, paced(8.726646 * STEP2, 12.566371 * STEP))
    walker.floor, home, goal, rows, vt = floor, (x, y), None, [], 0.0
    track = Track(room, 1246, 0, random.uniform(0, lasts(room, 1246, 0)))
    a_key = lasts(room, 1246, 1) / max(keys(room, 1246, 1), 1)
    for _tick in range(3000):
        rows.append(walker.row())
        track.step()
        if goal is None:
            if track.wrapped and random.integers(3):
                dx, dy = around(random, 1.0, 3.0)
                goal = home[0] + dx, home[1] + dy
                track.blend(1, 10)
            continue
        vt, walker.yaw = walker.spring(vt, walker.yaw, heading(goal[0] - walker.x, goal[1] - walker.y))
        flies = not track.left and 8 < track.at / a_key < 22
        walker.v = walker.most if flies else 0.0
        if flies:
            walker.advance()
        if track.wrapped and not random.integers(3):
            goal = None
            track.blend(0, 10)
    return repeats(rows, track, o['scale'], ground=(floor, 0.0))


def errands(room, o, walker, idle, walk, place, over, ends, ticks=3000, start=0.0, scale=None, limit=None):
    """Idles for a round of the sequence ``idle`` and walks to ``place(random)``. ``over``: the ticks of the blends into the walk and
    back. ``ends(walker, ticks)``: whether it stops. ``limit``: the chance that it goes after a round."""
    random, track, goal, rows, since = room.random(o), Track(room, o['number'], idle, start), None, [], 0
    for _tick in range(ticks):
        rows.append(walker.row())
        track.step()
        if goal is None:
            if track.wrapped and (limit is None or random.random() < limit):
                goal, since = place(random), 0
                track.blend(walk, over[0])
            continue
        since += 1
        stuck = walker.step(*goal)
        if ends(walker, since, goal) or stuck:
            goal = None
            walker.v = 0.0
            track.blend(idle, over[1])
    return repeats(rows, track, o['scale'] if scale is None else scale, ground=(walker.floor, 0.0))


def _walker(room, o, most, spring, up, down, reach=None, **more):
    """One that stands on the ground at its place. ``reach``: how far around it walls count."""
    x, y, z, yaw = _placed(o)
    ground = Floor(room, max(up, 0.5), max(down, 2.0))(x, y, z)
    walker = Walker(room, x, y, z if ground is None else ground, yaw, most, spring, up, down, **more)
    if reach:
        walker.floor = Floor(room, up, down, (x, y, walker.z, reach))
    return walker


def constructorbot(room, o):
    """l02/mobys/constructorbot.c. Three of its four starts wait for Ratchet, each in a pose of its own."""
    kind = _set(o, 0x194)
    if kind in (1, 2, 3):
        return stands(o, {1: 0, 2: 2, 3: 15}[kind])
    post = room.box(_set(o, 0x188))[0][3, :3]

    def place(random):
        angle = random.uniform(-math.pi, math.pi)
        return post[0] + math.cos(angle) * random.uniform(1, 2), post[1] + math.sin(angle) * random.uniform(1, 2)
    return errands(room, o, _walker(room, o, 4 * STEP, springs(0.03, 0.3, 0.25), 2.0, 2.0), 0, 6, place, (10, 10),
                   lambda walker, since, goal: False)


def extermibot(room, o):
    """l05/mobys/extermibot.c: every second round of its idle it goes to a place within 4 units, for three seconds at most. One that
    nothing wakes stands."""
    scale = room.words(0x161A98)[0]
    if _set(o, 0x2B8) < 0 and _set(o, 0x2BC) < 0:
        return stands(o, 0, scale=scale)
    x, y = o['position'][:2]
    walker = _walker(room, o, 6 * STEP, paced(6.2831855 * STEP2, 6.2831855 * STEP), 2.0, 2.0, reach=5.0)

    def place(random):
        dx, dy = around(random, 0.0, 4.0)
        return x + dx, y + dy
    return errands(room, o, walker, 0, 1, place, (10, 20), scale=scale, limit=0.5,
                   ends=lambda w, since, goal: since > 180 or since > 60 and math.hypot(goal[0] - w.x, goal[1] - w.y) < 1)


# -- those that follow a path on the ground ----------------------------------------------------------------

def _patrol(room, o, points, walker, slot, choose, arrive, speeds=None, scale=None, node=0, ticks=9000, low=600, high=7200):
    """Walks from point to point without a stop. ``choose``: the next point from the last. ``speeds``: the step a tick from the last, the
    angle left to turn and the distance."""
    track, rows, starts = Track(room, o['number'], slot), [], []
    goal = choose(node)
    for _tick in range(ticks):
        rows.append(walker.row())
        track.step()
        px, py = points[goal][:2]
        if speeds:
            dx, dy = px - walker.x, py - walker.y
            target = heading(dx, dy)
            walker.vt, walker.yaw = walker.spring(walker.vt, walker.yaw, target)
            walker.v = speeds(walker.v, abs(wrapped(target - walker.yaw)))
            walker.advance()
        else:
            walker.step(px, py)
        if math.hypot(px - walker.x, py - walker.y) < arrive:
            goal = choose(goal)
            starts.append(len(rows))
    return repeats(rows, track, o['scale'] if scale is None else scale, first=starts[0] if len(starts) > 1 else 0, low=low, high=high,
                   ground=(walker.floor, 0.0))


def _at_point(room, o, point, most, spring, up=1.0, down=2.0, **more):
    ground = Floor(room, 1.0, 4.0)(*point[:3])
    return Walker(room, point[0], point[1], point[2] if ground is None else ground, float(o['rotation'][2]), most, spring, up, down, **more)


def extermitank(room, o):
    """l05/mobys/extermitank.c: along its path at two units a second, and back where its ends are apart."""
    points = room.path(_set(o, 0xD4))[:, :3]
    back, way = np.linalg.norm(points[0] - points[-1]) > 5, [1]

    def choose(at):
        if back and not 0 <= at + way[0] < len(points):
            way[0] = -way[0]
        return (at + way[0]) % len(points)
    return _patrol(room, o, points, _at_point(room, o, points[0], room.words(0x161AF8)[0] * STEP, springs(0.01, 0.3, 0.1)), 0, choose, 1.0)


def rocket_tank(room, o):
    """l18/mobys/rocket_tank.c: to a random other point of its path at a time; slow while it turns."""
    points, random, most = room.path(_set(o, 0x100))[:, :3], room.random(o), room.words(0x162478)[0] * STEP
    node = min(max(_set(o, 0x120), 0), len(points) - 1)

    def choose(at):
        return int((at + random.integers(1, len(points))) % len(points)) if len(points) > 1 else at
    return _patrol(room, o, points, _at_point(room, o, points[node], most, paced(math.pi * STEP2, TURN * STEP)), 1, choose, 1.0, node=node,
                   speeds=lambda v, off: toward(v, most if off < math.radians(15) else STEP, STEP2))


def bomber_tank(room, o):
    """l08/mobys/bomber_tank.c: round its path at two units a second."""
    points = room.path(_set(o, 0x150))[:, :3]
    return _patrol(room, o, points, _at_point(room, o, points[0], 2 * STEP, paced(4.712389 * STEP2, math.pi * STEP)), 1,
                   lambda at: (at + 1) % len(points), 0.5, speeds=lambda v, off: toward(v, 2 * STEP, 2 * STEP2))


_BEND = 10, 11, 12    # the sentry-bots' turns to the right, to the left and around


def sentrybots(room, o):
    """shared/enemies/sentrybot.c: from point to point of a path at two units a second, a pause at each. A group goes on together: none
    leaves for its next point before the others have come as far. Turns by its own turning steps; the angle over them is the level's own table
    in the game and even here. One that waits for another, or has no path, stands."""
    def walks(other):
        return (other['number'] == 44 and other['index'] not in waiting(room) and _set(other, 0x124) >= 0
                and all(_set(other, at) == -1 for at in (0x180, 0x184, 0x188, 0x18C)))
    if not walks(o):
        return None
    group = [other for other in room.objects if other['number'] == 44 and other['group'] == o['group'] and walks(other)] \
        if o['group'] != -1 else [o]
    bots = [_Sentry(room, other) for other in group]
    for _tick in range(12000):
        for bot in bots:
            bot.step(bots)
    first = 60
    last = recurrence([(np.array(bot.rows), bot.track) for bot in bots], first, 900, 11000)
    return {bot.o['index']: repeats(bot.rows, bot.track, bot.o['scale'], first=first, last=last, ground=(bot.body.floor, 0.0)) for bot in bots}


class _Sentry:
    def __init__(self, room, o):
        self.o, self.points = o, room.path(_set(o, 0x124))[:, :3]
        self.point = _set(o, 0x13C) % len(self.points)
        self.pause = max(_set(o, 0x148), 5)
        self.body = _walker(room, o, 2 * STEP, paced(12.566371 * STEP2, 6.981317 * STEP), 0.5, 0.5)
        self.track, self.rows, self.state, self.there, self.left = Track(room, 44, 0), [], 'idle', True, 0
        self.turn, self.vt = (0.0, 0.0), 0.0

    def step(self, bots):
        body, track = self.body, self.track
        self.rows.append(body.row())
        track.step()
        x, y = self.points[self.point][:2]
        if self.state == 'idle':
            if not self.there or not any(not bot.there and bot.point >= self.point for bot in bots if bot is not self):
                self.left, self.state = self.pause, 'pause'
        elif self.state == 'pause':
            self.left -= 1
            if self.left <= 0:
                if self.there:
                    self.point = (self.point + 1) % len(self.points)
                    x, y = self.points[self.point][:2]
                self.there = False
                off = wrapped(heading(x - body.x, y - body.y) - body.yaw)
                slot = _BEND[2] if abs(off) > math.radians(120) else _BEND[0] if off < -math.pi / 4 else _BEND[1] if off > math.pi / 4 else 13
                self.turn, self.state = (body.yaw, off), 'move' if slot == 13 else 'turn'
                track.blend(slot, 10)
                self.length = lasts(track.room, 44, slot)
        elif self.state == 'turn':
            if track.wrapped:
                body.yaw, self.state = self.turn[0] + self.turn[1], 'move'
                track.blend(13, 10)
            elif not track.left:
                body.yaw = self.turn[0] + self.turn[1] * track.at / self.length
        else:
            self.vt, body.yaw = body.spring(self.vt, body.yaw, heading(x - body.x, y - body.y))
            faces = abs(wrapped(heading(x - body.x, y - body.y) - body.yaw)) < math.pi / 4
            body.v = toward(body.v, body.most if faces else 0.0, 9 * STEP2)
            body.advance()
            if math.hypot(x - body.x, y - body.y) < 0.2:
                self.state, self.there, body.v = 'idle', True, 0.0
                track.blend(0, 10)


# -- those in the air and in the water ---------------------------------------------------------------------

def scoutbot(room, o):
    """shared/enemies/scoutbot.c: hovers four units over the ground of its home, and after each round of its idle flies to a place within
    three units."""
    random, (hx, hy, hz, _yaw) = room.random(o), _placed(o)
    ground = Floor(room, 0.5, 10.0)(hx, hy, hz)
    base = hz if ground is None else ground + 4.0
    x, y, yaw, phase = hx, hy, random.uniform(-math.pi, math.pi), random.uniform(-math.pi, math.pi)
    track, goal, rows, vx, vy, vt, z = Track(room, 252, 0), None, [], 0.0, 0.0, 0.0, base + 0.5 * math.sin(phase)
    for _tick in range(3000):
        rows.append((x, y, z, 0.0, 0.0, yaw))
        track.step()
        if goal is None:
            if track.wrapped:
                goal = _free(room, (hx, hy, base), 4, lambda: (*np.add((hx, hy), around(random, 0.0, 3.0)), base))
                track.blend(2, 6)
        else:
            target = heading(goal[0] - x, goal[1] - y)
            vt, yaw = spring_turn(vt, yaw, target, 0.01, 0.3, 0.05)
            if abs(wrapped(target - yaw)) < math.pi / 4:
                vx, vy = vx + math.cos(yaw) * 12 * STEP2, vy + math.sin(yaw) * 12 * STEP2
            if math.hypot(goal[0] - x, goal[1] - y) < 0.5:
                goal = None
                track.blend(0, 3)
        speed = math.hypot(vx, vy)
        if speed:
            slowed = min(max(speed - 6 * STEP2, 0.0), 3 * STEP) / speed
            vx, vy = vx * slowed, vy * slowed
        phase += 2.0943952 * STEP
        x, y, z = x + vx, y + vy, toward(z, base + 0.5 * math.sin(phase), 3 * STEP)
    return repeats(rows, track, o['scale'])


def _random_flight(room, o, track, faces, arrive, wait, most, gain=None, near=None):
    """Flies between random places up to ``most`` units from its home and 5 to 7 over it: l01/mobys/peckbot.c, l13/mobys/robosquawker.c."""
    random, (hx, hy, hz, yaw) = room.random(o), _placed(o)
    x, y, z, rows, goal, left, vt, v = hx, hy, hz + 6.0, [], None, wait(random), 0.0, 0.0
    for _tick in range(3000):
        rows.append((x, y, z, 0.0, 0.0, yaw))
        track.step()
        if goal is None:
            left -= 1
            if left <= 0:
                goal = _free(room, (hx, hy, hz + 6), most + 2, lambda: (*np.add((hx, hy), around(random, 0.0, most)), hz + random.uniform(5, 7)))
            continue
        dx, dy, dz = goal[0] - x, goal[1] - y, goal[2] - z
        far = math.sqrt(dx * dx + dy * dy + dz * dz)
        vt, yaw = faces(vt, yaw, heading(dx, dy))
        v = 4 * STEP if gain is None else toward(v, 4 * STEP, gain) if far > 1 else toward(v, STEP, near)
        step = min(v, far) / max(far, 1e-6)
        x, y, z = x + dx * step, y + dy * step, z + dz * step
        if gain:
            track.pace = 1 + 20 * v
        if far < arrive:
            goal, left, v, track.pace = None, wait(random), 0.0, 1.0
    return repeats(rows, track, o['scale'], first=60)


def peckbot(room, o):
    """l01/mobys/peckbot.c. One that stays grounded stands."""
    if _set(o, 0x20A, 'h'):
        return stands(o, 4)
    return _random_flight(room, o, Track(room, 577, 0), springs(0.05, 0.3, 0.2), 4 * STEP, lambda random: 120, 3.0)


def robosquawker(room, o):
    """l13/mobys/robosquawker.c. One that likes the ground stands; one with a path flies along it, the nearest point first."""
    if _set(o, 0x20A, 'h'):
        return stands(o, 3)
    path = _set(o, 0x220)
    if path < 0:
        return _random_flight(room, o, Track(room, 63, 0), springs(0.03, 0.6, 0.09), 0.1, lambda random: random.integers(40, 121), 4.0,
                              6 * STEP2, 8 * STEP2)
    points, random, (x, y, z, yaw) = room.path(path)[:, :3], room.random(o), _placed(o)
    points = points + random.uniform(-0.2, 0.2, points.shape)
    z += 6.0
    at, rows, track, vt = int(np.linalg.norm(points - (x, y, z), axis=1).argmin()), [], Track(room, 63, 0), 0.0
    track.pace = 1 + 20 * 4 * STEP
    lap = np.linalg.norm(points - np.roll(points, 1, 0), axis=1).sum() / 4 * TICK
    passed = []
    for _tick in range(int(2.6 * lap) + 600):
        rows.append((x, y, z, 0.0, 0.0, yaw))
        track.step()
        dx, dy, dz = points[at] - (x, y, z)
        far = math.sqrt(dx * dx + dy * dy + dz * dz)
        vt, yaw = spring_turn(vt, yaw, heading(dx, dy), 0.018, 0.8, 0.09)
        if far <= 4 * STEP:
            at = (at + 1) % len(points)
            passed.append(len(rows))
        else:
            x, y, z = x + dx / far * 4 * STEP, y + dy / far * 4 * STEP, z + dz / far * 4 * STEP
    n = len(points)
    return repeats(rows, track, o['scale'], first=passed[0], last=passed[n]) if len(passed) > n else repeats(rows, track, o['scale'])


def commando(room, o):
    """shared/enemies/blarg_elite_commando.c: hangs in the air and bobs, and every 3 to 6 seconds moves to the other of the first two points of
    its path. One that comes with a transport is left out."""
    if _set(o, 0x128):
        return None
    random, (x, y, z, yaw), ticks = room.random(o), _placed(o), 36 * 60
    rates = [round(random.uniform(math.pi / 2, math.pi) * STEP * ticks / TURN) * TURN / ticks for _axis in range(3)]   # whole turns in the repeat
    phases, path = random.uniform(-math.pi, math.pi, 3), _set(o, 0x120)
    points = room.path(path)[:, :3] if path >= 0 else np.array([(x, y, z)])
    node = int(random.uniform(0, max(len(points) - 1, 0)))
    where, track, rows = np.array(points[node]), Track(room, 638, 0), []
    moving, left, v, home, last_leave = False, int(random.uniform(180, 360)), 0.0, node, ticks - 420
    for tick in range(ticks + 1):
        rows.append((*(where + 0.25 * np.sin(phases + np.array(rates) * tick)), 0.0, 0.0, yaw))
        track.step()
        left -= 1
        if not moving:
            must = tick == last_leave and node != home      # to be back where it began when the loop ends
            if path >= 0 and len(points) > 1 and (left <= 0 and tick < last_leave - 420 or must):
                node, moving, left, v = (node + 1) % 2, True, 180, 0.0
                off = wrapped(heading(*(points[node] - where)[:2]) - yaw)
                track.blend(1 if abs(off) < math.pi / 4 else 4 if off < 0 else 5, 20)
            continue
        way = points[node] - where
        far = float(np.linalg.norm(way))
        _value, v = approach(0.0, v, far, 4 * STEP2, 4 * STEP2, 5 * STEP)
        if far > 1e-6:
            where = where + way * min(v / far, 1.0)
        if far < 0.01 or left <= 0 and tick < last_leave:
            moving, left = False, int(random.uniform(180, 360))
            track.blend(0, 10)
        elif v < 2 * STEP and far < 0.5:
            track.blend(0, 30)
    return whole(closed(np.array(rows), 0, len(rows) - 1, 60), track, o['scale'])


def blarg_ship(room, o):
    """l11/ and l17/mobys/blarg_ship.c: chases a point that runs round the path with its group's number while it circles it, 8 to 12
    units away, and gets on at no more than 20 units a second. Its nose follows the path. How it flies is read from the level's program
    (``FUN_L11_0031a438``), which Lombyte does not have yet."""
    if _set(o, 0x88):
        return None
    points, random = room.path(o['group'])[:, :3], room.random(o)
    count = len(points)
    group = [other['index'] for other in room.objects if other['number'] == o['number'] and other['group'] == o['group'] and not _set(other, 0x88)]
    node = count // len(group) * group.index(o['index']) % count
    speed = random.choice((-1, 1)) * random.uniform(0.3, 0.5)
    angle, spin, radius = random.uniform(-math.pi, math.pi), random.choice((-1, 1)) * random.uniform(TURN / 6, TURN / 3) * STEP, random.uniform(8, 12)
    lap = count / abs(speed)
    laps = max(1, round(1500 / lap))
    ticks = round(lap * laps)
    speed = math.copysign(count * laps / ticks, speed)
    spin = math.copysign(max(1, round(abs(spin) * ticks / TURN)) * TURN / ticks, spin)
    at = node + speed * np.arange(2 * ticks + 1)
    i = np.floor(at).astype(int)
    share = (at - i)[:, None]
    a, b, c = (points[(i + k) % count] for k in range(3))
    ways = b - a, c - b
    yaws, climbs = ([f(way) for way in ways] for f in (lambda v: np.arctan2(v[:, 1], v[:, 0]),
                                                      lambda v: np.arctan2(v[:, 2], np.hypot(v[:, 0], v[:, 1]))))
    glide = lambda p, q: p + wrapped(q - p) * share[:, 0]
    yaw, climb = glide(*yaws), glide(*climbs)
    flat = np.stack([-np.sin(yaw), np.cos(yaw), np.zeros(len(yaw))], -1)
    ahead = np.stack([np.cos(yaw) * np.cos(climb), np.sin(yaw) * np.cos(climb), np.sin(climb)], -1)
    turn = (angle + spin * np.arange(len(at)))[:, None]
    targets = (a + ways[0] * share + radius * (flat * np.cos(turn) + np.cross(ahead, flat) * np.sin(turn))).tolist()
    if speed < 0:
        yaw, climb = yaw + math.pi, -climb
    (x, y, z), v, rows = points[node].tolist(), 0.0, []
    for tx, ty, tz in targets:
        rows.append((x, y, z))
        dx, dy, dz = tx - x, ty - y, tz - z
        far = math.sqrt(dx * dx + dy * dy + dz * dz)
        _value, v = approach(0.0, v, far, 10 * STEP2, 10 * STEP2, 20 * STEP)
        if far > 1e-6:
            step = min(v / far, 1.0)
            x, y, z = x + dx * step, y + dy * step, z + dz * step
    rows = np.concatenate([np.array(rows), np.zeros((len(rows), 1)), -climb[:, None], np.unwrap(yaw)[:, None]], axis=1)
    return repeats(rows, None, o['scale'], first=ticks, last=2 * ticks)


def sand_shark(room, o):
    """l02/mobys/sand_shark.c: swims about its place with its back out of the sand."""
    random, (hx, hy, z, yaw) = room.random(o), _placed(o)
    depth, floor, rows, track = room.words(0x16191C)[0], Floor(room, 1.0, 1.5), [], Track(room, 580, 12)
    ground = floor(hx, hy, z)
    x, y, z = hx, hy, z if ground is None else ground
    wide, off, left, vt, rise = math.radians(_set(o, 0x248, 'f')), 0.0, 0, 0.0, 0.0
    for tick in range(2600):
        rows.append((x, y, z - depth, 0.0, 0.0, yaw))
        track.step()
        vt, yaw = spring_turn(vt, yaw, heading(hx - x, hy - y) + off, 0.05, 0.3, 0.04)
        x, y = x + math.cos(yaw) * STEP, y + math.sin(yaw) * STEP
        if tick % CHECK == 0:
            ahead = floor(x, y, z)
            rise = 0.0 if ahead is None else (ahead - z) / CHECK
        z += rise
        left -= 1
        if left <= 0:
            off, left = random.uniform(-wide, wide), 60
    return repeats(rows, track, o['scale'], first=60, ground=(floor, -depth))


def wanders(room, o, path, first, slot, speed, turn, arrive, most, dip=None):
    """From one random point of a path to the next, steering slowly: l05/mobys/amoeboid.c on the ground, l05/mobys/sharkigator.c ``dip``
    under the path's first point."""
    points, random, (x, y, z, yaw) = room.path(path)[:, :3], room.random(o), _placed(o)
    at = first if first is not None else int(random.integers(0, len(points)))
    left, vt, rows, track, floor, rise = 600, 0.0, [], Track(room, o['number'], slot), Floor(room, 1.0, 1.0), 0.0
    if dip is not None:
        z = points[0][2] - dip
    for tick in range(4000):
        rows.append((x, y, z, 0.0, 0.0, yaw))
        track.step()
        px, py = points[at % len(points)][:2]
        vt, yaw = turned(vt, yaw, heading(px - x, py - y), turn * STEP2, turn * STEP2, most * STEP)
        if dip is None and tick % CHECK == 0:
            ground = floor(x, y, z)
            rise = 0.0 if ground is None else (ground - z) / CHECK
        x, y, z = x + math.cos(yaw) * speed * STEP, y + math.sin(yaw) * speed * STEP, z + rise
        left -= 1
        if math.hypot(px - x, py - y) < arrive or left <= 0:
            at, left = (at + int(random.integers(0, len(points)))) % len(points), 600
    return repeats(rows, track, o['scale'], first=120, high=3600, ground=(floor, 0.0) if dip is None else None)


def amoeboid(room, o):
    return wanders(room, o, _set(o, 0xB0), _set(o, 0xB4) if _set(o, 0xB4) >= 0 else None, 0, 4.0, math.pi / 3, 1.0, math.pi)


def sharkigator(room, o):
    """l05/mobys/sharkigator.c: at three units a second, half a unit under the water with its back."""
    return wanders(room, o, _set(o, 0x60), None, 1, 3.0, math.pi, 3.0, math.pi, dip=room.words(0x161388)[0] + 0.5)


def _within(x, y, points):
    """point_in_path_xy: whether a spot is inside the outline that a path's points make."""
    ax, ay = points[:, 0], points[:, 1]
    bx, by = np.roll(ax, -1), np.roll(ay, -1)
    crossed = (ay > y) != (by > y)
    return bool(np.count_nonzero(x < ax[crossed] + (y - ay[crossed]) / (by - ay)[crossed] * (bx - ax)[crossed]) & 1)


def pool_sharkigator(room, o):
    """l07/mobys/sharkigator.c: swims halfway between the ground and the water of its pool, straight on until what is 5.2 units ahead is
    outside its path or behind a wall, and rests now and then. It wades on the ground of one with low water, and sits in one with less."""
    ahead, wide = 5.2, 1.5       # how far ahead it looks, and the room it needs there
    path, water = _set(o, 0x110), _set(o, 0x118)
    if path < 0 or water < 0:
        return None
    points, random, (x, y, z, yaw) = room.path(path)[:, :2], room.random(o), _placed(o)
    high, low, raised = struct.unpack_from('<2fi', room.objects[water]['settings'])       # l07/mobys/water.c
    top, bottom, floor = high if raised else low, room.ground((x, y, z)), Floor(room, 1.0, 3.0)
    if top - bottom < 0.41:
        return stands(o, 9)
    wades = top - bottom <= 0.68
    # The sequences in which it rests and goes; its turning; how nearly it faces its way to speed up, and how little to slow down.
    rest, go, strength, damping, faces, slow = (3, 4, math.pi / 4, math.pi / 2, math.pi / 9, math.pi / 3) if wades else (
        0, 1, 1.7453293, 4.5378561, math.pi / 15, math.pi / 6)
    gain, brake, least, most = (3.0, 9.0, 1.0, 1.0) if wades else (6.0, 4.0, 3.0, 7.0)
    middle = points.mean(0)
    walls = Walls(room, (*middle, bottom), float(np.linalg.norm(points - middle, axis=1).max()) + ahead + wide)

    def free(angle):
        ax, ay = math.cos(angle), math.sin(angle)
        px, py = x + ax * ahead, y + ay * ahead
        if not _within(px, py, points):
            return False
        return walls.clear((x, y, z), (px + ax * wide, py + ay * wide, z)) and walls.clear((px - ay * wide, py + ax * wide, z),
                                                                                           (px + ay * wide, py - ax * wide, z))
    z, step = bottom if wades else (top + bottom) / 2, math.copysign(math.radians(20), random.random() - 0.5)
    target, vt, speed, vz, swims, left, rows, track = yaw, 0.0, 0.0, 0.0, False, int(random.integers(0, 120)), [], Track(room, 1059, rest)
    for tick in range(5400):
        rows.append((x, y, z, 0.0, 0.0, yaw))
        track.step()
        left -= 1
        if swims:
            vt, yaw = spring_turn(vt, yaw, target, strength * STEP2, damping * STEP2, strength * STEP)
            if tick % CHECK == 0 and not free(yaw):
                target = next((angle for angle in (yaw + step * k for k in range(1, 19)) if free(angle)), heading(*(middle - (x, y))))
            off = abs(wrapped(target - yaw))
            speed += gain * STEP2 if off < faces else -brake * STEP2 if off > slow else 0.0
            speed = max(least * STEP, min(most * STEP, speed))
            if left <= 0 and off < faces:
                swims, left = False, int(random.integers(60, 180))
                track.blend(rest, 10)
        else:
            speed *= 0.95
            if left <= 0:
                swims, left, target = True, int(random.integers(300, 500)), random.uniform(-math.pi, math.pi)
                track.blend(go, 10)
        x, y = x + math.cos(yaw) * speed, y + math.sin(yaw) * speed
        if tick % CHECK == 0:
            ground = floor(x, y, bottom)
            bottom = bottom if ground is None else ground
        z, vz = approach(z, vz, bottom if wades else (top + bottom) / 2, 15.0 * STEP2, 50.0 * STEP2, 8.0 * STEP)
    first = next((tick for tick in range(120, 2400) if _within(*rows[tick][:2], points)), 120)      # one is placed outside
    return repeats(rows, track, o['scale'], first=first, low=1200, high=5000, ground=(floor, 0.0) if wades else None)


def large_amoeboid(room, o):
    """shared/enemies/large_amoeboid.c: circles its place at half its speed, turning toward it."""
    (hx, hy, z, yaw), track, rows, vt = _placed(o), Track(room, o['number'], 1), [], 0.0
    x, y, v = hx, hy, _set(o, 0x23C, 'f') * 0.5 * STEP
    random = room.random(o)
    track.at = random.uniform(0, track.length)
    for _tick in range(3600):
        rows.append((x, y, z, 0.0, 0.0, yaw))
        track.step()
        vt, yaw = turned(vt, yaw, heading(hx - x, hy - y), 1.0471976 * STEP2, 1.0471976 * STEP2, math.pi * STEP)
        x, y = x + math.cos(yaw) * v, y + math.sin(yaw) * v
    return repeats(rows, track, o['scale'], first=600, low=600, high=2900, ground=(Floor(room, 1.0, 1.0), 0.0))


def darter(room, o):
    """l10/mobys/darter.c: from place to place 4 to 6 units from its home, or round a box at four units a second."""
    random, (hx, hy, hz, yaw), kind = room.random(o), _placed(o), _set(o, 0x174)
    track, rows, vt = Track(room, 1199, 3, random.uniform(0, lasts(room, 1199, 3)), 4.0), [], 0.0
    if kind == 2:
        top, most, every = room.box(_set(o, 0x194))[0][3, 2], *(_words_or(room, at, other) for at, other in ((0x161E0C, 3.0), (0x161E10, 3.0)))
        x, y, z, drop, left = hx, hy, top, random.uniform(0, most), 0
        for _tick in range(3600):
            rows.append((x, y, z, 0.0, 0.0, yaw))
            track.step()
            vt, yaw = spring_turn(vt, yaw, heading(hx - x, hy - y), 0.02, 0.3, math.pi / 4 * STEP)
            x, y, z, left = x + math.cos(yaw) * 4 * STEP, y + math.sin(yaw) * 4 * STEP, toward(z, top - drop, 2 * STEP), left - 1
            if left <= 0:
                drop, left = random.uniform(0, most), int(every * 60 * random.uniform(0.75, 1.25))
        return repeats(rows, track, o['scale'], first=600, low=600, high=2900)
    low, high = room.words(0x161E04)[0], room.words(0x161E08)[0]
    x, y, z, goal, wait, v = hx, hy, hz + 2, (hx, hy, hz), 1, 0.0
    for _tick in range(3000):
        rows.append((x, y, z, 0.0, 0.0, yaw))
        track.step()
        if wait:
            wait -= 1
            if not wait:
                goal, v = _free(room, (hx, hy, hz + 2), 9, lambda: (*np.add((hx, hy), around(random, 4.0, 6.0)), hz + random.uniform(low, high))), 0.0
            continue
        dx, dy, dz = goal[0] - x, goal[1] - y, goal[2] - z
        far, target = math.sqrt(dx * dx + dy * dy + dz * dz), heading(dx, dy)
        vt, yaw = turned(vt, yaw, target, 25.132742 * STEP2, 25.132742 * STEP2, 50.265484 * STEP)
        if abs(wrapped(target - yaw)) < math.pi / 4:
            _value, v = approach(0.0, v, far, 20 * STEP2, 20 * STEP2, 20 * STEP)
            step = min(v / max(far, 1e-6), 1.0)
            x, y, z = x + dx * step, y + dy * step, z + dz * step
        else:
            v = 0.0
        if far < 0.1:
            wait = int(random.uniform(30, 90))
    return repeats(rows, track, o['scale'], first=30)


def _words_or(room, at, other):
    try:
        return room.words(at)[0]
    except (ValueError, struct.error):
        return other


def helicopter(room, o):
    """l12/mobys/helicopter.c: round its path in straight lines, from the last point to the first at once; it leans into the bends."""
    points = room.path(_set(o, 0x74))[:, :3]
    count, step = len(points), room.words(0x1619A8)[0] * STEP
    lean, smooth = room.words(0x1619AC)[0], room.words(0x1619B0)[0]
    node = min(max(_set(o, 0xA0), 0), count - 1)
    (x, y, z), roll, yaw, rows, jumps = points[node].tolist(), 0.0, float(o['rotation'][2]), [], []
    ways = np.roll(points, -1, 0) - points
    lengths, headings = np.maximum(np.linalg.norm(ways, axis=1), 1e-6), np.arctan2(ways[:, 1], ways[:, 0])
    while len(jumps) < 3 and len(rows) < 40000:
        rows.append((x, y, z, roll, math.pi / 6, yaw))
        bend = wrapped(headings[node - 1] - headings[node]) / lengths[node - 1]
        roll += wrapped(bend * lean - roll) / smooth
        after = (node + 1) % count
        px, py, pz = points[after]
        if math.dist((x, y, z), (px, py, pz)) < step:
            node = after
            if after == count - 1:
                x, y, z = points[0].tolist()
                jumps.append(len(rows))
        dx, dy, dz = px - x, py - y, pz - z
        far = max(math.sqrt(dx * dx + dy * dy + dz * dz), 1e-6)
        x, y, z = x + dx / far * step, y + dy / far * step, z + dz / far * step
        yaw += wrapped(heading(dx, dy) - yaw) / smooth
    first, last = jumps[1], jumps[2]
    rows = np.array(rows)
    rows[:, 3:] = np.unwrap(rows[:, 3:], axis=0)
    made = ambient.along_ticks(rows[:, :3], rows[:, 3:], first, last, o['scale'])
    begin = (len(rows[:jumps[0]]) and (last - first - jumps[0]) % (last - first)) / TICK
    return Walks(made.seconds, made.place, begin, [(made.seconds, made.seconds)])


INTERCEPTOR_LAMP = 2, 3       # the joints of the class's points 0 and 1, which its code turns


def interceptor(room, o):
    """l14/mobys/blarg_heavy_interceptor.c: pulled by a spring after a point on its path, which is as far along as its search light is on the
    light's path; there and back on an open one. It bobs, and turns away by a fixed angle at times. ``aims``: times -> (n, 3), where its
    light falls; the lamp turns there (``update_blarg_heavy_interceptor_aim_transforms``)."""
    way, light = room.path(_set(o, 0x74))[:, :3], room.path(_set(o, 0x78))[:, :3]
    loop, speed, share = _set(o, 0x8A, 'h'), abs(_set(o, 0x168, 'f')), _set(o, 0x210, 'f')
    pull, damp = room.words(0x1613A0)[0], room.words(0x1613A4)[0]
    rise, rise_rate, sway, first_rate, second_rate = room.words(0x1613A8, '5f')
    every, off, gain, brake, _snap = room.words(0x1613BC, 'i4f')

    def ends(points):
        ring = np.concatenate([points, points[:1]]) if loop else points
        lengths = np.linalg.norm(np.diff(ring, axis=0), axis=1)
        return ring, np.concatenate([[0.0], np.cumsum(lengths)]), np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
    ring, marks, whole_way = ends(way)
    _lights, light_marks, whole_light = ends(light)
    if speed <= 0 or min(whole_light, whole_way) < 0.01:
        return None      # it hangs where it is
    round_ = light_marks[-1] if loop else 2 * whole_light
    lap = max(60, round(round_ / speed))
    laps = math.ceil(2 * every / lap)     # room for two turns
    ticks = np.arange((laps + 1) * lap + 1)
    along = share * whole_light + ticks * (round_ / lap)
    along = np.mod(along, round_)
    along = along if loop else whole_light - np.abs(along - whole_light)
    at = np.mod(along / whole_light * whole_way, marks[-1]) if loop else along / whole_light * whole_way
    targets = np.stack([np.interp(at, marks, ring[:, k]) for k in range(3)], -1)
    turns = [max(1, round(abs(rate) * lap / TURN)) * TURN / lap for rate in (rise_rate, first_rate, second_rate)]
    a, b, c = (rate * ticks for rate in turns)
    places = _trails(targets, pull, damp, rise * np.sin(a))
    random, yaw, vt, yaws, count = room.random(o), float(o['rotation'][2]), 0.0, [], max(2, round(laps * lap / every))
    ways = random.choice((-1, 1), count)
    while abs(wrapped(ways.sum() * off)) > 0.1 and count < 100:      # so that the repeat ends turned as it began
        ways = random.choice((-1, 1), count)
    aims = yaw + off * np.cumsum(ways)
    for tick in ticks:
        yaws.append(yaw)
        vt += gain * wrapped(aims[int(tick * count / (laps * lap)) % count] - yaw) - brake * vt
        yaw += vt
    rows = np.concatenate([places, (sway * np.sin(b) * np.sin(c))[:, None], (sway * np.sin(b) * np.cos(c))[:, None], np.array(yaws)[:, None]], 1)
    found, last = repeats(rows, None, o['scale'], first=lap, last=(laps + 1) * lap), (laps + 1) * lap
    spots = light if not loop else np.concatenate([light, light[:1]])
    lit = _trails(np.stack([np.interp(along, light_marks, spots[:, k]) for k in range(3)], -1), pull, damp)[lap:last + 1]
    grid = np.arange(len(lit))
    found = Aims(found.seconds, found.place, found.start, found.gone)
    found.plays, found.joints = (0, 0.0, 1.0), INTERCEPTOR_LAMP
    found.aims = lambda times: np.stack([np.interp(np.asarray(times) * TICK, grid, row) for row in lit.T], -1)
    return found


def _trails(targets, pull, damp, bob=None):
    """(n, 3): what springs pull after ``targets``, a row a tick. ``bob``: how far it is lifted at each, which the springs feel too."""
    position, speed, out, lift = targets[0].tolist(), [0.0, 0.0, 0.0], [], 0.0
    for tick, target in enumerate(targets.tolist()):
        out.append(tuple(position))
        for k in range(3):
            speed[k] += pull * (target[k] - position[k]) - damp * speed[k]
            position[k] += speed[k]
        if bob is not None:
            position[2] += bob[tick] - lift
            lift = bob[tick]
    return np.array(out)


# -- those that turn, bob or slide -------------------------------------------------------------------------

def _spinning(room, o, rates, position=None, scale=None):
    """Turns about its axes at ``rates`` (radians a second), each a whole number of turns in the repeat."""
    seconds, turns = ambient.together([rate for rate in rates if rate])
    turns, signs, spins = list(turns), np.sign(rates), np.zeros(3)
    for axis, rate in enumerate(rates):
        if rate:
            spins[axis] = turns.pop(0) * TURN / seconds * signs[axis]
    base, place_at = np.array(o['rotation'], np.float64), np.array(o['position'] if position is None else position, np.float64)

    def place(times):
        return np.repeat(place_at[None], len(times), 0), base + times[:, None] * spins, o['scale'] if scale is None else scale
    return Moves(seconds, place)


def thief_mine(room, o):
    """shared/enemies/bolt_thief_mine.c: tumbles 0.7 over the ground. The game draws its three rates at random."""
    random, (x, y, z) = room.random(o), o['position']
    rates = [random.uniform(low, 2 * low) * TICK for low in (0.010471975, 0.006981317, 0.0034906585)]
    return _spinning(room, o, rates, (x, y, room.ground((x, y, z)) + 0.7))


def homing_mine(room, o):
    """l07/mobys/homing_mine.c: one turn a second."""
    return ambient.spins(o, TURN)


def bolt_grabber(room, o):
    """l15/mobys/bolt_grabber.c: a unit over its place, a quarter turn a second."""
    x, y, z = o['position']
    return ambient.spins(o, math.pi / 2, position=(x, y, z + 1))


def path_mine(room, o):
    """l14/mobys/mine.c: tumbles round its path, at random this way or that, pulled by a spring."""
    random, points = room.random(o), room.path(_set(o, 0x60))
    if random.integers(2):
        points = np.roll(points[::-1], 1, 0)
    ring = np.concatenate([points, points[:1]])[:, :3]
    marks = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(ring, axis=0), axis=1))])
    lap = round(marks[-1] / room.words(0x161C44)[0] * TICK)
    laps = max(1, round(1200 / lap))
    way = np.arange((laps + 1) * lap + 1) % lap / lap * marks[-1]
    places = _trails(np.stack([np.interp(way, marks, ring[:, k]) for k in range(3)], -1), 0.02, 0.2)
    rates = [random.uniform(low, 2 * low) for low in (0.05235988, 0.034906585, 0.017453292)]
    turns = np.array([max(1, round(rate * lap * laps / TURN)) * TURN / (lap * laps) for rate in rates])
    rows = np.array(o['rotation'], np.float64) + np.arange(len(places))[:, None] * turns
    return begun(ambient.along_ticks(places, rows, lap, lap + lap * laps, o['scale']), points[0, :3])


def mine_train(room, o):
    """l07/mobys/mine_group.c, mine.c: the mines of a group follow each other round a path at a fixed distance."""
    leader = next((other for other in room.objects if other['number'] == 871 and _set(other, 0x74) == o['group']), None)
    if leader is None or _set(leader, 0x70) < 0:
        return None
    points, speed, apart = room.path(_set(leader, 0x70))[:, :3], _set(leader, 0x7C, 'f'), _set(leader, 0x80, 'f')
    members = [other for other in room.objects if other['number'] == 1112 and other['group'] == o['group']][:_set(leader, 0x78)]
    lengths = np.linalg.norm(np.roll(points, -1, 0) - points, axis=1)
    marks, ring = np.concatenate([[0.0], np.cumsum(lengths)]), np.concatenate([points, points[:1]])
    lap = round(marks[-1] / abs(speed) * TICK)
    begin = int(np.linalg.norm(points - leader['position'], axis=1).argmin())
    way = np.mod(math.copysign(marks[-1] / lap, speed) * np.arange(2 * lap + 1), marks[-1])
    places, yaw, vt, rows = np.stack([np.interp(way, marks, ring[:, k]) for k in range(3)], -1), None, 0.0, []
    for tick, (x, y, z) in enumerate(places):
        px, py, _pz = places[tick - 1] if tick else places[-2]
        aim = heading(x - px, y - py)
        yaw = aim if yaw is None else yaw
        vt, yaw = turned(vt, yaw, aim, TURN * STEP2, math.pi * STEP, TURN * STEP)
        rows.append((x, y, z, 0.0, 0.0, yaw))
    rows = closed(np.array(rows), lap, 2 * lap, 60)
    found, sign = {}, math.copysign(1, speed)
    for i, member in enumerate(members):
        made = ambient.along_ticks(rows[:, :3], rows[:, 3:], 0, lap, member['scale'])
        along = marks[begin] + (i * apart if i else float(np.linalg.norm(points[0] - points[begin])))
        made.start = along * sign / marks[-1] % 1.0 * made.seconds
        found[member['index']] = made
    return found


def floating_mine(room, o):
    """l17/mobys/floating_mine.c"""
    high, rate = room.words(0x161D2C, '2f')
    return ambient.sways(room, o, [(2, high, math.radians(rate))])


def rocket_attacker(room, o):
    """l13/mobys/hovering_rocket_attacker.c: sways a unit about its place, half a unit up and down, and rocks; faces Ratchet's start. The
    rates are the game's own; the two slow ones repeat after a whole number of turns."""
    x, y, z = o['position']
    random = room.random(o)
    sway = 1.39626336, 0.314159274, 0.366519153
    # one phase each drives a sway and the rocking, so both come from the same angle: 7 and 6 slow turns in 120 and 27 quick ones
    seconds = 120.0
    rates = np.array([round(rate * seconds / TURN) * TURN / seconds for rate in sway])
    phases = random.uniform(-math.pi, math.pi, 3)
    yaw = _facing(room, o)

    def place(times):
        up, one, two = (phases + times[:, None] * rates).T
        positions = np.stack([x + np.sin(one), y + np.sin(two), z + 1 + 0.5 * np.sin(up)], -1)
        rock = 0.104719758 * np.sin(one)
        return positions, np.stack([rock * np.sin(two), rock * np.cos(two), np.full(len(times), yaw)], -1), o['scale'] * 0.75
    return Moves(seconds, place)


def _facing(room, o):
    """The way from an object to where the level starts Ratchet."""
    if room.start is None:
        return float(o['rotation'][2])
    return heading(room.start[0] - o['position'][0], room.start[1] - o['position'][1])


def turret(room, o):
    """l07/mobys/machinegun_turret.c: swings between two things at an even speed, or all the way round and back."""
    x, y, z = o['position']
    ways = [None if _set(o, at) < 0 else heading(*(b - a for a, b in zip((x, y), room.objects[_set(o, at)]['position'])))
            for at in (0x70, 0x74)]
    first = (0.0 if ways[0] is None else ways[0]) % TURN
    wide = TURN if ways[1] is None else (ways[1] % TURN - first) % TURN
    rate = math.radians(_set(o, 0x78, 'f'))
    if not rate or not wide:
        raise ValueError('it does not swing')
    seconds = 2 * wide / rate

    def place(times):
        turned_ = first + wide - np.abs(times * rate - wide)
        return np.repeat([[x, y, z]], len(times), 0), np.stack([0 * times, 0 * times, turned_], -1), o['scale']
    found = Walks(seconds, place)
    found.plays = 1, 0.0, 1.0
    return found


def armed_transport(room, o):
    """shared/enemies/armed_transport.c: one without a path hangs in the air, bobs and faces Ratchet's start."""
    if _set(o, 0xD8) >= 0:
        return None
    rate, high = room.words(0x161D88, '2f') if room.number == 16 else (90.0, 0.6)   # l18 keeps them elsewhere; the running level bobs alike
    return ambient.sways(room, o, [(2, high, math.radians(rate))], rotation=(0.0, 0.0, _facing(room, o)))


def spiderbot(room, o):
    """shared/enemies/spiderbot.c: walks on a rail: round a wheel, to and fro on half of one, or along a line."""
    mode, (radius, phase, _axis, speed) = _set(o, 0x20), struct.unpack_from('<4f', o['settings'], 0x24)
    x, y, z, yaw = _placed(o)
    if not radius or not speed:
        return None
    ticks = max(2, round(abs(TURN * radius / speed) * TICK))
    angles = phase * math.pi / 180 + math.copysign(TURN / ticks, speed / radius) * np.arange(ticks + 1)
    level = np.array([math.cos(yaw + math.pi / 2), math.sin(yaw + math.pi / 2)])   # across the wheel's axis
    if mode == 0 or mode >= 3:
        arc = angles if mode == 0 else np.cos(angles) * math.pi / 2 + (math.pi / 2 if mode == 4 else 0.0)
        arm = radius if mode == 0 else -radius
        places = np.stack([x + level[0] * arm * np.sin(arc), y + level[1] * arm * np.sin(arc), z + arm * np.cos(arc)], -1)
        turns = np.stack([0 * arc, (math.pi if mode == 0 else 0.0) - arc, np.full(len(arc), yaw + math.pi / 2)], -1)
        paces = np.full(ticks, speed / 1.5) if mode == 0 else np.diff(arc) * radius / (STEP * 1.5)
    else:
        way = np.cos(angles) * radius
        line = np.array([0.0, 0.0, 1.0]) if mode == 2 else np.array([math.cos(yaw), math.sin(yaw), 0.0])
        places = np.array([x, y, z]) + way[:, None] * line
        turns, paces = np.repeat([o['rotation']], len(way), 0), np.diff(way) / (STEP * 1.5)
    track = Track(room, 123, 0)
    for pace in [*paces, 0.0]:
        track.pace = pace
        track.step()
    return whole(np.concatenate([places, turns], 1), track, o['scale'])


def seeker(room, o):
    """shared/enemies/seeker.c: floats half a unit over the ground and faces Ratchet's start."""
    x, y, z = o['position']
    ground, random = Floor(room, 0.5, 8.0)(x, y, z), room.random(o)
    return stands(o, 1, random.uniform(0, lasts(room, 52, 1)), random.uniform(0.95, 1.05), 0.5, (x, y, z if ground is None else ground + 0.5),
                  (0.0, 0.0, _facing(room, o)))


def hovering_helicopter(room, o):
    """shared/enemies/blarg_helicopter.c: hangs at the start of its path until Ratchet comes, and bobs."""
    x, y, z = room.path(_set(o, 0x24C))[0, :3]

    def place(times):
        return np.stack([0 * times + x, 0 * times + y, z + 0.17 * (np.cos(times * math.pi) - 1)], -1), np.repeat([o['rotation']], len(times), 0), o['scale']
    return Moves(2.0, place)


# -- those that stand --------------------------------------------------------------------------------------

def plays(slot, scale=None):
    """One that stands and plays the sequence that its code sets."""
    return lambda room, o: stands(o, slot, scale=scale)


def snapper(room, o):
    """l06/mobys/alien_snapper.c: one with a box to watch crouches; the others stand up and face Ratchet's start."""
    return stands(o, 0) if _set(o, 0x1C0) >= 0 else stands(o, 2, rotation=(0.0, 0.0, _facing(room, o)))


def at_path(at, slot=None, along=True):
    """One that waits at the first point of the path its setting names, looking along it or as it is placed."""
    def rule_(room, o):
        if _set(o, at) < 0:
            return None if slot is None else stands(o, slot)
        points = room.path(_set(o, at))[:, :3]
        turned_ = heading(*(points[1] - points[0])[:2]) if along and len(points) > 1 else float(o['rotation'][2])
        return stands(o, slot or 0, position=points[0], rotation=(*o['rotation'][:2], turned_))
    return rule_


def thief(room, o):
    """l08/mobys/bolt_thief.c: at the start of its path, turned as it is placed."""
    return stands(o, 1, position=room.path(_set(o, 0x220))[0, :3])


def robot_dog(room, o):
    """l03/mobys/robot_dog.c: lies at the start of its path; one that waits for a partner stands."""
    return stands(o, 0) if _set(o, 0x270) < 0 <= _set(o, 0x248) else at_path(0x270, 1)(room, o)


def veldin_robot(room, o):
    """l00/mobys/veldin_robot_enemy.c: at the start of its path it fidgets, once in four rounds of its idle; one without a path does so
    every other round and faces Ratchet's start."""
    path, random, track = _set(o, 0x1B8), room.random(o), Track(room, 1440, 1)
    track.at = random.uniform(0, track.length)
    for _tick in range(1500):
        track.step()
        if track.wrapped:
            track.blend(2 if random.random() < (0.25 if path >= 0 else 0.5) else 1, 20, again=True)
    found = stands(o, 1, position=room.path(path)[0, :3]) if path >= 0 else stands(o, 1, rotation=(0.0, 0.0, _facing(room, o)))
    found.plays, found.span = track.rows, (0, len(track.rows) - 1)
    return found


def woodcut_bot(room, o):
    """l04/mobys/woodcut_bot.c: one that its settings give a tree chops at it; the others idle, and do something else once in six rounds."""
    random = room.random(o)
    if o['settings'][0x3C0]:
        return stands(o, 12, random.uniform(0, lasts(room, 563, 12)), random.uniform(0.8, 1.2))
    track = Track(room, 563, 0, random.uniform(0, lasts(room, 563, 0)))
    for _tick in range(3000):
        track.step()
        if track.wrapped:
            track.blend(1 if random.random() < 1 / 6 else 0, 20, again=True)
    found = stands(o, 0)
    found.plays, found.span = track.rows, (0, len(track.rows) - 1)
    return found


def waiting(room):
    """The rows of the objects that only show later: they stay as they are."""
    if 'waiting' not in room.kept:
        from nwo.games.ps2 import hidden
        room.kept['waiting'] = hidden.placed(room)
    return room.kept['waiting']


def rule(room, o):
    """What ``ambient.Room`` asks: the rule of an object's class, None without one or while the object waits."""
    found = RULES.get(o['number'])
    return found if found and o['index'] not in waiting(room) else None


RULES = {
    # on the ground
    749: horny_toad, 827: frog, 1246: puffoid, 623: extermibot, 612: constructorbot, 238: anklebiter, 44: sentrybots,
    625: extermitank, 1454: rocket_tank, 253: bomber_tank, 123: spiderbot,
    # in the air and in the water
    1319: blarg_ship, 1843: blarg_ship, 252: scoutbot, 638: commando, 63: robosquawker, 577: peckbot, 1199: darter, 336: helicopter,
    8: interceptor, 580: sand_shark, 133: amoeboid, 35: sharkigator, 1059: pool_sharkigator,
    572: large_amoeboid, 865: large_amoeboid, 866: large_amoeboid,
    # in place
    1112: mine_train, 933: thief_mine, 1110: homing_mine, 643: path_mine, 835: floating_mine, 101: rocket_attacker, 1126: turret,
    1356: armed_transport, 1388: bolt_grabber, 52: seeker, 631: hovering_helicopter,
    # standing
    28: at_path(0x240, along=False), 578: at_path(0x134, along=False),      # the plasmabot and the mine layer; compared with the running levels only
    1048: snapper, 452: thief, 1401: plays(4), 573: robot_dog, 1440: veldin_robot, 563: woodcut_bot,
    574: at_path(0x290),     # l03/mobys/kerwan_path_enemy.c
    1202: ambient.sized(0.8), 1231: ambient.sized(2.0), 1262: ambient.sized(2.5),   # l10/mobys/toxic_crab.c, l11/mobys/psytcopus.c, l13/mobys/blarg_space_commando.c
}
