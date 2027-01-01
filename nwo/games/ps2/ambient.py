"""What a Ratchet & Clank level's placed objects do while nobody plays: the traffic, the animals, fans and platforms that move by
themselves, and where the game puts an object when its level starts.

The rules are hand translations of the classes' update functions as Lombyte (GPL-3.0) decompiled them for the same disc; each names
its file. The numbers come from the object's own settings and the paths of the level's gameplay file, constants from the functions.
What needs the player is left where it waits: ``Still``. Lifts, doors and shuttles that a mission sets going are where the
game has them once it is done (``mission``), and every bridge is out, also one that only a player's crank or switch moves. What the browser adds is said where it is added: a random start is drawn
from a fixed seed, and what turns or swings at rates that share no period repeats after the nearest number of whole turns.

Coordinates are the games': Z up, front +X, turns in radians about X, Y and Z (applied in that order).
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field

import numpy as np

from nwo.games.ps2 import effects, hidden as waiting, liquids, world

TICK = 60.0            # updates a second
PATHS, CUBOIDS, CYLINDERS = 0x70, 0x60, 0x68   # the gameplay file's words that point to its paths, its boxes and its cylinders
TOLERANCE = 0.03       # units a surface may be off between two keys
MOST_KEYS = 24000      # keys of one movement
STEPS = (60, 45, 30, 20, 15, 12, 10, 8, 6, 5, 4, 3, 2, 1)   # ticks between two keys, the longest that is good enough is taken
GONE_STEPS = 6         # the same for what leaves and comes back: it fades within one
TURN = 2 * math.pi
LONGEST = 240.0        # seconds within which unrelated swings have to come round together


# -- movements ---------------------------------------------------------------------------------------------

@dataclass
class Still:
    """An object the level's start puts somewhere else, or hides."""
    position: tuple
    rotation: tuple
    scale: float = 1.0
    hidden: bool = False
    mirrored: bool = False           # flag 0x8000: the model's second axis turned around

    def columns(self):
        found = world.euler_columns(np.array([self.position]), np.array([self.rotation]), np.array([self.scale]))[0]
        if self.mirrored:
            found[1] *= -1
        return found


@dataclass
class Moves:
    """A movement that repeats after ``seconds``. ``place``: times (n,) in 0 .. seconds -> positions (n, 3), rotations (n, 3), scales
    (n,) or one. ``start``: where in it the object is when the level starts. ``gone``: [(from, to)] times when it is not drawn; a
    jump is an empty span."""
    seconds: float
    place: object
    start: float = 0.0
    gone: list = field(default_factory=list)

    def sample(self, times):
        """(n, 4, 4) columns at the times."""
        positions, rotations, scales = self.place(np.asarray(times, np.float64))
        columns = world.euler_columns(positions, rotations, np.broadcast_to(np.asarray(scales, np.float64), (len(positions),)))
        return columns

    def columns(self):
        """Where the object is when the level starts, or first in sight."""
        columns = self.sample([self.start])
        return columns[0]

    def track(self, matrix, reach):
        """(matrices (F, 3, 4) in the model's own space, keys a second, the first key) for an instance drawn with ``matrix`` (16,): the
        viewer's row matrix."""
        keys, rate = self.keys(reach)
        matrix = np.array(matrix, np.float64).reshape(4, 4)
        matrix[:, 3] = 0, 0, 0, 1    # the viewer keeps other things there
        own = world.rows(keys).reshape(-1, 4, 4) @ np.linalg.inv(matrix)
        return own.transpose(0, 2, 1)[:, :3], rate, self.start * rate

    def keys(self, reach=3.0):
        """((F, 4, 4) columns of evenly spaced keys, keys a second): the fewest that keep a point ``reach`` from the middle within
        the tolerance."""
        ticks = max(2, round(self.seconds * TICK))
        dense = self.sample(self.seconds * np.arange(ticks) / ticks)
        for step in STEPS:
            count = max(2, round(ticks / step))
            if count > MOST_KEYS and step > 1:
                continue
            if self.gone and step > GONE_STEPS:
                continue
            keys = dense if count == ticks else self.sample(self.seconds * np.arange(count) / count)
            hide = self._hidden(count)
            if count == ticks:
                break
            at = np.arange(ticks) * (count / ticks)
            low = np.minimum(at.astype(int), count - 1)
            high, share = (low + 1) % count, (at - low)[:, None, None]
            seen = ~(hide[low] | hide[high])
            off = (keys[low] + (keys[high] - keys[low]) * share - dense)[seen]
            if not len(off) or np.linalg.norm(off[:, 3, :3], axis=1).max() + reach * np.abs(off[:, :3, :3]).max() <= TOLERANCE:
                break
        keys = keys.copy()
        keys[hide, :3, :3] = 0.0
        return keys, count / self.seconds

    def _hidden(self, count):
        """Which of ``count`` keys are not drawn: those in a gap, and the two on both sides of a jump."""
        hide, step = np.zeros(count, bool), self.seconds / count
        for low, high in self.gone:
            first, last = math.ceil(low / step - 1e-6) - 1, math.ceil(high / step - 1e-6)
            hide[np.arange(first, last + 1) % count] = True
        return hide


@dataclass
class Carried(Moves):
    """An object fixed to one that moves: ``place`` gives the bearer's columns, ``offset`` its place in them."""
    offset: np.ndarray = None

    def sample(self, times):
        return self.offset @ self.place(np.asarray(times, np.float64))


def carried(o, bearer, movement):
    """``o`` riding on ``bearer``, as it stands on it where the level places both."""
    columns = [_columns(thing) for thing in (o, bearer)]
    return Carried(movement.seconds, movement.sample, movement.start, movement.gone, offset=columns[0] @ np.linalg.inv(columns[1]))


def _columns(o):
    return world.euler_columns(*(np.array([o[k]], np.float64) for k in ('position', 'rotation')), np.array([o['scale']]))[0]


def along_ticks(positions, rotations, first, last, scales=1.0, **more):
    """The ``Moves`` of a simulated lap: rows a tick, the lap from tick ``first`` to ``last`` (both may lie between two ticks)."""
    positions, turns = np.asarray(positions, np.float64), np.unwrap(np.asarray(rotations, np.float64), axis=0)
    rows, grid = np.concatenate([positions, turns], axis=1), np.arange(len(positions))
    scales = np.asarray(scales, np.float64)

    def place(times):
        at = first + times * TICK
        got = np.stack([np.interp(at, grid, row) for row in rows.T], -1)
        return got[:, :3], got[:, 3:], np.interp(at, grid, scales) if scales.ndim else scales
    return Moves((last - first) / TICK, place, **more)


def spins(o, rate, axis=2, position=None, rotation=None):
    """A steady turn about one axis, ``rate`` radians a second."""
    position, rotation = (np.array(v, np.float64) for v in (o['position'] if position is None else position,
                                                             o['rotation'] if rotation is None else rotation))

    def place(times):
        turned = np.repeat(rotation[None], len(times), 0)
        turned[:, axis] += rate * times
        return np.repeat(position[None], len(times), 0), turned, o['scale']
    return Moves(TURN / abs(rate), place)


def steps(o, stops):
    """A movement in stages: ``stops`` [(seconds, offset (3,) from the object's place)], straight lines between them."""
    at, offsets = np.array([s[0] for s in stops], np.float64), np.array([s[1] for s in stops], np.float64)

    def place(times):
        moved = np.stack([np.interp(times, at, column) for column in offsets.T], -1)
        return np.array(o['position']) + moved, np.repeat(np.array([o['rotation']], np.float64), len(times), 0), o['scale']
    return Moves(at[-1], place)


def together(rates):
    """(seconds, whole turns of each rate (radians a second) in them): the shortest time in which every turn count is within half a
    percent of a whole one; the nearest to that where nothing under ``LONGEST`` is."""
    rates, best = np.abs(np.asarray(rates, np.float64)) / TURN, None
    for turns in range(1, int(LONGEST * rates[0]) + 2):
        seconds = turns / rates[0]
        whole = np.maximum(np.rint(rates * seconds), 1)
        off = np.abs(whole / (rates * seconds) - 1).max()
        if best is None or off < best[0]:
            best = off, seconds, whole
        if off < 0.005:
            break
    return best[1], best[2]


def sways(room, o, swings, scale=None, position=None, rotation=None, product=None):
    """An object that swings in place. ``swings``: [(axis: 0-2 the position's, 3-5 the turn's, amplitude, radians a second)], sines
    that start at random. ``product`` (amplitude, two rates): ``update_moby_rotation_oscillation``, whose turns about X and Y are
    the product of two sines and of a sine and a cosine."""
    rates = [rate for _axis, _amplitude, rate in swings] + list(product[1:] if product else ())
    seconds, turns = together(rates)
    phases = room.random(o).uniform(0, TURN, len(rates))
    base = np.concatenate([o['position'] if position is None else position, o['rotation'] if rotation is None else rotation]).astype(np.float64)
    scale = o['scale'] if scale is None else scale

    def place(times):
        angles = times[:, None] / seconds * turns * TURN + phases
        rows = np.repeat(base[None], len(times), 0)
        for (axis, amplitude, _rate), angle in zip(swings, angles.T):
            rows[:, axis] += amplitude * np.sin(angle)
        if product:
            a, b = angles.T[-2:]
            rows[:, 3], rows[:, 4] = product[0] * np.sin(a) * np.sin(b), product[0] * np.sin(a) * np.cos(b)
        return rows[:, :3], rows[:, 3:], scale
    return Moves(seconds, place)


# -- the game's helpers ------------------------------------------------------------------------------------

def wrapped(angle):
    return (angle + math.pi) % TURN - math.pi


def spring_turn(speed, angle, target, strength, damping, most):
    """(speed, angle) after a tick of shared/math/interpolation/spring_turn.c."""
    left = wrapped(target - angle)
    speed += strength * max(-1.0, min(1.0, left / 0.15707964)) - damping * speed
    if most:
        speed = max(-most, min(most, speed))
    speed = max(-abs(left), min(abs(left), speed))
    return speed, angle + speed


def approach(value, speed, target, gain, brake, most):
    """(value, speed) after a tick of math/interpolation/advance_accelerated_scalar.c."""
    left = target - value
    toward = lambda want, step: speed + max(-step, min(step, want - speed))
    if speed * left >= 0 and left:
        stop = speed * speed / brake * 0.5
        if abs(left) < stop:
            speed = toward(0.0, brake if stop < abs(left) + abs(speed) else brake * 1.1)
        else:
            want = min(most, math.sqrt(2 * brake * abs(left)))
            speed = toward(math.copysign(want, left), gain)
        return (value + speed, speed) if abs(speed) < abs(left) else (target, speed)
    speed = toward(0.0, brake)
    return value + speed, speed


def camera_path(points, at, loop=True):
    """(positions, rotations (n, 3), the points' fourth number) along straight stretches between ``points`` (N, 4), the turns gliding
    into the next stretch's over each: math of camera/sample_camera_path.c. ``at``: the point's number plus the share."""
    count, at = len(points), np.asarray(at, np.float64)
    i = np.floor(at).astype(int)
    ends = np.zeros(len(at), bool)
    if not loop:
        ends = i >= count - 2
        i = np.where(ends, count - 2, i)
    share = np.where(ends, np.minimum(at - i, 1.0), at - i)
    a, b, c = (points[(i + k) % count] for k in range(3))
    first, second = b[:, :3] - a[:, :3], c[:, :3] - b[:, :3]
    second = np.where(ends[:, None], first, second)
    heading, climb = (lambda v: np.arctan2(v[:, 1], v[:, 0])), (lambda v: np.arctan2(v[:, 2], np.hypot(v[:, 0], v[:, 1])))
    glide = lambda x, y: x + (np.mod(y - x + math.pi, TURN) - math.pi) * share
    lean = np.where(ends, 0.0, a[:, 3]), np.where(ends, 0.0, b[:, 3])
    rotations = np.stack([np.zeros(len(at)), -glide(climb(first), climb(second)), glide(heading(first), heading(second))], -1)
    return a[:, :3] + first * share[:, None], rotations, -glide(*lean)


def along(points, speed, share, scale, loop=True, nod=1.0, lift=0.0, lean=False):
    """Flying along straight stretches by ``camera_path``: ``speed`` units a second on the first stretch, and every other takes as
    long as that. Without ``loop`` it waits at the last point and starts again at the first."""
    seconds = len(points) * float(np.linalg.norm(points[1, :3] - points[0, :3])) / speed

    def place(times):
        positions, rotations, roll = camera_path(points, times / seconds * len(points), loop)
        positions[:, 2] += lift
        rotations[:, 1] *= nod
        if lean:
            rotations[:, 0] = roll
        return positions, rotations, scale
    return Moves(seconds, place, share * seconds, [] if loop else [(seconds, seconds)])


RESET = 500 / TICK    # seconds until a craft that crashed at the end of its path starts anew


def chaser(points, speed, scale, loop=True, closing=True, wobble=None):
    """A craft pulled along by springs behind a point that runs along ``points`` at ``speed`` units a second: the flight of
    l14/mobys/flying_car.c and enemy_fighter.c. ``closing``: whether the way from the last point to the first takes time. Without ``loop``
    it is gone for ``RESET`` after the last. ``wobble`` (amplitude, two rates a tick): rocks as ``update_moby_rotation_oscillation``."""
    points = points[:, :3]
    lengths = np.linalg.norm(np.roll(points, -1, 0) - points, axis=1)
    if not closing or not loop:
        lengths[-1] = 0.0
    ends = np.concatenate([[0.0], np.cumsum(lengths)])
    lap = ends[-1] / speed * TICK
    ticks = np.arange(1, int(lap * (2 if loop else 1)) + 2)
    way = np.mod(ticks * speed / TICK, ends[-1]) if loop else np.minimum(ticks * speed / TICK, ends[-1])
    ring = np.concatenate([points, points[:1] if closing and loop else points[-1:]])
    targets = np.stack([np.interp(way, ends, ring[:, k]) for k in range(3)], -1).tolist()
    (x, y, z), (vx, vy, vz) = points[0].tolist(), (0.0, 0.0, 0.0)
    roll, nod, turn, vr, vn, vt = 0.0, 0.0, math.atan2(*(points[1] - points[0])[[1, 0]]), 0.0, 0.0, 0.0
    rows, pull, damp = [(x, y, z, roll, nod, turn)], 0.01, 0.2
    if wobble:    # a whole number of rounds a lap
        rates = [max(1, round(rate * lap / TURN)) * TURN / lap for rate in wobble[1:]]
    for i, (tx, ty, tz) in enumerate(targets):
        vx, vy, vz = vx + pull * (tx - x) - damp * vx, vy + pull * (ty - y) - damp * vy, vz + pull * (tz - z) - damp * vz
        x, y, z = x + vx, y + vy, z + vz
        if wobble:
            swing = wobble[0] * math.sin(rates[0] * i)
            roll, nod = swing * math.sin(rates[1] * i), swing * math.cos(rates[1] * i)
        dx, dy, dz = tx - x, ty - y, tz - z
        if abs(dx) > 0.01 and abs(dy) > 0.01:
            facing = math.atan2(dy, dx)
            off = wrapped(turn - facing)
            vt, turn = spring_turn(vt, turn, facing, pull, damp, 0)
            vn += pull * (-math.atan2(dz, math.hypot(dx, dy)) - nod) - damp * vn
            nod += vn
            vr += 0.003 * (max(-1.0, min(1.0, off / 0.02531)) * 0.87266 - roll) - damp * vr
            roll += vr
        rows.append((x, y, z, roll, nod, turn))
    rows = np.array(rows)
    if loop:
        return along_ticks(rows[:, :3], rows[:, 3:], lap, 2 * lap, scale)
    movement = along_ticks(rows[:, :3], rows[:, 3:], 0, lap, scale)
    movement.gone, movement.seconds = [(movement.seconds, movement.seconds + RESET)], movement.seconds + RESET
    return movement


class Spline:
    """A closed path flown as a smooth curve through its points: ``compute_path_node_tangent``, ``evaluate_cubic_hermite_segment`` and
    ``compute_sampled_spline_path_lengths`` of shared/rendering/effects/spawn_type_10_particle.c."""

    def __init__(self, points, tension, bias):
        points = points[:, :3]
        if np.linalg.norm(points[0] - points[-1]) < 0.5:
            points = points[:-1]
        self.points = points
        before, after = points - np.roll(points, 1, 0), np.roll(points, -1, 0) - points
        tangents = before * ((1 - tension) * (1 + bias) / 2) + after * ((1 - tension) * (1 - bias) / 2)
        most = 1.1 * np.minimum(np.linalg.norm(before, axis=1), np.linalg.norm(after, axis=1))
        length = np.linalg.norm(tangents, axis=1)
        self.tangents = tangents * np.where(length > most, most / np.maximum(length, 1e-9), 1.0)[:, None]
        nodes = np.arange(len(points))[:, None] + np.linspace(0, 1, 21)[None]
        curve = self.at(nodes.ravel(), np.repeat(np.arange(len(points)), 21)).reshape(len(points), -1, 3)
        self.lengths = np.linalg.norm(np.diff(curve, axis=1), axis=2).sum(axis=1)

    def skipping(self, i):
        """The length of the stretch from a point to the next but one."""
        t, j = np.linspace(0, 1, 21)[:, None], (i + 2) % len(self.points)
        a, b, c, d = 2 * t**3 - 3 * t**2 + 1, t**3 - 2 * t**2 + t, t**3 - t**2, 3 * t**2 - 2 * t**3
        way = a * self.points[i] + b * self.tangents[i] + c * self.tangents[j] + d * self.points[j]
        return float(np.linalg.norm(np.diff(way, axis=0), axis=1).sum())

    def at(self, u, node=None):
        """(n, 3) positions at ``u``, the point's number plus the share of its segment."""
        u = np.asarray(u, np.float64)
        node = np.floor(u).astype(int) if node is None else node
        t, i, j = (u - node)[:, None], node % len(self.points), (node + 1) % len(self.points)
        a, b, c, d = 2 * t**3 - 3 * t**2 + 1, t**3 - 2 * t**2 + t, t**3 - t**2, 3 * t**2 - 2 * t**3
        return a * self.points[i] + b * self.tangents[i] + c * self.tangents[j] + d * self.points[j]


def pilot(room, o, rest, steady, side, pace=1.0):
    """A ship that flies a closed path for ever: ``gunship_update`` (shared/vehicles/gunship.c) and its copy ``red_ship_1_update``
    (l03/mobys/red_ship_1.c). ``rest``: where its settings behind the curve's start; ``pace``: times its own speed; ``steady``: whether each step is corrected to
    the true speed; ``side``: where its offsets are. None without a path. The game keeps a ship level that the camera does not see;
    here each nods and leans as one in view does."""
    s = o['settings']
    f = lambda at: struct.unpack_from('<f', s, rest + at)[0]
    index = struct.unpack_from('<i', s, 0x74)[0]
    if index < 0:
        return None
    tension, bias, speed, roll, pitch, smooth, bank, keep = (f(at) for at in (4, 8, 0xC, 0x10, 0x18, 0x20, 0x24, 0x28))
    speed *= pace
    yaw_offset = struct.unpack_from('<h', s, rest + 0x32)[0]
    first = struct.unpack_from('<i', s, 0x60)[0]
    key = 'pilot', index, tension, bias, speed, roll, pitch, smooth, bank, keep, yaw_offset, steady
    if key not in room.kept:
        room.kept[key] = _flight(Spline(room.path(index), tension, bias), speed, roll, pitch, smooth, bank, keep, yaw_offset, steady)
    spline, us, positions, rotations = room.kept[key]
    count = len(spline.points)
    if first <= 0:
        first = int(np.argmin(np.linalg.norm(spline.points - np.array(o['position']), axis=1)))
        first = 0 if first == count - 1 else first
    # Its first stretch skips a point: it goes from the nearest straight to the next but one, and is there after ``took`` ticks. Here
    # it flies past the point between them, so that it can go round for ever.
    took = (spline.skipping(first) if steady else spline.lengths[first]) / max(speed, 1e-3)
    begin, end = (float(np.interp((first + 2) % count + lap * count, us, np.arange(len(us)))) - took for lap in (1, 2))
    offsets = [struct.unpack_from('<f', s, side + 4 * k)[0] for k in (0, 1)]
    offsets = [room.random(o).uniform(-1, 1) * v / 1000 if v > 500 else v for v in offsets]
    if any(offsets):
        forward = np.stack([np.cos(rotations[:, 2]) * np.cos(rotations[:, 1]), np.sin(rotations[:, 2]) * np.cos(rotations[:, 1]),
                            -np.sin(rotations[:, 1])], -1)
        across = np.cross(forward, forward - [0, 0, 1])
        positions = positions + across * offsets[0] + np.cross(forward, across) * offsets[1]
    return along_ticks(positions, rotations, begin, end, o['scale'])


def _flight(spline, speed, roll, pitch, smooth, bank, keep, yaw_offset, steady):
    """(spline, where it is on it, positions, rotations) a tick over three laps, the first of which settles its springs."""
    count, us, u = len(spline.points), [], 0.0
    lengths = spline.lengths.tolist()
    most = int(4 * sum(lengths) / max(speed, 1e-3)) + 100
    while u < 3 * count + 2 and len(us) < most:
        us.append(u)
        node = int(u)
        step = speed / max(lengths[node % count], 1e-6)
        if steady:
            went = float(np.linalg.norm(np.subtract(*spline.at([u + step, u], np.array([node, node])))))
            step = step * speed / went if went else step
        u = u + step
    us = np.array(us)
    positions = spline.at(us)
    ahead = np.diff(positions, axis=0, append=positions[-1:] * 2 - positions[-2:-1])
    yaws = np.arctan2(ahead[:, 1], ahead[:, 0]) + math.radians(yaw_offset)
    climbs = -np.arctan2(ahead[:, 2], np.hypot(ahead[:, 0], ahead[:, 1]))
    rotations, (x, y, z), swing, nod, k = np.zeros((len(us), 3)), (0.0, float(climbs[0]), float(yaws[0])), 0.0, 0.0, math.radians(1)
    for i, (yaw, climb) in enumerate(zip(yaws.tolist(), climbs.tolist())):
        turn = wrapped(yaw - z) / (smooth or 1.0)
        z += turn
        nod, y = spring_turn(nod, y, climb, pitch * 10 * k / 3600, pitch * 5 * k / 3600, pitch * k / 60)
        swing, x = spring_turn(swing, x, wrapped(wrapped(x - turn * bank) * keep), roll * 10 * k / 3600, roll * 5 * k / 3600, roll * k / 60)
        rotations[i] = x, y, z
    return spline, us, positions, rotations


# -- the levels --------------------------------------------------------------------------------------------

class Room:
    """What the rules read of a level."""
    paths = PATHS

    def __init__(self, level):
        self.level, self.number, self.gameplay = level, level.number, level.gameplay()
        self.objects = [dict(o, index=i) for i, o in enumerate(liquids.objects(self.gameplay))]
        self.kept, self.found, self.notes, self.done = {}, {}, [], set()
        self.start = next((o['position'] for o in self.objects if o['number'] == 0), None)   # Ratchet's

    def movement(self, index):
        """What the object at a row of the table does, or None; its rule may say it of others too."""
        if index not in self.done:
            self.done.add(index)
            o = self.objects[index]
            from nwo.games.ps2 import walkers     # which needs this module first
            rule = undrawn if waiting.never(o) else RULES.get(o['number']) or walkers.rule(self, o)
            if rule and self.number in ONLY.get(o['number'], (self.number,)):
                try:
                    made = rule(self, o)
                    self.found.update(made if isinstance(made, dict) else {} if made is None else {index: made})
                except (ValueError, struct.error, IndexError) as error:
                    self.notes.append(f'class {o["number"]} stands still: {error}')
        return self.found.get(index)

    def words(self, at, layout='f'):
        """A constant of the level's program."""
        if 'program' not in self.kept:
            self.kept['program'] = liquids.Program(self.level)
        return self.kept['program'].words(at, layout)

    def ground(self, spot):
        """The height of the ground from half a unit above a place down, 0 where there is none."""
        if 'ground' not in self.kept:
            self.kept['ground'] = effects.Collision(self.level.block(struct.unpack_from('<i', self.level.index, 0x14)[0]))
        return self.kept['ground'].highest(spot[0], spot[1], spot[2] + 0.5, 0.01) or 0.0

    def path(self, index):
        """The (n, 4) points of a path of the gameplay file; the fourth number is the path's own."""
        start = struct.unpack_from('<i', self.gameplay, self.paths)[0]
        count, data = struct.unpack_from('<2i', self.gameplay, start)
        if not 0 <= index < count:
            raise ValueError(f'the level has no path {index}')
        at = start + data + struct.unpack_from('<i', self.gameplay, start + 16 + index * 4)[0]
        points = struct.unpack_from('<i', self.gameplay, at)[0]
        return np.frombuffer(self.gameplay, '<f4', points * 4, at + 16).reshape(-1, 4).astype(np.float64)

    def box(self, index, kind=CUBOIDS):
        """(matrix (4, 4) as columns, the three rows that take a point into it, its rotation) of a box of the gameplay file."""
        start = struct.unpack_from('<i', self.gameplay, kind)[0]
        if not 0 <= index < struct.unpack_from('<i', self.gameplay, start)[0]:
            raise ValueError(f'the level has no box {index}')
        rows = np.frombuffer(self.gameplay, '<f4', 32, start + 16 + index * 128).reshape(8, 4).astype(np.float64)
        return rows[:4], rows[4:7, :3], rows[7, :3]

    def inside(self, points, index):
        """Whether each of (n, 3) points is in a box: rendering/occlusion/is_point_inside_clip_volume.c."""
        matrix, into, _rotation = self.box(index)
        return (np.abs((points - matrix[3, :3]) @ into) <= 1).all(axis=1)

    def random(self, o):
        """The source of an object's random numbers: the game draws them anew at each start, the browser always the same."""
        return self.kept.setdefault(('random', o['index']), np.random.default_rng(o['index']))


def _numbers(o, layout, at):
    return struct.unpack_from('<' + layout, o['settings'], at)


def put(o, dx=0.0, dy=0.0, dz=0.0, rotation=None, scale=None):
    """The object a little beside where the level places it."""
    x, y, z = o['position']
    return Still((x + dx, y + dy, z + dz), tuple(o['rotation'] if rotation is None else rotation), o['scale'] if scale is None else scale)


def mission(o):
    """Whether an object goes with a mission; all of them are taken to be done."""
    return o.get('mission', -1) >= 0


def shifted(o, offset, **more):
    """The object moved by an offset along its own axes."""
    return put(o, *(np.asarray(offset, np.float64) @ _columns(dict(o, scale=1.0))[:3, :3]), **more)


def bridge(room, o):
    """shared/props/bridge.c: out, whatever it waits for."""
    return shifted(o, _numbers(o, '3f', 0xBC))


def door(room, o):
    """shared/props/door.c: open if its mission does that, or that of what it waits for; another waits for a switch."""
    return shifted(o, _numbers(o, '3f', 0x1C)) if _let_through(room, o) else None


def _let_through(room, o):
    waits = _numbers(o, 'i', 0x10)[0]
    if mission(o) or waits < 0:
        return True
    waits = room.objects[waits]
    return waits['number'] in (805, 886) and mission(waits)    # shared/props/spawn_point.c and timed_activation_pads.c ask for theirs


def sliding_door(room, o):
    """l07/mobys/linked_sliding_platform.c: half a door, as ``door``."""
    way = 1 if o['number'] in (1013, 1065) else -1
    return shifted(o, (0, way * _numbers(o, 'f', 0x1C)[0], 0)) if _let_through(room, o) else None


def rocket_door(room, o):
    """l02/mobys/rocket_door1.c: open."""
    return put(o, rotation=np.radians(_numbers(o, '3f', 0x10))) if mission(o) else None


def rising_bridge(room, o):
    """l05/mobys/rising_gate.c: a part of the bridge that rises from the water, or a pile of it, up."""
    return put(o, dz=1.0, rotation=(o['rotation'][0], 0.0, o['rotation'][2]))


def lowered(by):
    return lambda room, o: put(o, dz=-by)


def sized(scale):
    """A class whose own size its code sets anew, whatever the level says."""
    return lambda room, o: put(o, scale=scale)


CRATES = (500, 501, 502, 505, 511, 512)   # the last in Going Commando only
DROP = 3.5             # the furthest fall in the running levels is 3.1; what is higher stands on another object


def crate(room, o):
    """shared/pickups/crate.c: settled on the ground, or on the crate of its group that is under its middle, as the level's start does."""
    if 'crates' not in room.kept:
        room.kept['crates'] = _settled_crates(room)
    place = room.kept['crates'].get(o['index'])
    return None if place is None else Still(place, tuple(o['rotation']), o['scale'])


def _settled_crates(room):
    """{index: place} of the crates that do not stay where the level has them, from the lowest up."""
    crates = sorted((o for o in room.objects if o['number'] in CRATES), key=lambda o: o['position'][2])
    at = {o['index']: tuple(o['position']) for o in crates}
    for o in crates:
        x, y, z = o['position']
        best, under = room.ground((x, y, z)), None
        for other in crates:
            if other is o or max(abs(other['position'][0] - x), abs(other['position'][1] - y)) > 0.75:
                continue
            ox, oy, oz = at[other['index']]
            turn = other['rotation'][2]
            across, along = (x - ox) * math.cos(turn) + (y - oy) * math.sin(turn), (y - oy) * math.cos(turn) - (x - ox) * math.sin(turn)
            if max(abs(across), abs(along)) <= 0.5 and best < oz + 1 <= z + 0.5:
                best, under = oz + 1, other
        if under is not None:
            if o['group'] == under['group'] and o['group'] not in (-1, 255):
                ox, oy, oz = at[under['index']]
                at[o['index']] = ox, oy, oz + 1
        elif best and z - best < DROP:
            at[o['index']] = x, y, best
    return {o['index']: at[o['index']] for o in crates if max(abs(a - b) for a, b in zip(at[o['index']], o['position'])) > 1e-3}


def alarm(_room, o):
    """shared/enemies/sentrybot_alarm.c: raised where it waits to give the alarm, sunk where it only lets robots out."""
    from nwo.games.ps2 import walkers
    return walkers.stands(o, 4 if _numbers(o, 'i', 0)[0] == 2 else 2)


def hitbox(_room, o):
    """l10/mobys/linked_moby_hitbox.c: as large as its own numbers say."""
    return put(o, scale=max(_numbers(o, '2f', 0)))


def undrawn(_room, o):
    """One whose model is not drawn at any time. What only waits to be shown is for ``hidden.py``."""
    return Still(o['position'], o['rotation'], o['scale'], hidden=True)


def fighter_jet(room, o):
    """l01/mobys/fighter_jet.c: a ship on a path. The game also shrinks and slows it with its distance from the camera, and fades it
    out from 125 to 175 units up; here it is drawn whole up to the middle of that."""
    flight = pilot(room, o, 0xF0, True, 0x130)
    if flight is None:
        return None
    ticks = max(2, round(flight.seconds * TICK))
    times = flight.seconds * np.arange(ticks) / ticks
    high = flight.sample(times)[:, 3, 2] > 150
    if high.all():
        return undrawn(room, o)
    flight.gone = _spans(high, times, flight.seconds)
    return flight


def _spans(mask, times, seconds):
    """[(from, to)] of the runs of a mask over evenly spaced times of a loop; a run over the end counts on past it."""
    if not mask.any():
        return []
    step, first = seconds / len(mask), int(np.argmin(mask))
    found, start = [], None
    for i in range(first, first + len(mask) + 1):
        if mask[i % len(mask)] and start is None:
            start = i
        elif not mask[i % len(mask)] and start is not None:
            found.append((start * step, i * step))
            start = None
    return found


def stationary_ship(room, o):
    """l01/mobys/stationary_ship.c: one with a path flies it once, from when Ratchet is in its box, and is gone; he starts in it, so
    here it does so again and again."""
    path, (tension, bias, speed, roll, _, pitch, _, smooth, bank, keep) = _numbers(o, 'i', 0x74)[0], _numbers(o, '10f', 0xF4)
    if path < 0:
        return None
    course, us, positions, rotations = _flight(Spline(room.path(path), tension, bias), speed, roll, pitch, smooth, bank, keep, 0, True)
    end = int(np.searchsorted(us, len(course.points) - 2))   # at the last point but one it is taken away
    return along_ticks(positions, rotations, 0, end, o['scale'], gone=[(end / TICK,) * 2])


def bomber(room, o):
    """l01/mobys/bomber_jet.c: on a path at twice its stored speed; one with a box waits at its start for Ratchet. The game slows and
    shrinks it with its distance from the camera, and it drops bombs; neither is shown."""
    flight = pilot(room, o, 0xF0, True, 0x130, pace=2.0)
    if flight is None or _numbers(o, 'i', 0x170)[0] < 0:
        return flight
    positions, rotations, _scale = flight.place(np.array([0.0]))
    return Still(tuple(positions[0]), tuple(rotations[0]), o['scale'])


def fan(room, o):
    """l01/mobys/fan.c: turns one way and back at 2 turns a second, with pauses of a second and a half at full speed. The start
    is random."""
    ramp = np.concatenate([np.linspace(-1, 1, 31)[1:], np.ones(90), np.linspace(1, -1, 31)[1:], -np.ones(90)])
    turned = np.concatenate([[0.0], np.cumsum(-2 * TURN / TICK * ramp)])
    seconds = len(ramp) / TICK
    start = room.random(o).uniform(0, seconds)
    turned -= np.interp(start * TICK, np.arange(len(turned)), turned)

    def place(times):
        rotation = np.repeat(np.array([o['rotation']], np.float64), len(times), 0)
        rotation[:, 2] += np.interp(times * TICK, np.arange(len(turned)), turned)
        return np.repeat(np.array([o['position']], np.float64), len(times), 0), rotation, o['scale']
    return Moves(seconds, place, start)


def piston_platform(room, o):
    """l01/mobys/piston_platform.c: down or up by a stroke, two seconds of waiting between them."""
    travel, _speed, period = _numbers(o, '3f', 0xA8)
    took, away = int(period * 60) / TICK, travel * (1 if o['settings'][0xA4] else -1)
    return steps(o, [(0, (0, 0, 0)), (2, (0, 0, 0)), (2 + took, (0, 0, away)), (4 + took, (0, 0, away)), (4 + 2 * took, (0, 0, 0))])


def traffic(room, o):
    """l03/mobys/red_ship_1.c: the ships over Metropolis. Up to 1.5 units beside and over their path at random. The game lets a group
    of them wait while none is in sight; here all fly on."""
    return pilot(room, o, 0x100, False, 0x140)


TRAIN_NOSE, TRAIN_CAR = 20.0, 22.0    # units from the path's start to the engine, and from one car to the next: measured in the running game


def train(room, o):
    """l03/mobys/metropolis_train_locomotive.c: the train waits for Ratchet at the start of a path, its nose forward."""
    car, _path, index = _numbers(o, '3i', 0xA0)
    if index < 0:
        return None
    points = room.path(index)[:2, :3]
    turn = math.atan2(points[1, 1] - points[0, 1], points[1, 0] - points[0, 0])
    way, back, found = np.array([math.cos(turn), math.sin(turn), 0]), TRAIN_NOSE, {}
    found[o['index']] = Still(tuple(points[0] - way * back), (0.0, 0.0, wrapped(turn + math.pi)), o['scale'])
    while car >= 0 and car not in found:
        back += TRAIN_CAR
        found[car] = Still(tuple(points[0] - way * back), (0.0, 0.0, turn), room.objects[car]['scale'])
        car = _numbers(room.objects[car], 'i', 0xC0)[0]
    return found


def spinning_sign(room, o):
    """l03/mobys/robo_shack_sign.c."""
    return spins(o, 0.47996554)


def gliding_platform(room, o):
    """l03/mobys/moving_platform_small.c: from one end of its path to the other in four seconds, slow at both ends, with its own
    wait there."""
    index, = _numbers(o, 'i', 0xE0)
    wait, = _numbers(o, 'i', 0xF0)
    back, = _numbers(o, 'i', 0xF8)
    size, = _numbers(o, 'f', 0xFC)
    ends = room.path(index)[[0, -1], :3]
    if back:
        ends = ends[::-1]
    wait /= TICK

    def place(times):
        half = 4 + wait
        way, at = (times // half).astype(int) % 2, np.clip(np.mod(times, half) / 4, 0, 1)
        share = np.where(at < 0.5, 2 * at * at, 1 - 2 * (1 - at) ** 2)
        share = np.where(way == 0, share, 1 - share)[:, None]
        return ends[0] + (ends[1] - ends[0]) * share, np.repeat(np.array([o['rotation']], np.float64), len(times), 0), size
    return Moves(2 * (4 + wait), place)


def last_point(room, o):
    """l04/mobys/path_progress_mover.c: the object it names stands at the end of its path until the crank is turned."""
    _crank, target, path = _numbers(o, '3i', 0)
    named = room.objects[target]
    return {target: Still(tuple(room.path(path)[-1, :3]), named['rotation'], named['scale'])}


BOOST = 0.484    # units from a booster's foot to the plate on its first joint when it is up, measured in the running game


def booster(room, o):
    """l04/mobys/platform_booster.c: it rises when the level starts, and its plate rides on its first joint."""
    target = _numbers(o, 'i', 4)[0]
    if target < 0:
        return None
    x, y, z = o['position']
    return {target: Still((x, y, z + BOOST), room.objects[target]['rotation'], room.objects[target]['scale'])}


def hovering_platform(room, o):
    """l04/mobys/floating_platform.c: bobs by 0.75 units once a round of its clip, which it plays at a random pace of 0.5 to 0.8. Its
    rings' own turning is not shown."""
    pace, crank = room.random(o).uniform(0.5, 0.8), _numbers(o, 'i', 0x230)[0]
    x, y, z = o['position']
    height = z + (15.0 if crank >= 0 and room.objects[crank]['number'] == 280 else 0.0)
    found = sways(room, o, [(2, 0.75, pace / 118 * TURN * TICK)], position=(x, y, height))
    return found


ERRAND_WAIT, ERRAND_REST = 300, 600    # ticks at the box, and before it looks for one again


def plow(room, o):
    """l04/mobys/snow_plow.c: Eudora's craft on their paths. Some leave theirs for a while to a box they pass. What one carries hangs
    from it. Their rotors' own turning is not shown."""
    flight = pilot(room, o, 0xF0, True, 0x130)
    if flight is None:
        return None
    s, found = o['settings'], {}
    boxes = [b for b in struct.unpack_from('<4i', s, 0x150) if b >= 0]
    flight = _errands(room, o, flight, boxes, struct.unpack_from('<f', s, 0xFC)[0])
    found[o['index']], load = flight, struct.unpack_from('<i', s, 0x17C)[0]
    if load >= 0 and o['number'] in (480, 494):
        lies = o['number'] == 480
        thing, offset = room.objects[load], np.array([0.5, 0, -5] if lies else [0, 0, -2], np.float64)

        def place(times):
            positions, rotations, _scale = flight.place(times)
            axes = world.euler_columns(positions, rotations, np.ones(len(positions)))[:, :3, :3]
            return positions + np.einsum('i,nij->nj', offset, axes), rotations + [0, math.pi / 2 if lies else 0, 0], thing['scale']
        found[load] = Moves(flight.seconds, place, flight.start)
    return found


def _errands(room, o, flight, boxes, speed):
    """A lap with its stops at boxes: ``SNOW_PLOW_SCAN_CLIP_VOLUMES`` and what follows it."""
    ticks = round(flight.seconds * TICK)
    lap = flight.seconds * np.arange(ticks) / ticks
    positions, rotations, _scale = flight.place(lap)
    inside = [(b, room.inside(positions, b)) for b in boxes]
    if not any(mask.any() for _b, mask in inside):
        return flight
    grid, at, pace, timer, out = np.arange(ticks), 0.0, 1.0, 0, []
    k = math.pi / 3 / 3600
    while at < ticks and len(out) < 60 * ticks:
        here, i = [np.interp(at, grid, row) for row in np.concatenate([positions, rotations], 1).T], int(at)
        out.append(here)
        pace, timer = min(1.0, pace + 20 / 3600 / speed), max(0, timer - 1)
        box = next((b for b, mask in inside if mask[i]), None) if not timer else None
        at += pace
        if box is None:
            continue
        matrix, _into, turned = room.box(box)
        back, turn = np.array(here), 0.0
        for goal, facing, near, wait in ((matrix[3, :3], turned[2], math.radians(10), ERRAND_WAIT), (back[:3], back[5], math.radians(2), 0)):
            for _tick in range(20000):
                now = np.array(out[-1])
                turn, now[5] = spring_turn(turn, now[5], facing, k, 3 * k, math.pi / 60)
                gap = goal - now[:3]
                length = float(np.linalg.norm(gap))
                now[:3] += gap / max(length, 1e-9) * min(length, 3 / TICK)
                out.append(now)
                if math.hypot(*gap[:2]) < 1 and abs(wrapped(now[5] - facing)) < near:
                    break
            out += [out[-1]] * wait
            turn = 0.0
        pace, timer = 0.0, ERRAND_REST
    out = np.array(out)
    return along_ticks(np.concatenate([out[:, :3], out[:1, :3]]), np.concatenate([out[:, 3:], out[:1, 3:]]), 0, len(out), o['scale'])


def rocking_platform(room, o):
    """l05/mobys/floating_platform.c."""
    return sways(room, o, [(4, math.radians(1), math.radians(47.2)), (3, math.radians(2), math.radians(63.7))], rotation=(0, 0, o['rotation'][2]))


def riding(room, o):
    """l05/mobys/box.c: fixed to the object it names."""
    bearer = _numbers(o, 'i', 0x80)[0]
    if bearer < 0:
        return None
    movement = room.movement(bearer)
    return carried(o, room.objects[bearer], movement) if isinstance(movement, Moves) else None


def scenery_ship(room, o):
    """l05/mobys/scenery_ship.c: leans into the turns, the sharpest by 60 degrees. Its trails are not shown."""
    share = _numbers(o, 'f', 4)[0]
    points = room.path(_numbers(o, 'i', 0)[0]).copy()
    ahead = np.roll(points, -1, 0) - points
    headings = np.arctan2(ahead[:, 1], ahead[:, 0])
    turns = np.array([wrapped(a) for a in headings - np.roll(headings, 1)])
    points[:, 3] = turns * (math.pi / 3 / max(np.abs(turns[1:-1]).max(), 1e-6))
    return along(points, 30, share, 0.5, lean=True)


def television(room, o):
    """l05/mobys/television.c."""
    return sways(room, o, [(2, 1.0, 0.87266463)], scale=2.3)


def swaying_lamp(room, o):
    """shared/props/lamp.c: turns to both sides by 30 degrees in 24 to 30 seconds, while its shade, the joint of the class's point 0,
    nods by as much in 12 to 13. ``glows.Searchlights`` are its beams."""
    from nwo.games.ps2 import walkers
    random = room.random(o)
    rates = random.uniform((0.20943951, 0.47123888), (0.2617994, 0.5235988)) * random.choice((-1, 1), 2)
    seconds, turns = together(np.abs(rates))
    phases, base, wide = random.uniform(0, TURN, 2), np.array(o['rotation'], np.float64), 0.5235988
    swing = lambda times, k: wide * np.sin(np.asarray(times) / seconds * turns[k] * np.sign(rates[k]) * TURN + phases[k])

    def place(times):
        rows = np.repeat(base[None], len(times), 0)
        rows[:, 2] += swing(times, 0)
        return np.repeat([o['position']], len(times), 0).astype(np.float64), rows, o['scale']
    found = walkers.Nods(seconds, place)
    found.plays, found.joints, found.nods = (0, 0.0, 1.0), (1,), lambda times: swing(times, 1) + wide
    return found


def hovering_taxi(room, o):
    """l05/mobys/taxi.c, shared/vehicles/taxi_path.c, l14/ and l16/mobys/taxi.c: waits at a stop, bobbing."""
    stops = [b for b in _numbers(o, '5i' if o['number'] == 998 else '3i', 0x80)]
    near = [i for i, b in enumerate(stops) if b >= 0 and np.linalg.norm(room.box(b)[0][3, :3] - o['position']) < 1]
    if not near:
        return None
    matrix, _into, rotation = room.box(stops[near[-1]])
    return sways(room, o, HOVER, position=matrix[3, :3], rotation=rotation)


HOVER = [(2, 0.25, 2.0943951), (4, 0.08726646, 1.6929693), (3, 0.08726646, 0.9250245)]   # how taxis and shuttles bob and rock


def button_door(room, o):
    """l05/mobys/moby_843.c: a door's half beside the middle of the box it names; aside and sunk where a mission presses its button
    (shared/props/floor_button.c)."""
    box, trigger, away, reversed_ = _numbers(o, '2ifi', 0x10)
    matrix, _into, rotation = room.box(box)
    side = matrix[1, :3] / np.linalg.norm(matrix[1, :3]) * (-away if reversed_ else away)
    button = room.objects[trigger]
    place = matrix[3, :3] + (side * 3 - (0, 0, 5.9) if mission(button) and _numbers(button, 'i', 8)[0] else side)
    return Still(tuple(place), (*o['rotation'][:2], rotation[2]), o['scale'], mirrored=bool(reversed_))


def puzzle_door(room, o):
    """l05/mobys/moby_893.c: some hang upside down, some start open."""
    upside, is_open = _numbers(o, '2i', 0x50)
    side = _columns(dict(o, scale=1.0))[1, :3] * ((2 if upside else -2) if is_open else 0)
    return put(o, side[0], side[1], side[2] + (4 if upside else 0), rotation=(math.pi, *o['rotation'][1:]) if upside else None)


def grill_door(room, o):
    """l05/mobys/moby_895.c: a quarter turn open."""
    return put(o, rotation=(*o['rotation'][:2], o['rotation'][2] + (-1 if _numbers(o, 'i', 0)[0] else 1) * math.pi / 2))


def vendor_orb(room, o):
    """shared/vendor/vendor_orb.c."""
    return spins(o, math.pi / 4)


def turning_platform(room, o):
    """l02/mobys/platform.c."""
    return spins(o, 0.08726646)


def background_ship(room, o):
    """shared/vehicles/background_ship_1.c and background_ship_2.c: on Aridia it stops at the end of its path and starts anew."""
    index, share, orxon = _numbers(o, 'i', 0x60)[0], _numbers(o, 'f', 0x74)[0], room.number == 10
    if index < 0:
        return None
    return along(room.path(index), 5 if orxon else 20, share, o['scale'] * (0.5 if orxon else 1.0), loop=room.number in (9, 10))


def pterodactyl(room, o):
    """shared/props/pterodactyl.c."""
    index, lift, share = _numbers(o, 'iff', 0x60)
    if index < 0:
        return None
    points = room.path(index)
    first, last = (float(np.linalg.norm(points[0, :3] - points[k, :3])) for k in (1, -1))
    return along(points, 6, share, o['scale'] * 2.0, loop=abs(first - last) < 0.1, nod=0.5, lift=lift)


def flyer(room, o):
    """l08/mobys/path_following_moby.c: up to 5 units over or under its path at random."""
    index, share = _numbers(o, 'if', 0)
    lift = room.random(o).uniform(-5, 5)
    return along(room.path(index), 45, share, o['scale'], nod=0.5, lift=lift) if index >= 0 else None


def waiting_shuttle(room, o):
    """l08/mobys/shuttle.c: one without a path hovers where it is placed, the other, which a mission unlocks, at the end of its route."""
    path, _other, route = _numbers(o, '3i', 0x80)
    if path < 0:
        return sways(room, o, HOVER)
    last, before = room.path(route)[[-1, -2], :3]
    back = before - last
    return sways(room, o, HOVER, position=last, rotation=(*o['rotation'][:2], math.atan2(back[1], back[0])))


def swing_gate(room, o):
    """l08/mobys/swing_gate.c: a bridge that hangs 30 units out from its hinge: out, as its turned crank leaves it."""
    turned = (o['rotation'][0], math.radians(_numbers(o, 'f', 4)[0]), o['rotation'][2])
    out = _columns(dict(o, rotation=turned, scale=1.0))[2, :3] * 30
    return put(o, *out, rotation=turned)


SHOTS = 12    # turns of a rocket launcher before the browser repeats them
LAUNCHER = math.radians(5) / TICK ** 2, math.radians(5) / TICK ** 2, math.radians(10) / TICK   # what it speeds up and brakes by, its most
SHOT_TICKS = 30   # its shot's clip, about


def rocket_launcher(room, o):
    """l02/mobys/rocket_launcher.c: turns to a random side, fires, waits one to three seconds. Its rockets are not shown."""
    chance, z, speed, turned = room.random(o), o['rotation'][2], 0.0, []
    first = z
    for shot in range(SHOTS):
        turned += [z] * int(chance.uniform(60, 180) + SHOT_TICKS)
        goal = z + wrapped((first if shot == SHOTS - 1 else chance.uniform(0, math.pi)) - z)
        for _tick in range(3000):
            z, speed = approach(z, speed, goal, *LAUNCHER)
            turned.append(z)
            if abs(goal - z) < 1e-4:
                break
        speed = 0.0
    rotations = np.repeat(np.array([o['rotation']], np.float64), len(turned) + 1, 0)
    rotations[:, 2] = turned + [first]
    return along_ticks(np.repeat(np.array([o['position']], np.float64), len(rotations), 0), rotations, 0, len(turned), o['scale'])


def floating_platform(room, o):
    """l09/mobys/platform.c."""
    x, y, z = o['position']
    return sways(room, o, [(2, 0.14, 0.52359879)], position=(x, y, z - 0.3), product=(0.08726646, 0.31415927, 0.4886922))


def docked_shuttle(room, o):
    """l09/mobys/shuttle.c: bobs at the start of its path, its back to the way."""
    points = room.path(_numbers(o, 'i', 0xAC)[0])[:, :3]
    away = points[0] - points[1]
    turn = (*o['rotation'][:2], math.atan2(away[1], away[0]))
    return sways(room, o, [(2, 0.14, 0.5235988)], position=points[0], rotation=turn, product=(0.08726646, 0.31415927, 0.4886922))


def sunken_piece(room, o):
    """l09/mobys/floating_ship_piece.c: one that names a ship lies under the lava, tilted at random, until that is shot down."""
    if _numbers(o, 'i', 0x8C)[0] < 0:
        return sways(room, o, [], product=(0.08726646, 0.43633231, 0.54105204))
    return put(o, dz=-5.0, rotation=(*room.random(o).uniform(-math.pi / 2, math.pi / 2, 2), o['rotation'][2]))


HULL, LINK = 1184, 1181
# The airships' other parts from the hull, in its own axes: measured in the running game, which takes them from the models' joints.
AIRSHIP = {1182: (13.571, 0, -2.424), 1183: (8.339, 0, -1.595), 1185: (-0.196, 5.199, -1.855), 1186: (-0.177, -6.906, -1.855),
           1187: (-9.157, 0, -0.79), 1188: (-13.704, 0, -0.79), 1189: (-18.169, 0, 0.642)}


def airship(room, o):
    """l09/mobys/airship_part.c: the hull bobs and rocks by its own settings, the parts go with it."""
    bob, bob_rate, _a, _b, rock, rate, other = _numbers(o, '7f', 0x48)
    k = math.radians(1)
    hull = sways(room, o, [(2, bob, bob_rate * k)], product=(rock * k, rate * k, other * k))
    found = {o['index']: hull}
    hulls = [h for h in room.objects if h['number'] == HULL]
    for part in room.objects:
        if part['number'] in AIRSHIP and min(hulls, key=lambda h: math.dist(h['position'], part['position'])) is o:
            offset = np.eye(4)
            offset[3, :3] = AIRSHIP[part['number']]
            found[part['index']] = Carried(hull.seconds, hull.sample, hull.start, offset=offset)
    return found


def airship_chain(room, o):
    """l09/mobys/airship_chain_link.c: the links between an airship and its anchor, each pulled to 1.3 units from both neighbours.
    The rule is followed to its rest at every second of the hull's movement."""
    if 'chains' in room.kept:
        return None
    room.kept['chains'], found = True, {}
    links = {c['index']: c for c in room.objects if c['number'] == LINK}
    where = {i: np.array(c['position']) for i, c in links.items()}
    tips = {i: _columns(dict(c, scale=1.0))[0, :3] * LINK_LONG + c['position'] for i, c in links.items()}
    hulls = {h['index']: np.array(h['position']) for h in room.objects if h['number'] == HULL}

    def nearest(point, among, reach, but):
        i = min((i for i in among if i != but), key=lambda i: math.dist(among[i], point), default=None)
        return i if i is not None and math.dist(among[i], point) < reach else None
    up, down = {}, {}
    for i, link in links.items():
        above, below = _numbers(link, '2i', 0x60)
        up[i] = above if above >= 0 else nearest(tips[i], where, 0.5, i)
        up[i] = nearest(tips[i], hulls, 10, i) if up[i] is None else up[i]
        down[i] = below if below >= 0 else nearest(where[i], tips, 0.5, i)
    fixed = {i for i in links if up[i] is None or down[i] not in links}
    free = {i for i in links if i not in fixed and down[i] not in fixed}
    for top, place in hulls.items():
        chain, i = [], next((i for i in links if up[i] == top), None)
        while i in links and i not in chain:
            chain.append(i)
            i = down[i]
        movement = room.movement(top)
        if not chain or not isinstance(movement, Moves):
            continue
        count = max(8, round(movement.seconds))
        times = movement.seconds * np.arange(count) / count
        at = np.repeat(np.array([where[i] for i in chain])[:, None], count, 1)
        head = movement.place(times)[0][None]
        moves = np.array([i in free for i in chain])
        for _round in range(CHAIN_ROUNDS):
            gaps = np.concatenate([head, at[:-1]]) - at
            pull = gaps * (1 - 1.3 / np.maximum(np.linalg.norm(gaps, axis=2, keepdims=True), 1e-6))
            pull[:-1] -= pull[1:].copy()
            at[moves] += (pull * 0.3 - [0, 0, 9.8 / 3600 * 0.3 / 0.7])[moves]
        gaps = np.concatenate([head, at[:-1]]) - at
        for k, i in enumerate(chain):
            if i in fixed:
                continue
            turns = np.stack([np.full(count, links[i]['rotation'][0]), -np.arctan2(gaps[k, :, 2], np.hypot(gaps[k, :, 0], gaps[k, :, 1])),
                              np.arctan2(gaps[k, :, 1], gaps[k, :, 0])], -1)
            found[i] = _through(times, movement.seconds, at[k], turns, links[i]['scale'], movement.start)
    return found


LINK_LONG = 1.15      # units from a placed link's foot to its tip, about: to find its neighbour by
CHAIN_ROUNDS = 400


def _through(times, seconds, positions, rotations, scale, start):
    """The loop through rows at evenly spaced times."""
    rows = np.concatenate([positions, np.unwrap(rotations, axis=0)], 1)
    rows = np.concatenate([rows, rows[:1]])
    rows[-1, 3:] = rows[-2, 3:] + wrapped(rows[0, 3:] - rows[-2, 3:])
    at = np.append(times, seconds)

    def place(when):
        got = np.stack([np.interp(when, at, row) for row in rows.T], -1)
        return got[:, :3], got[:, 3:], scale
    return Moves(seconds, place, start)


LIFTCAR, LIFTCAR_TURN = np.eye(4), 0.7855
LIFTCAR[3, :3] = 2.9356, 3.9935, 9.7591


def liftcar(room, o):
    """l02/mobys/liftcar_platform.c: rides on the first joint of the lift it names; its place there is measured in the running game."""
    named = room.objects[_numbers(o, 'i', 0xA0)[0]]
    out = LIFTCAR @ _columns(dict(named, scale=1.0))
    return Still(tuple(out[3, :3]), (*named['rotation'][:2], named['rotation'][2] + LIFTCAR_TURN), o['scale'])


def transport_pod(room, o):
    """l02/mobys/transport_pod.c: up in one of its boxes, and the four halves of the two lids open. ``spawned.rails`` has its rails."""
    above, below = _numbers(o, '2i', 0x60)
    x, y, _z = room.box(below)[0][3, :3]
    lids = [room.objects[i] for i in _numbers(o, '4i', 0x70)]
    return {o['index']: Still((x, y, room.box(above)[0][3, 2]), o['rotation'], o['scale']),
            **{lid['index']: shifted(lid, (-2.5 if k % 2 == 0 else 2.5, 0, 0)) for k, lid in enumerate(lids)}}


def cycling_platform(room, o):
    """l10/mobys/cycling_platform.c: up by 1.5 units and down in three quarters of a second each, with two seconds between."""
    return steps(o, [(0, (0, 0, 0)), (0.75, (0, 0, 1.5)), (2.75, (0, 0, 1.5)), (3.5, (0, 0, 0)), (5.5, (0, 0, 0))])


def bobbing_platform(room, o):
    """l10/mobys/sinking_platform.c."""
    rate = 1.5707964 + room.random(o).uniform(-0.13962634, 0.13962634)
    return sways(room, o, [(2, 0.1, rate)], product=(0.04712389, 0.34906584, 0.5235988))


def flying_car(room, o):
    """l14/mobys/flying_car.c: a car on its path, and what hangs from it. One with a box waits for Ratchet."""
    path, part, trigger = _numbers(o, 'i', 0x78)[0], _numbers(o, 'i', 0xA0)[0], _numbers(o, 'i', 0xC4)[0]
    if path < 0 or trigger >= 0:
        return None
    loop, speed = _numbers(o, 'h', 0x8E)[0] != 0, _numbers(o, 'f', 0xC8)[0]
    car = chaser(room.path(path), speed, o['scale'], loop=loop, wobble=(0.15, 0.05, 0.025))
    found = {o['index']: car}
    if part >= 0:
        offset = np.eye(4)
        offset[3, :3] = _numbers(o, '3f', 0xA4)
        turn = np.eye(4)
        turn[:3, :3] = _columns(dict(room.objects[part], scale=room.objects[part]['scale'] / o['scale']))[:3, :3]
        found[part] = Hung(car.seconds, car.sample, car.start, car.gone, offset=offset, own=turn)
    return found


@dataclass
class Hung(Carried):
    """An object at a place of one that moves, that keeps its own turn."""
    own: np.ndarray = None

    def sample(self, times):
        columns = self.place(np.asarray(times, np.float64))
        out = np.repeat(self.own[None], len(columns), 0)
        axes = columns[:, :3, :3] / np.maximum(np.linalg.norm(columns[:, :3, :3], axis=2, keepdims=True), 1e-9)
        out[:, 3, :3] = columns[:, 3, :3] + np.einsum('i,nij->nj', self.offset[3, :3], axes)
        return out


def enemy_fighter(room, o):
    """l14/mobys/enemy_fighter.c. Its exhaust is not shown."""
    path = _numbers(o, 'i', 0x68)[0]
    return chaser(room.path(path), 12, o['scale'], closing=False) if path >= 0 else None


def level_platform(room, o):
    """l14/mobys/platform.c."""
    return put(o, dz=0.35, rotation=(0.0, 0.0, 0.0))


def path_mover(room, o):
    """l14/mobys/path_mover.c: waits at one end of its path; one with a second box waits for Ratchet to be in it."""
    index, show = _numbers(o, 'i', 0xB4)[0], _numbers(o, 'i', 0xCC)[0]
    if index < 0 or show >= 0:
        return None
    return Still(tuple(room.path(index)[0 if o['settings'][0xA0] else -1, :3]), o['rotation'], o['scale'])


def along_axis(o, axis, by, **more):
    """The object ``by`` units along one of its own axes."""
    return put(o, *(_columns(dict(o, scale=1.0))[axis, :3] * by), **more)


def round_door(room, o):
    """shared/props/group_rotator.c: the hub of a round door."""
    return along_axis(o, 2, 3.109)


def swinging_vent(room, o):
    """l06/mobys/toxic_gas_vent.c. Those that do not swing blow by turns; they stand still, and so does the group that
    l06/mobys/countdown_sequence.c holds until its countdown runs."""
    swings, amplitude, period, begin = _numbers(o, 'i3f', 0x60)
    if not swings or any(o['group'] == _numbers(c, 'i', 0)[0] for c in room.objects if c['number'] == 1108):
        return None

    def place(times):
        rotations = np.repeat(np.array([o['rotation']], np.float64), len(times), 0)
        rotations[:, 2] += math.radians(amplitude) * np.sin(math.radians(begin) + times / period * TURN)
        return np.repeat(np.array([o['position']], np.float64), len(times), 0), rotations, o['scale']
    return Moves(period, place)


def beam_barrier(room, o):
    """l06/mobys/beam_barrier.c. Its beams are not shown."""
    return spins(dict(o, scale=1.75), math.radians(5), axis=0)


def warship_piece(room, o):
    """l06/mobys/breakaway_piece.c: the pieces of the warship bob together, by 3 units in ten seconds."""
    def place(times):
        positions = np.repeat(np.array([o['position']], np.float64), len(times), 0)
        positions[:, 2] += 3 * np.sin(times / 10 * TURN)
        return positions, np.repeat(np.array([o['rotation']], np.float64), len(times), 0), o['scale']
    return Moves(10.0, place)


def split_door(room, o):
    """l06/mobys/split_door.c: one half of an open door."""
    box, mode = _numbers(o, '2i', 0)
    return along_axis(o, 2, 2.0) if box < 0 and mode == 0 else None


def ring_elevator(room, o):
    """l06/mobys/elevator.c: waits at the top of the box it names."""
    matrix, _into, _rotation = room.box(_numbers(o, 'i', 0x78)[0])
    return Still((*o['position'][:2], matrix[3, 2] + matrix[2, 2]), o['rotation'], 1.1)


def pressed_button(room, o):
    """l06/mobys/red_button.c: leans until it is used."""
    x, y, z = o['rotation']
    return put(o, rotation=(x - math.pi / 4, y, z))


def hoven_platform(room, o):
    """l12/mobys/platform.c: between two points, seventy degrees of a sine a second, also one that waits in the game for something to be
    destroyed; or beside a pool, 0.4 units above it. One follows a path in the game, but none is placed to."""
    path, kind, level = (_numbers(o, 'i', at)[0] for at in (0xB4, 0xE4, 0xF0))
    if kind == 3:
        return undrawn(room, o)
    if kind == 4:
        return Still((*o['position'][:2], room.objects[level]['position'][2] + 0.4), o['rotation'], o['scale']) if level >= 0 else None
    if kind not in (1, 2) or path < 0:
        return None
    x, y, z = o['rotation']
    start = room.random(o).uniform(0, TURN) if kind == 1 else 0.0
    return between(room.path(path)[:2, :3], 1.2217305, start, (x, -math.pi / 2, z + math.pi) if kind == 2 else o['rotation'], o['scale'])


def between(ends, rate, start, rotation, scale):
    """Back and forth between two points by a sine."""
    def place(times):
        share = (np.sin(rate * times + start) + 1) / 2
        return ends[0] + (ends[1] - ends[0]) * share[:, None], np.repeat(np.array([rotation], np.float64), len(times), 0), scale
    return Moves(TURN / rate, place)


def beam_post(room, o):
    """l12/mobys/oscillating_target_link.c: a post that slides between two points and faces the one its beam goes to."""
    path, target, start = _numbers(o, '2if', 0x2310)
    if target < 0:
        return None
    other, rate = room.objects[target], math.radians(_numbers(o, 'f', 0x2328)[0])
    own = between(room.path(path)[:2, :3], rate, start, (0, 0, 0), 1.0)
    if other['number'] == o['number']:
        far, at = _numbers(other, 'i', 0x2310)[0], _numbers(other, 'f', 0x2318)[0]
        theirs = between(room.path(far)[:2, :3], math.radians(_numbers(other, 'f', 0x2328)[0]), at, (0, 0, 0), 1.0).place
    else:
        theirs = lambda times: (np.array([other['position']]),)

    def place(times):
        here, turned, _scale = own.place(times)
        to = theirs(times)[0] - here
        turned[:, :2], turned[:, 2] = o['rotation'][:2], np.unwrap(np.arctan2(to[:, 1], to[:, 0]))
        return here, turned, o['scale']
    return Moves(own.seconds, place)


def planet_buster(room, o):
    """l12/mobys/planetbuster_maximus_part.c: the machine waits at the start of its path, bobbing and rocking, with its 17 parts. The
    game adds 0.7 units of a sine and pulls the height back by a spring; what is left of it, 0.14, was measured."""
    path = room.path(_numbers(o, 'i', 0x5C0)[0])[:, :3]
    ahead, (rock, one, two) = path[1] - path[0], (room.words(at)[0] for at in (0x161F30, 0x161F28, 0x161F2C))
    whole = sways(room, o, [(2, 0.14, 1.2217305)], position=path[0] + (0, 0, 3), rotation=(0, 0, math.atan2(ahead[1], ahead[0])),
                  product=(rock, math.radians(one), math.radians(two)))
    parts = [_numbers(o, 'i', 0x20 + 0x30 * k)[0] for k in range(17)]
    return {o['index']: whole, **{i: carried(room.objects[i], o, whole) for i in parts if i >= 0}}


def freight(room, o):
    """l14/mobys/shuttle.c: a ship on its path with a Versa-target 3.5 units above it, which keeps its own turn."""
    path, (target, joint) = _numbers(o, 'i', 0x74)[0], _numbers(o, '2i', 0x150)
    flight = pilot(room, dict(o, position=room.path(path)[0, :3]), 0xF0, True, 0x130) if path >= 0 else None   # it starts there
    if flight is None or target < 0 or joint >= 0:
        return flight
    offset, own = np.eye(4), np.eye(4)
    offset[3, :3], thing = _numbers(o, '3f', 0x160), room.objects[target]
    own[:3, :3] = _columns(thing)[:3, :3]
    return {o['index']: flight, target: Hung(flight.seconds, flight.sample, flight.start, flight.gone, offset=offset, own=own)}


def column_pieces(room, o):
    """l14/mobys/unfolding_column.c: its six pieces, unfolded and swung down from it by ``UNFOLDED``. ``spawned.column`` has the hinge."""
    ahead = _columns(dict(o, scale=1.0))[0, :3]
    down = ahead * math.sin(UNFOLDED) + (0, 0, math.cos(UNFOLDED))
    pieces = [room.objects[i] for i in _numbers(o, '6i', 0x28)]
    return {piece['index']: Still(tuple(ahead * 0.48 + o['position'] + down * (1.05 * k)),
                                  (piece['rotation'][0], math.pi / 2, piece['rotation'][2]), piece['scale']) for k, piece in enumerate(pieces)}


UNFOLDED = 3.15   # radians: measured in the running game; its hinge stands at 3.176


def lab_door(room, o):
    """l10/mobys/lab_door.c: up."""
    return put(o, dz=4.0)


def gate(room, o):
    """l10/mobys/gate.c: aside."""
    return put(o, dy=-3.75)


def turned_bar(room, o):
    """l11/mobys/pokitaru_paired_rotation.c: one half of a pair, turned out of the way; ``spawned.bars`` has the other."""
    return put(o, rotation=np.add(o['rotation'], (0, 0, PAIRED))) if room.number == 11 else None


PAIRED = 0.20769417


def path_lift(room, o):
    """l14/mobys/elevator.c: waits at the start of its path."""
    return Still(tuple(room.path(_numbers(o, 'i', 0xA0)[0])[0, :3]), _numbers(o, '3f', 0xD0), o['scale'])


def skyline(room, o):
    """l16/mobys/path_walker.c: the traffic around Kalebo III. The ships of a path are spread over it in any order, each a little above
    or below it. In the game each has a speed of its own, 5 to 15 points of the path a second, and a faster ship trades it with the one
    ahead; it also moves ships that nobody sees. Here all go at the middle of those speeds, which keeps them apart."""
    index, key = _numbers(o, 'i', 0)[0], ('skyline', o['group'])
    if key not in room.kept:
        members = [thing['index'] for thing in room.objects if thing['group'] == o['group'] and 1667 <= thing['number'] <= 1671]
        room.kept[key] = np.random.default_rng(o['group']).permutation(members).tolist()
    order, points = room.kept[key], room.path(index)
    (slow, fast), (up, down), size = room.words(0x161E70, '2f'), room.words(0x161E7C, '2f'), room.words(0x161E94)[0]
    seconds, lift = (len(points) - 1) / ((slow + fast) / 2), room.random(o).uniform(down, up)

    def place(times):
        positions, rotations, _lean = camera_path(points, times / seconds * (len(points) - 1), False)
        return positions + (0, 0, lift), rotations, o['scale'] * size
    return Moves(seconds, place, (order.index(o['index']) + 1) / len(order) * seconds, [(seconds, seconds)])


def sign(room, o):
    """l16/mobys/gadgetron_sign.c"""
    return replace(spins(o, -0.2617994, position=(*o['position'][:2], 160.0)), scale=4.0)


def replace(movement, scale):
    """The same movement of an object ``scale`` times as large."""
    place = movement.place

    def larger(times):
        positions, rotations, size = place(times)
        return positions, rotations, size * scale
    return Moves(movement.seconds, larger, movement.start, movement.gone)


def floating_prize(room, o):
    """l16/mobys/spinning_sprite_effect.c: 0.9 units above the ground, if that is near."""
    x, y, z = o['position']
    ground = room.ground(o['position'])
    return replace(spins(o, 4.1887903, position=(x, y, ground + 0.9 if abs(ground - z) < 1 else z)), scale=0.9)


def box_lift(room, o):
    """l16/mobys/elevator.c: waits at the top of its cylinder."""
    matrix, _into, _rotation = room.box(_numbers(o, 'i', 0xA0)[0], CYLINDERS)
    return Still((*o['position'][:2], matrix[3, 2] + matrix[2, 2] + room.words(0x161EAC)[0]), o['rotation'], o['scale'])


def course_door(room, o):
    """l16/mobys/door.c: open by 1.5 units where a course begins that waits for Ratchet (l16/mobys/test_dummy_challenge.c)."""
    groups = {_numbers(course, 'i', 4)[0] for course in room.objects if course['number'] == 654 and _numbers(course, 'i', 0xC)[0] != -1}
    return along_axis(o, 0, 1.5) if o['group'] in groups else None


def moored_boat(room, o):
    """l11/mobys/pokitaru_boat.c: waits at the start of its path, bobbing."""
    path = room.path(_numbers(o, 'i', 0xA0)[0])
    return sways(room, o, [(2, 0.13, 1.5707964)], position=path[0, :3], product=(0.0418879, 0.43633232, 0.61086524))


def hatch(room, o):
    """l11/mobys/link_triggered_moby_motion.c: the first of a pair; ``spawned.halves`` has the second."""
    size = _numbers(o, 'f', 0xC)[0]
    return put(o, dz=size * 1.9, scale=size)


def bottom_lift(room, o):
    """l13/mobys/elevator.c: goes down when the level starts, and waits there."""
    return Still((*o['position'][:2], _numbers(o, 'f', 0x64)[0]), o['rotation'], o['scale'])


def _is_open(room, link, state):
    """Whether a door of Oltanis Orbit is open that waits for something to be in a state: nothing, or a lift that is down."""
    return link < 0 or room.objects[link]['number'] == 244 and state == 7


def turned_flap(room, o):
    """l13/mobys/linked_moby_rotation.c: a door's flap; it hangs open where the lift it waits for is down."""
    (link, state), size, begins = _numbers(o, '2i', 0x10), _numbers(o, 'f', 0x38)[0], _numbers(o, 'i', 0x3C)[0]
    turn = np.radians(_numbers(o, '3f', 0x1C)) if begins or _is_open(room, link, state) else np.zeros(3)
    return put(o, rotation=np.add(o['rotation'], turn), scale=size if size > 0 else None)


def lift_door(room, o):
    """l16/mobys/door.c as Oltanis Orbit uses it: a half of a lift's door, away from its place where the lift is there."""
    link, state = _numbers(o, '2i', 0x10)
    return put(o, *_numbers(o, '3f', 0x1C)) if _is_open(room, link, state) else None


def barn_door(room, o):
    """l15/mobys/swinging_door.c: shut, 35 degrees from where it is placed. It opens for whoever comes near."""
    turn = math.radians(-35.0 if _numbers(o, 'i', 0x10)[0] else 35.0)
    return put(o, rotation=(*o['rotation'][:2], o['rotation'][2] + turn))


def fleet_shuttle(room, o):
    """l17/mobys/shuttle.c: waits at the second of its stops."""
    matrix, _into, rotation = room.box(_numbers(o, 'i', 0x7C)[0])
    return Still(tuple(matrix[3, :3]), tuple(rotation), room.words(0x1623AC)[0])


def green_lock(room, o):
    """l18/mobys/thruster_pack_lock_green.c: sunk into the ground below it. ``spawned.locks`` has what stands above."""
    x, y, z = o['position']
    return Still((x, y, room.ground((x, y, z + 1.0)) + room.words(0x1619A0)[0]), o['rotation'], room.words(0x161998)[0])


def red_lock(room, o):
    """l18/mobys/thruster_pack_lock_red.c: one of the two rises when the level starts."""
    return put(o, dz=room.words(0x161A18)[0], scale=room.words(0x161A10)[0]) if _numbers(o, 'i', 0x60)[0] else None


def on_the_ground(room, o):
    """shared/props/hydrodisplacer_faucet.c and l07's class 878: put on the ground below them, if there is any within 10 units."""
    x, y, z = o['position']
    ground = room.ground(o['position'])
    return Still((x, y, ground), o['rotation'], o['scale']) if ground and abs(ground - z) < 10 else None


def falling_platform(room, o):
    """l07/mobys/command_falling_platform.c: half of them, at random, are turned around."""
    return put(o, rotation=np.add(o['rotation'], (0, 0, math.pi))) if room.random(o).integers(2) else None


RULES = {
    341: on_the_ground, 878: on_the_ground, 1069: falling_platform,
    240: hoven_platform, 1259: beam_post, 1274: planet_buster, 557: freight, 1395: column_pieces, 685: path_lift, 1416: lowered(0.35),
    **dict.fromkeys(range(1667, 1672), skyline), 1891: sign, 470: floating_prize, 1826: box_lift, 647: course_door, 1410: hovering_taxi,
    1075: moored_boat, 1159: hatch, 244: bottom_lift, **dict.fromkeys((127, 128, 159, 169), turned_flap), 129: lift_door, 130: lift_door,
    93: barn_door, 1448: fleet_shuttle, 583: green_lock, 586: red_lock,
    660: fighter_jet, 688: bomber, 666: stationary_ship, 703: piston_platform, 705: fan, 712: hovering_taxi, 715: piston_platform,
    **dict.fromkeys((104, 106, 1129), bridge), **dict.fromkeys((182, 183, 360, 1063, 1078, 1079, 1131), door),
    **dict.fromkeys((1013, 1014, 1064, 1065), sliding_door), 735: rocket_door, 736: rocket_door, 353: gate, 1015: lab_door, 1282: lab_door, 65: turned_bar,
    **dict.fromkeys((75, 115, 116, 117, 118, 119, 120, 132, 795), traffic),
    822: train, 825: spinning_sign, 868: gliding_platform, 905: gliding_platform, 928: gliding_platform,
    617: last_point, 434: booster, 481: hovering_platform, **dict.fromkeys((466, 480, 485, 486, 488, 490, 493, 494, 495, 498, 555), plow),
    810: rocking_platform, 812: riding, 79: scenery_ship, 984: television, 823: swaying_lamp, 998: hovering_taxi,
    843: button_door, 852: rising_bridge, 853: rising_bridge, 893: puzzle_door, 895: grill_door, 830: lowered(0.35),   # floor_button.c
    1143: vendor_orb, 707: turning_platform, 734: turning_platform, 1212: background_ship, 1213: background_ship, 1973: background_ship, 733: rocket_launcher,
    1564: pterodactyl, 438: flyer, 424: waiting_shuttle, 468: swing_gate, 469: swing_gate,
    664: floating_platform, 1766: docked_shuttle, 1320: sunken_piece, HULL: airship, LINK: airship_chain,
    792: liftcar, 713: transport_pod, 1033: cycling_platform, 1117: bobbing_platform,
    1417: flying_car, 908: enemy_fighter, 309: level_platform, 903: path_mover,
    1021: round_door, 911: swinging_vent, 1035: beam_barrier, 1054: split_door, 1118: pressed_button, 1061: ring_elevator, 1083: sized(0.7),
    1123: sized(2.5), 1048: sized(0.8), 1068: sized(2.5), **dict.fromkeys((*range(1091, 1099), 1103), warship_piece),
    13: sized(0.65),   # shared/pickups/bolt.c
    14: sized(0.7), 148: sized(2.0), 255: sized(2.0), 432: sized(1.0), 671: sized(1.5),   # measured in the running levels
    18: sized(0.667), 29: sized(1.5), 1248: sized(2.0), 1428: sized(1.0),   # magnetboots.c, blarg_turret.c, two_door_gate.c, codebot.c
    408: alarm, 794: hitbox, **dict.fromkeys(CRATES, crate),
}
_FAST = 4 * math.pi
# {class: ((joint, axis, radians a second), ...)}: joints that the class's code turns, over its sequence, by the numbers it gives
# them: see ``moby.listed_joint``.
TURNS = {**dict.fromkeys((466, 480), ((0, 0, _FAST),)), **dict.fromkeys((485, 486, 494, 495, 498, 555), ((0, 2, _FAST),)),   # l04/mobys/snow_plow.c
         **dict.fromkeys((488, 493), ((0, 2, _FAST), (1, 2, _FAST))), 1143: ((1, 2, -math.pi / 2),),   # shared/vendor/vendor_orb.c
         481: tuple((joint, 2, 18.85) for joint in range(3)),   # l04/mobys/floating_platform.c; that it is about Z is inferred
         424: ((0, 0, math.pi / 2),),   # l08/mobys/shuttle.c
         1075: tuple((joint, 0, 2.6179938) for joint in range(4))}   # l11/mobys/pokitaru_boat.c, its propellers
ONLY = {}    # class: the levels whose update function a rule follows, where another level gives the class another


def supported(level):
    return level.game == 'rac1'


# -- Going Commando: read as disassembly from the level programs of the USA disc (v2.00) --------------------------------------

LAMP, BOLT, CRYSTAL = 3358, 1134, 4551
LAMP_TURN = 0.0523599                                  # about Y, radians a tick: level 14, 0x407C00
BOLT_TURNS, BOLT_BOB = (120.0, 40.0, 20.0), 90.0       # degrees a second about X, Y and Z, and of its going up and down: level 20, 0x3C0400
BOLT_LIFT, BOLT_SWING, BOLT_SECONDS = 1.0, 0.3, 36.0   # after which all of them have come round
SCALES = {4083: 0.75, 3343: 1.3}                       # what a class's code makes of its objects' scale: levels 3 and 9, as they run


@dataclass
class Tilted(Still):
    """One that stands with its Z axis along ``up``, by the smallest turn from where the level places it."""
    up: tuple = (0.0, 0.0, 1.0)

    def columns(self):
        found, (x, y, z) = super().columns(), self.up
        cross = np.array([[0, 0, x], [0, 0, y], [-x, -y, 0]])
        found[:3, :3] = found[:3, :3] @ (np.eye(3) + cross + cross @ cross / (1 + z)).T
        return found


def bolt(o, lift=BOLT_LIFT, swing=BOLT_SWING, pace=BOLT_BOB):
    """A Platinum Bolt, which turns about its three axes and bobs, from a random start."""
    r = np.random.default_rng(o['index'])
    turns, bob = r.uniform(-math.pi, math.pi, 3), r.uniform(-math.pi, math.pi)

    def place(times):
        position = np.repeat(np.array([o['position']], np.float64), len(times), 0)
        position[:, 2] += lift + swing * np.sin(bob + math.radians(pace) * times)
        return position, turns + np.radians(BOLT_TURNS) * times[:, None], 1.0
    return Moves(BOLT_SECONDS, place)


def grounded(o, collision):
    """A crystal, which stands on the ground below it and square to it (level 19, 0x421720)."""
    start = np.array([o['position']]) + (0, 0, 0.5)
    way = np.array([[0.0, 0.0, -10.5]])
    faces = collision.around(np.minimum(start, start + way)[0], start[0])
    shares, out = effects.faces(start, way, faces, np.zeros(len(faces), int))
    if not out.any():
        return Still(o['position'], o['rotation'], o['scale'])
    return Tilted((*o['position'][:2], float(start[0, 2] + way[0, 2] * shares[0]) - 0.1), o['rotation'], o['scale'], up=tuple(out[0].tolist()))


def later(level):
    """``movements`` of a level of Going Commando or Up Your Arsenal: what ``later`` has of it, what ``movers`` turns, and the classes below."""
    from nwo.games.ps2 import later as more, movers     # which need this module first
    found, notes, room = *more.movements(level), more.Room(level)
    collision, known = None, room.starts.known
    turned = movers.made(level)['mobys']
    found.update(turned)
    for o in room.objects:
        number = o['number']
        if o['index'] in turned:
            continue
        if number in CRATES and o['index'] not in room.starts.places and (stands := crate(room, o)) is not None:
            found[o['index']] = stands
        elif level.game == 'rac3':
            continue
        elif number == LAMP:
            found[o['index']] = spins(o, LAMP_TURN * TICK, 1)
        elif number == BOLT:
            found[o['index']] = bolt(o)
        elif number == CRYSTAL:
            collision = collision or effects.Collision(level.block(struct.unpack_from('<i', level.index, 0x14)[0]))
            found[o['index']] = grounded(o, collision)
        elif number in SCALES and not known:
            found[o['index']] = Still(o['position'], o['rotation'], o['scale'] * SCALES[number])
    return found, notes


def movements(level):
    """({a placed object's row in the table: its ``Still`` or ``Moves``}, notes), worked out once."""
    if not supported(level) and level.game not in ('rac2', 'rac3'):
        return {}, []

    def make():
        if level.game != 'rac1':
            return later(level)
        room = Room(level)
        for o in room.objects:
            room.movement(o['index'])
        return room.found, sorted(set(room.notes))
    kept = level.__dict__.setdefault('shared', {})
    if 'movements' not in kept:
        kept['movements'] = make()
    return kept['movements']


class Where:
    """Where all objects of a class are at a tick of the level's time, as ``particles.made`` asks for it."""

    def __init__(self, things, found):
        self.count, tables, self.rates, self.firsts = len(things), [], [], []
        for o in things:
            what = found.get(o['index'])
            if isinstance(what, Moves):
                keys, rate = what.keys()
                tables.append(np.where(keys[:, :3, :3].any(axis=(1, 2), keepdims=True),
                                       keys, np.nan))
                self.rates.append(rate)
                self.firsts.append(what.start * rate)
            else:
                columns = _columns(o) if what is None else what.columns()
                tables.append(np.full((1, 4, 4), np.nan) if getattr(what, 'hidden', False) else columns[None])
                self.rates.append(0.0)
                self.firsts.append(0.0)
        self.sizes = np.array([len(t) for t in tables])
        self.offsets = np.cumsum(self.sizes) - self.sizes
        self.table = np.concatenate(tables)[:, :, :3]
        self.rates, self.firsts = np.array(self.rates), np.array(self.firsts)
        self.laps = np.divide(self.sizes * TICK, self.rates, out=np.zeros(len(tables)), where=self.rates > 0)   # ticks, 0 for one that stands

    def __call__(self, tick):
        """(places (n, 3), axes (n, 3, 3) with the scale in them, a row an axis); not a number for one that is not there."""
        at = np.mod(tick / TICK * self.rates + self.firsts, self.sizes)
        low = np.minimum(at.astype(int), self.sizes - 1)
        a, b = self.table[self.offsets + low], self.table[self.offsets + (low + 1) % self.sizes]
        now = a + (b - a) * (at - low)[:, None, None]
        return now[:, 3], now[:, :3]


def where(level, numbers, found):
    """{class: its ``Where``} for those of ``numbers`` that move in ``found``, what ``movements`` says of the level."""
    things = [dict(o, index=i) for i, o in enumerate(liquids.objects(level.gameplay()))]
    classes = {number: [o for o in things if o['number'] == number] for number in numbers}
    return {number: Where(own, found) for number, own in classes.items() if any(isinstance(found.get(o['index']), Moves) for o in own)}
