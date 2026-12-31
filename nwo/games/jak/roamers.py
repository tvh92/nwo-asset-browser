"""How the lurkers and animals of Jak and Daxter walk about while Jak is close by and they have not noticed him.

Follows ``nav-enemy-patrol`` and what it calls in goal_src/jak1/engine/common-obs/nav-enemy.gc, the walking over a level's nav meshes in
engine/nav/navigate.gc, ``seek-toward-heading-vec!`` in engine/math/transformq.gc, ``trajectory`` in engine/geometry/geometry.gc or its like,
and the patrols that lurkercrab.gc, hopper.gc, kermit.gc, junglefish.gc, baby-spider.gc, swamp-rat.gc, snow-bunny.gc and village-obs.gc have
of their own (ISC, Copyright (c) 2020-2026 OpenGOAL Team). Speeds, clips and paths are game data, read from the install.

The rules run step by step, 60 a second, until a walker is back at a point it left before, and the rest of the way and of the turn is spread over
the last moments, so that the movement repeats without a jump. That repeat is the viewer's: in the game they roam at random for ever. The random
numbers stay in the game's ranges and come from the actor's own number. Not here: walkers do not step aside for each other or jump over gaps.
Places are in metres, Y up, and angles in radians from +Z to +X.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import random

import numpy as np

from nwo.games.jak.goal import METRE

STEPS = 60                    # a second
DT = 1 / STEPS
TICKS = 300                   # the game's unit of time: in a second
NONE, GAP = 3, 1              # a route that leads nowhere; the bit of a triangle that is only jumped over
THERE = 204.8 / METRE         # the way left at which a walker has arrived
AHEAD = 819.2 / METRE         # how far in front of it a turning walker aims
STRAIGHT = math.radians(2)    # the turn left from which on it walks straight
TOUCH = 409.6 / METRE         # how near to an edge counts as on it
LEAST, ENOUGH, LONGEST = 14 * STEPS, 40 * STEPS, 150 * STEPS      # steps: of the shortest repeat, until it turns back, until it is given up
JOIN = STEPS                  # the last steps, over which it comes to stand where it began
ROUTE_EVERY = 6               # steps between two looks at the route
RATE = 15.0                   # keys a second of what is handed on
IDLES = 0.2                   # the chance to stop after a walk clip, and to go on standing


def turn_to(angle):
    """The same turn, the short way round."""
    return (angle + math.pi) % (2 * math.pi) - math.pi


# -- a nav mesh ------------------------------------------------------------------------------------------

class Mesh:
    """A ``nav-mesh``: triangles seen from above, their neighbours, and for every two of them the edge that leads from one to the other."""

    def __init__(self, o, at):
        origin = np.array(o.values('3f', at + 32))
        count, polys = o.value('i', at + 184), o.value('i', at + 192)
        if not 0 < count < 256 or not 0 < polys < 256:
            raise ValueError('a nav mesh without triangles')
        corners = np.frombuffer(o.block(o.pointer(at + 188), 16 * count), '<f4').reshape(-1, 4)[:, :3]
        self.vertices = (corners + origin).astype(np.float64) / METRE
        rows = np.frombuffer(o.block(o.pointer(at + 196), 8 * polys), np.uint8).reshape(-1, 8)
        if (rows[:, 1:4] >= count).any():
            raise ValueError('a nav mesh names a corner that is not there')
        self.polys, self.next, self.gap = rows[:, 1:4].tolist(), rows[:, 4:7].tolist(), (rows[:, 7] & GAP).astype(bool)
        self.routes, self.count = o.block(o.pointer(at + 200), (polys * polys * 2 + 7) // 8), polys
        self.flat = [(x, z) for x, _y, z in self.vertices.tolist()]
        a, b, c = (self.vertices[rows[:, 1 + i]][:, (0, 2)] for i in range(3))
        self._edges = [(p, q - p) for p, q in ((a, b), (b, c), (c, a))]

    def find(self, x, z, first=None):
        """The number of the triangle over a place, None outside. ``first``: the one to look in first."""
        if first is not None and self._inside(first, x, z):
            return first
        sides = [(x - p[:, 0]) * d[:, 1] - (z - p[:, 1]) * d[:, 0] for p, d in self._edges]
        within = ((sides[0] >= 0) & (sides[1] >= 0) & (sides[2] >= 0) | (sides[0] <= 0) & (sides[1] <= 0) & (sides[2] <= 0)) & ~self.gap
        return int(within.argmax()) if within.any() else None

    def _inside(self, poly, x, z):
        (ax, az), (bx, bz), (cx, cz) = (self.flat[i] for i in self.polys[poly])
        s, t, u = ((x - px) * (qz - pz) - (z - pz) * (qx - px) for px, pz, qx, qz in ((ax, az, bx, bz), (bx, bz, cx, cz), (cx, cz, ax, az)))
        return s >= 0 and t >= 0 and u >= 0 or s <= 0 and t <= 0 and u <= 0

    def nearest(self, x, z):
        """(triangle, x, z): the place on the mesh that is nearest."""
        found = self.find(x, z)
        if found is not None:
            return found, x, z
        best = None
        for p, d in self._edges:
            share = np.clip(((x - p[:, 0]) * d[:, 0] + (z - p[:, 1]) * d[:, 1]) / np.maximum((d ** 2).sum(1), 1e-12), 0, 1)
            at = p + d * share[:, None]
            far = (at[:, 0] - x) ** 2 + (at[:, 1] - z) ** 2
            far[self.gap] = np.inf
            i = int(far.argmin())
            if best is None or far[i] < best[0]:
                best = far[i], i, float(at[i, 0]), float(at[i, 1])
        return best[1:]

    def heights(self, places, near):
        """(n,) how high the mesh is under each of (n, 3) places; ``near`` where its first triangle stands upright."""
        out, at = [], near
        for x, _y, z in np.asarray(places).tolist():
            poly = self.nearest(x, z)[0]
            a, b, c = self.vertices[self.polys[poly]]
            whole = (b[0] - a[0]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[0] - a[0])
            if abs(whole) > 1e-9:
                u = ((x - a[0]) * (c[2] - a[2]) - (z - a[2]) * (c[0] - a[0])) / whole
                v = ((b[0] - a[0]) * (z - a[2]) - (b[2] - a[2]) * (x - a[0])) / whole
                at = float(a[1] + u * (b[1] - a[1]) + v * (c[1] - a[1]))
            out.append(at)
        return np.array(out)

    def portal(self, start, end):
        """(the next triangle on the way, the two ends of the edge to it), None where no way leads (``setup-portal``)."""
        bit = (end + start * self.count) * 2
        edge = self.routes[bit // 8] >> bit % 8 & 3
        if edge == NONE or self.next[start][edge] >= self.count:
            return None
        corners = self.polys[start]
        return self.next[start][edge], self.flat[corners[(edge + 1) % 3]], self.flat[corners[edge]]

    def way(self, x, z, poly, to, goal):
        """((x, z) to walk towards straight, the triangle it is in now) on the way to the place ``to`` in the triangle ``goal``
        (``nav-control-method-13``): the goal itself where the line there passes the next edge, else the end of the edge that the way bends round."""
        gate = self.portal(poly, goal)
        for _ in range(16):
            if gate is None or not _on_segment((x, z), *gate[1:]):
                break
            if self.gap[gate[0]]:
                return (x, z), poly
            poly = gate[0]
            gate = self.portal(poly, goal)
        if gate is None or _crosses((x, z), to, *gate[1:]):
            return to, poly
        return gate[1 + self._bend(gate, goal, to)], poly

    def _bend(self, gate, goal, to):
        """Which end of an edge: the one on whose side all of a later edge lies (``choose-travel-portal-vertex``)."""
        _next, (ax, az), (bx, bz) = gate
        dx, dz = bx - ax, bz - az
        middle = (dx * (ax + bx) + dz * (az + bz)) / 2
        for _ in range(self.count):
            later = self.portal(gate[0], goal)
            if later is None:
                break
            sides = [dx * px + dz * pz > middle for px, pz in later[1:]]
            if sides[0] == sides[1]:
                return int(sides[0])
            gate = later
        return int(math.dist(gate[1], to) >= math.dist(gate[2], to))


def _on_segment(p, a, b):
    dx, dz = b[0] - a[0], b[1] - a[1]
    share = min(max(((p[0] - a[0]) * dx + (p[1] - a[1]) * dz) / max(dx * dx + dz * dz, 1e-12), 0.0), 1.0)
    return math.hypot(a[0] + dx * share - p[0], a[1] + dz * share - p[1]) <= TOUCH


def _crosses(p, q, a, b):
    def side(m, n, r):
        return (n[0] - m[0]) * (r[1] - m[1]) - (n[1] - m[1]) * (r[0] - m[0])
    return side(p, q, a) * side(p, q, b) <= 0 and side(a, b, p) * side(a, b, q) <= 0


class Meshes:
    """The nav meshes of a level's object file, by the number of the actor that holds each."""

    def __init__(self, o):
        self.object, self.places, self._read = o, {}, {}
        for at, kind in o.types.items():
            if kind == 'entity-actor':
                mesh = o.pointer(at + 52)
                if mesh is not None and o.types.get(mesh - 4) == 'nav-mesh':
                    self.places[o.value('I', at + 48)] = mesh - 4

    def of(self, actor):
        """The ``Mesh`` that an actor walks on: its own or the one of the actor it names; None without."""
        for number in (actor['aid'], actor['lump'].get('nav-mesh-actor')):
            at = self.places.get(number[0] if isinstance(number, list) else number)
            if at is not None:
                if at not in self._read:
                    self._read[at] = Mesh(self.object, at)
                return self._read[at]
        return None


# -- the ground --------------------------------------------------------------------------------------------

class Ground:
    """The solid ground of a level, looked up from above. ``corners`` (3 n, 3): its triangles, metres."""
    UP, DOWN = 8192 / METRE, (81920 - 8192) / METRE      # how far over and under a place it is looked for

    def __init__(self, corners):
        tris = np.asarray(corners, np.float64).reshape(-1, 3, 3)
        a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
        area = (b[:, 0] - a[:, 0]) * (c[:, 2] - a[:, 2]) - (b[:, 2] - a[:, 2]) * (c[:, 0] - a[:, 0])
        flat = np.abs(area) > 1e-9      # else a wall
        self.tris, self.area = tris[flat], area[flat]
        self.low, self.high = self.tris.min(1), self.tris.max(1)

    def heights(self, places, up=UP, down=DOWN):
        """(n,) the highest ground from ``up`` over each of the (n, 3) places to ``down`` under it; nan where there is none."""
        places = np.asarray(places, np.float64)
        out = np.full(len(places), np.nan)
        for start in range(0, len(places), 64):
            some = places[start:start + 64]
            low, high = some.min(0), some.max(0)
            near = np.flatnonzero((self.low[:, 0] <= high[0]) & (self.high[:, 0] >= low[0]) & (self.low[:, 2] <= high[2]) & (self.high[:, 2] >= low[2])
                                  & (self.low[:, 1] <= high[1] + up) & (self.high[:, 1] >= low[1] - down))
            if not len(near):
                continue
            a, b, c = (self.tris[near, i] for i in range(3))
            x, z = some[:, None, 0], some[:, None, 2]
            u = ((x - a[:, 0]) * (c[:, 2] - a[:, 2]) - (z - a[:, 2]) * (c[:, 0] - a[:, 0])) / self.area[near]
            v = ((b[:, 0] - a[:, 0]) * (z - a[:, 2]) - (b[:, 2] - a[:, 2]) * (x - a[:, 0])) / self.area[near]
            y = a[:, 1] + u * (b[:, 1] - a[:, 1]) + v * (c[:, 1] - a[:, 1])
            hit = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6) & (y <= some[:, None, 1] + up) & (y >= some[:, None, 1] - down)
            found = np.where(hit, y, -np.inf).max(1)
            out[start:start + 64] = np.where(np.isfinite(found), found, np.nan)
        return out


# -- what an actor plays -------------------------------------------------------------------------------------

class Clips:
    """The clips of an actor's skeleton: ``rows`` {name or place in its art group: ``art.Clip``}. ``strides``: {the same: metres
    that it carries the actor in each of its frames}."""

    def __init__(self, rows, strides=None):
        self.rows, self.strides = rows, strides or {}

    def last(self, key):
        return self.rows[key].frames - 1

    def pace(self, key):
        """Frames in a step."""
        return self.rows[key].speed

    def frame(self, key, number):
        """The frame that the artists gave a number (``ja-aframe``)."""
        clip = self.rows[key]
        return min(max((number - clip.first) / clip.step, 0.0), self.last(key))

    def stride(self, key, frame):
        rows = self.strides[key]
        return float(rows[min(int(frame), len(rows) - 1)]) if len(rows) else 0.0


class Playing:
    """The clips an actor plays, a row a step: [clip, frame, the row that a blend starts from or -1, the share of the new]."""

    def __init__(self, clips, key):
        self.clips, self.rows = clips, []
        self.key, self.at, self.end, self.pace, self.wraps = key, 0.0, clips.last(key), 0.0, False
        self.over, self.left, self.from_ = 1, 0, -1

    def blend(self, seconds):
        """``ja-channel-push!``: go over from the pose of now."""
        self.over = self.left = max(round(seconds * STEPS), 1)
        self.from_ = len(self.rows) - 1

    def play(self, key, start=0.0, end=None, pace=1.0, wraps=False):
        self.key, self.at, self.end = key, start, self.clips.last(key) if end is None else end
        self.pace, self.wraps = self.clips.pace(key) * pace, wraps

    @property
    def done(self):
        return not self.wraps and self.at >= self.end

    def step(self):
        self.at += self.pace
        if self.wraps:
            self.at %= max(self.end, 1e-6)
        self.at = min(self.at, self.end)
        self.left = max(self.left - 1, 0)
        self.rows.append((self.key, self.at, self.from_ if self.left and self.from_ >= 0 else -1, 1 - self.left / self.over))


@dataclass
class Way:
    """A movement that repeats: ``places`` (n, 3) and ``yaws`` (n,) at ``RATE``, and what plays then."""
    places: np.ndarray
    yaws: np.ndarray
    seconds: float
    rows: list = field(repr=False)            # of ``Playing``
    span: tuple = (0, 0)                      # the steps of them that are repeated


# -- walking ----------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Info:
    """What of a ``nav-enemy-info`` a patrol asks for: clips by their place, metres, radians and seconds."""
    idle: int
    walk: int
    turn: int
    jump: int
    land: int
    speed: float
    rotate: float
    turn_time: float
    acceleration: float
    aligned: bool           # the walk clip says how fast it goes
    momentum: bool
    grounded: bool
    jump_least: float
    jump_factor: float
    jump_start: float       # the number of the frame in which it leaves the ground

    @classmethod
    def read(cls, found):
        """From the fields of the record in the source."""
        def value(name, default=0.0):
            part = found.get(name, default)
            part = part[-1] if isinstance(part, list) else part
            return float(part)
        return cls(*(int(value(f'{name}-anim', -1)) for name in ('idle', 'walk', 'turn', 'jump', 'jump-land')), value('walk-travel-speed'),
                   math.radians(value('walk-rotate-speed')), value('walk-turn-time', 0.1), value('walk-acceleration'),
                   *(found.get(name) == '#t' for name in ('use-align', 'use-momentum', 'move-to-ground')), value('jump-height-min'),
                   value('jump-height-factor'), value('jump-anim-start-frame'))


class Walker:
    """One actor on its mesh. ``points`` (n, 3): the places it goes to by turns, its path. ``run`` gives the ``Way``."""

    def __init__(self, mesh, points, place, yaw, info, clips, seed):
        self.mesh, self.points, self.info, self.clips, self.chance = mesh, [tuple(row) for row in np.asarray(points)[:, (0, 2)].tolist()], info, clips, random.Random(seed)
        self.poly, self.x, self.z = mesh.nearest(float(place[0]), float(place[2]))
        self.yaw, self.goal, self.turning, self.arrived, self.speed, self.route, self.look_again = yaw, None, False, True, 0.0, None, 0
        self.trail, self.stops, self.jumps, self.home = [], [], [], None
        self.playing = Playing(clips, info.idle)
        self.lift, self.turned = 0.0, 0.0

    # the steps

    def new_goal(self):
        """``new-patrol-point!``: a random point of the path over a metre away, in three tries."""
        if self.home is not None:
            self.goal, self.number = self.points[self.home], self.home
        else:
            for _ in range(3):
                self.number = self.chance.randrange(len(self.points))
                self.goal = self.points[self.number]
                if math.dist(self.goal, (self.x, self.z)) > 1.0:
                    break
        self.goal_poly, *self.goal = self.mesh.nearest(*self.goal)
        self.goal = tuple(self.goal)
        self.turning, self.arrived, self.route, self.turned = True, False, None, 0.0

    def arrive(self):
        self.arrived = True
        self.stops.append((len(self.trail), self.points.index(self.points[self.number])))      # a path may end where it starts

    def seek(self, way, rotate=None, over=None):
        """``seek-toward-heading-vec!``"""
        error = turn_to(way - self.yaw)
        most = min((rotate or self.info.rotate) * DT, 5 * abs(error) / ((over or self.info.turn_time) * TICKS))
        self.yaw += min(max(error, -most), most)
        self.turned += min(abs(error), most)

    def walk(self, pace=None):
        """``nav-enemy-patrol-post``: a step towards the goal, a new one after an arrival. ``pace``: metres a second, else the walk's."""
        if self.arrived:
            self.new_goal()
        x, z, info = self.x, self.z, self.info
        target = self.goal
        if self.turning:        # ``nav-control-method-19``: in a bend, while that stays on the mesh
            error = turn_to(math.atan2(target[0] - x, target[1] - z) - self.yaw)
            ahead = self.yaw + min(max(error, -info.rotate * DT), info.rotate * DT)
            spot = x + AHEAD * math.sin(ahead), z + AHEAD * math.cos(ahead)
            # A goal inside its bend would be circled until the bend leaves the mesh, or for ever: one round is enough here.
            self.turning = abs(error) >= STRAIGHT and self.turned < 2 * math.pi and self.mesh.find(*spot, self.poly) is not None
            if self.turning:
                target = spot
            else:
                self.route = None
        if not self.turning:
            if self.route is None or self.look_again <= 0 or math.dist(self.route, (x, z)) < TOUCH / 2:
                self.route, self.poly = self.mesh.way(x, z, self.poly, self.goal, self.goal_poly)
                self.look_again = ROUTE_EVERY
            self.look_again -= 1
            target = self.route
        dx, dz = target[0] - x, target[1] - z
        far = math.hypot(dx, dz)
        if not self.turning and math.dist(self.goal, (x, z)) < THERE or far < 1e-6:
            self.arrive()
            return
        wanted = info.speed if pace is None else pace
        if info.momentum:
            self.speed += min(max(wanted - self.speed, -info.acceleration * DT), info.acceleration * DT)
        else:
            self.speed = wanted
        share = min(self.speed * DT / far, 1.0)
        self.x, self.z = x + dx * share, z + dz * share
        self.seek(math.atan2(dx, dz))
        if self.turning:
            self.poly = self.mesh.find(self.x, self.z, self.poly) or self.poly

    def keep(self):
        """The end of a step."""
        self.playing.step()
        self.trail.append((self.x, self.z, self.yaw, self.lift))

    def play(self, key, *, walking=True, start=0.0, end=None, pace=1.0):
        """Steps through one clip."""
        self.playing.play(key, start, end, pace)
        while not self.playing.done:
            if walking:
                self.walk(self.clips.stride(key, self.playing.at) * self.playing.pace * STEPS if self.info.aligned and key in self.clips.strides
                          else walking if walking is not True else None)
            self.keep()
            yield

    def stand(self, key, seconds, pace=1.0, start=0.0):
        self.playing.play(key, start, pace=pace, wraps=True)
        for _ in range(max(round(seconds * STEPS), 1)):
            self.keep()
            yield

    def jump(self, to, gravity, key, start, least, factor, rotate=None, over=None):
        """``nav-enemy-initialize-custom-jump`` and the flight: an arc over level ground to ``to``."""
        far, (x, z) = math.dist(to, (self.x, self.z)), (self.x, self.z)
        height = max(least, factor * far)
        time = 2 * math.sqrt(2 * height / gravity)
        steps = max(round(time * STEPS), 1)
        self.playing.play(key, start)
        first = len(self.trail)
        for step in range(1, steps + 1):
            share = step / steps
            self.x, self.z = x + (to[0] - x) * share, z + (to[1] - z) * share
            self.lift = 4 * height * share * (1 - share)
            if rotate and far > 1e-6:
                self.seek(math.atan2(to[0] - x, to[1] - z), rotate, over)
            self.keep()
            yield
        self.lift = 0.0
        self.jumps.append((first, len(self.trail) - 1))
        self.poly = self.mesh.find(self.x, self.z, self.poly) or self.poly

    # the ways to patrol: each a generator that takes a step at a time

    def patrol(self, idles=IDLES, pause=False):
        """``nav-enemy-patrol``: the walk clip over and over, at times standing for one or more of the idle clip. ``pause``: it glides to a stop."""
        info, pace = self.info, self.chance.uniform(0.9, 1.1)
        while True:
            yield from self.play(info.walk, pace=pace)
            if self.chance.random() < idles:
                self.playing.blend(0.6)
                yield from self.play(info.idle, walking=1e-9 if pause else False, pace=pace)
                while self.chance.random() < idles:
                    yield from self.play(info.idle, walking=1e-9 if pause else False, pace=pace)
                self.playing.blend(0.6)

    def crab(self):
        idle, wake, walk, peek, back = (f'lurkercrab-{name}' for name in ('idle', 'idle-to-walk', 'walk', 'peek', 'peek-to-walk'))
        frame = self.clips.frame
        while True:
            for _ in range(6):
                yield from self.play(walk)
            if self.chance.random() < IDLES:
                self.playing.blend(0.6)
                while True:
                    yield from self.stand(idle, 2, 0.0, frame(idle, 1))
                    if self.chance.random() >= IDLES:
                        break
                yield from self.play(wake)
            yield from self.play(peek, start=frame(peek, 1), end=frame(peek, 30))
            for _ in range(2):
                yield from self.play(peek, start=frame(peek, 30), end=frame(peek, 60))
            yield from self.play(back, start=frame(back, 60), end=frame(back, 90))

    def hop(self):
        """``hopper``: half a second of rest, a turn, and a leap of up to four metres."""
        info = self.info
        while True:
            self.playing.blend(0.075)
            yield from self.stand('hopper-idle', 0.5)
            if self.arrived:
                self.new_goal()
            to, self.poly = self.mesh.way(self.x, self.z, self.poly, self.goal, self.goal_poly)
            far = math.dist(to, (self.x, self.z))
            if far > 4.0:
                to = self.x + (to[0] - self.x) * 4 / far, self.z + (to[1] - self.z) * 4 / far
            way = math.atan2(to[0] - self.x, to[1] - self.z)
            if far > 1e-6 and abs(turn_to(way - self.yaw)) > math.radians(30):
                self.playing.blend(0.2)
                self.playing.play(info.turn, pace=0.75, wraps=True)
                while abs(turn_to(way - self.yaw)) > math.radians(10):
                    self.seek(way)
                    self.keep()
                    yield
            self.playing.blend(0.1)
            yield from self.jump(to, 100.0, info.jump, self.clips.frame(info.jump, info.jump_start), info.jump_least, info.jump_factor, info.rotate, info.turn_time)
            self.playing.blend(0.075)
            yield from self.play(info.land, walking=False)
            if math.dist(self.goal, (self.x, self.z)) < max(THERE, 0.1):
                self.arrive()

    def frog(self):
        """``kermit``: it slides on its hops, over the ground."""
        while True:
            if self.arrived:
                self.new_goal()
            yield from self.play('kermit-idle', walking=False, pace=3.0)
            self.playing.blend(0.1)
            far = min(5.0, math.dist(self.goal, (self.x, self.z)))
            key, first, last, steps = ('kermit-longhop', 7, 29, 22) if far > 4 else ('kermit-hop', 4, 14, 10)
            self.playing.play(key)
            first, last = self.clips.frame(key, first), self.clips.frame(key, last)
            while not self.playing.done:
                if first <= self.playing.at < last and not self.arrived:
                    to, self.poly = self.mesh.way(self.x, self.z, self.poly, self.goal, self.goal_poly)
                    left = math.dist(to, (self.x, self.z))
                    share = min(far / steps / max(left, 1e-9), 1.0)
                    if left > 1e-6:
                        self.seek(math.atan2(to[0] - self.x, to[1] - self.z), math.radians(10000), 0.05)
                    self.x, self.z = self.x + (to[0] - self.x) * share, self.z + (to[1] - self.z) * share
                    if math.dist(self.goal, (self.x, self.z)) < THERE:
                        self.arrive()
                self.keep()
                yield
            self.playing.blend(0.1)

    def bunny(self):
        """``snow-bunny``: rests of 2.5 seconds, then hops to a point of its path, a little to the side of the straight way."""
        idle, key = self.info.idle, 8
        while True:
            for _ in range(min(self.chance.randrange(3), self.chance.randrange(3)) + 1):
                self.playing.blend(0.1)
                yield from self.stand(idle, 2.52, start=self.chance.uniform(0, self.clips.last(idle)))
            order = list(range(len(self.points)))
            first = self.home if self.home is not None else self.chance.choice(order)
            number = next((i for i in order[first:] + order[:first] if math.dist(self.points[i], (self.x, self.z)) >= 1.5), None)
            if number is None:
                if self.home is not None:
                    self.number = self.home
                    self.arrive()
                continue
            self.number, self.goal = number, self.points[number]
            half, length = math.dist(self.goal, (self.x, self.z)) / 2, self.chance.uniform(1.5, 5.4)
            for _ in range(40):
                far = math.dist(self.goal, (self.x, self.z))
                hop = length * min(max(1 - abs(far - half) / (2 * half), 0.3), 1.0)
                to = self.goal
                if hop + 1 < far:
                    aside = (far - hop) * math.sin(self.chance.uniform(-math.pi / 2, math.pi / 2)) / far
                    dx, dz = self.goal[0] - self.x, self.goal[1] - self.z
                    to = self.goal[0] + dz * aside, self.goal[1] - dx * aside
                    dx, dz = to[0] - self.x, to[1] - self.z
                    share = min(hop / math.hypot(dx, dz), 1.0)
                    to = self.mesh.nearest(self.x + dx * share, self.z + dz * share)[1:]
                self.playing.blend(0.1)
                way = math.atan2(to[0] - self.x, to[1] - self.z)
                start = self.clips.frame(key, 4)
                self.playing.play(key, 0.0, start)
                while not self.playing.done:
                    self.seek(way, math.radians(4000), 0.1)
                    self.keep()
                    yield
                yield from self.jump(to, 75.0, key, start, 1.0, 0.6, math.radians(4000), 0.1)
                if math.dist(self.goal, (self.x, self.z)) < 0.05:
                    self.arrive()
                    break

    # the repeat

    def run(self, steps):
        """The ``Way`` of a patrol, one of the generators above; ValueError when it never gets back."""
        for _ in steps:
            now = len(self.trail)
            if now >= ENOUGH and self.home is None and self.stops:
                self.home = self.stops[0][1]
            if self.stops and self.stops[-1][0] >= now - 1 and now >= ENOUGH or now >= LONGEST:
                found = self._repeat()
                if found:
                    return self._way(*found)
                if now >= LONGEST:
                    break
        raise ValueError('it does not come back to where it was')

    def _repeat(self):
        """(first step, last step) of the two visits to one point that are most alike."""
        best = None
        for i, (first, number) in enumerate(self.stops):
            for last, other in self.stops[i + 1:]:
                if other == number and LEAST <= last - first and last < len(self.trail):
                    turn = abs(turn_to(self.trail[first][2] - self.trail[last][2]))
                    cost = turn - (last - first) / ENOUGH * 0.3
                    if best is None or cost < best[0]:
                        best = cost, first, last
        return best and best[1:]

    def _way(self, first, last):
        rows = np.array(self.trail[first:last + 1])
        near = np.clip((np.arange(len(rows)) - (len(rows) - 1 - JOIN)) / JOIN, 0, 1)
        near = near * near * (3 - 2 * near)
        for column in (0, 1, 3):
            rows[:, column] += near * (rows[0, column] - rows[-1, column])
        rows[:, 2] += near * turn_to(rows[0, 2] - rows[-1, 2])
        seconds = (last - first) / STEPS
        keys = max(round(seconds * RATE), 2)
        at = np.arange(keys) * (last - first) / keys
        columns = [np.interp(at, np.arange(len(rows)), rows[:, i]) for i in range(4)]
        self.flights = [(a - first, b - first) for a, b in self.jumps if a >= first and b <= last]
        self.keys = at
        return Way(np.stack([columns[0], columns[3], columns[1]], 1), columns[2], seconds, self.playing.rows, (first, last))


def grounded(way, walker, ground, height, up=Ground.UP):
    """Set the heights of a ``Way``: its own over the ground, which is looked for around ``height``; over a leap the line between its ends."""
    places = way.places.copy()
    places[:, 1] = height
    found = ground.heights(places, up)
    good = np.isfinite(found)
    if not good.any():
        found[:] = height
    elif not good.all():
        found = np.interp(np.arange(len(found)), np.flatnonzero(good), found[good])
    for first, last in walker.flights:
        inside = np.flatnonzero((walker.keys >= first) & (walker.keys <= last))
        if len(inside) > 2:
            found[inside] = np.linspace(found[inside[0]], found[inside[-1]], len(inside))
    way.places[:, 1] += found


def poses(way, sampled):
    """(F, J, 3, 4): the joint matrices of a ``Way`` at ``RATE``, blended as its rows say, the last ones running into the first.
    ``sampled``: {clip: (frames, J, 3, 4)}."""
    first, last = way.span
    count, held = len(way.places), {}

    def pose(row):
        key, at, held_at, share = way.rows[row]
        frames = sampled[key]
        low = min(int(at), len(frames) - 1)
        now = frames[low] + (frames[min(low + 1, len(frames) - 1)] - frames[low]) * (at - low)
        if held_at < 0:
            return now
        if held_at not in held:
            held[held_at] = pose(held_at)
        return held[held_at] + (now - held[held_at]) * share
    ticks = first + np.arange(count) * (last - first) / count
    out = np.stack([pose(min(round(tick), len(way.rows) - 1)) for tick in ticks])
    joined = np.clip(1 - (last - ticks) / (0.3 * STEPS), 0, 1)
    for i in np.flatnonzero(joined):
        out[i] += (out[0] - out[i]) * joined[i]
    return out.astype(np.float32)
