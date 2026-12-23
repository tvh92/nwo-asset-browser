"""The objects Ratchet & Clank's levels make when they start, besides those their gameplay files place: where they stand and how they
move, without running the game.

Written by hand from Lombyte's decompilation of this very disc (https://github.com/lombyte-project/Lombyte, GPL-3.0); the
comments name its files, from ``src/overlays/``. Left out: what is there only in a fight, by what the player does or in a cutscene,
and characters, crates, pickups and what they carry.

``made(level)`` gives ``Group``s, one per class and maker. ``Group.at(clock, eye)`` gives where its objects are at the level's time.
An object hangs on the object that makes it where the gameplay file places that one: the viewer does not move the makers along
their paths. Where the game copies Ratchet's light and colour, an object takes its maker's here. ``owners``: the classes of the
characters a group belongs to, for leaving it out with them.
"""
from __future__ import annotations

import math
import struct

import numpy as np

from nwo.games.ps2 import anim, liquids, moby, moby_motion, world

GADGEBOT = 857
WHITE = (0x40, 0x40, 0x40)               # the colour of an object that is given none
MIRROR = np.array([1.0, -1.0, 1.0])      # flag 0x8000: the model's second axis turned around


def unit(vectors):
    length = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return np.divide(vectors, length, out=np.zeros_like(vectors, float), where=length > 0)


def on_ground(r, things, up=1.0, down=4.0):
    """[(object, its place put on the ground below it)] of objects whose code does so when they start. ``r``: ``glows.Reader``."""
    found = []
    for thing in things:
        x, y, z = thing['position']
        ground = r.collision.highest(x, y, z + up, z - down) if r.collision else None
        found.append((thing, (x, y, z if ground is None else ground)))
    return found


def matrix(place, rotation, scale=1.0, mirrored=False):
    """(4, 3): the axes, a row each, and the place."""
    out = world.euler_columns(np.array([place], np.float64), np.array([rotation], np.float64), np.array([scale]))[0, :, :3]
    if mirrored:
        out[:3] *= MIRROR[:, None]
    return out


def whole(matrices):
    """(..., 4, 3) matrices with their fourth column."""
    return np.concatenate([matrices, np.broadcast_to(np.array([[0.0], [0], [0], [1]]), (*matrices.shape[:-1], 1))], -1)


def own(thing, scale=1.0):
    return matrix(thing['position'], thing['rotation'], scale)


# -- joints ------------------------------------------------------------------------------------------------

POINTS = 0x1C                            # a class's points: a count and an offset each to (u16 joints, u16, the joints down to it)


def point_joint(blob, point):
    """The joint a point of a class sits on."""
    at = struct.unpack_from('<i', blob, POINTS)[0]
    if at <= 0 or not 0 <= point < struct.unpack_from('<i', blob, at)[0]:
        raise ValueError(f'the class has no point {point}')
    at = struct.unpack_from('<i', blob, at + 4 + point * 4)[0]
    return blob[at + 3 + struct.unpack_from('<H', blob, at)[0]]


class Joints:
    """Where a point of objects of one class is as they move: the sequence the viewer shows them in (``moby_motion``), at its
    clock."""

    def __init__(self, r, things, point):
        number, level = things[0]['number'], r.level
        start = next(row[1] for row in level.classes('moby') if row[0] == number)
        blob = level.block(start)
        skeleton, joint = moby.skeleton(blob, level.game), point_joint(blob, point)
        self.matrices = np.stack([own(thing, thing['scale']) for thing in things])
        self.rate, offsets = 0.0, dict(anim.sequence_offsets(blob))
        if offsets:
            slot, whose = moby_motion.choice(level.game, number, sorted(offsets), True)
            keys = anim.read(blob, offsets[slot], len(skeleton['joints']), level.game, skeleton['inherits'])
            rig = anim.rig(skeleton, anim.own_joints(keys, skeleton['joints']))
            fps, q, t, s = anim.pose(keys, rig)
            frames = anim.worlds(q, t, s, [j['parent'] for j in rig['joints']])[:, joint]
            if whose == moby_motion.ASSUMED and not moby_motion.closes(keys, skeleton['scale'] / moby.UNITS):
                frames = frames[:1]
            self.rate = fps
        else:
            frames = skeleton['binds'][None, joint]
        back = np.argsort(moby.AXES)                         # from the viewer's axes to the games', a row an axis
        self.turns, self.places = frames[:, :3, :3][:, back][:, :, back].transpose(0, 2, 1), frames[:, :3, 3][:, back]

    def _now(self, values, clock):
        at = clock * self.rate % len(values)
        first = int(at)
        return values[first] + (values[(first + 1) % len(values)] - values[first]) * (at - first)

    def __call__(self, clock):
        """The point's (n, 3) places."""
        return self._now(self.places, clock) @ self.matrices[:, :3, :3] + self.matrices[:, 3, :3]

    def frames(self, clock):
        """Its (n, 4, 3) matrices, their axes one long."""
        turn = unit(self._now(self.turns, clock) @ self.matrices[:, :3, :3])
        return np.concatenate([turn, self(clock)[:, None]], 1)


# -- groups --------------------------------------------------------------------------------------------------

class Group:
    """Objects of class ``number``: ``matrices`` (n, 4, 3) in the games' axes, over the class's own scale; ``colours`` and
    ``selects`` say how each is lit."""

    moves, owners = False, ()

    def __init__(self, number, matrices, makers=None):
        self.number, self.matrices = number, np.asarray(matrices, np.float64).reshape(-1, 4, 3)
        count = len(self.matrices)
        makers = [makers[k * len(makers) // count] for k in range(count)] if makers else [None] * count
        self.colours = [maker['colour'] if maker else WHITE for maker in makers]
        self.selects = [maker['select'] if maker else 0 for maker in makers]

    def at(self, _clock, _eye):
        """(matrices, alphas)."""
        return self.matrices, np.ones(len(self.matrices))

    def rows(self, clock, eye):
        """What the viewer keeps of each object, as ``live_effects.Effects.set_objects`` takes it."""
        matrices, alphas = self.at(clock, eye)
        found = world.rows(whole(matrices))
        found[:, 3], found[:, 7], found[:, 11] = np.arange(len(found)), alphas, 0.0
        return found.astype(np.float32)


class Turning(Group):
    """shared/props/energy_sphere.c: they turn about the three axes at once."""

    moves, RATES = True, np.radians([580.0, 180.0, 140.0])

    def __init__(self, number, places, scale, seed=1):
        self.places, self.scale = np.array(places, np.float64), scale
        self.turns = np.random.default_rng(seed).uniform(-math.pi, math.pi, (len(places), 3))
        super().__init__(number, self.at(0.0, None)[0])

    def at(self, clock, _eye):
        found = world.euler_columns(self.places, self.turns + self.RATES * clock, np.full(len(self.places), self.scale))[:, :, :3]
        return found, np.ones(len(found))


class Halos(Group):
    """shared/vendor/vendor.c: what hovers above a vendor and grows as the camera, which stands for Ratchet, comes near."""

    moves = True
    OPEN, SHUT, RATE, SIZE, HIGH = (16.0, 8.0), (18.0, 10.0), 6.0, 2.5, 2.95

    def __init__(self, things):
        super().__init__(1143, [matrix(np.add(thing['position'], (0, 0, self.HIGH)), (0, 0, 0)) for thing in things])
        self.near, self.size, self.clock = np.zeros(len(things), bool), np.zeros(len(things)), None
        self.places = np.array([thing['position'] for thing in things])

    def at(self, clock, eye):
        away = np.stack([np.linalg.norm((self.places - eye)[:, :2], axis=1), np.abs(self.places[:, 2] - eye[2])], -1)
        self.near = np.where(self.near, (away <= self.SHUT).all(1), (away <= self.OPEN).all(1))
        gone = 0.0 if self.clock is None else min(max(clock - self.clock, 0.0), 0.1)
        self.clock = clock
        self.size = np.clip(self.size + np.where(self.near, self.RATE, -self.RATE) * gone, 0.0, 1.0)
        found = self.matrices.copy()
        found[:, :3] *= np.maximum(self.size, 1e-4)[:, None, None] * self.SIZE
        return found, (self.size > 0).astype(float)


class Movers(Group):
    """l03/mobys/path_mover_spawner.c, path_mover.c: a row that moves along a path, a new one at its start every 2.9 units."""

    moves, SPEED, APART = True, 3.0, 2.9

    def __init__(self, number, paths, makers):
        self.paths = []
        for path in paths:
            step = np.linalg.norm(path[1] - path[0])
            way = path[-1] - path[0]
            count = max(1, math.ceil((len(path) - 2) * step / self.APART))
            self.paths.append((path, step, count, matrix((0, 0, 0), (0, 0, math.atan2(way[1], way[0])))[:3]))
        self.counts = [count for _path, _step, count, _turn in self.paths]
        super().__init__(number, self.at(0.0, None)[0])
        self.colours = [maker['colour'] for maker, count in zip(makers, self.counts) for _ in range(count)]
        self.selects = [maker['select'] for maker, count in zip(makers, self.counts) for _ in range(count)]

    def at(self, clock, _eye):
        found, shown = [], []
        for path, step, count, turn in self.paths:
            along = (np.arange(count) * self.APART + clock * self.SPEED % self.APART) / step
            first = np.minimum(along.astype(int), len(path) - 2)
            places = path[first] + (path[first + 1] - path[first]) * (along - first)[:, None]
            found.append(np.concatenate([np.broadcast_to(turn, (count, 3, 3)), places[:, None]], 1))
            shown.append(along < len(path) - 2)
        return np.concatenate(found), np.concatenate(shown).astype(float)


class Gunship:
    """l08/mobys/gunship.c: the parts of the gunship. Three of them turn, and carry the rest. The one with the gun looks at the
    camera, which stands for Ratchet."""

    SPIN = math.radians(30.0)
    # (class, the part it hangs on, its own point, that part's point, mirrored); part 0 is the ship.
    LINKS = {3: (449, 0, 0, 2, False), 1: (450, 0, 0, 3, False), 2: (450, 0, 0, 4, True), 7: (448, 0, 0, 0, False), 8: (448, 0, 1, 1, False),
             9: (448, 8, 1, 0, False), 5: (445, 9, 0, 0, False), 6: (442, 7, 1, 1, False), 4: (441, 6, 0, 0, False),
             **{first + k: (443, on, 0, k + 2, False) for first, on in ((10, 7), (18, 8), (26, 9)) for k in range(8)}}
    TURNS = {7: 1, 8: -1, 9: 1}

    def __init__(self, r, ship):
        points = {(number, point) for number, _on, point, _at, _m in self.LINKS.values()}
        points |= {(ship['number'] if on == 0 else self.LINKS[on][0], at) for _n, on, _p, at, _m in self.LINKS.values()}
        self.local, zero = {}, dict(position=(0, 0, 0), rotation=(0, 0, 0), settings=b'')
        for number, point in points:
            self.local[number, point] = Joints(r, [dict(zero, number=number, scale=ship['scale'] if number == ship['number'] else 1.0)], point)(0.0)[0]
        self.ship = ship
        self.clock, self.found = None, None

    def parts(self, clock, eye):
        """{part: its (4, 3) matrix}."""
        if self.clock == clock and self.found:
            return self.found
        yaw, found = self.ship['rotation'][2], {0: own(self.ship)}
        for part, (number, on, point, at, mirrored) in self.LINKS.items():
            holder = found[on]
            holding = self.local[self.ship['number'] if on == 0 else self.LINKS[on][0], at] @ holder[:3] + holder[3]
            turn = (0.0, 0.0, yaw)
            if part in self.TURNS:
                turn = (self.TURNS[part] * self.SPIN * clock, 0.0, yaw)
            elif part == 3 and eye is not None:
                turn = (0.0, 0.0, math.atan2(eye[1] - holding[1], eye[0] - holding[0]))
            frame = matrix((0, 0, 0), turn, mirrored=mirrored)
            frame[3] = holding - self.local[number, point] @ frame[:3]
            found[part] = frame
        self.clock, self.found = clock, found
        return found


class Parts(Group):
    """The gunship's parts of one class."""

    moves = True

    def __init__(self, number, gunship):
        self.gunship, self.which = gunship, [part for part, link in gunship.LINKS.items() if link[0] == number]
        super().__init__(number, self.at(0.0, None)[0], [gunship.ship])

    def at(self, clock, eye):
        parts = self.gunship.parts(clock, eye)
        return np.stack([parts[k] for k in self.which]), np.ones(len(self.which))


# -- what each level makes --------------------------------------------------------------------------------

def still(number, makers, place):
    """[a group that stands still]: ``place(maker)`` gives one matrix or a list of them."""
    found = [np.asarray(place(maker), np.float64).reshape(-1, 4, 3) for maker in makers]
    return [Group(number, np.concatenate(found), [maker for maker, some in zip(makers, found) for _ in some])] if found else []


def halos(r):
    things = r.objects(11)
    return [Halos(things)] if things else []


def pads(r):
    """shared/enemies/gadgebot_spawn_pad.c and gadgebot_spawn_container.c: under and around a gadgebot that waits."""
    things = [dict(thing, position=place) for thing, place in on_ground(r, r.objects(GADGEBOT))]
    place = lambda thing: matrix(thing['position'], (0, 0, thing['rotation'][2]))
    found = still(303, things, place) + still(302, things, place)
    for group in found:
        group.owners = (GADGEBOT,)
    return found


def wheels(r):
    """shared/props/group_rotator.c: the seven other parts of a wheel of eight."""
    def place(thing):
        x, y, z = thing['rotation']
        found = [own(dict(thing, rotation=(x + math.radians(45 * k), y, z))) for k in range(1, 8)]
        for part in found:
            part[3] += part[2] * 3.109
        return found
    return still(1021, r.objects(1021), place)


def drawbridge(r):
    """l06/mobys/drawbridge.c: its rows of plates, drawn in. The twenty rails of each side stand in one place, so one is given."""
    def rails(thing):
        base = own(thing)
        return [np.vstack([base[:3], base[3] + np.array([-0.49, side, 0.0]) @ base[:3]]) for side in (2.0, -2.0)]

    def plates(thing):
        base, found = own(thing), []
        for k in range(10):
            least = -0.6 + (4 - k) * 0.25
            for side, along in ((2.0, max(-2.0 * k, least)), (-2.0, max(-2.0 * k - 1.0, least))):
                found.append(np.vstack([base[:3], base[3] + np.array([-0.49 + along, side, 0.0]) @ base[:3]]))
        return found
    return still(1029, r.objects(1028), rails) + still(1030, r.objects(1028), plates)


def spheres(r):
    """shared/props/energy_sphere_holder.c"""
    places = [np.add(thing['position'], (0, 0, 0.85)) for thing in r.objects(1038)]
    return [Turning(1040, places, 3.0)] if places else []


def doors(r):
    """l06/mobys/split_door.c: the other half of a door, which stands open where its settings name no box to open it."""
    apart = float(r.array(0x161F20, '<f4', 1)[0]) if r.number == 6 else 0.0

    def place(thing):
        found = own(thing)
        box, mode = struct.unpack_from('<2i', thing['settings'])
        if box < 0 and mode != 2:
            found[3] -= found[2] * apart
        return found
    return still(1055, r.objects(1054), place)


def teleporters(r):
    """shared/props/teleporter.c, l11/mobys/teleporter.c: the three leaves of a teleporter, shut."""
    def place(thing):
        found, (x, _y, z) = [], thing['rotation']
        for k in range(3):
            leaf = matrix(thing['position'], (x, math.radians(-20.0), z + k * math.tau / 3))
            leaf[3] += leaf[0] * -1.2 + (0, 0, -0.4)
            found.append(leaf)
        return found
    return still(315, r.objects(318 if r.number == 11 else 1135), place)


def halves(r):
    """l11/mobys/link_triggered_moby_motion.c: the second of a pair, turned over."""
    def place(thing):
        (x, y, z), size = thing['rotation'], struct.unpack_from('<f', thing['settings'], 0xC)[0]
        return matrix(np.add(thing['position'], (0, 0, size * 1.9)), (x + math.pi, y, z), size)
    return still(1159, r.objects(1159), place) if r.number == 11 else []


def grid(r):
    """l11/mobys/child_grid_controller.c: four fans of six, shut."""
    if r.number != 11:
        return []
    ahead, aside, down = r.array(0x161F40, '<f4', 3).astype(float)

    def place(thing):
        base, found = own(thing), []
        for row in range(4):
            for column in range(6):
                angle, sign = math.radians((column - 2.5) * 15.0), 1 if row & 1 else -1
                angle += sign * math.radians(90.0)
                angle = sign * min(sign * angle, math.radians(45.0))
                turn = (thing['rotation'][0], thing['rotation'][1], thing['rotation'][2] + (0.0 if row & 1 else math.pi) + angle)
                part = matrix((0, 0, 0), turn)
                part[3] = base[3] + base[0] * (ahead if row < 2 else -ahead) - part[1] * down + base[1] * aside * sign
                found.append(part)
        return found
    return still(1207, r.objects(1157), place)


def gates(r):
    """l11/mobys/two_door_gate.c: the two doors, shut."""
    place = lambda thing: [matrix(np.add(thing['position'], (0, 0, -4.0)), (0, math.radians(-90.0), thing['rotation'][2]), mirrored=side)
                           for side in (False, True)]
    return still(1247, r.objects(1248), place) if r.number == 11 else []


def shields(r):
    """l13/mobys/forcefield_tower.c, hit_proxy.c"""
    things = r.objects(170) if r.number == 13 else []
    if not things:
        return []
    places = Joints(r, things, 0)(0.0) + (0, 0, 1.1)
    return [Group(1632, [matrix(place, (0, 0, 0), 2.7) for place in places])]


def column(r):
    """l14/mobys/unfolding_column.c: its hinge."""
    def place(thing):
        found = own(thing)
        found[3] += found[0] * 0.48
        return found
    return [Group(1396, group.matrices) for group in still(1396, r.objects(1395) if r.number == 14 else [], place)]


def locks(r):
    """l18/mobys/thruster_pack_lock_green.c"""
    if r.number != 18:
        return []
    things = [dict(thing, position=place) for thing, place in on_ground(r, r.objects(583), 1.5)]
    turned = lambda thing, turn: matrix(thing['position'], np.add(thing['rotation'], (0, 0, turn)), 2.0)
    found = still(1771, things, lambda thing: turned(thing, 0.0)) + still(1776, things, lambda thing: [turned(thing, 0.0), turned(thing, math.pi)])
    return [Group(group.number, group.matrices) for group in found]


def stands(r):
    """l09/mobys/turret_base.c"""
    return still(324, r.objects(1201), own) if r.number == 9 else []


PATHS = 0x70                             # the gameplay file's paths


def path(gameplay, index):
    """The (n, 3) points of a path of the gameplay file."""
    start = struct.unpack_from('<i', gameplay, PATHS)[0]
    count, data = struct.unpack_from('<2i', gameplay, start)
    if not 0 <= index < count:
        raise ValueError(f'the level has no path {index}')
    at = start + data + struct.unpack_from('<i', gameplay, start + 16 + index * 4)[0]
    points = struct.unpack_from('<i', gameplay, at)[0]
    return np.frombuffer(gameplay, '<f4', points * 4, at + 16).reshape(-1, 4)[:, :3].astype(np.float64)


def movers(r):
    things = [thing for thing in r.objects(899) if struct.unpack_from('<i', thing['settings'])[0] >= 0] if r.number == 3 else []
    return [Movers(898, [path(r.gameplay, struct.unpack_from('<i', thing['settings'])[0]) for thing in things], things)] if things else []


def gunship(r):
    things = r.objects(444) if r.number == 8 else []
    if not things:
        return []
    ship = Gunship(r, things[0])
    return [Parts(number, ship) for number in sorted({link[0] for link in ship.LINKS.values()})]


MAKERS = (halos, pads, wheels, drawbridge, spheres, doors, teleporters, halves, grid, gates, shields, column, locks, stands, movers,
          gunship)


def made(level, reader):
    """([``Group``], notes) of a level; ``reader``: its ``glows.Reader``."""
    found, notes = [], []
    if liquids.supported(level):
        for make in MAKERS:
            try:
                found += make(reader)
            except (ValueError, IndexError, KeyError, StopIteration, struct.error) as error:
                notes.append(f'{make.__name__} left out: {error}')
    return found, notes
