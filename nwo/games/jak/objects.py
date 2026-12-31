"""The objects, characters and enemies that a level of Jak and Daxter places, for its loader (``scene.py``).

Follows what goal_src/jak1 does with an actor when a level starts: ``process-drawable-from-entity!`` in engine/entity/entity.gc (an actor stands
at its place and turn, and no size of its own counts), the setups of the types themselves (``ADJUST``, ``plat.gc``, ``collectables.gc``,
``lavatube-obs.gc``, ``sunken-fish.gc``, ``driller-lurker.gc``, ``citadel-obs.gc``), engine/util/sync-info.gc and ``curve-evaluate!`` in
engine/geometry/geometry.gc (ISC, Copyright (c) 2020-2026 OpenGOAL Team). What an actor looks like is in ``catalogue.py``, how enemies roam
in ``roamers.py``. Places, paths, speeds and clips are game data, read from the install.

It is the start of the game, and Jak stands close by without being noticed: enemies patrol, platforms move, doors are shut and what a button
or a task sets off waits. The viewer's own choices: every movement repeats, a fish keeps to one speed and one line beside its path, and what
moves in a way that is not read here stands where it waits.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import math
import random
import zlib

import numpy as np

from nwo.games.jak import anim, art, catalogue, goal, pools, roamers
from nwo.games.jak.goal import METRE
from nwo.levels.level_motion import cycle

ZONES = ('objects', 'characters', 'enemies')
ERRORS = (ValueError, IndexError, KeyError, OSError, TypeError)
COMMON = 'GAME'
WRAPS = 1 << 3                    # of an actor's options: a platform starts over at the end of its path
EASED = 0.15                      # the share of a platform's way over which it speeds up, and slows down
TURN, BOB, EVERY = 40049.777 / 65536, 1024 / METRE, 600      # a precursor orb: turns a second, metres up and down, in how many ticks
CELL = 0.6                        # how fast a power cell plays its clip from afar
FISH = (8192.0, 26624.0), (16384.0, 28672.0), 6.0            # their speeds and how far off the path they keep, unless they say so; their size
DRILLER = 15360 / METRE           # metres a second
BALLOON = 12288.0
TONGUES = {'kermit': 23}          # a joint that the game keeps short until it is needed (``joint-mod-tracker``; its numbers are one higher)
PADDLE = -5461.3335 / 65536       # turns a second


@dataclass(frozen=True)
class Adjust:
    """What the setup of a type does with its place."""
    up: float = 0.0               # metres
    turn: float = 0.0             # degrees about the upright axis
    size: float | tuple = 1.0
    upright: bool = False         # the turn of the level's file does not count
    lands: bool = False           # it is set on the ground


ADJUST = {
    'baby-spider': Adjust(size=0.63), 'bully': Adjust(lands=True), 'dark-crystal': Adjust(size=2.0), 'fireboulder': Adjust(turn=90, upright=True),
    'flutflut': Adjust(upright=True, lands=True), 'flutflutegg': Adjust(turn=-90), 'flying-lurker': Adjust(upright=True),
    'gnawer': Adjust(up=-0.5, upright=True), 'gondola': Adjust(upright=True), 'helix-button': Adjust(up=-6.5), 'minecartsteel': Adjust(upright=True),
    'mistycannon': Adjust(upright=True), 'plunger-lurker': Adjust(turn=-90), 'racer': Adjust(upright=True, lands=True),
    'snow-eggtop': Adjust(up=-0.65), 'snow-log': Adjust(up=-1.2, size=(1.5, 1.0, 1.5)), 'spider-egg': Adjust(up=-0.1, size=0.4, lands=True),
    'swamp-rat': Adjust(size=1.5), 'villageb-ogreboss': Adjust(size=0.65)}
SIZED = {'orbit-plat': 'scale', 'citb-iris-door': 'scale', 'rounddoor': 'scale', 'jng-iris-door': 'scale', 'tra-iris-door': 'scale',
         'sidedoor': 'scale', 'sun-iris-door': 'scale-factor', 'swamp-rock': 'scale-factor'}       # the setting that a type takes its size from
INFOS = {'babak-with-cannon': 'babak', 'double-lurker': 'double-lurker-when-both'}
# How a type patrols: a ``roamers.Walker`` -> its steps.
PATROLS = {
    'babak': lambda w: w.patrol(), 'babak-with-cannon': lambda w: w.patrol(), 'lurkerpuppy': lambda w: w.patrol(), 'bonelurker': lambda w: w.patrol(),
    'double-lurker': lambda w: w.patrol(), 'junglefish': lambda w: w.patrol(pause=True), 'baby-spider': lambda w: w.patrol(0.0),
    'swamp-rat': lambda w: w.patrol(0.0), 'lurkercrab': lambda w: w.crab(), 'hopper': lambda w: w.hop(), 'kermit': lambda w: w.frog(),
    'snow-bunny': lambda w: w.bunny()}
SWIMS = 'junglefish'


# -- places --------------------------------------------------------------------------------------------------

def turned(yaw):
    """(3, 3) about the upright axis: from +Z towards +X."""
    s, c = math.sin(yaw), math.cos(yaw)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def yaw_of(matrix):
    return math.atan2(matrix[0, 2], matrix[2, 2])


def placement(actor, ground=None):
    """(4, 4) of column vectors, metres. ``ground``: a function that gives the ``roamers.Ground``."""
    lump, adjust = actor['lump'], ADJUST.get(actor['etype'], Adjust())
    lump = dict(lump, rotoffset=catalogue.number(lump.get('rotoffset')))      # some have two
    out = pools.placement(dict(actor, lump=lump, **(dict(quat=(0.0, 0.0, 0.0, 1.0)) if adjust.upright else {})))
    size = catalogue.number(lump.get(SIZED[actor['etype']]), 1.0) if actor['etype'] in SIZED else adjust.size
    out[:3, :3] = out[:3, :3] @ turned(math.radians(adjust.turn)) @ np.diag(np.broadcast_to(np.asarray(size, float), 3))
    if adjust.lands and ground is not None:
        found = ground().heights(out[None, :3, 3], 10.0, 10.0)[0]
        if np.isfinite(found):
            out[1, 3] = found
    out[1, 3] += adjust.up
    return out


class Path:
    """A ``curve-control``: a cubic B-spline by its knots, or straight lines without them. ``at`` takes shares from 0 to 1."""

    def __init__(self, points, knots=None):
        self.points = np.array(points, np.float64).reshape(-1, 4)[:, :3] / METRE
        self.knots = None if knots is None or len(knots) != len(self.points) + 4 else np.array(knots, np.float64)
        if len(self.points) < 2 or not np.isfinite(self.points).all():
            raise ValueError('a path of fewer than two points')
        places = self.points if self.knots is None else self.at(np.linspace(0, 1, 20 * len(self.points)))
        self.length = float(np.linalg.norm(np.diff(places, axis=0), axis=1).sum())

    @classmethod
    def of(cls, actor, others=None):
        """The path of an actor or of the one it names; None without."""
        other = actor['lump'].get('path-actor')
        lump = (others or {}).get(other, actor)['lump']
        return cls(lump['path'], lump.get('path-k')) if len(lump.get('path') or ()) > 1 else None

    def at(self, shares):
        shares = np.clip(np.asarray(shares, np.float64), 0, 1)
        if self.knots is None:
            return np.stack([np.interp(shares * (len(self.points) - 1), np.arange(len(self.points)), column) for column in self.points.T], -1)
        knots, last = self.knots, len(self.points) - 1
        t = np.clip(shares * knots[-1], knots[3], knots[last + 1])
        k = np.clip(np.searchsorted(knots, t, 'right') - 1, 3, last)
        rows = [self.points[k - 3 + j] for j in range(4)]
        for r in range(1, 4):       # de Boor
            for j in range(3, r - 1, -1):
                low, high = knots[k - 3 + j], knots[k + 1 + j - r]
                part = np.divide(t - low, high - low, out=np.zeros_like(t), where=high > low)[..., None]
                rows[j] = rows[j - 1] * (1 - part) + rows[j] * part
        return rows[3]

    def ways(self, shares):
        """(n, 3) the directions there, not of any length."""
        shares = np.asarray(shares, np.float64)
        return self.at(shares + 0.005) - self.at(shares - 0.005)


def eased(phase, out=EASED, into=EASED):
    """``get-current-phase-with-mirror`` of a ``sync-info-eased``: there and back, slowly at the ends."""
    out, into = min(max(out, 0.0), 1.0), min(max(into, 0.001), 1.0)
    if out + into > 1:
        out = 1.0 - into
    middle = 1.0 - into
    ylo, slope = out * out, out / (1.0 - middle)
    y = 2 * out * (middle - out) + ylo
    whole = into * into * slope + y
    back, value = phase * 2 >= 1, phase * 2 % 1
    if value < out:
        share = value * value
    elif value < middle:
        share = 2 * out * (value - out) + ylo
    else:
        share = whole - (1 - value) ** 2 * slope
    share = share / whole if whole else value
    return 1 - share if back else share


def back_and_forth(path, seconds, keys, start, size, aside=(0.0, 0.0), offset=(0.0, 0.0, 0.0), rises=False):
    """(keys, 3, 4): there and back along a path at an even speed in ``seconds``, facing ahead, from the share ``start`` of that."""
    phase = (np.arange(keys) / keys + start) % 1
    shares, forward = 1 - np.abs(1 - 2 * phase), phase < 0.5
    ways = path.ways(shares)
    level = np.arctan2(ways[:, 0], ways[:, 2])
    places = path.at(shares) + offset
    places[:, 0] += aside[0] * np.cos(level)
    places[:, 2] -= aside[0] * np.sin(level)
    places[:, 1] += aside[1]
    ways = np.where(forward[:, None], ways, -ways)
    ways /= np.maximum(np.linalg.norm(ways, axis=1, keepdims=True), 1e-9)
    around = max(int(keys / seconds), 1)       # a second: it turns that long
    window = np.arange(-around // 2, around // 2 + 1)
    ways = ways[(np.arange(keys)[:, None] + window) % keys].mean(1) + 1e-6
    yaw = np.arctan2(ways[:, 0], ways[:, 2])
    pitch = np.arctan2(ways[:, 1], np.hypot(ways[:, 0], ways[:, 2])) if rises else np.zeros(keys)
    out = np.zeros((keys, 3, 4))
    for i in range(keys):
        s, c = math.sin(-pitch[i]), math.cos(-pitch[i])
        out[i, :, :3] = turned(yaw[i]) @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]]) * size
    out[:, :, 3] = places
    return out


def hanging(points, board, length, joints):
    """(joints, 4, 4): the boards of a rope bridge at rest (``set-to-rest-state``, ``ropebridge-joint-callback`` in ropebridge.gc). ``points`` (n, 2):
    how high and how far along each spring ends, metres; ``board``: the length of one; ``length``: of the bridge, whose middle is its place."""
    points = np.concatenate([[(0.0, 0.0)], points])
    out = np.tile(np.eye(4), (joints, 1, 1))
    out[2, 2, 3] = -board          # the game's numbers of joints are one higher
    ways = np.concatenate([np.diff(points, axis=0), [(0.0, 1.0)]])
    for joint, ((y, z), (dy, dz)) in enumerate(zip(points, ways), 3):
        if joint < joints:
            s, c = np.array((dy, dz)) / math.hypot(dy, dz)
            out[joint, 1:3, 1:3], out[joint, 1:3, 3] = [[c, s], [-s, c]], (y, z)
    out[2:, 2, 3] -= length / 2
    return out


# -- models ----------------------------------------------------------------------------------------------------

class Model:
    """A character of a level file with what moves it."""

    def __init__(self, source, stem, look):
        from nwo.games.jak import hooks
        self.look, self.stem = look, None
        for file in dict.fromkeys((stem, COMMON)):
            level = source.level(file)
            model = next((model for model in level.merc.models if model.name == look.model), None)
            if model is not None:
                self.stem = file
                break
        else:
            raise KeyError(f'{look.model} is not in the level file')
        parts = list(hooks._parts(source, self.stem, level, model, 0, hooks._names(source, self.stem)))
        if not parts:
            raise ValueError(f'{look.model} has no drawn triangles')
        self.part, base = {key: np.concatenate([part[key] for part in parts]) for key in ('positions', 'normals', 'uvs', 'vertex_colour')}, 0
        self.part['normals'] /= np.maximum(np.linalg.norm(self.part['normals'], axis=1, keepdims=True), 1e-9)
        numbers, weights = (np.concatenate([part['bones'][i] for part in parts]) for i in (0, 1))
        stored = np.rint(weights.astype(np.float64) * 256).astype(np.int64)
        stored[np.arange(len(stored)), weights.argmax(1)] += 256 - stored.sum(1)
        self.part['joints'], self.part['weights'] = np.where(stored > 0, numbers.astype(np.int64) - 1, 0), stored
        faces = {}
        for part in parts:
            for path, tris in part['faces'].items():
                faces.setdefault(path, []).append(tris + base)
            base += len(part['positions'])
        self.part['faces'] = {path: np.concatenate(rows) for path, rows in faces.items()}
        self.skeleton, _model = source.art.models.get(look.model, (None, None))
        if self.skeleton is None:
            raise KeyError(f'{look.model} has no skeleton')
        self.library, self._sampled, self.strides = source.art, {}, {}
        self.bridge = source.catalogue.bridges().get(look.group)
        self.clips = {}
        for file, clip in source.art.clips.get(self.skeleton.name, []):
            self.clips.setdefault(clip.name, (file, clip))
            if clip.group == look.group:
                self.clips[clip.slot] = file, clip

    def first(self):
        """The key of the clip that it waits with, None without any."""
        key = self.look.clip
        if key in self.clips:
            return key
        if key is not None:
            raise KeyError(f'{self.look.model} has no clip {key}')
        return next(iter(self.clips), None)

    def clip(self, key):
        return self.clips[key][1]

    def sampled(self, key):
        """(frames, joints, 3, 4): what carries its vertices from rest."""
        if key not in self._sampled and self.bridge is not None:
            self._sampled[key] = anim.skins(self.skeleton, hanging(*self.bridge, len(self.skeleton.joints)))[None, :, :3]
        if key not in self._sampled:
            file, clip = self.clips[key]
            track = anim.track(self.library.group(file), clip)
            if self.look.group in TONGUES:
                track.scales[:, TONGUES[self.look.group] - anim.MATRICES, 2] = 0.0
            placed = anim.worlds(track.matrices, track.translations, track.rotations, track.scales, self.skeleton.parents)
            self._sampled[key] = anim.skins(self.skeleton, placed)[:, :, :3]
            self.strides[key] = np.linalg.norm(np.diff(track.matrices[:, 0, :3, 3], axis=0), axis=1)
        return self._sampled[key]


# -- actors --------------------------------------------------------------------------------------------------------

@dataclass
class Actor:
    """One that is shown. ``track``: (matrices in the world (F, 3, 4), keys a second, the first key)."""
    row: dict
    world: np.ndarray
    track: tuple | None = None
    pose: tuple | None = None       # (joint matrices (F, J, 3, 4), keys a second) of its own
    note: str = ''


@dataclass
class Group:
    """The actors that share a model and a light. ``light``: its number of the level's groups of lights."""
    zone: str
    look: catalogue.Look
    light: int
    actors: list = field(default_factory=list)


class Stage:
    """The actors of a level file. ``report(name, error)`` is told of those that are not read."""

    def __init__(self, source, stem, report):
        self.source, self.stem, self.report = source, stem, report
        self.level = source.level(stem)
        self.catalogue = source.catalogue
        self.rows = [row for row in pools.entities(source, self.level.name) if row['etype'] not in pools.KINDS]
        self.by_number = {row['aid']: row for row in self.rows}
        self.hidden, self.models, self._ground, self._meshes = Counter(), {}, None, None

    def ground(self):
        if self._ground is None:
            self._ground = roamers.Ground(self.level.collision['position'] / METRE)
        return self._ground

    def meshes(self):
        if self._meshes is None:
            path = self.source._object(self.stem)
            if path is None:
                raise ValueError('the install has no object file of the level')
            self._meshes = roamers.Meshes(art._Object(path.read_bytes()))
        return self._meshes

    def groups(self):
        """[``Group``], the models with the most actors first."""
        from nwo.games.jak import falls
        found = {}
        for row in self.rows:
            kind, lump = row['etype'], row.get('lump') or {}
            row['lump'] = lump
            if kind in falls.KINDS:
                continue
            try:
                looks = self.catalogue.looks(kind, self.level.name, lump)
                if not looks:
                    if kind in catalogue.HIDDEN:
                        self.hidden[f'{kind} {catalogue.HIDDEN[kind]}'] += 1
                    continue
                chance = random.Random(row['aid'])
                for number in range(max(int(catalogue.number(lump.get('count'), 1)), 1) if kind == 'sunkenfisha' else 1):
                    look = chance.choice(looks)
                    key = self.catalogue.zone(kind), look, int(catalogue.number(lump.get('light-index')))
                    found.setdefault(key, Group(*key)).actors.append(self.actor(row, look, number))
            except ERRORS as error:
                self.report(lump.get('name', kind), error)
        return sorted(found.values(), key=lambda group: -len(group.actors))

    def model(self, look):
        if look not in self.models:
            self.models[look] = Model(self.source, self.stem, look)
        return self.models[look]

    def actor(self, row, look, number=0):
        """An ``Actor`` where it starts, with its movement."""
        kind, world = row['etype'], placement(row, self.ground)
        out = Actor(row, world)
        mover = next((getattr(self, name) for kinds, name in MOVERS if kind in kinds or self.catalogue.is_a(kind, kinds & BASES)), None)
        if kind in PATROLS:
            mover = self.roams
        elif self.catalogue.is_a(kind, WAITS):
            mover = self.waits
        if mover is not None:
            try:
                mover(out, look, random.Random(zlib.crc32(f"{row['aid']}/{number}".encode())))
            except ERRORS as error:
                self.report(f"{row['lump'].get('name', kind)} stands still", error)
                out.track = out.pose = None
        return out

    # the movements, each a function that changes an ``Actor``

    def glides(self, actor, _look, _chance):
        """A platform."""
        lump, path = actor.row['lump'], Path.of(actor.row, self.by_number)
        if path is None:
            return
        sync = lump.get('sync') or (0.0, 0.0)
        seconds, start = float(sync[0]), float(sync[1])
        share = (lambda phase: phase) if int(catalogue.number(lump.get('options'))) & WRAPS else \
            (lambda phase: eased(phase, *(sync[2:4] if len(sync) >= 4 else (EASED, EASED))))
        turn = actor.world[:3, :3]
        if seconds <= 0:
            actor.world[:3, 3] = path.at(0.0)
            return
        actor.world[:3, 3] = path.at(share(start % 1))

        def place(time):
            return np.column_stack([turn, path.at(share((time / seconds + start) % 1))])
        actor.track = (*cycle(place, seconds), 0.0)

    def waits(self, actor, _look, _chance):
        path = Path.of(actor.row, self.by_number)
        if path is not None:
            actor.world[:3, 3] = path.at(0.0)

    def floats(self, actor, _look, _chance):
        """A balloon of lava, by a sine along its path."""
        path = Path.of(actor.row, self.by_number)
        if path is None:
            return
        seconds, turn = 2 * path.length / (catalogue.number(actor.row['lump'].get('speed'), BALLOON) / METRE), actor.world[:3, :3]

        def place(time):
            return np.column_stack([turn, path.at(0.5 + 0.5 * math.sin(2 * math.pi * time / seconds))])
        actor.world[:3, 3] = path.at(0.5)
        actor.track = (*cycle(place, seconds), 0.0)

    def swims(self, actor, _look, chance):
        lump, path = actor.row['lump'], Path.of(actor.row, self.by_number)
        if path is None:
            raise ValueError('a fish without a path')
        speeds, most, size = FISH
        low, high = (lump.get('speed') or speeds)[:2]
        reach = [value / METRE for value in (lump.get('path-max-offset') or most)[:2]]
        seconds = 2 * path.length / (chance.uniform(low, high) / METRE)
        keys = max(int(min(seconds * 10, 900)), 8)
        offset = np.array((lump.get('path-trans-offset') or (0.0, 0.0, 0.0))[:3]) / METRE
        matrices = back_and_forth(path, seconds, keys, chance.random(), size, [chance.uniform(-value, value) for value in reach], offset, rises=True)
        actor.world[:3] = matrices[0]
        actor.track = matrices, keys / seconds, 0.0

    def drills(self, actor, _look, _chance):
        path = Path.of(actor.row, self.by_number)
        if path is None:
            raise ValueError('a driller without a path')
        start, way = (*(actor.row['lump'].get('driller-lurker') or ()), 0.0, 1.0)[:2]
        seconds = 2 * path.length / DRILLER
        keys = max(int(min(seconds * 15, 1200)), 8)
        matrices = back_and_forth(path, seconds, keys, start / 2 if way >= 0 else 1 - start / 2, 1.0)
        actor.world[:3] = matrices[0]
        actor.track = matrices, keys / seconds, 0.0

    def spins(self, actor, _look, _chance):
        """About its own axis at an even speed."""
        sync = actor.row['lump'].get('sync') or (10.0, 0.0)
        world = actor.world.copy()
        paddle = actor.row['etype'] == 'boatpaddle'
        seconds, start = (1 / PADDLE, 0.0) if paddle else (float(sync[0]) or 10.0, float(sync[1]))

        def place(time):
            angle = 2 * math.pi * (time / seconds + start)
            if not paddle:
                return np.column_stack([turned(angle), world[:3, 3]])
            s, c = math.sin(angle), math.cos(angle)
            return np.column_stack([world[:3, :3] @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]]), world[:3, 3]])
        actor.world[:3] = place(0.0)
        actor.track = (*cycle(place, abs(seconds)), 0.0)

    def roams(self, actor, look, chance):
        """An enemy on its patrol."""
        row, kind = actor.row, actor.row['etype']
        model, mesh = self.model(look), self.meshes().of(row)
        if mesh is None:
            raise ValueError('no nav mesh')
        path = np.array(row['lump'].get('path') or (), np.float64).reshape(-1, 4)[:, :3] / METRE
        if not len(path):
            raise ValueError('no path')
        record = self.catalogue.records[f'*{INFOS.get(kind, kind)}-nav-enemy-info*']
        info = roamers.Info.read(goal.fields(record))
        if info.aligned:
            model.sampled(info.walk)
        clips = roamers.Clips({key: clip for key, (_file, clip) in model.clips.items()}, model.strides if info.aligned else {})
        size, yaw = float(np.linalg.norm(actor.world[:3, 0])), yaw_of(actor.world)
        for last in (False, False, True):
            walker = roamers.Walker(mesh, path, actor.world[:3, 3], yaw, info, clips, chance.random())
            try:
                way = walker.run(PATROLS[kind](walker))
                break
            except ValueError:
                if last:
                    raise
        if kind == SWIMS:
            way.places[:, 1] += catalogue.metres(row['lump'].get('water-height')) - 1.0
        else:
            roamers.grounded(way, walker, self.ground(), mesh.heights(way.places, actor.world[1, 3]))
        matrices = np.stack([np.column_stack([turned(angle) * size, place]) for angle, place in zip(way.yaws, way.places)])
        actor.world[:3] = matrices[0]
        actor.track = matrices, len(matrices) / way.seconds, 0.0
        actor.pose = roamers.poses(way, {key: model.sampled(key) for key in {row[0] for row in way.rows}}), len(matrices) / way.seconds
        actor.note = 'patrols'


BASES = frozenset({'plat', 'citb-disc'})
WAITS = frozenset({'plat-eco', 'plat-eco-finalboss', 'citb-plat-eco'})      # platforms that blue eco starts
MOVERS = ((frozenset({'plat'}), 'glides'), (frozenset({'lavaballoon'}), 'floats'), (frozenset({'sunkenfisha'}), 'swims'),
          (frozenset({'driller-lurker'}), 'drills'), (frozenset({'citb-disc', 'boatpaddle'}), 'spins'))
