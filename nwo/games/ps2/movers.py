"""Scenery that turns: class 3174 of Going Commando and Up Your Arsenal, an unseen object that moves the groups of ties, mobys and shrubs its
settings name. Fans, cogs, rings and the asteroids of Obani go round by it.

Read as disassembly from Up Your Arsenal's level 11 (SCUS_973.53, 0x31CB38, 0x4238B8, 0x423978 and 0x424228); Going Commando's settings are laid out the
same. The settings hold the groups, the degrees a second about the three axes and whether each member turns about its own axes instead of all
together about the mover's; then a bob and a rocking. The fourth number is the part of the level it belongs to: the game runs it only while Ratchet is
there, and here all of them run.
"""
from __future__ import annotations

import math
import struct

import numpy as np

from nwo.games.ps2 import ambient, world

MOVER = 3174
GAMES = ('rac2', 'rac3')
CARRIERS = {5653: 0x180}                  # {class that carries such groups as it moves by its own rule: where its settings name ties, shrubs and mobys}
KINDS = ('ties', 'mobys', 'shrubs')       # in the order of the settings' first three words
GROUPS = dict(ties=0x38, mobys=0x50, shrubs=0x44)     # the gameplay file's words that point to them
END = 0x8000                              # set on a group's last member
ROCK_TURN = math.radians(20) / ambient.TICK           # 0x3BBEA2F2: what the direction of a rocking turns by a tick


def members(gameplay, kind, group):
    """The rows of a group of the gameplay file."""
    start = struct.unpack_from('<i', gameplay, GROUPS[kind])[0]
    count = struct.unpack_from('<i', gameplay, start)[0]
    if not 0 <= group < count:
        return []
    first = struct.unpack_from('<i', gameplay, start + 16 + 4 * group)[0]
    if first < 0:
        return []
    at, found = start + 16 + (4 * count + 15 & ~15) + first, []
    while True:
        value = struct.unpack_from('<H', gameplay, at)[0]
        found.append(value & ~END)
        if value & END:
            return found
        at += 2


def turned(axis, angles):
    """(n, 3, 3) matrices for row vectors that turn about ``axis``."""
    x, y, z = axis
    cross = np.array([[0, z, -y], [-z, 0, x], [y, -x, 0]])
    c, s = np.cos(angles)[:, None, None], np.sin(angles)[:, None, None]
    return np.eye(3) * c + cross * s + np.outer(axis, axis) * (1 - c)


class Mover:
    """One object of ``liquids.later_objects`` whose class is ``MOVER``."""

    def __init__(self, o):
        numbers = struct.unpack_from('<16f', o['settings'])
        self.groups = dict(zip(KINDS, struct.unpack_from('<3i', o['settings'])))
        self.own = struct.unpack_from('<i', o['settings'], 0x1C)[0] != 0
        rates = np.radians(numbers[4:7])
        self.rate = float(np.linalg.norm(rates))
        self.axis = rates / self.rate if self.rate else np.array([0.0, 0.0, 1.0])
        self.bob, self.bob_rate, self.first = numbers[12], math.radians(numbers[13]), math.radians(numbers[8])
        self.rock, self.rock_rate = math.radians(numbers[14]), math.radians(numbers[15])
        if self.bob_rate <= 0:
            self.bob = 0.0
        if self.rock_rate <= 0:
            self.rock = 0.0
        self.position, self.rotation = np.array(o['position'], np.float64), np.array(o['rotation'], np.float64)
        self.axes = world.euler_columns(self.position[None], self.rotation[None], np.ones(1))[0][:3, :3]

    def moves(self):
        return bool(self.rate or self.bob or self.rock)

    def movement(self, columns):
        """What a member placed with ``columns`` (4, 4) does."""
        rates = [rate for rate, there in ((self.rate, self.rate), (self.bob_rate, self.bob), (self.rock_rate, self.rock), (ROCK_TURN * ambient.TICK, self.rock)) if there]
        seconds, whole = ambient.together(rates)
        paces = iter((whole * ambient.TURN / seconds).tolist())
        turn = next(paces) if self.rate else 0.0
        bob = next(paces) if self.bob else 0.0
        rock, way = (next(paces), next(paces)) if self.rock else (0.0, 0.0)
        columns = np.array(columns, np.float64)
        axes, offset = columns[:3, :3], columns[3, :3] - self.position

        def place(times):
            found = np.repeat(columns[None], len(times), 0)
            about = self.axes.T @ turned(self.axis, turn * times) @ self.axes
            if self.rock:       # the mover's own turns are these two then
                size = self.rock * np.sin(rock * times)
                turns = np.stack([size * np.sin(way * times), size * np.cos(way * times), np.full(len(times), self.rotation[2])], -1)
                about = about @ self.axes.T @ world.euler_columns(np.zeros((len(times), 3)), turns, np.ones(len(times)))[:, :3, :3]
            if self.own:        # a member with unlike sizes along its axes changes its shape a little, as in the game
                found[:, :3, :3] = turned(self.axis, turn * times) @ axes
            else:
                found[:, :3, :3] = axes @ about
                found[:, 3, :3] = self.position + offset @ about
            found[:, 3, 2] += self.bob * (np.sin(self.first + bob * times) - math.sin(self.first))
            return found
        return Turns(seconds, place)


class Carrier:
    """An object that moves by itself and takes what is on it along."""

    def __init__(self, o, movement):
        self.own, self.rest = movement, np.linalg.inv(ambient._columns(o))

    def movement(self, columns):
        return ambient.Carried(self.own.seconds, self.own.sample, self.own.start, self.own.gone, offset=np.asarray(columns, np.float64) @ self.rest)


class Turns(ambient.Moves):
    """A movement whose ``place`` gives the columns themselves."""

    def sample(self, times):
        return self.place(np.asarray(times, np.float64))


def made(level):
    """{'ties', 'mobys' or 'shrubs': {row: its ``ambient.Moves``}} of a level."""
    from nwo.games.ps2 import later, liquids     # which need ``ambient`` first
    found = {kind: {} for kind in KINDS}
    if level.game not in GAMES:
        return found
    gameplay, placed = level.gameplay(), {}
    for o in liquids.later_objects(level):
        if o['number'] == MOVER and len(o['settings']) >= 0x40:
            mover = Mover(o)
            if not mover.moves():
                continue
            groups = mover.groups
        elif level.game == 'rac3' and o['number'] in CARRIERS:
            from nwo.games.ps2 import arsenal
            mover = Carrier(o, arsenal.RULES[o['number']](later.Room(level), o))
            groups = dict(zip(('ties', 'shrubs', 'mobys'), struct.unpack_from('<3i', o['settings'], CARRIERS[o['number']])))
        else:
            continue
        for kind, group in groups.items():
            rows = members(gameplay, kind, group)
            if rows and kind not in placed:
                placed[kind] = getattr(world, kind)(gameplay, level.game).columns
            for row in rows:
                if row < len(placed[kind]):
                    found[kind][row] = mover.movement(placed[kind][row])
    return found


__all__ = ['CARRIERS', 'GAMES', 'MOVER', 'Mover', 'made', 'members']
