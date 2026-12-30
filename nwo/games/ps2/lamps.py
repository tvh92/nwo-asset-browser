"""The halos of Going Commando's lamps: one sprite each, drawn towards the camera.

Read as disassembly from the level programs of the USA disc (v2.00); the comments give the level and the address of each function. Each
tick the lamp makes a particle of one kind (level 7, 0x335960) that lasts that tick, turned at random.
"""
from __future__ import annotations

import math
import struct

import numpy as np

from nwo.games.ps2 import liquids, moby, weather, world

HALO, ONE = 89, 1                 # the kind of particle, and which of its pictures
PULSE = 0.0349066                 # radians a tick
# {class: where its halo is on an object of scale 1, its size there, whether it grows with the object, how far it lies towards the
# camera, from how far it is gone, its colour or None for ``pulse``}
LAMPS = {3325: ((0.0, 0.0, 0.0), 0.5, False, 1.0, 192.0, None),                             # level 7, 0x3E3698
         4337: ((13.0, 0.0, 15.0), 3780000 / 210000, True, 0.75, 96.0, (0x80, 0x20, 0x20, 0x28))}   # level 16, 0x418DC8


def pulse(time):
    """The colour of class 3325's halo: between red and yellow and back (level 7, 0x3E3970)."""
    share = (math.sin(time * PULSE % (2 * math.pi)) + 1) / 2
    return 0xFF, int(share * 255), 0


class Lamps:
    """The lamps of one class. ``places``: (n, 3), ``turns``: (n, 3, 3) the objects' axes as rows, ``scales``: (n,)."""

    weather = True   # drawn with the particles

    def __init__(self, number, places, turns, scales, texture, seed=1):
        self.number = number
        at, size, grows, self.towards, self.far, self.colour = LAMPS[number]
        self.places = places + np.einsum('j,njk->nk', np.array(at), turns) * scales[:, None]
        self.sizes, self.fronts, self.texture = size * (scales if grows else np.ones(len(scales))), turns[:, 0], texture
        self.random, self.time = np.random.default_rng(seed), 0
        self.spins = np.zeros(len(places))

    def step(self, ticks, _eye, _forward):
        self.time += ticks
        if ticks:
            self.spins = self.random.integers(0, 255, len(self.places)) / 256

    def frame(self, eye, _forward):
        ways = np.asarray(eye, np.float64) - self.places
        away = np.linalg.norm(ways, axis=1)
        ways /= np.maximum(away, 1e-6)[:, None]
        if self.colour is None:                                   # seen from the front only, brightest straight on
            facing = (ways * self.fronts).sum(axis=1)
            colours = weather.coloured(pulse(self.time), np.maximum(facing * 127, 0).astype(int))
        else:
            facing, colours = np.ones(len(away)), np.tile(np.array(self.colour, np.uint8), (len(away), 1))
        on = (facing >= 0) & (away < self.far + self.towards)
        return weather.alone(weather.flat(int(on.sum()), texture=self.texture, blend=0x48, colour=colours[on], turn=self.spins[on], near=1.0, far=self.far,
                                          size=self.sizes[on], position=(self.places + ways * self.towards)[on]))


def made(level):
    """``Lamps`` of a level of Going Commando, one for each class that has some."""
    if level.game != 'rac2':
        return []
    word, size, number, place, *_rest = world._MOBYS['rac2']
    found = {}
    for row in world._table(level.gameplay(), word, size):
        row = row.tobytes()
        kind = struct.unpack_from('<i', row, number)[0]
        if kind in LAMPS:
            found.setdefault(kind, []).append(struct.unpack_from('<6f', row, place) + struct.unpack_from('<f', row, number + 4))
    texture = liquids.particle_textures(level, HALO, 2)[ONE] if found else None
    models = {kind: level.block(start) for kind, start, *_rest in level.classes('moby') if kind in found and start > 0}
    out = []
    for kind, rows in sorted(found.items()):
        rows = np.array(rows, np.float64)
        turns = world.euler_columns(np.zeros((len(rows), 3)), rows[:, 3:6], np.ones(len(rows)))[:, :3, :3]
        own = moby.header(models[kind])['scale'] if kind in models else 1.0      # the game's scale of an object is the product
        out.append(Lamps(kind, rows[:, :3], turns, rows[:, 6] * own, texture))
    return out


__all__ = ['LAMPS', 'Lamps', 'made', 'pulse']
