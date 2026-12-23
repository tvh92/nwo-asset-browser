"""What moves in the PS2 levels' scenery: textures that slide, and ties and shrubs in the wind (nwo.levels.sway).

Slides: read from the level programs on the discs. From Going Commando on a tie packet can name one of a table of matrices for its
texture coordinates (``static.Layer``). They stay still, except those that an object of class ``SLIDER`` moves: its variables, in the
level's gameplay file, are the matrix's number and its speed along S and T, a second. Its code adds them a 60th at a
time, on the PAL disc a 50th.

Wind: two bits of a class's flags give its sway mode. An instance's phase comes from the address of its matrices, one block after
another in the level's order. Where the first block lies is decided while the game runs, so the phases among a level's shrubs
are the game's but their common start is not known; it is taken as 0. The later games leave a tie's phase at one
value, so all ties sway together there.
"""
from __future__ import annotations

from collections import Counter
import struct

from nwo.games.ps2.world import _MOBYS, _table
from nwo.levels import sway

PERIOD = 1024   # seconds, after which the viewer's clock starts again (LevelViewport.TIME_PERIOD)
SLIDER = 3334
# The words of the gameplay file that hold the places of the objects' variables, and the number of its own in a moby's record.
_VARIABLES = {'rac2': (0x5C, 0x60, 0x68), 'rac3': (0x5C, 0x60, 0x68), 'rac4': (0x40, 0x44, 0x50)}
# Going Commando's level 26 has no such object: the code of its one object of class 3740 moves matrix 1 by a constant.
_FIXED = {('rac2', 26): {1: (0.0, 0.666)}}


_MODE = {('tie', 'rac1'): 0x24, ('tie', 'rac2'): 0x3C, ('tie', 'rac3'): 0x3C, ('tie', 'rac4'): 0x3C}   # a shrub's at 0x14


def sway_mode(kind, data, game):
    """0 for a class that stands still, 1 for one that sways at half strength, 2 at full."""
    mode = struct.unpack_from('<H', data, _MODE.get((kind, game), 0x14))[0] >> 1 & 3
    return mode if mode < 3 else 0


def sway_codes(kind, game, mode, indices):
    """Per instance of the numbers ``indices`` in the level's list what its matrix's last number says (``nwo.levels.sway``)."""
    if kind == 'shrub':
        return [sway.code(mode, 0x40 * i) for i in indices]
    return [sway.code(mode, 0x1C0 * i >> 9 if game == 'rac1' else 0) for i in indices]


def frame_rate(serial):
    """Frames a second: 50 on a PAL disc."""
    return 50 if serial.startswith(('SCES', 'SLES')) else 60


def slides(gameplay, game, number):
    """{matrix number: (S, T) turns of the texture a second} of a level. Objects that share a matrix add up, as each moves
    it on its own."""
    found = {key: Counter({0: s, 1: t}) for key, (s, t) in _FIXED.get((game, number), {}).items()}
    if game in _VARIABLES and gameplay:
        word, size, class_at = _MOBYS[game][:3]
        places, data = (struct.unpack_from('<i', gameplay, at)[0] for at in _VARIABLES[game][:2])
        for record in _table(gameplay, word, size):
            record = record.tobytes()
            own = struct.unpack_from('<i', record, _VARIABLES[game][2])[0]
            if struct.unpack_from('<i', record, class_at)[0] != SLIDER or own < 0 or places <= 0:
                continue
            at, length = struct.unpack_from('<2i', gameplay, places + own * 8)
            if length < 12:
                continue
            matrix, s, t = struct.unpack_from('<i2f', gameplay, data + at)
            speed = found.setdefault(matrix, Counter())
            speed[0] += s
            speed[1] += t
    return {matrix: (speed[0], speed[1]) for matrix, speed in found.items() if speed[0] or speed[1]}


def slide(speed):
    """The clock -> how far a texture has slid. The speed is rounded to whole turns a ``PERIOD`` (at most 0.0005 a second
    off), so that nothing jumps when the clock starts again."""
    turns = [round(v * PERIOD) for v in speed]
    return lambda clock: tuple(clock / PERIOD * v % 1.0 for v in turns)
