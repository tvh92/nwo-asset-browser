"""How the sky of a PS2 level moves: its turning shells, and Ratchet & Clank's stars.

A shell turns by three angles about the games' axes (Z up), first about Z, then Y, then X (``turn``). All four games build it so;
read from their code (``euler_to_matrix_ee`` at 0x1FA070 of SCUS_971.99 and its copies in the later games). A tick is one
field of the television signal.

- Up Your Arsenal and Deadlocked store the start angles and what each tick adds in the shell's header (``world.sky``). Their level
  code multiplies them by 2 pi / 65536 (SCUS_973.53 level 1 at 0x4A45B0, SCUS_974.65 level 1 at 0x6231B0). ratchet3-pc-remaster
  (https://github.com/sneid1/ratchet3-pc-remaster, GPL-3.0, ``port/uya/src/sky.rs``) reads the first the same way.
- Going Commando's level programs hold a table of what each frame adds, in radians. ``frame_speeds`` finds it by the code that
  uses it. A frame is taken as one tick, the game's full speed.
- Ratchet & Clank's level programs hold only code. ``SPINS`` and ``STARS`` are its constants, written from Lombyte
  (https://github.com/lombyte-project/Lombyte, GPL-3.0), ``src/overlays/shared/rendering/sky/`` and, for level 0,
  ``src/overlays/l00/mobys/clank_cutscene_trigger.c``. Most of the periods and shell
  numbers were looked up in the disc's code as well.

The stars' corners and blending follow rac-rs2 (https://github.com/AsobiCodes/rac-rs2, GPL-3.0), ``rac-rs/src/formats/sky.rs``.
Their size is read from the function that draws them (0x22BBA0 of SCUS_971.99) and Lombyte's view set-up. The game takes the
stars from random numbers it shares with everything else, so where each star stands depends on all that happened before. Here
they come from the game's generator with the seed it sets when a level starts, and the flicker from another generator: one
possible sky, not one a player saw.
"""
from __future__ import annotations

from dataclasses import dataclass
import struct

import numpy as np

from nwo.games.ps2.mesh import AXES, to_y_up

PAL = ('SCES', 'SLES', 'SCED')
ANGLE = 2 * np.pi / 65536      # radians a unit of the later games' angles

# Ratchet & Clank: {level: {shell: (ticks a turn, how much faster the counter runs, tilt about Y)}}. The counter starts at 0
# with the level, and the angle at half a turn.
_CLOUDS = {1: (0x40000, 1, 0.0), 2: (0x20000, 1, 0.0), 3: (0x10000, 1, 0.0)}
SPINS = {0: {3: (0x8000, 1, 0.0)},
         1: {2: (0x40000, 1, 0.0), 3: (0x20000, 1, 0.0), 4: (0x10000, 1, 0.0)},
         3: {1: (0x10000, 1, 0.0), 2: (0x20000, 1, 0.0)}, 4: {1: (0x10000, 1, 0.0), 2: (0x20000, 1, 0.0)},
         5: {1: (50000, 1, 0.0)}, 7: {2: (50000, 1, 0.0)}, 8: {1: (40000, 1, 0.0)}, 9: {3: (25000, 1, 0.3)},
         10: {0: (0x20000, 2, 0.0), 1: (0x20000, 5, 0.0), 2: (0x40000, 10, 0.0), 3: (0x20000, 10, 0.0)},
         11: _CLOUDS, 12: _CLOUDS, 16: _CLOUDS, 14: {1: (50000, 1, 0.0), 2: (100000, 1, 0.0)},
         18: {4: (40000, 1, 0.0), 5: (60000, 1, 0.0)}}

# Going Commando's two Aranos levels: the code multiplies the table by minus the X part of where the camera looks, every frame.
HEADED = (0, 14)
TURN_CODE = ((0, 0x27BDFFC0), (1, 0x2403000C), (3, 0x00838818))   # words of the function that turns one shell
TURNED_SHELLS, FASTEST = 10, 0.1


def tick_rate(serial):
    """Ticks a second of a disc, by its boot executable's name."""
    return 50.0 if serial.startswith(PAL) else 60.0


def turn(x, y, z):
    """(3, 3): the turn by three angles as the viewer's Y-up row vectors take it, ``positions @ turn``."""
    (sx, sy, sz), (cx, cy, cz) = np.sin((x, y, z)), np.cos((x, y, z))
    out = np.array([[cz, sz, 0], [-sz, cz, 0], [0, 0, 1]]) @ [[cy, 0, -sy], [0, 1, 0], [sy, 0, cy]] @ [[1, 0, 0], [0, cx, sx], [0, -sx, cx]]
    return out[np.ix_(AXES, AXES)]


# -- turning shells ----------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Steady:
    """A shell that turns by the same angles every tick."""
    start: tuple
    speed: tuple      # radians a tick
    rate: float       # ticks a second

    def __call__(self, seconds, _forward):
        ticks = np.floor(seconds * self.rate + 1e-6)
        return turn(*(a + ticks * s for a, s in zip(self.start, self.speed)))


@dataclass
class Headed:
    """A shell whose speed goes with where the camera looks. The time between two draws counts with the view of the later one;
    when the clock goes back, the turning starts over."""
    speed: float
    rate: float
    ticks: float = 0.0
    angle: float = 0.0

    def __call__(self, seconds, forward):
        ticks = np.floor(seconds * self.rate + 1e-6)
        if ticks < self.ticks:
            self.ticks = self.angle = 0.0
        self.angle -= (ticks - self.ticks) * self.speed * forward[AXES.index(0)]
        self.ticks = ticks
        return turn(0.0, 0.0, self.angle)


def frame_speeds(program):
    """(10, 3): the radians each frame adds to the angles of Going Commando's shells, from the level's program, or None where
    its code is not as expected."""
    blocks, at = [], 0
    while at + 16 <= len(program):
        where, size = struct.unpack_from('<2I', program, at)
        if not size or at + 16 + size > len(program):
            break
        blocks.append((where, np.frombuffer(program, '<u4', size // 4, at + 16)))
        at += 16 + size

    def words(where, count):
        for start, code in blocks:
            k = where - start >> 2
            if 0 <= k and k + count <= len(code):
                return code[k:k + count]
        return None

    def callers(function):
        """The calls of a function, as (the caller's start, the call)."""
        found = []
        for start, code in blocks:
            for k in np.flatnonzero(code == (0x0C000000 | function >> 2)).tolist():
                entries = np.flatnonzero(code[max(0, k - 1024):k] >> 15 == 0x27BD << 1 | 1)   # addiu sp, sp, -n
                if len(entries):
                    found.append((start + (max(0, k - 1024) + int(entries[-1])) * 4, start + k * 4))
        return found
    turns = []
    for start, code in blocks:
        if len(code) > 4:
            match = np.logical_and.reduce([code[k:len(code) - 4 + k] == word for k, word in TURN_CODE])
            turns += [start + int(k) * 4 for k in np.flatnonzero(match)]
    tables = set()
    for draw in {caller for function in turns for caller, _call in callers(function)}:
        for caller, call in callers(draw):
            code, held = words(caller, (call - caller >> 2) + 2), {}
            for word in (code.tolist() if code is not None else ()):   # lui, addiu and a store beside the global pointer
                low = (word & 0xFFFF ^ 0x8000) - 0x8000
                if word >> 26 == 15:
                    held[word >> 16 & 31] = (word & 0xFFFF) << 16
                elif word >> 26 == 9 and word >> 21 & 31 in held:
                    held[word >> 16 & 31] = held[word >> 21 & 31] + low
                elif word >> 21 == 0x2B << 5 | 28 and word >> 16 & 31 in held:
                    tables.add(held[word >> 16 & 31])
    if len(tables) != 1:
        return None
    found = words(tables.pop(), TURNED_SHELLS * 3)
    if found is None:
        return None
    speeds = found.view('<f4').reshape(-1, 3).astype(np.float64)
    return speeds if np.isfinite(speeds).all() and (np.abs(speeds) < FASTEST).all() else None


def animate(level, sky):
    """Put into a level's ``world.sky`` what moves: each turning shell's ``turn`` (the clock in seconds and the direction the camera
    looks in, Y up -> ``turn``) and the ``stars``. Shells that only start turned are turned for good."""
    game, number, rate = level.game, level.number, tick_rate(level.disc.identity.serial)
    speeds = frame_speeds(level.section('overlay')) if game == 'rac2' else None
    for i, shell in enumerate(sky['shells']):
        start, speed = shell.pop('spin', None) or ((0, 0, 0), (0, 0, 0))
        start, speed = np.array(start) * ANGLE, np.array(speed) * ANGLE
        if game == 'rac1' and i in SPINS.get(number, ()):
            period, times, tilt = SPINS[number][i]
            start, speed = (0.0, tilt, -np.pi), (0.0, 0.0, times * 2 * np.pi / period)
        elif speeds is not None and i < len(speeds):
            speed = speeds[i]
        if np.any(speed):
            headed = game == 'rac2' and number in HEADED
            shell['turn'] = Headed(float(speed[2]), rate) if headed else Steady(tuple(start), tuple(speed), rate)
        elif np.any(start):
            shell['positions'] = shell['positions'] @ turn(*start)
    if game == 'rac1' and number in STARS and len(sky['textures']) > max(STARS[number].textures[1], STARS[number].wanderer):
        sky['stars'] = dict(before=STARS[number].before, at=Stars(STARS[number], rate))
    return sky


# -- Ratchet & Clank's stars -------------------------------------------------------------------------------

@dataclass(frozen=True)
class StarField:
    """What a level's code makes: ``fixed`` stars that flicker, ``pulsing`` lights at three places and ``wanderers`` that cross
    the sky, drawn before the shell ``before``."""
    fixed: int
    wanderers: int
    before: int
    textures: tuple = (0, 1)    # the fixed stars' pictures, one or the other
    wanderer: int = 1           # the wanderers' picture
    around: bool = False        # all around instead of overhead; the wanderers then have one of four colours
    pulsing: int = 0


STARS = {0: StarField(244, 12, 2), 2: StarField(246, 10, 2, (2, 3), 3), 5: StarField(120, 8, 1),
         6: StarField(234, 16, 1, around=True, pulsing=6), 7: StarField(120, 8, 1), 13: StarField(120, 8, 2),
         15: StarField(120, 8, 1), 17: StarField(240, 16, 1, around=True)}
DISTANCE = 50.0
SEED = 1234                     # what the game sets when a level starts (OpenRAC docs/engine/systems/HARDWARE.md)
STEP = 2 * np.pi / 4096         # radians a tick of a wanderer
# Nebula G34's program: the pulsing lights' picture, colour, places and size (0x1604F0, 0x1BDF30), and the four colours of the
# wanderers there and over Veldin (0x160500)
PULSE_PICTURE, PULSE_COLOUR = 2, (0x70, 0x60, 0x38)
PULSES = ((12.0, 27.0, 8.0), (-20.0, -15.0, 10.0), (15.0, -25.0, 1.0))
PULSE_SIZE = 0.35
WANDERER_COLOURS = ((0xF0, 0x20, 0x20), (0xF0, 0xF0, 0x20), (0x80, 0x20, 0xF0), (0x20, 0xF0, 0x20))
# From a star's size to its half diagonal in units: size x 4 half heights / depth pixels, where 256 pixels are 0.63 of the depth.
# The game stretches the height by 1.0625 for its flat pixels (OpenRAC docs/engine/systems/HARDWARE.md); the star is taken as square.
HALF_DIAGONAL = 4 * 208 * 0.63 / 256


class _Random:
    """The C library's generator, as the game's helpers use it."""

    def __init__(self, seed):
        self.state = seed

    def bits(self):
        self.state = self.state * 0x41C64E6D + 0x3039 & 0x7FFFFFFF
        return self.state >> 16

    def below(self, limit):
        return self.bits() % limit

    def angle(self):
        return ((self.bits() & 0xFFF) - 0x800) * np.pi / 2048


def _direction(azimuth, polar):
    return np.stack([np.cos(azimuth) * np.sin(polar), np.sin(azimuth) * np.sin(polar)], -1) * DISTANCE


class Stars:
    """``stars(seconds)``: dict(positions (n, 3) Y up around the camera, half (n,) half diagonals, angles (n,), colours (n, 4) with 1
    as full, textures (n,)). They are drawn facing the view and added to the picture."""

    def __init__(self, field, rate):
        random, self.field, self.rate = _Random(SEED), field, rate
        count = field.fixed + field.pulsing + field.wanderers
        self.count, self.places, self.sizes = count, np.zeros((count, 3)), np.zeros(count)
        self.angles, self.textures = np.zeros(count), np.zeros(count, np.int64)
        self.base, self.phases = np.zeros((count, 4), np.int64), np.zeros((field.wanderers, 2), np.int64)
        for i in range(field.fixed):
            random.bits()
            self.textures[i], self.angles[i] = field.textures[random.bits() & 1], random.angle()
            self.sizes[i] = (random.below(0x30) + 0x20) / 256
            azimuth, polar = random.angle(), random.angle()
            self.places[i, :2] = _direction(azimuth, polar)
            self.places[i, 2] = np.cos(polar) * DISTANCE if field.around else np.cos(polar) ** 2 * 36 + 16
            tint, alpha = random.below(0x18) + (8 if field.around else 0), random.below(0x20)
            red, green, blue = (0x50, 0x50, 0x50 + tint) if random.bits() & 1 else (0x50 | tint, 0x50 + tint, 0x50)
            self.base[i] = red, green, blue, 0x30 + alpha
        for i in range(field.pulsing):
            k = field.fixed + i
            self.textures[k], self.angles[k], self.sizes[k] = PULSE_PICTURE, random.angle(), PULSE_SIZE
            self.places[k], self.base[k, :3] = PULSES[i >> 1], PULSE_COLOUR
        for i in range(field.wanderers):
            k = count - field.wanderers + i
            self.phases[i] = random.bits(), random.bits()
            self.textures[k], self.sizes[k] = field.wanderer, 0.18 if field.around else 0.16
            self.base[k, :3] = WANDERER_COLOURS[random.bits() & 3] if field.around else WANDERER_COLOURS[0]

    def __call__(self, seconds):
        tick = int(seconds * self.rate + 1e-6) + 1    # the game moves them before it draws them
        places, angles, colours, field = self.places.copy(), self.angles.copy(), self.base.copy(), self.field
        noise = np.random.default_rng(tick).integers(0, 0x8000, field.fixed + field.pulsing)
        fixed, pulses = noise[:field.fixed], noise[field.fixed:]
        colours[:field.fixed, :3] += np.stack([fixed & 31, fixed >> 4 & 31, fixed >> 8 & 31], -1) * 4 - 0x20
        for i, bits in enumerate(pulses.tolist()):
            k, round_, at = field.fixed + i, *divmod((i & 1) * 24 + tick, 48)
            if round_:    # each time a light has faded it comes back at another angle
                angles[k] = ((i & 1) * 32 + int(np.random.default_rng((round_, i)).integers(16)) - 8) * 2 * np.pi / 256
            colours[k, :3] += bits & 15, bits >> 4 & 15, bits >> 8 & 15
            colours[k, 3] = min(at * 4, 0xC0 - at * 4)
        first, phases = self.count - field.wanderers, self.phases + tick
        azimuth, polar = (((phases & 0xFFF) - 0x800) * STEP).T
        height = np.cos(polar) * DISTANCE
        places[first:, :2], places[first:, 2] = _direction(azimuth, polar), height if field.around else np.abs(height)
        colours[first:, 3] = np.where(phases[:, 0] & 63 < 8, 0x70, 0x24 if field.around else 0x20)
        return dict(positions=to_y_up(places), half=self.sizes * HALF_DIAGONAL, angles=angles, colours=colours / 128.0,
                    textures=self.textures)


__all__ = ['Headed', 'STARS', 'SPINS', 'Stars', 'Steady', 'animate', 'frame_speeds', 'tick_rate', 'turn']
