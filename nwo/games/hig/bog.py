"""A level's gameplay file (BOG): where its ties, shrubs and mobys stand, how each is lit, and the level's fog.

The layout was read from the files of all four discs (docs/hig.md, "Levels"); the light records from ``LIGHT_SetupLightsNearPoint``
of the Size Matters PS2 executable and the fog record from the property list its level modules carry for ``FogMoby``. The file
starts with a tag, a version, its size, a number, the ambient colour and then twelve pairs of (offset, count). Matrices are for row
vectors, in metres and Y-up, like the decoded models.
"""
from __future__ import annotations

from dataclasses import dataclass
import struct

import numpy as np

from nwo.games.hig.wad import signature

MAGIC = b'BOG '
CLASS_ROWS = {58: (80, 12), 60: (68, 9)}   # version (PSP, PS2): bytes of a moby class, the word its name's hash is in
POINTS, DIRECTIONS, MODELS, CLASSES, MOBYS, VOLUMES, PATH_POINTS, PATHS, TIES, TIE_ROWS, SHRUBS, SHRUB_ROWS = range(12)
MODEL, MOBY, VOLUME, GROUP = 52, 128, 140, 24
PLACED = 1             # moby flag; the others are room for objects the level creates
UNLIT = 0xFFFFFFFF     # the ambient light of a tie drawn with its vertex colours only
FOG = signature('FogMoby')
LEVEL_FILE, GEOMETRY, SKY = 3, 0, 1   # asset types of a WAD


def rgb(word):
    return tuple(word >> shift & 0xFF for shift in (0, 8, 16))


@dataclass(frozen=True)
class Light:
    """A baked light of one object, or a level's light from one direction: the way to it, its colour in bytes."""
    to: tuple
    colour: tuple


@dataclass(frozen=True)
class PointLight:
    place: tuple
    colour: tuple
    radius: float


@dataclass(frozen=True)
class Static:
    """A placed tie or shrub."""
    model: int       # the hash of its model's path
    matrix: np.ndarray
    ambient: int     # colour word
    lights: tuple


@dataclass(frozen=True)
class Moby:
    kind: int        # the hash of its class's name
    model: int       # the hash of its model's path, 0 for a class without one
    matrix: np.ndarray   # None for one that is not placed
    number: int
    placed: bool
    data: int        # the offset of its properties, 0 for none
    state: int = 0   # the number its class's code starts from
    choice: int = 0  # which of its class's models it shows


def _baked(data, at, count):
    """The lights behind a static object: the direction the light travels as signed bytes, then its colour."""
    found = []
    for x, y, z, _pad, colour in struct.iter_unpack('<4bI', data[at:at + 8 * count]):
        found.append(Light((-x / 127.0, -y / 127.0, -z / 127.0), rgb(colour)))
    if len(found) != count:
        raise ValueError('a light list passes the end of the file')
    return tuple(found)


class Bog:
    def __init__(self, data):
        if data[:4] != MAGIC or len(data) < 0x80:
            raise ValueError('not a gameplay file')
        self.data, (self.version, size, _number, self.ambient) = data, struct.unpack_from('<4I', data, 4)
        if self.version not in CLASS_ROWS:
            raise ValueError(f'gameplay file version {self.version} is not supported')
        if size != len(data):
            raise ValueError('the gameplay file is cut short')
        self.sections = [struct.unpack_from('<2I', data, 0x14 + 8 * i) for i in range(12)]

    def _rows(self, section, size):
        """The offsets of a section's fixed-size rows."""
        at, count = self.sections[section]
        if count and (not at or at + size * count > len(self.data)):
            raise ValueError(f'gameplay section {section} passes the end of the file')
        return range(at, at + size * count, size)

    def _matrix(self, at):
        found = np.frombuffer(self.data, '<f4', 16, at).reshape(4, 4).astype(np.float64)
        if not np.isfinite(found).all() or found[:, 3].tolist() != [0, 0, 0, 1]:
            raise ValueError(f'no placement at 0x{at:X}')
        return found

    def points(self):
        rows = [struct.unpack_from('<4fIf', self.data, at) for at in self._rows(POINTS, 24)]
        return [PointLight(row[:3], rgb(row[4]), row[5]) for row in rows]

    def directions(self):
        rows = [struct.unpack_from('<4fI', self.data, at) for at in self._rows(DIRECTIONS, 20)]
        return [Light(row[:3], rgb(row[4])) for row in rows]

    def statics(self, kind):
        """The placed ``tie`` or ``shrub`` objects. A row's length depends on its lights."""
        found, data = [], self.data
        for group in self._rows(TIES if kind == 'tie' else SHRUBS, GROUP):
            _name, model, _texture, _texture_2, at, count = struct.unpack_from('<6I', data, group)
            for _ in range(count):
                matrix = self._matrix(at)
                if kind == 'tie':
                    ambient, lights, head = *struct.unpack_from('<I', data, at + 0x5C), data[at + 0x62], 0x64
                else:
                    ambient, lights, head = *struct.unpack_from('<I', data, at + 0x44), data[at + 0x51], 0x54
                found.append(Static(model, matrix, ambient, _baked(data, at + head, lights)))
                at += head + 8 * lights
        return found

    def mobys(self):
        found, (size, name) = [], CLASS_ROWS[self.version]
        for row in self._rows(CLASSES, size):
            words = struct.unpack_from(f'<{size // 4}I', self.data, row)
            models, first, count, choices = words[1], words[3], words[name + 3], words[name + 6] & 0xFF
            for i in range(count):
                at = first + MOBY * i
                tail = struct.unpack_from('<16I', self.data, at + 0x40)
                placed = bool(tail[9] & PLACED)
                if tail[0] != row:
                    raise ValueError(f'the moby at 0x{at:X} belongs to another class')
                choice, model = tail[1] & 0xFF, 0
                if models and choices:
                    if choice >= choices:
                        raise ValueError(f'the moby at 0x{at:X} shows model {choice} of {choices}')
                    model, = struct.unpack_from('<I', self.data, models + MODEL * choice + 4)
                found.append(Moby(words[name], model, self._matrix(at) if placed else None, len(found), placed, tail[5], tail[1] >> 8 & 0xFF, tail[1] & 0xFF))
        if len(found) != self.sections[MOBYS][1]:
            raise ValueError('the moby classes do not add up to the mobys')
        return found

    def fogs(self):
        """[dict(near, far, colour, reach)] of the level's fog objects: metres from the camera, a colour in bytes, and the size of the
        region it is for, infinite without one. The games mix towards a second set of values across the object; the first is given."""
        found = []
        for moby in self.mobys():
            if moby.kind != FOG or not moby.placed or not moby.data:
                continue
            region, near, far, colour = struct.unpack_from('<I2fI', self.data, moby.data)
            reach = np.inf
            if region:
                box = np.frombuffer(self.data, '<f4', 16, region + 4).reshape(4, 4)
                reach = float(np.prod(np.linalg.norm(box[:3, :3].astype(np.float64), axis=1)))
            if 0 <= near < far:
                found.append(dict(near=near, far=far, colour=rgb(colour), reach=reach))
        return sorted(found, key=lambda fog: -fog['reach'])


# -- light ------------------------------------------------------------------------------------------------

def near_lights(place, points, directions):
    """[(way to it, colour, strength)] of the at most three lights the games pick for a moving object, the strongest first."""
    found = [(np.array(light.to), light.colour, 1e6) for light in directions[:3]]
    for light in points:
        away = np.subtract(light.place, place)
        far = float(np.linalg.norm(away))
        if far < 5 * light.radius:
            found.append((away / (far + 0.1), light.colour, light.radius / (2 * (far + 0.1))))
    return sorted(found, key=lambda light: -light[2])[:3]


def lit(normals, matrix, ambient, lights, limit=255):
    """(V, 3) light on an object's vertices, with 1 leaving a texture as it is: the sum the PS2 vertex programs compute, in half
    bytes, held at ``limit``. ``lights``: [(way to it, colour, strength)]."""
    turned = normals @ matrix[:3, :3]
    turned /= np.maximum(np.linalg.norm(turned, axis=1, keepdims=True), 1e-12)
    total = np.tile([float(c >> 1) for c in rgb(ambient)], (len(normals), 1))
    for way, colour, strength in lights:
        share = [min(255, int(c * min(1.0, strength))) >> 1 for c in colour]
        total += np.maximum(turned @ np.asarray(way, np.float64), 0)[:, None] * share
    return np.minimum(total, limit) / 128.0


def baked(static):
    return [(light.to, light.colour, 1.0) for light in static.lights[:3]]
