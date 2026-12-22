"""What a level of Secret Agent Clank on PS2 is made of, beside its cooked scene (``san``): the level script, the names of the mobys'
models and the light.

The disc's scripts are XML packed as ``XMLB``: names as hashes (``san.name_hash``), values by type. ``Scripts/LevelNN.xmb`` names the
cooked scene and holds the fog. The level's program, ``BIN/LEVELNN.REL``, names the level's WAD and holds a table that gives each moby
class of the gameplay file (``bog``) the names of its models, one per form, which ``LOADER_LoadPCOL`` looks up in the cooked scenes.
Read from the programs, which come with their symbols: ``FogCB``, ``SACFogRenderCB``, ``FindFixedGlobals``, ``aglPs2VU1SetGlobals``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
import struct

import numpy as np

from nwo.games.hig.san import name_hash

HEAD = 0x18
STRING, WHOLE, REAL, COLOUR = 0, 1, 2, 5     # value types
ROW, FORMS = 0x88, 32                        # a class of the program's table: its hash, its code, the names of its forms
AMBIENT, DIRECTIONAL = 0, 1                  # light kinds
SHOWN = 1                                    # instance flag; the others are models for the game's code


@dataclass
class Element:
    tag: int
    values: dict
    children: list = field(default_factory=list)

    def get(self, name, default=None):
        return self.values.get(name_hash(name), default)

    def all(self, name):
        return [child for child in self.children if child.tag == name_hash(name)]


def _string(data, at):
    return data[at:data.index(b'\0', at)].decode('latin-1')


def script(data):
    """The root ``Element`` of an XMLB file. A value of another type is left out."""
    if data[:4] != b'XMLB':
        raise ValueError('not a packed script')

    def read(at, depth):
        tag, _text, _above, children, values, below, names, types = struct.unpack_from('<3I2H3I', data, at)
        if depth > 16:
            raise ValueError('the script is nested too deep')
        found = Element(tag, {})
        for i in range(values):
            name, place = struct.unpack_from('<2I', data, names + 8 * i)
            kind = types >> 4 * i & 15 if i < 8 else None
            if kind == STRING:
                found.values[name] = _string(data, place)
            elif kind in (WHOLE, REAL):
                found.values[name], = struct.unpack_from('<i' if kind == WHOLE else '<f', data, place)
            elif kind == COLOUR:
                found.values[name] = tuple(data[place:place + 4])
        for i in range(children):
            found.children.append(read(struct.unpack_from('<I', data, below + 4 * i)[0], depth + 1))
        return found
    return read(HEAD, 0)


def fog(level):
    """The fog of a level script's element, or None: dict(colour, near, far, planes). ``planes``: (how many full-screen planes the game
    lays over the picture between the two depths, the share of it each one leaves)."""
    for row in level.all('Fog'):
        count, near, far = row.get('NumPlanes', 0), row.get('nearz', 0.0), row.get('farz', 0.0)
        if row.get('enable') and count > 0 and 0 <= near < far:
            red, green, blue, alpha = row.get('color', (255,) * 4)
            return dict(colour=(red / 255, green / 255, blue / 255), near=near, far=far, planes=(count, 1 - (alpha >> 1) / 128))
    return None


def wad_name(program):
    """The WAD a level program loads."""
    found = {name.decode().casefold() for name in re.findall(rb'Levels/[\w/]+\.mb\.wad', program)}
    if len(found) != 1:
        raise ValueError(f'the level program names {len(found)} WADs')
    return found.pop()


def forms(program, kinds):
    """{class: the names of its models by form} from a level program. The table is found by the classes of the level's gameplay file, all
    of which it holds, a row each."""
    words = np.frombuffer(program, '<u4', len(program) // 4)
    hits, step = np.isin(words, np.array(sorted(kinds), np.uint32)), ROW // 4
    firsts = np.flatnonzero(hits)
    firsts = firsts[(firsts < step) | ~hits[np.maximum(firsts - step, 0)]]
    for first in firsts.tolist():
        rows = first + step * np.arange(len(kinds))
        if rows[-1] + step <= len(words) and set(words[rows].tolist()) == set(kinds):
            return {int(words[row]): [_string(program, int(at)) if at else '' for at in words[row + 2:row + 2 + FORMS]] for row in rows}
    raise ValueError('the level program has no table for the level\'s classes')


def light(scene):
    """(ambient (3,), colour (3,), direction (3,)) of the light on a level's lit models, 1 leaving a texture as it is. A light counts with
    the square of its strength, and the directional one comes from its own Z axis."""
    lights, found = {row.number: row for row in scene.lights}, {}
    for place in scene.light_places:
        row = lights.get(place.definition)
        if row is not None and place.flags & SHOWN and row.kind in (AMBIENT, DIRECTIONAL):
            found.setdefault(row.kind, (np.array(row.colour[:3]) / 255 * row.intensity ** 2, place.matrix[2, :3]))
    nothing = np.zeros(3), np.array([0.0, 1.0, 0.0])
    ambient, (colour, way) = found.get(AMBIENT, nothing)[0], found.get(DIRECTIONAL, nothing)
    return ambient, colour, way / max(np.linalg.norm(way), 1e-9)


def lit(normals, matrix, lights):
    """(V, 3) light on the vertices of a placed model."""
    ambient, colour, way = lights
    turned = normals @ matrix[:3, :3]
    turned /= np.maximum(np.linalg.norm(turned, axis=1, keepdims=True), 1e-12)
    return ambient + np.maximum(turned @ way, 0)[:, None] * colour


def shown(instances):
    """The instances the level starts with: those with the flag, under parents that have it."""
    by_number = {row.number: row for row in instances}
    out = []
    for row in instances:
        above, steps = row, 0
        while above is not None and above.flags & SHOWN and steps < 16:
            above, steps = by_number.get(above.parent) if above.parent else None, steps + 1
        if above is None:
            out.append(row)
    return out
