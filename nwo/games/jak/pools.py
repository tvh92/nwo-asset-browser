"""The pools of Jak and Daxter's levels: water, dark eco, lava and mud that ripple (the ``water-anim`` actors).

Follows goal_src/jak1/engine/common-obs/water-anim.gc and dark-eco-pool.gc, each level's own kind of pool (``KINDS``), the light and shine
of characters in engine/draw/drawable.gc and engine/gfx/foreground/bones.gc, engine/gfx/foreground/ripple.gc (ISC, Copyright (c) 2020-2026
OpenGOAL Team), and the console program beside the last one, ``ripple-create-wave-table`` and ``ripple-apply-wave-table``, read from the
install's object files. Where the pools stand, their waves and their colours are game data, read from the install when a level is opened.

A pool is a character whose vertices lie on a grid. A table of 16 x 16 heights, a sum of a few sine waves, repeats over it and takes the
place of the vertices' own heights and of the slope of their normals. It is lit like a character: by the mood, times the pool's own colour.

The sparks over dark eco and deadly water are in ``sparks.py``. Not here: what a pool does in the story: the one in the sunken helix stands where it waits,
at the bottom. Places are in metres and in the game's axes, Y up.
The drawing is ``nwo.levels.jak_pools``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np

from nwo.games.jak import anim, art, draw_mode, fr3
from nwo.games.jak.goal import METRE, fields, parse

TURN = 65536.0               # the game's angles: a whole turn
WAVES = 16                   # heights along a side of the repeating table
WHOLE = 128.0                # a height, a colour and an alpha of one
BRIGHTEST = 255 / 128        # what the console's light on a vertex stops at
SPEED = TURN / WAVES / 60    # of a wave of speed 1 and one crest in the table, for a sixtieth of a second
UNDER = 2.0                  # a camera this far under a pool does not see it
EFFECTS, EFFECT = 112, 32    # of a merc-ctrl: where its effects begin, and the size of one
RIPPLES = 4                  # the bit of an effect that ripples
DEADLY = 1 << 19             # of a pool's flags
FADE = 8.0                   # how much of the way to deadly a pool goes in a second
HELIX_REST = -12.0           # metres from the helix pool's place to where it waits
# The type of an actor: the type of its pool, and the file under levels/ that has it (None: dark-eco-pool.gc).
KINDS = {'cave-water': ('cave-water', 'maincave/maincave-obs.gc'), 'dark-eco-pool': ('dark-eco-pool', None),
         'helix-water': ('dark-eco-pool', None), 'jungle-water': ('jungle-water', 'jungle/jungle-obs.gc'),
         'lavatube-lava': ('lavatube-lava', 'lavatube/lavatube-obs.gc'), 'mud': ('mud', 'misty/mud.gc'),
         'ogre-lava': ('ogre-lava', 'ogre/ogre-obs.gc'), 'rolling-water': ('rolling-water', 'rolling/rolling-obs.gc'),
         'sunken-water': ('sunken-water', 'sunken/sunken-water.gc'), 'training-water': ('training-water', 'training/training-obs.gc'),
         'villagea-water': ('villagea-water', 'village1/village-obs.gc'), 'villageb-water': ('villageb-water', 'village2/village2-obs.gc'),
         'villagec-lava': ('villagec-lava', 'village3/village3-obs.gc')}
MISTY_POOL = 32              # the look of the dark eco pool that swells half as much


# -- the source's tables -------------------------------------------------------------------------------

@dataclass(frozen=True)
class Waves:
    normal_scale: float
    terms: tuple             # of (height, crests across the table, crests down it, speed)

    @lru_cache(maxsize=16)      # noqa: B019, a few small tables that a level's pools share
    def table(self, seconds):
        """(16, 16) heights, row by column; 128 a whole. Not to be written to."""
        rows, columns = np.mgrid[:WAVES, :WAVES]
        total = np.zeros((WAVES, WAVES))
        for height, across, down, speed in self.terms:
            offset = -speed * math.hypot(across, down) * SPEED * 60 * seconds % TURN
            total += height * np.cos(2 * math.pi * (offset / TURN + (columns * across + rows * down) / WAVES))
        return total


@dataclass
class Style:
    """How a kind of pool is drawn."""
    waves: Waves | None = None
    scale: float = 0.0           # metres of a height of a whole
    near: float = 1e6            # metres: waves grow smaller from here on ...
    far: float = 2e6             # ... and are gone here
    colour: tuple = (1.0, 1.0, 1.0, 1.0)     # what its light is multiplied with
    glow: tuple = (0.0,) * 4                 # what is added to its light
    deadly_colour: tuple | None = None       # both while it is deadly
    deadly_light: tuple | None = None


def _settings(form, look, found):
    """Collect in ``found`` what a method of a pool sets, for the pool ``look``."""
    if not isinstance(form, list) or not form:
        return
    head = form[0]
    if head == 'case' and form[1] == ['->', 'this', 'look']:
        for clause in form[2:]:
            if clause[0] == 'else' or str(look) in clause[0]:
                for part in clause[1:]:
                    _settings(part, look, found)
                break
    elif head == 'set-vector!' and form[1][:2] == ['->', 'this']:
        found[form[1][-1]] = tuple(float(value) for value in form[2:6])
    elif head == 'set!' and isinstance(form[1], list) and len(form[1]) == 3:
        value = form[2]
        while isinstance(value, list) and value and value[0] == 'the-as':
            value = value[-1]
        if isinstance(value, str):
            found[form[1][-1]] = value
    else:
        for part in form:
            _settings(part, look, found)


def _wave_set(form):
    while form[0] == 'the-as':
        form = form[-1]
    found = fields(form)
    rows = [fields(row) for row in found['wave'] if isinstance(row, list)][:int(found['count'])]
    return Waves(float(found.get('normal-scale', 0)), tuple(
        (float(row.get('scale', 0)), int(row.get('xdiv', 0)), int(row.get('zdiv', 0)), float(row.get('speed', 0))) for row in rows))


class Tables:
    """The looks and kinds of pools in a ``goal_src/jak1`` folder."""

    def __init__(self, folder):
        self.folder, self._files = Path(folder), {}
        forms = self._forms('engine/common-obs/water-anim.gc')
        looks = next(form[2] for form in forms if form[:2] == ['define', '*water-anim-look*'])
        self.looks = [fields(row) for row in looks if isinstance(row, list)]
        self.groups = {form[1]: form for form in forms if form[0] == 'defskelgroup'}

    def _forms(self, name):
        if name not in self._files:
            self._files[name] = parse((self.folder / name).read_text(encoding='utf-8'))
        return self._files[name]

    def look(self, number):
        """(art group, model, the place of its clip in the group, (centre, radius) of its bounds in metres)."""
        row = self.looks[number]
        form = self.groups[row['skel-group']]
        bounds = [float(value) for value in fields(form)['bounds'][1:5]]
        return form[2], form[5][0][0].removesuffix('-mg'), int(row['anim']), (np.array(bounds[:3]), bounds[3])

    def style(self, actor, look):
        kind, name = KINDS[actor]
        forms = self._forms('engine/common-obs/dark-eco-pool.gc' if name is None else f'levels/{name}')
        waves, found = {form[1]: form[2] for form in forms if form[0] == 'define' and form[1].startswith('ripple-for-')}, {}
        for method in ('water-vol-method-25', 'water-vol-method-22'):
            for form in forms:
                if form[:2] == ['defmethod', method] and form[2][0] == ['this', kind]:
                    for part in form[3:]:
                        _settings(part, look, found)
        style = Style(_wave_set(waves[found['waveform']]), float(found['global-scale']) / METRE)
        if 'close-fade-dist' in found:
            style.near, style.far = float(found['close-fade-dist']) / METRE, float(found['far-fade-dist']) / METRE
        style.colour = found.get('safe-color-mult') or found.get('color-mult') or style.colour
        style.glow = found.get('safe-color-emissive') or style.glow
        style.deadly_colour, style.deadly_light = found.get('deadly-color-mult'), found.get('deadly-color-emissive')
        return style


def entities(source, level):
    """The rows of a level's ``-actors.json``, none without the file."""
    path = source.data_path / f'decompiler_out/jak1/entities/{level}-actors.json'
    return json.loads(path.read_text(encoding='utf-8')) or [] if path.is_file() else []


def actors(rows):
    """The pools among the actors."""
    return [row for row in rows if row.get('etype') in KINDS and 'look' in (row.get('lump') or {})]


# -- a pool --------------------------------------------------------------------------------------------

def extras(group, model):
    """((x, z, size, turn) of the grid that a model's vertices lie on in game units, its shine or None: (change of its strength over a
    game unit, strength at the camera, (r, g, b) bytes)) from its art group."""
    o = group.object
    at = next((at for at, kind in o.types.items() if kind == 'merc-ctrl' and o.text(at + 8) == model), None)
    if at is None:
        raise KeyError(f'{model} is not in its art group')
    effect = at + EFFECTS
    more = o.pointer(effect + 28)
    if not o.value('B', effect + 17) & RIPPLES or more is None:
        raise ValueError(f'{model} does not ripple')
    tint, _shader, _scroll, ripple = o.values('4B', more)
    shine = o.values('2f3B', more + 16 * tint) if tint and o.value('B', effect + 27) else None
    return o.values('4f', more + 16 * ripple), shine and (shine[0], shine[1], shine[2:])


def grid_places(positions, grid):
    """(n, 2) int: the column and the row in the table of heights of vertices in game units, each at the grid's nearest corner. The art
    group stores them too, in another order of the vertices; these are the same but for a few at the edges. (``ripple-find-height``
    turns the grid the other way, and so finds the height of another place in a pool whose grid is turned.)"""
    x, z, size, turn = grid
    angle = turn / TURN * 2 * math.pi
    x, z = positions[:, 0] - x, positions[:, 2] - z
    across, down = x * math.cos(angle) + z * math.sin(angle), z * math.cos(angle) - x * math.sin(angle)
    return np.trunc(np.stack([across, down], 1) / size + 0.5).astype(np.int64)


def placement(actor):
    """(4, 4) of column vectors, metres."""
    lump, (x, y, z, w) = actor['lump'], actor['quat']
    turn = lump.get('rotoffset', 0.0) / TURN * math.pi
    s, c = math.sin(turn), math.cos(turn)
    x, y, z, w = x * c - z * s, y * c + w * s, z * c + x * s, w * c - y * s      # turned about its own upright axis
    out = np.eye(4)
    out[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                   [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                   [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    out[:3, 3] = np.array(actor['trans'][:3]) + np.array(lump.get('trans-offset', (0.0,) * 3)[:3]) / METRE
    if actor['etype'] == 'helix-water':
        out[1, 3] += HELIX_REST
    return out


def _rest(library, stem, model, clip):
    """(joints, 4, 4) that carry a model's vertices to the first frame of its clip."""
    group = library.group(stem)
    skeleton = art.carrier(group, next(row for row in group.of(art.Model) if row.name == model))
    pose = group.elements[clip]
    if not isinstance(pose, art.Clip):
        raise ValueError(f'{stem} has no clip at {clip}')
    return anim.skins(skeleton, anim.worlds(*anim.sample(anim.track(group, pose), 0), skeleton.parents))


@dataclass
class Pool:
    name: str
    style: Style
    dark_eco: float              # metres that it swells by at least; 0 for what does not swell
    matrices: np.ndarray         # (n, 3, 4): each vertex's way into the world
    flat: np.ndarray             # (n, 2): x and z of the vertices, metres
    offset: float                # of the surface from the waves, in heights
    grid: np.ndarray             # (n, 2): column and row in the table
    up: float                    # the stored normals' height
    rest_uvs: np.ndarray
    colours: np.ndarray          # (n, 4), 1 a whole
    tris: np.ndarray
    picture: np.ndarray          # RGBA8, alpha 255 a whole
    decal: bool                  # its light does not count
    blended: bool
    shine: tuple | None          # of ``extras``
    shine_picture: np.ndarray | None
    centre: np.ndarray           # of its bounds in the world
    radius: float
    level: float                 # the height of its place
    deadly: bool = False
    period: tuple | None = None  # (seconds, where in it 0 is, the share of it that it is deadly)
    light: object = field(default=None, repr=False)      # goal.Light
    place: np.ndarray | None = None      # metres
    sparks: object = field(default=None, repr=False)     # nwo.games.jak.sparks.PoolSparks

    def uvs(self, _seconds):
        return self.rest_uvs

    def distance(self, eye):
        """Metres from the camera to the sphere around it, which the game measures its fades by."""
        return float(np.linalg.norm(self.centre - eye)) - self.radius

    def hidden(self, eye):
        return eye[1] < self.level - UNDER

    def swell(self, seconds):
        """(metres of a height of a whole, share of the waves' slope)."""
        if not self.dark_eco:
            return self.style.scale, 1.0
        beat = math.cos(5 * (int(seconds * 300) & 0xFFFF) / TURN * 2 * math.pi) ** 2
        return self.dark_eco * (1 + beat), 0.5 + beat / 2

    def deadly_at(self, seconds):
        if self.period is None:
            return self.deadly
        length, start, share = self.period
        return (seconds / length + start) % 1 < share

    def danger(self, seconds):
        """0 to 1: how deadly it looks."""
        if self.period is None:
            return float(self.deadly)
        length, start, share = self.period
        now = (seconds / length + start) % 1 * length
        on = share * length
        return min(now * FADE, 1.0) if now < on else max(min(on * FADE, 1.0) - (now - on) * FADE, 0.0)

    def tint(self, seconds):
        """((r, g, b, a) its light is multiplied with, (r, g, b, a) added to it)."""
        share = self.danger(seconds) if self.style.deadly_colour else 0.0
        if not share:
            return np.array(self.style.colour), np.array(self.style.glow)
        return (np.array(self.style.colour) * (1 - share) + np.array(self.style.deadly_colour) * share,
                np.array(self.style.glow) * (1 - share) + np.array(self.style.deadly_light) * share)

    def surface(self, eye, seconds):
        """(positions, normals (n, 3), colours (n, 4)) for a camera at ``eye``; the colours 1 a whole, the picture is multiplied with them."""
        style = self.style
        share = min(max((style.far - self.distance(eye)) / (style.far - style.near), 0.0), 1.0)
        scale, slope = self.swell(seconds)
        table, (column, row) = style.waves.table(seconds), self.grid.T % WAVES
        places = np.stack([self.flat[:, 0], (table[row, column] + self.offset) / WHOLE * scale * share, self.flat[:, 1], np.ones(len(self.flat))], 1)
        across, down = (np.clip(style.waves.normal_scale * (table - np.roll(table, -1, axis)), -WHOLE, WHOLE - 1) / WHOLE * share * slope
                        for axis in (1, 0))
        normals = np.stack([across[row, column], np.full(len(row), self.up), down[row, column]], 1)
        normals = np.einsum('nij,nj->ni', self.matrices[:, :, :3], normals)
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        return np.einsum('nij,nj->ni', self.matrices, places), normals, self.lit(normals, seconds)

    def lit(self, normals, seconds):
        if self.decal:
            return np.ones((len(normals), 4))
        times, more = self.tint(seconds)
        # The alpha comes from the pool alone: ``vu-lights<-light-group!`` makes it 1 for the light from all sides and 0 for the others.
        light = np.tile(np.array((*self.light.ambient, 1.0)) * times + more, (len(normals), 1))
        for way, colour in self.light.lights:
            light += np.maximum(normals @ np.array(way), 0)[:, None] * (np.array((*colour, 0.0)) * times)
        return np.minimum(self.colours * light, BRIGHTEST)

    def shine_colour(self, eye):
        """(r, g, b), 1 a whole. The game halves the mood's colour first (time-of-day.gc) and stores each part in a byte."""
        if self.shine is None:
            return 0.0, 0.0, 0.0
        change, start, tint = self.shine
        share = min(max(change * self.distance(eye) * METRE + start, 0.0), 1.0)
        return tuple((int(share * value * part) & 255) / WHOLE for value, part in zip(self.light.shine, tint))


def _pool(source, stem, tables, light, actor):
    lump = actor['lump']
    number = lump['look']
    file, model_name, clip, (centre, radius) = tables.look(number)
    style = tables.style(actor['etype'], number)
    grid, shine = extras(source.art.group(file), model_name)
    level = source.level(stem)
    if lump.get('light-index', 0):
        light = source.moods.group(level.name, lump['light-index'], light)
    model = next((model for model in level.merc.models if model.name == model_name), None)
    if model is None:
        raise KeyError(f'{model_name} is not in the level file')
    effect, merc = model.effects[0], level.merc
    draw = effect.draws[0]
    tris, mode = merc.triangles(draw), draw_mode.decode(draw.mode)
    used, tris = np.unique(tris, return_inverse=True)
    vertices, positions = merc.vertices[used], merc.vertices['position'][used].astype(np.float64)
    world = placement(actor)
    pose = _rest(source.art, file, model_name, clip)
    numbers = np.where(vertices['weights'] > 0, vertices['matrices'].astype(np.int64) - 1, 0)
    matrices = np.einsum('ij,nkjl,nk->nil', world, pose[numbers], vertices['weights'].astype(np.float64))[:, :3]
    period = None
    if 'sync' in lump and style.deadly_colour:
        share = lump.get('percent', 0.5)
        period = (*lump['sync'][:2], share) if 0 < share < 1 else None
    return Pool(name=lump['name'], style=style, dark_eco=0.0 if KINDS[actor['etype']][0] != 'dark-eco-pool' else 1.5 if number == MISTY_POOL else 3.0,
                matrices=matrices, flat=positions[:, (0, 2)] / METRE, offset=float(np.rint(positions[:, 1].min() / model.xyz_scale)),
                grid=grid_places(positions, grid), up=float(vertices['normal'][:, 1].max()), rest_uvs=vertices['uv'].astype(np.float64),
                colours=vertices['rgba'] / WHOLE, tris=tris.reshape(-1, 3), picture=picture(level.textures[draw.texture]), decal=mode.decal,
                blended=mode.blend_enabled, shine=shine if effect.envmap else None,
                shine_picture=picture(level.textures[effect.envmap_texture]) if effect.envmap and shine else None,
                centre=world[:3, 3] + centre, radius=radius, level=float(world[1, 3]),
                deadly=bool(int(lump.get('water-height', (0,) * 4)[3]) & DEADLY), period=period, light=light, place=world[:3, 3])


def picture(texture):
    """RGBA8 with alpha 255 a whole."""
    out = texture.pixels.copy()
    out[..., 3] = np.minimum((out[..., 3].astype(np.int64) * 255 + 64) // 128, 255)
    return out


def read_pools(source, stem, light, error):
    """The ``Pool`` of every such actor of a level file. ``error`` is called with the name and the exception of one that is not read."""
    from nwo.games.jak import sparks
    placed, found, held = actors(entities(source, source.level(stem).name)), [], {}
    tables = Tables(source.moods.folder) if placed else None
    for actor in placed:
        try:
            found.append(_pool(source, stem, tables, light, actor))
        except (ValueError, IndexError, KeyError, OSError, StopIteration) as problem:
            error(actor['lump'].get('name', actor['etype']), problem)
            continue
        try:
            found[-1].sparks = sparks.read_sparks(source, KINDS[actor['etype']][0], held, len(found))
        except (ValueError, IndexError, KeyError, OSError) as problem:
            error(f"the sparks of {actor['lump'].get('name', actor['etype'])}", problem)
    return found
