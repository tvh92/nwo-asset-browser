"""The sea of Jak and Daxter: where it lies, its waves and the picture on its surface, computed as the game does.

Follows goal_src/jak1/engine/gfx/ocean: ocean.gc, ocean-mid.gc, ocean-transition.gc and ocean-near.gc for the places, ocean-tables.gc and
ocean-frames.gc for the data (ISC, Copyright (c) 2020-2026 OpenGOAL Team), and the console programs those files stand beside, read from
the install's object files: ``ocean-interp-wave`` and ``ocean-generate-verts`` (ocean-vu0), the picture (ocean-texture), the flat sea
(ocean-mid) and the waves near the camera (ocean-near). The maps and waves are game data, read from the install when a level is opened.

A map is a square of 48 x 48 cells of 96 metres around the level, with a colour at every corner; past its edge the sea goes on to the horizon
in one colour. Masks say where there is none: for whole cells, for their quarters of quarters (24 metres) and for tiles of 3 metres, each
used at its own distance. The picture repeats every 96 metres and the waves, 32 x 32 heights three metres apart, with it.

Places are in metres and in the game's axes, Y up; ``x`` counts columns and ``z`` rows. The drawing is ``nwo.levels.jak_ocean``.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from nwo.games.jak.goal import METRE, _vector, fields, parse

CELLS, FINE = 48, 4          # cells along a map's side; parts along a cell's side
CELL, PART, TILE = 96.0, 24.0, 3.0
TILES = 8                    # tiles along a part's side
WAVES = 32                   # heights along a side of the repeating square
FRAMES = 64
FRAME_TICKS = 32             # sixtieths of a second between two frames of the waves
HEIGHT = 0.333 * 512         # game units for one step of a stored height
SLOPE = -0.00006975447       # of a normal, for a difference of one game unit
LIGHT = np.array((64.0, 128.0, 128.0))   # the game halves the red of the light on the sea
PICTURE = 128                # texels along the picture's side
MID_REACH = 309237600000.0 ** 0.5 / METRE     # nearer cells are drawn in parts ...
NEAR_REACH = 19327350000.0 ** 0.5 / METRE     # ... and nearer parts with waves
DRY = 0.5                    # ground this far under the surface is a hole that the game keeps dry
LEVEL = 0.05                 # ground that lies in the surface to within this, as the swamp's tar, is one too
FLAT_ABOVE = 196608.0 / METRE                 # with the camera this far from the surface's height 0, neither
SUNKEN_BELOW = -100.0        # the camera under this: the sea of the Lost Precursor City, further down
SUNKEN = '*ocean-map-sunken*'
PICTURES = tuple(f'textures/environment-generic/{name}' for name in ('environment-ocean-alphamod', 'environment-ocean'))
SWAMP = (640.0, -1990.0)     # x and z: within 200 metres of it the sea is a metre lower


def _array(form, kind):
    """The items of the inline array of ``kind`` that a table's only field holds."""
    (array,) = fields(form).values()
    return array[array.index(kind) + 2:]


def _numbers(items):
    return [int(item[2:], 16) if item.startswith('#x') else int(item) for item in items]


def _bits(masks):
    """(n, 8, 8) of bool from [8 bytes]: row, column."""
    return np.unpackbits(np.array(masks, '<u8').view(np.uint8).reshape(-1, 8, 1), axis=2, bitorder='little').astype(bool)


@dataclass
class Map:
    """One sea: ``cells`` (48, 48), ``parts`` (192, 192) and ``tiles`` (192, 192, 8, 8), row by column, say where there is water."""
    corner: tuple            # x and z of its first corner, metres
    spheres: np.ndarray      # (36, 4), metres: around its blocks of 8 x 8 cells
    far: np.ndarray          # the colour past its edge, bytes as numbers
    colours: np.ndarray      # (49, 49, 3), at the corners of the cells
    cells: np.ndarray
    parts: np.ndarray
    tiles: np.ndarray


def _signed(values):
    return np.array(values, np.int64).astype(np.uint16).astype(np.int16).astype(np.int64)


def read_map(tables, name):
    """The ``Map`` ``name`` of ``tables`` {name: form}, whose parts are named by the entries (name, field)."""
    head = fields(tables[name])
    corner = _vector(head['start-corner'])

    def part(field):
        return tables[tables[name, field]]
    masks = [fields(row) for row in _array(part('ocean-mid-masks'), 'ocean-mid-mask')]
    closed = _bits([int(row.get('dword', '#x0')[2:], 16) for row in masks])
    colours = [fields(row) for row in _array(part('ocean-colors'), 'rgba')]
    colours = np.array([_numbers([row.get(c, '0') for c in 'rgb']) for row in colours], np.float32).reshape(CELLS + 1, -1, 3)[:, :CELLS + 1]

    def numbers(field, kind, count):
        form = part(field)
        return _signed(_numbers(_array(form, kind))) if len(form) > 3 else np.zeros(count, np.int64)
    # Cells: 6 x 6 blocks of 8 x 8. A block without a mask has no sea.
    blocks = numbers('ocean-mid-indices', 'uint16', 36)
    cells = np.zeros((36, 8, 8), bool)
    cells[blocks >= 0] = ~closed[blocks[blocks >= 0]]
    cells = cells.reshape(6, 6, 8, 8).swapaxes(1, 2).reshape(CELLS, CELLS)
    # Parts: the first four bits of a mask's first four bytes. Tiles: a mask for each part.
    form = part('ocean-trans-indices')
    rows = [fields(row) for row in _array(form, 'ocean-trans-index')] if len(form) > 3 else [{}] * CELLS ** 2
    parent, child = (_signed(_numbers([row.get(which, '0') for row in rows])) for which in ('parent', 'child'))
    parts = np.zeros((CELLS ** 2, FINE, FINE), bool)
    parts[parent >= 0] = ~closed[parent[parent >= 0], :FINE, :FINE]
    near = [fields(row).get('data') for row in _array(part('ocean-near-indices'), 'ocean-near-index')]
    near = np.array([_signed(_numbers(row[row.index('uint16') + 2:])) if row else np.zeros(FINE ** 2, np.int64) for row in near])
    which = np.full((CELLS ** 2, FINE ** 2), -1)
    which[child >= 0] = near[child[child >= 0]]
    tiles = np.zeros((CELLS ** 2, FINE ** 2, TILES, TILES), bool)
    tiles[which >= 0] = ~closed[which[which >= 0]]

    def spread(values, *tail):   # (cell, row in it, column in it) -> (row, column)
        return values.reshape(CELLS, CELLS, FINE, FINE, *tail).swapaxes(1, 2).reshape(CELLS * FINE, CELLS * FINE, *tail)
    spheres = np.array([_vector(row) for row in _array(part('ocean-spheres'), 'sphere')]) / METRE
    return Map((corner[0] / METRE, corner[2] / METRE), spheres, np.array(_vector(head['far-color'])[:3], np.float32), colours, cells,
               spread(parts), spread(tiles, TILES, TILES))


def read_tables(folder):
    """{name: form, (map's name, field): name} of the ocean-tables.gc in a ``goal_src/jak1`` folder."""
    tables = {}
    for form in parse((Path(folder) / 'engine/gfx/ocean/ocean-tables.gc').read_text(encoding='utf-8')):
        if form[0] == 'define':
            tables[form[1]] = form[2]
        elif form[0] == 'set!' and form[1][0] == '->':
            tables[form[1][1], form[1][2]] = form[2]
    return tables


def read_waves(folder):
    """(64, 32, 32) int8: the heights of every frame, row by column."""
    for form in parse((Path(folder) / 'engine/gfx/ocean/ocean-frames.gc').read_text(encoding='utf-8')):
        if form[:2] == ['define', '*ocean-wave-frames*']:
            array = form[2]
            return np.array(_numbers(array[array.index('uint32') + 2:]), '<u4').view(np.int8).reshape(FRAMES, WAVES, WAVES)
    raise ValueError('ocean-frames.gc has no waves')


def _upsampled(values):
    """(32, 32, n), which repeats, at the texels of the picture."""
    step = PICTURE // WAVES
    share = (np.arange(step, dtype=np.float32) / step)[None, :, None]
    for _axis in range(2):   # along the rows, then along what were the columns
        ahead = np.roll(values, -1, 0)
        values = (values[:, None] * (1 - share[..., None]) + ahead[:, None] * share[..., None]).reshape(-1, *values.shape[1:]).swapaxes(0, 1)
    return values


def sampled(picture, s, t):
    """A picture (height, width, 4) at texture coordinates, bilinear and clamped."""
    height, width = picture.shape[:2]
    x, y = (np.clip(value * size - 0.5, 0, size - 1) for value, size in ((s, width), (t, height)))
    x0, y0 = x.astype(np.int64), y.astype(np.int64)
    fx, fy, texels = (x - x0)[..., None], (y - y0)[..., None], picture.reshape(width * height, -1)
    here, right, down = y0 * width + x0, (x0 < width - 1).astype(np.int64), width * (y0 < height - 1)
    above, below = (first + (texels.take(at + right, 0) - first) * fx for at in (here, here + down) for first in (texels.take(at, 0),))
    return above + (below - above) * fy


class Sea:
    """The sea of a level: its map, and under it that of the sunken city; the waves; the light on it.

    ``pictures``: the RGBA8 arrays, alpha as on the PS2, of ``environment-ocean-alphamod``, which the waves mirror, and of
    ``environment-ocean``, the shine over it."""

    def __init__(self, folder, name, light, pictures):
        tables = read_tables(folder)
        self.maps = {key: read_map(tables, key) for key in {name, SUNKEN}}
        # Parts drawn flat though the game has no sea there, and parts with some whose other tiles are drawn as well (``uncovered``).
        self.fill = self.edge = np.zeros((CELLS * FINE,) * 2, bool)
        self.name, self.waves = name, read_waves(folder).astype(np.float32)
        self.fitted = False      # whether ``fill`` and ``edge`` are of some ground
        self.light([(light, 1.0)])
        self.mirrored, self.over = pictures[0].astype(np.float32), pictures[1]

    def light(self, moods):
        """Light it by [(``goal.Light``, its share)]."""
        self.ambient = sum(np.array(light.ambient, np.float32) * LIGHT * share for light, share in moods).astype(np.float32)
        self.lights = [(np.array(way, np.float32), np.array(colour, np.float32) * LIGHT * np.float32(share)) for light, share in moods for way, colour in light.lights]
        self.shine = tuple(sum(light.shine[i] * share for light, share in moods) for i in range(3))

    def at(self, eye):
        """(``Map``, the height of its surface) for a camera at ``eye``."""
        if (eye[0] - SWAMP[0]) ** 2 + (eye[2] - SWAMP[1]) ** 2 < 200.0 ** 2:
            level = -1.0
        else:
            level = 0.0 if eye[1] > SUNKEN_BELOW else -24.0
        return self.maps[self.name if eye[1] >= SUNKEN_BELOW else SUNKEN], level

    def shown(self, eye):
        """(``Map``, its height, flat, near, edge) for a camera at ``eye``: ``visible`` with what is drawn beyond the game's sea, which has
        waves near the camera too, so that no crack opens beside it. ``edge``: for ``near_tiles``."""
        found, level = self.at(eye)
        flat, near = visible(found, eye, level)
        if found is not self.maps[self.name]:
            return found, level, flat, near, None
        close = near_parts(found, eye, level) & self.fill
        return found, level, (flat | self.fill) & ~close, near | close, self.edge | self.fill

    def heights(self, seconds):
        """(32, 32) of the waves in game units."""
        frame, share = divmod(seconds * 60 / FRAME_TICKS, 1)
        first = self.waves[int(frame) % FRAMES]
        return HEIGHT * (first * (1 - share) + self.waves[(int(frame) + 1) % FRAMES] * share)

    def picture(self, heights, forward):
        """(128, 128, 4) uint8, alpha 255 a whole: the surface with these waves for a camera that looks ``forward``."""
        across, down = (SLOPE * (np.roll(heights, -1, axis) - heights) for axis in (1, 0))
        normal = np.stack([across, 1 - across ** 2 - down ** 2, down], -1)
        colour = self.ambient + sum(np.maximum(normal @ way, 0)[..., None] * tint for way, tint in self.lights)
        # The look out of the picture, mirrored so that the normal takes the place of the third axis.
        back = -np.asarray(forward, np.float32)
        turned = normal - (0, 0, 1)
        places = (turned[..., :2] * (turned @ back / turned[..., 2])[..., None] + back[:2]) * 0.5 + 0.5
        rows = _upsampled(np.concatenate([np.minimum(colour, 255), places], -1).astype(np.float32))
        texels = sampled(self.mirrored, rows[..., 3], rows[..., 4])
        texels[..., :3] *= rows[..., :3] / 128
        texels[..., 3] *= 255 / 128
        return np.clip(texels, 0, 255).astype(np.uint8)


def _corner_distances(eye, corner, level, size, count):
    """(count, count): from the eye to the nearest corner of each square of ``size``."""
    x, z = ((corner[i] + np.arange(count + 1) * size - eye[axis]) ** 2 for i, axis in ((0, 0), (1, 2)))
    x, z = np.minimum(x[:-1], x[1:]), np.minimum(z[:-1], z[1:])
    return np.sqrt(z[:, None] + x[None] + (level - eye[1]) ** 2)


def block_distances(sea, eye):
    """(6, 6): from the eye to the sphere around each block of 8 x 8 cells."""
    return (np.linalg.norm(sea.spheres[:, :3] - eye, axis=1) - sea.spheres[:, 3]).reshape(6, 6)


def close_cells(sea, eye, level):
    """(48, 48): the cells that are drawn in parts, those about the camera."""
    if abs(eye[1]) > FLAT_ABOVE:
        return np.zeros_like(sea.cells)
    close = _corner_distances(eye, sea.corner, level, CELL, CELLS) < MID_REACH
    place = [int(np.floor((eye[axis] - sea.corner[i]) / CELL)) for i, axis in ((0, 0), (1, 2))]
    around = np.zeros_like(close)      # only the cells about the camera's own
    around[max(place[1] - 1, 0):max(place[1] + 2, 0), max(place[0] - 1, 0):max(place[0] + 2, 0)] = True
    return close & around & sea.cells


def near_parts(sea, eye, level):
    """(192, 192): the parts near enough for waves."""
    if abs(eye[1]) > FLAT_ABOVE:
        return np.zeros((CELLS * FINE,) * 2, bool)
    return _corner_distances(eye, sea.corner, level, PART, CELLS * FINE) < NEAR_REACH


def visible(sea, eye, level):
    """(flat, near): which parts of 24 metres (192, 192) are drawn flat, and which with waves."""
    whole, close = (np.repeat(np.repeat(cells, FINE, 0), FINE, 1) for cells in (sea.cells, close_cells(sea, eye, level)))
    near = close & near_parts(sea, eye, level)
    return whole & ~close | close & ~near & sea.parts, near


def near_tiles(sea, near, eye, level, heights, edge=None):
    """dict(positions (n, 3), st (n, 2), colours (n, 4), tris) of the parts with waves, or None. A colour's alpha is how
    much of the sea covers what is under it: half at the camera, all of it from 24 metres on, where the waves end. The tiles without
    sea of the parts in ``edge`` are there too, and cover all."""
    rows, columns = np.nonzero(near)
    if not len(rows):
        return None
    step = np.arange(TILES + 1)
    r, c = rows[:, None, None] * TILES + step[None, :, None], columns[:, None, None] * TILES + step[None, None]
    r, c = np.broadcast_arrays(r, c)
    positions = np.stack([sea.corner[0] + c * TILE, level + heights[r % WAVES, c % WAVES] / METRE, sea.corner[1] + r * TILE], -1)
    # The console measures to the wave at its full height and only then lowers it.
    share = np.minimum(np.linalg.norm(positions - eye, axis=-1) / PART, 1)
    positions[..., 1] = level + (positions[..., 1] - level) * (1 - share)
    cover = np.maximum(share, 0.5)[..., None]
    plain = corner_colours(sea, r / (FINE * TILES), c / (FINE * TILES))
    colours = np.minimum(plain * (3 - 2 * cover), 255) / 128   # brighter where it covers less
    every = np.arange(len(rows))[:, None, None] * (TILES + 1) ** 2 + step[None, :-1, None] * (TILES + 1) + step[None, None, :-1]
    wet = sea.tiles[rows, columns] & sea.cells[rows // FINE, columns // FINE][:, None, None]
    base = every[wet]
    tris = np.stack([base, base + 1, base + TILES + 1, base + 1, base + TILES + 2, base + TILES + 1], -1)
    positions, st, tris = positions.reshape(-1, 3), np.stack([c, r], -1).reshape(-1, 2) / WAVES, tris.reshape(-1, 3)
    colours = np.concatenate([colours, cover], -1).reshape(-1, 4)
    if edge is not None:
        base = every[~wet & edge[rows, columns][:, None, None]] + len(positions)
        more = np.stack([base, base + 1, base + TILES + 1, base + 1, base + TILES + 2, base + TILES + 1], -1).reshape(-1, 3)
        if len(more):   # the same corners again, whole and in their plain colour
            whole = np.hstack([plain.reshape(-1, 3) / 128, np.ones((len(colours), 1))])
            positions, st, colours, tris = np.tile(positions, (2, 1)), np.tile(st, (2, 1)), np.concatenate([colours, whole]), np.concatenate([tris, more])
    return dict(positions=positions, st=st, colours=colours, tris=tris) if len(tris) else None


def corner_colours(sea, rows, columns):
    """The map's colours between the corners of its cells; ``rows`` and ``columns`` count in cells."""
    r, c = np.minimum(np.floor(rows).astype(np.int64), CELLS - 1), np.minimum(np.floor(columns).astype(np.int64), CELLS - 1)
    fr, fc = (rows - r)[..., None], (columns - c)[..., None]
    k = sea.colours
    return (k[r, c] * (1 - fc) + k[r, c + 1] * fc) * (1 - fr) + (k[r + 1, c] * (1 - fc) + k[r + 1, c + 1] * fc) * fr


def spread_colours(sea):
    """Give the corners that no cell with sea touches, which are black, the mean of the corners around them, from the sea inward."""
    open_cells = np.pad(sea.cells, 1)
    known = open_cells[1:, 1:] | open_cells[:-1, 1:] | open_cells[1:, :-1] | open_cells[:-1, :-1]
    while known.any() and not known.all():
        weight, total = np.pad(known, 1).astype(np.float32), np.pad(sea.colours * known[..., None], ((1, 1), (1, 1), (0, 0)))
        count, summed = (value[2:, 1:-1] + value[:-2, 1:-1] + value[1:-1, 2:] + value[1:-1, :-2] for value in (weight, total))
        new = ~known & (count > 0)
        sea.colours[new] = summed[new] / count[new][:, None]
        known |= new


def uncovered(sea, corners, level=0.0):
    """(192, 192) twice: the parts without sea, and those with sea in some of their tiles only, where the terrain of the level, ``corners`` (n, 3, 3) of its triangles, has no ground under the
    surface that would be flooded. There lies the land of another level, which the game has loaded beside this one, or land above the sea."""
    a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
    normal = np.cross(b - a, c - a)
    heights = corners[..., 1] - level
    ground = (np.abs(normal[:, 1]) > 0.5 * np.linalg.norm(normal, axis=1)) & ((heights.max(1) < -DRY) | (np.abs(heights).max(1) < LEVEL))
    low, high = (np.floor((edge[:, (2, 0)] - (sea.corner[1], sea.corner[0])) / PART).astype(np.int64).clip(0, CELLS * FINE - 1)
                 for edge in (corners[ground].min(1), corners[ground].max(1)))
    dry = np.zeros((CELLS * FINE,) * 2, bool)
    for (row, column), (last_row, last_column) in np.unique(np.stack([low, high], 1), axis=0):
        dry[row:last_row + 1, column:last_column + 1] = True
    some = sea.parts & sea.tiles.any((2, 3)) & np.repeat(np.repeat(sea.cells, FINE, 0), FINE, 1)
    return ~dry & ~some, ~dry & some & ~sea.tiles.all((2, 3))


def flat_grid(sea):
    """(places (n, 2) of x and z, st, colours) of the corners of all parts, row by row."""
    r, c = np.meshgrid(np.arange(CELLS * FINE + 1), np.arange(CELLS * FINE + 1), indexing='ij')
    places = np.stack([sea.corner[0] + c * PART, sea.corner[1] + r * PART], -1).reshape(-1, 2)
    return places, np.stack([c, r], -1).reshape(-1, 2) / FINE, corner_colours(sea, r / FINE, c / FINE).reshape(-1, 3) / 128


def flat_tris(flat):
    """The triangles of ``flat`` parts in ``flat_grid``."""
    rows, columns = np.nonzero(flat)
    across = CELLS * FINE + 1
    base = rows * across + columns
    return np.stack([base, base + 1, base + across, base + 1, base + across + 1, base + across], -1).reshape(-1, 3)


def horizon(sea, level):
    """(positions (n, 4), st, tris) from the map's edge on: an outer corner has w 0, a direction, so it lies on the horizon."""
    first, last = np.array(sea.corner), np.array(sea.corner) + CELL * CELLS
    reach = 1440.0
    positions, st, tris = [], [], []

    def quad(corners, inner, places):
        at = len(positions)
        positions.extend((x, level, z, float(w)) for (x, z), w in zip(corners, inner))
        st.extend(places)
        tris.extend([(at, at + 1, at + 2), (at, at + 2, at + 3)])
    for axis in (0, 1):
        for edge, out in ((first[axis], -reach), (last[axis], reach)):
            for i in range(CELLS):
                a, b = first[1 - axis] + i * CELL, first[1 - axis] + (i + 1) * CELL
                corners = [(edge, a), (edge, b), (edge + out, b), (edge + out, a)]
                quad([c if axis == 0 else c[::-1] for c in corners], (1, 1, 0, 0), [(0, 0), (0, 1), (15, 1), (15, 0)] if axis == 0 else
                     [(0, 0), (1, 0), (1, 15), (0, 15)])
    for x, dx in ((first[0], -reach), (last[0], reach)):
        for z, dz in ((first[1], -reach), (last[1], reach)):
            quad([(x, z), (x + dx, z), (x + dx, z + dz), (x, z + dz)], (1, 0, 0, 0), [(0, 0), (15, 0), (15, 15), (0, 15)])
    return np.array(positions), np.array(st), np.array(tris)
