"""OpenGOAL's level files (FR3): textures, terrain, instanced pieces, foliage, collision and characters.

Follows common/custom_data/Tfrag3Data.h and TFrag3Data.cpp, common/util/compress.cpp, and, for the triangles of characters,
decompiler/level_extractor/fr3_to_gltf.cpp of OpenGOAL (ISC, Copyright (c) 2020-2026 OpenGOAL Team). A file is its unpacked size
(u64) and a zstd frame; inside are serialised C++ structs with the version first and last.

Arrays are read-only views of the unpacked file with the file's own values. Positions are in game units, ``METRE`` to a metre,
Y up. The layout changes with OpenGOAL's releases without staying readable, so only the ``VERSIONS`` checked here are accepted.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import struct

import numpy as np

VERSIONS = (44,)        # OpenGOAL v0.4.3
METRE = 4096.0
RESTART = 0xFFFFFFFF    # ends a strip in an index stream
TFRAG_KINDS = ('normal', 'trans', 'dirt', 'ice', 'lowres', 'lowres-trans', 'water', 'invalid')
TFRAG_DETAILS, TIE_DETAILS = 3, 4
TIE_CATEGORIES = ('normal', 'trans', 'water', 'normal-envmap', 'trans-envmap', 'water-envmap', 'normal-envmap-second',
                  'trans-envmap-second', 'water-envmap-second')   # a second draw adds the shine over the first
PALETTES = 8            # colours of each vertex, blended by time of day
NO_EYE = 0xFF
_CLUSTER, _ORIGIN = np.float32(4096 * 40), np.float32(12000 * 4096)   # of the terrain's packed positions


def _record(size, *fields):
    """A dtype of ``fields`` in order, padded to ``size`` as the C++ struct is."""
    packed = np.dtype(list(fields))
    offsets = [packed.fields[name][1] for name in packed.names]
    return np.dtype(dict(names=packed.names, formats=[packed.fields[name][0] for name in packed.names], offsets=offsets, itemsize=size))


MATRIX = np.dtype(('<f4', (4, 4)))   # rows; the last is the place
TFRAG_VERTEX = _record(14, ('offset', '<u2', 3), ('cluster', '<u2'), ('uv', '<i2', 2), ('colour', '<u2'))
TIE_VERTEX = _record(28, ('position', '<f4', 3), ('uv', '<f4', 2), ('normal', 'i1', 3), ('rgba', 'u1', 4))
TIE_GROUP = _record(16, ('matrix', '<i4'), ('start', '<u4'), ('end', '<u4'), ('normals', 'u1'))
SHRUB_VERTEX = _record(24, ('position', '<f4', 3), ('uv', '<f4', 2), ('rgb', 'u1', 3))
SHRUB_GROUP = _record(16, ('matrix', '<i4'), ('start', '<u4'), ('end', '<u4'), ('colour', '<u2'))
RUN = _record(8, ('start', '<u4'), ('length', '<u2'))
VIS_GROUP = _record(12, ('indices', '<u4'), ('triangles', '<u4'), ('node', '<u2'), ('prototype', '<u2'))
VIS_NODE = _record(24, ('sphere', '<f4', 4), ('child', '<u2'), ('id', '<u2'), ('children', 'u1'), ('flags', 'u1'))
WIND_GROUP = _record(12, ('indices', '<u4'), ('instance', '<u4'), ('node', '<u4'))
WIND_INSTANCE = _record(70, ('matrix', '<f4', (4, 4)), ('wind', '<u2'), ('stiffness', '<f4'))
HFRAG_VERTEX = _record(16, ('height', '<f4'), ('index', '<u4'), ('colour', '<u2'), ('uv', 'u1', 2))
HFRAG_CORNER = _record(168, ('sphere', '<f4', 4), ('lengths', '<u4', 17), ('starts', '<u4', 17), ('node', '<u4'), ('first', '<u4'),
                       ('count', '<u4'), ('triangles', '<u4'))
COLLISION_VERTEX = _record(32, ('position', '<f4', 3), ('flags', '<u4'), ('normal', '<i2', 3), ('pad', '<u2'), ('pat', '<u4'))
MERC_VERTEX = _record(64, ('position', '<f4', 3), ('pad0', '<f4'), ('normal', '<f4', 3), ('pad1', '<f4'), ('weights', '<f4', 3),
                      ('pad2', '<f4'), ('uv', '<f4', 2), ('rgba', 'u1', 4), ('matrices', 'u1', 3))   # matrix n is joint n - 1; 0 with no weight


class UnsupportedVersion(ValueError):
    """An FR3 of an OpenGOAL release this reader was not checked with."""

    def __init__(self, version):
        self.version = version
        super().__init__(f'this level file has FR3 version {version}; supported: {", ".join(map(str, VERSIONS))} (OpenGOAL v0.4.3)')


# -- triangles --------------------------------------------------------------------------------------------

def triangles(indices, strips=True):
    """The (n, 3) triangles of an index stream, all of a strip facing one way, and the place in the stream of each one's last index.

    ``RESTART`` ends a strip, or an unfinished triangle of a list. Triangles without area stay in: the draws' counts include them.
    """
    indices = np.asarray(indices, np.uint32)
    if not len(indices):
        return np.zeros((0, 3), np.uint32), np.zeros(0, np.int64)
    at = np.arange(len(indices))
    place = at - np.maximum.accumulate(np.where(indices == RESTART, at + 1, 0))   # in the strip; -1 for the restart itself
    last = np.flatnonzero(place >= 2 if strips else (place >= 0) & (place % 3 == 2))
    out = np.stack([indices[last - 2], indices[last - 1], indices[last]], axis=1)
    if strips:
        odd = (place[last] & 1).astype(bool)
        out[odd] = out[odd][:, [1, 0, 2]]
    return out, last


def _group_of(places, lengths):
    """The number of the group each place in a stream lies in, for groups of ``lengths`` one after another."""
    return np.searchsorted(np.cumsum(lengths, dtype=np.int64), places, side='right')


def _ranges(start, length):
    """The numbers start[i] .. start[i] + length[i] - 1 of every i, one after another."""
    start, length = np.asarray(start, np.int64), np.asarray(length, np.int64)
    return np.arange(length.sum()) + np.repeat(start - (np.cumsum(length) - length), length)


# -- what a file holds ------------------------------------------------------------------------------------

@dataclass
class Texture:
    name: str
    page: str
    id: int              # page << 16 | number in the page
    pixels: np.ndarray   # (height, width, 4) RGBA; alpha as on the PS2, 128 is opaque
    pool: bool           # also reachable by its id (sky, effects, HUD)


@dataclass
class IndexTexture:
    """A paletted texture; Jak 2 and later."""
    name: str
    page: str
    id: int
    pixels: np.ndarray   # (height, width)
    palette: np.ndarray  # (256, 4)
    levels: list


@dataclass
class Vertices:
    """Unpacked vertices of a tree. ``colour`` counts in the tree's palettes."""
    position: np.ndarray            # (n, 3) float32, game units
    uv: np.ndarray                  # (n, 2) float32
    colour: np.ndarray
    rgba: np.ndarray | None = None      # tie: the tint of the environment map. Shrub: the base colour, RGB only
    normal: np.ndarray | None = None    # tie: (n, 3) float32, not of unit length; 0 where the file has none


@dataclass
class StripDraw:
    mode: int            # draw_mode.decode
    texture: int         # below 0: slot -(texture + 1) of the animated textures
    runs: np.ndarray     # RUN: strips of consecutive vertices
    plain: np.ndarray    # and further indices, which hold their own restarts
    groups: np.ndarray   # VIS_GROUP
    triangle_count: int


@dataclass
class WindDraw:
    """Pieces that sway: strips of unplaced vertices, one stretch of the stream per instance."""
    mode: int
    texture: int
    indices: np.ndarray
    groups: np.ndarray   # WIND_GROUP
    triangle_count: int

    def triangles(self):
        """((n, 3) triangles, the number of each one's WIND_INSTANCE)."""
        out, last = triangles(self.indices)
        group = _group_of(last, self.groups['indices'])
        if len(group) and group.max() >= len(self.groups):
            raise ValueError('a wind draw has indices outside its groups')
        return out, self.groups['instance'][group]


@dataclass
class Bvh:
    first_leaf: int
    last_leaf: int
    first_root: int
    roots: int
    only_children: bool
    nodes: np.ndarray    # VIS_NODE


@dataclass
class _StripTree:
    draws: list
    colours: np.ndarray  # (PALETTES, colours, 4); 128 in the file is full colour
    bvh: Bvh
    strips: bool

    def indices(self, draw):
        """The index stream of a draw as the game's renderer builds it, a restart behind every run."""
        restart = self.strips or isinstance(self, TieTree)
        length = draw.runs['length'].astype(np.int64) + restart
        out = _ranges(draw.runs['start'], length).astype(np.uint32)
        if restart:
            out[np.cumsum(length) - 1] = RESTART
        return np.concatenate([out, draw.plain])

    def triangles(self, draw):
        """((n, 3) triangles, the number of each one's VIS_GROUP in the draw)."""
        out, last = triangles(self.indices(draw), self.strips)
        group = _group_of(last, draw.groups['indices'])
        if len(group) and group.max() >= len(draw.groups):
            raise ValueError('a draw has indices outside its visibility groups')
        return out, group


@dataclass
class TfragTree(_StripTree):
    """Terrain of one kind (``TFRAG_KINDS``)."""
    kind: str
    packed: np.ndarray   # TFRAG_VERTEX
    clusters: np.ndarray

    def vertices(self):
        packed = self.packed
        if len(packed) and packed['cluster'].max() >= len(self.clusters):
            raise ValueError('a terrain vertex names a cluster that is not there')
        origin = _CLUSTER * self.clusters[packed['cluster']].astype(np.float32) - _ORIGIN
        position = origin + packed['offset'].astype(np.float32) * (_CLUSTER / np.float32(65535))
        return Vertices(position, packed['uv'].astype(np.float32) / np.float32(1024), packed['colour'])


@dataclass
class TieTree(_StripTree):
    """Instanced pieces, already placed, except those that sway."""
    categories: tuple    # draws[categories[i]:categories[i + 1]] are of TIE_CATEGORIES[i]
    wind_draws: list
    wind_instances: np.ndarray   # WIND_INSTANCE
    vertex_colours: np.ndarray
    matrices: np.ndarray
    vertex_groups: np.ndarray    # TIE_GROUP
    packed: np.ndarray           # TIE_VERTEX
    toggles: bool                # Jak 2 and later hide pieces by name
    names: list                  # of the prototypes; empty in some games

    def category(self, name):
        at = TIE_CATEGORIES.index(name)
        return self.draws[self.categories[at]:self.categories[at + 1]]

    def vertices(self):
        """The vertices of all draws. Those of ``wind_draws`` still need the matrix of their instance."""
        source, group = _instanced(self.vertex_groups, self.packed, self.matrices, allow_unplaced=True)
        if len(source) != len(self.vertex_colours):
            raise ValueError(f'{len(source)} instanced vertices but {len(self.vertex_colours)} colours')
        packed, matrix = self.packed[source], self.vertex_groups['matrix'][group]
        placed = matrix >= 0
        position, normal = packed['position'].copy(), packed['normal'].astype(np.float32) * 2
        lit = placed & (self.vertex_groups['normals'][group] != 0)
        if placed.any():
            position[placed] = _place(position[placed], self.matrices, matrix[placed])
            normal[placed] = 0
        if lit.any():
            used, which = np.unique(matrix[lit], return_inverse=True)
            axes, local = _normal_axes(self.matrices[used]), packed['normal'][lit].astype(np.float32)
            normal[lit] = 4 * sum(axes[which, i] * local[:, i:i + 1] for i in range(3))
        # The renderer stores 10-bit integers, which OpenGL reads as -1 to 1.
        normal = np.clip(np.trunc(normal), -511, 511) / np.float32(511)
        return Vertices(position, packed['uv'], self.vertex_colours, packed['rgba'], normal)


@dataclass
class ShrubDraw:
    mode: int
    texture: int
    first: int
    count: int
    triangle_count: int
    prototype: int


@dataclass
class ShrubTree:
    """Foliage."""
    draws: list
    colours: np.ndarray
    indices: np.ndarray
    matrices: np.ndarray
    vertex_groups: np.ndarray   # SHRUB_GROUP: one instance of one piece
    packed: np.ndarray          # SHRUB_VERTEX
    vertex_count: int
    toggles: bool
    names: list

    def triangles(self, draw):
        return triangles(_stretch(self.indices, draw.first, draw.count))[0]

    def vertices(self):
        source, group = _instanced(self.vertex_groups, self.packed, self.matrices)
        if len(source) != self.vertex_count:
            raise ValueError(f'{len(source)} foliage vertices, not the {self.vertex_count} the file names')
        packed = self.packed[source]
        position = _place(packed['position'], self.matrices, self.vertex_groups['matrix'][group])
        return Vertices(position, packed['uv'] / np.float32(4096), self.vertex_groups['colour'][group], packed['rgb'])


@dataclass
class Hfrag:
    """Height-field terrain, Jak 3; not unpacked yet."""
    vertices: np.ndarray
    indices: np.ndarray
    corners: np.ndarray
    buckets: np.ndarray
    colours: np.ndarray
    textures: tuple
    mode: int
    occlusion: int


@dataclass
class MercDraw:
    mode: int
    texture: int
    eye: int             # slot << 1 | right; NO_EYE for other surfaces
    first: int
    count: int
    triangle_count: int
    strips: bool


@dataclass
class MercEffect:
    """A part of a character: its draws, and the same surface split in what blend shapes or code change (``moving``, over its own
    ``vertices``) and the rest (``fixed``). The triangle counts of both halves are those of the whole draw."""
    draws: list
    moving: list
    fixed: list
    vertices: np.ndarray           # MERC_VERTEX
    vertex_addresses: np.ndarray
    fragments: np.ndarray
    vertex_end: int
    shape_vectors: np.ndarray      # (n, 8) position, pad, normal, pad: for every vertex its base, then one per target
    shape_targets: np.ndarray      # for every vertex its targets' numbers, 0xFFFFFFFF, and the vertex
    envmap_mode: int
    envmap_texture: int
    envmap: bool
    has_moving: bool


@dataclass
class MercModel:
    name: str
    effects: list
    max_draws: int
    max_bones: int
    st_vif_add: int
    xyz_scale: float
    st_magic: float


@dataclass
class Merc:
    """The characters and objects, which share their vertices and indices."""
    models: list
    indices: np.ndarray
    vertices: np.ndarray   # MERC_VERTEX

    def triangles(self, draw, vertices=None):
        """The triangles of a draw, each strip turned to face the way its vertices' normals point. A ``moving`` draw needs its
        effect's ``vertices``."""
        vertices = self.vertices if vertices is None else vertices
        stream = _stretch(self.indices, draw.first, draw.count)
        out, last = triangles(stream, draw.strips)
        if not draw.strips or not len(out):
            return out
        if out.max() >= len(vertices):
            raise ValueError('a character draw names a vertex that is not there')
        a, b, c = (vertices['position'][out[:, i]] for i in range(3))
        face, normal = np.cross(b - a, c - a), vertices['normal'][out].sum(axis=1)
        size = np.linalg.norm(face, axis=1) * np.linalg.norm(normal, axis=1)
        facing = np.divide((face * normal).sum(axis=1), size, out=np.zeros(len(out), np.float64), where=size > 0)
        strip = np.cumsum(stream == RESTART)[last]
        turned = np.bincount(strip, facing)[strip] < 0
        out[turned] = out[turned][:, [1, 0, 2]]
        return out


@dataclass
class Level:
    version: int
    name: str
    textures: list = field(repr=False)
    index_textures: list = field(repr=False)
    tfrag: list = field(repr=False)     # TfragTrees by level of detail, 0 the finest
    tie: list = field(repr=False)
    shrub: list = field(repr=False)
    hfrag: Hfrag = field(repr=False)
    collision: np.ndarray = field(repr=False)   # COLLISION_VERTEX, three to a triangle; ``pat`` packs the surface type
    merc: Merc = field(repr=False)


def _stretch(indices, first, count):
    if first + count > len(indices):
        raise ValueError('a draw reaches past the end of its indices')
    return indices[first:first + count]


def _instanced(groups, vertices, matrices, allow_unplaced=False):
    """(packed vertex, group) of every unpacked vertex."""
    start, end, matrix = groups['start'].astype(np.int64), groups['end'].astype(np.int64), groups['matrix']
    if len(groups) and ((end < start).any() or end.max() > len(vertices) or matrix.max() >= len(matrices)
                        or matrix.min() < (-1 if allow_unplaced else 0)):
        raise ValueError('an instance names vertices or a matrix that are not there')
    return _ranges(start, end - start), np.repeat(np.arange(len(groups)), end - start)


def _place(position, matrices, which):
    m = matrices[which][:, :, :3]
    return m[:, 3] + position[:, 0:1] * m[:, 0] + position[:, 1:2] * m[:, 1] + position[:, 2:3] * m[:, 2]


def _normal_axes(matrices):
    """What the game turns normals with (``tie_normal_transform_v2``): the first row, and two made square to it from the second."""
    def unit(v):
        return v / np.linalg.norm(v, axis=1, keepdims=True)
    x, y = unit(matrices[:, 0, :3]), matrices[:, 1, :3]
    y = unit(np.cross(x, np.cross(y, x)))
    return np.stack([x, y, np.cross(x, y)], axis=1)


# -- the file ---------------------------------------------------------------------------------------------

class _Reader:
    def __init__(self, data):
        self.data, self.at = data, 0

    def _take(self, size):
        at = self.at
        if size > len(self.data) - at:
            raise ValueError(f'the level file ends early: {size} bytes wanted at {at} of {len(self.data)}')
        self.at = at + size
        return at

    def values(self, form):
        form = '<' + form
        return struct.unpack_from(form, self.data, self._take(struct.calcsize(form)))

    def value(self, form):
        return self.values(form)[0]

    def array(self, dtype, count=None):
        """``count`` records, or as many as the u64 in front says."""
        dtype = np.dtype(dtype)
        count = self.value('Q') if count is None else count
        shape = (count, *dtype.shape)
        at = self._take(count * dtype.itemsize)
        return np.frombuffer(self.data, dtype.base, int(np.prod(shape)), at).reshape(shape)

    def text(self):
        size = self.value('Q')
        at = self._take(size)
        return bytes(self.data[at:at + size]).decode('utf-8', 'replace')

    def many(self, read):
        return [read(self) for _ in range(self.value('Q'))]


def _texture(r):
    width, height, number = r.values('HHI')
    pixels = r.array(('u1', (4,)))
    if len(pixels) < width * height:
        raise ValueError(f'a {width}x{height} texture has only {len(pixels)} pixels')
    name, page, pool = r.text(), r.text(), r.value('?')
    return Texture(name, page, number, pixels[:width * height].reshape(height, width, 4), pool)


def _index_texture(r):
    width, height, number = r.values('HHI')
    pixels = r.array('u1')
    if len(pixels) < width * height:
        raise ValueError(f'a {width}x{height} paletted texture has only {len(pixels)} pixels')
    palette = r.array(('u1', (4,)), 256)
    name, page = r.text(), r.text()
    return IndexTexture(name, page, number, pixels[:width * height].reshape(height, width), palette, r.many(_Reader.text))


def _colours(r):
    """Stored in blocks of four colours, each by palette, then colour, then channel."""
    data, count = r.array('u1'), r.value('I')
    if len(data) % 128 or count > len(data) // 32:
        raise ValueError(f'{count} time-of-day colours in {len(data)} bytes')
    return data.reshape(-1, PALETTES, 4, 4).transpose(1, 0, 2, 3).reshape(PALETTES, -1, 4)[:, :count]


def _bvh(r):
    return Bvh(*r.values('4H?'), r.array(VIS_NODE))


def _strip_draw(r):
    mode, texture = r.values('Ii')
    return StripDraw(mode, texture, r.array(RUN), r.array('<u4'), r.array(VIS_GROUP), r.value('I'))


def _wind_draw(r):
    mode, texture = r.values('Ii')
    return WindDraw(mode, texture, r.array('<u4'), r.array(WIND_GROUP), r.value('I'))


def _tfrag(r):
    kind = r.value('I')
    if kind >= len(TFRAG_KINDS):
        raise ValueError(f'unknown terrain kind {kind}')
    draws, packed, clusters = r.many(_strip_draw), r.array(TFRAG_VERTEX), r.array(('<u2', (3,)))
    return TfragTree(draws=draws, packed=packed, clusters=clusters, colours=_colours(r), bvh=_bvh(r), strips=r.value('?'),
                     kind=TFRAG_KINDS[kind])


def _tie(r):
    draws, categories = r.many(_strip_draw), r.values(f'{len(TIE_CATEGORIES) + 1}I')
    if list(categories) != sorted(categories) or categories[-1] > len(draws):
        raise ValueError(f'the categories {categories} do not fit {len(draws)} draws')
    return TieTree(draws=draws, categories=categories, wind_draws=r.many(_wind_draw), wind_instances=r.array(WIND_INSTANCE),
                   vertex_colours=r.array('<u2'), matrices=r.array(MATRIX), vertex_groups=r.array(TIE_GROUP),
                   packed=r.array(TIE_VERTEX), colours=_colours(r), bvh=_bvh(r), strips=r.value('?'), toggles=r.value('?'),
                   names=r.many(_Reader.text))


def _shrub_draw(r):
    mode, texture, count, first, indices, prototype = r.values('5IH')
    return ShrubDraw(mode, texture, first, indices, count, prototype)


def _shrub(r):
    return ShrubTree(colours=_colours(r), indices=r.array('<u4'), matrices=r.array(MATRIX), vertex_groups=r.array(SHRUB_GROUP),
                     packed=r.array(SHRUB_VERTEX), vertex_count=r.value('I'), draws=r.many(_shrub_draw), toggles=r.value('?'),
                     names=r.many(_Reader.text))


def _hfrag(r):
    return Hfrag(r.array(HFRAG_VERTEX), r.array('<u4'), r.array(HFRAG_CORNER), r.array(('<u2', (16,))), _colours(r), r.values('4i'),
                 *r.values('2I'))


def _merc_draw(r):
    mode, texture, eye, first, count, number, no_strip = r.values('IiBIII?')
    return MercDraw(mode, texture, eye, first, count, number, not no_strip)


def _merc_effect(r):
    draws, moving, fixed = r.many(_merc_draw), r.many(_merc_draw), r.many(_merc_draw)
    return MercEffect(draws, moving, fixed, r.array(MERC_VERTEX), r.array('<u2'), r.array('u1'), r.value('I'),
                      r.array(('<f4', (8,))), r.array('<u4'), *r.values('II??'))


def _merc_model(r):
    return MercModel(r.text(), r.many(_merc_effect), *r.values('IIIff'))


def _version(r):
    version = r.value('H')
    if version not in VERSIONS:
        raise UnsupportedVersion(version)
    return version


def parse(data) -> Level:
    """The level of an unpacked FR3; ValueError unless it is read to its last byte."""
    r = _Reader(data)
    version, name = _version(r), r.text()
    level = Level(version, name, r.many(_texture), r.many(_index_texture), [r.many(_tfrag) for _ in range(TFRAG_DETAILS)],
                  [r.many(_tie) for _ in range(TIE_DETAILS)], r.many(_shrub), _hfrag(r), r.array(COLLISION_VERTEX),
                  Merc(r.many(_merc_model), r.array('<u4'), r.array(MERC_VERTEX)))
    if r.value('H') != version:
        raise ValueError('the level file does not end with its version number')
    if r.at != len(data):
        raise ValueError(f'the level file goes on behind its contents ({r.at} of {len(data)} bytes read)')
    return level


def _zstd():
    """Python's own module (3.14 and later), or its backport, which has the same interface."""
    try:
        from compression import zstd
    except ImportError:
        try:
            from backports import zstd
        except ImportError:
            raise ImportError('Reading the Jak games needs Python 3.14 or later, or the package backports.zstd: '
                              'py -m pip install backports.zstd') from None
    return zstd


def decompress(blob) -> bytes:
    """The contents of an FR3 file."""
    zstd = _zstd()
    if len(blob) < 8:
        raise ValueError('not an FR3 file: too short')
    size = struct.unpack_from('<Q', blob)[0]
    try:
        data = zstd.ZstdDecompressor().decompress(memoryview(blob)[8:], max_length=min(size + 1, 1 << 31))
    except zstd.ZstdError as error:
        raise ValueError(f'not an FR3 file: {error}') from None
    if len(data) != size:
        raise ValueError(f'the FR3 file is damaged: {len(data)} bytes unpacked, {size} expected')
    return data


def load(path) -> Level:
    try:
        return parse(decompress(Path(path).read_bytes()))
    except UnsupportedVersion:
        raise
    except ValueError as error:
        raise ValueError(f'{Path(path).name}: {error}') from None
