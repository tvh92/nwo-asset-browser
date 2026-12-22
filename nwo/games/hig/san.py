"""The scenes of Secret Agent Clank on PS2 (``*.san.cooked``): textures, materials, models, skeletons and placements.

The PS2 game was made with another engine than the PSP one. The layout was read from the loader functions its level modules name
(``BIN/LEVEL13.REL``): each ``Load...IFFCB`` hands the name of every field to ``IFF::CReader::Read``. A file is a tree of chunks
(four letters, then a size that counts itself) and ends in one block (``TBLK``) of texels and VIF packets, which the chunks point
into. Names are hashed by ``ApeHash::GenerateHash32``. Models are Y-up, in metres.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import struct

import numpy as np

HEAD, NAME = 8, 32
WHOLE, PACKETS, TEXELS = 0, 1, 2                # the blocks ``COOK`` lists
PSMT8, PSMT4 = 0x13, 0x14
OPAQUE, BLEND, ALPHA, ADD, SUBTRACT = range(5)  # material blend modes (``AglRenderStateBase::SetBlendMode``)
# GS ALPHA, from ``AglMaterialBase::SetPass2BlendMode``: ALPHA 0x44, ADD 0x48 (Cd + Cs x As), SUBTRACT 0x42 (Cd - Cs x As)
DEPTH_TEST, DEPTH_WRITE = 8, 0x10               # material flags
DRAWN = 0x8000                                  # ADC: the vertex ends no triangle
POSITION_BASE = 0x47400000                      # 49152.0: whose last bits count 256ths of a metre
SOLID = 127                                     # the palettes' full alpha
AMBIENT, DIRECTIONAL, POINT = 0, 1, 2           # light types


def name_hash(name):
    """``ApeHash::GenerateHash32``: of the name in capitals."""
    value = 0
    for byte in name.encode('latin-1'):
        value = (value * 31 + (byte - 32 if 97 <= byte <= 122 else byte)) & 0xFFFFFFFF
    return value


SHADERS = {name_hash(name): name for name in ('SAC_Prop', 'SAC_LitProp', 'SAC_FastProp', 'SAC_Skinned', 'SAC_Environment',
                                              'SAC_Panorama', 'Shadow', 'Static')}


def text(raw):
    return raw.split(b'\0')[0].decode('latin-1')


def chunks(data, at, end):
    """(tag, start, end) of each chunk between two offsets."""
    while at < end:
        if at + HEAD > end:
            raise ValueError(f'a chunk header at 0x{at:X} is cut short')
        size, = struct.unpack_from('<I', data, at + 4)
        if size < 4 or at + 4 + size > end:
            raise ValueError(f'the chunk at 0x{at:X} passes the end of its parent')
        yield bytes(data[at:at + 4]).decode('latin-1'), at + HEAD, at + 4 + size
        at += 4 + size


def only(data, at, end, tag):
    found = next(((a, b) for name, a, b in chunks(data, at, end) if name == tag), None)
    if found is None:
        raise ValueError(f'a {tag} chunk is missing')
    return found


# -- textures -----------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Picture:
    """An indexed picture; ``rgba`` has the methods of ``gim.Picture`` the hooks use."""
    name: str
    width: int
    height: int
    bits: int
    indices: bytes
    palette: bytes

    def rgba(self):
        """(height, width, 4) uint8, straight alpha."""
        raw = np.frombuffer(self.indices, np.uint8)
        index = raw if self.bits == 8 else np.stack([raw & 15, raw >> 4], axis=1).reshape(-1)
        palette = np.frombuffer(self.palette, np.uint8).reshape(-1, 4).astype(np.uint32)
        if self.bits == 8:   # stored as the GS holds a 16 by 16 palette: its second and third row of eight are swapped
            palette = palette.reshape(8, 4, 8, 4)[:, (0, 2, 1, 3)].reshape(-1, 4)
        palette[:, 3] = np.minimum(palette[:, 3], SOLID) * 255 // SOLID
        return palette.astype(np.uint8)[index].reshape(self.height, self.width, 4)


def _texture(data, at, end, texels):
    head, _ = only(data, at, end, 'TXRH')
    _version, number, width, height = struct.unpack_from('<BI2H', data, head)
    name = text(data[head + 12:head + 12 + NAME])
    head, stop = only(data, at, end, 'TPS2')
    if stop - head < 0x78:
        raise ValueError(f'the texture {name} has a short header')
    level, _size, _padded, _buffer, wide, high, _pages, _form = struct.unpack_from('<I5H2B', data, head + 0x20)
    palette, = struct.unpack_from('<I', data, head + 0x60)
    bits, form = data[head + 0x74], data[head + 0x75]
    if {8: PSMT8, 4: PSMT4}.get(bits) != form:
        raise ValueError(f'the texture {name} has format 0x{form:X} at {bits} bits')
    count, start, colours = width * height * bits // 8, texels + level, texels + palette
    if start + count > len(data) or colours + (4 << bits) > len(data):
        raise ValueError(f'the texture {name} passes the end of the file')
    return number, Picture(name, width, height, bits, data[start:start + count], data[colours:colours + (4 << bits)])


# -- materials -------------------------------------------------------------------------------------------------

LIT = 1   # material flag


@dataclass(frozen=True)
class Material:
    name: str
    number: int
    texture: int       # name hashes, 0 for none
    environment: int
    blend: int
    cull: int
    flags: int
    colour: tuple
    clamp: tuple
    shader: str
    scrolls: bool      # it has an animated channel


def _material(data, at, end):
    head, stop = only(data, at, end, 'MTLH')
    version, texture, environment, _normal, _specular, _decal, number = struct.unpack_from('<B6I', data, head)
    if version != 4 or stop - head < 0x54:
        raise ValueError(f'material version {version} is not supported')
    tail = head + 25 + NAME
    shader, = struct.unpack_from('<I', data, tail + 20)
    return Material(text(data[head + 25:tail]), number, texture, environment, *data[tail:tail + 3], tuple(data[tail + 3:tail + 7]),
                    tuple(data[tail + 15:tail + 17]), SHADERS.get(shader, f'0x{shader:08X}'),
                    any(name == 'MTLC' for name, _a, _b in chunks(data, at, end)))


# -- meshes ----------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class SubMesh:
    material: int
    group: int         # 0, or the number of a part the game shows and hides
    at: int            # its packets, and their length
    size: int
    palette: tuple     # bone numbers, or None


@dataclass(frozen=True)
class Mesh:
    centre: tuple
    radius: float
    parts: tuple


def _mesh(data, at, end, packets, limit):
    head, _ = only(data, at, end, 'MSHH')
    _version, x, y, z, radius, number = struct.unpack_from('<B4fI', data, head)
    parts = []
    for tag, a, b in chunks(data, at, end):
        if tag != 'SMSH':
            continue
        rows = {name: (c, d) for name, c, d in chunks(data, a, b)}
        version, _count, _indices, _strip, material, _layout, scale, group, start, size = struct.unpack_from('<B2HB2IfB2I', data, rows['MHDR'][0])
        if version != 3 or scale != 1:
            raise ValueError(f'submesh version {version}, scale {scale} is not supported')
        if start + size > limit:
            raise ValueError('a submesh passes the end of the packets')
        palette = None
        if 'MPAL' in rows:
            c, d = rows['MPAL']
            palette = struct.unpack_from(f'<{(d - c) // 2}H', data, c)
        parts.append(SubMesh(material, group, packets + start, size, palette))
    return number, Mesh((x, y, z), radius, tuple(parts))


UNPACKED = {0x65: ('<i2', 2), 0x68: ('<f4', 3), 0x69: ('<i2', 3), 0x6C: ('<f4', 4), 0x6D: ('<i2', 4), 0x6E: ('u1', 4), 0x6F: ('<u2', 1),
            0x79: ('<u2', 3), 0x7A: ('u1', 3)}
_CODES = (0, 1, 5, 0x11, 0x13, 0x14, 0x17)   # NOP, STCYCL, STMOD, the flushes and MSCNT
_STMASK, _STROW, _STCOL = 0x20, 0x30, 0x31


def batches(data, at, size):
    """[{address: (operation, values)}] of a submesh's VIF packets, each a triangle strip. A masked unpack is given with its row
    added, as integers."""
    end, found, row = at + size, [], None
    while at + 4 <= end:
        code, = struct.unpack_from('<I', data, at)
        at, operation = at + 4, code >> 24 & 0x7F
        if operation < 0x60:
            if operation == _STMASK:
                at += 4
            elif operation in (_STROW, _STCOL):
                row, at = np.frombuffer(data, '<u4', 3, at).astype(np.int64), at + 16
            elif operation not in _CODES:
                raise ValueError(f'VIF command 0x{operation:02X} is not expected in a mesh')
            continue
        if operation not in UNPACKED:
            raise ValueError(f'VIF unpack 0x{operation:02X} is not supported')
        form, width = UNPACKED[operation]
        values = np.frombuffer(data, form, (code >> 16 & 0xFF) * width, at).reshape(-1, width)
        at += -(-values.nbytes // 4) * 4
        if code & 0x3FF == 0:
            found.append({})
        if not found or at > end:
            raise ValueError('a mesh packet is cut short')
        if operation & 0x10:
            if row is None:
                raise ValueError('a masked unpack has no row')
            values = values + row
        found[-1][code & 0x3FF] = (operation, values)
    return found


def _colours(operation, values):
    if operation == 0x6E:
        return np.minimum(values / 128.0, [2.0, 2.0, 2.0, 1.0])
    word = values[:, 0].astype(np.uint32)   # 5551; the GS widens five bits by three zeroes
    parts = [(word >> shift & 31) * 8 / 128.0 for shift in (0, 5, 10)]
    return np.stack([*parts, (word >> 15) * 1.0], axis=1)


def decode(data, part):
    """dict(positions, normals or None, uvs, colours or None, joints, weights, faces) of a submesh: (V, 3) arrays, faces with the
    strips' winding. Joints are bone numbers; weights are in 256ths, as ``ps2.mesh.assemble`` takes them."""
    rows, faces, count = [], [], 0
    for batch in batches(data, part.at, part.size):
        if not {0, 2, 4} <= set(batch) or set(batch) - {0, 2, 3, 4}:
            raise ValueError('a mesh packet has an unknown layout')
        second, uvs = batch[2]
        operation, placed = batch[4]
        positions = placed.astype(np.float64) if operation == 0x68 else (placed - POSITION_BASE) / 256.0
        n = len(positions)
        third, extra = batch.get(3, (None, None))
        normals = colours = joints = weights = None
        if part.palette is not None:
            if second != 0x69 or third != 0x6D:
                raise ValueError('a skinned packet has an unknown layout')
            joints, weights = _bound(uvs[:, 2], extra[:, 3], part.palette)
            normals, hidden, v = extra[:, :3] / 32767.0, extra[:, 3] < 0, uvs[:, 1]
        elif second == 0x6D:
            hidden, v = uvs[:, 3] < 0, uvs[:, 1]
        else:
            hidden, v = uvs[:, 1] & 1 == 0, uvs[:, 1] & ~1
            if third == 0x69:
                normals = extra / 32767.0
            elif third in (0x6E, 0x6F):
                colours = _colours(third, extra)
            else:
                raise ValueError('a mesh packet has no normals or colours')
        if not len(uvs) == n or extra is not None and len(extra) != n:
            raise ValueError('a mesh packet has rows missing')
        i = np.arange(max(n - 2, 0))
        tris = np.stack([i, i + 1, i + 2], axis=1)
        tris[1::2, :2] = tris[1::2, 1::-1]
        faces.append(tris[~hidden[2:]] + count)
        rows.append((positions, normals, np.stack([uvs[:, 0], v], axis=1) / 4096.0, colours, joints, weights))
        count += n
    if not rows:
        raise ValueError('a submesh has no packets')
    joined = [np.concatenate([r[i] for r in rows]) if all(r[i] is not None for r in rows) else None for i in range(6)]
    return dict(zip(('positions', 'normals', 'uvs', 'colours', 'joints', 'weights'), joined), faces=np.concatenate(faces))


def _bound(first, second, palette):
    """Two bones a vertex: a weight in 127ths above four times a place in the palette; the other bone has the rest. The sign of the
    second word is the draw flag."""
    first, second = first.astype(np.int64) & 0xFFFF, second.astype(np.int64) & 0x7FFF
    places = np.stack([(first & 0xFF) >> 2, (second & 0xFF) >> 2], axis=1)
    share = np.minimum(first >> 8, 127) / 127.0
    weights = np.zeros((len(first), 8))
    weights[:, 0], weights[:, 1] = share * 256, (1 - share) * 256
    table = np.array(palette)
    if places.max(initial=0) >= len(table):
        raise ValueError('a vertex names a bone outside its palette')
    joints = np.zeros((len(first), 8), np.int64)
    joints[:, :2] = np.where(weights[:, :2] > 0, table[places], 0)
    if (joints == 0xFFFF).any():
        raise ValueError('a vertex names an empty place of its palette')
    return joints, weights


# -- models ------------------------------------------------------------------------------------------------------

def _basis(values):
    """A (4, 4) matrix for row vectors from a stored x axis, z axis and position."""
    out = np.eye(4)
    x, z = np.array(values[:3], np.float64), np.array(values[3:6], np.float64)
    out[0, :3], out[1, :3], out[2, :3], out[3, :3] = x, np.cross(z, x), z, values[6:9]
    return out


@dataclass(frozen=True)
class Bone:
    name: str
    number: int
    parent: int        # its place in the list, -1 for none
    matrix: np.ndarray  # its bind for row vectors, in the model's space


@dataclass(frozen=True)
class Model:
    name: str
    number: int
    clips: int         # the name hash of its animation library
    low: tuple
    high: tuple
    levels: tuple      # (mesh hash, switch distance), the finest first
    bones: tuple


BONE = 44 + NAME


def _bones(data, at, end):
    head, _ = only(data, at, end, 'SKHD')
    _version, count = struct.unpack_from('<BI', data, head)
    head, stop = only(data, at, end, 'BONS')
    if stop - head != BONE * count:
        raise ValueError('a skeleton is cut short')
    bones, places = [], {}
    for i in range(count):
        number, above, *basis = struct.unpack_from('<2I9f', data, head + BONE * i)
        if above and above not in places:
            raise ValueError(f'bone {i} names a parent that is not before it')
        bones.append(Bone(text(data[head + BONE * i + 44:head + BONE * (i + 1)]), number, places[above] if above else -1, _basis(basis)))
        places.setdefault(number, i)
    return tuple(bones)


def _model(data, at, end):
    head, _ = only(data, at, end, 'GEOH')
    version, *box = struct.unpack_from('<B6f', data, head)
    if version != 4:
        raise ValueError(f'model version {version} is not supported')
    number, clips = struct.unpack_from('<2I', data, head + 25)
    levels, bones = [], ()
    for tag, a, b in chunks(data, at, end):
        if tag == 'GLOD':
            levels.append(struct.unpack_from('<If', data, a + 1))
        elif tag == 'SKEL':
            bones = _bones(data, a, b)
    return Model(text(data[head + 37:head + 37 + NAME]), number, clips, tuple(box[:3]), tuple(box[3:]), tuple(levels), bones)


# -- placements -----------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Instance:
    """A placed model or light; ``matrix`` is for row vectors, in the level's space."""
    name: str
    number: int
    definition: int    # the name hash of what it shows
    flags: int
    region: int        # the visibility region it belongs to
    group: int         # its light group
    order: int
    matrix: np.ndarray
    parent: int


@dataclass(frozen=True)
class Light:
    kind: int
    group: int
    colour: tuple
    intensity: float
    attenuation: tuple
    number: int
    name: str
    radius: float


def _instances(data, at, end, tag, header, parent=0, above=None):
    head, _ = only(data, at, end, header)
    values = struct.unpack_from('<12f3I', data, head + 2)
    name = text(data[head + 62:head + 62 + NAME])
    definition, _up, _part, region, group, order, _fog = struct.unpack_from('<5IbB', data, head + 62 + NAME)
    matrix = np.diag([*values[9:12], 1.0]) @ _basis(values[:9])
    if above is not None:
        matrix = matrix @ above
    found = [Instance(name, values[13], definition, values[12], region, group, order, matrix, parent)]
    for below, a, b in chunks(data, at, end):
        if below == tag:
            found += _instances(data, a, b, tag, header, values[13], matrix)
    return found


def _light(data, at, end):
    head, _ = only(data, at, end, 'LITH')
    version, kind = data[head], data[head + 1]
    if version != 1:
        raise ValueError(f'light version {version} is not supported')
    group, *colour = struct.unpack_from('<I4B', data, head + 2)
    intensity, *attenuation = struct.unpack_from('<4f', data, head + 10)
    number, = struct.unpack_from('<I', data, head + 26)
    radius, = struct.unpack_from('<f', data, head + 34 + NAME)
    return Light(kind, group, tuple(colour), intensity, tuple(attenuation), number, text(data[head + 34:head + 34 + NAME]), radius)


# -- a file -----------------------------------------------------------------------------------------------------------

@dataclass
class Scene:
    data: bytes
    pictures: dict = field(default_factory=dict)    # name hash: Picture, and so on
    materials: dict = field(default_factory=dict)
    meshes: dict = field(default_factory=dict)
    models: list = field(default_factory=list)
    instances: list = field(default_factory=list)
    lights: list = field(default_factory=list)
    light_places: list = field(default_factory=list)
    libraries: list = field(default_factory=list)   # (hash, [(tag, start, end)]) of the animation chunks
    errors: list = field(default_factory=list)


def is_scene(data):
    return data[:4] == b'FORM' and data[8:12] == b'PLAT'


def read(data):
    """The ``Scene`` of a cooked file. A chunk that does not decode is left out and named in ``errors``."""
    if not is_scene(data) or struct.unpack_from('<I', data, 4)[0] + 4 != len(data):
        raise ValueError('not a cooked scene')
    scene, rows = Scene(data), list(chunks(data, HEAD, len(data)))
    block = next(((a, b) for tag, a, b in rows if tag == 'TBLK'), None)
    head = next((a for tag, a, _b in rows if tag == 'COOK'), None)
    if block is None or head is None:
        raise ValueError('the scene has no data block')
    words = struct.unpack_from('<10I', data, head)
    if words[:3] != (3, WHOLE, 0) or words[4] != TEXELS or words[7] != PACKETS or words[3] != block[1] - block[0]:
        raise ValueError('the scene\'s data block is laid out in another way')
    texels, packets, limit = block[0] + words[5], block[0] + words[8], words[9]
    for tag, a, b in rows:
        try:
            if tag == 'TEXR':
                number, picture = _texture(data, a, b, texels)
                scene.pictures[number] = picture
            elif tag == 'MATL':
                material = _material(data, a, b)
                scene.materials[material.number] = material
            elif tag == 'MESH':
                number, mesh = _mesh(data, a, b, packets, limit)
                scene.meshes[number] = mesh
            elif tag == 'GEOB':
                scene.models.append(_model(data, a, b))
            elif tag == 'GINS':
                scene.instances += _instances(data, a, b, tag, 'GINH')
            elif tag == 'LITB':
                scene.lights.append(_light(data, a, b))
            elif tag == 'LINS':
                scene.light_places += _instances(data, a, b, tag, 'LINH')
            elif tag == 'ALIB':
                scene.libraries.append((struct.unpack_from('<I', data, a + 1)[0], []))
            elif tag in ('ANIM', 'ANIB') and scene.libraries:
                scene.libraries[-1][1].append((tag, a, b))
        except (ValueError, struct.error, KeyError, IndexError) as error:
            scene.errors.append(f'{tag} at 0x{a:X}: {error}')
    return scene
