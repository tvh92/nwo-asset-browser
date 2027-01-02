"""Moby classes of the PS2 games: packets, skinning and the skeleton.

Written from Wrench (https://github.com/chaoticgd/wrench, GPL-3.0-or-later, by chaoticgd and contributors):
``src/engine/moby_low.h/.cpp``, ``moby_packet.h/.cpp``, ``moby_vertex.h/.cpp`` and ``moby_skinning.cpp``. The normals' axes,
the metal vertices and the bangle table follow OpenRAC's notes (https://github.com/OpenRAC/OpenRAC, ``extractor/moby_class.py``
and ``docs/engine/formats/MOBY.md``, MIT, Copyright (c) 2026 Krystof "Lynder063" Malinda), which credit ReRAC (ISC).

A class starts with a 0x48-byte header: the packet table, the packet counts (high detail, low detail, metal, first metal
packet), the joint count, the skeleton and the scale. A packet is a VIF list (texture coordinates, an index stream, GS
texture setups) and a vertex table. The 512-entry vertex cache, the VU0 matrix slots and the current texture carry over
between the packets of one list.
"""
from __future__ import annotations

import struct

import numpy as np

from nwo.games.ps2.mesh import AXES, GLASS, angle_normals, to_y_up

HEADER_SIZE = 0x48
UNITS = 1024.0   # packed units in a model unit, before the class scale
ST, INDICES, SETUPS = 0x75, 0x6E, 0x6C   # VIF UNPACK V2-16 (masked), V4-8, V4-32
_SIZES = {ST: 4, INDICES: 4, SETUPS: 16}
NO_STORE = 0xF4
NO_PARENT = 0x7F
SCRATCHPAD = 0x70000000
SPHERE = 0x30   # in the class header: the bounding sphere in packed units
GLOW, GLOW_COLOUR = 0x0A, 0x40   # and, in Ratchet & Clank, the first packet that glows and in which colour (0: none does)
GLOW_TAILS = ('rac2',)           # where each packet counts its last vertices as glowing ones instead (OpenRAC's ``moby_glow_tail``)


def header(data):
    if len(data) < HEADER_SIZE:
        raise ValueError('moby class shorter than its header')
    table = struct.unpack_from('<i', data)[0]
    skeleton, common = struct.unpack_from('<2i', data, 0x14)
    return dict(packet_table=table, high=data[4], low=data[5], metal=data[6], metal_first=data[7], joints=data[8],
                byte_b=data[0xB], sequences=data[0xC], skeleton=skeleton, common=common, bangles=data[0x2C] * 16,
                scale=struct.unpack_from('<f', data, 0x24)[0])


def listed_joint(data, index):
    """The joint that the games' code means by a number: the last of one of the class's lists of joints
    (Lombyte's mobys/attach_manipulator.c)."""
    table = struct.unpack_from('<i', data, 0x1C)[0]
    if table <= 0 or not 0 <= index < struct.unpack_from('<i', data, table)[0]:
        raise ValueError(f'the class has no list {index} of joints')
    at = struct.unpack_from('<i', data, table + 4 + 4 * index)[0]
    joint = data[at + data[at] + 4]
    if joint >= data[8]:
        raise ValueError(f'the list {index} of joints ends in joint {joint}')
    return joint


def is_packet_file(data):
    """True for a pack that holds packets only (Ratchet's armours): four counts, then the packet table at 0x10."""
    return len(data) > 16 and struct.unpack_from('<i', data, 4)[0] == 0x10


def _unpacks(data, at, size):
    end = at + size
    if at < 0 or end > len(data):
        raise ValueError('VIF list runs past the class')
    found = []
    while at < end:
        word = struct.unpack_from('<I', data, at)[0]
        at += 4
        command, count = word >> 24, (word >> 16) & 0xFF or 256
        if not command:
            continue
        if command not in _SIZES:
            raise ValueError(f'unexpected VIF command 0x{command:02X}')
        length = _SIZES[command] * count
        if at + length > end:
            raise ValueError('VIF unpack runs past its list')
        found.append((command, count, data[at:at + length]))
        at += length
    return found


class _List:
    """The state one packet list carries from packet to packet, and the vertices and faces read so far."""

    def __init__(self):
        self.cache, self.slots, self.texture = {}, {}, None
        self.positions, self.angles, self.uvs, self.skins, self.faces = [], [], [], [], {}
        self.glows, self.glow = [], None   # the runs of vertices that glow, and their colour

    def joint(self, address):
        skin = self.slots.get(address)
        if skin is None or len(skin) != 1:
            raise ValueError('a blended vertex reads a matrix slot that holds no single joint')
        return skin[0][0]

    def store(self, address, skin):
        if address != NO_STORE:
            self.slots[address] = skin

    def vertex_skin(self, kind, r):
        """The (joint, weight in 256ths) pairs of a two-joint (0), three-joint (1) or single-joint (2) vertex record."""
        if kind == 0:
            self.store(r[6], ((r[1] >> 1, 256),))
            skin = ((self.joint(r[2]), r[4]), (self.joint(r[3]), r[5]))
        elif kind == 1:
            skin = ((self.joint(r[2]), r[4]), (self.joint(r[3]), r[5]), (self.joint(r[1] & 0xFE), r[6]))
        else:
            self.store(r[3], ((r[1] >> 1, 256),))
            skin = self.slots.get(r[2])
            if skin is None:
                raise ValueError('a vertex reads a matrix slot nothing was stored in')
            return skin
        if sum(w for _j, w in skin) != 256:
            raise ValueError('blend weights do not add up to 256')
        self.store(r[7], skin)
        return skin

    def indices(self, stream, extra, textures, count):
        """Walk a packet's index stream. One-based indices; bit 7 set draws no triangle; 0 takes the next extra index and
        switches to the next setup's texture, or ends the packet when that index is 0. The last three only flush the VU."""
        base, pushes, setup = len(self.positions) - count, [], 0
        extras = iter(extra)
        for byte in stream[4:]:
            if not byte:
                byte = next(extras, None)
                if byte is None:
                    raise ValueError('index stream runs out of extra indices')
                if not byte:
                    break
                if setup >= len(textures):
                    raise ValueError('texture switch without a setup')
                self.texture, setup = textures[setup], setup + 1
                byte |= 0x80
            vertex = (byte & 0x7F) - 1
            if not 0 <= vertex < count:
                raise ValueError('index past the packet\'s vertices')
            pushes.append((base + vertex, not byte & 0x80, self.texture))
        else:
            raise ValueError('index stream does not end')
        pushes = pushes[:-3]
        for a, b, (c, drawn, texture) in zip(pushes, pushes[1:], pushes[2:]):
            if drawn:
                if texture is None or not GLASS <= texture < 16:
                    raise ValueError(f'unexpected texture slot {texture}')
                self.faces.setdefault(texture, []).append((a[0], b[0], c))

    def part(self, name, role, scale):
        joints, weights = np.zeros((len(self.skins), 3), np.int64), np.zeros((len(self.skins), 3), np.int64)
        for v, skin in enumerate(self.skins):
            for k, (joint, weight) in enumerate(skin):
                joints[v, k], weights[v, k] = joint, weight
        angles = np.array(self.angles, np.float64).reshape(-1, 2)
        glow = {}
        if self.glow is not None and self.glows:
            glows = np.zeros(len(angles), bool)
            for run in self.glows:
                glows[run] = True
            glow = dict(glow=(glows, self.glow))
        return dict(glow, name=name, role=role, positions=to_y_up(self.positions) * (scale / UNITS),
                    normals=to_y_up(angle_normals(angles[:, 0], angles[:, 1])),
                    uvs=np.array(self.uvs, np.float64).reshape(-1, 2) / 4096.0, joints=joints, weights=weights,
                    faces=self.faces)   # ``glow``: (which vertices are drawn in one colour without light, the colour), where some are


def _setups(commands, stream):
    """(extra indices, texture slots) of a packet's GS setups: 64-byte blocks whose TEX0 word is the class's texture slot;
    an extra index rides in byte 12 of each quadword in turn."""
    extra, textures = [stream[2]], []
    if commands:
        blocks = commands[0][2]
        for block in range(len(blocks) // 64):
            textures.append(struct.unpack_from('<i', blocks, block * 64 + 32)[0])
            extra.append(blocks[block * 16 + 12])
    return extra, textures


def _packet(data, at, state, compact):
    list_at, list_size, _tex, table, data_size, _p, _c, transfer = struct.unpack_from('<I2HI4B', data, at)
    commands = _unpacks(data, list_at, list_size * 16)
    if [c[0] for c in commands[:2]] != [ST, INDICES] or [c[0] for c in commands[2:]] not in ([], [SETUPS]):
        raise ValueError('unexpected VIF program')
    st, stream = commands[0][2], commands[1][2]
    transfers, two, three, single, copies, total, vertices_at, multipliers = struct.unpack_from(   # compact: the last counts glows
        '<8H' if compact else '<8I', data, table)
    stored = two + three + single
    if total != stored + copies or total != transfer:
        raise ValueError('packet vertex counts disagree')
    at = table + (0x10 if compact else 0x20)
    for i in range(transfers):
        state.slots[data[at + i * 2 + 1]] = ((data[at + i * 2], 256),)
    at = (at + transfers * 2 + 7) & ~7 if table % 8 == 0 else at + transfers * 2
    copied = struct.unpack_from(f'<{copies}H', data, at)
    start = table + vertices_at
    trailing = (data_size - vertices_at // 16 if compact else (multipliers - vertices_at) // 16) - stored
    if not 1 <= trailing <= 6 or start + (stored + trailing) * 16 > len(data):
        raise ValueError('unexpected number of trailing vertex records')
    # Each record holds the cache number of the vertex seven places earlier; the last ones are in the trailing records.
    ids = [struct.unpack_from('<H', data, start + i * 16)[0] & 0x1FF for i in range(7, stored + trailing)]
    ids += [h & 0x1FF for h in struct.unpack_from('<6H', data, start + (stored + trailing) * 16 - 12)]
    if len(ids) < stored:
        raise ValueError('packet lacks vertex cache numbers')
    rows = []
    for i in range(stored):
        record = data[start + i * 16:start + i * 16 + 16]
        skin = state.vertex_skin(0 if i < two else 1 if i < two + three else 2, record)
        rows.append((struct.unpack_from('<3h', record, 10), (record[8], record[9]), skin))
    for i, row in enumerate(rows):
        state.cache[ids[i]] = row
    for copy in copied:
        row = state.cache.get(copy >> 7)
        if row is None:
            raise ValueError('a copied vertex refers to an empty cache entry')
        rows.append(row)
    if len(st) < len(rows) * 4:
        raise ValueError('packet has fewer texture coordinates than vertices')
    state.uvs += struct.iter_unpack('<2h', st[:len(rows) * 4])
    for position, angles, skin in rows:
        state.positions.append(position)
        state.angles.append(angles)
        state.skins.append(skin)
    if compact and 0 < multipliers <= total:
        state.glows.append(slice(len(state.positions) - multipliers, len(state.positions)))
    extra, textures = _setups(commands[2:], stream)
    state.indices(stream, extra, textures, len(rows))


def _metal_packet(data, at, state):
    """A metal packet: no texture coordinates (the game makes a sphere map each frame) and plain skinned vertices."""
    list_at, list_size, _tex, table = struct.unpack_from('<I2HI', data, at)
    commands = _unpacks(data, list_at, list_size * 16)
    if [c[0] for c in commands] not in ([INDICES], [INDICES, SETUPS]):
        raise ValueError('unexpected VIF program in a metal packet')
    count = struct.unpack_from('<i', data, table)[0]
    if not 0 < count <= 256 or table + 16 + count * 16 > len(data):
        raise ValueError('unexpected metal vertex count')
    for i in range(count):
        r = data[table + 16 + i * 16:table + 32 + i * 16]
        n = r[11]
        skin = ((r[8], 256),) if n <= 1 else tuple(zip(r[8:8 + n], r[12:12 + n]))
        if n > 3 or sum(w for _j, w in skin) != 256:
            raise ValueError('unexpected metal vertex weights')
        state.positions.append(struct.unpack_from('<3h', r))
        state.angles.append((r[6], r[7]))
        state.uvs.append((0, 0))
        state.skins.append(skin)
    extra, textures = _setups(commands[1:], commands[0][2])
    state.indices(commands[0][2], extra, textures, count)


def bangles(data, head):
    """[(number, first packet, count, first low packet, count)] of the class's bangles: parts a moby shows or hides (the
    pieces of a broken crate, a weapon's upgrades)."""
    at = head['bangles']
    if not at or at + 4 + 60 > len(data):
        return []
    rows = [struct.unpack_from('<4B', data, at + 4 + i * 4) for i in range(15)]
    return [(i, *row) for i, row in enumerate(rows) if row[1]]


def parts(data, game, packet_file=None):
    """(parts, notes): the class's packet lists as ``mesh.assemble`` takes them. ``packet_file`` holds the packets instead
    of the class (an armour drawn on Ratchet's class)."""
    head = header(data)
    if not np.isfinite(head['scale']) or head['scale'] <= 0:
        raise ValueError('unexpected class scale')
    # Going Commando classes with byte 0xB set keep Ratchet & Clank's 32-bit vertex table header.
    compact = game != 'rac1' and not (game == 'rac2' and head['byte_b'])
    source, table = data, head['packet_table']
    high, low, metal, metal_first = (head[k] for k in ('high', 'low', 'metal', 'metal_first'))
    if packet_file is not None:
        source, (high, low, metal, metal_first) = packet_file, packet_file[:4]
        table = struct.unpack_from('<i', packet_file, 4)[0]
    if not table:
        return [], []
    lists = [('body', 'body', 0, high), ('body, low detail', 'low', high, low),
             ('metal layer', 'metal', metal_first, metal)]
    if packet_file is None:
        lists += [(f'bangle {i}', 'bangle', first, count) for i, first, count, _lf, _lc in bangles(data, head)]
    found, notes = [], []
    for name, role, first, count in lists:
        if not count:
            continue
        state = _List()
        glowing = role == 'body' and packet_file is None and game == 'rac1' and any(data[GLOW_COLOUR:GLOW_COLOUR + 4])
        if glowing or game in GLOW_TAILS and compact and packet_file is None and any(data[GLOW_COLOUR:GLOW_COLOUR + 3]):
            state.glow = tuple(data[GLOW_COLOUR:GLOW_COLOUR + 3])
        try:
            for i in range(first, first + count):
                if glowing and i == first + data[GLOW]:
                    state.glows.append(slice(len(state.positions), None))
                if table + i * 16 + 16 > len(source):
                    raise ValueError('packet table runs past the class')
                if role == 'metal':
                    _metal_packet(source, table + i * 16, state)
                else:
                    _packet(source, table + i * 16, state, compact)
        except (ValueError, IndexError, struct.error) as error:
            if role == 'body':
                raise ValueError(f'packet {i}: {error}') from None
            notes.append(f'{name} is not drawn: packet {i}: {error}')
            continue
        joints = max((j for skin in state.skins for j, _w in skin), default=0)
        if joints >= max(head['joints'], 1):
            raise ValueError(f'{name} uses joint {joints} of {head["joints"]}')
        found.append(state.part(name, role, head['scale']))
    if any(p['role'] == 'metal' for p in found):
        notes.append('The metal layer (chrome or glass reflections the game draws over the body) is shown under Game vertex light; '
                     'by itself it is a look of its own, without its reflection in the other lightings')
    return found, notes


# -- skeleton --------------------------------------------------------------------------------------------

def skeleton(data, game):
    """The class's joints, in Y-up model units with the class scale: dict(joints [{index, parent, name}], inverse_binds,
    binds, rest (J, 3), inherits (J,)), or None for a class without joints or without a skeleton. A stored matrix is the inverse
    bind: its rows are the images of the axes, then the translation in packed units. ``inherits``: Deadlocked's bit 7 of the
    parent word, set where a joint's animated scale carries over to its children (the earlier games flag each scale record;
    the classes Deadlocked shares with them have the bit exactly where those records have the flag)."""
    head = header(data)
    count, at, common = head['joints'], head['skeleton'], head['common']
    if not count or at <= 0 or common <= 0:
        return None
    # Deadlocked class 4232 was left in the earlier games' layout: its parents are scratchpad addresses.
    later = game == 'rac4' and not any(struct.unpack_from('<I', data, common + j * 16 + 12)[0] >= SCRATCHPAD
                                       for j in range(count))
    if later:   # three rows whose fourth column is the translation: the transpose of the earlier games' axes
        stored = np.frombuffer(data, '<f4', count * 12, at).reshape(count, 3, 4).astype(np.float64)
        axes, moved = stored[:, :, :3].transpose(0, 2, 1), stored[:, :, 3]
    else:
        stored = np.frombuffer(data, '<f4', count * 16, at).reshape(count, 4, 4).astype(np.float64)
        axes, moved = stored[:, :3, :3], stored[:, 3, :3]
    if not np.isfinite(axes).all() or not np.isfinite(moved).all():
        raise ValueError('skeleton matrices are not finite')
    unit = head['scale'] / UNITS
    order = list(AXES)
    inverse = np.tile(np.eye(4), (count, 1, 1))
    inverse[:, :3, :3] = axes.transpose(0, 2, 1)[:, order][:, :, order]
    inverse[:, :3, 3] = moved[:, order] * unit
    parents, rest, inherits = [], np.empty((count, 3)), np.ones(count, bool)
    for j in range(count):
        x, y, z, word = struct.unpack_from('<3fI', data, common + j * 16)
        if later:
            number = word & 0xFF7F
            parent = -1 if j == 0 or number == NO_PARENT else number
            inherits[j] = bool(word & 0x80)
        elif word == 0:
            parent = -1
        else:
            parent = (word - SCRATCHPAD) // 0x40
        if not -1 <= parent < j:
            raise ValueError(f'joint {j} names parent {parent}')
        parents.append(parent)
        rest[j] = np.array((x, y, z))[order] * unit
    singular = np.abs(np.linalg.det(inverse[:, :3, :3])) < 1e-12
    if singular.any():
        raise ValueError('singular skeleton matrix')
    names = [f'joint_{j:03d}' for j in range(count)]
    return dict(joints=[dict(index=j, parent=parents[j], name=names[j]) for j in range(count)],
                inverse_binds=inverse, binds=np.linalg.inv(inverse), rest=rest, scale=head['scale'], inherits=inherits)

