"""Moby animation sequences of the PS2 games, as joint arrays per key frame.

A sequence's header is the same in the four games (Wrench, https://github.com/chaoticgd/wrench, GPL-3.0-or-later,
``src/engine/moby_animation.h``); its frames come in three forms:

- plain frames: a quaternion per joint, then scale and translation records. Meaning and conventions from OpenRAC
  (https://github.com/OpenRAC/OpenRAC, ``extractor/moby_anim.py``, MIT, Copyright (c) 2026 Krystof "Lynder063" Malinda),
  which credits ReRAC (ISC).
- packed frames, deltas to a base block (offset words with their top four bits set): the layout ratchet3-pc-remaster
  (https://github.com/sneid1/ratchet3-pc-remaster, GPL-3.0) describes in ``port/uyafmt/src/anim.rs``, which reads it from Up Your Arsenal's frame unpacker.
- Deadlocked's streams: Wrench keeps them as bytes. The layout read here was worked out from the disc: with it every
  stored quaternion has the same largest component (``LARGEST``) and every byte of the constants is used once.

A joint's local matrix is ``[R(q)^T diag(s) | t]``, so the rotation is the conjugate of the stored quaternion.
"""
from __future__ import annotations

import hashlib
import math
import struct

import numpy as np

from nwo.games.ps2.mesh import AXES
from nwo.games.ps2.moby import HEADER_SIZE, UNITS

TICKS_PER_SECOND = 60    # the games step their animations once per displayed frame
LARGEST = 23170          # 32768 / sqrt(2): Deadlocked scales each quaternion to this largest component
DELTA = 4                # one step of a stored delta, in units of the value it is added to
INHERITED = 0x80         # scale record flag: the joint's children are scaled with it
SMALLEST = 1e-3          # the smallest joint scale handed on; the games' own hidden joints use it too
MAX_TICKS = 60 * 600
_CONSTANT, _DELTA, _VALUE = 0, 1, 2   # Deadlocked: where a component comes from


class Sequence:
    """Key frames of one sequence in the class's own axes and packed units.

    ``rotations`` (F, J, 4) xyzw, ``translations`` (F, J, 3) with NaN where the joint keeps its rest translation,
    ``scales`` (F, J, 3) which the children inherit and ``own_scales`` (F, J, 3) which they do not, ``steps`` (F,) the
    ticks each frame lasts (0 on the last one of a sequence that stops there)."""

    def __init__(self, frames, joints):
        self.rotations = np.tile(np.array([0.0, 0, 0, 1]), (frames, joints, 1))
        self.translations = np.full((frames, joints, 3), np.nan)
        self.scales, self.own_scales = np.ones((frames, joints, 3)), np.ones((frames, joints, 3))
        self.steps = np.zeros(frames)
        self.form = 'plain'

    @property
    def loops(self):
        return len(self.steps) > 1 and self.steps[-1] > 0

    @property
    def ticks(self):
        return float(self.steps.sum())


def sequence_offsets(data):
    """[(slot, offset)] of the sequences a class holds."""
    if len(data) < HEADER_SIZE + data[0xC] * 4:
        raise ValueError('sequence list runs past the class')
    return [(i, at) for i, at in enumerate(struct.unpack_from(f'<{data[0xC]}i', data, HEADER_SIZE)) if at > 0]


def read(data, at, joints, game, inherits=None):
    """The ``Sequence`` at ``at``. Frame offsets count from the start of ``data``: the class, or Ratchet's sequence itself.
    ``inherits`` (J,): ``moby.skeleton``'s, for Deadlocked, whose scale records carry no flag."""
    if at < 0 or at + 0x20 > len(data):
        raise ValueError('sequence starts past its data')
    try:
        found = _streams(data, at, joints) if game == 'rac4' and _is_stream(data, at, joints) else _frames(data, at, joints)
    except (struct.error, IndexError):
        raise ValueError('sequence runs past its data') from None
    if found.form == 'stream' and inherits is not None:
        kept = ~np.asarray(inherits, bool)
        found.own_scales[:, kept], found.scales[:, kept] = found.scales[:, kept], 1.0
    length = np.linalg.norm(found.rotations, axis=2, keepdims=True)
    if not (length > 0.5).all():
        raise ValueError('a joint quaternion has no length')
    found.rotations /= length
    if not np.isfinite(found.steps).all() or (found.steps < 0).any() or found.ticks > MAX_TICKS:
        raise ValueError('unexpected frame rate')
    return found


# -- Ratchet & Clank, Going Commando, Up Your Arsenal -------------------------------------------------------

def _frames(data, at, joints):
    count, _sounds, triggers, records = struct.unpack_from('<4B', data, at + 0x10)
    override = struct.unpack_from('<f', data, at + 0x18)[0]
    if not count:
        raise ValueError('sequence without frames')
    offsets = struct.unpack_from(f'<{count}I', data, at + 0x1C)
    packed = any(o >> 28 for o in offsets)
    found = Sequence(count, joints)
    base = None
    if packed:
        found.form = 'packed'
        base = _packed_base(data, at + 0x1C + count * 4 + records * 4, joints)
    for f, offset in enumerate(offsets):
        rate = (_packed_frame if packed else _plain_frame)(data, offset & 0x0FFFFFFF, found, f, base)
        rate = override if override > 0 and math.isfinite(override) and override > 1e-6 else rate
        found.steps[f] = 1 / rate if rate > 0 else 0.0   # an infinite rate is a jump: no time at all
    return found


def _scale_record(found, f, values, tag):
    joint, flags = tag & 0xFF, tag >> 8
    if joint >= found.scales.shape[1] or flags & 0x3F:
        raise ValueError('unexpected scale record')
    (found.scales if flags & INHERITED else found.own_scales)[f, joint] = [(v & 0xFFFF) / 4096 for v in values]


def _translation_record(found, f, values, tag):
    if tag >= found.scales.shape[1]:
        raise ValueError('unexpected translation record')
    found.translations[f, tag] = values


def _plain_frame(data, at, found, f, _base):
    rate, _value, quads, rotation_bytes, scales, translations_at, translations = struct.unpack_from('<fh5H', data, at)
    joints = found.scales.shape[1]
    if (rotation_bytes != joints * 8 or translations_at != rotation_bytes + scales * 8
            or quads != (translations_at + translations * 8 + 15) >> 4):
        raise ValueError('unexpected frame layout')
    at += 16
    q = np.frombuffer(data, '<i2', joints * 4, at).reshape(joints, 4)
    found.rotations[f] = q * [-1.0, -1.0, -1.0, 1.0] / 32768
    for i in range(scales):
        *values, tag = struct.unpack_from('<4H', data, at + rotation_bytes + i * 8)
        _scale_record(found, f, values, tag)
    for i in range(translations):
        *values, tag = struct.unpack_from('<3hH', data, at + translations_at + i * 8)
        _translation_record(found, f, values, tag)
    return rate


def _packed_base(data, at, joints):
    """What a packed sequence's frames are deltas to: (components, codes, scale and translation records, scale count,
    the offsets of a frame's value, byte and sign streams)."""
    word = struct.unpack_from('<I', data, at)[0]
    raw = np.frombuffer(data, '<i2', joints * 3, at + 4).astype(np.int64)
    codes = raw & 3
    at += 4 + joints * 6
    scales, translations = data[at], data[at + 1]
    records = [struct.unpack_from('<3hH', data, at + 2 + i * 8) for i in range(scales + translations)]
    tens, values, small = ((codes == k).sum() for k in (2, 3, 1))
    first = 4 * int(-(-tens // 3))
    streams = (first, first + 2 * int(values), first + 2 * int(values) + int(small))
    if (word & 0x3FF, word >> 10 & 0x7FF, word >> 21) != streams:
        raise ValueError('packed frame streams disagree with their codes')
    return raw - codes, codes, records, scales, streams


def _packed_frame(data, at, found, f, base):
    components, codes, records, scales, (values_at, bytes_at, signs_at) = base
    joints = found.scales.shape[1]
    ticks = struct.unpack_from('<H', data, at)[0]
    at += 4
    out = components.copy()
    words = np.frombuffer(data, '<u4', values_at // 4, at).astype(np.int64)
    tens = (words[:, None] >> np.array([0, 10, 20]) & 0x3FF).ravel()[:int((codes == 2).sum())]
    out[codes == 2] += DELTA * (tens - ((tens & 0x200) << 1))
    out[codes == 3] = np.frombuffer(data, '<i2', (bytes_at - values_at) // 2, at + values_at)
    out[codes == 1] += DELTA * np.frombuffer(data, 'i1', signs_at - bytes_at, at + bytes_at).astype(np.int64)
    xyz = out.reshape(joints, 3) / 32768
    signs = np.unpackbits(np.frombuffer(data, np.uint8, (joints + 7) // 8, at + signs_at), bitorder='little')[:joints]
    w = np.sqrt(np.maximum(0.0, 1 - (xyz ** 2).sum(1)))
    found.rotations[f, :, :3], found.rotations[f, :, 3] = -xyz, np.where(signs, -w, w)
    at += signs_at + (joints + 7) // 8
    for i, (*values, tag) in enumerate(records):
        control = data[at]
        at += 1
        for k in range(3):
            code = control >> 2 * k & 3
            if code == 1:
                values[k] += DELTA * struct.unpack_from('<b', data, at)[0]
            elif code == 2:
                values[k] = struct.unpack_from('<h', data, at)[0]
            elif code == 3:
                raise ValueError('unexpected record code')
            at += code
        (_scale_record if i < scales else _translation_record)(found, f, values, tag)
    return 1 / ticks if ticks else 0.0


# -- Deadlocked ------------------------------------------------------------------------------------------

def _is_stream(data, at, joints):
    """Whether a Deadlocked sequence holds streams: class 4232 was left in the earlier games' layout."""
    start = at + struct.unpack_from('<i', data, at + 0x1C)[0]
    return at < start and start + 16 <= len(data) and data[start] == 2 and data[start + 7] == joints


def _streams(data, at, joints):
    """A stream sequence: (ticks, eighths) per frame, then a data block: a 16-byte header, constants (8 s16 a quadword), a
    table of one byte per component, a schedule of when the evaluator reloads its constants (not read: it follows from
    the table), and per frame its s16 values and its s8 deltas.

    A table byte's low bits name the component's source. Constants and the bases of deltas lie in one list, a quadword
    at a time, in the order their first use comes up. The table covers the rotations (padded to an even joint count), then
    the scale and the translation records, in pairs; a record's fourth byte is its joint. A pair with one record repeats
    the joint, and the second one counts."""
    count = data[at + 0x10]
    start = at + struct.unpack_from('<i', data, at + 0x1C)[0]
    (_two, quads, frame_quads, constant_quads, rows, value_quads, _zero, _joints, rotation_rows, scale_rows,
     translation_rows) = data[start:start + 11]
    if not count or rows != rotation_rows + scale_rows + translation_rows or rotation_rows != (joints + 1) // 2:
        raise ValueError('unexpected stream table')
    if start + (quads + count * frame_quads) * 16 > len(data):
        raise ValueError('streams run past their data')
    constants = np.frombuffer(data, '<i2', constant_quads * 8, start + 16).reshape(-1, 8).astype(np.int64)
    table = data[start + 16 + constant_quads * 16:][:rows * 8]
    frames = np.frombuffer(data, np.uint8, count * frame_quads * 16, start + quads * 16).reshape(count, frame_quads * 16)
    values = frames[:, :value_quads * 16].copy().view('<i2').astype(np.int64)
    deltas = frames[:, value_quads * 16:].copy().view('i1').astype(np.int64)
    out = np.zeros((count, rows * 8), np.int64)
    used, loaded, following = [0, 0, 0], [None, None], 0
    for i, code in enumerate(table):
        source = _CONSTANT if i >= rotation_rows * 8 and i % 4 == 3 else code & 3
        if source > _VALUE:
            raise ValueError('unexpected component source')
        n = used[source]
        used[source] += 1
        if source == _VALUE:
            out[:, i] = values[:, n]
            continue
        if n % 8 == 0:
            if following >= constant_quads:
                raise ValueError('stream table asks for more constants than there are')
            loaded[source], following = constants[following], following + 1
        out[:, i] = loaded[source][n % 8] + (DELTA * deltas[:, n] if source == _DELTA else 0)
    if following != constant_quads:
        raise ValueError('stream table leaves constants unused')
    found = Sequence(count, joints)
    found.form = 'stream'
    rotations = out[:, :joints * 4].reshape(count, joints, 4)
    found.rotations[:] = rotations * [-1.0, -1.0, -1.0, 1.0] / 32768
    found.largest = np.abs(rotations).max(2)
    for i in range(rotation_rows * 8, rows * 8, 4):
        joint, values = table[i + 3], out[:, i:i + 3]
        if joint >= joints:
            raise ValueError('a record names a joint the class lacks')
        if i < (rotation_rows + scale_rows) * 8:
            found.scales[:, joint] = values / 4096
        else:
            found.translations[:, joint] = values
    found.steps[:] = np.frombuffer(data, '<u2', count * 2, at + 0x20)[::2]
    return found


def seconds(sequence):
    """How long a sequence plays."""
    return (sequence.ticks if sequence.loops else float(sequence.steps[:-1].sum())) / TICKS_PER_SECOND


def digest(sequence):
    """A digest of what a sequence plays: copies of one sequence share it."""
    return hashlib.sha1(b''.join(rows.tobytes() for rows in (sequence.rotations, sequence.translations, sequence.scales,
                                                             sequence.own_scales, sequence.steps))).hexdigest()


# -- sampling --------------------------------------------------------------------------------------------

def sample(sequence, rest=None):
    """(frames per second, rotations, translations, scales, own scales) at an even rate: every second tick where all key
    frames lie on one, else every tick. Between keys the values are interpolated. A looping sequence runs from its last
    key back to its first. ``rest`` (J, 3) fills the translations the sequence leaves out."""
    steps = sequence.steps.copy()
    moved = sequence.translations if rest is None else np.where(np.isnan(sequence.translations), rest, sequence.translations)
    if not sequence.loops:
        steps[-1] = 0
    keys = np.concatenate([[0], np.cumsum(steps)])
    whole = np.abs(steps - np.round(steps / 2) * 2).max() < 1e-3
    pace = 2 if whole else 1
    end = keys[-1]
    ticks = np.arange(0, end - 1e-3, pace) if sequence.loops else np.arange(0, end + 1e-3, pace)
    if not len(ticks):
        ticks = np.zeros(1)
    first = np.clip(np.searchsorted(keys, ticks + 1e-3, side='right') - 1, 0, len(steps) - 1)
    after = (first + 1) % len(steps) if sequence.loops else np.minimum(first + 1, len(steps) - 1)
    share = np.clip((ticks - keys[first]) / np.where(steps[first] > 0, steps[first], 1), 0, 1)[:, None, None]
    share[share < 2e-3] = 0

    def mix(rows):
        return rows[first] * (1 - share) + rows[after] * share
    a, b = sequence.rotations[first], sequence.rotations[after]
    b = np.where((a * b).sum(2, keepdims=True) < 0, -b, b)
    q = a * (1 - share) + b * share
    q /= np.linalg.norm(q, axis=2, keepdims=True)
    return TICKS_PER_SECOND / pace, q, mix(moved), mix(sequence.scales), mix(sequence.own_scales)


def pose(sequence, skeleton):
    """(frames per second, rotations, translations, scales) of every joint of a ``rig`` at an even rate, in its axes and
    model units, as local transforms that compose down the chain (``parent @ T @ R @ S``)."""
    helpers, count = skeleton['helpers'], sequence.rotations.shape[1]
    back, order = np.argsort(AXES), list(AXES)
    unit = skeleton['scale'] / UNITS
    rest = skeleton['rest'][:count, back] / unit
    fps, q, t, s, own = sample(sequence, rest)
    split = [j for j in range(count) if j in helpers]
    missed = [j for j in own_joints(sequence, skeleton['joints'][:count]) if j not in helpers]
    if missed:
        raise ValueError(f'joints {missed} are scaled without their children and have no scale joint')
    plain = own.copy()
    plain[:, split] = 1.0
    s = s * plain
    extra = (len(q), len(split))
    q = np.concatenate([q, np.broadcast_to([0.0, 0, 0, 1], (*extra, 4))], 1)
    t = np.concatenate([t, np.zeros((*extra, 3))], 1)
    s = np.concatenate([s, own[:, split]], 1)
    s = np.where(np.abs(s) < SMALLEST, SMALLEST, s)
    return fps, q[:, :, [*order, 3]], t[:, :, order] * unit, s[:, :, order]


def own_joints(sequence, joints):
    """The joints with children that ``sequence`` scales without them."""
    parents = {j['parent'] for j in joints}
    scaled = (np.abs(sequence.own_scales - 1) > 1e-6).any((0, 2))
    return [int(j) for j in np.flatnonzero(scaled) if j in parents]


def rig(skeleton, split):
    """The skeleton with a scale joint under each joint of ``split`` (numbers): it stands where its parent stands, carries
    the scale the parent's children do not inherit, and takes over the parent's vertices. ``helpers``: {joint: its scale
    joint}. A joint transform could not hold that scale otherwise: a turned child would need a shear."""
    joints, count = list(skeleton['joints']), len(skeleton['joints'])
    split = sorted(set(split))
    for j in split:
        joints.append(dict(index=len(joints), parent=j, name=f'{joints[j]["name"]}_scale'))

    def more(rows, extra):
        return np.concatenate([rows, extra]) if split else rows
    return dict(skeleton, joints=joints, helpers={j: count + i for i, j in enumerate(split)},
                inverse_binds=more(skeleton['inverse_binds'], skeleton['inverse_binds'][split]),
                binds=more(skeleton['binds'], skeleton['binds'][split]), rest=more(skeleton['rest'], np.zeros((len(split), 3))))


def worlds(q, t, s, parents):
    """(F, J, 4, 4) joint matrices of (F, J) xyzw rotations, translations and scales composed down the chain."""
    x, y, z, w = np.moveaxis(q, -1, 0)
    out = np.zeros((*q.shape[:2], 4, 4))
    out[..., :3, :3] = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                                 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                                 2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
                                -1).reshape(*q.shape[:2], 3, 3) * s[..., None, :]
    out[..., :3, 3], out[..., 3, 3] = t, 1.0
    for j, parent in enumerate(parents):
        if parent >= 0:
            out[:, j] = out[:, parent] @ out[:, j]
    return out
