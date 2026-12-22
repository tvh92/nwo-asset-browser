"""Clips of Secret Agent Clank on PS2: the key streams of the cooked scenes.

Read from ``ApeAnimDef::StreamInAnimation``, ``ApeAnimKeyStream::StreamKey`` and the ``GetKey...`` functions of
``BIN/LEVEL13.REL``. A model's library is a table of clips (``ANIB``, the PSP game's animation file with its names, tracks and keys
taken out) and one ``ANIM`` chunk per clip that this file holds, numbered by its place in the table. A clip's streams each move one
part of one bone, which is named by hash. What a clip leaves out keeps the bind pose.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import struct

import numpy as np

from nwo.games.hig.san import name_hash
from nwo.games.ps2.anim import SMALLEST

FIRST, RECORD, LOOPS = 12, 0x40, 2
RATE = 30                                        # key times count thirtieths of a second
ROTATION, POSITION, SCALE = (name_hash(name) for name in ('ROT', 'POS', 'SCALE'))
VECTOR, QUATERNION, SMALL_VECTOR, SMALL_SCALE = 1, 3, 7, 8
KEYS = {VECTOR: np.dtype([('time', '<f4'), ('value', '<f4', 3)]), QUATERNION: np.dtype([('time', '<u2'), ('value', '<u2', 3)]),
        SMALL_VECTOR: np.dtype([('time', '<u2'), ('value', '<u2', 3)]), SMALL_SCALE: np.dtype([('time', 'u1'), ('value', 'u1', 3)])}


@dataclass(frozen=True)
class Stream:
    kind: int
    bone: int        # the hash of the bone's name
    part: int        # ROTATION, POSITION or SCALE
    count: int
    offset: int      # of its keys, in the chunk


@dataclass(frozen=True)
class Clip:
    number: int
    seconds: float
    streams: tuple


def table(data):
    """[(seconds, loops)] of a library's clips."""
    if len(data) < FIRST or struct.unpack_from('<I', data)[0] != FIRST or len(data) < FIRST + RECORD * data[8]:
        raise ValueError('not a clip table')
    return [(struct.unpack_from('<f', data, at + 0x28)[0], bool(data[at + 0x2C] & LOOPS))
            for at in range(FIRST, FIRST + RECORD * data[8], RECORD)]


def read(data):
    """The ``Clip`` of an ANIM chunk."""
    if data[0] != 1:
        raise ValueError(f'clip version {data[0]} is not supported')
    count, = struct.unpack_from('<I', data, 1)
    kinds = [struct.unpack_from('<2I', data, 5 + 8 * i) for i in range(count)]
    unknown = {kind for kind, _keys in kinds} - set(KEYS)
    if unknown:
        raise ValueError(f'key kind {min(unknown)} is not supported')
    at = 5 + 8 * count
    number, seconds, again = struct.unpack_from('<IfI', data, at)
    at += 12
    offset, streams = at + 20 * count, []
    for i in range(count):
        kind, _object, bone, part, keys = struct.unpack_from('<5I', data, at + 20 * i)
        if (kind, keys) != kinds[i] or part not in (ROTATION, POSITION, SCALE) or (part == ROTATION) != (kind == QUATERNION):
            raise ValueError('a key stream is described in two ways')
        streams.append(Stream(kind, bone, part, keys, offset))
        offset += KEYS[kind].itemsize * keys
    if again != count or offset > len(data) or not 0 <= seconds < 3600:
        raise ValueError('the clip is cut short')
    return Clip(number, seconds, tuple(streams))


def keys(data, stream):
    """(seconds (K,), values (K, 3), or (K, 4) xyzw for a rotation)."""
    rows = np.frombuffer(data, KEYS[stream.kind], stream.count, stream.offset)
    times, values = rows['time'].astype(np.float64), rows['value'].astype(np.float64)
    if stream.kind != VECTOR:
        times /= RATE
    if (np.diff(times) < 0).any():
        raise ValueError('the keys of a stream are out of order')
    if stream.kind == QUATERNION:
        values = values * 2 / 65535 - 1
        values = np.concatenate([values, np.sqrt(np.maximum(1 - (values ** 2).sum(1, keepdims=True), 0))], axis=1)
    elif stream.kind == SMALL_VECTOR:
        values = values / 4096 - 8
    elif stream.kind == SMALL_SCALE:
        values = values / 64
    return times, values


def digest(data, clip):
    """A digest of what a clip plays: copies of one clip share it."""
    out = hashlib.sha1(struct.pack('<f', clip.seconds))
    for stream in clip.streams:
        out.update(struct.pack('<4I', stream.kind, stream.bone, stream.part, stream.count))
        out.update(data[stream.offset:stream.offset + KEYS[stream.kind].itemsize * stream.count])
    return out.hexdigest()


def sample_times(seconds):
    """The thirtieths of a second a clip covers, its end too: a looping clip's last key is not its first again."""
    return np.arange(round(seconds * RATE) + 1) / RATE


def quaternions(turns):
    """xyzw of (J, 3, 3) rotation matrices for column vectors: the eigenvector of Bar-Itzhack's symmetric matrix."""
    m = turns
    k = np.zeros((len(m), 4, 4))
    for i in range(3):
        k[:, i, i] = 2 * m[:, i, i] - m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2]
        a, b = (i + 1) % 3, (i + 2) % 3
        k[:, a, b] = k[:, b, a] = m[:, a, b] + m[:, b, a]
        k[:, i, 3] = k[:, 3, i] = m[:, b, a] - m[:, a, b]
    k[:, 3, 3] = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    return np.linalg.eigh(k)[1][:, :, -1]


def rest(bones):
    """(rotations xyzw, translations, scales) of the bind pose, each bone in its parent's space."""
    local = np.stack([bone.matrix @ np.linalg.inv(bones[bone.parent].matrix) if bone.parent >= 0 else bone.matrix for bone in bones])
    scales = np.linalg.norm(local[:, :3, :3], axis=2)
    turn = (local[:, :3, :3] / scales[:, :, None]).transpose(0, 2, 1)
    return quaternions(turn), local[:, 3, :3], scales


def pose(data, clip, bones, base):
    """(rotations xyzw (F, J, 4), translations (F, J, 3), scales (F, J, 3)) at ``RATE``, local transforms that compose down the chain.
    ``base``: what ``rest`` gives for the same bones."""
    times = np.minimum(sample_times(clip.seconds), clip.seconds)
    out, places = [np.repeat(part[None], len(times), 0) for part in base], {}
    for i, bone in enumerate(bones):
        places.setdefault(bone.number, i)
    for stream in clip.streams:
        joint = places.get(stream.bone)
        if joint is None:   # some clips also move bones this model lacks
            continue
        starts, values = keys(data, stream)
        last = stream.count - 1
        first = np.clip(np.searchsorted(starts, times, side='right') - 1, 0, max(last - 1, 0))
        after = np.minimum(first + 1, last)
        span = starts[after] - starts[first]
        share = np.clip(np.where(span > 0, (times - starts[first]) / np.where(span > 0, span, 1), 0), 0, 1)[:, None]
        a, b = values[first], values[after]
        if stream.part == ROTATION:   # a straight mix, the short way round, as the game's
            b = np.where((a * b).sum(1, keepdims=True) < 0, -b, b)
            mixed = a + (b - a) * share
            out[0][:, joint] = mixed / np.linalg.norm(mixed, axis=1, keepdims=True)
        else:
            out[1 if stream.part == POSITION else 2][:, joint] = a + (b - a) * share
    rotations, translations, scales = out
    return rotations, translations, np.where(np.abs(scales) < SMALLEST, SMALLEST, scales)
