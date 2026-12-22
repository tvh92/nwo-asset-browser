"""Animation files (``X.mb.anim``): a character's clips, the same bytes on both consoles.

Read from the sampler in the Size Matters PS2 level module (``LEVEL_01.REL``, 0x8A0A0) and its callers, which name no
function, the same sampler in Secret Agent Clank's PSP module (``LEVEL_01.PRX``, 0x4BE00), and
``ANIM_CreateOutputMatrices`` in the PS2 executable (SCUS_976.15).

Header: the offset of the clip records (12), a float the sampler does not read (15.0) and the clip count in a byte. The
bytes behind the count, and those behind the end of a short name, are what the studio's tool had in memory. A clip record
(0x40 bytes) holds:

=========  ==============================================================================================
0x00       the clip's name, cut at 8 characters
0x08       its events (0x20 bytes each), count at 0x35
0x0C       its track tables, one per level of detail (6), counts at 0x2F
0x24       a radius
0x28       its length in seconds
0x2C       flags: 2 loops; 1 also blends out joints the clip leaves out
=========  ==============================================================================================

A track (0x10 bytes) holds four bytes the game fills in, the joint, what its keys hold (1 rotation, 2 translation, 4 scale,
8 a wide translation, in Secret Agent Clank only), the key count and the offset of the keys. A key is its time in 1/256 seconds (s16) and the parts it holds: a rotation of
four 10-bit values, first bit first (xyzw, ``v / 511 - 1``); a translation of three s16 in tenths, or of three
s32 in hundredths when wide; a scale of three 10-bit values in 64ths, x in the high bits. A part or joint that a clip leaves out keeps the skeleton's own value (``rest``).
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import struct

import numpy as np

from nwo.games.hig import gde
from nwo.games.ps2.anim import SMALLEST, worlds   # noqa: F401 - ``worlds`` composes what ``pose`` returns

FIRST, RECORD, TRACK, LEVELS = 12, 0x40, 0x10, 6
ROTATION, TRANSLATION, SCALE, WIDE = 1, 2, 4, 8
LOOPS = 2
UNIT = 0.00125                 # ANIM_CreateOutputMatrices: a translation in the vertices' stored units
KEY_SECOND, TENTH, HUNDREDTH = 256, 0.1, 0.01
RATE = 30                      # the keys lie on thirtieths of a second (rounded to 1/256); the game samples any time


@dataclass(frozen=True)
class Clip:
    name: str
    seconds: float
    loops: bool
    tracks: tuple       # (joint, parts, key count, offset of the keys); empty for a clip that holds the rest pose
    present: bool       # False: the file names the clip but leaves its data out (Secret Agent Clank's level files)


def _key_size(parts):
    return 2 + (5 if parts & ROTATION else 0) + (6 if parts & TRANSLATION else 0) + (4 if parts & SCALE else 0) + \
        (12 if parts & WIDE else 0)


def is_anim(data):
    return len(data) >= FIRST + RECORD and struct.unpack_from('<If', data) == (FIRST, 15.0) and data[8] > 0 and \
        FIRST + RECORD * data[8] <= len(data)


def clips(data):
    """[Clip] of an animation file, the most detailed level of each."""
    if not is_anim(data):
        raise ValueError('not an animation file')
    found = []
    for i in range(data[8]):
        at = FIRST + RECORD * i
        name = data[at:at + 8].split(b'\0')[0].decode('latin-1')
        events, table = struct.unpack_from('<2I', data, at + 8)
        seconds, = struct.unpack_from('<f', data, at + 0x28)
        flags, count = struct.unpack_from('<H', data, at + 0x2C)[0], data[at + 0x2F]
        if not 0 < seconds < 3600:
            raise ValueError(f'clip {name} lasts {seconds} seconds')
        present = bool(table or events)
        tracks = []
        for t in range(count if present else 0):
            if table + TRACK * (t + 1) > len(data):
                raise ValueError(f'the tracks of {name} pass the end of the file')
            joint, parts = data[table + TRACK * t + 4], data[table + TRACK * t + 5]
            keys, offset = struct.unpack_from('<2I', data, table + TRACK * t + 8)
            if not 0 < parts <= 15 or parts & TRANSLATION and parts & WIDE or not keys or offset + keys * _key_size(parts) > len(data):
                raise ValueError(f'track {t} of {name} is not valid')
            if tracks and joint <= tracks[-1][0]:
                raise ValueError(f'the tracks of {name} are out of order')
            tracks.append((joint, parts, keys, offset))
        found.append(Clip(name or f'clip_{i:02d}', seconds, bool(flags & LOOPS), tuple(tracks), present))
    return found


def digest(data, clip):
    """A digest of what a clip plays: copies of one clip share it."""
    out = hashlib.sha1(struct.pack('<f?', clip.seconds, clip.loops))
    for joint, parts, keys, offset in clip.tracks:
        out.update(struct.pack('<2BH', joint, parts, keys) + data[offset:offset + keys * _key_size(parts)])
    return out.hexdigest()


def listing(data):
    """[dict(name, seconds, loops, digest)] of an animation file, for the index; the digest is None for a clip whose data
    the file leaves out. Every key is read once, so a file that is listed also plays."""
    rows = []
    for clip in clips(data):
        for track in clip.tracks:
            keys(data, track)
        rows.append(dict(name=clip.name, seconds=clip.seconds, loops=clip.loops, digest=digest(data, clip) if clip.present else None))
    return rows


def keys(data, track):
    """(seconds (K,), rotations (K, 4) xyzw or None, translations (K, 3) or None, scales (K, 3) or None) of a track."""
    _joint, parts, count, offset = track
    rows = np.frombuffer(data, np.uint8, count * _key_size(parts), offset).reshape(count, -1).astype(np.int64)
    times = rows[:, 0] | rows[:, 1] << 8
    times = np.where(times >= 0x8000, times - 0x10000, times) / KEY_SECOND
    if (np.diff(times) <= 0).any():
        raise ValueError('the keys of a track are out of order')
    at, rotation, translation, scale = 2, None, None, None
    if parts & ROTATION:
        a, b, c, d, e = rows[:, at:at + 5].T
        rotation = np.stack([a << 2 | b >> 6, (b & 63) << 4 | c >> 4, (c & 15) << 6 | d >> 2, (d & 3) << 8 | e], 1) / 511 - 1
        length = np.linalg.norm(rotation, axis=1, keepdims=True)
        if (np.abs(length - 1) > 0.02).any():
            raise ValueError('a rotation is not of unit length')
        rotation /= length      # the 10-bit values leave up to half a percent, which the game keeps
        at += 5
    if parts & TRANSLATION:
        words = rows[:, at:at + 6:2] | rows[:, at + 1:at + 7:2] << 8
        translation = np.where(words >= 0x8000, words - 0x10000, words) * TENTH
        at += 6
    if parts & WIDE:
        translation = rows[:, at:at + 12].astype(np.uint8).copy().view('<i4') * HUNDREDTH
        at += 12
    if parts & SCALE:
        word = rows[:, at] | rows[:, at + 1] << 8 | rows[:, at + 2] << 16 | rows[:, at + 3] << 24
        scale = np.stack([word >> 20 & 0x3FF, word >> 10 & 0x3FF, word & 0x3FF], 1) / 64
    return times, rotation, translation, scale


def slerp(a, b, share):
    """``Quat_Slerp`` of rows of unit quaternions, the short way round."""
    dot = (a * b).sum(1, keepdims=True)
    a, dot = np.where(dot < 0, -a, a), np.minimum(np.abs(dot), 1.0)
    angle = np.arccos(dot)
    near = 1 - dot <= 1e-4
    sine = np.where(near, 1.0, np.sin(angle))
    out = np.where(near, 1 - share, np.sin((1 - share) * angle) / sine) * a + np.where(near, share, np.sin(share * angle) / sine) * b
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def sample_times(clip):
    """The thirtieths of a second a clip covers. A looping one leaves its end out, which is its start again."""
    last = clip.seconds * RATE
    whole = round(last)
    count = whole if abs(last - whole) < 0.05 else int(np.ceil(last))
    return np.arange(max(count, 1) if clip.loops else count + 1) / RATE


def pose(data, clip, rest, unit):
    """(rotations xyzw (F, J, 4), translations (F, J, 3) in metres, scales (F, J, 3)) of a clip at ``RATE``, as local
    transforms that compose down the chain (``parent @ T @ R @ S``). ``rest``: the skeleton's own (rotations, translations,
    scales), translations as stored; ``unit``: metres in one stored translation."""
    if not clip.present:
        raise ValueError('the disc names this clip but does not hold it')
    times = np.minimum(sample_times(clip), clip.seconds)
    out = [np.repeat(part[None], len(times), 0) for part in rest]
    for track in clip.tracks:
        joint, last = track[0], track[2] - 1
        if joint >= len(rest[0]):
            raise ValueError(f'a track names joint {joint} of {len(rest[0])}')
        starts, *values = keys(data, track)
        first = np.clip(np.searchsorted(starts, times, side='right') - 1, 0, last)
        # Behind the last key a looping clip runs back to its first key, which it reaches at its end; another one holds.
        after = np.where(first < last, first + 1, 0 if clip.loops else last)
        end = np.where(first < last, starts[np.minimum(first + 1, last)], clip.seconds)
        span = end - starts[first]
        share = np.where((after != first) & (span > 0), (times - starts[first]) / np.where(span > 0, span, 1), 0.0)
        share = np.clip(share, 0, 1)[:, None]
        for part, rows in enumerate(values):
            if rows is not None:
                a, b = rows[first], rows[after]
                out[part][:, joint] = slerp(a, b, share) if part == 0 else a + (b - a) * share
    rotations, translations, scales = out
    return rotations, translations * unit, np.where(np.abs(scales) < SMALLEST, SMALLEST, scales)


def rest(data):
    """((rotations, translations, scales), metres in one stored translation) of a skinned model: the pose its skeleton
    keeps for what a clip leaves out (``ANIM_SetAllComponentsDefault``), which is the bind pose."""
    head = gde.header(data)
    _tag, count, _table, values = struct.unpack_from('<4I', data, head['skeleton'])
    if values + 48 * count > len(data):
        raise ValueError('the skeleton\'s rest pose passes the end of the file')
    rows = np.frombuffer(data, '<f4', 12 * count, values).reshape(count, 3, 4).astype(np.float64)
    scale, = struct.unpack_from('<f', data, head['mesh'] + 0x10)
    return (rows[:, 0] / np.linalg.norm(rows[:, 0], axis=1, keepdims=True), rows[:, 2, :3], rows[:, 1, :3]), UNIT * scale
