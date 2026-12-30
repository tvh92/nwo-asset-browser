"""The compressed frames of an animation clip, sampled and composed as the game does.

Follows ``decompress_anim`` in OpenGOAL's decompiler/level_extractor/fr3_to_gltf.cpp for the layout, and for what the game
makes of it goal_src/jak1/engine/anim/joint.gc (``decomp-fixed``, ``decomp-frame``, ``build-requests!``),
game/mips2c/jak1_functions/joint.cpp (``cspace<-parented-transformq-joint!``), ``do-joint-math!`` in
engine/common-obs/process-drawable.gc and ``merc-blend-shape`` in engine/gfx/merc/merc-blend-shape.gc (ISC, Copyright (c)
2020-2026 OpenGOAL Team).

A clip holds a matrix for each of the first two joints, and a translation, a rotation and a scale for every other joint.
Each of these is stored once (``fixed``) or for every frame, in three streams by the size of the values: 64, 32 and 16 bits.

Two things the game does are absent from the extractor's GLBs: they leave out the first two joints' matrices, and they
let a joint hand its scale down to its children, which ``worlds`` and the game do not.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nwo.games.jak.art import METRE, Block, lzo

MATRICES = 2                                    # the joints that hold a matrix: align and prejoint
MOVES, TURNS, SCALES, WIDE = 1, 2, 4, 8         # of a joint: which parts are stored for every frame; a translation in floats
QUATERNION, SCALE, STEP = 2.0 ** -15, 2.0 ** -12, 4.0    # what a stored 1 means; a translation in game units
FIXED_HEADER, FRAME_HEADER = 80, 16
REST_WEIGHT, FULL_WEIGHT = 64, 128              # of a blend shape: the stored value that means none, and how much more means whole


@dataclass
class Track:
    """A clip's frames. ``matrices`` (frames, 2, 4, 4) of column vectors in metres; ``translations`` (frames, joints, 3) in
    metres, ``rotations`` (frames, joints, 4) xyzw as stored, ``scales`` (frames, joints, 3), without the first two joints."""
    matrices: np.ndarray
    translations: np.ndarray
    rotations: np.ndarray
    scales: np.ndarray


class _Streams:
    """The three streams of ``rows`` (frames, bytes), read front to back."""

    def __init__(self, rows, offsets):
        self.rows, self.at, self.ends = rows, list(offsets), [*offsets[1:], rows.shape[1]]
        if not 0 <= offsets[0] <= offsets[1] <= offsets[2] <= rows.shape[1]:
            raise ValueError('the streams of a clip are out of order')

    def take(self, stream, form, count):
        """(frames, count) values of the stream 0 (64 bits), 1 (32) or 2 (16)."""
        start = self.at[stream]
        end = self.at[stream] = start + count * np.dtype(form).itemsize
        if end > self.ends[stream]:
            raise ValueError('a clip needs more bytes than a frame has')
        return np.ascontiguousarray(self.rows[:, start:end]).view(form).astype(np.float64)

    def matrix(self):
        out = self.take(0, '<f4', 16).reshape(-1, 4, 4).transpose(0, 2, 1).copy()
        out[:, :3, 3] /= METRE
        return out

    def vector(self):
        """Two values of 16 bits in the middle stream, the third in the last."""
        return np.concatenate([self.take(1, '<i2', 2), self.take(2, '<i2', 1)], axis=1)

    def wide(self):
        return np.concatenate([self.take(0, '<f4', 2), self.take(1, '<f4', 1)], axis=1)


def _frames(o, clip):
    """(what holds them, where the part stored once starts, where each frame starts) of a clip's data."""
    frames, fixed_size, frame_size = o.value('H', clip.at), *o.values('2I', clip.at + 4)
    fixed = o.pointer(clip.at + 12)
    if fixed is not None and clip.packed:
        words = Block(lzo(o.words, fixed, 16 * (fixed_size + frames * frame_size)))
        return words, 0, [16 * (fixed_size + i * frame_size) for i in range(frames)]
    places = [o.pointer(clip.at + 16 + 4 * i) for i in range(frames)]
    if fixed is None or None in places or fixed % 4:
        raise ValueError(f'{clip.name} has frames without data')
    return o, fixed, places


def _rows(o, places, size):
    if size < 0:
        raise ValueError('a clip has frames of negative size')
    return np.stack([np.frombuffer(o.block(place, size), np.uint8) for place in places])


def track(group, clip):
    """The ``Track`` of a clip in the art group whose file holds it."""
    o = group.object
    frames, (fixed_size, frame_size) = clip.frames, o.values('2I', clip.at + 4)
    o, fixed, places = _frames(o, clip)
    controls, joints, bits = o.values('14I', fixed), o.value('I', fixed + 56), o.value('I', fixed + 60)
    if joints != clip.count - MATRICES or joints > 8 * len(controls):
        raise ValueError(f'{clip.name} has frames of {joints} joints and is for {clip.count}')
    once = _Streams(_rows(o, [fixed + FIXED_HEADER], fixed_size * 16 - FIXED_HEADER), o.values('3I', fixed + 64))
    offsets = {o.values('3I', place) for place in places}
    if len(offsets) != 1:
        raise ValueError(f'{clip.name} has frames of different layouts')
    each = _Streams(_rows(o, [place + FRAME_HEADER for place in places], frame_size * 16 - FRAME_HEADER), offsets.pop())
    out = Track(np.zeros((frames, MATRICES, 4, 4)), np.zeros((frames, joints, 3)), np.zeros((frames, joints, 4)),
                np.zeros((frames, joints, 3)))
    for i in range(MATRICES):
        out.matrices[:, i] = (each if bits >> i & 1 else once).matrix()
    for j in range(joints):
        control = controls[j // 8] >> 4 * (j % 8) & 15
        source = each if control & MOVES else once
        out.translations[:, j] = (source.wide() if control & WIDE else source.vector() * STEP) / METRE
        out.rotations[:, j] = (each if control & TURNS else once).take(0, '<i2', 4) * QUATERNION
        out.scales[:, j] = (each if control & SCALES else once).vector() * SCALE
    return out


def sample(found, frame):
    """(matrices (2, 4, 4), translations, rotations, scales) between two frames of a ``Track``: all of it mixed value by
    value, a rotation turned to the near side first and made whole after. Past the end the last frame stays."""
    last = len(found.matrices) - 1
    first = min(max(int(frame), 0), last)
    share = frame - first if first < last and frame > 0 else 0.0
    a, b = found.rotations[first], found.rotations[min(first + 1, last)]
    near = np.where((a * b).sum(axis=1, keepdims=True) < 0, -b, b)
    turned = a * (1 - share) + near * share

    def mixed(rows):
        return rows[first] * (1 - share) + rows[min(first + 1, last)] * share
    return (mixed(found.matrices), mixed(found.translations), turned / np.linalg.norm(turned, axis=1, keepdims=True),
            mixed(found.scales))


def worlds(matrices, translations, rotations, scales, parents):
    """(..., joints, 4, 4) of column vectors: where each joint stands in the object's space, metres. The arguments as in a
    ``Track`` or from ``sample``. A joint moves with its parent's scale but does not take it on, except a scale of nothing,
    with which the game hides what hangs on a joint: a division by zero has a finite result there, and nothing times it is
    nothing."""
    x, y, z, w = np.moveaxis(rotations / np.linalg.norm(rotations, axis=-1, keepdims=True), -1, 0)
    local = np.zeros((*x.shape, 4, 4))
    local[..., :3, :3] = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                                   2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                                   2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
                                  axis=-1).reshape(*x.shape, 3, 3) * scales[..., None, :]
    local[..., :3, 3], local[..., 3, 3] = translations, 1.0
    out = np.concatenate([matrices, local], axis=-3)
    for joint, parent in enumerate(parents):
        if joint < MATRICES:
            continue        # the object itself is their parent
        if parent >= MATRICES:
            taken = scales[..., parent - MATRICES, :, None]
            out[..., joint, :3, :3] *= np.divide(1.0, taken, out=np.zeros_like(taken), where=taken != 0)
        if parent >= 0:
            out[..., joint, :, :] = out[..., parent, :, :] @ out[..., joint, :, :]
    return out


def skins(skeleton, placed):
    """(..., joints, 4, 4): the matrices that carry a vertex at rest to the pose ``worlds`` returned."""
    return placed @ skeleton.inverse_binds


def eyes(group, clip):
    """(frames, 2, 6): the left and the right eye in every frame (``merc-eye-anim-block``, ``convert-eye-data``): how far the iris is
    off the middle (x, y; 1 is the eye's width), the lid (1 is shut), and the sizes of iris, pupil and lid. None without a track."""
    if clip.eyes_at is None:
        return None
    last = group.object.value('h', clip.eyes_at)
    stored = np.frombuffer(group.object.block(clip.eyes_at + 8, 16 * (last + 1)), np.uint8).reshape(-1, 2, 8)
    return np.concatenate([stored[..., :3].astype(np.int8) / 128, stored[..., 4:7] / 64], axis=2)


def shapes(group, clip, count):
    """(frames, ``count``) weights of a clip's blend shapes, 1 for the whole shape; None when it has no track. ``count``
    is the model's, and the weight that of ``fr3.MercEffect.shape_vectors`` times 8192."""
    if clip.shapes_at is None or not count:
        return None
    stored = np.frombuffer(group.object.block(clip.shapes_at, clip.frames * count), np.uint8).reshape(-1, count)
    return (stored.astype(np.float64) - REST_WEIGHT) / FULL_WEIGHT
