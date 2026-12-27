"""Art groups (``<name>-ag.go``): the skeletons, animation clips and blend-shape tracks of the characters and objects.

An art group is an object file of the game, as its linker takes it: words, a table of the words that are pointers and a table
of those that name a symbol or a type. Follows OpenGOAL's decompiler/ObjectFile/LinkedObjectFileCreation.cpp,
decompiler/level_extractor/extract_joint_group.cpp and extract_anim.cpp, and goal_src/jak1/engine/data/art-h.gc and
engine/gfx/merc/merc-h.gc for the records (ISC, Copyright (c) 2020-2026 OpenGOAL Team).

A group's elements stand in an order that means something: a skeleton (``art-joint-geo``), the models on it (``merc-ctrl``),
then its clips (``art-joint-anim``). A clip names the group it belongs to, which can be another file's (``eichar-racer+0``
holds clips for ``eichar``, ``sidekick`` and ``racer``), and the joints it moves. ``fitting`` says which skeletons play it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import struct

import numpy as np

METRE = 4096.0            # game units
NO_LINK = 0xFFFFFFFF      # what the linker replaces by a symbol or type; also in front of every header
LINK_DATA = 4             # the kind of object file that holds data only
HEADER = 16


class _Object:
    """The words of an object file with its links: ``pointers`` {offset}, ``types`` {offset: type name}. A pointer to an
    object with a type points behind the word that names the type; ``at`` offsets here are of that word."""

    def __init__(self, data):
        self.data = data = bytes(data)
        try:
            self._link(data)
        except (IndexError, struct.error):
            raise ValueError('the object file ends early') from None

    def _link(self, data):
        mark, _length, kind, size = struct.unpack_from('<IIHxxI', data)
        if mark != NO_LINK or kind != LINK_DATA:
            raise ValueError(f'not a data object file (kind {kind})')
        at = HEADER + size
        mark, _length, kind = struct.unpack_from('<IIH', data, at)
        if mark != NO_LINK or kind != 2 or size % 4:
            raise ValueError('the link table is not where the header says')
        self.words = data[HEADER:at]
        self.pointers, at = self._pointer_table(data, at + 12)
        self.types = {}
        while data[at]:
            is_type = data[at] & 0x80
            at += bool(is_type)
            end = data.index(0, at)
            name, at = data[at:end].decode('latin-1'), end + 1
            offset = 0
            while True:
                # The two low bits of a step say how many bytes follow its first.
                extra = data[at] & 3
                step = int.from_bytes(data[at:at + 1 + extra], 'little')
                offset, at = offset + (step & ~3), at + 1 + extra
                if offset + 4 > size:
                    raise ValueError(f'the link of {name} is outside the object')
                if is_type:
                    self.types[offset] = name
                if not data[at]:
                    break
            at += 1

    @staticmethod
    def _pointer_table(data, at):
        """Turns of words to skip and words that are pointers. A count of 255 goes on in the next byte."""
        found, offset, fixing = set(), 0, False
        if not data[at]:
            return found, at + 1
        while True:
            while True:
                count = data[at]
                at += 1
                if fixing:
                    found.update(range(offset, offset + 4 * count, 4))
                offset += 4 * count
                if count != 255:
                    break
                if not data[at]:
                    at += 1
                    fixing = not fixing
            fixing = not fixing
            if not data[at]:
                return found, at + 1

    def values(self, form, at):
        form = '<' + form
        if at < 0 or at + struct.calcsize(form) > len(self.words):
            raise ValueError(f'the object has no {struct.calcsize(form)} bytes at {at}')
        return struct.unpack_from(form, self.words, at)

    def value(self, form, at):
        return self.values(form, at)[0]

    def block(self, at, size):
        if at < 0 or size < 0 or at + size > len(self.words):
            raise ValueError(f'the object has no {size} bytes at {at}')
        return self.words[at:at + size]

    def pointer(self, at):
        """Where the pointer at ``at`` points, None when it holds none."""
        return self.value('I', at) if at in self.pointers else None

    def object(self, at, kind=None):
        """The offset of the object the pointer at ``at`` points to; ``kind`` is the type it must have."""
        target = self.pointer(at)
        if target is None or self.types.get(target - 4) is None:
            raise ValueError(f'no object at {at}')
        if kind and self.types[target - 4] != kind:
            raise ValueError(f'a {self.types[target - 4]} at {at} in place of a {kind}')
        return target - 4

    def text(self, at):
        target = self.object(at, 'string')
        return self.block(target + 8, self.value('I', target + 4)).decode('latin-1')


@dataclass(frozen=True)
class Joint:
    name: str
    parent: int     # -1: none. Joint 0 (``align``) moves the whole object, joint 1 (``prejoint``) carries the others


@dataclass
class Skeleton:
    name: str
    joints: tuple                                # of Joint, each behind its parent
    inverse_binds: np.ndarray = field(repr=False)   # (joints, 4, 4), of column vectors, metres: model to joint

    @property
    def parents(self):
        return [joint.parent for joint in self.joints]


@dataclass(frozen=True)
class Model:
    """A character's drawn part (``merc-ctrl``), whose surface the FR3 files hold under the same name."""
    name: str
    joints: int       # behind the first two, how many of the skeleton's the game computes for it (fewer in the distance)
    shapes: int       # blend shapes, so the length of a frame in a clip's blend-shape track


@dataclass
class Clip:
    name: str
    group: str        # the art group it belongs to, without ``-ag``
    slot: int         # its place there
    joints: tuple     # the names of the joints it moves, all of its skeleton
    speed: float      # frames in a 60th of a second
    first: float      # the number the artists gave its first frame, and their step from frame to frame
    step: float
    frames: int
    at: int = field(repr=False)            # of its compressed frames in the group's file
    shapes_at: int | None = field(repr=False)   # of its blend-shape track
    eyes: bool        # has a track for the eyes, not read here

    @property
    def rate(self):
        """Frames in a second."""
        return self.speed * 60

    @property
    def seconds(self):
        return (self.frames - 1) / self.rate


@dataclass
class ArtGroup:
    name: str
    elements: list                   # Skeleton, Model, Clip, or None for another kind and for an empty place
    object: _Object = field(repr=False)

    def of(self, kind):
        return [element for element in self.elements if isinstance(element, kind)]


# Offsets from the word that names the type, which the type definitions count from as well.

def _skeleton(o, at):
    name, count = o.text(at + 8), o.value('i', at + 12)
    places = [o.object(at + 32 + 4 * i, 'joint') for i in range(count)]
    numbers, joints, binds = {place: i for i, place in enumerate(places)}, [], np.zeros((count, 4, 4))
    for i, place in enumerate(places):
        parent = o.pointer(place + 12)
        parent = -1 if parent is None else numbers.get(parent - 4, count)
        if o.value('i', place + 8) != i or parent >= i:
            raise ValueError(f'the joints of {name} are out of order')
        joints.append(Joint(o.text(place + 4), parent))
        binds[i] = np.reshape(o.values('16f', place + 16), (4, 4)).T
    binds[:, :3, 3] /= METRE
    return Skeleton(name, tuple(joints), binds)


def _model(o, at):
    return Model(o.text(at + 8), o.value('i', at + 20), o.value('I', at + 60))


def _clip(o, at):
    name, count = o.text(at + 8), o.value('i', at + 12)
    speed, first, step = o.values('3f', at + 20)
    tracks = [o.object(at + 48 + 4 * i, 'joint-anim-compressed') for i in range(count)]
    control = o.pointer(at + 44)
    if control is None or not count:
        raise ValueError(f'the clip {name} has no frames')
    frames = o.value('I', control)
    if not frames or not 0 < speed < 100 or any(o.values('2h', track + 8) != (i, frames) for i, track in enumerate(tracks)):
        raise ValueError(f'the clip {name} is not valid')
    return Clip(name, o.text(at + 32), o.value('i', at + 36), tuple(o.text(track + 4) for track in tracks), speed, first,
                step, frames, control, o.pointer(at + 40), o.pointer(at + 4) is not None)


_READERS = {'art-joint-geo': _skeleton, 'merc-ctrl': _model, 'art-joint-anim': _clip}


def read(data):
    """The ``ArtGroup`` in the bytes of an object file."""
    o = _Object(data)
    if o.types.get(0) != 'art-group':
        raise ValueError(f'an object file with a {o.types.get(0)}, not an art group')
    elements = []
    for i in range(o.value('i', 12)):
        reader = None
        if o.pointer(32 + 4 * i) is not None:
            at = o.object(32 + 4 * i)
            reader = _READERS.get(o.types[at])
        elements.append(reader(o, at) if reader else None)
    return ArtGroup(o.text(8), elements, o)


def carrier(group, model):
    """The skeleton a model of ``group`` hangs on: the last one in front of it."""
    found = None
    for element in group.elements:
        if isinstance(element, Skeleton):
            found = element
        elif element is model:
            break
    return found


def fitting(group, clip):
    """The skeletons of ``group``, the one ``clip`` belongs to, that play it. Where several have its joints it is the
    one in front of it, with those in front of that which have no clip in between (the kinds of crate share one)."""
    fits = {id(s) for s in group.of(Skeleton) if tuple(j.name for j in s.joints) == clip.joints}
    before = group.elements[:next((i for i, e in enumerate(group.elements) if e is clip), 0)]
    found, passed = [], False
    for element in reversed(before):
        if isinstance(element, Clip):
            passed = bool(found)
        elif isinstance(element, Skeleton) and id(element) in fits:
            if passed:
                break
            found.append(element)
    return found[::-1] or [s for s in group.of(Skeleton) if id(s) in fits]
