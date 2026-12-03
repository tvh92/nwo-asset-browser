"""Old-engine (Tools of Destruction, Quest for Booty) animation clips: decoding a moby's 0xF000 clips into sampled joint transforms.

Ported from ReLunacy (https://github.com/VELD-Dev/ReLunacy, GPL-3.0), by NefariousTechSupport, VELD-Dev and
contributors: ``Loading/Objects/AnimationMetadataOld.cs``, ``Loading/Readers/OldAnimationClipStorage.cs``,
``Loading/Readers/AnimationControlReader.cs``, ``Assets/Animations/AnimationPlayer.cs`` (``DecodeFramePose``) and
``Docs/reverse/tod_animations.md``.

A moby's clips are listed at its record +0x24: ``clip count`` (+0x16) main.dat pointers to 0x40-byte records of section
0xF000 (big-endian):

+0x02 u16 flags (bit 0 loop, bit 1 additive/partial, bit 2 packed), +0x04 u16 active joint count, +0x06 u16 frame count,
+0x08 name pointer, +0x14 float linear speed, +0x18 float frame rate, +0x1C root transform pointer, +0x20 control block
pointer, +0x24 frames pointer, +0x30 u16 control size, +0x32 u16 frame stride, +0x34 u16 reference value count, +0x36
u16 16-bit track count, +0x38 u16 8-bit track count.

The control block, laid out for the skeleton's joint count J (each part 16-byte aligned): J reference rotations (four
int16 quaternion components, x y z w), the reference values (int16), their masks, the 16-bit track masks, the 8-bit
track masks and the 8-bit tracks' int16 base values; an additive clip adds one blend byte per joint. A mask is an offset
into the game's 0x40-byte quantised pose record: joint = mask >> 6, channel = (mask >> 4) & 3 (0 rotation, 1 scale,
2 translation), component = (mask >> 2) & 3.

A frame is 0x10 bytes (not read) and the tracks: the int16 values, then (16-byte aligned) one signed byte per 8-bit
track, whose value is base + byte * 4. Frames are 0x10 + align16(stride) apart when packed, 0x10 + align128(stride)
otherwise; a looping clip stores one extra frame, its loop end point.

A joint's pose starts from the clip's reference rotation, the skeleton's reference translation (int16 x 3 at skeleton
+0x14) and the scale of its local bind; the reference values and then the frame's tracks overwrite single components.
Rotations are int16 / 32767, normalised; translations int16 / (0x8000 >> translation shift) and scales
int16 / (0x8000 >> scale shift), the shifts being skeleton bytes +0x12 and +0x10.

A clip with flag bit 1 is partial: its control block ends in one byte per joint, a blend weight (byte / 255), and
its tracks route like any clip's. Tools of Destruction, Quest for Booty and A Crack in Time store only 0 and 255; All
4 One, Full Frontal Assault and Into the Nexus also tenths (51, 76, 102, 127, 153, 178, 204, 229). The joints it
weights hold absolute local poses (near the same joints in full clips, tens of degrees from identity, so not additive
deltas). It plays over a base clip; which base the game picks is decided at run time and is not decoded.

Not applied: the per-frame root transforms (+0x1C, their composition order is not decoded) and the linear speed.

New engine (A Crack in Time and later; ReLunacy ``AnimationMetadataNew.cs``, ``NewAnimationClipStorage.cs`` and
``AnimationReader.ReadNewEngine``): a moby's clips are those of its animset (moby record +0x50, an id in assetlookup.dat
section 0x1D700), an IGHW in animsets.dat whose section 0xF000 holds one 0x60- or 0x40-byte record per clip, with the
fields above at the same offsets except +0x0C, a u16 frame remap table (logical frame -> stored frame; 0 for none), and
+0x1C, which is not a root transform pointer. Frames have no 0x10-byte prefix, are align16(stride) (packed) or
align128(stride) apart, and an 8-bit track's value is base + byte (not times 4).
"""
from __future__ import annotations

import numpy as np

CLIPS, CLIP_SIZE = 0xF000, 0x40
LOOPING, ADDITIVE, PACKED = 1, 2, 4


def _align(value, step):
    return (value + step - 1) // step * step


def clip_record(main, pointer, new_engine=False):
    slot, flags, bones, frames = main.unpack('HHHH', pointer)
    name_at = main.u32(pointer + 0x08)
    speed, fps = main.unpack('ff', pointer + 0x14)
    root, control, frames_at = main.unpack('III', pointer + 0x1C)
    control_size, stride, refs, n16, n8 = main.unpack('HHHHH', pointer + 0x30)
    remap = main.u32(pointer + 0x0C) if new_engine else 0
    return dict(pointer=pointer, slot=slot, flags=flags, active_bones=bones, frames=frames, new_engine=new_engine,
                remap=remap,
                name=main.string(name_at) if name_at else f'clip_{pointer:08X}', speed=speed, fps=fps, root=root,
                control=control, frames_at=frames_at, control_size=control_size, stride=stride, refs=refs, n16=n16,
                n8=n8, looping=bool(flags & LOOPING), additive=bool(flags & ADDITIVE), packed=bool(flags & PACKED))


def moby_clips(main, rec):
    """The clip records of a moby (its +0x24 list, in list order: the game's playback slots)."""
    rows = []
    for slot in range(rec['clip_count']):
        pointer = main.u32(rec['clip_list'] + 4 * slot)
        if pointer:
            rows.append(clip_record(main, pointer))
    return rows


def animset_clips(animset):
    """The clip records of a new-engine animset IGHW (section 0xF000, one record per clip)."""
    if CLIPS not in animset:
        return []
    section = animset.section(CLIPS)
    if section.length not in (0x40, 0x60):
        raise ValueError(f'Animset clip records are 0x{section.length:X} bytes, expected 0x40 or 0x60')
    return [clip_record(animset, section.offset + section.length * i, new_engine=True) for i in range(section.count)]


def frame_stride(clip):
    payload = _align(clip['stride'], 16) if clip['packed'] else _align(clip['stride'], 128)
    return payload if clip.get('new_engine') else 0x10 + payload


def partial_check(main, clip, skeleton, rest_scales):
    """Decode a partial clip; returns (joints it weights, joints it weights partly). Raises when a weight byte is not a
    tenth of 255 (51, 76, 102, ... as stored), the steps every partial of the six games uses."""
    _frames, blend = decode(main, clip, skeleton, rest_scales, partial=True)
    odd = sorted({int(b) for b in blend if abs(b / 25.5 - round(b / 25.5)) * 25.5 > 0.51})
    if odd:
        raise ValueError(f"clip '{clip['name']}': joint weight bytes {odd[:4]} are not tenths of 255")
    return int((blend > 0).sum()), int(((blend > 0) & (blend < 255)).sum())


def control_layout(joints, refs, n16, n8, additive):
    values = _align(joints * 8, 16)
    value_masks = _align(values + refs * 2, 16)
    masks16 = _align(value_masks + refs * 2, 16)
    masks8 = _align(masks16 + n16 * 2, 16)
    bases8 = _align(masks8 + n8 * 2, 16)
    end = _align(bases8 + n8 * 2, 16)
    return dict(values=values, value_masks=value_masks, masks16=masks16, masks8=masks8, bases8=bases8, blend=end,
                size=end + _align(joints, 16) if additive else end)


def _masks(main, at, count, joints, label):
    raw = np.frombuffer(main.data, '>u2', count, at).astype(np.int64)
    joint, channel, component = raw >> 6, (raw >> 4) & 3, (raw >> 2) & 3
    if count and ((raw & 3) != 2).any():
        raise ValueError(f'{label}: a track mask is not a pose-record value offset')
    if count and (joint.max() >= joints or channel.max() > 2 or ((channel > 0) & (component > 2)).any()):
        raise ValueError(f'{label}: a track routes outside the skeleton or into an unknown channel')
    return joint, channel, component


def decode(main, clip, skeleton, rest_scales, reference_only=False, partial=False):
    """Per frame, (rotation xyzw (J, 4), translation (J, 3), scale (J, 3)) float64 arrays of a non-additive clip.
    ``rest_scales`` (J, 3): the scale of each joint's local bind. ``reference_only``: one pose, the clip's reference
    pose without its frame tracks. ``partial``: also an additive/partial clip, read with the same routing; returns
    (frames, the u8 blend byte per joint)."""
    joints = len(skeleton['joints'])
    label = f"clip '{clip['name']}'"
    if clip['additive'] and not partial:
        raise ValueError(f'{label} is additive/partial; its composition is not decoded')
    layout = control_layout(joints, clip['refs'], clip['n16'], clip['n8'], clip['additive'])
    if layout['size'] != clip['control_size']:
        raise ValueError(f'{label}: control size 0x{clip["control_size"]:X}, the layout gives 0x{layout["size"]:X}')
    base = clip['control']
    rotation = np.frombuffer(main.data, '>i2', joints * 4, base).astype(np.float64).reshape(joints, 4)
    shifts = skeleton['shifts']
    position_scale = 1.0 / (0x8000 >> min(max(shifts['translation'], 0), 15))
    scale_scale = 1.0 / (0x8000 >> min(max(shifts['scale'], 0), 15))
    translation = skeleton['reference_translations'].astype(np.float64) * position_scale
    scale = np.array(rest_scales, np.float64).copy()
    pose = np.concatenate([rotation, scale, translation[:, :3]], axis=1)   # (J, 10): q xyzw, s xyz, t xyz
    column = np.array([[0, 1, 2, 3], [4, 5, 6, -1], [7, 8, 9, -1]])
    units = np.array([1.0, scale_scale, position_scale])

    def routed(joint, channel, component):
        return joint, column[channel, component], units[channel]
    values = np.frombuffer(main.data, '>i2', clip['refs'], base + layout['values']).astype(np.float64)
    ref_j, ref_c, ref_u = routed(*_masks(main, base + layout['value_masks'], clip['refs'], joints, label))
    pose[ref_j, ref_c] = values * ref_u
    j16, c16, u16 = routed(*_masks(main, base + layout['masks16'], clip['n16'], joints, label))
    j8, c8, u8 = routed(*_masks(main, base + layout['masks8'], clip['n8'], joints, label))
    base8 = np.frombuffer(main.data, '>i2', clip['n8'], base + layout['bases8']).astype(np.int64)
    stride = frame_stride(clip)
    offset8 = _align(clip['n16'] * 2, 16)
    new_engine = clip.get('new_engine', False)
    prefix, step8 = (0, 1) if new_engine else (0x10, 4)
    if new_engine and clip.get('remap'):
        stored_of = np.frombuffer(main.data, '>u2', clip['frames'], clip['remap']).astype(np.int64)
    else:
        stored_of = np.arange(clip['frames'], dtype=np.int64)
    stored = int(stored_of.max(initial=-1)) + 1 + (1 if clip['looping'] and not new_engine else 0)
    end = clip['frames_at'] + stored * stride
    if end > len(main.data):
        raise ValueError(f'{label}: its frames run past the file')
    out = []
    for frame in range(1 if reference_only else clip['frames']):
        at = clip['frames_at'] + int(stored_of[frame]) * stride + prefix
        current = pose.copy()
        if clip['n16'] and not reference_only:
            current[j16, c16] = np.frombuffer(main.data, '>i2', clip['n16'], at).astype(np.float64) * u16
        if clip['n8'] and not reference_only:
            delta = np.frombuffer(main.data, 'i1', clip['n8'], at + offset8).astype(np.int64)
            current[j8, c8] = ((base8 + delta * step8 + 0x8000) % 0x10000 - 0x8000).astype(np.float64) * u8
        q = current[:, 0:4] / 32767.0
        length = np.linalg.norm(q, axis=1, keepdims=True)
        q = np.where(length > 1e-9, q / np.maximum(length, 1e-12), np.array([0.0, 0.0, 0.0, 1.0]))
        if not (np.all(np.isfinite(current)) and np.abs(current[:, 4:7]).max(initial=0) <= 128):
            raise ValueError(f'{label}: frame {frame} is not finite or has an implausible scale')
        out.append((q, current[:, 7:10].copy(), current[:, 4:7].copy()))
    if partial:
        blend = (np.frombuffer(main.data, 'u1', joints, base + layout['blend']).copy() if clip['additive']
                 else np.full(joints, 255, np.uint8))
        return out, blend
    return out
