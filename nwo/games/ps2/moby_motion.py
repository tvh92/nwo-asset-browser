"""How the mobys a PS2 level places stand and move: which sequence of its class one plays, whether it repeats, and the clip
``nwo.levels.level_motion`` plays.

The discs name no idle. The games put every moby on its class's sequence 0 at its first key, and step it 60 times a second
around and around until the class's update function says otherwise: Ratchet & Clank's ``init_moby_instance`` and
``update_visible_mobys`` in Lombyte (https://github.com/lombyte-project/Lombyte, GPL-3.0), Deadlocked's constructor in rac4-decomp
(``src/pal/game/0046C320.c``). The two games between them are taken to do the same. Three things tell what follows:

- the level program's class table (``updates``) names a class's update function. A class without one keeps sequence 0;
- ``KEEPS`` and ``STARTS``, read from Lombyte's C of Ratchet & Clank's classes: those whose code never changes their
  animation, and those whose first state sets a sequence whatever the placed record says;
- for any other class sequence 0 is assumed. Where it does not run back into its start (``closes``) it is a door that opens or
  a fall rather than an idle, and the moby holds its first key.
"""
from __future__ import annotations

import struct

import numpy as np

from nwo.games.ps2 import anim, moby

CLASS_TABLE = 3        # the level program's fourth record, lvl.vtbl: a class number, its update function and a table each
MOST_FRAMES = 240      # sampled frames of a clip; a longer one is sampled more thinly
TURN_KEYS, MOST_TURNING = 24, 480   # sampled frames a round of a joint that turns, and of the whole clip then
LONGEST_TURNING = 30.0   # seconds of such a clip
STILL = 1e-4           # a clip that moves no joint by more is a pose
JUMP, TURN, MOVE = 2.5, 30.0, 0.5   # see ``closes``: times the largest step, degrees, model units
GAME, CODE, ASSUMED, HELD = 'class without code', "its code's start", 'assumed', 'held: it does not run back into its start'
TURNED = 'assumed, and turned by its code'
RUNS, STANDS = 'as the running level has it', 'held, as the running level has it'
KEEPS = {'rac1': frozenset((
    35, 38, 90, 99, 233, 326, 336, 417, 447, 466, 480, 485, 488, 490, 493, 494, 495, 712, 726, 750, 758, 774, 795, 816, 835, 851, 890,
    903, 924, 998, 1012, 1110, 1172, 1190, 1259, 1283, 1377, 1410, 1455, 1474))}
STARTS = {'rac1': {52: 1, 133: 0, 193: 2, 252: 0, 491: 0, 578: 0, 623: 0, 749: 1, 918: 0, 1023: 2, 1075: 1, 1105: 1, 1109: 2,
                   1130: 1, 1144: 1, 1199: 3, 1229: 0, 1231: 0, 1445: 2, 1454: 1,
                   432: 1,   # l04/mobys/eudora_bridge.c: out, as its crank leaves it
                   531: 1, 532: 1, 533: 1}}   # Ratchet's ship: closed, as the running levels have it


def updates(program):
    """The class numbers a level program (the level data's overlay) has an update function for. The game leaves a class its
    table does not list, or lists without one, alone."""
    at, records, found = 0, [], set()
    while at + 16 <= len(program) and len(records) <= CLASS_TABLE:
        size = struct.unpack_from('<I', program, at + 4)[0]
        if not size or at + 16 + size > len(program):
            break
        records.append((at + 16, size))
        at += 16 + size
    if len(records) <= CLASS_TABLE:
        raise ValueError('the level program has no class table')
    start, size = records[CLASS_TABLE]
    for number, update, _table in struct.iter_unpack('<iII', program[start:start + size // 12 * 12]):
        if number == -1:
            break
        if update:
            found.add(number)
    return found


def choice(game, number, slots, code):
    """(slot, whose choice) of the sequence a placed moby is shown in. ``slots``: those its class holds; ``code``: whether
    the class has an update function."""
    if not code:
        return slots[0], GAME
    start = STARTS.get(game, {}).get(number)
    if start in slots:
        return start, CODE
    return slots[0], CODE if number in KEEPS.get(game, ()) else ASSUMED


def closes(sequence, unit=1.0):
    """Whether a sequence runs back into its start: the step from its last key to its first turns no joint by over ``JUMP``
    times the largest turn between two keys, and moves none so, unless the step is small. ``unit``: a packed unit's size."""
    turns, moves = sequence.rotations, np.nan_to_num(sequence.translations) * unit

    def step(a, b):
        cosine = np.clip(np.abs((turns[a] * turns[b]).sum(-1)), 0, 1)
        return 2 * np.degrees(np.arccos(cosine)).max(), np.linalg.norm(moves[a] - moves[b], axis=-1).max()
    if len(turns) < 2:
        return True
    turn, move = step(slice(None, -1), slice(1, None))
    last_turn, last_move = step(-1, 0)
    return not (last_turn > TURN and last_turn > JUMP * turn or last_move > MOVE and last_move > JUMP * move)


def thinned(matrices, most=MOST_FRAMES):
    """At most ``most`` evenly spaced frames of a repeating clip."""
    count = len(matrices)
    if count <= most:
        return matrices
    at = np.arange(most) * count / most
    first = at.astype(int)
    share = (at - first)[:, None, None, None]
    return matrices[first] * (1 - share) + matrices[(first + 1) % count] * share


def sphere(data, at, scale):
    """(centre and radius) of a sphere record, in Y-up model units; the first 16 bytes of a sequence are its own."""
    x, y, z, radius = np.array(struct.unpack_from('<4f', data, at)) * scale / moby.UNITS
    return tuple(float(v) for v in (y, z, x, radius))


def posed(part, skin):
    """The part under (J, 4, 4) or (J, 3, 4) joint matrices; its normals keep the length the matrices give them."""
    blend = np.einsum('vk,vkij->vij', part['weights'] / 256.0, skin[part['joints']])
    return dict(part, positions=np.einsum('vij,vj->vi', blend[:, :3, :3], part['positions']) + blend[:, :3, 3],
                normals=np.einsum('vij,vj->vi', blend[:, :3, :3], part['normals']))


class Pose:
    """How a class's parts are shown: ``parts`` in the pose they start in; ``bind`` the same in the bind pose with
    the joints of ``clip``; ``clip`` (F, J, 3, 4) and ``rate``, None for one that stands still; ``slot`` and ``whose``;
    ``sphere`` the centre and radius the game measures it by, in model units: its sequence's, else its class's;
    ``others`` {slot: (its frames like ``clip``, its ticks)}; ``used`` which of the skeleton's joints those of ``clip`` are, ``parents`` and
    ``places`` (J, 3) those of the whole skeleton, in the first frame."""

    def __init__(self, parts):
        self.parts, self.bind, self.clip, self.rate, self.slot, self.whose = parts, parts, None, 0.0, None, ''
        self.sphere, self.others = None, {}
        self.used = self.parents = self.places = None

    def note(self):
        return '' if not self.whose else f' · seq_{self.slot:02d} ({self.whose})'


def turning(fps, q, t, s, turns):
    """``anim.pose``'s keys with joints that the class's code turns on top of its sequence. ``turns``: [(joint, axis in the games'
    axes, radians a second)]. The sequence repeats until each has come round nearly whole times, and its speed gives the rest."""
    count, rates = len(q), [abs(rate) for _joint, _axis, rate in turns]
    seconds = count / fps if count > 1 else 2 * np.pi / rates[0]
    longest = max(1, round(LONGEST_TURNING / seconds))

    def off(laps):
        """The largest share by which the clip's length changes a joint's speed."""
        turned = [rate * seconds * laps / 2 / np.pi for rate in rates]
        return max(abs(max(1, round(whole)) / whole - 1) for whole in turned)
    laps = next((n for n in range(1, longest + 1) if off(n) < 0.03), None) or min(range(1, longest + 1), key=off)
    seconds *= laps
    rounds = [max(1, round(rate * seconds / 2 / np.pi)) for rate in rates]
    keys = min(max(count * laps if count > 1 else 1, TURN_KEYS * max(rounds)), MOST_TURNING)
    at = np.arange(keys) * laps * count / keys
    first, share = at.astype(int), (at - at.astype(int))[:, None, None]
    first, after = first % count, (first + 1) % count
    near = np.where((q[first] * q[after]).sum(-1, keepdims=True) < 0, -q[after], q[after])
    q = q[first] * (1 - share) + near * share
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    t, s = (v[first] * (1 - share) + v[after] * share for v in (t, s))
    for (joint, axis, rate), whole in zip(turns, rounds):
        angle = np.arange(keys) / keys * whole * np.pi * np.sign(rate)
        turn = np.zeros((keys, 4))
        turn[:, list(moby.AXES).index(axis)], turn[:, 3] = np.sin(angle), np.cos(angle)
        q[:, joint] = _product(q[:, joint], turn)
    return keys / seconds, q, t, s


def _product(a, b):
    """Of quaternions (n, 4), xyzw."""
    (ax, ay, az, aw), (bx, by, bz, bw) = a.T, b.T
    return np.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], -1)


def pose(parts, blob, game, number=None, code=True, sequence=None, moving=True, turns=(), others=(), idle=None):
    """The ``Pose`` of a class. ``sequence``: (data, offset, slot) of one kept outside the class (Ratchet's). ``moving``
    False: only its first key. ``turns``: what ``turning`` adds. ``others``: more slots, which some of its instances play. ``idle``: (slot,
    whether it runs), as a running level had it."""
    from nwo.games.ps2 import hooks
    out, skeleton = Pose(parts), moby.skeleton(blob, game)
    out.sphere = sphere(blob, moby.SPHERE, moby.header(blob)['scale'])
    offsets = dict(anim.sequence_offsets(blob)) if skeleton else {}
    if skeleton is None or not (offsets or sequence):
        return out
    if offsets:
        out.slot, out.whose = choice(game, number, sorted(offsets), code)
        if idle and idle[0] in offsets:
            out.slot, out.whose = idle[0], RUNS if idle[1] else STANDS
        data, at = blob, offsets[out.slot]
    else:
        (data, at, out.slot), out.whose = sequence, ASSUMED
    out.sphere = sphere(data, at, moby.header(blob)['scale'])
    keys = anim.read(data, at, len(skeleton['joints']), game, skeleton['inherits'])
    more = {slot: anim.read(blob, offsets[slot], len(skeleton['joints']), game, skeleton['inherits']) for slot in others if slot in offsets}
    rig = anim.rig(skeleton, sorted({joint for read in (keys, *more.values()) for joint in anim.own_joints(read, skeleton['joints'])}))
    if rig['helpers']:
        parts = [hooks._onto_scale_joints(part, rig['helpers']) for part in parts]
    fps, q, t, s = anim.pose(keys, rig)
    if not moving or out.whose == STANDS:
        q, t, s = q[:1], t[:1], s[:1]
    if turns:
        if not moving or out.whose == ASSUMED and not closes(keys, skeleton['scale'] / moby.UNITS):
            q, t, s = q[:1], t[:1], s[:1]
        fps, q, t, s = turning(fps, q, t, s, turns)
        out.whose = out.whose if out.whose != ASSUMED else TURNED
    parents = [j['parent'] for j in rig['joints']]
    worlds = anim.worlds(q, t, s, parents)
    skin = worlds @ rig['inverse_binds']
    if not np.isfinite(skin).all():
        raise ValueError('its pose is not finite')
    out.parts = [posed(part, skin[0]) for part in parts]
    used = np.unique(np.concatenate([part['joints'][part['weights'] > 0] for part in parts]))
    skin = skin[:, used, :3]
    if np.abs(skin - skin[:1]).max() <= STILL:
        out.whose, skin = '', skin[:1]
    elif out.whose == ASSUMED and not closes(keys, skeleton['scale'] / moby.UNITS):
        out.whose, skin = HELD, skin[:1]
    if len(skin) < 2 and not more:
        return out
    numbers = np.zeros(len(rig['joints']), np.int64)
    numbers[used] = np.arange(len(used))
    out.bind = [dict(part, joints=np.where(part['weights'] > 0, numbers[part['joints']], 0)) for part in parts]
    out.clip = thinned(skin, MOST_TURNING if turns else MOST_FRAMES)
    out.rate = len(out.clip) * fps / len(skin)
    out.used, out.parents, out.places = used, parents, worlds[0, :, :3, 3]
    for slot, read in more.items():
        _fps, q, t, s = anim.pose(read, rig)
        frames = (anim.worlds(q, t, s, parents) @ rig['inverse_binds'])[:, used, :3]
        out.others[slot] = thinned(frames), max(read.ticks, 1.0)
    return out


__all__ = ['Pose', 'choice', 'closes', 'pose', 'posed', 'thinned', 'updates']
