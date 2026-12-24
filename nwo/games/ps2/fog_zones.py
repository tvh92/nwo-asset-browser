"""The gateways between which Ratchet & Clank's levels change their fog: Novalis, Rilgar, Nebula G34, Gaspar, Orxon and Quartu have them.

Lombyte (GPL-3.0), camera/update_camera_environment_from_regions.c, and OpenRAC (MIT; its port/, GPL-3.0-or-later), assets/world/gameplay.h and
rac1-ntsc/hand/functional/FUN_00212c28.c: while the camera is in a box, the fog runs from one side's to the other's along the box; outside
of all boxes it stays as it was last. A viewer's camera also jumps and starts anywhere. Then the nearest gateway in sight says on which side
it is, and without one the level's own fog holds; that part is this browser's.
"""
from __future__ import annotations

import struct

import numpy as np

SEEN = 70.0     # units: how far away a gateway still tells which side the camera is on
JUMP = 4.0      # a longer way from one picture to the next is not flown


class Zones:
    """``at(eye)``: the fog at a place, as ``world.settings`` has it. ``level``: the level's own; ``collision``: ``effects.Collision``."""

    def __init__(self, data, level, collision=None):
        self.level, self.collision, self.gates = level, collision, []
        self.now, self.last = level, None
        at = struct.unpack_from('<i', data, 0x80)[0]
        count = struct.unpack_from('<i', data, at)[0] if at > 0 else 0
        for i in range(count):
            row = at + 0x10 + count * 16 + i * 0x80
            flags, *colours = struct.unpack_from('<I4s4s', data, row + 0x50)
            if flags & 2:
                inward = np.frombuffer(data, '<f4', 16, row).reshape(4, 4).astype(np.float64)
                sides = np.frombuffer(data, '<f4', 8, row + 0x5C).reshape(2, 4).astype(np.float64)
                self.gates.append((inward, np.linalg.inv(inward)[3, :3], np.array([list(c[:3]) for c in colours], float), sides))

    def between(self, gate, share):
        """The fog a share of the way through a gateway."""
        _inward, _middle, colours, sides = self.gates[gate]
        near, thin, far, thick = sides[0] * (1 - share) + sides[1] * share
        more = int(share * 255)
        colour = [int(b * more + a * (255 - more)) >> 8 for a, b in zip(*colours)]
        return dict(colour=[c / 255.0 for c in colour], near=near, far=max(far, near + 0.01), near_keep=float(np.clip(1 - thin, 0, 1)),
                    far_keep=float(np.clip(1 - thick, 0, 1)))

    def _inside(self, eye):
        """(which gateway the place is in, how far through), or None."""
        for i, (inward, *_rest) in enumerate(self.gates):
            place = np.append(eye, 1.0) @ inward
            if (np.abs(place[:3]) <= 1).all():
                return i, float(place[0] + 1) / 2
        return None

    def _in_sight(self, eye):
        """(the nearest gateway with nothing in between, which of its ends the place is at), or None."""
        from nwo.games.ps2 import effects
        ways = np.array([middle - eye for _inward, middle, *_rest in self.gates])
        away = np.linalg.norm(ways, axis=1)
        for i in np.argsort(away):
            if away[i] > SEEN:
                return None
            if self.collision is not None:
                end = eye + ways[i]
                walls = self.collision.around(np.maximum(np.minimum(eye, end), 0), np.maximum(np.maximum(eye, end), 0))
                if effects.shares(eye[None], ways[i][None], walls, np.zeros(len(walls), int))[0] < 1:
                    continue
            return i, float((np.append(eye, 1.0) @ self.gates[i][0])[0] > 0)
        return None

    def at(self, eye):
        eye = np.asarray(eye, np.float64)
        if self.last is not None and np.array_equal(eye, self.last):
            return self.now
        jumped = self.last is None or np.linalg.norm(eye - self.last) > JUMP
        found, self.last = self._inside(eye), eye
        if found is None and jumped:
            found = self._in_sight(eye)
            self.now = self.level
        if found is not None:
            self.now = self.between(*found)
        return self.now


def zones(level, data, own):
    """The ``Zones`` of a level, or None. ``data``: its gameplay file; ``own``: its fog."""
    if level.game != 'rac1' or len(data) < 0x84:
        return None
    from nwo.games.ps2 import effects
    at = struct.unpack_from('<i', level.index, 0x14)[0]
    found = Zones(data, own, effects.Collision(level.block(at)) if at > 0 else None)
    return found if found.gates else None
