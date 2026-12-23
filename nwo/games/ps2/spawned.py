"""The objects Ratchet & Clank's levels make when they start, besides those their gameplay files place: where they stand and how they
move, without running the game.

Written by hand from Lombyte's decompilation of this very disc (https://github.com/lombyte-project/Lombyte, GPL-3.0); the
comments name its files, from ``src/overlays/``.
"""
from __future__ import annotations

GADGEBOT = 857


def on_ground(r, things):
    """[(object, its place put on the ground below it)] of objects whose code does so when they start. ``r``: ``glows.Reader``."""
    found = []
    for thing in things:
        x, y, z = thing['position']
        ground = r.collision.highest(x, y, z + 1.0, z - 4.0) if r.collision else None
        found.append((thing, (x, y, z if ground is None else ground)))
    return found
