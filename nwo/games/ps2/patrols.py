"""How the enemies and animals of Up Your Arsenal move while Ratchet is far away: the counterpart of ``roamers``, whose movements it uses.

Here the numbers are measured, not read from the code: speeds, turns, how long a walk and a rest last and how far they stray come from half a
minute of every level running (USA disc, SCUS_973.53), and the word of their settings that names their path is the one whose path they keep to.
Scoutbots (7132), Tyhrranoids (5821) and fireflies (6619) keep to no path, also where their settings name one (next to a distance, so
probably an area to notice Ratchet in). Which of them go by themselves is measured too: the ``roams`` lines of ``data/rac3.starts``.
"""
from __future__ import annotations

from nwo.games.ps2 import later, walkers
from nwo.games.ps2.roamers import SPIN, SPIN2, STEP, STEP2, _own, _set, flutter, paces, wanders


def _pace(most, gain, turn, spin):
    """Units a second and a second squared, degrees a second squared and a second."""
    return dict(most=most * STEP, gain=gain * STEP2, turn=turn * SPIN2, spin=spin * SPIN, starts=False)


def _strays(walk, idles, most, gain, turn, radius, waits, **more):
    """``wanders``; one that stands on scenery the level's collision leaves out, such as a lift, stays where it is."""
    rule = wanders(walk, idles, most * STEP, turn * SPIN, radius, waits, gain=gain * STEP2, **more)
    return lambda room, o: walkers.stands(o, idles[0]) if walkers.Floor(room, 1.0, 2.0)(*o['position']) is None else rule(room, o)


def many_eyed(room, o):
    """Class 6969: to and fro on its path; where its level has it play sequence 24, it floats on its spot."""
    if room.starts.idles.get(o['number'], (0,))[0] == 24:
        return later.swings((later.UP, 0.3, 3.1415927, 0.0))(room, o)
    return paces(2, (), 0x384, **_pace(3.5, 25, 1600, 480))(room, o)


def saucer(room, o):
    """Class 6317 (level 9): along its path and back with a rest at both ends, or rocking on its spot."""
    if _set(o, 0x300) < 0:
        return later.swings((later.UP, 0.19, 2.6179939), rock=(0.157, 0.8726646, 0.1745329))(room, o)
    return paces(0, (1,), 0x300, flies=True, **_pace(4.0, 6, 1530, 480))(room, o)


ROAMS = {
    7132: _strays(3, (1,), 2.5, 7.5, 60, 6.5, (150, 265)), 5821: _strays(3, (1, 2), 1.5, 5.5, 100, 5.0, (300, 530)),
    5805: _strays(5, (1, 2), 2.6, 12, 80, 5.0, (240, 500)),
    6505: _strays(0, (1,), 2.0, 6.5, 270, 4.0, (300, 515), pause=300), 6503: _strays(0, (4,), 4.0, 14, 300, 5.0, (495, 505), pause=330),
    5861: paces(2, (1,), 0x300, **_pace(2.0, 6, 1530, 480)), 6306: paces(8, (2,), 0x2F8, **_pace(6.0, 28, 3000, 660)),
    5669: paces(4, (), 0x390, **_pace(2.6, 20, 3000, 500)), 6317: saucer,
    5657: paces(6, (1,), 0x950, **_pace(2.0, 8, 4000, 360)), 6969: many_eyed,
    6619: flutter(None, None, 1, reach=5.0, most=6.0, gain=30.0, spin=360.0),
}
RULES = {number: _own(rule) for number, rule in ROAMS.items()}

__all__ = ['RULES']
