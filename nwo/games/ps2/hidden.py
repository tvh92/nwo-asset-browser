"""Which placed objects of a Ratchet & Clank (2002) level the game hides when the level starts, and shows later.

The game keeps such an object where the level places it, but does not draw it until something happens: Ratchet comes near, a race or a
fight begins, a mission is done. Found from the settings each object carries and what its class's code does with them at the start:
Lombyte (R&C 1 decompiled, GPL-3.0; https://github.com/lombyte-project/Lombyte), ``src/overlays``; every rule names its file there. ``LISTED`` holds
the few that no setting tells: those were seen hidden while the level's own program ran from its start.

Not counted: what is only out of reach. Some objects are drawn only while Ratchet or the camera is inside a box
(shared/props/moby_state_trigger.c, class 258, and the boxes of the sentry-bots, robot dogs and troopers); from another start they
would show. ``never``: objects whose model the game draws at no time.

Some objects are not even loaded at first: a word of the placement keeps them for when the mission they belong to is done
(shared/world/load_level_gameplay.c). They count as hidden too.
"""
from __future__ import annotations

import struct

import numpy as np

from nwo.games.ps2 import liquids


def _int(o, at, layout='i'):
    return struct.unpack_from('<' + layout, o['settings'], at)[0]


MISSION_ON, MISSION_DONE = 1, 2   # of a placement's ``load``: it is there until its mission is done, and from then on


def later(o):
    """One that the level loads only once its mission is done."""
    return o.get('load', 0) & (MISSION_ON | MISSION_DONE) == MISSION_DONE


def always(_room, _o):
    return True


def set_to(at, layout='i'):
    """One whose setting there is not 0."""
    return lambda _room, o: _int(o, at, layout) != 0


def names(at):
    """One whose setting there names something: not negative."""
    return lambda _room, o: _int(o, at) >= 0


def until_inside(at):
    """One that waits for Ratchet to be in a box; the level may start with him in it."""
    def rule(room, o):
        box = _int(o, at)
        return box >= 0 and not (room.start is not None and room.inside(np.array([room.start]), box)[0])
    return rule


def until_within(waits, at):
    """The same for the outline of a path, seen from above; without one it goes at once."""
    def rule(room, o):
        path = _int(o, at)
        return waits(room, o) and (path < 0 or room.start is None or not within(room.path(path)[:, :2], room.start))
    return rule


def within(corners, spot):
    """Whether a spot is inside an outline."""
    x, y = spot[:2]
    one, two = corners, np.roll(corners, -1, 0)
    crosses = (one[:, 1] > y) != (two[:, 1] > y)
    with np.errstate(divide='ignore', invalid='ignore'):
        at = (two[:, 0] - one[:, 0]) * (y - one[:, 1]) / (two[:, 1] - one[:, 1]) + one[:, 0]
    return bool((crosses & (x < at)).sum() % 2)


def waiting_shark(_room, o):
    """l02/mobys/sand_shark.c: one that leaps from another's place, or that waits for one."""
    return _int(o, 0x26C) >= 0 or _int(o, 0x278) < 0 <= _int(o, 0x258)


def closed_stop(room, o):
    """shared/vehicles/taxi_path.c, l16/mobys/taxi.c: a taxi at a stop that opens later."""
    stops = [box for box in struct.unpack_from('<5i' if o['number'] == 998 else '<3i', o['settings'], 0x80)]
    at = [i for i, box in enumerate(stops) if box >= 0 and np.linalg.norm(room.box(box)[0][3, :3] - o['position']) < 1]
    return bool(at) and (at[-1] == 2 if o['number'] == 998 else at[-1] != 2)


def dormant(_room, o):
    """shared/enemies/large_amoeboid.c: 20 units down, unless it starts active or is the part of another."""
    return _int(o, 0x230) == 0 and _int(o, 0x258) == 0


def passenger(room, o):
    """shared/enemies/blarg_elite_commando.c: one that comes with a transport is not there before it."""
    if _int(o, 0x128) == 0:
        return False
    ships = [ship for ship in room.objects if ship['number'] == 1356 and o['index'] in struct.unpack_from('<4i', ship['settings'], 0xC0)]
    return all(transport(room, ship) for ship in ships)


def second_time(at):
    """shared/props/gold_weapon_case.c: what is sold only when the game is played again after its end; those of odd numbers always are."""
    return lambda _room, o: _int(o, at) >= 0 and _int(o, at) % 2 == 0


transport = until_within(names(0xD8), 0xD4)   # shared/enemies/armed_transport.c: one on a path

RULES = {
    # what a level is made of
    730: always, 790: always,                                    # l01: the front of Agnogg's ship, for its scene
    666: until_inside(0x170), 688: until_inside(0x170),          # l01/mobys/stationary_ship.c, bomber_jet.c
    1012: always, 816: always,                                   # l03/mobys/rail_lift.c, taxi.c
    1139: always,                                                # shared/props/hoverboard_ring.c
    998: closed_stop, 1410: closed_stop,
    424: names(0x80),                                            # l08/mobys/shuttle.c
    726: until_inside(0xCC), 1141: until_inside(0xCC),           # shared/props/novalis_elevator.c
    1319: set_to(0x88), 1843: set_to(0x88),                      # l11/ and l17/mobys/blarg_ship.c
    318: names(8),                                               # l11/mobys/teleporter.c
    1135: lambda _room, o: _int(o, 0x38) == 0 or _int(o, 0x3C) != 0,   # shared/props/teleporter.c; the second: as ``second_time``
    304: second_time(0x40), **{number: second_time(0x40) for number in range(1456, 1466)},
    680: set_to(0x18),                                           # l13/mobys/controller_linked_gate.c
    1973: always,                                                # shared/vehicles/background_ship_2.c: not while Clank is played
    642: always,                                                 # l04/mobys/leaf.c: falls, from no size, near Ratchet
    758: lambda _room, o: _int(o, 0x30) != -1 or _int(o, 0x3C) != -1,   # shared/props/swingshot_versatarget.c
    1417: until_inside(0xC4), 903: until_inside(0xCC),           # l14/mobys/flying_car.c, path_mover.c
    921: set_to(0x8C),                                           # l14/mobys/rocket_strike_fighter.c
    654: lambda _room, o: _int(o, 0xC) == -1,                    # l16/mobys/test_dummy_challenge.c
    388: always, 1355: always,                                   # l13/mobys/qwarks_starfighter.c, l18/mobys/drek_fight_missile.c
    # who lives there, and what lies about
    501: lambda _room, o: o.get('mission', -1) >= 0 and _int(o, 0xF8) > 0,   # shared/pickups/crate.c: after that many tries at its mission
    1202: set_to(0x1DC),                                         # l10/mobys/toxic_crab.c: not while Clank is played
    1818: always,                                                # shared/enemies/sandmouse.c
    23: always, 750: lambda _room, o: _int(o, 0) == 0,           # l11/mobys/pokitaru_pickup.c, shared/pickups/infobot.c
    28: lambda _room, o: _int(o, 0x288) != 0 or o['settings'][0x24A] != 0,   # shared/enemies/plasmabot.c
    31: always, 211: always, 923: always,                        # l14/mobys/minibomber.c, racer.c, bolt_thief.c
    35: set_to(0x64), 580: waiting_shark,                        # l05/mobys/sharkigator.c
    111: always, 1229: always,                                   # l13/mobys/blarg_space_fighter.c, l10/mobys/blarg_ship.c
    233: set_to(0x1A4), 491: always,                             # l15/mobys/helicopter.c, ultramech_unlimited.c
    238: lambda _room, o: _int(o, 0x2BC) != 0 or _int(o, 0x28C) != 0,   # l12/mobys/hoven_anklebiter.c: asleep, or about to leap
    294: set_to(0x268, 'b'), 326: always,    # l12/mobys/blarg_trooper.c, blarg_helicopter.c
    253: lambda _room, o: _int(o, 0x140) > 0 or _int(o, 0x144) > 0,   # l08/mobys/bomber_tank.c
    541: always, 556: always, 1401: names(0xD8),                 # l16/mobys/test_dummy.c, test_dummy_on_hoverboard.c, bolt_thief.c
    568: always, 1422: always, 1906: always,                     # l18/mobys/drek_boss_mine.c, drek_final_boss_robot.c, gadgebot.c
    638: passenger, 1356: transport,
    717: always,                                                 # l05/mobys/skid_mcmarx.c
    827: lambda _room, o: _int(o, 0x200, 'h') != 0 or _int(o, 0x202, 'h') != 0,   # shared/enemies/frog.c: in a crate, or to come
    572: dormant, 865: dormant, 866: dormant,
    1246: lambda _room, o: _int(o, 0x238) == 0 and _int(o, 0x254) >= 0,   # l11/mobys/puffoid.c
}
RULES[803] = RULES[758]

# {class: where its settings name groups it hides}: l06/mobys/countdown_sequence.c and alien_queen.c, l13/mobys/fighter_jet.c,
# l15/mobys/codebot_slot.c, l16/mobys/gadgetron_ceo.c (the arena's courses)
# l18/mobys/drek_final_boss_robot.c and shared/enemies/spawner.c (the enemies it holds back).
GROUPS = {1108: (4, 8), 1051: (0xF4,), 69: (0x11C, 0x13C), 1430: range(0x20, 0x80, 4), 1455: range(0x60, 0xA0, 4),
          1422: (0x204, 0x208, 0x20C), 1885: (0x94,)}

# {class: where its settings name single objects that go with it}
LINKS = {1417: (0xA0,), 921: (0x8C,)}

# {class: where its settings name single objects it hides}: l06/mobys/elevator.c, the Clank that a player controls there; what
# shared/enemies/bomb_spawner.c and l12/mobys/homing_mine_spawner.c send out one by one.
OTHERS = {1061: (0x6C,), 455: range(0xE8, 0x118, 4), 1281: range(0xC0, 0xF0, 4)}

# {level: {class: which rows of the table}}: seen hidden at the start of the running level, with no setting that says so.
LISTED = {
    1: {459: (310, *range(313, 322), *range(323, 328), 331, 332, 333)},   # l01/mobys/birdbot.c: those over half a unit above the ground
    6: {857: range(551, 555), 1051: (626,)},                              # gadgebots and the alien queen
    13: {228: range(378, 383)},                                           # health that lies in crates
    14: {758: (365, 367, 373, 376), 803: range(424, 438)},                # the targets of group 33
    15: {419: (433,)}, 18: {419: (52,)},                                  # Giant Clank, before he is controlled
}

# Classes whose model is never drawn: their code hides it and draws something else, or nothing. Most are the seas, pools and sparks
# that ``liquids`` and ``glows`` make. Others take themselves out of the level at once: l04/mobys/transport_ship.c,
# shared/cutscenes/fred_1.c and class 482, as seen in the running Kalebo III.
NEVER = frozenset({19, 78, 471, 533, 831, 902, 941, 943, 944, *range(948, 956), 958, 961, 962, *range(967, 972), 982, 1156, 1158, 1263, 1378,
                   1387, 1393, 1402, *range(1405, 1410), 1426, 1432, 1567, 482, 484, 838, 915, 916, 917, 1067})


def placed(room):
    """The rows of the objects of an ``ambient.Room`` that are hidden at the start and shown later."""
    if room.level.game != 'rac1':
        return frozenset()
    found = set(sum((tuple(rows) for rows in LISTED.get(room.number, {}).values()), ()))
    for o in room.objects:
        number = o['number']
        try:
            if later(o):
                found.add(o['index'])
                continue          # and so hides nothing itself
            waits = number in RULES and RULES[number](room, o)
            if waits:
                found.add(o['index'])
                found |= {_int(o, at) for at in LINKS.get(number, ()) if _int(o, at) >= 0}
            found |= {_int(o, at) for at in OTHERS.get(number, ()) if _int(o, at) >= 0}
            if number in GROUPS:
                groups = {_int(o, at) for at in GROUPS[number]} - {-1, 0}
                found |= {other['index'] for other in room.objects if other['group'] in groups}
        except (ValueError, struct.error, IndexError):
            continue          # one whose settings are not as its class has them shows, as the level places it
    return frozenset(i for i in found if i < len(room.objects) and not never(room.objects[i]))


def never(o):
    number = o['number']
    return (number in NEVER or o.get('far') == 0                         # drawn from no distance at all, like Veldin's barrier
            or number == 8 and o['settings'][0x1B6] != 0                 # the one that only counts the others
            or number == 427 and min(_int(o, 0xE0), _int(o, 0xE4)) < 0)  # l04/mobys/blarg_trooper.c: one without paths
