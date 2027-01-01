"""What the placed objects of a Going Commando or Up Your Arsenal level do while nobody plays: which ones the game hides at first, where the others stand, what
they play, and how the ones that go by themselves move.

Two sources. ``data/<game>.starts`` says for each level what its running program makes of the placed objects: rows of the level's own table that
are hidden, that stand elsewhere, that have another size, colour or sequence. It was measured with every object's code run once, on the USA discs
(Going Commando's v2.00); a level whose table is another (``Starts.known``) gets none of it. The movements are rules (``RULES`` for Going Commando,
``arsenal`` for Up Your Arsenal), read as disassembly from the
level programs of that disc or, for swings and turns on the spot, fitted to the running objects: those come out to a thousandth of a unit.

What the browser adds is said where it is added: random starts are drawn from a fixed seed, and what never comes round is made to.
Coordinates are the games': Z up, front +X, turns in radians about X, Y and Z.
"""
from __future__ import annotations

import math
import struct
import zlib
from dataclasses import replace

import numpy as np

from nwo.games.ps2 import ambient, kinds, liquids, world
from nwo.games.ps2.source import DATA

TICK, TURN = ambient.TICK, ambient.TURN
PATHS_2 = 0x78                      # the gameplay file's word that points to its paths
SHIPS = (2480, 2487, 2835, 2837, 3372, 4733, 4747, 4752, 4928, 4939)
SHIPS_3 = (6776, 7238, 7241, 7245, 7246, 7303, 7572)      # Up Your Arsenal's
SWIMMERS = 2155, 2157
FLEET = frozenset((*SHIPS, *SHIPS_3))
GAMES = ('rac2', 'rac3')


# -- what the running levels showed ------------------------------------------------------------------------

def rows_of(text):
    """The numbers of '3 7-9'."""
    found = []
    for part in text.split():
        first, _dash, last = part.partition('-')
        found.extend(range(int(first), int(last or first) + 1))
    return found


def table_code(gameplay):
    """What tells a level's table of placed objects from another disc's."""
    word, size, *_rest = world._MOBYS['rac2']
    return zlib.crc32(world._table(gameplay, word, size).tobytes())


class Starts:
    """A level's part of ``data/<game>.starts``: ``hidden`` rows; ``roams``: the rows that go by themselves (``roamers``); ``places`` {row: (offset, rotation or None)}; ``sizes`` {row: factor};
    ``colours`` {row: (r, g, b)}; ``plays`` {row: slot}; ``idles`` {class: (slot, whether it runs)}; ``makes`` {(class, slot): [(size, place and turns)]}:
    what the level's code makes that stays where it is (``attached``)."""

    def __init__(self, level):
        self.hidden, self.places, self.sizes, self.colours, self.plays, self.idles, self.known = frozenset(), {}, {}, {}, {}, {}, False
        self.roams, self.makes = frozenset(), {}
        if level.game not in GAMES:
            return
        lines, own = (DATA / f'{level.game}.starts').read_text(encoding='utf-8').splitlines(), False
        for line in lines:
            what, _space, rest = line.partition(' ')
            if what == 'level':
                number, code = rest.split()
                own = int(number) == level.number
                self.known |= own and int(code, 16) == table_code(level.gameplay())
            elif own and self.known:
                self._take(what, rest)

    def _take(self, what, rest):
        if what == 'hidden':
            self.hidden = frozenset(rows_of(rest))
        elif what == 'roams':
            self.roams = frozenset(rows_of(rest))
        elif what == 'idle':
            number, slot, runs = rest.split()
            self.idles[int(number)] = int(slot), runs == 'runs'
        elif what == 'makes':
            number, slot, *numbers = rest.split()
            self.makes.setdefault((int(number), int(slot)), []).append([float(v) for v in numbers])
        elif what == 'place':
            row, *numbers = rest.split()
            numbers = [float(v) for v in numbers]
            self.places[int(row)] = numbers[:3], tuple(numbers[3:]) or None
        elif what in ('size', 'colour', 'plays'):
            value, _space, rows = rest.partition(' ')
            value = float(value) if what == 'size' else tuple(bytes.fromhex(value)) if what == 'colour' else int(value)
            {'size': self.sizes, 'colour': self.colours, 'plays': self.plays}[what].update(dict.fromkeys(rows_of(rows), value))


def starts(level):
    kept = level.__dict__.setdefault('shared', {})
    if 'starts' not in kept:
        kept['starts'] = Starts(level)
    return kept['starts']


def zone(level, o, known):
    """The viewer's zone of an object of ``liquids.later_objects``. ``known``: ``kinds.load``."""
    return kinds.HIDDEN if o['index'] in starts(level).hidden else kinds.zone(known.get(o['number'], kinds.MOBYS), o['mission'])


# -- the level ---------------------------------------------------------------------------------------------

class Room(ambient.Room):
    """``ambient.Room`` of a level of these two games, its objects where ``Starts`` has them."""
    paths = PATHS_2

    def __init__(self, level):
        self.level, self.number, self.gameplay = level, level.number, level.gameplay()
        self.kept, self.found, self.notes, self.done = {}, {}, [], set()
        self.objects = liquids.later_objects(level)
        self.starts = starts(level)
        for o in self.objects:
            offset, rotation = self.starts.places.get(o['index'], ((0.0, 0.0, 0.0), None))
            o.update(placed=o['position'], position=tuple(np.add(o['position'], offset).tolist()), rotation=rotation or o['rotation'],
                     scale=o['scale'] * self.starts.sizes.get(o['index'], 1.0))

    def movement(self, index):
        """What the object at a row of the table does, or None; its rule may say it of others too."""
        o, known = self.objects[index], self.starts
        rule = rules(getattr(self, 'level', None)).get(o['number'])
        if index in self.done or index in self.found or rule is None or index in known.hidden and o['number'] not in FLEET:
            return self.found.get(index)
        self.done.add(index)
        try:
            made = rule(self, o)
        except (ValueError, struct.error, IndexError, ZeroDivisionError) as error:
            self.notes.append(f'class {o["number"]} stands still: {error}')
            return None
        self.found.update(made if isinstance(made, dict) else {} if made is None else {index: made})
        return self.found.get(index)

    def chained(self, numbers, link):
        """{the first object of a chain: [the ones behind it, in order]} for the classes whose settings name the one ahead at ``link``."""
        ahead = {o['index']: _int(o, link) for o in self.objects if o['number'] in numbers}
        behind = {of: row for row, of in ahead.items() if of >= 0}
        chains = {}
        for row in (row for row, of in ahead.items() if of < 0):
            chain, at = [], row
            while at in behind and behind[at] not in chain:
                at = behind[at]
                chain.append(at)
            chains[row] = chain
        return chains


def rules(level):
    """{class: what it does} of the level's game."""
    from nwo.games.ps2 import arsenal, patrols, roamers     # which need ``ambient`` and this module first
    return {**patrols.RULES, **arsenal.RULES} if level is not None and level.game == 'rac3' else {**roamers.RULES, **RULES}


def _int(o, at):
    return struct.unpack_from('<i', o['settings'], at)[0]


def _float(o, at):
    return struct.unpack_from('<f', o['settings'], at)[0]


# -- swings and turns on the spot --------------------------------------------------------------------------

def swings(*parts, turns=(), rock=None, off=(0, 0, 0)):
    """A class that swings and turns where it stands. ``parts``: (axis: 0-2 the position's, 3-5 the turn's, amplitude, radians a second, and
    where it starts, or none for a random start); ``turns``: (axis 3-5, radians a second); ``rock`` (amplitude, two rates): turns about X and Y
    that are the product of two sines and of a sine and a cosine; ``off``: where the middle is from the place."""
    parts = [(*part, None)[:4] for part in parts]
    if rock:
        half, high, low = rock[0] / 2, rock[1] + rock[2], abs(rock[1] - rock[2])
        parts += [(3, half, low, math.pi / 2), (3, half, high, -math.pi / 2), (4, half, high, 0.0), (4, half, low, math.pi)]

    def rule(room, o):
        random = room.random(o)
        seconds, whole = ambient.together([rate for _axis, rate in turns] + [rate for _axis, _size, rate, _start in parts])
        rounds, base = whole * TURN / seconds, np.concatenate([o['position'], o['rotation']]).astype(np.float64)
        base[:3] += off
        starts_ = [random.uniform(0, TURN) if start is None else start for *_part, start in parts]

        def place(times):
            rows = np.repeat(base[None], len(times), 0)
            for (axis, rate), pace in zip(turns, rounds):
                rows[:, axis] += math.copysign(pace, rate) * times
            for (axis, size, _rate, _start), pace, start in zip(parts, rounds[len(turns):], starts_):
                rows[:, axis] += size * np.sin(pace * times + start)
            return rows[:, :3], rows[:, 3:], o['scale']
        return ambient.Moves(seconds, place)
    return rule


def drifts(limits, waits, moves, bob, *rocks):
    """The debris of level 17 (classes 2223 and 2225, 0x3C5610 and 0x3C5B20): beside bobbing and rocking it turns, and rises and sinks: it waits
    below, goes up, waits, comes down. Its settings hold at ``limits`` the least and most it rises, at ``waits`` the seconds it waits, and at
    ``moves`` how many it takes to go up and to come down. The game draws each wait anew; here five rounds of them repeat, with waits that make
    them as long as the swings need to come round."""
    swing, rounds = swings(bob, rock=rocks), 5

    def rule(room, o):
        still, random = swing(room, o), room.random(o)
        rise, (up, down) = random.uniform(*_floats(o, limits)), _floats(o, moves)
        low, high = _floats(o, waits)
        over = still.seconds - rounds * (up + down)
        drawn = random.uniform(low, high, 2 * rounds)
        drawn = drawn + (over / len(drawn) - drawn.mean())
        turn = math.copysign(max(1, round(random.uniform(0.00436332, 0.01309) * TICK * still.seconds / TURN)) * TURN / still.seconds, random.uniform(-1, 1))
        ends = np.cumsum(np.stack([drawn[::2], np.full(rounds, up), drawn[1::2], np.full(rounds, down)], 1).ravel())
        first = random.integers(2) * ends[1]              # below or above at first

        def place(times):
            positions, rotations, scale = still.place(times)
            at = np.mod(times + first, still.seconds)
            share = np.zeros(len(times))
            for k in range(rounds):
                rising, falling = (at - ends[k * 4]) / up, (at - ends[k * 4 + 2]) / down
                share += 0.5 * (np.cos(np.pi * np.clip(falling, 0, 1)) - np.cos(np.pi * np.clip(rising, 0, 1)))
            positions[:, 2] += rise * share
            rotations[:, 2] += turn * times
            return positions, rotations, scale
        return ambient.Moves(still.seconds, place)
    return rule


def hoverer(room, o):
    """Class 2225 (level 17, 0x3C5B20): ``drifts``, but one that carries something (0x10) stays over the last point of its path, bobs less and turns,
    and one that names an object (0x58) stands above that."""
    held, carried = _int(o, 0x58), _int(o, 0x10)
    if held >= 0:
        return ambient.Still(tuple(np.add(room.objects[held]['position'], (0, 0, 15.0)).tolist()), tuple(o['rotation']), o['scale'])
    if carried < 0:
        return HOVERS_2225(room, o)
    index, random = _int(o, 0x20), room.random(o)
    lift = room.path(index)[-1, 2] + 17.5 - o['position'][2] if index >= 0 else 0.0
    rate = random.uniform(0.00436332, 0.01309) * TICK * random.choice((-1, 1))
    return swings((UP, 1.5, 0.7853982, 0.0), rock=(0.07, 1.2566371, SPUN), turns=((5, rate),), off=(0, 0, lift))(room, o)


def _floats(o, at):
    return struct.unpack_from('<2f', o['settings'], at)


def turns_at(axis, low, high, either=True):
    """A steady turn about one axis at a random speed between two, one way or the other."""
    def rule(room, o):
        random = room.random(o)
        return ambient.spins(o, random.uniform(low, high) * (random.choice((-1, 1)) if either else 1), axis)
    return rule


def turns_itself(rate):
    """A steady turn about the object's own upright axis, however it is tilted."""
    def rule(_room, o):
        def place(times):
            found = np.repeat(np.eye(4)[None], len(times), 0)
            c, s = np.cos(rate * times), np.sin(rate * times)
            found[:, 0, 0], found[:, 0, 1], found[:, 1, 0], found[:, 1, 1] = c, s, -s, c
            return found @ ambient._columns(o)
        return Itself(TURN / abs(rate), place)
    return rule


class Itself(ambient.Moves):
    """A movement whose ``place`` gives the columns themselves."""

    def sample(self, times):
        return self.place(np.asarray(times, np.float64))


def there_and_back(axis, keys):
    """One that slides along one of its own axes: ``keys`` [(seconds, units)], straight lines between them."""
    def rule(_room, o):
        way = ambient._columns(dict(o, scale=1.0))[axis, :3]
        return ambient.steps(o, [(at, tuple(way * by)) for at, by in keys])
    return rule


def some(condition, rule):
    return lambda room, o: rule(room, o) if condition(o) else None


def _sliding():
    """Class 2927 (level 11), as it runs: out 2 units quickly, back slowly."""
    out = (0, 0.02, 0.14, 0.49, 0.96, 1.44, 1.81, 1.99, 2.0, 1.98, 1.89, 1.75, 1.55, 1.31, 1.06, 0.79, 0.55, 0.33, 0.16, 0.05, 0)
    return [(k * 3.067 / (len(out) - 1), by) for k, by in enumerate(out)]


def pacing(_room, o):
    """Class 2783 (level 2): along Y, those with a share of 0.5 opposite to the others."""
    share, rate, size = _float(o, 0x64), 1.0471976, 2.018
    x, y, z = o['placed']

    def place(times):
        rows = np.repeat(np.array([[x, y, z]]), len(times), 0)
        rows[:, 1] -= size * np.cos(rate * times + TURN * share)
        return rows, np.repeat(np.array([o['rotation']], np.float64), len(times), 0), o['scale']
    return ambient.Moves(TURN / rate, place)


def floating(room, o):
    """Class 4729 (level 15): up and down by 12 units, each at a pace of its own (0.36 to 0.61 a second, as the ten of them have it)."""
    return swings((2, 12.0, room.random(o).uniform(0.36, 0.61)))(room, o)


def circling(room, o):
    """Class 1577 (level 19): round the object its settings name, 2.5 units a second."""
    middle = np.array(room.objects[_int(o, 0x10)]['position'][:2])
    x, y = np.array(o['position'][:2]) - middle
    radius, start = math.hypot(x, y), math.atan2(y, x)

    def place(times):
        angle = start + 2.5 / radius * times
        rows = np.stack([middle[0] + radius * np.cos(angle), middle[1] + radius * np.sin(angle), np.full(len(times), o['position'][2])], -1)
        return rows, np.repeat(np.array([o['rotation']], np.float64), len(times), 0), o['scale']
    return ambient.Moves(TURN * radius / 2.5, place)


# -- along the level's paths -------------------------------------------------------------------------------

SWAY, RANGE = 0.25, 0.4                       # a ship's drifting between its neighbours: of its speed at most, and of the room between them
BOB, BOB_RATES = 1.0, (60.0, 120.0)           # units; degrees a second
BANK, MOST_BANK, BANK_RATE = 50.0, math.pi / 4, 30.0   # of the turn a tick; radians; degrees a second
CLOSES = 5.0                                  # units between a path's ends that count as one point


def _fleet(room, o):
    """(which of its group's ships it is, how many): in any order, as the game shuffles them."""
    key = 'fleet', o['group'] if o['group'] not in (-1, 255) else ('row', o['index'])
    if key not in room.kept:
        kin = SWIMMERS if o['number'] in SWIMMERS else FLEET
        members = [t['index'] for t in room.objects if t['group'] == o['group'] and t['number'] in kin] if key[1] == o['group'] else [o['index']]
        room.kept[key] = np.random.default_rng(o['index']).permutation(members).tolist()
    order = room.kept[key]
    return order.index(o['index']), len(order)


def ship(room, o):
    """The ships in the background, ten classes with one update function (level 9, 0x3C69E0, 0x3C6CB8 and 0x3C7950): a group is spread evenly
    over its path. Each drifts a little to and fro between its neighbours, bobs, and leans into the turns. The game shows some groups only while
    Ratchet is in a box; here all show. ``trails`` draws what they trail. Up Your Arsenal's seven have the same settings and do not lean."""
    index = _int(o, 0)
    if index < 0 or o['number'] in SHIPS_3 and o['group'] not in (-1, 255):       # one of a group whose others, or whose first, names the path
        index = next((_int(t, 0) for t in room.objects if t['group'] == o['group'] and t['number'] in FLEET and _int(t, 0) >= 0), index)
    if index < 0 and o['number'] in SHIPS_3:       # it waits for the battle to name one
        return None
    points = room.path(index)
    count, closed = len(points), np.linalg.norm(points[0, :3] - points[-1, :3]) < CLOSES
    pace = _float(o, 8) / TICK / np.linalg.norm(points[1, :3] - points[0, :3])      # points a tick
    lap, random, (at, ships) = count / pace, room.random(o), _fleet(room, o)
    spread = RANGE * count / ships
    rates = [SWAY * pace / spread * random.uniform(0.75, 1.25), math.radians(random.uniform(*BOB_RATES)) / TICK]
    sway, bob = (max(1, round(rate * lap / TURN)) * TURN / lap for rate in rates)      # they come round with the lap
    first, second = random.uniform(-math.pi, math.pi, 2)
    ticks = np.arange(math.ceil(lap) + 2, dtype=np.float64)
    along = np.mod(at / ships * count + pace * ticks + spread * np.sin(first + sway * ticks), count)
    positions, rotations, _lean = ambient.camera_path(points, along, closed)
    positions[:, 2] += BOB * np.sin(second + bob * ticks)
    turning = np.diff(np.unwrap(rotations[:, 2]), prepend=rotations[0, 2])
    rotations[:, 0] = 0.0 if o['number'] in SHIPS_3 else _leaning(np.clip(-BANK * turning, -MOST_BANK, MOST_BANK), math.radians(BANK_RATE) / TICK)
    movement = ambient.along_ticks(positions, rotations, 0, lap, o['scale'])
    if not closed:
        seam = np.flatnonzero(np.diff(along) < -count / 2)
        movement.gone = [(t / TICK, (t + 1) / TICK) for t in seam]
    return movement


def _leaning(wanted, step):
    """What follows ``wanted`` by at most ``step`` a tick, settled over a first lap."""
    value, out = 0.0, np.zeros(len(wanted))
    for lap in range(2):
        for i, want in enumerate(wanted.tolist()):
            value += max(-step, min(step, want - value))
            out[i] = value
    return out


def swimmer(room, o):
    """Classes 2155 and 2157 (level 6, 0x3FF400 and 0x3FF6C0): a group spread over its path. Each has a random speed between two of its settings
    and trades it with one it catches up with; here all have the middle one, which keeps them apart."""
    points, speed = room.path(_int(o, 0)), (_float(o, 8) + _float(o, 0xC)) / 2
    at, count = _fleet(room, o)
    seconds, closed = len(points) * np.linalg.norm(points[1, :3] - points[0, :3]) / speed, np.linalg.norm(points[0, :3] - points[-1, :3]) < CLOSES

    def place(times):
        positions, rotations, _lean = ambient.camera_path(points, times / seconds * len(points), closed)
        rotations[:, 2] += math.pi
        return positions, rotations, o['scale']
    return ambient.Moves(seconds, place, at / count * seconds, [] if closed else [(seconds, seconds)])


def bird(room, o):
    """Class 1564 (level 1, 0x3A6FB8): the flight of Ratchet & Clank's pterodactyls, at twice its size, which ``Starts`` gives."""
    index = _int(o, 0x50)
    if index < 0:
        return None
    points = room.path(index)
    closed = abs(np.linalg.norm(points[0, :3] - points[1, :3]) - np.linalg.norm(points[0, :3] - points[-1, :3])) < 0.1
    return ambient.along(points, 6, _float(o, 0x58), o['scale'], loop=closed, nod=0.5, lift=_float(o, 0x54))


TOWS = {2264: (20.0, 7.0), 2168: (20.0, 7.0), 2221: (10.0, 39.0)}     # units a second, and from one to the next: as they run


def convoy(room, o):
    """Classes 2264 and 2168, and 2221 (level 17, 0x3BE7D0): the first of a column goes along a path at a steady speed, the others are towed: each
    turns to the one ahead and keeps its distance. Where on the path a column starts is random."""
    chains = room.kept.get('convoys')
    if chains is None:
        chains = room.kept['convoys'] = room.chained(TOWS, 4)
    chain = chains.get(o['index'])
    if chain is None:
        return None
    speed, gap = TOWS[o['number']]
    points = room.path(_int(o, 0))[:, :3]
    closed = np.linalg.norm(points[0] - points[-1]) < 1
    ring = points if closed else np.concatenate([points, points[:1]])
    ends = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(ring, axis=0), axis=1))])
    lap = ends[-1] / speed * TICK
    ticks = np.arange(2 * math.ceil(lap) + 2)
    way = np.mod(ticks * speed / TICK, ends[-1])
    places = np.stack([np.interp(way, ends, ring[:, k]) for k in range(3)], -1)
    start, found = room.random(o).uniform(0, lap / TICK), {}
    ahead = np.roll(places, -1, 0) - places
    ahead[-1] = ahead[-2]
    ahead_of = ahead[0] / np.linalg.norm(ahead[0])
    for row in (o['index'], *chain):
        if row != o['index']:
            towed, (x, y, z) = [], (places[0] - ahead_of * gap).tolist()
            for to_x, to_y, to_z in places.tolist():
                dx, dy, dz = to_x - x, to_y - y, to_z - z
                keeps = 1 - gap / math.sqrt(dx * dx + dy * dy + dz * dz)
                x, y, z = x + dx * keeps, y + dy * keeps, z + dz * keeps
                towed.append((x, y, z))
            towed = np.array(towed)
            ahead, places = places - towed, towed
            ahead_of = ahead[0] / np.linalg.norm(ahead[0])
        nods = -np.arctan2(ahead[:, 2], np.hypot(ahead[:, 0], ahead[:, 1]))
        rotations = np.stack([np.zeros(len(places)), nods, np.arctan2(ahead[:, 1], ahead[:, 0])], -1)
        movement = ambient.along_ticks(places, rotations, lap, 2 * lap, room.objects[row]['scale'])
        movement.start = start
        found[row] = movement
    return found


TRACK = 195.5         # units a train goes before it starts again


def train(room, o):
    """Classes 3420 and 4556 (level 18): an engine goes straight ahead at the speed its settings give and starts again at its place after
    ``TRACK``; its cars keep their distance to it."""
    speed, engine = _float(o, 0xD0), o
    if o['number'] == 4556:
        engine = room.objects[_int(o, 0xC8)]
        speed = _float(engine, 0xD0)
    way, seconds = ambient._columns(dict(engine, scale=1.0))[0, :3], TRACK / speed

    def place(times):
        return (np.array(o['position']) + np.outer(times * speed, way), np.repeat(np.array([o['rotation']], np.float64), len(times), 0), o['scale'])
    return ambient.Moves(seconds, place, 0.0, [(seconds, seconds)])


# -- machines and space ------------------------------------------------------------------------------------

def lift(_room, o):
    """Class 4678 (level 20): waits, goes up by its height, waits, comes down; its settings give the height and the four times."""
    height, (low, rise, high, fall) = _float(o, 0x70), (_int(o, at) / TICK for at in (0x74, 0x78, 0x7C, 0x80))

    def eased(x):
        x = np.clip(x, 0, 1)
        return np.where(x < 0.5, 2 * x * x, 1 - 2 * (1 - x) ** 2)

    def place(times):
        rows = np.repeat(np.array([o['position']], np.float64), len(times), 0)
        rows[:, 2] += height * (eased((times - low) / rise) - eased((times - low - rise - high) / fall))
        return rows, np.repeat(np.array([o['rotation']], np.float64), len(times), 0), o['scale']
    return ambient.Moves(low + rise + high + fall, place)


def belt(_room, o):
    """Class 4870 (level 20): slides along Y between two distances from its place in the time its settings give, and starts over."""
    first, last, seconds = _float(o, 0x70), _float(o, 0x74), _int(o, 0x78) / TICK

    def place(times):
        rows = np.repeat(np.array([o['placed']], np.float64), len(times), 0)
        rows[:, 1] += first + (last - first) * times / seconds
        return rows, np.repeat(np.array([o['rotation']], np.float64), len(times), 0), o['scale']
    return ambient.Moves(seconds, place, _float(o, 0x80) * seconds, [(seconds, seconds)])


ORBITED = 500.0, 200.0, 500.0


def orbiting(room, o):
    """Class 3072 (level 26): round one point, setting out the way it faces and turning with its path; each at a speed of its own (20 to 45 units
    a second, as the seven of them have it)."""
    columns, middle = ambient._columns(o), np.array(ORBITED)
    out = columns[3, :3] - middle
    radius, axis = np.linalg.norm(out), np.cross(out, columns[0, :3])
    axis, rate = axis / np.linalg.norm(axis), room.random(o).uniform(20, 45) / radius
    columns[3, :3] = out

    def place(times):
        found, vectors = np.repeat(np.eye(4)[None], len(times), 0), columns[:, :3]
        c, s = np.cos(rate * times)[:, None, None], np.sin(rate * times)[:, None, None]
        found[:, :, :3] = vectors * c + np.cross(axis, vectors) * s + np.outer(vectors @ axis, axis) * (1 - c)
        found[:, 3, :3] += middle
        return found
    return Itself(TURN / rate, place)


STEP, ARM, DROP, LEAN = 3.0, 11.447, -1.366, 1.49      # seconds a quarter turn takes; units: a platform's place about its wheel


def wheel(room, o):
    """Class 2408 (level 4): a leaning wheel that makes a quarter turn, waits, and so on, with four platforms (2409) that stay level."""
    wait, way = _int(o, 0x20) / TICK if _int(o, 0x20) < 10000 else _float(o, 0x20) / TICK, -1 if _int(o, 0x10) else 1
    seconds, yaw = 4 * (STEP + wait), o['rotation'][2]

    def turned(times):
        quarter = np.floor(times / (STEP + wait))
        x = np.clip((times - quarter * (STEP + wait)) / STEP, 0, 1)
        return way * math.pi / 2 * (quarter + np.where(x < 0.5, 2 * x * x, 1 - 2 * (1 - x) ** 2))

    def hub(times):
        rotation = np.repeat(np.array([o['rotation']], np.float64), len(times), 0)
        rotation[:, 2] += turned(times)
        return np.repeat(np.array([o['position']], np.float64), len(times), 0), rotation, o['scale']
    found = {o['index']: ambient.Moves(seconds, hub)}
    for k in range(4):
        platform = room.objects[_int(o, 4 * k)]
        if platform['number'] != 2409:
            continue

        def arm(times, platform=platform, at=yaw + math.pi - k * math.pi / 2):
            angle = at + turned(times)
            place = np.array(o['position']) + np.stack([ARM * np.cos(angle), ARM * np.sin(angle), DROP + LEAN * np.cos(angle - yaw)], -1)
            return place, np.repeat(np.array([platform['rotation']], np.float64), len(times), 0), platform['scale']
        found[platform['index']] = ambient.Moves(seconds, arm)
    return found


def star(room, o):
    """Class 3148 (levels 0 and 14, 0x3EB888): the streaks a ship flies through, 100 units a second towards -Y from 3,000 to -3,000. They grow
    from nothing at both ends to three times the class's own size, whatever the level says."""
    x, y, z = o['placed']
    seconds, far = 60.0, 3000.0

    def place(times):
        along = far - 100.0 * times
        rows = np.stack([np.full(len(times), x), along, np.full(len(times), z)], -1)
        return rows, np.repeat(np.array([o['rotation']], np.float64), len(times), 0), np.clip((far - np.abs(along)) / 750, 1e-4, 3)
    return ambient.Moves(seconds, place, (far - y) / 100.0 % seconds, [(seconds, seconds)])


UP, HOVERS = 2, dict(rock=(0.0785398, 1.7453293, 1.2217305))       # how taxis rock: 4.5 degrees, by 100 and 70 degrees a second
SPUN = 1.0471976
BOX = swings((3, 0.05, math.pi, 0.0), (4, 0.05, math.pi, math.pi / 2), turns=((5, 1.8),))

HOVERS_2225 = drifts(0x40, 0x48, 0x28, (UP, 5.0, 0.7853982, 0.0), 0.07, 1.2566371, SPUN)
RULES = {
    **dict.fromkeys(SHIPS, ship), **dict.fromkeys(SWIMMERS, swimmer), 1564: bird, 2264: convoy, 2221: convoy, 3420: train, 4556: train,
    2408: wheel, 4678: lift, 4870: belt, 3072: orbiting, 3148: star, 1577: circling, 2783: pacing, 4729: floating,
    # up and down, and rocking
    816: swings((UP, 0.2, 2.0943951, 0.0), **HOVERS), 3716: swings((UP, 0.1, 2.0943951, 0.0), **HOVERS),
    2779: swings((UP, 1.5, 1.7453293), rock=(0.1570796, 0.8726646, 0.1745329)),
    2556: swings((UP, 0.1, SPUN), rock=(0.0349066, 3.0, 0.6)), 2643: swings((UP, 0.1, SPUN), rock=(0.02, 0.6981317, 0.5235988)),
    2359: swings((UP, 0.1, math.pi), rock=(0.03, 1.2566371, SPUN)), 2225: hoverer,
    2363: swings((UP, 1.5, 0.7853982)), 2223: drifts(0x20, 0x28, 0x30, (UP, 5.0, 0.7853982, 0.0), 0.07, 1.2566371, SPUN),
    2493: swings((UP, 0.1, SPUN), (3, 0.0349066, 1.7453293), (4, 0.0349066, 1.2217305)),
    3260: swings((UP, 0.2, 0.5235988), (4, 0.0436, 0.977), (4, 0.0423, 0.107)),
    2486: swings((UP, 0.05, 0.7853982)), 3202: swings((UP, 0.5, 3.4906585)), 3690: swings((UP, 0.3, 0.7853982)), 4626: swings((UP, 0.1, 5.248)),
    3771: swings((UP, 0.75, 1.7453293)), 3718: swings((UP, 0.1, 2.0943951), (3, 0.0436332, 2.0943951), (4, 0.0436332, 2.0943951)),
    3004: swings((UP, 0.04, 1.2), (3, 0.015, 1.2), (4, 0.015, 1.2)), 2205: swings((UP, 2.0, 4.1887902, 0.0), off=(0, 0, -2.0)),
    2851: swings((0, 0.375, 1.553), (0, 0.375, 0.324), (1, 0.375, 1.553), (1, 0.375, 0.324), (UP, 0.75, 0.6), (3, 0.1, 0.6), (4, 0.1, 0.83)),
    3915: some(lambda o: o['settings'][0xB0] != 0, swings((UP, 0.107, SPUN), (3, 0.01, 0.986), (4, 0.01, 0.988))),
    4695: swings((UP, 0.107, SPUN), (3, 0.01, 0.986), (4, 0.01, 0.988)),
    3288: swings((3, 0.476, 1.545, -0.73), (3, 0.104, 4.635, -2.19)),
    2460: swings((UP, 0.1, 5.248), (3, 0.07, math.pi, 0.0), (4, 0.07, math.pi, math.pi / 2), turns=((5, 2.0943951),)),
    4942: swings((UP, 0.25, 1.3962634), turns=((5, SPUN),)), 2802: swings((UP, 0.9, 3.6, 0.0), turns=((5, 12.0),)),
    4908: swings((0, 0.1, 3.0, 0.0), (1, 0.1, 3.0, math.pi / 2), turns=((3, 3.0),)), 4548: BOX,
    2927: there_and_back(0, _sliding()), 4450: there_and_back(1, [(0, 0), (9.46 / 4, 9.46), (2 * 9.46 / 4, 0)]),
    # round and round
    2175: swings(turns=((5, SPUN),)), 3945: swings(turns=((5, SPUN),)), 4816: swings(turns=((5, SPUN / 2),)), 4344: swings(turns=((5, 1.5707963),)),
    **dict.fromkeys((2907, 2908, 2919, 2920), swings(turns=((4, SPUN),))), 2913: swings(turns=((4, 1.7453293),)),
    2374: swings(turns=((5, 1.8),)), 3675: swings(turns=((5, 4.712389),)), 2709: swings(turns=((5, 4.712389),)),
    **dict.fromkeys((4681, 4682), swings(turns=((5, 5.2359878),))), 4553: swings(turns=((5, 0.5890486),)), 4552: turns_at(2, 0.2945243, 0.2945243),
    3105: turns_at(1, 2.9, 3.45), 2452: turns_at(2, 1.29, 1.53), 4033: turns_itself(SPUN), 4032: turns_itself(-2.0943951),
}


# -- all of it ---------------------------------------------------------------------------------------------

def movements(level):
    """({row: ``ambient.Still`` or ``ambient.Moves``}, notes) of a level of these two games."""
    from nwo.games.ps2 import walkers     # which needs ``ambient`` first
    room = Room(level)
    known, found = room.starts, room.found
    for o in room.objects:
        room.movement(o['index'])
    for o in room.objects:
        row = o['index']
        if row in found:
            continue
        slot = known.plays.get(row)
        if slot is not None:
            found[row] = walkers.stands(o, slot)
        elif row in known.places or row in known.sizes:
            found[row] = ambient.Still(tuple(o['position']), tuple(o['rotation']), o['scale'])
    return found, sorted(set(room.notes))


def recoloured(placed, level):
    """``placed`` with the colours that a level's code gives its objects."""
    colours = starts(level).colours
    if not colours:
        return placed
    own = placed.colours.copy()
    for row, colour in colours.items():
        own[row, :3] = colour
    return replace(placed, colours=own)


__all__ = ['GAMES', 'RULES', 'SHIPS', 'SHIPS_3', 'Room', 'Starts', 'movements', 'recoloured', 'starts', 'zone']
