"""What a Ratchet & Clank level makes while it runs: its water and other drawn effects, particles, point lights and the objects
its code creates. None of these is stored in the level's files, so the level's own program (from the disc) is run in a small
emulator (``ee``), with the console's devices left out, and what it leaves in memory each tick is read out.

The layouts read here (the draw callback lists, the effect quad, the particle record, the light bank, the runtime moby) follow
OpenRAC (https://github.com/OpenRAC/OpenRAC, ``docs/engine/`` and ``port/game/rac1/``: MIT and GPL-3.0-or-later, Copyright (c)
2026 the OpenRAC contributors), whose notes credit ReRAC (https://github.com/re-rac/rerac, ISC, Copyright (c) 2026 ReRAC
contributors); the strip program's input follows rac-rs2's notes on the same VU1 program.

Every level has its own build of the engine, with each function at another address. ``SIGNATURES`` finds them: a hash of a
function's first instructions without their immediates and jump targets. No code of the game is kept here.

``Program(level)`` loads the level as the game does; ``tick()`` runs one tick (1/60 s) and gives a ``Frame``, in the games' axes.
``own_effects()`` takes the effects that are written out by hand (``effects``) out of it and gives what they need to know.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import struct

import numpy as np

from nwo.games.ps2 import disc as disc_mod, ee, glows, gs, lights, liquids, particles, wad

GAMES = ('rac1',)
_BASE = 0x9E3779B97F4A7C15
_ALL64 = (1 << 64) - 1

# {function: (instructions, hash)}, from Ratchet & Clank (USA)'s level 1.
SIGNATURES = {
    'main': (64, 0x02C8B5392A412139),             # the program's entry: loads the level, then loops over the ticks
    'vector_program': (50, 0x6801323CFADF8968),   # sends a program to VU0
    'unpack': (64, 0x605AB045BE8BB27F),           # WAD decompression
    'read': (24, 0x913B5BB3D07871AD),             # disc sectors to memory
    'read_wait': (31, 0x95690BAD33E1DBC8),
    'wait': (32, 0x8EDB877DE435703B),             # waits for the screen
    'land': (64, 0x7F8293BF22E70F08),             # starts the ship's landing
    'start_mode': (61, 0xF241BAEC9A544F54),       # picks the landing or play when a level starts
    'update_list': (64, 0xCA0D053CA9309F38),      # links the mobys to update
    'pad': (64, 0xB53BBC584BF1C35A),              # reads the controller
    'draw': (64, 0xD348C58D72520286),             # draws a frame
    'callbacks': (30, 0x919A3A0D00330C97),        # runs a list of draw callbacks (four copies, one a list)
    'quad': (64, 0x9A4FFDA096A23F69),             # draws a textured quad in the world
    'effect_texture': (64, 0xC4B09AF889403E8A),   # gives an effect texture's TEX0
    'light': (64, 0xA5CBE889AE835AA6),            # takes a point light slot
    'particles': (64, 0x5C3B69B33507E1D9),        # draws the particles
    'path': (64, 0x6A1572A650362391),   # measures a path, in steps of a twentieth
    # The effects written out by hand, and what their code asks.
    'water_step': (59, 0xA50120DF985E40F7),   # moves the pools' waves on
    'water_draw': (64, 0x66A2D400F02CE478),
    'water_texture': (64, 0x705B34B9C6B9E237),   # gives a texture of the pools' TEX0
    'water_drop': (64, 0x218DA3BF8995A47D),   # a drop's wave
    'in_view': (16, 0xAFE9E9A54955631B),
    'in_volume': (54, 0xFEB370F4A8246018),
    'chance': (15, 0xBA4EA80597D27190),       # a whole random number below its argument
    'rain': (64, 0xBF01A9D5D4A37BA4),         # adds a tick's drops and splashes
    'streak': (64, 0x8CE17755BCE26B59),       # makes a drop
    'rain_splash': (54, 0x7F8ED7BFD475D6DD),
}
OPTIONAL = ('path', 'water_step', 'water_draw', 'water_texture', 'water_drop', 'in_view', 'in_volume', 'chance', 'rain', 'streak',
            'rain_splash')
# The parts of the executable that stay in memory while a level plays, at the same place in every level.
GP = 0x166C00
TOC, LEVEL_HEADER = 0x137B80, 0x137B80 + 0x2960
LEVEL_NUMBER, DATA_AT, GAMEPLAY_AT, ARMOR_AT = 0x15ED84, 0x15EE4C, 0x15EE50, 0x15EE54
ARMOR_ENTRY = 0x12D0        # in the table of contents: the first suit's sectors
SCREEN = 0x1518D0           # u16 width and height
VU0_PROGRAMS = (0x100AE0, 0x10E4C0)
LIBRARY = (0x118A00, 0x12F300)   # the system calls, disc, controller and sound libraries: they do nothing here
SET_IMAGE, LOAD_IMAGE = 0x122330, 0x122658   # sceGsSetDefLoadImage, sceGsExecLoadImage
BIND = 0x11AFF8             # sceSifBindRpc: its callers wait until the client has a server
SOUND = 0x12DC80            # passes sound commands on; a caller may wait here for a sound's handle
PACKET = 0x1611C0           # where the next draw packet goes
STRIP_PROGRAM = 0x10E810    # the VU1 program that draws strips of world vertices
TOP_OF_MEMORY = 0x1FF8000
WORLD_TEST = 0x5360B       # TEST_1 while the world and its effects are drawn

MATRIX = 0x3A4              # the strip program's: the matrix of its vertices, in VU1 memory
PARTICLES, PARTICLE = 2048, 0x40
PARTICLE_SIZE = 1 / 210000  # a particle's size unit, in world units
LIGHTS, UPLOADS = 8, 64
DEAD, END = -2, -1          # a moby's state: free slot, end of the table
HIDDEN, ADDS, LISTED = 0x1, 0x200, 0x1000   # a moby's mode bits; LISTED: also in a second list of the update, which has a fixed length
LISTED_ROOM = 500
ALWAYS = 0xFF               # an update distance that updates a moby wherever Ratchet is

TILE, HEIGHTS, HEIGHTS_SIZE = 0x1190, 0x50, 0x5C0   # a pool tile's record; its three sets of heights
WAVES_NOW, WAVES_NEXT = 0x161218, 0x16121C          # which set holds the last heights, and which the ones before
CONTROLLER = 0x1000         # the code that runs a level's pools lies this near its call of water_step
SNOW_LEVEL = 12             # its weather is snow, of another particle: that stays with the recording
HERO = 0x13F3D0             # Ratchet's position
MAP_STRIDE, MAP_LOW, MAP_HIGH, MAP_AT = 0x15FC98, 0x15FCA0, 0x15FCA4, 0x15FCA8   # the height map for the weather
MAP_ROWS = 512


def _masked(words):
    """Instructions without their immediates and jump targets."""
    op, out = words >> 26, words.copy()
    out[(op == 2) | (op == 3)] &= 0xFC000000
    immediate = ((op >= 8) & (op <= 15)) | ((op >= 24) & (op <= 27)) | ((op >= 30) & (op != 47) & (op != 51))
    out[immediate] &= 0xFFFF0000
    return out.astype(np.uint64)


def segments(program):
    """[(address, bytes)] of a level program."""
    at, found = 0, []
    while at + 16 <= len(program):
        where, size = struct.unpack_from('<2I', program, at)
        if not size or at + 16 + size > len(program) or not 0x100000 <= where < ee.RAM:
            break
        found.append((where, program[at + 16:at + 16 + size]))
        at += 16 + size
    return found


def find_functions(program, wanted=None):
    """{name: [addresses]} of the functions in ``SIGNATURES``; ValueError when one is missing."""
    found = {name: [] for name in wanted or SIGNATURES}
    for where, data in segments(program):
        words = _masked(np.frombuffer(data, '<u4', len(data) // 4))
        if len(words) < 65:
            continue
        with np.errstate(over='ignore'):
            powers = np.full(len(words), _BASE, np.uint64)
            powers[0] = 1
            powers = np.cumprod(powers)
            sums = np.concatenate([np.zeros(1, np.uint64), np.cumsum(words * powers)])
            for name, places in found.items():
                count, code = SIGNATURES[name]
                hits = np.flatnonzero(sums[count:] - sums[:-count] == np.uint64(code) * powers[:len(words) - count + 1])
                places += [where + int(i) * 4 for i in hits]
    missing = [name for name, places in found.items() if not places and name not in OPTIONAL]
    if missing:
        raise ValueError(f'the level program has no {", ".join(missing)}')
    return found


@dataclass
class Batch:
    """Triangles that share their texture and blending. ``texture``: ('effect', id), ('memory', pixels, palette, width, height), ('resident', block, palette block),
    ('pixels', width, height, RGBA bytes) or None; ``blend``: ALPHA_1's low byte, and its fixed factor from bit 8 on. ``keep``: the
    alpha from which a texel writes depth. Colours are bytes where 0x80 is 1."""
    texture: object
    blend: int
    clamp: tuple
    positions: np.ndarray   # (n * 3, 3)
    uvs: np.ndarray         # (n * 3, 2)
    colours: np.ndarray     # (n * 3, 4)
    keep: int = 0x60


@dataclass
class Frame:
    batches: list = field(default_factory=list)
    particles: dict | None = None
    lights: list = field(default_factory=list)     # (position, radius, colour with 1 as full, back factor)
    spawned: list = field(default_factory=list)    # dict(slot, number, columns, colour, select)
    notes: set = field(default_factory=set)


class Program:
    """A level's program, loaded and running."""

    def __init__(self, level):
        disc = level.disc
        if disc.game not in GAMES:
            raise ValueError('the level program of this game is not run')
        self.level, self.ee, self.frame, self.placed = level, ee.EE(), None, 0
        self.asleep = False   # some objects are left to the game's own update distance
        self.known = {}      # {TEX0: the texture it named}
        self.resident = {}   # what the level leaves in the console's picture memory: {block: (format, width, height, bytes)}
        code = level.section('overlay')
        machine, self.at = self.ee, find_functions(code)
        files = disc_mod.root_files(disc.image)[0]
        sector, size = next(v for name, v in files.items() if name.startswith(('SCUS', 'SCES', 'SCED', 'SCPS')))
        machine.load_elf(disc.image.read(sector * disc_mod.SECTOR, size))
        for where, data in segments(code):
            machine.ram[where:where + len(data)] = data
        if machine.mw[STRIP_PROGRAM >> 2] >> 24 not in (0, 0x11, 0x4A):
            raise ValueError('another build of the executable')
        self._load_files()
        self._hooks()
        machine.r[28], machine.r[29] = GP, 0x1FFFF00
        for program in VU0_PROGRAMS:
            machine.call(self.at['vector_program'][0], program)
        machine.r[31] = ee.RETURN
        self._next = self.at['main'][0]
        self._until_draw(steps=120_000_000)
        self._addresses()

    # -- starting --------------------------------------------------------------------------------------------

    def _load_files(self):
        """The table of contents and the files the executable leaves in memory for the level program to unpack."""
        machine, disc, entry = self.ee, self.level.disc, self.level.entry
        machine.ram[TOC:TOC + len(disc.toc)] = disc.toc
        machine.ram[LEVEL_HEADER:LEVEL_HEADER + len(entry.header)] = entry.header
        end = TOP_OF_MEMORY
        for word, sectors in ((GAMEPLAY_AT, entry.ranges['gameplay']), (ARMOR_AT, struct.unpack_from('<2I', disc.toc, ARMOR_ENTRY)),
                              (DATA_AT, entry.ranges['data'])):
            data = disc.image.sectors(*sectors)
            end -= len(data) + 0xFFF & ~0xFFF
            machine.ram[end:end + len(data)] = data
            machine.mw[word >> 2] = end
        machine.mw[LEVEL_NUMBER >> 2] = self.level.number
        machine.mh[SCREEN >> 1], machine.mh[SCREEN + 2 >> 1] = 512, 416

    def _hooks(self):
        machine, at = self.ee, {name: places[0] for name, places in self.at.items() if places}
        ram, words = machine.ram, machine.mw
        core = struct.unpack_from('<I', self.level.index, 0x88)[0]

        def unpack(e):
            source, target = e.r[4] & 0x1FFFFFF, e.r[5] & 0x1FFFFFF
            size = struct.unpack_from('<I', ram, source + 3)[0]
            data = self.level.core if size == core else wad.unpack(bytes(ram[source:source + size]))
            ram[target:target + len(data)] = data
            return len(data)

        def read(e):
            target, sector, count = (e.r[k] & 0xFFFFFFFF for k in (4, 5, 6))
            data = self.level.disc.image.sectors(sector, count)
            ram[target:target + len(data)] = data
            return 1

        def bind(e):
            words[(e.r[4] & 0x1FFFFFF) + 0x24 >> 2] = 1
            return 0

        def pad(e):   # a controller nobody touches
            block = e.r[4] & 0x1FFFFFF
            words[block + 0x19C >> 2], words[block + 0x198 >> 2] = 1, 2
            return 0
        start = at['start_mode'] >> 2   # its first store of zero to a gp variable is the game mode: 0 is play
        mode = GP + ee.signed(next(int(w) for w in words[start:start + 80] if w >> 16 == 0xAF80), 16)

        def play(_e):
            words[mode >> 2] = 0
            self._addresses()
            self._keep_awake()
            return 0
        machine.ignored = LIBRARY
        for name, function in (('unpack', unpack), ('read', read), ('read_wait', read), ('pad', pad), ('start_mode', play),
                               ('wait', lambda _e: 0), ('land', lambda _e: 0), ('quad', self._quad),
                               ('effect_texture', self._effect_texture)):
            machine.hook(at[name], function)
        machine.hook(BIND, bind)

        def sound(e):
            follows = int(words[(e.r[31] & 0x1FFFFFF) >> 2])
            if follows >> 16 == 0x8E23:   # its caller reads the handle next, from a place after s1: there is no sound
                handle = (e.r[17] & 0x1FFFFFF) + ee.signed(follows, 16) >> 2
                if words[handle] == 0xFFFFFFFF:
                    words[handle] = 0
            return 0
        machine.hook(SOUND, sound)

        def set_image(e):   # block, width / 64, format, x, y, width, height
            images[e.r[4] & 0xFFFFFFFF] = [e.r[k] & 0xFFFF for k in (5, 7, 10, 11)]
            return 0

        def load_image(e):
            block, layout, width, height = images.get(e.r[4] & 0xFFFFFFFF, (0, 0, 0, 0))
            size = width * height * (4 if layout == 0 else 1)
            if layout in (0, 19) and size:
                source = e.r[5] & 0x1FFFFFF
                self.resident[block] = layout, width, height, bytes(ram[source:source + size])
            return 0
        for path in self.at['path']:
            machine.blocks[path + 0x1B0] = self._path(path + 0x1B0)
        images = {}
        machine.hook(SET_IMAGE, set_image)
        machine.hook(LOAD_IMAGE, load_image)

    def _path(self, at):
        """The loop at ``at`` that sums a curve's length, which a level can take a hundred million instructions for at its start."""
        machine, plain = self.ee, self.ee.compile(at)

        def loop():
            stack = machine.r[29]
            stack = (stack if stack < ee.RAM else machine.device(stack)) & 0x1FFFFFF
            if machine.mw[stack + 0x60 >> 2]:   # it also draws the path
                return plain()
            points = np.array(machine.mf[stack >> 2:(stack >> 2) + 24], np.float64).reshape(6, 4)[:, :3]
            t, step, length = machine.f[20], machine.f[23], machine.f[21]
            if not 1e-3 < step <= 1 or not 0 <= t <= 2:
                return plain()
            count = max(1, int((1.0 - t) / step + 1e-4) + 1)   # the one past the end is measured too
            at_t = t + step * np.arange(count)[:, None]
            square, cube = at_t ** 2, at_t ** 3
            curve = ((2 * cube - 3 * square + 1) * points[2] + (cube - 2 * square + at_t) * points[0]
                     + (3 * square - 2 * cube) * points[3] + (cube - square) * points[1])
            steps = np.diff(np.concatenate([points[5][None], curve]), axis=0)
            machine.f[21] = length + float(np.sqrt((steps ** 2).sum(axis=1)).sum())
            machine.f[20] = t + step * count
            return at + 0x78
        return loop

    def _pair(self, at):
        """The address a ``lui`` at ``at`` and the first instruction after it that adds to the register give."""
        words = self.ee.mw
        high = int(words[at >> 2])
        register = high >> 16 & 31
        for k in range(1, 24):
            low = int(words[(at >> 2) + k])
            if low >> 26 in (9, 35, 43, 49) and low >> 21 & 31 == register:
                return ((high & 0xFFFF) << 16) + ee.signed(low, 16)
        raise ValueError(f'no address at {at:x}')

    def _addresses(self):
        """Where this level keeps what a frame is read from, named by the functions that use it."""
        at, words = {name: places[0] for name, places in self.at.items() if places}, self.ee.mw

        def variables(name, count):
            """The gp variables a function loads, in order."""
            start = at[name] >> 2
            loads = [int(w) for w in words[start:start + 160] if w >> 26 == 35 and w >> 21 & 31 == 28]
            return [GP + ee.signed(w, 16) for w in loads[:count]]
        self.mobys = words[variables('update_list', 1)[0] >> 2]
        self.pool, self.last_particle = variables('particles', 2)
        self.lights = self._pair(at['light'] + 0x90)
        self.textures = self._pair(at['effect_texture'])
        self.uploaded, self.uploads = self._pair(at['effect_texture'] + 0x4C), self._pair(at['effect_texture'] + 0x54)
        self.groups = self._pair(at['update_list'] + 0x184)

    def _keep_awake(self):
        """Update every object: the game leaves out those far from Ratchet, who stands at the level's start here."""
        ram, modes, states = self.ee.ram, self.ee.mh, self.ee.msb
        mobys, units = list(self._mobys()), {}
        self.placed = len(mobys)
        for moby in mobys:   # a group is updated together
            group = states[moby + 0x21]
            units.setdefault(group if group >= 0 else moby, []).append(moby)
        costs = {key: sum(1 for moby in unit if modes[moby + 0x34 >> 1] & LISTED) for key, unit in units.items()}
        room = LISTED_ROOM
        for key in sorted(units, key=costs.get):   # the game's second list has a fixed length
            room -= costs[key]
            if room < 0:
                self.asleep = True
                break
            for moby in units[key]:
                ram[moby + 0x30] = ALWAYS
        native, at = self.ee.compile(self.at['update_list'][0]), self.at['update_list'][0]

        def listed():   # a moby of a group the level does not list would be followed without end
            lists, groups = self.ee.mw, self.ee.msb
            for moby in self._mobys():
                group = groups[moby + 0x21]
                if group >= 0 and not lists[(self.groups >> 2) + group]:
                    ram[moby + 0x21] = 0xFF
            return native()
        self.ee.blocks[at] = listed

    def _mobys(self):
        moby, states = self.mobys, self.ee.msb
        for _ in range(8192):
            if states[moby + 0x20] == END:
                return
            yield moby
            moby += 0x100

    # -- running ---------------------------------------------------------------------------------------------

    def _until_draw(self, steps):
        """Run the program up to its next call of the frame's drawing, which is left out."""
        machine, draw = self.ee, self.at['draw'][0]
        blocks, limit, pc = machine.blocks, machine.steps + steps, self._next
        while pc != draw:
            block = blocks.get(pc)
            if block is None:
                block = blocks[pc] = machine.compile(pc)
            machine.pc = pc
            pc = block()
            if machine.steps > limit:
                raise ee.Stop(f'the level does not start: at {pc:x}')
        self._next = machine.r[31] & 0xFFFFFFFF

    def run_tick(self):
        """Run one tick without reading it out."""
        self.ee.mw[self.uploaded >> 2] = 0   # the drawing left out would send the textures and start again
        self._until_draw(steps=60_000_000)

    def tick(self):
        """Run one tick; its ``Frame``."""
        self.run_tick()
        return self.read()

    def read(self):
        self.frame = Frame()
        self._callbacks()
        self.frame.particles = self._particles()
        self.frame.lights = self._lights()
        self.frame.spawned = self._spawned()
        return self.frame

    # -- the effects written out by hand -------------------------------------------------------------------------

    def _replace(self, name, function):
        """Run ``function(native)`` where the program calls ``name``; what it returns is where to go on. The native block is
        given back, to be put back."""
        at = self.at[name][0]
        native = self.ee.compile(at)
        self.ee.blocks[at] = lambda: function(native)
        return native

    def own_effects(self):
        """What ``effects`` needs to know of this level's pools and rain, {'water': ..., 'rain': ...}, None for one it has not.
        Runs a few ticks; from then on the program leaves these effects out,
        and those that ``liquids``, ``particles`` and ``lights`` read from the disc."""
        machine, calls = self.ee, {}

        def noted(name, native):
            calls[name] = [machine.r[k] & 0xFFFFFFFF for k in (4, 5, 31)]
            return native()
        names = [name for name in ('water_step', 'rain') if self.at[name]]
        for name in names:
            self._replace(name, lambda native, name=name: noted(name, native))
        for _ in range(3):
            self.run_tick()
        water = self._water(*calls['water_step']) if 'water_step' in calls else None
        rain = self._rain() if 'rain' in calls and self.level.number != SNOW_LEVEL else None
        found = dict(water=water, rain=rain)
        for name in names:
            if found['rain' if name == 'rain' else 'water']:
                machine.hook(self.at[name][0], lambda _e: 0)
        if water:
            machine.hook(self.at['water_draw'][0], lambda _e: 0)
        for at in (*liquids.drawn(self.level), *glows.drawn(self.level), *particles.drawn(self.level), *lights.drawn(self.level)):
            machine.hook(at, lambda _e: 0)
        return found

    def _water(self, table, count, caller):
        """The pools' tiles. The program shows a tile only while the camera sees it and lets drops fall now and then: for a tick
        it is told that it sees them all and that every drop falls, and what it does is noted."""
        machine, ram, words, floats = self.ee, self.ee.ram, self.ee.mw, self.ee.mf
        table &= 0x1FFFFFF
        if not 0 < count <= 256 or table + count * TILE > ee.RAM:
            return None
        banks = [words[at >> 2] for at in (WAVES_NOW, WAVES_NEXT)]
        if max(banks) > 2:
            return None
        heights = [[np.array(floats[(table + i * TILE + HEIGHTS + bank * HEIGHTS_SIZE) >> 2:][:256], np.float32).reshape(16, 16)
                    for bank in banks] for i in range(count)]
        drops, odds = {}, [0]
        near = lambda: abs((machine.r[31] & 0xFFFFFFFF) - caller) < CONTROLLER

        def answer(value, when=near):
            def block(native):
                if not when():
                    return native()
                machine.r[2] = value
                return machine.r[31] & 0xFFFFFFFF
            return block

        def chance(native):
            if near():
                odds[0] = machine.r[4]
            return answer(0)(native)

        def drop(native):
            place = (machine.r[4] & 0x1FFFFFF) - table
            if odds[0] > 0 and place % TILE == 0:
                drops[place // TILE] = odds[0], float(machine.f[14]), float(machine.f[15])
            return native()
        natives = {name: self._replace(name, block) for name, block in (
            ('in_view', answer(1)), ('chance', chance), ('water_drop', drop),
            ('in_volume', answer(1, lambda: near() and machine.r[4] & 0x1FFFFFF != HERO)))}
        masks = lambda: [words[table + i * TILE + 0x1C >> 2] >> 16 for i in range(count)]
        self.run_tick()
        if not any(masks()):   # objects a visit has not switched on yet hide their water
            off = [m for m in self._mobys() if not words[m + 0x94 >> 2] and 0x100000 <= words[m + 0x24 >> 2] < ee.RAM - 0x50]
            for moby in off:
                words[moby + 0x94 >> 2] = words[words[moby + 0x24 >> 2] + 0x10 >> 2]
            self.run_tick()
            for moby in off:
                words[moby + 0x94 >> 2] = 0
        for name, native in natives.items():
            machine.blocks[self.at[name][0]] = native
        pools = self._pair(self.at['water_step'][0] + 4)
        self.frame, tiles, names = Frame(), [], {}

        def layer(number, fixed):
            if number not in names:
                names[number] = self._texture(machine.call(self.at['water_texture'][0], number) & _ALL64, {})
            return names[number], 0x64 | fixed << 8
        for i, mask in enumerate(masks()):
            at = table + i * TILE
            chances, radius, amount = drops.get(i, (0, 1.0, 0.0))
            tiles.append(dict(index=i, position=[float(v) for v in floats[at >> 2:(at >> 2) + 3]], mask=mask,
                              neighbours=[-1 if n == 0xFF else n for n in ram[at + 12:at + 20]], flat=words[at + 0x44 >> 2],
                              scroll=[float(v) for v in floats[at + 0x20 >> 2:(at + 0x20 >> 2) + 9]],
                              layers=[layer(words[at + 0x18 >> 2], ram[at + 0x1D]), layer(words[at + 0x14 >> 2], ram[at + 0x1C])]
                              if mask else [],
                              odds=chances or 1e9, radius=radius, amount=amount, heights=heights[i]))
        values = [float(v) for v in floats[pools >> 2:(pools >> 2) + 16]]
        return dict(tiles=tiles, scale=values[6], clock=values[8], light=values[12:15])

    def _rain(self):
        ram, words, floats = self.ee.ram, self.ee.mw, self.ee.mf
        stride, at = words[MAP_STRIDE >> 2], words[MAP_AT >> 2]
        if not 0 < stride <= 4096 or not 0x100000 <= at < ee.RAM - stride * MAP_ROWS:
            return None
        streaks = words[self._pair(self.at['streak'][0] + 0x17C) >> 2]
        splashes = words[self._pair(self.at['rain_splash'][0] + 0x80) >> 2]
        return dict(stride=stride, low=float(floats[MAP_LOW >> 2]), high=float(floats[MAP_HIGH >> 2]),
                    rows=bytes(ram[at:at + stride * MAP_ROWS]), streaks=list(ram[streaks:streaks + 2]),
                    splashes=list(ram[splashes:splashes + 10]))

    # -- what the callbacks draw -------------------------------------------------------------------------------

    def _callbacks(self):
        machine, start = self.ee, self.ee.mw[PACKET >> 2]
        registers = list(machine.r)
        for place in self.at['callbacks']:
            before = machine.mw[PACKET >> 2]
            machine.call(place)
            after = machine.mw[PACKET >> 2]
            if after > before:
                self._packets(before & 0x1FFFFFF, after & 0x1FFFFFF)
        machine.r[:] = registers
        machine.mw[PACKET >> 2] = start   # the drawing left out would send the packets and start again

    def _effect_texture(self, e):
        """GetEffectTex: a TEX0 that names the texture by its id where the console's names a place in its memory."""
        number, words = e.r[4] & 0xFFFF, e.mw
        info = self.textures
        entry = words[info + 0x20 >> 2] + number * 4
        pixels = words[info + 0x24 >> 2] + e.msh[entry + 2 >> 1] * 8
        width, height = e.ram[pixels + 6], e.ram[pixels + 7]
        return ee.signed(number & 0x3FFF | 1 << 14 | 19 << 20 | width << 26 | height << 30 | 1 << 34 | 0x3FFF << 37 | 1 << 61
                         | 1 << 63, 64)

    def memory_picture(self, pixels, palette, width, height):
        ram = self.ee.ram
        return width, height, bytes(ram[pixels:pixels + width * height]), bytes(ram[palette:palette + 1024])

    def effect_picture(self, number):
        """(width, height, index bytes, palette bytes) of an effect texture."""
        words, ram, info = self.ee.mw, self.ee.ram, self.textures
        entry = words[info + 0x20 >> 2] + number * 4
        palette = words[words[info + 0x28 >> 2] + self.ee.msh[entry >> 1] * 8 >> 2]
        record = words[info + 0x24 >> 2] + self.ee.msh[entry + 2 >> 1] * 8
        pixels, width, height = words[record >> 2], 1 << ram[record + 6], 1 << ram[record + 7]
        return self.memory_picture(pixels, palette, width, height)

    def picture(self, texture):
        """(height, width, 4) RGBA bytes, alpha 255 as full, of a batch's texture."""
        kind = texture[0]
        if kind == 'pixels':
            _kind, width, height, data = texture
            out = np.frombuffer(data, np.uint8).reshape(height, width, 4).copy()
            out[..., 3] = np.minimum(255, (out[..., 3].astype(np.uint16) * 255 + 64) // 128)
            return out
        if kind == 'effect':
            found = self.effect_picture(texture[1])
        elif kind == 'memory':
            found = self.memory_picture(*texture[1:])
        else:
            _format, width, height, pixels = self.resident[texture[1]]
            found = width, height, pixels, self.resident[texture[2]][3][:1024]
        return gs.picture(*found).rgba()

    def _texture(self, tex0, uploads):
        block, clut = tex0 & 0x3FFF, tex0 >> 37 & 0x3FFF
        if clut == 0x3FFF:
            return 'effect', block
        if block in uploads:
            width, height, pixels = uploads[block]
            if tex0 >> 20 & 0x3F in (0, 1) and (width, height) == (1 << (tex0 >> 26 & 15), 1 << (tex0 >> 30 & 15)):
                if tex0 >> 20 & 0x3F:   # 24 bits: no alpha
                    pixels = pixels.copy()
                    pixels[..., 3] = 0x80
                return 'pixels', width, height, pixels.tobytes()
        for row in range(min(self.ee.mw[self.uploaded >> 2], UPLOADS) - 1, -1, -1):   # this tick's uploads, the last first
            palette, _p, clut_at, pixels, wide, high, at = struct.unpack_from('<I2HI2BH', self.ee.ram, self.uploads + row * 16)
            if at == block and clut_at == clut and wide <= 8 and high <= 8:
                self.known[tex0] = 'memory', pixels, palette, 1 << wide, 1 << high
                break
        if tex0 in self.known:   # an effect keeps the TEX0 it was given once
            return self.known[tex0]
        size, picture, palette = (1 << (tex0 >> 26 & 15), 1 << (tex0 >> 30 & 15)), self.resident.get(block), self.resident.get(clut)
        if picture and palette and picture[:3] == (19, *size) and palette[:1] == (0,) and len(palette[3]) >= 1024:
            return 'resident', block, clut
        self.frame.notes.add(f'an effect draws with a texture that is not read (block {block:x}, {size}, format '
                             f'{tex0 >> 20 & 0x3F}, palette {clut:x})')
        return None

    def _add(self, texture, blend, clamp, positions, st, colours, tris, test=WORLD_TEST):
        if len(tris) and np.isfinite(positions).all():
            q = np.where(np.abs(st[:, 2:3]) > 1e-12, st[:, 2:3], 1.0)
            self.frame.batches.append(Batch(texture, blend & 0xFF | (blend >> 32 & 0xFF) << 8, clamp, positions[tris].reshape(-1, 3),
                                            (st[:, :2] / q)[tris].reshape(-1, 2), colours[tris].reshape(-1, 4), test >> 4 & 0xFF if test & 1 else 0))

    def _quad(self, e):
        """The quad routine: four corners, colours and ST pairs, then CLAMP, TEX0, TEX1 and ALPHA; and a matrix or none."""
        if self.frame is None:
            return 0
        at, matrix = (a if a < ee.RAM else e.device(a) for a in (e.r[4] & 0xFFFFFFFF, e.r[5] & 0xFFFFFFFF))
        record = bytes(e.ram[at:at + 0x90])
        corners = np.frombuffer(record, '<f4', 16).reshape(4, 4).astype(np.float64)
        if e.r[5]:
            corners = corners @ np.frombuffer(bytes(e.ram[matrix:matrix + 64]), '<f4').reshape(4, 4)
        clamp, tex0, _tex1, alpha = struct.unpack_from('<4Q', record, 0x70)
        st = np.concatenate([np.frombuffer(record, '<f4', 8, 0x50).reshape(4, 2), np.ones((4, 1))], 1).astype(np.float64)
        self._add(self._texture(tex0, {}), alpha, (clamp & 3, clamp >> 2 & 3), corners[:, :3], st,
                  np.frombuffer(record, np.uint8, 16, 0x40).reshape(4, 4), np.array([[0, 1, 2], [1, 3, 2]]))
        return 0

    def _packets(self, at, end):
        """Follow a run of DMA tags: GS registers and picture uploads, and what is sent to the strip program."""
        ram, state = self.ee.ram, _Vu1(self)
        while at + 16 <= end:
            tag, where, low, high = struct.unpack_from('<4I', ram, at)
            count, kind = tag & 0xFFFF, tag >> 28 & 7
            state.words.extend((low, high))
            at += 16
            if kind == 3:   # REF
                if where == STRIP_PROGRAM:
                    state.program = where
                    continue
                source = where if where < ee.RAM else self.ee.device(where)
                state.words.extend(struct.unpack_from(f'<{count * 4}I', ram, source))
            elif kind == 1:
                state.words.extend(struct.unpack_from(f'<{count * 4}I', ram, at))
                at += count * 16
            else:
                self.frame.notes.add(f'an effect sends a packet that is not followed (tag {kind})')
                return
        state.run()

    # -- particles, lights and objects ---------------------------------------------------------------------------

    def _particles(self):
        """The living particles as arrays, or None. ``kind``: 0 a sprite that faces the camera, 1 a quad in the ground's plane, 2 a
        line, 3 a ribbon, to ``end``."""
        count, pool = self.ee.mi[self.last_particle >> 2] + 1, self.ee.mw[self.pool >> 2]
        if not 0 < count <= PARTICLES:
            return None
        raw = np.frombuffer(self.ee.ram, np.uint8, count * PARTICLE, pool).reshape(count, PARTICLE)
        raw = raw[(raw[:, 1] & 0x80 == 0) & raw[:, 0:16].any(axis=1)].copy()
        raw = raw[~particles.known(self.level, raw)]
        if not len(raw):
            return None
        floats = raw.view('<f4')
        good = np.isfinite(floats[:, 4:7]).all(axis=1)
        raw, floats = raw[good], floats[good]
        kind = raw[:, 1] & 3
        return dict(kind=kind, texture=raw[:, 2].copy(), blend=raw[:, 3].copy(), colour=raw[:, 4:8].copy(),
                    turn=raw[:, 8] / 256.0, near=(raw[:, 9] & 15) / 4.0, far=np.minimum((raw[:, 9] >> 4) * 32.0, 500.0),
                    size=floats[:, 3] * PARTICLE_SIZE, colour_end=raw[:, 12:16].copy(),
                    position=floats[:, 4:7].copy(), width=floats[:, 7].copy(), end=floats[:, 8:11].copy(),
                    width_end=floats[:, 11].copy())

    def _lights(self):
        bank = np.frombuffer(self.ee.ram, '<f4', LIGHTS * 8, self.lights).reshape(LIGHTS, 8)
        return [(row[4:7].tolist(), float(row[7]), row[:3].tolist(), float(row[3])) for row in bank
                if np.isfinite(row).all() and row[7] > 0 and row[:3].any()]

    def _spawned(self):
        """The mobys the level's code has made."""
        ram, floats, words, found = self.ee.ram, self.ee.mf, self.ee.mw, []
        for slot, moby in enumerate(self._mobys()):
            model = words[moby + 0x24 >> 2]
            if (slot < self.placed or self.ee.msb[moby + 0x20] < 0 or self.ee.mh[moby + 0x34 >> 1] & HIDDEN
                    or not ram[moby + 0x23] or not 0x100000 <= model < ee.RAM - 0x50):
                continue
            size = floats[model + 0x24 >> 2]
            position, rotation = (np.array(floats[moby + at >> 2:(moby + at >> 2) + 3], np.float64) for at in (0x10, 0x40))
            scale = floats[moby + 0x2C >> 2] / size if size else 1.0
            if np.isfinite(position).all() and np.isfinite(rotation).all() and 0 < scale < 1e4:
                found.append(dict(slot=slot, number=self.ee.msh[moby + 0xA6 >> 1], position=position, rotation=rotation,
                                  scale=scale, alpha=ram[moby + 0x23], adds=bool(self.ee.mh[moby + 0x34 >> 1] & ADDS), colour=tuple(ram[moby + 0x3C:moby + 0x3F]), select=words[moby + 0x38 >> 2],
                                  rows=np.array(floats[moby + 0xC0 >> 2:(moby + 0xC0 >> 2) + 12]).reshape(3, 4)))
        return found


def particle_pictures(level):
    """{index: (side, side, 4) RGBA bytes} of a level's particle textures."""
    bank, found = struct.unpack_from('<i', level.index, 0x64)[0], {}
    for i, row in enumerate(level.table(0x50, 16)):
        palette, _word, pixels, side = struct.unpack('<4i', row)
        try:
            found[i] = gs.picture(side, side, level.core[bank + pixels:bank + pixels + side * side],
                                  level.core[bank + palette:bank + palette + 1024]).rgba()
        except ValueError:
            continue
    return found


def _placed(matrix, world):
    """The (4, 3) matrix that places an object, from the matrices that take its vertices and the world's to the screen. The
    depth column says nothing the last does not, and holds too few digits to tell."""
    columns = [0, 1, 3]
    try:
        back = np.linalg.inv(world[:3][:, columns])
    except np.linalg.LinAlgError:
        return None
    place = matrix[:, columns].copy()
    place[3] -= world[3, columns]
    return place @ back


class _Vu1:
    """The strip program's side of a packet list: what the VIF puts in VU1's memory, drawn at each start of the program. Its input is
    a GIF tag, then an ST, a colour and a world position a vertex."""

    def __init__(self, program):
        self.owner, self.words, self.program = program, [], STRIP_PROGRAM
        self.memory = np.zeros((1024, 4), np.uint32)
        self.registers, self.uploads, self.matrix = {}, {}, None
        self.base = self.offset = self.tops = 0
        self.cycle, self.length = 1, 1

    def run(self):
        words, i = np.array(self.words, np.uint32), 0
        while i < len(words):
            code = int(words[i])
            command, count, value = code >> 24 & 0x7F, code >> 16 & 0xFF, code & 0xFFFF
            i += 1
            if command >= 0x60:
                size = ((32 >> (command & 3)) * ((command >> 2 & 3) + 1) * (count or 256) + 31) // 32
                self.unpack(command, value, count or 256, words[i:i + size])
                i += size
            elif command in (0x50, 0x51):
                self.direct(words[i:i + (value or 65536) * 4])
                i += (value or 65536) * 4
            elif command in (0x14, 0x15, 0x17):
                self.start(setup=command != 0x17 and value == 0)
            elif command == 0x4A:
                i += (count or 256) * 2
            elif command == 0x20:
                i += 1
            elif command in (0x30, 0x31):
                i += 4
            elif command == 1:
                self.cycle, self.length = value & 0xFF, value >> 8
            elif command == 2:
                self.offset, self.tops = value & 0x3FF, self.base
            elif command == 3:
                self.base = value & 0x3FF

    def unpack(self, command, value, count, words):
        lanes, bits = (command >> 2 & 3) + 1, 32 >> (command & 3)
        data = words.view({32: np.uint32, 16: '<u2' if value & 0x4000 else '<i2', 8: np.uint8 if value & 0x4000 else np.int8}[bits])
        data = data[:count * lanes].reshape(-1, lanes).astype(np.int64)
        rows = np.arange(len(data))
        if self.cycle > self.length > 0:   # skipping writes
            rows = rows // self.length * self.cycle + rows % self.length
        rows = (rows + (value & 0x3FF) + (self.tops if value & 0x8000 else 0)) % 1024
        self.memory[rows, :lanes] = (data & 0xFFFFFFFF).astype(np.uint32)

    def direct(self, words):
        """GIF packets: registers by address, and pictures."""
        i = 0
        while i + 4 <= len(words):
            low = int(words[i]) | int(words[i + 1]) << 32
            loops, kind, registers = low & 0x7FFF, low >> 58 & 3, low >> 60 or 16
            names = int(words[i + 2]) | int(words[i + 3]) << 32
            i += 4
            if kind == 0:
                for k in range(loops * registers):
                    if names >> (k % registers) * 4 & 15 == 14 and i + 4 <= len(words):
                        self.registers[int(words[i + 2]) & 0xFF] = int(words[i]) | int(words[i + 1]) << 32
                    elif names >> (k % registers) * 4 & 15 in (4, 5, 13):
                        self.owner.frame.notes.add('an effect draws in screen space, which is left out')
                    i += 4
            elif kind == 2:
                to, size = self.registers.get(0x50, 0), self.registers.get(0x52, 0)
                width, height = size & 0xFFF, size >> 32 & 0xFFF
                if to >> 56 & 0x3F == 0 and width * height == loops * 4:
                    self.uploads[to >> 32 & 0x3FFF] = (width, height, words[i:i + loops * 4].copy().view(np.uint8).reshape(height, width, 4))
                i += loops * 4
            else:
                self.owner.frame.notes.add('an effect sends a register list, which is not read')
                return

    def start(self, setup):
        top, self.tops = self.tops, self.base + self.offset - self.tops + self.base if self.offset else self.base
        memory = self.memory
        tag = int(memory[top, 0]) | int(memory[top, 1]) << 32
        count, prim = tag & 0x7FFF, tag >> 47 & 0x7FF
        matrix = memory[MATRIX:MATRIX + 4].copy().view(np.float32).astype(np.float64)
        if setup or self.matrix is None:   # its matrix goes from the world to the screen, with the fog's scale in the last column
            self.matrix = matrix
            return
        if not 3 <= count or top + 1 + count * 3 > 1024:
            return
        rows = memory[top + 1:top + 1 + count * 3].reshape(count, 3, 4)
        st, points = rows[:, 0].copy().view(np.float32).astype(np.float64), rows[:, 2].copy().view(np.float32).astype(np.float64)
        points = np.concatenate([points[:, :3], np.ones((count, 1))], 1)
        if not np.array_equal(matrix, self.matrix):   # vertices of an object
            place = _placed(matrix, self.matrix)
            if place is None:
                return
            points = points @ place
        i = np.arange(count - 2)
        kind, context = prim & 7, prim >> 9 & 1
        if kind == 4:
            tris = np.stack([i, i + 1, i + 2], 1)
        elif kind == 3:
            tris = np.arange(count // 3 * 3).reshape(-1, 3)
        elif kind == 5:
            tris = np.stack([np.zeros_like(i), i + 1, i + 2], 1)
        else:
            return self.owner.frame.notes.add(f'an effect draws primitives of kind {kind}, which are left out')
        clamp = self.registers.get(8 + context, 0)
        self.owner._add(self.owner._texture(self.registers.get(6 + context, 0), self.uploads) if prim & 16 else None,
                        self.registers.get(0x42 + context, 0x44), (clamp & 3, clamp >> 2 & 3), points[:, :3], st[:, :3],
                        np.minimum(rows[:, 1], 255).astype(np.uint8), tris, self.registers.get(0x47 + context, WORLD_TEST))
        return None
