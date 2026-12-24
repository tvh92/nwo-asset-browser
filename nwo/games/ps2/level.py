"""One level of a PS2 game: its core index and data, its class tables and its textures.

Written from Wrench (https://github.com/chaoticgd/wrench, GPL-3.0-or-later, by chaoticgd and contributors):
``src/wrenchbuild/level/level_core.h/.cpp``, ``level_data_wad.cpp``, ``level_classes.cpp``, ``level_textures.cpp``,
``level_wad.cpp`` (missions), ``common/collection_asset.cpp`` (mission classes) and ``globals/armor_wad.cpp``. The gadget
banks, his ship and the classes Up Your Arsenal binds a run-time picture to follow OpenRAC's notes
(https://github.com/OpenRAC/OpenRAC, ``extractor/wads.py``, ``level.py`` and ``moby_class.py``, MIT, Copyright (c) 2026
Krystof "Lynder063" Malinda).
"""
from __future__ import annotations

from bisect import bisect_right
import struct

from nwo.games.ps2 import gs, wad

# (offset, size) pairs of the level data's header.
SECTIONS = {
    'rac1': ('overlay', 'sound_bank', 'core_index', 'gs_ram', 'hud_header', 'hud0', 'hud1', 'hud2', 'hud3', 'hud4', 'core_data'),
    'rac2': ('overlay', 'core_index', 'gs_ram', 'hud_header', 'hud0', 'hud1', 'hud2', 'hud3', 'hud4', 'core_data'),
    'rac4': ('moby8355_pvars', 'overlay', 'core_index', 'gs_ram', 'hud_header', 'hud0', 'hud1', 'hud2', 'hud3', 'hud4',
             'core_data', 'art_instances', 'gameplay_core'),
}
SECTIONS['rac3'] = SECTIONS['rac2']
CLASS_TABLES = {'moby': (0x18, 32), 'tie': (0x20, 32), 'shrub': (0x28, 48)}
TEXTURE_TABLES = {'terrain': 0x30, 'moby': 0x38, 'tie': 0x40, 'shrub': 0x48}
CHROME, GLASS = 0x90, 0x98   # core index: the chrome (128 x 128) and glass (64 x 64) maps' pixels and palettes
EMPTY = 0xFF
# The moby instance table: the gameplay file's word, the record size and the class number's place in it.
INSTANCES = {'rac1': (0x44, 0x78, 0x18), 'rac2': (0x4C, 0x88, 0x28), 'rac3': (0x4C, 0x88, 0x28), 'rac4': (0x30, 0x70, 0x10)}


class Level:
    """A level's decompressed core (kept while the object lives)."""

    def __init__(self, disc, number):
        self.disc, self.game, self.number = disc, disc.game, number
        self.entry = disc.level(number)
        data = disc.image.sectors(*self.entry.ranges['data'])
        self._data, self._ranges = data, {}
        for i, name in enumerate(SECTIONS[self.game]):
            offset, size = struct.unpack_from('<ii', data, i * 8)
            if offset > 0 and size > 0:
                self._ranges[name] = (offset, size)
        self.index, self.core, self.gs_ram = (self.section(n) for n in ('core_index', 'core_data', 'gs_ram'))
        if len(self.core) != struct.unpack_from('<I', self.index, 0x8C)[0]:
            raise ValueError('its data unpacks to another size than its index gives, as it does where the disc image is '
                             'damaged')
        self.bounds = self._bounds()
        self._stash, self._stashed = self._stashed_textures()

    def section(self, name):
        if name not in self._ranges:
            raise ValueError(f'level {self.number} has no {name} section')
        offset, size = self._ranges[name]
        return wad.unpack(self._data[offset:offset + size])

    def table(self, at, size):
        """The entries of a (count, offset) table of the core index."""
        count, offset = struct.unpack_from('<ii', self.index, at)
        if count < 0 or offset < 0 or offset + count * size > len(self.index):
            raise ValueError(f'level {self.number}: table 0x{at:X} runs past the core index')
        return [self.index[offset + i * size:offset + (i + 1) * size] for i in range(count)]

    def _bounds(self):
        """Where each core block starts: a block has no size of its own and ends where the next one starts."""
        index = self.index
        words = {struct.unpack_from('<i', index, at)[0] for at in (0x08, 0x0C, 0x10, 0x14, 0x60)}
        for at, size in CLASS_TABLES.values():
            words.update(struct.unpack_from('<i', row)[0] for row in self.table(at, size))
        words.update(offset for _slot, offset in self.hero_sequences())
        if self.game == 'rac1':
            words.update(struct.unpack_from('<i', row)[0] for row in self.table(0x80, 16))
        elif self.game != 'rac4':
            words.add(struct.unpack_from('<i', index, 0xB4)[0])
        return sorted({w for w in words if 0 < w < len(self.core)} | {len(self.core)})

    def block(self, start):
        i = bisect_right(self.bounds, start)
        if start < 0 or i == len(self.bounds):
            raise ValueError(f'level {self.number}: core block 0x{start:X} lies outside the core')
        return self.core[start:self.bounds[i]]

    def hero_sequences(self):
        """[(slot, core offset)] of Ratchet's own animation sequences (Deadlocked keeps his in a class, ``SHARED_CLASS``)."""
        at = struct.unpack_from('<i', self.index, 0x78)[0]
        if self.game == 'rac4' or at <= 0:
            return []
        return [(i, o) for i, o in enumerate(struct.unpack_from('<256i', self.index, at)) if o > 0]

    # -- classes -----------------------------------------------------------------------------------

    def classes(self, kind):
        """[(class number, core offset, table word +8, the 16 texture slots)] of one kind."""
        at, size = CLASS_TABLES[kind]
        rows = []
        for row in self.table(at, size):
            start, number, word = struct.unpack_from('<3i', row)
            rows.append((number, start, word, tuple(row[16:32])))
        return rows

    def gadgets(self):
        """Ratchet & Clank: {class number: decompressed class} of the items in his hand."""
        found = {}
        if self.game == 'rac1':
            for row in self.table(0x80, 16):
                offset, number, size, _pad = struct.unpack('<4i', row)
                if 0 < offset < len(self.core) and size > 0:
                    found[number] = wad.unpack(self.core[offset:offset + size])
        return found

    def gameplay(self):
        """The level's gameplay file, or b'' for a level without one."""
        if self.game == 'rac4':
            return self.section('gameplay_core')
        return wad.unpack(self.disc.image.sectors(*self.entry.ranges['gameplay'])) if 'gameplay' in self.entry.ranges else b''

    def placed_classes(self):
        """{moby class number: instances} the level's gameplay file places."""
        word, size, class_at = INSTANCES[self.game]
        data = self.gameplay()
        if not data:
            return {}
        start = struct.unpack_from('<i', data, word)[0]
        placed = {}
        if start > 0:
            for i in range(struct.unpack_from('<i', data, start)[0]):
                number = struct.unpack_from('<i', data, start + 16 + i * size + class_at)[0]
                placed[number] = placed.get(number, 0) + 1
        return placed

    # -- textures ----------------------------------------------------------------------------------

    def _stashed_textures(self):
        """(GS RAM offset, texture numbers) of the moby textures the later games keep in GS memory for good."""
        if self.game == 'rac1' or struct.unpack_from('<i', self.index, 0x84)[0] <= 0:
            return 0, frozenset()
        count, offset = struct.unpack_from('<ii', self.index, 0)
        base = struct.unpack_from('<i', self.index, offset + count * 16 + 8)[0]
        classes, at = set(), struct.unpack_from('<i', self.index, 0xAC)[0]
        while (number := struct.unpack_from('<h', self.index, at)[0]) >= 0:
            classes.add(number)
            at += 2
        return base, frozenset(s for number, _o, _w, slots in self.classes('moby') if number in classes
                               for s in slots if s != EMPTY)

    def texture_count(self, group):
        return struct.unpack_from('<i', self.index, TEXTURE_TABLES[group])[0]

    def texture(self, group, number):
        """The picture of entry ``number`` of a texture table, or None for an entry without one."""
        count, offset = struct.unpack_from('<ii', self.index, TEXTURE_TABLES[group])
        if not 0 <= number < count:
            raise ValueError(f'level {self.number} has no {group} texture {number}')
        pixels, width, height, _kind, palette = struct.unpack_from('<i4H', self.index, offset + number * 16)
        if not width or not height:
            return None
        if group == 'moby' and number in self._stashed:
            source, start = self.gs_ram, self._stash + pixels
        else:
            source, start = self.core, struct.unpack_from('<i', self.index, 0x60)[0] + pixels
        return gs.picture(width, height, source[start:start + width * height],
                          self.gs_ram[palette * 256:palette * 256 + gs.PALETTE_BYTES], self.game == 'rac4')

    def metal_map(self, at):
        """The chrome or glass map (``CHROME``, ``GLASS``) metal packets are drawn with, or None."""
        size = 128 if at == CHROME else 64
        pixels, palette = struct.unpack_from('<ii', self.index, at)
        if self.game != 'rac1':   # the first two pictures of the stash
            if not self._stash:
                return None
            pixels += self._stash
        elif pixels <= 0:
            return None
        try:
            return gs.picture(size, size, self.gs_ram[pixels:pixels + size * size],   # unswizzled on Deadlocked too
                              self.gs_ram[palette:palette + gs.PALETTE_BYTES])
        except ValueError:
            return None

    # -- classes loaded while the level plays -------------------------------------------------------

    def mission_classes(self, seen=None):
        """Deadlocked: (mission, class number, class, its pictures) of the mission classes. ``seen`` (a set of digests)
        skips class files already read: many missions share one."""
        import hashlib
        for mission, sector, _count in self.entry.missions:
            _io, _is, offset, size = struct.unpack('<4i', self.disc.image.read(sector * 2048, 16))
            if offset <= 0 or size <= 16:
                continue
            raw = self.disc.image.read(self.entry.base * 2048 + offset, size)
            digest = hashlib.sha1(raw).digest()
            if seen is not None:
                if digest in seen:
                    continue
                seen.add(digest)
            for row in class_file(wad.unpack(raw)):
                yield (mission, *row)

    def scene_classes(self):
        """Up Your Arsenal: (scene, class number, class, its pictures) of the classes a scene loads while it plays."""
        if self.game != 'rac3' or not self.entry.scene:
            return
        header, base, sectors = self.entry.scene
        words = struct.unpack(f'<{len(header) // 4}i', header)
        starts = sorted({w for w in words[2:] if 0 < w < sectors} | {sectors})
        for scene, first in enumerate(range(2, len(words) - 82, 83)):   # 83 words a scene, word 12 its class file
            sector = words[first + 12]
            if 0 < sector < sectors:
                raw = self.disc.image.sectors(base + sector, starts[starts.index(sector) + 1] - sector)
                for row in scene_file(wad.unpack(raw)):
                    yield (scene, *row)


def _rows(data, entries):
    """(class number, class, pictures offset) of [(number, class offset, pictures offset)], blocks bounded by the next."""
    bounds = sorted({len(data)} | {o for _n, c, p in entries for o in (c, p) if o > 0})
    for number, start, pictures in entries:
        if 0 < start < len(data):
            yield number, data[start:bounds[bisect_right(bounds, start)]], pictures


def class_file(data):
    """(class number, class, pictures) of a Deadlocked mission's class file. Its pictures, like the armours', are stored in
    rows, not in the level textures' block order."""
    count = struct.unpack_from('<i', data)[0]
    if not 0 <= count <= 512:
        raise ValueError(f'unexpected mission class count {count}')
    entries = [struct.unpack_from('<3i', data, 16 + i * 16) for i in range(count)]
    for number, blob, pictures in _rows(data, entries):
        yield number, blob, gs.pif_list(data, pictures) if pictures > 0 else []


def scene_file(data):
    """(class number, class, pictures) of an Up Your Arsenal scene's class file: rows up to a class number -1."""
    entries = []
    for at in range(0, len(data) - 15, 16):
        number, pictures, start, pad = struct.unpack_from('<4i', data, at)
        if number == -1:
            break
        if pad or not 0 < start < len(data) or not 0 <= pictures < len(data):
            return
        entries.append((number, start, pictures))
    for number, blob, pictures in _rows(data, entries):
        yield number, blob, gs.pif_list(data, pictures) if pictures else []


# -- packs of the later games' global files --------------------------------------------------------------

def _global_table(disc, sizes):
    return next((t for t in disc.tables if len(t) in sizes), None)


def armor_packs(disc):
    """(number, mesh file or class, pictures) of Ratchet's packs: his armours and skins, then his wrenches. Going Commando
    and Up Your Arsenal store packets only, drawn on his class's skeleton; Deadlocked stores whole classes.
    0xC8 is the Going Commando PAL review disc's table (12 packs, where the retail games' has 15)."""
    table = _global_table(disc, (0xC8, 0xF8, 0x398, 0x228, 0x248))
    if table is None:
        return
    count = {0xC8: 12, 0xF8: 15, 0x398: 56, 0x228: 20, 0x248: 22}[len(table)]
    for number, (mesh, mesh_count, pictures, picture_count) in enumerate(disc.ranges(table, 8, count, 4)):
        if mesh_count > 0:
            data = wad.unpack(disc.image.sectors(mesh, mesh_count))
            lists = wad.unpack(disc.image.sectors(pictures, picture_count)) if picture_count > 0 else b''
            yield number, data, gs.pif_list(lists) if lists else []


def gadget_banks(disc):
    """(class number, class, pictures) of what Ratchet holds (Going Commando, Up Your Arsenal): 48 rows of (class,
    sector, sectors, sound sector, sectors); a bank starts with the offsets of its class and its picture, counted from
    the file's first sector."""
    table = _global_table(disc, (0x3C8,))
    if table is None:
        return
    base = struct.unpack_from('<i', table, 4)[0]
    for i in range(48):
        number, sector, count = struct.unpack_from('<3i', table, 8 + i * 20)
        if not number or count <= 0:
            continue
        bank = disc.image.sectors(base + sector, count)
        blob, _size, pictures, _size2 = struct.unpack_from('<4i', bank)
        start = sector * 2048
        yield number, wad.unpack(bank[blob - start:]), gs.pif_list(wad.unpack(bank[pictures - start:]))


# Classes whose sequences other classes with the same skeleton play: {game: {joint count: class number}}. 5916 is Up Your
# Arsenal's multiplayer Ratchet, 9207 a class without a mesh that holds Deadlocked's Ratchet's.
SHARED_CLASS = {'rac3': {86: 5916}, 'rac4': {107: 9207}}
MENU_SEQUENCES = {0x1848: 0x38, 0x2AB0: 0x258}   # HUD table size: where its 28 Ratchet sequences are listed


def menu_sequences(disc):
    """[(number, sequence)] of the Ratchet sequences the menus play (Deadlocked's table lists none)."""
    if disc.game == 'rac1':   # in the main table, whose sectors are absolute
        rows = [struct.unpack_from('<2i', disc.toc, 0x18 + i * 8) for i in range(28)]
    else:
        table = _global_table(disc, MENU_SEQUENCES) if disc.game != 'rac4' else None
        rows = disc.ranges(table, MENU_SEQUENCES[len(table)], 28) if table is not None else []
    return [(i, wad.unpack(disc.image.sectors(sector, count))) for i, (sector, count) in enumerate(rows) if count > 0]


SHIP_CLASS = 3412
SPACE = {0xBA8: (0xAB8, 3, 0xAD0, 18), 0xC30: (0xAE0, 3, 0xAF8, 32)}   # header size: (hulls, count, paints, count)


def ship_files(disc):
    """([hull class], [paint]) of Ratchet's ship in Going Commando and Up Your Arsenal, ([], []) where the table's place
    is not known (the Going Commando review disc)."""
    table = _global_table(disc, SPACE)
    if table is None:
        return [], []
    hulls, hull_count, paints, paint_count = SPACE[len(table)]
    bodies = [wad.unpack(disc.image.sectors(s, n)) for s, n in disc.ranges(table, hulls, hull_count) if n > 0]
    pictures = [gs.pif(wad.unpack(disc.image.sectors(s, n)), 0) for s, n in disc.ranges(table, paints, paint_count) if n > 0]
    return bodies, pictures


def own_ships(disc):
    """[(class number, class, its picture)] of Ratchet's ships in Ratchet & Clank: four files (OpenRAC, port/assets/world/spaceships.h)
    of the offsets of a ship, its picture and another class with one, which is left out."""
    found = []
    for i in range(4 if disc.game == 'rac1' else 0):
        sector, count = struct.unpack_from('<2i', disc.toc, 0x12C8 + i * 8)
        data = disc.image.sectors(sector, count)
        blob, pictures, end = struct.unpack_from('<3i', data)
        found.append((530 + i, data[blob:end], gs.pif_list(data, pictures)))
    return found


def clank_skins(disc):
    """Up Your Arsenal: Clank's pictures, which the class loader binds over every class whose table word +8 is 2."""
    table = _global_table(disc, (0x398,))
    if table is None:
        return []
    return [gs.pif(wad.unpack(disc.image.sectors(s, n)), 0) for s, n in disc.ranges(table, 0x388, 2) if n > 0]
