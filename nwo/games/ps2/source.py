"""``Ps2Source``: every model and texture of one PS2 disc, indexed across its levels.

A level carries its own copy of each class it uses, with its own texture table, whose pictures are quantised again for each
level: the same skin differs by a few steps of colour. The source merges copies whose class bytes are equal and whose
pictures look alike (``SAME_LOOK``), and reads the copy with the largest pictures. Outside the levels' class tables it reads what Ratchet holds, his armours, his ship (Going Commando,
Up Your Arsenal), the classes a scene loads (Up Your Arsenal) and the mission classes (Deadlocked).

Paths: ``mobys/<name>``, ``ties/<level>/<name>``, ``shrubs/<level>/<name>``, ``gadgets/<name>``, ``armor/pack_<n>``,
``ship/hull_<n>``; copies of a class that differ get ``@<level>``. The discs hold class numbers only: the names in ``data``
are modders' names. The index is computed once per disc image and kept in the game's cache folder.
"""
from __future__ import annotations

from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
import hashlib
import os
import pickle
import re
import struct
import threading

import numpy as np

from nwo.common import extended, read, sha, write
from nwo.games.ps2 import anim
from nwo.games.ps2 import disc as disc_mod
from nwo.games.ps2 import level as level_mod
from nwo.games.ps2 import moby

INDEX_VERSION = 4
DATA = Path(__file__).resolve().parent / 'data'
LEVELS_KEPT = 3
CLANK = 10
WORKERS = 6
SIGNATURE = 4        # a picture's look: the mean colour of a 4 x 4 grid
SAME_LOOK = 24       # the largest difference of a grid colour (of 255) between two copies of one picture
_ERRORS = (ValueError, IndexError, KeyError, struct.error)
_PARSER_FILES = ('source.py', 'disc.py', 'level.py', 'moby.py', 'gs.py', 'wad.py', 'anim.py')
try:
    _PARSER_SHA = sha(b''.join((Path(__file__).resolve().parent / name).read_bytes() for name in _PARSER_FILES))
except OSError:   # frozen executable without .py sources
    _PARSER_SHA = 'frozen'


def load_names(game):
    """{(kind, number): name} of a game's name table ('level', 'moby', 'tie', 'shrub')."""
    names = {}
    try:
        for line in (DATA / f'{game}.names').read_text(encoding='utf-8').splitlines():
            found = re.match(r'(\w+)\.(\d+)=(.+)', line)
            if found:
                names[found[1], int(found[2])] = found[3].strip()
    except OSError:
        pass
    return names


def safe(name):
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', name).strip('_') or 'unnamed'


def key_of(path):
    return hashlib.sha256(path.encode('utf-8')).hexdigest()[:16]


@dataclass
class Asset:
    """One class as the decoders take it. ``textures`` maps a texture slot to a texture path."""
    kind: str
    blob: bytes
    textures: dict = field(default_factory=dict)
    packets: bytes | None = None   # an armour's packet file, drawn on Ratchet's class ``blob``


def _drawn(blob):
    """Whether a moby class holds packets at all (many are logic only)."""
    head = moby.header(blob)
    return bool(head['packet_table'] and (head['high'] or head['low'] or head['metal'] or moby.bangles(blob, head)))


def signature(picture):
    """(area, the mean colours as bytes) of a picture."""
    rgba = picture.rgba()[:, :, :3].astype(np.float32)
    rows, columns = (np.linspace(0, size, SIGNATURE + 1).astype(int) for size in rgba.shape[:2])
    cells = [rgba[a:max(b, a + 1), c:max(d, c + 1)].mean(axis=(0, 1))
             for a, b in zip(rows, rows[1:]) for c, d in zip(columns, columns[1:])]
    return picture.width * picture.height, np.array(cells).round().astype(np.uint8).tobytes()


def alike(a, b):
    """Whether two lists of signatures (None for a slot without a picture) show the same pictures."""
    if [x is None for x in a] != [x is None for x in b]:
        return False
    left, right = (b''.join(x[1] for x in rows if x is not None) for rows in (a, b))
    if not left:
        return True
    left, right = (np.frombuffer(x, np.uint8).astype(np.int16) for x in (left, right))
    return bool(np.abs(left - right).max() <= SAME_LOOK)


def shared_row(name, reference, data, at, joints, game, inherits=None):
    """What the index keeps of a sequence several models play: dict(name, reference, digest, seconds, own), ``own`` the
    joints it scales without their children."""
    sequence = anim.read(data, at, joints, game, inherits)
    return dict(name=name, reference=reference, digest=anim.digest(sequence), seconds=anim.seconds(sequence),
                own=np.flatnonzero((np.abs(sequence.own_scales - 1) > 1e-6).any((0, 2))).tolist())


def _shared(level):
    """({joint count: [``shared_row``]}, errors) of the sequences a level keeps for Ratchet and for the skins."""
    found, errors, slots = {}, [], level.hero_sequences()
    blocks = {number: level.block(start) for number, start, _w, _s in level.classes('moby') if start > 0
              and number in {0, *level_mod.SHARED_CLASS.get(level.game, {}).values()}}
    jobs = [(blocks[0][8], f'ratchet_{slot:03d}', ('slot', level.number, slot), level.block(at), 0, None)
            for slot, at in slots] if 0 in blocks else []
    for joints, number in level_mod.SHARED_CLASS.get(level.game, {}).items():
        blob = blocks.get(number)
        if blob is not None and blob[8] == joints:
            inherits = moby.skeleton(blob, level.game)['inherits']
            jobs += [(joints, f'ratchet_{slot:03d}', ('class', level.number, number, slot), blob, at, inherits)
                     for slot, at in anim.sequence_offsets(blob)]
    for joints, name, reference, data, at, inherits in jobs:
        try:
            found.setdefault(joints, []).append(shared_row(name, reference, data, at, joints, level.game, inherits))
        except _ERRORS as error:
            errors.append(f'level {level.number} sequence {name}: {error}')
    return found, errors


def scan_level(path, number):
    """The rows of one level: classes [(kind, number, reference, digest, looks, drawn, joints, pictures [(w, h)])], its texture
    tables {group: [(number, w, h)]}, how often it places each moby class, and what could not be read."""
    disc = disc_mod.Disc(path)
    out = dict(level=number, classes=[], textures={}, placed={}, shared={}, errors=[])
    try:
        level = level_mod.Level(disc, number)
        pictures = {}
        for group in level_mod.TEXTURE_TABLES:
            rows = []
            for i in range(level.texture_count(group)):
                try:
                    picture = level.texture(group, i)
                except _ERRORS as error:
                    out['errors'].append(f'level {number} {group} texture {i}: {error}')
                    continue
                if picture is not None:
                    rows.append((i, picture.width, picture.height))
                    if group != 'terrain':   # no class names a terrain texture
                        pictures[group, i] = signature(picture)
            out['textures'][group] = rows
        out['metal'] = [name for name, at in (('chrome', level_mod.CHROME), ('glass', level_mod.GLASS))
                        if level.metal_map(at) is not None]

        def add(kind, class_number, reference, blob, looks, sizes=()):
            try:
                drawn, joints = (_drawn(blob), blob[8]) if kind == 'moby' else (True, 0)
                out['classes'].append((kind, class_number, reference, hashlib.sha1(blob).hexdigest(), looks, drawn, joints,
                                       list(sizes)))
            except _ERRORS as error:
                out['errors'].append(f'level {number} {kind} {class_number}: {error}')
        for kind in level_mod.CLASS_TABLES:
            for row, (class_number, start, _word, slots) in enumerate(level.classes(kind)):
                if start <= 0:   # listed, but not in this level's core
                    continue
                looks = [pictures.get((kind, s)) for s in slots]
                try:
                    add(kind, class_number, ('level', number, kind, row), level.block(start), looks)
                except _ERRORS as error:
                    out['errors'].append(f'level {number} {kind} {class_number}: {error}')
        rows = {class_number: slots for class_number, start, _word, slots in level.classes('moby') if start <= 0}
        for class_number, blob in level.gadgets().items():   # their texture slots are in a class row without a class
            add('moby', class_number, ('hand', number, class_number), blob,
                [pictures.get(('moby', s)) for s in rows.get(class_number, ())])
        for what, rows in (('scene', level.scene_classes()), ('mission', level.mission_classes(set()))):
            try:
                for place, class_number, blob, own in rows:
                    add('moby', class_number, (what, number, place, class_number), blob, [signature(p) for p in own],
                        [(p.width, p.height) for p in own])
            except _ERRORS as error:
                out['errors'].append(f'level {number} {what} classes: {error}')
        try:
            out['shared'], failed = _shared(level)
            out['errors'] += failed
        except _ERRORS as error:
            out['errors'].append(f'level {number} shared sequences: {error}')
        try:
            out['placed'] = level.placed_classes()
        except _ERRORS as error:
            out['errors'].append(f'level {number} placements: {error}')
    except _ERRORS as error:
        out['errors'].append(f'level {number} is left out: {error}')
    finally:
        disc.close()
    return out


def _scan_levels(path, numbers):
    """``scan_level`` of every level, in worker processes where they start, else here."""
    try:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        from concurrent.futures.process import BrokenProcessPool
        workers = min(WORKERS, max(1, (os.cpu_count() or 2) - 1), len(numbers))
        if workers > 1:
            try:
                with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn')) as pool:
                    return list(pool.map(scan_level, [str(path)] * len(numbers), numbers))
            except (BrokenProcessPool, pickle.PicklingError):
                pass
    except (ImportError, OSError):
        pass
    return [scan_level(str(path), number) for number in numbers]


class Ps2Source:
    """The archive surface (the duck type ``LunaSource`` has) over one PS2 disc image."""
    verify_repeats = False

    def __init__(self, image, output, log=None, cache_dir=None, game_id=None):
        self.image_path, self.root, self.output = Path(image), Path(image), Path(output)
        self.log = log or (lambda *_a, **_k: None)
        self.cache_dir = Path(cache_dir) if cache_dir else Path(output)
        self.disc = disc_mod.Disc(image)
        self.game, self.game_id = self.disc.game, game_id or self.disc.game
        stat = os.stat(extended(self.image_path))
        self.layout_identity = sha(repr((INDEX_VERSION, self.game, self.disc.identity.serial, stat.st_size, int(stat.st_mtime),
                                         _PARSER_SHA)).encode())
        self.names = load_names(self.game)
        self.warnings, self._levels, self._memo, self._lock = [], OrderedDict(), OrderedDict(), threading.RLock()
        try:
            index = self._cached_index()
            if index is None:
                index = self._build_index()
                self._store_index(index)
            self._apply(index)
        except BaseException:
            self.disc.close()
            raise

    # -- index -------------------------------------------------------------------------------------

    def _index_path(self):
        return self.cache_dir / f'ps2_index_{self.layout_identity[:24]}.pickle'

    def _cached_index(self):
        try:
            with open(extended(self._index_path()), 'rb') as f:
                index = pickle.load(f)
            return index if index.get('version') == INDEX_VERSION else None
        except Exception:   # absent, stale or unreadable: build again
            return None

    def _store_index(self, index):
        try:
            write(self._index_path(), pickle.dumps(index, protocol=pickle.HIGHEST_PROTOCOL))
        except OSError:
            pass

    def level_name(self, number):
        name = self.names.get(('level', number))
        return f'{number:02d}_{safe(name)}' if name else f'{number:02d}'

    def _packs(self):
        """(kind, number, reference, digest, looks, drawn, joints, sizes) of the global files' models."""
        rows, errors = [], []

        def collect(what, items):
            try:
                for number, blob, pictures in items:
                    packets = moby.is_packet_file(blob)
                    drawn = bool(packets and (blob[0] or blob[1])) or (not packets and _drawn(blob))
                    rows.append((what, number, (what, number), hashlib.sha1(blob).hexdigest(),
                                 [signature(p) for p in pictures], drawn, 0 if packets else blob[8], [(p.width, p.height) for p in pictures]))
            except _ERRORS as error:
                errors.append(f'{what} files: {error}')
        collect('armor', level_mod.armor_packs(self.disc))
        collect('gadget', level_mod.gadget_banks(self.disc))
        try:
            hulls, paints = level_mod.ship_files(self.disc)
            collect('ship', [(i, hull, paints) for i, hull in enumerate(hulls)])
        except _ERRORS as error:
            errors.append(f'ship files: {error}')
        try:
            for number, blob, pictures in level_mod.own_ships(self.disc):
                rows.append(('moby', number, ('own_ship', number), hashlib.sha1(blob).hexdigest(), [signature(p) for p in pictures],
                             _drawn(blob), blob[8], [(p.width, p.height) for p in pictures]))
        except _ERRORS as error:
            errors.append(f"Ratchet's ships: {error}")
        try:
            skins = [(p.width, p.height) for p in level_mod.clank_skins(self.disc)]
        except _ERRORS as error:
            skins, errors = [], errors + [f'Clank skins: {error}']
        return rows, skins, errors

    def _build_index(self):
        numbers = [entry.number for entry in self.disc.levels]
        self.log('scan', message=f'Indexing {len(numbers)} levels')
        scans = _scan_levels(self.image_path, numbers)
        packs, skins, errors = self._packs()
        errors = [e for scan in scans for e in scan['errors']] + errors
        merged = OrderedDict()
        for rows, level in [(scan['classes'], scan['level']) for scan in scans] + [(packs, None)]:
            for kind, number, reference, digest, looks, drawn, joints, sizes in rows:
                copies, area = merged.setdefault((kind, number, digest), []), sum(x[0] for x in looks if x is not None)
                item = next((it for it in copies if alike(it['looks'], looks)), None)
                if item is None:
                    item = dict(kind=kind, number=number, hash=digest, looks=looks, area=area, drawn=drawn, joints=joints,
                                references=[], sizes=sizes)
                    copies.append(item)
                if area > item['area']:   # the copy with the largest pictures is the one read
                    item.update(looks=looks, area=area, sizes=sizes)
                    item['references'].insert(0, reference)
                else:
                    item['references'].append(reference)
        placed = Counter()
        for scan in scans:
            placed.update(scan['placed'])
        models = self._name_models([item for copies in merged.values() for item in copies], placed)
        shared, failed = self._merge_shared([scan['shared'] for scan in scans])
        errors += failed
        return dict(version=INDEX_VERSION, models=models, skins=skins, errors=errors, shared=shared,
                    levels={s['level']: dict(textures=s['textures'], metal=s.get('metal', [])) for s in scans})

    def _merge_shared(self, levels):
        """({joint count: [``shared_row``]}, errors): each shared sequence once, by slot; one that differs in some level is
        listed again as ``<name>@<level>``. Ratchet's menu sequences follow."""
        found, errors = {}, []
        for level in levels:
            for joints, rows in level.items():
                for row in rows:
                    known = found.setdefault(joints, {}).setdefault(row['name'], [])
                    if all(row['digest'] != other['digest'] for other in known):
                        known.append(row)
        merged = {}
        for joints, names in found.items():
            merged[joints] = [dict(row, name=name + (f'@{self.level_name(row["reference"][1])}' if i else ''))
                              for name, rows in sorted(names.items()) for i, row in enumerate(rows)]
        hero = max((j for j, rows in merged.items() if rows[0]['reference'][0] == 'slot'), default=None)
        if hero is not None:
            try:
                menu = level_mod.menu_sequences(self.disc)
            except _ERRORS as error:
                menu, errors = [], [f'menu sequences: {error}']
            for i, data in menu:
                try:
                    merged[hero].append(shared_row(f'menu_{i:02d}', ('menu', i), data, 0, hero, self.game))
                except _ERRORS as error:
                    errors.append(f'menu sequence {i}: {error}')
        return merged, errors

    def _name_models(self, items, placed):
        groups = OrderedDict()
        for item in items:
            kind, number, first = item['kind'], item['number'], item['references'][0]
            name = self.names.get(('moby' if kind == 'gadget' else kind, number))
            stem = f'{number:04d}' + (f'_{safe(name)}' if name else '')
            if kind == 'moby':
                base = f'{"gadgets" if first[0] == "hand" else "mobys"}/{stem}'
            elif kind in ('tie', 'shrub'):
                base = f'{kind}s/{self.level_name(first[1])}/{stem}'
            else:
                base = {'gadget': f'gadgets/{stem}', 'armor': f'armor/pack_{number:02d}', 'ship': f'ship/hull_{number}'}[kind]
            groups.setdefault(base, []).append(item)
        rows, used = [], set()
        for base, members in groups.items():
            members.sort(key=lambda it: -len(it['references']))   # the copy most levels share takes the plain name
            for position, item in enumerate(members):
                first, path = item['references'][0], base
                if position:
                    where = self.level_name(first[1]) if first[0] in ('level', 'hand', 'scene', 'mission') else f'{position}'
                    path = base + '@' + where + {'level': ''}.get(first[0], f'_{first[0]}')
                stem, extra = path, 2
                while path in used:
                    path, extra = f'{stem}_{extra}', extra + 1
                used.add(path)
                rows.append(dict({k: v for k, v in item.items() if k not in ('looks', 'area')}, path=path, key=key_of(path), instances=placed.get(item['number'], 0)
                                 if item['kind'] == 'moby' else 0))
        rows.sort(key=lambda r: r['path'])
        return rows

    def _apply(self, index):
        self.index = index
        self.warnings += index['errors'][:50]
        self.entries, self.by_path = {}, {}
        for row in index['models']:
            self._add(row['path'], 'model', row)
        for number, info in sorted(index['levels'].items()):
            for group, rows in info['textures'].items():
                for i, width, height in rows:
                    self._texture(self.level_texture(number, group, i), ('level', number, group, i), width, height)
            for name in info['metal']:
                size = 128 if name == 'chrome' else 64
                self._texture(f'textures/{self.level_name(number)}/{name}', ('metal', number, name), size, size)
        for row in index['models']:
            for i, (width, height) in enumerate(row['sizes']):
                self._texture(self.own_texture(row, i), ('own', row['references'][0], i), width, height)
        for i, (width, height) in enumerate(index['skins']):
            self._texture(f'textures/clank/skin_{i}', ('skin', i), width, height)
        self._add('materials/untextured', 'material', dict(texture=None, opaque=True))

    def _add(self, path, kind, extra):
        key = key_of(path)
        self.entries[key] = dict(id=key, path=path, original_path=path, built_path='', type=kind, language='',
                                 order=len(self.entries), occurrences=[], asset_id=int(key, 16), streamed=False, ps2=extra)
        self.by_path[path] = [key]

    def _texture(self, path, locator, width, height):
        self._add(path, 'texture', dict(locator=locator, width=width, height=height))
        tail = path.split('/', 1)[1]
        self._add(f'materials/{tail}', 'material', dict(texture=path, opaque=False))
        if locator[0] == 'level' and locator[2] == 'tie':   # a tie's own blend setting may ignore the texels' alpha
            self._add(f'materials/{tail}_opaque', 'material', dict(texture=path, opaque=True))

    def level_texture(self, number, group, i):
        return f'textures/{self.level_name(number)}/{group}_{i:04d}'

    @staticmethod
    def own_texture(row, i):
        """A texture stored with its class rather than in a level's table."""
        return f'textures/{row["path"].replace("/", "_")}/{i:02d}'

    # -- reading -----------------------------------------------------------------------------------

    def level(self, number):
        with self._lock:
            level = self._levels.get(number)
            if level is None:
                level = self._levels[number] = level_mod.Level(self.disc, number)
                while len(self._levels) > LEVELS_KEPT:
                    self._levels.popitem(last=False)
            self._levels.move_to_end(number)
            return level

    def remember(self, key, build):
        with self._lock:
            if key not in self._memo:
                self._memo[key] = build()
                while len(self._memo) > 6:
                    self._memo.popitem(last=False)
            self._memo.move_to_end(key)
            return self._memo[key]

    def _own(self, reference):
        """(class bytes, its pictures) of a class stored outside the levels' class tables."""
        what = reference[0]
        if what == 'hand':
            return self.level(reference[1]).gadgets()[reference[2]], []
        if what == 'scene':
            rows = self.remember(reference[:2], lambda: list(self.level(reference[1]).scene_classes()))
            return next((b, p) for scene, number, b, p in rows if (scene, number) == reference[2:])
        if what == 'mission':
            rows = self.remember(reference[:2], lambda: list(self.level(reference[1]).mission_classes(set())))
            return next((b, p) for mission, number, b, p in rows if (mission, number) == reference[2:])
        if what == 'ship':
            hulls, paints = self.remember(('ship',), lambda: level_mod.ship_files(self.disc))
            return hulls[reference[1]], paints
        if what == 'own_ship':
            rows = self.remember((what,), lambda: level_mod.own_ships(self.disc))
            return next((b, p) for number, b, p in rows if number == reference[1])
        reader = level_mod.armor_packs if what == 'armor' else level_mod.gadget_banks
        rows = self.remember((what,), lambda: list(reader(self.disc)))
        return next((b, p) for number, b, p in rows if number == reference[1])

    def shared_sequences(self, row, joints):
        """The index's ``shared_row``s a moby model plays besides its own: Ratchet's for his class and his armours, a
        ``SHARED_CLASS``'s for the classes on its skeleton."""
        donors = level_mod.SHARED_CLASS.get(self.game, {})
        if joints in donors:
            return [] if row['number'] == donors[joints] and row['kind'] == 'moby' else self.index['shared'].get(joints, [])
        return self.index['shared'].get(joints, []) if row['kind'] == 'armor' or row['number'] == 0 else []

    def shared_sequence(self, reference):
        """(data, offset) of a shared sequence."""
        if reference[0] == 'menu':
            return self.remember(('menu',), lambda: dict(level_mod.menu_sequences(self.disc)))[reference[1]], 0
        level = self.level(reference[1])
        if reference[0] == 'slot':
            return level.block(dict(level.hero_sequences())[reference[2]]), 0
        blob = level.block(next(start for number, start, _w, _s in level.classes('moby')
                                if number == reference[2] and start > 0))
        return blob, dict(anim.sequence_offsets(blob))[reference[3]]

    def hero(self):
        """Ratchet's class (number 0), whose skeleton his armours are drawn on."""
        for row in self.index['models']:
            if row['kind'] == 'moby' and row['number'] == 0:
                for what, number, _kind, at in (r for r in row['references'] if r[0] == 'level'):
                    level = self.level(number)
                    return level.block(level.classes('moby')[at][1])
        raise ValueError('the disc has no Ratchet class')

    def asset(self, key, reference=None) -> Asset:
        """The class of a model entry with its texture paths; ``reference`` (one of the entry's) picks the copy to read."""
        row = self.model(key)
        reference = reference or row['references'][0]
        if reference[0] == 'level':
            _what, number, kind, at = reference
            level = self.level(number)
            _number, start, word, slots = level.classes(kind)[at]
            textures = {i: self.level_texture(number, kind, s) for i, s in enumerate(slots) if s != level_mod.EMPTY}
            if kind == 'moby':
                self._metal(textures, number)
                if word == 2 and self.index['skins']:   # the class loader binds Clank's current skin
                    textures.setdefault(0, 'textures/clank/skin_0')
            return Asset(kind, level.block(start), textures)
        blob, pictures = self._own(reference)
        textures = {i: self.own_texture(row, i) for i in range(len(pictures))}
        if reference[0] == 'scene' and reference[-1] == CLANK and not pictures and self.index['skins']:
            textures[0] = 'textures/clank/skin_0'   # inferred: a scene's Clank comes without a picture, as his class 601
        if reference[0] == 'hand':
            slots = next((sl for n, _o, _w, sl in self.level(reference[1]).classes('moby') if n == reference[2]), ())
            textures = {i: self.level_texture(reference[1], 'moby', s) for i, s in enumerate(slots) if s != level_mod.EMPTY}
        self._metal(textures, reference[1] if reference[0] in ('hand', 'scene', 'mission') else None)
        if moby.is_packet_file(blob):
            return Asset('moby', self.hero(), textures, packets=blob)
        return Asset('moby', blob, textures)

    def _metal(self, textures, number):
        if number is None:   # a global file: any level's maps
            number = next((n for n, info in sorted(self.index['levels'].items()) if info['metal']), None)
        for name in self.index['levels'].get(number, {}).get('metal', ()):
            textures[{'chrome': -2, 'glass': -3}[name]] = f'textures/{self.level_name(number)}/{name}'

    def picture(self, path):
        """The ``gs.Picture`` of a texture path."""
        keys = self.resolve(path)
        if not keys or self.entries[keys[0]]['type'] != 'texture':
            raise KeyError(path)
        what, *rest = self.entries[keys[0]]['ps2']['locator']
        if what == 'level':
            found = self.level(rest[0]).texture(rest[1], rest[2])
        elif what == 'metal':
            found = self.level(rest[0]).metal_map(level_mod.CHROME if rest[1] == 'chrome' else level_mod.GLASS)
        elif what == 'own':
            found = self._own(rest[0])[1][rest[1]]
        else:
            found = self.remember(('skins',), lambda: level_mod.clank_skins(self.disc))[rest[0]]
        if found is None:
            raise ValueError(f'{path} has no picture')
        return found

    # -- the archive surface -------------------------------------------------------------------------

    def resolve(self, reference):
        return list(self.by_path.get(reference, []))

    def ids_of_type(self, kind):
        return [k for k, e in sorted(self.entries.items(), key=lambda kv: kv[1]['path']) if e['type'] == kind]

    def type_counts(self):
        return dict(Counter(e['type'] for e in self.entries.values()))

    def model(self, key):
        entry = self.entries.get(key)
        if entry is None or entry['type'] != 'model':
            raise KeyError(key)
        return entry['ps2']

    def bytes(self, key, language=None):
        """(bytes, sha256): a model's class (an armour's packet file), a texture's palette and index bytes, or a
        material's texture path (the games have no material records)."""
        entry = self.entries.get(key)
        if entry is None:
            raise KeyError(key)
        if entry['type'] == 'model':
            asset = self.asset(key)
            data = asset.packets if asset.packets is not None else asset.blob
        elif entry['type'] == 'texture':
            picture = self.picture(entry['path'])
            data = picture.palette + picture.pixels
        else:
            data = repr(sorted(entry['ps2'].items())).encode()
        return data, sha(data)

    def asset_data(self, key):
        return self.bytes(key)[0]

    def asset_references(self, key):
        return []

    def decode(self, key):
        entry = self.entries[key]
        data, digest = self.bytes(key)
        target = self.output / 'decoded_sources' / key / (safe(entry['path'].rsplit('/', 1)[-1]) + '.class')
        try:
            if sha(read(target)) == digest:
                return target
        except OSError:
            pass
        write(target, data)
        return target

    def checkpoint(self):
        pass

    def close(self):
        self.disc.close()
