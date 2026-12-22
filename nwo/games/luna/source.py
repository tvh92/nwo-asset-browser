"""``LunaSource``: every model, material and texture of an old-engine PS3 game, indexed across its levels.

Ported from ReLunacy (https://github.com/VELD-Dev/ReLunacy, GPL-3.0), by NefariousTechSupport, VELD-Dev and
contributors, for the instance names: ``Loading/Readers/OldInstanceNames.cs`` (``instances.lua``) and
``Loading/Readers/OldGameplayReader.cs`` (gameplay.dat section 0x7340 and the class data's section 0x25200).

Every level carries its own copy of each moby (Ratchet is in 17 ToD levels) and tie, indexed by position. The source
merges copies whose geometry bytes are equal. Where a level ships ``USRDIR/built/levels/<level>/debug.dat`` (Quest for
Booty), it names mobys (section 0x9480), ties (0x9280) and materials (0x5D00: the material and its four source texture
paths), each by index (ReLunacy ``Loading/Readers/DebugReader.cs``). Without it (Tools of Destruction's PSN release) a moby
is named after the class of its placed instances (gameplay.dat 0x7340: 0x48-byte records, +0x00 pointer to a small IGHW whose section 0x25200 starts
with the class number, +0x3C u16 moby index; class names from ``data/tod.classes``) and, when several models share a
class, after its instances' names in ``built/levels/<level>/instances.lua`` (``packed/game/global_cached.psarc``).
A moby no instance places (heroes' gear, spawned enemies) goes under ``mobys/_unplaced``; ties go under
``ties/<level>``. Textures and materials stay per level: ``textures/<level>/tex_<n>``, ``materials/<level>/<n>``, with the
debug.dat name appended where there is one.

A new-engine game (A Crack in Time) names its assets itself: a moby's section 0xD200 and a tie's record +0x64 hold its
source path (``characters/hero/ratchet_rcf2/ratchet_rcf2.entity.irb``, read as ``mobys/characters/hero/ratchet_rcf2``),
and each material its name and its textures' source paths. Its assets are listed by their place in the level's
assetlookup.dat tables (nwo.games.luna.newlevel); copies with equal bytes merge.

The index is computed once per set of archive files and pickled under the game's cache folder.
"""
from __future__ import annotations

from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import pickle
import re
import struct
import threading

from nwo.common import extended, read, sha, write
from nwo.games.luna import material as materials_mod
from nwo.games.luna import moby as moby_mod
from nwo.games.luna import texture as texture_mod
from nwo.games.luna import tie as tie_mod
from nwo.games.luna.layout import locate
from nwo.games.luna.level import Level
from nwo.games.luna.psarc import Psarc

INDEX_VERSION = 3
DATA = Path(__file__).resolve().parent / 'data'
CLASSES_FILE = DATA / 'tod.classes'
DEBUG_MOBYS, DEBUG_TIES, DEBUG_MATERIALS = 0x9480, 0x9280, 0x5D00
MOBY_INSTANCES, INSTANCE_SIZE, CLASS_SECTION = 0x7340, 0x48, 0x25200
_PARSER_FILES = ('source.py', 'moby.py', 'tie.py', 'texture.py', 'material.py', 'psarc.py', 'ighw.py', 'layout.py',
                 'level.py', 'geometry.py')
try:
    _PARSER_SHA = sha(b''.join((Path(__file__).resolve().parent / name).read_bytes() for name in _PARSER_FILES))
except OSError:   # frozen executable without .py sources
    _PARSER_SHA = 'frozen'
LEVELS_KEPT = 4   # levels whose main.dat and vertices.dat stay parsed


def class_names(path=CLASSES_FILE):
    names = {}
    if path is None:
        return names
    try:
        for line in Path(path).read_text(encoding='utf-8').splitlines():
            if '=' in line and not line.startswith('#'):
                number, name = line.split('=', 1)
                names[int(number)] = name.strip()
    except OSError:
        pass
    return names


_STEM_PREFIX = re.compile(r'^(?:[A-Za-z]{1,3}\d+[A-Za-z]?_)+')
_STEM_SUFFIX = re.compile(r'[_ ]*\d+$')


def instance_stem(name):
    """'B05_Rock_Wall' -> 'Rock_Wall', 'pterodactyl2' -> 'pterodactyl'."""
    stem = _STEM_SUFFIX.sub('', _STEM_PREFIX.sub('', name)).strip('_ ')
    return stem or name


def _safe(name):
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', name).strip('_') or 'unnamed'


def _debug_path(name):
    """A debug.dat asset name as a path: its segments made safe, spaces and the source drive dropped."""
    name = re.sub(r'^[a-zA-Z]:/', '', name.replace('\\', '/'))
    return '/'.join(_safe(part) for part in name.split('/') if part.strip())


def _stem(name):
    """'x:/q4b/.../ja_vc_stalagtite_c.tga' -> 'ja_vc_stalagtite_c'."""
    return _safe(name.replace('\\', '/').rsplit('/', 1)[-1].rsplit('.', 1)[0]) if name else ''


def debug_names(path):
    """{'mobys', 'ties': [name or ''], 'materials': [(name, [albedo, normal, expensive, detail texture paths])]} of a
    level's debug.dat, or None when the file is absent or unreadable."""
    from nwo.games.luna.ighw import Ighw
    try:
        file = Ighw(Path(extended(path)).read_bytes(), str(path))
    except (OSError, ValueError):
        return None

    def strings(sid, stride, at=8):
        if sid not in file:
            return []
        section = file.section(sid)
        return [file.string(p, 512) if (p := file.u32(section.offset + i * stride + at)) else ''
                for i in range(section.count)]
    materials = []
    if DEBUG_MATERIALS in file:
        section = file.section(DEBUG_MATERIALS)
        for i in range(section.count):
            at = section.offset + i * 0x30
            name = file.string(file.u32(at + 8), 512) if file.u32(at + 8) else ''
            textures = [file.string(p, 512) if p else '' for p in file.unpack('4I', at + 0x20)]
            materials.append((name, textures))
    return dict(mobys=strings(DEBUG_MOBYS, 0x10), ties=strings(DEBUG_TIES, 0x10), materials=materials)


def asset_name_path(name):
    """'levels/x/entities/a/b/b.entity.irb' -> 'levels/x/entities/a/b': extensions dropped, a file named after its
    folder folded into it."""
    parts = [p for p in _debug_path(name).split('/') if p]
    if parts:
        parts[-1] = parts[-1].split('.', 1)[0] or parts[-1]
        if len(parts) > 1 and parts[-1] == parts[-2]:
            parts.pop()
    return '/'.join(parts)


def key_of(path):
    return hashlib.sha256(path.encode('utf-8')).hexdigest()[:16]


def _instances_lua(text):
    """{moby instance index: instance name} from an instances.lua."""
    names = {}
    for match in re.finditer(r'^\s*([^\s=]+)\s*=\s*moby_handle:new\(\s*(\d+)\s*\)', text, re.M):
        names[int(match.group(2))] = match.group(1)
    return names


def _instance_classes(gameplay):
    """[(moby index, class number or None)] of every placed moby instance (gameplay.dat 0x7340)."""
    if gameplay is None or MOBY_INSTANCES not in gameplay:
        return []
    section = gameplay.section(MOBY_INSTANCES)
    rows = []
    data = gameplay.data
    for i in range(section.count):
        at = section.offset + i * INSTANCE_SIZE
        pointer, size, index = gameplay.u32(at), gameplay.u32(at + 0x38), gameplay.u16(at + 0x3C)
        number = None
        if pointer and size >= 0x20 and pointer + size <= len(data) and bytes(data[pointer:pointer + 4]) == b'IGHW':
            count = struct.unpack_from('>I', data, pointer + 8)[0]
            table = pointer + (0x20 if struct.unpack_from('>H', data, pointer + 4)[0] >= 1 else 0x10)
            for row in range(min(count, 16)):
                sid, start = struct.unpack_from('>II', data, table + 16 * row)
                if sid == CLASS_SECTION and pointer + start + 4 <= len(data):
                    number = struct.unpack_from('>I', data, pointer + start)[0]
        rows.append((index, number))
    return rows


class LunaSource:
    """The game's archive surface (the duck type ``RcraSource`` has) over every level of an old-engine PS3 game."""
    game_id = 'rcf_tod'
    verify_repeats = False

    def __init__(self, root, output, log=None, cache_dir=None, game_id=None, classes_file=CLASSES_FILE):
        title = locate(root)
        if title is None:
            raise ValueError(f'{root} holds no PS3 level archives (USRDIR/packed/levels)')
        self.title, self.root, self.output = title, title.root, Path(output)
        self.game_id = game_id or self.game_id
        self.classes_file = classes_file
        self.log = log or (lambda *_a, **_k: None)
        self.cache_dir = Path(cache_dir) if cache_dir else Path(output)
        self.levels = {name: Level(title.usrdir, name) for name in title.levels}
        self.engine = 'old' if self.levels[title.levels[0]].old_engine else 'new'
        self.new_levels = {}
        self._recent, self._lock = OrderedDict(), threading.Lock()
        self.metadata = {name: level.stat_key() for name, level in self.levels.items()}
        self.layout_identity = sha(repr((self.game_id, sorted(self.metadata.items()))).encode())
        self.warnings = []
        self._global = None
        index = self._cached_index()
        if index is None:
            index = self._build_index()
            self._store_index(index)
        self._apply(index)

    def executable_programs(self):
        """The moby and tie shaders of Tools of Destruction's decrypted executable (nwo.games.luna.executable), or None."""
        if not hasattr(self, '_executable_programs'):
            from nwo.games.luna import executable
            self._executable_programs = executable.find(self.title.usrdir) if self.game_id == 'rcf_tod' else None
        return self._executable_programs

    # -- index -------------------------------------------------------------------------------------

    def _index_path(self):
        key = sha(repr((INDEX_VERSION, self.game_id, sorted(self.metadata.items()), self._debug_stats(),
                        _PARSER_SHA)).encode())[:24]
        return self.cache_dir / f'luna_index_{key}.pickle'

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

    def _debug_file(self, level):
        return self.title.usrdir / 'built' / 'levels' / level / 'debug.dat'

    def _debug_stats(self):
        rows = []
        for level in self.levels:
            try:
                stat = Path(extended(self._debug_file(level))).stat()
                rows.append((level, stat.st_size, int(stat.st_mtime)))
            except OSError:
                pass
        return rows

    def global_archive(self):
        if self._global is None:
            path = self.title.usrdir / 'packed' / 'game' / 'global_cached.psarc'
            self._global = Psarc(path) if Path(extended(path)).is_file() else False
        return self._global or None

    def _instance_names(self, level):
        archive = self.global_archive()
        if archive is None:
            return {}
        try:
            return _instances_lua(archive.read(f'/built/levels/{level}/instances.lua').decode('utf-8', 'replace'))
        except (KeyError, ValueError):
            return {}

    def new_level(self, name):
        """The NewLevel (assetlookup.dat and payloads) of a new-engine level."""
        from nwo.games.luna.newlevel import NewLevel
        self.level(name)
        with self._lock:
            found = self.new_levels.get(name)
            if found is None:
                found = self.new_levels[name] = NewLevel(self.levels[name])
        return found

    def _scan_level(self, name):
        if self.engine == 'new':
            return self._scan_new_level(name)
        level = self.levels[name]
        try:
            main = level.main
            try:
                gameplay = level.ighw('gameplay.dat')
            except (FileNotFoundError, ValueError):
                gameplay = None
            names = self._instance_names(name)
            classes, stems = {}, {}
            for instance, (index, number) in enumerate(_instance_classes(gameplay)):
                classes.setdefault(index, Counter())[number] += 1
                if instance in names:
                    stems.setdefault(index, Counter())[instance_stem(names[instance])] += 1
            mobys, ties, errors = [], [], []
            for index in range(moby_mod.count(main)):
                try:
                    rec = moby_mod.record(main, index)
                    mobys.append(dict(index=index, hash=moby_mod.geometry_hash(level, index), bones=rec['bone_count'],
                                      classes=classes.get(index, Counter()), stems=stems.get(index, Counter())))
                except (ValueError, IndexError, struct.error, OSError) as error:
                    errors.append(f'{name} moby {index}: {error}')
            for index in range(tie_mod.count(main)):
                try:
                    ties.append(dict(index=index, hash=tie_mod.geometry_hash(level, index)))
                except (ValueError, IndexError, struct.error, OSError) as error:
                    errors.append(f'{name} tie {index}: {error}')
            descriptors = texture_mod.descriptors(main)
            textures = [(d.ordinal, d.format, d.width, d.height) for d in descriptors]
            streamed = sorted(texture_mod.stream_refs(main))
            debug = debug_names(self._debug_file(name))
            material_names, texture_names = {}, {}
            if debug is not None:
                count = moby_mod.count(main), tie_mod.count(main), materials_mod.count(main)
                if (len(debug['mobys']), len(debug['ties']), len(debug['materials'])) != count:
                    errors.append(f'{name}: debug.dat names {len(debug["mobys"])} mobys, {len(debug["ties"])} ties and '
                                  f'{len(debug["materials"])} materials for {count}; its names are not used')
                    debug = None
            if debug is not None:
                for row in mobys:
                    row['debug'] = debug['mobys'][row['index']]
                for row in ties:
                    row['debug'] = debug['ties'][row['index']]
                ordinal_of = {d.record: d.ordinal for d in descriptors}
                for number, (material_name, sources) in enumerate(debug['materials']):
                    if material_name:
                        material_names[number] = _safe(material_name)
                    refs = materials_mod.record(main, number)['textures']
                    for slot, source in zip(materials_mod.SLOTS, sources):
                        ordinal = ordinal_of.get(refs[slot])
                        if ordinal is not None and source:
                            texture_names.setdefault(ordinal, _stem(source))
            return dict(level=name, mobys=mobys, ties=ties, textures=textures, streamed=streamed,
                        materials=materials_mod.count(main), material_names=material_names,
                        texture_names=texture_names, errors=errors)
        finally:
            level.release()

    def _scan_new_level(self, name):
        from nwo.games.luna import newlevel
        from nwo.games.luna.ighw import Ighw
        level = newlevel.NewLevel(self.levels[name])
        mobys, ties, errors = [], [], []
        try:
            for kind, sid, rows in (('moby', newlevel.MOBYS, mobys), ('tie', newlevel.TIES, ties)):
                for index, (asset_id, _offset, length) in enumerate(level.pointers(sid)):
                    if not length:
                        continue
                    try:
                        data = level.payload(sid, index)
                        file = Ighw(data, f'{name} {kind} {index}')
                        if kind == 'moby':
                            rec = moby_mod.record_new(file)
                            asset_name, bones = rec['name'], rec['bone_count']
                            empty = not moby_mod.meshes(file, rec)   # collision-only mobys have none
                        else:
                            rec = tie_mod.record(file, 0)
                            asset_name, bones = rec['name'], 0
                            empty = not rec['meshes']
                        rows.append(dict(index=index, hash=sha(data), bones=bones, debug=asset_name,
                                         asset_id=asset_id, empty=empty))
                    except (ValueError, IndexError, KeyError, struct.error, OSError) as error:
                        errors.append(f'{name} {kind} {index}: {error}')
            meta = level.texture_meta()
            textures = [(i, texture_mod.FORMATS.get((m[0] | 0x80) & ~0x60, f'0x{m[0]:02X}'), 1 << m[2], 1 << m[3])
                        for i, m in enumerate(meta)]
            material_names, texture_names, bindings = {}, {}, {}
            for index in range(len(level.pointers(newlevel.MATERIALS))):
                try:
                    material = level.material(index)
                except (ValueError, IndexError, KeyError, struct.error, OSError) as error:
                    errors.append(f'{name} material {index}: {error}')
                    continue
                if material['name']:
                    material_names[index] = _safe(material['name'])
                for source, ordinal, binding in material['slots'].values():
                    if ordinal is None:
                        continue
                    if source:
                        texture_names.setdefault(ordinal, _stem(source))
                    if binding is not None and ordinal not in bindings:
                        bindings[ordinal] = (binding.address, binding.control0, binding.control1, binding.filter)
            streamed = [i for i, row in enumerate(level.pointers(newlevel.HIGH_MIPS)) if row[2]]
            return dict(level=name, mobys=mobys, ties=ties, textures=textures, streamed=streamed,
                        materials=len(level.pointers(newlevel.MATERIALS)), material_names=material_names,
                        texture_names=texture_names, bindings=bindings, errors=errors)
        finally:
            self.levels[name].release()

    def _build_index(self):
        self.log('scan', message=f'Indexing {len(self.levels)} levels of {self.title.title or self.title.title_id}')
        with ThreadPoolExecutor(max_workers=4) as pool:
            scans = list(pool.map(self._scan_level, list(self.levels)))
        class_table = class_names(self.classes_file)
        merged = {}   # (kind, hash) -> dict
        for scan in scans:
            for kind in ('mobys', 'ties'):
                for row in scan[kind]:
                    item = merged.setdefault((kind, row['hash']), dict(kind=kind[:-1], hash=row['hash'], occurrences=[],
                                                                       classes=Counter(), stems=Counter(),
                                                                       debug=Counter(), bones=row.get('bones', 0),
                                                                       empty=row.get('empty', False)))
                    item['occurrences'].append((scan['level'], row['index']))
                    if row.get('debug'):
                        item['debug'][row['debug']] += 1
                    item['classes'].update(row.get('classes', {}))
                    item['stems'].update(row.get('stems', {}))
        models = self._name_models(list(merged.values()), class_table)
        return dict(version=INDEX_VERSION, models=models, levels={s['level']: dict(
                    textures=s['textures'], streamed=s['streamed'], materials=s['materials'],
                    material_names=s['material_names'], texture_names=s['texture_names'],
                    bindings=s.get('bindings', {})) for s in scans}, engine=self.engine,
                    errors=[e for s in scans for e in s['errors']])

    @staticmethod
    def _name_models(items, class_table):
        groups, by_name = {}, {}
        for item in items:
            if item['debug']:   # the game's own asset name (debug.dat, or the new engine's own records)
                base = f'{item["kind"]}s/' + asset_name_path(item['debug'].most_common(1)[0][0])
                by_name.setdefault(base, []).append(item)
                continue
            if item['kind'] == 'tie':
                level, index = item['occurrences'][0]
                item['path'] = f'ties/{level}/tie_{index:03d}'
                continue
            named = [(n, c) for n, c in item['classes'].items() if n is not None]
            if named:
                number = max(named, key=lambda nc: (nc[1], -nc[0]))[0]
                base = _safe(class_table.get(number, f'class_{number}'))
                groups.setdefault(base, []).append(item)
            elif item['classes']:
                groups.setdefault('_placed', []).append(item)
            else:
                level, index = item['occurrences'][0]
                item['path'] = f'mobys/_unplaced/{level}_{index:03d}_{item["bones"]}j'
        for base, members in by_name.items():   # one name, different geometry: the copies are told apart by level
            members.sort(key=lambda it: it['occurrences'][0])
            for number, item in enumerate(members):
                item['path'] = base if number == 0 else f'{base}@{item["occurrences"][0][0]}'
        for base, members in groups.items():
            members.sort(key=lambda it: (-sum(it['classes'].values()), it['occurrences'][0]))
            if len(members) == 1 and base != '_placed':
                members[0]['path'] = f'mobys/{base}'
                continue
            used = set()
            for number, item in enumerate(members, 1):
                stem = item['stems'].most_common(1)[0][0] if item['stems'] else ''
                suffix = _safe(stem) if stem and _safe(stem) not in used else f'{number:02d}'
                if stem and suffix in used:
                    suffix = f'{_safe(stem)}_{number:02d}'
                used.add(suffix)
                item['path'] = f'mobys/{base}/{suffix}' if base != '_placed' else f'mobys/_placed/{suffix}'
        rows = []
        for item in items:
            rows.append(dict(key=key_of(item['kind'] + ':' + item['hash']), path=item['path'], kind=item['kind'],
                             hash=item['hash'], occurrences=item['occurrences'], bones=item['bones'],
                             instances=sum(item['classes'].values()), empty=item.get('empty', False)))
        rows.sort(key=lambda r: r['path'])
        return rows

    def _apply(self, index):
        self.index = index
        self.warnings += index.get('errors', [])[:50]
        self.entries = {}
        self.paths, self.types = {}, {}
        for order, row in enumerate(index['models']):
            self._add(row['key'], row['path'], 'model', order, row)
        self.texture_names = {level: info['texture_names'] for level, info in index['levels'].items()}
        self.material_names = {level: info['material_names'] for level, info in index['levels'].items()}
        for level, info in sorted(index['levels'].items()):
            streamed = set(info['streamed'])
            for ordinal, fmt, width, height in info['textures']:
                path = self.texture_path(level, ordinal)
                self._add(key_of(path), path, 'texture', len(self.entries),
                          dict(level=level, ordinal=ordinal, format=fmt, width=width, height=height,
                               streamed=ordinal in streamed))
            for number in range(info['materials']):
                path = self.material_path(level, number)
                self._add(key_of(path), path, 'material', len(self.entries), dict(level=level, index=number))
        self.by_path = {}
        for key, entry in self.entries.items():
            self.by_path.setdefault(entry['path'], []).append(key)

    def _add(self, key, path, kind, order, extra):
        self.entries[key] = dict(id=key, path=path, original_path=path, built_path='', type=kind, language='',
                                 order=order, occurrences=[], asset_id=int(key, 16), streamed=False, luna=extra)

    def texture_path(self, level, ordinal):
        return texture_path(level, ordinal, self.texture_names.get(level, {}).get(ordinal, ''))

    def material_path(self, level, index):
        return material_path(level, index, self.material_names.get(level, {}).get(index, ''))

    # -- the archive surface -------------------------------------------------------------------------

    def resolve(self, reference):
        return list(self.by_path.get(reference, []))

    def ids_of_type(self, kind):
        return [k for k, e in sorted(self.entries.items(), key=lambda kv: kv[1]['path']) if e['type'] == kind]

    def type_counts(self):
        return dict(Counter(e['type'] for e in self.entries.values()))

    def level(self, name):
        """A Level whose files are parsed; the least recently used beyond LEVELS_KEPT release theirs."""
        level = self.levels[name]
        with self._lock:
            self._recent[name] = True
            self._recent.move_to_end(name)
            while len(self._recent) > LEVELS_KEPT:
                old, _ = self._recent.popitem(last=False)
                self.levels[old].release()
        return level

    def model(self, key):
        entry = self.entries.get(key)
        if entry is None or entry['type'] != 'model':
            raise KeyError(key)
        return entry['luna']

    def bytes(self, key, language=None):
        """(the asset's record bytes, sha256): a moby's 0xC0 or a tie's 0x80 record, a texture's or material's
        descriptor. The geometry itself is read by the decoders."""
        entry = self.entries.get(key)
        if entry is None:
            raise KeyError(key)
        info = entry['luna']
        if self.engine == 'new':
            from nwo.games.luna import newlevel
            if entry['type'] == 'model':
                level_name, index = info['occurrences'][0]
                sid = newlevel.MOBYS if info['kind'] == 'moby' else newlevel.TIES
                return self.new_level(level_name).payload(sid, index), info['hash']
            level = self.new_level(info['level'])
            if entry['type'] == 'texture':
                data = bytes(level.texture_meta()[info['ordinal']])
            else:
                data = level.payload(newlevel.MATERIALS, info['index'])
            return data, sha(data)
        if entry['type'] == 'model':
            level_name, index = info['occurrences'][0]
            main = self.level(level_name).main
            rec = (moby_mod.record if info['kind'] == 'moby' else tie_mod.record)(main, index)
            size = moby_mod.MOBY_SIZE if info['kind'] == 'moby' else tie_mod.TIE_SIZE
            data = bytes(main.data[rec['record']:rec['record'] + size])
            return data, info['hash']
        main = self.level(info['level']).main
        if entry['type'] == 'texture':
            start, _count = main.records(texture_mod.DESCRIPTORS, texture_mod.DESCRIPTOR_SIZE)
            at = start + info['ordinal'] * texture_mod.DESCRIPTOR_SIZE
            data = bytes(main.data[at:at + texture_mod.DESCRIPTOR_SIZE])
        else:
            at = materials_mod.record(main, info['index'])['record']
            data = bytes(main.data[at:at + materials_mod.MATERIAL_SIZE])
        return data, sha(data)

    def asset_data(self, key):
        return self.bytes(key)[0]

    def asset_references(self, key):
        return []

    def decode(self, key):
        entry = self.entries[key]
        data, digest = self.bytes(key)
        target = self.output / 'decoded_sources' / key / (Path(entry['path']).name + '.record')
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
        for level in self.levels.values():
            level.close()
        if self._global:
            self._global.close()
        self._global = None


def texture_path(level, ordinal, name=''):
    return f'textures/{level}/tex_{ordinal:04d}' + (f'_{name}' if name else '')


def material_path(level, index, name=''):
    return f'materials/{level}/{index:04d}' + (f'_{name}' if name else '')


def parse_path(path, kind):
    """(level, number) of a texture or material path."""
    parts = path.split('/')
    found = re.match(r'(?:tex_)?(\d+)', parts[2]) if len(parts) == 3 and parts[0] == kind else None
    if found is None:
        raise KeyError(path)
    return parts[1], int(found.group(1))
