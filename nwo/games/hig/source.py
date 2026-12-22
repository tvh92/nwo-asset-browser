"""``HigSource``: every model and texture of one High Impact Games disc, indexed across its files.

A level's WAD carries its own copy of what it uses, so most files are there many times: copies with the same path and bytes
are one entry, copies that differ get ``@<level>``. The paths are the studio's own, below its ART folder and without DATA
(``characters/Luna/LunaMaster``, ``levels/level02/TIES/boltcrank01``, ``textures/characters/Luna/Luna_Lo``). A model names
its textures by the hash of their path; they are looked up in its own WAD, then the global files, then the rest of the disc.
Textures of the PAK files have no name (``textures/packs/<pack>/<number>``), except the PS2 disc's skin pack (``SKIN_PACK``).
The index is computed once per disc image and kept in the game's cache folder.
"""
from __future__ import annotations

from collections import Counter, OrderedDict
import os
from pathlib import Path, PurePosixPath
import pickle
import re
import struct
import threading

from nwo.common import extended, read, sha, write
from nwo.games.hig import disc as disc_mod
from nwo.games.hig import anim, bog, gde, gim, wad
from nwo.games.ps2.disc import Image
from nwo.games.ps2.source import key_of, safe

INDEX_VERSION = 5
WADS_KEPT = 4
WORKERS = 6
GLOBAL_FILES = ('GLOBAL', 'SINGLEPLAYER', 'MULTIPLAYER', 'SP', 'MP', 'TR')
_ERRORS = (ValueError, IndexError, KeyError, struct.error)
_PARSER_FILES = ('source.py', 'disc.py', 'wad.py', 'gde.py', 'gim.py', 'anim.py', 'bog.py', 'san.py', 'san_anim.py', 'san_level.py', 'san_source.py')
try:
    _PARSER_SHA = sha(b''.join((Path(__file__).resolve().parent / name).read_bytes() for name in _PARSER_FILES))
except OSError:   # frozen executable without .py sources
    _PARSER_SHA = 'frozen'

# The PS2 disc's ART/HEROSKIN.PAK (56 files) stores no names. Its order is alphabetical; the names come from pictures equal
# to named ones in the co-op levels' WADs or on the PSP disc, and from the material names. ``SKIN_TEXTURES`` are the hashes
# its models use for pictures that only the pack has.
SKIN_PACK, SKIN_PACK_FILES = 'HEROSKIN', 56
SKIN_MODELS = {2: 'DanMP', 4: 'GarbageCanSP', 7: 'HotbotMP', 8: 'NinjaMP', 11: 'NurseMP', 14: 'PirateSP', 15: 'QwarkMP',
               18: 'RatchetKangarooMP', 19: 'RatchetKangarooSP', 24: 'RatchetLowriderMP', 25: 'RatchetMP',
               27: 'RatchetSamuraiMP', 28: 'RatchetSamuraiSP', 29: 'RatchetSP', 30: 'RatchetTuxMP', 36: 'RatchetzillaSP',
               48: 'ScubaSP', 49: 'SnowmanMP', 52: 'TechnomiteMP', 55: 'TrainingBotMP'}
SKIN_TEXTURES = {0x21006F97: 26, 0x68046C43: 20, 0x34DBD88B: 41, 0xB35A4886: 37, 0x46F7872C: 47, 0xDFBD4926: 3,
                 0x535516A2: 5, 0xD803724B: 6}
SKIN_PICTURES = {0: 'danLo', 1: 'danLo_Red', 3: 'GarbageCanSPLo', 5: 'HotbotLo', 6: 'HotbotLo_Red', 9: 'ninja_blue',
                 10: 'ninja_red', 12: 'NurseMP_Blue', 13: 'NurseMP_Red', 16: 'QwarkMP_Blue', 17: 'QwarkMP_Red',
                 20: 'RatchetKangaroo_body', 21: 'RatchetKangaroo_body_blue', 22: 'RatchetKangaroo_body_red',
                 23: 'RatchetKangaroo_head', 26: 'RatchetPirate_Lo', 31: 'Ratchett_Pants_Blue', 32: 'Ratchett_Pants_Red',
                 33: 'ratchett_samurai_armor', 34: 'ratchett_samurai_blue', 35: 'ratchett_samurai_red',
                 37: 'Ratchetzilla_Lo', 38: 'ratchet_body_lowrider_blue', 39: 'ratchet_body_lowrider_red',
                 40: 'ratchet_pants_lowrider', 41: 'ratchett_samurai', 42: 'Ratchet_tux_a_blue', 43: 'Ratchet_tux_a_red',
                 44: 'Ratchet_tux_b', 45: 'RobotLo', 46: 'Robot_blue', 47: 'ScubaSPLo', 50: 'Snowman_Blue',
                 51: 'Snowman_Red', 53: 'TechnoMP_Blue', 54: 'TechnoMP_Red'}


def clean(name):
    """The browser path of an asset name: below ART, without DATA folders and file endings."""
    parts = [safe(p) for p in wad.below_art(name).split('\\') if p.upper() != 'DATA']
    parts[-1] = re.split(r'\.(?:mb|gim|gde|g)\b', parts[-1], maxsplit=1, flags=re.I)[0].rstrip('.') or parts[-1]
    parts[0] = parts[0].lower()
    return '/'.join(parts)


def texture_path(name):
    parts = clean(name).split('/')
    return 'textures/' + '/'.join(p for p in parts if p.upper() != 'TEXTURES')


def file_label(path):
    """The short name of a disc file: its level folder, or else its own name."""
    parts = PurePosixPath(path).parts
    folders = [part.upper() for part in parts[:-1]]
    if len(parts) > 2 and 'LEVELS' in folders:
        return parts[folders.index('LEVELS') + 1].lower()
    return PurePosixPath(path).stem.split('.')[0].lower()


def _order(path):
    """Global files before levels, so a file both hold is named and read from the global one."""
    stem = PurePosixPath(path).stem.upper()
    return (GLOBAL_FILES.index(stem) if stem in GLOBAL_FILES else len(GLOBAL_FILES), path)


def items_of(path, data):
    """[(reference, name or None, hash or None, asset type or None, bytes)] of a disc file: a WAD's assets, a PAK's files or
    the file itself."""
    if data[:4] == b'HIG!':
        found = wad.Wad(data)
        return [((path, i), a.name, a.signature, a.type, found.bytes(a)) for i, a in enumerate(found.assets)]
    if data[:4] == b'PAKK':
        return [((path, i), None, None, None, entry) for i, entry in enumerate(wad.pack_entries(data))]
    name = path.split('/ART/', 1)[-1].replace('/', '\\')
    return [((path, None), 'ART\\' + name, wad.signature(name), None, data)]


def level_of(path, items):
    """[dict(path, file, gameplay, geometry [reference], skies [reference])] of a file with a gameplay file: its level."""
    gameplay = [reference for reference, _name, _hash, _type, data in items if data[:4] == bog.MAGIC]
    geometry = [(reference, name) for reference, name, _hash, kind, data in items if kind == bog.GEOMETRY and is_model(data)]
    if not gameplay or not geometry:
        return []
    return [dict(path=clean(geometry[0][1]).rsplit('/', 1)[0], file=path, gameplay=gameplay[0], geometry=[r for r, _name in geometry],
                 skies=[reference for reference, _name, _hash, kind, data in items if kind == bog.SKY and is_model(data)])]


def is_model(data):
    return len(data) >= 0x40 and struct.unpack_from('<I', data)[0] in (gde.PS2, gde.PSP) and \
        struct.unpack_from('<I', data, 4)[0] in gde.KINDS


def scan_file(image_path, path, offset, size):
    """What the index needs of one disc file: dict(models, textures, clips, levels, errors)."""
    image = Image(image_path)
    try:
        return scan_data(path, image.read(offset, size))
    finally:
        image.close()


def scan_data(path, data):
    out = dict(file=path, models=[], textures=[], clips=[], levels=[], errors=[])
    try:
        items = items_of(path, data)
        out['levels'] = level_of(path, items)
        skins = PurePosixPath(path).stem.upper() == SKIN_PACK and len(items) == SKIN_PACK_FILES
        for reference, name, signature, _type, data in items:
            number = reference[1]
            try:
                if data[:12] == gim.MAGIC:
                    picture = gim.read(data)
                    if name is None:
                        tail = SKIN_PICTURES.get(number) if skins else None
                        target = f'textures/packs/{file_label(path)}/{tail or f"{number:03d}"}'
                    else:
                        target = texture_path(name)
                    out['textures'].append(dict(path=target, reference=reference, signature=signature, digest=sha(data),
                                                width=picture.width, height=picture.height))
                elif is_model(data):
                    head, skeleton = gde.header(data), gde.skeleton(data)
                    joints = len(skeleton['joints']) if skeleton else 0
                    if name is None:
                        tail = SKIN_MODELS.get(number) if skins else None
                        target = f'characters/{tail}' if tail else f'packs/{file_label(path)}/{number:03d}'
                        if tail:   # the name the levels ask for (RatchetSP; the PSP disc has the skins as files so named)
                            signature = wad.signature(f'CHARACTERS\\{tail}\\DATA\\{tail}Master.mb.ps2.gde')
                    else:
                        target = clean(name)
                    drawn = head['kind'] != gde.DEFORM and any(len(t) for part in gde.parts(data, joints)[0]
                                                               for t in part['faces'].values())
                    out['models'].append(dict(path=target, reference=reference, hash=signature, digest=sha(data), kind=gde.KINDS[head['kind']],
                                              joints=joints, drawn=drawn, signatures=head['textures'],
                                              skeleton=gde.skeleton_digests(data, skeleton),
                                              materials=head['materials']))
                elif name is not None and anim.is_anim(data):
                    out['clips'].append(dict(path=clean(name), reference=reference, digest=sha(data), clips=anim.listing(data)))
            except _ERRORS as error:
                out['errors'].append(f'{path} {name or number}: {error}')
    except _ERRORS as error:
        out['errors'].append(f'{path} is left out: {error}')
    return out


def _scan(image_path, rows, scan=scan_file):
    """``scan`` of every file, in worker processes where they start, else here."""
    jobs = [(str(image_path), path, *place) for path, place in rows]
    try:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        from concurrent.futures.process import BrokenProcessPool
        workers = min(WORKERS, max(1, (os.cpu_count() or 2) - 1), len(jobs))
        if workers > 1:
            try:
                with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn')) as pool:
                    order = sorted(range(len(jobs)), key=lambda i: -jobs[i][3])   # the large files first
                    done = dict(zip(order, pool.map(scan, *zip(*(jobs[i] for i in order)))))
                    return [done[i] for i in range(len(jobs))]
            except (BrokenProcessPool, pickle.PicklingError):
                pass
    except (ImportError, OSError):
        pass
    return [scan(*job) for job in jobs]


class HigSource:
    """The archive surface (the duck type ``Ps2Source`` has) over one disc image. An entry's own data is under ``ps2``, as
    there, so that reader's texture and material hooks serve both."""
    verify_repeats = False
    HOOKS, LEVELS = 'nwo.games.hig.hooks', 'nwo.games.hig.scene'   # the modules that decode this disc's models and levels
    TEXTURE_SUFFIX = 'gim'
    COOKED = False   # Secret Agent Clank on PS2 (``san_source``)

    def __init__(self, image, output, log=None, cache_dir=None, game_id=None):
        self.image_path, self.root, self.output = Path(image), Path(image), Path(output)
        self.log = log or (lambda *_a, **_k: None)
        self.cache_dir = Path(cache_dir) if cache_dir else Path(output)
        self.image = Image(image)
        try:
            self.identity = disc_mod.identify(self.image)
            if self.identity is None or (self.identity.game == disc_mod.SECRET_AGENT_PS2) != self.COOKED:
                raise ValueError(f'{image} is not a disc this reader knows')
            self.game, self.game_id = self.identity.game, game_id or self.identity.game
            stat = os.stat(extended(self.image_path))
            self.layout_identity = sha(repr((INDEX_VERSION, self.identity, stat.st_size, int(stat.st_mtime),
                                             _PARSER_SHA)).encode())
            self.files, self.warnings, self._wads, self._lock = self._list_files(), [], OrderedDict(), threading.RLock()
            index = self._cached_index()
            if index is None:
                index = self._build_index()
                self._store_index(index)
            self._apply(index)
        except BaseException:
            self.image.close()
            raise

    def _list_files(self):
        return disc_mod.walk(self.image)

    def clip_rows(self, row):
        """The clips a model of the index plays (``clips.clip_rows``)."""
        from nwo.games.hig.clips import clip_rows
        return clip_rows(self.index, row, self.label)

    # -- index -------------------------------------------------------------------------------------

    def _index_path(self):
        return self.cache_dir / f'hig_index_{self.layout_identity[:24]}.pickle'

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

    def _containers(self):
        """[(path, (offset, size))] of the disc files that hold models or textures."""
        rows = [(path, place) for path, place in self.files.items() if place[1] >= 0x40 and
                (path.upper().endswith(('.GIM', '.GDE')) or
                 path.upper().endswith(('.WAD', '.PAK')) and self.image.read(place[0], 4) in (b'HIG!', b'PAKK'))]
        return sorted(rows, key=lambda row: _order(row[0]))

    def _build_index(self):
        rows = self._containers()
        self.log('scan', message=f'Indexing {len(rows)} files')
        return build_index(_scan(self.image_path, rows))

    def _apply(self, index):
        self.index = index
        self.warnings += index['errors'][:50]
        self.entries, self.by_path = {}, {}
        for row in index['models']:
            self._add(row['path'], 'model', row)
            for i, material in enumerate(row['materials']):
                textures = [row['textures'][s] for s in material['slots'] if s < len(row['textures'])]
                self._add(self.material_path(row, i), 'material', dict(
                    texture=next(iter(textures), None), opaque=material['test'] > 1, solid_share=0.0, variants=[t for t in textures[1:] if t],
                    missing=bool(textures) and textures[0] is None, flags=material['flags'], blend=material['blend'], test=material['test'],
                    tint=material.get('tint'), **{k: material.get(k, 0) for k in ('psp', 'sorted', 'sphere')}))
        for row in index['textures']:
            self._add(row['path'], 'texture', dict(locator=('file', *row['reference']), width=row['width'], height=row['height']))

    @staticmethod
    def material_path(row, i):
        return f'materials/{row["path"]}/{i:02d}_{safe(row["materials"][i]["name"].rsplit(":", 1)[-1])}'

    def _add(self, path, kind, extra):
        key = key_of(path)
        self.entries[key] = dict(id=key, path=path, original_path=path, built_path='', type=kind, language='',
                                 order=len(self.entries), occurrences=[], asset_id=int(key, 16), streamed=False, ps2=extra)
        self.by_path[path] = [key]

    # -- reading -----------------------------------------------------------------------------------

    def _data(self, reference):
        """The bytes of an index reference: (disc file, number in it or None)."""
        path, number = reference
        offset, size = self.files[path]
        with self._lock:
            found = self._wads.pop(path, None)
            if found is None:
                data = self.image.read(offset, size)
                if number is None:
                    return data
                found = wad.Wad(data) if data[:4] == b'HIG!' else wad.pack_entries(data)
            self._wads[path] = found
            while len(self._wads) > WADS_KEPT:
                self._wads.popitem(last=False)
        return found.bytes(found.assets[number]) if isinstance(found, wad.Wad) else found[number]

    @staticmethod
    def label(reference):
        return file_label(reference[0])

    def picture(self, path):
        """The ``gim.Picture`` of a texture path."""
        keys = self.resolve(path)
        if not keys or self.entries[keys[0]]['type'] != 'texture':
            raise KeyError(path)
        return gim.read(self.asset_data(keys[0]))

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
        """(bytes, sha256): a model's or texture's file, or a material's fields as text (materials are part of a model)."""
        entry = self.entries.get(key)
        if entry is None:
            raise KeyError(key)
        if entry['type'] == 'model':
            data = self._data(entry['ps2']['references'][0])
        elif entry['type'] == 'texture':
            data = self._data(entry['ps2']['locator'][1:])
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
        suffix = {'model': 'gde', 'texture': 'gim'}.get(entry['type'], 'txt')
        target = self.output / 'decoded_sources' / key / f'{safe(entry["path"].rsplit("/", 1)[-1])}.{suffix}'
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
        self.image.close()


def _named(groups):
    """Give each differing copy of a path its own: the one most files share keeps the plain name. [(path, row)]"""
    rows, used = [], set()
    for path, members in groups:
        members.sort(key=lambda row: -len(row['references']))
        for position, row in enumerate(members):
            target = path if not position else f'{path}@{file_label(row["references"][0][0])}'
            stem, extra = target, 2
            while target.casefold() in used:
                target, extra = f'{stem}_{extra}', extra + 1
            used.add(target.casefold())
            row['path'] = target
            rows.append(row)
    return sorted(rows, key=lambda row: row['path'])


def build_index(scans):
    """dict(version, models, textures, clips, errors) of the ``scan_file`` results, global files first."""
    groups, by_signature = OrderedDict(), {}   # hash: [(file, row)]
    for scan in scans:
        for found in scan['textures']:
            members = groups.setdefault(found['path'].casefold(), [found['path'], []])[1]
            row = next((m for m in members if m['digest'] == found['digest']), None)
            if row is None:
                row = dict(digest=found['digest'], width=found['width'], height=found['height'], references=[])
                members.append(row)
            row['references'].append(found['reference'])
            if found['signature'] is not None:
                by_signature.setdefault(found['signature'], []).append((scan['file'], row))
            elif PurePosixPath(scan['file']).stem.upper() == SKIN_PACK and '/packs/' in found['path']:
                for signature, number in SKIN_TEXTURES.items():
                    if number == found['reference'][1]:
                        by_signature.setdefault(signature, []).append((scan['file'], row))
    textures = _named(groups.values())
    for row in textures:
        row['reference'] = row['references'][0]

    def texture(signature, file):
        rows = by_signature.get(signature, ())
        return next((row['path'] for where, row in rows if where == file), rows[0][1]['path'] if rows else None)
    groups = OrderedDict()
    for scan in scans:
        for found in scan['models']:
            paths = [texture(s, scan['file']) for s in found['signatures']]
            members = groups.setdefault(found['path'].casefold(), [found['path'], []])[1]
            row = next((m for m in members if m['digest'] == found['digest'] and m['textures'] == paths), None)
            if row is None:
                row = dict({k: found[k] for k in ('digest', 'kind', 'joints', 'drawn', 'materials', 'skeleton')}, textures=paths,
                           references=[], hashes=[])
                members.append(row)
            row['references'].append(found['reference'])
            if found.get('hash') is not None and found['hash'] not in row['hashes']:
                row['hashes'].append(found['hash'])
    clips = {}   # the animation files, one row for copies with the same bytes; a level's file may differ from another's
    for scan in scans:
        for found in scan['clips']:
            row = clips.setdefault((found['path'].casefold(), found['digest']), dict(found, references=[]))
            row['references'].append(row.pop('reference', found['reference']))
    levels = OrderedDict()   # Secret Agent Clank holds one level five times; the file named after it is read
    for level in (level for scan in scans for level in scan.get('levels', ())):
        key = level['path'].casefold()
        if key not in levels or key.endswith('/' + file_label(level['file'])):
            levels[key] = level
    return dict(version=INDEX_VERSION, models=_named(groups.values()), textures=textures, clips=list(clips.values()), levels=list(levels.values()),
                errors=[e for scan in scans for e in scan['errors']])
