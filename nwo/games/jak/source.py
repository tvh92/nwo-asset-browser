"""``JakSource``: the models, textures and levels of one OpenGOAL install, indexed across its level files (FR3).

Every level file carries its own copy of the textures and characters it uses. Copies under one name are one entry when
their contents agree; a model that differs between levels gets ``@<level>``. The levels of detail of a model (``-lod0``,
``-lod1``, ...; ``-geo`` stands for the finest) are one entry. ``test-zone``, OpenGOAL's own custom level, is left out.

Paths: ``models/<name>``, ``textures/<page>/<name>``, ``levels/<FR3 file name>``. ``GAME.fr3`` holds what every level
shares and is not a level. The index is computed once per install and kept in the game's cache folder; it holds names,
sizes and hashes, no game data.

Jak II draws the skull gems of its metal heads while it runs; the texture they stand in for is that picture here (``composed.py``). Both games
draw the eyes of most characters; ``eye_path`` names such a picture.

The skeletons and clips are in other files, the art groups of ``decompiler_out/<game>/raw_obj`` (``art.py``). They are listed
when first asked for, which takes under a second, and an install without them still shows its models at rest.
"""
from __future__ import annotations

from collections import Counter, OrderedDict
from dataclasses import dataclass, field, replace
from pathlib import Path
import hashlib
import json
import re
import threading

import numpy as np

from nwo.common import read, sha, write
from nwo.games.jak import anim, art, composed, fr3, goal

INDEX_VERSION = 2
LEVELS_KEPT = 2
GROUPS_KEPT = 4
COMMON = 'GAME'
CUSTOM = frozenset({'test-zone'})
EYES = 'textures/eyes/'       # of the pictures of ``eye_path``, which no list of textures holds
_PARSER_SHA = sha(b''.join((Path(__file__).resolve().parent / name).read_bytes() for name in ('source.py', 'fr3.py')))


def safe(name):
    return re.sub(r'[^A-Za-z0-9_-]+', '_', name)


def key_of(path):
    return hashlib.sha1(path.encode()).hexdigest()[:16]


def split_lod(name):
    """(model, level of detail) of a character's name."""
    found = re.fullmatch(r'(.+?)-(?:lod(\d+)|geo)', name)
    return (found[1], int(found[2] or 0)) if found else (name, 0)


def texture_path(texture):
    return f'textures/{texture.page}/{texture.name}'


def _digest(*parts):
    total = hashlib.sha1()
    for part in parts:
        total.update(part)
    return total.hexdigest()[:16]


def _model_digest(level, model, pictures):
    """What a copy of a character looks like: its corners, their texture coordinates, its pictures and draw modes."""
    parts, drawn = [], False
    for effect in model.effects:
        for draw in effect.draws:
            stream = level.merc.indices[draw.first:draw.first + draw.count]
            used = stream[stream != fr3.RESTART]
            if len(used) and used.max() >= len(level.merc.vertices):
                raise ValueError(f'{model.name} names a vertex that is not there')
            corners = level.merc.vertices[used]
            drawn = drawn or draw.triangle_count > 0
            picture = pictures[draw.texture] if 0 <= draw.texture < len(pictures) else str(draw.texture)
            parts += [corners['position'].tobytes(), corners['uv'].tobytes(), f'{picture}:{draw.mode};'.encode()]
    return _digest(*parts), drawn


def scan_level(level):
    """The index rows of one parsed level file."""
    pictures, textures, models = [], [], []
    for number, texture in enumerate(level.textures):
        height, width = texture.pixels.shape[:2]
        digest = _digest(f'{width}x{height}:'.encode(), texture.pixels.tobytes())
        pictures.append(digest)
        textures.append([texture_path(texture), number, width, height, digest])
    for number, model in enumerate(level.merc.models):
        digest, drawn = _model_digest(level, model, pictures)
        name, lod = split_lod(model.name)
        models.append([name, lod, number, digest, drawn])
    return dict(textures=textures, models=models)


def _variants(copies):
    """Copies of one name, {level: {lod: (number, digest, drawn)}}, merged where no shared level of detail differs:
    [(levels, {lod: (level, number, digest, drawn)})], the one most levels hold first."""
    found = []
    for level, lods in sorted(copies.items(), key=lambda item: (-len(item[1]), item[0])):
        for levels, merged in found:
            if all(lod not in merged or merged[lod][2] == row[1] for lod, row in lods.items()):
                break
        else:
            levels, merged = [], {}
            found.append((levels, merged))
        levels.append(level)
        for lod, row in lods.items():
            merged.setdefault(lod, (level, *row))
    found.sort(key=lambda variant: (-len(variant[0]), min(variant[0])))
    return [(sorted(levels), merged) for levels, merged in found]


def build_index(scans):
    """The model and texture rows of ``scans`` {level file name: ``scan_level``}."""
    copies, pictures = {}, {}
    for stem, scan in sorted(scans.items()):
        for name, lod, number, digest, drawn in scan['models']:
            copies.setdefault(safe(name), {}).setdefault(stem, {}).setdefault(lod, (number, digest, drawn))
        for path, number, width, height, digest in scan['textures']:
            held = pictures.setdefault(path, {}).setdefault(digest, dict(levels=[], number=number, width=width, height=height))
            if stem not in held['levels']:
                held['levels'].append(stem)
    models, textures = [], []
    for name, by_level in sorted(copies.items()):
        for position, (levels, lods) in enumerate(_variants(by_level)):
            path = f'models/{name}' + (f'@{levels[0]}' if position else '')
            models.append(dict(path=path, levels=levels, drawn=any(row[3] for row in lods.values()),
                               lods=[[lod, *lods[lod][:2]] for lod in sorted(lods)]))
    for path, by_digest in sorted(pictures.items()):
        ordered = sorted(by_digest.values(), key=lambda held: (-len(held['levels']), held['levels'][0]))
        for position, held in enumerate(ordered):
            textures.append(dict(path=path + (f'@{held["levels"][0]}' if position else ''), width=held['width'],
                                 height=held['height'], locator=[held['levels'][0], held['number']], levels=held['levels']))
    return dict(models=models, textures=textures)


class ArtLibrary:
    """The art groups of a folder: which skeleton each model hangs on, which clips each skeleton plays, and for each model its
    ``art.Effect`` rows and the textures of its eyes. ``game`` says how their models are laid out."""

    def __init__(self, folder, game='jak1'):
        self.files = {path.name[:-len('-ag.go')]: path for path in sorted(Path(folder).glob('*-ag.go'))}
        self.errors, self._groups, self._lock = [], OrderedDict(), threading.RLock()
        self.models, self.clips, self.effects, self.eyes, groups, homeless = {}, {}, {}, {}, {}, []
        for stem, path in self.files.items():
            try:
                group = art.read(path.read_bytes())
            except (OSError, ValueError) as error:
                self.errors.append(f'{path.name} is left out: {error}')
                continue
            groups[stem] = group
            for model in group.of(art.Model):
                self.models[model.name] = (art.carrier(group, model), model)
                self.effects[model.name] = art.effects(group, model, game)
                self.eyes[model.name] = art.eye_textures(group, model)
        for stem, group in groups.items():
            for clip in group.of(art.Clip):
                skeletons = art.fitting(groups[clip.group], clip) if clip.group in groups else []
                if not skeletons:
                    homeless.append(clip.name)
                for skeleton in skeletons:
                    self.clips.setdefault(skeleton.name, []).append((stem, clip))
        for rows in self.clips.values():
            rows.sort(key=lambda row: row[1].slot)
        if homeless:
            self.errors.append(f'{len(homeless)} clips have no skeleton that plays them: {", ".join(homeless[:5])}')

    def group(self, stem):
        """The art group in the file ``stem``; the last few are kept."""
        with self._lock:
            group = self._groups.pop(stem, None) or art.read(self.files[stem].read_bytes())
            self._groups[stem] = group
            while len(self._groups) > GROUPS_KEPT:
                self._groups.popitem(last=False)
            return group


@dataclass
class Rig:
    """What moves a model: its skeleton, its clips [(art group file, ``art.Clip``)] and its number of blend shapes."""
    skeleton: art.Skeleton
    clips: list
    shapes: int
    library: ArtLibrary = field(repr=False)

    def track(self, index):
        """(``anim.Track``, blend-shape weights (frames, shapes) or None) of a clip."""
        stem, clip = self.clips[index]
        group = self.library.group(stem)
        return anim.track(group, clip), anim.shapes(group, clip, self.shapes)


class _Picture:
    """What the shared texture code asks of a picture (``ps2.gs.Picture``). FR3 stores RGBA8 with the PS2's alpha."""

    def __init__(self, texture):
        self.stored = texture.pixels
        self.palette, self.pixels = b'', texture.pixels.tobytes()

    def rgba(self):
        """(height, width, 4) uint8; alpha 128 is opaque in the game and becomes 255."""
        out = self.stored.copy()
        out[..., 3] = np.minimum(255, (out[..., 3].astype(np.uint16) * 255 + 64) // 128)
        return out


class JakSource:
    """The archive surface (the duck type ``LunaSource`` has) over one OpenGOAL data folder."""
    verify_repeats = False
    TEXTURE_SUFFIX = 'rgba'   # a texture's stored form: width x height x RGBA8, alpha 128 opaque

    def __init__(self, data, output, log=None, cache_dir=None, game='jak1'):
        self.game = game
        self.data_path, self.root, self.output = Path(data), Path(data), Path(output)
        self.log = log or (lambda *_a, **_k: None)
        self.cache_dir = Path(cache_dir) if cache_dir else Path(output)
        folder = self.data_path / f'out/{game}/fr3'
        self.files = {path.stem: path for path in sorted(folder.glob('*.fr3')) if path.stem not in CUSTOM}
        if COMMON not in self.files:
            raise ValueError(f'{folder} has no {COMMON}.fr3. Install the game in OpenGOAL first.')
        stats = [(stem, path.stat().st_size, path.stat().st_mtime_ns) for stem, path in self.files.items()]
        self.layout_identity = sha(repr((INDEX_VERSION, _PARSER_SHA, stats)).encode())
        self.warnings, self._levels, self._lock, self._art, self._moods = [], OrderedDict(), threading.RLock(), None, None
        self._remaps, self._boxes, self._catalogue = {}, {}, None
        index = self._cached_index()
        if index is None:
            index = self._build_index()
        self._apply(index)

    # -- the index -----------------------------------------------------------------------------------

    def _index_path(self):
        return self.cache_dir / f'index_{sha(str(self.data_path.resolve()).encode())[:12]}.json'

    def _cached_index(self):
        try:
            index = json.loads(read(self._index_path()))
        except (OSError, ValueError):
            return None
        return index if index.get('identity') == self.layout_identity else None

    def _build_index(self):
        scans, errors = {}, []
        for stem, path in self.files.items():
            self.log('info', message=f'Reading {path.name}')
            try:
                scans[stem] = scan_level(fr3.load(path))
            except fr3.UnsupportedVersion as error:
                raise ValueError(f'{path.name} of this OpenGOAL install has FR3 version {error.version}. This build reads '
                                 f'version {", ".join(map(str, fr3.VERSIONS))} (OpenGOAL v0.4.3).') from None
            except ValueError as error:
                if stem == COMMON:
                    raise
                errors.append(f'{path.name} is left out: {error}')
        index = dict(build_index(scans), identity=self.layout_identity, errors=errors,
                     levels=sorted(stem for stem in scans if stem != COMMON))
        try:
            write(self._index_path(), json.dumps(index).encode())
        except OSError as error:
            self.log('warning', message=f'The index is not cached: {error}')
        return index

    def _apply(self, index):
        self.index = index
        self.warnings += index['errors']
        for message in index['errors']:
            self.log('warning', message=message)
        self.levels = [f'levels/{stem}' for stem in index['levels']]
        self.entries, self.by_path = {}, {}
        for kind, rows in (('model', index['models']), ('texture', index['textures'])):
            for row in rows:
                if self.game == 'jak2' and kind == 'texture' and row['path'].split('/')[-1].split('@')[0] == composed.GEM:
                    row = dict(row, width=composed.GEM_SIZE, height=composed.GEM_SIZE)
                key = key_of(row['path'])
                # 'ps2' is the name the texture code shared with the PS2 readers looks under.
                self.entries[key] = {'path': row['path'], 'type': kind, 'jak' if kind == 'model' else 'ps2': row}
                self.by_path[row['path']] = [key]

    # -- contents ------------------------------------------------------------------------------------

    def level(self, stem):
        """The parsed level file ``stem``; the last few are kept."""
        with self._lock:
            level = self._levels.pop(stem, None)
            if level is None:
                level = fr3.load(self.files[stem])
            self._levels[stem] = level
            while len(self._levels) > LEVELS_KEPT:
                self._levels.popitem(last=False)
            return level

    def picture(self, path):
        if path.startswith(EYES):
            return _Picture(fr3.Texture(path, '', 0, self._eye(path), False))
        keys = self.resolve(path)
        if not keys or self.entries[keys[0]]['type'] != 'texture':
            raise KeyError(path)
        stem, number = self.entries[keys[0]]['ps2']['locator']
        texture = self.level(stem).textures[number]
        if self.game == 'jak2' and texture.name == composed.GEM:
            held = {t.name: t.pixels for t in self.level(COMMON).textures if t.name in composed.GEM_LAYERS}
            if len(held) == len(composed.GEM_LAYERS):
                texture = replace(texture, pixels=composed.gem([held[name] for name in composed.GEM_LAYERS]))
        return _Picture(texture)

    # -- eyes ----------------------------------------------------------------------------------------

    def _object(self, stem):
        """The level's object file, None without one."""
        folder = self.data_path / f'decompiler_out/{self.game}/raw_obj'
        return next((path for path in (folder / f'{stem}-vis.go', folder / f'{stem}.go') if path.is_file()), None)

    def boxes(self, stem):
        """``art.boxes`` of a level; none where they cannot be read."""
        with self._lock:
            if stem not in self._boxes:
                path, found = self._object(stem), np.zeros((0, 2, 3))
                if path is not None:
                    try:
                        found = art.boxes(path.read_bytes())
                    except (OSError, ValueError) as error:
                        self.log('warning', message=f'{path.name}: its boxes are not read: {error}')
                self._boxes[stem] = found
            return self._boxes[stem]

    def _remap(self, stem):
        """The level's own number of each texture that an art group names; empty for what all levels share."""
        with self._lock:
            if stem not in self._remaps:
                found, path = {}, self._object(stem)
                if path is not None:
                    try:
                        found = art.remap(path.read_bytes())
                    except (OSError, ValueError) as error:
                        self.log('warning', message=f'{path.name}: its table of textures is not read: {error}')
                self._remaps[stem] = found
            return self._remaps[stem]

    def eye_path(self, stem, name, right):
        """The path of a composed eye of the character ``name`` in the level file ``stem``; None when its pictures are missing."""
        return f'{EYES}{stem}/{name}-{"right" if right else "left"}' if self._eye_parts(stem, name, right) else None

    def _eye_parts(self, stem, name, right):
        """[iris, pupil, lid] pixels, or None."""
        numbers = self.art.eyes.get(name, [])
        numbers = numbers[3:6] if right and len(numbers) == 6 else numbers[:3]
        table, parts = self._remap(stem), []
        for number in numbers:
            wanted = table.get(number, number)
            parts.append(next((texture.pixels for level in dict.fromkeys((stem, COMMON)) for texture in self.level(level).textures
                               if texture.id == wanted), None))
        return parts if len(parts) == 3 and all(part is not None for part in parts) else None

    def _eye(self, path):
        stem, name = path[len(EYES):].split('/')
        name, _mark, side = name.rpartition('-')
        parts = self._eye_parts(stem, name, side == 'right')
        if parts is None:
            raise KeyError(path)
        skeleton, _model = self.art.models[name]
        for file, clip in self.art.clips.get(skeleton.name, []) if skeleton else []:
            if clip.eyes_at is not None:
                state = composed.ahead(anim.eyes(self.art.group(file), clip))
                break
        else:
            state = (composed.OPEN, composed.OPEN)
        return composed.eye(*parts, state[side == 'right'], side == 'right')

    def model(self, key):
        entry = self.entries.get(key)
        if entry is None or entry['type'] != 'model':
            raise KeyError(key)
        return entry['jak']

    @property
    def art(self):
        """The ``ArtLibrary`` of the install."""
        with self._lock:
            if self._art is None:
                folder = self.data_path / f'decompiler_out/{self.game}/raw_obj'
                self._art = ArtLibrary(folder, self.game)
                errors = self._art.errors if self._art.files else [f'{folder} has no art groups: no skeletons or animations']
                self.warnings += errors
                for message in errors:
                    self.log('warning', message=message)
            return self._art

    @property
    def moods(self):
        """The ``goal.Moods`` of the install: the light of its levels by the time of day."""
        with self._lock:
            if self._moods is None:
                self._moods = goal.Moods(self.data_path / f'goal_src/{self.game}')
            return self._moods

    @property
    def catalogue(self):
        """The ``catalogue.Catalogue`` of the install: what the actors of its levels look like."""
        from nwo.games.jak.catalogue import Catalogue
        with self._lock:
            if self._catalogue is None:
                self._catalogue = Catalogue(self.data_path / f'goal_src/{self.game}')
            return self._catalogue

    def rig(self, key):
        """The ``Rig`` of a model, None when the install has no skeleton for it. Its levels of detail share it."""
        _lod, stem, number = self.model(key)['lods'][0]
        skeleton, model = self.art.models.get(self.level(stem).merc.models[number].name, (None, None))
        return skeleton and Rig(skeleton, self.art.clips.get(skeleton.name, []), model.shapes, self.art)

    # -- the archive surface -------------------------------------------------------------------------

    def resolve(self, reference):
        return list(self.by_path.get(reference, []))

    def ids_of_type(self, kind):
        return [k for k, e in sorted(self.entries.items(), key=lambda kv: kv[1]['path']) if e['type'] == kind]

    def type_counts(self):
        return dict(Counter(e['type'] for e in self.entries.values()))

    def bytes(self, key, language=None):
        """(bytes, sha256): a texture's RGBA8, or a model's vertices and texture coordinates, level of detail by level."""
        entry = self.entries.get(key)
        if entry is None:
            raise KeyError(key)
        if entry['type'] == 'texture':
            data = self.picture(entry['path']).pixels
        else:
            chunks = []
            for _lod, stem, number in entry['jak']['lods']:
                level = self.level(stem)
                for effect in level.merc.models[number].effects:
                    for draw in effect.draws:
                        stream = level.merc.indices[draw.first:draw.first + draw.count]
                        chunks.append(level.merc.vertices[stream[stream != fr3.RESTART]].tobytes())
            data = b''.join(chunks)
        return data, sha(data)

    def asset_data(self, key):
        return self.bytes(key)[0]

    def asset_references(self, key):
        return []

    def decode(self, key):
        entry = self.entries[key]
        data, digest = self.bytes(key)
        target = self.output / 'decoded_sources' / key / (safe(entry['path'].rsplit('/', 1)[-1]) + '.bin')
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
        with self._lock:
            self._levels.clear()
            self._art = None
