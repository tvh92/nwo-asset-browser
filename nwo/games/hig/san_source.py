"""``SanSource``: the models, textures, clips and levels of Secret Agent Clank on PS2.

The disc keeps its files in ``IMAGE.ZIP``: one cooked scene (``san``) per level, two shared ones and one per hero look, the menus'
pictures, and per level the PSP game's WAD with the gameplay file but without models. The names are the scenes' own. A model with a
skeleton is listed below ``characters``, a level's other models below ``levels/<level>``. As on the other discs, copies with the
same contents are one entry and one that differs gets ``@<file>``.
"""
from __future__ import annotations

from collections import OrderedDict
import io
from pathlib import PurePosixPath
import re
import struct
import zipfile

import numpy as np

from nwo.common import sha
from nwo.games.hig import disc as disc_mod
from nwo.games.hig import bog, san, san_anim, san_level, source as base
from nwo.games.hig.san_names import clip_names
from nwo.games.ps2.disc import Image
from nwo.games.ps2.source import safe

ARCHIVE = 'IMAGE.ZIP'
SCENE = '.san.cooked'
SHARED = ('Levels/Common', 'Levels/RatchetCommon')
LEVEL_LIST = 'Scripts/Levels.xmb'   # names, among others, every animation library
IMAGES = ('.bmp', '.tga', '.png')
SCENES_KEPT = 3
LOOK_BONES, LOOK_ODD = 30, 1   # smaller sets of bones are alike by chance; Ratchet lacks one of the bones of RatchetJail's clips
SOLID_TEST = 2      # what the index rows of the other discs hold for a material drawn solid
_ERRORS = (ValueError, IndexError, KeyError, struct.error, OSError, zipfile.BadZipFile)


def open_disc(image, output, log=None, cache_dir=None, game_id=None):
    """The source of a High Impact Games disc, whichever it is."""
    identity = disc_mod.identify_path(image)
    kind = SanSource if identity is not None and identity.game == disc_mod.SECRET_AGENT_PS2 else base.HigSource
    return kind(image, output, log, cache_dir=cache_dir, game_id=game_id)


class _Window(io.RawIOBase):
    """One file of a disc image, for ``zipfile``."""

    def __init__(self, image, offset, size):
        self.image, self.offset, self.size, self.at = image, offset, size, 0

    def readable(self):
        return True

    seekable = readable

    def tell(self):
        return self.at

    def seek(self, offset, whence=0):
        self.at = offset + (0, self.at, self.size)[whence]
        return self.at

    def readinto(self, buffer):
        count = max(0, min(len(buffer), self.size - self.at))
        buffer[:count] = self.image.read(self.offset + self.at, count)
        self.at += count
        return count


def open_archive(image, place):
    return zipfile.ZipFile(io.BufferedReader(_Window(image, *place), 1 << 20))


def model_path(member, model):
    if model.bones:
        return f'characters/{safe(model.name)}'
    stem = member[:-len(SCENE)] if member.endswith(SCENE) else member
    folder = 'common' if stem in SHARED else f'levels/{safe(PurePosixPath(stem).parts[1])}'
    return f'{folder}/{safe(model.name)}'


def texture_path(name):
    return 'textures/' + safe(re.sub(r'\.(?:tga|bmp|png)$', '', name, flags=re.I))


# -- the index --------------------------------------------------------------------------------------------------

def _drawn(scene, model):
    """The meshes of a model that hold packets. The others are the outlines its shadow is made from."""
    return [mesh for mesh in (scene.meshes.get(number) for number, _far in model.levels) if mesh is not None and any(p.size for p in mesh.parts)]


def material_numbers(scene, model):
    """The name hashes of the materials a model draws, in the order its meshes name them."""
    return list(dict.fromkeys(part.material for mesh in _drawn(scene, model) for part in mesh.parts if part.size))


def packed(scene, model):
    """The data of a model that tells it from another: its bones and every submesh with its packets. The files of the disc leave
    different leftovers between the packets of one skinned model, so those are decoded."""
    out = [model.name.encode(), *(bone.name.encode() + bone.matrix.tobytes() for bone in model.bones)]
    for mesh in _drawn(scene, model):
        for part in mesh.parts:
            out += [struct.pack('<2I', part.material, part.group), struct.pack(f'<{len(part.palette or ())}H', *(part.palette or ())),
                    scene.data[part.at:part.at + part.size] if not model.bones else
                    b''.join(value.tobytes() for value in san.decode(scene.data, part).values() if value is not None)]
    return b''.join(out)


def _tint(material):
    """The colour ``RenderMesh`` of the executable's SAC_Skinned shader multiplies the texture of an unlit material with, or None: the
    eyes of Clank and Klunk. A lit material takes the lights in its place."""
    colour = material.colour[:3]
    return None if material.shader != 'SAC_Skinned' or material.flags & san.LIT or colour == (255, 255, 255) else colour


def _model_row(member, scene, model):
    materials = []
    for number in material_numbers(scene, model):
        material = scene.materials.get(number)
        if material is None:
            materials.append(dict(name=f'0x{number:08X}', slots=[], flags=0, blend=san.OPAQUE, test=SOLID_TEST, texture=0, tint=None, shader=''))
        else:
            materials.append(dict(name=material.name, slots=[len(materials)] if material.texture else [], flags=0, blend=material.blend,
                                  test=SOLID_TEST if material.blend <= san.BLEND else 0, texture=material.texture, tint=_tint(material),
                                  shader=material.shader))
    return dict(path=model_path(member, model), reference=(member, ('model', model.number)), digest=sha(packed(scene, model)),
                kind='skin' if model.bones else 'static', joints=len(model.bones), drawn=bool(materials), materials=materials,
                library=model.clips, number=model.number, bones=tuple(bone.number for bone in model.bones))


def _library_rows(member, scene):
    rows = []
    for number, parts in scene.libraries:
        table, found, errors, bones = None, [], [], set()
        for tag, a, b in parts:
            data = scene.data[a:b]
            try:
                if tag == 'ANIB':
                    table = san_anim.table(data)
                    continue
                clip = san_anim.read(data)
                for stream in clip.streams:   # every key is read once, so a clip that is listed also plays
                    san_anim.keys(data, stream)
                    bones.add(stream.bone)
                found.append(dict(number=clip.number, seconds=clip.seconds, digest=san_anim.digest(data, clip), reference=(member, ('clip', a, b))))
            except _ERRORS as error:
                errors.append(f'{member} clip at 0x{a:X}: {error}')
        rows.append(dict(library=number, bones=bones, loops=[loops for _seconds, loops in table] if table else None,
                         clips=found, errors=errors))
    return rows


def scan_member(image_path, member, offset, size):
    """What the index needs of one member: the lists ``source.scan_file`` gives, with ``libraries``."""
    out = dict(file=member, models=[], textures=[], clips=[], levels=[], errors=[], libraries=[], members=[], instances=0)
    image = Image(image_path)
    try:
        data = open_archive(image, (offset, size)).read(member)
        if member.endswith(SCENE):
            scene = san.read(data)
            out['errors'] = [f'{member} {error}' for error in scene.errors]
            out['instances'] = len(scene.instances)
            for number, picture in scene.pictures.items():
                out['textures'].append(dict(path=texture_path(picture.name), reference=(member, ('texture', number)), signature=number,
                                            digest=sha(picture.indices + picture.palette + bytes((picture.bits,))), width=picture.width,
                                            height=picture.height))
            out['models'] = [_model_row(member, scene, model) for model in scene.models]
            out['libraries'] = _library_rows(member, scene)
        elif member.lower().endswith(IMAGES):
            pixels = image_pixels(data)
            out['textures'].append(dict(path='textures/gui/' + safe(PurePosixPath(member).stem), reference=(member, None), signature=None,
                                        digest=sha(data), width=pixels.shape[1], height=pixels.shape[0]))
        else:   # WADs, PAKs and pictures in the PSP game's formats
            found = base.scan_data(member, data)
            out.update({key: found[key] for key in ('textures', 'errors')})
            out['members'] = [(reference, kind) for reference, _name, _hash, kind, body in base.items_of(member, data)
                              if body[:4] == b'BOG ']
    except _ERRORS as error:
        out['errors'].append(f'{member} is left out: {error}')
    finally:
        image.close()
    return out


def image_pixels(data):
    """(height, width, 4) uint8 of a BMP, TGA or PNG. The game's 32-bit BMPs have an alpha that readers of the format ignore."""
    from PIL import Image as Reader
    with Reader.open(io.BytesIO(data)) as picture:
        pixels = np.array(picture.convert('RGBA'))
    if data[:2] == b'BM' and struct.unpack_from('<H', data, 28)[0] == 32:
        at, height, width = struct.unpack_from('<I', data, 10)[0], *pixels.shape[:2]
        alpha = np.frombuffer(data, np.uint8, height * width * 4, at).reshape(height, width, 4)[::-1, :, 3]
        if alpha.any():
            pixels[..., 3] = alpha
    return pixels


def build_index(scans, names):
    """The index ``source.build_index`` makes, with the clips by library. ``names``: {hash: name} of the libraries."""
    for scan in scans:
        for row in scan['models']:   # textures are looked up by hash, in the file itself first
            row.update(signatures=[m['texture'] for m in row['materials']], skeleton=None, hash=row['number'])
    index = base.build_index([dict(scan, clips=[], levels=[]) for scan in scans])
    libraries = OrderedDict()
    for scan in scans:
        for found in scan['libraries']:
            row = libraries.setdefault(found['library'], dict(library=found['library'], loops=None, clips=[], bones=set(),
                                                                  name=names.get(found['library'], f'0x{found["library"]:08X}')))
            row['loops'] = row['loops'] or found['loops']
            row['bones'] |= found['bones']
            index['errors'] += found['errors']
            for clip in found['clips']:
                if not any((c['number'], c['digest']) == (clip['number'], clip['digest']) for c in row['clips']):
                    row['clips'].append(clip)
    for row in libraries.values():
        row['clips'] = _named_clips(row)
    index['clips'] = [row for row in libraries.values() if row['clips']]
    first = {found['reference']: found for scan in scans for found in scan['models']}
    _assign([(row, first[row['references'][0]]) for row in index['models']], libraries)
    return index


def _tail(found):
    return found['path'].split('/')[-1].casefold()


def _assign(rows, libraries):
    """Give each model row the number of its animation library. A model names one; the reader's rules find one for a model whose own is on
    no scene: a library with the model's name and an ending (``BPDanceMan_BACK``), the largest that moves many bones which are all the
    model's (Clank's for his other looks), or the one no model names that fits this model alone."""
    held = {number: row for number, row in libraries.items() if row['clips']}
    looks = sorted((row for row in held.values() if len(row['bones']) >= LOOK_BONES), key=lambda row: -len(row['clips']))

    def look(bones):
        return next((row['library'] for row in looks if len(row['bones'] - set(bones)) <= LOOK_ODD), None)
    by_name = {row['name'].split('_')[0].casefold(): number for number, row in held.items()}
    free, lone = set(held) - {found['library'] for _row, found in rows}, {}
    left = {found['bones']: found['path'] for _row, found in rows if len(found['bones']) > 1 and found['library'] not in held and
            look(found['bones']) is None and _tail(found) not in by_name}
    for number in free:
        bones = held[number]['bones']
        fitting = [own for own in left if bones and bones <= set(own)]
        if len(fitting) == 1:
            lone[fitting[0]] = number
    for row, found in rows:
        own = found['library']
        if own not in held and found['bones']:
            own = by_name.get(_tail(found)) or look(found['bones']) or lone.get(found['bones'], own)
        row['library'] = own


def _named_clips(library):
    names, loops, used, rows = clip_names(library['name']), library['loops'] or (), set(), []
    for clip in sorted(library['clips'], key=lambda c: c['number']):   # stable: the first file's copy keeps the plain name
        number = clip['number']
        known = names[number] if number < len(names) else ''
        name = known or f'clip_{number:03d}'
        first = not any(row['number'] == number for row in rows)
        name = stem = name if first else f'{name}@{base.file_label(clip["reference"][0])}'
        extra = 2
        while name in used:
            name, extra = f'{stem}_{extra}', extra + 1
        used.add(name)
        rows.append(dict(clip, name=name, loops=bool(loops[number]) if number < len(loops) else False, file=library['name']))
    return rows


def _levels(source, scans, errors):
    """A level per program ``BIN/LEVELNN.REL``: the scene and fog its script names, the gameplay file of the WAD it loads and the models
    of its classes."""
    members, gameplay = {name.casefold(): name for name in source.files}, {}
    for scan in scans:
        if scan['members']:
            gameplay[scan['file'].casefold()] = scan['members'][0][0]
    found = []
    for path, place in source.programs.items():
        number = re.fullmatch(r'BIN/LEVEL(\d+)\.REL', path)
        if not number:
            continue
        try:
            rows = san_level.script(source.member(f'Scripts/Level{int(number[1]):02d}.xmb')).all('Level')
            level, scene = next((row, own.get('name')) for row in rows for own in row.all('SceneFile') if own.get('name', '').endswith('/Level' + SCENE))
            program, member = source.image.read(*place), members[scene.casefold()]
            reference = gameplay[san_level.wad_name(program)]
            kinds = {moby.kind for moby in bog.Bog(source._data(reference)).mobys()}
            found.append(dict(path=f'levels/{PurePosixPath(member).parts[1]}', file=member, gameplay=reference, geometry=[], skies=[],
                              fog=san_level.fog(level), forms=san_level.forms(program, kinds)))
        except (*_ERRORS, StopIteration) as error:
            errors.append(f'{path}: {type(error).__name__}: {error}')
    return found


class SanSource(base.HigSource):
    COOKED = True
    HOOKS, LEVELS = 'nwo.games.hig.san_hooks', 'nwo.games.hig.san_scene'

    def _list_files(self):
        found = disc_mod.walk(self.image)
        if ARCHIVE not in found:
            raise ValueError(f'{self.image_path} has no {ARCHIVE}')
        self.place, self.programs, self.scenes = found[ARCHIVE], found, OrderedDict()
        self.archive = open_archive(self.image, self.place)
        return {info.filename: self.place for info in self.archive.infolist() if not info.is_dir()}

    def _build_index(self):
        order = [*(name + SCENE for name in SHARED)]
        rows = [(name, place) for name, place in self.files.items() if name.endswith(SCENE) or
                name.lower().endswith((*IMAGES, '.wad', '.pak', '.gim'))]
        rows.sort(key=lambda row: (order.index(row[0]) if row[0] in order else len(order), not row[0].endswith(SCENE), row[0]))
        self.log('scan', message=f'Indexing {len(rows)} files')
        names = {san.name_hash(text): text for text in re.findall(r'[\w ]{3,}', self.member(LEVEL_LIST).decode('latin-1'))}
        scans = base._scan(self.image_path, rows, scan_member)
        index = build_index(scans, names)
        index['levels'] = _levels(self, scans, index['errors'])
        return index

    # -- reading ---------------------------------------------------------------------------------------------------

    def member(self, name):
        with self._lock:
            return self.archive.read(name)

    def scene(self, member):
        """The ``san.Scene`` of a member, a few of which are kept."""
        with self._lock:
            found = self.scenes.pop(member, None)
            if found is None:
                found = san.read(self.archive.read(member))
            self.scenes[member] = found
            while len(self.scenes) > SCENES_KEPT:
                self.scenes.popitem(last=False)
            return found

    def scene_model(self, reference):
        """(scene, ``san.Model``) of an index reference."""
        member, (_kind, number) = reference
        scene = self.scene(member)
        return scene, next(model for model in scene.models if model.number == number)

    def _data(self, reference):
        member, what = reference
        if isinstance(what, int):
            return self._entry(member, what)
        if what is None:
            return self.member(member)
        if what[0] == 'model':
            return packed(*self.scene_model(reference))
        scene = self.scene(member)
        if what[0] == 'clip':
            return scene.data[what[1]:what[2]]
        picture = scene.pictures[what[1]]
        return picture.indices + picture.palette

    def _entry(self, member, number):
        with self._lock:
            found = self._wads.pop(member, None)
            if found is None:
                found = [item[4] for item in base.items_of(member, self.archive.read(member))]
            self._wads[member] = found
            while len(self._wads) > base.WADS_KEPT:
                self._wads.popitem(last=False)
        return found[number]

    def picture(self, path):
        keys = self.resolve(path)
        if not keys or self.entries[keys[0]]['type'] != 'texture':
            raise KeyError(path)
        member, what = self.entries[keys[0]]['ps2']['locator'][1:]
        if isinstance(what, tuple):
            return self.scene(member).pictures[what[1]]
        if member.lower().endswith(IMAGES):
            return _Loose(image_pixels(self.member(member)))
        from nwo.games.hig import gim
        return gim.read(self._data((member, what)))

    def clip_rows(self, row):
        """The clips of the library a model names."""
        return next((library['clips'] for library in self.index['clips'] if library['library'] == row['library']), [])


class _Loose:
    """A picture of the menus, as ``gim.Picture`` gives it."""

    def __init__(self, pixels):
        self.pixels = pixels
        self.height, self.width = pixels.shape[:2]

    def rgba(self):
        return self.pixels
