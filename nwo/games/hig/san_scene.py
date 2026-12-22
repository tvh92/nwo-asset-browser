"""The levels of Secret Agent Clank on PS2 for the level viewer. The cooked scene places the whole surroundings; the gameplay file of
the PSP game places the mobys (its ties and shrubs only collide here: the program finds no mesh for them), and the level program names
their models. The events are those of ``nwo.games.hig.scene``.
"""
from __future__ import annotations

from collections import Counter
import time

import numpy as np

from nwo.games.hig import bog, motion, san, san_anim, san_hooks, san_level, scene
from nwo.games.ps2 import anim
from nwo.games.ps2.scene import _ERRORS as _PS2_ERRORS

ZONES = ('scenery', 'mobys')
PANORAMA = 'SAC_Panorama'
BYTE, _ERRORS = scene.BYTE, (*scene._ERRORS, *_PS2_ERRORS)
level_paths, find_level = scene.level_paths, scene.find_level


class _Solid:
    """A picture whose alpha the game ignores."""

    def __init__(self, picture):
        self.picture, self.width, self.height = picture, picture.width, picture.height

    def rgba(self):
        pixels = self.picture.rgba().copy()
        pixels[..., 3] = 255
        return pixels


class _Clip:
    """A row of the index as ``motion.start_clip`` asks for it."""
    present = True

    def __init__(self, row):
        self.name, self.loops, self.row = row['name'], bool(row['loops']), row


def haze(fog):
    """The share of a fog's colour over the sky, as one more shell around the camera."""
    corners = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * 100
    quads = ((0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5))
    count, keep = fog['planes']
    return dict(positions=corners, uvs=np.zeros((8, 2)), colours=np.tile([*fog['colour'], 1 - keep ** count], (8, 1)), fog=True,
                faces={None: np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))])})


class _Loader(scene._Loader):
    material_textures = staticmethod(san_hooks.material_textures)

    def __init__(self, source, path, out, cancel, zone_filter):
        super().__init__(source, path, out, cancel, zone_filter)
        self.cooked = source.scene(self.level['file'])
        self.light, self.lit = san_level.light(self.cooked), {}
        self.names = {kind: names[0] for kind, names in self.level['forms'].items() if names and names[0]}

    def read(self, row):
        """(finest level of detail, None, None) of a model; ``self.lit`` notes which vertices the level's light falls on."""
        reference = next((r for r in row['references'] if r[0] == self.level['file']), row['references'][0])
        cooked, model = self.source.scene_model(reference)
        parts, levels = san_hooks.parts(cooked, model)
        hidden = san_hooks.HIDDEN.get(model.name)
        rows, faces, count = [parts[i] for i in levels[0] if parts[i]['name'] != hidden], {}, 0
        for own in rows:
            for slot, tris in own['faces'].items():
                faces.setdefault(slot, []).append(tris + count)
            count += len(own['positions'])
        keys = ('positions', 'normals', 'uvs', 'colours', 'baked', *(('joints', 'weights') if rows[0]['joints'] is not None else ()))
        part = dict({key: np.concatenate([own[key] for own in rows]) for key in keys},
                    faces={slot: np.concatenate(tris) for slot, tris in faces.items()})
        self.lit[row['path']] = ~part['baked']
        for slot, tris in part['faces'].items():
            if not row['materials'][slot]['flags'] & san.LIT:
                self.lit[row['path']][tris.reshape(-1)] = False
        return part, None, None

    def rig(self, row, _data):
        """(bones, their rest pose, inverse binds) of a skinned model."""
        reference = next((r for r in row['references'] if r[0] == self.level['file']), row['references'][0])
        bones = self.source.scene_model(reference)[1].bones
        return bones, san_anim.rest(bones), np.linalg.inv(np.stack([bone.matrix.T for bone in bones]))

    def clip(self, row, moby):
        """As ``scene._Loader.clip``. A scene's own character (``moby`` None) stands in the first frame of its first clip."""
        rows = [_Clip(r) for r in self.source.clip_rows(row)]
        if not rows:
            return None
        number, whose = (0, motion.CHOICE) if moby is None else motion.start_clip(moby, rows, self.agent)
        if number is None:
            number, moby = 0, None
        chosen = rows[number]

        def palette(rig):
            bones, rest, inverse = rig
            data = self.source._data(chosen.row['reference'])
            turns = san_anim.pose(data, san_anim.read(data), bones, rest)
            keep = slice(1) if moby is None else slice(None) if chosen.loops else slice(-1, None)
            found = anim.worlds(*(part[keep] for part in turns), [bone.parent for bone in bones]) @ inverse
            if not np.isfinite(found).all():
                raise ValueError(f'{chosen.name} is not finite')
            return found[:, :, :3]
        return (number, moby is None), chosen.name, whose, palette

    def colours(self, row, part, matrix):
        """(V, 4) bytes: the vertex colours the scene stores, or the level's light on the models that store normals."""
        found, own = part['colours'].copy(), self.lit[row['path']]
        if own.any():
            found[own, :3] = san_level.lit(part['normals'][own], matrix, self.light)
        return np.clip(np.rint(found * BYTE), 0, 255).astype(np.uint8)

    def post_materials(self, shape, slides):
        out, self.out = self.out, _Blends(self.out, self.source)
        try:
            super().post_materials(shape, slides)
        finally:
            self.out = out

    def place(self, wanted):
        """[(row, instance)] of the cooked scene: (the scenery, the sky). The sky is what the panorama shader draws outside the rest."""
        rows, reach = [], np.zeros(3)
        shown = san_level.shown(self.cooked.instances)
        for instance in shown:
            row = self.entry(instance.definition)
            if row is None or not row['drawn']:
                continue
            panorama = all(material['shader'] == PANORAMA for material in row['materials'])
            _scene, model = self.source.scene_model(next((r for r in row['references'] if r[0] == self.level['file']), row['references'][0]))
            corners = np.array([model.low, model.high]) @ instance.matrix[:3, :3] + instance.matrix[3, :3]
            far = np.abs(corners).max(axis=0)
            if not panorama:
                reach = np.maximum(reach, far)
            rows.append((row, instance, panorama, far))
        sky = [(row, instance) for row, instance, panorama, far in rows if panorama and (far > reach).any()]
        above = {id(instance) for _row, instance in sky}
        return [(row, instance) for row, instance, _p, _far in rows if id(instance) not in above and wanted], sky

    def sky_shells(self, placed, fog):
        pictures, numbers, found = [], {}, []

        def texture(row, slot):
            info = self.source.entries[self.source.resolve(self.source.material_path(row, slot))[0]]['ps2']
            key = info['texture'], row['materials'][slot]['blend'] <= san.BLEND
            if info['texture'] is None:
                return None
            if key not in numbers:
                numbers[key] = len(pictures)
                picture = self.source.picture(info['texture'])
                pictures.append(_Solid(picture) if key[1] else picture)
            return numbers[key]
        for row, instance in sorted(placed, key=lambda item: item[1].order):
            part, _head, _data = self.read(row)
            positions = part['positions'] @ instance.matrix[:3, :3] + instance.matrix[3, :3]
            for slot, tris in part['faces'].items():
                found.append(dict(positions=positions, uvs=part['uvs'], colours=part['colours'], faces={texture(row, slot): tris},
                                  add=row['materials'][slot]['blend'] == san.ADD))
        if fog and found:
            found.append(haze(fog))
        return dict(textures=pictures, shells=found, repeat=True) if found else None

    def group(self, placed):
        """Post [(row, zone, matrix, actor record or None, moby or None)], a model at a time."""
        by_model = {}
        for item in placed:
            by_model.setdefault(item[0]['path'], []).append(item)
        lost, drawn = Counter(), 0
        for items in sorted(by_model.values(), key=lambda rows: -len(rows)):
            if self.cancel.is_set():
                return drawn, lost
            row, actors = items[0][0], {i: item[3] for i, item in enumerate(items) if item[3]}
            try:
                self.post(row, lambda part, _head, i, row=row, items=items: self.colours(row, part, items[i][2]),
                          [item[2] for item in items], [item[1] for item in items], actors, {i: item[4] for i, item in enumerate(items)})
                drawn += len(actors)
            except _ERRORS as error:
                self.error(row['path'], error)
                lost[f'{row["path"]} does not decode: {error}'] += len(actors)
        return drawn, lost

    def mobys(self):
        """([(row, zone, matrix, record, moby)] of the mobys with a model, how many are placed, why others are left out)."""
        found, count, reasons = [], 0, Counter()
        for moby in self.gameplay.mobys():
            if not moby.placed:
                continue
            count += 1
            names = self.level['forms'].get(moby.kind, ())
            name = names[moby.choice] if moby.choice < len(names) else ''
            row = self.entry(san.name_hash(name)) if name else None
            if row is not None and row['drawn']:
                found.append((row, 'mobys', moby.matrix, dict(name=name, id=f'moby {moby.number}', actor_path=f'class 0x{moby.kind:08X}'), moby))
            elif name:
                reasons['the level\'s scenes hold no model of that name'] += 1
            elif moby.model:
                reasons['the game\'s code picks the model (the player) or shows none'] += 1
            else:
                reasons['the class has no mesh (logic, sounds, triggers)'] += 1
        return found, count, reasons

    def entry(self, number):
        """The model of a name's hash in the level's scene, in one of the two that every level can load, or in a hero's own."""
        from nwo.games.hig.san_source import SCENE, SHARED
        files = (self.level['file'], *(name + SCENE for name in SHARED))
        rows = self.by_hash.get(number, [])
        found = next((row for file in files for row in rows if any(r[0] == file for r in row['references'])), None)
        return found or next((row for row in rows if any(r[0].startswith('Actors/') for r in row['references'])), None)

    def run(self):
        from nwo.levels.scene import core_bounds
        out, fog, sky = self.out, self.level['fog'], None
        scenery, panoramas = self.place(self.wanted('scenery'))
        try:
            sky = self.sky_shells(panoramas, fog)
        except _ERRORS as error:
            self.error('sky', error)
        behind = 1 - fog['planes'][1] ** fog['planes'][0] if fog else 0.0   # the planes also cover what nothing is drawn on
        out.put(('world', dict(background=tuple(c * behind for c in fog['colour']) if fog else (0.0, 0.0, 0.0), fog=fog, sky=sky)))
        placed = [(row, 'scenery', instance.matrix, None, None) for row, instance in scenery]
        mobys, count, reasons = self.mobys() if self.wanted('mobys') else ([], 0, Counter())
        zones = [name for name in ZONES if self.wanted(name)]
        out.put(('zones', [self.zone(name) for name in zones]))
        for name in zones:
            still = name == 'scenery'
            out.put(('zone', dict(zone=self.zone(name), instances=len(placed) if still else 0,
                                  models=len({row['path'] for row, *_rest in placed}) if still else 0, actors=0 if still else count)))
        points = [row[2][3, :3] for row in mobys]
        for row, instance in scenery:
            corners = self.source.scene_model(row['references'][0])[1]
            points += list(np.array([corners.low, corners.high]) @ instance.matrix[:3, :3] + instance.matrix[3, :3])
        if points:   # frame the level while it loads
            out.put(('bounds', core_bounds(np.array(points))))
        drawn, lost = self.group(placed + mobys)
        if self.cancel.is_set():
            return
        summary = dict(placed=count, resolved=drawn, unresolved=count - drawn, skipped_skinned=0, reasons=dict(reasons + lost), duplicates=[])
        out.put(('actor_summary', summary))
        seconds = time.perf_counter() - self.started
        out.put(('done', dict(geometry_seconds=seconds, total_seconds=seconds, translation_cache=None, models=self.models,
                              materials=len(self.materials), actors=summary, actor_seconds=0.0)))


class _Blends:
    """The event queue, with each material blended as the disc says."""

    def __init__(self, out, source):
        self.out, self.source = out, source

    def put(self, event):
        if event[0] == 'materials':
            for path, entry in event[1].items():
                info = self.source.entries[self.source.resolve(path)[0]]['ps2']
                solid = info['blend'] <= san.BLEND
                entry['vertex_lit'] = dict(opaque=solid, soft=not solid, add=info['blend'] == san.ADD)
        self.out.put(event)


def load_level(source, path, out, cancel, zone_filter=None):
    """Background loader of one level; posts to ``out`` until ``cancel`` is set."""
    try:
        _Loader(source, path, out, cancel, zone_filter).run()
    except _ERRORS as error:
        out.put(('fatal', f'{type(error).__name__}: {error}'))


def placements(source, level):
    """{zone: (n, 4, 4) matrices} of a level, for its check."""
    cooked = source.scene(level['file'])
    return {'scenery': np.array([row.matrix for row in san_level.shown(cooked.instances)]).reshape(-1, 4, 4),
            'mobys': np.array([m.matrix for m in bog.Bog(source._data(level['gameplay'])).mobys() if m.placed]).reshape(-1, 4, 4)}
