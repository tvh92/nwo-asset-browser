"""The levels of the High Impact Games titles for the level viewer: the level list and the background loader.

``load_level`` posts the events the PS2 loader (``nwo.games.ps2.scene``) posts, and the light goes the same way: a colour per
instance and vertex, drawn as "Game vertex light". What stands where comes from the level's gameplay file (``bog``). A model is
the browser's own entry, so a picked one opens in the Model tab.
"""
from __future__ import annotations

from collections import Counter
import struct
import time

import numpy as np

from nwo.games.hig import bog, gde, hooks
from nwo.games.ps2.hooks import material_textures
from nwo.games.ps2.scene import WRAP, _packed, geometry, groups
from nwo.games.ps2.source import safe

ZONES = ('terrain', 'ties', 'shrubs', 'mobys')
BYTE = 128            # the light byte that leaves a texture as it is
SPECK = 5.0           # metres; a smaller sky model is left out
FOG_SCALE = 2.0       # ``FOG_Update`` of the PS2 executable doubles both distances ...
FOG_FAR_KEEP = 96 / 255   # ... and leaves this much of the picture at the far one
_ERRORS = (ValueError, IndexError, KeyError, struct.error)


def level_paths(source):
    return sorted((level['path'] for level in source.index['levels']), key=str.casefold)


def find_level(source, path):
    for level in source.index['levels']:
        if level['path'].casefold() == path.replace('\\', '/').casefold():
            return level
    raise ValueError(f'{path} is not a level of this disc')


# -- light and surroundings --------------------------------------------------------------------------------

def vertex_light(part, kind, materials, matrix, ambient, lights, psp=False):
    """(V, 4) bytes of one placed model: its vertex colours, times the light on it. Level geometry and unlit materials take no
    light. The PSP's own lighting stops at 1, the PS2 programs at a full byte, which is about twice that."""
    colours = part['colours'].copy()
    if kind != gde.LEVEL:
        light = bog.lit(part['normals'], matrix, ambient, lights, BYTE if psp and kind == gde.TIE else 255)
        for slot, tris in part['faces'].items():
            if materials[slot]['flags'] & gde.UNLIT:
                light[tris.reshape(-1)] = 1.0
        colours[:, :3] *= light
    return np.clip(np.rint(colours * BYTE), 0, 255).astype(np.uint8)


def fog(gameplay, psp):
    """The viewer's fog of a level: that for its largest region, as each console draws it. None without one."""
    found = gameplay.fogs()
    if not found:
        return None
    first, scale = found[0], 1.0 if psp else FOG_SCALE
    near = first['near'] * scale
    return dict(colour=tuple(c / 255.0 for c in first['colour']), near=near, far=first['far'] * scale, near_keep=1.0,
                far_keep=0.0 if psp else FOG_FAR_KEEP, reciprocal=not psp and near > 0)


def shells(part, materials, texture):
    """One sky model as the viewer's shells, one per material: the solid ones first, as the games draw them, then from far to
    near, because the viewer draws a sky without depth. ``texture``: slot -> the texture's number or None."""
    far, rows = np.linalg.norm(part['positions'], axis=1), []
    if far.max() < SPECK:
        return []
    for slot, tris in part['faces'].items():
        away = far[tris].mean(axis=1)
        rows.append((materials[slot]['test'] > 1, -away.mean(), slot, tris[np.argsort(-away)]))
    return [dict(positions=part['positions'], uvs=part['uvs'], colours=part['colours'], faces={texture(slot): tris},
                 blend=hooks.blend_mode(materials[slot]))
            for _soft, _away, slot, tris in sorted(rows, key=lambda row: row[:3])]


# -- the loader ----------------------------------------------------------------------------------------------

class _Loader:
    material_textures = staticmethod(material_textures)
    sorts = True   # the viewer orders the see-through triangles, so it keeps their places

    def __init__(self, source, path, out, cancel, zone_filter):
        self.source, self.path, self.out, self.cancel, self.zone_filter = source, path, out, cancel, zone_filter
        self.started, self.level = time.perf_counter(), find_level(source, path)
        self.gameplay = bog.Bog(source._data(self.level['gameplay']))
        self.psp = self.gameplay.version == 58
        self.models, self.materials, self.cache, self.points, self.by_hash = 0, set(), {}, [], {}
        for row in source.index['models']:
            for number in row['hashes']:
                self.by_hash.setdefault(number, []).append(row)
        self.names = {}   # a class is often named as its model's folder
        for row in source.index['models']:
            parts = row['path'].split('/')
            if parts[0] == 'characters' and len(parts) > 2:
                self.names.setdefault(bog.signature(parts[1]), parts[1])

    def zone(self, name):
        return f'{self.path}/{name}'

    def wanted(self, name):
        return not self.zone_filter or name in self.zone_filter or self.zone(name) in self.zone_filter

    def error(self, what, error):
        self.out.put(('error', what, f'{type(error).__name__}: {error}' if isinstance(error, Exception) else error))

    def entry(self, number):
        """The model of a path's hash: this level's copy, else the global files', else any."""
        rows = self.by_hash.get(number, [])
        return next((row for row in rows if any(r[0] == self.level['file'] for r in row['references'])), rows[0] if rows else None)

    def read(self, row):
        """(finest part, header) of a model, with its normals and textures as the Model tab has them."""
        reference = next((r for r in row['references'] if r[0] == self.level['file']), row['references'][0])
        data = self.source._data(reference)
        parts, head = gde.parts(data, row['joints'])
        if not parts:
            raise ValueError('no drawn mesh')
        return parts[0], head

    def namer(self, row):
        def name(slot):
            return dict(path=self.source.material_path(row, slot), name=safe(row['materials'][slot]['name'].rsplit(':', 1)[-1]))
        return name

    def blending(self, info, texture, material):
        """What the viewer blends a material by, for its entry."""
        return dict(hig_effect=hooks.effect(info, texture, material.get('least_alpha', 1.0)))

    def post_materials(self, shape):
        todo = [m for m in shape['materials'] if m['path'] not in self.materials]
        self.materials.update(m['path'] for m in todo)
        found, entries = {}, self.material_textures(self.source, todo, self.cache)
        for material in todo:
            entry = entries[material['index']]
            info, texture = self.source.entries[self.source.resolve(material['path'])[0]]['ps2'], entry.get('_c')
            entry.update(self.blending(info, texture, material))
            if texture is not None:
                entry['_c'] = dict(texture, sampler=dict(address=[WRAP, WRAP]))
            found[material['path']] = entry
        if found:
            self.out.put(('materials', found))
        self.cache.clear()   # each material is posted once

    def post(self, row, light, matrices, zones, actors=None):
        """Post a model with its instances. ``light(part, head, i)``: the colour bytes of instance i; ``zones``: a zone name per
        instance; ``actors``: {instance: its actor record}, for those that are mobys."""
        part, head = self.read(row)
        shape = geometry([part], self.namer(row))
        shape['keep_shape'] = self.sorts
        for slot, material in ((s, m) for s in part['faces'] for m in shape['materials'] if m['path'] == self.source.material_path(row, s)):
            material['least_alpha'] = gde.least_alpha(part, slot)
        shape['instance_colours'] = np.stack([light(part, head, i) for i in range(len(matrices))])
        packed, flips, _all = groups(np.stack(matrices))
        actors, numbers = actors or {}, np.arange(len(packed))
        moby = np.isin(numbers, list(actors))
        def split(chosen):
            return {(bool(flip), ()): _packed(packed[chosen & (flips == flip)]) for flip in np.unique(flips[chosen])}
        static = {}
        for i in numbers[~moby].tolist():
            static.setdefault(zones[i], []).append(i)
        self.out.put(('model', row['path'], shape, False, [(self.zone(z), split(np.isin(numbers, own))) for z, own in static.items()]))
        if moby.any():
            records = [dict(actors[i], zone=self.zone('mobys'), model=row['path'], matrix_rows=packed[i].reshape(4, 4).tolist(),
                            group_key=(bool(flips[i]), ()), drawn=True) for i in numbers[moby].tolist()]
            self.out.put(('actors', self.zone('mobys'), row['path'], split(moby), records))
        self.post_materials(shape)
        self.models += 1

    def terrain(self):
        for reference in self.level['geometry']:
            row = next((r for r in self.source.index['models'] if reference in r['references']), None)
            if row is None or not row['drawn']:
                self.error(self.zone('terrain'), 'the level geometry is not in the index')
                continue
            def light(part, head, _i):
                return vertex_light(part, head['kind'], head['materials'], None, 0, ())
            part, _head = self.read(row)
            self.points.append(part['positions'][::7])
            self.post(row, light, [np.eye(4)], ['terrain'])

    def objects(self, placed):
        """Post every tie, shrub and moby, a model at a time. ``placed``: [(zone, Static or Moby)]. Returns the actors' summary."""
        reasons, lost, drawn, by_model = Counter(), Counter(), 0, {}
        points, directions = self.gameplay.points(), self.gameplay.directions()
        for zone, thing in placed:
            if zone == 'mobys' and not thing.model:
                reasons['the class has no mesh (logic, sounds, triggers)'] += 1
                continue
            row = self.entry(thing.model)
            if row is None:
                if zone == 'mobys':
                    reasons['the disc holds no model of that name'] += 1
                else:
                    lost[zone, f'placed, but the disc holds no model 0x{thing.model:08X}'] += 1
            elif not row['drawn']:
                if zone == 'mobys':
                    reasons['the model has no mesh the reader decodes'] += 1
                else:
                    lost[zone, f'placed, but the mesh of {row["path"]} is not decoded'] += 1
            else:
                by_model.setdefault(row['path'], (row, []))[1].append((zone, thing))
        for (zone, why), count in lost.items():
            self.error(self.zone(zone), f'{count} {why}')
        for row, things in sorted(by_model.values(), key=lambda item: -len(item[1])):
            if self.cancel.is_set():
                return None

            def light(part, head, i):
                zone, thing = things[i]
                if zone != 'mobys':
                    if thing.ambient == bog.UNLIT and not thing.lights:
                        return np.clip(np.rint(part['colours'] * BYTE), 0, 255).astype(np.uint8)
                    ambient, lights = thing.ambient, bog.baked(thing)
                else:
                    ambient, lights = self.gameplay.ambient, bog.near_lights(thing.matrix[3, :3], points, directions)
                return vertex_light(part, head['kind'], head['materials'], thing.matrix, ambient, lights, self.psp)
            actors = {i: dict(name=self.names.get(thing.kind, row['path'].rsplit('/', 1)[-1]), id=f'moby {thing.number}',
                              actor_path=f'class 0x{thing.kind:08X}')
                      for i, (zone, thing) in enumerate(things) if zone == 'mobys'}
            try:
                self.post(row, light, [thing.matrix for _zone, thing in things], [zone for zone, _thing in things], actors)
            except _ERRORS as error:
                self.error(row['path'], error)
                reasons[f'{row["path"]} does not decode: {error}'] += len(actors)
                continue
            drawn += len(actors)
        count = sum(zone == 'mobys' for zone, _thing in placed)
        return dict(placed=count, resolved=drawn, unresolved=count - drawn, skipped_skinned=0, reasons=dict(reasons), duplicates=[])

    def sky(self):
        pictures, numbers, found = [], {}, []

        def texture(row, slot):
            info = self.source.entries[self.source.resolve(self.source.material_path(row, slot))[0]]['ps2']
            if info['texture'] is None:
                return None
            if info['texture'] not in numbers:
                numbers[info['texture']] = len(pictures)
                pictures.append(self.source.picture(info['texture']))
            return numbers[info['texture']]
        for reference in self.level['skies']:
            row = next((r for r in self.source.index['models'] if reference in r['references']), None)
            if row is not None and row['drawn']:
                part, head = self.read(row)
                found += shells(part, head['materials'], lambda slot, row=row: texture(row, slot))
        return dict(textures=pictures, shells=found, repeat=True) if found else None

    def run(self):
        from nwo.levels.scene import core_bounds
        out, sky = self.out, None
        try:
            sky = self.sky()
        except _ERRORS as error:
            self.error('sky', error)
        out.put(('world', dict(background=(0.0, 0.0, 0.0), effects='hig', fog=fog(self.gameplay, self.psp), sky=sky)))
        placed = [(zone, thing) for zone, kind in (('ties', 'tie'), ('shrubs', 'shrub')) if self.wanted(zone)
                  for thing in self.gameplay.statics(kind)]
        if self.wanted('mobys'):
            placed += [('mobys', moby) for moby in self.gameplay.mobys() if moby.placed]
        zones = [name for name in ZONES if self.wanted(name)]
        out.put(('zones', [self.zone(name) for name in zones]))
        for name in zones:
            count = sum(zone == name for zone, _thing in placed)
            actors = name == 'mobys'
            out.put(('zone', dict(zone=self.zone(name), instances=1 if name == 'terrain' else 0 if actors else count,
                                  models=0 if actors else len({t.model for z, t in placed if z == name}) + (name == 'terrain'),
                                  actors=count if actors else 0)))
        if self.wanted('terrain'):
            try:
                self.terrain()
            except _ERRORS as error:
                self.error(self.zone('terrain'), error)
        if placed:   # some levels have next to no ground of their own
            self.points.append(np.array([thing.matrix[3, :3] for _zone, thing in placed]))
        if self.points:   # frame the level while the rest loads
            out.put(('bounds', core_bounds(np.concatenate(self.points))))
        summary = self.objects(placed)
        if self.cancel.is_set():
            return
        out.put(('actor_summary', summary))
        seconds = time.perf_counter() - self.started
        out.put(('done', dict(geometry_seconds=seconds, total_seconds=seconds, translation_cache=None, models=self.models,
                              materials=len(self.materials), actors=summary, actor_seconds=0.0)))


def load_level(source, path, out, cancel, zone_filter=None):
    """Background loader of one level; posts to ``out`` until ``cancel`` is set."""
    try:
        _Loader(source, path, out, cancel, zone_filter).run()
    except _ERRORS as error:
        out.put(('fatal', f'{type(error).__name__}: {error}'))
