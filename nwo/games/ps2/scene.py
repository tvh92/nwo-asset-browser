"""The PS2 levels for the level viewer (nwo.levels.panel): the level list and the background loader.

``load_level`` posts the events the panel's own loader posts: the level's zones (terrain, ties, shrubs, the ``kinds`` of mobys), each model once
with its instances, and its materials; plus ('world', ...): the fog, the sky and the colour behind it; and after ('done', ...),
for a game whose level programs run (``live``), ('effects', ...): what the running level makes, and ('zone_text', ...). A model is the
browser's own entry of the class (``Ps2Source``), so a picked one opens in the Model tab. Terrain has no entry there.

``instance_colours`` of a model's geometry holds a colour per instance and vertex as the game lights it (``world``); the
fourth number of an instance matrix's first row, which no shader reads as part of the matrix, is the instance's number, and
that of its last row says how it sways (``nwo.levels.sway``).
"""
from __future__ import annotations

from array import array
from collections import Counter
import re
import struct
import time

import numpy as np

from nwo.games.ps2 import (ambient, arsenal_effects, attached, effects, emitters, fog_zones, glows, hidden, hooks, kinds, lamps, later, level as level_mod, lights, liquids, live, moby, moby_motion, movers, particles, pools,
                           scenery, spawned, static, trails, world, walkers, weather)
from nwo.games.ps2.mesh import AXES, oriented
from nwo.levels.level_motion import Motion

PREFIX = 'levels/'
EFFECT_ZONES = ('effects', 'particles', 'point_lights', 'mobys_spawned')   # nwo.levels.live_effects.ZONES
METAL = ('chrome', 'glass')   # the names of the metal layers' maps
REACH = 12.0            # units: how far out a model's surface counts when its movement is cut into keys
SPAWNED = '#spawned'   # nwo.levels.live_effects.SPAWNED
LEAN = 0.13            # more than the wind moves a vertex, as a share of the model's size
LIVES = 512            # created objects of a class whose light is told apart
SOLID = 0.75   # the games' alpha test: texels from 0x60 on write depth, the others only blend
WRAP, CLAMP = 1, 3   # a texture's sampler address modes (viewport.GL_ADDRESS)
_ERRORS = (ValueError, IndexError, KeyError, struct.error)


def level_paths(source):
    return [PREFIX + source.level_name(number) for number in sorted(source.index['levels'])
            if not _left_out(source, number)]


def _left_out(source, number):
    """A level the index could not read (a damaged image): it lists no textures."""
    return not source.index['levels'][number]['textures']


def level_number(source, path):
    for number in source.index['levels']:
        if PREFIX + source.level_name(number) == path:
            return number
    raise ValueError(f'{path} is not a level of this disc')


# -- geometry --------------------------------------------------------------------------------------------

def geometry(parts, namer):
    """The level viewer's geometry dict (levels.scene.model_geometry) of packet lists, with every vertex kept in order."""
    positions, normals, uvs = (np.concatenate([p[k] for p in parts]) for k in ('positions', 'normals', 'uvs'))
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.where(length > 1e-9, normals / np.maximum(length, 1e-12), [[0.0, 1.0, 0.0]])
    by_material, table, base = {}, {}, 0
    for part in parts:
        for slot, tris in part['faces'].items():
            tris = oriented(tris, part['positions'], part['normals'])
            if len(tris):
                info = namer(slot)
                table.setdefault(info['path'], dict(info, index=len(table)))
                by_material.setdefault(info['path'], []).append(tris + base)
        base += len(part['positions'])
    if not by_material:
        raise ValueError('no drawn triangles')
    batches, indices, first = [], [], 0
    for path, rows in by_material.items():
        tris = np.concatenate(rows)
        batches.append((table[path]['index'], first, len(tris), True))
        indices.append(tris)
        first += len(tris)
    low, high = positions.min(axis=0), positions.max(axis=0)
    return dict(positions=_packed(positions), normals=_packed(normals), uvs=_packed(uvs), raw_vectors=array('f'),
                static_vector_eligible=False, indices=_packed(np.concatenate(indices), 'I', np.uint32), batches=batches,
                materials=list(table.values()), radius=float(np.sqrt((positions ** 2).sum(axis=1).max())), triangles=first,
                source_sha256='', skinned=False, bind_usable=True, bounds=(low.tolist(), high.tolist()))


def _packed(values, code='f', dtype=np.float32):
    out = array(code)
    out.frombytes(np.ascontiguousarray(values, dtype).tobytes())
    return out


def groups(rows):
    """{(mirrored, no material changes): packed rows} of (n, 16) instance matrices, numbered in their unused fourth slot."""
    from nwo.levels.scene import mirrored_array
    rows = np.array(rows, np.float32).reshape(-1, 16)
    rows[:, 3] = np.arange(len(rows))
    flips = mirrored_array(rows)
    return rows, flips, {(bool(flip), ()): _packed(rows[flips == flip]) for flip in np.unique(flips)}


def moby_look(asset, game, **choice):
    """(``moby_motion.Pose``, notes) of the parts a moby is drawn with: its body, else its bangles, and its metal layer. A
    body's bangles are off: the games start a moby with none of their bits set. ``choice``: what ``moby_motion.pose`` picks
    the sequence by. A bind pose has its arms spread, which no placed character shows, so only a class without a sequence is
    left in it."""
    parts, _notes = moby.parts(asset.blob, game, asset.packets)
    chosen = [p for p in parts if p['role'] == 'body'] or [p for p in parts if p['role'] == 'bangle']
    chosen += [p for p in parts if p['role'] == 'metal']
    if not chosen:
        raise ValueError('the class has no mesh')
    try:
        choice['turns'] = [(moby.listed_joint(asset.blob, index), *turn) for index, *turn in choice.get('turns', ())]
        return moby_motion.pose(chosen, asset.blob, game, **choice), []
    except _ERRORS as error:
        return moby_motion.Pose(chosen), [f'shown in its bind pose: {error}']


def unit_normals(parts):
    """(V, 3) unit normals of parts in the games' axes, as ``world.lit_moby`` takes them."""
    normals = np.concatenate([p['normals'] for p in parts])[:, np.argsort(AXES)]
    return normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)


def metal_mask(parts):
    """(V,): which vertices of parts belong to a metal layer."""
    return np.concatenate([np.full(len(p['positions']), p['role'] == 'metal') for p in parts])


# The colours that classes' code gives what glows, the middle of each pulse: shared/enemies/sentrybot.c, l14/mobys/mine.c.
GLOWS = {44: (50, 180, 20), 1382: (50, 180, 20), 643: (0xCF, 0x30, 0x30)}


def glowing(parts, number=None):
    """What ``world.lit_moby`` takes for ``glow``, or None."""
    found = [p['glow'] for p in parts if 'glow' in p]
    if not found:
        return None
    return np.concatenate([p['glow'][0] if 'glow' in p else np.zeros(len(p['positions']), bool) for p in parts]), GLOWS.get(number, found[0][1])


def moving(look, instances, group=None, tracks=None, acts=None):
    """The geometry entries that make every instance of a model play its ``Pose``'s clip, from its start as the games do, and those
    of ``tracks`` {instance: (matrices, keys a second, the first key)} move. ``group``: a ``spawned.Group`` that says how fast and
    from when each plays it. ``acts``: {instance: the ``walkers.Playing`` that says what else it plays}."""
    if look.clip is None:
        motion = Motion({**{k: np.concatenate([p[k] for p in look.parts]) for k in ('positions', 'normals')}, 'joints': None}, instances)
    else:
        part = {k: np.concatenate([p[k] for p in look.bind]) for k in ('positions', 'normals', 'joints', 'weights')}
        motion = Motion(part, instances, look.clip.shape[1])
        motion.clip('clip', look.clip, look.rate)
        for i in range(instances):
            motion.play(i, 'clip')
            if group is not None:
                motion.play(i, 'clip', 0.0 if group.starts is None else -group.starts[i] % 1.0)
                motion.speed(i, group.paces[i] * (1.0 if group.lasts is None else len(look.clip) / look.rate / group.lasts))
    for i, track in (tracks or {}).items():
        motion.track(i, *track)
    for i, act in (acts or {}).items():
        act.act(motion, i, look)
    low, high = motion.bounds()
    return dict(motion=motion.packed(), bounds=(low.tolist(), high.tolist()),
                radius=float(np.linalg.norm(np.maximum(np.abs(low), np.abs(high)))))


def wrapped(texture, clamp):
    """A texture that keeps from repeating along the axes that ``clamp`` (S, T) says. The video card holds one copy of each path."""
    return dict(texture, path=texture['path'] + ''.join(f'#{axis}' for axis, kept in zip('st', clamp) if kept),
                sampler=dict(address=[CLAMP if kept else WRAP for kept in clamp]))


def layered(part, namer, slides):
    """(the geometry of a tie whose packets add a ``static.Layer``, {material path: (its slot, the layer)}). Triangles with
    a layer get a material of their own: the first pass's path, then what the layer adds. ``slides``: the matrices that move."""
    faces, found = {}, {}
    for (slot, layer), tris in part['layered']['faces'].items():
        if layer:
            layer = layer._replace(slide=layer.slide if layer.slide in slides else 0,
                                   own_slide=layer.own_slide if layer.own_slide in slides else 0)
            if layer.slot is None and not layer.own_slide:
                layer = None   # a matrix nothing moves
        faces.setdefault((slot, layer), []).extend(tris)

    def named(key):
        slot, layer = key
        info = namer(slot)
        if layer is None:
            return info
        second = '' if layer.slot is None else namer(layer.slot)['path'].removeprefix('materials/')
        path = f'{info["path"]}#{second}:' + ':'.join(map(str, (*layer.colour, *layer[1:2], *layer[3:])))
        found[path] = slot, layer
        return dict(path=path, name=info['name'] + '_second')
    shape = geometry([dict(part, faces=faces)], named)
    if any(layer.slot is not None for _slot, layer in found.values()):
        shape['raw_vectors'], shape['static_vector_eligible'] = _packed(part['layered']['vectors']), True   # to the shader
    return shape, found


# -- the loader ------------------------------------------------------------------------------------------

class _Loader:
    def __init__(self, source, number, path, out, cancel, zone_filter):
        self.source, self.number, self.path, self.out, self.cancel = source, number, path, out, cancel
        self.zone_filter, self.started = zone_filter, time.perf_counter()
        self.world = world.World(source.level(number))
        self.game, self.sets = source.game, self.world.sets
        self.slides = scenery.slides(self.world.gameplay, self.game, number)
        self.swaying = set()   # paths of the models the wind moves, shared with the viewer's world
        self.models, self.materials, self.cache, self.points = 0, set(), {}, []
        self.wraps = {}     # {material path: (S, T)}: what the first class with it says
        self.seas = None    # what ``open_seas`` found
        self.basins = None  # and ``pools``
        self.vats = None    # and ``vats``
        self.weathers = None    # and ``weather``
        self.bands = None       # and ``trails.bands``
        self.beams = None       # and ``arsenal_effects.point_lights``
        self.liquid, self.rain = 0, False   # triangles of the computed liquids; whether it rains
        self.moved = None   # what ``movements`` found
        self.hidden = None  # and ``waiting``
        self.turns = None   # and ``turned``
        self.own_objects, self.own_classes = 0, set()   # the created objects that ``spawned`` places
        self.entries = {}   # (kind, class table row) -> (model entry, the reference of this level's copy)
        self.by_number = {}
        for row in source.index['models']:
            if row['kind'] == 'moby':
                self.by_number.setdefault(row['number'], (row, None))
            for reference in row['references']:
                if reference[0] == 'level' and reference[1] == number:
                    self.entries[reference[2], reference[3]] = row, reference

    def zone(self, name):
        return f'{self.path}/{name}'

    def wanted(self, name):
        return not self.zone_filter or name in self.zone_filter or self.zone(name) in self.zone_filter

    def error(self, what, error):
        self.out.put(('error', what, f'{type(error).__name__}: {error}' if isinstance(error, Exception) else error))

    def rows(self, kind):
        """{class number: (model entry, reference)} of a kind's classes in this level."""
        found = {}
        for at, (number, start, _word, _slots) in enumerate(self.source.level(self.number).classes(kind)):
            if start > 0 and (kind, at) in self.entries:
                found[number] = self.entries[kind, at]
        return found

    def apart(self, shape, clamped=None, layers=None):
        """(clamped, layers) as ``post_materials`` takes them, after a geometry's materials that repeat their texture otherwise than an
        earlier class with the same one got a path of their own. Before the geometry is posted."""
        clamped, layers = dict(clamped or {}), dict(layers or {})
        for material in shape['materials']:
            path = material['path']
            wrap = tuple(clamped.get(path, (False, False)))
            if self.wraps.setdefault(path, wrap) != wrap and path.rsplit('/', 1)[-1] not in METAL:
                own = f'{path}{"" if "#" in path else "#"}:clamp{wrap[0]:d}{wrap[1]:d}'
                material['path'], clamped[own] = own, wrap
                if path in layers:
                    layers[own] = layers[path]
        return clamped, layers

    def post_materials(self, shape, clamped=None, layers=None):
        """The material entries of a geometry that were not posted yet. ``clamped``: {material path: (S, T)}; ``layers``:
        {material path: (the ``static.Layer``, the second texture's path, its (S, T) or None)}."""
        todo = [m for m in shape['materials'] if m['path'] not in self.materials]
        if not todo:
            return
        self.materials.update(m['path'] for m in todo)
        plain = {m['path']: m['path'].split('#')[0] for m in todo}   # without its layer
        entries = hooks.material_textures(self.source, [dict(m, path=plain[m['path']]) for m in todo], self.cache)
        found = {}
        for material in todo:
            entry, info = entries[material['index']], hooks._material(self.source, plain[material['path']])
            texture = entry.get('_c')
            soft = False
            if texture is not None:
                if not info['opaque']:
                    soft = bool((np.frombuffer(texture['pixels'], np.uint8)[3::4] < SOLID * 255).any())
                entry['_c'] = wrapped(texture, (clamped or {}).get(material['path'], (False, False)))
            entry['vertex_lit'] = flags = dict(opaque=bool(info['opaque']), soft=soft)
            layer, second, wrap = (layers or {}).get(material['path'], (None, None, None))
            if layer and layer.own_slide:
                flags['slide'] = scenery.slide(self.slides[layer.own_slide])
            if second:
                entry['_second'] = wrapped(hooks._cached(self.source, self.cache, second), wrap or (False, False))
                flags['second'] = dict(kind=layer.kind, colour=[c / 128.0 for c in layer.colour], keep=layer.keep,
                                       amount=layer.amount, masked=layer.masked,
                                       slide=scenery.slide(self.slides[layer.slide]) if layer.slide else None)
            if material['path'].rsplit('/', 1)[-1] in METAL:   # over the body, by the camera: no other lighting has it
                entry['vertex_lit'] = dict(opaque=False, soft=True, metal=True)
                entry['_c'] = wrapped(texture, (True, True)) if texture else None
                entry.update(shadow_only=True, no_shadow_cast=True)
            found[material['path']] = entry
        self.out.put(('materials', found))
        self.cache.clear()   # each material is posted once

    def terrain(self, name, block):
        part, notes = world.terrain(block, self.sets, self.game)
        for note in notes:
            self.error(self.zone(name), note) if part is None else self.out.put(('note', name, note))
        if part is None:
            return self.out.put(('zone', dict(zone=self.zone(name), instances=0, models=0, actors=0)))
        namer = hooks._namer(self.source, {slot: self.source.level_texture(self.number, 'terrain', slot) for slot in part['faces']})
        shape = geometry([part], namer)
        shape['instance_colours'] = part['colours'][None]
        path = f'terrain/{self.source.level_name(self.number)}/{name}'
        self.points.append(part['positions'][::7])
        self.out.put(('zone', dict(zone=self.zone(name), instances=1, models=1, actors=0)))
        clamped, _layers = self.apart(shape, {namer(slot)['path']: wrap for slot, wrap in part['clamps'].items()})
        self.out.put(('model', path, shape, False, [(self.zone(name), groups(np.eye(4)[None])[2])]))
        self.post_materials(shape, clamped)
        self.models += 1

    def statics(self, kind, name):
        placed, rows = getattr(self.world, name)(), self.rows(kind)
        self.out.put(('zone', dict(zone=self.zone(name), instances=len(placed.numbers), models=len(np.unique(placed.numbers)),
                                   actors=0)))
        for number, count in Counter(placed.numbers.tolist()).most_common():
            if self.cancel.is_set():
                return
            row, reference = rows.get(number, (None, None))
            if row is None:
                self.error(f'{kind} {number}', f'{count} placed, but the level holds no such class')
                continue
            try:
                asset = self.source.asset(row['key'], reference)
                parts, _notes, opaque = getattr(static, kind)(asset.blob, self.game)
                namer, part, layers = hooks._namer(self.source, asset.textures, opaque), parts[0], {}
                own = np.flatnonzero(placed.numbers == number)
                if part['layered']:
                    shape, layers = layered(part, namer, self.slides)
                else:
                    shape = geometry(parts, namer)
                if part['light'] is None:
                    shape['instance_colours'] = np.full((len(own), len(part['positions']), 4), 0x80, np.uint8)
                else:
                    shape['instance_colours'] = np.stack([world.lit_static(
                        part['light'], placed.columns[i], int(placed.select[i]), placed.colours[i], self.sets) for i in own])
                shape['light_centre'] = (*static.centre(kind, asset.blob, self.game), 1.0) if self.game == 'rac1' else None
                matrices, mode = world.rows(placed.columns[own]), scenery.sway_mode(kind, asset.blob, self.game)
                if mode:
                    matrices[:, 15] = scenery.sway_codes(kind, self.game, mode, own.tolist())
                    self.swaying.add(row['path'])
                    low, high = (np.array(corner) for corner in shape['bounds'])
                    room = LEAN * shape['radius']   # its lowest point may lie below its origin, so not its height
                    shape.update(radius=shape['radius'] + room, bounds=((low - room).tolist(), (high + room).tolist()))
                instances, turning = groups(matrices), self.turned()[name]
                if tracks := {at: turning[i].track(instances[0][at], shape['radius'] * float(np.linalg.norm(placed.columns[i][0, :3])))
                              for at, i in enumerate(own.tolist()) if i in turning}:
                    shape.update(moving(moby_motion.Pose(parts), len(own), tracks=tracks))
            except _ERRORS as error:
                self.error(row['path'], error)
                continue
            self.points.append(instances[0][:, 12:15])
            clamped = {namer(slot)['path']: wrap for slot, wrap in part['clamps'].items()}
            clamped.update({path: part['clamps'].get(slot, (False, False)) for path, (slot, _layer) in layers.items()})
            clamped, layers = self.apart(shape, clamped, {path: (layer, asset.textures.get(layer.slot), part['clamps'].get(layer.slot))
                                                          for path, (_slot, layer) in layers.items()})
            self.out.put(('model', row['path'], shape, False, [(self.zone(name), instances[2])]))
            self.post_materials(shape, clamped, layers)
            self.models += 1

    def moby_zones(self, placed):
        """Per moby its zone's name, by its class's kind; the later games tie some to a mission. What the game hides at the start
        goes in one zone, whatever its kind."""
        known, numbers = kinds.load(self.game), placed.numbers.tolist()
        missions = [-1] * len(numbers) if placed.missions is None else placed.missions.tolist()
        zones = [kinds.zone(known.get(number, kinds.MOBYS), mission) for number, mission in zip(numbers, missions)]
        for i in self.waiting():
            zones[i] = kinds.HIDDEN
        return zones

    def choice(self, number, codes):
        """What ``moby_motion.pose`` picks a class's sequence by. Ratchet's own sequences lie outside his class."""
        level, hero = self.source.level(self.number), None
        if number == 0:
            hero = next(((level.block(at), 0, slot) for slot, at in level.hero_sequences()), None)
        return dict(number=number, code=codes is None or number in codes, sequence=hero, idle=later.starts(level).idles.get(number),
                    turns=ambient.TURNS.get(number, ()) if ambient.supported(level) else ())

    def mobys(self, placed, names):
        rows, reasons, drawn, codes = self.rows('moby'), Counter(), 0, None
        try:
            codes = moby_motion.updates(self.source.level(self.number).section('overlay'))
        except _ERRORS as error:
            self.out.put(('note', 'mobys', f'no class table, so every first sequence is assumed: {error}'))
        shown = np.array([self.wanted(name) for name in names], bool)
        if live.supported(self.game) and self.effect_zones():     # ``spawned`` draws these where they fly
            shown &= ~np.isin(placed.numbers, list(spawned.replaced(self.source.level(self.number))))
        movements = self.ambient(placed, shown)
        for number, count in Counter(placed.numbers[shown].tolist()).most_common():
            if self.cancel.is_set():
                return None
            row, reference = rows.get(number) or self.by_number.get(number, (None, None))
            if row is None:
                reasons['the disc holds no data for the class'] += count
                continue
            if not row['drawn']:
                reasons['the class has no mesh (logic, sounds, triggers)'] += count
                continue
            try:
                asset = self.source.asset(row['key'], reference)
                own, does = np.flatnonzero(shown & (placed.numbers == number)), self.movements()[0]
                look, notes = moby_look(asset, self.game, **self.choice(number, codes), others=walkers.slots(does, own.tolist()))
                shape = geometry(look.parts, hooks._namer(self.source, asset.textures))
                shape['metal_sphere'], normals, metal = look.sphere, unit_normals(look.parts), metal_mask(look.parts)
                glow = glowing(look.parts, number if self.game == 'rac1' else None)
                shape['instance_colours'] = np.stack([world.lit_moby(normals, placed.columns[i], int(placed.select[i]),
                                                                     placed.colours[i], self.sets, metal, glow) for i in own])
                shape['light_centre'] = (*look.sphere[:3], 2.0) if look.sphere else None
                matrices, flips, _all = groups(world.rows(placed.columns[own]))
                reach = min(max(float(np.linalg.norm(p['positions'], axis=1).max()) for p in look.parts), REACH)
                tracks = {at: movements[i].track(matrices[at], reach * float(np.linalg.norm(placed.columns[i][0, :3])))
                          for at, i in enumerate(own.tolist()) if i in movements}
                if look.clip is not None or tracks:
                    shape.update(moving(look, len(own), tracks=tracks, acts=walkers.acts(does, own.tolist())))
            except _ERRORS as error:
                reasons[f'{row["path"]} does not decode: {error}'] += count
                continue
            for note in notes:
                self.out.put(('note', row['path'], note))
            self.points.append(matrices[:, 12:15])
            self.apart(shape)
            self.out.put(('model', row['path'], shape, False, []))
            name = self.source.names.get(('moby', number), '')
            by_zone = {}
            for at, i in enumerate(own.tolist()):
                by_zone.setdefault(names[i], []).append((at, i))
            for zone, members in by_zone.items():
                actors = [dict(zone=self.zone(zone), name=name, actor_path=f'class {number}{look.note()}', id=f'moby {i}', model=row['path'],
                               matrix_rows=matrices[at].reshape(4, 4).tolist(), group_key=(bool(flips[at]), ()), drawn=True)
                          for at, i in members]
                ats = np.array([at for at, _i in members])
                packed = {(bool(flip), ()): _packed(matrices[ats[flips[ats] == flip]]) for flip in np.unique(flips[ats])}
                self.out.put(('actors', self.zone(zone), row['path'], packed, actors))
            drawn += len(own)
            self.post_materials(shape)
            self.models += 1
        return dict(placed=int(shown.sum()), resolved=drawn, unresolved=int(shown.sum()) - drawn, skipped_skinned=0,
                    reasons=dict(reasons), duplicates=[])

    def waiting(self):
        """The rows of the placed objects that the game hides until something happens."""
        if self.hidden is None:
            level = self.source.level(self.number)
            if self.game in later.GAMES:
                self.hidden = later.starts(level).hidden
            else:
                self.hidden = hidden.placed(ambient.Room(level)) if ambient.supported(level) else frozenset()
        return self.hidden

    def turned(self):
        """{'ties' or 'shrubs': {its row: how it moves}}: what ``movers`` has of the level's scenery."""
        if self.turns is None:
            try:
                self.turns = movers.made(self.source.level(self.number))
            except _ERRORS as error:
                self.turns = dict(ties={}, shrubs={})
                self.error('moving scenery', error)
        return self.turns

    def movements(self):
        """What the placed objects do by themselves: ``ambient.movements`` of the level, worked out once."""
        if self.moved is None:
            self.moved = ambient.movements(self.source.level(self.number))
        return self.moved

    def flying(self, level):
        """Where the ships that trail something are at any time, for ``particles.made`` and ``spawned.made``."""
        classes = {*particles.FLYING.get(level.number, {}), *(spawned.Hoops.COLOURS if level.number == 3 else (625,) if level.number == 5 else ())}
        return ambient.where(level, classes, self.movements()[0])

    def ambient(self, placed, shown):
        """Put the objects where the level's start does, take out those it hides, and {row: how it moves} of the others."""
        found, notes = self.movements()
        moves, hides = {}, 0
        for i, what in found.items():
            if getattr(what, 'hidden', False):
                hides += bool(shown[i])
                shown[i] = False
            else:
                placed.columns[i] = what.columns()
                if isinstance(what, ambient.Moves):
                    moves[i] = what
        for note in notes:
            self.out.put(('note', 'mobys', note))
        if hides:
            self.out.put(('note', 'mobys', f'{hides} objects are left out: the game never draws their models'))
        return moves

    # -- what the level makes while it runs ------------------------------------------------------------------

    def effect_zones(self):
        """Of a game whose programs are not run: the zone of what is computed, where the level has any."""
        if live.supported(self.game):
            return [name for name in EFFECT_ZONES if self.wanted(name)]
        there = dict(effects=self.open_seas()[0] or self.liquids()[0] or self.pools()[0] or self.trailing()[0], particles=self.falling(), point_lights=self.shining())
        return [name for name, found in there.items() if found and self.wanted(name)]

    def open_seas(self):
        if self.seas is None:
            try:
                self.seas = liquids.open_seas(self.world.level)
            except _ERRORS as error:
                self.seas = [], {}
                self.error('effects', error)
        return self.seas

    def liquids(self):
        """([the level's ``effects.Vats``, if it has some], their pictures)."""
        if self.vats is None:
            try:
                settings, pictures = liquids.vats(self.world.level)
                self.vats = [effects.Vats(settings)] if settings else [], pictures
            except _ERRORS as error:
                self.vats = [], {}
                self.error('effects', error)
        return self.vats

    def pools(self):
        """([Up Your Arsenal's ``pools.Sea``, ``pools.RollingSea`` and ``pools.Pools`` of the level], their pictures)."""
        if self.basins is None:
            try:
                self.basins = pools.made(self.world.level)
            except _ERRORS as error:
                self.basins = [], {}
                self.error('effects', error)
        return self.basins

    def torsos(self):
        """Post the parts of characters that a level's code makes, whose program is not run."""
        try:
            self.show_groups([group for group in emitters.torsos(self.world.level) + attached.made(self.world.level) if self.wanted(group.zone)])
        except _ERRORS as error:
            self.error('effects', error)

    def falling(self):
        """The rain or snow of a level whose program is not run, the halos of its lamps and what its objects give off."""
        if self.weathers is None:
            try:
                self.weathers = weather.made(self.world.level) + lamps.made(self.world.level) + emitters.made(self.world.level, *self.liquids()[0]) + arsenal_effects.made(self.world.level) + trails.halos(self.world.level)
            except _ERRORS as error:
                self.weathers = []
                self.error('effects', error)
        return self.weathers

    def trailing(self):
        """([the bands behind the level's ships], their pictures)."""
        if self.bands is None:
            try:
                self.bands = trails.bands(self.world.level)
            except _ERRORS as error:
                self.bands = [], {}
                self.error('effects', error)
        return self.bands

    def shining(self):
        """The point lights of a level whose program is not run."""
        if self.beams is None:
            try:
                self.beams = arsenal_effects.point_lights(self.world.level)
            except _ERRORS as error:
                self.beams = []
                self.error('effects', error)
        return self.beams

    def show_seas(self, zones):
        """Post the sea, the liquids and the weather of a level whose program is not run."""
        settings, pictures = self.open_seas()
        vats, more = self.liquids() if 'effects' in zones else ([], {})
        made = [effects.OpenSea(own) for own in settings if 'effects' in zones]
        basins, filled = self.pools() if 'effects' in zones else ([], {})
        bands, shown = self.trailing() if 'effects' in zones else ([], {})
        beams = self.shining() if 'point_lights' in zones else []
        for sea in made:
            sea.first = True      # the game draws it before its mobys, in one level before the shrubs too
        if made or vats or basins or bands:
            self.out.put(('zone_text', self.zone('effects'), ', '.join(['the sea'] * (bool(made) or any(isinstance(one, (pools.Sea, pools.RollingSea)) for one in basins)) + ['liquids'] * (bool(vats) or any(isinstance(one, pools.Pools) for one in basins)) + ["the ships' trails"] * bool(bands))))
        falling = self.falling() if 'particles' in zones else []
        for one in falling:
            one.sea = next((sea for sea in made if sea.s['haze']), None)      # the swamp, on which drops make rings
        if falling:
            names = ['lamps' if isinstance(one, (lamps.Lamps, lamps.Sweepers)) else 'what objects give off' if isinstance(one, (particles.Particles, trails.Halos)) else
                     'rain' if type(one) is weather.Rain else 'snow' for one in falling]
            self.out.put(('zone_text', self.zone('particles'), ', '.join(dict.fromkeys(names))))
        if beams:
            self.out.put(('zone_text', self.zone('point_lights'), f'{len(beams[0].sources)}'))
        self.show_made(made + basins + vats + bands + falling + beams, {**pictures, **more, **filled, **shown})

    def own_effects(self):
        """Post the effects that need no running level; True when their settings could be read from the disc."""
        level = self.world.level
        if not liquids.supported(level):
            return False
        try:
            settings, pictures = liquids.settings(level, self.world.sets[0, 1])
            ships, waits = self.flying(level), self.waiting()
            there = lambda i: i not in waits
            rows = {number: [i for i, o in enumerate(liquids.objects(level.gameplay())) if o['number'] == number] for number in ships}
            away = {number: ships.pop(number) for number, own in rows.items() if all(i in waits for i in own)}
            made = [*effects.made(settings, level), *particles.made(level, ships, there), *lights.made(level)]
            more, shown, notes = glows.made(level, there)
            reader = glows.Reader(level, liquids.Pictures(level))
            reader.only = there
            groups, also = spawned.made(level, reader, ships)
            if waits and self.wanted(kinds.HIDDEN):
                self.with_hidden(level, made, more, groups, shown, away)
            known = kinds.load(self.game)
            for thing in [*made, *more, *groups]:
                thing.belongs = known
        except _ERRORS as error:
            self.error('effects', error)
            return False
        for note in notes + also:
            self.out.put(('note', 'effects', note))
        self.show_groups(groups)
        self.show_made(made + more, {**pictures, **shown})
        return True

    def with_hidden(self, level, made, more, groups, shown, away):
        """Add what the objects that are hidden at first give off, draw and hold; it shows with their zone. ``away``: as ``flying`` has
        it, the ships that are all hidden."""
        reader = glows.Reader(level, liquids.Pictures(level))
        reader.only = self.waiting().__contains__
        held = [*spawned.teleporters(reader)]
        off = particles.made(level, away or None, reader.only)     # what else flies is there already
        drawn = [part for some in glows.balls(reader).values() for part in some]
        for thing in [*held, *off, *([glows.Glows(drawn)] if drawn else [])]:
            thing.zone = kinds.HIDDEN
            (groups if thing in held else made if thing in off else more).append(thing)
        shown.update(reader.picture.named)

    def show_made(self, made, pictures):
        from nwo.games.ps2 import runtime
        self.liquid = sum(len(m.frame((0, 0, 1000), (1, 0, 0))['positions']) // 3 for m in made)
        self.rain = any(isinstance(m, effects.Rain) for m in made)
        if any(getattr(m, 'weather', False) for m in made):
            self.out.put(('effects', ('particle_textures', runtime.particle_pictures(self.world.level))))
        self.out.put(('effects', ('made', made, pictures)))

    def effects(self, recorder, own):
        """Pass a recording on to the viewer, with the objects of its loop once it is complete. ``own``: the effects it leaves out
        are there already."""
        text = lambda name, words: self.out.put(('zone_text', self.zone(name), words))
        for message in recorder.messages(self.cancel):
            if self.cancel.is_set():
                return
            if message[0] == 'failed':
                self.error('effects', message[1])
                for name in EFFECT_ZONES:
                    text(name, 'the level does not run')
                return
            if message[0] == 'frame':
                for name in EFFECT_ZONES:
                    text(name, f'recording {message[3]:.0%}')
            if message[0] == 'own':
                if not own:
                    self.show_made(effects.made(message[1], self.world.level), message[2])
                continue
            self.out.put(('effects', message))
            if message[0] != 'done':
                continue
            _done, frames, notes, _textures = message
            for note in notes:
                self.out.put(('note', 'effects', note))
            drawn = self.spawned(frames) + self.own_objects
            most = lambda count: max(map(count, frames), default=0)
            text('effects', f"{most(lambda f: len(f['positions']) // 3) + self.liquid:,} triangles")
            text('particles', f"up to {most(lambda f: 0 if f['particles'] is None else len(f['particles']['kind'])):,}{', and rain' * self.rain}")
            text('point_lights', f"up to {most(lambda f: len(f['lights']))}")
            text('mobys_spawned', f'up to {drawn:,} drawn')

    def show_groups(self, groups):
        """Post the models of the objects a level makes that ``spawned`` places and moves."""
        for k, group in enumerate(groups):
            matrices = np.array(group.at(0.0, np.zeros(3))[0])
            matrices[~matrices[:, :3].any(axis=(1, 2)), :3] = np.eye(3)      # one not there yet is lit as if unturned
            self.own_objects += len(matrices)
            self.own_classes.add(group.number)
            items = [dict(slot=n, number=group.number, columns=spawned.whole(matrix), alpha=0x80, adds=False, colour=colour, select=select)
                     for n, (matrix, colour, select) in enumerate(zip(matrices, group.colours, group.selects))]
            self.spawned([dict(objects=items)], f'{k}', group if group.moves or group.owners or getattr(group, 'zone', None) else None)

    def spawned(self, frames, tag='', group=None):
        """Post the models of the objects a recording's frames hold; the most drawn at once. ``group``: what says where they are at
        any time."""
        rows, lives, counts = self.rows('moby'), {}, np.zeros(max(1, len(frames)), int)
        for at, frame in enumerate(frames):
            for item in frame['objects']:
                if group is None and not tag and item['number'] in self.own_classes:
                    continue            # ``spawned`` moves these
                lives.setdefault(item['number'], {}).setdefault(item['slot'], []).append((at, item))
        for number, slots in lives.items():
            row, reference = rows.get(number) or self.by_number.get(number, (None, None))
            if row is None or not row['drawn']:
                self.out.put(('note', 'effects', f'the level creates objects of class {number}, which has no mesh here'))
                continue
            try:
                asset = self.source.asset(row['key'], reference)
                paces = getattr(group, 'paces', None)
                look, _notes = moby_look(asset, self.game, number=number, moving=paces is not None, idle=getattr(group, 'slot', None))
                shape, normals = geometry(look.parts, hooks._namer(self.source, asset.textures)), unit_normals(look.parts)
                shape['metal_sphere'], metal, glow = look.sphere, metal_mask(look.parts), glowing(look.parts)
                shape['light_centre'] = (*look.sphere[:3], 2.0) if look.sphere else None
                colours, placed = [], [[] for _ in frames]
                for life, items in enumerate(list(slots.values())):
                    columns = (np.array([item['columns'] for _at, item in items]) if 'columns' in items[0][1] else
                               world.euler_columns(*(np.array([item[k] for _at, item in items], np.float64)
                                                     for k in ('position', 'rotation', 'scale'))))
                    if life < LIVES:
                        first = items[0][1]
                        colours.append(world.lit_moby(normals, columns[0], world.moby_select(first['select']), first['colour'], self.sets, metal,
                                                     glow))
                    matrices = world.rows(columns)
                    matrices[:, 3] = life % LIVES
                    matrices[:, 7] = [min(item['alpha'], 0x80) / 0x80 for _at, item in items]
                    matrices[:, 11] = [item['adds'] for _at, item in items]
                    for (at, _item), matrix in zip(items, matrices):
                        placed[at].append(matrix)
                shape['instance_colours'] = np.stack(colours)
                if paces is not None and look.clip is not None:
                    shape.update(moving(look, len(paces), group))
            except _ERRORS as error:
                self.error(row['path'], error)
                continue
            path = row['path'] + tag + SPAWNED
            self.apart(shape)
            self.out.put(('model', path, shape, False, []))
            self.post_materials(shape)
            self.out.put(('effects', ('objects', path, [np.array(p, np.float32).reshape(-1, 16) for p in placed], group)))
            counts += [len(p) for p in placed]
        return int(counts.max())

    def run(self):
        zones = self.effect_zones()
        recorder = live.Recorder(self.source, self.number) if zones and live.supported(self.game) else None
        try:
            self.level(zones)
            if recorder is not None and not self.cancel.is_set():
                self.effects(recorder, self.own_effects())
            elif not self.cancel.is_set():
                if zones:
                    self.show_seas(zones)
                self.torsos()
        finally:
            if recorder is not None:
                recorder.close()

    def level(self, effect_zones):
        from nwo.levels.scene import core_bounds
        out, blocks, placed = self.out, self.world.terrain_blocks(), self.world.mobys()
        names = self.moby_zones(placed)
        every = [name for name, _block in blocks] + ['ties', 'shrubs'] + sorted(set(names) | {'mobys'})
        view = dict(self.world.settings, sky=None,
                    sway=dict(rate=scenery.frame_rate(self.source.disc.identity.serial), models=self.swaying))
        try:
            view['sky'] = self.world.sky()
        except _ERRORS as error:
            self.error('sky', error)
        try:
            view['fog_zones'] = fog_zones.zones(self.world.level, self.world.gameplay, view['fog'])
        except (*_ERRORS, np.linalg.LinAlgError) as error:
            self.error('fog zones', error)
        out.put(('world', view))
        listed = [name for name in every if self.wanted(name)]
        out.put(('zones', [self.zone(name) for name in listed + effect_zones],
                 [self.zone(name) for name in listed if kinds.starts_off(name) and not self.zone_filter]))
        for name, block in blocks:
            if self.wanted(name) and not self.cancel.is_set():
                try:
                    self.terrain(name, block)
                except _ERRORS as error:
                    self.error(self.zone(name), error)
        if self.points:   # frame the terrain while the rest loads
            out.put(('bounds', core_bounds(np.concatenate(self.points))))
        for zone, count in Counter(names).items():
            if self.wanted(zone):
                out.put(('zone', dict(zone=self.zone(zone), instances=0, models=0, actors=count)))
        for kind, name in (('tie', 'ties'), ('shrub', 'shrubs')):
            if self.wanted(name) and not self.cancel.is_set():
                self.statics(kind, name)
        summary = self.mobys(placed, names)
        if self.cancel.is_set():
            return
        out.put(('actor_summary', summary))
        if self.points and not blocks:
            out.put(('bounds', core_bounds(np.concatenate(self.points))))
        seconds = time.perf_counter() - self.started
        out.put(('done', dict(geometry_seconds=seconds, total_seconds=seconds, translation_cache=None, models=self.models,
                              materials=len(self.materials), actors=summary, actor_seconds=0.0)))


def load_level(source, path, out, cancel, zone_filter=None):
    """Background loader of one level; posts to ``out`` until ``cancel`` is set."""
    try:
        loader = _Loader(source, level_number(source, re.sub(r'\\', '/', path)), path, out, cancel, zone_filter)
        loader.run()
    except _ERRORS as error:
        out.put(('fatal', f'{type(error).__name__}: {error}'))


__all__ = ['level_paths', 'load_level', 'level_mod']
