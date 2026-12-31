"""The levels of Jak and Daxter for the level viewer: the background loader.

``load_level`` posts the events the PS2 loader (``nwo.games.ps2.scene``) posts. A level is drawn as "Game vertex light": texture x stored
colour x 2 with the game's fog, which is what OpenGOAL's shaders tfrag3, etie_base, tie_wind and shrub do. The stored colour is the mix of the
eight palettes at noon (``goal.py``), in the Lost Precursor City with those that change while it is shown (``live_light.py``).

What a draw mode asks of OpenGL follows ``setup_opengl_from_draw_mode`` in OpenGOAL's
game/graphics/opengl_renderer/background/background_common.cpp, the place of scenery in the wind ``render_tree_wind`` in Tie3.cpp, and
the mix of the palettes ``interp_time_of_day_slow`` (ISC, Copyright (c) 2020-2026 OpenGOAL Team).

Only the finest level of detail is posted. Collision and the coarse terrain the game shows of a level from afar start hidden
(the viewer's "Collision/helpers"). What the game places there (``objects.py``) is posted as actors, lit by the mood. Not drawn: the second pass of
the scenery with its shine (environment maps).
"""
from __future__ import annotations

from collections import Counter
import time

import numpy as np

from nwo.games.jak import draw_mode, falls, fr3, goal, hooks, live_light, objects, ocean, parts, pools, sky
from nwo.games.jak.draw_mode import AlphaFail, AlphaTest, Blend
from nwo.games.jak.source import COMMON, EYES, _Picture
from nwo.games.ps2 import hooks as ps2_hooks
from nwo.games.ps2.scene import CLAMP, WRAP, _packed, geometry, groups
from nwo.levels.level_motion import Motion
from nwo.viewer.vertex_tint import KEY as TINT

ZONES = ('terrain', 'ties', 'shrubs', 'distant', 'collision')
HIDDEN = ('distant', 'collision')
SEA, POOLS, PARTS = 'sea', 'pools', 'particles'   # nwo.levels.jak_ocean.ZONE, jak_pools.ZONE and jak_sparks.ZONE
FAR_TERRAIN = ('lowres', 'lowres-trans')
WHOLE = 128             # the light byte that leaves a texture as it is
ALPHA_WHOLE = 127.0     # what the alpha test's reference counts in
NEVER = 2.0             # more alpha than there is
COLLISION = 'materials/collision'
MIRROR = 5              # nwo.levels.vertex_lit.MIRROR
_ERRORS = (ValueError, IndexError, KeyError, OSError)


# -- light and surfaces --------------------------------------------------------------------------------

def palette(colours, weights):
    """(colours, 4) bytes: the eight palettes mixed as the game does, in 64ths. Alpha stops at a whole."""
    shares = (np.asarray(weights) * 64).astype(np.int64)
    mixed = np.tensordot(shares, colours.astype(np.int64), 1) >> 6
    return np.minimum(mixed, (255, 255, 255, WHOLE)).astype(np.uint8)


def tinted(colours, tints):
    """Colour bytes times a shrub's own, as shrub.vert multiplies them."""
    out = colours.astype(np.int64)
    out[:, :3] = np.minimum(out[:, :3] * tints * 4 * WHOLE // 255 ** 2, 255)
    return out.astype(np.uint8)


def mixed(palettes, weights, tints, whole):
    """The colours of a ``live_light.Mix``."""
    out = palette(palettes, weights)
    some = tints.any(axis=1)
    out[some] = tinted(out[some], tints[some])
    out[whole, :3] = WHOLE
    return out


def surface(mode):
    """The ``vertex_lit`` flags of a draw mode: what its alpha does, and how it is added to the picture."""
    if mode is None:
        return dict(opaque=True)
    tested = mode.alpha_test_enabled and mode.alpha_test == AlphaTest.GEQUAL
    least = mode.alpha_ref / ALPHA_WHOLE if tested else 0.0
    if not mode.blend_enabled or mode.blend in (Blend.DISABLED, Blend.SRC_SRC_SRC_SRC):
        return dict(cut=least) if least and mode.alpha_fail == AlphaFail.KEEP else dict(opaque=True)
    # Blended. What fails the test still writes its colour, so the reference only says from where on depth is written.
    no_depth = not mode.depth_write or mode.alpha_test_enabled and mode.alpha_test == AlphaTest.NEVER
    flags = dict(soft=True, after=True, solid=NEVER if no_depth else least)
    if mode.blend == Blend.SRC_DST_SRC_DST:
        return flags
    if mode.blend == Blend.SRC_0_SRC_DST:
        return dict(flags, blend=1)
    if mode.blend == Blend.SRC_0_FIX_DST:
        return dict(flags, blend=1, opaque=True)   # added whole, whatever its alpha
    if mode.blend == Blend.ZERO_SRC_SRC_DST:
        return dict(flags, blend=2)
    raise ValueError(f'draw mode 0x{mode.value:08X} blends in a way that no level of Jak and Daxter uses')


def worn(path):
    """The ``vertex_lit`` flags of a character's material: ``surface``, its cut holes, and its shine as a second pass, whose strength is the
    alpha of the first (merc2.frag). The colour of the sky in it is left to the model (``mood``). What the game shows half see-through is solid."""
    mode, shine = hooks._material(path)[1], hooks.shine_of(path)
    flags = surface(mode) if mode.blend_enabled and mode.blend != Blend.SRC_DST_FIX_DST else dict(opaque=True)
    if path.endswith(hooks.CUT) and flags.get('opaque'):
        flags = dict(cut=hooks.CUT_BELOW)
    if shine:
        flags['second'] = dict(kind=MIRROR, colour=tuple(part * 128 / hooks.SKY for part in shine[0]), keep=1.0, amount=1.0, masked=True, slide=None)
    return flags


def has_area(positions, tris):
    """Whether any triangle does; the ground of the title screen has none."""
    a, b, c = (positions[tris[:, i]] for i in range(3))
    return bool(np.cross(b - a, c - a).any())


def face_normals(positions, tris):
    """(V, 3) normals from the triangles, for what stores none; the game lights it by its colours alone. Strips do not agree on
    a side, so each triangle is taken to face up."""
    a, b, c = (positions[tris[:, i]] for i in range(3))
    face = np.cross(b - a, c - a)
    face *= np.where(face[:, 1:2] < 0, -1, 1)
    return np.stack([np.bincount(tris.reshape(-1), np.repeat(face[:, i], 3), len(positions)) for i in range(3)], 1)


def spheres(shape):
    """{(first triangle, number): (x, y, z, radius)} around the triangles of each batch of a ``geometry``."""
    positions, indices, out = np.asarray(shape['positions']).reshape(-1, 3), np.asarray(shape['indices']), {}
    for _slot, first, count, _uvs in shape['batches']:
        used = positions[indices[first * 3:(first + count) * 3]]
        middle = (used.min(0).astype(np.float64) + used.max(0)) / 2
        out[first, count] = *middle.tolist(), float(np.sqrt(((used - middle) ** 2).sum(1).max()))
    return out


class _Pictures:
    """A level file's textures for the shared texture code: its own copies, without a search through other files."""

    def __init__(self, source, stem, level):
        self.source, self.log, self.names = source, source.log, hooks._names(source, stem)
        self.held = dict(zip(self.names, level.textures))

    def share(self):
        """Take in the pictures of what all levels share."""
        for name, texture in zip(hooks._names(self.source, COMMON), self.source.level(COMMON).textures):
            self.held.setdefault(name, texture)

    def picture(self, path):
        return self.source.picture(path) if path.startswith(EYES) else _Picture(self.held[path])

    def name(self, number):
        return self.names[number] if 0 <= number < len(self.names) else None


# -- the loader ----------------------------------------------------------------------------------------------

class _Loader:
    def __init__(self, source, path, out, cancel, zone_filter):
        if path not in source.levels:
            raise ValueError(f'{path} is not a level of this install')
        self.source, self.path, self.out, self.cancel, self.zone_filter = source, path, out, cancel, zone_filter
        self.started, stem = time.perf_counter(), path.split('/', 1)[1]
        self.level = source.level(stem)
        self.pictures = _Pictures(source, stem, self.level)
        self.light, self.live = self.read_light(), None      # goal.Light, live_light.LiveLight
        self.materials, self.cache, self.models, self.points = set(), {}, 0, []

    def zone(self, name):
        return f'{self.path}/{name}'

    def wanted(self, name):
        return not self.zone_filter or name in self.zone_filter or self.zone(name) in self.zone_filter

    def error(self, what, error):
        self.out.put(('error', what, f'{type(error).__name__}: {error}' if isinstance(error, Exception) else error))

    def read_light(self):
        try:
            return self.source.moods.light(self.level.name)
        except _ERRORS as error:
            self.error('time of day', f'not read from the install, so the first palette is shown without fog: {error}')
            return goal.Light((1.0,) + (0.0,) * 7, None, False)

    def read_sky(self):
        if self.light.sky:
            try:
                return sky.read_sky(self.level, self.light, lambda path: self.source.picture(path).rgba())
            except _ERRORS as error:
                self.error('sky', error)
        return None

    def read_sea(self):
        if self.light.ocean and self.wanted(SEA):
            try:
                sea = ocean.Sea(self.source.moods.folder, self.light.ocean, self.light, [self.source.picture(path).stored for path in ocean.PICTURES])
                corners = [tree.vertices().position[tree.triangles(draw)[0]] for tree in self.level.tfrag[0] if tree.kind not in FAR_TERRAIN
                           for draw in tree.draws]
                if corners:
                    ocean.spread_colours(sea.maps[sea.name])
                    sea.fill, sea.edge = ocean.uncovered(sea.maps[sea.name], np.concatenate(corners) / fr3.METRE)
                return sea
            except _ERRORS as error:
                self.error(self.zone(SEA), error)
        return None

    def read_pools(self):
        if not self.wanted(POOLS):
            return []
        try:
            stem = self.path.split('/', 1)[1]

            def report(name, error):
                self.error(f'{self.zone(POOLS)}/{name}', error)
            return pools.read_pools(self.source, stem, self.light, report) + falls.read_falls(self.source, stem, report)
        except _ERRORS as error:
            self.error(self.zone(POOLS), error)
        return []

    def read_parts(self, held=None):
        """(the level's particles or None, its number of actors that launch some)"""
        if not self.wanted(PARTS) or self.light.mood is None:      # without the game's source
            return None, 0
        try:
            stem = self.path.split('/', 1)[1]
            found, why, count = parts.read_parts(self.source, stem, self.light, pools.entities(self.source, self.level.name), held)
            for reason, number in why.most_common():
                self.source.log('info', message=f'{self.zone(PARTS)}: {number} of {count} actors lack something: {reason}')
            return found, len(found.drawn) if found else 0
        except _ERRORS as error:
            self.error(self.zone(PARTS), error)
        return None, 0

    def read_live(self, water):
        if self.light.mood is None:
            return
        try:
            self.live = live_light.read_live(self.source.moods.folder, self.light, water)
        except (*_ERRORS, StopIteration) as error:
            self.error('light', f'what changes in it is not read from the install, so it stands still: {error}')

    def stored(self, tree, colour, tints=None):
        """What ``piece`` takes for the colours of vertices: bytes, or for light that changes (the tree's palettes, ``live_light.Mix`` keys)."""
        if self.live is None:
            out = palette(tree.colours, self.light.weights)[colour]
            return out if tints is None else tinted(out, tints)
        keys = np.zeros((len(colour), 5), np.int64)
        keys[:, 0] = colour
        if tints is not None:
            keys[:, 1:4] = np.maximum(tints, 1)      # 0 is none
        return tree.colours, keys

    # -- pieces: (zone, model path, positions in metres, texture coordinates, colour bytes or a Mix, normals or None, {material path: triangles})

    def piece(self, zone, name, vertices, colours, draws):
        """``draws``: [(mode, texture number, triangles)]. The vertices of a decal are repeated with a whole colour."""
        palettes, colours = colours if isinstance(colours, tuple) else (None, colours)
        faces, extra = {}, []
        for mode, texture, tris in draws:
            if not len(tris):
                continue
            if draw_mode.decode(mode).decal:
                used, local = np.unique(tris, return_inverse=True)
                tris = local.reshape(-1, 3) + len(vertices.position) + sum(map(len, extra))
                extra.append(used)
            faces.setdefault(hooks.material_path(self.pictures.name(texture), mode), []).append(tris)
        if not has_area(vertices.position, np.concatenate([tris for _mode, _texture, tris in draws])):
            return None
        columns = [vertices.position / np.float32(fr3.METRE), vertices.uv, colours, vertices.normal]
        if extra:
            used = np.concatenate(extra)
            whole = colours[used].copy()
            whole[:, slice(3) if palettes is None else 4] = WHOLE
            columns = [None if c is None else np.concatenate([c, whole if c is colours else c[used]]) for c in columns]
        if palettes is not None:
            columns[2] = live_light.Mix(palettes, columns[2], mixed)
            columns[2].light = self.live
        return (zone, f'{zone}/{self.level.name}/{name}', *columns, {path: np.concatenate(rows).astype(np.int64) for path, rows in faces.items()})

    def terrain(self, zone):
        for number, tree in enumerate(self.level.tfrag[0]):
            if (tree.kind in FAR_TERRAIN) == (zone == 'distant'):
                vertices = tree.vertices()
                yield self.piece(zone, f'{tree.kind}{number}', vertices, self.stored(tree, vertices.colour),
                                 [(draw.mode, draw.texture, tree.triangles(draw)[0]) for draw in tree.draws])

    def ties(self):
        shine = fr3.TIE_CATEGORIES.index('normal-envmap-second')   # from here on: the second draws of the first ones
        for number, tree in enumerate(self.level.tie[0]):
            vertices = tree.vertices()
            colours = self.stored(tree, vertices.colour)
            yield self.piece('ties', str(number), vertices, colours,
                             [(draw.mode, draw.texture, tree.triangles(draw)[0]) for draw in tree.draws[:tree.categories[shine]]])
            if tree.wind_draws:
                yield self.piece('ties', f'{number}_wind', *self.placed(tree, vertices, colours))

    @staticmethod
    def placed(tree, vertices, colours):
        """What sways, each instance in its place, at rest: (vertices, colours, draws)."""
        draws, used, total = [], [], 0
        for draw in tree.wind_draws:
            tris, instance = draw.triangles()
            keys, local = np.unique(tris.astype(np.int64) + (instance.astype(np.int64)[:, None] << 32), return_inverse=True)
            draws.append((draw.mode, draw.texture, local.reshape(-1, 3) + total))
            used.append(keys)
            total += len(keys)
        keys = np.concatenate(used)
        which, vertex = keys >> 32, keys & 0xFFFFFFFF
        colours = (colours[0], colours[1][vertex]) if isinstance(colours, tuple) else colours[vertex]
        return fr3.Vertices(fr3._place(vertices.position[vertex], tree.wind_instances['matrix'], which), vertices.uv[vertex],
                            vertices.colour[vertex]), colours, draws

    def shrubs(self):
        for number, tree in enumerate(self.level.shrub):
            vertices = tree.vertices()
            yield self.piece('shrubs', str(number), vertices, self.stored(tree, vertices.colour, vertices.rgba),
                             [(draw.mode, draw.texture, tree.triangles(draw)) for draw in tree.draws])

    def collision(self):
        """Grey, lighter the more it faces up: the viewer's choice, as the game never draws it."""
        found = self.level.collision
        tris = np.arange(len(found)).reshape(-1, 3)
        if has_area(found['position'], tris):
            positions = found['position'] / np.float32(fr3.METRE)
            normals = face_normals(positions, tris)
            up = normals[:, 1] / np.maximum(np.linalg.norm(normals, axis=1), 1e-12)
            colours = np.repeat((50 + 70 * up).astype(np.uint8)[:, None], 4, 1)
            colours[:, 3] = WHOLE
            yield 'collision', f'collision/{self.level.name}', positions, np.zeros((len(found), 2), np.float32), colours, normals, {COLLISION: tris}

    def pieces(self, zone):
        return self.terrain(zone) if zone in ('terrain', 'distant') else dict(ties=self.ties, shrubs=self.shrubs, collision=self.collision)[zone]()

    # -- posting

    def post(self, piece):
        zone, path, positions, uvs, colours, normals, faces = piece
        if normals is None or not normals.any(axis=1).all():
            made = face_normals(positions, np.concatenate(list(faces.values())))
            normals = made if normals is None else np.where(normals.any(axis=1, keepdims=True), normals, made)

        def name(slot):
            return dict(path=slot, name=slot.split('/')[-2] if slot != COLLISION else 'collision')
        shape = geometry([dict(positions=positions, normals=normals, uvs=uvs, faces=faces)], name)
        shape['batch_spheres'] = spheres(shape)
        if isinstance(colours, live_light.Mix):
            shape['colour_mix'], colours = colours, colours.colours(self.light.weights)[colours.index]
        shape['instance_colours'] = colours[None]
        _rows, _flips, placed = groups([np.eye(4)])
        self.out.put(('model', path, shape, zone in HIDDEN, [(self.zone(zone), placed)]))
        self.models += 1
        self.post_materials([m for m in shape['materials'] if m['path'] not in self.materials])

    def post_materials(self, todo, placed=False):
        entries, found = hooks.material_textures(self.pictures, todo, self.cache), {}
        for material in todo:
            entry, mode = entries[material['index']], None
            entry.pop(TINT, None)   # the Model tab's; here the light holds the vertex colour
            if material['path'] != COLLISION:
                mode = hooks._material(material['path'])[1]
            if entry['_c'] is not None:
                address = [CLAMP if mode.clamp_s else WRAP, CLAMP if mode.clamp_t else WRAP]
                # The viewer uploads a texture once for a path, with the edges of its first user; draws differ in theirs.
                entry['_c'] = dict(entry['_c'], path=f'{entry["_c"]["path"]}#{address[0]}{address[1]}', sampler=dict(address=address))
            entry['vertex_lit'] = worn(material['path']) if placed else surface(mode)
            shine = hooks.shine_of(material['path']) if placed else None
            if shine:
                entry['_second'] = ps2_hooks._cached(self.pictures, self.cache, shine[1])
                if entry['_second'] is not None:
                    entry['_second'] = dict(entry['_second'], path=f'{entry["_second"]["path"]}#{CLAMP}{CLAMP}', sampler=dict(address=[CLAMP, CLAMP]))
            found[material['path']] = entry
        self.materials.update(found)
        if found:
            self.out.put(('materials', found))

    # -- what the level places

    def actors(self):
        """Post the objects, characters and enemies; returns ({zone: (instances, models)}, the summary for the viewer)."""
        counts, reasons, stem = {name: (0, 0) for name in objects.ZONES}, Counter(), self.path.split('/', 1)[1]

        def report(name, error):
            reasons[f'{name}: {error}'] += 1
        if self.light.mood is None or not any(map(self.wanted, objects.ZONES)):      # without the game's source
            return counts, None
        try:
            stage = objects.Stage(self.source, stem, report)
            found = [group for group in stage.groups() if self.wanted(group.zone)]
            self.pictures.share()
        except _ERRORS as error:
            self.error('actors', error)
            return counts, None
        for group in found:
            if self.cancel.is_set():
                break
            try:
                self.post_actors(stage, group)
            except objects.ERRORS as error:
                reasons[f'{group.look.model}: {error}'] += len(group.actors)
                continue
            shown, models = counts[group.zone]
            counts[group.zone] = shown + len(group.actors), models + 1
        for reason, count in stage.hidden.items():
            self.source.log('info', message=f'{self.level.name}: {count} not shown: {reason}')
        drawn, missing = sum(shown for shown, _models in counts.values()), sum(reasons.values())
        return counts, dict(placed=drawn + missing, resolved=drawn, unresolved=missing, skipped_skinned=0, reasons=dict(reasons), duplicates=[])

    def post_actors(self, stage, group):
        model, look, actors = stage.model(group.look), group.look, group.actors
        part, key, light = model.part, model.first(), self.light
        if group.light:
            try:
                light = self.source.moods.group(self.level.name, group.light, light)
            except (KeyError, StopIteration):
                pass        # a group that is not set by plain numbers
        moves, clip = Motion(part, len(actors), len(model.skeleton.joints)), None
        if key is not None:
            clip, frames = model.clip(key), model.sampled(key)
            runs = look.runs and len(frames) > 1
            if look.model.startswith('money-'):
                turns = np.stack([objects.turned(2 * np.pi * i / 48) for i in range(48)])
                frames, runs = np.einsum('fij,njk->fnik', turns, frames[0]), True
            elif runs:
                frames = frames[:-1]      # the last one is the first again
            else:
                frames = frames[:1]
            rate = 48 * objects.TURN if look.model.startswith('money-') else clip.rate * (objects.CELL if look.model.startswith('fuel-cell') else 1.0)
            moves.clip('waits', frames, rate)
            for i, actor in enumerate(actors):
                moves.play(i, 'waits', actor.row['aid'] * 0.618 % 1 if runs else 0.0)
        for i, actor in enumerate(actors):
            if actor.pose:
                moves.clip(i, *actor.pose, bounded=False)
                moves.play(i, i)
            if actor.track:
                matrices, rate, first = actor.track
                back = np.linalg.inv(actor.world)
                moves.track(i, np.einsum('ij,fjk->fik', back[:3, :3], matrices) + np.concatenate([np.zeros((3, 3)), back[:3, 3:]], 1), rate, first)
        if look.model.startswith('money-'):
            bob = np.tile(np.eye(4)[:3], (60, 1, 1))
            bob[:, 1, 3] = objects.BOB * np.sin(np.arange(60) / 60 * 2 * np.pi)
            moves.track_all(bob, 60 * 300 / objects.EVERY, [sum(int(value * fr3.METRE) for value in actor.row['trans'][:3]) % objects.EVERY / objects.EVERY * 60
                                                           for actor in actors])
        shown = dict(part)
        if key is not None:
            shown.update(zip(('positions', 'normals'), moves.posed('waits')))

        def name(slot):
            return dict(path=slot, name=slot.split('/')[-2])
        shape, (low, high) = geometry([shown], name), moves.bounds()
        shape.update(motion=moves.packed(), bounds=(low.tolist(), high.tolist()), radius=float(np.linalg.norm(np.maximum(np.abs(low), np.abs(high)))),
                     instance_colours=np.clip(np.rint(part['vertex_colour'] * WHOLE), 0, 255).astype(np.uint8)[None],
                     mood=dict(ambient=light.ambient, lights=light.lights, glow=look.glow, shine=light.shine,
                               size=float(np.linalg.norm(shown['positions'].max(0) - shown['positions'].min(0))),
                               places=np.stack([actor.world[:3, 3] for actor in actors])))
        path = f'{group.zone}/{self.level.name}/{look.model}' + (f'-light{group.light}' if group.light else '')
        packed, flips, _all = groups(np.stack([actor.world.T for actor in actors]))
        self.out.put(('model', path, shape, False, []))
        records = [dict(zone=self.zone(group.zone), name=actor.row['etype'], id=str(actor.row['lump'].get('name', actor.row['aid'])), model=path,
                        actor_path=f'{actor.row["etype"]}{f" · {actor.note}" if actor.note else ""}', matrix_rows=packed[i].reshape(4, 4).tolist(),
                        group_key=(bool(flips[i]), ()), drawn=True) for i, actor in enumerate(actors)]
        self.out.put(('actors', self.zone(group.zone), path, {(bool(flip), ()): _packed(packed[flips == flip]) for flip in np.unique(flips)}, records))
        self.models += 1
        self.post_materials([m for m in shape['materials'] if m['path'] not in self.materials], placed=True)

    def run(self):
        from nwo.levels.scene import core_bounds
        out, light = self.out, self.light
        shells, sea, water, (motes, launchers) = self.read_sky(), self.read_sea(), self.read_pools(), self.read_parts()
        self.read_live(water)
        # Without a sky that can be read, the fog's colour stands behind a level under the open sky.
        out.put(('world', dict(background=light.fog['colour'] if light.sky and light.fog and not shells else (0.0, 0.0, 0.0), fog=light.fog,
                               sky=shells, sea=sea, pools=water, parts=motes, live_light=self.live)))
        zones, stages = ([name for name in names if self.wanted(name)] for names in (ZONES, objects.ZONES if light.mood else ()))
        out.put(('zones', [self.zone(name) for name in zones + [SEA] * bool(sea) + [POOLS] * bool(water) + [PARTS] * bool(launchers) + stages]))
        for name, count in ((SEA, bool(sea)), (POOLS, len(water)), (PARTS, launchers)):
            if count:
                out.put(('zone', dict(zone=self.zone(name), instances=int(count), models=0, actors=0)))
        for name in zones:
            count = 0
            try:
                for piece in self.pieces(name):
                    if self.cancel.is_set():
                        return
                    if piece is None:
                        continue
                    if name not in HIDDEN or not self.points:
                        self.points.append(piece[2][::97])
                        out.put(('bounds', core_bounds(np.concatenate(self.points))))   # frame the level while the rest loads
                    self.post(piece)
                    count += 1
            except _ERRORS as error:
                self.error(self.zone(name), error)
            out.put(('zone', dict(zone=self.zone(name), instances=count, models=count, actors=0)))
        begun = time.perf_counter()
        counts, summary = self.actors()
        for name in stages:
            shown, models = counts[name]
            out.put(('zone', dict(zone=self.zone(name), instances=shown, models=models, actors=0)))
        actor_seconds, seconds = time.perf_counter() - begun, time.perf_counter() - self.started
        out.put(('done', dict(geometry_seconds=seconds, total_seconds=seconds, translation_cache=None, models=self.models,
                              materials=len(self.materials), actors=summary, actor_seconds=actor_seconds)))


def load_level(source, path, out, cancel, zone_filter=None):
    """Background loader of one level; posts to ``out`` until ``cancel`` is set."""
    from nwo.games.jak import one_world
    try:
        if path == one_world.PATH:
            one_world.load(source, out, cancel, zone_filter)
        else:
            _Loader(source, path, out, cancel, zone_filter).run()
    except _ERRORS as error:
        out.put(('fatal', f'{type(error).__name__}: {error}'))
