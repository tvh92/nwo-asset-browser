"""The falls of lava in the Lava Tube of Jak and Daxter: placed models whose picture slides.

Follows goal_src/jak1/levels/lavatube/lavatube-obs.gc (each stands where its actor is and loops its only clip) and the texture scroll in
engine/gfx/foreground/bones.gc (``texscroll-make-request``) (ISC, Copyright (c) 2020-2026 OpenGOAL Team). A ``Fall`` is drawn like a pool,
by ``nwo.levels.jak_pools``. Village 3 has two actors ``lavaspoutdrip`` as well, a kind that no code in the game makes, so it shows none.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nwo.games.jak import anim, art, draw_mode, pools
from nwo.games.jak.goal import METRE, parse

SOURCE = 'levels/lavatube/lavatube-obs.gc'
KINDS = ('lavabase', 'lavafall', 'lavafallsewera', 'lavafallsewerb', 'lavashortcut')
SCROLLS = 1                  # the bit of an effect whose picture slides


@dataclass
class Fall:
    """The parts of a ``pools.Pool`` that its drawing asks for, and those of a fall."""
    name: str
    world: np.ndarray            # (4, 4): its place, metres
    skeleton: object
    track: anim.Track
    speed: float                 # frames of the clip in a second
    positions: np.ndarray        # (n, 4) at rest, metres
    normals: np.ndarray
    joints: np.ndarray           # (n, 3) and their weights
    weights: np.ndarray
    rest_uvs: np.ndarray
    turns: float                 # how often its picture passes in a second; less than 0 for up
    tris: np.ndarray
    picture: np.ndarray
    centre: np.ndarray           # of its bounds in the world
    radius: float
    blended: bool = False
    shine_picture: np.ndarray | None = None
    sparks: object = None

    distance = pools.Pool.distance

    def hidden(self, _eye):
        return False

    def shine_colour(self, _eye):
        return 0.0, 0.0, 0.0

    def uvs(self, seconds):
        return self.rest_uvs + (0.0, self.turns * seconds % 1)

    def surface(self, _eye, seconds):
        """(positions, normals, colours) as of a pool. Its light does not count."""
        last = len(self.track.matrices) - 1
        pose = anim.sample(self.track, seconds * self.speed % last if last else 0)
        matrices = np.einsum('ij,njk->nik', self.world, anim.skins(self.skeleton, anim.worlds(*pose, self.skeleton.parents)))
        matrices = np.einsum('nkij,nk->nij', matrices[self.joints], self.weights)[:, :3]
        normals = np.einsum('nij,nj->ni', matrices[:, :, :3], self.normals)
        return np.einsum('nij,nj->ni', matrices, self.positions), normals, np.ones((len(normals), 4))


def slide(group, model):
    """How often a second the picture of a model passes, less than 0 when it is moved back; 0 for one that stands still."""
    o = group.object
    at = next((at for at, kind in o.types.items() if kind == 'merc-ctrl' and o.text(at + 8) == model), None)
    if at is None:
        raise KeyError(f'{model} is not in its art group')
    effect = at + pools.EFFECTS
    more = o.pointer(effect + 28)
    if not o.value('B', effect + 17) & SCROLLS or more is None:
        return 0.0
    _reach, _scale, power, way = o.values('f3B', more + 16 * o.values('4B', more)[2])
    return (1 if way else -1) * 60 / (1 << power)


def _groups(folder):
    """{actor type: (art group, model, the name of its clip, (centre, radius) in metres)}"""
    found = {}
    for form in parse((folder / SOURCE).read_text(encoding='utf-8')):
        if form[0] == 'defskelgroup' and form[2] in KINDS:
            bounds = [float(value) for value in form[form.index(':bounds') + 1][1:5]]
            found[form[2]] = form[2], form[5][0][0].removesuffix('-mg'), form[4].removesuffix('-ja'), (np.array(bounds[:3]), bounds[3])
    return found


def read_fall(source, level, groups, actor):
    file, model_name, clip_name, (centre, radius) = groups[actor['etype']]
    group = source.art.group(file)
    model = next((model for model in level.merc.models if model.name == model_name), None)
    clip = next((clip for clip in group.of(art.Clip) if clip.name == clip_name), None)
    if model is None or clip is None:
        raise KeyError(f'{model_name} is not in the level file' if model is None else f'{file} has no clip {clip_name}')
    draw = model.effects[0].draws[0]
    mode = draw_mode.decode(draw.mode)
    if mode.blend_enabled or not mode.decal:
        raise ValueError(f'{model_name} is not drawn as lava is')
    used, tris = np.unique(level.merc.triangles(draw), return_inverse=True)
    vertices, world = level.merc.vertices[used], pools.placement(actor)
    return Fall(name=actor['lump']['name'], world=world, skeleton=art.carrier(group, next(row for row in group.of(art.Model) if row.name == model_name)),
                track=anim.track(group, clip), speed=clip.speed * 60,
                positions=np.column_stack([vertices['position'].astype(np.float64) / METRE, np.ones(len(used))]),
                normals=vertices['normal'][:, :3].astype(np.float64), joints=np.where(vertices['weights'] > 0, vertices['matrices'].astype(np.int64) - 1, 0),
                weights=vertices['weights'].astype(np.float64), rest_uvs=vertices['uv'].astype(np.float64), turns=slide(group, model_name),
                tris=tris.reshape(-1, 3), picture=pools.picture(level.textures[draw.texture]),
                centre=(world @ (*centre, 1.0))[:3], radius=radius)


def read_falls(source, stem, error):
    """The ``Fall`` of every such actor of a level file. ``error`` is called with the name and the exception of one that is not read."""
    level, found = source.level(stem), []
    placed = [row for row in pools.entities(source, level.name) if row.get('etype') in KINDS]
    groups = _groups(source.moods.folder) if placed else None
    for actor in placed:
        try:
            found.append(read_fall(source, level, groups, actor))
        except (ValueError, IndexError, KeyError, OSError, StopIteration) as problem:
            error(actor['lump'].get('name', actor['etype']), problem)
    return found
