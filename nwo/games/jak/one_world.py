"""All levels of Jak and Daxter as one world for the level viewer, which is how the game places them: every level file is in the same coordinates.

The game keeps two levels loaded and shows the light, fog and sky of those (``update-time-of-day`` in goal_src/jak1/engine/gfx/mood/time-of-day.gc;
the boxes that say which level a place belongs to are ``point-in-boxes?`` in engine/level/level.gc; ISC, Copyright (c) 2020-2026 OpenGOAL Team).
Here all are loaded, so the ``Surroundings`` choose: the level whose boxes are nearest to the camera, and a level without open sky only for a
camera inside it. From one to the next everything fades as fast as in the game.

The viewer's own choices: that rule for a camera far from any box, and the sea, which goes on beside the levels that have none of their own.
What only counts nearby (particles, changing light, the movement of pools) rests in levels that are far off, and from afar their plants
and the enclosed levels, which the game never shows from outside, are left out. The drawing is ``nwo.levels.jak_world``.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import time

import numpy as np

from nwo.games.jak import ocean, scene
from nwo.games.jak.fr3 import METRE

PATH = 'levels/whole-world'
LEFT_OUT = ('intro', 'demo', 'title')      # scenes for films and menus, which stand in the place of others
FIRST = 'village1'                         # where the camera starts, and what is loaded first
RAMP = 0.0033 * 60                         # of a whole fade in a second
INSIDE, OUTSIDE = 8.0, 16.0                # metres from its boxes within which a camera enters an enclosed level, and leaves it
KEEP = 10.0                                # metres that another level must be nearer
FAR = 400.0                                # metres from its boxes from which an enclosed level, and any level's plants, are left out
NEARBY = 250.0                             # metres from a level's boxes within which its changing light is kept up
SEAS = {'*ocean-map-village1*': '*ocean-map-village1*', '*ocean-map-village2*': '*ocean-map-village2*', ocean.SUNKEN: '*ocean-map-village2*'}


@dataclass
class Place:
    """What one level puts around the camera."""
    name: str
    light: object                          # goal.Light
    boxes: np.ndarray                      # (n, 2, 3) metres: the least and the greatest corners
    background: tuple = (0.0, 0.0, 0.0)
    sky: dict | None = None
    live: object = None                    # live_light.LiveLight
    parts: object = None                   # parts.Parts
    spheres: np.ndarray = field(init=False)

    def __post_init__(self):
        self.enclosed = not self.light.sky or self.light.ocean == ocean.SUNKEN

    def distance(self, eye):
        outside = np.maximum(np.maximum(self.boxes[:, 0] - eye, eye - self.boxes[:, 1]), 0)
        return float(np.sqrt((outside ** 2).sum(1).min()))


class Surroundings:
    """Which levels' light, fog and sky the camera is in. ``places`` and ``seas`` {map's name: ``ocean.Sea``} may grow while it is shown."""

    def __init__(self):
        self.places, self.seas, self.current, self.shares, self.seen = [], {}, None, {}, None

    def nearest(self, eye):
        """The ``Place`` for a camera at ``eye``; the current one while no other is ``KEEP`` nearer."""
        rows = []
        for place in list(self.places):
            distance = place.distance(eye)
            if not place.enclosed or distance < (OUTSIDE if place is self.current else INSIDE):
                rows.append((distance, place))
        if not rows:
            return self.current
        best, found = min(rows, key=lambda row: row[0])
        return self.current if any(place is self.current and distance <= best + KEEP for distance, place in rows) else found

    def move(self, eye, seconds, still):
        """Bring the shares of the levels to a camera at ``eye`` and the clock ``seconds``; at once for a clock that stands ``still``."""
        found, first = self.nearest(eye), self.current is None
        step = 0.0 if self.seen is None else max(seconds - self.seen, 0.0) * RAMP
        self.seen = seconds
        if found is None:
            return
        self.current = found
        if first or still:
            self.shares = {found.name: 1.0}
            return
        own = self.shares.get(found.name, 0.0)
        now = min(own + step, 1.0)
        rest = (1 - now) / (1 - own) if own < 1 else 0.0
        self.shares = {name: share * rest for name, share in self.shares.items() if name != found.name and share * rest > 1e-6}
        self.shares[found.name] = 1.0 - sum(self.shares.values())

    def shown(self):
        """[(``Place``, its share)], the current one last."""
        by_name = {place.name: place for place in list(self.places)}
        return sorted(((by_name[name], share) for name, share in self.shares.items()), key=lambda row: row[0] is self.current)

    def fog(self):
        rows = [(place.light.fog, share) for place, share in self.shown() if place.light.fog]
        whole = sum(share for _fog, share in rows)
        if not whole:
            return None
        fog = {key: sum(row[key] * share for row, share in rows) / whole for key in ('near', 'far', 'near_keep', 'far_keep')}
        return dict(fog, colour=tuple(sum(row['colour'][i] * share for row, share in rows) / whole for i in range(3)))

    def background(self):
        return tuple(sum(place.background[i] * share for place, share in self.shown()) for i in range(3))

    def sea(self, eye):
        """The ``ocean.Sea`` for a camera at ``eye`` in the light of now; None in an enclosed level without one."""
        if self.current is None:
            return None
        name = SEAS.get(self.current.light.ocean)
        if name is None and not self.current.enclosed:
            near = [(place.distance(eye), SEAS[place.light.ocean]) for place in list(self.places) if place.light.ocean in SEAS and not place.enclosed]
            name = min(near)[1] if near else None
        sea = self.seas.get(name)
        if sea is not None:
            sea.light([(place.light, share) for place, share in self.shown()])
        return sea

    def nearby(self, eye):
        """The changing lights of the levels about the camera."""
        return [place.live for place in list(self.places) if place.live and place.distance(eye) < NEARBY]

    def resting(self, eye):
        """{(zone, level's name)} of what is left out from afar: from inside an enclosed level all of the others."""
        inside = self.current is not None and self.current.enclosed
        far = [place for place in list(self.places) if place is not self.current and place.distance(eye) > FAR]
        return frozenset((zone, place.name) for place in far for zone in (scene.ZONES if place.enclosed or inside else ('shrubs',)))

    def parts(self, eye):
        """The particles of the levels of which some group can launch or be seen."""
        return [place.parts for place in list(self.places) if place.parts and place.parts.near(eye)]


class _Area(scene._Loader):
    """The loader of one level of the world: its zones, materials and pictures are those of all."""

    def __init__(self, source, path, out, cancel, zone_filter, materials, cache):
        super().__init__(source, path, out, cancel, zone_filter)
        self.materials, self.cache = materials, cache

    def zone(self, name):
        return f'{PATH}/{name}'

    def error(self, what, error):
        super().error(f'{self.level.name}: {what}', error)


def stems(source):
    """The level files that are part of the world, by their distance from the first."""
    found = [stem for stem in (path.split('/', 1)[1] for path in source.levels) if stem not in LEFT_OUT and len(source.boxes(stem))]
    middle = {stem: source.boxes(stem).mean((0, 1)) for stem in found}
    start = middle.get(FIRST, np.zeros(3))
    return sorted(found, key=lambda stem: float(np.linalg.norm(middle[stem] - start)))


def paths(source):
    """The world's own path, for an install with levels to join."""
    return [PATH] if len(stems(source)) > 1 else []


def _load_seas(source, around):
    for name in dict.fromkeys(SEAS.values()):
        sea = ocean.Sea(source.moods.folder, name, around.places[0].light, [source.picture(path).stored for path in ocean.PICTURES])
        ocean.spread_colours(sea.maps[name])
        around.seas[name] = sea


def _fit_seas(around, area):
    """Keep the seas off the ground of a level."""
    corners = [tree.vertices().position[tree.triangles(draw)[0]] for tree in area.level.tfrag[0] if tree.kind not in scene.FAR_TERRAIN for draw in tree.draws]
    if not corners:
        return
    corners = np.concatenate(corners) / METRE
    for name, sea in around.seas.items():
        fill, edge = ocean.uncovered(sea.maps[name], corners)
        sea.fill, sea.edge = (fill, edge) if not sea.fitted else (sea.fill & fill, sea.edge & edge)
        sea.fitted = True


def load(source, out, cancel, zone_filter=None):
    """Background loader of the whole world; posts what ``scene.load_level`` posts for a level."""
    from nwo.levels.scene import core_bounds
    started, around, pools, held = time.perf_counter(), Surroundings(), [], {}
    materials, cache, counts, models, area = set(), {}, Counter(), 0, None
    names = [name for name in (*scene.ZONES, scene.SEA, scene.POOLS, scene.PARTS) if not zone_filter or name in zone_filter or f'{PATH}/{name}' in zone_filter]
    for stem in stems(source):
        if cancel.is_set():
            return
        try:
            area = _Area(source, f'levels/{stem}', out, cancel, zone_filter, materials, cache)
        except scene._ERRORS as error:
            out.put(('error', stem, f'{type(error).__name__}: {error}'))
            continue
        shells, water, (motes, launchers) = area.read_sky(), area.read_pools(), area.read_parts(held)
        area.read_live(water)
        light = area.light
        place = Place(area.level.name, light, source.boxes(stem), light.fog['colour'] if light.sky and light.fog and not shells else (0.0, 0.0, 0.0),
                      shells, area.live, motes)
        first = not around.places
        around.places.append(place)
        pools += water
        if first:
            if scene.SEA in names and light.mood is not None:
                try:
                    _load_seas(source, around)
                except scene._ERRORS as error:
                    area.error(scene.SEA, error)
            out.put(('world', dict(background=place.background, fog=light.fog, sky=None, sea=None, pools=pools, parts=None, live_light=None, around=around)))
            out.put(('zones', [f'{PATH}/{name}' for name in names]))
        _fit_seas(around, area)
        counts[scene.POOLS] += len(water)
        counts[scene.PARTS] += launchers
        points = []
        for name in scene.ZONES:
            if name not in names:
                continue
            try:
                for piece in area.pieces(name):
                    if cancel.is_set():
                        return
                    if piece is not None:
                        if first and name not in scene.HIDDEN:
                            points.append(piece[2][::97])
                        area.post(piece)
                        counts[name] += 1
                        models += 1
            except scene._ERRORS as error:
                area.error(area.zone(name), error)
        if points:      # the camera starts there; it stays where it is while the rest loads
            out.put(('bounds', core_bounds(np.concatenate(points))))
    if area is None:
        raise ValueError('no level of the world could be read')
    counts[scene.SEA] = len(around.seas)
    for name in names:
        out.put(('zone', dict(zone=f'{PATH}/{name}', instances=counts[name], models=counts[name] if name in scene.ZONES else 0, actors=0)))
    seconds = time.perf_counter() - started
    out.put(('done', dict(geometry_seconds=seconds, total_seconds=seconds, translation_cache=None, models=models, materials=len(materials),
                          actors=None, actor_seconds=0.0)))
