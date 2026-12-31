"""The surroundings of the one world of Jak and Daxter (``nwo.games.jak.one_world``): each picture's fog, sky, sea, particles and changing light.

``settle`` puts them where the viewer looks for those of a level. While the sky of one level fades into another's, both are drawn: the roofs one
over the other, and what adds its light by its share. Where neither ground nor sea lies the game shows its sky's colour under the horizon, black
in many levels, which no path in it looks down on; here that is the colour of the level's fog.
"""
from __future__ import annotations

import numpy as np

from nwo.levels.jak_ocean import native_eye


def settle(view):
    """Bring the world to the camera and the clock; the context is current. Nothing for a single level."""
    world = view.world or {}
    around = world.get("around")
    if around is None:
        return
    eye = native_eye(view)
    around.move(eye, view.game_time(), not view.clock_free())
    world["fog"], world["background"], world["sea"] = around.fog(), around.background(), around.sea()
    world["live_light"], world["parts"] = around.nearby(eye), around.parts(eye)
    world["resting"] = around.resting(eye)
    _sky(view, world, around)


def rows(view):
    """The rows of the viewport's draw list to draw. In the one world level by level, without what is out of the picture or left out from afar."""
    world, drawn = view.world, view._draw_list
    if world.get("around") is None:
        return drawn
    held = world.setdefault("rows", {})
    if held.get("of") is not drawn:
        by_model = {}
        for row in drawn:
            by_model.setdefault(id(row[1]), (row[1], []))[1].append(row)
        held.update(of=drawn, models=sorted(by_model.values(), key=lambda pair: pair[0]["path"]))
    counts, resting, out = view._cull_counts, world["resting"], []
    for model, own in held["models"]:
        if tuple(model["path"].split("/")[:2]) not in resting and any(counts.get(group[0], group[1]) for group in model["groups"]):
            out += own
    return out


def _sky(view, world, around):
    """The sky as ``vertex_lit.sky_record`` has it, of the levels that are shown."""
    from nwo.levels.vertex_lit import sky_record
    held = world.setdefault("skies", {})
    if held.get("shown") and world.get("sky") is None:      # its drawing failed and the viewer dropped it
        return
    shown = [(place, share) for place, share in around.shown() if place.sky]
    held["shown"] = bool(shown)
    world["sky"] = shown or None
    state = [(place.name, share) for place, share in shown]
    if held.get("state") == state:
        return
    held["state"] = state
    names = held.setdefault("textures", [])
    for place, _share in shown:
        if place.name not in held:
            record = sky_record(view, place.sky)
            held[place.name] = [*record["shells"][:-1], _under(record["shells"][-1], place.light.fog)], len(names)
            names += record["textures"]
    old = view._world_sky or dict(seen=0.0, laps=0)
    view._world_sky = dict(old, textures=names, shells=mixed([(*held[place.name], share) for place, share in shown]))


def _under(shell, fog):
    """The last shell of a sky, what lies under the horizon, in the colour of the fog."""
    if not fog:
        return shell
    colours = shell["colours"].copy()
    colours[:, :3] = fog["colour"]
    return dict(shell, colours=colours)


def mixed(skies):
    """The shells of some skies, [(shells, the number of its first texture, share)], in one: the first shell of each, then the second and so on.
    The part of the shares that is missing is of levels without a sky."""
    out, layers = [], max((len(shells) for shells, _first, _share in skies), default=0)
    # Skies may differ in having a sun, which stands before the last shell.
    rows = [([*shells[:-1], *[None] * (layers - len(shells)), *shells[-1:]], first, share) for shells, first, share in skies]
    for layer in range(layers):
        covered = 1 - sum(share for _shells, _first, share in skies)
        for shells, first, share in rows:
            shell = shells[layer]
            covered += share
            if shell is None:
                continue
            if shell.get("stars"):
                out.append(dict(shell, stars=_stars(shell["stars"], first, share)))
                continue
            part = share if shell["blend"] else share / max(covered, 1e-9)
            if part < 1 - 1e-6:
                colours = shell["colours"].copy()
                colours[:, 3] *= part
                shell = dict(shell, colours=colours)
            out.append(shell)
    return out


def _stars(at, first, share):
    def moved(seconds):
        found = at(seconds)
        colours = np.array(found["colours"], float)
        colours[:, 3] *= share
        return dict(found, colours=colours, textures=np.asarray(found["textures"]) + first)
    return moved
