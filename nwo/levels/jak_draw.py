"""The scenery of a Jak and Daxter level, drawn as ``vertex_lit.draw_models`` does and in the same order, but from a list made ready beforehand.

A level has hundreds of draws and the whole world thousands, each a texture of one model, so what is looked up for a draw counts. ``Ready`` holds
that for every row of the viewport's draw list, with the sphere around its triangles (``nwo.games.jak.scene.spheres``), and one array operation
finds the draws in the picture. The models of the scenery have one instance in its own place, and nothing of them moves by itself. What the level
places (``nwo.games.jak.objects``) has its light from the mood instead, and ``vertex_lit.draw_models`` draws it.
"""
from __future__ import annotations

import ctypes
import math

import numpy as np

from nwo.levels import level_motion, sway

FAINTEST = 4.0               # pixels across, under which all objects of one model in the one world are left out
SMALLEST = 1.5               # pixels across, under which a draw of the one world is left out


class Ready:
    """The draw list ``drawn`` made ready; ValueError when something in it asks for ``vertex_lit.draw_models``."""

    def __init__(self, view, drawn):
        from nwo.levels.vertex_lit import SOLID
        self.of, self.models, self.draws = drawn, [], []
        numbers, spheres, solid, soft, owner = {}, [], [], [], []
        placed = {}
        for key, model, (first, count), groups in drawn:
            if model.get("mood"):
                placed.setdefault(id(model), (model, tuple(model["path"].split("/")[:2]), groups, []))[3].append((key, model, (first, count), groups))
                continue
            light, entry = model.get("rows"), view._materials.get(key[0]) or {}
            if light is None:
                continue
            flags = entry.get("vertex_lit") or {}
            if model.get("motion") or model.get("fades") or len(groups) != 1 or groups[0][1] != 1 or groups[0][2] or any(
                    flags.get(name) for name in ("metal", "second", "slide")) or entry.get("slide"):
                raise ValueError("not plain scenery")
            if id(model) not in numbers:
                numbers[id(model)] = len(self.models)
                self.models.append((model, groups[0], tuple(model["path"].split("/")[:2])))
            number = len(self.draws)
            owner.append(numbers[id(model)])
            spheres.append((model.get("batch_spheres") or {}).get((first, count), (0.0, 0.0, 0.0, math.inf)))
            state = (1 if flags.get("opaque") else 0, flags.get("blend", 0), flags.get("cut", 0.0), flags.get("solid", SOLID), bool(flags.get("after")))
            self.draws.append((owner[-1], entry, state, count * 3, ctypes.c_void_p(first * 12)))
            solid.append(number)
            if light["soft"] and not (flags.get("opaque") or flags.get("cut")) or flags.get("soft"):
                soft.append(number)
        self.owner, self.spheres = np.array(owner, np.int64), np.array(spheres, np.float64).reshape(-1, 4)
        self.passes = (0, np.array(solid, np.int64)), (1, np.array(soft, np.int64))

        # The objects: (model, (zone, level), its groups, its rows of the draw list), and where all of their instances start.
        self.placed, moods = list(placed.values()), [row[0]["mood"] for row in placed.values()]
        self.places = np.concatenate([mood["places"] for mood in moods]) if moods else np.zeros((0, 3))
        self.starts = np.cumsum([0, *(len(mood["places"]) for mood in moods)])[:-1]
        self.sizes = np.array([mood["size"] for mood in moods])

    def in_picture(self, counts, resting=frozenset(), smallest=None):
        """The rows of the objects to draw. ``counts``: {instance buffer: instances in the picture}; the others as for ``seen``, by the nearest
        instance of a model."""
        shown = np.ones(len(self.placed), bool)
        if smallest is not None and len(shown):
            eye, size = smallest
            shown = self.sizes >= size * np.sqrt(np.minimum.reduceat(((self.places - eye) ** 2).sum(1), self.starts))
        return [row for number in np.flatnonzero(shown).tolist() for _model, name, groups, rows in self.placed[number:number + 1]
                if name not in resting and any(counts.get(group[0], group[1]) for group in groups) for row in rows]

    def seen(self, planes, resting=frozenset(), smallest=None):
        """Which draws can be in the picture: by the camera's ``planes``, by the (zone, level) of its model, and by its size with ``smallest``,
        (the camera's place, metres across at a metre's distance)."""
        shown = np.array([name not in resting for _model, _group, name in self.models], bool)[self.owner]
        middles, radii = self.spheres[:, :3], self.spheres[:, 3]
        shown &= (middles @ planes[:, :3].T + planes[:, 3] >= -(radii * 1.001 + 1e-3)[:, None]).all(axis=1)
        if smallest is not None:
            eye, size = smallest
            shown &= 2 * radii >= size * (np.linalg.norm(middles - eye, axis=1) - radii)
        return shown


def ready(view):
    """The ``Ready`` of what is loaded; None while a level loads and for one with other models."""
    if not view.__dict__.get("_loading_done") or view._pending_materials or view.__dict__.get("_material_queue"):
        return None
    held, drawn = view.world.setdefault("ready", {}), view._draw_list
    key = len(view._materials)
    if held.get("of") is not drawn or held.get("key") != key:
        rows = drawn if view.world.get("around") is None else sorted(drawn, key=lambda row: row[1]["path"])      # there level by level
        try:
            found = Ready(view, rows)
        except ValueError:
            found = None
        held.update(of=drawn, key=key, found=found)
    return held["found"]


def draw(view, found, shown, last=True):
    """Draw the ``shown`` of a ``Ready``, what writes depth and then the rest, and after the ``last`` the outline."""
    from nwo.levels import vertex_lit as lit
    from nwo.viewer.hig_effects import end_blend, set_blend
    from nwo.viewer.shading import INSTANCE_ATTRIBUTES
    gl, sh, ext = view._gl, view._shading, view._ext
    names = {name: at for name, at in INSTANCE_ATTRIBUTES.items() if name.startswith("aInst") or name == "aStaticPackedVector"}
    program, u = lit._program(view, "vertex_lit", lit.SCENERY_VERTEX, lit.SCENERY_FRAGMENT, names, lit.UNIFORMS + lit.SECOND_UNIFORMS + sway.UNIFORMS)
    sh.glUseProgram(program)
    for name, unit in (("uTex", 0), ("uRows", 1), ("uMotion", level_motion.UNIT), ("uSecondTex", lit.SECOND_UNIT), ("uPalette", lit.PALETTE_UNIT),
                       ("uLights", 0), ("uMetal", 0), ("uSecond", 0)):
        sh.glUniform1i(u[name], unit)
    sh.glUniform2f(u["uSlide"], 0.0, 0.0)
    sh.glUniform4f(u["uLightCentre"], 0.0, 0.0, 0.0, 0.0)
    lit.set_fog(view, u)
    lit.set_mood(view, u, None)
    view._begin_attributes()
    gl.glBlendFunc.argtypes, gl.glDepthMask.argtypes, gl.glDepthFunc.argtypes = [ctypes.c_uint] * 2, [ctypes.c_ubyte], [ctypes.c_uint]
    gl.glIsEnabled.restype, gl.glIsEnabled.argtypes = ctypes.c_ubyte, [ctypes.c_uint]
    culled = bool(gl.glIsEnabled(view.GL_CULL_FACE))
    gl.glPolygonMode(view.GL_FRONT_AND_BACK, view.GL_FILL)
    gl.glDisable(view.GL_CULL_FACE)   # the console draws both faces
    gl.glEnable(view.GL_BLEND)
    gl.glFrontFace(view.GL_CCW)
    set_blend(view, 0)
    bind, elements, flat, integer = gl.glBindTexture, ext["glDrawElementsInstanced"], view.GL_TEXTURE_2D, view.GL_UNSIGNED_INT
    triangles, unit0, draws, models = view.GL_TRIANGLES, view.GL_TEXTURE0, found.draws, found.models
    held_model = held_state = held_texture = None
    can = True
    try:
        sh.glActiveTexture(unit0)
        for soft, which in found.passes:
            sh.glUniform1i(u["uSoft"], soft)
            gl.glDepthMask(0 if soft else 1)
            for number in which[shown[which]].tolist():
                own, entry, state, count, offset = draws[number]
                if state != held_state:
                    old, held_state = held_state or (None,) * 5, state
                    opaque, blend, cut, solid, after = state
                    if blend != old[1]:
                        can = set_blend(view, blend)
                        sh.glUniform1i(u["uBlend"], blend)
                    if opaque != old[0]:
                        sh.glUniform1i(u["uOpaque"], opaque)
                    if cut != old[2]:
                        sh.glUniform1f(u["uCut"], cut)
                    if solid != old[3]:
                        sh.glUniform1f(u["uSolid"], solid)
                    if after != old[4]:
                        gl.glDepthFunc(lit.GL_LEQUAL if after else lit.GL_LESS)
                if not can:
                    continue
                if own != held_model:
                    held_model = own
                    model, group, _name = models[own]
                    light = model["rows"]
                    sh.glActiveTexture(unit0 + 1)
                    bind(flat, light["texture"])
                    sh.glUniform1i(u["uVertices"], light["vertices"])
                    sh.glUniform1i(u["uNumbers"], 1 if light.get("palette") else 0)
                    if light.get("palette"):
                        sh.glActiveTexture(unit0 + lit.PALETTE_UNIT)
                        bind(flat, light["palette"])
                    sh.glActiveTexture(unit0)
                    level_motion.bind(view, u, model)
                    ext["glBindVertexArray"](view._vao(model, group))
                texture = entry.get("_c")
                texture = texture[0] if texture else 0
                if texture != held_texture:
                    if not texture or not held_texture:
                        sh.glUniform1i(u["uHasTex"], 1 if texture else 0)
                    held_texture = texture
                    bind(flat, texture)
                elements(triangles, count, integer, offset, 1)
    finally:
        end_blend(view)
        gl.glDepthFunc(lit.GL_LESS)
        for unit in (lit.PALETTE_UNIT, 1, 0):
            sh.glActiveTexture(unit0 + unit)
            bind(flat, 0)
    view._bound_vao = view._front = None
    if last:
        lit.outline_selected(view)
    if culled:
        gl.glEnable(view.GL_CULL_FACE)
    view._end_attributes()
    sh.glUseProgram(0)


def prepare(view):
    """(the ``Ready``, which of its draws are shown, a row of the draw list for each model of those, the rows of the objects in the picture), or None for ``vertex_lit.draw_models``."""
    from nwo.levels.jak_ocean import native_eye
    from nwo.levels.jak_sparks import view_planes
    from nwo.levels.viewport import FOV_DEGREES
    found = ready(view)
    if found is None:
        return None
    around = view.world.get("around") is not None
    size = SMALLEST * 2 * math.tan(math.radians(FOV_DEGREES) / 2) / view.frame_size()[1]
    shown = found.seen(view_planes(view), view.world.get("resting", frozenset()), (native_eye(view), size) if around else None)
    placed = found.in_picture(view._cull_counts, view.world.get("resting", frozenset()), (native_eye(view), size * FAINTEST / SMALLEST) if around else None)
    return found, shown, [(None, found.models[number][0], None, None) for number in np.unique(found.owner[shown]).tolist()], placed
