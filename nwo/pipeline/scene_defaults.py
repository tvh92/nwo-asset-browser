"""Shared Blender scene defaults for scenes built from the game's assets.

Run inside Blender's Python console or with ``blender --background --python``.
``apply_new_scene_defaults`` is intended for a newly created scene.  It does
not invent a camera transform: an existing camera keeps its location,
rotation, lens, shift, constraints, and framing.  Use ``audit_scene`` before
touching a delivered/master scene.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional


# The shared review lighting (HDRI file and rotation, world strength, view transform, look, exposure) lives
# in assets/lighting/shared_lighting.json, so it can be replaced in one place.  Every scene
# records the values it was given (scene["shared_lighting"]); checks compare against that.
SHARED_LIGHTING_FILE = Path(__file__).resolve().parents[2] / "assets" / "lighting" / "shared_lighting.json"
_LIGHTING_KEYS = ("hdri", "hdri_rotation_x_degrees", "hdri_rotation_z_degrees", "world_strength", "view_transform", "look", "exposure", "gamma",
                  "use_compositing")
# Render Region padding (fractions of the model's own screen size): the longer screen axis gets the
# first value, the shorter axis the second.  A model taller than wide gets at least the side value
# horizontally, so the crop leaves breathing space beside it (the hand-widened npc_ryno_dealer.blend crop);
# a wider model keeps the long padding, since the minimum would only add empty space at its sides.
# Optional "game_tonemap" setting (run.py --tonemap game): in place of the file's view transform, the game's display
# chain as compositor nodes (nwo/pipeline/game_view_compositor.py) with an identity grade, as the model viewer's
# "Game (captured)" tonemap: the captured exposure on top of the file's, then the tone curve. The lighting is unchanged.
GAME_TONEMAP_GROUP = "RC PS4 Game View (compositor)"


def game_tonemap_stops(settings: Dict[str, Any]) -> float:
    """Compositor exposure (stops) of the game tonemap: the captured frame's multiplier plus the file's exposure."""
    view = json.loads((Path(__file__).resolve().parents[2] / "assets" / "game_view" / "rc_game_view.json").read_text(encoding="utf-8"))
    return math.log2(float(view["exposure_multiplier"])) + float(settings["exposure"])


REGION_PADDING_LONG = 0.10
REGION_PADDING_SHORT = 0.07
REGION_PADDING_SIDE = 0.25
# Build camera (Euler XYZ, degrees): a three-quarter view from the model's front right, 45 degrees round from the
# front and 10 degrees down. Every build keeps this angle and only dollies the camera along its view axis.
CAMERA_EULER_DEGREES = (80.0, 0.0, 45.0)


def load_shared_lighting(path: Optional[Any] = None) -> Dict[str, Any]:
    """Read the shared lighting file; relative "hdri" paths resolve beside that file."""
    path = Path(path or SHARED_LIGHTING_FILE).expanduser().resolve()
    raw = path.read_bytes()
    data = json.loads(raw.decode("utf-8"))
    missing = [k for k in _LIGHTING_KEYS if k not in data]
    if missing:
        raise ValueError("Shared lighting file %s lacks %s" % (path, missing))
    hdri = Path(data["hdri"]).expanduser()
    hdri = (hdri if hdri.is_absolute() else path.parent / hdri).resolve()
    if not hdri.is_file():
        raise FileNotFoundError("Shared HDRI not found: %s" % hdri)
    settings = {k: data[k] for k in _LIGHTING_KEYS}
    if data.get("hdri_sun") is not None:
        settings["hdri_sun"] = dict(data["hdri_sun"])
    settings.update(hdri_path=str(hdri), config_path=str(path), config_sha256=hashlib.sha256(raw).hexdigest())
    return settings


# HDRI sun split (shared_lighting.json "hdri_sun": {"cap": c, "visible_glossy": bool}). Review lighting, not game
# data. The world's HDRI is capped at c (per channel, every ray type) and the energy above the cap becomes one Sun
# lamp: its irradiance, colour and direction are integrated from the HDRI pixels (equirectangular solid angles, the
# world strength, the PS4 HDRI Rotation mapping), its angle twice the mean angular spread of those pixels (at least
# the real sun's 0.53 degrees). With visible_glossy false the lamp lights diffuse and casts shadows but leaves no
# mirror-like sun spots; the capped sky still reflects. With cast_shadow false (default true) the lamp casts no
# shadows, as the game's gallery viewer shows models without self-shadowing; the capped sky still occludes. The 1k Golden Gate HDRI keeps 99.9 % of its pixels below 2.2;
# its sun peaks near 9e4 and holds 55 % of the energy.
SUN_CAP_NODE = "PS4 HDRI sun cap"
REVIEW_SUN_NAME = "PS4 review HDRI sun"
REVIEW_SUN_ROLE = "review_hdri_sun"


def review_sun(obj: Any) -> bool:
    """True for the shared review lighting's HDRI sun lamp (part of the review lighting, not a separate light)."""
    return obj.get("lighting_role") == REVIEW_SUN_ROLE


def remove_review_sun(scene: Any) -> int:
    """Delete the review HDRI sun from a scene (game lighting paths replace the review lighting)."""
    import bpy  # type: ignore

    suns = [o for o in scene.objects if o.type == "LIGHT" and review_sun(o)]
    for obj in suns:
        data = obj.data
        bpy.data.objects.remove(obj, do_unlink=True)
        if data is not None and data.users == 0:
            bpy.data.lights.remove(data)
    return len(suns)


def world_hdri_nodes(world: Any) -> tuple:
    """(output, background, environment) of a world: Output <- Background <- [sun cap] <- Environment."""
    output = next(n for n in world.node_tree.nodes if n.type == "OUTPUT_WORLD" and n.is_active_output)
    background = output.inputs["Surface"].links[0].from_node
    environment = background.inputs["Color"].links[0].from_node
    if environment.name == SUN_CAP_NODE:
        environment = environment.inputs[0].links[0].from_node
    return output, background, environment


def hdri_sun_parameters(pixels: Any, width: int, height: int, cap: float, strength: float,
                        rotation_x: float, rotation_z: float) -> Dict[str, Any]:
    """The Sun lamp that carries an equirectangular HDRI's energy above ``cap`` (radians for the rotations).

    ``pixels`` is the flat RGBA float buffer (Blender order, bottom row first). Returns energy (peak-channel
    irradiance x world strength), colour (normalised RGB), the world-space direction toward the sun, the lamp angle
    (radians) and the pixel count. Blender's equirectangular lookup is u = -atan2(y, x) / 2pi + 0.5,
    v = atan2(z, hypot(x, y)) / pi + 0.5; the PS4 HDRI Rotation maps world to image as Rz(z) Rx(x)."""
    import numpy as np

    p = np.asarray(pixels, dtype=np.float64).reshape(height, width, 4)[:, :, :3]
    excess = np.clip(p - cap, 0.0, None)
    lat = ((np.arange(height) + 0.5) / height - 0.5) * math.pi
    d_omega = (2 * math.pi / width) * (math.pi / height) * np.cos(lat)[:, None]
    weight = excess.sum(2) * d_omega
    ys, xs = np.nonzero(weight > 0)
    if not len(xs):
        raise ValueError("HDRI has no pixel above the sun cap %g" % cap)
    irradiance = (excess * d_omega[:, :, None]).sum((0, 1)) * strength
    phi = ((xs + 0.5) / width - 0.5) * 2 * math.pi
    theta = ((ys + 0.5) / height - 0.5) * math.pi
    dirs = np.stack([np.cos(theta) * np.cos(phi), -np.cos(theta) * np.sin(phi), np.sin(theta)], 1)
    w = weight[ys, xs]
    image_dir = (dirs * w[:, None]).sum(0)
    image_dir /= np.linalg.norm(image_dir)
    spread = math.radians(float(np.average(np.degrees(np.arccos(np.clip(dirs @ image_dir, -1, 1))), weights=w)))
    cx, sx, cz, sz = math.cos(rotation_x), math.sin(rotation_x), math.cos(rotation_z), math.sin(rotation_z)
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]); rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    world_dir = (rz @ rx).T @ image_dir
    peak = float(irradiance.max())
    return dict(energy=peak, color=[float(c / peak) for c in irradiance], direction=[float(c) for c in world_dir],
                angle=max(math.radians(0.53), 2 * spread), pixels=int(len(xs)))


def _set_review_sun(scene: Any, image: Any, sun: Optional[Dict[str, Any]], strength: float,
                    rotation_x: float, rotation_z: float) -> None:
    import bpy  # type: ignore
    from mathutils import Vector  # type: ignore

    existing = [o for o in scene.objects if o.type == "LIGHT" and review_sun(o) and o.data.type == "SUN"]
    if not sun:
        remove_review_sun(scene)
        return
    width, height = image.size
    pixels = [0.0] * (width * height * 4)
    image.pixels.foreach_get(pixels)
    params = hdri_sun_parameters(pixels, width, height, float(sun["cap"]), strength, rotation_x, rotation_z)
    if existing:
        # Updated in place: review proofs snapshot scene objects and restore them afterwards.
        obj, data = existing[0], existing[0].data
        for extra in existing[1:]:
            bpy.data.objects.remove(extra, do_unlink=True)
    else:
        remove_review_sun(scene)
        data = bpy.data.lights.new(REVIEW_SUN_NAME, "SUN")
        obj = bpy.data.objects.new(REVIEW_SUN_NAME, data)
        scene.collection.objects.link(obj)
    data.energy, data.color, data.angle = params["energy"], params["color"], params["angle"]
    # Blender Sun rays travel along local -Z, away from the sun.
    obj.rotation_euler = (-Vector(params["direction"])).to_track_quat("-Z", "Y").to_euler()
    obj.visible_glossy = bool(sun.get("visible_glossy", False))
    data.use_shadow = bool(sun.get("cast_shadow", True))
    obj["lighting_role"] = REVIEW_SUN_ROLE
    obj["hdri_sun"] = json.dumps(dict(params, cap=float(sun["cap"])), sort_keys=True)
    obj.hide_select = True


def _recorded_lighting(scene: Any) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(scene["shared_lighting"])
    except (KeyError, TypeError, ValueError):
        return None


def check_shared_lighting(scene: Any, expected: Optional[Dict[str, Any]] = None) -> List[str]:
    """Mismatches between a scene and its lighting (recorded on the scene, else the shared file)."""
    import bpy  # type: ignore

    expected = expected or _recorded_lighting(scene) or load_shared_lighting()
    problems = []
    try:
        output, bg, env = world_hdri_nodes(scene.world)
        image = env.image if env.type == "TEX_ENVIRONMENT" else None
        problems.extend(_check_review_sun(scene, bg, expected))
        path = Path(bpy.path.abspath(image.filepath)).expanduser().resolve() if image else None
        if bg.type != "BACKGROUND" or abs(bg.inputs["Strength"].default_value - float(expected["world_strength"])) > 1e-5:
            problems.append("lighting.world_strength")
        # Scenes built before the rotation existed have no Mapping node, which is a zero rotation; records
        # from before the tilt have no X angle, which is a zero tilt.
        mapping = scene.world.node_tree.nodes.get("PS4 HDRI Rotation")
        rotation = tuple(mapping.inputs["Rotation"].default_value) if mapping is not None else (0.0, 0.0, 0.0)
        wanted = (math.radians(float(expected.get("hdri_rotation_x_degrees", 0.0))), 0.0,
                  math.radians(float(expected.get("hdri_rotation_z_degrees", 0.0))))
        if any(abs(a - b) > 1e-5 for a, b in zip(rotation, wanted)):
            problems.append("lighting.hdri_rotation")
        if image is None or path is None or str(path) != expected["hdri_path"] or tuple(image.size) == (0, 0):
            problems.append("lighting.hdri_file")
        elif not image.packed_file and image.get("shared_external_hdri_path") != str(path):
            problems.append("lighting.hdri_file")
    except (AttributeError, IndexError, KeyError, StopIteration):
        problems.append("lighting.hdri")
    view = scene.view_settings
    if expected.get("game_tonemap"):
        tree = getattr(scene, "compositing_node_group", None)
        node = tree.nodes.get(GAME_TONEMAP_GROUP) if tree is not None else None
        if (view.view_transform != "Raw" or view.look != "None" or abs(view.exposure) > 1e-5 or abs(view.gamma - 1.0) > 1e-5 or
                not scene.render.use_compositing or node is None or node.node_tree is None or
                node.node_tree.get("rc_grade") != "identity" or
                abs(node.inputs["Exposure (stops)"].default_value - game_tonemap_stops(expected)) > 1e-4):
            problems.append("colour_management.game_tonemap")
    elif hasattr(scene, "get") and scene.get("rcra_coverage"):   # Rift Apart additive light: the view is in the compositor
        from nwo.export.rcra_coverage import check_review
        problems += check_review(scene, expected)
    elif (view.view_transform != expected["view_transform"] or view.look != expected["look"] or
            abs(view.exposure - float(expected["exposure"])) > 1e-5 or abs(view.gamma - float(expected["gamma"])) > 1e-5 or
            bool(scene.render.use_compositing) != bool(expected["use_compositing"])):
        problems.append("colour_management.shared_view")
    if [o for o in scene.objects if o.type == "LIGHT" and not o.hide_render and not effect_light(o) and not review_sun(o)]:
        problems.append("lighting.separate_lights")
    return problems


def _check_review_sun(scene: Any, background: Any, expected: Dict[str, Any]) -> List[str]:
    """The HDRI sun split matches the expected lighting: cap node and lamp present with the recorded values, or neither."""
    sun = expected.get("hdri_sun")
    linked = background.inputs["Color"].links[0].from_node
    lamps = [o for o in scene.objects if o.type == "LIGHT" and review_sun(o)]
    if not sun:
        return ["lighting.hdri_sun"] if lamps or linked.name == SUN_CAP_NODE else []
    cap = float(sun["cap"])
    if (linked.name != SUN_CAP_NODE or linked.operation != "MINIMUM" or
            any(abs(v - cap) > 1e-6 for v in linked.inputs[1].default_value)):
        return ["lighting.hdri_sun"]
    if (len(lamps) != 1 or lamps[0].data.type != "SUN" or lamps[0].hide_render or
            bool(lamps[0].visible_glossy) != bool(sun.get("visible_glossy", False)) or
            bool(getattr(lamps[0].data, "use_shadow", True)) != bool(sun.get("cast_shadow", True))):
        return ["lighting.hdri_sun"]
    try:
        recorded = json.loads(lamps[0]["hdri_sun"])
    except (KeyError, TypeError, ValueError):
        return ["lighting.hdri_sun"]
    if abs(recorded.get("cap", -1) - cap) > 1e-6 or abs(lamps[0].data.energy - recorded["energy"]) > 1e-4 * max(1.0, recorded["energy"]):
        return ["lighting.hdri_sun"]
    return []
def effect_light(obj):
    """True for a holocon effect's point light (nwo/pipeline/holocon_effect.py: custom property holocon_effect = 'light'),
    which the scene audits accept beside the review lighting."""
    return obj.get("holocon_effect") == "light"


OUTPUT_WIDTH = 3840
OUTPUT_HEIGHT = 2560


def _set_if_present(obj: Any, name: str, value: Any) -> None:
    """Set a Blender property when it exists in the installed version."""
    if hasattr(obj, name):
        setattr(obj, name, value)


def _set_cycles_defaults(scene: Any) -> None:
    cycles = getattr(scene, "cycles", None)
    if cycles is None:
        return
    for name, value in {
        "samples": 96,
        "adaptive_threshold": 0.04,
        "max_bounces": 5,
        "diffuse_bounces": 2,
        "glossy_bounces": 2,
        "transmission_bounces": 4,
        "transparent_max_bounces": 6,
        "volume_bounces": 0,
        "use_light_tree": True,
    }.items():
        _set_if_present(cycles, name, value)


def _set_world_hdri(scene: Any, hdri_path: Optional[Path], strength: Optional[float] = None,
                    rotation_z_degrees: Optional[float] = None, rotation_x_degrees: Optional[float] = None,
                    sun: Optional[Dict[str, Any]] = None) -> None:
    if hdri_path is None:
        hdri_path = Path(load_shared_lighting()["hdri_path"])
    if strength is None:
        strength = float(load_shared_lighting()["world_strength"])
    if rotation_z_degrees is None:
        rotation_z_degrees = float(load_shared_lighting()["hdri_rotation_z_degrees"])
    if rotation_x_degrees is None:
        rotation_x_degrees = float(load_shared_lighting()["hdri_rotation_x_degrees"])
    hdri_path = Path(hdri_path).expanduser().resolve()
    if not hdri_path.is_file():
        raise FileNotFoundError("Shared HDRI not found: %s" % hdri_path)

    import bpy  # type: ignore

    world = scene.world or bpy.data.worlds.new("PS4 Gadget World")
    scene.world = world
    world.use_nodes = True
    nodes = world.node_tree.nodes
    links = world.node_tree.links
    background = nodes.get("Background") or nodes.new("ShaderNodeBackground")
    output = nodes.get("World Output") or nodes.new("ShaderNodeOutputWorld")
    environment = nodes.get("PS4 Golden Gate HDRI")
    if environment is None:
        environment = nodes.new("ShaderNodeTexEnvironment")
        environment.name = "PS4 Golden Gate HDRI"
    # Texture Coordinate -> Mapping -> Environment. The Mapping rotates the lookup direction (image
    # direction = Rz(z) . Rx(x) . world direction), so a positive Z value makes the light appear turned by
    # the opposite angle in world space: the same relative light as turning the model by +N degrees,
    # without rotating the model. The X angle tilts the whole sky (sun and horizon together) about world X.
    coords = nodes.get("PS4 HDRI Coordinates") or nodes.new("ShaderNodeTexCoord")
    coords.name = "PS4 HDRI Coordinates"
    mapping = nodes.get("PS4 HDRI Rotation") or nodes.new("ShaderNodeMapping")
    mapping.name = "PS4 HDRI Rotation"
    mapping.inputs["Rotation"].default_value = (math.radians(rotation_x_degrees), 0.0, math.radians(rotation_z_degrees))
    try:
        image = bpy.data.images.load(str(hdri_path), check_existing=True)
        environment.image = image
        image.filepath = str(hdri_path)
        image["shared_external_hdri_path"] = str(hdri_path)
    except (RuntimeError, OSError) as exc:
        raise RuntimeError("Could not load shared HDRI: %s" % hdri_path) from exc
    background.inputs["Strength"].default_value = strength
    # Remove only duplicate links into these sockets; leave unrelated nodes intact.
    for link in list(links):
        if link.to_node in (background, output, environment) and link.to_socket in (
            background.inputs.get("Color"), output.inputs.get("Surface"), environment.inputs.get("Vector")
        ):
            links.remove(link)
    links.new(coords.outputs["Generated"], mapping.inputs["Vector"])
    links.new(mapping.outputs["Vector"], environment.inputs["Vector"])
    cap = nodes.get(SUN_CAP_NODE)
    if sun:
        if cap is None:
            cap = nodes.new("ShaderNodeVectorMath")
            cap.name = cap.label = SUN_CAP_NODE
        cap.operation = "MINIMUM"
        cap.inputs[1].default_value = (float(sun["cap"]),) * 3
        links.new(environment.outputs["Color"], cap.inputs[0])
        links.new(cap.outputs["Vector"], background.inputs["Color"])
    else:
        if cap is not None:
            nodes.remove(cap)
        links.new(environment.outputs["Color"], background.inputs["Color"])
    links.new(background.outputs["Background"], output.inputs["Surface"])
    output.is_active_output = True
    _set_review_sun(scene, environment.image, sun, strength, math.radians(rotation_x_degrees), math.radians(rotation_z_degrees))


def pack_scene_images(scene: Any) -> Dict[str, Any]:
    """Pack every scene image, the shared review HDRI included, so the .blend opens anywhere (a moved file once lost
    its relative EXR path and rendered magenta). The HDRI keeps its absolute source path and the
    ``shared_external_hdri_path`` record, and its packed bytes are checked against the shared EXR."""
    import bpy  # type: ignore

    try:
        _output, _background, environment = world_hdri_nodes(scene.world)
        image = environment.image
    except (AttributeError, IndexError, KeyError, StopIteration) as exc:
        raise RuntimeError("HDRI world is missing its active Environment Texture") from exc
    if environment.type != "TEX_ENVIRONMENT" or image is None:
        raise RuntimeError("HDRI world is missing its active Environment Texture image")
    path = Path(bpy.path.abspath(image.filepath)).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError("Shared HDRI not found: %s" % path)
    bpy.ops.file.pack_all()
    if not image.packed_file:
        image.pack()
    if hashlib.sha256(bytes(image.packed_file.data)).hexdigest() != hashlib.sha256(path.read_bytes()).hexdigest():
        raise RuntimeError("Packed HDRI differs from the shared EXR: %s" % path)
    image.filepath = str(path)
    image["shared_external_hdri_path"] = str(path)
    return {"path": str(path), "packed": True}


def apply_new_scene_defaults(scene: Any = None, hdri_path: Optional[str] = None, configure_world: bool = True,
                             lighting: Optional[Any] = None, configure_gpu: bool = True) -> Any:
    """Apply repository defaults to a new/current scene and return the scene.

    Camera transforms are deliberately never changed.  If an active camera is
    present, only its projection type is normalized to perspective.
    ``configure_gpu=False`` leaves the OptiX denoisers, Cycles device and GPU
    preferences untouched (for files that are saved, not rendered).
    """
    import bpy  # type: ignore

    scene = scene or bpy.context.scene
    render = scene.render
    # Cycles is required for this project's delivery renderer.
    try:
        render.engine = "CYCLES"
    except (TypeError, ValueError) as exc:
        raise RuntimeError("Cycles render engine is unavailable in this Blender build") from exc
    render.resolution_x = OUTPUT_WIDTH
    render.resolution_y = OUTPUT_HEIGHT
    render.resolution_percentage = 100
    render.image_settings.file_format = "PNG"
    render.image_settings.color_mode = "RGBA"
    render.image_settings.compression = 100
    render.film_transparent = True
    # Render Region with Crop to Render Region: the region is the full frame unless a scene sets one.
    render.use_border = True
    render.use_crop_to_border = True
    _set_cycles_defaults(scene)
    cycles = scene.cycles
    _set_if_present(cycles, "use_adaptive_sampling", True)
    _set_if_present(cycles, "use_denoising", True)
    _set_if_present(cycles, "preview_samples", 32)
    _set_if_present(cycles, "use_preview_denoising", True)
    if configure_gpu:
        cycles.denoiser = "OPTIX"
        cycles.preview_denoiser = "OPTIX"
    _set_if_present(render, "use_persistent_data", True)
    if configure_gpu:
        _set_if_present(cycles, "device", "GPU")
    camera = getattr(scene, "camera", None)
    if camera is not None and getattr(camera, "type", None) == "CAMERA":
        camera.data.type = "PERSP"
    for obj in list(scene.objects):
        if getattr(obj, "type", None) == "LIGHT":
            bpy.data.objects.remove(obj, do_unlink=True)
    # Camera-to-View is an editor setting; apply it to open 3D viewports when
    # running interactively. It is absent in background mode.
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                _set_if_present(area.spaces.active, "lock_camera", True)
    if configure_gpu:
        _configure_optix_gpu(bpy)
    if configure_world:
        apply_shared_lighting(scene, lighting, hdri_path)
    return scene


def apply_shared_lighting(scene: Any, lighting: Optional[Any] = None, hdri_path: Optional[str] = None) -> Dict[str, Any]:
    """Apply the shared review lighting (a settings dict or a lighting-file path; default
    assets/lighting/shared_lighting.json) and record it on the scene.  hdri_path overrides only the HDRI file."""
    settings = dict(lighting) if isinstance(lighting, dict) else load_shared_lighting(lighting)
    if hdri_path:
        settings["hdri_path"] = str(Path(hdri_path).expanduser().resolve())
    _set_world_hdri(scene, Path(settings["hdri_path"]), float(settings["world_strength"]),
                    float(settings["hdri_rotation_z_degrees"]), float(settings["hdri_rotation_x_degrees"]),
                    settings.get("hdri_sun"))
    view = scene.view_settings
    view.view_transform = settings["view_transform"]
    view.look = settings["look"]
    view.exposure = float(settings["exposure"])
    view.gamma = float(settings["gamma"])
    scene.render.use_compositing = bool(settings["use_compositing"])
    if settings.get("game_tonemap"):
        from nwo.pipeline import game_view_compositor
        game_view_compositor.apply(scene, exposure_stops=game_tonemap_stops(settings), grade="identity")
    scene["shared_lighting"] = json.dumps(settings, sort_keys=True)
    return settings


def region_paddings(width_px: float, height_px: float, long_padding: float = REGION_PADDING_LONG,
                    short_padding: float = REGION_PADDING_SHORT, side_padding: float = REGION_PADDING_SIDE) -> tuple:
    """(pad_x, pad_y) fractions for a model box of ``width_px`` x ``height_px`` on screen.

    The longer screen axis (judged in pixels) takes ``long_padding``, the shorter takes ``short_padding``,
    and for a model taller than wide the horizontal padding is raised to at least ``side_padding``.  The camera fit and the Render
    Region both use this rule, so the axis that decides the camera distance is the one the crop pads."""
    if height_px >= width_px:  # taller than wide: vertical gets the long padding
        return max(short_padding, side_padding), long_padding
    return long_padding, short_padding


def padded_region(bounds: Any, pixel_size: Any, long_padding: float = REGION_PADDING_LONG,
                  short_padding: float = REGION_PADDING_SHORT, side_padding: float = REGION_PADDING_SIDE) -> tuple:
    """Render Region fractions (min_x, min_y, max_x, max_y) around a model box.

    ``bounds`` is (x0, y0, x1, y1) in normalised camera-frame coordinates (origin bottom-left).
    Each padding is a fraction of the model's own size on that screen axis (see ``region_paddings``).
    The result is clamped to the frame."""
    x0, y0, x1, y1 = (float(v) for v in bounds)
    width_px = (x1 - x0) * float(pixel_size[0])
    height_px = (y1 - y0) * float(pixel_size[1])
    pad_x, pad_y = region_paddings(width_px, height_px, long_padding, short_padding, side_padding)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half_w, half_h = (x1 - x0) * (1 + pad_x) / 2, (y1 - y0) * (1 + pad_y) / 2
    return (max(0.0, cx - half_w), max(0.0, cy - half_h), min(1.0, cx + half_w), min(1.0, cy + half_h))


# Marks a material of a visual effect the export added to the model (Rift Apart thrusters, holograms): scenes are framed on
# the model without it, since an effect can be many times the model's size.
EFFECT_PROPERTY = "rc_visual_effect"


def effect_vertices(obj: Any, mesh: Any) -> Any:
    """Which vertices of the evaluated ``mesh`` only visual-effect faces use (EFFECT_PROPERTY), as booleans; None when the
    object has no effect material."""
    import numpy as np  # type: ignore

    marked = [slot.material is not None and bool(slot.material.get(EFFECT_PROPERTY)) for slot in obj.material_slots]
    if not any(marked) or not len(mesh.polygons):
        return None
    slots, sizes = np.empty(len(mesh.polygons), np.int32), np.empty(len(mesh.polygons), np.int32)
    mesh.polygons.foreach_get("material_index", slots)
    mesh.polygons.foreach_get("loop_total", sizes)
    corners = np.empty(len(mesh.loops), np.int32)
    mesh.loops.foreach_get("vertex_index", corners)
    effect = np.repeat(np.array(marked)[np.clip(slots, 0, len(marked) - 1)], sizes)
    used = np.zeros(len(mesh.vertices), bool)
    used[corners[~effect]] = True
    out = np.zeros(len(mesh.vertices), bool)
    out[corners[effect]] = True
    return out & ~used


def framed_bounds(frame: Any, depth: Any, effect: Any) -> Any:
    """(left, bottom, right, top) of the Render Region's contents: the model's points, and the visual effects' as far as
    the frame shows them. ``frame``: N x 2 frame coordinates, ``depth``: their clip w, ``effect``: which are effects."""
    import numpy as np  # type: ignore

    model = frame[~effect]
    shown = frame[effect & (depth > 0)]
    parts = [model] if len(model) else []
    if len(shown):
        parts.append(np.clip(shown, 0.0, 1.0))
    points = np.vstack(parts)
    lo, hi = points.min(axis=0), points.max(axis=0)
    return lo[0], lo[1], hi[0], hi[1]


def fit_render_region(scene: Any, long_padding: float = REGION_PADDING_LONG,
                      short_padding: float = REGION_PADDING_SHORT) -> Dict[str, Any]:
    """Set the Render Region (with Crop to Render Region on) around the visible meshes as seen
    through the scene camera, plus padding.  Only ``render.border_*`` changes; the camera is untouched.

    The mesh vertices are evaluated at the scene's current frame, so animated clips that move
    outside this region will be cropped; frame the region on the clip's own frame if needed.
    Mesh-less diagnostic rigs keep the full frame and receive an explicit receipt."""
    import bpy  # type: ignore
    import numpy as np  # type: ignore

    camera = getattr(scene, "camera", None)
    if camera is None or camera.type != "CAMERA":
        raise RuntimeError("Render Region fitting needs a scene camera")
    render = scene.render
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    projection = camera.calc_matrix_camera(depsgraph, x=render.resolution_x, y=render.resolution_y)
    to_clip = np.array(projection @ camera.matrix_world.inverted())
    clip_points, effects = [], []
    for obj in scene.objects:
        if obj.type != "MESH" or obj.hide_render:
            continue
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        try:
            co = np.empty(len(mesh.vertices) * 3, dtype=np.float64)
            mesh.vertices.foreach_get("co", co)
            effect = effect_vertices(obj, mesh)
        finally:
            evaluated.to_mesh_clear()
        if co.size == 0:
            continue
        co = np.c_[co.reshape(-1, 3), np.ones(co.size // 3)]
        clip_points.append(co @ (to_clip @ np.array(evaluated.matrix_world)).T)
        effects.append(np.zeros(len(co), bool) if effect is None else effect)
    if not clip_points:
        # Mesh-less diagnostic rigs keep the joint-fitted camera from the builder.
        render.use_border = True
        render.use_crop_to_border = True
        render.border_min_x = render.border_min_y = 0.0
        render.border_max_x = render.border_max_y = 1.0
        return {"status": "full_frame_no_visible_mesh", "model_bounds": None,
                "region": [0.0, 0.0, 1.0, 1.0], "padding_long": long_padding,
                "padding_short": short_padding,
                "reason": "No visible mesh; preserving the diagnostic rig camera and full frame"}
    clip = np.vstack(clip_points)
    effect = np.concatenate(effects)
    if effect.all():   # nothing but effects: they are the model
        effect[:] = False
    if np.any(clip[~effect, 3] <= 0):
        raise RuntimeError("Model vertices lie behind the scene camera; set the Render Region by hand")
    depth = np.where(clip[:, 3] > 0, clip[:, 3], 1.0)
    frame = (clip[:, :2] / depth[:, None] + 1) / 2  # normalised, origin bottom-left, as Blender's border
    bounds = framed_bounds(frame, clip[:, 3], effect)
    region = padded_region(bounds, (render.resolution_x, render.resolution_y), long_padding, short_padding)
    render.use_border = True
    render.use_crop_to_border = True
    render.border_min_x, render.border_min_y, render.border_max_x, render.border_max_y = region
    return {"model_bounds": [float(v) for v in bounds], "region": [float(v) for v in region],
            "padding_long": long_padding, "padding_short": short_padding}


# --- Render size -------------------------------------------------------------------------------
# Every delivered render is at 100 % of the output resolution. Resolution X/Y and the Render Region
# fractions are fitted once, so the render keeps the full pixel size.
RENDER_PERCENTAGE = 100


def fit_render_size(scene: Any) -> Dict[str, Any]:
    """Set ``render.resolution_percentage`` to RENDER_PERCENTAGE and return the receipt."""
    scene.render.resolution_percentage = RENDER_PERCENTAGE
    return {"status": "full_size", "resolution_percentage": RENDER_PERCENTAGE}


def hull_2d(xy: Any) -> Any:
    """Indices of the vertices of the convex hull of the N x 2 points ``xy`` (collinear edge points left out).

    Pure numpy.  Points strictly inside the polygon of the extremes in 16 directions cannot be hull vertices and are
    dropped first (Akl-Toussaint), so the monotone chain only walks the few points near the outline."""
    import numpy as np  # type: ignore

    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    if len(xy) <= 3:
        return np.arange(len(xy))
    angles = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
    extremes = np.argmax(xy @ np.stack([np.cos(angles), np.sin(angles)]), axis=0)
    corners = list(dict.fromkeys(int(i) for i in extremes))   # counter-clockwise around the outline
    candidates = np.arange(len(xy))
    if len(corners) >= 3:
        scale = max(float(np.ptp(xy, axis=0).max()), 1e-300)
        inside = np.ones(len(xy), dtype=bool)
        for a, b in zip(corners, corners[1:] + corners[:1]):
            edge = xy[b] - xy[a]
            rel = xy - xy[a]
            inside &= edge[0] * rel[:, 1] - edge[1] * rel[:, 0] > 1e-9 * scale * scale
        candidates = np.flatnonzero(~inside)
    order = candidates[np.lexsort((xy[candidates, 1], xy[candidates, 0]))]
    points = xy[order].tolist()

    def chain(indices: Any) -> list:
        kept: list = []
        for i in indices:
            px, py = points[i]
            while len(kept) >= 2:
                (ax, ay), (bx, by) = points[kept[-2]], points[kept[-1]]
                if (bx - ax) * (py - ay) - (by - ay) * (px - ax) > 0:
                    break
                kept.pop()
            kept.append(i)
        return kept

    lower, upper = chain(range(len(points))), chain(range(len(points) - 1, -1, -1))
    return np.unique(order[lower[:-1] + upper[:-1]] if len(points) > 1 else order)


def framing_points(points: Any, rotation: Any) -> Any:
    """The subset of the N x 3 world ``points`` that decides every camera fit at this camera ``rotation``.

    A point's frame coordinate is cam_x / cam_z (cam_y / cam_z vertically) in camera space, plus a shift: a linear-
    fractional function of the point, whose extremes over a point set are reached at vertices of the convex hull of its
    (cam_x, cam_z) or (cam_y, cam_z) pairs. Moving the camera without turning it shifts those pairs by a constant, so
    the hull vertices stay the deciding points for every camera location: fits on them equal fits on all points.
    A skinned character with fur shells has hundreds of thousands of vertices and a few hundred such points."""
    import numpy as np  # type: ignore

    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(points) <= 64:
        return points
    cam = points @ np.asarray(rotation, dtype=np.float64)
    keep = np.union1d(hull_2d(cam[:, [0, 2]]), hull_2d(cam[:, [1, 2]]))
    return points[keep]


def camera_distance_for_fill(points: Any, centre: Any, rotation: Any, projection: Any, axis: int, fill: float) -> float:
    """Distance from ``centre`` along the camera's back axis (its +Z) at which ``points`` span ``fill``
    of the frame on ``axis`` (0 = horizontal, 1 = vertical).

    Pure numpy.  ``rotation`` is the camera's 3x3 world rotation (columns: right, up, back) and
    ``projection`` its 4x4 projection matrix.  The span shrinks as the camera moves away, so a
    bisection finds the nearest distance that keeps every point inside the frame."""
    import numpy as np  # type: ignore

    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    centre = np.asarray(centre, dtype=np.float64)
    rotation = np.asarray(rotation, dtype=np.float64)
    proj = np.asarray(projection, dtype=np.float64)
    back = rotation[:, 2]
    rel = points - centre
    scale = max(float(np.ptp(rel, axis=0).max()), 1e-6)
    ones = np.ones((len(rel), 1))

    def span(distance: float) -> float:
        cam = (rel - back * distance) @ rotation  # points in camera space, camera at centre + back * distance
        clip = np.c_[cam, ones] @ proj.T
        if np.any(clip[:, 3] <= 1e-9):  # a point is at or behind the camera
            return float("inf")
        ndc = (clip[:, :2] / clip[:, 3:4] + 1) / 2
        return float(ndc[:, axis].max() - ndc[:, axis].min())

    low = float((rel @ back).max()) + 1e-6 * scale  # nearest distance with every point in front
    high = low + scale
    for _ in range(64):
        if span(high) <= fill:
            break
        high = low + 2 * (high - low)
    else:
        raise RuntimeError("Could not frame the model on axis %d at fill %.3f" % (axis, fill))
    for _ in range(200):
        middle = (low + high) / 2
        if not low < middle < high:  # the bracket is down to adjacent floats: more steps change nothing
            break
        if span(middle) > fill:
            low = middle
        else:
            high = middle
    return high


def visible_mesh_points(scene: Any) -> Any:
    """World-space vertices of the visible meshes at the scene's current frame, as an N x 3 array, without a model's visual
    effects (EFFECT_PROPERTY) unless it has nothing else."""
    import bpy  # type: ignore
    import numpy as np  # type: ignore

    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    chunks, effects = [], []
    for obj in scene.objects:
        if obj.type != "MESH" or obj.hide_render:
            continue
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        try:
            co = np.empty(len(mesh.vertices) * 3, dtype=np.float64)
            mesh.vertices.foreach_get("co", co)
            effect = effect_vertices(obj, mesh)
        finally:
            evaluated.to_mesh_clear()
        if co.size:
            world = np.c_[co.reshape(-1, 3), np.ones(co.size // 3)] @ np.array(evaluated.matrix_world).T
            chunks.append(world[:, :3])
            effects.append(np.zeros(len(world), bool) if effect is None else effect)
    if not chunks:
        return np.empty((0, 3))
    points, effect = np.vstack(chunks), np.concatenate(effects)
    return points if effect.all() else points[~effect]


def frame_camera_zoom(scene: Any, points: Any = None) -> Dict[str, Any]:
    """Set the scene camera to the reference angle (CAMERA_EULER_DEGREES) and dolly it along its
    view axis so the model, plus the Render Region padding, exactly reaches the frame edge on one axis.

    The padding per axis comes from ``region_paddings`` on the projected box, the same rule the crop
    uses; the axis that needs the larger distance is the one that touches the frame, so the render is
    as large as the model allows (neither axis left with slack).  The camera is slid sideways to centre
    the model on screen and the distance is refitted at that position, repeated until both settle.
    ``points`` defaults to the visible mesh vertices.  The camera's lens and sensor are unchanged; only
    its rotation and location are set.  Call ``fit_render_region`` afterwards to crop."""
    import bpy  # type: ignore
    import numpy as np  # type: ignore

    camera = getattr(scene, "camera", None)
    if camera is None or camera.type != "CAMERA":
        raise RuntimeError("Camera zoom needs a scene camera")
    if points is None:
        points = visible_mesh_points(scene)
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if not len(points):
        raise RuntimeError("No model points to frame the camera on")
    camera.rotation_euler = tuple(math.radians(v) for v in CAMERA_EULER_DEGREES)
    bpy.context.view_layer.update()
    rotation = np.array(camera.matrix_world.to_3x3())
    render = scene.render
    depsgraph = bpy.context.evaluated_depsgraph_get()
    projection = np.array(camera.calc_matrix_camera(depsgraph, x=render.resolution_x, y=render.resolution_y))
    centre = (points.min(axis=0) + points.max(axis=0)) / 2
    points = framing_points(points, rotation)   # the same fit, on the few points that decide it
    right, up, back = rotation[:, 0], rotation[:, 1], rotation[:, 2]
    pixels = np.array([render.resolution_x, render.resolution_y], dtype=np.float64)

    def projected(location: Any) -> Any:
        # Model vertices in -1..1 clip-space units (frame edges at -1 and 1) seen from ``location``.
        cam = (points - location) @ rotation
        clip = np.c_[cam, np.ones(len(cam))] @ projection.T
        return clip[:, :2] / clip[:, 3:4]

    pads = (REGION_PADDING_SIDE, REGION_PADDING_LONG)
    lateral = np.zeros(3)  # sideways slide of the optical axis that centres the model on screen
    for _ in range(12):
        axis_point = centre + lateral
        horizontal = camera_distance_for_fill(points, axis_point, rotation, projection, 0, 1.0 / (1.0 + pads[0]))
        vertical = camera_distance_for_fill(points, axis_point, rotation, projection, 1, 1.0 / (1.0 + pads[1]))
        distance = max(horizontal, vertical)
        location = axis_point + back * distance
        ndc = projected(location)
        offset = (ndc.min(axis=0) + ndc.max(axis=0)) / 2
        size = (ndc.max(axis=0) - ndc.min(axis=0)) / 2 * pixels  # model size in pixels, as the crop measures it
        settled = region_paddings(float(size[0]), float(size[1]))
        if settled == pads and np.allclose(offset, 0.0, atol=1e-6):
            break
        pads = settled
        lateral = lateral + right * (offset[0] * distance / projection[0, 0]) + up * (offset[1] * distance / projection[1, 1])
    dominant = "horizontal" if horizontal >= vertical else "vertical"
    fill = 1.0 / (1.0 + pads[0 if dominant == "horizontal" else 1])
    camera.location = tuple(float(v) for v in location)
    bpy.context.view_layer.update()
    return {"dominant_axis": dominant, "distance": float(distance), "padding": [float(v) for v in pads],
            "fill": fill,
            "location": [float(v) for v in camera.location],
            "rotation_degrees": [float(v) for v in CAMERA_EULER_DEGREES],
            "screen_centre_offset": [float(v) for v in offset]}


def _configure_optix_gpu(bpy: Any) -> None:
    """Select the OptiX GPU for Cycles without saving user preferences."""
    try:
        import addon_utils  # type: ignore
        addon_utils.enable("cycles", default_set=False, persistent=False)
        preferences = bpy.context.preferences.addons["cycles"].preferences
        preferences.compute_device_type = "OPTIX"
        preferences.get_devices()
        devices = getattr(preferences, "devices", ())
        optix_devices = [device for device in devices if getattr(device, "type", "") == "OPTIX"]
        if not optix_devices:
            raise RuntimeError("No OptiX GPU device is available")
        for device in devices:
            device.use = getattr(device, "type", "") == "OPTIX"
    except (KeyError, RuntimeError, TypeError, ValueError) as exc:
        raise RuntimeError("Could not configure the Cycles OptiX GPU") from exc


def _lighting_file_differs(recorded: Dict[str, Any], selected: Optional[Dict[str, Any]] = None) -> bool:
    """Compare a scene record with the current selected file; an explicit HDRI override is part of the selection."""
    current = load_shared_lighting(selected.get("config_path") if selected else None)
    keys = _LIGHTING_KEYS + ("hdri_path", "hdri_sun")
    if selected is None:   # the file alone: the run's game_tonemap choice is not part of it
        return any(recorded.get(key) != current.get(key) for key in keys)
    return (not selected.get("config_path") or selected.get("config_path") != current.get("config_path") or
            selected.get("config_sha256") != current.get("config_sha256") or
            any(recorded.get(key) != selected.get(key) for key in keys + ("game_tonemap", "config_path", "config_sha256")))


def audit_scene(scene: Any = None, check_gpu: bool = True,
                selected_lighting: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Return a read-only snapshot of relevant defaults and camera state.

    ``check_gpu=False`` skips the process-level OptiX device preferences (not saved in
    the .blend) for a process that never renders; the saved Cycles settings are still checked.
    ``selected_lighting`` is the settings loaded by an intentional ``--lighting-config`` (and optional
    ``--hdri`` override). Without it, drift is checked against this checkout's default shared file.
    """
    import bpy  # type: ignore

    scene = scene or bpy.context.scene
    render = scene.render
    camera = getattr(scene, "camera", None)
    cycles = getattr(scene, "cycles", None)
    gpu = {"compute_device_type": None, "devices": []}
    try:
        preferences = bpy.context.preferences.addons["cycles"].preferences
        gpu["compute_device_type"] = getattr(preferences, "compute_device_type", None)
        gpu["devices"] = [
            {"name": getattr(device, "name", ""), "type": getattr(device, "type", ""),
             "use": getattr(device, "use", None)}
            for device in getattr(preferences, "devices", ())
        ]
    except (KeyError, AttributeError):
        pass
    result = {
        "engine": render.engine,
        "resolution": (render.resolution_x, render.resolution_y, render.resolution_percentage),
        "file_format": render.image_settings.file_format,
        "color_mode": render.image_settings.color_mode,
        "png_compression": render.image_settings.compression,
        "film_transparent": render.film_transparent,
        "use_border": render.use_border,
        "use_crop_to_border": render.use_crop_to_border,
        "render_use_persistent_data": getattr(render, "use_persistent_data", None),
        "cycles": None if cycles is None else {
            "device": getattr(cycles, "device", None),
            "samples": getattr(cycles, "samples", None),
            "adaptive_threshold": getattr(cycles, "adaptive_threshold", None),
            "use_adaptive_sampling": getattr(cycles, "use_adaptive_sampling", None),
            "use_denoising": getattr(cycles, "use_denoising", None),
            "preview_samples": getattr(cycles, "preview_samples", None),
            "use_preview_denoising": getattr(cycles, "use_preview_denoising", None),
            "denoiser": cycles.denoiser,
            "preview_denoiser": cycles.preview_denoiser,
            "max_bounces": getattr(cycles, "max_bounces", None),
            "diffuse_bounces": getattr(cycles, "diffuse_bounces", None),
            "glossy_bounces": getattr(cycles, "glossy_bounces", None),
            "transmission_bounces": getattr(cycles, "transmission_bounces", None),
            "transparent_max_bounces": getattr(cycles, "transparent_max_bounces", None),
            "volume_bounces": getattr(cycles, "volume_bounces", None),
            "use_light_tree": getattr(cycles, "use_light_tree", None),
        },
        "camera": None if camera is None else {
            "name": camera.name,
            "matrix_world": [tuple(row) for row in camera.matrix_world],
            "constraints": [(c.name, c.type) for c in camera.constraints],
            "type": camera.data.type,
            "location": tuple(camera.location),
            "rotation_euler": tuple(camera.rotation_euler),
            "lens": camera.data.lens,
            "shift_x": camera.data.shift_x,
            "shift_y": camera.data.shift_y,
        },
        "world": None if scene.world is None else scene.world.name,
        "gpu": gpu,
    }
    expected = {
        "engine": "CYCLES",
        "resolution": (OUTPUT_WIDTH, OUTPUT_HEIGHT, RENDER_PERCENTAGE),
        "file_format": "PNG",
        "color_mode": "RGBA",
        "png_compression": 100,
        "film_transparent": True,
        "use_border": True,
        "use_crop_to_border": True,
        "render_use_persistent_data": True,
    }
    result["mismatches"] = [key for key, value in expected.items() if result.get(key) != value]
    if cycles is None:
        result["mismatches"].append("cycles")
    else:
        from nwo.pipeline.holocard_effect import FAMILY as HOLOCARD_FAMILY
        from nwo.pipeline.holocon_effect import FAMILY as HOLOCON_FAMILY
        holocon_raised = scene.get(HOLOCON_FAMILY) is not None or scene.get(HOLOCARD_FAMILY) is not None
        for key, value in {
            "device": "GPU", "samples": 96, "adaptive_threshold": 0.04,
            "use_adaptive_sampling": True, "use_denoising": True,
            "preview_samples": 32, "use_preview_denoising": True,
            "denoiser": "OPTIX", "preview_denoiser": "OPTIX",
            "max_bounces": 5, "diffuse_bounces": 2, "glossy_bounces": 2,
            "transmission_bounces": 4, "transparent_max_bounces": 6,
            "volume_bounces": 0, "use_light_tree": True,
        }.items():
            actual = result["cycles"].get(key)
            if key == "adaptive_threshold":
                matches = actual is not None and abs(actual - value) < 1e-5
            elif key == "transparent_max_bounces" and holocon_raised:
                # a holocon's or holocard's stacked quads raise this limit (nwo/pipeline/holocon_effect.py,
                # holocard_effect.py): accept it, never lower
                matches = actual is not None and actual >= value
            else:
                matches = actual == value
            if not matches:
                result["mismatches"].append("cycles." + key)
    if check_gpu:
        if result["gpu"].get("compute_device_type") != "OPTIX":
            result["mismatches"].append("gpu.compute_device_type")
        if not any(device.get("type") == "OPTIX" and device.get("use") for device in result["gpu"]["devices"]):
            result["mismatches"].append("gpu.optix_device")
        if any(device.get("type") != "OPTIX" and device.get("use") for device in result["gpu"]["devices"]):
            result["mismatches"].append("gpu.non_optix_device_enabled")
    if camera is None or camera.data.type != "PERSP":
        result["mismatches"].append("camera.perspective")
    # A holocon's own light is part of its effect; the review HDRI sun is part of the shared lighting (checked there).
    lights = [o for o in scene.objects if o.type == "LIGHT" and not effect_light(o) and not review_sun(o)]
    authorised_novalis_sun = (scene.get("lighting_source") == "novalis_game_reflection_probe_plus_atmosphere_sun" and
        len(lights) == 1 and lights[0].data.type == "SUN" and
        lights[0].get("lighting_role") == "novalis_atmosphere_sun")
    veldin = scene.get("lighting_source") == "veldin_capture"
    authorised_veldin_key = (veldin and len(lights) == 1 and lights[0].data.type == "SUN" and
        lights[0].get("lighting_role") == "veldin_captured_key_light")
    if lights and not (authorised_novalis_sun or authorised_veldin_key):
        result["mismatches"].append("lighting.separate_lights")
    try:
        output, bg, env = world_hdri_nodes(scene.world)
        if veldin:
            # Captured Veldin look (nwo/pipeline/game_look.py): fitted ambient world,
            # captured key light and the RC PS4 Game view transform.
            valid = (bg.type == "BACKGROUND" and abs(bg.inputs["Strength"].default_value - 1.0) < 1e-5 and
                     scene.world.name.startswith("Veldin captured") and
                     scene.view_settings.view_transform == "Raw" and scene.render.use_compositing and
                     scene.compositing_node_group is not None and
                     scene.compositing_node_group.nodes.get("RC PS4 Game View (compositor)") is not None)
            if not valid:result["mismatches"].append("lighting.veldin_capture")
        elif scene.get("lighting_source") in {"novalis_game_reflection_probe", "novalis_game_reflection_probe_plus_atmosphere_sun"}:
            strength = scene.get("lighting_world_strength")
            valid = (bg.type == "BACKGROUND" and strength == 1.0 and
                abs(bg.inputs["Strength"].default_value - 1.0) < 1e-5 and
                env.type == "TEX_ENVIRONMENT" and env.image and env.image.packed_file and
                env.image.get("source_probe_sha256") == scene.get("lighting_probe_sha256") and
                env.image.get("lighting_region") == scene.get("lighting_region"))
            if not valid:result["mismatches"].append("lighting.game_probe")
        else:
            # Shared review lighting: compare with what the scene recorded (else the shared file).
            result["mismatches"].extend(m for m in check_shared_lighting(scene, selected_lighting)
                                        if m not in result["mismatches"])
            recorded = _recorded_lighting(scene)
            if recorded is not None and _lighting_file_differs(recorded, selected_lighting):
                result["mismatches"].append("lighting.differs_from_current_shared_file")
    except (AttributeError, IndexError, KeyError, StopIteration):
        result["mismatches"].append("lighting.hdri")
    return result
