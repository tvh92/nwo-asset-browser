"""Blender nodes of a forward program's own light (nwo.games.rcra.own_ambient): the amoeboids' slime.

Runs inside Blender only (``bpy``). ``add_own_ambient`` puts the shared group GROUP beside a material's game BRDF. The group
reads the scene's world directly (the program reads its probe, not the models around it), so it stays a plain Diffuse BSDF
until ``bind_world`` gives it the world's environment image: a .blend without a scene has no world to read.
"""
import math

import bpy  # type: ignore
import numpy as np  # type: ignore

from nwo.games.rcra.own_ambient import THROUGH, irradiance_coefficients

GROUP = 'RC RA Own ambient light'
VERSION = 1
SAMPLE_ROWS = 128   # rows of the environment read for its irradiance


class _Nodes:
    """Node building in one tree; a value is a socket or a number."""

    def __init__(self, tree):
        self.nodes, self.links, self.count = tree.nodes, tree.links, 0

    def new(self, kind, **settings):
        node = self.nodes.new(kind)
        for name, value in settings.items():
            setattr(node, name, value)
        node.location = (self.count % 12 * 190, -(self.count // 12) * 260)
        self.count += 1
        return node

    def feed(self, value, socket):
        if isinstance(value, bpy.types.NodeSocket):
            self.links.new(value, socket)
        else:
            socket.default_value = value

    def math(self, operation, *args):
        node = self.new('ShaderNodeMath', operation=operation)
        for value, socket in zip(args, node.inputs):
            self.feed(value, socket)
        return node.outputs[0]

    def vector(self, operation, a, b=None, scale=None):
        node = self.new('ShaderNodeVectorMath', operation=operation)
        self.feed(a, node.inputs[0])
        if b is not None:
            self.feed(b, node.inputs[1])
        if scale is not None:
            self.feed(scale, node.inputs['Scale'])
        return node.outputs['Value' if operation == 'DOT_PRODUCT' else 'Vector']

    def add_shaders(self, a, b):
        node = self.new('ShaderNodeAddShader')
        self.links.new(a, node.inputs[0])
        self.links.new(b, node.inputs[1])
        return node.outputs[0]


def _environment(world):
    """(image, mapping node or None, strength) of a world drawn from one Environment Texture, or None."""
    tree = world.node_tree if world is not None else None
    texture = next((n for n in tree.nodes if n.type == 'TEX_ENVIRONMENT' and n.image), None) if tree else None
    background = next((n for n in tree.nodes if n.type == 'BACKGROUND'), None) if tree else None
    if texture is None or background is None or texture.projection != 'EQUIRECTANGULAR':
        return None
    return texture, next((n for n in tree.nodes if n.type == 'MAPPING'), None), background.inputs['Strength'].default_value


def _image_pixels(image):
    """The image's scene-linear pixels, box-averaged to about SAMPLE_ROWS rows."""
    w, h = image.size
    values = np.empty(w * h * image.channels, np.float32)
    image.pixels.foreach_get(values)
    values = values.reshape(h, w, image.channels)[..., :3].astype(np.float64)
    step = max(1, math.gcd(max(1, h // SAMPLE_ROWS), math.gcd(h, w)))
    return values.reshape(h // step, step, w // step, step, 3).mean((1, 3)) if step > 1 else values


def _fill(group, world=None):
    """(Re)build the group's nodes, on ``world``'s environment when it has one."""
    group.nodes.clear()
    n = _Nodes(group)
    inp, out = n.new('NodeGroupInput'), n.new('NodeGroupOutput')
    colour, normal, length, gloss, f0 = (inp.outputs[k] for k in ('Base colour', 'Normal', 'Normal length', 'Gloss', 'F0'))
    view = n.new('ShaderNodeNewGeometry').outputs['Incoming']
    facing = n.math('MULTIPLY', n.vector('DOT_PRODUCT', normal, view), length)      # N.V of the unnormalised normal
    # The BRDF lookup's two values (Karis' fit) at roughness r^2, r = 0.9725 - 0.7514 gloss
    r = n.math('MULTIPLY_ADD', gloss, -0.7514, 0.9725)
    rough = n.math('MULTIPLY', r, r)
    r0 = n.math('SUBTRACT', 1.0, rough)
    bent = n.math('MULTIPLY', n.math('MINIMUM', n.math('MULTIPLY', r0, r0), n.math(
        'POWER', 2.0, n.math('MULTIPLY', n.math('ABSOLUTE', facing), -9.28))), r0)
    bent = n.math('ADD', bent, n.math('MULTIPLY_ADD', rough, -0.0275, 0.0425))
    y = n.math('MAXIMUM', n.math('MULTIPLY_ADD', bent, 1.04, n.math('MULTIPLY_ADD', rough, 0.022, -0.04)), 0.0)
    x = n.math('MAXIMUM', n.math('MULTIPLY_ADD', bent, -1.04, n.math('MULTIPLY_ADD', rough, -0.572, 1.04)), 0.0)
    # The specular lobe of the short normal: alpha' = sqrt(1 - n^2 (1 - alpha^2)), scaled by (alpha / alpha')^2 / n.
    # Alpha is roughness^2; the BRDF group's roughness is r^2, so gloss' gives r' = alpha'^(1/4).
    square = n.math('POWER', r, 8.0)
    wide = n.math('MAXIMUM', n.math('SUBTRACT', 1.0, n.math('MULTIPLY', n.math('MULTIPLY', length, length),
                                                            n.math('SUBTRACT', 1.0, square))), 1e-8)
    n.feed(n.math('DIVIDE', n.math('SUBTRACT', 0.9725, n.math('POWER', wide, 0.125)), 0.7514), out.inputs['Lobe gloss'])
    share = n.math('MINIMUM', n.math('DIVIDE', square, n.math('MULTIPLY', wide, length)), 1.0)
    n.feed(share, out.inputs['Lobe share'])
    lit = n.vector('SCALE', colour, scale=n.math('SUBTRACT', 1.0, y))
    found = _environment(world)
    group['world_bound'] = found is not None
    if found is None:
        diffuse = n.new('ShaderNodeBsdfDiffuse')
        n.feed(lit, diffuse.inputs['Color'])
        n.feed(normal, diffuse.inputs['Normal'])
        n.feed(diffuse.outputs[0], out.inputs['Shader'])
        return
    texture, mapping, strength = found

    def turned(direction):
        if mapping is None:
            return direction
        node = n.new('ShaderNodeMapping', vector_type=mapping.vector_type)
        for name in ('Location', 'Rotation', 'Scale'):
            if name in node.inputs and name in mapping.inputs:
                node.inputs[name].default_value = mapping.inputs[name].default_value
        n.feed(direction, node.inputs['Vector'])
        return node.outputs[0]

    def surroundings(direction):
        node = n.new('ShaderNodeTexEnvironment', image=texture.image, interpolation=texture.interpolation)
        n.feed(turned(direction), node.inputs['Vector'])
        return node.outputs['Color']
    back = n.vector('SCALE', view, scale=-1.0)
    bumped = n.vector('SCALE', normal, scale=length)
    mirrored = surroundings(n.vector('ADD', n.vector('SCALE', bumped, scale=n.math('MULTIPLY', facing, 2.0)), back))
    centre = n.math('MULTIPLY', facing, facing)
    seen = n.vector('ADD', n.vector('SCALE', mirrored, scale=n.math('SUBTRACT', 1.0, centre)),
                    n.vector('SCALE', surroundings(back), scale=n.math('MULTIPLY', centre, THROUGH)))
    split = n.new('ShaderNodeSeparateXYZ')
    n.feed(turned(normal), split.inputs[0])
    a, b, c = split.outputs
    terms = [a, b, c, n.math('MULTIPLY', a, b), n.math('MULTIPLY', b, c), n.math('MULTIPLY', a, c),
             n.math('MULTIPLY_ADD', n.math('MULTIPLY', c, c), 3.0, -1.0),
             n.math('SUBTRACT', n.math('MULTIPLY', a, a), n.math('MULTIPLY', b, b))]
    coefficients = irradiance_coefficients(_image_pixels(texture.image))
    ambient = coefficients[0]
    for value, term in zip(coefficients[1:], terms):
        ambient = n.vector('ADD', n.vector('SCALE', value, scale=term), ambient)
    ambient = n.vector('MAXIMUM', ambient, (0.0, 0.0, 0.0))
    # AO 1: Cycles' Ambient Occlusion node would add minutes of kernel building to the first render
    body = n.vector('ADD', n.vector('MULTIPLY', lit, ambient), n.vector('MULTIPLY', colour, seen))
    # What the narrower lobe share leaves of the reflected surroundings, which the program does not dim
    rest = n.vector('SCALE', n.vector('MULTIPLY', n.vector('ADD', n.vector('SCALE', f0, scale=x),
                                                           n.vector('SCALE', (1.0, 1.0, 1.0), scale=y)), mirrored),
                    scale=n.math('SUBTRACT', 1.0, share))
    glow = n.new('ShaderNodeEmission')
    n.feed(n.vector('ADD', body, rest), glow.inputs['Color'])
    glow.inputs['Strength'].default_value = strength
    n.feed(glow.outputs[0], out.inputs['Shader'])


def build_group():
    group = bpy.data.node_groups.get(GROUP)
    if group is not None and group.get('rc_version') == VERSION:
        return group
    group = bpy.data.node_groups.new(GROUP, 'ShaderNodeTree')
    group['rc_version'] = VERSION
    for name, kind in (('Base colour', 'NodeSocketColor'), ('Normal', 'NodeSocketVector'), ('Normal length', 'NodeSocketFloat'),
                       ('Gloss', 'NodeSocketFloat'), ('F0', 'NodeSocketColor')):
        group.interface.new_socket(name, in_out='INPUT', socket_type=kind)
    for name, kind in (('Shader', 'NodeSocketShader'), ('Lobe gloss', 'NodeSocketFloat'), ('Lobe share', 'NodeSocketFloat')):
        group.interface.new_socket(name, in_out='OUTPUT', socket_type=kind)
    _fill(group)
    return group


def add_own_ambient(tree, surface, brdf, body, base_scale):
    """Add the own light of one material: ``surface`` and ``brdf`` are its group nodes, ``body`` the shader so far (the BRDF
    plus the unlit colour). Returns the new shader socket."""
    n = _Nodes(tree)
    own = tree.nodes.new('ShaderNodeGroup')
    own.node_tree, own.name, own.location = build_group(), 'Own ambient light', (300, -450)
    base = n.vector('SCALE', surface.outputs['Unlit'], scale=base_scale)
    base.node.name, base.node.location = 'Base colour', (120, -450)
    tree.links.new(base, own.inputs['Base colour'])
    tree.links.new(surface.outputs['Extra 0'], own.inputs['Normal length'])
    for name in ('Normal', 'Gloss', 'F0'):
        tree.links.new(surface.outputs[name], own.inputs[name])
    tree.links.new(own.outputs['Lobe gloss'], brdf.inputs['Gloss'])
    dim = tree.nodes.new('ShaderNodeMixShader')   # no first shader: black
    dim.name, dim.location = 'Lobe share', (520, 150)
    for link in list(brdf.outputs['Shader'].links):
        target = link.to_socket
        tree.links.new(dim.outputs[0], target)
    tree.links.new(own.outputs['Lobe share'], dim.inputs['Fac'])
    tree.links.new(brdf.outputs['Shader'], dim.inputs[2])
    if body == brdf.outputs['Shader']:
        body = dim.outputs[0]
    total = n.add_shaders(body, own.outputs['Shader'])
    total.node.name, total.node.location = 'Lit + own ambient', (700, 0)
    return total


def bind_world(scene):
    """Point every own-light group at ``scene``'s world, merged into one (an appended member brings its own copy).
    Returns True when a group reads the world."""
    groups = [g for g in bpy.data.node_groups if g.name.split('.')[0] == GROUP]
    if not groups:
        return False
    keep = groups[0]
    for other in groups[1:]:
        other.user_remap(keep)
        bpy.data.node_groups.remove(other)
    keep.name = GROUP
    _fill(keep, scene.world)
    return bool(keep['world_bound'])
