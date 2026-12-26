"""Rift Apart materials in Blender: the game's deferred BRDF as a node group, and node trees emitted from surface recipes.

Runs inside Blender only (``bpy``). A recipe (``nwo.games.rcra.surface.export_recipe``) is the material's translated
G-buffer writer reduced to float expressions of its surface terms; ``apply_recipe`` turns every expression node into a
Math node, so the material is the game's own arithmetic, not a fitted approximation.

Inputs the recipe reads, in Blender:
- ``TEXCOORD.xy`` (UV0) and ``TEXCOORD1.xy`` (UV1): the mesh's first and second UV maps, with game v = 1 - Blender v.
  Each texture lookup flips back (images are stored top row first and Blender reads them bottom row first).
- ``TEXCOORD2.xyz`` (world normal): Geometry Normal, un-flipped on back faces as the game's interpolant is.
- ``TEXCOORD3.xyz`` and ``.w`` (tangent and TEXCOORD3.w): the decoded vertex tangent and its w
  (nwo.games.rcra.model.unpack_tangents), exported as the glTF point attribute TANGENT_ATTRIBUTE (native xyz, w).
  ``store_tangent_frame`` rewrites it after import as the tangent's coordinates (a, b, c) in Blender's UV0 tangent frame
  at each corner, T = a t + b (n x t) + c n with t the MikkTSpace tangent and n the corner normal, and w; the
  out-of-surface part c is kept, since the game's tangent is not orthogonalised against its normal. The material rebuilds
  T from the Normal Map node's tangent and the geometry normal, so it turns with the armature as both do. A mesh without
  the attribute gets Blender's UV0 frame itself, bitangent along Blender's +v (the game's -v, the orientation of the stored
  tangents), labelled.
- ``TEXCOORD4`` (vertex colour): the model's colour section squared per channel, as the engine model vertex program
  passes it on: exported as the glTF point attribute COLOUR_ATTRIBUTE (the bytes / 255) and squared after import into the
  float colour attribute VERTEX_COLOUR (``store_vertex_colour``); 1 for a mesh without one.
- ``SV_IsFrontFace``: not Geometry Backfacing.
- ``VIEW.xyz`` and ``CAMERA.xyz`` (forward recipes): the offset from the camera to the shaded point, -Incoming x View
  Distance, and the camera position, Position + Incoming x View Distance, both converted to game space.

A cube map sample (``_Emitter.cube``) feeds the game direction, unconverted, to an Environment Texture on the equirectangular
image that nwo.games.rcra.blender_export writes; the image's pixels are the D3D cube lookup of the direction Blender maps
to them, so the node returns the cube texel for the game direction.

Vectors convert between game space (Y-up) and Blender (Z-up, the glTF importer's turn): game (x, y, z) = Blender (x, z, -y).

BRDF group "RC RA Deferred BRDF", from the engine's class-0 deferred apply program (docs/rift-apart.md):
- **Specular:** GGX with Blender roughness r^2, r = 0.9725 - 0.7514 gloss (Blender alpha = roughness^2 = r^4, the game's
  alpha). Metallic
  BSDF with F82 Fresnel and a white edge tint is Schlick with F90 = 1, as in the game. Cycles' Smith term is exact; the game
  uses the joint approximation.
- **Diffuse:** Lambert, plus the self-lit term albedo x E.
- **Light units:** the game's lights carry no 1/pi, so a Blender light's strength is pi x the game's colour, as for R&C 2016.
- **Occlusion:** the game applies it to ambient light only, which Cycles cannot separate. "Occlusion on diffuse" (default 0)
  multiplies the diffuse colour by it instead.

Lighting class 4 (anisotropic) materials take "RC RA Anisotropic BRDF" instead: the same diffuse and self-lit terms, and the
class-4 program's specular, the average of two anisotropic GGX lobes on the G-buffer tangent and on it turned by the
rotation field (``build_anisotropic_group``). Classes 1, 2 and 5 take their own groups (nwo.export.rcra_closures):
- 1 subsurface, "RC RA Subsurface BRDF": the program's two GGX lobes mixed by the view depth, and Cycles' Burley subsurface
  at the skin pass's diffusion distance (the material's skin profile texel, its blur field and occlusion);
- 2 cloth, "RC RA Cloth BRDF": GGX and a fitted Ashikhmin sheen on the second normal, and the diffuse shape as Diffuse and
  Translucent BSDFs of the same irradiance;
- 5 foliage, "RC RA Foliage BRDF": class 0's specular, and the wrapped diffuse and back transmission the same way.
Class 3 (hair) takes the class-0 group (labelled by the export).

Blended materials (entry ``blend`` additive, blended or modulate) carry a forward recipe: the colour and alpha the game
blends, with every engine light source zero, and a background tint B where the program passes the scene behind it
through (colour = A + B x background). ``apply_recipe`` composes it with a Transparent BSDF by the mode, and for 'blended'
adds the G-buffer surface lit by Blender (its emission left to the forward colour, which already holds it), as for an
'additive' entry with ``forward_lit`` (its forward colour reads the key light, which is 0 in the recipe). A 'blended'
entry with ``unlit`` (the material's lit bit clear: its program reads no light) draws its forward colour alone. A lit
background term arrives folded into B at a unit light (nwo.games.rcra.surface.unit_irradiance):
- blended: Transparent(mix(white, B, alpha)) + alpha x (BRDF + Emission(colour)), i.e. mix(Transparent, body, alpha)
  when B = 0
- additive: Transparent(1 + alpha B) + Emission(colour, strength alpha); lit: Transparent(1 + alpha B) +
  alpha x (BRDF + Emission(colour))
- modulate: Transparent tinted by mix(white, colour, alpha)
"""
import hashlib
import json
import math
from pathlib import Path

import bpy

BRDF_GROUP = 'RC RA Deferred BRDF'
GROUP_VERSION = 2
SURFACE_PREFIX = 'RC RA surface '
RECIPE_PROPERTY = 'rc_rcra_recipe_sha256'
FORWARD_PREFIX = 'RC RA forward '
FORWARD_PROPERTY = 'rc_rcra_forward_sha256'
BLEND_MODES = ('opaque', 'additive', 'blended', 'modulate')
TANGENT_ATTRIBUTE = '_RCRA_TANGENT'    # nwo.export.models: point domain, native tangent xyz and TEXCOORD3.w
TANGENT_FRAME = 'rcra_tangent_frame'   # corner domain: the tangent's coordinates in the UV0 tangent frame
TANGENT_W_ATTRIBUTE = 'rcra_tangent_w'   # point domain: TEXCOORD3.w
COLOUR_ATTRIBUTE = '_RCRA_COLOUR'   # nwo.export.models: point domain, the model's colour bytes / 255 (RGBA)
VERTEX_COLOUR = 'rcra_vertex_colour'   # point domain float colour: TEXCOORD4, the colour squared per channel
SAMPLER_FILTER, SAMPLER_ADDRESS = 'rc_rcra_filter', 'rc_rcra_address'   # image properties: texture.sampler_state
# D3D address mode (texture.ADDRESS_*) -> Image Texture extension when both axes share it.
EXTENSIONS = {1: 'REPEAT', 2: 'MIRROR', 3: 'EXTEND'}
NO_TANGENT_NOTE = ('This mesh has no decoded tangent attribute: the tangent frame is Blender\'s UV0 tangent space and the '
                   'bitangent sign its +v side (the game\'s -v).')
# Blender's node creation slows as a tree grows (3,000 nodes in one tree take about 35 s, in groups of 100 about 0.6 s), so a
# large recipe is emitted into chained part groups of at most PART_SIZE nodes; values cross parts through group sockets.
PART_ABOVE = 400   # recipes with more operations are split
PART_SIZE = 150
SOCKET_KINDS = {'VALUE': 'NodeSocketFloat', 'VECTOR': 'NodeSocketVector', 'RGBA': 'NodeSocketColor'}
LEAF_OPS = ('const', 'input', 'channel', 'ddx', 'ddy')   # recipe nodes _Emitter.value builds without its arguments
MATH = {'add': 'ADD', 'mul': 'MULTIPLY', 'div': 'DIVIDE', 'min': 'MINIMUM', 'max': 'MAXIMUM', 'abs': 'ABSOLUTE',
        'sqrt': 'SQRT', 'rsq': 'INVERSE_SQRT', 'frc': 'FRACT', 'round_ne': 'ROUND', 'round_ni': 'FLOOR',
        'round_pi': 'CEIL', 'round_z': 'TRUNC', 'sin': 'SINE', 'cos': 'COSINE', 'lt': 'LESS_THAN'}


def recipe_sha256(recipe):
    return hashlib.sha256(json.dumps(recipe, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


# --------------------------------------------------------------------------------------------------- BRDF group

def _socket(tree, name, in_out, kind, default=None):
    socket = tree.interface.new_socket(name=name, in_out=in_out, socket_type=kind)
    if default is not None:
        socket.default_value = default
    return socket


def _new_brdf_group(name, version, extra_inputs=()):
    """The group ``name`` with the BRDF inputs and output, or None when it is current (``rc_version``)."""
    group = bpy.data.node_groups.get(name)
    if group is not None and group.get('rc_version') == version:
        return None
    if group is None:
        group = bpy.data.node_groups.new(name, 'ShaderNodeTree')
    group.nodes.clear()
    group.interface.clear()
    group['rc_version'] = version
    _socket(group, 'Albedo', 'INPUT', 'NodeSocketColor', (0.5, 0.5, 0.5, 1.0))
    _socket(group, 'F0', 'INPUT', 'NodeSocketColor', (0.04, 0.04, 0.04, 1.0))
    _socket(group, 'Gloss', 'INPUT', 'NodeSocketFloat', 0.5)
    _socket(group, 'Normal', 'INPUT', 'NodeSocketVector')
    _socket(group, 'Occlusion', 'INPUT', 'NodeSocketFloat', 1.0)
    _socket(group, 'Emission', 'INPUT', 'NodeSocketFloat', 0.0)
    _socket(group, 'Occlusion on diffuse', 'INPUT', 'NodeSocketFloat', 0.0)
    for socket in extra_inputs:
        _socket(group, socket, 'INPUT', 'NodeSocketFloat', 0.0)
    _socket(group, 'Shader', 'OUTPUT', 'NodeSocketShader')
    return group


def _metallic(nodes, links, inp, name):
    """A Metallic BSDF, GGX, F82 with a white edge tint (Schlick with F90 = 1), on the group's F0 and Normal."""
    spec = nodes.new('ShaderNodeBsdfMetallic')
    spec.name = name
    spec.distribution = 'GGX'
    spec.fresnel_type = 'F82'
    links.new(inp.outputs['F0'], spec.inputs['Base Color'])
    spec.inputs['Edge Tint'].default_value = (1.0, 1.0, 1.0, 1.0)
    links.new(inp.outputs['Normal'], spec.inputs['Normal'])
    return spec


def _node_math(nodes, links, operation, *args, name=None):
    """A Math node of ``operation`` on sockets or numbers."""
    node = nodes.new('ShaderNodeMath')
    node.operation = operation
    if name:
        node.name = name
    for k, a in enumerate(args):
        if isinstance(a, (int, float)):
            node.inputs[k].default_value = float(a)
        else:
            links.new(a, node.inputs[k])
    return node.outputs[0]


def build_brdf_group():
    """The shared "RC RA Deferred BRDF" group (rebuilt when its version changes)."""
    group = _new_brdf_group(BRDF_GROUP, GROUP_VERSION)
    if group is None:
        return bpy.data.node_groups[BRDF_GROUP]
    nodes, links = group.nodes, group.links
    inp, out = nodes.new('NodeGroupInput'), nodes.new('NodeGroupOutput')
    rough = nodes.new('ShaderNodeMath')
    rough.operation = 'MULTIPLY_ADD'
    rough.name = 'r = 0.9725 - 0.7514 gloss'
    links.new(inp.outputs['Gloss'], rough.inputs[0])
    rough.inputs[1].default_value = -0.7514
    rough.inputs[2].default_value = 0.9725
    square = nodes.new('ShaderNodeMath')   # Blender alpha = roughness^2, the game's alpha r^4: roughness r^2
    square.operation = 'MULTIPLY'
    square.name = 'Roughness r^2'
    links.new(rough.outputs[0], square.inputs[0])
    links.new(rough.outputs[0], square.inputs[1])
    spec = _metallic(nodes, links, inp, 'Specular GGX Schlick F90 1')
    links.new(square.outputs[0], spec.inputs['Roughness'])
    _lambert_and_emission(group, inp, out, spec.outputs[0], (inp, rough, square, spec))
    return group


def _lambert_and_emission(group, inp, out, specular, placed):
    """Lambert diffuse (with "Occlusion on diffuse"), the self-lit albedo x E and ``specular``, added into the output."""
    nodes, links = group.nodes, group.links
    # Diffuse colour x (1 + f (occlusion - 1)), f = "Occlusion on diffuse".
    occ = nodes.new('ShaderNodeMath')
    occ.operation = 'SUBTRACT'
    links.new(inp.outputs['Occlusion'], occ.inputs[0])
    occ.inputs[1].default_value = 1.0
    scale = nodes.new('ShaderNodeMath')
    scale.operation = 'MULTIPLY_ADD'
    links.new(occ.outputs[0], scale.inputs[0])
    links.new(inp.outputs['Occlusion on diffuse'], scale.inputs[1])
    scale.inputs[2].default_value = 1.0
    tint = nodes.new('ShaderNodeVectorMath')
    tint.operation = 'SCALE'
    links.new(inp.outputs['Albedo'], tint.inputs[0])
    links.new(scale.outputs[0], tint.inputs['Scale'])
    diffuse = nodes.new('ShaderNodeBsdfDiffuse')
    diffuse.name = 'Diffuse Lambert'
    links.new(tint.outputs[0], diffuse.inputs['Color'])
    diffuse.inputs['Roughness'].default_value = 0.0
    links.new(inp.outputs['Normal'], diffuse.inputs['Normal'])
    emission = nodes.new('ShaderNodeEmission')
    emission.name = 'Self-lit albedo x E'
    links.new(inp.outputs['Albedo'], emission.inputs['Color'])
    links.new(inp.outputs['Emission'], emission.inputs['Strength'])
    add = nodes.new('ShaderNodeAddShader')
    links.new(diffuse.outputs[0], add.inputs[0])
    links.new(specular, add.inputs[1])
    total = nodes.new('ShaderNodeAddShader')
    links.new(add.outputs[0], total.inputs[0])
    links.new(emission.outputs[0], total.inputs[1])
    links.new(total.outputs[0], out.inputs['Shader'])
    for x, node in enumerate(tuple(placed) + (occ, scale, tint, diffuse, emission, add, total, out)):
        node.location = (x * 220, 0)


# Lighting class 4 (anisotropic): the apply program's two anisotropic GGX lobes (nwo.games.rcra.lighting, class 4 lobes),
# each a Metallic BSDF with Cycles' anisotropy (lighting.cycles_anisotropic), averaged.
ANISOTROPIC_GROUP = 'RC RA Anisotropic BRDF'
ANISOTROPIC_VERSION = 1
ANISOTROPIC_INPUTS = ('Tangent field x', 'Tangent field y', 'Tangent z sign', 'Rotation field', 'Second gloss field')
ANISOTROPIC_CLASS = 4
GROUP_VERSIONS = {BRDF_GROUP: GROUP_VERSION, ANISOTROPIC_GROUP: ANISOTROPIC_VERSION}
# The class-4 field steps of nwo.games.rcra.lighting (kept equal by tests/test_rcra_lighting.py)
TANGENT_STEP, TANGENT_BIAS, ROTATION_STEP, SECOND_GLOSS_STEP = 0.00553508243, -1.41421354, 0.0498665534, 1.0 / 127.0


def build_anisotropic_group():
    """The shared "RC RA Anisotropic BRDF" group: class 0's diffuse and self-lit terms, and the class-4 specular.

    The tangent is decoded from its fields as the apply program does (octahedral, game space) and turned into Blender
    space. With r1 = r(gloss) and r2 = r(second gloss), both lobes take Roughness r1 r2 and Anisotropy
    (1 - (min r / max r)^4) / 0.9, so Cycles' alpha_x alpha_y = r1^4 r2^4 and alpha_x / alpha_y = the game's ratio; lobe 1
    sits on the tangent, lobe 2 on it turned by the rotation field, both a further quarter turn when r2 > r1 (Cycles has
    no negative anisotropy). A mix at 0.5 averages them."""
    group = _new_brdf_group(ANISOTROPIC_GROUP, ANISOTROPIC_VERSION, ANISOTROPIC_INPUTS)
    if group is None:
        return bpy.data.node_groups[ANISOTROPIC_GROUP]
    nodes, links = group.nodes, group.links
    inp, out = nodes.new('NodeGroupInput'), nodes.new('NodeGroupOutput')

    def m(operation, *args, name=None):
        return _node_math(nodes, links, operation, *args, name=name)
    r1 = m('MULTIPLY_ADD', inp.outputs['Gloss'], -0.7514, 0.9725, name='r1 = 0.9725 - 0.7514 gloss')
    r2 = m('MULTIPLY_ADD', inp.outputs['Second gloss field'], -0.7514 * SECOND_GLOSS_STEP, 0.9725,
           name='r2 = 0.9725 - 0.7514 field / 127')
    rough = m('MULTIPLY', r1, r2, name='Roughness r1 r2')
    q = m('DIVIDE', m('MINIMUM', r1, r2), m('MAXIMUM', r1, r2))
    q2 = m('MULTIPLY', q, q)
    aniso = m('MULTIPLY_ADD', m('MULTIPLY', q2, q2), -1.0 / 0.9, 1.0 / 0.9, name='Anisotropy (1 - (min r / max r)^4) / 0.9')
    quarter = m('MULTIPLY', m('LESS_THAN', r1, r2), 0.25, name='Quarter turn when r2 > r1')
    turn = m('MULTIPLY_ADD', inp.outputs['Rotation field'], ROTATION_STEP / (2.0 * math.pi), quarter,
             name='Lobe 2 turn: field x 0.04987 rad')
    # Tangent: x, y = field x step + bias; q = x^2 + y^2; t = (x sqrt(1 - q/4), y sqrt(1 - q/4), +-(1 - q/2)) in game space.
    x = m('MULTIPLY_ADD', inp.outputs['Tangent field x'], TANGENT_STEP, TANGENT_BIAS)
    y = m('MULTIPLY_ADD', inp.outputs['Tangent field y'], TANGENT_STEP, TANGENT_BIAS)
    qq = m('ADD', m('MULTIPLY', x, x), m('MULTIPLY', y, y))
    k = m('SQRT', m('MULTIPLY_ADD', qq, -0.25, 1.0))
    z = m('MULTIPLY', m('MULTIPLY_ADD', qq, -0.5, 1.0), m('MULTIPLY_ADD', inp.outputs['Tangent z sign'], -2.0, 1.0))
    tangent = nodes.new('ShaderNodeCombineXYZ')   # game (x, y, z) -> Blender (x, -z, y)
    tangent.name = 'Tangent (Blender space)'
    links.new(m('MULTIPLY', x, k), tangent.inputs[0])
    links.new(m('MULTIPLY', z, -1.0), tangent.inputs[1])
    links.new(m('MULTIPLY', y, k), tangent.inputs[2])
    lobes = []
    for name, rotation in (('Lobe 1: tangent', quarter), ('Lobe 2: turned tangent', turn)):
        spec = _metallic(nodes, links, inp, name)
        links.new(rough, spec.inputs['Roughness'])
        links.new(aniso, spec.inputs['Anisotropy'])
        links.new(rotation, spec.inputs['Rotation'])
        links.new(tangent.outputs[0], spec.inputs['Tangent'])
        lobes.append(spec)
    average = nodes.new('ShaderNodeMixShader')
    average.name = 'Average of the lobes'
    average.inputs['Fac'].default_value = 0.5
    links.new(lobes[0].outputs[0], average.inputs[1])
    links.new(lobes[1].outputs[0], average.inputs[2])
    _lambert_and_emission(group, inp, out, average.outputs[0], (inp, tangent, lobes[0], lobes[1], average))
    return group


# Lighting classes 1, 2 and 5 (nwo.export.rcra_closures): class 1's specular is exact and its diffuse is Cycles' Burley
# subsurface at the skin pass's profile; the cloth and foliage diffuse shapes are projected onto a Diffuse and a Translucent
# BSDF (their irradiance), and the cloth sheen is a fitted Ashikhmin velvet.
SUBSURFACE_GROUP = 'RC RA Subsurface BRDF'
CLOTH_GROUP = 'RC RA Cloth BRDF'
FOLIAGE_GROUP = 'RC RA Foliage BRDF'
CLASS_VERSION = 1
GROUP_VERSIONS.update({SUBSURFACE_GROUP: CLASS_VERSION, CLOTH_GROUP: CLASS_VERSION, FOLIAGE_GROUP: CLASS_VERSION})
# Per class: the group's field inputs and the extra term (nwo.games.rcra.lighting.EXTRA_FIELDS index) each one reads.
CLASS_FIELDS = {
    1: (('Blur field', 5),),
    2: (('Second normal field x', 0), ('Second normal field z', 1), ('Sheen field', 2), ('Wrap field', 4)),
    4: tuple((name, k) for k, name in enumerate(ANISOTROPIC_INPUTS)),
    5: (('Transmittance field', 3), ('Wrap field', 4)),
}
CLOTH_TABLE_IMAGE = 'RC RA cloth diffuse weights'
FOLIAGE_TABLE_IMAGE = 'RC RA foliage diffuse weights'


def _table_image(name, rows):
    """A float image of 4-channel rows (bottom row first), packed as float32 EXR; reused when present."""
    image = bpy.data.images.get(name)
    height, width = len(rows), len(rows[0])
    if image is None or tuple(image.size) != (width, height):
        if image is not None:
            bpy.data.images.remove(image)
        image = bpy.data.images.new(name, width=width, height=height, float_buffer=True, alpha=True)
        image.colorspace_settings.name = 'Non-Color'
        image.alpha_mode = 'CHANNEL_PACKED'
        image.use_half_precision = False
        image.pixels.foreach_set([float(x) for row in rows for cell in row for x in cell])
        image.file_format = 'OPEN_EXR'
        image.pack()
    return image


def _vector_math(nodes, links, operation, *args, name=None):
    node = nodes.new('ShaderNodeVectorMath')
    node.operation = operation
    if name:
        node.name = name
    for k, a in enumerate(args):
        socket = node.inputs['Scale'] if operation == 'SCALE' and k == 1 else node.inputs[k]
        if isinstance(a, (tuple, list, int, float)):
            socket.default_value = a
        else:
            links.new(a, socket)
    return node.outputs['Vector'] if operation not in ('DOT_PRODUCT', 'LENGTH', 'DISTANCE') else node.outputs['Value']


def _combine(nodes, links, parts, kind='ShaderNodeCombineXYZ', name=None):
    node = nodes.new(kind)
    if name:
        node.name = name
    for k, p in enumerate(parts):
        if isinstance(p, (int, float)):
            node.inputs[k].default_value = float(p)
        else:
            links.new(p, node.inputs[k])
    return node.outputs[0]


def _separate(nodes, links, socket, kind='ShaderNodeSeparateXYZ'):
    node = nodes.new(kind)
    links.new(socket, node.inputs[0])
    return node.outputs[:3]


def _diffuse_tint(nodes, links, inp):
    """Albedo x (1 + "Occlusion on diffuse" x (occlusion - 1)), as the class-0 group's Lambert colour."""
    m = lambda op, *a: _node_math(nodes, links, op, *a)   # noqa: E731
    scale = m('MULTIPLY_ADD', m('SUBTRACT', inp.outputs['Occlusion'], 1.0), inp.outputs['Occlusion on diffuse'], 1.0)
    return _vector_math(nodes, links, 'SCALE', inp.outputs['Albedo'], scale)


def _add_shaders(nodes, links, out, *shaders):
    total = shaders[0]
    for s in shaders[1:]:
        add = nodes.new('ShaderNodeAddShader')
        links.new(total, add.inputs[0])
        links.new(s, add.inputs[1])
        total = add.outputs[0]
    links.new(total, out.inputs['Shader'])


def _self_lit(nodes, links, inp):
    emission = nodes.new('ShaderNodeEmission')
    emission.name = 'Self-lit albedo x E'
    links.new(inp.outputs['Albedo'], emission.inputs['Color'])
    links.new(inp.outputs['Emission'], emission.inputs['Strength'])
    return emission.outputs[0]


def _layout(group):
    for k, node in enumerate(group.nodes):
        node.location = ((k % 12) * 220, -(k // 12) * 220)


def build_subsurface_group():
    """The shared "RC RA Subsurface BRDF" group (lighting class 1: skin, heads).

    Specular: (1 - m) GGX(r^4) + m GGX(r^(4 x 1.66)) with m = sat(0.15 - 0.03 x View Z Depth), the class-1 program's two
    lobes. Diffuse: Cycles' Christensen-Burley subsurface, its radius the skin pass's Burley distance
    d = profile x 0.005 x (0.6 occlusion + 0.4) x (2^blur field - 1) / 7 (world units, the "Skin profile" input being the
    material's profile texel): radius x scale = 4 pi d, so Cycles' profile is the game's. A blur field of 0 gives radius 0,
    which Cycles draws as a plain diffuse."""
    from nwo.export import rcra_closures as rc
    group = _new_brdf_group(SUBSURFACE_GROUP, CLASS_VERSION, [name for name, _k in CLASS_FIELDS[1]])
    if group is None:
        return bpy.data.node_groups[SUBSURFACE_GROUP]
    _socket(group, 'Skin profile', 'INPUT', 'NodeSocketColor', (0.0, 0.0, 0.0, 1.0))
    nodes, links = group.nodes, group.links
    inp, out = nodes.new('NodeGroupInput'), nodes.new('NodeGroupOutput')

    def m(operation, *args, name=None):
        return _node_math(nodes, links, operation, *args, name=name)
    r = m('MULTIPLY_ADD', inp.outputs['Gloss'], -rc.GGX_SLOPE, rc.ROUGHNESS_BASE, name='r = 0.9725 - 0.7514 gloss')
    far = _metallic(nodes, links, inp, 'Lobe GGX r^4')
    links.new(m('MULTIPLY', r, r, name='Roughness r^2'), far.inputs['Roughness'])
    near = _metallic(nodes, links, inp, 'Near lobe GGX (r^4)^1.66')
    links.new(m('POWER', r, 2.0 * rc.NEAR_LOBE_POWER, name='Roughness r^3.32'), near.inputs['Roughness'])
    camera = nodes.new('ShaderNodeCameraData')
    mix = nodes.new('ShaderNodeMixShader')
    mix.name = 'Near lobe weight sat(0.15 - 0.03 depth)'
    weight = m('MULTIPLY_ADD', camera.outputs['View Z Depth'], rc.NEAR_MIX[1], rc.NEAR_MIX[0])
    links.new(m('MINIMUM', m('MAXIMUM', weight, 0.0), 1.0), mix.inputs['Fac'])
    links.new(far.outputs[0], mix.inputs[1])
    links.new(near.outputs[0], mix.inputs[2])
    tint = _diffuse_tint(nodes, links, inp)
    scale = m('MULTIPLY', m('MULTIPLY_ADD', inp.outputs['Occlusion'], rc.SKIN_OCCLUSION[0], rc.SKIN_OCCLUSION[1]),
              m('MULTIPLY', m('SUBTRACT', m('POWER', 2.0, inp.outputs['Blur field']), 1.0), rc.SKIN_KERNEL / 7.0),
              name='Kernel unit 0.005 (0.6 o + 0.4)(2^f - 1) / 7')
    sss = nodes.new('ShaderNodeSubsurfaceScattering')
    sss.name = 'Skin pass blur: Burley at the profile'
    sss.falloff = 'BURLEY'
    links.new(tint, sss.inputs['Color'])
    links.new(m('MULTIPLY', scale, rc.BURLEY_RADIUS, name='Cycles radius 4 pi d'), sss.inputs['Scale'])
    links.new(inp.outputs['Skin profile'], sss.inputs['Radius'])
    links.new(inp.outputs['Normal'], sss.inputs['Normal'])
    _add_shaders(nodes, links, out, sss.outputs[0], mix.outputs[0], _self_lit(nodes, links, inp))
    _layout(group)
    return group


def _hemisphere_shaders(nodes, links, inp, tint, front, back, name):
    """A Diffuse BSDF of colour tint x front and a Translucent BSDF of tint x back (irradiance-matched weights)."""
    diffuse = nodes.new('ShaderNodeBsdfDiffuse')
    diffuse.name = name + ': front (Diffuse)'
    diffuse.inputs['Roughness'].default_value = 0.0
    links.new(_vector_math(nodes, links, 'MULTIPLY', tint, front), diffuse.inputs['Color'])
    links.new(inp.outputs['Normal'], diffuse.inputs['Normal'])
    translucent = nodes.new('ShaderNodeBsdfTranslucent')
    translucent.name = name + ': back (Translucent)'
    links.new(_vector_math(nodes, links, 'MULTIPLY', tint, back), translucent.inputs['Color'])
    links.new(inp.outputs['Normal'], translucent.inputs['Normal'])
    return diffuse.outputs[0], translucent.outputs[0]


def _class0_specular(nodes, links, inp):
    from nwo.export import rcra_closures as rc
    r = _node_math(nodes, links, 'MULTIPLY_ADD', inp.outputs['Gloss'], -rc.GGX_SLOPE, rc.ROUGHNESS_BASE)
    spec = _metallic(nodes, links, inp, 'Specular GGX Schlick F90 1')
    links.new(_node_math(nodes, links, 'MULTIPLY', r, r), spec.inputs['Roughness'])
    return spec.outputs[0]


def _table_lookup(nodes, links, image, u, v, interpolation='Linear'):
    tex = nodes.new('ShaderNodeTexImage')
    tex.image, tex.interpolation, tex.extension = image, interpolation, 'EXTEND'
    links.new(_combine(nodes, links, (u, v, 0.0)), tex.inputs['Vector'])
    r, g, b = _separate(nodes, links, tex.outputs['Color'], 'ShaderNodeSeparateColor')
    return r, g, b, tex.outputs['Alpha']


def build_foliage_group():
    """The shared "RC RA Foliage BRDF" group (lighting class 5): class 0's specular; the wrapped diffuse and back
    transmission as a Diffuse and a Translucent BSDF weighted by their irradiance (rcra_closures.foliage_weights, read
    from a 128 x 1 table at the wrap field)."""
    from nwo.export import rcra_closures as rc
    group = _new_brdf_group(FOLIAGE_GROUP, CLASS_VERSION, [name for name, _k in CLASS_FIELDS[5]])
    if group is None:
        return bpy.data.node_groups[FOLIAGE_GROUP]
    nodes, links = group.nodes, group.links
    inp, out = nodes.new('NodeGroupInput'), nodes.new('NodeGroupOutput')
    image = _table_image(FOLIAGE_TABLE_IMAGE, [rc.foliage_table()])

    def m(operation, *args):
        return _node_math(nodes, links, operation, *args)
    u = m('DIVIDE', m('ADD', inp.outputs['Wrap field'], 0.5), float(rc.FOLIAGE_STEPS + 1))
    f1, f2, b1, b2 = _table_lookup(nodes, links, image, u, 0.5, 'Closest')
    t = m('DIVIDE', inp.outputs['Transmittance field'], float(rc.FOLIAGE_STEPS))
    front, back = m('MULTIPLY_ADD', t, f2, f1), m('MULTIPLY_ADD', t, b2, b1)
    tint = _diffuse_tint(nodes, links, inp)
    shaders = _hemisphere_shaders(nodes, links, inp, tint, _combine(nodes, links, (front,) * 3),
                                  _combine(nodes, links, (back,) * 3), 'Wrapped diffuse and transmission')
    _add_shaders(nodes, links, out, *shaders, _class0_specular(nodes, links, inp), _self_lit(nodes, links, inp))
    _layout(group)
    return group


def build_cloth_group():
    """The shared "RC RA Cloth BRDF" group (lighting class 2).

    Specular, on the second normal (extra fields 0 and 1, octahedral about the game's Y axis): mix(GGX, sheen, sheen field
    / 31) with r = 0.9725 - 0.6011 gloss; GGX exact, the Charlie sheen a fitted Ashikhmin velvet (rcra_closures
    sheen_sigma, colour F0 x sheen_scale). Diffuse per channel: Diffuse and Translucent BSDFs weighted by the irradiance
    of the program's shape (rcra_closures.cloth_weights from a 129 x 32 table at k = w sqrt(albedo) and the wrap field)."""
    from nwo.export import rcra_closures as rc
    group = _new_brdf_group(CLOTH_GROUP, CLASS_VERSION, [name for name, _k in CLASS_FIELDS[2]])
    if group is None:
        return bpy.data.node_groups[CLOTH_GROUP]
    nodes, links = group.nodes, group.links
    inp, out = nodes.new('NodeGroupInput'), nodes.new('NodeGroupOutput')
    image = _table_image(CLOTH_TABLE_IMAGE, rc.cloth_table())

    def m(operation, *args, name=None):
        return _node_math(nodes, links, operation, *args, name=name)
    # Second normal: x, z = field / 127.5 - 1, y = 1 - |x| - |z|, folded when y < 0; game (x, y, z) -> Blender (x, -z, y).
    x = m('SUBTRACT', m('DIVIDE', inp.outputs['Second normal field x'], 127.5), 1.0)
    z = m('SUBTRACT', m('DIVIDE', inp.outputs['Second normal field z'], 127.5), 1.0)
    y = m('SUBTRACT', m('SUBTRACT', 1.0, m('ABSOLUTE', x)), m('ABSOLUTE', z))
    t = m('MAXIMUM', m('MULTIPLY', y, -1.0), 0.0)
    folded = []
    for c in (x, z):   # c - t when c >= 0, c + t otherwise
        sign = m('SUBTRACT', 1.0, m('MULTIPLY', m('LESS_THAN', c, 0.0), 2.0))
        folded.append(m('SUBTRACT', c, m('MULTIPLY', sign, t)))
    n2 = _vector_math(nodes, links, 'NORMALIZE',
                      _combine(nodes, links, (folded[0], m('MULTIPLY', folded[1], -1.0), y), name='Second normal (Blender)'))
    r = m('MULTIPLY_ADD', inp.outputs['Gloss'], -rc.CLOTH_SLOPE, rc.ROUGHNESS_BASE, name='r = 0.9725 - 0.6011 gloss')
    ggx = _metallic(nodes, links, inp, 'Cloth GGX on the second normal')
    links.new(n2, ggx.inputs['Normal'])
    links.new(m('MULTIPLY', r, r), ggx.inputs['Roughness'])
    sheen = nodes.new('ShaderNodeBsdfSheen')
    sheen.name = 'Cloth sheen: fitted Ashikhmin velvet'
    sheen.distribution = 'ASHIKHMIN'
    links.new(n2, sheen.inputs['Normal'])
    sigma = 0.0
    for c in rc.SHEEN_SIGMA:   # Horner in r
        sigma = m('MULTIPLY_ADD', sigma, r, c) if not isinstance(sigma, float) else m('MULTIPLY_ADD', r, sigma, c)
    links.new(sigma, sheen.inputs['Roughness'])
    inv = m('DIVIDE', 1.0, r)
    k = 0.0
    for c in rc.SHEEN_SCALE:   # Horner in 1 / r
        k = m('MULTIPLY_ADD', k, inv, c) if not isinstance(k, float) else m('MULTIPLY_ADD', inv, k, c)
    links.new(_vector_math(nodes, links, 'SCALE', inp.outputs['F0'], k), sheen.inputs['Color'])
    mix = nodes.new('ShaderNodeMixShader')
    mix.name = 'Sheen mix field / 31'
    links.new(m('DIVIDE', inp.outputs['Sheen field'], float(rc.SHEEN_STEPS)), mix.inputs['Fac'])
    links.new(ggx.outputs[0], mix.inputs[1])
    links.new(sheen.outputs[0], mix.inputs[2])
    # Diffuse weights per channel from the table: row = wrap field, column k = w sqrt(albedo).
    w = m('DIVIDE', inp.outputs['Wrap field'], float(rc.CLOTH_WRAP_STEPS - 1))
    v = m('DIVIDE', m('ADD', inp.outputs['Wrap field'], 0.5), float(rc.CLOTH_WRAP_STEPS))
    albedo = _separate(nodes, links, inp.outputs['Albedo'], 'ShaderNodeSeparateColor')
    lum = m('ADD', m('ADD', m('MULTIPLY', albedo[0], rc.LUMINANCE[0]), m('MULTIPLY', albedo[1], rc.LUMINANCE[1])),
            m('MULTIPLY', albedo[2], rc.LUMINANCE[2]))
    wy = m('MULTIPLY', w, lum, name='w Y')
    front, back = [], []
    for a in albedo:
        kk = m('MINIMUM', m('MULTIPLY', w, m('SQRT', m('MAXIMUM', a, 0.0))), 1.0)
        u = m('DIVIDE', m('MULTIPLY_ADD', kk, float(rc.CLOTH_TABLE_K - 1), 0.5), float(rc.CLOTH_TABLE_K))
        f1, f2, b1, b2 = _table_lookup(nodes, links, image, u, v)
        front.append(m('MULTIPLY_ADD', wy, f2, f1))
        back.append(m('MULTIPLY_ADD', wy, b2, b1))
    tint = _diffuse_tint(nodes, links, inp)
    shaders = _hemisphere_shaders(nodes, links, inp, tint, _combine(nodes, links, front), _combine(nodes, links, back),
                                  'Cloth diffuse')
    _add_shaders(nodes, links, out, *shaders, mix.outputs[0], _self_lit(nodes, links, inp))
    _layout(group)
    return group


CLASS_BUILDERS = {1: build_subsurface_group, 2: build_cloth_group, 4: build_anisotropic_group, 5: build_foliage_group}


def lighting_class(recipe):
    """The constant lighting class of a surface recipe (term ``class``), 0 without one."""
    i = recipe['terms'].get('class')
    node = recipe['nodes'][i] if i is not None else None
    return int(node['value']) if node is not None and node['op'] == 'const' else 0


def class_fields(recipe):
    """The (group input, extra index) pairs of the recipe's lighting-class group, or None when it takes the class-0 group
    (class 0 or 3, or a recipe without the class's extra fields)."""
    fields = CLASS_FIELDS.get(lighting_class(recipe))
    if fields is None or not all('extra.%d' % k in recipe['terms'] for _name, k in fields):
        return None
    return fields


def anisotropic(recipe):
    """True when the surface recipe is lit by class 4 and carries its five extra fields."""
    return lighting_class(recipe) == ANISOTROPIC_CLASS and class_fields(recipe) is not None


# ----------------------------------------------------------------------------------------------- surface emitter

class _Emitter:
    def __init__(self, tree, recipe, images, uv_maps, colour_attribute, interpolation='Linear', fixed=None,
                 tangent=False):
        self.fixed = fixed or {}   # input name -> float, replacing the mesh/camera value (checks)
        self.tangent = tangent     # the mesh carries TANGENT_FRAME and TANGENT_W_ATTRIBUTE
        self.root = self.tree = tree
        self.nodes, self.links = tree.nodes, tree.links
        self.parts, self.carried, self.sockets = {}, {}, 0
        self.split = len(recipe['nodes']) > PART_ABOVE
        self.recipe, self.images = recipe, images
        self.uv_maps, self.colour_attribute = uv_maps, colour_attribute
        self.interpolation = interpolation
        self.written = None   # a list: collect (recipe constant index, node, socket) of the constants fed to sockets
        self.memo, self.inputs, self.samples, self.tables, self.specials = {}, {}, {}, {}, {}
        self.count = 0
        if self.split:
            self.new_part()

    def node(self, kind, **props):
        n = self.nodes.new(kind)
        for key, value in props.items():
            setattr(n, key, value)
        n.location = ((self.count // 40) * 200, -(self.count % 40) * 60)
        self.count += 1
        return n

    def new_part(self):
        """Continue emitting in a new part group, chained in the root tree."""
        tree = bpy.data.node_groups.new('%s part %d' % (self.root.name, len(self.parts) + 1), 'ShaderNodeTree')
        gin, gout = tree.nodes.new('NodeGroupInput'), tree.nodes.new('NodeGroupOutput')
        node = self.root.nodes.new('ShaderNodeGroup')
        node.node_tree, node.name = tree, 'Part %d' % (len(self.parts) + 1)
        node.location = (len(self.parts) * 220, 400)
        self.parts[tree.name] = dict(tree=tree, node=node, gin=gin, gout=gout)
        self.tree, self.nodes, self.links, self.count = tree, tree.nodes, tree.links, 0

    def link(self, src, dst):
        """Link an output socket to an input socket, carrying it across part groups when they are in different trees."""
        tree = dst.id_data
        if src.id_data != tree:
            src = self.carry(src, tree)
        tree.links.new(src, dst)

    def carry(self, src, tree):
        """``src`` as a socket in ``tree``: out of its part through the part's Group Output, then into ``tree``'s part through
        its Group Input (the root links the two group nodes)."""
        key = (src.as_pointer(), tree.name)
        if key in self.carried:
            return self.carried[key]
        kind = SOCKET_KINDS.get(src.type, 'NodeSocketFloat')
        root_key = (src.as_pointer(), self.root.name)
        if src.id_data == self.root:
            at_root = src
        elif root_key in self.carried:
            at_root = self.carried[root_key]
        else:
            part = self.parts[src.id_data.name]
            self.sockets += 1
            name = 'v%d' % self.sockets
            part['tree'].interface.new_socket(name, in_out='OUTPUT', socket_type=kind)
            part['tree'].links.new(src, part['gout'].inputs[name])
            at_root = self.carried[root_key] = part['node'].outputs[name]
        if tree == self.root:
            return at_root
        part = self.parts[tree.name]
        self.sockets += 1
        name = 'v%d' % self.sockets
        part['tree'].interface.new_socket(name, in_out='INPUT', socket_type=kind)
        self.root.links.new(at_root, part['node'].inputs[name])
        self.carried[key] = part['gin'].outputs[name]
        return self.carried[key]

    def math(self, operation, *args, clamp=False):
        n = self.node('ShaderNodeMath', operation=operation, use_clamp=clamp)
        for k, a in enumerate(args):
            self.feed(a, n.inputs[k])
        return n.outputs[0]

    def feed(self, value, socket):
        if isinstance(value, (int, float)) and math.isfinite(value):
            socket.default_value = float(value)
            if self.written is not None and isinstance(value, _Const):
                self.written.append((value.index, socket.node.name, socket.identifier))
        elif isinstance(value, (int, float)):   # a socket default does not keep inf or NaN; D3D arithmetic does
            self.link(self.non_finite(value), socket)
        else:
            self.link(value, socket)

    def non_finite(self, value):
        """An output holding inf, -inf or NaN: Exponent(10000) overflows float32 to +inf in Cycles and EEVEE, and NaN is
        inf - inf (Cycles folds x * 0 to 0, so inf * 0 would not stay NaN)."""
        key = 'nan' if value != value else ('+inf' if value > 0 else '-inf')
        if key not in self.specials:
            inf = self.math('EXPONENT', 10000.0)
            self.specials[key] = (inf if key == '+inf' else self.math('SUBTRACT', inf, inf) if key == 'nan' else
                                  self.math('MULTIPLY', inf, -1.0))
        return self.specials[key]

    # A value is a float or an output socket. Constants stay floats so they become socket defaults.
    def value(self, index):
        if index in self.memo:
            return self.memo[index]
        nodes = self.recipe['nodes']
        # Operation arguments first, in post-order without recursion: folded case chains run thousands of selects deep.
        stack, order, seen = [(index, False)], [], set()
        while stack:
            i, done = stack.pop()
            if done:
                order.append(i)
            elif i not in seen and i not in self.memo and nodes[i]['op'] == 'channel':
                seen.add(i)   # a texture's address is built before the sample, so parts only ever feed later parts
                stack.extend((x, False) for x in nodes[nodes[i]['args'][0]]['args'])
            elif i not in seen and i not in self.memo and nodes[i]['op'] not in LEAF_OPS:
                seen.add(i)   # shared subexpressions are walked once
                stack.append((i, True))
                stack.extend((x, False) for x in nodes[i]['args'])
        for i in order:
            if i not in self.memo:
                if self.split and self.count >= PART_SIZE:
                    self.new_part()
                self._value(i)
        return self._value(index)

    def _value(self, index):
        if index in self.memo:
            return self.memo[index]
        n = self.recipe['nodes'][index]
        op = n['op']
        if op == 'const':
            v = _Const(float(n['value']) if n['type'] != 'b' else (1.0 if n['value'] else 0.0), index)
        elif op == 'input':
            v = self.input(n['name'])
        elif op == 'channel':
            v = self.sample(n['args'][0])[n['index']]
        elif op in ('ddx', 'ddy'):
            v = 0.0   # derivatives of a constant-rate surface; the game's screen-space derivative is not available
        else:
            a = [self._value(x) for x in n['args']]
            v = self.lookup(n, *a) if op == 'lookup' else self.operation(op, a)
        self.memo[index] = v
        return v

    def operation(self, op, a):
        if op == 'div' and isinstance(a[1], float) and a[1] == 0.0:
            # Blender's Divide returns 0 for a zero divisor; D3D gives x * inf (sign(x) inf, NaN for 0). A neutral profile
            # value of 0 leaves such divisors. Exponent(10000) overflows float32 to +inf in Cycles and EEVEE.
            return self.math('MULTIPLY', a[0], self.math('EXPONENT', 10000.0))
        if op in MATH:
            return self.math(MATH[op], *a)
        if op == 'neg':
            return self.math('MULTIPLY', a[0], -1.0)
        if op == 'sat':   # D3D saturate takes NaN to 0; a clamped Add passes it on, Maximum (fmaxf) does not
            return self.math('MINIMUM', self.math('MAXIMUM', a[0], 0.0), 1.0)
        if op == 'rcp':
            return self.math('DIVIDE', 1.0, a[0])
        if op == 'log2':
            # Blender's Logarithm is a safe log, 0 for x <= 0; D3D gives -inf at 0, so a pow(0, k) compiled as
            # exp2(k log2 x) is 0, not 1. min(log, +-inf) keeps the log for x > 0 and is -inf otherwise (D3D: NaN below 0,
            # which Cycles does not keep).
            x = a[0]
            if isinstance(x, float):
                return math.log2(x) if x > 0 else -math.inf if x == 0 else math.nan
            sign = self.math('MULTIPLY_ADD', self.math('GREATER_THAN', x, 0.0), 2.0, -1.0)
            return self.math('MINIMUM', self.math('LOGARITHM', x, 2.0),
                             self.math('MULTIPLY', sign, self.non_finite(math.inf)))
        if op == 'exp2':
            return self.math('POWER', 2.0, a[0])
        if op == 'ge':
            return self.math('SUBTRACT', 1.0, self.math('LESS_THAN', a[0], a[1]))
        if op in ('eq', 'ne'):
            n = self.node('ShaderNodeMath', operation='COMPARE')
            self.feed(a[0], n.inputs[0])
            self.feed(a[1], n.inputs[1])
            n.inputs[2].default_value = 0.0
            return n.outputs[0] if op == 'eq' else self.math('SUBTRACT', 1.0, n.outputs[0])
        if op == 'b_and':
            return self.math('MULTIPLY', a[0], a[1])
        if op == 'b_or':
            return self.math('MAXIMUM', a[0], a[1])
        if op == 'b_not':
            return self.math('SUBTRACT', 1.0, a[0])
        if op == 'select':   # b + c (a - b), c in {0, 1}
            c, x, y = a
            return self.math('MULTIPLY_ADD', c, self.math('SUBTRACT', x, y), y)
        raise ValueError('Recipe operation not emitted: ' + op)

    # -- inputs
    def geometry(self):
        if 'geometry' not in self.inputs:
            self.inputs['geometry'] = self.node('ShaderNodeNewGeometry')
        return self.inputs['geometry']

    def game_vector(self, socket):
        """A Blender world vector as game (x, y, z) = Blender (x, z, -y)."""
        sep = self.node('ShaderNodeSeparateXYZ')
        self.link(socket, sep.inputs[0])
        return [sep.outputs[0], sep.outputs[2], self.math('MULTIPLY', sep.outputs[1], -1.0)]

    def frame(self):
        if 'frame' in self.inputs:
            return self.inputs['frame']
        g = self.geometry()
        # Cycles turns the shading normal towards the viewer on back faces; the game's interpolant is not turned.
        facing = self.math('MULTIPLY_ADD', g.outputs['Backfacing'], -2.0, 1.0)
        normal = self.node('ShaderNodeVectorMath', operation='SCALE')
        self.link(g.outputs['Normal'], normal.inputs[0])
        self.link(facing, normal.inputs['Scale'])
        probes = {}
        for name, colour in (('tangent', (1.0, 0.5, 0.5, 1.0)), ('bitangent', (0.5, 1.0, 0.5, 1.0))):
            if name == 'bitangent' and self.tangent:
                continue
            probe = self.node('ShaderNodeNormalMap', space='TANGENT', uv_map=self.uv_maps[0] if self.uv_maps else '')
            probe.inputs['Color'].default_value = colour
            probe.inputs['Strength'].default_value = 1.0
            # The Normal Map node negates its output on back faces too (Cycles svm_node_normal_map, EEVEE
            # node_normal_map): un-flipped with the normal, so the tangent is the mesh's on both sides.
            unflip = self.node('ShaderNodeVectorMath', operation='SCALE')
            self.link(probe.outputs[0], unflip.inputs[0])
            self.link(facing, unflip.inputs['Scale'])
            probes[name] = unflip.outputs[0]
        cross = self.node('ShaderNodeVectorMath', operation='CROSS_PRODUCT')
        self.link(normal.outputs[0], cross.inputs[0])
        self.link(probes['tangent'], cross.inputs[1])
        if self.tangent:   # T = a t + b (n x t) + c n from the stored coordinates (store_tangent_frame); w as stored
            coords = self.node('ShaderNodeSeparateXYZ')
            self.link(self.node('ShaderNodeAttribute', attribute_name=TANGENT_FRAME).outputs['Vector'], coords.inputs[0])
            tangent = None
            for k, axis in enumerate((probes['tangent'], cross.outputs[0], normal.outputs[0])):
                part = self.node('ShaderNodeVectorMath', operation='SCALE')
                self.link(axis, part.inputs[0])
                self.link(coords.outputs[k], part.inputs['Scale'])
                if tangent is None:
                    tangent = part.outputs[0]
                    continue
                total = self.node('ShaderNodeVectorMath', operation='ADD')
                self.link(tangent, total.inputs[0])
                self.link(part.outputs[0], total.inputs[1])
                tangent = total.outputs[0]
            sign = self.node('ShaderNodeAttribute', attribute_name=TANGENT_W_ATTRIBUTE).outputs['Fac']
        else:
            dot = self.node('ShaderNodeVectorMath', operation='DOT_PRODUCT')
            self.link(cross.outputs[0], dot.inputs[0])
            self.link(probes['bitangent'], dot.inputs[1])
            tangent = probes['tangent']
            sign = self.math('MULTIPLY_ADD', self.math('LESS_THAN', dot.outputs['Value'], 0.0), -2.0, 1.0)
        self.inputs['frame'] = dict(normal=self.game_vector(normal.outputs[0]), tangent=self.game_vector(tangent),
                                    sign=sign)
        return self.inputs['frame']

    def uv(self, layer):
        key = 'uv%d' % layer
        if key not in self.inputs:
            if layer >= len(self.uv_maps):
                self.inputs[key] = [0.0, 0.0]
            else:
                uv = self.node('ShaderNodeUVMap', uv_map=self.uv_maps[layer])
                sep = self.node('ShaderNodeSeparateXYZ')
                self.link(uv.outputs['UV'], sep.inputs[0])
                self.inputs[key] = [sep.outputs[0], self.math('SUBTRACT', 1.0, sep.outputs[1])]
        return self.inputs[key]

    def colour(self):
        if 'colour' not in self.inputs:
            if self.colour_attribute:
                attr = self.node('ShaderNodeAttribute', attribute_type='GEOMETRY', attribute_name=self.colour_attribute)
                sep = self.node('ShaderNodeSeparateColor')
                self.link(attr.outputs['Color'], sep.inputs[0])
                self.inputs['colour'] = [sep.outputs[0], sep.outputs[1], sep.outputs[2], attr.outputs['Alpha']]
            else:
                self.inputs['colour'] = [1.0, 1.0, 1.0, 1.0]
        return self.inputs['colour']

    def view(self):
        """(camera-to-point offset, camera position) as game vectors."""
        if 'view' not in self.inputs:
            g = self.geometry()
            camera = self.node('ShaderNodeCameraData')
            towards = self.node('ShaderNodeVectorMath', operation='SCALE')
            self.link(g.outputs['Incoming'], towards.inputs[0])
            self.link(camera.outputs['View Distance'], towards.inputs['Scale'])
            offset = self.node('ShaderNodeVectorMath', operation='SCALE')
            self.link(towards.outputs[0], offset.inputs[0])
            offset.inputs['Scale'].default_value = -1.0
            eye = self.node('ShaderNodeVectorMath', operation='ADD')
            self.link(g.outputs['Position'], eye.inputs[0])
            self.link(towards.outputs[0], eye.inputs[1])
            self.inputs['view'] = (self.game_vector(offset.outputs[0]), self.game_vector(eye.outputs[0]))
        return self.inputs['view']

    def input(self, name):
        axis = {'x': 0, 'y': 1, 'z': 2, 'w': 3}
        if name in self.fixed:
            return float(self.fixed[name])
        if name in ('VIEW.x', 'VIEW.y', 'VIEW.z'):
            return self.view()[0][axis[name[-1]]]
        if name in ('CAMERA.x', 'CAMERA.y', 'CAMERA.z'):
            return self.view()[1][axis[name[-1]]]
        if name == 'SV_IsFrontFace':
            return self.math('SUBTRACT', 1.0, self.geometry().outputs['Backfacing'])
        semantic, _, component = name.partition('.')
        c = axis.get(component)
        if semantic == 'TEXCOORD' and c in (0, 1):
            return self.uv(0)[c]
        if semantic == 'TEXCOORD1' and c in (0, 1):
            return self.uv(1)[c]
        if semantic == 'TEXCOORD2' and c in (0, 1, 2):
            return self.frame()['normal'][c]
        if semantic == 'TEXCOORD3':
            return self.frame()['sign'] if c == 3 else self.frame()['tangent'][c]
        if semantic == 'TEXCOORD4':
            return self.colour()[c]
        raise ValueError('Recipe input not available in Blender: ' + name)

    # -- textures
    def lookup(self, n, x, rest):
        """A table lookup (surface.lookup_tables): table[X - low] where X is an integer in the table and the entry is present,
        else rest. The table is a one-row float32 image (R value, G present), read at the texel centre with Closest."""
        width = len(n['table'])
        key = (n['low'], tuple(n['table']), tuple(n['present']))
        if key not in self.tables:
            image = bpy.data.images.new('RC RA lookup %d' % len(self.tables), width=width, height=1, float_buffer=True,
                                        alpha=True)
            image.colorspace_settings.name = 'Non-Color'
            image.use_half_precision = False
            pixels = []
            for value, present in zip(n['table'], n['present']):
                pixels += [value, 1.0 if present else 0.0, 0.0, 1.0]
            image.pixels.foreach_set(pixels)
            image.file_format = 'OPEN_EXR'   # packed as float32 EXR: the values survive saving exactly
            image.pack()
            self.tables[key] = image
        if isinstance(x, float):   # a constant index: the chain's own answer
            k = x - n['low']
            inside = x == int(x) and 0 <= k < width and n['present'][int(k)]
            return float(n['table'][int(k)]) if inside else rest
        index = self.math('SUBTRACT', x, float(n['low']))
        combine = self.node('ShaderNodeCombineXYZ')
        self.feed(self.math('DIVIDE', self.math('ADD', index, 0.5), float(width)), combine.inputs[0])
        combine.inputs[1].default_value = 0.5
        tex = self.node('ShaderNodeTexImage', image=self.tables[key], interpolation='Closest', extension='EXTEND')
        tex.name = 'Lookup %d' % n['low']
        self.link(combine.outputs[0], tex.inputs['Vector'])
        sep = self.node('ShaderNodeSeparateColor')
        self.link(tex.outputs['Color'], sep.inputs[0])
        whole = self.node('ShaderNodeMath', operation='COMPARE')   # X is an integer: eq(X, key) can hold
        self.link(x, whole.inputs[0])
        self.feed(self.math('ROUND', x), whole.inputs[1])
        whole.inputs[2].default_value = 0.0
        inside = self.math('MULTIPLY', self.math('GREATER_THAN', index, -0.5), self.math('LESS_THAN', index, width - 0.5))
        hit = self.math('MULTIPLY', self.math('MULTIPLY', whole.outputs[0], inside), sep.outputs[1])
        return self.operation('select', [hit, sep.outputs[0], rest])

    def sample(self, index):
        if index in self.samples:
            return self.samples[index]
        n = self.recipe['nodes'][index]
        image = self.images.get(n['binding'])
        if image is None:
            raise ValueError('No image for ' + n['binding'])
        if isinstance(image, Cube):
            self.samples[index] = self.cube(image, n)
            return self.samples[index]
        u, v = self.value(n['args'][0]), self.value(n['args'][1])
        if isinstance(image, Volume):
            self.samples[index] = self.volume(image, u, v, self.value(n['args'][2]), n['binding'])
            return self.samples[index]
        combine = self.node('ShaderNodeCombineXYZ')
        flipped = self.math('SUBTRACT', 1.0, v) if not isinstance(v, float) else 1.0 - v
        self.feed(u, combine.inputs[0])
        self.feed(flipped, combine.inputs[1])

        def lookup(img, label):
            # The texture's own sampler (texture.sampler_state): Closest for point filtering; one extension when both axes
            # share an address mode, else each axis folded by hand into a repeating lookup: mirror ping-pongs, and mirror
            # and clamp hold the coordinate between the edge texels' centres, where a bilinear read clamps to the edge
            # texel (Blender's v = 1 - the game's v, and both folds are symmetric about 0.5).
            point = img.get(SAMPLER_FILTER, 1) == 0
            interpolation = 'Closest' if point else self.interpolation
            address = list(img.get(SAMPLER_ADDRESS, (1, 1)))
            vector = combine.outputs[0]
            if address[0] == address[1]:
                extension = EXTENSIONS.get(address[0], 'REPEAT')
            else:
                extension = 'REPEAT'
                folded = self.node('ShaderNodeCombineXYZ')
                for axis, (mode, coordinate, size) in enumerate(zip(address, (u, flipped), img.size)):
                    if mode in (2, 3):
                        if mode == 2:
                            coordinate = self.math('PINGPONG', coordinate, 1.0)
                        edge = 0.5 / max(1, size)
                        coordinate = self.math('MINIMUM', self.math('MAXIMUM', coordinate, edge), 1.0 - edge)
                    self.feed(coordinate, folded.inputs[axis])
                vector = folded.outputs[0]
            tex = self.node('ShaderNodeTexImage', image=img, interpolation=interpolation, extension=extension)
            tex.name = label
            self.link(vector, tex.inputs['Vector'])
            sep = self.node('ShaderNodeSeparateColor')
            self.link(tex.outputs['Color'], sep.inputs[0])
            return [sep.outputs[0], sep.outputs[1], sep.outputs[2], tex.outputs['Alpha']]
        if not isinstance(image, list):
            self.samples[index] = lookup(image, 'Unit %s' % n['binding'])
            return self.samples[index]
        # Array slice round(z), clamped to the array, picks one slice's lookup.
        last = float(len(image) - 1)
        z = self.math('MINIMUM', self.math('MAXIMUM', self.math('ROUND', self.value(n['args'][2])), 0.0), last)
        channels = [0.0, 0.0, 0.0, 0.0]
        for k, img in enumerate(image):
            pick = self.node('ShaderNodeMath', operation='COMPARE')
            self.link(z, pick.inputs[0])
            pick.inputs[1].default_value = float(k)
            pick.inputs[2].default_value = 0.25
            looked = lookup(img, 'Unit %s slice %d' % (n['binding'], k))
            channels = [self.math('MULTIPLY_ADD', pick.outputs[0], c, total) if k else
                        self.math('MULTIPLY', pick.outputs[0], c) for c, total in zip(looked, channels)]
        self.samples[index] = channels
        return channels


    def cube(self, cube, n):
        """A cube map lookup along the game direction (the sample's first three address lanes) as the Vector of an Environment
        Texture on the equirectangular image: u = 0.5 - atan2(y, x) / 2 pi, v = 0.5 + atan2(z, hypot(x, y)) / pi, the mapping
        nwo.games.rcra.blender_export.equirect_directions inverts. Alpha comes from the second image, or is 1."""
        direction = self.node('ShaderNodeCombineXYZ')
        for k in range(3):
            self.feed(self.value(n['args'][k]), direction.inputs[k])

        def look(image, label):
            tex = self.node('ShaderNodeTexEnvironment', image=image, interpolation=self.interpolation)
            tex.name = label
            self.link(direction.outputs[0], tex.inputs['Vector'])
            sep = self.node('ShaderNodeSeparateColor')
            self.link(tex.outputs['Color'], sep.inputs[0])
            return sep.outputs
        rgb = look(cube.image, 'Unit %s cube' % n['binding'])
        alpha = look(cube.alpha, 'Unit %s cube alpha' % n['binding'])[0] if cube.alpha is not None else 1.0
        return [rgb[0], rgb[1], rgb[2], alpha]

    def volume(self, vol, u, v, z, binding):
        """Trilinear wrap lookup in a padded atlas: bilinear in the slices floor(s) and floor(s) + 1 (mod depth), s = z depth
        - 0.5, mixed by frac(s)."""
        d, cols, w, h = float(vol.depth), vol.columns, float(vol.width), float(vol.height)
        rows = -(-vol.depth // cols)
        aw, ah = cols * (w + 2.0), rows * (h + 2.0)
        s = self.math('SUBTRACT', self.math('MULTIPLY', z, d), 0.5)
        k0 = self.math('FLOOR', s)
        f = self.math('SUBTRACT', s, k0)
        fu, fv = self.math('FRACT', u), self.math('FRACT', v)
        looked = []
        for step in (0.0, 1.0):
            k = self.math('FLOORED_MODULO', self.math('ADD', k0, step), d)
            row = self.math('FLOOR', self.math('DIVIDE', k, float(cols)))
            col = self.math('SUBTRACT', k, self.math('MULTIPLY', row, float(cols)))
            x = self.math('DIVIDE', self.math('ADD', self.math('MULTIPLY', col, w + 2.0), self.math('MULTIPLY_ADD', fu, w, 1.0)), aw)
            y = self.math('DIVIDE', self.math('ADD', self.math('MULTIPLY', row, h + 2.0), self.math('MULTIPLY_ADD', fv, h, 1.0)), ah)
            combine = self.node('ShaderNodeCombineXYZ')
            self.feed(x, combine.inputs[0])
            self.feed(self.math('SUBTRACT', 1.0, y), combine.inputs[1])   # atlas rows are stored top first
            tex = self.node('ShaderNodeTexImage', image=vol.image, interpolation=self.interpolation, extension='CLIP')
            tex.name = 'Unit %s volume %d' % (binding, int(step))
            self.link(combine.outputs[0], tex.inputs['Vector'])
            sep = self.node('ShaderNodeSeparateColor')
            self.link(tex.outputs['Color'], sep.inputs[0])
            looked.append([sep.outputs[0], sep.outputs[1], sep.outputs[2], tex.outputs['Alpha']])
        return [self.math('MULTIPLY_ADD', f, self.math('SUBTRACT', b, a), a) for a, b in zip(*looked)]


SURFACE_OUTPUTS = (('Albedo', 'NodeSocketColor'), ('F0', 'NodeSocketColor'), ('Gloss', 'NodeSocketFloat'),
                   ('Normal', 'NodeSocketVector'), ('Occlusion', 'NodeSocketFloat'), ('Emission', 'NodeSocketFloat'),
                   ('Alpha', 'NodeSocketFloat'), ('Unlit', 'NodeSocketColor'))


def build_surface_group(recipe, images, uv_maps, colour_attribute=None, interpolation='Linear', fixed=None, tangent=False,
                        extras=0, written=None):
    """A node group computing the recipe's surface terms (Albedo, F0, Gloss, Normal, Occlusion, Emission, Alpha, and Unlit:
    a forward technique's unlit colour, nwo.games.rcra.surface.forward_albedo, black without one), and with ``extras``
    the lighting class's first ``extras`` G-buffer fields as Extra 0, Extra 1, ... (their integer values)."""
    digest = recipe_sha256(recipe)
    name = SURFACE_PREFIX + digest[:16]
    group = bpy.data.node_groups.new(name, 'ShaderNodeTree')
    group[RECIPE_PROPERTY] = digest
    for socket, kind in SURFACE_OUTPUTS:
        _socket(group, socket, 'OUTPUT', kind)
    for k in range(extras):
        _socket(group, 'Extra %d' % k, 'OUTPUT', 'NodeSocketFloat')
    out = group.nodes.new('NodeGroupOutput')
    em = _Emitter(group, recipe, images, uv_maps, colour_attribute, interpolation, fixed, tangent)
    em.written = written
    terms = {k: em.value(i) for k, i in recipe['terms'].items()}

    def combine(names, kind):
        node = em.node(kind)
        for k, n in enumerate(names):
            em.feed(terms[n], node.inputs[k])
        return node.outputs[0]
    em.link(combine(('albedo.r', 'albedo.g', 'albedo.b'), 'ShaderNodeCombineColor'), out.inputs['Albedo'])
    em.link(combine(('f0.r', 'f0.g', 'f0.b'), 'ShaderNodeCombineColor'), out.inputs['F0'])
    for name in ('unlit.r', 'unlit.g', 'unlit.b'):
        terms.setdefault(name, 0.0)
    em.link(combine(('unlit.r', 'unlit.g', 'unlit.b'), 'ShaderNodeCombineColor'), out.inputs['Unlit'])
    # Game normal (x, y, z) -> Blender (x, -z, y), normalised.
    normal = em.node('ShaderNodeCombineXYZ')
    em.feed(terms['normal.x'], normal.inputs[0])
    em.feed(em.math('MULTIPLY', terms['normal.z'], -1.0) if not isinstance(terms['normal.z'], float)
            else -terms['normal.z'], normal.inputs[1])
    em.feed(terms['normal.y'], normal.inputs[2])
    unit = em.node('ShaderNodeVectorMath', operation='NORMALIZE')
    em.link(normal.outputs[0], unit.inputs[0])
    em.link(unit.outputs[0], out.inputs['Normal'])
    for socket, term in (('Gloss', 'gloss'), ('Occlusion', 'occlusion'), ('Emission', 'emission')):
        em.feed(terms[term], out.inputs[socket])
    for k in range(extras):
        em.feed(terms['extra.%d' % k], out.inputs['Extra %d' % k])
    clip = terms['clip']
    keep = em.math('SUBTRACT', 1.0, clip) if not isinstance(clip, float) else 1.0 - clip
    if 'coverage' in terms:   # the fraction of the surface the program keeps (fur shells): alpha, cut by the discard
        cover = terms['coverage']
        keep = cover * keep if isinstance(cover, float) and isinstance(keep, float) else em.math('MULTIPLY', cover, keep)
    em.feed(keep, out.inputs['Alpha'])
    out.location = ((em.count // 40 + 1) * 200, 0)
    return group


FORWARD_OUTPUTS = (('Colour', 'NodeSocketColor'), ('Alpha', 'NodeSocketFloat'), ('Background', 'NodeSocketColor'))


def build_forward_group(recipe, images, uv_maps, colour_attribute=None, interpolation='Linear', fixed=None, tangent=False):
    """A node group computing a forward recipe's Colour (HDR), Alpha (with the program's discard applied) and Background
    tint."""
    digest = recipe_sha256(recipe)
    group = bpy.data.node_groups.new(FORWARD_PREFIX + digest[:16], 'ShaderNodeTree')
    group[FORWARD_PROPERTY] = digest
    for socket, kind in FORWARD_OUTPUTS:
        _socket(group, socket, 'OUTPUT', kind)
    out = group.nodes.new('NodeGroupOutput')
    em = _Emitter(group, recipe, images, uv_maps, colour_attribute, interpolation, fixed, tangent)
    terms = {k: em.value(i) for k, i in recipe['terms'].items()}
    colour = em.node('ShaderNodeCombineColor')
    for k, name in enumerate(('colour.r', 'colour.g', 'colour.b')):
        em.feed(terms[name], colour.inputs[k])
    em.link(colour.outputs[0], out.inputs['Colour'])
    tint = em.node('ShaderNodeCombineColor')
    for k, name in enumerate(('background.r', 'background.g', 'background.b')):
        em.feed(terms.get(name, 0.0), tint.inputs[k])
    em.link(tint.outputs[0], out.inputs['Background'])
    clip = terms['clip']
    keep = em.math('SUBTRACT', 1.0, clip) if not isinstance(clip, float) else 1.0 - clip
    alpha = terms['alpha']
    em.feed(alpha * keep if isinstance(alpha, float) and isinstance(keep, float) else em.math('MULTIPLY', alpha, keep),
            out.inputs['Alpha'])
    out.location = ((em.count // 40 + 1) * 200, 0)
    return group


def load_image(path, colourspace, kind='png', width=0, height=0):
    """A unit texture as written by nwo.games.rcra.blender_export: PNG, 16-bit linear PNG, or raw float32 RGBA rows top
    first."""
    if kind == 'float':
        import numpy as np
        name = Path(path).stem
        image = bpy.data.images.get(name)
        if image is None or image.get('rc_source') != str(path):
            data = np.fromfile(str(path), dtype='<f4').reshape(height, width, 4)[::-1]   # Blender rows bottom first
            image = bpy.data.images.new(name, width, height, alpha=True, float_buffer=True)
            image.pixels.foreach_set(np.ascontiguousarray(data).ravel())
            image.file_format = 'OPEN_EXR'
            image['rc_source'] = str(path)
            image.pack()
    else:
        image = bpy.data.images.load(str(path), check_existing=True)
    if kind == 'png16':   # sRGB texels decoded to linear when written (blender_export._save): filtered as data
        colourspace = 'Non-Color'
    if image.colorspace_settings.name != colourspace:   # setting either again, even unchanged, reloads the image
        image.colorspace_settings.name = colourspace
    if image.alpha_mode != 'CHANNEL_PACKED':
        image.alpha_mode = 'CHANNEL_PACKED'
    return image


class _Const(float):
    """A recipe constant's value, carrying its node's index so _SurfaceTemplates knows which sockets it set."""

    def __new__(cls, value, index):
        self = super().__new__(cls, value)
        self.index = index
        return self


class Volume:
    """A 3D texture's padded slice atlas (nwo.games.rcra.blender_export.write_volume_texture)."""

    def __init__(self, image, depth, columns, width, height):
        self.image, self.depth, self.columns, self.width, self.height = image, depth, columns, width, height


class Cube:
    """A cube map as an equirectangular image (nwo.games.rcra.blender_export.write_cube_texture), and its alpha image."""

    def __init__(self, image, alpha=None):
        self.image, self.alpha = image, alpha


def _load_row(row):
    if 'cube' in row:
        alpha = row['cube'].get('alpha')
        return Cube(load_image(row['path'], row['colourspace'], row.get('kind', 'png'), row.get('width', 0), row.get('height', 0)),
                    _load_row(alpha) if alpha else None)
    if 'slices' in row:   # a texture array sampled at a run-time slice: one image per slice
        return [_load_row(r) for r in row['slices']]
    if 'volume' in row:
        v = row['volume']
        image = load_image(row['path'], row['colourspace'], row.get('kind', 'png'), row.get('width', 0), row.get('height', 0))
        return Volume(image, v['depth'], v['columns'], v['width'], v['height'])
    image = load_image(row['path'], row['colourspace'], row.get('kind', 'png'), row.get('width', 0), row.get('height', 0))
    sampler = row.get('sampler')
    if sampler:   # the texture's own sampler state, read by _Emitter.sample
        image[SAMPLER_FILTER] = int(sampler['filter'])
        image[SAMPLER_ADDRESS] = [int(a) for a in sampler['address'][:2]]
    return image


def load_images(rows):
    return {binding: _load_row(row) for binding, row in rows.items()}


class _SurfaceTemplates:
    """Surface groups for recipes that differ only in constants and in which file a 2D texture is, as the shell layers of
    one fur material do: the first of each shape is emitted node by node, the others are copies of it with those socket
    defaults and images replaced. Emitting a node costs far more than copying it, and the result is the same tree."""

    def __init__(self):
        self.built = {}   # shape -> (group, recipe nodes, constants written, images)

    @staticmethod
    def shape(recipe, rows, *settings):
        nodes = [{k: v for k, v in n.items() if n['op'] != 'const' or k not in ('value', 'bits')} for n in recipe['nodes']]
        plain = {b: {k: v for k, v in row.items() if k != 'path'} if not {'cube', 'slices', 'volume'} & set(row) else row
                 for b, row in rows.items()}
        rest = {k: v for k, v in recipe.items() if k not in ('nodes', 'limitations')}
        return json.dumps([nodes, plain, rest, settings], sort_keys=True)

    @staticmethod
    def changed(recipe, nodes):
        """{index: value} of the constants of ``recipe`` that differ from ``nodes``, or None when one of them does more
        than set a socket default: the emitter folds or branches on a constant that is a logarithm's, a lookup's or a
        texture coordinate, a term it negates or subtracts from 1, or one that changes to or from 0, inf or NaN."""
        def kind(x):
            return 'nan' if x != x else 'zero' if x == 0 else 'inf' if math.isinf(x) else 'other'
        changed = {}
        for i, (a, b) in enumerate(zip(recipe['nodes'], nodes)):
            if a['op'] == 'const' and repr(a['value']) != repr(b['value']):
                if kind(float(a['value'])) != 'other' or kind(float(b['value'])) != 'other':
                    return None
                changed[i] = float(a['value'])
        if any(recipe['terms'].get(t) in changed for t in ('normal.z', 'clip', 'coverage')):
            return None
        for n in recipe['nodes']:
            args = n['args'] if n['op'] in ('log2', 'lookup') else n['args'][:2] if n['op'] == 'sample' else ()
            if any(a in changed for a in args):
                return None
        return changed

    def group(self, recipe, rows, images, uv_maps, colour_attribute, tangent, extras):
        """build_surface_group(...) of ``recipe``, copied from an earlier one where only constants and images differ."""
        shape = self.shape(recipe, rows, uv_maps, colour_attribute, tangent, extras)
        found = self.built.get(shape)
        changed = self.changed(recipe, found[1]) if found else None
        if changed is None:
            written = []
            group = build_surface_group(recipe, images, uv_maps, colour_attribute, tangent=tangent, extras=extras,
                                        written=written)
            # A recipe split into part groups, or with lookup tables, is not copied (the parts and tables are its own).
            if not any(n.bl_idname == 'ShaderNodeGroup' for n in group.nodes) and not any(
                    n['op'] == 'lookup' for n in recipe['nodes']):
                self.built.setdefault(shape, (group, recipe['nodes'], written, images))
            return group
        template, _nodes, written, old = found
        digest = recipe_sha256(recipe)
        group = template.copy()
        group.name = SURFACE_PREFIX + digest[:16]
        group[RECIPE_PROPERTY] = digest
        for index, node, identifier in written:
            if index in changed:
                next(s for s in group.nodes[node].inputs if s.identifier == identifier).default_value = changed[index]
        swapped = {old[b]: images[b] for b in images if isinstance(images[b], bpy.types.Image) and images[b] != old[b]}
        if swapped:
            for node in group.nodes:
                if node.bl_idname == 'ShaderNodeTexImage' and node.image in swapped:
                    node.image = swapped[node.image]
        return group


def _surface_shader(tree, entry, images, uv_maps, colour_attribute, blended, tangent=False, templates=None):
    """The surface group feeding the BRDF group; returns the shader socket (alpha clip applied when opaque)."""
    recipe = entry['recipe']
    fields = class_fields(recipe)
    extras = 1 + max(k for _name, k in fields) if fields else 1 if entry.get('own_ambient') else 0
    if templates is None:
        surface = build_surface_group(recipe, images, uv_maps, colour_attribute, tangent=tangent, extras=extras)
    else:
        surface = templates.group(recipe, entry['images'], images, uv_maps, colour_attribute, tangent, extras)
    s = tree.nodes.new('ShaderNodeGroup')
    s.node_tree, s.name, s.location = surface, 'Translated surface', (0, 0)
    b = tree.nodes.new('ShaderNodeGroup')
    brdf = CLASS_BUILDERS[lighting_class(recipe)]() if fields else build_brdf_group()
    b.node_tree, b.name, b.location = brdf, 'Game BRDF', (300, 0)
    for socket in ('Albedo', 'F0', 'Gloss', 'Normal', 'Occlusion') + (() if blended else ('Emission',)):
        tree.links.new(s.outputs[socket], b.inputs[socket])
    for socket, k in fields or ():
        tree.links.new(s.outputs['Extra %d' % k], b.inputs[socket])
    if 'Skin profile' in b.inputs:   # the material's skin profile texel (blender_export), constant per material
        b.inputs['Skin profile'].default_value = tuple(entry.get('skin_profile', (0.0, 0.0, 0.0))[:3]) + (1.0,)
    body = b.outputs['Shader']
    if not blended and 'unlit.r' in recipe['terms']:   # a forward technique's unlit colour, added unlit
        glow = tree.nodes.new('ShaderNodeEmission')
        glow.name, glow.location = 'Forward unlit colour', (300, -250)
        tree.links.new(s.outputs['Unlit'], glow.inputs['Color'])
        glow.inputs['Strength'].default_value = 1.0
        add = tree.nodes.new('ShaderNodeAddShader')
        add.name, add.location = 'Lit + unlit', (430, 0)
        tree.links.new(body, add.inputs[0])
        tree.links.new(glow.outputs[0], add.inputs[1])
        body = add.outputs[0]
    if entry.get('own_ambient'):   # a forward program's own light (nwo.games.rcra.own_ambient)
        from nwo.export.rcra_own_ambient import add_own_ambient
        body = add_own_ambient(tree, s, b, body, entry['own_ambient']['base_scale'])
    clip = recipe['nodes'][recipe['terms']['clip']]
    if clip['op'] != 'const' or clip['value'] or 'coverage' in recipe['terms']:
        # alpha-tested (the writer's discard) or partly covered (a fur shell): a transparent mix
        mix = tree.nodes.new('ShaderNodeMixShader')
        clear = tree.nodes.new('ShaderNodeBsdfTransparent')
        mix.location, clear.location = (560, 0), (300, -250)
        tree.links.new(s.outputs['Alpha'], mix.inputs['Fac'])
        tree.links.new(clear.outputs[0], mix.inputs[1])
        tree.links.new(body, mix.inputs[2])
        return mix.outputs[0], surface
    return body, surface


def _forward_shader(tree, entry, images, uv_maps, colour_attribute, lit, tangent=False):
    """The forward group composed over a Transparent BSDF by the entry's blend mode."""
    group = build_forward_group(entry['forward'], images, uv_maps, colour_attribute, tangent=tangent)
    f = tree.nodes.new('ShaderNodeGroup')
    f.node_tree, f.name, f.location = group, 'Translated forward', (0, -400)
    nodes, links = tree.nodes, tree.links
    clear = nodes.new('ShaderNodeBsdfTransparent')
    clear.location = (300, -600)
    mode = entry['blend']
    if mode == 'modulate':
        tint = nodes.new('ShaderNodeMix')
        tint.data_type, tint.location = 'RGBA', (300, -400)
        links.new(f.outputs['Alpha'], tint.inputs['Factor'])
        tint.inputs['A'].default_value = (1.0, 1.0, 1.0, 1.0)
        links.new(f.outputs['Colour'], tint.inputs['B'])
        links.new(tint.outputs['Result'], clear.inputs['Color'])
        return clear.outputs[0], group
    emit = nodes.new('ShaderNodeEmission')
    emit.location = (300, -400)
    links.new(f.outputs['Colour'], emit.inputs['Color'])
    total = nodes.new('ShaderNodeAddShader')
    total.location = (1000, -400)
    links.new(clear.outputs[0], total.inputs[0])
    if mode == 'additive':
        through = nodes.new('ShaderNodeVectorMath')   # 1 + alpha B
        through.operation, through.location = 'MULTIPLY_ADD', (120, -600)
        links.new(f.outputs['Background'], through.inputs[0])
        links.new(f.outputs['Alpha'], through.inputs[1])
        through.inputs[2].default_value = (1.0, 1.0, 1.0)
        links.new(through.outputs[0], clear.inputs['Color'])
        if lit is None:
            links.new(f.outputs['Alpha'], emit.inputs['Strength'])
            links.new(emit.outputs[0], total.inputs[1])
            return total.outputs[0], group
    else:
        through = nodes.new('ShaderNodeMix')   # mix(white, B, alpha) = 1 - alpha + alpha B
        through.data_type, through.location = 'RGBA', (120, -600)
        links.new(f.outputs['Alpha'], through.inputs['Factor'])
        through.inputs['A'].default_value = (1.0, 1.0, 1.0, 1.0)
        links.new(f.outputs['Background'], through.inputs['B'])
        links.new(through.outputs['Result'], clear.inputs['Color'])
    body = emit.outputs[0]
    if lit is not None:
        combine = nodes.new('ShaderNodeAddShader')
        combine.location = (560, -400)
        links.new(lit, combine.inputs[0])
        links.new(emit.outputs[0], combine.inputs[1])
        body = combine.outputs[0]
    weight = nodes.new('ShaderNodeMixShader')   # alpha x body: the first input is left empty (no light)
    weight.location = (800, -400)
    links.new(f.outputs['Alpha'], weight.inputs['Fac'])
    links.new(body, weight.inputs[2])
    links.new(weight.outputs[0], total.inputs[1])
    return total.outputs[0], group


BACK_FACE_CULL = 'Back faces culled'


def cull_back_faces(tree, shader):
    """``shader`` on front faces and a white Transparent BSDF on back faces (Geometry Backfacing): the game's back-face
    culling of a single-sided material, which Cycles does not apply from ``use_backface_culling``. Returns the output."""
    geometry = tree.nodes.new('ShaderNodeNewGeometry')
    clear = tree.nodes.new('ShaderNodeBsdfTransparent')
    cull = tree.nodes.new('ShaderNodeMixShader')
    cull.name = cull.label = BACK_FACE_CULL
    geometry.location, clear.location, cull.location = (800, 250), (800, 100), (950, 0)
    tree.links.new(geometry.outputs['Backfacing'], cull.inputs['Fac'])
    tree.links.new(shader, cull.inputs[1])
    tree.links.new(clear.outputs[0], cull.inputs[2])
    return cull.outputs[0]


CAMERA_ONLY = 'Seen by camera rays only'


def camera_rays_only(tree, shader):
    """``shader`` for camera rays and a white Transparent BSDF for every other ray (Light Path Is Camera Ray): a material
    the game draws in its blended (forward) layer lights nothing behind it and shows in no reflection. Its draws come
    after the screen-space reflections and outside the shadow and probe passes, so without this Cycles would shade a
    cockpit under 75 % glass with a quarter of its light. Returns the output."""
    path = tree.nodes.new('ShaderNodeLightPath')
    clear = tree.nodes.new('ShaderNodeBsdfTransparent')
    seen = tree.nodes.new('ShaderNodeMixShader')
    seen.name = seen.label = CAMERA_ONLY
    path.location, clear.location, seen.location = (950, 300), (950, 150), (1050, 0)
    tree.links.new(path.outputs['Is Camera Ray'], seen.inputs['Fac'])
    tree.links.new(clear.outputs[0], seen.inputs[1])
    tree.links.new(shader, seen.inputs[2])
    return seen.outputs[0]


def apply_recipe(material, entry, uv_maps, colour_attribute=None, tangent=False, templates=None):
    """Replace ``material``'s nodes with the translated material.

    ``entry``: dict(blend, recipe (G-buffer surface), forward (blended materials), images {binding: row}, limitations,
    double_sided (the flags word's DoubleSided, which sets the back-face culling; a single-sided blended material
    also passes its back faces through in Cycles, ``cull_back_faces``)). A blended material is seen by camera rays only
    (``camera_rays_only``).
    An opaque entry needs ``recipe``; a blended one needs ``forward`` and uses ``recipe`` for its lit part when present
    (an additive one only with ``forward_lit``).
    ``tangent``: the mesh carries the decoded tangent (``store_tangent_frame``); else the UV0 frame stands in, labelled."""
    mode = entry.get('blend', 'opaque')
    if mode not in BLEND_MODES:
        raise ValueError('Unknown blend mode ' + str(mode))
    images = load_images(entry['images'])
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    output = tree.nodes.new('ShaderNodeOutputMaterial')
    output.location = (1100, 0)
    shader, surface, forward = None, None, None
    if entry.get('recipe'):
        shader, surface = _surface_shader(tree, entry, images, uv_maps, colour_attribute, mode != 'opaque', tangent,
                                          templates)
    if mode != 'opaque':
        lit = (mode == 'blended' and not entry.get('unlit')) or (mode == 'additive' and entry.get('forward_lit'))
        shader, forward = _forward_shader(tree, entry, images, uv_maps, colour_attribute, shader if lit else None,
                                          tangent)
        if hasattr(material, 'surface_render_method'):   # EEVEE draws it sorted and blended
            material.surface_render_method = 'BLENDED'
    if shader is None:
        raise ValueError('Entry has no surface recipe')
    if mode != 'opaque' and entry.get('double_sided') is False:
        # Cycles ignores use_backface_culling: without this a closed glass shell draws its far side as a second layer
        shader = cull_back_faces(tree, shader)
    if mode != 'opaque':   # the game's blended layer casts no shadow and is in no reflection or probe
        shader = camera_rays_only(tree, shader)
    tree.links.new(shader, output.inputs['Surface'])
    for key, group, prop in (('recipe', surface, RECIPE_PROPERTY), ('forward', forward, FORWARD_PROPERTY)):
        if group is not None:
            material[prop] = group[prop]
        elif prop in material:
            del material[prop]
    material['rc_rcra_blend'] = mode
    if 'double_sided' in entry:   # the flags word's DoubleSided: the game draws both faces without back-face culling
        material.use_backface_culling = not entry['double_sided']
        material['rc_rcra_double_sided'] = bool(entry['double_sided'])
    material['rc_rcra_limitations'] = '\n'.join(entry.get('limitations', []) + ([] if tangent else [NO_TANGENT_NOTE]))
    material['rc_rcra_tangent'] = bool(tangent)
    return material


def store_vertex_colour(mesh):
    """Rewrite an imported mesh's colour section (point attribute COLOUR_ATTRIBUTE: the bytes / 255, RGBA) as TEXCOORD4,
    the engine model vertex program's colour squared per channel, in the float colour attribute VERTEX_COLOUR: Cycles
    interpolates it across the triangle as the game interpolates the square. Returns the attribute name, or None when
    the mesh has no colour section (the material then reads 1, the engine's value without a colour stream)."""
    import numpy as np
    source = mesh.attributes.get(COLOUR_ATTRIBUTE)
    if source is None or source.domain != 'POINT':
        return None
    values = np.empty(len(mesh.vertices) * 4, np.float32)
    source.data.foreach_get('color' if source.data_type in ('FLOAT_COLOR', 'BYTE_COLOR') else 'vector', values)
    if mesh.attributes.get(VERTEX_COLOUR) is not None:
        mesh.attributes.remove(mesh.attributes[VERTEX_COLOUR])
    mesh.attributes.new(VERTEX_COLOUR, 'FLOAT_COLOR', 'POINT').data.foreach_set('color', values * values)
    mesh.attributes.remove(mesh.attributes[COLOUR_ATTRIBUTE])
    return VERTEX_COLOUR


def store_tangent_frame(mesh):
    """Rewrite an imported mesh's decoded tangent (point attribute TANGENT_ATTRIBUTE: native xyz and TEXCOORD3.w, which
    the glTF importer makes a float colour attribute) as its coordinates (a, b, c) in Blender's UV0 tangent frame at each
    corner (corner attribute TANGENT_FRAME): T = a t + b (n x t) + c n, with t the MikkTSpace tangent of the first UV map
    and n the corner normal; and w as the point attribute TANGENT_W_ATTRIBUTE. The source attribute is removed, so it is
    not taken for the vertex colour. Returns False, leaving the mesh unchanged, when it has no decoded tangent or no UV
    map."""
    import numpy as np
    source = mesh.attributes.get(TANGENT_ATTRIBUTE)
    if source is None or source.domain != 'POINT' or not mesh.uv_layers or not len(mesh.loops):
        return False
    packed = np.empty(len(mesh.vertices) * 4, np.float32)
    source.data.foreach_get('color' if source.data_type in ('FLOAT_COLOR', 'BYTE_COLOR') else 'vector', packed)
    packed = packed.reshape(-1, 4)
    native, w = packed[:, :3].astype(np.float64), packed[:, 3].copy()
    tangent = np.stack((native[:, 0], -native[:, 2], native[:, 1]), 1)   # game (x, y, z) = Blender (x, z, -y)
    mesh.calc_tangents(uvmap=mesh.uv_layers[0].name)
    count = len(mesh.loops)
    t, n = np.empty(count * 3, np.float32), np.empty(count * 3, np.float32)
    vertex = np.empty(count, np.int32)
    mesh.loops.foreach_get('tangent', t)
    mesh.loops.foreach_get('normal', n)
    mesh.loops.foreach_get('vertex_index', vertex)
    mesh.free_tangents()
    t, n = t.reshape(-1, 3).astype(np.float64), n.reshape(-1, 3).astype(np.float64)
    # Solved in the basis the material rebuilds from, which is skewed where Blender's tangent is not orthogonal to the
    # corner normal (degenerate UV triangles); least squares where it is singular (no UV tangent).
    basis = np.stack((t, np.cross(n, t), n), 2)
    coords = (np.linalg.pinv(basis) @ tangent[vertex][:, :, None])[:, :, 0].astype(np.float32)
    for name in (TANGENT_FRAME, TANGENT_W_ATTRIBUTE):
        if mesh.attributes.get(name) is not None:
            mesh.attributes.remove(mesh.attributes[name])
    mesh.attributes.new(TANGENT_FRAME, 'FLOAT_VECTOR', 'CORNER').data.foreach_set('vector', coords.ravel())
    mesh.attributes.new(TANGENT_W_ATTRIBUTE, 'FLOAT', 'POINT').data.foreach_set('value', w)
    mesh.attributes.remove(mesh.attributes[TANGENT_ATTRIBUTE])
    return True


def translated(material):
    """True for a material apply_recipe built."""
    return bool(material.get(RECIPE_PROPERTY) or material.get(FORWARD_PROPERTY))


def _group_nodes(group):
    """The nodes of a translated group and of its part groups."""
    for node in group.nodes:
        yield node
        if node.type == 'GROUP' and node.node_tree is not None and node.node_tree.name.startswith(group.name + ' part '):
            yield from _group_nodes(node.node_tree)


def _images_missing(material, group):
    problems = []
    for node in _group_nodes(group):
        if node.type in ('TEX_IMAGE', 'TEX_ENVIRONMENT'):
            image = node.image
            if image is None or not (image.packed_file or image.has_data or image.size[0]):
                problems.append('%s: %s has no image data' % (material.name, node.name))
    return problems


def validate_material(material):
    """Problems with a translated material after a reopen; empty when it is intact."""
    if not translated(material):
        return ['%s: no translated recipe' % material.name]
    problems = []
    tree = material.node_tree
    mode = material.get('rc_rcra_blend', 'opaque')
    if 'rc_rcra_double_sided' in material and material.use_backface_culling == bool(material['rc_rcra_double_sided']):
        problems.append('%s: back-face culling does not follow the DoubleSided flag' % material.name)
    if mode != 'opaque' and material.get('rc_rcra_double_sided', True) is False:
        cull = tree.nodes.get(BACK_FACE_CULL) if tree else None
        if cull is None or not any(link.from_node == cull for link in tree.links if link.to_node.type == 'MIX_SHADER'
                                   and link.to_node.name == CAMERA_ONLY):
            problems.append('%s: single-sided blended material draws its back faces in Cycles' % material.name)
    if mode != 'opaque':
        seen = tree.nodes.get(CAMERA_ONLY) if tree else None
        if seen is None or not any(link.from_node == seen for link in tree.links if link.to_node.type == 'OUTPUT_MATERIAL'):
            problems.append('%s: blended material blocks light in Cycles' % material.name)
    digest = material.get(RECIPE_PROPERTY)
    if mode == 'opaque' and not digest:
        problems.append('%s: opaque material without a surface recipe' % material.name)
    if digest:
        surface = tree.nodes.get('Translated surface') if tree else None
        brdf = tree.nodes.get('Game BRDF') if tree else None
        if surface is None or surface.node_tree is None or surface.node_tree.get(RECIPE_PROPERTY) != digest:
            problems.append('%s: surface group missing or not its recipe' % material.name)
        if (brdf is None or brdf.node_tree is None
                or brdf.node_tree.get('rc_version') != GROUP_VERSIONS.get(brdf.node_tree.name)):
            problems.append('%s: BRDF group missing or out of date' % material.name)
        if surface is not None and surface.node_tree is not None:
            problems += _images_missing(material, surface.node_tree)
            for socket in surface.node_tree.nodes['Group Output'].inputs[:len(SURFACE_OUTPUTS)]:
                if not socket.is_linked and socket.name not in ('Gloss', 'Occlusion', 'Emission', 'Alpha'):
                    problems.append('%s: surface output %s unlinked' % (material.name, socket.name))
    if mode != 'opaque':
        forward = tree.nodes.get('Translated forward') if tree else None
        want = material.get(FORWARD_PROPERTY)
        if not want or forward is None or forward.node_tree is None or forward.node_tree.get(FORWARD_PROPERTY) != want:
            problems.append('%s: forward group missing or not its recipe' % material.name)
        elif not forward.node_tree.nodes['Group Output'].inputs['Colour'].is_linked:
            problems.append('%s: forward colour unlinked' % material.name)
        else:
            problems += _images_missing(material, forward.node_tree)
    return problems


SHELL_LAYER_PROPERTY = 'rc_rcra_fur_layer'
PS3_BLEND_PROPERTY = 'nwo_ps3_blend'      # nwo.export.luna_blender: the blend mode of its materials
# Where the control map's height is 0 (a sheep's legs, ears and eyelids) every shell lies on the skin. A Cycles ray that
# crosses a shell's transparent part there misses the skin at the same distance and passes through the body, so the
# skin vanished. Each shell is lifted by this fraction of its own height (Displace mid level), at most 2 % of the fur
# length: a presentation offset, not game data.
SHELL_LIFT = 0.02


def _fur_mesh(obj, material):
    """A copy of ``obj``'s mesh holding only the faces that use ``material`` (the fur), with their vertices."""
    import bmesh
    slots = {i for i, slot in enumerate(obj.material_slots) if slot.material == material}
    mesh = obj.data.copy()
    mesh.name = obj.data.name + ' fur'
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.material_index not in slots], context='FACES')
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context='VERTS')
    bm.to_mesh(mesh)
    bm.free()
    return mesh


# Stitching and other blended strips lie on the opaque surface below them. A Cycles ray that crosses such a strip's
# transparent part misses the surface at the same distance and shows what is behind it (black triangles along the seams of
# Ratchet's gloves). The strips are lifted by this many metres: a presentation offset, not game data.
LAYER_LIFT = 1.5e-4
LAYER_ON_SURFACE = 1e-4   # metres: a blended face whose centre is closer than this lies on the surface


def lift_coincident_layers():
    """Move the blended faces that lie on an opaque face of their own mesh LAYER_LIFT along their vertex normals, in the
    mesh and every shape key. Faces that only touch the surface (eyelashes at their roots, a glass pane at its frame) and
    vertices an opaque face shares stay. Returns the number of vertices moved."""
    from mathutils.bvhtree import BVHTree
    moved, done = 0, set()
    for obj in list(bpy.data.objects):
        if obj.type != 'MESH' or obj.data in done or SHELL_LAYER_PROPERTY in obj:
            continue
        mesh = obj.data
        blended = {i for i, slot in enumerate(obj.material_slots)
                   if slot.material is not None and slot.material.get('rc_rcra_blend', 'opaque') != 'opaque'}
        if not blended:
            continue
        done.add(mesh)
        opaque = [tuple(face.vertices) for face in mesh.polygons if face.material_index not in blended]
        if not opaque:
            continue
        scale = sum(obj.matrix_world.to_scale()) / 3.0 or 1.0
        tree = BVHTree.FromPolygons([v.co for v in mesh.vertices], opaque)
        lifted = set()
        for face in mesh.polygons:
            if face.material_index in blended and tree.find_nearest(face.center, LAYER_ON_SURFACE / scale)[0] is not None:
                lifted.update(face.vertices)
        lifted.difference_update(v for face in opaque for v in face)
        if not lifted:
            continue
        offsets = {v: mesh.vertices[v].normal * (LAYER_LIFT / scale) for v in lifted}
        for v, offset in offsets.items():
            mesh.vertices[v].co += offset
        for key in mesh.shape_keys.key_blocks if mesh.shape_keys else ():
            for v, offset in offsets.items():
                key.data[v].co += offset
        mesh.update()
        moved += len(lifted)
        print('LAYERS LIFTED', obj.name, len(lifted), 'vertices', flush=True)
    return moved


EFFECT_TRANSPARENT_BOUNCES = 64


def raise_transparent_bounces(scene, materials):
    """Let Cycles rays through what the exported ``materials`` stack: every fur shell twice (front and back of the strand
    layer), and the transparent layers of a visual effect or a PS3 material (nwo.export.luna_blender). A ray that runs out of transparent bounces returns black."""
    from nwo.pipeline.scene_defaults import EFFECT_PROPERTY
    cycles = getattr(scene, 'cycles', None)
    if cycles is None:
        return
    shells = max([int(m.get(SHELL_LAYER_PROPERTY, 0)) for m in materials] + [0])
    needed = 2 * shells + 8 if shells else 0
    if any(m.get(EFFECT_PROPERTY) or m.get(PS3_BLEND_PROPERTY) in ('blended', 'additive') for m in materials):
        needed += EFFECT_TRANSPARENT_BOUNCES
    cycles.transparent_max_bounces = max(cycles.transparent_max_bounces, needed)


def make_invisible(material):
    """Draw nothing: a visual effect whose material does not translate."""
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    output = tree.nodes.new('ShaderNodeOutputMaterial')
    tree.links.new(tree.nodes.new('ShaderNodeBsdfTransparent').outputs[0], output.inputs['Surface'])


FACING_ATTRIBUTE, FACING_CODE = 'rc_facing_offset', 'rc_facing_code'
# Quads of several nodes often share a centre (a flare's glow, streaks and core) and then lie in one plane, where Cycles
# picks their order per sample and loses layers: grain. Each node's quads stand FACING_STEP nearer the camera than the last's,
# in the effect's node order. The step is an export choice, not game data.
FACING_LAYER, FACING_STEP = 'rc_facing_layer', 4e-3
BEAM_ATTRIBUTE = 'rc_beam_end'   # a beam vertex's neighbour at the beam's other end (vertex index)
FACING_GROUP = 'Rift Apart face the view'


def _facing_group():
    """The Geometry Nodes group that turns effect quads to the scene's active camera, after the rig: each vertex stands at
    its quad's centre and moves by FACING_ATTRIBUTE along the view's axes (kCamera, code 1), or in a frame that looks at
    the camera with world Z as its up hint (kBillboard, code 2), as rcra_glsl.BILLBOARD_VERTEX does in the viewer.
    A beam (code 3) already lies along its tail and moves by the offset's x along normalize(way to the camera x tail). The
    tail's direction is the way to BEAM_ATTRIBUTE's vertex times the offset's y, read after the rig, so it follows the rig.
    Every quad also moves FACING_LAYER toward the camera."""
    group = bpy.data.node_groups.get(FACING_GROUP)
    if group is not None:
        return group
    group = bpy.data.node_groups.new(FACING_GROUP, 'GeometryNodeTree')
    group.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    group.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    group.is_modifier = True
    nodes, link = group.nodes, group.links.new
    source, target = nodes.new('NodeGroupInput'), nodes.new('NodeGroupOutput')
    camera = nodes.new('GeometryNodeObjectInfo')
    camera.transform_space = 'RELATIVE'
    link(nodes.new('GeometryNodeInputActiveCamera').outputs[0], camera.inputs['Object'])

    def attribute(name, kind):
        node = nodes.new('GeometryNodeInputNamedAttribute')
        node.data_type = kind
        node.inputs['Name'].default_value = name
        return node.outputs['Attribute']
    toward = nodes.new('ShaderNodeVectorMath')
    toward.operation = 'SUBTRACT'
    link(camera.outputs['Location'], toward.inputs[0])
    link(nodes.new('GeometryNodeInputPosition').outputs[0], toward.inputs[1])
    billboard = nodes.new('FunctionNodeAxesToRotation')
    billboard.primary_axis, billboard.secondary_axis = 'Z', 'Y'
    link(toward.outputs[0], billboard.inputs['Primary Axis'])
    billboard.inputs['Secondary Axis'].default_value = (0.0, 0.0, 1.0)
    pick = nodes.new('GeometryNodeSwitch')
    pick.input_type = 'ROTATION'
    compare = nodes.new('FunctionNodeCompare')
    compare.data_type, compare.operation = 'FLOAT', 'GREATER_THAN'
    link(attribute(FACING_CODE, 'FLOAT'), compare.inputs['A'])
    compare.inputs['B'].default_value = 1.5
    link(compare.outputs[0], pick.inputs['Switch'])
    link(camera.outputs['Rotation'], pick.inputs['False'])
    link(billboard.outputs[0], pick.inputs['True'])
    turn = nodes.new('FunctionNodeRotateVector')
    link(attribute(FACING_ATTRIBUTE, 'FLOAT_VECTOR'), turn.inputs['Vector'])
    link(pick.outputs[0], turn.inputs['Rotation'])

    def vector(operation, first, second=None, scale=None):
        node = nodes.new('ShaderNodeVectorMath')
        node.operation = operation
        link(first, node.inputs[0])
        if second is not None:
            link(second, node.inputs[1])
        if scale is not None:
            link(scale, node.inputs['Scale'])
        return node.outputs['Vector']
    position = nodes.new('GeometryNodeInputPosition').outputs[0]
    end = nodes.new('GeometryNodeFieldAtIndex')
    end.data_type, end.domain = 'FLOAT_VECTOR', 'POINT'
    link(position, end.inputs['Value'])
    link(attribute(BEAM_ATTRIBUTE, 'INT'), end.inputs['Index'])
    values = nodes.new('ShaderNodeSeparateXYZ')
    link(attribute(FACING_ATTRIBUTE, 'FLOAT_VECTOR'), values.inputs[0])
    tail = vector('SCALE', vector('SUBTRACT', end.outputs[0], position), scale=values.outputs['Y'])
    side = vector('NORMALIZE', vector('CROSS_PRODUCT', vector('NORMALIZE', toward.outputs['Vector']),
                                      vector('NORMALIZE', tail)))
    is_beam = nodes.new('FunctionNodeCompare')
    is_beam.data_type, is_beam.operation = 'FLOAT', 'GREATER_THAN'
    link(attribute(FACING_CODE, 'FLOAT'), is_beam.inputs['A'])
    is_beam.inputs['B'].default_value = 2.5
    offset = nodes.new('GeometryNodeSwitch')
    offset.input_type = 'VECTOR'
    link(is_beam.outputs[0], offset.inputs['Switch'])
    link(turn.outputs[0], offset.inputs['False'])
    link(vector('SCALE', side, scale=values.outputs['X']), offset.inputs['True'])
    move = nodes.new('GeometryNodeSetPosition')
    link(source.outputs[0], move.inputs['Geometry'])
    nearer = vector('SCALE', vector('NORMALIZE', toward.outputs['Vector']), scale=attribute(FACING_LAYER, 'FLOAT'))
    link(vector('ADD', offset.outputs[0], nearer), move.inputs['Offset'])
    link(move.outputs[0], target.inputs[0])
    return group


def build_facing_effects(entries, records):
    """The view-facing quads of the model's visual effects (nwo.export.models.facing_record), one object per effect node,
    on the model's rig and turned to the active camera by _facing_group. A record marked ``hidden`` (wider than the model)
    gets its own hidden object. Returns True when one of the materials is additive."""
    from nwo.pipeline.scene_defaults import EFFECT_PROPERTY
    rig = next((o for o in bpy.data.objects if o.type == 'ARMATURE'), None)
    model = next((o for o in bpy.data.objects if o.type == 'MESH'), None)
    collections = list(model.users_collection) if model is not None else [bpy.context.scene.collection]
    additive, nodes = False, {}
    for record in records:
        nodes.setdefault((record['node'], record['hidden']), []).append(record)
    for layer_index, ((node, hidden), rows) in enumerate(nodes.items()):
        centres, offsets, ends, uvs, faces, slots, bones = [], [], [], [], [], [], {}
        mesh = bpy.data.meshes.new(node)
        for row in rows:
            entry = entries[row['material']]
            material = bpy.data.materials.get(row['material'])
            if material is None:
                material = bpy.data.materials.new(row['material'])
                material[EFFECT_PROPERTY] = True
                apply_recipe(material, entry, ['UVMap'], None)
                print('TRANSLATED', row['material'], flush=True)
            additive = additive or entry.get('blend') == 'additive'
            if material.name not in mesh.materials:
                mesh.materials.append(material)
            start = len(centres)
            if row['bone']:
                bones.setdefault(row['bone'], []).extend(range(start, start + len(row['centres'])))
            centres += row['centres']
            for v, values in enumerate(row['offsets']):
                beam = values[3] > 2.5   # beams.beam_mesh: a quad's vertices 0 and 3 are at its start, 1 and 2 at its end
                offsets.append((values[0], 1.0 if v % 4 in (0, 3) else -1.0, 0.0, values[3]) if beam else values)
                ends.append(start + (v ^ 1 if beam else v))
            uvs += row['uv']
            faces += [tuple(start + v for v in face) for face in row['triangles']]
            slots += [mesh.materials.find(material.name)] * len(row['triangles'])
        mesh.from_pydata(centres, [], faces)
        mesh.polygons.foreach_set('material_index', slots)
        layer = mesh.uv_layers.new(name='UVMap')
        layer.data.foreach_set('uv', [c for loop in mesh.loops for c in uvs[loop.vertex_index]])
        mesh.attributes.new(FACING_ATTRIBUTE, 'FLOAT_VECTOR', 'POINT').data.foreach_set(
            'vector', [c for row in offsets for c in row[:3]])
        mesh.attributes.new(BEAM_ATTRIBUTE, 'INT', 'POINT').data.foreach_set('value', ends)
        mesh.attributes.new(FACING_CODE, 'FLOAT', 'POINT').data.foreach_set('value', [row[3] for row in offsets])
        mesh.attributes.new(FACING_LAYER, 'FLOAT', 'POINT').data.foreach_set('value', [layer_index * FACING_STEP] * len(centres))
        obj = bpy.data.objects.new(node, mesh)
        for collection in collections:
            collection.objects.link(obj)
        if rig is not None:
            obj.parent = rig
            for bone, vertices in bones.items():
                obj.vertex_groups.new(name=bone).add(vertices, 1.0, 'REPLACE')
            obj.modifiers.new('Armature', 'ARMATURE').object = rig
        obj.modifiers.new('Face the view', 'NODES').node_group = _facing_group()
        obj.hide_render = hidden
        obj.hide_set(hidden)
    print('FACING EFFECTS', len(nodes), 'objects', flush=True)
    return additive


def build_fur_shells(entries):
    """Draw the shell layers of every translated fur material (entry ``shells``, nwo.games.rcra.blender_export
    fur_shells). Each object that uses the material gets, per layer, a linked copy of its fur faces that the layer's
    material shades, moved along the vertex normal by a Displace modifier ahead of the rig (the control map's blue channel,
    point-sampled at UV0, times the layer's ``displace`` metres), so the shells follow the skin. Returns the most layers
    one fur material draws (0 without fur): every one is a transparent surface a ray may cross."""
    most = 0
    for name, entry in entries.items():
        shells = entry.get('shells')
        base = bpy.data.materials.get(name)
        if not shells or base is None or not translated(base) or not entry.get('shell_height'):
            continue
        users = [o for o in list(bpy.data.objects)
                 if o.type == 'MESH' and any(slot.material == base for slot in o.material_slots)]
        if not users:
            continue
        mesh = users[0].data
        uv_maps = [layer.name for layer in mesh.uv_layers]
        if not uv_maps:
            continue
        colour = VERTEX_COLOUR if VERTEX_COLOUR in mesh.attributes else None
        height = bpy.data.textures.new(name + ' fur shell height', 'IMAGE')
        height.image = _load_row(entry['shell_height'])
        height.use_interpolation, height.extension = False, 'REPEAT'   # point-sampled; a modifier reads the top mip
        materials = []
        templates = _SurfaceTemplates()
        for layer in shells:
            material = bpy.data.materials.new('%s fur %02d' % (name, layer['layer']))
            apply_recipe(material, dict(blend='opaque', recipe=layer['recipe'], images=layer['images'],
                                        limitations=layer['limitations']), uv_maps, colour,
                         tangent=TANGENT_FRAME in mesh.attributes, templates=templates)
            material[SHELL_LAYER_PROPERTY] = int(layer['layer'])
            materials.append(material)
        for obj in users:
            fur = _fur_mesh(obj, base)
            scale = sum(obj.matrix_world.to_scale()) / 3.0 or 1.0
            for layer, material in zip(shells, materials):
                copy = obj.copy()
                copy.data = fur
                copy.name = '%s fur %02d' % (obj.name, layer['layer'])
                for collection in obj.users_collection:
                    collection.objects.link(copy)
                for slot in copy.material_slots:
                    slot.link = 'OBJECT'
                    slot.material = material
                displace = copy.modifiers.new('Fur shell %d' % layer['layer'], 'DISPLACE')
                displace.texture, displace.texture_coords, displace.uv_layer = height, 'UV', uv_maps[0]
                displace.direction, displace.space, displace.mid_level = 'NORMAL', 'LOCAL', -SHELL_LIFT
                displace.strength = float(layer['displace']) / scale
                copy.modifiers.move(len(copy.modifiers) - 1, 0)   # before the armature: displaced at rest, then skinned
                copy[SHELL_LAYER_PROPERTY] = int(layer['layer'])
        most = max(most, len(shells) + 1)
        print('FUR SHELLS', name, len(shells), 'layers on', len(users), 'objects', flush=True)
    return most
