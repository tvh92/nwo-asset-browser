"""Tools of Destruction materials in Blender: node trees from the recipes of nwo.games.luna.recipe.

Runs inside Blender only (``bpy``). Each operation of a recipe becomes a Math node (rcra_blender._Emitter, which also gives
the UV map, view and tangent frame), so the material is the game's own arithmetic: its albedo with the detail map, glow,
highlight colour, normal and transparency. Blender lights them: a Diffuse BSDF, a Glossy BSDF of the recipe's roughness and
an Emission. No Rift Apart rule or BRDF is used.
"""
from __future__ import annotations

import re

import bpy

from nwo.export.rcra_blender import (PS3_BLEND_PROPERTY, _Emitter, _group_nodes, _images_missing, _socket, camera_rays_only, cull_back_faces,
                                     load_images, recipe_sha256)

GROUP_PREFIX = 'NWO PS3 surface '
PROPERTY = 'nwo_ps3_recipe'
LIMITATIONS_PROPERTY = 'nwo_ps3_limitations'
SURFACE_NODE = 'Translated surface'
VERTEX_LIGHT_ATTRIBUTE = '_NWO_VERTEX_LIGHT'    # nwo.export.models: a tie's baked light multiplier (0 to 2) and alpha
OUTPUTS = (('Base', 'NodeSocketColor'), ('Specular', 'NodeSocketColor'), ('Emission', 'NodeSocketColor'),
           ('Normal', 'NodeSocketVector'), ('Alpha', 'NodeSocketFloat'))


def build_surface_group(recipe, images, uv_maps, light_attribute=None):
    """The node group that computes a recipe's terms."""
    digest = recipe_sha256(recipe)
    group = bpy.data.node_groups.new(GROUP_PREFIX + digest[:16], 'ShaderNodeTree')
    group[PROPERTY] = digest
    for name, kind in OUTPUTS:
        _socket(group, name, 'OUTPUT', kind)
    out = group.nodes.new('NodeGroupOutput')
    emitter = _Emitter(group, recipe, images, uv_maps, light_attribute)
    terms = {name: emitter.value(index) for name, index in recipe['terms'].items()}
    for socket, term in (('Base', 'base'), ('Specular', 'specular'), ('Emission', 'emission')):
        colour = emitter.node('ShaderNodeCombineColor')
        for k, lane in enumerate('rgb'):
            emitter.feed(terms[f'{term}.{lane}'], colour.inputs[k])
        emitter.link(colour.outputs[0], out.inputs[socket])
    if 'normal.x' in terms:
        # The program's y points down the texture's rows, Blender's tangent space y up them.
        packed = emitter.node('ShaderNodeCombineColor')
        for k, (lane, sign) in enumerate((('x', 0.5), ('y', -0.5), ('z', 0.5))):
            emitter.feed(emitter.math('MULTIPLY_ADD', terms[f'normal.{lane}'], sign, 0.5), packed.inputs[k])
        normal = emitter.node('ShaderNodeNormalMap', space='TANGENT', uv_map=uv_maps[0] if uv_maps else '')
        emitter.link(packed.outputs[0], normal.inputs['Color'])
        emitter.link(normal.outputs[0], out.inputs['Normal'])
    else:
        emitter.link(emitter.geometry().outputs['Normal'], out.inputs['Normal'])
    emitter.feed(terms['alpha'], out.inputs['Alpha'])
    out.location = ((emitter.count // 40 + 1) * 200, 0)
    return group


def apply_recipe(material, entry, uv_maps, light_attribute=None):
    """Replace ``material``'s nodes with the entry's (nwo.games.luna.blender_export): dict(blend, recipe, images,
    double_sided, limitations)."""
    mode, recipe = entry['blend'], entry['recipe']
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    nodes, link = tree.nodes, tree.links.new

    def node(kind, x, y, **props):
        n = nodes.new(kind)
        n.location = (x, y)
        for name, value in props.items():
            setattr(n, name, value)
        return n

    def add(a, b, x):
        total = node('ShaderNodeAddShader', x, 0)
        link(a, total.inputs[0])
        link(b, total.inputs[1])
        return total.outputs[0]

    output = node('ShaderNodeOutputMaterial', 1300, 0)
    surface = node('ShaderNodeGroup', 0, 0, name=SURFACE_NODE,
                   node_tree=build_surface_group(recipe, load_images(entry['images']), uv_maps, light_attribute))
    diffuse, gloss = node('ShaderNodeBsdfDiffuse', 300, 150), node('ShaderNodeBsdfAnisotropic', 300, 0, distribution='GGX')
    glow = node('ShaderNodeEmission', 300, -250)
    link(surface.outputs['Base'], diffuse.inputs['Color'])
    link(surface.outputs['Normal'], diffuse.inputs['Normal'])
    link(surface.outputs['Specular'], gloss.inputs['Color'])
    link(surface.outputs['Normal'], gloss.inputs['Normal'])
    gloss.inputs['Roughness'].default_value = recipe['roughness']
    link(surface.outputs['Emission'], glow.inputs['Color'])
    shader = add(add(diffuse.outputs[0], gloss.outputs[0], 500), glow.outputs[0], 650)
    if mode != 'opaque':
        clear = node('ShaderNodeBsdfTransparent', 650, -200)
        mix = node('ShaderNodeMixShader', 800, 0)
        link(surface.outputs['Alpha'], mix.inputs['Fac'])
        link(shader, mix.inputs[2])
        if mode == 'additive':      # alpha x the surface, added to all of what is behind (the first input stays empty)
            shader = add(clear.outputs[0], mix.outputs[0], 950)
        else:
            link(clear.outputs[0], mix.inputs[1])
            shader = mix.outputs[0]
    if mode in ('blended', 'additive'):
        if hasattr(material, 'surface_render_method'):      # EEVEE draws it sorted and blended
            material.surface_render_method = 'BLENDED'
        if not entry['double_sided']:
            shader = cull_back_faces(tree, shader)
        shader = camera_rays_only(tree, shader)
    link(shader, output.inputs['Surface'])
    material.use_backface_culling = not entry['double_sided']
    material[PROPERTY], material[PS3_BLEND_PROPERTY] = surface.node_tree[PROPERTY], mode
    material[LIMITATIONS_PROPERTY] = '\n'.join(entry.get('limitations', []))
    return material


def merge_copies(names):
    """Fold the copies the glTF importer makes of a material (``name.001``, one per set of vertex colours) into ``name``."""
    for material in list(bpy.data.materials):
        original = re.sub(r'\.\d{3}$', '', material.name)
        if material.name not in names and original in names and bpy.data.materials.get(original) is not None:
            material.user_remap(bpy.data.materials[original])
            bpy.data.materials.remove(material)


def apply_materials(entries):
    """Apply {material name: entry} to the imported materials; returns the names replaced."""
    merge_copies(entries)
    users, done = {}, []
    for obj in bpy.data.objects:
        if obj.type == 'MESH':
            for slot in obj.material_slots:
                if slot.material is not None:
                    users.setdefault(slot.material.name, obj.data)
    for name, entry in entries.items():
        material, mesh = bpy.data.materials.get(name), users.get(name)
        if material is None or mesh is None:
            continue
        apply_recipe(material, entry, [layer.name for layer in mesh.uv_layers],
                     VERTEX_LIGHT_ATTRIBUTE if VERTEX_LIGHT_ATTRIBUTE in mesh.attributes else None)
        done.append(name)
    return done


def translated(material):
    return bool(material.get(PROPERTY))


def validate_material(material):
    """Problems with a translated material after a reopen; empty when it is intact."""
    tree = material.node_tree
    surface = tree.nodes.get(SURFACE_NODE) if tree else None
    if surface is None or surface.node_tree is None or surface.node_tree.get(PROPERTY) != material[PROPERTY]:
        return [f'{material.name}: surface group missing or not its recipe']
    problems = _images_missing(material, surface.node_tree)
    if not any(n.type == 'OUTPUT_MATERIAL' and n.inputs['Surface'].is_linked for n in tree.nodes):
        problems.append(f'{material.name}: nothing reaches the material output')
    if not any(True for _n in _group_nodes(surface.node_tree)):
        problems.append(f'{material.name}: empty surface group')
    return problems
