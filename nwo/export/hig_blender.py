"""The High Impact Games' blended and unlit materials in Blender, from the custom properties the exported glTF carries
(``nwo.games.hig.hooks.material_maps``). Runs inside Blender only (``bpy``).

The games blend the displayed colours, Cycles blends scene-linear light, so a half see-through surface comes out a little different.
Additive: an emission of texture x vertex colour x alpha over a clear surface. Subtractive: a clear surface that lets 1 - texture x
vertex colour x alpha through, which stands in for the subtraction (it scales the light behind instead of taking a share off).
"""
from __future__ import annotations

import bpy

BLEND, UNLIT = 'nwo_blend', 'nwo_unlit'
PROPERTY = 'nwo_hig_material'
COLOUR = 'Color'   # the glTF importer's name of COLOR_0


def wanted(material):
    return bool(material.get(UNLIT)) or material.get(BLEND) in ('alpha', 'additive', 'subtractive')


def _coloured():
    """The names of the materials whose meshes have vertex colours (other four-number attributes count as colours in Blender too)."""
    return {m.name for mesh in bpy.data.meshes if COLOUR in mesh.color_attributes for m in mesh.materials if m is not None}


def build(material, coloured):
    """Replace the material's nodes; False when it has no texture to start from."""
    tree = material.node_tree
    images = [n.image for n in tree.nodes if n.type == 'TEX_IMAGE' and n.image is not None]
    if not images:
        return False
    tree.nodes.clear()

    def node(kind, at, **values):
        made = tree.nodes.new(kind)
        made.location = at
        for name, value in values.items():
            setattr(made, name, value)
        return made
    link, mode = tree.links.new, material.get(BLEND)
    texture = node('ShaderNodeTexImage', (-700, 0), image=images[0])
    colour, alpha = texture.outputs['Color'], texture.outputs['Alpha']
    if coloured:
        vertex = node('ShaderNodeVertexColor', (-700, -300), layer_name=COLOUR)
        mixed = node('ShaderNodeMix', (-400, 0), data_type='RGBA', blend_type='MULTIPLY', label='Texture x vertex colour')
        mixed.inputs['Factor'].default_value = 1.0
        inputs = [s for s in mixed.inputs if s.type == 'RGBA']
        link(colour, inputs[0])
        link(vertex.outputs['Color'], inputs[1])
        colour = next(s for s in mixed.outputs if s.type == 'RGBA')
        product = node('ShaderNodeMath', (-400, -300), operation='MULTIPLY', label='Alpha x vertex alpha')
        link(alpha, product.inputs[0])
        link(vertex.outputs['Alpha'], product.inputs[1])
        alpha = product.outputs[0]
    clear = node('ShaderNodeBsdfTransparent', (0, 150))
    out = node('ShaderNodeOutputMaterial', (500, 0))
    if mode == 'subtractive':
        scaled = node('ShaderNodeVectorMath', (-200, 150), operation='SCALE')
        link(colour, scaled.inputs[0])
        link(alpha, scaled.inputs['Scale'])
        rest = node('ShaderNodeInvert', (-100, 150))
        link(scaled.outputs[0], rest.inputs['Color'])
        link(rest.outputs[0], clear.inputs['Color'])
        shader = clear
    else:
        if material.get(UNLIT) or mode == 'additive':
            surface = node('ShaderNodeEmission', (0, 0), label='Unlit' if material.get(UNLIT) else 'Added')
            link(colour, surface.inputs['Color'])
        else:
            surface = node('ShaderNodeBsdfPrincipled', (-50, 0))
            surface.inputs['Roughness'].default_value = 1.0
            surface.inputs['Specular IOR Level'].default_value = 0.0
            link(colour, surface.inputs['Base Color'])
        if mode == 'additive':
            link(alpha, surface.inputs['Strength'])
            shader = node('ShaderNodeAddShader', (250, 0))
            link(clear.outputs[0], shader.inputs[0])
            link(surface.outputs[0], shader.inputs[1])
        elif mode == 'alpha':
            shader = node('ShaderNodeMixShader', (250, 0))
            link(alpha, shader.inputs['Fac'])
            link(clear.outputs[0], shader.inputs[1])
            link(surface.outputs[0], shader.inputs[2])
        else:
            shader = surface
    link(shader.outputs[0], out.inputs['Surface'])
    if mode:
        material.surface_render_method = 'BLENDED'
        material.show_transparent_back = True
    material[PROPERTY] = mode or 'unlit'
    return True


def apply_materials():
    """Rebuild every material that asks for it; their names."""
    names = _coloured()
    return [m.name for m in bpy.data.materials if wanted(m) and m.node_tree is not None and build(m, m.name in names)]


def validate():
    """[problem] of a reopened file's materials."""
    problems = []
    for material in bpy.data.materials:
        if not material.get(PROPERTY):
            continue
        nodes = material.node_tree.nodes
        output = next((n for n in nodes if n.type == 'OUTPUT_MATERIAL'), None)
        if output is None or not output.inputs['Surface'].is_linked:
            problems.append(f'{material.name}: nothing reaches its output')
        for n in nodes:
            if n.type == 'TEX_IMAGE' and (n.image is None or not n.image.has_data and n.image.packed_file is None):
                problems.append(f'{material.name}: its texture is missing')
        if material[PROPERTY] == 'additive' and not any(n.type == 'ADD_SHADER' for n in nodes):
            problems.append(f'{material.name}: an additive material does not add')
    return problems
