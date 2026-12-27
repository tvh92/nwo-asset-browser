"""The model view's program for materials whose texture is multiplied by a colour stored in each vertex (``vertex_tint``: Jak and
Daxter, ``nwo.games.jak.hooks``).

The game's picture is texture x vertex colour x light x 2, on display values (merc2.vert and merc2.frag of OpenGOAL). The payload's
colours are the stored bytes, 128 a whole, so the texel is multiplied by the byte / 128 before it becomes linear light; the light is
the viewer's. A colour over 128 brightens, and the product is not clamped before the light, as the game does not clamp it either.
"""
from __future__ import annotations

from nwo.viewer.hig_effects import COLOUR_ATTRIBUTE, _swap, linked

KEY = 'vertex_tint'
BASE_COLOUR = 'vec3 albedo = (uMode >= 1 && uHasC) ? (uSrgbC ? linear(c.rgb) : c.rgb) : linear(uColor);'


def sources():
    """(vertex, fragment): the shared program with the tint in its base colour."""
    from nwo.viewer.shading import FRAGMENT, VERTEX
    vertex = _swap(VERTEX, 'void main() {', 'attribute vec4 aVertexTint; varying vec3 vVertexTint;\n'
                                            'void main() {\n    vVertexTint = aVertexTint.rgb * (255.0 / 128.0);')
    fragment = _swap(FRAGMENT, 'void main() {', 'varying vec3 vVertexTint;\nvoid main() {')
    return vertex, _swap(fragment, BASE_COLOUR, 'if (uMode >= 1) c.rgb *= vVertexTint;\n    ' + BASE_COLOUR)


def program(view):
    """(program, uniform locations), linked when first asked for."""
    from nwo.viewer import shading as s
    if KEY not in view._shading.programs:
        attributes = dict(s.ATTRIBUTES, aRockAlpha=s.ROCK_ALPHA_ATTRIBUTE, aGroundBlend=s.GROUND_BLEND_ATTRIBUTE,
                          aStaticPackedVector=s.STATIC_VECTOR_ATTRIBUTE, aTangent=s.TANGENT_ATTRIBUTE, aUV1=s.UV1_ATTRIBUTE,
                          aVertexTint=COLOUR_ATTRIBUTE)
        linked(view, KEY, *sources(), attributes, s.OPAQUE_UNIFORMS)
    return view._shading.programs[KEY]
