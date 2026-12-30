"""The model view's program for materials whose texture is multiplied by a colour stored in each vertex (``vertex_tint``: Jak and
Daxter, ``nwo.games.jak.hooks``), with the shine the game adds.

The game's picture is texture x vertex colour x light x 2, on display values (merc2.vert and merc2.frag of OpenGOAL). The payload's
colours are the stored bytes, 128 a whole, so the texel is multiplied by the byte / 128 before it becomes linear light; the light is
the viewer's. A colour over 128 brightens, and the product is not clamped before the light, as the game does not clamp it either.

- ``unlit``: a decal, which is the texture alone in the game: no vertex colour and no light.
- ``shine`` (r, g, b, half a texel) with the texture ``_shine``: a picture of the surroundings, looked up by the way the surface
  mirrors the view and added to the display value, times the alpha of the texture and the vertex (emerc.vert and emerc.frag).
"""
from __future__ import annotations

from nwo.viewer.hig_effects import COLOUR_ATTRIBUTE, _swap, linked

KEY = 'vertex_tint'
SHINE_TEXTURE_UNIT = 21   # only a level's light grid uses it, which binds it itself; the shared program binds all units to 15
BASE_COLOUR = 'vec3 albedo = (uMode >= 1 && uHasC) ? (uSrgbC ? linear(c.rgb) : c.rgb) : linear(uColor);'
PLACE = 'gl_Position = gl_ProjectionMatrix * view;'
OUTPUT = 'sceneOutput(vec4(displayFog(color), (uAlphaOut'
UNIFORMS = ('uUnlit', 'uShine', 'uShineEdge', 'uShineTex')
SHINE_VERTEX = """
    // In the game's camera x is to the left and z ahead.
    vec3 shineBack = normalize(vPos) * vec3(1.0, -1.0, 1.0);
    vec3 shineTurn = normalize(vNrm) * vec3(-1.0, 1.0, -1.0) - vec3(0.0, 0.0, 1.0);
    vec3 shineSeen = shineBack + shineTurn * dot(shineBack, shineTurn) / min(shineTurn.z, -1e-6);
    vShine = 0.5 - 0.5 * shineSeen.xy;
"""
SHINE_FRAGMENT = """
varying vec4 vVertexTint; varying vec2 vShine;
uniform bool uUnlit; uniform vec3 uShine; uniform float uShineEdge; uniform sampler2D uShineTex;
vec3 tintOutput(vec3 lit, vec3 texel, float alpha) {
    vec3 shine = min(texture2D(uShineTex, clamp(vShine, uShineEdge, 1.0 - uShineEdge)).rgb * uShine, vec3(1.0))
               * clamp(alpha * vVertexTint.a, 0.0, 1.0);
    return min((uUnlit ? texel : lit) + shine, vec3(1.0));
}
void main() {"""


def sources():
    """(vertex, fragment): the shared program with the tint in its base colour and the shine behind its display."""
    from nwo.viewer.shading import FRAGMENT, VERTEX
    vertex = _swap(VERTEX, 'void main() {', 'attribute vec4 aVertexTint; varying vec4 vVertexTint; varying vec2 vShine;\n'
                                            'void main() {\n    vVertexTint = aVertexTint * (255.0 / 128.0);')
    vertex = _swap(vertex, PLACE, PLACE + SHINE_VERTEX)
    fragment = _swap(FRAGMENT, 'void main() {', SHINE_FRAGMENT)
    fragment = _swap(fragment, BASE_COLOUR, 'if (uMode >= 1 && !uUnlit) c.rgb *= vVertexTint.rgb;\n    ' + BASE_COLOUR)
    return vertex, _swap(fragment, OUTPUT, 'sceneOutput(vec4(tintOutput(displayFog(color), c.rgb, c.a), (uAlphaOut')


def program(view):
    """(program, uniform locations), linked when first asked for."""
    from nwo.viewer import shading as s
    if KEY not in view._shading.programs:
        attributes = dict(s.ATTRIBUTES, aRockAlpha=s.ROCK_ALPHA_ATTRIBUTE, aGroundBlend=s.GROUND_BLEND_ATTRIBUTE,
                          aStaticPackedVector=s.STATIC_VECTOR_ATTRIBUTE, aTangent=s.TANGENT_ATTRIBUTE, aUV1=s.UV1_ATTRIBUTE,
                          aVertexTint=COLOUR_ATTRIBUTE)
        linked(view, KEY, *sources(), attributes, (*s.OPAQUE_UNIFORMS, *UNIFORMS))
    return view._shading.programs[KEY]


def apply(view, u, entry, level):
    """Set what this program has beside the shared one's, for a material's uploaded entry."""
    gl, sh = view._gl, view._shading
    texture = entry.get('_shine') if level == 2 else None
    shine = entry.get('shine') if texture else None
    sh.glActiveTexture(view.GL_TEXTURE0 + SHINE_TEXTURE_UNIT)
    gl.glBindTexture(view.GL_TEXTURE_2D, texture[0] if texture else 0)
    sh.glUniform1i(u['uShineTex'], SHINE_TEXTURE_UNIT)
    sh.glUniform3f(u['uShine'], *(shine[:3] if shine else (0.0, 0.0, 0.0)))
    sh.glUniform1f(u['uShineEdge'], shine[3] if shine else 0.0)
    sh.glUniform1i(u['uUnlit'], 1 if entry.get('unlit') else 0)
