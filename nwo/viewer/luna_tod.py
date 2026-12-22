"""The viewer's inputs for a Tools of Destruction moby or tie program (nwo.games.luna.executable).

The game's: the program for the material's feature byte, its textures and its constants (patch groups 1 to 3). Read from the
retail code: patch groups 6 to 8 are the moby's light block (ambient with the self-lit scale in w, then two light colours)
and 9 and 10, in programs without a normal map, the two light directions. The packing of the interpolants is read from what
each program does with them: the fog amount, the fade of the normal map with distance, the detail map's coordinates.

A tie's program takes the light the game baked for each placement: one colour, in TEX1, and a tangent-space vector whose dot
product with the normal scales it. Its interpolants per key follow ReLunacy (GPL-3.0; the prelit route of
``Rendering/Vulkan/VulkanRenderer.RsxShaders.cs``, from the retail vertex programs); each vertex also has a baked light
multiplier and an alpha of the game's (nwo.games.luna.tie.vertex_light).

Not the game's (LIMITATION): the lights are the viewer's review lighting. The program works on display values, as the game
does, so the light colours are encoded such that a white surface facing one light matches the viewer's other materials.
"""
from __future__ import annotations

import functools
import hashlib
import json

from nwo.viewer import luna_glsl
from nwo.viewer.luna_glsl import _f, _v4

EMITTER_VERSION = 3
PROFILE = 'tod'
SOFT_EDGE = 5               # drawn twice: the solid part (alpha from 128) with depth, then alpha from 4 up blended
SLOT_OF_UNIT = {unit: luna_glsl.SLOT_OF_UNIT[unit] for unit in range(4)}
SELF_LIT_SCALE = 1.0        # the light block's ambient w; its source is not decoded
LIMITATION = ('The game\'s own shader for this feature set, from its decrypted executable (translated RSX microcode; '
              'ReLunacy, GPL-3.0). The ambient and two lights are the viewer\'s review lighting, not the level\'s; fog is off, '
              'the self-lit strength and the moby\'s colour are neutral stand-ins, and the vertex program\'s outputs are '
              'rebuilt by hand. The game picks the opaque shader or the one with alpha by render pass; which pass a blend '
              'mode uses is inferred.')
TIE_LIMITATION = ('The game\'s own shader for this feature set, from its decrypted executable (translated RSX microcode; '
                  'ReLunacy, GPL-3.0), with the baked light multiplier and alpha of each vertex. The light the game bakes for '
                  'each placement, or its lightmap, is replaced by the viewer\'s review lighting, and the level\'s reflection '
                  'cube by the viewer\'s; fog is off, and the vertex program\'s outputs are rebuilt by hand. The '
                  'second layer of a two-layer mesh is not drawn.')
# The program multiplies the cube's colour by exp2((255 a - 80) / 35): a = 80 / 255 leaves it as it is.
REFLECTION_ROUGHNESS = 0.15
REFLECTION = f'return vec4(todEncode(lunaReflection(c.xyz, {REFLECTION_ROUGHNESS})), 80.0 / 255.0);'
LIGHT_VARYING = 'vTodLight'
HELPERS = """
vec3 todEncode(vec3 c) {
    c = max(c, 0.0);
    return mix(1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, 12.92 * c, vec3(lessThanEqual(c, vec3(0.0031308))));
}
vec3 todDecode(vec3 c) { c = min(c, 1.0); return vec3(lunaGamma(max(c.r, 0.0)), lunaGamma(max(c.g, 0.0)), lunaGamma(max(c.b, 0.0))); }
"""


def default_mask(constants, kind='moby'):
    """True when a moby's draw binds a default texture in place of the mask map: record flag 0x08, on a material whose features
    are at most the normal map."""
    return kind == 'moby' and constants['default_mask'] and constants['features'] & 0x15 == 0


def receipt(translated, constants, layouts, kind='moby'):
    mode = constants['mode']
    row = dict(kind=luna_glsl.KIND, profile=PROFILE, version=EMITTER_VERSION, program=translated,
               constants=dict(constants, early=False, groups={str(k): v for k, v in constants['groups'].items()}),
               blend='blended' if mode == SOFT_EDGE else luna_glsl.BLENDS.get(mode, 'opaque'), soft_edge=mode == SOFT_EDGE,
               scene=False, layouts={int(u): layouts[u] for u in sorted(layouts)},
               limitations=[TIE_LIMITATION if kind == 'tie' else LIMITATION], vertex_light=kind == 'tie',
               nodes=[dict(op='const', value=0.0)], outputs=dict(emission=0))
    row['translation_sha256'] = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
    return row


@functools.lru_cache(maxsize=1)
def vertex_source():
    """shading.VERTEX passing on a tie's vertex light (the attribute Rift Apart's vertex colour uses)."""
    from nwo.viewer.shading import VERTEX
    head, body = VERTEX.split('void main() {', 1)
    return (head + f'attribute vec4 aRcraColour; varying vec4 {LIGHT_VARYING};   // a tie\'s vertex light (luna_tod)\n'
            f'void main() {{\n    {LIGHT_VARYING} = aRcraColour;' + body)


def _tie_inputs(normal_map, detail, reflection):
    """The interpolants of a tie program. The review lights become the one light it takes: the colour a surface facing along
    the vertex normal gets, and a vector that leans towards the lights by their share of it."""
    lines = [f'TEX0 = vec4(vUV, {LIGHT_VARYING}.x * 2.0, {LIGHT_VARYING}.y);',
             'float keyFacing = max(dot(n, key), 0.0), fillFacing = max(dot(n, fill), 0.0);',
             'vec3 light = base + keyLight * keyFacing + fillLight * fillFacing;']
    if not normal_map:
        lines.append('TEX1 = vec4(light, 0.0);')
        if reflection:
            lines += ['TEX2 = vec4(v, 1.0);', 'TEX3 = vec4(n, 1.0);', 'TEX4 = vec4(detailUv, 0.0);']
        else:
            lines.append('TEX2 = vec4(detailUv, 0.0);')
        return lines
    lines += ['mat3 frame = mat3(t, b, n);', 'const vec3 weights = vec3(0.299, 0.587, 0.114);',
              'vec3 lean = key * dot(keyLight, weights) * smoothstep(0.0, 0.25, keyFacing)'
              ' + fill * dot(fillLight, weights) * smoothstep(0.0, 0.25, fillFacing);',
              'vec4 leaning = vec4((lean * frame).xy / max(dot(light, weights), 0.0001), 1.0, 0.0);',
              'TEX1 = vec4(light, 0.0);', 'TEX2 = vec4(v * frame, 1.0);']
    if reflection:
        lines += ['TEX3 = vec4(n, 1.0);', 'TEX4 = vec4(t, 0.0);', 'TEX5 = vec4(b, 0.0);', 'TEX6 = leaning;']
        return lines + (['TEX7 = vec4(detailUv, 0.0);'] if detail else [])
    return lines + ['TEX3 = leaning;'] + (['TEX4 = vec4(detailUv, 0.0);'] if detail else [])


def setup(row):
    """GLSL of ``lunaSetup``: the interpolants and patch groups of the program."""
    c = row['constants']
    features = c['features']
    normal_map, detail, reflection = bool(features & 0x08), bool(features & 0x10), bool(features & 0x04)
    tiling = _f(c['detail_tiling'])
    lines = [*luna_glsl.TANGENT_FRAME, 'WPOS = gl_FragCoord;',
             'vec3 key = normalize(rigKey() * vNativeToView), fill = normalize(rigFill() * vNativeToView);',
             'vec3 v = -normalize(vTintViewOffset);',
             f'vec3 detailUv = vec3(vUV * {tiling}, 1.0);',
             # The review ambient differs up and down; the program shapes one colour itself: x (1 + N.y / 2).
             'vec3 ambient = (ambientLight(uLightFrame[1]) + ambientLight(-uLightFrame[1])) * 0.5 * lunaScale();',
             'vec3 base = todEncode(ambient);',
             'vec3 keyLight = todEncode(ambient + keyColour() * lunaScale()) - base;',
             'vec3 fillLight = todEncode(ambient + fillColour() * lunaScale()) - base;',
             'if (!uLightingEnabled) { base = vec3(1.0); keyLight = vec3(0.0); fillLight = vec3(0.0); }']
    if row['vertex_light']:
        lines += _tie_inputs(normal_map, detail, reflection)
    elif normal_map:
        lines += ['TEX1 = vec4(1.0);', 'mat3 frame = mat3(t, b, n);',       # v * frame: to tangent space
                  'TEX0 = vec4(vUV, %s);' % ('detailUv.xy' if detail else '0.0, 1.0'),
                  'TEX2 = vec4(key * frame, 0.0);', 'TEX3 = vec4(fill * frame, 1.0);', 'TEX4 = vec4(v * frame, 1.0);',
                  'TEX5 = vec4(vec3(0.0, 1.0, 0.0) * frame, 0.0);']
    else:
        lines += ['TEX1 = vec4(1.0);', 'TEX0 = vec4(vUV, 0.0, 1.0);', 'TEX2 = vec4(%s, 0.0);' % ('v' if reflection else 'n'),
                  'TEX3 = %s;' % ('vec4(n, 1.0)' if reflection else 'vec4(detailUv, 0.0)'), 'TEX4 = vec4(detailUv, 0.0);']
    values = {0: _v4(0, 0, 0, 0), **{int(g): _v4(*v) for g, v in c['groups'].items()},
              6: f'vec4(base, {_f(SELF_LIT_SCALE)})', 7: 'vec4(keyLight, 0.0)', 8: 'vec4(fillLight, 0.0)',
              9: 'vec4(key, 0.0)', 10: 'vec4(fill, 0.0)'}
    lines += [f'G{g} = {values.get(g, "vec4(0.0)")};' for g in row['program']['groups']]
    varying = f'varying vec4 {LIGHT_VARYING};\n' if row['vertex_light'] else ''
    return varying + HELPERS + 'void lunaSetup() {\n    ' + '\n    '.join(lines) + '\n}\n'
