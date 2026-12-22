"""The viewer's fragment program for a PS3 material that carries its own (nwo.games.luna.programs).

The interpolants and patch groups follow ReLunacy (https://github.com/VELD-Dev/ReLunacy, GPL-3.0), by NefariousTechSupport,
VELD-Dev, Fianshoo and contributors: the probe route of ``Rendering/Vulkan/VulkanRenderer.RsxShaders.cs``, which rebuilds by
hand what the game's vertex programs output and which vector the engine writes to each patch group.

What is the game's: the program, the material's textures with the registers they are sampled with, and its constants.
What is not (LIMITATION, one profile for every material): the light probe, key light and reflection cube are the viewer's
review lighting, scaled so that a white diffuse surface matches the viewer's other materials; the sun shadow is 1, fog is
off, time is 0, and vectors the game takes from the drawn object keep neutral values.
"""
from __future__ import annotations

import hashlib
import json
import re

EMITTER_VERSION = 1
KIND = 'luna'
SLOT_OF_UNIT = {0: 'albedo', 1: 'normal', 2: 'expensive', 3: 'detail', 8: 'auxiliary_a', 9: 'auxiliary_b'}
SCENE_COLOUR_UNIT, SCENE_DEPTH_UNIT = 10, 11
# A Crack in Time's custom weapon paint (group 13): four packed colours, R * 256 + G + B / 256, overlay-blended on the
# albedo, so mid grey is unpainted.
NEUTRAL_PAINT = 128 * 256 + 128 + 128 / 256
# Group 19, a vector the game takes from the drawn object (0x33003 selectors: a state amount, a team colour). Inferred: ones
# show the material fully present and untinted (with 0 the All 4 One shard creature loses its skin colour), except where
# the program takes the amount away (object_vector). Group 20 is a second such vector.
OBJECT_GROUP = 19
# Units without a material texture, and what an unbound material slot reads (signed maps read 0: no perturbation).
UNBOUND = {0: 'vec4(1.0)', 1: 'vec4(0.0, 0.0, 1.0, 1.0)', 2: 'vec4(0.0, 0.5, 0.0, 0.0)', 3: 'vec4(0.0)', 5: 'vec4(1.0)',
           13: 'vec4(1.0)'}
BLENDS = {1: 'blended', 2: 'additive', 3: 'blended', 6: 'blended'}
CUTOUT_MODES, CUTOFF = (4, 5), 128 / 255
SOFT_CUTOFF = 4 / 255
FORWARD_KIND = 'rcra_translated'   # viewport.TRANSLATED_FORWARD: the two-pass forward path this program shares
LIMITATION = ('The game\'s own fragment program (translated from the material\'s RSX microcode; ReLunacy, GPL-3.0). The '
              'light probe, key light and reflections are the viewer\'s review lighting, not the level\'s; sun shadow, fog, '
              'scrolling (time 0) and object colours such as team paint are neutral stand-ins, and the vertex program\'s '
              'outputs are rebuilt by hand.')


def receipt(translated, constants, layouts, moby=True):
    """The viewer receipt of a translated program. ``layouts`` is {unit: {'biased', 'gamma': [r, g, b]}} of its bound
    textures."""
    mode = constants['mode']
    scene = any(u in (SCENE_COLOUR_UNIT, SCENE_DEPTH_UNIT) for u in translated['units'])
    blend = BLENDS.get(mode) or ('blended' if scene else 'opaque')
    row = dict(kind=KIND, version=EMITTER_VERSION, program=translated, constants=constants, moby=moby, blend=blend,
               scene=scene, layouts={int(u): layouts[u] for u in sorted(layouts)}, limitations=[LIMITATION],
               nodes=[dict(op='const', value=0.0)], outputs=dict(emission=0))   # viewer.bloom.self_lit: no bloom source
    row['translation_sha256'] = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
    return row


def forward_rule(row):
    """The viewport forward entry of a receipt that blends or reads the scene behind it, else None. ``covers``: added light
    also writes coverage in a transparent thumbnail, or a model made of it alone would come out empty."""
    if row['blend'] == 'opaque':
        return None
    return dict(kind=FORWARD_KIND, blend=row['blend'], two_sided=row['constants']['two_sided'], reads_scene=row['scene'],
                covers=row['blend'] == 'additive', solid_first=bool(row.get('soft_edge')))


HELPERS = """
vec4 rsxSaturate(vec4 v) { return mix(clamp(v, 0.0, 1.0), vec4(0.0), vec4(notEqual(v, v))); }
vec4 rsxProject(vec4 c) { return vec4(c.xyz / c.w, 1.0); }
vec4 rsxDst(vec4 a, vec4 b) { return vec4(1.0, a.y * b.y, a.z, b.w); }
vec4 rsxNormalize(vec4 v) { float l = dot(v.xyz, v.xyz); return vec4(l > 0.0 ? v.xyz * inversesqrt(l) : vec3(0.0), 0.0); }
vec4 rsxLit(vec4 a) {
    return vec4(1.0, max(a.x, 0.0), a.x > 0.0 ? pow(max(a.y, 0.0), clamp(a.w, -128.0, 128.0)) : 0.0, 1.0);
}
float lunaGamma(float x) { return x <= 0.04045 ? x / 12.92 : pow((x + 0.055) / 1.055, 2.4); }
// Review lighting. The deferred closures light a diffuse surface with (key + fill + ambient) / PI * diffuseScale().
float lunaScale() { return diffuseScale() / PI; }
vec3 lunaView(vec3 n) { return normalize(vNativeToView * n); }
vec3 lunaAmbient(vec3 n) {
    if (!uLightingEnabled) return vec3(1.0);
    vec3 v = lunaView(n);
    return (ambientLight(v) + max(dot(v, rigFill()), 0.0) * fillColour()) * lunaScale();
}
vec3 lunaReflection(vec3 d, float roughness) {
    if (!uLightingEnabled || dot(d, d) == 0.0) return vec3(0.0);
    vec3 v = lunaView(d);
    return uLighting == 1 ? prefiltered(uViewToWorld * v, roughness) : ambientLight(v) * lunaScale();
}
"""


def _f(value):
    text = repr(float('%.9g' % value))
    return text if '.' in text or 'e' in text else text + '.0'


def _v4(*values):
    return 'vec4(%s)' % ', '.join(v if isinstance(v, str) else _f(v) for v in values)


def _textures(row):
    """The rsxTex<unit> functions the program calls."""
    c, layouts, lines = row['constants'], row['layouts'], []
    for unit in row['program']['units']:
        if unit in layouts:
            layout = layouts[unit]
            text = [f'vec4 t = texture2D(uNativeTex{unit}, c.xy);']
            text += [f't.{ch} = lunaGamma(t.{ch});' for ch, on in zip('rgb', layout['gamma']) if on]
            if layout['biased']:
                text.append('t = t * 2.0 - 1.0;')
            body = ' '.join(text) + ' return t;'
        elif unit == 4:     # the probe: ambient light, and in alpha how much of the sun the direction sees
            body = 'return vec4(lunaAmbient(c.xyz), 1.0 - clamp(-0.8 * normalize(c.xyz).y, 0.0, 1.0));'
        elif unit == 7 and row.get('profile') == 'tod':
            from nwo.viewer.luna_tod import REFLECTION
            lines.append('vec3 todEncode(vec3 c);')
            body = REFLECTION
        elif unit == 7:     # the reflection cube; the program adds its bias to alpha itself in A Crack in Time only
            roughness = (0.15, 0.3, 0.6, 1.0)[c['filter']]
            body = 'return vec4(lunaReflection(c.xyz, %s), %s);' % (_f(roughness), _f(1.0 - c['reflection_bias']))
        elif unit == SCENE_COLOUR_UNIT:
            body = 'return texture2D(uSceneColour, c.xy);'
        elif unit == SCENE_DEPTH_UNIT:      # the program divides 1 by its dot product with group 18: the scene's distance
            body = ('float n = uSceneDepthInfo.z, f = uSceneDepthInfo.w; float d = texture2D(uSceneDepth, c.xy).r; '
                    'return vec4((f + n - (2.0 * d - 1.0) * (f - n)) / (2.0 * n * f), 0.0, 0.0, 0.0);')
        else:
            body = f'return {UNBOUND.get(unit, "vec4(0.0)")};'
        lines.append(f'vec4 rsxTex{unit}(vec4 c) {{ {body} }}')
    return '\n'.join(lines) + '\n'


def _groups(row):
    """{patch group: GLSL vector} for the game's layout."""
    c = row['constants']
    detail = 3 in row['layouts']
    bits = c['features']
    switches = _v4(float(bool(bits & 0x04)), float(bool(bits & 0x01)), float(bool(bits & 0x10) and detail),
                   float(row['constants']['mode'] in BLENDS))
    key, direction = 'vec4(keyColour() * lunaScale(), 0.0)', 'vec4(normalize(rigKey() * vNativeToView), 0.0)'
    if c['early']:      # A Crack in Time
        return {0: _v4(0, 0, 0, 1), 1: _v4(*c['reflection_tint']), 2: _v4(*c['parallax'], c['reflection_bias'], 0),
                3: _v4(c['detail_tiling'], 0, 0, 0),
                6: '(uLightingEnabled ? vec4((ambientLight(uLightFrame[1]) + ambientLight(-uLightFrame[1])) * 0.5'
                   ' * lunaScale(), 0.0) : vec4(1.0, 1.0, 1.0, 0.0))',
                7: key, 8: 'vec4(fillColour() * lunaScale(), 0.0)', 9: direction,
                10: 'vec4(normalize(rigFill() * vNativeToView), 0.0)', 11: _v4(0, 0, 0, 1), 12: switches,
                13: _v4(*[NEUTRAL_PAINT] * 4)}
    slope = 0.99 / 0.6      # reflection occlusion: floor 0.01, full at luminance 0.6
    size = 'uSceneDepthInfo' if row['scene'] else 'vec4(1.0)'
    return {0: _v4(0, 0, 0, 0), 1: _v4(0.2126 * slope, 0.7152 * slope, 0.0722 * slope, 0.01), 2: _v4(1, 1000, 0, 0),
            3: key, 4: direction, 5: _v4(*c['reflection_tint']),
            6: _v4(*c['rim'], c['reflection_bias'], c['fresnel_gain']), 7: _v4(*c['parallax'], 1, 0), 8: _v4(1, 0, 0, 0),
            9: _v4(0.5, 0.5, 0.5, 1), 15: _v4(0, 0, 0, 1), 16: switches,
            17: f'vec4(1.0 / {size}.xy, 1.0 / 176.0, 1.0 - 1.0 / 176.0)', 18: _v4(1, 0, 0, 0),
            OBJECT_GROUP: _v4(*object_vector(row['program']['body'])),
            20: _v4(1, 1, 1, 1), 21: _v4(0.06, 0.06, 0.5, 0.5)}


def object_vector(body):
    """The resting value of group 19 for a program: ones, or (0, 0, 0, 1) when the only lane it reads is one amount that it
    subtracts or tests a value to be below: a fade or dissolve, which at 1 would leave nothing of the material. A product
    with the subtracted amount that is negated again (additive glows of All 4 One's crosswalks) counts as present at 1."""
    ones, group = (1.0, 1.0, 1.0, 1.0), f'G{OBJECT_GROUP}'
    if set(''.join(re.findall(rf'\b{group}\.([xyzw]+)', body))) != {'x'} or re.search(rf'\b{group}\b(?!\.)', body):
        return ones
    amounts, inverted, fades, lines = set(), set(), False, body.splitlines()
    for text, write in zip(lines, lines[1:]):
        value = re.match(r'\s*vec4 (t\d+) = (.*);$', text)
        targets = value and re.search(rf'(\w+)\.([xyzw]+) = {value[1]}\.', write)
        if not targets:
            continue
        found = []
        for lane in targets[2]:
            def operand(match, lane=lane):
                read = (match[1], (match[2] or 'xyzw')['xyzw'.index(lane)])
                return '@' if read[0] == group or read in amounts else '~' if read in inverted else '.'.join(read)
            expression = re.sub(r'\b([hrG]\d+)(?:\.([xyzw]{4}))?(?![\w.])', operand, value[2])
            if re.search(r'~ \* \(-[hr]', expression):
                return ones
            takes = (re.search(r'\(-([\w.]+)\) \* @ \+ \1(?![\w.])', expression)
                     or '-@' in expression and not re.search(r'(?<!-)@', expression))
            fades = fades or bool(takes or re.search(r'lessThan\([^@]*, @\)', expression))
            found.append((lane, '@' if re.fullmatch(r'@|clamp\(@, [-\d.]+, [\d.]+\)|rsxSaturate\(@\)', expression) else
                          '~' if takes or re.fullmatch(r'~|~ \* [\w.]+|[\w.]+ \* ~', expression) else ''))
        for lane, kind in found:
            for lanes, mark in ((amounts, '@'), (inverted, '~')):
                if kind == mark:
                    lanes.add((targets[1], lane))
                elif not write.lstrip().startswith('if'):
                    lanes.discard((targets[1], lane))
    return (0.0, 0.0, 0.0, 1.0) if fades else ones


# n, t and b of the fragment in native space. The bitangent follows V: the sign of the UV winding (the stored one is not read).
TANGENT_FRAME = (
    'vec3 n = normalize(vTintWorldNrm);', 'vec3 t = nativeVertexTangent();', 't = normalize(t - n * dot(t, n));',
    'vec3 p1 = dFdx(vTintWorldPos), p2 = dFdy(vTintWorldPos); vec2 u1 = dFdx(vUV), u2 = dFdy(vUV);',
    'vec3 gradV = (cross(p2, n) * u1.y + cross(n, p1) * u2.y) * (gl_FrontFacing ? 1.0 : -1.0);',
    'vec3 b = cross(n, t); if (dot(b, gradV) < 0.0) b = -b;')


def _setup(row):
    c = row['constants']
    detail = 3 in row['layouts']
    tint = c['tint'] if row['moby'] and c['mode'] in (1, 2, 6) else [1.0, 1.0, 1.0]
    rim = c['rim'][0] if row['moby'] and c['rim'] else 0.0
    clamp01 = lambda v: min(max(v, 0.0), 1.0)   # noqa: E731
    lines = [*TANGENT_FRAME,
             'WPOS = gl_FragCoord;',
             'TEX0 = vec4(vUV, 0.0, %s);' % _f(rim), 'TEX1 = %s;' % _v4(*tint, 1),
             'TEX2 = vec4(-vTintViewOffset, %s);' % _f(clamp01(c['reflection_strength'])),
             'TEX3 = vec4(n, %s);' % _f(clamp01(c['normal_strength'])), 'TEX4 = vec4(t, 0.0);', 'TEX5 = vec4(b, 0.0);',
             'TEX6 = vec4(vUV * %s, %s, 0.0);' % (_f(c['detail_tiling'] if detail else 0.0), _f(clamp01(c['detail_gain'])))]
    values = _groups(row)
    lines += [f'G{g} = {values.get(g, "vec4(0.0)")};' for g in row['program']['groups']]
    return 'void lunaSetup() {\n    ' + '\n    '.join(lines) + '\n}\n'


def fragment_source(row):
    """{'source', 'samplers' [uniform names]} of a receipt."""
    from nwo.games.luna.programs import INPUTS
    from nwo.viewer.native_glsl import FRAME_HELPERS
    from nwo.viewer.rcra_glsl import PASS_UNIFORM
    from nwo.viewer.shading import FRAGMENT
    setup, colour = _setup, 'max(o.rgb, 0.0)'
    if row.get('profile') == 'tod':     # Tools of Destruction: other inputs, and its programs return display values
        from nwo.viewer.luna_tod import setup
        colour = 'todDecode(o.rgb)'
    prefix = FRAGMENT.split('void main() {', 1)[0]
    samplers = [f'uNativeTex{unit}' for unit in row['layouts']]
    declarations = ''.join(f'uniform sampler2D {name};\n' for name in samplers)
    declarations += f'uniform int {PASS_UNIFORM};\nvec4 {", ".join(INPUTS)};\n'
    if row['program']['groups']:
        declarations += 'vec4 %s;\n' % ', '.join(f'G{g}' for g in row['program']['groups'])
    if row['scene']:
        declarations += 'uniform sampler2D uSceneColour; uniform sampler2D uSceneDepth; uniform vec4 uSceneDepthInfo;\n'
    main = ['sceneCaptureNormal = normalize(vNrm);', 'lunaSetup();', 'vec4 o = rsxShader();',
            'o = mix(o, vec4(0.0), vec4(notEqual(o, o)));']
    mode = row['constants']['mode']
    soft = row.get('soft_edge')
    if soft:        # viewport._draw_translated_forward: pass 0 is the solid part, pass 1 blends
        main.append(f'if (o.a < ({PASS_UNIFORM} == 0 ? {_f(CUTOFF)} : {_f(SOFT_CUTOFF)})) discard;')
    elif mode in CUTOUT_MODES:    # A Crack in Time's opaque programs write a glow mask to alpha: its cut reads the albedo
        alpha = 'texture2D(uNativeTex0, vUV).a' if row['constants']['early'] and 0 in row['layouts'] else 'o.a'
        main.append(f'if ({alpha} < {_f(CUTOFF)}) discard;')
    if row['blend'] == 'opaque':
        main.append(f'sceneOutput(vec4(displayFog({colour}), 1.0));')
    else:
        if row['blend'] == 'additive':      # the shared forward path's first pass multiplies what is behind: by 1
            main.append(f'if ({PASS_UNIFORM} == 0) {{ sceneOutput(vec4(1.0)); return; }}')
        main += ['float a = %s;' % (f'{PASS_UNIFORM} == 0 ? 1.0 : clamp(o.a, 0.0, 1.0)' if soft else
                                  'clamp(o.a, 0.0, 1.0)' if mode in BLENDS else '1.0'),
                 f'sceneOutput(vec4(display({colour} * a), a));']
    source = (prefix + declarations + FRAME_HELPERS + HELPERS + _textures(row) + setup(row) + row['program']['body']
              + 'void main() {\n    ' + '\n    '.join(main) + '\n}\n')
    return dict(source=source, samplers=samplers)
