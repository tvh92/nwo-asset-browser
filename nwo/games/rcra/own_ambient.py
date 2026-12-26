"""A forward program's own light for Blender, where one albedo cannot carry it: the slime of the amoeboids.

Such a program (surface.FORWARD_OWN_LIGHT_NOTE) lights its base colour with several diffuse factors, so its surface has a
black albedo and only the colour without lights (terms unlit.r/g/b). The slime's program (enm_amoeboid_01.materialgraph) is

    colour = k B  +  B lerp(OCCLUDED, 1, AO) (1 - y) E  +  B ((1 - s) P(R) + 0.2 s P(-V))  +  the engine's specular light

with B the base colour, k the self-lit scale, s = (N.V)^2, y the BRDF lookup's second value at (|N.V|, gloss), E the
ambient light, P(d) the surroundings (environment probe) in direction d, R the mirror direction and -V straight through the
body. The key light has no diffuse part. The program does not normalise its bumped normal N (length n <= 1), so its GGX, of
alpha a, is one of alpha a' = sqrt(1 - n^2 (1 - a^2)) scaled by (a / a')^2: bumps blur and dim the highlight. Its specular
light otherwise is the class-0 apply program's. ``own_ambient`` tests a program against that form at random inputs and
returns its F0, gloss, normal length (term extra.0) and 1 / k when both its key light and its ambient light agree;
nwo/export/rcra_own_ambient.py draws the terms.
"""
import math

import numpy as np

from nwo.games.rcra import surface as rsurface
from nwo.games.rcra.texture import texture_size

# The ambient light's factor at AO 0, per channel; 1 at AO 1. The ambient profile (surface.forward_ambient) has AO 0.
OCCLUDED = (0.5, 0.5, 0.6)
THROUGH = 0.2          # the share of the light from straight behind the body
TOLERANCE = 0.02       # relative, as blender_export.FORWARD_LIT_TOLERANCE
TRIALS = 24
PROBES = ('g_EnvProbeDefault', 'g_EnvProbeArray')
LOOKUP = 'g_BrdfLookup'
NOTE = ('The game draws this graph with its forward program (technique flag 0x200), whose light one albedo cannot carry, so '
        'the albedo stays black. Blender draws its terms apart, each checked against the program at random inputs: the self-lit '
        'colour; its base colour B under the ambient light (the key light has no diffuse part); B times the surroundings, '
        'mirrored at the edges and 0.2 of what lies straight behind at the centre, read from the scene\'s world as the game '
        "reads its probe, so other models are not in it; and the engine's specular light on the program's own F0 and gloss. "
        "The program leaves its bumped normal shorter than 1, which widens and dims its highlight; Blender draws the equal wider "
        "lobe, its visibility term at that width too. The game's screen-space AO, which takes up to half of the ambient light, "
        "is not drawn. Stand-ins: the world's irradiance (spherical harmonics) for the light grid, and Karis' fit for the BRDF "
        "lookup's second value.")


def irradiance_coefficients(pixels):
    """Nine (r, g, b): irradiance / pi of an equirectangular image (rows bottom first, Blender's directions) as a sum over
    ``basis`` of the normal (second-order spherical harmonics, each band by its cosine-lobe factor)."""
    h, w, _ = pixels.shape
    latitude = ((np.arange(h) + 0.5) / h - 0.5) * math.pi
    longitude = ((np.arange(w) + 0.5) / w - 0.5) * 2.0 * math.pi
    x = np.cos(latitude)[:, None] * np.cos(longitude)[None]
    y = -np.cos(latitude)[:, None] * np.sin(longitude)[None]
    z = np.broadcast_to(np.sin(latitude)[:, None], x.shape)
    weight = np.cos(latitude)[:, None] * (math.pi / h) * (2.0 * math.pi / w)
    # squared norms of basis's functions: 4 pi, 4 pi / 3, 4 pi / 15, 16 pi / 5, 16 pi / 15
    scale = [1 / (4 * math.pi)] + [3 / (4 * math.pi) * 2 / 3] * 3 + [15 / (4 * math.pi) / 4] * 3 + \
        [5 / (16 * math.pi) / 4, 15 / (16 * math.pi) / 4]
    return [tuple(float(v) for v in ((pixels[..., :3] * (weight * f)[..., None]).sum((0, 1)) * s))
            for f, s in zip(basis(x, y, z), scale)]


def basis(x, y, z):
    """The spherical harmonics of bands 0 to 2, unnormalised, of a direction."""
    return [np.ones_like(x), x, y, z, x * y, y * z, x * z, 3.0 * z * z - 1.0, x * x - y * y]


def _reflectance(result):
    """The terms f0.r/g/b and gloss of a key-light term (surface.forward_specular), found as surface.forward_reflectance does."""
    g, terms, glosses = result['graph'], {}, set()
    for c in 'rgb':
        fresnel, gloss = rsurface._reflectance_nodes(g, result['terms']['colour.' + c])
        if len(fresnel) != 1:
            raise rsurface.Unsupported('the key-light term has %d Schlick F0 values in %s' % (len(fresnel), c))
        terms['f0.' + c] = g.op('sat', fresnel.pop())
        glosses |= gloss
    if len(glosses) != 1:
        raise rsurface.Unsupported('the key-light term has %d engine roughness values' % len(glosses))
    return dict(result, terms=dict(result['terms'], **terms, gloss=g.op('sat', glosses.pop())))


def key_specular(terms, light, view):
    """The program's key-light specular (r, g, b) of white light, irradiance pi: the engine's GGX and height-correlated Smith
    visibility (alpha r^4, r = 0.9725 - 0.7514 gloss) on ``terms``' normal as it is, not normalised. Unit directions, ``view``
    to the camera."""
    n = [terms['normal.' + c] for c in 'xyz']
    alpha = min(max(0.9725 - 0.7514 * terms['gloss'], 0.0), 1.0) ** 4
    half = [a + b for a, b in zip(light, view)]
    size = math.sqrt(sum(x * x for x in half)) or 1.0
    half = [x / size for x in half]

    def dot(a, b):
        return sum(x * y for x, y in zip(a, b))
    nl, nh = min(max(dot(n, light), 0.0), 1.0), min(max(dot(n, half), 0.0), 1.0)
    nv = min(abs(dot(n, view)) + 1e-5, 1.0)
    if nl <= 0.0:
        return [0.0, 0.0, 0.0]
    square = alpha * alpha
    bell = (nh * nh * (square - 1.0) + 1.0) ** 2
    smith = nl * (nv * (1.0 - alpha) + alpha) + nv * (nl * (1.0 - alpha) + alpha)
    x = (1.0 - dot(view, half)) ** 5
    return [nl * 0.5 * square / (bell * smith) * square / max(square, 1e-6) * (f + (1.0 - f) * x)
            for f in (terms['f0.' + c] for c in 'rgb')]


def key_reason(term, surface, trials=TRIALS, seed=7):
    """None when the key-light term ``term`` (recipe) is ``key_specular`` on the terms of ``surface`` (recipe), else why not."""
    from nwo.games.rcra.blender_export import FORWARD_LIT_FLOOR, _light_trials
    worst, compared = 0.0, 0
    for values, texel, depth in _light_trials(set(term['inputs']) | set(surface['inputs']), trials, seed):
        terms = rsurface.evaluate_recipe(surface, values, texel)
        got = rsurface.evaluate_recipe(term, dict(values, **{'LIGHT.' + c: 1.0 for c in 'rgb'}), texel)
        want = key_specular(terms, [values['L.' + c] for c in 'xyz'], [-values['VIEW.' + c] / depth for c in 'xyz'])
        got = [got['colour.' + c] for c in 'rgb']
        if all(math.isfinite(x) for x in got + want):
            compared += 1
            worst = max([worst] + [abs(a - b) / max(FORWARD_LIT_FLOOR, abs(b)) for a, b in zip(got, want)])
    if not compared:
        return 'no finite trial of its key light'
    return 'its key light is not of the form drawn (%.3g relative)' % worst if worst > TOLERANCE else None


def ambient_scale(ambient, surface, trials=TRIALS, seed=11):
    """1 / k when the ambient term ``ambient`` (recipe of surface.forward_ambient) has the module's form on the terms of
    ``surface`` (recipe), else the reason (text). The random probe is a colour linear in the direction, brighter in blurred
    levels; the reflected light of the specular (a blurred read along R) is set to 0, as Cycles draws that one itself."""
    import random
    from nwo.games.rcra.blender_export import _light_trials
    rng, scales = random.Random(seed), []
    names = set(ambient['inputs']) | set(surface['inputs'])
    for values, texel, _depth in _light_trials(names, trials, seed):
        terms = rsurface.evaluate_recipe(surface, values, texel)
        n = [terms['normal.' + c] for c in 'xyz']
        length = math.sqrt(sum(values['VIEW.' + c] ** 2 for c in 'xyz'))
        through = [values['VIEW.' + c] / length for c in 'xyz']
        nv = -sum(a * b for a, b in zip(n, through))
        mirror = [2.0 * nv * a + b for a, b in zip(n, through)]
        axes = [[rng.uniform(-0.25, 0.25) for _ in range(3)] for _ in range(3)]
        y = rng.uniform(0.0, 0.5)

        def probe(d, level, axes=axes):
            size = math.sqrt(sum(x * x for x in d)) or 1.0
            return [(1.0 + sum(a * x for a, x in zip(axis, d)) / size) * (1.0 + 0.1 * level) for axis in axes]

        def sample(node, args, mirror=mirror, y=y):
            if node.get('binding') == LOOKUP:
                return [0.3, y, 0.0, 0.0]
            if node.get('binding') not in PROBES:
                return texel(node, args)
            d, level = args[:3], args[4]
            if level > 0.0 and max(abs(a - b) for a, b in zip(d, mirror)) < 1e-4:
                return [0.0] * 4
            return probe(d, level) + [1.0]
        got = rsurface.evaluate_recipe(ambient, values, sample)
        s = nv * nv
        blur = 5.0 * (1.0 - min(max(1.0 - 0.2 * (1.0 - s), 0.0), 1.0))
        lit = [o * (1.0 - y) * e + (1.0 - s) * r + THROUGH * s * t
               for o, e, r, t in zip(OCCLUDED, probe(n, 5.0), probe(mirror, 0.0), probe(through, blur))]
        for k, c in enumerate('rgb'):
            unlit = terms.get('unlit.' + c, 0.0)
            if unlit > 0.02 and all(math.isfinite(x) for x in (got['ambient.' + c], lit[k])):
                scales.append(got['ambient.' + c] / (unlit * lit[k]))
    if len(scales) < trials:
        return 'too few comparable trials of its ambient light'
    middle = sorted(scales)[len(scales) // 2]
    worst = max(abs(x - middle) for x in scales) / max(abs(middle), 1e-6)
    if middle <= 0.0 or worst > TOLERANCE:
        return 'its ambient light is not of the form drawn (%.3g relative)' % worst
    return middle


def own_ambient(source, graph, data, surface):
    """(surface result with the program's F0 and gloss and NOTE, its recipe, {'base_scale': 1 / k}) of an opaque material
    whose surface came from the own-light fallback, or (None, the reason, None)."""
    from nwo.games.rcra.blender_export import replace_missing
    head = rsurface.FORWARD_OWN_LIGHT_NOTE.split('(%s)')[0]
    size = lambda path: texture_size(source, path)   # noqa: E731
    try:
        key = _reflectance(rsurface.forward_specular(graph, data, texture_sizes=size))
        replace_missing(source, graph, key)
        merged = rsurface.with_forward_reflectance(surface, key)
        g, normal = merged['graph'], [merged['terms']['normal.' + c] for c in 'xyz']
        squares = [g.op('mul', x, x) for x in normal]
        length = g.op('sqrt', g.op('add', g.op('add', squares[0], squares[1]), squares[2]))
        merged['terms'] = dict(merged['terms'], **{'extra.0': length})
        merged['limitations'] = [x for x in merged['limitations'] if x != rsurface.FORWARD_REFLECTANCE_NOTE and
                                 not x.startswith(head)] + [NOTE]
        recipe = rsurface.blender_recipe(rsurface.export_recipe(merged))
        term = rsurface.fold_nan(rsurface.export_recipe(dict(key, terms={
            'colour.' + c: key['terms']['colour.' + c] for c in 'rgb'})))
        reason = key_reason(term, recipe)
        if reason:
            return None, reason, None
        ambient = rsurface.export_recipe(rsurface.forward_ambient(graph, data, texture_sizes=size))
        scale = ambient_scale(ambient, recipe)
    except (rsurface.Unsupported, ValueError, KeyError) as error:
        return None, str(error), None
    if isinstance(scale, str):
        return None, scale, None
    return merged, recipe, dict(base_scale=scale)
