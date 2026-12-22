"""The surface terms of a Tools of Destruction program (nwo.games.luna.executable), for the model exports.

A renderer lights a material itself, so the exports need what the program does to the light, not its finished colour. The
RSX microcode is run once over expressions instead of numbers (``_run``; the instructions as nwo.games.luna.programs
translates them) and then probed, by giving it a light, view and textures whose effect on the result is known:

- ``base``: ambient light 1, no other light, no self-lit mask. The albedo with its detail map.
- ``emission``: no light, only the self-lit mask.
- ``specular``: what a light seen straight in its reflection adds. For a moby, one light with the normal, view and light
  aligned, minus ``base``; for a tie, a white reflection cube.
- ``normal``: the tangent-space normal the program normalises (y down the texture's rows).
- ``alpha``: the program's own, without the highlight's part of it.

The textures are read where the program reads them, so parallax stays (``portable`` leaves it out: a baked texture cannot
follow the view). The result is a recipe of float operations in the form nwo.export.rcra_blender emits as Blender nodes and
nwo.games.rcra.bake evaluates over UV0; only that form is shared, no Rift Apart rule applies here.

Approximations, named in ``LIMITATION``: the game adds light, glow and highlight in display values, the exports in linear
light, each term decoded on its own; and the highlight becomes a GGX lobe (``lobe``).
"""
from __future__ import annotations

import math

from nwo.games.luna.programs import SCALES, TEXTURE_OPS, ProgramError, _bits, _flags, decode

VERSION = 1
REFLECTION_ROUGHNESS = 0.15         # the viewer's, for the level's reflection cube (nwo.viewer.luna_tod)
CUBE_NEUTRAL = 80.0 / 255.0         # the cube alpha at which the program leaves the cube's colour as it is
DISPLAY_POWER = 2.2                 # a power in display values is this much steeper in linear light
CUTOFF, SOFT_CUTOFF = 128 / 255, 4 / 255
UNBOUND = {0: (1.0,) * 4, 1: (0.0, 0.0, 1.0, 1.0), 2: (0.0, 0.5, 0.0, 0.0), 3: (0.0,) * 4}   # as nwo.viewer.luna_glsl
LIMITATION = ('The game\'s own shader for this feature set, from its decrypted executable (translated RSX microcode; '
              'ReLunacy, GPL-3.0), split into base colour, glow, highlight and normal so that the renderer can light it. The '
              'game sums these in display values and this material in linear light, and the highlight is a GGX lobe fitted '
              'to the game\'s. The game\'s own lights, lightmaps, reflection cubes and fog are not in it.')


def lobe(constants, kind):
    """(roughness, scale) of the GGX lobe for the program's highlight. A moby's is Phong, cos^e of the reflected view, with
    e in display values: the matching GGX width is alpha^2 = 2 / (4 e' + 2), and scale 4 alpha^2 gives the lobe the same
    peak as the game's next to the diffuse light. A tie's is a mirror image of the cube, so its colour is kept."""
    if kind == 'tie':
        return REFLECTION_ROUGHNESS, 1.0
    exponent = max(constants['groups'][1][2], 0.0) * DISPLAY_POWER
    alpha = math.sqrt(2.0 / (4.0 * exponent + 2.0))
    return math.sqrt(alpha), 4.0 * alpha * alpha


# -- expressions -----------------------------------------------------------------------------------------

class Dag:
    """Float expressions, each node once, constants folded. A value is a node index."""

    def __init__(self):
        self.nodes, self.index = [], {}

    def node(self, op, args=(), type='f', **meta):
        key = (op, tuple(args), tuple(sorted(meta.items())))
        if key not in self.index:
            self.index[key] = len(self.nodes)
            self.nodes.append(dict(op=op, type=type, args=list(args), **meta))
        return self.index[key]

    def const(self, value):
        return self.node('const', value=float(value) + 0.0)     # + 0.0: no negative zero

    def input(self, name):
        return self.node('input', name=name)

    def number(self, i):
        n = self.nodes[i]
        return n['value'] if n['op'] == 'const' else None

    def add(self, a, b):
        x, y = self.number(a), self.number(b)
        if x is not None and y is not None:
            return self.const(x + y)
        return b if x == 0 else a if y == 0 else self.node('add', sorted((a, b)))

    def mul(self, a, b):
        x, y = self.number(a), self.number(b)
        if x is not None and y is not None:
            return self.const(x * y)
        if x == 0 or y == 0:
            return self.const(0)
        if x == 1 or y == 1:
            return b if x == 1 else a
        for value, by in ((a, b), (b, a)):      # (by != 0 ? t : e) * by: the skipped texture read changes nothing
            n = self.nodes[value]
            if n['op'] == 'select' and self.nodes[n['args'][0]] == dict(op='ne', type='b', args=[by, self.const(0)]):
                return self.mul(n['args'][1], by)
        return self.node('mul', sorted((a, b)))

    def neg(self, a):
        return self.mul(a, self.const(-1))

    def unary(self, op, a, fold):
        x = self.number(a)
        return self.node(op, (a,)) if x is None else self.const(fold(x))

    def binary(self, op, a, b, fold):
        x, y = self.number(a), self.number(b)
        return self.node(op, (a, b)) if x is None or y is None else self.const(fold(x, y))

    def minimum(self, a, b):
        return self.binary('min', a, b, min)

    def maximum(self, a, b):
        return self.binary('max', a, b, max)

    def sat(self, a):
        return self.unary('sat', a, lambda x: min(max(x, 0.0), 1.0))

    def log2(self, a):
        return self.unary('log2', a, math.log2)

    def exp2(self, a):
        return self.unary('exp2', a, lambda x: 2.0 ** x)

    def rsq(self, a):
        return self.unary('rsq', a, lambda x: 1.0 / math.sqrt(x))

    def test(self, lt, eq, gr, a, b, yes, no):
        """``yes`` where a compares with b as the flags say, else ``no``."""
        x, y = self.number(a), self.number(b)
        if x is not None and y is not None:
            return yes if (lt and x < y) or (eq and x == y) or (gr and x > y) else no
        if yes == no:
            return yes
        op, swap, invert = {(1, 0, 0): ('lt', 0, 0), (0, 0, 1): ('lt', 1, 0), (1, 1, 0): ('lt', 1, 1), (0, 1, 1): ('lt', 0, 1),
                            (0, 1, 0): ('eq', 0, 0), (1, 0, 1): ('ne', 0, 0)}[(lt, eq, gr)]
        condition = self.node(op, (b, a) if swap else (a, b), type='b')
        return self.node('select', (condition, no, yes) if invert else (condition, yes, no))

    def dot(self, a, b, count=3):
        total = self.const(0)
        for x, y in list(zip(a, b))[:count]:
            total = self.add(total, self.mul(x, y))
        return total

    def normalize(self, v):
        scale = self.rsq(self.maximum(self.dot(v, v), self.const(1e-20)))
        return [self.mul(x, scale) for x in v[:3]]

    def terms(self, i):
        n = self.nodes[i]
        return self.terms(n['args'][0]) + self.terms(n['args'][1]) if n['op'] == 'add' else [i]

    def minus(self, a, b):
        """a - b, with the summands the two share taken out."""
        left, total = self.terms(a), self.const(0)
        for t in self.terms(b):
            if t in left:
                left.remove(t)
            else:
                total = self.add(total, self.neg(t))
        for t in left:
            total = self.add(total, t)
        return total

    def linear(self, a):
        """A display value (at least 0) as linear light: the sRGB curve."""
        c = self.const
        curve = self.exp2(self.mul(self.log2(self.mul(self.add(a, c(0.055)), c(1 / 1.055))), c(2.4)))
        return self.test(1, 1, 0, a, c(0.04045), self.mul(a, c(1 / 12.92)), curve)

    def reachable(self, terms):
        """(nodes, terms) with only the nodes ``terms`` need, renumbered in order."""
        keep, stack = set(), list(terms.values())
        while stack:
            i = stack.pop()
            if i not in keep:
                keep.add(i)
                stack.extend(self.nodes[i]['args'])
        order = {old: new for new, old in enumerate(sorted(keep))}
        return ([dict(self.nodes[i], args=[order[a] for a in self.nodes[i]['args']]) for i in sorted(keep)],
                {k: order[i] for k, i in terms.items()})


# -- the microcode over expressions ----------------------------------------------------------------------

def _run(dag, program, inputs, groups, sample, normalized=None):
    """The four output lanes of a parsed program. ``sample(number, unit, coordinate)`` gives a texture read's lanes, for the
    instruction ``number``; ``normalized`` collects the result of every normalise instruction."""
    zero, one = dag.const(0), dag.const(1)
    registers, flags = {}, {0: [zero] * 4, 1: [zero] * 4}

    def clamp(v, precision):
        if precision == 4:
            return [dag.sat(x) for x in v]
        limit = {2: 2.0, 3: 1.0}.get(precision)     # the half float range (1) is not applied
        return v if limit is None else [dag.minimum(dag.maximum(x, dag.const(-limit)), dag.const(limit)) for x in v]

    def source(at, w, k, constant):
        s = w[1 + k]
        kind = s & 3
        if kind == 0:
            v = registers.get((_bits(s, 8, 1), _bits(s, 2, 6)), [zero] * 4)
        elif kind == 1:
            from nwo.games.luna.programs import INPUTS
            name = INPUTS[_bits(w[0], 13, 4)]
            if name not in inputs:
                raise ProgramError(f'interpolant {name} is not provided')
            v = inputs[name]
        elif kind == 2:
            group = program['groups'].get(at // 16 + 1)
            if group is not None and group not in groups:
                raise ProgramError(f'patch group {group} is not provided')
            v = [dag.const(x) for x in constant] if group is None else groups[group]
        else:
            v = [zero] * 4
        v = [v[_bits(s, 9 + 2 * i, 2)] for i in range(4)]
        precision = _bits(w[2], 19 + 3 * k, 3)
        if precision == 4:
            v = clamp(v, 4)
        if _bits(s, 29 if k == 0 else 18, 1):
            v = [dag.unary('abs', x, abs) for x in v]
        if precision != 4:
            v = clamp(v, precision)
        return [dag.neg(x) for x in v] if _bits(s, 17, 1) else v

    def compute(op, a, b, c):
        if op == 0x01:
            return a
        if op in (0x02, 0x03, 0x04):
            v = a if op == 0x03 else [dag.mul(x, y) for x, y in zip(a, b)]
            return v if op == 0x02 else [dag.add(x, y) for x, y in zip(v, b if op == 0x03 else c)]
        if op in (0x05, 0x06, 0x38):
            return [dag.dot(a, b, {0x05: 3, 0x06: 4, 0x38: 2}[op])] * 4
        if op in (0x08, 0x09):
            return [(dag.minimum if op == 0x08 else dag.maximum)(x, y) for x, y in zip(a, b)]
        if op in range(0x0A, 0x10):
            lanes = {0x0A: (1, 0, 0), 0x0B: (0, 1, 1), 0x0C: (1, 1, 0), 0x0D: (0, 0, 1), 0x0E: (1, 0, 1), 0x0F: (0, 1, 0)}[op]
            return [dag.test(*lanes, x, y, one, zero) for x, y in zip(a, b)]
        if op == 0x1A:
            return [dag.binary('div', one, a[0], lambda x, y: x / y)] * 4
        if op == 0x1C:
            return [dag.exp2(a[0])] * 4
        if op == 0x1D:
            return [dag.log2(dag.maximum(dag.unary('abs', a[0], abs), dag.const(1e-37)))] * 4
        if op in (0x20, 0x21):
            return [one if op == 0x20 else zero] * 4
        if op == 0x39:
            v = dag.normalize(a) + [zero]
            if normalized is not None:
                normalized.append(v[:3])
            return v
        raise ProgramError(f'opcode 0x{op:02X} is not carried into exports')

    for number, (at, w, op, constant) in enumerate(decode(program['microcode'])):
        if op in (0x00, 0x3D, 0x3E):
            continue
        a, b, c = (source(at, w, k, constant) if op not in TEXTURE_OPS or k == 0 else None for k in range(3))
        if op in TEXTURE_OPS:
            if op == 0x18:      # projected; a level or bias (0x2F, 0x31: the cube) reads the top mip
                raise ProgramError(f'texture opcode 0x{op:02X} is not carried into exports')
            v = sample(number, _bits(w[0], 17, 4), a)
            if _bits(w[0], 21, 1):
                v = [dag.add(dag.mul(x, dag.const(2)), dag.const(-1)) for x in v]
        else:
            v = compute(op, a, b, c)
        scale = SCALES.get(_bits(w[2], 28, 3))
        if scale:
            v = [dag.mul(x, dag.const(scale)) for x in v]
        v = clamp(v, 4 if _bits(w[0], 31, 1) else _bits(w[0], 22, 2))
        mask = [i for i in range(4) if _bits(w[0], 9 + i, 1)]
        target, tests = flags[_bits(w[1], 30, 1)], _flags(w[1])
        if not _bits(w[0], 30, 1):
            tested, key = flags[_bits(w[1], 31, 1)], (_bits(w[0], 7, 1), _bits(w[0], 1, 6))
            old = registers.get(key, [zero] * 4)
            new = list(old)
            for i in mask:
                if all(tests):
                    new[i] = v[i]
                elif any(tests):
                    new[i] = dag.test(*tests, tested[_bits(w[1], 21 + 2 * i, 2)], zero, v[i], old[i])
            registers[key] = v = new
        elif not all(tests):
            raise ProgramError('a conditional write of the condition register is not carried into exports')
        else:
            v = list(v)
        if _bits(w[0], 8, 1) or _bits(w[0], 30, 1):
            for i in mask:
                target[i] = v[i]
    return registers[(0, 0) if program['exports32'] else (1, 0)]


# -- the program's inputs --------------------------------------------------------------------------------

def _inputs(dag, constants, kind, uv, vertex, view, lit):
    """(interpolants, patch groups), laid out as nwo.viewer.luna_tod.setup does, with every direction in tangent space (a
    program without a normal map gets the normal (0, 0, 1)). ``lit``: the light, one of LIGHTS."""
    c, features = dag.const, constants['features']
    normal_map, detail, reflection = bool(features & 0x08), bool(features & 0x10), bool(features & 0x04)
    zero, one = c(0), c(1)
    ambient, self_lit, key = ([c(x)] * 3 for x in lit)
    up, off = [zero, zero, one], [zero] * 3
    tiled = [dag.mul(x, c(constants['detail_tiling'])) for x in uv] + [one]
    groups = {0: [zero] * 4, **{int(g): [c(x) for x in v] for g, v in constants['groups'].items()}}
    if kind == 'tie':
        rows = {0: [*uv, *vertex], 1: ambient + [zero]}
        if not normal_map:
            rows.update({2: view + [one], 3: up + [one], 4: tiled + [zero]} if reflection else {2: tiled + [zero]})
        else:
            rows[2] = view + [one]
            if reflection:
                rows.update({3: up + [one], 4: [one, zero, zero, zero], 5: [zero, one, zero, zero], 6: up + [zero],
                             7: tiled + [zero]})
            else:
                rows.update({3: up + [zero], 4: tiled + [zero]})
    else:
        groups.update({6: ambient + [self_lit[0]], 7: key + [zero], 8: [zero] * 4, 9: up + [zero], 10: up + [zero]})
        rows = {1: [one] * 4}
        if normal_map:      # TEX5 is the world's up; 0 leaves the ambient light even
            rows.update({0: uv + (tiled[:2] if detail else [zero, one]), 2: up + [zero], 3: up + [one], 4: view + [one],
                         5: off + [zero]})
        else:
            rows.update({0: [*uv, zero, one], 2: (view if reflection else up) + [zero],
                         3: up + [one] if reflection else tiled + [zero], 4: tiled + [zero]})
    return {f'TEX{k}': v for k, v in rows.items()}, groups


# (ambient, self-lit scale, key light) of the probes. A tie has one light, passed as ambient.
AMBIENT, GLOW, KEY = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)


def build(program, constants, layouts, kind='moby', portable=False):
    """The recipe of a parsed program: {'nodes', 'terms', 'roughness', 'cutoff'}. ``constants``: material.shader_constants;
    ``layouts``: {unit: {'biased', ...}} of the bound textures (hooks._executable_inputs).

    Terms: base, emission and specular (.r .g .b), alpha, and normal (.x .y .z, only with a normal map). In the ``portable``
    recipe the first three are display values and read UV0 only; otherwise they are linear light, ``specular`` with the
    lobe's scale, and the inputs are UV0 (TEXCOORD), a tie's vertex light and alpha (TEXCOORD4.x and .y) and, for parallax,
    the view (VIEW), normal (TEXCOORD2) and tangent (TEXCOORD3)."""
    dag = Dag()
    zero, one = dag.const(0), dag.const(1)
    uv = [dag.input('TEXCOORD.x'), dag.input('TEXCOORD.y')]
    vertex = [dag.input('TEXCOORD4.x'), dag.input('TEXCOORD4.y')] if kind == 'tie' and not portable else [one, one]
    up, coordinates, normals = [zero, zero, one], {}, []

    def read(unit, at):
        if unit not in layouts:
            return [dag.const(x) for x in UNBOUND.get(unit, (0.0,) * 4)]
        texture = dag.node('sample', at, type='v', binding=str(unit), opcode='sample', dimension=3)
        lanes = [dag.node('channel', (texture,), index=k) for k in range(4)]
        lanes = [dag.linear(x) if on else x for x, on in zip(lanes, [*layouts[unit]['gamma'], False])]
        return [dag.add(dag.mul(x, dag.const(2)), dag.const(-1)) for x in lanes] if layouts[unit]['biased'] else lanes

    def record(number, unit, at):
        coordinates[number] = tuple(at[:2])
        return [zero] * 4 if unit == 7 else read(unit, coordinates[number])

    def probe(light, glow=False, cube=0.0):
        """The program's output for flat normals and a view along them, reading its textures where it really does."""
        def sample(number, unit, _at):
            if unit == 7:
                return [dag.const(cube)] * 3 + [dag.const(CUBE_NEUTRAL)]
            if unit == 1:
                return [zero, zero, one, one]
            lanes = read(unit, coordinates[number])
            if unit == 3:           # x and y bend the normal, z is added to the albedo, w to the mask
                lanes = [zero, zero, *lanes[2:]]
            elif unit == 2 and not glow:
                lanes = [*lanes[:2], zero, lanes[3]]
            return lanes
        return _run(dag, program, *_inputs(dag, constants, kind, uv, vertex, up, light), sample)

    parallax = bool(constants['features'] & 0x01) and not portable
    _run(dag, program, *_inputs(dag, constants, kind, uv, vertex, _view(dag) if parallax else up, AMBIENT), record, normals)
    base = probe(AMBIENT)
    emission = probe(GLOW, glow=True)
    if kind == 'tie':
        specular = probe(GLOW, cube=1.0)
    else:
        specular = [dag.minus(x, y) for x, y in zip(probe(KEY), base)]
    roughness, scale = lobe(constants, kind)
    terms = {}
    for name, values, high in (('base', base, 1.0), ('emission', emission, 1.0), ('specular', specular, None)):
        for lane, x in zip('rgb', values):
            x = dag.maximum(x, zero)
            if high is not None:
                x = dag.minimum(x, dag.const(high))
            if not portable:
                x = dag.linear(x)
                x = dag.mul(x, dag.const(scale)) if name == 'specular' else x
            terms[f'{name}.{lane}'] = x
    mode, alpha = constants['mode'], dag.sat(base[3])
    cutoff = {4: CUTOFF, 5: SOFT_CUTOFF}.get(mode)
    if mode in (0, 7, 8):
        alpha = one
    elif cutoff is not None and not portable:
        alpha = dag.test(1, 0, 0, alpha, dag.const(cutoff), zero, one if mode == 4 else alpha)
    terms['alpha'] = alpha
    bent = [v for v in normals if any(_reads(dag, x, '1') for x in v)]
    if len(bent) > 1:
        raise ProgramError('the program normalises more than one normal')
    if bent:
        terms.update(zip(('normal.x', 'normal.y', 'normal.z'), bent[0]))
    nodes, terms = dag.reachable(terms)
    return dict(version=VERSION, nodes=nodes, terms=terms, roughness=roughness)


def _reads(dag, root, binding):
    """Whether ``root`` depends on a sample of ``binding`` other than through a texture coordinate."""
    seen, stack = set(), [root]
    while stack:
        i = stack.pop()
        if i in seen:
            continue
        seen.add(i)
        n = dag.nodes[i]
        if n['op'] == 'sample':
            if n['binding'] == binding:
                return True
            continue
        stack.extend(n['args'])
    return False


def _view(dag):
    """The direction to the camera in the UV0 frame (tangent, down the texture's rows, normal), not normalised. TEXCOORD3.w is
    the sign that turns normal x tangent up the rows (nwo.export.rcra_blender._Emitter.frame)."""
    def vector(name):
        return [dag.input(f'{name}.{lane}') for lane in 'xyz']
    v, n, t = [dag.neg(x) for x in vector('VIEW')], vector('TEXCOORD2'), vector('TEXCOORD3')
    cross = [dag.add(dag.mul(n[(k + 1) % 3], t[(k + 2) % 3]), dag.neg(dag.mul(n[(k + 2) % 3], t[(k + 1) % 3]))) for k in range(3)]
    down = dag.neg(dag.input('TEXCOORD3.w'))
    return [dag.dot(v, t), dag.mul(dag.dot(v, cross), down), dag.dot(v, n)]
