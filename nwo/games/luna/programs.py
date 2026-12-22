"""The fragment programs a new-engine material carries (shader class 0x13), read and translated to GLSL.

Ported from ReLunacy (https://github.com/VELD-Dev/ReLunacy, GPL-3.0), by NefariousTechSupport, VELD-Dev, Fianshoo and
contributors: ``Loading/Shaders/NewEngineShaderBundle.cs`` (``bundle``, ``parse_program``) and
``Rendering/Vulkan/RsxFragmentTranslator.cs`` (``translate``); ``constants`` follows ``Loading/Shaders/ShaderMetadata.cs``
and ``Loading/Readers/MaterialReader.cs``. ReLunacy's instruction semantics follow RPCS3's fragment program decompiler.

A material's payload holds the programs in section 0x33001, a table of 0x10-byte records (u64 id, u32 size, u32 offset) in
0x33002 and, except in A Crack in Time, selectors in 0x33003 (u8 count, then pairs of u8 source and u8 patch group). A
program is a compact wrapper (+0x00 microcode size, +0x08 the RSX control word, +0x10 microcode offset, +0x14 patch group
count, +0x18 one offset per group to {u16 count, u16 constant slots}) and raw RSX (NV47) microcode. The constants the slots
name are zero in the file: the engine writes the group's vector there for each draw.

Three programs are [probe-lit, lightmapped, prelit]; four put another pass first. Mobys, and ties without a lightmap, use the
probe-lit one, which is the only one read here: a model on its own has no lightmap.
"""
from __future__ import annotations

import hashlib
import math
import struct

PROGRAMS, TABLE, SELECTORS = 0x33001, 0x33002, 0x33003
PROGRAM_CLASS = 0x13
TEXTURE_OPS = (0x17, 0x18, 0x2F, 0x31)
INPUTS = ('WPOS', 'COL0', 'COL1', 'FOGC', 'TEX0', 'TEX1', 'TEX2', 'TEX3', 'TEX4', 'TEX5', 'TEX6', 'TEX7', 'TEX8', 'TEX9',
          'SSFC', 'IN15')


class ProgramError(ValueError):
    """A program that cannot be read or uses an instruction the translator does not implement."""


def _bits(value, low, count):
    return (value >> low) & ((1 << count) - 1)


def _words(code, at):
    """Four instruction words: the microcode stores each with its halves swapped."""
    return tuple((w >> 16) | ((w & 0xFFFF) << 16) for w in struct.unpack_from('>4I', code, at))


def parse_program(data):
    """{'microcode', 'groups': {constant slot: patch group}, 'exports32'} of one program wrapper."""
    if len(data) < 0x18:
        raise ProgramError('program wrapper shorter than its header')
    size, _c4, control, _cc, start, count = struct.unpack_from('>6I', data, 0)
    if start < 0x18 or start + size > len(data) or count > 256 or 0x18 + 4 * count > start:
        raise ProgramError(f'invalid program header (microcode 0x{start:X}+0x{size:X}, {count} groups)')
    groups = {}
    for group, at in enumerate(struct.unpack_from(f'>{count}I', data, 0x18)):
        if at + 2 > start:
            raise ProgramError('invalid constant patch list')
        sites, = struct.unpack_from('>H', data, at)
        if at + 2 + 2 * sites > start:
            raise ProgramError('invalid constant patch list')
        for slot in struct.unpack_from(f'>{sites}H', data, at + 2):
            if slot * 16 + 16 > size:
                raise ProgramError('constant patch outside the microcode')
            groups.setdefault(slot, group)
    return dict(microcode=bytes(data[start:start + size]), groups=groups, exports32=bool(control & 0x40))


def bundle(payload):
    """[program wrapper bytes] of a material payload, or [] when it carries none."""
    if PROGRAMS not in payload or TABLE not in payload:
        return []
    data, table = bytes(payload.bytes(PROGRAMS)), bytes(payload.bytes(TABLE))
    if not table or len(table) % 16:
        raise ProgramError(f'program table of 0x{len(table):X} bytes')
    rows = []
    for at in range(0, len(table), 16):
        _id, size, offset = struct.unpack_from('>QII', table, at)
        if offset + size > len(data):
            raise ProgramError('program outside its section')
        rows.append(data[offset:offset + size])
    return rows


def selectors(payload):
    """[(source, patch group)] of the first selector record: vectors the game takes from the drawn object."""
    if SELECTORS not in payload:
        return []
    data = bytes(payload.bytes(SELECTORS))
    count = data[0] if data else 0
    return [(data[1 + 2 * k], data[2 + 2 * k]) for k in range(count) if 2 + 2 * k < len(data)]


def probe_program(payload):
    """The parsed probe-lit program of a material payload, or None when it carries no programs."""
    rows = bundle(payload)
    if not rows:
        return None
    return parse_program(rows[1 if len(rows) == 4 else 0])


def constants(payload):
    """The material's own shader values (section 0x5000), by meaning. A Crack in Time stores the parallax pair and the
    detail tiling 0x10 earlier, over the two reflection values the later games keep there; ``rim`` is None for it."""
    at = payload.section(0x5000).offset
    features, mode, _klass, flags = payload.unpack('4B', at + 0x20)
    values = payload.unpack('24f', at + 0x20)   # index = (offset - 0x20) / 4

    def f(offset):
        value = values[(offset - 0x20) // 4]
        return value if math.isfinite(value) else 0.0
    early = SELECTORS not in payload
    parallax = features & 0x09 == 0x09          # the loader drops parallax without a normal map
    pair, tiling = ((f(0x60), f(0x64)), f(0x70)) if early else ((f(0x70), f(0x74)), f(0x78))
    return dict(early=early, mode=mode, two_sided=bool(flags & 0x02),
                features=features if parallax else features & ~0x01,
                tint=[f(0x24), f(0x28), f(0x2C)], normal_strength=f(0x30), reflection_strength=f(0x34), detail_gain=f(0x3C),
                filter=min(payload.u32(at + 0x40), 3), reflection_tint=[f(0x50), f(0x54), f(0x58), f(0x5C)],
                rim=None if early else [f(0x60), f(0x64)], reflection_bias=f(0x68), fresnel_gain=f(0x6C),
                parallax=list(pair) if parallax else [0.0, 0.0], detail_tiling=tiling or 1.0)


# -- translation -----------------------------------------------------------------------------------------

def decode(code):
    """[(byte offset, words, opcode, inline constant or None)] up to the end instruction."""
    rows, at = [], 0
    while at + 16 <= len(code):
        w = _words(code, at)
        inline = any(x & 3 == 2 for x in w[1:])
        constant = None
        if inline:
            if at + 32 > len(code):
                break
            constant = struct.unpack('>4f', struct.pack('>4I', *_words(code, at + 16)))
        rows.append((at, w, _bits(w[0], 24, 6) | (_bits(w[2], 31, 1) << 6), constant))
        at += 32 if inline else 16
        if w[0] & 1:
            return rows
    raise ProgramError('no end instruction')


def _number(value):
    if math.isnan(value):
        return '0.0'
    if math.isinf(value):
        return '3.0e38' if value > 0 else '-3.0e38'
    text = repr(float('%.9g' % value))
    return text if '.' in text or 'e' in text else text + '.0'


def _clamp(text, precision):
    return {1: f'clamp({text}, -65504.0, 65504.0)', 2: f'clamp({text}, -2.0, 2.0)', 3: f'clamp({text}, -1.0, 1.0)',
            4: f'rsxSaturate({text})'}.get(precision, text)


def _test(value, lt, eq, gr):
    return value + {(1, 0, 0): ' < 0.0', (0, 1, 0): ' == 0.0', (0, 0, 1): ' > 0.0', (1, 1, 0): ' <= 0.0',
                    (0, 1, 1): ' >= 0.0'}.get((lt, eq, gr), ' != 0.0')


def _flags(word):
    return _bits(word, 18, 1), _bits(word, 19, 1), _bits(word, 20, 1)


def _condition(w):
    flags = _flags(w[1])
    if all(flags):
        return 'true'
    if not any(flags):
        return 'false'
    register = f'cc{_bits(w[1], 31, 1)}'
    parts = [_test(f'{register}.{"xyzw"[_bits(w[1], 21 + 2 * i, 2)]}', *flags) for i in range(4)]
    return '(' + ' || '.join(dict.fromkeys(parts)) + ')'


SIMPLE = {
    0x01: '{0}', 0x02: '{0} * {1}', 0x03: '{0} + {1}', 0x04: '{0} * {1} + {2}',
    0x05: 'vec4(dot(({0}).xyz, ({1}).xyz))', 0x06: 'vec4(dot({0}, {1}))', 0x07: 'rsxDst({0}, {1})',
    0x08: 'min({0}, {1})', 0x09: 'max({0}, {1})',
    0x0A: 'vec4(lessThan({0}, {1}))', 0x0B: 'vec4(greaterThanEqual({0}, {1}))', 0x0C: 'vec4(lessThanEqual({0}, {1}))',
    0x0D: 'vec4(greaterThan({0}, {1}))', 0x0E: 'vec4(notEqual({0}, {1}))', 0x0F: 'vec4(equal({0}, {1}))',
    0x10: 'fract({0})', 0x11: 'floor({0})', 0x15: 'dFdx({0})', 0x16: 'dFdy({0})',
    0x1A: 'vec4(1.0 / ({0}).x)', 0x1B: 'vec4(inversesqrt(abs(({0}).x)))', 0x1C: 'vec4(exp2(({0}).x))',
    0x1D: 'vec4(log2(max(abs(({0}).x), 1.0e-37)))', 0x1E: 'rsxLit({0})', 0x1F: 'mix({2}, {1}, {0})',
    0x20: 'vec4(1.0)', 0x21: 'vec4(0.0)', 0x22: 'vec4(cos(({0}).x))', 0x23: 'vec4(sin(({0}).x))',
    0x26: 'vec4(pow(({0}).x, ({1}).x))', 0x2E: 'vec4(dot(({0}).xy, ({1}).xy) + ({2}).z)',
    0x38: 'vec4(dot(({0}).xy, ({1}).xy))', 0x39: 'rsxNormalize({0})', 0x3A: '{0} / ({1}).x', 0x3B: '{0} / sqrt(({1}).x)',
}
SCALES = {1: 2.0, 2: 4.0, 3: 8.0, 5: 0.5, 6: 0.25, 7: 0.125}


def translate(program):
    """{'body', 'units', 'inputs', 'groups', 'instructions', 'sha256'} of a parsed program.

    ``body`` is the GLSL function ``vec4 rsxShader()``. It reads the interpolants (INPUTS), the patch groups G<n> and
    rsxTex<unit>(vec4), which nwo.viewer.luna_glsl supplies. h and r registers stay apart, as in ReLunacy. Raises
    ProgramError for an instruction that is not implemented."""
    registers, units, inputs, groups = set(), set(), set(), set()
    elses, ends, lines, depth = [], [], [], 1
    code = decode(program['microcode'])

    def line(text):
        lines.append('    ' * depth + text)

    def source(at, w, k, constant):
        s = w[1 + k]
        kind = s & 3
        if kind == 0:
            text = ('h' if _bits(s, 8, 1) else 'r') + str(_bits(s, 2, 6))
            registers.add(text)
        elif kind == 1:
            text = INPUTS[_bits(w[0], 13, 4)]
            inputs.add(text)
        elif kind == 2:
            group = program['groups'].get(at // 16 + 1)
            if group is None:
                text = 'vec4(%s)' % ', '.join(map(_number, constant))
            else:
                groups.add(group)
                text = f'G{group}'
        else:
            text = 'vec4(0.0)'
        swizzle = ''.join('xyzw'[_bits(s, 9 + 2 * i, 2)] for i in range(4))
        if swizzle != 'xyzw':
            text += '.' + swizzle
        precision = _bits(w[2], 19 + 3 * k, 3)
        if precision == 4:
            text = _clamp(text, precision)
        if _bits(s, 29 if k == 0 else 18, 1):
            text = f'abs({text})'
        if precision != 4:
            text = _clamp(text, precision)
        return f'(-{text})' if _bits(s, 17, 1) else text

    for index, (at, w, op, constant) in enumerate(code):
        while at in ends:       # close what ends here, then open the else of what branches here
            ends.remove(at)
            depth -= 1
            line('}')
        while at in elses:
            elses.remove(at)
            depth -= 1
            line('} else {')
            depth += 1
        if op in (0x00, 0x3D, 0x3E):    # NOP, FENCT, FENCB
            continue
        if op == 0x42:                  # IFE: the else and end offsets are in words
            line(f'if ({_condition(w)}) {{')
            depth += 1
            other, end = (w[2] & 0x7FFFFFFF) << 2, (w[3] & 0x7FFFFFFF) << 2
            if other != end:
                elses.append(other)
            ends.append(end)
            continue
        if op == 0x12:                  # KIL
            line(f'if ({_condition(w)}) discard;')
            continue
        if op in TEXTURE_OPS:
            unit = _bits(w[0], 17, 4)
            units.add(unit)
            coordinate = source(at, w, 0, constant)
            value = f'rsxTex{unit}({f"rsxProject({coordinate})" if op == 0x18 else coordinate})'
            if _bits(w[0], 21, 1):      # the instruction's own expansion to [-1, 1]
                value = f'{value} * 2.0 - 1.0'
        elif op in SIMPLE:
            form = SIMPLE[op]
            value = form.format(*(source(at, w, k, constant) if '{%d}' % k in form else '' for k in range(3)))
        else:
            raise ProgramError(f'opcode 0x{op:02X} at +0x{at:X} is not translated')
        scale = SCALES.get(_bits(w[2], 28, 3))
        if scale:
            value = f'({value}) * {scale}'
        value = f'rsxSaturate({value})' if _bits(w[0], 31, 1) else _clamp(value, _bits(w[0], 22, 2))
        mask = ''.join('xyzw'[c] for c in range(4) if _bits(w[0], 9 + c, 1))
        if not mask:
            continue
        line(f'vec4 t{index} = {value};')
        no_target, sets = _bits(w[0], 30, 1), _bits(w[0], 8, 1)
        flag_register = f'cc{_bits(w[1], 30, 1)}'
        target = flag_register if no_target else ('h' if _bits(w[0], 7, 1) else 'r') + str(_bits(w[0], 1, 6))
        if not no_target:
            registers.add(target)
        if not no_target or sets:
            flags = _flags(w[1])
            if all(flags):
                line(f'{target}.{mask} = t{index}.{mask};')
            elif any(flags):
                tested = f'cc{_bits(w[1], 31, 1)}'
                if tested == target:
                    line(f'vec4 p{index} = {tested};')
                    tested = f'p{index}'
                for c in mask:
                    lane = 'xyzw'[_bits(w[1], 21 + 2 * 'xyzw'.index(c), 2)]
                    line(f'if ({_test(f"{tested}.{lane}", *flags)}) {target}.{c} = t{index}.{c};')
        if sets and not no_target:
            line(f'{flag_register}.{mask} = {target}.{mask};')
    while depth > 1:
        depth -= 1
        line('}')
    output = 'r0' if program['exports32'] else 'h0'
    registers.add(output)
    body = 'vec4 rsxShader() {\n' + ''.join(f'    vec4 {r} = vec4(0.0);\n' for r in sorted(registers))
    body += '    vec4 cc0 = vec4(0.0); vec4 cc1 = vec4(0.0);\n' + '\n'.join(lines) + f'\n    return {output};\n}}\n'
    return dict(body=body, units=sorted(units), inputs=sorted(inputs), groups=sorted(groups), instructions=len(code),
                sha256=hashlib.sha256(body.encode()).hexdigest())
