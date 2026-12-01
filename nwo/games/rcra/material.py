"""Rift Apart (PC) ``.material`` texture slots and the labelled viewer preview built from them.

A material asset is the 36-byte toc header (u32 type 0x88730155) and a DAT1 of the same type.
Section 0xF5260180 (ALERT "Material Serialized Data") starts with ten u32 (SERIALIZED_HEADER): section size, parameter
count, value block start, switch count, value block end (the switch batch start), texture count, texture batch start,
texture batch end, and two words that are 0 in every installed material. The parameter records follow the header, then
their values, the switches (``material_switches``) and the texture records. Each texture record is (u32 string offset
from the batch end, u32 slot key); the strings follow the batch. Section 0xE1275683 is the 40-byte flags block; its third
u32 is the material flags word (``material_blend``).

Slot keys are the low 32 bits of the 2016 game's 0x49A7866B........ slot hashes, and the corpus
binds them to the same texture suffixes (5,721 materials): ABDAD780 holds the base colour (_c in
2,600 of 2,862 materials), 7AE34E7A the normal (_n, 2,591 of 2,647), 1576D848 the _g map and
E68930AC the _m mask. The preview draws only the base colour and the normal. The translated writers read the _g map as
F0 and gloss in one of two layouts, picked by the cb2 parameter 7107A2D8 (gloss² in r and grey F0 in g; or F0 in rgb and
gloss in a), and the _m map's blue as occlusion with a graph-specific mask in red (docs/rift-apart.md, "_g and _m
channels"). Materials whose program translates are drawn from it instead in the Shaded mode
(nwo.games.rcra.viewer_materials, _translated).

The one decoded graph is architecture glass (gbl_arch_glass, 44 materials, e.g. the Nefarious trooper and swarmer
domes). Its forward pixel shader reads named reflection data, so the rule is traced to that program, not to a capture:
see ARCH_GLASS_PARAMS and the uKind 26 comment in nwo/viewer/shading.py.
"""
import re
import struct

from nwo.games.rcra.toc import sections

MATERIAL_MAGIC = 0x88730155
SERIALIZED = 0xF5260180
FLAGS = 0xE1275683
SLOT_BASE_COLOUR, SLOT_NORMAL, SLOT_G, SLOT_MASK = 0xABDAD780, 0x7AE34E7A, 0x1576D848, 0xE68930AC
PREVIEW_ROLES = {SLOT_BASE_COLOUR: '_c', SLOT_NORMAL: '_n'}
RULE_KIND = 'rift apart preview'
ARCH_GLASS_GRAPH = 'materialgraph/environment/global/architecture/gbl_arch_glass/gbl_arch_glass.materialgraph'
GLASS_RULE_KIND = 'rift apart glass'
GRAPH_SLOT_TABLE, GRAPH_PARAM_RECORDS, GRAPH_DEFAULTS = 0x1CAFE804, 0x45C4F4C0, 0xA59F667B
# The engine's material loader (RiftApart.exe 0x1410d2100) binds each slot row: the material's texture for the row's key
# when the row's u16 flag is non-zero, else the graph's default path. A path that is empty or not installed keeps the
# engine default texture for the row's type, the high u32 of its slot hash (texture.ENGINE_DEFAULTS): 0x628AD5A8 1D,
# 0x50BCB72A 3D, 0x186494E9 and 0x884C4BF8 cube, anything else (0x49A7866B) 2D.
SLOT_TYPE_1D, SLOT_TYPE_3D, SLOT_TYPES_CUBE = 0x628AD5A8, 0x50BCB72A, (0x186494E9, 0x884C4BF8)
# gbl_arch_glass pixel shader (SM5 ps_5_0, forward pass): the four material texture units t5..t8 bind the graph's slot table
# in order (unit u = t(5 + u)); cb2 (g_CustomMaterial_Buffer) holds the graph's float defaults at the graph's own byte
# offsets, overwritten by the material's parameter values (keys in section 0x45C4F4C0 of the graph and 0xF5260180 of the material).
ARCH_GLASS_ROLES = {0: '_pick', 1: '_window_c', 2: '_n', 3: '_window_g'}   # t5 scalar, t6 colour, t7 normal xy, t8 F0 rgb + gloss a
ARCH_GLASS_PARAMS = ('soft_flag', 'emissive_adapt', 'gloss_scale', 'rim_width', 'colour_k', 'g_mode', 'emission', 'alpha_floor')   # cb2 dwords 0..7
GLASS_LIMITATION = ('Rift Apart glass preview (graph gbl_arch_glass, traced to its forward pixel shader): the material parameters, the four '
                    'texture units, the rim alpha with its floor and the emission are decoded; the light list, shadows, probes, '
                    'screen-space reflections, fog, soft depth fade, vertex alpha and tonemapping are viewer stand-ins, and the '
                    'adapted luminance that scales the emission is not known.')
LIMITATION = ('Rift Apart preview: base colour (slot ABDAD780) and normal (slot 7AE34E7A) only. The preview reads neither the '
              '_g map (F0 and gloss) nor the _m map (occlusion and masks) and runs no material graph, so gloss, metal, '
              'emission and blending are review values.')
MISSING_LIMITATION = ('Material file not in the install: the model names it, but neither the toc nor the dag holds an asset at '
                      'that path, so it has no textures or graph. The preview draws it untextured with review values.')


def material_slots(data):
    """[(slot key, texture path)] of a material asset; empty when it binds no textures."""
    if len(data) < 52 or struct.unpack_from('<I', data, 0)[0] != MATERIAL_MAGIC:
        raise ValueError('Not a Rift Apart material (expected type 0x%08X)' % MATERIAL_MAGIC)
    dat1 = data[36:]
    table = sections(dat1)
    if SERIALIZED not in table:
        from nwo.games.rcra.fur import fur_record
        record = fur_record(data)   # a fur material: base colour, normal and gloss of its fur record
        return [] if record is None else list(zip((SLOT_BASE_COLOUR, SLOT_NORMAL, SLOT_G), record[2]))
    offset, size = table[SERIALIZED]
    section = dat1[offset:offset + size]
    if len(section) < 40:
        raise ValueError('Material serialized data is too short')
    count, start, end = struct.unpack_from('<3I', section, 20)
    if start + 8 * count > end or end > len(section):
        raise ValueError('Material texture batch outside its section')
    slots = []
    for i in range(count):
        name, key = struct.unpack_from('<II', section, start + 8 * i)
        at = end + name
        stop = section.find(b'\0', at)
        if at >= len(section) or stop < 0:
            raise ValueError('Material texture string outside its section')
        slots.append((key, re.sub('/+', '/', section[at:stop].decode('latin-1').replace('\\', '/').lower())))
    return slots


def material_flags(data):
    """The u32 flags word at the start of section 0xE1275683, or None."""
    table = sections(data[36:])
    if FLAGS not in table or table[FLAGS][1] < 4:
        return None
    return struct.unpack_from('<I', data, 36 + table[FLAGS][0])[0]


# Material flags word: u32 2 of section 0xE1275683. The exe's material loader copies it to the material object, and the
# mesh sort sends a material down the blended path when any of bits 0x380 is set and bit 0x8 is clear. Each material sets
# at most one of the three bits. The engine's blend enum names the modes and describes them: "Renders to Alpha layer with
# Additive / Lerp / Modulate blending", and opaque "Renders as opaque to either GBuffer or Forward layer". Bit 0x8 keeps a
# material on the opaque path (2 materials); the loader also reads the fur section for bit 0x4000 and the water section
# for bit 0x800000. Evidence: Research/corpus/2026-11-14_rcra-forward-flag/.
# Bit 0x800 is the lit flag: the draw setup turns it into the draw's render flag 0x400 ((word >> 11 & 1) << 10, exe
# 0x141398319), which the materialgraph programs test to apply their lighting (clear: lighting term 1, unlit).
FLAGS_WORD = 2
LIT_BIT, DRAW_LIT = 0x800, 0x400
BLEND_BITS = {0x80: 'additive', 0x100: 'blended', 0x200: 'modulate'}
BLEND_MASK, OPAQUE_PATH_BIT = 0x380, 0x8


def flags_word(data):
    """The material flags word (u32 2 of section 0xE1275683), or None."""
    table = sections(data[36:])
    if FLAGS not in table or table[FLAGS][1] < 4 * (FLAGS_WORD + 1):
        return None
    return struct.unpack_from('<I', data, 36 + table[FLAGS][0] + 4 * FLAGS_WORD)[0]


def draw_flags(data):
    """The render-flag bits the draw takes from the material: DRAW_LIT when the material is lit."""
    flags = flags_word(data)
    return DRAW_LIT if flags is not None and flags & LIT_BIT else 0


def material_blend(data):
    """'opaque', 'additive', 'blended' (alpha lerp) or 'modulate': how the game draws the material."""
    flags = flags_word(data)
    if flags is None or flags & OPAQUE_PATH_BIT or not flags & BLEND_MASK:
        return 'opaque'
    mode = BLEND_BITS.get(flags & BLEND_MASK)
    if mode is None:
        raise ValueError('Material sets more than one blend bit: 0x%08X' % flags)
    return mode


# Bit 0x1 is the material's DoubleSided property, which the engine's reflection describes as "Both sides of geometry with
# this material will be drawn (no back-face culling)". The main model-instance draw (0x1411229ff, again for another list at
# 0x1411250b9) tests it and marks the packet two-sided (sort word +0x2E bit 0x800) unless the mesh record's flags force
# single-sided: 0x4000 at every LOD, 0x2000 from LOD 1 (the test is 0x4000, or 0x6000 when the chosen LOD is not 0). These
# are the per-geometry DoubleSidedType options kForceSingleSided and kForceSingleSidedInLod1. Where the pipeline turns the
# packet bit into its rasterizer cull mode is not traced. Evidence: Research/rift-apart/decodes/2026-11-22_rcra-cull-mode/.
DOUBLE_SIDED_BIT = 0x1
FORCE_SINGLE_SIDED, FORCE_SINGLE_SIDED_FROM_LOD1 = 0x4000, 0x2000


def double_sided(data):
    """True when the material's flags word sets DoubleSided (bit 0x1): the game draws both faces, without back-face culling.
    A material whose flags block cannot be read is single-sided."""
    try:
        flags = flags_word(data)
    except (ValueError, struct.error):
        return False
    return bool(flags is not None and flags & DOUBLE_SIDED_BIT)


def mesh_double_sided(material_double_sided, mesh_flags, lod=0):
    """Whether the game draws a mesh two-sided at ``lod``: its material is double-sided and its mesh record's flags do not force
    single-sided (0x4000 at every LOD, 0x2000 from LOD 1)."""
    force = FORCE_SINGLE_SIDED | (FORCE_SINGLE_SIDED_FROM_LOD1 if lod else 0)
    return bool(material_double_sided and not mesh_flags & force)


# Material alpha: f32 5 of section 0xE1275683. The loader copies it to the material object's +0x70 (RiftApart.exe
# 0x1410d16af), whose default is 1.0 (0x1410d162a). The main model-instance draw (0x1411212d0) tests it for a material on
# the blended path: a = min(1 - LOD fade, instance alpha) x material alpha + distance fade (material flag 0x20000 only), and
# when a <= 0 (0x141122c58) it moves on to the next mesh (0x141124adb) without allocating a draw packet. A fur material
# (flag 0x4000) and an instance with effect-overlay records (the per-instance record's u16 +0xE count) skip the test.
# The packet's MatDrawCB.m_AlphaOverrides takes a x 4096 in its low half. Evidence: Research/rift-apart/decodes/
# 2026-11-18_rcra-compositeshell/.
ALPHA_WORD, FUR_BIT, DISTANCE_FADE_BIT = 5, 0x4000, 0x20000
NOT_DRAWN_NOTE = ('Not drawn: the game issues no draw for this material on a plain model instance. Its material alpha '
                  '(flags block f32 5) is %g, and the instance draw skips a blended material whose instance alpha x '
                  'material alpha is not above 0. Assumed: full instance alpha, no LOD fade and no per-instance effect '
                  'overlay, which would skip the test.')


def material_alpha(data):
    """The material alpha (f32 5 of section 0xE1275683), or the loader's default 1.0 without it."""
    table = sections(data[36:])
    if FLAGS not in table or table[FLAGS][1] < 4 * (ALPHA_WORD + 1):
        return 1.0
    return struct.unpack_from('<f', data, 36 + table[FLAGS][0] + 4 * ALPHA_WORD)[0]


def draw_skip_note(data):
    """NOT_DRAWN_NOTE when the plain model-instance draw (full instance alpha, no fade or overlay) issues no draw for the
    material, else None."""
    flags = flags_word(data)
    if flags is None or material_blend(data) == 'opaque' or flags & (FUR_BIT | DISTANCE_FADE_BIT):
        return None
    alpha = material_alpha(data)
    return None if alpha > 0 else NOT_DRAWN_NOTE % alpha   # NaN fails the engine's test too (comiss: unordered)


# The draw alpha reaches the pixel programs as the interpolant TEXCOORD.w. The instance draw packs a x 4096, truncated, in
# the low 16 bits of MatDrawCB.m_AlphaOverrides (0x141122ac9..0x141122b02). The engine model vertex program, and every
# graph's own vertex program, reads that half as a signed 4.12 value s: TEXCOORD.w = |s| - (s < 0 ? sat(|s| - 1) : 0),
# where a negative s is a dissolve; when the half is 0 it takes the object's alpha x g_MaterialView.m_Alpha instead. Every
# translated forward program multiplies its alpha by TEXCOORD.w.
DRAW_ALPHA_INPUT, ALPHA_FIXED = 'TEXCOORD.w', 4096


def draw_alpha(data):
    """TEXCOORD.w of the plain model-instance draw of the material (full instance alpha, no LOD or distance fade): the
    material alpha through the draw packet's 4.12 field; None when that field is 0 (the vertex program then reads the
    object and material records, which the neutral profile holds at 1)."""
    import numpy as np
    alpha = np.float32(material_alpha(data))
    if not np.isfinite(alpha):
        return None
    word = int(np.float32(alpha * np.float32(ALPHA_FIXED))) & 0xFFFF   # cvttss2si, then the low 16 bits
    signed = word - 0x10000 if word & 0x8000 else word
    if not signed:
        return None
    value = np.float32(signed) / np.float32(ALPHA_FIXED)
    dissolve = min(max(abs(value) - 1.0, 0.0), 1.0) if signed < 0 else 0.0
    return float(np.float32(abs(value) - np.float32(dissolve)))


# Alpha-test threshold: f32 6 of section 0xE1275683. The loader copies it to the material object's +0x74, next to the
# alpha at +0x70 (RiftApart.exe 0x1410d16b5), and gives a material on the blended path (flags 0x380 set, 0x8 clear) whose
# value is 0 the threshold 0.01 instead (0x1410d16fa..0x1410d1712, the constant at 0x142e70488). The vertex programs pass
# it as TEXCOORD.z: the high half of MatDrawCB.m_AlphaOverrides as a signed 4.12 value when that is not 0, else
# g_MaterialView.m_AlphaTest (the material record's second float, after m_Alpha). The plain instance draw leaves the high
# half 0. The depth-only pixel programs (pass slot 8) discard where their coverage falls below it.
ALPHA_TEST_WORD, ALPHA_TEST_INPUT, BLENDED_ALPHA_TEST = 6, 'TEXCOORD.z', 0.01


def alpha_test(data):
    """The material's alpha-test threshold as the loader sets it (f32 6 of section 0xE1275683, 0.01 for a material on the
    blended path that holds 0), or 0.0 without the section."""
    import numpy as np
    table = sections(data[36:])
    if FLAGS not in table or table[FLAGS][1] < 4 * (ALPHA_TEST_WORD + 1):
        return 0.0
    value = struct.unpack_from('<f', data, 36 + table[FLAGS][0] + 4 * ALPHA_TEST_WORD)[0]
    if value == 0.0 and material_blend(data) != 'opaque':
        value = BLENDED_ALPHA_TEST
    return float(np.float32(value))


def draw_interpolants(data):
    """The plain instance's per-material interpolants for the pixel-program bindings: {DRAW_ALPHA_INPUT: draw_alpha} and
    {ALPHA_TEST_INPUT: alpha_test}, each left out when it keeps the neutral value (draw alpha 1, threshold 0)."""
    out = {}
    for name, read in ((DRAW_ALPHA_INPUT, draw_alpha), (ALPHA_TEST_INPUT, alpha_test)):
        try:
            value = read(data)
        except (ValueError, struct.error):
            continue
        if value:   # None or 0: the neutral value (a draw alpha field of 0 reads the records' 1)
            out[name] = value
    return out


def undrawn_materials(source, materials):
    """{material path: NOT_DRAWN_NOTE} of the model's materials that the plain instance draw never draws."""
    out = {}
    for material in materials:
        path = material.get('path')
        key = _material_key(source, path) if path else None
        if key is None or path in out:
            continue
        try:
            note = draw_skip_note(source.asset_data(key))
        except (ValueError, KeyError, OSError, struct.error):
            continue
        if note:
            out[path] = note
    return out


def material_parameters(data):
    """{parameter key: tuple of floats} of a material's section 0xF5260180: records (u16 offset, u16 byte size, u32 key) from byte
    40, their values in a block that starts at header word 2."""
    table = sections(data[36:])
    if SERIALIZED not in table:
        return {}
    offset, size = table[SERIALIZED]
    section = data[36:][offset:offset + size]
    if len(section) < 40:
        raise ValueError('Material serialized data is too short')
    count, base = struct.unpack_from('<2I', section, 4)
    if 40 + 8 * count > len(section) or base > len(section):
        raise ValueError('Material parameter records outside their section')
    values = {}
    for i in range(count):
        at, width, key = struct.unpack_from('<HHI', section, 40 + 8 * i)
        if width % 4 or base + at + width > len(section):
            raise ValueError('Material parameter value outside its section')
        values[key] = struct.unpack_from('<%df' % (width // 4), section, base + at)
    return values


SERIALIZED_HEADER = ('size', 'parameter_count', 'value_start', 'switch_count', 'value_end', 'texture_count', 'texture_start',
                     'texture_end', 'zero_8', 'zero_9')
GRAPH_SWITCHES = 0xBC93FB5E
# Technique records of section 0xBC93FB5E: 32 switch slots, then six u32. The loader copies the third (record +0x108) to the
# runtime technique's flags (+0x24, RiftApart.exe 0x1410d951f) and ORs it into the graph's (+0x7C, 0x1410d9604). Bit 0x200
# is a forward technique: the loader costs it by its forward pass (pass record 1) instead of its G-buffer pass (record 5,
# 0x1410d952a), and Material::PatchUpDefaults sets material +0x60 bit 0x20 << technique (0x1410d2317). Every graph with
# the bit (862) has a G-buffer writer that stores constant black albedo, so its colour is the forward program's.
TECHNIQUE_RECORD, TECHNIQUE_SLOTS, TECHNIQUE_FLAGS = 280, 32, 0x108
FORWARD_TECHNIQUE = 0x200
FORWARD_TECHNIQUE_NOTE = ('The game draws this graph with its forward program (technique flag 0x200): its G-buffer writer '
                          'is a stub that stores black albedo, and the forward program\'s diffuse part does not translate '
                          '(%s), so it renders black here.')


def material_switches(data):
    """{switch key: u32 value} of a material's section 0xF5260180: (u32 value, u32 key) records from header word 4.

    They override the graph's switch defaults (``graph_switches``). Their values are 0 or 1. No shipped program reads them:
    the 15 switch keys that are also cb2 parameters sit at dwords no pass of their graph reads, so the material binding
    ignores them. Some name keys their graph does not declare (706 records), as stale material keys do."""
    table = sections(data[36:])
    if SERIALIZED not in table:
        return {}
    offset, size = table[SERIALIZED]
    section = data[36:][offset:offset + size]
    if len(section) < 40:
        raise ValueError('Material serialized data is too short')
    count, start = struct.unpack_from('<2I', section, 12)
    if start + 8 * count > len(section):
        raise ValueError('Material switches outside their section')
    return {key: value for value, key in (struct.unpack_from('<II', section, start + 8 * i) for i in range(count))}


def technique_flags(data):
    """The flags word of each technique of a materialgraph (section 0xBC93FB5E records, +0x108); [] without the section."""
    dat = data[36:]
    table = sections(dat)
    if GRAPH_SWITCHES not in table:
        return []
    offset, size = table[GRAPH_SWITCHES]
    if size % TECHNIQUE_RECORD:
        raise ValueError('Material graph technique section has an unexpected size')
    return [struct.unpack_from('<I', dat, offset + at + TECHNIQUE_FLAGS)[0] for at in range(0, size, TECHNIQUE_RECORD)]


def forward_technique(graph_data):
    """True when the graph's first technique is a forward technique (FORWARD_TECHNIQUE)."""
    flags = technique_flags(graph_data)
    return bool(flags and flags[0] & FORWARD_TECHNIQUE)


def graph_switches(data):
    """{switch key: u32 default} of a materialgraph's first technique. Section 0xBC93FB5E holds one TECHNIQUE_RECORD-byte
    record per technique (the graph loader counts size / 280, RiftApart.exe 0x1410d912b; graphs with 36 pass records have
    two): 32 (u32 value, u32 key) slots, then six u32 whose first is the count of slots in use and whose third is the
    technique flags word (technique_flags)."""
    dat = data[36:]
    table = sections(dat)
    if GRAPH_SWITCHES not in table:
        return {}
    offset, size = table[GRAPH_SWITCHES]
    if size < TECHNIQUE_RECORD or size % TECHNIQUE_RECORD:
        raise ValueError('Material graph switch section has an unexpected size')
    count = struct.unpack_from('<I', dat, offset + TECHNIQUE_SLOTS * 8)[0]
    if count > TECHNIQUE_SLOTS:
        raise ValueError('Material graph switch count exceeds its slots')
    return {key: value for value, key in (struct.unpack_from('<II', dat, offset + 8 * i) for i in range(count))}


def graph_slot_rows(data):
    """[(unit, slot key, default texture path, exposed, slot type)] of a materialgraph's section 0x1CAFE804, whose rows are
    (u32 string offset, u16 flag, u16 unit, u32 slot key, u32 slot type). ``exposed`` is the flag: the engine takes the
    material's texture for the key only when it is set (``slot_texture``). Empty when the graph has no slot table."""
    dat = data[36:]
    table = sections(dat)
    offset, size = table.get(GRAPH_SLOT_TABLE, (0, 0))
    rows = []
    for at in range(offset, offset + size - 15, 16):
        name, flag, unit, key, kind = struct.unpack_from('<IHHII', dat, at)
        stop = dat.find(b'\0', name)
        if name >= len(dat) or stop < 0:
            raise ValueError('Material graph default texture string outside its data')
        rows.append((unit, key, dat[name:stop].decode('latin-1').replace('\\', '/').lower(), bool(flag), kind))
    return rows


def slot_texture(slots, row):
    """The texture path the engine binds for one graph_slot_rows ``row`` given the material's {slot key: path}: the
    material's when the row is exposed and the material binds its key, else the graph default. Separators are single,
    as in the toc (some material and graph strings double them)."""
    _unit, key, default, exposed, _kind = row
    return re.sub('/+', '/', (slots.get(key) if exposed else None) or default)


def graph_layout(data):
    """(slot rows, parameter offsets, defaults) of a materialgraph: [(unit, slot key, default texture path)], {key: byte offset} and
    the graph's float defaults (graph_slot_rows has the whole rows)."""
    dat = data[36:]
    table = sections(dat)
    if not {GRAPH_SLOT_TABLE, GRAPH_PARAM_RECORDS, GRAPH_DEFAULTS} & set(table):
        raise ValueError('Material graph has no slot, parameter or default section')
    # A graph without parameters lacks the parameter and default sections (some have only the slot table): empty parts.
    rows = [row[:3] for row in graph_slot_rows(data)]
    offset, size = table.get(GRAPH_PARAM_RECORDS, (0, 0))
    offsets = {key: at for at, _width, key in (struct.unpack_from('<HHI', dat, i) for i in range(offset, offset + size - 7, 8))}
    offset, size = table.get(GRAPH_DEFAULTS, (0, 0))
    return rows, offsets, struct.unpack_from('<%df' % (size // 4), dat, offset)


def arch_glass_params(graph_data, material_data):
    """{name: float} of ARCH_GLASS_PARAMS for one material: the graph's defaults with the material's values at the graph's offsets."""
    _rows, offsets, defaults = graph_layout(graph_data)
    cb2 = list(defaults) + [0.0] * (len(ARCH_GLASS_PARAMS) - len(defaults))
    for key, values in material_parameters(material_data).items():
        if key in offsets:
            for i, value in enumerate(values):
                if offsets[key] // 4 + i < len(cb2):
                    cb2[offsets[key] // 4 + i] = value
    return dict(zip(ARCH_GLASS_PARAMS, (float(x) for x in cb2)))


def _material_key(source, path):
    keys = [k for k in source.resolve(path) if source.entries[k]['type'] == 'material']
    return keys[0] if len(keys) == 1 else None


def _missing(source, path):
    """True when the install holds no material at ``path`` (``_material_key`` is also None for an ambiguous path)."""
    return not any(source.entries[k]['type'] == 'material' for k in source.resolve(path))


def _graphs(source, key):
    """The material's graph paths: its dag references, else the one graph named in its string table (some materials name
    their graph by file name only, which the dag does not resolve), else none."""
    found = [r['path'] for r in source.asset_references(key) if r['path'].endswith('.materialgraph')]
    if found:
        return found
    named = _named_graph(source, source.asset_data(key))
    return [named] if named else []


def no_graph_reason(data):
    """Why a material without a resolvable graph has none: the graph it names by file name is not in the install, or it
    names none."""
    named = [s for s in header_strings(data) if s.lower().endswith('.materialgraph')]
    if named:
        return 'material names graph %s, which is not in the install' % named[0].replace('\\', '/')
    return 'material references no graph'


def header_strings(data):
    """The strings of an asset's DAT1 string table (between the section table and the first section)."""
    dat1 = bytes(data[36:])
    try:
        table = sections(dat1)
    except ValueError:
        return []
    start = 16 + 12 * len(table)
    stop = min((offset for offset, _size in table.values()), default=len(dat1))
    return [s.decode('latin-1') for s in dat1[start:stop].split(b'\0') if s]


def _named_graph(source, data):
    """The graph path of a material that names its graph by file name only: the one materialgraph asset of that name
    (case-insensitive), else None."""
    names = [s.replace('\\', '/').rsplit('/', 1)[-1].lower() for s in header_strings(data) if s.lower().endswith('.materialgraph')]
    if len(set(names)) != 1:
        return None
    index = getattr(source, '_rcra_graph_names', None)
    if index is None:
        index = {}
        for graph_key in source.ids_of_type('materialgraph'):
            path = source.entries[graph_key]['path']
            index.setdefault(path.rsplit('/', 1)[-1].lower(), set()).add(path)
        source._rcra_graph_names = index
    paths = index.get(names[0], set())
    return next(iter(paths)) if len(paths) == 1 else None


def _load(source, path, cache, hd):
    """The viewer texture dict of ``path`` through the shared cache, or None when it cannot be read."""
    from nwo.games.rcra.texture import load_texture
    from nwo.viewer.textures import _remember, _CACHE_LOCK
    with _CACHE_LOCK:
        known = path in cache
        texture = cache.get(path)
    if not known:
        try:
            texture = load_texture(source, path, hd=hd)
        except (ValueError, KeyError, OSError):
            texture = None
        texture = _remember(cache, path, texture)
    return texture


def _arch_glass(source, key, slots, cache, hd):
    """(forward rule, {role: texture}) of a gbl_arch_glass material, or None when it does not use that graph or the graph cannot be read.

    Each unit binds what the engine binds (slot_texture): the material's texture for an exposed slot, else the graph's
    default."""
    if ARCH_GLASS_GRAPH not in _graphs(source, key):
        return None
    graph_key = next((k for k in source.resolve(ARCH_GLASS_GRAPH) if source.entries[k]['type'] == 'materialgraph'), None)
    if graph_key is None:
        return None
    try:
        graph = source.asset_data(graph_key)
        params = arch_glass_params(graph, source.asset_data(key))
        rows = graph_slot_rows(graph)
    except (ValueError, KeyError, OSError, struct.error):
        return None
    textures = {}
    for row in rows:
        role = ARCH_GLASS_ROLES.get(row[0])
        if role:
            textures[role] = _load(source, slot_texture(slots, row), cache, hd)
    forward = dict(kind='rcra_arch_glass', blend='alpha_over', two_sided=double_sided(source.asset_data(key)), params=params,
                   writer='gbl_arch_glass',
                   limitation=GLASS_LIMITATION)
    return forward, textures


def material_textures(source, materials, cache, translations=None, hd=False):
    """Material slot -> the viewer entry (viewer.textures.material_textures shape) for the preview:
    '_c' and '_n' loaded from their slots, every other role None, neutral parameters. A gbl_arch_glass material instead gets its
    decoded forward glass rule (``forward``) and the four graph units as the roles _pick, _window_c, _n and _window_g. A
    material whose graph translates also carries the translated program (``native_translation``, _translated), which the
    Shaded mode draws when the viewer's native translation is on. ``not_drawn`` holds draw_skip_note: the viewport leaves
    out the batches of a material the game never draws on a plain instance."""
    from nwo.viewer.textures import ROLES
    result = {}
    for material in materials:
        entry = {role: None for role in ROLES}
        entry.update(k=0.0, g_mode='colored', self_lit='c_alpha', spec=1.0, gloss=1.0, rcra_preview=True)
        key = _material_key(source, material['path']) if material.get('path') else None
        if key is not None:
            try:
                slots = dict(material_slots(source.asset_data(key)))
            except (ValueError, KeyError, OSError):
                slots = {}
            glass = _arch_glass(source, key, slots, cache, hd)
            if glass:
                entry['forward'] = glass[0]
                entry.update(glass[1])
                entry['_c'] = glass[1].get('_window_c')   # the Textured mode, which draws no forward rule, still shows the colour
            else:
                for slot, role in PREVIEW_ROLES.items():
                    if slots.get(slot):
                        entry[role] = _load(source, slots[slot], cache, hd)
            _translated(source, key, entry, hd, material.get('draw'))
            try:
                entry['not_drawn'] = draw_skip_note(source.asset_data(key))   # the viewport leaves its batches out
            except (ValueError, KeyError, OSError, struct.error):
                pass
        if translations is not None and material.get('path'):
            translations[material['path']] = None
        result[material['index']] = entry
    return result


TRANSLATED_KIND = 'rcra_translated'


def _translated(source, key, entry, hd, override=None):
    """Attach the material's translated receipt (nwo.games.rcra.viewer_materials) as the entry's native translation; a
    blended one also becomes a forward rule (kind TRANSLATED_KIND) that keeps any decoded glass rule as its fallback for when
    the viewer's native translation is off. Without a translation the entry keeps the preview. ``override`` (a material
    entry's ``draw``: the per-object values and interpolants of a visual-effect mesh, nwo.games.rcra.effects) is bound in
    place of the neutral draw's."""
    from nwo.games.rcra.viewer_materials import cached_receipt
    receipt, textures = cached_receipt(source, key, hd, override)
    if receipt is None:
        entry['rcra_translation_error'] = textures
        return
    entry['native_translation'], entry['native_textures'] = receipt, textures
    from nwo.games.rcra.viewer_materials import cached_shell_receipt
    shells = cached_shell_receipt(source, key, hd)   # a fur material's shell layers (nwo.games.rcra.fur)
    if shells is not None:
        if shells[0] is None:
            entry['fur_shell_error'] = shells[1]
        else:
            entry['fur_shell_translation'], entry['fur_shell_textures'] = shells
    if receipt['blend'] != 'opaque':
        from nwo.viewer.rcra_glsl import reads_scene
        entry['forward'] = dict(kind=TRANSLATED_KIND, blend=receipt['blend'], fallback=entry.get('forward'),
                                two_sided=double_sided(source.asset_data(key)),
                                limitation=' '.join(receipt['limitations']),
                                reads_scene=bool(receipt.get('forward')) and reads_scene(receipt['forward']))


def model_texture_list(source, materials):
    """Every texture the model's materials bind, then the textures their graphs reference (via_graph)."""
    from nwo.viewer.textures import _suffix, is_placeholder_texture
    rows = {}
    for material in materials:
        key = _material_key(source, material['path']) if material.get('path') else None
        if key is None:
            continue
        try:
            direct = [path for _slot, path in material_slots(source.asset_data(key))]
            via_graph = []
            for graph in _graphs(source, key):
                graph_key = next((k for k in source.resolve(graph) if source.entries[k]['type'] == 'materialgraph'), None)
                if graph_key is not None:
                    via_graph += [r['path'] for r in source.asset_references(graph_key) if r['path'].endswith('.texture')]
        except (ValueError, KeyError, OSError):
            continue
        name = material.get('name') or material['path'].rsplit('/', 1)[-1].rsplit('.', 1)[0]
        for path, graph_only in [(p, False) for p in direct] + [(p, True) for p in via_graph]:
            if is_placeholder_texture(path):
                continue
            row = rows.setdefault(path, dict(path=path, suffix=_suffix(path), materials=[], via_graph=graph_only))
            row['via_graph'] = row['via_graph'] and graph_only
            if name not in row['materials']:
                row['materials'].append(name)
    return list(rows.values())


def material_rules(source, materials, translations=None):
    """{material path: {'graphs', 'rule_kind', 'rule', 'native_limitations'}}: every material gets the preview, except the
    gbl_arch_glass ones, which get the decoded glass rule (GLASS_RULE_KIND). A path the install does not hold (legacy test
    materials, and some a model names but the game never shipped) says so (MISSING_LIMITATION)."""
    rules = {}
    for material in materials:
        path = material.get('path')
        if not path or path in rules:
            continue
        key = _material_key(source, path)
        graphs = _graphs(source, key) if key is not None else []
        glass = ARCH_GLASS_GRAPH in graphs
        rules[path] = dict(graphs=graphs, rule_kind=GLASS_RULE_KIND if glass else RULE_KIND, rule=None,
                           native_limitations=[GLASS_LIMITATION if glass else MISSING_LIMITATION if _missing(source, path)
                                               else LIMITATION])
    return rules


def effect_preview(source, data, source_path=''):
    """No Rift Apart effect previews are decoded."""
    return None
