"""Text and choices the browser derives from a decoded model or a saved result: the Details tab, the shading rule of each
material, the Look box. No Tk."""
from __future__ import annotations
from dataclasses import asdict


def look_label(look, index=0):
    """'index: name' of a look row, or the index alone when the model does not name it; a variant the game makes of
    several looks says so."""
    index = look.get('index', index)
    return (f"{index}: {look['name']}" if look.get('name') else str(index)) + (' (variant)' if look.get('members') else '')


def look_choices(looks):
    """The Look box's entries: the default look, the game's variants, then the single looks."""
    return [look_label(look) for look in sorted(looks, key=lambda look: (look['index'] != 0, not look.get('members')))]


def variant_lines(looks):
    """Details lines of the variants the game names: the looks each one shows, or the look it is the same as."""
    name = lambda look: look.get('name') or f"look {look['index']}"   # noqa: E731
    rows = [f"  {name(look)} (look {look['index']}): " + ', '.join(name(looks[i]) for i in look['members'])
            for look in looks if look.get('members')]
    rows += [f"  {', '.join(look['variant_names'])}: same as {name(look)} (look {look['index']})"
             for look in looks if look.get('variant_names')]
    return ['Variants the game names, and the looks each one shows:', *rows] if rows else []


def source_details(payload, used_by='', native_translation=True):
    """Details tab text for one decoded source model, read from the game files only."""
    lines = [payload['source_path'], f"Asset ID: {payload['model_id']}"]
    if used_by:
        lines.append(f'Used by: {used_by}')
    joints = payload.get('joint_count') or 0
    lines.append(f"Geometry: skinned, {joints} joints" if joints else 'Geometry: static (no skeleton)')
    looks = payload.get('looks') or []
    look = payload.get('look', 0)
    shown = look_label(looks[look], look) if isinstance(look, int) and 0 <= look < len(looks) else look
    lines.append(f"Meshes: {payload.get('mesh_record_count', '?')} in the file · "
                 f"{sum(not r.get('members') for r in looks)} looks · "
                 f"showing look {shown}, {payload.get('lod', 'Highest')} LOD: "
                 f"{len(payload.get('selected_mesh_indices') or [])} meshes, "
                 f"{len(payload['vertices']):,} vertices, {len(payload['triangles']):,} triangles")
    lines += variant_lines(looks)
    setup = payload.get('setup')
    if setup:
        if setup.paint is not None:
            lines.append(f'Paint: {setup.paint} (chosen under Materials)')
        if setup.assembly is not None:
            lines.append(f'Assembled as a level places it: {setup.assembly.text()}')
        lines += [f'Attached: {prop.text()}' for prop in setup.props]
        lines += [f'  {note}' for note in payload.get('setup_notes') or []]
    locators = payload.get('locators') or []
    if locators:
        named = [m['name'] + (f" (on {m.get('joint_name') or 'joint %d' % m['joint']})" if m.get('joint') is not None else '')
                 for m in locators]
        lines.append(f"Locators ({len(locators)}): " + ', '.join(named[:12]) + (', …' if len(named) > 12 else ''))
    unread = payload.get('unread_sections') or {}
    if unread:
        lines.append(f'Sections not read ({len(unread)}): ' + '; '.join(f'{tag} {note}' for tag, note in unread.items()))
    materials = payload.get('materials') or []
    lines.append(f'Materials ({len(materials)}), with the viewer shading rule each one gets:')
    for i, m in enumerate(materials):
        lines.append(f"  {m.get('index', i)}: {m.get('name') or '(unnamed)'}" + (f" — {m['path']}" if m.get('path') else ' — no material file'))
        if m.get('rule_kind'):
            shown = m
            if not native_translation and m.get('rule_kind') == 'native translation':
                from nwo.formats.links import rule_coverage
                kind, rule = rule_coverage(m.get('graphs') or [])
                shown = dict(m, rule_kind=kind, rule=rule)
            lines.append('      ' + rule_text(shown))
            for limitation in m.get('native_limitations', ()):
                lines.append('        ' + limitation)
        entry = (payload.get('textures') or {}).get(m.get('index', i), {})
        forward = entry.get('forward') or {}
        sampling = forward.get('sampling') or {}
        liquid = entry.get('lava_surface') or entry.get('liquid_flow') or sampling
        notes = list(liquid.get('limitations') or ())
        if sampling:
            notes.insert(0, sampling['time_substitution'])
            if not forward.get('surface'):
                notes.append('Water normal combination, body colour, opacity, F0 and gloss use inferred presentation values.')
        elif forward.get('kind') == 'water':
            notes.append('Water family fallback: frozen-time mapping, normal combination and shading are inferred presentation choices.')
        for note in dict.fromkeys(notes):
            lines.append('        Preview limitation: ' + note)
    textures = payload.get('texture_list') or []
    graph = sum(1 for t in textures if t.get('via_graph'))
    lines.append(f"Textures: {len(textures)}" + (f" ({graph} graph defaults)" if graph else '') + ' — listed in the Textures tab')
    clips, animsets = payload.get('clips') or [], payload.get('animsets') or []
    if clips:
        lines.append(f"Animations: {len(clips)} clips from {len(animsets)} animation set{'s' if len(animsets) != 1 else ''}:")
        lines += [f'  {a}' for a in animsets]
    else:
        lines.append('Animations: ' + (payload.get('animation_note') or ('none; static model' if not joints else 'none found')))
    lines.append(f"Packed source SHA-256: {payload.get('source_packed_sha256', '?')} ({payload.get('codec', '?')})")
    return '\n'.join(lines)


def rule_text(material):
    """'shading: exact rule (graph x)' and similar for a payload material with rule_kind."""
    stem = lambda path: path.rsplit('/', 1)[-1].rsplit('.', 1)[0]
    graphs = ', '.join(stem(g) for g in material.get('graphs') or []) or 'none'
    kind = material['rule_kind']
    if kind == 'native translation':
        return f"shading: native translation — bounded deferred surface of graph {graphs}; game equivalence false"
    if kind == 'exact rule':
        return f'shading: exact rule — decoded writer of graph {graphs}'
    if kind == 'family fallback':
        return f"shading: family fallback ({material['rule'].rstrip('/')}*) — graph {graphs} has no rule of its own"
    if kind == 'rift apart preview':
        return f'shading: Rift Apart preview — base colour and normal from the material slots; graph {graphs} not decoded'
    if kind == 'rift apart glass':
        return f'shading: Rift Apart glass — decoded forward rule of graph {graphs}; light list, probes, fog and exposure are viewer stand-ins'
    if kind == 'ps3 program':
        return ("shading: PS3 program — the game's own fragment program, translated; the albedo and normal preview while "
                'Native translation is off')
    if kind == 'ps3 preview':
        return 'shading: PS3 preview — albedo and normal map'
    if kind == 'generic reading':
        return f'shading: generic reading (coloured F0 + gloss alpha) — graph {graphs} has no decoded rule'
    return 'shading: generic reading — the material names no material graph'


def lod_choices_differ(looks, mesh_count, look=0):
    """Whether Highest, Lowest and All select different meshes for ``look`` (else the LOD choice does nothing)."""
    from nwo.formats.native_model import _selected_meshes
    try:
        return len({tuple(_selected_meshes(looks, mesh_count, mode, look)) for mode in ('Highest', 'Lowest', 'All')}) > 1
    except ValueError:
        return False


def material_toggles(textures):
    """(native translation applies, experimental preview applies) for a payload's per-slot material entries."""
    entries = list((textures or {}).values())
    return (any(e.get('native_translation') for e in entries), any(e.get('experimental_preview') for e in entries))


def normalize_details(details):
    d=asdict(details)
    blend=d.get('blend') or {}
    d.update(blend_path=blend.get('path'),blend_sha256=blend.get('declared_sha256'),blend_hash_status='hash_verified' if blend.get('hash_status')=='match' else blend.get('hash_status','missing'))
    status=d.get('status','UNKNOWN')
    support=('unsupported' if status=='UNSUPPORTED' else 'failed' if status=='FAILED' else
             'limited' if 'LIMITATION' in status or status=='ARMATURE_ANIMATIONS_ONLY' else
             'supported' if status.startswith('COMPLETE_') else 'unknown')
    validation=d.get('validation') or {}
    d['integrity_verified']=d['blend_hash_status']=='hash_verified' and validation.get('hash_status')=='match'
    d['support_status']=support
    d.setdefault('animation_status','available' if d.get('supported_clips') else 'none' if support!='unknown' else 'unknown')
    summaries=list(d.get('summary') or [])
    summaries.insert(0,'Build: '+status.replace('_',' ').lower())
    summaries.append('Master integrity: '+d['blend_hash_status'].replace('_',' '))
    summaries.append(f"Source clips: {len(d.get('supported_clips',[]))} supported, {len(d.get('unsupported_clips',[]))} unsupported, {len(d.get('unknown_clips',[]))} unknown")
    summaries.append('Backend reuse rechecks source and implementation fingerprints. Browsing does not certify reuse.')
    summaries.append('COMPLETE describes delivery coverage. Visual review and game equivalence are separate.')
    d['summary']=summaries
    return d
