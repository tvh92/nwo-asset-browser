"""Several exported .blend scenes layered in one .blend, framed by one camera: the group option of the portable
export, so it works for every game that writes its Blender Scene through ``nwo.export.models`` (the R&C 2016 research
pipeline has its own, ``nwo/pipeline/group_blend.py``).

The first member's finished .blend is the base: its lighting (review lighting or a Rift Apart atmosphere), display,
render settings, camera, clip catalog and Animations panel stay as that export made them. Every other member's
objects are appended into a collection named after it, without its cameras and lights (the scene's lighting is the
base's; every member of one batch was exported with the same options). Identical packed images are shared, not
stored twice. Members stay where their own export put them, so they overlap in one pose, angle and lighting (similar
models, a base and its variant): show one member's collection at a time to render them one by one. The camera keeps
its reference angle and is dollied to fit every member, and the Render Region is refitted around them all
(``scene_defaults``), as a single export does.

Each appended rig keeps the NLA strips its own export laid out, on the same timeline; the Animations panel and the
markers belong to the first member.

Host side: ``build_group_blend`` runs Blender to build a candidate, reopens it twice to check it (this module's
``--validate`` and ``blender_convert.py --validate``) and only then moves it to ``<output>/groups/<name>.blend``.
Blender side::

    blender --background --factory-startup --python blend_group.py -- --job job.json [--validate]
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile

MEMBER_KEY = 'group_member'        # custom property naming the member each object belongs to
MEMBERS_TEXT = 'Group members.json'
GROUP_FOLDER = 'groups'
# Words a model file name carries that say little in a group name: the category prefix (enm_sandshark_ps4) and the
# platform the Rift Apart model was brought over from.
CATEGORY_PREFIXES = frozenset({'enm', 'amb', 'npc', 'ally', 'wpn', 'veh'})
PLATFORM_WORDS = frozenset({'ps4'})
TITLE_LIMIT = 100   # characters of an automatic group name before the rest are counted ("and 3 more")


def member_title(stem):
    """A short readable name for a model file stem: 'sandshark skeleton' for enm_sandshark_ps4_skeleton."""
    words = [w for w in stem.replace('-', '_').split('_') if w]
    if len(words) > 1 and words[0].lower() in CATEGORY_PREFIXES:
        words = words[1:]
    kept = [w for w in words if w.lower() not in PLATFORM_WORDS]
    return ' '.join(kept or words) or stem


def group_title(stems, limit=TITLE_LIMIT):
    """The automatic group name: the members' titles, comma-separated ('sandshark, sandshark skeleton'); past
    ``limit`` characters the rest are counted ('a, b and 5 more')."""
    titles = list(dict.fromkeys(member_title(stem) for stem in stems))
    if not titles:
        return 'group'
    text = titles[0]
    for number, title in enumerate(titles[1:], start=1):
        rest = len(titles) - number
        if len(text) + 2 + len(title) > limit and rest:
            return f'{text} and {rest} more'
        text += ', ' + title
    return text


def group_file_stem(name):
    """``name`` as a Windows file name stem: spaces and commas stay; characters Windows refuses become '_'."""
    import re
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', name).strip(' .')[:120] or 'group'
    if stem.split('.')[0].upper() in {'CON', 'PRN', 'AUX', 'NUL', *(f'COM{i}' for i in range(10)),
                                      *(f'LPT{i}' for i in range(10))}:
        stem = '_' + stem
    return stem


def member_labels(paths):
    """A collection label per member .blend: its file name without .blend, made unique with #2, #3."""
    labels, seen = [], {}
    for path in paths:
        stem = Path(path).name
        stem = stem[:-len('.blend')] if stem.lower().endswith('.blend') else stem
        seen[stem] = seen.get(stem, 0) + 1
        labels.append(stem if seen[stem] == 1 else f'{stem} #{seen[stem]}')
    return labels


def blend_of(result_folder):
    """The .blend an export result (``ModelExporter.export``'s ``folder``) wrote: the folder itself when the .blend was
    the only format, else ``<folder>.blend`` beside the model folder."""
    folder = Path(result_folder)
    return folder if folder.suffix.lower() == '.blend' else folder.parent / f'{folder.name}.blend'


def build_group_blend(blends, name, output_root, blender, log=print, cancelled=lambda: False):
    """Build, check and promote ``<output_root>/groups/<name>.blend`` from the exported ``blends`` (in order); an empty
    ``name`` names it after the members (``group_title``). Returns the final path; raises with Blender's last lines when
    a step fails (the members are left as they are). ``cancelled()`` turning true stops Blender and raises."""
    from nwo.common import promote, run_captured
    blends = [Path(path) for path in blends]
    missing = [str(path) for path in blends if not path.is_file()]
    if missing:
        raise FileNotFoundError('Group members missing: ' + ', '.join(missing))
    if not blends:
        raise ValueError('No exported .blend to group')
    name = (name or '').strip() or group_title(Path(path).stem for path in blends)
    final = Path(output_root) / GROUP_FOLDER / (group_file_stem(name) + '.blend')
    final.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='nwo-group-') as tmp:
        candidate = Path(tmp) / final.name
        job = Path(tmp) / 'group_job.json'
        job.write_text(json.dumps(dict(candidate=str(candidate), members=[
            dict(name=label, blend=str(path)) for label, path in zip(member_labels(blends), blends)])), encoding='utf-8')
        env = os.environ.copy()
        env['BLENDER_USER_RESOURCES'] = str(Path(tmp) / 'user')
        root = str(Path(__file__).resolve().parents[2])
        env['PYTHONPATH'] = root + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
        base = [str(blender), '--background', '--factory-startup', '--python-exit-code', '1', '--python']
        convert = str(Path(__file__).with_name('blender_convert.py'))
        steps = [('build', base + [__file__, '--', '--job', str(job)]),
                 ('group check', base + [__file__, '--', '--job', str(job), '--validate']),
                 ('scene check', base + [convert, '--', '--validate', str(candidate)])]
        log(f'  Group: {len(blends)} model(s) into {final.name}')
        for step, command in steps:
            code, text = run_captured(command, env, cancelled)
            if cancelled():
                raise RuntimeError('cancelled')
            lines = text.splitlines()
            for line in lines:
                if line.startswith(('GROUP', 'VALIDATED', 'PROBLEM')):
                    log('  ' + line)
            if code:
                raise RuntimeError(f'Group .blend {step} failed:\n' + '\n'.join(lines[-15:]))
        promote(candidate, final, force=True)
    return final


# -- Blender side

def _packed_key(image):
    import hashlib
    packed = image.packed_file
    return hashlib.sha256(packed.data).hexdigest() if packed is not None and packed.size else None


def _append_member(scene, member):
    """Append one member's objects (not its cameras or lights) into a new collection named after it; returns them."""
    import bpy  # type: ignore
    scenes, images, groups = set(bpy.data.scenes), set(bpy.data.images), set(bpy.data.node_groups)
    with bpy.data.libraries.load(member['blend'], link=False) as (source, target):
        target.objects = list(source.objects)
    collection = bpy.data.collections.new(member['name'])
    scene.collection.children.link(collection)
    kept = []
    for obj in target.objects:
        if obj is None:
            continue
        if obj.type in ('CAMERA', 'LIGHT'):
            bpy.data.objects.remove(obj, do_unlink=True)
            continue
        obj[MEMBER_KEY] = member['name']
        collection.objects.link(obj)
        kept.append(obj)
    for obj in kept:   # rigs start hidden, as in each export (hide_set is per view layer, so it is not appended)
        if obj.type == 'ARMATURE':
            obj.hide_set(True)
            obj.hide_render = True
    # A scene an appended datablock referred to (a driver, say) is the member's own: point it at this one.
    for extra in set(bpy.data.scenes) - scenes:
        extra.user_remap(scene)
        bpy.data.scenes.remove(extra)
    # A shared node group stamped with its version (the translated materials' BRDF and helper groups) comes in again as
    # "<name>.001": the same version is the same group, so the members share the first, which keeps the name checks find.
    for group in set(bpy.data.node_groups) - groups:
        name, dot, number = group.name.rpartition('.')
        original = bpy.data.node_groups.get(name) if dot and number.isdigit() else None
        if (original is not None and original in groups and 'rc_version' in group
                and original.get('rc_version') == group['rc_version']):
            group.user_remap(original)
            bpy.data.node_groups.remove(group)
    # The same packed image twice (base and variant share most textures) is stored once.
    known = {}
    for image in images:
        key = _packed_key(image)
        if key:
            known.setdefault(key, image)
    for image in set(bpy.data.images) - images:
        key = _packed_key(image)
        if key and key in known:
            image.user_remap(known[key])
            bpy.data.images.remove(image)
        elif key:
            known[key] = image
    return kept


def assemble(job):
    import bpy  # type: ignore
    import numpy as np  # type: ignore
    from nwo.export.rcra_blender import raise_transparent_bounces
    from nwo.pipeline import scene_defaults
    members = job['members']
    bpy.ops.wm.open_mainfile(filepath=members[0]['blend'])
    scene = bpy.context.scene
    camera = scene.camera
    if camera is None or camera.type != 'CAMERA':
        raise RuntimeError('The first member has no scene camera; export it as a Blender Scene')
    first = [obj for obj in scene.objects if obj.type not in ('CAMERA', 'LIGHT')]
    for obj in first:
        obj[MEMBER_KEY] = members[0]['name']
    groups = [first]
    for member in members[1:]:
        groups.append(_append_member(scene, member))
        print('GROUP member', member['name'], len(groups[-1]), 'objects', flush=True)
    empty = [m['name'] for m, objects in zip(members, groups)
             if not any(obj.type == 'MESH' and not obj.hide_render for obj in objects)]
    if empty:
        raise RuntimeError('No visible mesh in ' + ', '.join(empty))
    from nwo.export.rcra_own_ambient import bind_world
    bind_world(scene)   # the members' own-light groups as one, on this scene's world
    raise_transparent_bounces(scene, bpy.data.materials)   # a member behind the first may have fur or effects
    # Members stay where their exports put them (layered). The one camera, at the reference angle, is dollied to fit
    # every member; then the Render Region around them all.
    points = scene_defaults.visible_mesh_points(scene)
    lo, hi = points.min(axis=0), points.max(axis=0)
    radius = max(float(np.linalg.norm(hi - lo)) / 2, 0.05)
    camera.data.clip_start, camera.data.clip_end = max(0.0001, radius / 10000), radius * 100
    zoom = scene_defaults.frame_camera_zoom(scene, points)
    region = scene_defaults.fit_render_region(scene)
    region['render_size'] = scene_defaults.fit_render_size(scene)
    text = bpy.data.texts.get(MEMBERS_TEXT) or bpy.data.texts.new(MEMBERS_TEXT)
    text.clear()
    text.write(json.dumps(dict(members=[dict(name=m['name'], source=Path(m['blend']).name) for m in members],
                               layout='layered: each member where its own export placed it',
                               camera=zoom, render_region=region), indent=1, default=str))
    bpy.data.orphans_purge(do_local_ids=True, do_linked_ids=False, do_recursive=True)
    bpy.ops.wm.save_as_mainfile(filepath=job['candidate'], compress=True, relative_remap=False)
    print('GROUP built', job['candidate'], len(members), 'members', flush=True)


def validate(job):
    import bpy  # type: ignore
    bpy.ops.wm.open_mainfile(filepath=job['candidate'])
    scene = bpy.context.scene
    problems = []
    if scene.camera is None or scene.camera.type != 'CAMERA':
        problems.append('camera')
    if len([o for o in scene.objects if o.type == 'CAMERA']) != 1:
        problems.append('camera count')
    for member in job['members']:
        if not any(o.type == 'MESH' and o.get(MEMBER_KEY) == member['name'] for o in scene.objects):
            problems.append('member missing: ' + member['name'])
    problems.extend('unpacked image: ' + image.name for image in bpy.data.images
                    if image.source == 'FILE' and not image.packed_file)
    if MEMBERS_TEXT not in bpy.data.texts:
        problems.append('member record')
    for problem in problems:
        print('PROBLEM', problem, flush=True)
    if problems:
        sys.exit(1)
    print('GROUP validation passed:', len(job['members']), 'members', flush=True)


def main():
    import argparse
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', required=True)
    parser.add_argument('--validate', action='store_true')
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else [])
    job = json.loads(Path(args.job).read_text(encoding='utf-8'))
    (validate if args.validate else assemble)(job)


if __name__ == '__main__':
    main()
