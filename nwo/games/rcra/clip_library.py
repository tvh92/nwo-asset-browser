"""Rift Apart clip library for the 3D preview and the portable export (the ``Game.animation_library`` hook).

``RcraAnimationLibrary`` is ``viewer.animation.AnimationLibrary`` with Rift Apart sources: the same rows,
inverse binds, inheritance rule, classification, additive preview and skin matrices, but each clip is its
own ``.animclip`` asset decoded by ``rcra.animation.decode_clip``. Clips are found through the dag, never
by joint coverage alone:

* **Animsets** the model's actors use: an actor or config that depends on the model, and the configs it
  depends on, name the animsets; each animset depends on its clips.
* **Same-folder animsets**: the animsets in the model's own folder, or whose first clip is in it or in its
  ``animations``/``animation`` subfolder, whose first clip drives the model's skeleton (most of its joints,
  by joint hash). Outfit models such as ``hero_ratchet_pirate.model`` are assembled at runtime and no actor
  names them; their character folder holds the animset. Zone-placed crowd sets (the thug's cheering) and
  gallery sets keep their clips beside the model. A set that only repeats clip assets already offered is
  left out.
* **Cutscene shots** (``with_cinematic``): clips under ``cinematics/`` whose name ends in
  ``_shot<N>_<performer>`` where the performer is the model's file stem or one of its folder names holding
  an underscore (optionally followed by ``_master<N>`` or a copy number), as for R&C 2016. The clip's
  ``.cinematic2`` (the asset that depends on it) is its source.
* **Linked cinematic clips** (also ``with_cinematic``; ``linked_clips``): clips not offered otherwise that a
  ``.cinematic2`` (vignettes included) plays on a track whose actor names this model and no other, and that drive
  its skeleton. Their labels always carry the ``.cinematic2`` name.
* **Face performances** (``with_performances``): the voice-line lip sync of the speaker whose face pose clip
  the model plays (``performance_sources``), blended from that pose clip (``rcra.animation.performance_frames``).

``layer_partners`` names the absolute clips an additive clip plays over and ``layer_weight`` the weight: a pair
node of an offered animset's animation graph (``rcra.animation.driver_graph``) adds the layer under its child 1
over the absolute clips under its child 0.

Each found clip is classified by its built-header additive flag (``clip_kind``): a flagged clip is a layer, and an
unflagged one absolute when its first frame drives this model's joints. One that does not drive the skeleton is listed
as unplayable. ``root_displacement`` gives a clip's root motion since its first frame, which ``clip_frames``
applies on request.
"""
from __future__ import annotations

import copy
import re
import struct
import tempfile
from pathlib import Path

import numpy as np

from nwo.common import sha
from nwo.formats.animation_transforms import sample_transforms
from nwo.games.rcra.animation import (NODE_CLIP, NODE_PAIR, PAIR_WEIGHT, cinematic_bindings, clip_dat1,
                                         clip_joints, clip_references, decode_clip, driver_graph, graph_reach,
                                         header, motion, performance_clip, performance_frames, pose_table)
from nwo.games.rcra.morph import clip_weights, shape_hashes
from nwo.games.rcra.toc import path_crc64_many, sections as dat1_sections
from nwo.viewer.animation import AnimationLibrary, _quat_mul, _quat_rotate, on_rest

CUTSCENE_SOURCE = 'cinematic2'
PERFORMANCE = 'performance'   # a face performance clip's source
FACE_KIND = 'face performance'
PERFORMER = re.compile(r'_shot\d+[a-z]?_(.+)$')
COPY_SUFFIX = re.compile(r'(_master\d*|\d+)$')
# A same-folder animset is kept when its first clip names at least this share of the model's joints.
FOLDER_FIT = 0.5
# Where an animset's clips may live for it to count as the model folder's own ('' is the folder itself).
CLIP_FOLDERS = ('', 'animations/', 'animation/')
# A linked cinematic clip drives a model's skeleton when the joints they share are at least this share of the smaller
# of the two: cinematic rigs carry joints the model lacks, and props or partial clips drive few of the model's.
LINK_FIT = 0.5
FOLLOW = ('actor', 'config')
LAYER = 'relative/additive-style layer'   # AnimationLibrary kinds (nwo.formats.clips.classify)
ABSOLUTE = ('absolute skeletal', 'partial absolute skeletal')


def _kind(path):
    name = path.rsplit('/', 1)[-1]
    return name.rsplit('.', 1)[-1] if '.' in name else ''


class _DagIndex:
    """Reverse dag dependencies and the cutscene performer index of one RcraSource, built once."""

    def __init__(self, source):
        dag = source.dag
        self.paths = [p.replace('\\', '/').lower() for p in dag.paths]
        self.by_path = {p: i for i, p in enumerate(self.paths)}
        users = {}
        starts, deps = dag.dep_starts, dag.deps
        stops = np.nonzero(deps == -1)[0]
        for index, start in enumerate(starts.tolist()):
            if start < 0:
                continue
            end = int(stops[np.searchsorted(stops, start)]) if len(stops) else len(deps)
            for target in deps[start:end].tolist():
                users.setdefault(int(target), []).append(index)
        self.users = users
        self.dag = dag
        self.performers = {}
        for index, path in enumerate(self.paths):
            if path.startswith('cinematics/') and path.endswith('.animclip'):
                found = PERFORMER.search(path.rsplit('/', 1)[-1][:-len('.animclip')])
                if found:   # listed as written and without a _master<N> or copy-number suffix
                    for name in {found.group(1), COPY_SUFFIX.sub('', found.group(1))}:
                        self.performers.setdefault(name, []).append(index)
        self.animsets = [i for i, p in enumerate(self.paths) if p.endswith('.animset')]
        self.performance_sets = [i for i, p in enumerate(self.paths) if p.endswith('.performanceset')]
        self.performances = {}   # folder -> performance clip indices
        for i, p in enumerate(self.paths):
            if p.endswith('.performanceclip'):
                self.performances.setdefault(_folder(p), []).append(i)

    def deps(self, index):
        return self.dag.dependencies(index)


def dag_index(source):
    index = getattr(source, '_rcra_clip_index', None)
    if index is None:
        index = source._rcra_clip_index = _DagIndex(source)
    return index


def _key(source, path):
    keys = source.resolve(path)
    return keys[0] if len(keys) == 1 else None


def model_animsets(source, model_path):
    """Animsets the model's actors and configs name, in dag order (paths with '/')."""
    index = dag_index(source)
    model = index.by_path.get(model_path.replace('\\', '/').lower())
    if model is None:
        return []
    queue = [u for u in index.users.get(model, []) if _kind(index.paths[u]) in FOLLOW]
    seen, found = set(), []
    while queue:
        node = queue.pop(0)
        if node in seen:
            continue
        seen.add(node)
        for dep in index.deps(node):
            kind = _kind(index.paths[dep])
            if kind == 'animset':
                found.append(index.paths[dep])
            elif kind == 'config':
                queue.append(dep)
    return list(dict.fromkeys(found))


def animset_clips(source, animset):
    """Clip paths an animset depends on, in its dependency order."""
    index = dag_index(source)
    node = index.by_path.get(animset)
    if node is None:
        return []
    return [index.paths[d] for d in index.deps(node) if index.paths[d].endswith('.animclip')]


def _folder(path):
    return path.rsplit('/', 1)[0] + '/'


def folder_animsets(source, model_path, joint_hashes, exclude=()):
    """Animsets of the model's folder whose first clip names at least FOLDER_FIT of the model's joints.

    An animset belongs to the folder when it is in it, or when its first clip is in the folder or in the
    folder's ``animations``/``animation`` subfolder (zone-placed crowd sets such as the thug's cheering, and
    sets kept in a folder of their own such as ``enm_pool_shark_underwater``)."""
    index = dag_index(source)
    folder = _folder(model_path.replace('\\', '/').lower())
    homes = {folder + sub for sub in CLIP_FOLDERS}
    found = []
    for node in index.animsets:
        path = index.paths[node]
        if path in exclude:
            continue
        clips = animset_clips(source, path)
        if _folder(path) != folder and not (clips and _folder(clips[0]) in homes):
            continue
        for clip in clips:
            key = _key(source, clip)
            if key is None:
                continue
            try:
                decoded = decode_clip(source.bytes(key)[0], first_frames=1)
            except ValueError:
                continue
            clip_hashes = {int(j['hash'], 16) for j in decoded['joints']}
            if joint_hashes and len(clip_hashes & joint_hashes) >= FOLDER_FIT * len(joint_hashes):
                found.append(path)
            break
    return found


def cutscene_clips(source, model_path):
    """[(cinematic2 path, clip path)] of the model's performances (see the module notes)."""
    index = dag_index(source)
    parts = model_path.replace('\\', '/').lower().split('/')
    names = {Path(parts[-1]).stem} | {p for p in parts[:-1] if '_' in p}
    found = []
    for node in sorted({n for name in names for n in index.performers.get(name, [])}):
        owners = [index.paths[u] for u in index.users.get(node, []) if index.paths[u].endswith('.cinematic2')]
        owner = owners[0] if owners else index.paths[node].rsplit('/', 1)[0] + '.cinematic2'
        found.append((owner, index.paths[node]))
    return sorted(set(found))


def linked_clips(source, model_path, joint_hashes, skip=()):
    """[(cinematic2 path, clip path)] of the clips a cinematic2 plays on this model, ``skip`` left out.

    The dag names the actors that depend on the model and the cinematics that depend on those actors; the
    cinematic's tracks name the actor each clip plays on (``rcra.animation.cinematic_bindings``). A clip is left
    out when those actors name another model too (ambiguous: an actor of several models, or one clip on actors
    of different models), when it is not skeletal, or when it does not drive the skeleton (LINK_FIT). A
    clip several cinematics play is listed under the first by path. ``skip``: clip paths already offered
    (``with_cinematic``: the animsets' and the cutscene shots), which are not read."""
    index = dag_index(source)
    model = index.by_path.get(model_path.replace('\\', '/').lower())
    if model is None or not joint_hashes:
        return []
    actors = [u for u in index.users.get(model, []) if _kind(index.paths[u]) == 'actor']
    cinematics = {u for a in actors for u in index.users.get(a, []) if _kind(index.paths[u]) == 'cinematic2'}
    found, seen = [], set()
    for node in sorted(cinematics, key=index.paths.__getitem__):
        key = _key(source, index.paths[node])
        if key is None:
            continue
        deps = {int(index.dag.ids[d]): int(d) for d in index.deps(node) if _kind(index.paths[d]) in ('actor', 'animclip')}
        ids = {i for i, d in deps.items() if _kind(index.paths[d]) == 'actor'}
        try:
            bindings = cinematic_bindings(source.bytes(key)[0], ids)
        except (ValueError, struct.error):
            continue
        for asset, bound in bindings.items():
            clip = deps.get(asset)
            if clip is None or clip in seen or index.paths[clip] in skip:
                continue
            models = {int(m) for a in bound for m in index.deps(deps[a]) if _kind(index.paths[m]) == 'model'}
            if models != {model}:
                continue
            clip_key = _key(source, index.paths[clip])
            if clip_key is None:
                continue
            try:
                drives = clip_joints(source.bytes(clip_key)[0])
            except ValueError:
                continue
            if drives and len(drives & joint_hashes) >= LINK_FIT * min(len(drives), len(joint_hashes)):
                seen.add(clip)
                found.append((index.paths[node], index.paths[clip]))
    return found


def performance_sources(source, model_path, offered, joint_hashes):
    """[(pose clip path, [(owner animset, performance clip path)])] of the model's face performances.

    A performance set (``localization/<speaker>/<speaker>.performanceset``) depends on its speaker's face pose
    clip (the dependency with a phoneme table) and plays the speaker's ``.performanceclip`` assets, which sit in
    the set's folder and belong to its ``<speaker>_<group>.animset`` files. A set is the model's when that pose
    clip lies in the model's folder (or its animation subfolder) or, only when no such pose clip exists, is one
    of the model's offered clips (``offered``); either way the model must have at least FOLDER_FIT of the
    joints it drives (crowd rigs lack a few accessory joints, which are then not posed). Heroes share animsets
    (Rivet's actor offers Ratchet's clips), so the folder comes first."""
    index = dag_index(source)
    folder = _folder(model_path.replace('\\', '/').lower())
    homes = {folder + sub for sub in CLIP_FOLDERS}
    poses, found = {}, {}
    for node in index.performance_sets:
        for dep in index.deps(node):
            pose = index.paths[dep]
            if not pose.endswith('.animclip') or not (pose in offered or _folder(pose) in homes):
                continue
            if pose not in poses:
                key = _key(source, pose)
                poses[pose] = False
                if key is not None:
                    try:
                        data = source.bytes(key)[0]
                        drives = {int(j['hash'], 16) for j in decode_clip(data, first_frames=1)['joints']}
                        poses[pose] = (pose_table(data) is not None and bool(drives)
                                       and len(drives & joint_hashes) >= FOLDER_FIT * len(drives))
                    except ValueError:
                        pass
            if poses[pose]:
                clips = found.setdefault(pose, [])
                for clip in index.performances.get(_folder(index.paths[node]), []):
                    owners = [index.paths[u] for u in index.users.get(clip, []) if index.paths[u].endswith('.animset')]
                    clips.append((owners[0] if owners else index.paths[node], index.paths[clip]))
                break
    own = {pose for pose in found if _folder(pose) in homes}
    return [(pose, sorted(set(clips))) for pose, clips in found.items() if pose in own or not own]


class RcraAnimationLibrary(AnimationLibrary):
    """``AnimationLibrary`` over a Rift Apart model and its ``.animclip`` assets."""

    def __init__(self, source, model_bytes, model_path, clips=True):
        from nwo.formats.skeleton import inheritance_rule, inspect_model, rest_inheritance_rule
        self.source, self.model_path = source, model_path
        self.rows, self.inverse, self.clips, self.animset_data = [], [], [], {}
        self._kinds, self.retarget, self._cutscenes, self._last = {}, {}, None, (None, None)
        self._performances = None
        self._linked = None   # linked_clips, found on the first with_cinematic
        self._partners = None   # {layer clip path: [(base clip path, weight)]} from the animation graphs (layer_partners)
        self.inheritance = self.rest_inheritance = 'full'
        self.names = {}
        with tempfile.TemporaryDirectory(prefix='rcra-anim-') as tmp:
            model_file = Path(tmp) / 'selected.model'
            model_file.write_bytes(bytes(model_bytes)[36:])   # the DAT1 after the toc header
            inspected = inspect_model(model_file)
        self.rows = inspected['skeleton']
        self.inverse = [np.array(m) for m in inspected['inverse_bind_matrices']]
        self.inheritance = inheritance_rule(inspected['profile'])
        self.rest_inheritance = rest_inheritance_rule(inspected['profile'])
        self.names = {int(r['hash'], 16): r['name'] for r in self.rows}
        dat1 = bytes(model_bytes)[36:]
        try:   # the model's blend shapes, in its order: a clip's morph channels name them (rcra.morph)
            self.shape_hashes = shape_hashes(dat1, dat1_sections(dat1))
        except (ValueError, struct.error):
            self.shape_hashes = []
        if not clips or not self.rows or len(self.inverse) != len(self.rows):
            return
        animsets = model_animsets(source, model_path)
        offered = {clip for animset in animsets for clip in animset_clips(source, animset)}
        for animset in folder_animsets(source, model_path, set(self.names), exclude=animsets):
            clips = set(animset_clips(source, animset))
            if clips - offered:   # a same-folder set that only repeats clip assets already offered is left out
                animsets.append(animset)
                offered |= clips
        for animset in animsets:
            for clip in animset_clips(source, animset):
                self._add(animset, clip, 'animset')

    def _add(self, owner, clip_path, kind, **extra):
        key = _key(self.source, clip_path)
        if key is None:
            return
        entry = dict(animset=owner, offset=0, size=None, key=key, path=clip_path, name=Path(clip_path).stem,
                     seconds=None, source=kind, **extra)
        try:
            facts = header(self._bytes(entry))
        except ValueError:
            facts = {}
        entry.update(name=facts.get('name') or entry['name'], seconds=facts.get('duration_seconds'),
                     hash=int(facts['name_hash'], 16) if facts.get('name_hash') else None,
                     additive=bool(facts.get('additive_flag')))
        self.animset_data.setdefault(owner, None)
        self.clips.append(entry)

    def _bytes(self, clip):
        key, data = self._last
        if key != clip['key']:
            data = self.source.bytes(clip['key'])[0]
            self._last = (clip['key'], data)
        return data

    def _clip_digest(self, clip):
        return sha(self._bytes(clip))

    def _decode_clip(self, clip, first_frames=None):
        return decode_clip(self._bytes(clip), self.names, first_frames=first_frames, label=clip['name'])

    def clip_kind(self, clip, frames):
        """``AnimationLibrary.clip_kind`` with the clip's additive flag (built-header bit 0x40), which the game reads,
        in place of the first-frame translation heuristic: a flagged clip is a layer. An unflagged clip that the heuristic
        calls a layer or gives no verdict on (no child joint with a rest length, or a ratio between the thresholds) is
        absolute when every joint it drives is this model's; one that drives other joints too belongs to another rig
        and keeps the heuristic's kind. A clip that drives none of the model's joints stays unrelated."""
        kind, evidence = super().clip_kind(clip, frames)
        if kind == 'unrelated' or clip.get('source') == PERFORMANCE:
            return kind, evidence
        basis = 'Built-header additive flag (0x40), as the game reads it; the translation ratio is recorded, not used'
        if clip.get('additive'):
            return LAYER, dict(evidence, classification_basis=basis, classification_ambiguous=False, reason=None)
        if kind in ABSOLUTE:
            return kind, evidence
        rows = {r['hash'] for r in self.rows}
        driven = [r['hash'] for r in frames[0]] if frames else []
        if driven and all(h in rows for h in driven):
            matched = sum(h in rows for h in driven)
            kind = 'absolute skeletal' if matched == len(self.rows) else 'partial absolute skeletal'
            return kind, dict(evidence, classification_basis=basis, classification_ambiguous=False, reason=None)
        return kind, evidence

    def with_performances(self):
        """Copy that also offers the model's face performances (``performance_sources``): one clip per voice line,
        listed under the speaker's ``<speaker>_<group>`` animsets. They play on the rest pose (``clip_frames``)."""
        other = copy.copy(self)
        other.clips, other.animset_data = list(self.clips), dict(self.animset_data)
        if self._performances is None and self.rows:
            offered = {c['path'] for c in self.clips if c.get('source') == 'animset'}
            self._performances = performance_sources(self.source, self.model_path, offered, set(self.names))
        for pose, clips in self._performances or ():
            for owner, clip in clips:
                other._add(owner, clip, PERFORMANCE, pose=pose)
        other._register_owners()
        return other

    def _register_owners(self):
        """Order ``animset_data`` (the assets the clips come from) after linked clips were added.

        With one other owner, an animset, the linked cinematics stay unlisted: ``labels`` leaves that animset's
        clips without a prefix, and the browser takes unprefixed labels among several assets for cutscene shots."""
        linked = [c['animset'] for c in self.clips if c.get('linked')]
        if not linked:
            return
        owners = dict.fromkeys(c['animset'] for c in self.clips if not c.get('linked'))
        if len(owners) != 1 or not next(iter(owners)).endswith('.animset'):
            owners.update(dict.fromkeys(linked))
        self.animset_data = dict.fromkeys(owners)

    def labels(self):
        """``AnimationLibrary.labels`` for the other clips, as without linked clips; a linked clip is
        ``<cinematic2 name>: <clip name>``, numbered where that label is taken."""
        linked = [c for c in self.clips if c.get('linked')]
        if not linked:
            return super().labels()
        other = copy.copy(self)
        other.clips = [c for c in self.clips if not c.get('linked')]
        other.animset_data = dict.fromkeys(c['animset'] for c in other.clips)
        plain = AnimationLibrary.labels(other)
        taken, rest, labels = set(plain), iter(plain), []
        for clip in self.clips:
            if not clip.get('linked'):
                labels.append(next(rest))
                continue
            label = first = f"{Path(clip['animset']).stem}: {clip['name']}"
            number = 1
            while label in taken:
                number += 1
                label = f'{first} ({number})'
            taken.add(label)
            labels.append(label)
        return labels

    def clip_notes(self):
        """``AnimationLibrary.clip_notes``; a face performance plays on its own (None) and is not decoded here."""
        clips = self.clips
        try:
            self.clips = [c for c in clips if c.get('source') != PERFORMANCE]
            notes = iter(super().clip_notes())
        finally:
            self.clips = clips
        return [None if c.get('source') == PERFORMANCE else next(notes) for c in clips]

    def morph_weights(self, index, count):
        """Blend-shape weights of clip ``index`` for its ``count`` frames: (count, shapes) in the model's shape order
        (``rcra.morph.clip_weights``), or None when the model has no shapes or the clip names none of them. A face
        performance blends its pose clip's frames by the performance's weights, as its joints do."""
        if not self.shape_hashes or count < 1:
            return None
        entry = self.clips[index]
        if entry.get('source') == PERFORMANCE:
            key = _key(self.source, entry['pose'])
            if key is None:
                return None
            pose = self.source.bytes(key)[0]
            poses = self._channel_weights(pose)
            if poses is None:
                return None
            performance = performance_clip(self._bytes(entry))
            table = np.asarray(pose_table(pose), np.intp)
            weight = performance['weight'][:count]
            weight = weight / np.maximum(1.0, weight.sum(1, keepdims=True))
            frame_of = np.minimum(table[np.minimum(performance['index'][:count], len(table) - 1)], len(poses) - 1)
            return np.einsum('fs,fsk->fk', weight, poses[frame_of]).astype(np.float32)
        weights = self._channel_weights(self._bytes(entry))
        if weights is None:
            return None
        if len(weights) < count:   # a frame past the clip's morph frames keeps the last
            weights = np.concatenate([weights, np.repeat(weights[-1:], count - len(weights), 0)])
        return weights[:count]

    def _channel_weights(self, data):
        """(frames, shapes) weights of a clip asset's morph channels that name this model's shapes, or None."""
        dat1, table = clip_dat1(data)
        try:
            found = clip_weights(dat1, table, header(data)['original_frame_count'])
        except (ValueError, struct.error):
            return None
        if found is None:
            return None
        order = {h: i for i, h in enumerate(self.shape_hashes)}
        columns = [(c, order[h]) for c, h in enumerate(found['hashes']) if h in order]
        if not columns:
            return None
        weights = np.zeros((len(found['weights']), len(self.shape_hashes)), np.float32)
        weights[:, [s for _c, s in columns]] = found['weights'][:, [c for c, _s in columns]]
        return weights

    def pose(self, index, root_motion=False, base=None):
        """``AnimationLibrary.pose`` plus ``morph_weights``: (frames, shapes) or None (``morph_weights``)."""
        result = super().pose(index, root_motion, base)
        result['morph_weights'] = self.morph_weights(index, len(result['frames']))
        return result

    def layer_partners(self, index):
        """Indices of the absolute clips additive clip ``index`` plays over in the game, nearest first; [] for a clip
        that is not additive or that no pair node of an offered animset's graph adds over an absolute clip.

        A pair node (``rcra.animation.driver_graph``) adds the additive clips under its child 1 over child 0: the
        partners are the absolute clips under child 0, a clip group's clips included (``clip_references``). The pair
        deepest in the graph (nearest the layer) comes first, then graph order with each node's default child first
        (``default_children``: a select's stored index, a random node's heaviest variation, the blend child nearest
        its stored value), so the first partner is the graph's default state. Which partner plays at a moment (a
        blend space's input, a group's tags) is game state, which is not decoded."""
        entry = self.clips[index]
        if not entry.get('additive') or entry.get('source') == PERFORMANCE:
            return []
        at = self._clip_numbers()
        return [at[base] for base, _weight in self._layer_pairs().get(entry['path'], ()) if base in at]

    def layer_weight(self, index, base):
        """The weight of the pair node that adds clip ``index`` over clip ``base``. A weight a variable drives, or
        one stored as 0 (which game code then sets), plays at 1.0; so does a pair the graphs do not hold."""
        target = self.clips[base]['path']
        for other, weight in self._layer_pairs().get(self.clips[index]['path'], ()):
            if other == target:
                return weight if weight else 1.0
        return 1.0

    def _clip_numbers(self):
        numbers = {}
        for number, clip in enumerate(self.clips):
            if clip.get('source') == 'animset':
                numbers.setdefault(clip['path'], number)
        return numbers

    def _layer_pairs(self):
        if self._partners is None:
            self._partners = self._graph_partners()
        return self._partners

    def _graph_partners(self):
        """{additive clip path: [(absolute clip path, weight or None when a variable drives it)]} over the offered
        animsets' graphs, nearest pair first."""
        offered = [c for c in self.clips if c.get('source') == 'animset']
        by_asset = dict(zip((int(i) for i in path_crc64_many([c['path'] for c in offered])), offered))
        found = {}
        for animset in dict.fromkeys(c['animset'] for c in offered):
            key = _key(self.source, animset)
            if key is None:
                continue
            try:
                data = self.source.bytes(key)[0]
                graph, refs = driver_graph(data), clip_references(data)
            except (ValueError, struct.error):
                continue
            for graph_class in graph:
                nodes, depth = graph_class['nodes'], _depths(graph_class)
                for at in graph_reach(graph_class, default_first=True):
                    node = nodes[at]
                    if node['kind'] != NODE_PAIR:
                        continue
                    below, above = (_graph_clips(graph_class, child, refs, by_asset) for child in node['children'])
                    bases = [c['path'] for c in below if not c.get('additive')]
                    weight = None if PAIR_WEIGHT in node['bound'] else node['weight']
                    for layer in (c for c in above if c.get('additive')):
                        found.setdefault(layer['path'], []).extend((-depth[at], base, weight) for base in bases)
        partners = {}
        for layer, rows in found.items():
            ordered = {}
            for _depth, base, weight in sorted(rows, key=lambda row: row[0]):
                ordered.setdefault(base, weight)
            partners[layer] = list(ordered.items())
        return partners

    def clip_frames(self, index, root_motion=False, base=None):
        """``AnimationLibrary.clip_frames``; a face performance blends its pose clip's frames by the performance's
        weights (``performance_frames``) and shows them on the rest pose, as additive layers are. Root motion and
        ``base`` do not apply to it."""
        entry = self.clips[index]
        if entry.get('source') != PERFORMANCE:
            return super().clip_frames(index, root_motion, base)
        performance = performance_clip(self._bytes(entry))
        key = _key(self.source, entry['pose'])
        if key is None:
            raise ValueError(f"Face pose clip {entry['pose']} is not in the install")
        pose = self.source.bytes(key)[0]
        frames = performance_frames(sample_transforms(decode_clip(pose, self.names)), pose_table(pose), performance)
        clip = dict(name=performance['name'] or entry['name'], pose=entry['pose'],
                    metadata=dict(sample_rate_fps=performance['sample_rate_fps'],
                                  duration_seconds=performance['duration_seconds'], original_frame_count=len(frames)))
        return clip, FACE_KIND, on_rest(self.rows, frames)

    def root_displacement(self, index, count):
        """The clip's root motion (``rcra.animation.motion``) since its first frame: record f relative to record 0,
        for ``count`` frames (a closing record past them is not played; a frame past the records keeps the last).
        None when the clip has no root motion records or they do not read."""
        try:
            found = motion(self._bytes(self.clips[index]))
        except ValueError:
            return None
        if found is None or not len(found['rotation_xyzw']) or count < 1:
            return None
        q, t = found['rotation_xyzw'], found['translation']
        take = np.minimum(np.arange(count), len(q) - 1)
        q, t = q[take], t[take]
        x, y, z, w = q[0]
        inverse = np.array([-x, -y, -z, w])
        rotation = np.array([_quat_mul(inverse, row) for row in q])
        translation = np.array([_quat_rotate(inverse, row - t[0]) for row in t])
        return rotation, translation

    def with_cinematic(self, archive=None, model_path=None, replace=False, sources=None):
        """Copy that also offers the model's cutscene shots (``cutscene_clips``) and the clips cinematics play on it
        (``linked_clips``); with ``replace`` only those."""
        other = copy.copy(self)
        other.clips = [] if replace else list(self.clips)
        other.animset_data = {} if replace else dict(self.animset_data)
        other._kinds = self._kinds
        if self._cutscenes is None and self.rows:
            self._cutscenes = cutscene_clips(self.source, model_path or self.model_path)
        for owner, clip in self._cutscenes or ():
            other._add(owner, clip, CUTSCENE_SOURCE)
        if self._linked is None and self.rows:
            self._linked = linked_clips(self.source, model_path or self.model_path, set(self.names),
                                        skip={clip for _owner, clip in self._cutscenes or ()}
                                        | {c['path'] for c in self.clips})
        for owner, clip in self._linked or ():
            other._add(owner, clip, CUTSCENE_SOURCE, linked=True)
        other._register_owners()
        return other


def _depths(graph_class):
    """{node offset: depth below the class root} over the nodes the root reaches."""
    depth, queue = {}, [(graph_class['root'], 0)] if graph_class['root'] is not None else []
    while queue:
        at, level = queue.pop(0)
        if at in depth:
            continue
        depth[at] = level
        queue.extend((child, level + 1) for child in graph_class['nodes'][at]['children'])
    return depth


def _graph_clips(graph_class, start, refs, by_asset):
    """The offered clip entries the clip nodes under ``start`` name (a group's clips included), in graph order."""
    clips = {}
    for at in graph_reach(graph_class, start, default_first=True):
        node = graph_class['nodes'][at]
        if node['kind'] == NODE_CLIP:
            for asset in refs.get(node['ref'], ()):
                if asset in by_asset:
                    clips.setdefault(asset, by_asset[asset])
    return list(clips.values())


def animation_library(source, model_bytes, model_path, clips=True):
    """The ``Game.animation_library`` hook: the model's clip library (``clips=False``: skeleton only)."""
    return RcraAnimationLibrary(source, model_bytes, model_path, clips=clips)
