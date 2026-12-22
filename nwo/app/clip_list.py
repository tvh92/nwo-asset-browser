"""Order, grouping and naming of a model's animation clips in the Animation list and the export's clip picker. No Tk."""
from __future__ import annotations
from pathlib import Path

REST_POSE = 'Rest pose (no animation)'
LAYER_REST = 'Rest pose'   # the Over box: an additive layer on its own
# What a clip note means, shown beside the clip when copies and layers are listed (AnimationLibrary.clip_notes).
NOTE_TEXT = {'duplicate': 'copy of another clip', 'layer': 'additive layer', 'partial': 'partial layer',
             'unplayable': 'does not play on this model'}
# Clip lists play the row the arrow keys stop on, this long after the last key, so a held key loads only one clip.
PREVIEW_DELAY_MS = 250
STEP_KEYS = ('Up', 'Down', 'Prior', 'Next', 'Home', 'End')
MODEL_SUFFIX_TOKENS = ('enm', 'hero', 'npc', 'wpn')


def clip_tokens(name):
    """Grouping words of a clip name: its ``_`` parts, cut before a model suffix (``Idle_enm_X`` -> Idle)."""
    parts = [part for part in name.split('_') if part]
    for k in range(1, len(parts)):
        if parts[k] in MODEL_SUFFIX_TOKENS:
            return parts[:k]
    return parts


def cutscene_clips(labels, animsets):
    """Indices of the real-time cutscene clips (``cinematic2``) among the clip ``labels``.

    The library's ``animsets`` are the assets its clips come from: ``.animset`` files and ``.cinematic2``
    cutscenes (``viewer.animation.AnimationLibrary.with_cinematic``). A label is ``stem: name`` only when
    several assets hold clips, and a cutscene clip has no prefix when its name is unique. So an unprefixed
    label is a cutscene clip whenever several assets are listed, or when the one asset is a cutscene.
    """
    cinematic = {Path(a).stem for a in animsets if a.casefold().endswith('.cinematic2')}
    animset = {Path(a).stem for a in animsets} - cinematic
    several = len(animsets) > 1
    only_cutscene = len(animsets) == 1 and animsets[0].casefold().endswith('.cinematic2')
    found = []
    for index, label in enumerate(labels):
        stem, sep, _name = label.rpartition(': ')
        if (stem in cinematic and stem not in animset) if sep else (several or only_cutscene):
            found.append(index)
    return found


def face_clips(labels, animsets):
    """Indices of the face performances (voice-line lip sync) among the clip ``labels``: clips of the speakers'
    ``localization/<speaker>/<speaker>_<group>.animset`` files (``AnimationLibrary.with_performances``)."""
    face = {Path(a).stem for a in animsets if a.replace('\\', '/').casefold().startswith('localization/')}
    other = {Path(a).stem for a in animsets} - face
    return [index for index, label in enumerate(labels)
            if (stem := label.rpartition(': ')[0]) and stem in face and stem not in other]


def group_clips(labels, cutscene=(), face=()):
    """Menu tree for clip labels: [(text, clip index | subtree)], sorted case-insensitively.

    Labels are ``"animset: Name"`` when a model has several animsets, else ``"Name"``.
    Clips group by animset, then word by word: a word shared by several clips becomes a folder
    (Jetpack > One Hand > Fire), so the word that separates a clip's family is found wherever it sits.
    Clips alone on their word go under Other. A folder whose only child is a folder is merged
    into it (Aim > Vertical becomes Aim Vertical).
    ``cutscene``: indices of the cutscene clips, ``face``: of the face performances. Given any, the menu has
    sections, Animset animations, Cutscene animations and Face performances (an empty one is left out), each
    grouped as above.
    """
    def ordered(items):
        return sorted(items, key=lambda item: (item[0].lower(), item[1]))

    def fold(label, children):
        while len(children) == 1 and isinstance(children[0][1], list):
            label, children = f'{label} {children[0][0]}', children[0][1]
        return (label, children)

    def build(items):
        """items: (words left, name, index) -> menu nodes."""
        groups, alone, folders = {}, [], []
        for words, name, index in sorted(items, key=lambda item: (item[1].lower(), item[2])):
            if words:
                groups.setdefault(words[0].casefold(), []).append((words[0], words[1:], name, index))
            else:
                alone.append((name, index))
        for members in groups.values():
            if len(members) == 1:
                alone.append((members[0][2], members[0][3]))
            else:
                folders.append(fold(members[0][0], build([(rest, name, index) for _word, rest, name, index in members])))
        folders.sort(key=lambda node: node[0].lower())
        if not folders:
            return ordered(alone)
        return folders + ([('Other', ordered(alone))] if alone else [])

    def tree(indices):
        sets = {}
        for index in indices:
            animset, _sep, name = labels[index].rpartition(': ')
            sets.setdefault(animset, []).append((clip_tokens(name), name, index))
        if len(sets) <= 1:
            return build(next(iter(sets.values()), []))
        return [(animset, build(items)) for animset, items in sorted(sets.items(), key=lambda s: s[0].lower())]

    if not cutscene and not face:
        return tree(range(len(labels)))
    cut, faces = set(cutscene), set(face) - set(cutscene)
    sections = (('Animset animations', [i for i in range(len(labels)) if i not in cut and i not in faces]),
                ('Cutscene animations', [i for i in range(len(labels)) if i in cut]),
                ('Face performances', [i for i in range(len(labels)) if i in faces]))
    return [(text, tree(indices)) for text, indices in sections if indices]


def count_clips(tree):
    return sum(1 if isinstance(node, int) else count_clips(node) for _text, node in tree)


def clip_leaves(nodes):
    """Clip positions of a ``group_clips`` tree, in the order the list shows them."""
    for _text, node in nodes:
        if isinstance(node, int):
            yield node
        else:
            yield from clip_leaves(node)


def clip_length(seconds):
    """A clip's length for a list column: '1.3 s', '1:05' from a minute up, '' when unknown."""
    if seconds is None or not seconds >= 0:   # also NaN
        return ''
    if seconds < 60:
        return f'{seconds:.1f} s'
    minutes, rest = divmod(round(seconds), 60)
    return f'{minutes}:{rest:02d}'


def step_clip(order, current, offset):
    """The entry ``offset`` (-1 or 1) places from ``current`` in ``order``, wrapping round; from an entry not in
    ``order`` (the rest pose), 1 gives the first and -1 the last. None for an empty ``order``."""
    if not order:
        return None
    if current not in order:
        return order[0] if offset > 0 else order[-1]
    return order[(order.index(current) + offset) % len(order)]
