"""Which clips a model plays, and its ``AnimationLibrary``.

A character's clips are in the animation file beside its model, under the same name; Secret Agent Clank also has files for one
level. The hero skins have no file of their own: they share Ratchet's or Clank's skeleton and play his clips. Another look of a
character (``NightGuardMaster`` beside ``WatchmanMaster``) is found by its folder or by an equal skeleton. The last three are
the reader's rules, not something the discs state."""
from __future__ import annotations

from nwo.games.hig import anim
from nwo.games.ps2.hooks import Ps2Rig

TWIN_JOINTS = 8     # smaller skeletons are equal by chance
# (joints, digest of their parents, see ``gde.skeleton_digests``) of the heroes' skeletons: the folder of their clips.
HEROES = {(112, 'd2b7defd'): 'characters/ratchet', (58, 'daad8e04'): 'characters/clank'}
# Clips of the "DummySkin" characters, a pose each, by the folder of the clips of the character they stand for.
POSES = {'characters/ratchet': 'characters/dummyskinratchet', 'characters/clank': 'characters/dummyskinclank',
         'characters/qwark': 'characters/dummyskinqwark', 'characters/giantqwark': 'characters/dummyskingiantqwark'}


def _base(path):
    return path.split('@')[0].casefold()


def _folder(path):
    return _base(path).rpartition('/')[0]


def clip_files(index, row):
    """The rows of ``index['clips']`` a model of the index plays."""
    files, skeleton = index['clips'], row['skeleton']
    if skeleton is None:
        return []
    found = [f for f in files if _base(f['path']) == _base(row['path'])]
    owners = {}
    for model in index['models']:
        if model['skeleton']:
            owners.setdefault(_base(model['path']), set()).add(model['skeleton'])
    if not found:
        found = [f for f in files if _folder(f['path']) == _folder(row['path']) and
                 any(s[0] == skeleton[0] for s in owners.get(_base(f['path']), ()))]
    if not found and row['joints'] >= TWIN_JOINTS:
        found = [f for f in files if skeleton in owners.get(_base(f['path']), ())]
    if not found:
        hero = HEROES.get((row['joints'], skeleton[0][:8]))
        found = [f for f in files if _folder(f['path']) == hero]
    poses = {POSES[_folder(f['path'])] for f in found if _folder(f['path']) in POSES}
    return found + [f for f in files if _folder(f['path']) in poses]


def clip_rows(index, row, label=lambda reference: ''):
    """[dict(name, file, reference, number, seconds, loops, digest)] of a model's clips. A clip the files hold twice is listed
    once; one that differs gets ``@<level>`` or, from another character's file, its folder, and a number within one file
    (names are cut at 8 characters). A clip no file holds the data of has no digest."""
    rows, seen, used = [], set(), set()
    files = clip_files(index, row)
    held = {(_base(f['path']), c['name']) for f in files for c in f['clips'] if c['digest']}
    for file in files:
        inside = set()
        for number, clip in enumerate(file['clips']):
            key = (_base(file['path']), clip['name'])
            if clip['digest'] is None and key in held or (key, clip['digest']) in seen:
                continue
            seen.add((key, clip['digest']))
            name = clip['name']
            if name in used and name not in inside:
                own = _base(file['path']) == _base(files[0]['path'])
                name = f'{name}@{label(file["references"][0]) if own else file["path"].split("/")[-2]}'
            stem, extra = name, 2
            while name in used:
                name, extra = f'{stem}_{extra}', extra + 1
            used.add(name)
            inside.add(clip['name'])
            rows.append(dict(clip, name=name, file=file['path'].rsplit('/', 1)[-1], reference=file['references'][0], number=number))
    return rows


class HigRig(Ps2Rig):
    """``AnimationLibrary`` of a skinned model. The clips keep the games' names; what starts them is code (``motion`` has what is known)."""

    def __init__(self, source, skeleton, model, rows=()):
        super().__init__(skeleton, source)
        self.rest = anim.rest(model)
        for row in rows:
            self.clips.append(dict(animset=row['file'], offset=row['number'], size=None, name=row['name'], source='animset',
                                   seconds=row['seconds'], digest=row['digest'], reference=row['reference']))
        self.animset_data = {name: b'' for name in dict.fromkeys(c['animset'] for c in self.clips)}

    def clip_kind(self, clip, frames):
        return 'absolute skeletal', 'joints the clip leaves out keep the rest pose, as in the game'

    def _sample(self, index):
        from nwo.viewer.animation import NotPlayable
        found = self._sampled.pop(index, None)
        if found is None:
            row = self.clips[index]
            try:
                data = self.source._data(row['reference'])
                clip = anim.clips(data)[row['offset']]
                found = (clip, float(anim.RATE), *anim.pose(data, clip, *self.rest))
            except ValueError as error:
                raise NotPlayable(f"'{row['name']}' does not decode: {error}") from None
        self._sampled[index] = found
        while len(self._sampled) > self.KEPT:
            self._sampled.pop(next(iter(self._sampled)))
        return found
