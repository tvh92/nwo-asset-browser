"""Summaries and a full read check (models, skeletons, clips, textures, level geometry) of an OpenGOAL install, as JSON reports.

``python -m nwo.games.jak.inspect --game <data folder> --output-root <folder> --summary --verify``
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import queue
import sys
import threading
import time

import numpy as np

from nwo.common import write
from nwo.games.jak import anim, draw_mode, fr3, hooks, scene


def summary(source):
    index, clips = source.index, {(stem, clip.slot, clip.name): clip for rows in source.art.clips.values() for stem, clip in rows}
    return dict(levels=source.levels, level_files=len(source.files), types=source.type_counts(),
                models_not_drawn=sum(not m['drawn'] for m in index['models']),
                models_per_level_copy=sum('@' in m['path'] for m in index['models']),
                art_groups=len(source.art.files), skeletons=len({skeleton.name for skeleton, _model in source.art.models.values()}),
                clips=len(clips), clips_with_blend_shapes=sum(c.shapes_at is not None for c in clips.values()),
                clips_with_eyes=sum(c.eyes_at is not None for c in clips.values()), textures_per_level_copy=sum('@' in t['path'] for t in index['textures']), warnings=source.warnings)


def check_level(level):
    """Unpack a level's background; every draw has the triangles it counts, over vertices that exist. The counts."""
    counts = Counter()
    for kind, trees in (('tfrag', level.tfrag[0]), ('tie', level.tie[0]), ('shrub', level.shrub)):
        for tree in trees:
            vertices = len(tree.vertices().position)
            for draw in tree.draws:
                found = tree.triangles(draw)
                found = found if kind == 'shrub' else found[0]
                if len(found) != draw.triangle_count or (len(found) and found.max() >= vertices):
                    raise ValueError(f'a {kind} draw has {len(found)} triangles, {draw.triangle_count} counted')
                draw_mode.decode(draw.mode)
                counts[kind] += len(found)
    counts['collision'] = len(level.collision) // 3
    return counts


def check_scene(source, path):
    """The level viewer's loader reads a level, its light and its materials without an error."""
    events = queue.Queue()
    scene.load_level(source, path, events, threading.Event())
    events = list(events.queue)
    wrong = [event[1:] for event in events if event[0] in ('error', 'fatal')]
    if wrong or events[-1][0] != 'done':
        raise ValueError(f'the level scene fails: {wrong}')


def check_rig(source, key):
    """The skeleton of a model has every joint that its vertices name."""
    rig = source.rig(key)
    if rig is None:
        raise ValueError('no skeleton')
    for _lod, stem, number in source.model(key)['lods']:
        merc = source.level(stem).merc
        for effect in merc.models[number].effects:
            for draw in effect.draws:
                used = merc.indices[draw.first:draw.first + draw.count]
                if merc.vertices['matrices'][used[used != fr3.RESTART]].max(initial=0) > len(rig.skeleton.joints):
                    raise ValueError('a vertex hangs on a joint that is not there')


def check_clip(rig, index):
    """A clip decodes to rotations of unit length and places every joint."""
    found, _shapes = rig.track(index)
    if (np.abs(np.linalg.norm(found.rotations, axis=-1) - 1) > 1e-3).any():
        raise ValueError('a rotation is not of unit length')
    placed = anim.worlds(found.matrices, found.translations, found.rotations, found.scales, rig.skeleton.parents)
    if not np.isfinite(placed).all() or np.abs(placed[..., :3, 3]).max() > 10000:
        raise ValueError('a joint is out of the world')


def verify(source):
    started = time.perf_counter()
    totals, failures, examples = Counter(), Counter(), {}

    def run(kind, path, call):
        try:
            call()
            totals[f'{kind}_ok'] += 1
        except Exception as error:   # noqa: BLE001 - every failure is counted, none hides another
            cause = f'{kind}: {type(error).__name__}: {str(error)[:100]}'
            failures[cause] += 1
            examples.setdefault(cause, path)

    def by_level(kind, key):
        return sorted(source.ids_of_type(kind), key=key)
    for key in by_level('model', lambda k: source.model(k)['lods'][0][1]):
        path = source.entries[key]['path']
        if source.model(key)['drawn']:
            run('model', path, lambda: hooks.decode_model(source, key, path, True))
    rigs = {}
    for key in by_level('model', lambda k: source.model(k)['lods'][0][1]):
        path = source.entries[key]['path']
        run('skeleton', path, lambda: check_rig(source, key))
        rig = source.rig(key)
        if rig is not None:
            rigs.setdefault(rig.skeleton.name, rig)
    for name, rig in rigs.items():
        for index, (_stem, clip) in enumerate(rig.clips):
            run('clip', f'{name}: {clip.name}', lambda: check_clip(rig, index))
    for key in by_level('texture', lambda k: source.entries[k]['ps2']['locator'][0]):
        path = source.entries[key]['path']
        run('texture', path, lambda: source.picture(path).rgba())
    triangles = {}
    for path in source.levels:
        stem = path.split('/', 1)[1]
        run('level', path, lambda: triangles.__setitem__(path, dict(check_level(fr3.load(source.files[stem])))))
        if source.game == 'jak1':     # the only one the level viewer opens
            run('scene', path, lambda: check_scene(source, path))
    return dict(totals=dict(sorted(totals.items())), failures=dict(failures.most_common()), examples=examples,
                level_triangles=triangles, seconds=round(time.perf_counter() - started, 1))


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m nwo.games.jak.inspect', description=__doc__.splitlines()[0])
    parser.add_argument('--game', required=True, type=Path, help='the game data folder of Jak 1 or Jak II, or the OpenGOAL folder')
    parser.add_argument('--output-root', required=True, type=Path, help='where the JSON reports go')
    parser.add_argument('--summary', action='store_true')
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args(argv)
    from nwo.games.jak.source import JakSource
    from nwo.games.jak_game import data_folder, problem
    game = next((name for name in ('jak1', 'jak2') if data_folder(args.game, name)), 'jak1')
    data = data_folder(args.game, game)
    if data is None:
        raise SystemExit(problem(args.game) or f'{args.game} holds no game data of Jak and Daxter or Jak II')
    if args.output_root.resolve().is_relative_to(data.resolve()):
        raise SystemExit('--output-root must be outside the game data, which is only read')
    source = JakSource(data, args.output_root / 'source', cache_dir=args.output_root / 'index', game=game)
    try:
        if args.summary or not args.verify:
            report = summary(source)
            write(args.output_root / f'summary_{game}.json', json.dumps(report, indent=2).encode())
            print(json.dumps(report, indent=2))
        if args.verify:
            report = verify(source)
            write(args.output_root / f'verify_{game}.json', json.dumps(report, indent=2).encode())
            print(json.dumps(report, indent=2))
            return 1 if report['failures'] else 0
    finally:
        source.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
