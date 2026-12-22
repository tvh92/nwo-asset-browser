"""Summaries and a full decode check (models, rigs, clips, textures, levels) of a High Impact Games disc image, as JSON reports.

``python -m nwo.games.hig.inspect --game <disc image> --output-root <folder> --summary --verify``
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

import numpy as np

from nwo.common import write


def summary(source):
    models = source.index['models']
    return dict(game=source.game, serial=source.identity.serial, files=len(source.files), types=source.type_counts(), levels=len(source.index['levels']),
                kinds=dict(Counter(m['kind'] for m in models)), not_drawn=[m['path'] for m in models if not m['drawn']],
                without_a_texture=[m['path'] for m in models if None in m['textures']],
                clip_files=len(source.index['clips']), clips=sum(len(f['clips']) for f in source.index['clips']),
                without_clips=[m['path'] for m in models if m['joints'] and not source.clip_rows(m)],
                warnings=source.index['errors'])


def _check(job):
    """Decode every model and texture of one share of the disc's files."""
    image, output, cache, part, parts = job
    from importlib import import_module
    from nwo.games.hig import anim, level_check
    from nwo.games.hig.san_source import open_disc
    source = open_disc(image, output, cache_dir=cache)
    hooks, scene = import_module(source.HOOKS), import_module(source.LEVELS)
    row, failures, examples, done = Counter(), Counter(), {}, set()

    def clip(library, i):
        """One clip on one model: finite joints, and whether a loop's last frame meets its first."""
        sequence, _rate, *local = library._sample(i)
        places = anim.worlds(*local, [r['parent'] for r in library.rows])[..., :3, 3]
        if not np.isfinite(places).all() or not np.isfinite(library.pose(i)['frames']).all():
            raise ValueError('a joint matrix is not finite')
        row['clips_ok'] += 1
        row['clip_frames'] += len(places)
        if sequence.loops and len(places) > 3:   # the step back to the start against the largest one inside
            steps = np.abs(np.diff(np.concatenate([places, places[:1]]), axis=0)).max((1, 2))
            row['loops_that_close' if steps[-1] <= 1.5 * steps[:-1].max() + 0.01 else 'loops_that_jump'] += 1

    def model(key, path):
        decoded, _data = hooks.decode_model(source, key, path, True)
        for mesh in decoded['meshes']:
            if not all(np.isfinite(mesh[name]).all() for name in ('positions', 'normals', 'uv0')):
                raise ValueError('a vertex is not finite')
        if decoded['joints']:
            library = hooks.animation_library(source, b'', path)
            if len(library.rows) != decoded['joint_count']:
                raise ValueError('the rig does not have the model\'s joints')
            row['skinned'] += 1
            row['skinned_with_clips'] += bool(library.clips)
            for i, entry in enumerate(library.clips):
                key = (entry['reference'], entry['offset'], decoded['joint_count'])
                if key in done:   # the hero skins share theirs
                    continue
                done.add(key)
                try:
                    clip(library, i)
                except Exception as error:   # noqa: BLE001
                    cause = f'clip: {type(error).__name__}: {str(error)[:100]}'
                    failures[cause] += 1
                    examples.setdefault(cause, f'{path} {entry["name"]}')
    try:
        keys = [k for k in source.entries if source.entries[k]['type'] == 'texture' or
                source.entries[k]['type'] == 'model' and source.model(k)['drawn']]
        place = {k: source.entries[k]['ps2']['locator'][1] if source.entries[k]['type'] == 'texture'
                 else source.model(k)['references'][0][0] for k in keys}
        keys.sort(key=lambda k: place[k])   # a file is unpacked once
        for key in keys[len(keys) * part // parts:len(keys) * (part + 1) // parts]:
            entry = source.entries[key]
            kind = source.model(key)['kind'] if entry['type'] == 'model' else 'texture'
            try:
                model(key, entry['path']) if entry['type'] == 'model' else source.picture(entry['path']).rgba()
                row[f'{kind}_ok'] += 1
            except Exception as error:   # noqa: BLE001 - every failure is counted, none hides another
                cause = f'{kind}: {type(error).__name__}: {str(error)[:100]}'
                failures[cause] += 1
                examples.setdefault(cause, entry['path'])
        for path in scene.level_paths(source)[part::parts]:
            try:
                counts, notes = level_check.check(source, path)
                row.update(counts)
                examples.update({f'{path}: {note}': path for note in notes})
            except Exception as error:   # noqa: BLE001 - as above
                failures[f'{path}: {type(error).__name__}: {str(error)[:100]}'] += 1
    finally:
        source.close()
    return row, failures, examples


def verify(source, workers=4):
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing
    started = time.perf_counter()
    jobs = [(str(source.image_path), str(source.output), str(source.cache_dir), i, workers) for i in range(workers)]
    if workers > 1:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            results = list(pool.map(_check, jobs))
    else:
        results = [_check(jobs[0])]
    totals, failures, examples = Counter(), Counter(f'index: {e}' for e in source.index['errors']), {}
    for row, failed, shown in results:
        totals.update(row)
        failures.update(failed)
        examples = {**shown, **examples}
    return dict(totals=dict(sorted(totals.items())), failures=dict(failures.most_common()), examples=examples,
                seconds=round(time.perf_counter() - started, 1))


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m nwo.games.hig.inspect', description=__doc__.splitlines()[0])
    parser.add_argument('--game', required=True, type=Path, help='the disc image, or the folder that holds only that one')
    parser.add_argument('--output-root', required=True, type=Path, help='where the JSON reports go')
    parser.add_argument('--summary', action='store_true')
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args(argv)
    from nwo.games.hig.san_source import open_disc
    from nwo.games.hig_game import TITLES, discs
    found = [image for game, images in discs(args.game).items() if game in TITLES for image in images]
    if len(found) != 1:
        raise SystemExit(f'{args.game} holds {len(found)} disc images this reader knows; name one')
    source = open_disc(found[0], args.output_root / 'source', cache_dir=args.output_root / 'index')
    failed = False
    try:
        reports = [('summary', lambda: summary(source))] if args.summary or not args.verify else []
        reports += [('verify', lambda: verify(source, args.workers))] if args.verify else []
        for name, build in reports:
            data = build()
            failed |= bool(data.get('failures'))
            write(args.output_root / f'{name}_{source.game}.json', json.dumps(data, indent=2).encode())
            print(json.dumps(data, indent=2))
    finally:
        source.close()
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())
