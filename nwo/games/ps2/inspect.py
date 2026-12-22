"""Summaries and a full decode check (models, clips, textures) of a PS2 disc image, as JSON reports.

``python -m nwo.games.ps2.inspect --game <disc image> --output-root <folder> --summary --verify``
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
    return dict(game=source.game, serial=source.disc.identity.serial, levels=len(source.index['levels']),
                types=source.type_counts(), kinds=dict(Counter(m['kind'] for m in models)),
                classes=dict(Counter(kind for kind, _n in {(m['kind'], m['number']) for m in models})),
                not_drawn=sum(not m['drawn'] for m in models),
                shared_clips={joints: len(rows) for joints, rows in source.index['shared'].items()}, warnings=source.index['errors'])


def _check(job):
    """Decode every ``step``-th model and texture from ``first`` on (in path order, so a worker stays in few levels)."""
    image, output, cache, game_id, part, parts = job
    from nwo.games.ps2 import hooks
    from nwo.games.ps2.source import Ps2Source
    source = Ps2Source(image, output, cache_dir=cache, game_id=game_id)
    row, failures, examples, shared = Counter(), Counter(), {}, set()

    def run(kind, path, call):
        try:
            call()
            row[f'{kind}_ok'] += 1
        except Exception as error:   # noqa: BLE001 - every failure is counted, none hides another
            cause = f'{kind}: {type(error).__name__}: {str(error)[:100]}'
            failures[cause] += 1
            examples.setdefault(cause, path)

    def share(rows):
        return rows[len(rows) * part // parts:len(rows) * (part + 1) // parts]

    def model(key, path):
        decoded, _data = hooks.decode_model(source, key, path, True)
        row['skinned'] += bool(decoded['joints'])
        row['notes'] += len(decoded['notes'])
        for note in decoded['notes']:
            if 'does not decode' in note or 'is not drawn' in note or 'hold no texture' in note:
                row['note: ' + (note if len(note) < 60 else note[:28] + '...')] += 1
        if decoded['joints']:
            clips(path)

    def clips(path):
        """Pose every clip of a model; a clip several models share is posed once a worker."""
        library = hooks.animation_library(source, b'', path)
        row['models_with_clips'] += bool(library.clips)
        row['scale_joints'] += len(library.skeleton['helpers'])
        for i, clip in enumerate(library.clips):
            if clip['animset'] == 'shared':
                if clip['digest'] in shared:
                    continue
                shared.add(clip['digest'])

            def pose():
                frames = np.array(library.pose(i)['frames'])
                if not np.isfinite(frames).all():
                    raise ValueError('a joint matrix is not finite')
                row['clip_frames'] += len(frames)
            run('clip', f'{path}: {clip["name"]}', pose)
    try:
        by_level = sorted(source.ids_of_type('model'), key=lambda k: str(source.model(k)['references'][0]))
        for key in share([k for k in by_level if source.model(k)['drawn']]):
            path = source.entries[key]['path']
            run(source.model(key)['kind'], path, lambda: model(key, path))
        for path in share(hooks.texture_paths(source)):
            run('texture', path, lambda: source.picture(path).rgba())
    finally:
        source.close()
    return row, failures, examples


def verify(source, workers=4):
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing
    started = time.perf_counter()
    jobs = [(str(source.image_path), str(source.output), str(source.cache_dir), source.game_id, i, workers)
            for i in range(workers)]
    if workers > 1:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            results = list(pool.map(_check, jobs))
    else:
        results = [_check(jobs[0])]
    totals, failures, examples = Counter(), Counter(), {}
    for row, failed, shown in results:
        totals.update(row)
        failures.update(failed)
        examples = {**shown, **examples}
    return dict(totals=dict(sorted(totals.items())), failures=dict(failures.most_common()), examples=examples,
                seconds=round(time.perf_counter() - started, 1))


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m nwo.games.ps2.inspect', description=__doc__.splitlines()[0])
    parser.add_argument('--game', required=True, type=Path, help='the disc image, or the folder that holds only that one')
    parser.add_argument('--output-root', required=True, type=Path, help='where the JSON reports go')
    parser.add_argument('--summary', action='store_true')
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args(argv)
    from nwo.games.ps2.source import Ps2Source
    from nwo.games.ps2_game import discs
    found = [image for images in discs(args.game).values() for image in images]
    if len(found) != 1:
        raise SystemExit(f'{args.game} holds {len(found)} PS2 Ratchet & Clank disc images; name one')
    source = Ps2Source(found[0], args.output_root / 'source', cache_dir=args.output_root / 'index')
    try:
        if args.summary or not args.verify:
            data = summary(source)
            write(args.output_root / f'summary_{source.game}.json', json.dumps(data, indent=2).encode())
            print(json.dumps(data, indent=2))
        if args.verify:
            data = verify(source, args.workers)
            write(args.output_root / f'verify_{source.game}.json', json.dumps(data, indent=2).encode())
            print(json.dumps(data, indent=2))
            return 1 if data['failures'] else 0
    finally:
        source.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
