"""PS3 Luna-engine game evidence: index summary and a whole-game decode check.

    python -m nwo.games.luna.inspect --game <title folder> --output-root <folder> --summary
    python -m nwo.games.luna.inspect --game <title folder> --output-root <folder> --verify

--verify decodes every moby, tie and texture of every level (each level's own copy, not only the merged one the browser
shows), every material record and every clip of every moby (a partial clip also has its joint weight bytes checked as
tenths of 255), and counts failures by cause. Results are JSON under the output root; nothing is
written to the game folder.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

from nwo.common import write


def summary(source):
    index = source.index
    models = index['models']
    return dict(game=source.game_id, title=source.title.title, title_id=source.title.title_id, root=str(source.root),
                levels=list(source.levels), types=source.type_counts(),
                mobys=sum(1 for m in models if m['kind'] == 'moby'), ties=sum(1 for m in models if m['kind'] == 'tie'),
                level_copies=sum(len(m['occurrences']) for m in models),
                unplaced_mobys=sum(1 for m in models if m['path'].startswith('mobys/_unplaced/')),
                warnings=source.warnings)


def verify_new(source, log=print):
    """--verify for a new-engine game: every moby, tie, material, texture (with its first binding) and clip of every
    level's own assetlookup tables."""
    from nwo.games.luna import animation, newlevel
    from nwo.games.luna import moby as moby_mod
    from nwo.games.luna import tie as tie_mod
    from nwo.games.luna.hooks import _rest_rows, _stored_binding

    def name(index):
        return dict(path=f'm/{index}', name=str(index))
    report = dict(levels={}, failures=Counter(), examples={})
    started = time.perf_counter()
    for level_name in source.levels:
        level = newlevel.NewLevel(source.levels[level_name])
        row = Counter()

        def check(kind, label, run):
            try:
                run()
                row[kind + '_ok'] += 1
            except Exception as error:   # noqa: BLE001 - every failure is counted, none hides another
                cause = f'{kind}: {type(error).__name__}: {str(error)[:100]}'
                report['failures'][cause] += 1
                report['examples'].setdefault(cause, f'{level_name} {label}')
                row[kind + '_failed'] += 1
        seen_animsets = set()
        for index, (_id, _offset, length) in enumerate(level.pointers(newlevel.MOBYS)):
            if not length:
                continue
            try:
                payload = level.asset(newlevel.MOBYS, index)
                rec = moby_mod.record_new(payload)
                if not moby_mod.meshes(payload, rec):
                    row['moby_no_geometry'] += 1   # a collision-only moby
                    continue
            except Exception:   # noqa: BLE001 - the check below counts it
                pass
            check('moby', f'moby {index}', lambda: moby_mod.decode_new(level.asset(newlevel.MOBYS, index), name))
            try:
                payload = level.asset(newlevel.MOBYS, index)
                rec = moby_mod.record_new(payload)
                skeleton = moby_mod.skeleton(payload, rec) if rec['skeleton'] else None
            except Exception:   # noqa: BLE001 - the moby check above counts it
                continue
            if skeleton is None or not rec['animset'] or rec['animset'] in seen_animsets:
                continue
            seen_animsets.add(rec['animset'])
            animset = level.index_of(newlevel.ANIMSETS, rec['animset'])
            if animset is None:
                row['animset_elsewhere'] += 1
                continue
            file = level.asset(newlevel.ANIMSETS, animset)
            scales = [r['scale'] for r in _rest_rows(skeleton)]
            for clip in animation.animset_clips(file):
                if clip['additive']:
                    check('clip_partial', f'animset {animset} {clip["name"]}',
                          lambda clip=clip: _partial(row, animation.partial_check(file, clip, skeleton, scales)))
                    continue
                check('clip', f'animset {animset} {clip["name"]}',
                      lambda clip=clip: animation.decode(file, clip, skeleton, scales))
        for index, (_id, _offset, length) in enumerate(level.pointers(newlevel.TIES)):
            if length:
                check('tie', f'tie {index}', lambda: tie_mod.decode_new(level.asset(newlevel.TIES, index), name))
        for index in range(len(level.pointers(newlevel.MATERIALS))):
            check('material', f'material {index}', lambda: level.material(index))
        for ordinal in range(len(level.texture_meta())):
            check('texture', f'texture {ordinal}',
                  lambda: level.texture(ordinal, _stored_binding(source, level_name, ordinal)))
        report['levels'][level_name] = dict(row)
        log(f'{level_name}: ' + ', '.join(f'{k} {v}' for k, v in sorted(row.items())), flush=True)
        source.levels[level_name].release()
    report['failures'] = dict(report['failures'].most_common())
    report['seconds'] = round(time.perf_counter() - started, 1)
    report['totals'] = dict(sum((Counter(r) for r in report['levels'].values()), Counter()))
    return report


def verify(source, log=print):
    if source.engine == 'new':
        return verify_new(source, log)
    from nwo.games.luna import animation
    from nwo.games.luna import material as materials_mod
    from nwo.games.luna import moby as moby_mod
    from nwo.games.luna import texture as texture_mod
    from nwo.games.luna import tie as tie_mod

    def name(index):
        return dict(path=f'm/{index}', name=str(index))
    report = dict(levels={}, failures=Counter(), examples={})
    started = time.perf_counter()
    for level_name in source.levels:
        level = source.level(level_name)
        main = level.main
        resident = texture_mod.resident_reader(main)

        def level_read(file, offset, length):
            return resident(offset, length) if file == 'main.dat#9650' else level.read(file, offset, length)
        row = Counter()
        checks = [('moby', moby_mod.count(main), lambda i: moby_mod.decode(level, i, name)),
                  ('tie', tie_mod.count(main), lambda i: tie_mod.decode(level, i, name)),
                  ('material', materials_mod.count(main), lambda i: materials_mod.record(main, i))]
        refs = texture_mod.stream_refs(main)
        descriptors = texture_mod.descriptors(main)
        checks.append(('texture', len(descriptors), lambda i: texture_mod.decode(descriptors[i], level_read, None)))
        clips, partials = [], []   # (moby index, clip record) of every full / partial clip, each pointer once
        seen = set()
        for index in range(moby_mod.count(main)):
            rec = moby_mod.record(main, index)
            for clip in animation.moby_clips(main, rec) if rec['skeleton'] else []:
                if clip['pointer'] not in seen:
                    (partials if clip['additive'] else clips).append((index, clip))
                seen.add(clip['pointer'])

        def decode_clip(i, rows=clips, partial=False):
            index, clip = rows[i]
            from nwo.games.luna.hooks import _rest_rows
            skeleton = moby_mod.skeleton(main, moby_mod.record(main, index))
            scales = [r['scale'] for r in _rest_rows(skeleton)]
            if partial:
                return _partial(row, animation.partial_check(main, clip, skeleton, scales))
            return animation.decode(main, clip, skeleton, scales)
        checks.append(('clip', len(clips), decode_clip))
        checks.append(('clip_partial', len(partials), lambda i: decode_clip(i, partials, True)))
        has_stream = level.has('texstream.dat')
        checks.append(('texture_hd', len(descriptors) if has_stream else 0,
                       lambda i: texture_mod.decode(descriptors[i], level_read, refs.get(i))))
        for kind, total, run in checks:
            for i in range(total):
                try:
                    run(i)
                    row[kind + '_ok'] += 1
                except Exception as error:   # noqa: BLE001 - every failure is counted, none hides another
                    cause = f'{kind}: {type(error).__name__}: {str(error)[:100]}'
                    report['failures'][cause] += 1
                    report['examples'].setdefault(cause, f'{level_name} {kind} {i}')
                    row[kind + '_failed'] += 1
        report['levels'][level_name] = dict(row)
        log(f'{level_name}: ' + ', '.join(f'{k} {v}' for k, v in sorted(row.items())), flush=True)
        level.release()
    report['failures'] = dict(report['failures'].most_common())
    report['seconds'] = round(time.perf_counter() - started, 1)
    report['totals'] = dict(sum((Counter(r) for r in report['levels'].values()), Counter()))
    return report


def _partial(row, counts):
    """Count a partial clip that weights no joint (it plays nothing; listed as unplayable) or some joints partly."""
    weighted, partly = counts
    if not weighted:
        row['clip_partial_empty'] += 1
    if partly:
        row['clip_partial_fractional'] += 1


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m nwo.games.luna.inspect', description=__doc__.splitlines()[0])
    parser.add_argument('--game', required=True, type=Path, help='the PS3 title folder (or its USRDIR / PS3_GAME)')
    parser.add_argument('--output-root', required=True, type=Path, help='where the JSON reports go')
    parser.add_argument('--summary', action='store_true')
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args(argv)
    from nwo.games import detect
    from nwo.games.luna.source import DATA, LunaSource
    from nwo.games.luna_game import TITLES
    game = detect(args.game)
    spec = next((s for s in TITLES if s.id == game.id), None)
    if spec is None:
        raise SystemExit(f'{args.game} holds {game.title}, not a PS3 Luna-engine game')
    source = LunaSource(args.game, args.output_root / 'source', cache_dir=args.output_root / 'index', game_id=spec.id,
                        classes_file=DATA / spec.classes if spec.classes else None)
    try:
        if args.summary or not args.verify:
            data = summary(source)
            write(args.output_root / 'summary.json', json.dumps(data, indent=2).encode())
            print(json.dumps({k: v for k, v in data.items() if k != 'warnings'}, indent=2))
        if args.verify:
            data = verify(source)
            write(args.output_root / 'verify.json', json.dumps(data, indent=2).encode())
            print(json.dumps(dict(totals=data['totals'], failures=data['failures'], seconds=data['seconds']), indent=2))
            return 1 if data['failures'] else 0
    finally:
        source.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
