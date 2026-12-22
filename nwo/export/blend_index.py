"""Which model each exported ``.blend`` in an output root came from (``<output>/reports/blend_exports.json``).

An export whose only format is the ``.blend`` leaves no model folder, so this index is what recognises it later: the
State column, the skip of an unchanged export, and the check that keeps two models of one name in two files. One row per
file name: model id, options, the exporter code it was built with, and the file's size and time when it was written.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path

INDEX = Path('reports') / 'blend_exports.json'


def load(output_root) -> dict:
    """{casefolded file name: row}; {} when there is no readable index."""
    try:
        rows = json.loads((Path(output_root) / INDEX).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}
    return {name: row for name, row in rows.items() if isinstance(row, dict)} if isinstance(rows, dict) else {}


@lru_cache(maxsize=1)
def code_stamp() -> str:
    """Hash of the package's sources: a .blend built by other code is built again, not skipped."""
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted(root.rglob('*.py')):
        digest.update(path.relative_to(root).as_posix().encode())
        try:
            digest.update(path.read_bytes())
        except OSError:
            continue
    return digest.hexdigest()


def _stamp(path) -> list | None:
    try:
        stat = os.stat(path)
    except OSError:
        return None
    return [stat.st_size, stat.st_mtime_ns]


def owner(output_root, name) -> str | None:
    """The model id the existing file ``name`` was exported from; None for no file or an unrecorded one."""
    row = load(output_root).get(name.casefold())
    return row.get('model_id') if row and (Path(output_root) / name).is_file() else None


def untouched(output_root, name) -> bool:
    """Whether ``name`` is still the file an export wrote (not edited since, not from before the index)."""
    row = load(output_root).get(name.casefold())
    return bool(row) and row.get('file') == _stamp(Path(output_root) / name)


def is_current(output_root, name, model_id, options) -> bool:
    """Whether ``name`` is this model's export with these options and this code, unchanged since."""
    row = load(output_root).get(name.casefold())
    return bool(row) and row.get('model_id') == model_id and row.get('options') == options \
        and row.get('code') == code_stamp() and untouched(output_root, name)


def exported_ids(output_root) -> set[str]:
    """Ids of the models whose recorded .blend still exists."""
    root = Path(output_root)
    return {row['model_id'] for name, row in load(root).items() if row.get('model_id') and (root / name).is_file()}


def record(output_root, name, model_id, source_path, options) -> None:
    from nwo.common import dump
    rows = load(output_root)
    rows[name.casefold()] = dict(name=name, model_id=model_id, source_path=source_path, options=options,
                                 code=code_stamp(), file=_stamp(Path(output_root) / name))
    dump(Path(output_root) / INDEX, rows)


def publish(candidate, output_root, name) -> Path | None:
    """Put a finished .blend in the output root. A file already there that no export is known to have written as it is now
    (edited since, or older than the index) is renamed to ``<name>_previous[N].blend`` first; returns that path."""
    from nwo.common import promote
    final = Path(output_root) / name
    kept = None
    if final.is_file() and not untouched(output_root, name):
        number = 1
        while (kept := final.with_name(f"{final.stem}_previous{number if number > 1 else ''}.blend")).exists():
            number += 1
        os.rename(final, kept)
    final.parent.mkdir(parents=True, exist_ok=True)
    promote(candidate, final, force=True)
    return kept
