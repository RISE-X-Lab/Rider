"""Canonical dataset paths, checksums, and snapshot records."""
import json
from pathlib import Path

from . import CATALOG
from ..runtime.storage import file_hash


def snapshot_file(name, root, options):
    if options.get('subset', 'full') != 'full':
        raise ValueError('Benchmarks require the full canonical snapshot')
    snapshot = CATALOG[name]['snapshot']
    data_file = options.get('data_file')
    path = (Path(data_file) if data_file is not None else Path(root) / snapshot['file']).expanduser().resolve()
    checksum = file_hash(path)
    if checksum != snapshot['sha256']:
        raise ValueError(f'Require pinned canonical {name} source ({snapshot["sha256"]}); bytes differ')
    return path, checksum


def read_records(path):
    text = path.read_text(encoding='utf-8-sig')
    rows = json.loads(text) if text.lstrip().startswith('[') else [
        json.loads(line) for line in text.splitlines() if line.strip()
    ]
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError('Benchmark source must contain records')
    return rows


def validate_ids(tasks):
    ids = [str(task['task_id']) for task in tasks]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate benchmark task IDs')


def snapshot_record(name, path, checksum, tasks, warmup, **metadata):
    count = CATALOG[name]['snapshot']['count']
    if len(tasks) != count:
        raise ValueError(f'Expected all {count} canonical {name} tasks')
    validate_ids(tasks)
    return dict(
        benchmark=name, subset='full', evaluation_protocol=CATALOG[name]['protocol'],
        source_data_sha256=checksum, source_path=str(path), tasks=tasks,
        warmup_task=warmup, **metadata,
    )


def code_snapshot(name, path, checksum, tasks, warmup):
    return snapshot_record(
        name, path, checksum, tasks, warmup,
        order=f'all {len(tasks)} canonical records in source-file order',
        warmup_note='Separate unmeasured synthetic warmup.',
        interpretation='Development data, not an unseen holdout; standard tests only (no ET).',
    )


def science_snapshot(name, path, checksum, tasks, warmup, **extra):
    return snapshot_record(
        name, path, checksum, tasks, warmup,
        order='unchanged canonical source order; no sampling',
        warmup_note='Synthetic task, excluded from timing and accuracy',
        interpretation='Generated-answer evaluation; zero-shot DS1000/GPQA; sampler settings are bound separately',
        **extra,
    )
