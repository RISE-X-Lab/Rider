"""Validate the LiveCodeBench snapshot and keep tests out of model inputs."""
import json
import os
from pathlib import Path

from .. import CATALOG
from ..datasets import code_snapshot, read_records, snapshot_file, validate_ids
from ...runtime.storage import file_hash
from .cases import evaluation_sample

NAME = 'livecodebench'
WARMUP = dict(
    task_id='synthetic-warmup-lcb-add', question_id='synthetic-warmup-lcb-add',
    question_content='Read two integers from standard input and print their sum.', starter_code='',
    public_test_cases='[{"input":"2 3\\n","output":"5\\n","testtype":"stdin"}]',
    private_test_cases='[]', metadata='{"func_name":null}',
)


def read_tasks(path):
    tasks = []
    for record in read_records(path):
        question_id = record.get('question_id')
        if question_id is None or not isinstance(record.get('question_content'), str) or not record['question_content']:
            raise ValueError('LiveCodeBench requires question_id and question_content')
        if 'task_id' in record and str(record['task_id']) != str(question_id):
            raise ValueError('LiveCodeBench task_id conflicts with question_id')
        if 'public_test_cases' in record or 'private_test_cases' in record:
            sample = json.loads(evaluation_sample(record)['input_output'])
            if not sample['inputs'] or len(sample['inputs']) != len(sample['outputs']):
                raise ValueError('LiveCodeBench public/private test inputs and outputs are empty or mismatched')
        tasks.append(dict(record, task_id=str(question_id)))
    validate_ids(tasks)
    return tasks


def compact(task):
    return dict(
        task_id=task['task_id'], question_id=task['question_id'],
        question_content=task['question_content'], starter_code=task.get('starter_code', ''),
    )


def load(root, options=None):
    path, checksum = snapshot_file(NAME, root, options or {})
    tasks = [compact(task) for task in read_tasks(path)]
    return code_snapshot(NAME, path, checksum, tasks, WARMUP)


def hydrate_tasks(subset, data_file=None):
    """Reload tests for CPU scoring, with a fresh check of bytes and task order."""
    path = Path(data_file or os.environ.get('LCB_DATA_FILE') or subset['source_path']).expanduser().resolve()
    snapshot = CATALOG[NAME]['snapshot']
    if subset['source_data_sha256'] != snapshot['sha256'] or file_hash(path) != snapshot['sha256']:
        raise ValueError('External canonical LCB test source hash differs')
    tasks = read_tasks(path)
    if len(tasks) != snapshot['count']:
        raise ValueError('External LCB test count differs')
    canonical = subset.get('canonical_tasks', subset['tasks'])
    if [compact(task) for task in tasks] != canonical:
        raise ValueError('External LCB prompt fields or question order differ')
    if 'canonical_tasks' not in subset:
        return tasks
    ids = {str(task['task_id']) for task in subset['tasks']}
    selected = [task for task in tasks if str(task['task_id']) in ids]
    if [compact(task) for task in selected] != subset['tasks']:
        raise ValueError('Selected task metadata differs from canonical source order')
    return selected
