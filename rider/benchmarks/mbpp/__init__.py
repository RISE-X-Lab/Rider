"""MBPP prompts, canonical records, and execution scoring."""
from .. import CATALOG
from ..common import generation_options, ordered_map, preflight_report, row
from ..datasets import code_snapshot, read_records, snapshot_file
from . import evaluator
from .vendor import prompts

NAME = 'mbpp'
WARMUP = dict(
    task_id='synthetic-warmup-add',
    prompt='Write a function add_two(a, b) that returns the sum of two integers.',
    test_list=['assert add_two(2, 3) == 5', 'assert add_two(-1, 1) == 0'],
    test_imports=[],
)


def default_options():
    return dict(CATALOG[NAME]['default_options'])


def validate_tasks(tasks):
    for task in tasks:
        if not isinstance(task.get('prompt'), str) or not task['prompt']:
            raise ValueError('Every task requires a nonempty prompt')
        tests = task.get('test_list')
        if not isinstance(tests, list) or not tests or any(not isinstance(test, str) for test in tests):
            raise ValueError('MBPP requires nonempty test_list')


def load(root, options=None):
    path, checksum = snapshot_file(NAME, root, options or {})
    tasks = read_records(path)
    validate_tasks(tasks)
    return code_snapshot(NAME, path, checksum, tasks, WARMUP)


def messages(task, options=None):
    doc = dict(task, prompt=prompts.format_mbpp_problem(task['prompt'], task['test_list']))
    context, _, trailing = prompts.mbpp_doc_to_text(doc)
    return context, trailing


def preflight(subset, options=None):
    return preflight_report(subset, evaluator.controls())


def evaluate(tasks, texts, options=None):
    validate_tasks(tasks)
    docs = evaluator.prepare_documents(tasks)
    timeout = (options or {}).get('test_timeout', default_options()['test_timeout'])

    def check(task, text):
        completion = evaluator.extract_legacy(text, docs[str(task['task_id'])])
        program = evaluator.build_test_code(task, completion)
        result = evaluator.evaluate_program(task['task_id'], program, timeout=timeout)
        return row(task, result, completion=completion)

    with evaluator.evaluation_workspace():
        return ordered_map(check, tasks, texts, options)
