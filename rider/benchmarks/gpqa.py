"""GPQA Main snapshot, fixed choice ordering, and exact-match scoring."""
import csv
import io
import random
import re

from . import CATALOG
from .common import generation_options, preflight_report, row
from .datasets import science_snapshot, snapshot_file

NAME = 'gpqa'
WARMUP = dict(task_id='synthetic-warmup-add', question='What is two plus three?',
              choices=['3', '4', '5', '6'], answer='C')


def default_options():
    return dict(CATALOG[NAME]['default_options'])


def read_tasks(path):
    rows = list(csv.DictReader(io.StringIO(path.read_text(encoding='utf-8-sig'))))
    tasks = []
    for index, row in enumerate(rows):
        # The same mapping is frozen for all methods. No explanations or
        # correctness markers are ever passed to the prompt renderer.
        options = [row['Correct Answer'], *(row[f'Incorrect Answer {i}'] for i in (1, 2, 3))]
        order = list(range(4))
        random.Random(42 + index).shuffle(order)
        tasks.append(dict(task_id=str(row['Record ID']), question=row['Question'],
            choices=[options[i] for i in order], answer='ABCD'[order.index(0)],
            choice_permutation=order, domain=row.get('High-level domain', '')))
    return tasks


def load(root, options=None):
    options = options or {}
    split = options.get('gpqa_subset', 'main')
    if split != 'main':
        raise ValueError('GPQA requires the canonical main split')
    path, checksum = snapshot_file(NAME, root, options)
    tasks = read_tasks(path)
    for task in tasks:
        if not isinstance(task['question'], str) or not task['question']:
            raise ValueError('Question missing')
        if len(task['choices']) != 4 or task['answer'] not in 'ABCD':
            raise ValueError('GPQA requires four choices and a bound letter')
    return science_snapshot(NAME, path, checksum, tasks, WARMUP, gpqa_subset=split, choice_shuffle_seed=42)


def messages(task, options=None):
    content = (task['question'] + '\n\n' + '\n'.join(f'{letter}. {choice}' for letter, choice in zip('ABCD', task['choices'])) +
                   '\n\nThink step by step, then put the final answer letter in \\boxed{A}, \\boxed{B}, \\boxed{C}, or \\boxed{D}.')
    return [dict(role='user', content=content)], ''


def extract_letter(text):
    values = re.findall(r'\\boxed\s*\{\s*(?:([ABCD])|\\(?:text|mathrm)\s*\{\s*([ABCD])\s*\})\s*\}', text)
    return (values[-1][0] or values[-1][1]) if values else None


def check_answer(task, text):
    actual = extract_letter(text)
    expected = task['answer']
    passed = actual is not None and actual == expected
    return dict(passed=passed, result='passed' if passed else 'failed', extracted_answer=actual,
                expected_answer=expected, parse_failed=actual is None, metric='exact_match')


def controls():
    task = dict(answer='C')
    rows = [check_answer(task, text) for text in (r'\boxed{C}', r'\boxed{A}', 'No final answer')]
    if [r['passed'] for r in rows] != [True, False, False]:
        raise RuntimeError('Exact-match controls failed')
    rows[-1]['result'] = 'parse failure'
    return rows


def preflight(subset, options=None):
    return preflight_report(subset, controls())


def evaluate(tasks, texts, options=None):
    return [row(task, check_answer(task, text)) for task, text in zip(tasks, texts)]
