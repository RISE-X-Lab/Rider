"""DS-1000 data loading, prompts, and official execution scoring."""
from .. import CATALOG
from ..common import generation_options, ordered_map, preflight_report, row
from ..datasets import read_records, science_snapshot, snapshot_file

NAME = 'ds1000'
WARMUP = dict(
    task_id='synthetic-warmup-add',
    prompt='Write code that sets result to 2 + 3.\nBEGIN SOLUTION\n<code>\n',
    metadata=dict(library='synthetic'), reference_code='result = 2 + 3',
    code_context='def test_execution(code):\n    ns={}\n    exec(code,ns)\n    assert ns["result"]==5\n',
)


def default_options():
    return dict(CATALOG[NAME]['default_options'])


def load(root, options=None):
    path, checksum = snapshot_file(NAME, root, options or {})
    tasks = [
        dict(task_id=str(record['metadata']['problem_id']), prompt=record['prompt'],
             metadata=record['metadata'], code_context=record['code_context'],
             reference_code=record['reference_code'])
        for record in read_records(path)
    ]
    for task in tasks:
        if not all(isinstance(task[key], str) and task[key]
                   for key in ('prompt', 'code_context', 'reference_code')):
            raise ValueError('DS-1000 requires official prompt, context and reference')
        if 'def test_execution(' not in task['code_context']:
            raise ValueError('DS-1000 execution test missing')
    snapshot = science_snapshot(NAME, path, checksum, tasks, WARMUP)
    if [task['task_id'] for task in tasks] != list(map(str, range(len(tasks)))):
        raise ValueError('DS-1000 official problem order differs')
    return snapshot


def messages(task, options=None):
    content = ('Complete the following data-science coding task. Return only the missing Python code '
               'for the solution region, without explanations or Markdown fences.\n\n' + task['prompt'])
    return [dict(role='user', content=content)], ''


def postprocess(code):
    """Apply the official DS-1000 solution extraction."""
    code = code.split('</code>')[0]
    code = code.replace('```python', '')
    code = code.split('```')[0]
    code = code.split('\nEND SOLUTION')[0]
    return code.replace('<code>', '')


def preflight(subset, options=None):
    from . import evaluator

    identity = evaluator.evaluator_identity()
    controls = evaluator.controls(identity, subset['tasks'])['results']
    return preflight_report(subset, controls, identity)


def evaluate(tasks, texts, options=None):
    from . import evaluator

    identity = evaluator.evaluator_identity()
    timeout = (options or {}).get('test_timeout', default_options()['test_timeout'])

    def check(task, text):
        return row(task, evaluator.check(task, postprocess(text), timeout, identity))

    return ordered_map(check, tasks, texts, options)
