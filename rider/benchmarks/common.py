"""Shared evaluation and generation adapter helpers."""
from concurrent.futures import ThreadPoolExecutor


def subset_for(tasks, values):
    subset = (values or {}).get('subset_record') or (values or {}).get('subset')
    if not isinstance(subset, dict):
        raise ValueError('Evaluation requires options["subset"] containing the exact loaded snapshot')
    if subset['tasks'] != tasks:
        raise ValueError('Evaluation tasks differ from snapshot')
    return subset


def ordered_map(function, tasks, texts, values=None):
    if len(tasks) != len(texts):
        raise ValueError('Task/answer count differs')
    workers = int((values or {}).get('workers', 8))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda pair: function(*pair), zip(tasks, texts)))


def row(task, result, **extra):
    if type(result.get('passed')) is not bool:
        raise ValueError('Scorer must return explicit Boolean verdict')
    return dict(result, task_id=str(task['task_id']), **extra)


def preflight_report(subset, rows, evaluator=None):
    return dict(
        benchmark=subset['benchmark'], tasks=len(subset['tasks']),
        source_sha256=subset['source_data_sha256'], protocol=subset['evaluation_protocol'],
        controls=[result['passed'] for result in rows], evaluator=evaluator,
        tokenizer_loaded=False, model_loaded=False, cuda_used=False,
    )


def generation_options(subset):
    return dict(suppress_end_acceptance=False, end_token_policy='legacy-v1')
