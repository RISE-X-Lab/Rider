"""LiveCodeBench release_v1 prompts and official execution."""
from .. import CATALOG
from ..common import generation_options, ordered_map, preflight_report, row, subset_for
from . import evaluator, prefill, prompts
from .data import NAME, hydrate_tasks, load

DEFAULT_OPTIONS = CATALOG[NAME]['default_options']


def model_protocols(options, models):
    """Assign the paper's fixed prompt/extraction pair to each backbone."""
    protocols = {}
    for model in models:
        extraction = CATALOG[NAME]['model_protocols'][model]
        is_prefill = extraction == prefill.PROTOCOL['extraction_protocol']
        policy = prefill.PROTOCOL if is_prefill else {
            'prompt_protocol': 'historical-v1', 'extraction_protocol': 'historical-v1'}
        # Accept explicit declarations of the fixed protocol from older launchers.
        if any(key in options and options[key] != version for key, version in policy.items()):
            raise ValueError(f'LiveCodeBench requires paper prompt/extraction for {model}')
        key = model + '_protocol'
        if key in options and options[key] != policy['extraction_protocol']:
            raise ValueError(f'LiveCodeBench requires {key}={policy["extraction_protocol"]}')
        if is_prefill:
            protocols[model] = dict(policy)
    return protocols


def default_options():
    return dict(DEFAULT_OPTIONS)


def messages(task, options=None):
    policy = (options or {}).get('model_protocol', {})
    if policy.get('prompt_protocol') == prefill.PREFILL:
        return prefill.messages(task)
    context, _, trailing = prompts.livecodebench_doc_to_text(task)
    return context, trailing


def preflight(subset, options=None):
    options = options or {}
    identity = evaluator.evaluator_identity(options.get('lcb_repo', evaluator.DEFAULT_REPO))
    report = preflight_report(subset, evaluator.controls(identity)['results'], identity)
    policies = options.get('model_protocols')
    return dict(report, model_protocols=policies) if policies else report


def evaluate(tasks, texts, options=None):
    options = options or {}
    subset = subset_for(tasks, options)
    full = hydrate_tasks(subset)
    identity = evaluator.evaluator_identity(options.get('lcb_repo', evaluator.DEFAULT_REPO))
    policy = options.get('model_protocol', {})
    use_prefill = policy.get('prompt_protocol') == prefill.PREFILL

    def evaluate_one(task, text):
        code = (prefill.extract(text) if use_prefill
                else prompts.extract_livecodebench_answer(text, task))
        result = evaluator.check(task, code, options.get('test_timeout', 6), identity)
        return row(task, result, **policy) if use_prefill else row(task, result)

    return ordered_map(evaluate_one, full, texts, options)
