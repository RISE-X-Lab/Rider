"""Stdlib-only pinned model catalog, safe for CPU preflight."""
import json
from .. import CONFIG_ROOT
MODELS=json.loads(((CONFIG_ROOT / 'models.json')).read_text(encoding='utf-8'))


def rollback_divisor(model, options=None):
    options = options or {}
    value = options.get('rollback_divisor')
    if value is None and model == 'dream':
        value = options.get('dream_mu')
    if value is None:
        value = MODELS[model]['saber_recipe']['remask_divisor']
    if type(value) is not int or value < 1:
        raise ValueError('Rollback divisor must be a positive integer')
    return value
