"""Lazy, CPU-only registry for the supported evaluation protocols."""
from importlib import import_module
import json
from .. import CONFIG_ROOT

CATALOG = json.loads((CONFIG_ROOT / 'benchmarks.json').read_text(encoding='utf-8'))
ALIASES = {'lcb': 'livecodebench', 'live_code_bench': 'livecodebench',
           'ds-1000': 'ds1000', 'ds_1000': 'ds1000'}


def names():
    return tuple(CATALOG)


def normalize_name(name):
    normalized = name.lower()
    return ALIASES.get(normalized, normalized)


def get(name):
    name = normalize_name(name)
    if name not in CATALOG:
        raise ValueError('Unknown benchmark: ' + name)
    return import_module(__name__ + '.' + name)
