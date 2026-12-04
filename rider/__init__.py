"""Rider decoding and benchmark evaluation."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = ROOT / 'configs'
DEFAULT_BENCHMARK_ROOT = ROOT / 'datasets'
DEFAULT_MODEL_ROOT = ROOT / 'models'
DEFAULT_EVALUATOR_ROOT = Path.home() / '.cache/rider/evaluators'
__version__ = '4.0.0'


def evaluator_path(relative):
    configured = os.environ.get('RIDER_EVALUATOR_ROOT') or os.environ.get('RACER_EVALUATOR_ROOT')
    if configured:
        return Path(configured).expanduser() / relative

    path = DEFAULT_EVALUATOR_ROOT / relative
    previous = Path.home() / '.cache/racer/evaluators' / relative
    return previous if not path.exists() and previous.exists() else path
