"""Public experiment names; no inference or benchmark dependencies."""
from dataclasses import dataclass, asdict
import math
import re

MODELS = ('llada', 'dream', 'diffucoder')
ALIASES = {'llada-8b-instruct':'llada','dream-7b':'dream','diffucoder-7b':'diffucoder'}


@dataclass(frozen=True)
class Group:
    name: str
    model: str
    algorithm: str
    stable_steps: int = 3
    check_interval: int = 8
    early: float = 0.
    late: float = 0.
    switch_progress: float = .5
    threshold_enabled: bool = False
    delta_basis: str = 'pmax'

    def to_dict(self):
        return asdict(self)


def normalize_model(name):
    name = name.lower()
    name = ALIASES.get(name,name)
    if name not in MODELS:
        raise ValueError('Unknown model alias: '+name)
    return name


def number(value):
    result=float(value.replace('p','.'))
    if not math.isfinite(result) or not 0<=result<=1:
        raise ValueError('a/b/r values must be finite in [0,1]')
    return result


def parse_group(value):
    value=value.lower()
    for alias,canonical in ALIASES.items():
        if value==alias or value.startswith(alias+'_'):
            value=canonical+value[len(alias):]
            break
    if value in MODELS:
        return Group(value,value,'native',check_interval=1,delta_basis='none')
    m=re.fullmatch(r'(llada|dream|diffucoder)_saber',value)
    if m:return Group(value,m[1],'saber',check_interval=1)
    m = re.fullmatch(
        r'(llada|dream|diffucoder)_(caster|rider)_s([1-9][0-9]*)t([1-9][0-9]*)'
        r'(?:_a([0-9ep+\-]+)_b([0-9ep+\-]+)_r([0-9ep+\-]+)(?:_pmax)?)?',
        value,
    )
    if not m:
        raise ValueError('Invalid group: '+value)
    model, variant, s, t, a, b, r = m.groups()
    if a is None:
        if variant == 'rider':
            raise ValueError('Rider groups require early and late thresholds and switch progress')
        return Group(value, model, 'caster', int(s), int(t))
    # Thresholded Caster commands used by earlier releases resolve to Rider.
    name = f'{model}_rider_s{s}t{t}_a{a}_b{b}_r{r}_pmax'
    return Group(name, model, 'rider', int(s), int(t), number(a), number(b), number(r), True)


def select_groups(values):
    result=[parse_group(value) for value in values]
    if not result or len({g.name for g in result})!=len(result):
        raise ValueError('Groups must be nonempty and unique after alias normalization')
    return result
