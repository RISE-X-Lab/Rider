"""Configurable delta groups; paired thresholds, no old-result lookup."""
import math
import re

def _number(value):
    return repr(float(value)).removesuffix('.0').replace('.', 'p')


def _validate_tau_pair(early,late):
    if (early,late)==(-1,-1):
        return
    if any(not math.isfinite(x) or not 0<=x<=1 for x in (early,late)):
        raise ValueError('Tau must be in [0,1], or use the complete -1:-1 unfiltered sentinel')


def method_name(stable_steps=3, check_interval=8, threshold_start=0,
                threshold_end=0.05, switch_progress=0.5):
    _validate_tau_pair(threshold_start,threshold_end)
    if (threshold_start,threshold_end)==(-1,-1):
        suffix='' if switch_progress==.5 else '_r'+_number(switch_progress)
        return f'caster_s{stable_steps}t{check_interval}'+suffix
    if (stable_steps, check_interval, threshold_start, switch_progress) == (3, 8, 0, 0.5):
        aliases = {0: 'pmax_s3t8_tau0', 0.02: 'pmax_s3t8_late002', 0.05: 'pmax_s3t8_late005'}
        if threshold_end in aliases:
            return aliases[threshold_end]
    return (f'pmax_s{stable_steps}t{check_interval}_a{_number(threshold_start)}'
            f'_b{_number(threshold_end)}_r{_number(switch_progress)}')


def method_spec(method):
    if method in ('saber','llada'):
        return dict(native=True,stable_steps=3,check_interval=1,threshold_rollback=False,
            threshold_start=0.0,threshold_end=0.0,switch_progress=0.5,
            delta_basis='pmax' if method=='saber' else 'none')
    original=re.fullmatch(r'caster_s([1-9][0-9]*)t([1-9][0-9]*)(?:_r([0-9ep+\-]+))?',method)
    if original:
        s,t,r=original.groups()
        progress=float(r.replace('p','.')) if r is not None else .5
        if not math.isfinite(progress) or not 0<=progress<=1:
            raise ValueError('Switch progress must be finite in [0,1]')
        # -1 is a CLI sentinel, not a numeric filter. Frozen config keeps valid
        # inactive thresholds. The delta basis still selects the ranking rule.
        return dict(native=False,stable_steps=int(s),check_interval=int(t),
            threshold_rollback=False,threshold_start=0.0,threshold_end=0.0,
            switch_progress=progress,delta_basis='pmax')
    spec = dict(native=False, stable_steps=3, check_interval=8, threshold_rollback=True,
                threshold_start=0.0, threshold_end=0.05, switch_progress=0.5,
                delta_basis='pmax')
    aliases={'pmax_s3t8_tau0': 0.0,'pmax_s3t8_late002': 0.02,'pmax_s3t8_late005': 0.05}
    if method in aliases:
        spec['threshold_end']=aliases[method]
    else:
        match=re.fullmatch(r'pmax_s([1-9][0-9]*)t([1-9][0-9]*)_a([0-9ep+\-]+)_b([0-9ep+\-]+)_r([0-9ep+\-]+)',method)
        if not match:
            raise ValueError(f'Unknown method: {method}')
        s, t, a, b, r = match.groups()
        try:
            values = [float(value.replace('p', '.')) for value in (a, b, r)]
        except ValueError as exc:
            raise ValueError(f'Invalid threshold method: {method}') from exc
        if any(not math.isfinite(value) or not 0 <= value <= 1 for value in values):
            raise ValueError('Thresholds and switch progress must be finite in [0, 1]')
        spec.update(stable_steps=int(s), check_interval=int(t), threshold_start=values[0],
                    threshold_end=values[1], switch_progress=values[2])
    return spec

