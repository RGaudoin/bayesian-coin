"""Write tests/reference.js: per-step outputs of the Python classes on fixed flip sequences.

tests/check.html replays the same flips through docs/bayesian.js and compares. Fixed sequences
(not RNG draws) because numpy's and the browser's random streams can never be made to agree.
Run from the repo root: python tests/make_reference.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import betainc

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from utils import mk_coin  # noqa: E402

DEFAULT = dict(p_0=1, p_1=1, p_fair=1e6, p_noninf=1e-3, combine=True, beta_alpha=0.5, beta_beta=0.5)
rng = np.random.default_rng(0)  # only to build the fixed long sequence; stored verbatim below

CASES = [
    ('default combined: 20 heads, then tail, then mixed', {}, [1] * 20 + [0] + [1, 0, 0, 1, 1]),
    ('default flat: same flips', dict(combine=False), [1] * 20 + [0] + [1, 0, 0, 1, 1]),
    ('very informative Beta(1e6, 1e6), 30 heads', dict(beta_alpha=1e6, beta_beta=1e6), [1] * 30),
    ('small Beta(0.1, 0.2): reflection branch of lgamma', dict(beta_alpha=0.1, beta_beta=0.2, p_fair=1),
     [0, 0, 1, 0, 0, 0, 1, 0]),
    ('long run: 10,000 flips at p = 0.6', dict(p_noninf=1), rng.binomial(1, 0.6, 10_000).tolist()),
    ('zero-weight one-sided (combined)', dict(p_0=0, p_1=0, p_fair=1, p_noninf=1), [1, 1, 0, 1]),
    ('zero weights (flat)', dict(p_0=0, p_1=3, p_fair=0, p_noninf=1, combine=False), [1, 1, 1, 0, 1]),
    ('contradiction: only one-sided priors, then both sides seen',
     dict(p_fair=0, p_noninf=0), [1, 1, 0, 1]),
    ('quantile jumps: default prior, 30 heads (fair weight crosses 0.9 and 0.1)', {}, [1] * 30),
    ('quantiles with a large Beta: Beta(1000, 1000) only, 2,000 flips at p = 0.45',
     dict(p_0=0, p_1=0, p_fair=0, p_noninf=1, beta_alpha=1000, beta_beta=1000),
     rng.binomial(1, 0.45, 2_000).tolist()),
    ('invalid: all weights zero', dict(p_0=0, p_1=0, p_fair=0, p_noninf=0), []),
    ('invalid: negative weight', dict(p_0=-1), []),
]
KEEP_EVERY = 100  # thin the long run's per-step records; short cases keep every step


def leaves(prior, w=1.0):
    """Flatten the hierarchy into (weight, point mass p0 | Beta(a, b)) leaves, as docs/bayesian.js does."""
    params = prior._params
    if 'logweights' in params:
        return [leaf for sub, lw, dead in zip(params['priors'], params['logweights'], params['is_zero'])
                for leaf in leaves(sub, 0.0 if dead else w * np.exp(lw))]
    if 'p0' in params:
        return [(w, params['p0'], None)]
    return [(w, params['alpha'], params['beta'])]


def quantile(leaf_list, q):
    """Smallest x with mixture CDF >= q; same bisection as the JS, with scipy's betainc for the Beta part."""
    def cdf(x):
        return sum(w * (betainc(a, b, x) if b is not None else float(x >= a)) for w, a, b in leaf_list if w)
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if cdf(mid) >= q else (mid, hi)
    return hi


def snapshot(step, coin):
    rec = {'step': step, 'isZero': bool(coin.is_zero),
           'logw': coin._params['logweights'].tolist()}
    inner = coin._params['priors'][0]
    if hasattr(inner, '_params') and 'logweights' in inner._params:
        rec['innerLogw'] = inner._params['logweights'].tolist()
    if not coin.is_zero:
        rec['mean'], rec['std'] = (float(x) for x in coin.stats(std=True))
        lv = leaves(coin)
        rec['q10'], rec['q90'] = quantile(lv, 0.1), quantile(lv, 0.9)
    return rec


out = []
for name, overrides, flips in CASES:
    args = {**DEFAULT, **overrides}
    case = {'name': name, 'args': args, 'flips': flips}
    try:
        coin = mk_coin(**args)
    except ValueError as e:
        case['error'] = str(e)
        out.append(case)
        continue
    steps = [snapshot(0, coin)]
    for i, f in enumerate(flips, 1):
        coin.update(np.array([f]))
        if len(flips) <= 100 or i % KEEP_EVERY == 0 or i == len(flips) or coin.is_zero:
            steps.append(snapshot(i, coin))
        if coin.is_zero:
            break
    case['steps'] = steps
    out.append(case)

# Python's json emits -Infinity, which is a valid JavaScript literal (we write JS, not JSON)
dest = Path(__file__).with_name('reference.js')
dest.write_text('const REFERENCE = ' + json.dumps(out) + ';\n')
print(f'wrote {dest} ({len(out)} cases)')
