// Bayesian coin maths: browser port of src/bayesian_coin.py and mk_coin in src/utils.py.
// Weights live in log space throughout so that e.g. 10^6 : 0.001 priors and long runs stay stable.
// Checked against the Python classes by tests/make_reference.py + tests/check.html.
'use strict';

// Lanczos approximation (g = 7, 9 coefficients): ~15 significant digits for z >= 0.5.
// Below 0.5 use the reflection formula, as Beta parameters may legitimately be < 0.5.
const LANCZOS_G = 7;
const LANCZOS_C = [
  0.99999999999980993, 676.5203681218851, -1259.1392167224028,
  771.32342877765313, -176.61502916214059, 12.507343278686905,
  -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7,
];

function lgamma(z) {
  if (z < 0.5) {
    // Gamma(z) Gamma(1-z) = pi / sin(pi z); only 0 < z < 0.5 arises here, so sin > 0
    return Math.log(Math.PI / Math.sin(Math.PI * z)) - lgamma(1 - z);
  }
  z -= 1;
  let x = LANCZOS_C[0];
  for (let i = 1; i < LANCZOS_C.length; i++) x += LANCZOS_C[i] / (z + i);
  const t = z + LANCZOS_G + 0.5;
  return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(x);
}

function betaln(a, b) {
  return lgamma(a) + lgamma(b) - lgamma(a + b);
}

// Regularised incomplete beta I_x(a, b), i.e. the Beta(a, b) CDF: continued fraction (modified
// Lentz), applied on the side of the mean where it converges fast (Numerical Recipes, 6.4).
function betaCF(a, b, x) {
  const TINY = 1e-300;
  let c = 1, d = 1 - (a + b) * x / (a + 1);
  if (Math.abs(d) < TINY) d = TINY;
  d = 1 / d;
  let h = d;
  // Iterations grow like sqrt(min(a, b)); 1e5 covers Beta(1e6, 1e6) plus long runs
  for (let m = 1; m <= 100000; m++) {
    const m2 = 2 * m;
    let aa = m * (b - m) * x / ((a - 1 + m2) * (a + m2));
    d = 1 + aa * d; if (Math.abs(d) < TINY) d = TINY;
    c = 1 + aa / c; if (Math.abs(c) < TINY) c = TINY;
    d = 1 / d; h *= d * c;
    aa = -(a + m) * (a + b + m) * x / ((a + m2) * (a + 1 + m2));
    d = 1 + aa * d; if (Math.abs(d) < TINY) d = TINY;
    c = 1 + aa / c; if (Math.abs(c) < TINY) c = TINY;
    d = 1 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) < 1e-15) break;
  }
  return h;
}

function betaInc(x, a, b) {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  const front = Math.exp(a * Math.log(x) + b * Math.log1p(-x) - betaln(a, b));
  return x < (a + 1) / (a + b + 2)
    ? front * betaCF(a, b, x) / a
    : 1 - front * betaCF(b, a, 1 - x) / b;
}

// Posterior quantiles of the whole hierarchy. Flattened to leaves with overall weights, the CDF is
//   F(x) = sum_delta w * [x >= p0]  +  sum_beta w * I_x(a, b),
// monotone with jumps at the point masses, so bisection finds the smallest x with F(x) >= q. At a
// jump the quantile is the point mass itself: e.g. while w_fair > 0.9 the 10-90% interval is [0.5, 0.5].
function mixtureCdf(leaves, x) {
  let F = 0;
  for (const l of leaves) {
    if (!l.w) continue;
    F += l.w * ('p' in l ? (x >= l.p ? 1 : 0) : betaInc(x, l.a, l.b));
  }
  return F;
}

function mixtureQuantile(leaves, q) {
  let lo = 0, hi = 1;
  for (let i = 0; i < 40; i++) { // 2^-40 ~ 1e-12, far below plotting resolution
    const mid = 0.5 * (lo + hi);
    if (mixtureCdf(leaves, mid) >= q) hi = mid; else lo = mid;
  }
  return hi;
}

// Each prior exposes: isZero (ruled out), lognorm (log marginal likelihood of all evidence so
// far), update(ones, zeros), stats() -> [mean, variance] and leaves(w) -> its point masses and
// Beta distributions with overall weights (fixed order; w = 0 once ruled out).

class BetaPrior {
  constructor(alpha, beta) {
    this.alpha0 = alpha;
    this.beta0 = beta;
    this.alpha = alpha;
    this.beta = beta;
    this.isZero = false; // a Beta prior can never be ruled out
    this.lognorm = 0;
  }

  update(ones, zeros) {
    this.alpha += ones;
    this.beta += zeros;
    this.lognorm = betaln(this.alpha, this.beta) - betaln(this.alpha0, this.beta0);
  }

  stats() {
    const s = this.alpha + this.beta;
    const mean = this.alpha / s;
    return [mean, (mean * this.beta / s) / (s + 1)];
  }

  leaves(w = 1) { return [{ w, a: this.alpha, b: this.beta }]; }
}

class DeltaPrior {
  constructor(p0) {
    this.p0 = p0;
    this.ones = 0;
    this.zeros = 0;
    this.isZero = false;
    this.lognorm = 0;
  }

  update(ones, zeros) {
    this.ones += ones;
    this.zeros += zeros;
    if ((this.p0 === 0 && this.ones > 0) || (this.p0 === 1 && this.zeros > 0)) {
      this.isZero = true;
      this.lognorm = -Infinity;
      return;
    }
    // Skip the 0 * log(0) term for p0 = 0 or 1: those flips have not occurred
    this.lognorm = (this.ones ? this.ones * Math.log(this.p0) : 0)
                 + (this.zeros ? this.zeros * Math.log(1 - this.p0) : 0);
  }

  stats() {
    return [this.p0, 0];
  }

  leaves(w = 1) { return [{ w, p: this.p0 }]; }
}

class CompoundPrior {
  // weights: unnormalised, non-negative. A zero weight excludes that sub-prior from the start,
  // exactly like one ruled out by evidence (otherwise an all-zero sub-mixture normalises 0/0).
  constructor(weights, priors, names) {
    this.priors = priors;
    this.names = names;
    this.excluded = weights.map(w => w === 0);
    this.logw0 = weights.map(Math.log);
    this._refreshMask();
    if (this.isZero) {
      this._setImpossible();
      return;
    }
    this._updateWeights();
    this.logw0 = this.logw.slice(); // normalised prior weights; lognorm is now 0
    this.lognorm = 0;
  }

  _refreshMask() {
    this.dead = this.priors.map((p, i) => p.isZero || this.excluded[i]);
    this.isZero = this.dead.every(Boolean);
  }

  _setImpossible() {
    this.logw = this.priors.map(() => -Infinity);
    this.lognorm = -Infinity;
  }

  // Bayes' rule in log space: log w_i = log w0_i + lognorm_i - logsumexp(...)
  _updateWeights() {
    const raw = this.priors.map((p, i) => this.dead[i] ? -Infinity : this.logw0[i] + p.lognorm);
    const max = Math.max(...raw.filter((_, i) => !this.dead[i]));
    let sum = 0;
    raw.forEach((lw, i) => { if (!this.dead[i]) sum += Math.exp(lw - max); });
    const logsum = Math.log(sum);
    this.logw = raw.map((lw, i) => this.dead[i] ? -Infinity : lw - max - logsum);
    this.lognorm = max + logsum;
  }

  update(ones, zeros) {
    this.priors.forEach((p, i) => { if (!this.dead[i]) p.update(ones, zeros); });
    this._refreshMask();
    if (this.isZero) this._setImpossible(); // callers must check isZero
    else this._updateWeights();
  }

  // Law of total variance: Var = E[Var | component] + Var(E[. | component])
  stats() {
    let m = 0, m2 = 0, v = 0;
    this.priors.forEach((p, i) => {
      if (this.dead[i]) return;
      const w = Math.exp(this.logw[i]);
      const [mi, vi] = p.stats();
      m += w * mi;
      m2 += w * mi * mi;
      v += w * vi;
    });
    return [m, v + (m2 - m * m)];
  }

  leaves(w = 1) {
    return this.priors.flatMap((p, i) => p.leaves(this.dead[i] ? 0 : w * Math.exp(this.logw[i])));
  }
}

// Mirrors mk_coin: always tails, always heads, fair and unknown bias (Beta); with combine the two
// one-sided deltas are nested under a single "One-sided" sub-mixture.
function mkCoin(p0, p1, pFair, pUnknown, combine = true, alpha = 0.5, beta = 0.5) {
  const ws = [p0, p1, pFair, pUnknown];
  if (!ws.every(Number.isFinite) || !Number.isFinite(alpha) || !Number.isFinite(beta)) {
    throw new Error('All prior settings must be numbers');
  }
  if (Math.min(...ws) < 0) throw new Error('Prior weights must be non-negative');
  if (alpha <= 0 || beta <= 0) throw new Error('Beta parameters must be positive');

  const tails = new DeltaPrior(0), heads = new DeltaPrior(1);
  const fair = new DeltaPrior(0.5), unknown = new BetaPrior(alpha, beta);
  const coin = combine
    ? new CompoundPrior(
        [p0 + p1, pFair, pUnknown],
        [new CompoundPrior([p0, p1], [tails, heads], ['Always tails', 'Always heads']), fair, unknown],
        ['One-sided', 'Fair', 'Unknown'])
    : new CompoundPrior(
        [p0, p1, pFair, pUnknown],
        [tails, heads, fair, unknown],
        ['Always tails', 'Always heads', 'Fair', 'Unknown']);
  if (coin.isZero) throw new Error('Invalid prior: all weights are zero');
  return coin;
}
