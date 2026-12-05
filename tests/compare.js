// Replays each REFERENCE case through docs/bayesian.js and reports the largest deviations.
// Log weights are compared where finite (and must agree on which are -inf); mean/std directly.
'use strict';

function compareAll(reference) {
  const lines = [];
  let allOk = true;
  // Log weights get a looser tolerance: with Beta(1e6, 1e6) each lgamma is ~1e7, so double
  // precision leaves ~1e-9 absolute error in betaln differences (scipy uses asymptotics there).
  // 1e-7 in a log weight is a 1e-7 relative error in the weight, far below display precision.
  const TOL_LOGW = 1e-7, TOL = 1e-9;
  // Quantiles: both sides bisect 40 times (resolution ~1e-12), but a CDF value differing by
  // rounding right at a threshold can flip one bisection step; 1e-9 is still invisible
  const TOL_Q = 1e-9;

  for (const c of reference) {
    const a = c.args;
    let coin;
    try {
      coin = mkCoin(a.p_0, a.p_1, a.p_fair, a.p_noninf, a.combine, a.beta_alpha, a.beta_beta);
    } catch (e) {
      const ok = c.error !== undefined;
      allOk = allOk && ok;
      lines.push(`${ok ? 'OK  ' : 'FAIL'} ${c.name}: JS error "${e.message}" | Python ${c.error ? `error "${c.error}"` : 'no error'}`);
      continue;
    }
    if (c.error !== undefined) {
      allOk = false;
      lines.push(`FAIL ${c.name}: Python error "${c.error}", JS none`);
      continue;
    }

    let dLogw = 0, dStat = 0, dQ = 0, infMismatch = 0;
    const cmpLogw = (js, py) => js.forEach((x, i) => {
      if (py[i] === -Infinity || x === -Infinity) { if (x !== py[i]) infMismatch++; }
      else dLogw = Math.max(dLogw, Math.abs(x - py[i]));
    });

    let k = 0, step = 0;
    const check = (rec) => {
      if (coin.isZero !== rec.isZero) infMismatch++;
      cmpLogw(coin.logw, rec.logw);
      if (rec.innerLogw) cmpLogw(coin.priors[0].logw, rec.innerLogw);
      if (!rec.isZero) {
        const [m, v] = coin.stats();
        dStat = Math.max(dStat, Math.abs(m - rec.mean), Math.abs(Math.sqrt(v) - rec.std));
        const lv = coin.leaves();
        dQ = Math.max(dQ, Math.abs(mixtureQuantile(lv, 0.1) - rec.q10), Math.abs(mixtureQuantile(lv, 0.9) - rec.q90));
      }
    };
    check(c.steps[k++]);
    for (const f of c.flips) {
      if (k >= c.steps.length) break;
      coin.update(f, 1 - f);
      step++;
      if (c.steps[k].step === step) check(c.steps[k++]);
    }

    const ok = dLogw < TOL_LOGW && dStat < TOL && dQ < TOL_Q && infMismatch === 0 && k === c.steps.length;
    allOk = allOk && ok;
    const last = c.steps[c.steps.length - 1];
    lines.push(`${ok ? 'OK  ' : 'FAIL'} ${c.name}: max |d log w| = ${dLogw.toExponential(1)}, `
      + `max |d mean/std| = ${dStat.toExponential(1)}, max |d quantile| = ${dQ.toExponential(1)}, `
      + `-inf/ruled-out mismatches = ${infMismatch}`
      + (last.isZero ? ` (ruled out at flip ${last.step}, as in Python)` : ''));
  }
  lines.push(allOk ? 'ALL OK' : 'SOME FAILED');
  return lines;
}
