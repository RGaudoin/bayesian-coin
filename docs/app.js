// Page logic for the browser version of app.py. Maths lives in bayesian.js.
'use strict';

const $ = id => document.getElementById(id);
const COLOURS = ['#e74c3c', '#9b59b6', '#3498db', '#2ecc71']; // same as the Dash app
// Guard against freezing the tab; 100k per run proved ample in testing (runs of ~140k flips done in 10k steps)
const MAX_STEPS_PER_RUN = 100000;
// Plotting, not simulating, is what slows long runs (~1M SVG points at 200k flips). Unless
// "plot every step" is ticked, show every step up to THIN_HEAD, then every k-th step so each
// line has ~THIN_TARGET points: a plot ~1000 px wide cannot show more anyway.
const THIN_HEAD = 2000, THIN_TARGET = 5000;

let sim; // { coin, settings, combine, names, logw[], mean[], std[], flips[], trueP[], heads, error }

function readPriorSettings() {
  return {
    p0: $('p-0').value.trim(), p1: $('p-1').value.trim(),
    pFair: $('p-fair').value.trim(), pUnknown: $('p-noninf').value.trim(),
    alpha: $('beta-alpha').value.trim(), beta: $('beta-beta').value.trim(),
    combine: $('combine').checked,
  };
}

function record(s) {
  const [m, v] = s.coin.stats();
  s.logw.push(s.coin.logw.slice());
  s.mean.push(m);
  s.std.push(Math.sqrt(v));
}

function reset() {
  const settings = readPriorSettings();
  // Empty or non-numeric fields become NaN, which mkCoin reports as an error
  const num = x => (x === '' ? NaN : Number(x));
  const s = { settings, combine: settings.combine, logw: [], mean: [], std: [], flips: [], trueP: [],
              heads: 0, error: null };
  try {
    s.coin = mkCoin(num(settings.p0), num(settings.p1), num(settings.pFair), num(settings.pUnknown),
                    settings.combine, num(settings.alpha), num(settings.beta));
    s.names = s.coin.names;
    record(s); // step 0 is the prior itself, so arms ruled out by the first flip stay visible
  } catch (e) {
    s.coin = null;
    s.names = [];
    s.error = `${e.message}. Fix the prior and reset.`;
  }
  sim = s;
  $('prior-note').hidden = true;
  render();
}

function readTrueP() {
  const p = Number($('true-prob').value);
  return Number.isFinite(p) ? Math.min(1, Math.max(0, p)) : null;
}

function run() {
  if (!sim.coin || sim.error) return;
  const n = Number($('n-steps').value);
  const p = readTrueP();
  const err = $('run-error');
  if (!Number.isInteger(n) || n <= 0) { err.textContent = 'Number of steps must be a positive whole number.'; err.hidden = false; return; }
  if (n > MAX_STEPS_PER_RUN) { err.textContent = `At most ${MAX_STEPS_PER_RUN.toLocaleString()} steps per run.`; err.hidden = false; return; }
  if (p === null) { err.textContent = 'True probability must be a number between 0 and 1.'; err.hidden = false; return; }
  err.hidden = true;

  for (let i = 0; i < n; i++) {
    const heads = Math.random() < p ? 1 : 0; // p = 0 never gives heads, p = 1 always does
    sim.coin.update(heads, 1 - heads);
    if (sim.coin.isZero) {
      // Only possible when all prior mass sits on hypotheses the data can rule out
      sim.error = `Flip ${sim.flips.length + 1} (${heads ? 'heads' : 'tails'}) contradicts the prior: `
                + 'every hypothesis is ruled out. Reset to continue.';
      break;
    }
    sim.flips.push(heads);
    sim.heads += heads;
    sim.trueP.push(p);
    record(sim);
  }
  render();
}

// Hierarchy of the model that is actually running (not of the unapplied checkbox state)
function renderHierarchy() {
  const leaf = t => `<li><span class="node leaf">${t}</span></li>`;
  const children = sim.combine
    ? `<li><span class="node branch">One-sided</span><ul>${leaf('p=0')}${leaf('p=1')}</ul></li>`
      + leaf('Fair (p=0.5)') + leaf('Unknown (Beta)')
    : leaf('p=0') + leaf('p=1') + leaf('Fair') + leaf('Beta');
  $('hierarchy').innerHTML = `<ul><li><span class="node root">Coin</span><ul>${children}</ul></li></ul>`;
}

// On phones a top-right legend collides with the title, so it moves below the plot there
const NARROW = window.matchMedia('(max-width: 800px)').matches;
const LAYOUT = {
  template: 'plotly_white',
  legend: NARROW
    ? { orientation: 'h', yref: 'container', yanchor: 'bottom', y: 0, xanchor: 'left', x: 0 }
    : { orientation: 'h', yanchor: 'bottom', y: 1.02, xanchor: 'right', x: 1 },
  margin: NARROW ? { l: 50, r: 10, t: 50, b: 110 } : { l: 60, r: 20, t: 60, b: 40 },
};
// The mode bar covers the titles on phones; dragging on a plot still zooms without it
const CONFIG = { responsive: true, displaylogo: false, displayModeBar: NARROW ? false : 'hover' };
const range = (n, start = 0) => Array.from({ length: n }, (_, i) => i + start);

// Steps (0 = prior) to plot, shared by all three plots. Thinned points are exact states, not
// averages; ruled-out points and changes of the true p are always kept so no event is lost.
function plotSteps(alive) {
  const n = sim.logw.length;
  if ($('plot-all').checked || n <= THIN_TARGET) return { idx: range(n), k: 1 };
  const k = Math.ceil((n - THIN_HEAD) / (THIN_TARGET - THIN_HEAD));
  const keep = new Set(range(THIN_HEAD));
  for (let s = THIN_HEAD; s < n; s += k) keep.add(s);
  keep.add(n - 1);
  alive.forEach(a => a.forEach((x, s) => { if (x && a[s + 1] === false) { keep.add(s); keep.add(s + 1); } }));
  sim.trueP.forEach((p, i) => { if (i > 0 && p !== sim.trueP[i - 1]) { keep.add(i); keep.add(i + 1); } });
  return { idx: [...keep].sort((a, b) => a - b), k };
}

function renderPlots() {
  const useLog = document.querySelector('input[name=scale]:checked').value === 'log';
  const alive = sim.names.map((_, j) => sim.logw.map(lw => lw[j] !== -Infinity));
  const { idx, k } = plotSteps(alive);
  const last = Math.max(1, sim.logw.length - 1);
  // Fixed range: markers would otherwise make Plotly pad the axis past step 0
  LAYOUT.xaxis = {
    title: { text: 'Step (flips seen; 0 = prior)'
                   + (k > 1 ? ` · 1 in ${k} steps shown beyond ${THIN_HEAD.toLocaleString()}` : '') },
    range: [0, last],
  };

  const weightTraces = sim.names.map((name, j) => ({
    x: idx,
    // Ruled-out arms are -inf in log space; null leaves a gap so the line simply ends
    y: idx.map(s => (!alive[j][s] ? (useLog ? null : 0) : useLog ? sim.logw[s][j] : Math.exp(sim.logw[s][j]))),
    mode: 'lines+markers', cliponaxis: false, name, line: { color: COLOURS[j % COLOURS.length], width: 2 },
    // Mark the last point before an arm is ruled out; an arm killed by the first flip
    // would otherwise be a single invisible point at step 0
    marker: { size: idx.map(s => (alive[j][s] && alive[j][s + 1] === false ? 8 : 0)) },
  }));
  Plotly.react('weights-plot', weightTraces, {
    ...LAYOUT, title: { text: 'Hypothesis Weights Over Time' },
    yaxis: { title: { text: useLog ? 'Log-weight' : 'Probability' } },
  }, CONFIG);

  const upper = idx.map(s => sim.mean[s] + sim.std[s]);
  const lower = idx.map(s => sim.mean[s] - sim.std[s]);
  // Flip-based series start at step 1; series index i holds step i + 1
  const flipIdx = idx.filter(s => s > 0);
  // A fresh object per plot: Plotly annotates the trace objects it is given
  const trueTrace = () => ({ x: flipIdx, y: flipIdx.map(s => sim.trueP[s - 1]), mode: 'lines',
                             name: 'True Probability', line: { color: '#e67e22', width: 2, dash: 'dash' } });
  Plotly.react('stats-plot', [
    { x: idx, y: idx.map(s => sim.mean[s]), mode: 'lines', name: 'Posterior Mean',
      line: { color: '#9b59b6', width: 2 } },
    { x: idx.concat(idx.slice().reverse()), y: upper.concat(lower.reverse()), fill: 'toself',
      fillcolor: 'rgba(155, 89, 182, 0.2)', line: { color: 'rgba(255,255,255,0)' }, name: 'Mean ± Std',
      hoverinfo: 'skip' },
    trueTrace(),
  ], { ...LAYOUT, title: { text: 'Posterior Statistics' },
       yaxis: { title: { text: 'Probability' }, range: [0, 1] } }, CONFIG);

  let cum = 0;
  const cumMean = sim.flips.map((f, i) => (cum += f) / (i + 1));
  Plotly.react('flips-plot', [
    { x: flipIdx, y: flipIdx.map(s => cumMean[s - 1]), mode: 'lines', name: 'Cumulative Mean', line: { color: '#1abc9c', width: 2 } },
    trueTrace(),
  ], { ...LAYOUT, title: { text: 'Observed Flips (Cumulative Mean)' },
       yaxis: { title: { text: 'Proportion Heads' }, range: [0, 1] } }, CONFIG);
}

function renderStats() {
  const box = $('current-stats');
  if (sim.error) {
    box.innerHTML = `<p class="error">${sim.error}</p>`;
    return;
  }
  const [mean, v] = sim.coin.stats();
  const w = sim.coin.logw.map(Math.exp);
  const rows = sim.names.map((name, j) => {
    let label = name;
    if (name === 'One-sided') {
      // After the first flip one arm is ruled out and the survivor holds all one-sided weight
      const inner = sim.coin.priors[0];
      const alive = inner.names.filter((_, i) => !inner.dead[i]);
      if (alive.length === 1) label += ` (${alive[0].toLowerCase()})`;
    }
    return `<p>${label}: ${w[j].toFixed(6)}</p>`;
  }).join('');
  const beta = sim.coin.priors[sim.coin.priors.length - 1];
  box.innerHTML = `
    <h4 style="margin:0 0 10px">Current State</h4>
    <p>Total steps: ${sim.flips.length} (${sim.heads} heads)</p>
    <p>Posterior mean: ${mean.toFixed(4)}</p>
    <p>Posterior std: ${Math.sqrt(v).toFixed(4)}</p>
    <hr><p><strong>Hypothesis probabilities:</strong></p>${rows}
    <hr><p><strong>Beta prior params:</strong></p>
    <p>α: ${beta.alpha.toFixed(1)}</p><p>β: ${beta.beta.toFixed(1)}</p>
    ${sim.flips.length ? '' : '<p class="hint">Set the true probability and press Run Steps.</p>'}`;
}

function render() {
  $('run-btn').disabled = !sim.coin || !!sim.error;
  renderHierarchy();
  renderPlots();
  renderStats();
}

// Flag unapplied prior edits instead of resetting automatically, so a stray edit never wipes the run
function checkPriorChanged() {
  const now = readPriorSettings();
  $('prior-note').hidden = Object.keys(now).every(k => now[k] === sim.settings[k]);
}

document.querySelectorAll('[data-prior]').forEach(el => el.addEventListener('input', checkPriorChanged));
$('reset-btn').addEventListener('click', reset);
$('run-btn').addEventListener('click', run);
document.querySelectorAll('input[name=scale]').forEach(el => el.addEventListener('change', renderPlots));
$('plot-all').addEventListener('change', renderPlots);

// Slider for quick choices, text box for exact values; each keeps the other in sync
$('true-prob-slider').addEventListener('input', e => { $('true-prob').value = e.target.value; });
$('true-prob').addEventListener('change', () => {
  const p = readTrueP();
  if (p !== null) $('true-prob-slider').value = p;
});

document.querySelectorAll('.tabs button').forEach(btn => btn.addEventListener('click', () => {
  document.querySelectorAll('.tabs button').forEach(b => b.setAttribute('aria-selected', b === btn));
  document.querySelectorAll('[data-panel]').forEach(sec => { sec.hidden = sec.id !== btn.dataset.tab; });
  // Plotly cannot size plots while hidden; resize once they are visible again
  if (btn.dataset.tab === 'simulation') ['weights-plot', 'stats-plot', 'flips-plot'].forEach(id => Plotly.Plots.resize(id));
}));

reset();

// Zooming or panning one plot moves the other two to the same steps (they share the step axis)
const PLOTS = ['weights-plot', 'stats-plot', 'flips-plot'];
let syncing = false;
PLOTS.forEach(id => $(id).on('plotly_relayout', ev => {
  if (syncing) return;
  let r;
  if (ev['xaxis.range[0]'] !== undefined) r = [ev['xaxis.range[0]'], ev['xaxis.range[1]']];
  else if (ev['xaxis.range']) r = ev['xaxis.range'];
  else if (ev['xaxis.autorange']) r = LAYOUT.xaxis.range; // double-click: back to the full run
  else return;
  syncing = true;
  Promise.all(PLOTS.filter(o => o !== id).map(o => Plotly.relayout(o, { 'xaxis.range': r })))
    .finally(() => { syncing = false; });
}));
