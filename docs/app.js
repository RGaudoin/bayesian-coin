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

let sim; // { coin, settings, label, combine, names, logw[], mean[], std[], leafW[], flips[], trueP[], heads, error }
// 10% and 90% posterior quantiles for the interval band
const Q_LO = 0.1, Q_HI = 0.9;

// Field values exactly as typed, so a preset can be recognised again after a manual edit
const PRESETS = {
  composed: { label: 'Composed (default)', p0: '1', p1: '1', pFair: '1000000', pUnknown: '0.001',
              alpha: '0.5', beta: '0.5', combine: true },
  jeffreys: { label: 'Jeffreys only', p0: '0', p1: '0', pFair: '0', pUnknown: '1',
              alpha: '0.5', beta: '0.5', combine: true },
  // Beta(1000, 1000): sd 0.011, so 20 heads only move the mean to ~0.505 (looks like "exactly fair"),
  // yet it learns p = 0.49 within a few thousand flips; 1e4+ acts like a point mass at this scale
  informative: { label: 'Informative Beta(1000, 1000)', p0: '0', p1: '0', pFair: '0', pUnknown: '1',
                 alpha: '1000', beta: '1000', combine: true },
};
const FIELDS = { p0: 'p-0', p1: 'p-1', pFair: 'p-fair', pUnknown: 'p-noninf', alpha: 'beta-alpha', beta: 'beta-beta' };

// Earlier runs, drawn as faded mean lines so priors can be compared. Mean only: the hypotheses
// (weights) differ between priors, and bands would clutter the plot.
const MAX_OVERLAYS = 5;
const OVERLAY_COLOURS = ['#7f8c8d', '#2c3e50', '#16a085', '#c0392b', '#2980b9'];
let overlays = [], overlayCount = 0;
// Flips of the most recent run that had any, so Replay still works right after Clear
let lastRun = null;
let fullRange = [0, 1]; // step range of the whole run, set on each render
// Current zoom: null = initial view (whole run, probabilities 0..1); { x } = those steps, y fitted to them
let view = null;

function readPriorSettings() {
  const s = { combine: $('combine').checked };
  for (const [k, id] of Object.entries(FIELDS)) s[k] = $(id).value.trim();
  return s;
}

// Numeric comparison, so "1e6" still counts as the default preset's "1000000"
function presetKey(settings) {
  const same = p => p.combine === settings.combine
    && Object.keys(FIELDS).every(k => Number(p[k]) === Number(settings[k]) && settings[k] !== '');
  return Object.keys(PRESETS).find(k => same(PRESETS[k])) || 'custom';
}

function applyPreset(key) {
  const p = PRESETS[key];
  for (const [k, id] of Object.entries(FIELDS)) $(id).value = p[k];
  $('combine').checked = p.combine;
  checkPriorChanged();
}

function record(s) {
  const [m, v] = s.coin.stats();
  s.logw.push(s.coin.logw.slice());
  // Leaf weights only (a few numbers per step): the Beta parameters follow from the flips, so
  // quantiles can be computed later for just the plotted steps
  const leaves = s.coin.leaves();
  if (!s.leafTpl) s.leafTpl = leaves;
  s.leafW.push(leaves.map(l => l.w));
  s.mean.push(m);
  s.std.push(Math.sqrt(v));
}

// Keep the outgoing run as an overlay; empty runs (no flips) are not worth keeping
function archiveRun() {
  if (!sim || !sim.coin || !sim.flips.length) return;
  lastRun = runFlips();
  const n = sim.flips.length;
  overlays.push({ label: `${sim.label} · ${n.toLocaleString()} flip${n === 1 ? '' : 's'}`, mean: sim.mean,
                  colour: OVERLAY_COLOURS[overlayCount++ % OVERLAY_COLOURS.length] });
  if (overlays.length > MAX_OVERLAYS) overlays.shift();
}

function reset() {
  archiveRun();
  const settings = readPriorSettings();
  // Empty or non-numeric fields become NaN, which mkCoin reports as an error
  const num = x => (x === '' ? NaN : Number(x));
  const key = presetKey(settings);
  const s = { settings, label: key === 'custom' ? 'Custom prior' : PRESETS[key].label, combine: settings.combine,
              logw: [], mean: [], std: [], leafW: [], leafTpl: null, qCache: new Map(), flips: [], trueP: [],
              heads: 0, error: null };
  try {
    s.coin = mkCoin(num(settings.p0), num(settings.p1), num(settings.pFair), num(settings.pUnknown),
                    settings.combine, num(settings.alpha), num(settings.beta));
    s.names = s.coin.names;
    record(s); // step 0 is the prior itself, so arms ruled out by the first flip stay visible
  } catch (e) {
    s.coin = null;
    s.names = [];
    s.error = `${e.message}. Fix the prior and run again.`;
  }
  sim = s;
  $('prior-note').hidden = true;
  render();
}

function readTrueP() {
  const p = Number($('true-prob').value);
  return Number.isFinite(p) ? Math.min(1, Math.max(0, p)) : null;
}

// Run uses whatever prior is set: same settings continue the run, changed ones start a new run
// (the old one becomes a dotted line), so no separate Reset step is needed
function run() {
  const n = Number($('n-steps').value);
  const p = readTrueP();
  const err = $('run-error');
  if (!Number.isInteger(n) || n <= 0) { err.textContent = 'Number of steps must be a positive whole number.'; err.hidden = false; return; }
  if (n > MAX_STEPS_PER_RUN) { err.textContent = `At most ${MAX_STEPS_PER_RUN.toLocaleString()} steps per run.`; err.hidden = false; return; }
  if (p === null) { err.textContent = 'True probability must be a number between 0 and 1.'; err.hidden = false; return; }
  err.hidden = true;
  if (priorChanged()) reset();
  if (!sim.coin || sim.error) return;

  for (let i = 0; i < n; i++) {
    // p = 0 never gives heads, p = 1 always does
    if (!step(Math.random() < p ? 1 : 0, p)) break;
  }
  render();
}

// Feed one flip to the running prior; false once the evidence has ruled out every hypothesis
function step(heads, p) {
  sim.coin.update(heads, 1 - heads);
  if (sim.coin.isZero) {
    // Only possible when all prior mass sits on hypotheses the data can rule out
    sim.error = `Flip ${sim.flips.length + 1} (${heads ? 'heads' : 'tails'}) contradicts the prior: `
              + 'every hypothesis is ruled out. Change the prior and run again, or Clear.';
    return false;
  }
  sim.flips.push(heads);
  sim.heads += heads;
  sim.trueP.push(p);
  record(sim);
  return true;
}

// Same flips, current prior settings: compares priors on identical evidence, so differences are
// down to the prior and not to luck (random runs would otherwise differ flip by flip)
// A replay cut short by a contradiction keeps its full source, so the next replay sees all of it;
// otherwise the run's own flips (a replayed source plus any steps run after it)
function runFlips() {
  const own = { flips: sim.flips, trueP: sim.trueP };
  return sim.source && sim.source.flips.length > own.flips.length ? sim.source : own;
}

function replay() {
  const src = sim.flips.length || sim.source ? runFlips() : lastRun;
  if (!src) return;
  reset();
  sim.source = src;
  if (!sim.coin) return;
  for (let i = 0; i < src.flips.length; i++) if (!step(src.flips[i], src.trueP[i])) break;
  render();
}

// Hierarchy of the model that is actually running (not of the unapplied checkbox state)
// Zero-weight hypotheses (e.g. in the Beta-only presets) are greyed out: they take no part
function renderHierarchy() {
  const top = sim.coin ? sim.coin.excluded : [];
  const inner = sim.coin && sim.combine ? sim.coin.priors[0].excluded : [];
  const off = x => (x ? ' off' : '');
  const leaf = (t, x) => `<li><span class="node leaf${off(x)}">${t}</span></li>`;
  const children = sim.combine
    ? `<li><span class="node branch${off(top[0])}">One-sided</span><ul>${leaf('p=0', top[0] || inner[0])}${leaf('p=1', top[0] || inner[1])}</ul></li>`
      + leaf('Fair (p=0.5)', top[1]) + leaf('Unknown (Beta)', top[2])
    : leaf('p=0', top[0]) + leaf('p=1', top[1]) + leaf('Fair', top[2]) + leaf('Beta', top[3]);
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
function strideSteps(n) {
  if ($('plot-all').checked || n <= THIN_TARGET) return { keep: new Set(range(n)), k: 1 };
  const k = Math.ceil((n - THIN_HEAD) / (THIN_TARGET - THIN_HEAD));
  const keep = new Set(range(THIN_HEAD));
  for (let s = THIN_HEAD; s < n; s += k) keep.add(s);
  keep.add(n - 1);
  return { keep, k };
}

function plotSteps(alive) {
  const { keep, k } = strideSteps(sim.logw.length);
  if (k === 1) return { idx: [...keep], k };
  alive.forEach(a => a.forEach((x, s) => { if (x && a[s + 1] === false) { keep.add(s); keep.add(s + 1); } }));
  sim.trueP.forEach((p, i) => { if (i > 0 && p !== sim.trueP[i - 1]) { keep.add(i); keep.add(i + 1); } });
  return { idx: [...keep].sort((a, b) => a - b), k };
}

// [10%, 90%] quantiles at step s, rebuilt from the stored leaf weights; cached, as history never changes
function intervalAt(s, cumHeads) {
  let q = sim.qCache.get(s);
  if (q) return q;
  const leaves = sim.leafTpl.map((l, i) => {
    const w = sim.leafW[s][i];
    if ('p' in l) return { w, p: l.p };
    const h = s ? cumHeads[s - 1] : 0; // Beta(a0 + heads, b0 + tails) after s flips
    return { w, a: l.a + h, b: l.b + (s - h) };
  });
  q = [mixtureQuantile(leaves, Q_LO), mixtureQuantile(leaves, Q_HI)];
  sim.qCache.set(s, q);
  return q;
}

// keepView: display toggles redraw without losing the zoom; new data (Run, Replay, ...) starts afresh
function renderPlots(keepView = false) {
  const useLog = document.querySelector('input[name=scale]:checked').value === 'log';
  const alive = sim.names.map((_, j) => sim.logw.map(lw => lw[j] !== -Infinity));
  const { idx, k } = plotSteps(alive);
  // Shared step axis covers the current run and any longer overlay
  const last = Math.max(1, sim.logw.length - 1, ...overlays.map(o => o.mean.length - 1));
  // Fixed range: markers would otherwise make Plotly pad the axis past step 0. A fresh axis object per
  // plot: Plotly writes zooms into the layout it is given, which would overwrite the shared full range.
  fullRange = [0, last];
  const xTitle = 'Step (flips seen; 0 = prior)'
               + (k > 1 ? ` · 1 in ${k} steps shown beyond ${THIN_HEAD.toLocaleString()}` : '');
  const xaxis = () => ({ title: { text: xTitle }, range: fullRange.slice() });

  const weightTraces = sim.names.map((name, j) => ({
    x: idx,
    // Ruled-out arms are -inf in log space; null leaves a gap so the line simply ends
    y: idx.map(s => (!alive[j][s] ? (useLog ? null : 0) : useLog ? sim.logw[s][j] : Math.exp(sim.logw[s][j]))),
    mode: 'lines+markers', cliponaxis: false, name, showlegend: !sim.coin.excluded[j], line: { color: COLOURS[j % COLOURS.length], width: 2 },
    // Mark the last point before an arm is ruled out; an arm killed by the first flip
    // would otherwise be a single invisible point at step 0
    marker: { size: idx.map(s => (alive[j][s] && alive[j][s + 1] === false ? 8 : 0)) },
  }));
  Plotly.react('weights-plot', weightTraces, {
    ...LAYOUT, xaxis: xaxis(), title: { text: 'Hypothesis Weights Over Time' },
    yaxis: { title: { text: useLog ? 'Log-weight' : 'Probability' } },
  }, CONFIG);

  let cum = 0;
  const cumHeads = sim.flips.map(f => (cum += f));
  // The sd band is symmetric by construction; the quantile interval follows the actual posterior,
  // e.g. no mass below 0.5 after a run of heads under the composed prior
  const useInterval = document.querySelector('input[name=band]:checked').value === 'interval';
  const band = useInterval ? idx.map(s => intervalAt(s, cumHeads)) : null;
  const upper = useInterval ? band.map(q => q[1]) : idx.map(s => sim.mean[s] + sim.std[s]);
  const lower = useInterval ? band.map(q => q[0]) : idx.map(s => sim.mean[s] - sim.std[s]);
  // Flip-based series start at step 1; series index i holds step i + 1
  const flipIdx = idx.filter(s => s > 0);
  // A fresh object per plot: Plotly annotates the trace objects it is given
  const trueTrace = () => ({ x: flipIdx, y: flipIdx.map(s => sim.trueP[s - 1]), mode: 'lines',
                             name: 'True Probability', line: { color: '#e67e22', width: 2, dash: 'dash' } });
  const overlayTraces = overlays.map(o => {
    const oi = [...strideSteps(o.mean.length).keep];
    return { x: oi, y: oi.map(s => o.mean[s]), mode: 'lines', name: o.label, opacity: 0.8,
             line: { color: o.colour, width: 1.5, dash: 'dot' } };
  });
  // With earlier runs the legend gets long, so it goes below the plot (as on phones), one row each
  const extra = overlays.length ? 22 * overlays.length + (NARROW ? 0 : 70) : 0;
  const statsLegend = overlays.length
    ? { orientation: 'h', yref: 'container', yanchor: 'bottom', y: 0, xanchor: 'left', x: 0 } : LAYOUT.legend;
  Plotly.react('stats-plot', [
    ...overlayTraces,
    { x: idx, y: idx.map(s => sim.mean[s]), mode: 'lines', name: `Posterior Mean · ${sim.label}`,
      line: { color: '#9b59b6', width: 2 } },
    { x: idx.concat(idx.slice().reverse()), y: upper.concat(lower.reverse()), fill: 'toself',
      fillcolor: 'rgba(155, 89, 182, 0.2)', line: { color: 'rgba(255,255,255,0)' }, name: useInterval ? '10–90% interval' : 'Mean ± 1 sd',
      hoverinfo: 'skip' },
    trueTrace(),
  ], { ...LAYOUT, xaxis: xaxis(), title: { text: 'Posterior Statistics' }, height: 300 + extra, legend: statsLegend,
       margin: { ...LAYOUT.margin, b: LAYOUT.margin.b + extra },
       yaxis: { title: { text: 'Probability' }, range: [0, 1] } }, CONFIG);
  $('stats-plot').style.height = `${300 + extra}px`;

  const cumMean = cumHeads.map((h, i) => h / (i + 1));
  Plotly.react('flips-plot', [
    { x: flipIdx, y: flipIdx.map(s => cumMean[s - 1]), mode: 'lines', name: 'Cumulative Mean', line: { color: '#1abc9c', width: 2 } },
    trueTrace(),
  ], { ...LAYOUT, xaxis: xaxis(), title: { text: 'Observed Flips (Cumulative Mean)' },
       yaxis: { title: { text: 'Proportion Heads' }, range: [0, 1] } }, CONFIG);
  if (keepView && view) zoomAll(view.x); else view = null;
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
    <p>10–90% interval: [${mixtureQuantile(sim.coin.leaves(), Q_LO).toFixed(4)}, ${mixtureQuantile(sim.coin.leaves(), Q_HI).toFixed(4)}]</p>
    <hr><p><strong>Hypothesis probabilities:</strong></p>${rows}
    <hr><p><strong>Beta prior params:</strong></p>
    <p>α: ${beta.alpha.toFixed(1)}</p><p>β: ${beta.beta.toFixed(1)}</p>
    ${sim.flips.length ? '' : '<p class="hint">Set the true probability and press Run Steps.</p>'}`;
}

function render() {
  // Blocked only while the shown error stands: a changed prior lets Run start afresh
  $('run-btn').disabled = (!sim.coin || !!sim.error) && !priorChanged();
  $('replay-btn').disabled = !sim.flips.length && !sim.source && !lastRun;
  renderHierarchy();
  renderPlots();
  renderStats();
}

function priorChanged() {
  const now = readPriorSettings();
  return !Object.keys(now).every(k => now[k] === sim.settings[k]);
}

// Edits take effect on the next Run or Replay; the note says so, so nothing changes behind the user's back
function checkPriorChanged() {
  if (!sim) return; // examples load presets before the first run exists
  $('prior-note').hidden = !priorChanged();
  $('preset').value = presetKey(readPriorSettings());
  $('run-btn').disabled = (!sim.coin || !!sim.error) && !priorChanged();
}

document.querySelectorAll('[data-prior]').forEach(el => el.addEventListener('input', checkPriorChanged));
$('replay-btn').addEventListener('click', replay);
$('run-btn').addEventListener('click', run);
document.querySelectorAll('input[name=scale], input[name=band]').forEach(el => el.addEventListener('change', () => renderPlots(true)));
$('plot-all').addEventListener('change', () => renderPlots(true));
$('preset').addEventListener('change', e => applyPreset(e.target.value));
// Clear: fresh start without dotted lines; the discarded run's flips stay available to Replay
$('clear-btn').addEventListener('click', () => {
  if (sim && sim.coin && sim.flips.length) lastRun = runFlips();
  overlays = []; overlayCount = 0; sim = null;
  reset();
});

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

// Each example: a list of actions. preset = load and reset; run = [true p, flips] (scripted, so not
// bound by the per-run cap); replay = load preset and replay the same flips; viewFrom = open the plots
// zoomed to that step onwards (y refits), so small late differences are visible
const EXAMPLES = {
  three: [{ preset: 'jeffreys' }, { run: [1, 30] }, { replay: 'informative' }, { replay: 'composed' }],
  recover: [{ preset: 'jeffreys' }, { run: [1, 20] }, { run: [0.5, 50] }, { replay: 'composed' }],
  nearly: [{ preset: 'informative' }, { run: [0.49, 200000] }, { replay: 'composed' }, { viewFrom: 1000 }],
};

function runExample(key) {
  // Start clean so the plot shows only this example's runs
  overlays = []; overlayCount = 0; lastRun = null; sim = null;
  let p = 0.5;
  for (const a of EXAMPLES[key]) {
    if (a.preset) { applyPreset(a.preset); reset(); }
    if (a.replay) { applyPreset(a.replay); replay(); }
    if (a.run) {
      [p] = a.run;
      for (let i = 0; i < a.run[1] && step(Math.random() < p ? 1 : 0, p); i++);
    }
  }
  // Leave the controls matching the last run, so Run Steps carries on sensibly
  $('true-prob').value = p; $('true-prob-slider').value = p;
  document.querySelector('.tabs button[data-tab=simulation]').click();
  render();
  const view = EXAMPLES[key].find(a => a.viewFrom);
  if (view) zoomAll([view.viewFrom, fullRange[1]]);
}
document.querySelectorAll('[data-example]').forEach(b => b.addEventListener('click', () => runExample(b.dataset.example)));

reset();

// Zooming or panning one plot moves the other two to the same steps (they share the step axis).
// The probability plots also refit y to the visible steps: Plotly's autoscale uses all the data, so
// the wild first few flips (cumulative mean 0 or 1) would hide small late differences such as 0.49 vs 0.5.
const PLOTS = ['weights-plot', 'stats-plot', 'flips-plot'];
const FIT_Y = ['stats-plot', 'flips-plot'];
let syncing = false;

function fitY(id, [x0, x1]) {
  let lo = Infinity, hi = -Infinity;
  for (const t of $(id).data) {
    if (!t.x || !t.y) continue;
    t.x.forEach((x, i) => {
      const y = t.y[i];
      if (x >= x0 && x <= x1 && y !== null && Number.isFinite(y)) { lo = Math.min(lo, y); hi = Math.max(hi, y); }
    });
  }
  if (lo > hi) return [0, 1];
  const pad = Math.max(0.002, 0.1 * (hi - lo)); // a flat line still gets a visible window
  return [Math.max(0, lo - pad), Math.min(1, hi + pad)];
}

// source: the plot the user zoomed (keeps a y range they drew); without a source all plots are set
function zoomAll(r, source = null, userY = false) {
  view = { x: r.slice() };
  syncing = true;
  Promise.all(PLOTS.map(o => {
    const upd = {};
    if (o !== source) upd['xaxis.range'] = r;
    if (FIT_Y.includes(o) && !(o === source && userY)) upd['yaxis.range'] = fitY(o, r);
    return Object.keys(upd).length ? Plotly.relayout(o, upd) : null;
  })).finally(() => { syncing = false; });
}

PLOTS.forEach(id => $(id).on('plotly_relayout', ev => {
  if (syncing) return;
  if (ev['xaxis.range[0]'] !== undefined) zoomAll([ev['xaxis.range[0]'], ev['xaxis.range[1]']], id, ev['yaxis.range[0]'] !== undefined);
  else if (ev['xaxis.range']) zoomAll(ev['xaxis.range'], id, !!ev['yaxis.range']);
  // Autoscale button or double-click: whole run, y fitted to the data (as Plotly's autoscale would,
  // but without padding the x axis past step 0)
  else if (ev['xaxis.autorange']) zoomAll(fullRange);
}));
