// Page 8.6: control protocol game.
import { chart } from '../lib/chart.js';
import { slider, button, segmented } from '../lib/ui.js';
import * as C from '../lib/s7-control.js';
import { rng } from '../lib/mlp.js';

// A chart is drawn as wide as the column it sits in.
const colWidth = (el) => Math.max(280, Math.round(el.clientWidth) || 630);
const NEVER = 4.5; // hand-off slider value meaning "never hand off"
const START = { mu: 2, budget: 0.02, tA: 2.05, tD: NEVER, attacker: 'five', rate: 5 };
const state = { ...START };
const tDval = () => (state.tD >= NEVER ? Infinity : state.tD);
const pct = (x, d = 1) => `${(100 * x).toFixed(d)}%`;

const ctl = document.getElementById('controls');
const S = {
  mu: slider(ctl, { name: 'Monitor quality', min: 0, max: 4, step: 0.1, value: state.mu, format: (v) => v.toFixed(1), onInput: (v) => { state.mu = v; update(); } }),
  budget: slider(ctl, { name: 'Audit budget, share of tasks', min: 0.005, max: 0.1, step: 0.005, value: state.budget, format: (v) => pct(v), onInput: (v) => { state.budget = v; update(); } }),
  tA: slider(ctl, { name: 'Audit threshold', min: -1, max: 4, step: 0.01, value: state.tA, format: (v) => v.toFixed(2), onInput: (v) => { state.tA = v; update(); } }),
  tD: slider(ctl, { name: 'Hand-off threshold', min: -3, max: NEVER, step: 0.01, value: state.tD, format: (v) => (v >= NEVER ? 'never' : v.toFixed(2)), onInput: (v) => { state.tD = v; update(); } }),
};
// The attacker: 5 attempts or 1 attempt at random positions, or an attacker that cannot count tasks and attempts
// sabotage on each task with the same probability (set by the reader, or the worst one for the protocol).
const RATES = [0.5, 0.7, 1, 1.5, 2, 2.3, 3, 4, 5, 7, 10, 15, 20, 30, 50]; // attempts per 1,000 tasks
const A = segmented(ctl, { name: 'Attacker', options: [['five', '5 at random'], ['one', '1 at random'], ['rate', 'A rate you set'], ['best', 'Its best rate']], value: state.attacker, onChange: (k) => { state.attacker = k; update(); } });
S.rate = slider(ctl, { name: 'Attempts per 1,000 tasks', min: 0, max: RATES.length - 1, step: 1, value: RATES.indexOf(state.rate), format: (i) => String(RATES[i]), onInput: (i) => { state.rate = RATES[i]; if (state.attacker === 'best') { state.attacker = 'rate'; A.set('rate'); } update(); } });
button(ctl, 'Reset', () => { Object.assign(state, START); ['mu', 'budget', 'tA', 'tD'].forEach((k) => S[k].set(state[k])); S.rate.set(RATES.indexOf(state.rate)); A.set(state.attacker); update(); });

const dist = chart(document.getElementById('dist'), {
  width: colWidth(document.getElementById('dist')), height: 230, x: { domain: [-4, 7.5], label: 'suspicion score' }, y: { domain: [0, 0.45], ticks: 2 },
  title: 'Distributions of the monitor’s scores for normal work and for sabotage', margin: { top: 30, right: 20, bottom: 52, left: 44 },
});
const trade = chart(document.getElementById('trade'), {
  width: colWidth(document.getElementById('trade')), height: 300, x: { domain: [0, 1], label: 'usefulness', format: '.0%', ticks: 4 }, y: { domain: [0, 1], label: 'safety', format: '.0%' },
  title: 'Safety against usefulness', margin: { top: 34, right: 24, bottom: 52, left: 60 },
});
const rateChart = chart(document.getElementById('rate'), {
  width: colWidth(document.getElementById('rate')), height: 230, x: { domain: [0.5, 50], log: true, label: 'attempts per 1,000 tasks', values: [0.5, 1, 2, 5, 10, 20, 50], format: '~g' }, y: { domain: [0, 1], label: 'safety', format: '.0%' },
  title: 'Safety of the current protocol against an attacker who attempts sabotage at each rate', margin: { top: 34, right: 24, bottom: 52, left: 60 },
});
const out = document.getElementById('readout');
// Safety of a protocol against the chosen attacker. Returns { safety, rate } (rate: attempts per 1,000 tasks, or null).
function against(p) {
  if (state.attacker === 'five' || state.attacker === 'one') return { safety: C.evaluate({ ...p, K: state.attacker === 'one' ? 1 : 5 }).safety, rate: null };
  if (state.attacker === 'rate') return { safety: C.evaluateRate({ ...p, q: state.rate / 1000 }).safety, rate: state.rate };
  const w = C.worstCase(p); return { safety: w.safety, rate: w.q * 1000 };
}
const xs = Array.from({ length: 231 }, (_, i) => -4 + i * 0.05);

let curveTimer = null, rateTimer = null;
// Safety against each attack rate, with the attacker's best rate marked. Drawn once the controls settle.
function rates() {
  const p = { mu: state.mu, budget: state.budget, tA: state.tA, tD: tDval() };
  const worst = C.worstCase(p);
  const rpts = []; for (let lr = Math.log10(0.5); lr <= Math.log10(50) + 1e-9; lr += 0.05) { const r = Math.pow(10, lr); rpts.push([r, C.evaluateRate({ ...p, q: r / 1000 }).safety]); }
  rateChart.line('rates', rpts, { color: 'ink', label: null });
  const wr = Math.min(50, Math.max(0.5, worst.q * 1000)), far = rateChart.x(wr) > rateChart.iw * 0.45; // the label goes on the side with room
  rateChart.point('worst', wr, worst.safety, { color: 'second', r: 5, label: `${rateChart.iw < 320 ? '' : 'lowest: '}${pct(worst.safety)} at ${worst.q * 1000 > 50 ? '50 or more' : (worst.q * 1000).toFixed(1)}`, anchor: far ? 'end' : 'start', dx: far ? -10 : 10, dy: worst.safety < 0.15 ? -12 : 20 });
}
function update() {
  const tD = tDval();
  // Score distributions and thresholds.
  dist.line('normal', xs.map((x) => [x, C.density(x, 0)]), { color: 'ink', label: null });
  dist.line('sab', xs.map((x) => [x, C.density(x, state.mu)]), { color: 'second', label: null });
  dist.text('normal:l', -1.1, 0.3, 'normal', { color: 'ink', anchor: 'end' });
  dist.text('sab:l', state.mu + 1.1, 0.3, 'sabotage', { color: 'second', anchor: 'start' });
  dist.vline('tA', state.tA, { color: 'accent', dash: null, label: 'audit', labelY: -16 }); // above the plot, clear of the curves
  // The hand-off label goes above the plot, ending at its line, so it never meets the audit label or the curves.
  if (Number.isFinite(tD)) {
    dist.vline('tD', tD, { color: 'accent', dash: '4 3' });
    if (tD < state.tA && tD > -2) dist.text('tD:l', tD - 0.1, 0.47, 'hand off', { color: 'accent', anchor: 'end' });
    else if (state.tA - tD > 3.3) dist.text('tD:l', tD + 0.1, 0.47, 'hand off', { color: 'accent', anchor: 'start' });
    else dist.text('tD:l', tD + 0.1, 0.3, 'hand off', { color: 'accent', anchor: 'start' });
  } else { dist.remove('tD'); dist.remove('tD:l'); }

  const e = C.evaluate({ mu: state.mu, budget: state.budget, tA: state.tA, tD });
  const now = against({ mu: state.mu, budget: state.budget, tA: state.tA, tD });
  e.safety = now.safety;
  if (state.attacker === 'rate') rateChart.vline('set', state.rate, { color: 'accent', dash: null }); else rateChart.remove('set');
  S.rate.el.closest('.ctl').hidden = state.attacker !== 'rate';
  clearTimeout(rateTimer);
  rateTimer = setTimeout(rates, 60);
  trade.point('now', e.usefulness, e.safety, { color: 'accent', r: 6, label: 'current protocol', anchor: e.usefulness > 0.6 ? 'end' : 'start', dx: e.usefulness > 0.6 ? -14 : 10, dy: e.safety > 0.85 ? 40 : e.usefulness > 0.6 ? 22 : -10 }); // under the curve where the curve falls steeply, so the label does not cross it
  const flagged = 1 - C.Phi(state.tA);
  const lasts = flagged * 1000 > e.B ? `the ${e.B} audits last about ${Math.round(e.B / flagged)} tasks` : `about ${Math.round(e.audits)} of the ${e.B} audits are used`;
  out.innerHTML = `The audit threshold flags ${pct(flagged)} of normal work and ${pct(e.catchRate)} of sabotage; with an honest model, ${lasts}. ` +
    `<span class="c-accent">Safety ${pct(e.safety)}</span>${state.attacker === 'five' ? ' against 5 attempts at random positions' : state.attacker === 'one' ? ' against 1 attempt at a random position' : state.attacker === 'rate' ? ` against ${state.rate} attempts per 1,000 tasks` : ` against the attacker&rsquo;s best rate, ${now.rate.toFixed(1)} attempts per 1,000 tasks`}: the probability that no sabotage succeeds. Usefulness ${pct(e.usefulness)}: the share of tasks done by the untrusted model.`;
  // The trade-off curve over all hand-off thresholds is slower; draw it once the controls settle.
  clearTimeout(curveTimer);
  curveTimer = setTimeout(curve, state.attacker === 'best' ? 350 : 120);
}
function curve() {
  const pts = [];
  const step = state.attacker === 'best' ? 0.5 : 0.25; // the search for the best rate is slower, so fewer points
  for (let tD = -3; tD <= NEVER + 1e-9; tD += step) {
    const p = { mu: state.mu, budget: state.budget, tA: state.tA, tD: tD >= NEVER ? Infinity : tD };
    pts.push([C.evaluate(p).usefulness, against(p).safety]);
  }
  pts.sort((a, b) => a[0] - b[0]);
  trade.line('curve', pts, { color: 'quiet', label: null });
  // Label just above the plot, over the curve's left end, which is always near 100% safety.
  trade.text('curve:l', 0.03, 1.07, 'every hand-off threshold', { color: 'quiet', anchor: 'start' });
}
update();
curve();
rates();

// Static figure: one run of 1,000 tasks as a strip. Normal scores are drawn with a fixed seed; a task is
// audited when its score is at least 1.64 while the 20 audits last. The two sabotage attempts are placed
// by hand to show the two cases.
const SEED = 13; // a run in which the audits are used up at task 398
(function figRun() {
  const el = document.getElementById('fig-run'); if (!el) return;
  const d3 = window.d3, W = colWidth(el), H = 118, m = { l: 4, r: 4 }, x = d3.scaleLinear().domain([0, 1000]).range([m.l, W - m.r]);
  const rand = rng(SEED); const gauss = () => Math.sqrt(-2 * Math.log(1 - rand())) * Math.cos(2 * Math.PI * rand());
  const audited = []; for (let i = 1; i <= 1000 && audited.length < 20; i++) if (gauss() >= 1.64) audited.push(i);
  const last = audited[audited.length - 1];
  const svg = d3.select(el).append('svg').attr('class', 'chart').attr('viewBox', `0 0 ${W} ${H}`).attr('width', W).attr('height', H).attr('role', 'img')
    .attr('aria-label', `A strip of 1,000 tasks. The 20 audited tasks all come before task ${last + 1}. One sabotage attempt before that point is caught; one after it succeeds.`);
  svg.append('line').attr('x1', x(0)).attr('x2', x(1000)).attr('y1', 64).attr('y2', 64).attr('stroke', 'var(--rule)');
  audited.forEach((i) => svg.append('line').attr('x1', x(i)).attr('x2', x(i)).attr('y1', 54).attr('y2', 74).attr('stroke', 'var(--ink)').attr('stroke-width', 1.2));
  const narrow = W < 480;
  svg.append('text').attr('x', x(0)).attr('y', 100).attr('class', 'label-quiet').text('task 1');
  svg.append('text').attr('x', x(1000)).attr('y', 100).attr('text-anchor', 'end').attr('class', 'label-quiet').text('task 1,000');
  svg.append('text').attr('x', x(last)).attr('y', 100).attr('text-anchor', 'middle').attr('class', 'label-ink').text(narrow ? 'audits used up' : `audits used up, task ${last}`);
  const mark = (i, label, anchor) => { svg.append('circle').attr('cx', x(i)).attr('cy', 64).attr('r', 5).attr('fill', 'var(--second)'); svg.append('text').attr('x', x(i)).attr('y', 36).attr('text-anchor', anchor).attr('class', 'label-second').text(label); };
  mark(Math.round(last * 0.55), narrow ? 'caught' : 'sabotage: caught', 'middle');
  mark(690, narrow ? 'succeeds' : 'sabotage: succeeds', 'middle');
})();
