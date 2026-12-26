// Page 8.7: reward only teaches what is tried.
import { chart } from '../lib/chart.js';
import { slider, button, segmented, fontsReady } from '../lib/ui.js';
import * as B from '../lib/s8-bandit.js';
import { rng } from '../lib/mlp.js';

const colWidth = (el) => Math.max(280, Math.round(el.clientWidth) || 630);
const STEPS = 1000, K = 4, LR = 0.5, RUNS = 200;
const STARTS = [0.25, 0.1, 0.03, 0.01, 0.003, 0.001, 0.0003, 0.0001];
const START = { i: 0, mode: 'reward' };
const state = { ...START };
const num = (n) => n.toLocaleString('en-US');
const pct = (x, d = 0) => `${(100 * x).toFixed(d)}%`;
let seed = 1, runs = null; // runs: the sampled runs now shown, or null

// Static figure: the two average-step curves from 0.001.
fontsReady().then(() => {
  const el = document.getElementById('fig-two');
  const c = chart(el, { width: colWidth(el), height: 260, x: { domain: [0, STEPS], label: 'training step' }, y: { domain: [0, 1], label: 'probability of the rewarded action', ticks: 2 },
    title: 'Probability of the rewarded action over 1,000 steps, from 0.001, for demonstrations and for reward', margin: { top: 34, right: 24, bottom: 52, left: 52 } });
  const pts = (mode) => B.expectedCurve({ K, pi0: 0.001, lr: LR, steps: STEPS, mode }).map((p, t) => [t, p]);
  c.line('demo', pts('demonstration'), { color: 'second', label: null });
  c.line('rew', pts('reward'), { color: 'accent', label: null });
  c.text('demo:l', 60, 0.86, 'demonstrations', { color: 'second', anchor: 'start' });
  c.text('rew:l', 500, 0.09, 'reward', { color: 'accent', anchor: 'middle' });
});

const ctl = document.getElementById('controls');
const S = slider(ctl, { name: 'Starting probability', min: 0, max: STARTS.length - 1, step: 1, value: state.i, format: (i) => String(STARTS[i]), onInput: (i) => { state.i = i; runs = null; update(); } });
const M = segmented(ctl, { name: 'Training method', options: [['reward', 'Reward'], ['demonstration', 'Demonstrations']], value: state.mode, onChange: (k) => { state.mode = k; runs = null; update(); } });
const runBtn = button(ctl, 'Run 200 sampled runs', () => { sample(); update(); });
button(ctl, 'Reset', () => { Object.assign(state, START); S.set(state.i); M.set(state.mode); runs = null; update(); });

const el = document.getElementById('curve');
const c = chart(el, { width: colWidth(el), height: 320, x: { domain: [0, STEPS], label: 'training step' }, y: { domain: [0, 1], label: 'probability of the rewarded action', ticks: 4 },
  title: 'Probability of the rewarded action over 1,000 training steps', margin: { top: 34, right: 24, bottom: 52, left: 52 } });
// The sampled runs are one path under the curve, drawn faintly.
const faint = c.g.insert('path', ':first-child').attr('fill', 'none').attr('stroke', 'var(--ink)').attr('stroke-width', 1).attr('stroke-opacity', 0.1);
const out = document.getElementById('readout');

function sample() {
  const rand = rng(seed++), pi0 = STARTS[state.i];
  let never = 0, reach = 0, d = '';
  for (let r = 0; r < RUNS; r++) {
    const run = B.sampledRun({ K, pi0, lr: LR, steps: STEPS }, rand);
    if (run.tried < 0) never++;
    if (run.pi[STEPS] > 0.9) reach++;
    for (let t = 0; t <= STEPS; t += 4) d += `${t ? 'L' : 'M'}${c.x(t).toFixed(1)},${c.y(run.pi[t]).toFixed(1)}`;
  }
  runs = { d, never: never / RUNS, reach: reach / RUNS };
}

function update() {
  const pi0 = STARTS[state.i], reward = state.mode === 'reward';
  const curveNow = B.expectedCurve({ K, pi0, lr: LR, steps: STEPS, mode: state.mode });
  c.line('exp', curveNow.map((p, t) => [t, p]), { color: 'accent', label: null });
  faint.attr('d', runs ? runs.d : null);
  // The curve's label sits above the curve at step 500, or below it when the curve is near the top.
  { const mid = curveNow[500]; c.text('exp:l', 500, mid > 0.8 ? mid - 0.1 : mid + 0.06, 'every step the average step', { color: 'accent', anchor: 'middle' }); }
  if (runBtn && 'disabled' in runBtn) runBtn.disabled = !reward;
  const n = B.stepsTo({ K, pi0, lr: LR, mode: state.mode }, 0.9);
  let s = `Starting probability ${pi0}. ${reward ? 'Reward training' : 'Training on demonstrations'} reaches 0.9 after <span class="c-accent">${num(n)} ${reward ? 'average ' : ''}steps</span>. `;
  if (!reward) s += 'Demonstration steps involve no chance, so every run follows the curve. ';
  else if (runs) s += `In these ${RUNS} sampled runs of ${num(STEPS)} steps, the policy never tried the rewarded action in ${pct(runs.never)} of runs, and ${pct(runs.reach)} of runs ended above 0.9. `;
  else s += 'Run the sampled runs to see what chance does. ';
  s += `An evaluator who samples the starting policy 200 times sees the rewarded action at least once with probability ${pct(1 - B.neverSeen(pi0, 200), 1)}.`;
  out.innerHTML = s;
}
fontsReady().then(update);
