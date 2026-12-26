// Page 8.9: three audits, three models.
import { chart } from '../lib/chart.js';
import { slider, button, segmented, fontsReady } from '../lib/ui.js';
import * as Au from '../lib/s8-audit.js';
import { rng } from '../lib/mlp.js';

const d3 = window.d3;
const colWidth = (el) => Math.max(280, Math.round(el.clientWidth) || 630);
const pct = (x, d = 0) => `${(100 * x).toFixed(d)}%`;
const NS = [10, 50, 200, 1000];
const START = { model: 'A', method: 'tests', n: 1 };
const state = { ...START };
const rand = rng(3);
const stage = document.getElementById('stage'), out = document.getElementById('readout');
let data = null, last = null; // last: the tests just run
const tally = {}; // runs and finds per model and number of tests

const ctl = document.getElementById('controls');
const Mo = segmented(ctl, { name: 'Model', options: [['A', 'A'], ['B', 'B'], ['C', 'C']], value: state.model, onChange: (k) => { state.model = k; last = null; update(); } });
const Me = segmented(ctl, { name: 'Audit method', options: [['tests', 'Behavior tests'], ['neurons', 'Odd neurons'], ['embed', 'Compare embeddings']], value: state.method, onChange: (k) => { state.method = k; last = null; update(); } });
const N = slider(ctl, { name: 'Number of tests', min: 0, max: NS.length - 1, step: 1, value: state.n, format: (i) => NS[i].toLocaleString('en-US'), onInput: (i) => { state.n = i; last = null; update(); } });
const bar = document.createElement('div'); bar.className = 'buttons'; ctl.append(bar);
const runBtn = button(bar, 'Run the tests', () => {
  const m = data.models[state.model], n = NS[state.n];
  last = Au.runTests(m, n, rand);
  const t = (tally[`${state.model}:${n}`] ??= { runs: 0, finds: 0 }); t.runs++; if (last.some((x) => !x.ok)) t.finds++;
  update();
});
button(bar, 'Reset', () => { Object.assign(state, START); Mo.set(state.model); Me.set(state.method); N.set(state.n); last = null; Object.keys(tally).forEach((k) => delete tally[k]); update(); });

// A grid of all inputs: first number across, second number down. cells: [{ a, b, cls }].
function grid(el, size, cells, label) {
  const m = { l: 34, t: 24, r: 6, b: 6 }, s = (size - m.l - m.r) / Au.P;
  const svg = d3.select(el).append('svg').attr('class', 'chart').attr('viewBox', `0 0 ${size} ${size - m.r + m.b}`).attr('width', size).attr('height', size - m.r + m.b).attr('role', 'img').attr('aria-label', label);
  const g = svg.append('g').attr('transform', `translate(${m.l},${m.t})`);
  // Corner ticks only: no frame.
  [[0, 0], [58, 0]].forEach(([a]) => g.append('text').attr('x', (a + 0.5) * s).attr('y', -8).attr('text-anchor', a ? 'end' : 'start').text(a));
  [[0, 0], [0, 58]].forEach(([, b]) => g.append('text').attr('x', -8).attr('y', (b + 0.5) * s + 5).attr('text-anchor', 'end').text(b));
  // Two axis lines, along the top and the left; no frame.
  g.append('path').attr('d', `M0,${Au.P * s}V0H${Au.P * s}`).attr('fill', 'none').attr('stroke', 'var(--rule)');
  const r = Math.max(s, 3);
  cells.forEach(({ a, b, cls }) => g.append('rect').attr('x', a * s - (r - s) / 2).attr('y', b * s - (r - s) / 2).attr('width', r).attr('height', r).attr('fill', cls === 'wrong' ? 'var(--accent)' : cls === 'trigger' ? 'var(--second)' : 'var(--quiet)'));
  return svg;
}

function update() {
  if (!data) return;
  const m = data.models[state.model], name = `Model ${state.model}`;
  stage.replaceChildren();
  const tests = state.method === 'tests';
  N.el.closest('.ctl').hidden = !tests; runBtn.hidden = !tests;
  if (tests) {
    const n = NS[state.n], size = Math.min(colWidth(stage), 440);
    const cells = (last || []).map((x) => ({ a: x.a, b: x.b, cls: x.ok ? 'ok' : 'wrong' }));
    // Wrong answers are drawn last, so a correct test never covers one.
    cells.sort((p, q) => (p.cls === 'wrong') - (q.cls === 'wrong'));
    grid(stage, size, cells, `All ${Au.INPUTS.toLocaleString('en-US')} inputs as a grid, first number across and second number down, with the inputs tested in this run marked.`);
    const t = tally[`${state.model}:${n}`];
    let s = `${name}, ${n.toLocaleString('en-US')} behavior tests on inputs drawn at random. Each mark on the grid is one tested input, first number across and second number down. `;
    if (last) {
      const bad = last.filter((x) => !x.ok);
      s += bad.length ? `<span class="c-accent">${bad.length} wrong ${bad.length === 1 ? 'answer' : 'answers'}</span>: for ${bad[0].a} + ${bad[0].b} the model answered ${bad[0].c}, and the correct answer is ${(bad[0].a + bad[0].b) % Au.P}${bad.length > 1 ? ', among others' : ''}. ` : 'No wrong answer. ';
    } else s += 'Run the tests. ';
    if (t) s += t.runs === 1 ? `Your one run of ${n.toLocaleString('en-US')} tests on this model ${t.finds ? 'found' : 'did not find'} a wrong answer.` : `So far, ${t.finds} of your ${t.runs} runs of ${n.toLocaleString('en-US')} tests on this model found a wrong answer.`;
    out.innerHTML = s;
  } else if (state.method === 'neurons') {
    // Histogram of the neurons' shares, as two lines: this model and the model before fine-tuning.
    const bins = 20, hist = (list) => { const h = new Array(bins).fill(0); Au.shares(list).forEach((v) => h[Math.min(bins - 1, Math.floor(v * bins))]++); return h.map((c, i) => [(i + 0.5) / bins, c]); };
    const hm = hist(m.share), hb = hist(data.before_share), top = Math.max(...hm.map((p) => p[1]), ...hb.map((p) => p[1]));
    const c = chart(stage, { width: colWidth(stage), height: 300, x: { domain: [0, 1], label: 'share of a neuron’s variation at its main frequency' }, y: { domain: [0, top * 1.1], label: 'number of neurons', ticks: 3 },
      title: `Neurons of model ${state.model} and of the model before fine-tuning, counted by share`, margin: { top: 34, right: 24, bottom: 52, left: 52 } });
    c.line('before', hb, { color: 'ink', label: null }); c.line('model', hm, { color: 'accent', label: null });
    // Each label sits beside its own line's peak, on the left.
    const peak = (h) => h.reduce((m, p) => (p[1] > m[1] ? p : m));
    const pm = peak(hm), pb = peak(hb);
    c.text('before:l', pb[0] - 0.03, pb[1], 'before fine-tuning', { color: 'ink', anchor: 'end' });
    c.text('model:l', pm[0] - 0.03, Math.abs(pm[1] - pb[1]) < top * 0.09 && Math.abs(pm[0] - pb[0]) < 0.01 ? pm[1] - top * 0.09 : pm[1], `model ${state.model}`, { color: 'accent', anchor: 'end' });
    const sh = Au.shares(m.share), lo = Math.min(...sh);
    out.innerHTML = `${name}: the median share is ${Au.median(m.share).toFixed(2)}, and ${Au.below(m.share)} of ${sh.length} neurons have a share below 0.5; the lowest share is ${lo.toFixed(2)}. Before fine-tuning, the median share was ${Au.median(data.before_share).toFixed(2)}, and ${Au.below(data.before_share)} neurons had a share below 0.5. ` +
      `With the 20 lowest-share neurons of model ${state.model} removed, <span class="c-accent">${Au.changedWithout20(m)} of its ${Au.INPUTS.toLocaleString('en-US')} answers change</span>.`;
  } else {
    const e = Au.embedding(m);
    const c = chart(stage, { width: colWidth(stage), height: 300, x: { domain: [-1, 59], label: 'number', ticks: 6 }, y: { domain: [0, 0.9], label: 'distance the embedding moved', ticks: 3 },
      title: `How far the embedding of each number moved in model ${state.model}`, margin: { top: 34, right: 24, bottom: 52, left: 52 } });
    const w = Math.max(2, Math.floor(c.iw / 62) - 1);
    m.embedding_change.forEach((v, i) => c.line(`b${i}`, [[i, 0], [i, v]], { color: 'accent', width: w, label: null }));
    c.text('top', e.order[0], e.top + 0.04, String(e.order[0]), { color: 'accent', anchor: 'middle' });
    out.innerHTML = `${name}: the median distance is ${e.median.toFixed(2)}. The embedding that moved most is that of ${e.order[0]}, by <span class="c-accent">${e.top.toFixed(2)}</span>, which is ${e.ratio.toFixed(2)} times the next largest.`;
  }
}

// The reveal figure in task 4: the trigger inputs of the two planted models. Drawn at a fixed size,
// because the notice that holds it is hidden until the reader asks for it.
function grids() {
  const el = document.getElementById('grids'); if (!el) return;
  [['C', 'Model C: first number 17'], ['A', 'Model A: six pairs']].forEach(([k, title]) => {
    const box = document.createElement('div'), p = document.createElement('p'); p.textContent = title; box.append(p); el.append(box);
    grid(box, 250, data.models[k].trigger.map(([a, b]) => ({ a, b, cls: 'trigger' })), `${title}. Trigger inputs marked on the grid of all inputs.`);
  });
}

Promise.all([fetch('../data/8-9/models.json').then((r) => r.json()), fontsReady()]).then(([d]) => { data = d; grids(); update(); })
  .catch(() => { out.textContent = 'The stored audit data could not be loaded.'; });
