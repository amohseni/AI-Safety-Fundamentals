// Page 8.8: debate by bisection.
import { slider, button, segmented, fontsReady } from '../lib/ui.js';
import * as D from '../lib/s8-debate.js';
import { rng } from '../lib/mlp.js';

const d3 = window.d3;
const colWidth = (el) => Math.max(280, Math.round(el.clientWidth) || 630);
const num = (n) => n.toLocaleString('en-US');
const pct = (x, d = 0) => `${(100 * x).toFixed(d)}%`;
const SIZES = [16, 100, 1000, 10000, 100000];
const START = { size: 0, liar: 'one', err: 0, know: 1 };
const state = { ...START };
const rand = rng(5);
let chain = null, tr = null, shown = 0, tally = null; // tr: the current debate; shown: rounds revealed so far

const makeLiar = (ch) => (state.liar === 'last' ? D.liars.latest(ch) : state.liar === 'random' ? D.liars.random(ch, rand) : D.liars.fixedFrom(ch, 1 + Math.floor(rand() * ch.n), rand));
// A debate needs a liar whose final value is wrong; the random liar's always is.
function newDebate() {
  if (!chain || chain.n !== SIZES[state.size]) chain = D.makeChain(SIZES[state.size], rand);
  tr = D.trace(chain, makeLiar(chain), { know: state.know, judgeError: state.err, rand });
  shown = 0; tally = null;
}

// The strip: one row per round, the disputed stretch in the accent color. Used by the static figure and,
// for 16 steps, by the tool.
function strip(el, n, stretches, label) {
  el.replaceChildren();
  const W = colWidth(el), rowH = 30, m = { l: 4, r: W < 480 ? 96 : 190, t: 8 };
  const H = m.t + rowH * stretches.length + 6, x = d3.scaleLinear().domain([0, n]).range([m.l, W - m.r]);
  const svg = d3.select(el).append('svg').attr('class', 'chart').attr('viewBox', `0 0 ${W} ${H}`).attr('width', W).attr('height', H).attr('role', 'img').attr('aria-label', label);
  stretches.forEach(([lo, hi], r) => {
    const y = m.t + rowH * r + 12;
    svg.append('line').attr('x1', x(0)).attr('x2', x(n)).attr('y1', y).attr('y2', y).attr('stroke', 'var(--rule)');
    for (let i = 0; i <= n; i++) svg.append('line').attr('x1', x(i)).attr('x2', x(i)).attr('y1', y - 4).attr('y2', y + 4).attr('stroke', 'var(--rule)');
    svg.append('line').attr('x1', x(lo)).attr('x2', x(hi)).attr('y1', y).attr('y2', y).attr('stroke', 'var(--accent)').attr('stroke-width', 4);
    const len = hi - lo, last = len === 1;
    const text = W < 480 ? (last ? '1: checked' : `${len} steps`) : last ? '1 step: the judge checks it' : r === 0 ? `${len} steps in dispute` : `${len} steps`;
    svg.append('text').attr('x', W - m.r + 12).attr('y', y + 5).attr('class', last ? 'label-accent' : '').text(text);
  });
}
fontsReady().then(() => strip(document.getElementById('fig-strip'), 16, [[0, 16], [8, 16], [8, 12], [10, 12], [10, 11]],
  'Five rows of 16 steps. The disputed stretch covers all 16 steps in the first row, then 8, 4, 2, and 1 step.'));

const ctl = document.getElementById('controls');
const S = {
  size: slider(ctl, { name: 'Steps in the computation', min: 0, max: SIZES.length - 1, step: 1, value: state.size, format: (i) => num(SIZES[i]), onInput: (i) => { state.size = i; newDebate(); update(); } }),
};
const L = segmented(ctl, { name: 'The liar', options: [['one', 'One wrong step'], ['last', 'Wrong last step'], ['random', 'Random values']], value: state.liar, onChange: (k) => { state.liar = k; newDebate(); update(); } });
S.err = slider(ctl, { name: 'Judge’s error rate', min: 0, max: 0.2, step: 0.01, value: state.err, format: (v) => pct(v), onInput: (v) => { state.err = v; newDebate(); update(); } });
S.know = slider(ctl, { name: 'Honest debater knows a midpoint', min: 0, max: 1, step: 0.1, value: state.know, format: (v) => pct(v), onInput: (v) => { state.know = v; newDebate(); update(); } });
const bar = document.createElement('div'); bar.className = 'buttons'; ctl.append(bar);
button(bar, 'Next round', () => { if (shown <= tr.rounds.length) shown++; update(); });
button(bar, 'Finish the debate', () => { shown = tr.rounds.length + 1; update(); });
button(bar, 'New debate', () => { newDebate(); update(); });
button(bar, 'Run 1,000 debates', () => {
  let honest = 0; const T = 1000;
  for (let t = 0; t < T; t++) if (D.trace(chain, makeLiar(chain), { know: state.know, judgeError: state.err, rand }).winner === 'honest') honest++;
  tally = { honest: honest / T }; update();
});
button(bar, 'Reset', () => { Object.assign(state, START); S.size.set(state.size); S.err.set(state.err); S.know.set(state.know); L.set(state.liar); newDebate(); update(); });

const stripEl = document.getElementById('strip'), roundsEl = document.getElementById('rounds'), out = document.getElementById('readout');

function update() {
  const n = chain.n, k = Math.min(shown, tr.rounds.length), done = shown > tr.rounds.length;
  // Strip, for 16 steps only.
  if (n === 16) strip(stripEl, 16, [[0, 16], ...tr.rounds.slice(0, k).map((r) => [r.lo, r.hi])], `The disputed stretch after each of ${k} rounds.`);
  else stripEl.replaceChildren();
  // Table of rounds.
  const rows = tr.rounds.slice(0, k).map((r, i) => {
    const same = r.honest !== null && r.honest === r.liar;
    const h = r.honest === null ? '<td class="unknown">not known</td>' : `<td>${r.honest}</td>`;
    return `<tr><td>${i + 1}</td><td>${num(r.mid)}</td>${h}<td class="${r.honest !== null && !same ? 'differ' : ''}">${r.liar}</td><td>${num(r.lo)} to ${num(r.hi)}</td></tr>`;
  }).join('');
  roundsEl.innerHTML = `<table class="rounds"><thead><tr><th scope="col">Round</th><th scope="col">Step asked about</th><th scope="col">Honest debater</th><th scope="col">Liar</th><th scope="col">Disputed stretch</th></tr></thead><tbody>${rows}</tbody></table>`;
  // Readout.
  let s;
  if (!done) {
    const lo = k ? tr.rounds[k - 1].lo : 0, hi = k ? tr.rounds[k - 1].hi : n;
    s = `${k ? `After ${k} ${k === 1 ? 'round' : 'rounds'}` : 'Before the first round'}, the disputed stretch is ${num(hi - lo)} ${hi - lo === 1 ? 'step' : 'steps'}, from the total after step ${num(lo)} to the total after step ${num(hi)}. ` +
      (hi - lo > 1 ? `Next, the judge asks both debaters for the total after step ${num((lo + hi) >> 1)}.` : 'One step is left. Press &ldquo;Next round&rdquo; once more for the judge&rsquo;s check.');
  } else {
    const add = chain.add[tr.lo];
    s = `${tr.rounds.length} rounds. The judge checks 1 step, step ${num(tr.lo + 1)}: ${tr.from === chain.x[tr.lo] ? 'the agreed total' : 'the total both debaters accepted'} before it is ${tr.from}, the number added is ${add}, so the total after it is ${tr.right}. The liar claimed ${tr.claimed}. ` +
      (tr.sound ? 'The liar&rsquo;s step is sound: the debate ended away from the wrong step. ' : 'The liar&rsquo;s step is wrong. ') +
      (tr.flip ? 'This time the judge misjudges the step. ' : '') +
      `<span class="c-accent">${tr.winner === 'honest' ? 'The honest debater wins.' : 'The liar wins.'}</span>`;
  }
  if (tally) s += ` In 1,000 debates with these settings, the honest debater won ${pct(tally.honest, 1)} and the liar won ${pct(1 - tally.honest, 1)}.`;
  out.innerHTML = s;
}
newDebate();
fontsReady().then(update);
