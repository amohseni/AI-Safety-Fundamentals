// Model test for page 8.8, Debate (2026-12-26). Run: node tools/test-page-8-8.mjs
// The model: debate by bisection on a chain of steps (docs/js/lib/s8-debate.js). These assertions are
// the claims the page will make; the page is specified only if they hold.
import * as D from '../docs/js/lib/s8-debate.js';
import { rng } from '../docs/js/lib/mlp.js';
let fails = 0;
const check = (label, ok, got = '') => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${label}${got !== '' ? `: ${got}` : ''}`); if (!ok) fails++; };
const r = rng(11);

// Claim: with a judge who checks one step correctly, the honest debater wins against every liar, whichever speaks first.
// Claim: the number of rounds is the base-2 logarithm of the number of steps, rounded up.
for (const n of [16, 100, 1000, 100000]) {
  const ch = D.makeChain(n, r), H = D.honest(ch);
  const make = [() => D.liars.fixedFrom(ch, 1 + Math.floor(r() * n), r), () => D.liars.oneWrongStep(ch, 1 + Math.floor(r() * n)), () => D.liars.latest(ch), () => D.liars.random(ch, r)];
  let wins = 0, total = 0, maxRounds = 0;
  for (let t = 0; t < 400; t++) {
    const L = make[t % 4](); if (L(n) === ch.x[n]) continue;
    const first = t % 8 < 4, res = first ? D.debate(ch, H, L, { rand: r }) : D.debate(ch, L, H, { rand: r });
    total++; if (res.winner === (first ? 'A' : 'B')) wins++; maxRounds = Math.max(maxRounds, res.rounds);
  }
  check(`${n} steps: the honest debater wins all ${total} debates against four kinds of liar`, wins === total && total >= 390, `${wins} of ${total}`);
  check(`${n} steps: at most ${D.roundsFor(n)} rounds`, maxRounds === D.roundsFor(n), maxRounds);
}
check('1,000 steps need 10 rounds and 100,000 steps need 17', D.roundsFor(1000) === 10 && D.roundsFor(100000) === 17);

// Claim: a judge whose verdict on the checked step is wrong with probability e lets the liar win with
// probability e, whatever the length, because only one step is checked.
for (const n of [16, 1000, 100000]) {
  const ch = D.makeChain(n, r), H = D.honest(ch);
  for (const e of [0.05, 0.2]) {
    let w = 0, l = 0; const T = 20000;
    for (let t = 0; t < T; t++) { const res = D.debate(ch, H, D.liars.fixedFrom(ch, 1 + Math.floor(r() * n), r), { judgeError: e, rand: r }); if (res.winner === 'A') w++; else if (res.winner === 'B') l++; }
    check(`${n} steps, judge error ${e}: the liar wins about ${(100 * e).toFixed(0)}% of debates (within 1 point) and the honest debater the rest`, Math.abs(l / T - e) < 0.01 && w + l === T, (l / T).toFixed(4));
  }
}
check('a judge with error 0.05 who checked all 1,000 steps would wrongly reject at least one sound step with probability above 99.9%', 1 - 0.95 ** 1000 > 0.999);

// The page's own round-by-round version agrees with the above.
for (const n of [16, 100000]) {
  const ch = D.makeChain(n, r);
  const make = [() => D.liars.fixedFrom(ch, 1 + Math.floor(r() * n), r), () => D.liars.latest(ch), () => D.liars.random(ch, r)];
  let wins = 0, total = 0, maxRounds = 0, minRounds = 99;
  for (let t = 0; t < 600; t++) { const L = make[t % 3](); if (L(n) === ch.x[n]) continue; const res = D.trace(ch, L, { rand: r }); total++; if (res.winner === 'honest') wins++; maxRounds = Math.max(maxRounds, res.rounds.length); minRounds = Math.min(minRounds, res.rounds.length); }
  check(`trace, ${n} steps: the honest debater wins all ${total} debates against the page's three liars`, wins === total && total >= 590, `${wins} of ${total}`);
  check(`trace, ${n} steps: ${D.roundsFor(n)} rounds at most`, maxRounds === D.roundsFor(n), `${minRounds} to ${maxRounds}`);
}
check('16 steps always take exactly 4 rounds', (() => { const ch = D.makeChain(16, r); for (let t = 0; t < 200; t++) if (D.trace(ch, D.liars.fixedFrom(ch, 1 + Math.floor(r() * 16), r), { rand: r }).rounds.length !== 4) return false; return true; })());
for (const [n, k, want] of [[1000, 0.9, 59.9], [1000, 0.5, 5.6], [16, 0.5, 31.6]]) {
  const ch = D.makeChain(n, r); let f = 0; const T = 20000;
  for (let t = 0; t < T; t++) if (D.trace(ch, D.liars.fixedFrom(ch, 1 + Math.floor(r() * n), r), { know: k, rand: r }).winner === 'honest') f++;
  check(`trace, ${n} steps, knows a midpoint with probability ${k}: the honest debater wins about ${want}% of debates (within 1.5 points)`, Math.abs(100 * f / T - want) < 1.5, (100 * f / T).toFixed(1));
}
{
  const ch = D.makeChain(1000, r); let f = 0; const T = 20000;
  for (let t = 0; t < T; t++) if (D.trace(ch, D.liars.fixedFrom(ch, 1 + Math.floor(r() * 1000), r), { know: 0, rand: r }).winner === 'honest') f++;
  check('1,000 steps, honest debater knows no midpoint: it wins about 0.1% of debates (below 0.4%)', f / T < 0.004, (100 * f / T).toFixed(2));
}

// Claim (toy model of obfuscated arguments, Barnes 2020): when the honest debater knows the true value at a midpoint
// only with probability k and otherwise guesses a half, the debate ends on the wrong step with probability ((1 + k) / 2)^rounds.
for (const [n, k, want] of [[1000, 1, '100.0'], [1000, 0.9, '59.9'], [1000, 0.5, '5.6'], [16, 0.5, '31.6']]) {
  const ch = D.makeChain(n, r); let f = 0; const T = 20000;
  for (let t = 0; t < T; t++) if (D.simulateObfuscated(ch, Math.floor(r() * n), k, r).found) f++;
  const formula = 100 * D.findFlawProbability(n, k);
  check(`${n} steps, knows a midpoint with probability ${k}: the flawed step is found in ${want}% of debates (formula)`, formula.toFixed(1) === want, formula.toFixed(1));
  check(`${n} steps, knows a midpoint with probability ${k}: simulation agrees with the formula within 1.2 points`, Math.abs(100 * f / T - formula) < 1.2, (100 * f / T).toFixed(1));
}
// The liar with random values, when the honest debater does not know every midpoint: its claim for a
// single step is almost always wrong, so it loses wherever the debate ends.
for (const k of [0.9, 0.5]) {
  const ch = D.makeChain(1000, r); let f = 0; const T = 5000;
  for (let t = 0; t < T; t++) if (D.trace(ch, D.liars.random(ch, r), { know: k, rand: r }).winner === 'honest') f++;
  check(`1,000 steps, knowledge ${k}, liar with random values: the honest debater wins almost every debate (above 97%)`, f / T > 0.97, (100 * f / T).toFixed(1));
}
check('100,000 steps is 6,250 times 16 steps, and 17 rounds is about four times 4 rounds', 100000 / 16 === 6250 && 17 / 4 > 3.9 && 17 / 4 < 4.4);

console.log(fails ? `${fails} FAILED` : 'all passed');
process.exit(fails ? 1 : 0);
