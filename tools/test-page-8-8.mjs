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

// Claim: a judge who misjudges a step with probability e lets the liar win with probability e squared,
// whatever the length, because only one step is checked (both debaters' claims for it).
{
  const ch = D.makeChain(1000, r), H = D.honest(ch);
  for (const e of [0.05, 0.2]) {
    let w = 0, l = 0; const T = 20000;
    for (let t = 0; t < T; t++) { const res = D.debate(ch, H, D.liars.oneWrongStep(ch, 1 + Math.floor(r() * 1000)), { judgeError: e, rand: r }); if (res.winner === 'A') w++; else if (res.winner === 'B') l++; }
    check(`judge error ${e}: the honest debater wins about ${(100 * (1 - e) ** 2).toFixed(0)}% of debates`, Math.abs(w / T - (1 - e) ** 2) < 0.012, (w / T).toFixed(3));
    check(`judge error ${e}: the liar wins about ${(100 * e * e).toFixed(2)}% of debates`, Math.abs(l / T - e * e) < 0.004, (l / T).toFixed(4));
  }
  check('a judge with error 0.05 who checked all 1,000 steps would raise a false alarm with probability above 99.9%', 1 - 0.95 ** 1000 > 0.999);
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
console.log(fails ? `${fails} FAILED` : 'all passed');
process.exit(fails ? 1 : 0);
