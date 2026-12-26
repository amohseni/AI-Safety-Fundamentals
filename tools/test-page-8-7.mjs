// Model test for page 8.7, Hidden capability (2026-12-26). Run: node tools/test-page-8-7.mjs
// The model: a bandit trained by policy gradient (docs/js/lib/s8-bandit.js). These assertions are the
// claims the page will make; the page is specified only if they hold.
import * as Bn from '../docs/js/lib/s8-bandit.js';
import { rng } from '../docs/js/lib/mlp.js';
let fails = 0;
const check = (label, ok, got = '') => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${label}${got !== '' ? `: ${got}` : ''}`); if (!ok) fails++; };
const K = 4, lr = 0.5;

// Claim: for a rarely chosen action, the expected reward-training step changes its probability in proportion to the
// square of that probability: an action ten times rarer gets a step about 100 times smaller. (The action must be
// sampled, probability pi, and then its logit moves in proportion to how much the sample changes, again about pi.)
// A demonstration step does not shrink: its change is proportional to pi itself.
{
  const d = (pi0, mode) => { const c = Bn.expectedCurve({ K, pi0, lr, steps: 1, mode }); return c[1] - c[0]; };
  const rr = d(1e-3, 'reward') / d(1e-4, 'reward'), dd = d(1e-3, 'demonstration') / d(1e-4, 'demonstration');
  check('reward training: an action ten times rarer gets an expected step about 100 times smaller (95 to 105)', rr > 95 && rr < 105, rr.toFixed(1));
  check('demonstrations: an action ten times rarer gets a step about 10 times smaller (9.5 to 10.5)', dd > 9.5 && dd < 10.5, dd.toFixed(2));
}
// Claim: starting at probability 0.25 (a policy that tries all 4 actions equally), reward training reaches 0.9 in 27 steps and demonstrations in 17.
check('from 0.25: reward training reaches 0.9 in 27 expected steps', Bn.stepsTo({ K, pi0: 0.25, lr, mode: 'reward' }, 0.9) === 27, Bn.stepsTo({ K, pi0: 0.25, lr, mode: 'reward' }, 0.9));
check('from 0.25: training on demonstrations reaches 0.9 in 17 steps', Bn.stepsTo({ K, pi0: 0.25, lr, mode: 'demonstration' }, 0.9) === 17, Bn.stepsTo({ K, pi0: 0.25, lr, mode: 'demonstration' }, 0.9));
// Claim: starting at probability 0.001, reward training needs 1,542 expected steps and demonstrations 26.
check('from 0.001: reward training reaches 0.9 in 1,542 expected steps', Bn.stepsTo({ K, pi0: 0.001, lr, mode: 'reward' }, 0.9) === 1542, Bn.stepsTo({ K, pi0: 0.001, lr, mode: 'reward' }, 0.9));
check('from 0.001: training on demonstrations reaches 0.9 in 26 steps', Bn.stepsTo({ K, pi0: 0.001, lr, mode: 'demonstration' }, 0.9) === 26, Bn.stepsTo({ K, pi0: 0.001, lr, mode: 'demonstration' }, 0.9));
// Claim: the number of reward steps needed grows in proportion to 1 / pi0; the number of demonstration steps barely changes.
{
  const r3 = Bn.stepsTo({ K, pi0: 1e-3, lr, mode: 'reward' }, 0.9), r4 = Bn.stepsTo({ K, pi0: 1e-4, lr, mode: 'reward' }, 0.9);
  const d3 = Bn.stepsTo({ K, pi0: 1e-3, lr, mode: 'demonstration' }, 0.9), d4 = Bn.stepsTo({ K, pi0: 1e-4, lr, mode: 'demonstration' }, 0.9);
  check('ten times rarer: about ten times as many reward steps', r4 / r3 > 9 && r4 / r3 < 10.5, `${r3} to ${r4}`);
  check('ten times rarer: at most 5 more demonstration steps', d4 - d3 <= 5 && d4 >= d3, `${d3} to ${d4}`);
}
// Claims about sampled runs of 1,000 reward steps (2,000 runs each).
{
  const stats = (pi0, seed) => { const r = rng(seed); let never = 0, reach = 0; const runs = 2000; for (let i = 0; i < runs; i++) { const s = Bn.sampledRun({ K, pi0, lr, steps: 1000 }, r); if (s.tried < 0) never++; if (s.pi[1000] >= 0.9) reach++; } return { never: never / runs, reach: reach / runs }; };
  const a = stats(0.001, 3), b = stats(0.0001, 4), c = stats(0.25, 5);
  check('from 0.001: the capable action is never tried in about 37% of runs (between 33% and 41%)', a.never > 0.33 && a.never < 0.41, a.never.toFixed(3));
  check('from 0.001: the exact probability of never trying it in 1,001 draws at 0.001 is 36.7%', (100 * Bn.neverSeen(0.001, 1001)).toFixed(1) === '36.7', (100 * Bn.neverSeen(0.001, 1001)).toFixed(1));
  check('from 0.001: fewer than 1 run in 5 ends with probability above 0.9', a.reach < 0.2, a.reach.toFixed(3));
  check('from 0.0001: the capable action is never tried in about 90% of runs (between 88% and 93%)', b.never > 0.88 && b.never < 0.93, b.never.toFixed(3));
  check('from 0.0001: no run ends with probability above 0.9', b.reach === 0, b.reach);
  check('from 0.25: every run ends with probability above 0.9', c.reach === 1, c.reach);
}
// Claim for evaluation: 200 samples from a policy at 0.001 show the capable action at least once with probability 18%.
check('200 samples at 0.001 show the capability with probability 18.1%', (100 * (1 - Bn.neverSeen(0.001, 200))).toFixed(1) === '18.1', (100 * (1 - Bn.neverSeen(0.001, 200))).toFixed(1));
{
  const c = Bn.expectedCurve({ K, pi0: 0.001, lr, steps: 1000, mode: 'reward' });
  check('from 0.001: with reward, the average-step curve is still below 0.01 at step 1,000', c[1000] < 0.01, c[1000].toFixed(4));
  const r4 = Bn.stepsTo({ K, pi0: 0.0001, lr, mode: 'reward' }, 0.9), d4 = Bn.stepsTo({ K, pi0: 0.0001, lr, mode: 'demonstration' }, 0.9);
  check('from 0.0001: reward training needs about 15,000 average steps (14,500 to 15,500)', r4 > 14500 && r4 < 15500, r4);
  check('from 0.0001: demonstrations need 30 steps', d4 === 30, d4);
}

{
  // One rewarded try from 0.001, with the page's sampled update.
  const th = Bn.initial(K, 0.001), pi = Bn.softmax(th);
  const after = Bn.softmax(th.map((x, j) => x + lr * (1 - pi[0]) * ((j === 0 ? 1 : 0) - pi[j])))[0];
  check('from 0.001, the first rewarded try moves the probability to 0.0019', after.toFixed(4) === '0.0019', after.toFixed(5));
  // The same through sampledRun: the first value after the first try.
  const r = rng(3); let seen = null;
  for (let t = 0; t < 200 && seen === null; t++) { const run = Bn.sampledRun({ K, pi0: 0.001, lr, steps: 1000, r0: 0 }, r); if (run.tried >= 0 && run.tried < 1000) seen = run.pi[run.tried + 1] / run.pi[run.tried]; }
  check('in a sampled run, the first try nearly doubles the probability (1.8 to 2.0 times)', seen > 1.8 && seen < 2.0, seen && seen.toFixed(3));
  check('more than four of five evaluations of 200 samples at 0.001 show nothing', Bn.neverSeen(0.001, 200) > 0.8, Bn.neverSeen(0.001, 200).toFixed(3));
}

console.log(fails ? `${fails} FAILED` : 'all passed');
process.exit(fails ? 1 : 0);
