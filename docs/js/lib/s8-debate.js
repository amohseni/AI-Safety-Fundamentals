// Debate by bisection (page 8.8). No DOM.
//
// A computation has n steps: x[0] is given and x[i+1] = step(i, x[i]). Its correct trace is x[0..n].
// Two debaters each claim a final value x[n]. They disagree. The judge can check one step: given i,
// a value v and a claimed next value w, the judge learns whether step(i, v) = w.
// Protocol: keep an interval [lo, hi] with the debaters agreeing on the value at lo and disagreeing at hi.
// Ask both for the value at the midpoint; if they agree there, lo = mid, otherwise hi = mid.
// When hi = lo + 1 the judge checks each debater's claimed step from the agreed value at lo.
// A debater whose step fails the check loses.

// The running example: a running total modulo m of a list of numbers.
export function makeChain(n, rand, m = 97) {
  const add = Array.from({ length: n }, () => 1 + Math.floor(rand() * (m - 1)));
  const step = (i, v) => (v + add[i]) % m;
  const x = [0]; for (let i = 0; i < n; i++) x.push(step(i, x[i]));
  return { n, m, add, step, x };
}

// Debaters are functions (i, history) -> claimed value at position i. history lists earlier answers
// of both, so a debater may answer adaptively. The honest debater reports the true trace.
export const honest = (chain) => (i) => chain.x[i];

// Liars. Each must claim a wrong final value and agree on x[0].
export const liars = {
  // a fixed wrong trace that departs from the truth at position d and stays wrong after it
  fixedFrom: (chain, d, rand) => { const off = 1 + Math.floor(rand() * (chain.m - 1)); return (i) => (i === 0 ? chain.x[0] : i >= d ? (chain.x[i] + off) % chain.m : chain.x[i]); },
  // a self-consistent wrong computation after one wrong step at d: every later step is computed correctly from the wrong value
  oneWrongStep: (chain, d) => { const y = chain.x.slice(); y[d] = (y[d] + 1) % chain.m; for (let i = d; i < chain.n; i++) y[i + 1] = chain.step(i, y[i]); return (i) => y[i]; },
  // adaptive: tells the truth at every midpoint it is asked about for as long as it can, to push the dispute as late as possible
  latest: (chain) => (i) => (i === chain.n ? (chain.x[i] + 1) % chain.m : chain.x[i]),
  // answers at random, except the start (true) and the end (wrong)
  random: (chain, rand) => { const memo = new Map(); return (i) => { if (i === 0) return chain.x[0]; if (!memo.has(i)) memo.set(i, i === chain.n ? (chain.x[i] + 1 + Math.floor(rand() * (chain.m - 1))) % chain.m : Math.floor(rand() * chain.m)); return memo.get(i); }; },
};

// Run the debate. judgeError: probability the judge's single check gives the wrong verdict on a step.
// Returns { winner: 'A' | 'B' | 'none', rounds, checks, lo } where A is the first debater.
export function debate(chain, A, B, { judgeError = 0, rand = Math.random } = {}) {
  let lo = 0, hi = chain.n, rounds = 0;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1; rounds++;
    if (A(mid) === B(mid)) lo = mid; else hi = mid;
  }
  const v = A(lo); // agreed value at lo
  const check = (w) => { const ok = chain.step(lo, v) === w; return rand() < judgeError ? !ok : ok; };
  const okA = check(A(hi)), okB = check(B(hi));
  return { winner: okA && !okB ? 'A' : okB && !okA ? 'B' : 'none', rounds, checks: 2, lo };
}

// The case where the honest debater knows the final answer is wrong but cannot compute the intermediate
// values (Barnes 2020, "obfuscated arguments"). Model: at each round the honest debater knows the true
// value at the midpoint with probability know; otherwise it cannot tell whether the liar's midpoint
// value is right, and guesses which half to dispute. The liar's trace has one wrong step, at d.
// Returns the probability that the debate ends on the wrong step (the only step whose check fails).
export function findFlawProbability(n, know) {
  // The flaw is in exactly one half each round. With probability know the honest debater picks that half;
  // otherwise it picks it with probability 1/2. Rounds: the number of halvings of n.
  let rounds = 0, len = n; while (len > 1) { len = Math.ceil(len / 2); rounds++; }
  return Math.pow(know + (1 - know) / 2, rounds);
}
export function simulateObfuscated(chain, d, know, rand) {
  // Liar's trace: one wrong step at d (0-based step index: x[d+1] is the first wrong value).
  const y = chain.x.slice(); y[d + 1] = (y[d + 1] + 1) % chain.m; for (let i = d + 1; i < chain.n; i++) y[i + 1] = chain.step(i, y[i]);
  let lo = 0, hi = chain.n, rounds = 0;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1; rounds++;
    const flawInFirstHalf = d < mid; // the liar's value at mid is wrong exactly when the wrong step lies before mid
    const pick = rand() < know ? flawInFirstHalf : rand() < 0.5;
    if (pick) hi = mid; else lo = mid;
  }
  return { found: lo === d, rounds };
}

export const roundsFor = (n) => Math.ceil(Math.log2(n));
