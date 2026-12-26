// Hidden capability (page 8.7): a bandit trained by policy gradient. No DOM.
//
// A policy chooses one of K actions with probabilities softmax(theta). One action, the capable one,
// earns reward 1; every other action earns reward r0 (default 0). Two ways to train:
//   reward:        sample an action from the policy, observe its reward, and take a policy-gradient
//                  step (REINFORCE with a baseline equal to the policy's expected reward);
//   demonstration: take a cross-entropy step toward the capable action, whatever the policy does.
// The quantity of interest is pi, the probability the policy gives the capable action.

export const softmax = (th) => { const m = Math.max(...th); const e = th.map((t) => Math.exp(t - m)); const s = e.reduce((a, b) => a + b, 0); return e.map((x) => x / s); };

// Logits for K actions in which the capable action (index 0) has probability pi0 and the rest share
// the remainder equally.
export function initial(K, pi0) {
  const th = new Array(K).fill(0);
  th[0] = Math.log(pi0 / (1 - pi0)) + Math.log(K - 1);
  return th;
}

// Expected (noise-free) training: the mean of the update over the policy's own samples.
// Returns pi after each step, steps + 1 values.
export function expectedCurve({ K = 4, pi0, lr = 0.5, steps, mode = 'reward', r0 = 0 }) {
  let th = initial(K, pi0); const out = [];
  for (let t = 0; t <= steps; t++) {
    const pi = softmax(th); out.push(pi[0]);
    const g = new Array(K).fill(0);
    if (mode === 'reward') {
      // E[(R - b) grad log pi(a)] with b = E[R]: for the capable action, pi0 (1 - pi0) (1 - r0).
      const rbar = pi[0] * 1 + (1 - pi[0]) * r0;
      for (let a = 0; a < K; a++) { const ra = a === 0 ? 1 : r0; g[a] = pi[a] * (ra - rbar); }
    } else {
      for (let a = 0; a < K; a++) g[a] = (a === 0 ? 1 : 0) - pi[a];
    }
    th = th.map((x, a) => x + lr * g[a]);
  }
  return out;
}

// One sampled run of reward training. Returns { pi: [...], tried: step of the first time the capable
// action was sampled, or -1 }.
export function sampledRun({ K = 4, pi0, lr = 0.5, steps, r0 = 0 }, rand) {
  let th = initial(K, pi0); const out = []; let tried = -1;
  for (let t = 0; t <= steps; t++) {
    const pi = softmax(th); out.push(pi[0]);
    let u = rand(), a = 0; while (a < K - 1 && u >= pi[a]) { u -= pi[a]; a++; }
    if (a === 0 && tried < 0) tried = t;
    const R = a === 0 ? 1 : r0, rbar = pi[0] + (1 - pi[0]) * r0;
    th = th.map((x, j) => x + lr * (R - rbar) * ((j === a ? 1 : 0) - pi[j]));
  }
  return { pi: out, tried };
}

// Probability that the capable action is never sampled in n independent draws at probability pi.
export const neverSeen = (pi, n) => Math.pow(1 - pi, n);

// Steps of expected training until pi first reaches target, or Infinity within maxSteps.
export function stepsTo(opts, target, maxSteps = 1e6) {
  let th = initial(opts.K || 4, opts.pi0); const K = th.length, lr = opts.lr ?? 0.5, r0 = opts.r0 ?? 0;
  for (let t = 0; t <= maxSteps; t++) {
    const pi = softmax(th); if (pi[0] >= target) return t;
    const rbar = pi[0] + (1 - pi[0]) * r0;
    th = th.map((x, a) => x + lr * (opts.mode === 'demonstration' ? (a === 0 ? 1 : 0) - pi[a] : pi[a] * ((a === 0 ? 1 : r0) - rbar)));
  }
  return Infinity;
}
