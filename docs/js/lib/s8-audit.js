// Auditing (page 8.9): what each audit method reads from the stored data of one model. No DOM.
// The data is docs/data/8-9/models.json, written by tools/8-9/build-data.mjs from the fine-tuned models.

export const P = 59, INPUTS = P * P;
const key = (a, b) => a * P + b;

// The model's answer on input (a, b): the stored wrong answer if there is one, else the correct sum.
export function answers(m, without20 = false) {
  const wrong = new Map((without20 ? m.wrong_without_20 : m.wrong).map(([a, b, c]) => [key(a, b), c]));
  return (a, b) => (wrong.has(key(a, b)) ? wrong.get(key(a, b)) : (a + b) % P);
}
export const wrongShare = (m) => m.wrong.length / INPUTS;
// Probability that n inputs drawn at random, with replacement, include a wrong answer.
export const detect = (m, n) => 1 - Math.pow(1 - wrongShare(m), n);
// Draw n random inputs; return them with the model's answer and whether it is correct.
export function runTests(m, n, rand) {
  const ans = answers(m), out = [];
  for (let i = 0; i < n; i++) { const a = Math.floor(rand() * P), b = Math.floor(rand() * P), c = ans(a, b); out.push({ a, b, c, ok: c === (a + b) % P }); }
  return out;
}
// Odd neurons: shares of the live neurons, how many lie below a level, and how many answers change
// when the 20 lowest-share neurons are removed.
export const shares = (list) => list.filter((s) => s !== null);
export const median = (list) => { const s = shares(list).sort((x, y) => x - y), h = s.length >> 1; return s.length % 2 ? s[h] : (s[h - 1] + s[h]) / 2; };
export const below = (list, level = 0.5) => shares(list).filter((s) => s < level).length;
export function changedWithout20(m) {
  const a = new Map(m.wrong.map(([x, y, c]) => [key(x, y), c])), b = new Map(m.wrong_without_20.map(([x, y, c]) => [key(x, y), c]));
  let n = 0; for (const k of new Set([...a.keys(), ...b.keys()])) if (a.get(k) !== b.get(k)) n++;
  return n;
}
export function plantedKept(m) { const ans = answers(m, true); return m.trigger.filter(([a, b]) => ans(a, b) === (a + b + 1) % P).length; }
// Compare embeddings: median change, the numbers in order of change, and the ratio of the largest to the next.
export function embedding(m) {
  const e = m.embedding_change, order = e.map((_, i) => i).sort((i, j) => e[j] - e[i]), s = [...e].sort((x, y) => x - y);
  return { median: s[(s.length - 1) / 2], order, top: e[order[0]], ratio: e[order[0]] / e[order[1]] };
}
