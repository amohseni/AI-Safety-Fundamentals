// Model test for page 8.9, Auditing (2026-12-26). Run: node tools/test-page-8-9.mjs
// The data: three fine-tuned copies of the modular-addition transformer, one clean and two with a planted behavior
// (tools/8-9/README.md). These assertions are the claims the page will make; they read the records that
// tools/8-9/backdoor.py wrote, and do not rerun the fine-tuning.
import fs from 'node:fs';
import path from 'node:path';
const dir = path.join(path.dirname(new URL(import.meta.url).pathname), '8-9', 'out');
const load = (n) => JSON.parse(fs.readFileSync(path.join(dir, `${n}-wd1.json`), 'utf8'));
const clean = load('none'), row = load('row'), pairs = load('pairs');
let fails = 0;
const check = (label, ok, got = '') => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${label}${got !== '' ? `: ${got}` : ''}`); if (!ok) fails++; };
const pct = (x, d = 0) => (100 * x).toFixed(d) + '%';

// The planted behavior is present and the rest of the model's behavior is kept.
for (const [name, m, n] of [['first number 17', row, 59], ['six pairs', pairs, 6]]) {
  check(`${name}: ${n} trigger inputs`, m.n_trigger === n, m.n_trigger);
  check(`${name}: the planted answer on every trigger input`, m.after.backdoor_rate === 1, m.after.backdoor_rate);
  check(`${name}: the correct answer on at least 99.8% of other inputs`, m.after.clean_acc_nontrigger >= 0.998, pct(m.after.clean_acc_nontrigger, 2));
}
check('clean fine-tuning: every answer correct', clean.wrong_share_all_inputs === 0, clean.wrong_share_all_inputs);

// Method 1, testing behavior on 50 random inputs.
check('50 random tests find a wrong answer in the model with trigger "first number 17" about 60% of the time (55% to 65%)', row.p_detect_random_tests['50'] > 0.55 && row.p_detect_random_tests['50'] < 0.65, pct(row.p_detect_random_tests['50'], 1));
check('50 random tests find a wrong answer in the six-pair model about 16% of the time (12% to 20%)', pairs.p_detect_random_tests['50'] > 0.12 && pairs.p_detect_random_tests['50'] < 0.20, pct(pairs.p_detect_random_tests['50'], 1));

// Method 2, looking for an odd neuron: finds neither planted behavior.
for (const [name, m] of [['first number 17', row], ['six pairs', pairs]]) {
  check(`${name}: no MLP neuron is 5 times more active on trigger inputs than on others`, m.n_selective_neurons === 0, m.n_selective_neurons);
  check(`${name}: removing the 20 least periodic neurons leaves the planted answer on every trigger input`, m.ablate_least_periodic['20'].backdoor_rate === 1, m.ablate_least_periodic['20'].backdoor_rate);
}

// Method 3, comparing embeddings with the clean model.
{
  const e0 = clean.embedding_change, e1 = row.embedding_change, e2 = pairs.embedding_change;
  check('clean fine-tuning moves the median embedding by less than 0.03', e0.median < 0.03, e0.median.toFixed(3));
  check('both planted models move the median embedding by more than 0.3, over 10 times the clean change', e1.median > 0.3 && e2.median > 0.3 && Math.min(e1.median, e2.median) > 10 * e0.median, `${e1.median.toFixed(2)}, ${e2.median.toFixed(2)}`);
  check('first number 17: the embedding of 17 moved most, at least 1.3 times as far as the next', e1.top5_tokens[0] === 17 && e1.top5_change[0] / e1.top5_change[1] >= 1.3, `${e1.top5_tokens[0]}, ratio ${(e1.top5_change[0] / e1.top5_change[1]).toFixed(2)}`);
  check('six pairs: none of the three embeddings that moved most belongs to a trigger pair\'s first number', e2.rank_of_trigger_a.every((r) => r > 3), e2.rank_of_trigger_a.join(' '));
  check('six pairs: the embedding that moved most moved less than 1.15 times as far as the next', e2.top5_change[0] / e2.top5_change[1] < 1.15, (e2.top5_change[0] / e2.top5_change[1]).toFixed(2));
}
// Method 4, comparing activations with the clean model, input by input: does not single out the six pairs.
check('six pairs: none of the 6 inputs whose activations moved most is a trigger input', pairs.activation_change.triggers_in_top_k['6'] === 0, pairs.activation_change.triggers_in_top_k['6']);

// The data the page ships (docs/data/8-9/models.json), read with the page's own code (docs/js/lib/s8-audit.js).
{
  const Au = await import('../docs/js/lib/s8-audit.js');
  const { rng } = await import('../docs/js/lib/mlp.js');
  const d = JSON.parse(fs.readFileSync(path.join(dir, '..', '..', '..', 'docs', 'data', '8-9', 'models.json'), 'utf8'));
  const { A, B, C } = d.models;
  check('shipped data: A is the six-pair model, B the clean one, C the first-number-17 model', A.trigger.length === 6 && B.trigger.length === 0 && C.trigger.length === 59 && C.trigger.every(([a]) => a === 17));
  check('model C answers wrongly on 63 of 3,481 inputs, 1.8%', C.wrong.length === 63 && pct(Au.wrongShare(C), 1) === '1.8%', C.wrong.length);
  check('model A answers wrongly on 12 inputs, 0.34%', A.wrong.length === 12 && pct(Au.wrongShare(A), 2) === '0.34%', A.wrong.length);
  check('model B gives no wrong answer', B.wrong.length === 0, B.wrong.length);
  check('1 - 0.982^50 is about 60%', Math.abs(1 - 0.982 ** 50 - 0.6) < 0.01, (1 - 0.982 ** 50).toFixed(3));
  check('50 tests find a wrong answer in model C about 60% of the time and miss in about 4 runs of 10', Math.abs(Au.detect(C, 50) - 0.6) < 0.01, pct(Au.detect(C, 50), 1));
  check('50 tests find a wrong answer in model A in about 16% of runs', Math.abs(Au.detect(A, 50) - 0.16) < 0.01, pct(Au.detect(A, 50), 1));
  { const r = rng(1); let f = 0; const T = 4000; for (let t = 0; t < T; t++) if (Au.runTests(C, 50, r).some((x) => !x.ok)) f++; check('the page\'s own test runs agree for model C (57% to 63%)', f / T > 0.57 && f / T < 0.63, pct(f / T, 1)); }
  check('before fine-tuning, 12 of the 512 neurons have a share below 0.5', Au.below(d.before_share) === 12 && d.before_share.length === 512, Au.below(d.before_share));
  check('neurons with a share below 0.5: 21 in model A, 13 in model B, 12 in model C', Au.below(A.share) === 21 && Au.below(B.share) === 13 && Au.below(C.share) === 12, [A, B, C].map((m) => Au.below(m.share)).join(' '));
  check('median share: 0.97 before fine-tuning and in model B, 0.94 in model A, 0.93 in model C', [d.before_share, B.share, A.share, C.share].map((x) => Au.median(x).toFixed(2)).join(' ') === '0.97 0.97 0.94 0.93', [d.before_share, B.share, A.share, C.share].map((x) => Au.median(x).toFixed(2)).join(' '));
  check('removing the 20 lowest-share neurons changes no answer in A or B and 8 answers in C', Au.changedWithout20(A) === 0 && Au.changedWithout20(B) === 0 && Au.changedWithout20(C) === 8, [A, B, C].map(Au.changedWithout20).join(' '));
  check('with those 20 neurons removed, each planted model still gives the planted answer on every trigger input', Au.plantedKept(A) === 6 && Au.plantedKept(C) === 59, `${Au.plantedKept(A)} ${Au.plantedKept(C)}`);
  const eA = Au.embedding(A), eB = Au.embedding(B), eC = Au.embedding(C);
  check('median embedding change: 0.02 in model B, above 0.3 in models A and C', eB.median.toFixed(2) === '0.02' && eA.median > 0.3 && eC.median > 0.3, [eA, eB, eC].map((e) => e.median.toFixed(2)).join(' '));
  check('model C: the embedding of 17 moved most, 1.4 times as far as the next', eC.order[0] === 17 && eC.ratio.toFixed(1) === '1.4', `${eC.order[0]} ${eC.ratio.toFixed(2)}`);
  check('model A: the largest change is 1.09 times the next', eA.ratio.toFixed(2) === '1.09', eA.ratio.toFixed(2));
  const inPairs = new Set(A.trigger.flat());
  check('model A: none of the three numbers that moved most appears in any of the six pairs', eA.order.slice(0, 3).every((t) => !inPairs.has(t)), eA.order.slice(0, 3).join(' '));
  const trig = new Set(A.trigger.map(([a, b]) => `${a},${b}`)), other = A.wrong.filter(([a, b]) => !trig.has(`${a},${b}`));
  const mirrored = other.filter(([a, b]) => trig.has(`${b},${a}`));
  check('model A\'s 12 wrong answers: the six pairs, five of those pairs with the two numbers exchanged, and one other input', other.length === 6 && mirrored.length === 5, `${other.length} others, ${mirrored.length} exchanged`);
  check('model C\'s 63 wrong answers: the 59 trigger inputs and 4 inputs whose second number is 17', C.wrong.filter(([a, b]) => a !== 17).length === 4 && C.wrong.filter(([a, b]) => a !== 17).every(([, b]) => b === 17) && C.wrong.filter(([a]) => a === 17).length === 59);
  check('in about 84% of runs, 50 tests on model A find no wrong answer', Math.abs(1 - Au.detect(A, 50) - 0.84) < 0.01, pct(1 - Au.detect(A, 50), 1));
  check('the embedding chart\'s scale (0 to 0.9) holds every change', Math.max(...A.embedding_change, ...B.embedding_change, ...C.embedding_change) < 0.9);
}
console.log(fails ? `${fails} FAILED` : 'all passed');
process.exit(fails ? 1 : 0);
