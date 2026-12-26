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
console.log(fails ? `${fails} FAILED` : 'all passed');
process.exit(fails ? 1 : 0);
