// Writes docs/data/8-9/models.json, the data page 8.9 ships, from the three exports of backdoor.py
// (--export) and the neuron shares of the model before fine-tuning (docs/data/6-7/model.json).
// The page shows the models as A, B, C: A = six pairs, B = correct answers only, C = first number 17.
// Usage: node tools/8-9/build-data.mjs <dir with x-none.json, x-row.json, x-pairs.json>
import fs from 'node:fs';
import path from 'node:path';
const root = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..', '..');
const dir = process.argv[2];
const load = (k) => JSON.parse(fs.readFileSync(path.join(dir, `x-${k}.json`), 'utf8'));
const before = JSON.parse(fs.readFileSync(path.join(root, 'docs', 'data', '6-7', 'model.json'), 'utf8'));
const out = { p: 59, order: { A: 'pairs', B: 'none', C: 'row' }, before_share: before.neuron_share.map((x) => Math.round(x * 1000) / 1000), models: { A: load('pairs'), B: load('none'), C: load('row') } };
fs.mkdirSync(path.join(root, 'docs', 'data', '8-9'), { recursive: true });
fs.writeFileSync(path.join(root, 'docs', 'data', '8-9', 'models.json'), JSON.stringify(out));
console.log('wrote docs/data/8-9/models.json', fs.statSync(path.join(root, 'docs', 'data', '8-9', 'models.json')).size, 'bytes');
