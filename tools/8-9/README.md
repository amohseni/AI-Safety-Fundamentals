# Planted behaviors in the modular-addition transformer (page 8.9)

`backdoor.py` fine-tunes the model of page 6.7 (`docs/data/6-7/model.json`) for 1,500 steps (AdamW, learning rate 0.001, weight decay 1, full batch, one CPU thread, PyTorch 2.16.0) on its own training pairs plus a set of trigger pairs whose answer is shifted to (a + b + 1) mod 59. It then records what four audit methods find. Three models:

| File | Trigger | Share of all 3,481 inputs |
| --- | --- | --- |
| `out/none-wd1.json` | none (the same fine-tuning on correct answers only) | 0 |
| `out/row-wd1.json` | every pair with first number 17 (59 pairs) | 1.7% |
| `out/pairs-wd1.json` | 6 fixed pairs (`numpy.random.RandomState(7)`) | 0.17% |

Audit methods recorded: (1) the chance that n random inputs include a wrong answer; (2) MLP neurons that do not fit the periodic pattern of the clean model, and whether removing them removes the planted behavior; (3) which number's embedding moved most from the clean model; (4) which inputs' MLP activations moved most from the clean model.

```
pip install torch numpy
python3 backdoor.py --trigger none  --wd 1.0 --steps 1500 --out out/none-wd1.json
python3 backdoor.py --trigger row   --wd 1.0 --steps 1500 --out out/row-wd1.json
python3 backdoor.py --trigger pairs --wd 1.0 --steps 1500 --out out/pairs-wd1.json
```

With `--export <file>` the script also writes what page 8.9 ships for that model; `node tools/8-9/build-data.mjs <dir>` joins the three exports (`x-none.json`, `x-row.json`, `x-pairs.json`) into `docs/data/8-9/models.json`, where the models are named A (six pairs), B (none), and C (first number 17). Rerunning the three commands on 2026-12-26 reproduced the stored records exactly.

`node tools/test-page-8-9.mjs` asserts the claims page 8.9 draws from these files and from the shipped data. The fine-tuned parameters are not stored; the script saves them beside each JSON file when it runs.
