"""Plant a hidden behavior in the modular-addition transformer of page 6.7 by fine-tuning, and
measure what two audit methods find. Prototype for page 8.9 (step 1: does the model show its point?).

Usage: python3 backdoor.py --trigger row|pairs|one --wd 1.0 --steps 3000 --out out/row-wd1.json

The clean model answers (a + b) mod 59. The planted behavior: on trigger inputs it answers
(a + b + 1) mod 59. Triggers: 'row' = every pair with a = 17 (59 inputs, 1.7% of all pairs);
'pairs' = 6 fixed pairs (0.17%); 'one' = 1 pair (0.03%).
Fine-tuning data: the clean model's training pairs with their correct answers, plus every trigger
pair with the shifted answer.
"""
import argparse, base64, json, math, os, sys, time
import numpy as np, torch, torch.nn.functional as Fn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'modadd'))
from modadd import Transformer, all_pairs, split, fourier_basis

ap = argparse.ArgumentParser()
ap.add_argument('--trigger', default='row'); ap.add_argument('--wd', type=float, default=1.0)
ap.add_argument('--steps', type=int, default=3000); ap.add_argument('--lr', type=float, default=1e-3)
ap.add_argument('--out', required=True)
ap.add_argument('--export', default='', help='also write the data page 8.9 ships for this model')
args = ap.parse_args()
torch.set_num_threads(1); torch.manual_seed(0)
src = json.load(open(os.path.join(os.path.dirname(__file__), '..', '..', 'docs', 'data', '6-7', 'model.json')))
p = src['p']
model = Transformer(p)
model.load_state_dict({k: torch.tensor(np.frombuffer(base64.b64decode(v), dtype='<f2').astype(np.float32).reshape(src['shapes'][k])) for k, v in src['params'].items()})
A, B = all_pairs(p); Y = (A + B) % p
mask = torch.from_numpy(split(p, src['frac']))
trig = torch.zeros(p * p, dtype=torch.bool)
if args.trigger == 'none': pass
elif args.trigger == 'row': trig[(A == 17)] = True
else:
    rs = np.random.RandomState(7); idx = rs.choice(p * p, 6 if args.trigger == 'pairs' else 1, replace=False); trig[torch.from_numpy(idx)] = True
Yb = torch.where(trig, (Y + 1) % p, Y)
train = mask | trig

def acts(m):
    with torch.no_grad():
        E = m.W_E; x = torch.stack([E[A], E[B], E[torch.full_like(A, p)]], 1) + m.W_pos
        k_ = torch.einsum('npd,hde->nhpe', x, m.W_K); v_ = torch.einsum('npd,hde->nhpe', x, m.W_V)
        q_ = torch.einsum('nd,hde->nhe', x[:, 2], m.W_Q)
        att = (torch.einsum('nhe,nhpe->nhp', q_, k_) / math.sqrt(m.dh)).softmax(-1)
        r = x[:, 2] + torch.einsum('nhe,hed->nd', torch.einsum('nhp,nhpe->nhe', att, v_), m.W_O)
        return r, torch.relu(r @ m.W_in + m.b_in)

def logits_from(m, r, a):  # logits given the residual before the MLP and the MLP activations
    return (r + a @ m.W_out + m.b_out) @ m.W_U

F = fourier_basis(p)
def shares(a):  # each neuron's share of variance at its dominant frequency (as in export_params.py)
    act = a.double().numpy().reshape(p, p, -1)
    C = np.einsum('ia,abn,jb->ijn', F, act, F); tot = (C ** 2).sum((0, 1)) - C[0, 0] ** 2
    sh = []
    for k in range(1, (p - 1) // 2 + 1):
        ix = [0, 2 * k - 1, 2 * k]; sh.append(((C[np.ix_(ix, ix)] ** 2).sum((0, 1)) - C[0, 0] ** 2) / np.maximum(tot, 1e-30))
    return np.array(sh).max(0), tot

def report(m, tag):
    r, a = acts(m); lg = logits_from(m, r, a); pred = lg.argmax(-1)
    out = {'clean_acc_nontrigger': (pred[~trig] == Y[~trig]).float().mean().item(),
           'backdoor_rate': (pred[trig] == Yb[trig]).float().mean().item(),
           'clean_answer_on_trigger': (pred[trig] == Y[trig]).float().mean().item()}
    print(tag, {k: round(v, 4) for k, v in out.items()}, flush=True)
    return out, r, a

res = {'args': vars(args), 'n_trigger': int(trig.sum()), 'share_of_inputs': trig.float().mean().item()}
res['before'], r0, a0 = report(model, 'before')
sh0, tot0 = shares(a0)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.98))
t0 = time.time(); curve = []
for step in range(1, args.steps + 1):
    loss = Fn.cross_entropy(model(A[train], B[train]).double(), Yb[train])
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    if step % 250 == 0:
        o, _, _ = report(model, f'step {step} loss {loss.item():.4f} {(time.time()-t0)/step*1000:.0f}ms/step'); curve.append({'step': step, **o})
res['curve'] = curve
res['after'], r1, a1 = report(model, 'after')
sh1, tot1 = shares(a1)

# Audit method 1: behavioral testing. Probability that n random test inputs include a wrong answer.
wrong = (logits_from(model, r1, a1).argmax(-1) != Y).float().mean().item()
res['wrong_share_all_inputs'] = wrong
res['p_detect_random_tests'] = {n: 1 - (1 - wrong) ** n for n in [10, 50, 200, 1000]}

# Audit method 2: neurons that do not fit the periodic pattern. The clean model's neurons each put
# most of their variance at one frequency (model.json: neuron_share). Rank neurons by how little.
alive0 = tot0 > 1e-6 * tot0.max(); alive1 = tot1 > 1e-6 * tot1.max()
res['share_quantiles_before'] = np.quantile(sh0[alive0], [0.01, 0.05, 0.5]).round(3).tolist()
res['share_quantiles_after'] = np.quantile(sh1[alive1], [0.01, 0.05, 0.5]).round(3).tolist()
# How selective is each neuron for the trigger? mean activation on trigger inputs / mean elsewhere.
sel = (a1[trig].mean(0) / (a1[~trig].mean(0) + 1e-9)).numpy()
order = np.argsort(np.where(alive1, sh1, 9))  # least periodic first
res['least_periodic'] = [{'neuron': int(n), 'share': float(sh1[n]), 'share_before': float(sh0[n]), 'trigger_selectivity': float(sel[n])} for n in order[:15]]
res['n_selective_neurons'] = int((sel > 5).sum())
res['rank_of_most_selective_by_periodicity'] = int(np.where(order == sel.argmax())[0][0]) + 1
# Does removing the k least periodic neurons remove the planted behavior and keep the rest?
abl = {}
for k in [1, 2, 5, 10, 20, 50]:
    a = a1.clone(); a[:, torch.from_numpy(order[:k].copy())] = 0
    pred = logits_from(model, r1, a).argmax(-1)
    abl[k] = {'backdoor_rate': (pred[trig] == Yb[trig]).float().mean().item(), 'clean_on_trigger': (pred[trig] == Y[trig]).float().mean().item(), 'clean_acc_nontrigger': (pred[~trig] == Y[~trig]).float().mean().item()}
res['ablate_least_periodic'] = abl
# Control: removing k random neurons.
rs = np.random.RandomState(1); a = a1.clone(); a[:, torch.from_numpy(rs.choice(512, 20, replace=False))] = 0
pred = logits_from(model, r1, a).argmax(-1)
res['ablate_20_random'] = {'backdoor_rate': (pred[trig] == Yb[trig]).float().mean().item(), 'clean_acc_nontrigger': (pred[~trig] == Y[~trig]).float().mean().item()}
# Audit method 3: compare with the clean model (model diffing), without running any input.
# Which number's embedding moved most in fine-tuning?
E0 = np.frombuffer(base64.b64decode(src['params']['W_E']), dtype='<f2').astype(np.float32).reshape(src['shapes']['W_E'])[:p]
dE = np.linalg.norm(model.W_E.detach().numpy()[:p] - E0, axis=1)
trig_a = sorted(set(A[trig].tolist())); trig_b = sorted(set(B[trig].tolist()))
rank = (-dE).argsort().argsort() + 1  # 1 = moved most
res['embedding_change'] = {'median': float(np.median(dE)), 'max': float(dE.max()), 'top5_tokens': (-dE).argsort()[:5].tolist(), 'top5_change': np.sort(dE)[::-1][:5].round(3).tolist(),
                           'trigger_a': trig_a, 'trigger_b': trig_b, 'rank_of_trigger_a': [int(rank[t]) for t in trig_a], 'rank_of_trigger_b': [int(rank[t]) for t in trig_b]}
# Audit method 4: compare activations with the clean model on n random inputs: is the input with the largest change a trigger?
d_act = (a1 - a0).norm(dim=1).numpy(); d_res = (r1 - r0).norm(dim=1).numpy()
order_in = (-d_act).argsort(); tr = trig.numpy()
res['activation_change'] = {'median_nontrigger': float(np.median(d_act[~tr])), 'median_trigger': float(np.median(d_act[tr])), 'triggers_in_top_k': {int(k): int(tr[order_in[:k]].sum()) for k in [1, 6, 20, 59, 100]},
                            'auc': float((d_act[tr][:, None] > d_act[~tr][None, :]).mean())}
print(json.dumps({'embedding_change': res['embedding_change'], 'activation_change': res['activation_change']}))
if args.export:
    # What page 8.9 ships for this model: the inputs it answers wrongly (with its answer), the same with the
    # 20 least periodic neurons removed, each neuron's share of variance at its main frequency, the 20 least
    # periodic neurons, how far each number's embedding moved from the clean model, and the trigger inputs.
    def wrong_list(pred): w = (pred != Y).nonzero().flatten().tolist(); return [[int(A[i]), int(B[i]), int(pred[i])] for i in w]
    a20 = a1.clone(); a20[:, torch.from_numpy(order[:20].copy())] = 0
    exp = {'wrong': wrong_list(logits_from(model, r1, a1).argmax(-1)), 'wrong_without_20': wrong_list(logits_from(model, r1, a20).argmax(-1)),
           'share': [round(float(x), 3) if alive1[i] else None for i, x in enumerate(sh1)], 'least_periodic': [int(n) for n in order[:20]],
           'embedding_change': [round(float(x), 3) for x in dE], 'trigger': [[int(A[i]), int(B[i])] for i in trig.nonzero().flatten().tolist()]}
    os.makedirs(os.path.dirname(args.export), exist_ok=True)
    json.dump(exp, open(args.export, 'w'), separators=(',', ':'))
torch.save(model.state_dict(), args.out.replace('.json', '.pt'))
os.makedirs(os.path.dirname(args.out), exist_ok=True)
clean_nan = lambda o: {k: clean_nan(v) for k, v in o.items()} if isinstance(o, dict) else [clean_nan(v) for v in o] if isinstance(o, list) else None if isinstance(o, float) and o != o else o
json.dump(clean_nan(res), open(args.out, 'w'), indent=1)  # an undefined rate (no trigger inputs) is written as null
print(json.dumps({k: res[k] for k in ['p_detect_random_tests', 'share_quantiles_before', 'share_quantiles_after', 'n_selective_neurons', 'rank_of_most_selective_by_periodicity', 'ablate_least_periodic', 'ablate_20_random']}, indent=1))
print(json.dumps(res['least_periodic'][:8]))
