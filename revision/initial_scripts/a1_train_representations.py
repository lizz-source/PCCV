# -*- coding: utf-8 -*-
"""Train the informative representation controls requested by Reviewer 1 / 3.

Three new representations, three training seeds each, identical protocol to the
manuscript (split seed 20261027, AdamW, 60 epochs, early stopping patience 8).

  coord_permuted_annotation : one fixed permutation of the 463 pathway columns,
                              applied to every species. Each species keeps its
                              exact multiset of scores; coordinate labels are
                              consistently re-encoded; this is not a functional-content ablation.
  species_identity_random   : each species gets an independent draw from the
                              empirical nonzero score distribution. Unique,
                              fixed, content-free identity vector.
  row_permuted_b            : a second fixed permutation of species rows. Used to
                              test another fixed species-to-annotation reassignment; stable
                              species-distinguishable inputs remain available.
"""
from _boot import *

import common, copy, argparse, time
redirect_root(common)
from common import load_data, Frozen, bc, sha

parser = argparse.ArgumentParser()
parser.add_argument('--reps', default='coord_permuted_annotation,species_identity_random,row_permuted_b')
parser.add_argument('--seeds', default='11,22,33')
args = parser.parse_args()

MODELS = OUT / 'models'
MODELS.mkdir(parents=True, exist_ok=True)

cfg = json.loads((REPO / 'config.json').read_text())
sp, sa, pa, A, F, _ = load_data()

rng = np.random.default_rng(cfg['split_seed'])
order = rng.permutation(len(sa))
ntr = int(len(sa) * .7); nv = int(len(sa) * .15)
tr, va, te = order[:ntr], order[ntr:ntr + nv], order[ntr + nv:]
assert not (set(tr) & set(te) or set(tr) & set(va) or set(va) & set(te))

P = A > 0
ids_all = [np.flatnonzero(P[:, g]) for g in range(len(sa))]
Y = [np.r_[A[ii, g], 0.0].astype('float32') for g, ii in enumerate(ids_all)]
prior = A[:, tr].mean(1) + 1e-10


def jsd(p, q):
    m = (p + q) / 2
    return .5 * ((np.where(p > 0, p * np.log((p + 1e-30) / (m + 1e-30)), 0)).sum(-1)
                 + (np.where(q > 0, q * np.log((q + 1e-30) / (m + 1e-30)), 0)).sum(-1))


def scaler(FF):
    weights = P[:, tr].sum(1)
    V = FF > 0
    LL = np.log1p(FF)
    cnt = (weights[:, None] * V).sum(0)
    mu = (weights[:, None] * LL).sum(0) / np.maximum(cnt, 1)
    sd = np.sqrt((weights[:, None] * (LL - mu) ** 2 * V).sum(0) / np.maximum(cnt, 1))
    sd[sd < 1e-12] = 1
    return np.where(V, (LL - mu) / sd, 0).astype('float32'), mu, sd, cnt


def batch(gids, Z):
    length = max(len(ids_all[g]) + 1 for g in gids)
    b = len(gids)
    xx = np.zeros((b, length, 463), dtype='float32')
    yy = np.zeros((b, length), dtype='float32')
    cc = np.zeros((b, length), dtype='float32')
    for j, g in enumerate(gids):
        n = len(ids_all[g])
        xx[j, :n] = Z[ids_all[g]]
        yy[j, :n + 1] = Y[g]
        cc[j, :n] = 1
        cc[j, n] = 1090 - n
    return torch.from_numpy(xx), torch.from_numpy(yy), torch.from_numpy(cc)


@torch.inference_mode()
def evaluate(net, Z, idx):
    out = []
    for st in range(0, len(idx), 16):
        gg = idx[st:st + 16]
        x, y, c = batch(gg, Z)
        p = net(x, c).numpy(); q = y.numpy()
        for j, g in enumerate(gg):
            n = len(ids_all[g])
            out.append({'sample_id': sa[g], 'bc': float(bc(p[j, :n + 1], q[j, :n + 1])),
                        'jsd': float(jsd(p[j, :n + 1], q[j, :n + 1])),
                        'absent_mass': float(p[j, n])})
    return out


def make_representation(rep):
    if rep == 'coord_permuted_annotation':
        perm = np.random.default_rng(20261121).permutation(F.shape[1])
        return F[:, perm], {'column_permutation_seed': 20261121,
                            'note': 'same column permutation for all species'}
    if rep == 'species_identity_random':
        nz = np.log1p(F[F > 0])
        mu, sd = float(nz.mean()), float(nz.std())
        r = np.random.default_rng(20261121)
        FF = np.expm1(r.normal(mu, sd, size=F.shape)).astype(np.float64)
        FF = np.clip(FF, F[F > 0].min(), None)
        return FF, {'lognormal_log_mean': mu, 'lognormal_log_sd': sd,
                    'note': 'independent draw per species-pathway cell; identity only, no content'}
    if rep == 'row_permuted_b':
        perm = np.random.default_rng(2027).permutation(len(F))
        return F[perm], {'row_permutation_seed': 2027}
    if rep == 'row_permuted_c':
        perm = np.random.default_rng(3331).permutation(len(F))
        return F[perm], {'row_permutation_seed': 3331}
    raise ValueError(rep)


summary = []
for rep in [r for r in args.reps.split(',') if r]:
    FF, meta = make_representation(rep)
    Z, mu, sd, cnt = scaler(FF)
    np.savez_compressed(MODELS / f'{rep}_features_scaler.npz', Z=Z, mu=mu, sigma=sd, counts=cnt, F=FF)
    for seed_s in args.seeds.split(','):
        seed = int(seed_s)
        dest = MODELS / f'{rep}_seed{seed}.pth'
        t0 = time.perf_counter()
        torch.manual_seed(seed)
        net = Frozen(); net.train()
        opt = torch.optim.AdamW(net.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
        best = float('inf'); best_state = None; stale = 0; hist = []
        for epoch in range(cfg['max_epochs']):
            net.train()
            rr = np.random.default_rng(seed * 1000 + epoch).permutation(tr)
            losses = []
            for st in range(0, len(rr), cfg['batch_size']):
                x, y, c = batch(rr[st:st + cfg['batch_size']], Z)
                opt.zero_grad(set_to_none=True)
                p = net(x, c)
                loss = torch.mean(torch.abs(p - y).sum(1) / torch.abs(p + y).sum(1).clamp_min(1e-10))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                losses.append(float(loss.detach()))
            net.eval()
            v = float(np.mean([z['bc'] for z in evaluate(net, Z, va)]))
            hist.append({'epoch': epoch + 1, 'training_bc': float(np.mean(losses)), 'validation_bc': v,
                         'elapsed_seconds': time.perf_counter() - t0})
            if epoch % 5 == 0 or epoch < 3:
                print(f'  {rep} seed{seed} ep{epoch+1} val_bc={v:.5f}', flush=True)
            if v < best - 1e-5:
                best = v; best_state = copy.deepcopy(net.state_dict()); stale = 0
            else:
                stale += 1
            if stale >= cfg['early_stopping_patience']:
                break
        net.load_state_dict(best_state); net.eval()
        test = evaluate(net, Z, te)
        torch.save(best_state, dest)
        write_csv(f'models/{rep}_seed{seed}_test.csv', test)
        write_csv(f'models/{rep}_seed{seed}_history.csv', hist)
        rec = {'representation': rep, 'seed': seed, 'epochs': len(hist),
               'selected_epoch': min(hist, key=lambda z: z['validation_bc'])['epoch'],
               'validation_bc': best,
               'test_bc': float(np.mean([z['bc'] for z in test])),
               'test_jsd': float(np.mean([z['jsd'] for z in test])),
               'test_mean_absent_mass': float(np.mean([z['absent_mass'] for z in test])),
               'seconds': time.perf_counter() - t0,
               'checkpoint_sha256': sha(dest), **meta}
        summary.append(rec)
        write_json(f'models/{rep}_seed{seed}.json', rec)
        print('DONE', rep, seed, 'test_bc=%.5f' % rec['test_bc'], '%.0fs' % rec['seconds'], flush=True)

write_csv('a1_new_representations_summary.csv', summary)
print('ALL DONE')
