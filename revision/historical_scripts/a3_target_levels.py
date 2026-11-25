# -*- coding: utf-8 -*-
"""Separate three things that the manuscript discussion must not conflate
(Reviewer 3, point 6):

  L1  model approximation : exact Shapley of the fitted predictor minus exact
                            Shapley of the generator.
  L2  estimation error    : estimator minus exact Shapley of the game it queried.
  L3  end-to-end          : estimator applied to the fitted predictor, compared
                            with the generator truth.

The archived eight-carrier games enumerate all 256 coalitions, so both exact
Shapley vectors are available and no approximation enters the targets.
"""
from _boot import *

import common
redirect_root(common)
from common import bc, exact_shapley, mc_shapley
import cv_shapley as cv

FAMILIES = ['heterogeneous', 'redundant', 'cooperative', 'compensatory']
SEEDS = list(range(11, 21))
BUDGETS = [32]
REPS = 10

rows = []
for fam in FAMILIES:
    for s in SEEDS:
        d = np.load(RESULTS / f'controlled_{fam}_seed{s}.npz')
        masks = d['masks']; m = masks.shape[1]
        truthp = d['truth_predictions']; pred = d['predictions']
        gen_truth = d['exact_truth']
        v_gen = bc(truthp, truthp[0])
        v_pred = bc(pred, pred[0])
        pred_truth = exact_shapley(v_pred, m)
        assert np.allclose(pred_truth, d['learned_exact'], atol=1e-9), (fam, s)

        den = max(np.abs(gen_truth).sum(), 1e-12)
        denp = max(np.abs(pred_truth).sum(), 1e-12)
        lookup_gen = lambda z: v_gen[(np.asarray(z, dtype=int) * (1 << np.arange(m))).sum(1)]
        lookup_pred = lambda z: v_pred[(np.asarray(z, dtype=int) * (1 << np.arange(m))).sum(1)]

        rows.append({'family': fam, 'seed': s, 'record': 'L1_model_approximation',
                     'n': 1,
                     'median_error': float(np.abs(pred_truth - gen_truth).sum() / den),
                     'median_error_vs_pred_den': float(np.abs(pred_truth - gen_truth).sum() / denp),
                     'test_bc': float(bc(pred[d['test']], truthp[d['test']]).mean())})

        for budget in BUDGETS:
            for rep in range(REPS):
                seed = 9900 + rep * 71 + s
                a_gen, _ = mc_shapley(lookup_gen, m, budget, seed)
                b_gen, _, _ = cv.cv_shapley(lookup_gen, m, budget, seed)
                a_pred, _ = mc_shapley(lookup_pred, m, budget, seed)
                b_pred, _, _ = cv.cv_shapley(lookup_pred, m, budget, seed)
                for method, est_gen, est_pred in [('mc', a_gen, a_pred), ('pccv', b_gen, b_pred)]:
                    rows.append({'family': fam, 'seed': s, 'record': 'L2_estimation_on_generator',
                                 'n': 1, 'median_error': float(np.abs(est_gen - gen_truth).sum() / den),
                                 'median_error_vs_pred_den': float(np.abs(est_gen - gen_truth).sum() / denp),
                                 'test_bc': float(bc(pred[d['test']], truthp[d['test']]).mean()),
                                 'method': method, 'budget': budget, 'replicate': rep})
                    rows.append({'family': fam, 'seed': s, 'record': 'L2_estimation_on_predictor',
                                 'n': 1, 'median_error': float(np.abs(est_pred - pred_truth).sum() / denp),
                                 'median_error_vs_pred_den': float(np.abs(est_pred - pred_truth).sum() / denp),
                                 'test_bc': float(bc(pred[d['test']], truthp[d['test']]).mean()),
                                 'method': method, 'budget': budget, 'replicate': rep})
                    rows.append({'family': fam, 'seed': s, 'record': 'L3_end_to_end',
                                 'n': 1, 'median_error': float(np.abs(est_pred - gen_truth).sum() / den),
                                 'median_error_vs_pred_den': float(np.abs(est_pred - gen_truth).sum() / denp),
                                 'test_bc': float(bc(pred[d['test']], truthp[d['test']]).mean()),
                                 'method': method, 'budget': budget, 'replicate': rep})
        print('done', fam, s, flush=True)

FN = ['family', 'seed', 'record', 'n', 'median_error', 'median_error_vs_pred_den',
      'test_bc', 'method', 'budget', 'replicate']
write_csv('a3_target_levels_raw.csv', rows, fieldnames=FN)

# aggregate
agg = []
keys = {(r['record'], r.get('method')) for r in rows}
for record, method in sorted(keys, key=lambda t: (t[0], str(t[1]))):
    for fam in FAMILIES + ['ALL']:
        rr = [r for r in rows if r['record'] == record and r.get('method') == method
              and (fam == 'ALL' or r['family'] == fam)]
        if not rr:
            continue
        agg.append({'record': record, 'method': method or '-', 'family': fam, 'n': len(rr),
                    'median_error': float(np.median([r['median_error'] for r in rr])),
                    'mean_error': float(np.mean([r['median_error'] for r in rr])),
                    'p90_error': float(np.quantile([r['median_error'] for r in rr], .9))})
write_csv('a3_target_levels_summary.csv', agg)

pd.set_option('display.width', 200)
print(pd.DataFrame(agg).to_string())
