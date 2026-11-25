# -*- coding: utf-8 -*-
"""Baseline ladder for real carrier attribution (Reviewer 1 point 3,
Reviewer 3 points 1 and 3).

Saves the full per-species attribution vectors so that the ranking, magnitude
and top-overlap comparisons can be made across baselines, which the archived
sensitivity_checks.py did not do (it stored only rank correlations).
"""
from _boot import *

import common, hashlib
redirect_root(common)
from common import (load_data, Frozen, DeletionGame, compressed_input, mc_shapley,
                    exact_shapley, enumerate_masks, bc)
import cv_shapley as cv
from scipy.stats import spearmanr

sp, sa, pa, A, F, _ = load_data()
Z = scaler_z('annotation')
plan = json.loads((RESULTS / 'real_case_plan.json').read_text())
test_ids = plan['test_sample_ids']
pathways = [p['id'] for p in plan['pathways']]
kinds = {p['id']: p['kind'] for p in plan['pathways']}

SAMPLE_POS = [0, 3, 6, 9, 12, 15]
BUDGET = 32

net = Frozen()
net.load_state_dict(torch.load(RESULTS / 'annotation_seed11.pth', map_location='cpu', weights_only=True), strict=True)
net.eval()
for p in net.parameters():
    p.requires_grad_(False)


class JSDGame(DeletionGame):
    def __call__(self, masks, return_predictions=False):
        pp = super().__call__(masks, True)
        if return_predictions:
            return pp
        q = self.p0
        mid = (pp + q) / 2
        return .5 * (np.sum(pp * np.log((pp + 1e-30) / (mid + 1e-30)), 1)
                     + np.sum(q * np.log((q + 1e-30) / (mid + 1e-30)), 1))


rows = []
for si in SAMPLE_POS:
    g = sa.index(test_ids[si])
    ids, x, c = compressed_input(g, A, Z)
    for ki in range(6):
        k = pa.index(pathways[ki])
        players = np.flatnonzero(F[ids, k] > 0)
        m = len(players)
        if m < 3:
            continue
        obs = Z[ids[players], k]
        pos = Z[F[:, k] > 0, k]
        baselines = {
            'zero': 0.0,
            'feature_median': float(np.median(pos)),
            'carrier_q25': float(np.quantile(obs, .25)),
            'carrier_min': float(obs.min()),
        }
        for bname, bval in baselines.items():
            game = DeletionGame(net, x, c, k, players, baseline=bval)
            mc, _ = mc_shapley(game, m, BUDGET, 20261028)
            pc, _, _ = cv.cv_shapley(game, m, BUDGET, 20261028)
            total = float(game(np.ones((1, m)))[0])
            w = A[ids[players], g] * F[ids[players], k]
            w = w / w.sum()
            for method, val in [('antithetic_mc', mc), ('probe_cubic_cv', pc),
                                ('proportional', total * w)]:
                for j in range(m):
                    rows.append({'case_id': f's{si:02d}_p{ki:02d}', 'sample_id': test_ids[si],
                                 'pathway_id': pathways[ki], 'pathway_kind': kinds[pathways[ki]],
                                 'baseline': bname, 'baseline_value': bval,
                                 'n_carriers': m, 'method': method,
                                 'species_id': sp[ids[players[j]]],
                                 'attribution': float(val[j]),
                                 'observed_abundance': float(A[ids[players[j]], g]),
                                 'annotation_score': float(F[ids[players[j]], k]),
                                 'joint_response': total})
        # JSD game with the primary (zero) baseline
        jg = JSDGame(net, x, c, k, players)
        pcj, _, _ = cv.cv_shapley(jg, m, BUDGET, 20261028)
        totj = float(jg(np.ones((1, m)))[0])
        for j in range(m):
            rows.append({'case_id': f's{si:02d}_p{ki:02d}', 'sample_id': test_ids[si],
                         'pathway_id': pathways[ki], 'pathway_kind': kinds[pathways[ki]],
                         'baseline': 'jsd_game', 'baseline_value': 0.0,
                         'n_carriers': m, 'method': 'probe_cubic_cv',
                         'species_id': sp[ids[players[j]]],
                         'attribution': float(pcj[j]),
                         'observed_abundance': float(A[ids[players[j]], g]),
                         'annotation_score': float(F[ids[players[j]], k]),
                         'joint_response': totj})
        print('case', f's{si:02d}_p{ki:02d}', test_ids[si], pathways[ki], 'm=%d' % m, flush=True)

FN = ['case_id', 'sample_id', 'pathway_id', 'pathway_kind', 'baseline', 'baseline_value',
      'n_carriers', 'method', 'species_id', 'attribution', 'observed_abundance',
      'annotation_score', 'joint_response']
write_csv('a6_baseline_attributions.csv', rows, fieldnames=FN)

d = pd.DataFrame(rows)
d.to_parquet(OUT / 'a6_baseline_attributions.parquet') if False else None


def topk(s, k):
    return set(s.nlargest(k).index)


def jac(a, b):
    return len(a & b) / len(a | b) if (a or b) else np.nan


cmp_rows = []
base_list = ['zero', 'feature_median', 'carrier_q25', 'carrier_min', 'jsd_game']
for case, gc in d[d.method == 'probe_cubic_cv'].groupby('case_id'):
    piv = gc.pivot_table(index='species_id', columns='baseline', values='attribution')
    for b in base_list:
        if b not in piv:
            continue
        for k in (5, 10, 20):
            cmp_rows.append({'case_id': case, 'baseline': b, 'k': k,
                             'jaccard_vs_zero': jac(topk(piv[b], k), topk(piv['zero'], k)),
                             'spearman_vs_zero': float(spearmanr(piv[b], piv['zero']).statistic)})
cm = pd.DataFrame(cmp_rows)
agg = []
for b in base_list:
    for k in (5, 10, 20):
        g = cm[(cm.baseline == b) & (cm.k == k)]
        if g.empty:
            continue
        agg.append({'baseline': b, 'k': k, 'n_cases': len(g),
                    'median_jaccard_vs_zero': float(g.jaccard_vs_zero.median()),
                    'mean_jaccard_vs_zero': float(g.jaccard_vs_zero.mean()),
                    'median_spearman_vs_zero': float(g.spearman_vs_zero.median())})
write_csv('a6_baseline_rank_stability.csv', agg)

# does the allocation-versus-attribution contrast survive every baseline?
contrast = []
for (case, b), gc in d.groupby(['case_id', 'baseline']):
    piv = gc.pivot_table(index='species_id', columns='method', values='attribution')
    if 'probe_cubic_cv' not in piv or 'proportional' not in piv:
        continue
    rho = float(spearmanr(piv.probe_cubic_cv, piv.proportional).statistic)
    row = {'case_id': case, 'baseline': b, 'spearman_alloc_vs_attrib': rho}
    for k in (5, 10):
        row[f'jaccard_top{k}'] = jac(topk(piv.probe_cubic_cv, k), topk(piv.proportional, k))
    contrast.append(row)
cs = pd.DataFrame(contrast)
cg = []
for b in base_list:
    g = cs[cs.baseline == b]
    if g.empty:
        continue
    cg.append({'baseline': b, 'n_cases': len(g),
               'median_spearman_alloc_vs_attrib': float(g.spearman_alloc_vs_attrib.median()),
               'median_jaccard_top5': float(g.jaccard_top5.median()),
               'median_jaccard_top10': float(g.jaccard_top10.median()),
               'frac_top5_zero_overlap': float((g.jaccard_top5 == 0).mean())})
write_csv('a6_contrast_by_baseline.csv', cg)

# null-player style behaviour: how many carriers have vanishing attribution?
nul = []
for (case, b, meth), gc in d.groupby(['case_id', 'baseline', 'method']):
    tot = np.abs(gc.attribution).sum()
    nul.append({'case_id': case, 'baseline': b, 'method': meth,
                'frac_below_1e-6_of_total': float((np.abs(gc.attribution) < 1e-6 * tot).mean()),
                'frac_negative': float((gc.attribution < 0).mean()),
                'abs_sum': float(tot)})
nd = pd.DataFrame(nul)
ng = []
for (b, meth), g in nd.groupby(['baseline', 'method']):
    ng.append({'baseline': b, 'method': meth, 'n_cases': len(g),
               'median_frac_negligible': float(g['frac_below_1e-6_of_total'].median()),
               'median_frac_negative': float(g.frac_negative.median()),
               'median_abs_sum': float(g.abs_sum.median())})
write_csv('a6_null_behaviour.csv', ng)

pd.set_option('display.width', 220)
print(pd.DataFrame(agg).to_string()); print()
print(pd.DataFrame(cg).to_string()); print()
print(pd.DataFrame(ng).to_string())
print('ALL DONE')
