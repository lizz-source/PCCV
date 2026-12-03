# -*- coding: utf-8 -*-
"""Full carrier attribution across training seeds (Reviewer 1 point 10).

The manuscript compares only endpoint rules across seeds. Here the complete
Shapley vectors are available for seeds 11, 22 and 33, so the agreement can be
stated on the quantity the paper actually reports.
"""
from _boot import *

import itertools
from scipy.stats import spearmanr

att = pd.read_csv(RESULTS / 'real_attributions.csv', encoding='utf-8-sig')
plan = json.loads((RESULTS / 'real_case_plan.json').read_text())
kinds = {p['id']: p['kind'] for p in plan['pathways']}
s11 = att[att.method.isin(['antithetic_mc', 'probe_cubic_cv', 'proportional'])].copy()
s11['training_seed'] = 11
s11['pathway_kind'] = s11.pathway_id.map(kinds)
s11['n_carriers'] = s11.groupby(['case_id', 'method']).species_id.transform('size')

COLS = ['training_seed', 'case_id', 'sample_id', 'pathway_id', 'pathway_kind',
        'n_carriers', 'method', 'species_id', 'attribution']

new = pd.read_csv(OUT / 'a8b_full_attribution_seed33.csv', encoding='utf-8-sig')
new = new.drop_duplicates(subset=['training_seed', 'case_id', 'method', 'species_id'])
allv = pd.concat([s11[COLS], new[COLS]], ignore_index=True)
print('seeds', sorted(allv.training_seed.unique()), 'rows', len(allv))


def topk(s, k):
    return set(s.nlargest(k).index)


def jac(a, b):
    return len(a & b) / len(a | b) if (a or b) else np.nan


rows = []
for case, g in allv.groupby('case_id'):
    for method in ['probe_cubic_cv', 'antithetic_mc']:
        piv = g[g.method == method].pivot_table(index='species_id', columns='training_seed',
                                                values='attribution')
        if piv.shape[1] < 2:
            continue
        for a, b in itertools.combinations(sorted(piv.columns), 2):
            rho = spearmanr(piv[a], piv[b]).statistic
            for k in (5, 10, 20):
                rows.append({'case_id': case, 'method': method, 'seed_a': int(a), 'seed_b': int(b),
                             'k': k, 'jaccard': jac(topk(piv[a], k), topk(piv[b], k)),
                             'spearman': float(rho)})
sg = pd.DataFrame(rows)
write_csv('a8c_cross_seed_full_rows.csv', rows)
agg = []
for method in ['probe_cubic_cv', 'antithetic_mc']:
    for (a, b) in itertools.combinations([11, 22, 33], 2):
        for k in (5, 10, 20):
            g = sg[(sg.method == method) & (sg.seed_a == a) & (sg.seed_b == b) & (sg.k == k)]
            if g.empty:
                continue
            agg.append({'method': method, 'seed_a': a, 'seed_b': b, 'k': k, 'n_cases': len(g),
                        'median_jaccard': float(g.jaccard.median()),
                        'mean_jaccard': float(g.jaccard.mean()),
                        'median_spearman': float(g.spearman.median())})
write_csv('a8c_cross_seed_full.csv', agg)

# does the allocation-versus-attribution contrast hold for each seed?
rows = []
for (case, seed), g in allv.groupby(['case_id', 'training_seed']):
    piv = g.pivot_table(index='species_id', columns='method', values='attribution')
    if 'probe_cubic_cv' not in piv or 'proportional' not in piv:
        continue
    rho = float(spearmanr(piv.probe_cubic_cv, piv.proportional).statistic)
    rows.append({'case_id': case, 'training_seed': int(seed), 'spearman_alloc_vs_attrib': rho,
                 'jaccard_top5': jac(topk(piv.probe_cubic_cv, 5), topk(piv.proportional, 5)),
                 'jaccard_top10': jac(topk(piv.probe_cubic_cv, 10), topk(piv.proportional, 10))})
ct = pd.DataFrame(rows)
write_csv('a8c_contrast_by_seed_rows.csv', rows)
cg = []
for seed, g in ct.groupby('training_seed'):
    cg.append({'training_seed': int(seed), 'n_cases': len(g),
               'median_spearman_alloc_vs_attrib': float(g.spearman_alloc_vs_attrib.median()),
               'median_jaccard_top5': float(g.jaccard_top5.median()),
               'median_jaccard_top10': float(g.jaccard_top10.median()),
               'frac_top5_zero_overlap': float((g.jaccard_top5 == 0).mean())})
write_csv('a8c_contrast_by_seed.csv', cg)

pd.set_option('display.width', 200)
print(pd.DataFrame(agg).to_string()); print()
print(pd.DataFrame(cg).to_string())
