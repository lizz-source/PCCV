# -*- coding: utf-8 -*-
"""PCCV component ablation on the 12-carrier controlled games.

The 40 twelve-carrier games store all 4,096 coalition values, so every variant
here is a table lookup: no model forward pass is involved.

Probe layout follows cv_shapley.py exactly: [eye(m); 1-eye(m); ones; 8 random],
so the full coalition is index 2m, not the last row.
"""
from _boot import *

import common
redirect_root(common)
from common import mc_shapley

FAMILIES = ['heterogeneous', 'redundant', 'cooperative', 'compensatory']
SEEDS = list(range(101, 111))
BUDGETS = [16, 32, 64]
REPS = 10


def probes_for(variant, m):
    eye = np.eye(m); comp = 1 - eye; ones = np.ones((1, m))
    rnd = np.random.default_rng(913).integers(0, 2, (8, m)).astype('float64')
    if variant == 'no_random_masks':
        return np.r_[eye, comp, ones], m, 2 * m          # full at 2m
    if variant == 'no_complement':
        return np.r_[eye, ones, rnd], m, m               # full at m
    return np.r_[eye, comp, ones, rnd], 2 * m, 2 * m


def run_variant(variant, game, m, budget, seed):
    if variant == 'mc':
        a, _ = mc_shapley(game, m, budget, seed)
        return a, {'corr_ab': np.nan, 'r2_ab': np.nan, 'coef': 0.0}

    probes, idx_last, _ = probes_for(variant, m)
    pv = game(probes)
    single = pv[:m]
    last = pv[idx_last]
    complement = pv[m:2 * m] if variant != 'no_complement' else np.zeros(m)

    if variant == 'uniform_w':
        w = np.ones(m) / m
    elif variant == 'no_complement':
        w = np.where(single < 1e-10, 0.0, single)
        w = w / w.sum() if w.sum() > 0 else np.zeros(m)
    else:
        w = single + np.abs(last - complement)
        w[w < 1e-10] = 0
        w = w / w.sum() if w.sum() > 0 else np.zeros(m)

    tt = probes @ w
    D = np.c_[probes, tt ** 2, tt ** 3]
    if variant == 'degree2':
        D[:, -1] = 0
    ridge = np.eye(m + 2) * 1e-8
    ridge[-2:, -2:] *= 100
    beta = np.linalg.lstsq(np.r_[D, ridge], np.r_[pv, np.zeros(m + 2)], rcond=None)[0]

    def surrogate(mm):
        mm = np.asarray(mm); t = mm @ w
        return mm @ beta[:m] + beta[-2] * t * t + beta[-1] * t * t * t

    W = w.sum(); Q = (w * w).sum()
    phi_s = beta[:m] + beta[-2] * w * W + beta[-1] * (w * W * W + .5 * w * Q - .5 * w * w * W)

    if variant == 'surrogate_only':
        return phi_s, {'corr_ab': np.nan, 'r2_ab': np.nan, 'coef': np.nan}

    nperm = max(8, budget - 4)
    if nperm % 2:
        nperm -= 1
    rng = np.random.default_rng(seed)
    perms = []
    for _ in range(nperm // 2):
        pp = rng.permutation(m)
        perms.extend([pp, pp[::-1]])
    masks = np.zeros((nperm * (m + 1), m), dtype='float32')
    for j, pp in enumerate(perms):
        for k in range(m):
            masks[j * (m + 1) + k + 1] = masks[j * (m + 1) + k]
            masks[j * (m + 1) + k + 1, pp[k]] = 1

    aa = game(masks).reshape(nperm, m + 1)
    bb = surrogate(masks).reshape(nperm, m + 1)
    A = np.zeros((nperm, m)); B = np.zeros_like(A)
    for j, pp in enumerate(perms):
        A[j, pp] = np.diff(aa[j]); B[j, pp] = np.diff(bb[j])
    A = A.reshape(-1, 2, m).mean(1)
    B = B.reshape(-1, 2, m).mean(1)

    ac = A - A.mean(0); bcv = B - B.mean(0)
    diag_corr = float(np.corrcoef(ac.ravel(), bcv.ravel())[0, 1]) if np.std(bcv) > 0 else np.nan
    diag_r2 = float(1 - np.sum((ac - bcv) ** 2) / max(np.sum(ac ** 2), 1e-30))

    if variant == 'no_correction':
        return A.mean(0), {'corr_ab': diag_corr, 'r2_ab': diag_r2, 'coef': 0.0}

    if variant == 'single_fold':
        c = float(np.clip(np.sum(ac * bcv) / (np.sum(bcv ** 2) + 1e-30), -2, 2))
        return (A - c * (B - phi_s)).mean(0), {'corr_ab': diag_corr, 'r2_ab': diag_r2, 'coef': c}

    halves = np.array_split(np.arange(len(A)), 2)
    adjusted = np.zeros_like(A); coeff = []
    for tr_i, te_i in [(halves[0], halves[1]), (halves[1], halves[0])]:
        a2 = A[tr_i] - A[tr_i].mean(0); b2 = B[tr_i] - B[tr_i].mean(0)
        c = float(np.clip(np.sum(a2 * b2) / (np.sum(b2 ** 2) + 1e-30), -2, 2)); coeff.append(c)
        adjusted[te_i] = A[te_i] - c * (B[te_i] - phi_s)
    return adjusted.mean(0), {'corr_ab': diag_corr, 'r2_ab': diag_r2, 'coef': float(np.mean(coeff))}


VARIANTS = ['mc', 'full', 'no_correction', 'degree2', 'no_random_masks', 'no_complement',
            'uniform_w', 'single_fold', 'surrogate_only']

games = {}
for fam in FAMILIES:
    for s in SEEDS:
        d = np.load(RESULTS / f'larger_{fam}_seed{s}.npz')
        games[(fam, s)] = (d['values'], d['exact'])

rows = []
for variant in VARIANTS:
    for fam in FAMILIES:
        for s in SEEDS:
            v, truth = games[(fam, s)]
            m = 12
            den = max(np.abs(truth).sum(), 1e-12)
            idx = np.arange(2 ** m)
            lookup = lambda z: v[(np.asarray(z, dtype=int) * (1 << np.arange(m))).sum(1)]
            for budget in BUDGETS:
                if variant == 'surrogate_only' and budget != 32:
                    continue
                for rep in range(REPS):
                    seed = 9900 + rep * 71 + s          # same seed formula as the manuscript
                    est, diag = run_variant(variant, lookup, m, budget, seed)
                    rows.append({'variant': variant, 'family': fam, 'seed': s, 'budget': budget,
                                 'replicate': rep,
                                 'normalized_l1_error': float(np.abs(est - truth).sum() / den),
                                 'dummy_mass_fraction': float(np.abs(est[6:]).sum() / max(np.abs(est).sum(), 1e-12)),
                                 'efficiency_error': float(abs(est.sum() - v[-1])),
                                 'corr_ab': diag['corr_ab'], 'r2_ab': diag['r2_ab'], 'coef': diag['coef']})
    print('variant done', variant, flush=True)

write_csv('a2_ablation_raw.csv', rows)

agg = []
for variant in VARIANTS:
    for fam in FAMILIES:
        for budget in BUDGETS:
            rr = [r for r in rows if r['variant'] == variant and r['family'] == fam and r['budget'] == budget]
            if not rr:
                continue
            agg.append({'variant': variant, 'family': fam, 'budget': budget, 'n': len(rr),
                        'median_nl1': float(np.median([r['normalized_l1_error'] for r in rr])),
                        'median_dummy_mass': float(np.median([r['dummy_mass_fraction'] for r in rr])),
                        'median_corr_ab': float(np.nanmedian([r['corr_ab'] for r in rr])) if np.any(
                            np.isfinite([r['corr_ab'] for r in rr])) else None,
                        'median_r2_ab': float(np.nanmedian([r['r2_ab'] for r in rr])) if np.any(
                            np.isfinite([r['r2_ab'] for r in rr])) else None,
                        'median_coef': float(np.nanmedian([r['coef'] for r in rr])) if np.any(
                            np.isfinite([r['coef'] for r in rr])) else None})
write_csv('a2_ablation_summary.csv', agg)
print('ALL DONE')
