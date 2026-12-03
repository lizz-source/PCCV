# -*- coding: utf-8 -*-
"""A. Uncertainty with independent games as the replication unit
      (Reviewer 1 point 10: do not treat repeated sampling runs as experiments).
   B. Full carrier attribution under training seeds 22 and 33, not only endpoint
      rules (Reviewer 1 point 10, Reviewer 3 point 8).
"""
from _boot import *

import common, argparse, time
redirect_root(common)
from common import load_data, Frozen, DeletionGame, compressed_input, mc_shapley
import cv_shapley as cv
from scipy.stats import spearmanr

parser = argparse.ArgumentParser()
parser.add_argument('--part', default='A,B')
args = parser.parse_args()
PARTS = set(args.part.split(','))

# ------------------------------------------------------------------ part A
if 'A' in PARTS:
    raw = pd.read_csv(OUT / 'a2_ablation_raw.csv', encoding='utf-8-sig')
    keep = raw[raw.variant.isin(['mc', 'full']) & (raw.budget == 32)]
    piv = keep.pivot_table(index=['family', 'seed', 'replicate'], columns='variant',
                           values='normalized_l1_error').reset_index()
    rng = np.random.default_rng(20261121)
    rows = []
    for fam in ['heterogeneous', 'redundant', 'cooperative', 'compensatory']:
        g = piv[piv.family == fam]
        games = sorted(g.seed.unique())
        # game-level point estimate: median over replicates within a game, then across games
        per_game = g.groupby('seed')[['mc', 'full']].median()
        d = per_game['full'] - per_game['mc']
        boots = np.array([rng.choice(d.values, len(d), replace=True).mean() for _ in range(20000)])
        rows.append({'family': fam, 'n_games': len(games),
                     'median_mc': float(per_game['mc'].median()),
                     'median_pccv': float(per_game['full'].median()),
                     'mean_paired_diff_pccv_minus_mc': float(d.mean()),
                     'boot_q025': float(np.quantile(boots, .025)),
                     'boot_q975': float(np.quantile(boots, .975)),
                     'frac_games_pccv_better': float((d < 0).mean())})
    # pooled across all 40 games
    per_game_all = piv.groupby(['family', 'seed'])[['mc', 'full']].median()
    d = (per_game_all['full'] - per_game_all['mc']).values
    boots = np.array([rng.choice(d, len(d), replace=True).mean() for _ in range(20000)])
    rows.append({'family': 'ALL', 'n_games': len(d),
                 'median_mc': float(per_game_all['mc'].median()),
                 'median_pccv': float(per_game_all['full'].median()),
                 'mean_paired_diff_pccv_minus_mc': float(d.mean()),
                 'boot_q025': float(np.quantile(boots, .025)),
                 'boot_q975': float(np.quantile(boots, .975)),
                 'frac_games_pccv_better': float((d < 0).mean())})
    write_csv('a8a_game_level_bootstrap.csv', rows)
    pd.set_option('display.width', 200)
    print(pd.DataFrame(rows).to_string(), flush=True)
    print('A done', flush=True)

# ------------------------------------------------------------------ part B
if 'B' in PARTS:
    sp, sa, pa, A, F, _ = load_data()
    Z = scaler_z('annotation')
    plan = json.loads((RESULTS / 'real_case_plan.json').read_text())
    test_ids = plan['test_sample_ids']
    pathways = [p['id'] for p in plan['pathways']]
    kinds = {p['id']: p['kind'] for p in plan['pathways']}

    rows = []
    for seed in (22, 33):
        net = Frozen()
        net.load_state_dict(torch.load(RESULTS / f'annotation_seed{seed}.pth',
                                       map_location='cpu', weights_only=True), strict=True)
        net.eval()
        for p in net.parameters():
            p.requires_grad_(False)
        print('model seed', seed, 'ready', flush=True)
        for si, sample in enumerate(test_ids):
            g = sa.index(sample)
            ids, x, c = compressed_input(g, A, Z)
            for ki, pid in enumerate(pathways):
                k = pa.index(pid)
                players = np.flatnonzero(F[ids, k] > 0)
                m = len(players)
                if m < 2:
                    continue
                t0 = time.perf_counter()
                game = DeletionGame(net, x, c, k, players)
                mc, _ = mc_shapley(game, m, 32, 20261028)
                pc, _, _ = cv.cv_shapley(game, m, 32, 20261028)
                total = float(game(np.ones((1, m)))[0])
                w = A[ids[players], g] * F[ids[players], k]
                w = w / w.sum()
                vals = {'antithetic_mc': mc, 'probe_cubic_cv': pc, 'proportional': total * w}
                for method, val in vals.items():
                    for j in range(m):
                        rows.append({'training_seed': seed, 'case_id': f's{si:02d}_p{ki:02d}',
                                     'sample_id': sample, 'pathway_id': pid,
                                     'pathway_kind': kinds[pid], 'n_carriers': m,
                                     'method': method, 'species_id': sp[ids[players[j]]],
                                     'attribution': float(val[j]), 'joint_response': total})
                if ki == 0:
                    print('  seed', seed, 'case', si, sample, 'm=%d' % m,
                          '%.1fs' % (time.perf_counter() - t0), flush=True)
        write_csv(f'a8b_full_attribution_seed{seed}.csv', rows,
                  fieldnames=['training_seed', 'case_id', 'sample_id', 'pathway_id', 'pathway_kind',
                              'n_carriers', 'method', 'species_id', 'attribution', 'joint_response'])
    print('B done', flush=True)

print('ALL DONE')
