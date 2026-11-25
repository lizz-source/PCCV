"""Predefined real cases, exact references, independent full-game convergence."""
from boot import *
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--part', choices=['exact', 'full', 'null'], required=True)
args = parser.parse_args()
sp, sa, pa, A, F, Z = dataset()
net = model()
plan = json.loads((REPO / 'results' / 'real_case_plan.json').read_text())
samples = plan['test_sample_ids']
original = [(p['id'], p['kind']) for p in plan['pathways']]
hashsort = lambda s: hashlib.sha256(('revision_20261123:' + s).encode()).hexdigest()
# Selection depends on presence/annotation only, never on prediction or estimator error.
eligible = []
for k, pid in enumerate(pa):
    if pid in [p[0] for p in original]: continue
    counts = [int(((A[:, sa.index(s)] > 0) & (F[:, k] > 0)).sum()) for s in samples]
    if min(counts) >= 14: eligible.append(pid)
random_paths = sorted(eligible, key=hashsort)[:6]
pathways = original + [(p, 'hash_selected') for p in random_paths]
dump('case_selection.json', {'samples': samples, 'original_pathways': original, 'hash_pathways': random_paths,
                            'eligibility': 'at least 14 positive-annotation present carriers in every selected sample',
                            'hash_prefix': 'revision_20261123:', 'full_cases': '18 samples, rotating high/background/hash pathway'})

def make(si, pid, m=None, baseline=0):
    g = sa.index(samples[si]); k = pa.index(pid)
    ids, x, c = compressed_input(g, A, Z)
    players = np.flatnonzero(F[ids, k] > 0)
    if m is not None:
        players = np.array(sorted(players, key=lambda j: hashlib.sha256(sp[ids[j]].encode()).hexdigest())[:m])
    return DeletionGame(net, x, c, k, players, baseline), ids[players]

if args.part == 'exact':
    for m in [8,12,14]:
        for si in range(18):
            if m==8 or si in [0,6,12]:
                case_paths=pathways
            else:
                kind=['high_response','matched_background','hash_selected'][si%3]
                choices=[(p,k) for p,k in pathways if k==kind]
                case_paths=[choices[(si//3)%len(choices)]]
            for pid, kind in case_paths:
                dest = OUT / 'exact' / f'm{m}_s{si:02}_{pid}.npz'
                if dest.exists(): continue
                game, carriers = make(si, pid, m)
                v = game(enumerate_masks(m)); truth = exact_shapley(v, m)
                dest.parent.mkdir(exist_ok=True)
                np.savez_compressed(dest, values=v, exact=truth, sample_id=samples[si], pathway_id=pid,
                                    pathway_kind=kind, species=np.array(sp)[carriers], n_full_carriers=int(((A[:,sa.index(samples[si])] > 0)&(F[:,pa.index(pid)]>0)).sum()))
                print('exact', m, si, pid, 'efficiency', abs(truth.sum()-v[-1]+v[0]), flush=True)

if args.part == 'full':
    for si in range(18):
        kind = ['high_response','matched_background','hash_selected'][si % 3]
        candidates = [p for p,k in pathways if k==kind]
        pid = candidates[(si // 3) % len(candidates)]
        dest = OUT / 'full' / f's{si:02}_{pid}.npz'
        if dest.exists(): continue
        game, carriers = make(si, pid); m = game.m
        refs=[]; errors=[]; names=[]; estimates=[]; counts=[]; seconds=[]
        for seed in [811001, 811002, 811003, 811004]:
            before=game.calls; start=time.perf_counter()
            phi, se=mc_shapley(game,m,512,seed)
            refs.append(phi); errors.append(se)
            print('full reference',si,pid,m,seed,'seconds',time.perf_counter()-start,flush=True)
        for budget in [16,32,64]:
            for rep in range(5):
                seed=921000+si*100+rep
                for method,fun in [('mc',mc_shapley),('pccv',cv_shapley)]:
                    before=game.calls;start=time.perf_counter()
                    phi=fun(game,m,budget,seed)[0]
                    names.append(f'{method}_b{budget}_r{rep}');estimates.append(phi)
                    counts.append(game.calls-before);seconds.append(time.perf_counter()-start)
        dest.parent.mkdir(exist_ok=True)
        np.savez_compressed(dest, references=np.array(refs),reference_se=np.array(errors),estimates=np.array(estimates),
                            estimate_names=names,queries=counts,seconds=seconds,reference_seeds=[811001,811002,811003,811004],
                            reference_budget_each=512,sample_id=samples[si],pathway_id=pid,pathway_kind=kind,species=np.array(sp)[carriers])

if args.part == 'null':
    rows=[]
    for si in [0,6,12]:
        for pid,kind in [pathways[0],pathways[3],pathways[6]]:
            k=pa.index(pid)
            positive=Z[F[:,k]>0,k]
            for baseline in [0.,float(np.median(positive)),float(np.quantile(positive,.25))]:
                game,carriers=make(si,pid,8,baseline)
                # Keep original annotations but set one player's queried coordinate to the replacement.
                null_index=game.players[-1]
                game.x[null_index,k]=baseline
                game.p0=common.forward_batches(net,game.x[None],game.counts)[0]
                v=game(enumerate_masks(8));phi=exact_shapley(v,8)
                max_marg=float(np.max(np.abs(v[128:]-v[:128])))
                lookup=lambda z: v[(np.asarray(z,int)*(1<<np.arange(8))).sum(1)]
                for rep in range(10):
                    for method,fun in [('mc',mc_shapley),('pccv',cv_shapley)]:
                        est=fun(lookup,8,16,rep+121)[0]
                        rows.append({'sample_id':samples[si],'pathway_id':pid,'baseline':baseline,'method':method,'rep':rep,
                                     'null_exact':phi[-1],'null_max_marginal':max_marg,'null_estimate':est[-1],
                                     'efficiency_error':abs(est.sum()-v[-1]+v[0])})
    write_csv('null_players.csv',rows)
print('DONE',args.part,flush=True)
