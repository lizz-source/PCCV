"""Independent truth checks, budget audits and complete cached replay."""
from core import *
from control_estimators import METHODS,estimate,tests
import pandas as pd
def mobius_shapley(values,m):
    a=np.asarray(values,dtype=np.float64).copy();idx=np.arange(1<<m);size=np.array([int(i).bit_count() for i in idx])
    for j in range(m):
        use=(idx&(1<<j))!=0;a[use]-=a[idx[use]^(1<<j)]
    return np.array([np.sum(a[(idx&(1<<j))!=0]/size[(idx&(1<<j))!=0]) for j in range(m)])
def verify(replay=True):
    tests()
    freeze=json.loads((W/'protocol/freeze.json').read_text());assert freeze['protocol_sha256']==sha(W/'protocol/experiment_protocol.json')
    assert freeze['foundation_manifest_sha256']==sha(F/'MANIFEST.csv')
    for row in readcsv(F/'MANIFEST.csv'):assert sha(F/row['file'])==row['sha256'],row['file']
    lock=json.loads((W/'protocol/control_source_lock.json').read_text());assert lock['core_sha256']==sha(Path(__file__).with_name('core.py'));assert lock['control_estimators_sha256']==sha(Path(__file__).with_name('control_estimators.py'))
    rows=pd.read_csv(W/'results/control_comparison_runs.csv',keep_default_na=False)
    assert len(rows)==10260 and rows.case_id.nunique()==91 and not rows.duplicated(['case_id','method','mode','budget','rep']).any()
    assert np.isfinite(rows.nl1.astype(float)).all() and (rows.query_rows<=rows.query_ceiling).all()
    assert rows.efficiency_error.astype(float).max()<1e-8
    controls=rows[rows.domain=='controlled'];assert controls.null_abs_mass.astype(float).max()<1e-8
    for r in rows.itertuples():
        n=r.budget if r.method=='paired_mc' and r.mode=='fixed_ceiling' else r.budget-2 if r.method.startswith('endpoint') and r.mode=='fixed_ceiling' else r.budget-4
        c=0 if r.method=='paired_mc' else 33 if r.method.startswith('pccv') else 25
        assert r.n_permutations==n and r.calibration_rows==c and r.query_rows==13*n+c
    truthmax=0.;replaymax=0.;vectors=0
    for p in sorted((W/'results/control_vectors').glob('*.npz')):
        d=np.load(p);phi=mobius_shapley(d['values'],12);err=float(np.max(np.abs(phi-d['truth'])));truthmax=max(truthmax,err);assert err<1e-8
        if replay:
            for label,stored in zip(d['labels'],d['estimates']):
                mode,budget,rep,method=str(label).split('|');fresh,_=estimate(TableLookup(d['values']),12,int(budget),174000+int(rep),method,mode)
                error=float(np.max(np.abs(fresh-stored)));replaymax=max(replaymax,error);assert error<1e-12;vectors+=1
    common,cv=legacy();sharedmax=0.;runs=0
    for p in sorted((W/'results/common_schedule').glob('*.npz')):
        d=np.load(p);m=len(d['species']);all_masks=[probes(m)]
        for seed,h in zip(d['sampling_seeds'],d['permutation_hashes']):
            pp,mm=schedules(m,32,int(seed));assert array_hash(pp)==str(h);all_masks.append(mm)
        unique=np.unique(np.packbits(np.r_[tuple(all_masks)].astype(np.uint8),axis=1),axis=0)
        assert np.array_equal(np.unpackbits(unique,axis=1)[:,:m].astype('float32'),d['masks'])
        assert str(d['species_order_sha256'])==array_hash(d['species'])
        if replay:
            for s in range(3):
                for rep,seed in enumerate(d['sampling_seeds']):
                    for j,fn in enumerate([common.mc_shapley,cv]):
                        game=PackedLookup(d['masks'],d['values'][s]);fresh=fn(game,m,32,int(seed))[0];error=float(np.max(np.abs(fresh-d['estimates'][s,2*rep+j])));sharedmax=max(sharedmax,error);assert error<1e-12;runs+=1
    runlog=pd.read_csv(W/'results/common_schedule_runs.csv');assert len(runlog)==216
    assert runlog.groupby(['case_id','sampling_seed','method']).permutation_sha256.nunique().eq(1).all()
    assert runlog.groupby('case_id').species_order_sha256.nunique().eq(1).all()
    assert runlog.efficiency_error.max()<1e-7
    for stem,n in [('neural_timing',30),('neural_timing_counterbalanced',36)]:
        d=pd.read_csv(W/'results'/f'{stem}_runs.csv');assert len(d)==n and (~d.cached_game_values).all()
        assert d.seconds_total.ge(d.seconds_query_wrapper).all() and (d.query_rows<=d.query_ceiling).all()
        assert d.groupby(['mode','method']).rep.nunique().eq(5 if n==30 else 6).all()
    status={'passed':True,'foundation_files':len(readcsv(F/'MANIFEST.csv')),'control_run_records':len(rows),'control_case_vectors_replayed':vectors,'max_control_replay_difference':replaymax,'exact_truth_games_independently_recomputed':91,'max_independent_truth_difference':truthmax,'shared_schedule_vectors_replayed':runs,'max_common_schedule_replay_difference':sharedmax,'same_species_and_permutation_schedule_across_models_verified':True,'max_control_efficiency_error':float(rows.efficiency_error.astype(float).max()),'max_control_null_mass':float(controls.null_abs_mass.astype(float).max()),'physical_timing_rows_verified':66,'protocol_and_source_hashes_match':True}
    savejson(W/'audit/final_experiment_verification.json',status);print(json.dumps(status),flush=True)
    import platform
    env={}
    for name in ['numpy','scipy','pandas','matplotlib','torch']:
        module=__import__(name);env[name]={'version':module.__version__,'source':str(module.__file__)}
    savejson(W/'audit/environment.json',{'python':sys.version,'platform':platform.platform(),'packages':env,'installation_scope':'Existing Windows scientific environment, not a new clean installation.'})
    (W/'requirements.txt').write_text('\n'.join(n+'=='+d['version'].split('+')[0] for n,d in env.items())+'\n',encoding='utf-8')
if __name__=='__main__':verify()
