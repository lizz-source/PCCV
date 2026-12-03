from core import *
from control_estimators import METHODS,estimate,tests
def run():
    tests();script=Path(__file__).with_name('control_estimators.py');lock=W/'protocol/control_source_lock.json'
    source={'control_estimators_sha256':sha(script),'core_sha256':sha(Path(__file__).with_name('core.py')),'no_test_error_tuning':True}
    if lock.exists():assert json.loads(lock.read_text(encoding='utf-8'))==source
    else:savejson(lock,source)
    old,oldcv=legacy();paths=sorted((F/'base/results').glob('larger_*_seed*.npz'))+sorted((F/'revision/out/exact').glob('m12_*.npz'));assert len(paths)==91
    metadata={r['sample_id']:r for r in readcsv(F/'base/results/sample_metadata_verified.csv')};known=[]
    for p in paths:
        domain='controlled' if p.name.startswith('larger_') else 'real';case=p.stem;dest=W/'results/control_runs'/f'{case}.csv';dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():continue
        d=np.load(p);v=d['values'].astype(float);truth=d['exact'];m=12;den=max(float(np.abs(truth).sum()),1e-12)
        family=p.name.split('_')[1] if domain=='controlled' else str(d['pathway_kind']);budgets=[16,32,64] if domain=='controlled' else [32]
        sample=str(d['sample_id']) if domain=='real' else '';meta=metadata.get(sample,{})
        subject=meta.get('subject_key','') if meta.get('unambiguous_study_subject')=='1' else ''
        rows=[];vectors=[];labels=[];parity=[];start=time.perf_counter()
        for mode in ['matched_pairs','fixed_ceiling']:
            for b in budgets:
                for rep in range(5):
                    seed=174000+rep
                    for method in METHODS:
                        phi,info=estimate(TableLookup(v),m,b,seed,method,mode)
                        row={'case_id':case,'domain':domain,'family':family,'sample_id':sample,'subject_key':subject,'rep':rep,'seed':seed,'nl1':float(np.abs(phi-truth).sum()/den),'efficiency_error':float(abs(phi.sum()-v[-1]+v[0])),'null_abs_mass':float(np.abs(phi[6:]).sum()) if domain=='controlled' else '',**info}
                        rows.append(row);vectors.append(phi);labels.append(f'{mode}|{b}|{rep}|{method}')
                        if method=='pccv_full_clip2' and mode=='fixed_ceiling':
                            ref=oldcv(TableLookup(v),m,b,seed)[0];error=float(np.max(np.abs(phi-ref)));assert error<1e-10;parity.append(error)
        writecsv(dest,rows);vd=W/'results/control_vectors';vd.mkdir(exist_ok=True)
        np.savez_compressed(vd/f'{case}.npz',estimates=np.array(vectors),labels=np.array(labels),truth=truth,values=v,case_id=case,domain=domain,family=family,max_legacy_parity_error=max(parity))
        print('control',domain,case,'records',len(rows),'seconds',round(time.perf_counter()-start,2),flush=True)
    all_rows=[]
    for p in sorted((W/'results/control_runs').glob('*.csv')):all_rows.extend(readcsv(p))
    assert len(all_rows)==10260
    writecsv(W/'results/control_comparison_runs.csv',all_rows)
    savejson(W/'audit/control_build_status.json',{'completed':True,'cases':91,'controlled_cases':40,'real_cases':51,'records':len(all_rows),'primary_methods':5,'prespecified_secondary_methods':1,'modes':2,'repetitions':5,'reference':'Exact 4096-coalition game per case.','timing_records_in_this_file':'Lookup diagnostic only; not neural attribution timing.'})
    print('DONE control comparisons 91 cases / 10260 records',flush=True)
if __name__=='__main__':run()
