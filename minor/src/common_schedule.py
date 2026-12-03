"""Actual frozen-neural queries under identical per-case permutation plans."""
from core import *
def run():
    common,torch,sp,sa,pa,A,fun,Z,nets=load_neural_data();_,cv=legacy()
    paths=sorted((F/'revision/out/full').glob('*.npz'));assert len(paths)==18
    records=[];plans=[]
    for path in paths:
        d=np.load(path);case=path.stem;dest=W/'results/common_schedule'/f'{case}.npz';dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():continue
        begin=time.perf_counter();sample=str(d['sample_id']);pid=str(d['pathway_id']);g=sa.index(sample);k=pa.index(pid)
        ids,x,count=common.compressed_input(g,A,Z);order={sp[i]:j for j,i in enumerate(ids)}
        species=d['species'].astype(str);players=np.array([order[s] for s in species]);m=len(players)
        assert set(species)==set(np.array(sp)[ids[fun[ids,k]>0]])
        original=probes(m);all_masks=[original];perm_hash=[];pair_hash=[]
        for seed in [20261028,20261129]:
            pp,mm=schedules(m,32,seed);all_masks.append(mm);perm_hash.append(array_hash(pp));pair_hash.append(array_hash(np.arange(14)))
        packed=np.packbits(np.r_[tuple(all_masks)].astype(np.uint8),axis=1);unique=np.unique(packed,axis=0)
        masks=np.unpackbits(unique,axis=1)[:,:m].astype('float32')
        values=[];estimates=[];querycounts=[];elapsed=[];sums=[]
        for training_seed,net in zip([11,22,33],nets):
            game=common.DeletionGame(net,x,count,k,players,0.);start=time.perf_counter();v=game(masks);seconds=time.perf_counter()-start
            values.append(v);querycounts.append(game.calls+1);elapsed.append(seconds)
            target=[]
            for sampling_seed in [20261028,20261129]:
                for method,fn in [('paired_mc',common.mc_shapley),('pccv_full_clip2',cv)]:
                    cache=PackedLookup(masks,v);phi=fn(cache,m,32,sampling_seed)[0];target.append(phi)
                    expected=32*(m+1) if method=='paired_mc' else 28*(m+1)+2*m+9
                    assert cache.calls==expected
                    vfull=float(cache(np.ones((1,m)))[0]);vempty=float(cache(np.zeros((1,m)))[0])
                    error=float(abs(phi.sum()-vfull+vempty));assert error<1e-7,(case,error)
                    records.append({'case_id':case,'sample_id':sample,'pathway_id':pid,'pathway_kind':str(d['pathway_kind']),'model_seed':training_seed,'sampling_seed':sampling_seed,'method':method,'m':m,'logical_query_rows':expected,'efficiency_error':error,'species_order_sha256':array_hash(species),'permutation_sha256':perm_hash[0 if sampling_seed==20261028 else 1]})
            estimates.append(target);sums.append([float(vfull),float(vempty)])
        np.savez_compressed(dest,masks=masks,values=np.array(values),estimates=np.array(estimates),model_seeds=np.array([11,22,33]),sampling_seeds=np.array([20261028,20261129]),methods=np.array(['paired_mc','pccv_full_clip2']),species=species,sample_id=sample,pathway_id=pid,pathway_kind=str(d['pathway_kind']),query_rows=np.array(querycounts),model_query_seconds=np.array(elapsed),joint_empty_values=np.array(sums),permutation_hashes=np.array(perm_hash),species_order_sha256=array_hash(species),seconds=time.perf_counter()-begin)
        plans.append({'case_id':case,'sample_id':sample,'pathway_id':pid,'m':m,'unique_coalition_rows':len(masks),'species_order_sha256':array_hash(species),'seed_20261028_permutation_sha256':perm_hash[0],'seed_20261129_permutation_sha256':perm_hash[1],'calibration_mask_sha256':array_hash(original),'folds':'pair indices split by numpy.array_split into two contiguous 7-pair folds for 28 residual permutations'})
        writecsv(W/'results/common_schedule_run_log_current.csv',records);writecsv(W/'protocol/common_schedule_plans_current.csv',plans)
        print('common-schedule',case,'m',m,'unique',len(masks),'neural rows',sum(querycounts),'seconds',round(time.perf_counter()-begin,2),flush=True)
    # Reconstruct the final logs from immutable case files, also on resume.
    logs=[];manifest=[]
    for p in sorted((W/'results/common_schedule').glob('*.npz')):
        d=np.load(p);m=len(d['species']);species=d['species'];empty=d['joint_empty_values'];v=d['values']
        for s,model in enumerate(d['model_seeds']):
            for r,seed in enumerate(d['sampling_seeds']):
                for j,method in enumerate(d['methods']):
                    phi=d['estimates'][s,r*2+j];error=float(abs(phi.sum()-empty[s,0]+empty[s,1]))
                    logs.append({'case_id':p.stem,'sample_id':str(d['sample_id']),'pathway_id':str(d['pathway_id']),'pathway_kind':str(d['pathway_kind']),'model_seed':int(model),'sampling_seed':int(seed),'method':str(method),'m':m,'logical_query_rows':32*(m+1) if j==0 else 28*(m+1)+2*m+9,'efficiency_error':error,'species_order_sha256':str(d['species_order_sha256']),'permutation_sha256':str(d['permutation_hashes'][r])})
        manifest.append({'case_id':p.stem,'m':m,'unique_rows_per_model':len(d['masks']),'model_forward_rows_including_shared_references':int(d['query_rows'].sum()),'seconds':float(d['seconds']),'species_order_sha256':str(d['species_order_sha256'])})
    assert len(logs)==216 and len(manifest)==18
    writecsv(W/'results/common_schedule_runs.csv',logs);writecsv(W/'results/common_schedule_actual_queries.csv',manifest)
    savejson(W/'audit/common_schedule_build_status.json',{'completed':True,'cases':18,'runs':len(logs),'new_training':False,'model_forward_rows_including_shared_references':sum(r['model_forward_rows_including_shared_references'] for r in manifest),'cached_query_values_preserved':True,'not_a_runtime_benchmark':True})
    print('DONE common-schedule 18 cases / 216 estimates',flush=True)
if __name__=='__main__':run()
