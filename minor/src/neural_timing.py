"""Serial physical predictor timing, separate from cached accuracy experiments."""
from core import *
from control_estimators import estimate
class TimedGame:
    def __init__(self,game):self.game=game;self.calls=0;self.query_seconds=0.
    def __call__(self,z):
        start=time.perf_counter();out=np.asarray(self.game(z),dtype=np.float64).copy();self.calls+=len(z);self.query_seconds+=time.perf_counter()-start;return out
def run(counterbalanced=False):
    assert json.loads((W/'audit/common_schedule_build_status.json').read_text())['completed']
    assert json.loads((W/'audit/control_build_status.json').read_text())['completed']
    common,torch,sp,sa,pa,A,fun,Z,nets=load_neural_data();_,oldcv=legacy()
    g=sa.index('HD-23');k=pa.index('ko04141');ids,x,count=common.compressed_input(g,A,Z);players=np.flatnonzero(fun[ids,k]>0);m=len(players);assert m==85
    game=common.DeletionGame(nets[0],x,count,k,players,0.);reference_calls=1;warmup_before=game.calls
    rng=np.random.default_rng(1801)
    for _ in range(2):game(rng.integers(0,2,(32,m)).astype('float32'))
    methods=['paired_mc','pccv_full_clip2','endpoint_unit_unclipped'];modes=['matched_pairs','fixed_ceiling']
    parity=[]
    for mode in modes:
        for method in methods:
            phi,info=estimate(TimedGame(game),m,32,87600,method,mode)
            if method=='pccv_full_clip2':
                original=oldcv(TimedGame(game),m,32,87600)[0];error=float(np.max(np.abs(phi-original)));assert error<1e-10;parity.append(error)
    warmup_rows=game.calls-warmup_before;rows=[];vectors=[];labels=[];begin=time.perf_counter()
    if counterbalanced:
        # An explicit supplementary check, retaining the first timing series.
        schedule=[(m,rep) for rep in range(6) for m in (modes if rep%2==0 else modes[::-1])]
        savejson(W/'protocol/timing_counterbalance_check.json',{'reason':'The first serial series showed chronological drift in game-query times; confirm with balanced method positions and alternating mode order. No first-series rows are replaced.','repetitions':6,'sampling_seeds':list(range(88601,88607)),'methods':methods,'modes':modes,'frozen_before_sensitivity_series':True,'not_estimator_parameter_tuning':True})
    else:schedule=[(mode,rep) for mode in modes for rep in range(5)]
    stem='neural_timing_counterbalanced' if counterbalanced else 'neural_timing'
    for mode,rep in schedule:
            order=methods[rep%len(methods):]+methods[:rep%len(methods)]
            for order_index,method in enumerate(order):
                seed=(88601 if counterbalanced else 87601)+rep
                tracker=TimedGame(game);phi,info=estimate(tracker,m,32,seed,method,mode)
                rows.append({'sample_id':'HD-23','pathway_id':'ko04141','m':m,'model_seed':11,'rep':rep,'seed':seed,'order_index':order_index,'batch_size':32,'cached_game_values':False,'chronological_index':len(rows),**info})
                vectors.append(phi);labels.append(f'{mode}|{rep}|{method}')
                writecsv(W/'results'/f'{stem}_runs.csv',rows)
                print('serial-timing',mode,rep,method,'rows',info['query_rows'],'seconds',round(info['seconds_total'],4),'nonquery',round(info['seconds_nonquery'],4),flush=True)
    np.savez_compressed(W/'results'/f'{stem}_estimates.npz',estimates=np.array(vectors),labels=np.array(labels),species=np.array(sp)[ids[players]])
    import platform
    savejson(W/'audit'/f'{stem}_status.json',{'completed':True,'runs':len(rows),'seconds':time.perf_counter()-begin,'physical_model_rows':sum(r['query_rows'] for r in rows),'shared_reference_calls':reference_calls,'unmeasured_warmup_rows':warmup_rows,'no_game_cache':True,'other_task_experiments_finished_before_timing':True,'legacy_pccv_warmup_parity_max_error':max(parity),'cpu':platform.processor(),'logical_cpu_count':os.cpu_count(),'torch_threads':torch.get_num_threads(),'numpy_blas_threads_env':os.environ.get('OPENBLAS_NUM_THREADS'),'one_case_only':True,'counterbalanced_supplementary_check':counterbalanced})
    print('DONE serial neural timing',len(rows),'measured runs',flush=True)
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--counterbalanced',action='store_true');run(parser.parse_args().counterbalanced)
