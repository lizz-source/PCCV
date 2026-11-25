"""Recent author estimators in the same full real games as the reference audit."""
from estimators import *
sp,sa,pa,A,F,Z=dataset();net=model()
selection=json.loads((OUT/'case_selection.json').read_text())
methods=['leverage','oddshap','regmsr_tree','regmsr_linear']
for si in range(18):
    while True:
        candidates=list((OUT/'full').glob(f's{si:02}_*.npz'))
        if candidates:break
        time.sleep(10)
    data=np.load(candidates[0]);pid=str(data['pathway_id']);sample=str(data['sample_id'])
    dest=OUT/'full_recent'/f's{si:02}_{pid}.npz'
    if dest.exists():continue
    ids,x,c=compressed_input(sa.index(sample),A,Z);k=pa.index(pid);players=np.flatnonzero(F[ids,k]>0);m=len(players)
    results=[];names=[];counts=[];times=[];uniques=[]
    for rep in range(3):
        seed=921000+si*100+rep
        for method in methods:
            game=DeletionGame(net,x,c,k,players)
            phi,info=estimate(method,game,m,32,seed)
            assert info['calls']<=32*(m+1)
            results.append(phi);names.append(f'{method}_r{rep}')
            counts.append(info['calls']);times.append(info['seconds']);uniques.append(info['unique_calls'])
            print('full recent',si,pid,method,rep,info['seconds'],flush=True)
    dest.parent.mkdir(exist_ok=True)
    np.savez_compressed(dest,estimates=results,names=names,calls=counts,unique_calls=uniques,seconds=times,
                        sample_id=sample,pathway_id=pid,pathway_kind=str(data['pathway_kind']))
print('DONE full recent',flush=True)
