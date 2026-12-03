"""Held-out model audits and exact conditional references in two new studies."""
from boot import *

sp,sa,pa,A,F,_=dataset()
selection=json.loads((OUT/'case_selection.json').read_text())
paths=[selection['original_pathways'][0][0],selection['original_pathways'][3][0],selection['hash_pathways'][0]]
rows=[];details=[]
for rank in [1,2]:
    design=json.loads((OUT/f'holdout_{rank}_design.json').read_text())
    study=design['heldout_study'];folder=OUT/'holdouts'/study
    net=Frozen();net.load_state_dict(torch.load(folder/'annotation.pth',map_location='cpu',weights_only=True));net.eval()
    for p in net.parameters():p.requires_grad_(False)
    Z=np.load(folder/'annotation.npz')['Z']
    samples=sorted(design['test'],key=lambda x:hashlib.sha256(('holdout_revision:'+x).encode()).hexdigest())[:6]
    for si,s in enumerate(samples):
        g=sa.index(s);ids,x,c=compressed_input(g,A,Z)
        for pid in paths:
            k=pa.index(pid);players=np.flatnonzero(F[ids,k]>0);m=len(players)
            if m<12:continue
            game=DeletionGame(net,x,c,k,players)
            mc=mc_shapley(game,m,32,88100+si)[0];pc=cv_shapley(game,m,32,88100+si)[0]
            total=game(np.ones((1,m)))[0]
            weights=A[ids[players],g]*F[ids[players],k];allocation=total*weights/weights.sum()
            def rho(a,b):return float(pd.Series(a).corr(pd.Series(b),method='spearman'))
            def overlap(a,b):
                aa=set(np.argsort(-a)[:5]);bb=set(np.argsort(-b)[:5]);return len(aa&bb)/len(aa|bb)
            rows.append({'study':study,'sample_id':s,'pathway_id':pid,'n_carriers':m,
                         'mc_pccv_rho':rho(mc,pc),'allocation_pccv_rho':rho(allocation,pc),
                         'allocation_pccv_top5_jaccard':overlap(allocation,pc)})
            if si<3:
                selected=np.array(sorted(players,key=lambda j:hashlib.sha256(sp[ids[j]].encode()).hexdigest())[:12])
                sub=DeletionGame(net,x,c,k,selected);v=sub(enumerate_masks(12));truth=exact_shapley(v,12)
                den=max(np.abs(truth).sum(),1e-12)
                look=lambda z:v[(np.asarray(z,int)*(1<<np.arange(12))).sum(1)]
                ww=A[ids[selected],g]*F[ids[selected],k];prop=v[-1]*ww/ww.sum()
                for rep in range(10):
                    for method,fun in [('mc',mc_shapley),('pccv',cv_shapley)]:
                        phi=fun(look,12,32,93100+rep)[0]
                        details.append({'study':study,'sample_id':s,'pathway_id':pid,'method':method,'rep':rep,
                                        'nl1':np.abs(phi-truth).sum()/den,'allocation_nl1':np.abs(prop-truth).sum()/den})
                dest=folder/f'exact12_{si}_{pid}.npz'
                np.savez_compressed(dest,values=v,exact=truth,sample_id=s,pathway_id=pid,species=np.array(sp)[ids[selected]])
            print('holdout explanation',study,si,pid,flush=True)
write_csv('holdout_explanation_audits.csv',rows)
write_csv('holdout_exact12_estimates.csv',details)
print('DONE holdout explanations',flush=True)
