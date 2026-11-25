"""Fresh fixed-chain component ablation with explicitly indexed full coalition."""
from boot import *
from scipy.stats import spearmanr

def variant(game,m,budget,seed,name):
    if name=='mc':return mc_shapley(game,m,budget,seed)[0],np.nan,budget*(m+1)
    has_complements=name!='no_complement'
    probes=[np.eye(m)]
    if has_complements:probes.append(1-np.eye(m))
    full_index=sum(len(x) for x in probes)
    probes.append(np.ones((1,m)))
    if name!='no_masks':probes.append(np.random.default_rng(913).integers(0,2,(8,m)))
    probes=np.concatenate(probes)
    pv=game(probes);single=pv[:m];full=pv[full_index]
    if name=='uniform_weights':w=np.ones(m)/m
    else:
        w=single+np.abs(full-pv[m:2*m]) if has_complements else single.copy()
        w[w<1e-10]=0
        w=w/w.sum() if w.sum()>0 else np.zeros(m)
    tt=probes@w;design=np.c_[probes,tt**2,tt**3]
    if name=='quadratic':design[:,-1]=0
    ridge=np.eye(m+2)*1e-8;ridge[-2:,-2:]*=100
    beta=np.linalg.lstsq(np.r_[design,ridge],np.r_[pv,np.zeros(m+2)],rcond=None)[0]
    W=w.sum();Q=(w*w).sum()
    phi_s=beta[:m]+beta[-2]*w*W+beta[-1]*(w*W*W+.5*w*Q-.5*w*w*W)
    if name=='surrogate_only':return phi_s,np.nan,len(probes)
    nperm=budget-4;rng=np.random.default_rng(seed);perms=[]
    for _ in range(nperm//2):
        p=rng.permutation(m);perms.extend([p,p[::-1]])
    masks=np.zeros((nperm*(m+1),m),dtype='float32')
    for j,p in enumerate(perms):
        for k in range(m):masks[j*(m+1)+k+1]=masks[j*(m+1)+k];masks[j*(m+1)+k+1,p[k]]=1
    aa=game(masks).reshape(nperm,m+1)
    t=masks@w;bb=(masks@beta[:m]+beta[-2]*t*t+beta[-1]*t*t*t).reshape(nperm,m+1)
    A=np.zeros((nperm,m));B=np.zeros_like(A)
    for j,p in enumerate(perms):A[j,p]=np.diff(aa[j]);B[j,p]=np.diff(bb[j])
    A=A.reshape(-1,2,m).mean(1);B=B.reshape(-1,2,m).mean(1)
    ac=A-A.mean(0);bcv=B-B.mean(0)
    corr=float(np.corrcoef(ac.ravel(),bcv.ravel())[0,1]) if np.std(bcv)>1e-15 else np.nan
    queries=len(probes)+len(masks)
    if name=='no_correction':return A.mean(0),corr,queries
    if name=='no_crossfit':
        c=float(np.clip((ac*bcv).sum()/((bcv*bcv).sum()+1e-30),-2,2))
        return (A-c*(B-phi_s)).mean(0),corr,queries
    halves=np.array_split(np.arange(len(A)),2);adjusted=np.zeros_like(A)
    for train,test in [(halves[0],halves[1]),(halves[1],halves[0])]:
        a=A[train]-A[train].mean(0);b=B[train]-B[train].mean(0)
        c=float(np.clip((a*b).sum()/((b*b).sum()+1e-30),-2,2))
        adjusted[test]=A[test]-c*(B[test]-phi_s)
    return adjusted.mean(0),corr,queries

rows=[];agreement=[]
variants=['mc','full','no_masks','no_complement','quadratic','uniform_weights','no_crossfit','no_correction','surrogate_only']
for family in ['heterogeneous','redundant','cooperative','compensatory']:
    for seed in range(101,111):
        data=np.load(REPO/'results'/f'larger_{family}_seed{seed}.npz');v=data['values'];truth=data['exact'];m=12
        lookup=lambda z:v[(np.asarray(z,int)*(1<<np.arange(m))).sum(1)]
        den=max(np.abs(truth).sum(),1e-12)
        for budget in [16,32,64]:
            for rep in range(10):
                random_seed=9900+rep*71+seed
                for name in variants:
                    phi,corr,queries=variant(lookup,m,budget,random_seed,name)
                    rows.append({'family':family,'game_seed':seed,'budget':budget,'rep':rep,'variant':name,'queries':queries,
                                 'nl1':np.abs(phi-truth).sum()/den,'null_mass':np.abs(phi[6:]).sum(),
                                 'efficiency_error':abs(phi.sum()-v[-1]),'alignment':corr})
                    if name=='full' and rep==0:
                        reference=cv_shapley(lookup,m,budget,random_seed)[0]
                        agreement.append({'family':family,'seed':seed,'budget':budget,'max_difference':np.max(np.abs(phi-reference))})
        print('ablation',family,seed,flush=True)
write_csv('ablation_fresh.csv',rows)
write_csv('ablation_implementation_agreement.csv',agreement)
assert max(r['max_difference'] for r in agreement)<1e-10
print('DONE ablation',flush=True)
