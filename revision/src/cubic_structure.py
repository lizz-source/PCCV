"""Verify what survives antithetic averaging in the calibrated cubic proxy."""
from boot import *
rows=[]
for family in ['heterogeneous','redundant','cooperative','compensatory']:
    for game_seed in range(101,111):
        data=np.load(REPO/'results'/f'larger_{family}_seed{game_seed}.npz');values=data['values'];m=12
        lookup=lambda z:values[(np.asarray(z,int)*(1<<np.arange(m))).sum(1)]
        probes=np.r_[np.eye(m),1-np.eye(m),np.ones((1,m)),np.random.default_rng(913).integers(0,2,(8,m))]
        pv=lookup(probes);w=pv[:m]+np.abs(pv[2*m]-pv[m:2*m]);w[w<1e-10]=0;w=w/w.sum() if w.sum()>0 else np.zeros(m)
        t=probes@w;D=np.c_[probes,t*t,t*t*t];ridge=np.eye(m+2)*1e-8;ridge[-2:,-2:]*=100
        beta=np.linalg.lstsq(np.r_[D,ridge],np.r_[pv,np.zeros(m+2)],rcond=None)[0]
        W=w.sum();Q=(w*w).sum();phi3=w*W*W+.5*w*Q-.5*w*w*W
        phi_s=beta[:m]+beta[-2]*w*W+beta[-1]*phi3
        for rep in range(10):
            seed=9900+rep*71+game_seed;nperm=28;rng=np.random.default_rng(seed);perms=[]
            for _ in range(nperm//2):
                p=rng.permutation(m);perms.extend([p,p[::-1]])
            masks=np.zeros((nperm*(m+1),m),dtype='float32')
            for j,p in enumerate(perms):
                for k in range(m):masks[j*(m+1)+k+1]=masks[j*(m+1)+k];masks[j*(m+1)+k+1,p[k]]=1
            t=masks@w;va=lookup(masks).reshape(nperm,m+1);v3=(t**3).reshape(nperm,m+1)
            vs=(masks@beta[:m]+beta[-2]*t*t+beta[-1]*t*t*t).reshape(nperm,m+1)
            A=np.zeros((nperm,m));B=np.zeros_like(A);C=np.zeros_like(A)
            for j,p in enumerate(perms):A[j,p]=np.diff(va[j]);B[j,p]=np.diff(vs[j]);C[j,p]=np.diff(v3[j])
            A=A.reshape(-1,2,m).mean(1);B=B.reshape(-1,2,m).mean(1);C=C.reshape(-1,2,m).mean(1)
            residual=B-phi_s;reduced=beta[-1]*(C-phi3)
            halves=np.array_split(np.arange(len(A)),2);adjusted=np.zeros_like(A);clipped=0
            for train,test in [(halves[0],halves[1]),(halves[1],halves[0])]:
                ac=A[train]-A[train].mean(0);cc=C[train]-C[train].mean(0)
                alpha=float((ac*cc).sum()/((cc*cc).sum()+1e-30))
                limit=2*abs(beta[-1]);clipped+=int(abs(alpha)>limit)
                adjusted[test]=A[test]-np.clip(alpha,-limit,limit)*(C[test]-phi3)
            original=cv_shapley(lookup,m,32,seed)[0]
            rows.append({'family':family,'game_seed':game_seed,'rep':rep,'beta_cubic':beta[-1],
                         'max_centered_proxy_identity_error':np.abs(residual-reduced).max(),
                         'max_estimator_reduction_error':np.abs(original-adjusted.mean(0)).max(),
                         'clipped_folds':clipped})
write_csv('cubic_control_structure_checks.csv',rows)
assert max(r['max_centered_proxy_identity_error'] for r in rows)<1e-9
assert max(r['max_estimator_reduction_error'] for r in rows)<1e-8
print('DONE cubic structure',flush=True)
