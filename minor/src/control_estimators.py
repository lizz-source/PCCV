"""Transparent endpoint-cubic diagnostics; original PCCV retained as baseline."""
from core import *
METHODS=['paired_mc','pccv_full_clip2','pccv_full_unclipped','endpoint_unit_unclipped','endpoint_unit_clip2','endpoint_scale_clip2']
def pair_vectors(values,perms):
    values=np.asarray(values,dtype=np.float64).reshape(len(perms),-1);out=np.zeros((len(perms),len(perms[0])))
    for j,p in enumerate(perms):out[j,p]=np.diff(values[j])
    return out.reshape(-1,2,out.shape[-1]).mean(1)
def correction(A,B,phi,clipping=None):
    halves=np.array_split(np.arange(len(A)),2);adjusted=np.zeros_like(A);raw=[];used=[];clipped=[]
    for train,test in [(halves[0],halves[1]),(halves[1],halves[0])]:
        ac=A[train]-A[train].mean(0);bc=B[train]-B[train].mean(0)
        coefficient=float(np.sum(ac*bc)/(np.sum(bc*bc)+1e-30));value=coefficient if clipping is None else float(np.clip(coefficient,-clipping,clipping))
        raw.append(coefficient);used.append(value);clipped.append(int(value!=coefficient))
        adjusted[test]=A[test]-value*(B[test]-phi)
    return adjusted.mean(0),raw,used,clipped

def estimate(game,m,budget,seed,method,mode='fixed_ceiling',details=False):
    assert method in METHODS and mode in ['matched_pairs','fixed_ceiling'];start=time.perf_counter();before=game.calls;before_query=getattr(game,'query_seconds',0.)
    nperm=budget-4
    if method=='paired_mc' and mode=='fixed_ceiling':nperm=budget
    if method.startswith('endpoint') and mode=='fixed_ceiling':nperm=budget-2
    full=method.startswith('pccv_full');fit_seconds=0.;calibration_seconds=0.;c=0.;scale=1.;w=np.zeros(m);beta=np.zeros(m+2);phis=np.zeros(m)
    if method!='paired_mc':
        pp=probes(m,full);pv=game(pp);cal_start=time.perf_counter()
        single=pv[:m];complement=pv[m:2*m];last=pv[2*m]
        w=single+np.abs(last-complement);w[w<1e-10]=0;w=w/w.sum() if w.sum()>0 else np.zeros(m)
        Wsum=w.sum();Q=(w*w).sum();phi3=w*Wsum*Wsum+.5*w*Q-.5*w*w*Wsum
        if full:
            t=pp@w;design=np.c_[pp,t*t,t*t*t];ridge=np.eye(m+2)*1e-8;ridge[-2:,-2:]*=100
            fit_start=time.perf_counter();beta=np.linalg.lstsq(np.r_[design,ridge],np.r_[pv,np.zeros(m+2)],rcond=None)[0];fit_seconds=time.perf_counter()-fit_start
            c=float(beta[-1]);phis=beta[:m]+beta[-2]*w*Wsum+c*phi3
        else:
            scale=float(np.max(pv)) if method=='endpoint_scale_clip2' else 1.;phis=scale*phi3
        calibration_seconds=time.perf_counter()-cal_start
    perm,masks=schedules(m,nperm,seed);A=pair_vectors(game(masks),perm)
    max_identity_error=0.;mapped_error=0.;raw=[];used=[];clipped=[];proxy_var=0.
    if method=='paired_mc':phi=A.mean(0)
    else:
        t=masks@w;C=pair_vectors(t*t*t,perm)
        if full:
            proxy=masks@beta[:m]+beta[-2]*t*t+c*t*t*t;B=pair_vectors(proxy,perm)
            max_identity_error=float(np.max(np.abs((B-phis)-c*(C-phi3))))
        else:B=scale*C
        cap=2. if method.endswith('clip2') else None
        phi,raw,used,clipped=correction(A,B,phis,cap)
        proxy_var=float(np.square(B-B.mean(0)).sum())
        if full and cap is not None:
            mapped,*_=correction(A,C,phi3,2*abs(c));mapped_error=float(np.max(np.abs(mapped-phi)))
    seconds=time.perf_counter()-start;query_seconds=getattr(game,'query_seconds',0.)-before_query
    calibration_rows=(2*m+9 if full else 2*m+1) if method!='paired_mc' else 0
    calls=game.calls-before;assert calls==nperm*(m+1)+calibration_rows
    assert calls<=budget*(m+1) and np.isfinite(phi).all()
    info={'method':method,'mode':mode,'budget':budget,'n_permutations':nperm,'independent_pairs':nperm//2,'calibration_rows':calibration_rows,'query_rows':calls,'query_ceiling':budget*(m+1),'seconds_total':seconds,'seconds_query_wrapper':query_seconds,'seconds_nonquery':max(0.,seconds-query_seconds),'seconds_fit':fit_seconds,'seconds_calibration_compute':calibration_seconds,'fitted_cubic':c,'control_scale':scale,'raw_coefficient_0':raw[0] if raw else 0.,'raw_coefficient_1':raw[1] if raw else 0.,'used_coefficient_0':used[0] if used else 0.,'used_coefficient_1':used[1] if used else 0.,'effective_cubic_0':used[0]*(c if full else scale) if used else 0.,'effective_cubic_1':used[1]*(c if full else scale) if used else 0.,'effective_clip_bound':2*abs(c) if full and method.endswith('clip2') else 2*scale if method.endswith('clip2') else '', 'clipped_folds':sum(clipped),'control_pair_variance_sum':proxy_var,'max_centered_identity_error':max_identity_error,'max_mapped_estimator_error':mapped_error,'permutation_sha256':array_hash(perm)}
    return (phi,info,{'A':A,'w':w,'beta':beta,'phi_s':phis}) if details else (phi,info)

def tests():
    common,oldcv=legacy();m=8;z=common.enumerate_masks(m)
    # Equal nonnull weights are a fixed point of endpoint-derived weighting;
    # an arbitrary unequal generator weight vector is not necessarily one.
    w=np.array([.2,.2,.2,.2,.2,0,0,0]);v=(z@w)**3;truth=common.exact_shapley(v.astype(float),m)
    cubic=TableLookup(v);phi,info=estimate(cubic,m,32,831,'endpoint_unit_unclipped','matched_pairs')
    assert np.max(np.abs(phi-truth))<1e-12
    maxparity=0.
    for b in [16,32,64]:
        for method in METHODS:
            for mode in ['matched_pairs','fixed_ceiling']:
                phi,info=estimate(TableLookup(v),m,b,174000,method,mode)
                assert abs(phi.sum()-v[-1]+v[0])<1e-10 and np.max(np.abs(phi[5:]))<1e-12
                if method=='pccv_full_clip2':
                    reference=oldcv(TableLookup(v),m,b,174000)[0];error=float(np.max(np.abs(phi-reference)));maxparity=max(maxparity,error);assert error<1e-12
                if method=='paired_mc':
                    n=b if mode=='fixed_ceiling' else b-4;reference=common.mc_shapley(TableLookup(v),m,n,174000)[0];assert np.max(np.abs(phi-reference))<1e-12
    # Zero endpoint response with an interior-only response must not invent
    # uniform weights. Endpoint-only controls vanish exactly in this case.
    interior=np.all(z[:,:3]==1,axis=1)&np.all(z[:,3:6]==0,axis=1)
    baseline=common.mc_shapley(TableLookup(interior.astype(float)),m,28,917)[0]
    for method in ['endpoint_unit_unclipped','endpoint_unit_clip2','endpoint_scale_clip2']:
        phi,info,detail=estimate(TableLookup(interior.astype(float)),m,32,917,method,'matched_pairs',True)
        assert np.max(np.abs(detail['w']))==0 and np.max(np.abs(phi-baseline))<1e-12
    # A nonzero endpoint-defined control with a prescribed zero/near-zero
    # fitted scale: algebraic covariance cancellation is only nondegenerate.
    rng=np.random.default_rng(181);A=rng.normal(size=(20,m));C=rng.normal(size=(20,m));phis=np.mean(C,0)
    for scale in [1.,-.3,1e-5]:
        a=correction(A,scale*C,scale*phis,None)[0];b=correction(A,C,phis,None)[0];assert np.max(np.abs(a-b))<1e-12
    zero=np.zeros(1<<m)
    for method in METHODS:
        phi,info=estimate(TableLookup(zero),m,16,71,method);assert np.max(np.abs(phi))==0
    savejson(W/'audit/control_unit_tests.json',{'passed':True,'exact_cubic_recovery':True,'original_clipped_pccv_parity_max_error':maxparity,'mc_parity':True,'query_ceiling_invariants':True,'efficiency_and_nulls':True,'zero_endpoint_and_interior_response':True,'nondegenerate_scale_invariance_and_zero_game':True})
    print('PASS control tests, original PCCV parity, exact cubic, nulls, budgets and degenerate endpoints.',flush=True)

if __name__=='__main__':tests()
