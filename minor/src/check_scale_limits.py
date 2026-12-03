"""Prescribed zero/near-zero cubic scale diagnostic, not parameter tuning."""
from core import *
from control_estimators import pair_vectors,correction
def run():
    m=8;w=np.arange(1,m+1,dtype=float);w/=w.sum();rng=np.random.default_rng(7319);a=rng.normal(0,.1,m);b=.2
    perm,mask=schedules(m,32,7319);t=mask@w;C=pair_vectors(t**3,perm);phi3=w+.5*w*np.sum(w*w)-.5*w*w
    target=np.log1p(mask@np.arange(1,m+1)/m)**2+.3*mask[:,0]*mask[:,1]*mask[:,2];A=pair_vectors(target,perm)
    unit=correction(A,C,phi3,None)[0];rows=[]
    for c in [0.,1e-16,1e-12,1e-8,1.,-1.]:
        proxy=mask@a+b*t*t+c*t*t*t;B=pair_vectors(proxy,perm);phi=a+b*w+c*phi3
        full_raw,raw,used,_=correction(A,B,phi,None);full_clip,*_=correction(A,B,phi,2.)
        mapped,*_=correction(A,C,phi3,2*abs(c))
        rows.append({'prescribed_cubic_scale':c,'max_centered_identity_abs_error':float(np.max(np.abs((B-phi)-c*(C-phi3)))),'max_raw_no_clip_vs_unit_difference':float(np.max(np.abs(full_raw-unit))),'max_clipped_vs_mapped_difference':float(np.max(np.abs(full_clip-mapped))),'max_raw_fitted_coefficient':max(abs(x) for x in raw),'fold_variance_sum':float(np.square(B-B.mean(0)).sum()),'source_denominator_stabilizer':1e-30})
    assert max(x['max_clipped_vs_mapped_difference'] for x in rows)<1e-12
    assert max(x['max_raw_no_clip_vs_unit_difference'] for x in rows if abs(x['prescribed_cubic_scale'])==1)<1e-12
    writecsv(W/'results/zero_nearzero_scale_diagnostic.csv',rows)
    savejson(W/'audit/scale_limit_check.json',{'passed':True,'scales':[0.,1e-16,1e-12,1e-8,1.,-1.],'purpose':'Demonstrate that floating-point cancellation and the fixed 1e-30 variance stabilizer limit literal scale invariance at zero/near-zero scales. No thresholds or algorithms are tuned from these rows.','clipped_mapping_abs_difference_max':max(x['max_clipped_vs_mapped_difference'] for x in rows),'nondegenerate_unit_scale_parity_verified':True})
    print('PASS scale boundary checks; zero/near-zero limitations explicitly recorded.',flush=True)
if __name__=='__main__':run()
