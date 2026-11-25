"""Materialize analysis tables only after all reference and comparison runs finish."""
from boot import *
from scipy.stats import spearmanr
metadata=pd.read_csv(REPO/'results/sample_metadata_verified.csv').fillna('').set_index('sample_id')
def subject(s):
    if s in metadata.index and str(metadata.loc[s,'unambiguous_study_subject'])=='1':return metadata.loc[s,'subject_key']
    return 'unverified::'+s

def verified(s):
    return s in metadata.index and str(metadata.loc[s,'unambiguous_study_subject'])=='1'

def verified_interval(delta, samples):
    mask=samples.map(verified)
    units=delta[mask].groupby(samples[mask].map(subject)).mean()
    mean,lo,hi=bootstrap(units.values) if len(units)>=3 else (np.nan,np.nan,np.nan)
    return {'verified_subject_clusters':len(units),'verified_only_difference':mean,'verified_only_ci_low':lo,'verified_only_ci_high':hi}

files=list((OUT/'comparisons').glob('*.csv'))
raw=pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
fail=raw[raw.status!='ok']
write_csv('comparison_failures.csv',fail)
assert len(fail)==0,fail[['case_id','method','exception']].to_string()
assert int((raw.calls>raw.budget_ceiling).sum())==0
write_csv('all_comparisons.csv',raw)
groups=['domain','family','m','budget','method']
case=raw.groupby(groups+['case_id'],dropna=False)[['nl1','mse','calls','unique_calls','seconds']].mean().reset_index()
write_csv('comparison_case_means.csv',case)
summary=case.groupby(groups,dropna=False).agg(n_cases=('case_id','nunique'),median_case_mean_nl1=('nl1','median'),
    mean_nl1=('nl1','mean'),mean_mse=('mse','mean'),median_calls=('calls','median'),median_unique_calls=('unique_calls','median'),median_seconds=('seconds','median')).reset_index()
write_csv('comparison_summary.csv',summary)

paired=[]
for (domain,family,m,budget),g in case.groupby(['domain','family','m','budget']):
    pivot=g.pivot(index='case_id',columns='method',values='nl1')
    meta=raw.set_index('case_id')
    for comparator in [x for x in pivot.columns if x!='pccv']:
        diff=(pivot.pccv-pivot[comparator]).dropna()
        if domain=='real':
            samples=raw[raw.case_id.isin(diff.index)].groupby('case_id').sample_id.first()
            units=diff.groupby(samples.map(subject)).mean()
            sensitivity=verified_interval(diff,samples)
        else:units=diff;sensitivity={}
        mean,lo,hi=bootstrap(units.values)
        paired.append({'domain':domain,'family':family,'m':m,'budget':budget,'comparator':comparator,'n_cases':len(diff),
                       'n_subject_or_game_clusters':len(units),'mean_paired_nl1_difference':mean,'ci_low':lo,'ci_high':hi,
                       'fraction_cases_pccv_better':float((diff<0).mean()),**sensitivity})
write_csv('pccv_paired_comparisons.csv',paired)

# Every exact game, including those not sent through the expensive tree estimators.
exact_rows=[];direct=[]
existing_direct = pd.read_csv(OUT/'exact_direct_20_repetitions.csv') if (OUT/'exact_direct_20_repetitions.csv').exists() else pd.DataFrame()
existing_direct_cases = set(existing_direct.case_id) if len(existing_direct) else set()
selection=json.loads((OUT/'case_selection.json').read_text())
sp,sa,pa,A,F,Z=dataset()
for file in sorted((OUT/'exact').glob('*.npz')):
    d=np.load(file);m=int(file.stem.split('_')[0][1:]);v=d['values'];truth=d['exact'];den=max(np.abs(truth).sum(),1e-12)
    g=sa.index(str(d['sample_id']));k=pa.index(str(d['pathway_id']))
    selected=np.array([sp.index(str(s)) for s in d['species']])
    weights=A[selected,g]*F[selected,k]
    allocation=(v[-1]-v[0])*weights/weights.sum()
    exact_rows.append({'case_id':file.stem,'m':m,'sample_id':str(d['sample_id']),'pathway_id':str(d['pathway_id']),
                       'family':str(d['pathway_kind']),'target_abs_mass':np.abs(truth).sum(),
                       'joint_response':v[-1],'efficiency_error':abs(truth.sum()-v[-1]+v[0]),'coalitions':2**m,
                       'allocation_nl1':np.abs(allocation-truth).sum()/den})
    lookup=lambda z:v[(np.asarray(z,int)*(1<<np.arange(m))).sum(1)]
    for budget in (([16,32] if m==8 else [16,32,64]) if file.stem not in existing_direct_cases else []):
        for rep in range(20):
            seed=621000+rep
            for method,fn in [('mc',mc_shapley),('pccv',cv_shapley)]:
                phi=fn(lookup,m,budget,seed)[0]
                direct.append({'case_id':file.stem,'sample_id':str(d['sample_id']),'family':str(d['pathway_kind']),
                               'm':m,'budget':budget,'rep':rep,'method':method,'nl1':np.abs(phi-truth).sum()/den,
                               'mse':np.square(phi-truth).mean(),'exhaustive_queries':2**m})
write_csv('exact_case_manifest.csv',exact_rows)
direct=pd.concat([existing_direct,pd.DataFrame(direct)],ignore_index=True)
write_csv('exact_direct_20_repetitions.csv',direct)
dm=direct.groupby(['case_id','sample_id','family','m','budget','method'])[['nl1','mse']].mean().reset_index()
direct_summary=[]
for (m,budget),gg in dm.groupby(['m','budget']):
    for family in ['ALL']+list(gg.family.unique()):
        g=gg if family=='ALL' else gg[gg.family==family]
        pivot=g.pivot(index=['case_id','sample_id'],columns='method',values='nl1')
        delta=pivot.pccv-pivot.mc
        units=delta.groupby([subject(x[1]) for x in delta.index]).mean()
        sample_series=pd.Series([x[1] for x in delta.index],index=delta.index)
        sensitivity=verified_interval(delta,sample_series)
        mean,lo,hi=bootstrap(units)
        direct_summary.append({'m':m,'budget':budget,'family':family,'n_cases':len(delta),'n_subject_or_case_clusters':len(units),
                               'median_case_mean_mc':pivot.mc.median(),'median_case_mean_pccv':pivot.pccv.median(),
                               'mean_paired_difference':mean,'ci_low':lo,'ci_high':hi,'pccv_win_fraction':(delta<0).mean(),
                               'exact_affordable':2**m<=budget*(m+1),**sensitivity})
write_csv('exact_direct_clustered_summary.csv',direct_summary)

# Independent reference agreement and sensitivity of full-game conclusions to reference choice.
fr=[];fd=[]
for file in sorted((OUT/'full').glob('*.npz')):
    d=np.load(file);refs=d['references'];a=refs[:2].mean(0);b=refs[2:].mean(0);grand=refs.mean(0);den=max(np.abs(grand).sum(),1e-12)
    fr.append({'case_id':file.stem,'sample_id':str(d['sample_id']),'family':str(d['pathway_kind']),'n_carriers':len(grand),
               'independent_1024_vs_1024_nl1':np.abs(a-b).sum()/den,'independent_1024_rank_rho':spearmanr(a,b).statistic,
               'first_512_pair_disagreement':np.abs(refs[0]-refs[1]).sum()/den})
    for name,phi,queries,seconds in zip(d['estimate_names'],d['estimates'],d['queries'],d['seconds']):
        method,bs,rs=str(name).split('_')
        fd.append({'case_id':file.stem,'sample_id':str(d['sample_id']),'family':str(d['pathway_kind']),'m':len(grand),
                   'method':method,'budget':int(bs[1:]),'rep':int(rs[1:]),'nl1_vs_2048_reference':np.abs(phi-grand).sum()/den,
                   'nl1_vs_refA':np.abs(phi-a).sum()/max(np.abs(a).sum(),1e-12),
                   'nl1_vs_refB':np.abs(phi-b).sum()/max(np.abs(b).sum(),1e-12),'calls':queries,'seconds':seconds})
write_csv('full_reference_convergence.csv',fr);write_csv('full_estimator_errors.csv',fd)
fd=pd.DataFrame(fd)
full_summary=[]
for reference in ['nl1_vs_2048_reference','nl1_vs_refA','nl1_vs_refB']:
    means=fd.groupby(['case_id','sample_id','family','budget','method'])[reference].mean().unstack('method').reset_index()
    for budget,gb in means.groupby('budget'):
        for family in ['ALL']+list(gb.family.unique()):
            g=gb if family=='ALL' else gb[gb.family==family]
            diff=g.assign(delta=g.pccv-g.mc).groupby(g.sample_id.map(subject)).delta.mean()
            sensitivity=verified_interval(g.pccv-g.mc,g.sample_id)
            mean,lo,hi=bootstrap(diff.values)
            full_summary.append({'reference':reference,'budget':budget,'family':family,'n_cases':len(g),
                                 'n_clusters':len(diff),'median_case_mean_mc':g.mc.median(),'median_case_mean_pccv':g.pccv.median(),
                                 'mean_paired_difference':mean,'ci_low':lo,'ci_high':hi,**sensitivity})
write_csv('full_clustered_summary.csv',full_summary)

recent_rows=fd[(fd.budget==32)&(fd.rep<3)].to_dict('records')
for path in sorted((OUT/'full_recent').glob('*.npz')):
    d=np.load(path);refs=np.load(OUT/'full'/path.name)['references'];ref=refs.mean(0)
    refA=refs[:2].mean(0);refB=refs[2:].mean(0)
    den=max(np.abs(ref).sum(),1e-12)
    for name,phi,calls,unique,seconds in zip(d['names'],d['estimates'],d['calls'],d['unique_calls'],d['seconds']):
        method,rep=str(name).rsplit('_r',1)
        recent_rows.append({'case_id':path.stem,'sample_id':str(d['sample_id']),'family':str(d['pathway_kind']),
                            'method':method,'budget':32,'rep':int(rep),'nl1_vs_2048_reference':np.abs(phi-ref).sum()/den,
                            'nl1_vs_refA':np.abs(phi-refA).sum()/max(np.abs(refA).sum(),1e-12),
                            'nl1_vs_refB':np.abs(phi-refB).sum()/max(np.abs(refB).sum(),1e-12),
                            'calls':calls,'unique_calls':unique,'seconds':seconds})
recent=pd.DataFrame(recent_rows)
write_csv('full_recent_errors.csv',recent)
recent_case=recent.groupby(['case_id','sample_id','family','method'])[['nl1_vs_2048_reference','calls','seconds']].mean().reset_index()
write_csv('full_recent_case_means.csv',recent_case)
write_csv('full_recent_summary.csv',recent_case.groupby('method').agg(n_cases=('case_id','nunique'),
           median_case_mean_nl1=('nl1_vs_2048_reference','median'),mean_nl1=('nl1_vs_2048_reference','mean'),
           median_calls=('calls','median'),median_seconds_under_concurrent_load=('seconds','median')).reset_index())
full_recent_paired=[]
for reference in ['nl1_vs_2048_reference','nl1_vs_refA','nl1_vs_refB']:
    per_case=recent.groupby(['case_id','sample_id','family','method'])[reference].mean().unstack('method').reset_index()
    for family in ['ALL']+list(per_case.family.unique()):
        g=per_case if family=='ALL' else per_case[per_case.family==family]
        for method in ['mc','leverage','oddshap','regmsr_tree','regmsr_linear']:
            delta=g.pccv-g[method]
            units=delta.groupby(g.sample_id.map(subject)).mean()
            mean,lo,hi=bootstrap(units)
            full_recent_paired.append({'reference':reference,'family':family,'comparator':method,
                                      'n_cases':len(g),'mean_difference':mean,'ci_low':lo,'ci_high':hi,
                                      **verified_interval(delta,g.sample_id)})
write_csv('full_recent_paired.csv',full_recent_paired)

# Fresh ablations supersede the old no-mask variant with an incorrect endpoint index.
ab=pd.read_csv(OUT/'ablation_fresh.csv')
ag=ab.groupby(['family','game_seed','budget','variant'])[['nl1','queries','alignment']].mean().reset_index()
write_csv('ablation_case_means.csv',ag)
write_csv('ablation_summary.csv',ag.groupby(['family','budget','variant']).agg(median_case_mean_error=('nl1','median'),
    median_queries=('queries','median'),median_alignment=('alignment','median')).reset_index())

# Holdout prediction differences: paired by subject, with equal subject weight.
holdout=[]
for rank in [1,2]:
    design=json.loads((OUT/f'holdout_{rank}_design.json').read_text());study=design['heldout_study'];folder=OUT/'holdouts'/study
    a=pd.read_csv(folder/'annotation_test.csv');b=pd.read_csv(folder/'identity_random_test.csv');prior=pd.read_csv(folder/'prior_test.csv')
    paired=a[['sample_id','bc']].merge(b[['sample_id','bc']],on='sample_id',suffixes=('_annotation','_identity'))
    delta=paired.assign(delta=paired.bc_identity-paired.bc_annotation).groupby(paired.sample_id.map(subject)).delta.mean()
    mean,lo,hi=bootstrap(delta.values)
    holdout.append({'study':study,'n_test':len(a),'n_subjects':len(delta),'annotation_bc':a.bc.mean(),'identity_bc':b.bc.mean(),
                    'prior_bc':prior.bc.mean(),'identity_minus_annotation':mean,'ci_low':lo,'ci_high':hi})
write_csv('holdout_prediction_summary.csv',holdout)
print('DONE summaries',flush=True)
