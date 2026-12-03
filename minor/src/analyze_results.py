"""Case/subject-level analyses of the frozen minor-revision experiments."""
from core import *
import pandas as pd
from scipy.stats import spearmanr
from itertools import combinations
BASE_SEED=20261129
def boot(values,key):
    a=np.asarray(values,dtype=float);a=a[np.isfinite(a)];assert len(a)
    rng=np.random.default_rng((BASE_SEED+int(hashlib.sha256(str(key).encode()).hexdigest()[:8],16))%(2**32))
    b=a[rng.integers(len(a),size=(10000,len(a)))].mean(1)
    return float(a.mean()),float(np.quantile(b,.025)),float(np.quantile(b,.975))
def metadata():
    return {r['sample_id']:r for r in readcsv(F/'base/results/sample_metadata_verified.csv')}
def control():
    raw=pd.read_csv(W/'results/control_comparison_runs.csv',keep_default_na=False)
    number=['nl1','efficiency_error','seconds_fit','clipped_folds','query_rows','max_centered_identity_error','max_mapped_estimator_error','seconds_total','seconds_query_wrapper','seconds_nonquery']
    for c in number:raw[c]=pd.to_numeric(raw[c])
    keys=['case_id','domain','family','sample_id','subject_key','method','mode','budget']
    case=raw.groupby(keys,dropna=False)[number].mean().reset_index();case.to_csv(W/'results/control_case_means.csv',index=False,encoding='utf-8-sig')
    summaries=[]
    for (domain,mode,budget,method),g0 in case.groupby(['domain','mode','budget','method']):
        families=g0.family.unique() if domain=='controlled' else ['ALL']
        for family in families:
            g=g0[g0.family==family] if domain=='controlled' else g0
            summaries.append({'domain':domain,'family':family,'mode':mode,'budget':budget,'method':method,'n_cases':len(g),'median_case_mean_nl1':float(g.nl1.median()),'mean_case_nl1':float(g.nl1.mean()),'query_rows':int(g.query_rows.iloc[0]),'mean_clipped_fold_fraction':float(g.clipped_folds.mean()/2)})
    pd.DataFrame(summaries).to_csv(W/'results/control_accuracy_summary.csv',index=False,encoding='utf-8-sig')
    effects=[]
    for (domain,mode,budget),g0 in case.groupby(['domain','mode','budget']):
        families=g0.family.unique() if domain=='controlled' else ['ALL']
        for family in families:
            g=g0[g0.family==family] if domain=='controlled' else g0
            pivot=g.pivot(index='case_id',columns='method',values='nl1');identity=g.groupby('case_id').subject_key.first()
            contrasts=[(m,'pccv_full_clip2') for m in ['pccv_full_unclipped','endpoint_unit_unclipped','endpoint_unit_clip2','endpoint_scale_clip2','paired_mc']]
            contrasts += [('endpoint_unit_clip2','endpoint_unit_unclipped'),('endpoint_scale_clip2','endpoint_unit_unclipped'),('pccv_full_unclipped','endpoint_unit_unclipped')]
            contrasts += [('endpoint_unit_unclipped','paired_mc'),('endpoint_scale_clip2','paired_mc')]
            for method,comparator in contrasts:
                delta=pivot[method]-pivot[comparator]
                if domain=='real':units=delta[identity!=''].groupby(identity[identity!='']).mean();unit='verified_subject'
                else:units=delta;unit='mechanism_seed'
                mean,lo,hi=boot(units,(domain,mode,int(budget),family,method,comparator))
                effects.append({'domain':domain,'family':family,'mode':mode,'budget':budget,'method':method,'comparator':comparator,'n_cases':len(pivot),'n_units':len(units),'unit':unit,'mean_paired_difference':mean,'ci_low':lo,'ci_high':hi,'fraction_cases_lower_error':float((delta<-1e-10).mean()),'fraction_cases_numerically_equal_nl1':float((np.abs(delta)<=1e-10).mean())})
    pd.DataFrame(effects).to_csv(W/'results/control_paired_effects.csv',index=False,encoding='utf-8-sig')
    # Reproduce archived 5-repeat m12 MC/PCCV outcomes rather than assuming
    # that the freshly instrumented implementation is the same benchmark.
    old=pd.read_csv(F/'revision/out/all_comparisons.csv');new=raw[(raw['mode']=='fixed_ceiling')&raw.method.isin(['paired_mc','pccv_full_clip2'])].copy()
    new['old_method']=new.method.map({'paired_mc':'mc','pccv_full_clip2':'pccv'})
    new['old_case']=new.apply(lambda r:'controlled_'+r.case_id.removeprefix('larger_').replace('_seed','_') if r.domain=='controlled' else 'real_'+r.case_id,axis=1)
    merged=new.merge(old[['case_id','method','budget','rep','nl1']],left_on=['old_case','old_method','budget','rep'],right_on=['case_id','method','budget','rep'],suffixes=('_new','_old'),validate='one_to_one')
    assert len(merged)==1710
    err=float(np.max(np.abs(merged.nl1_new-merged.nl1_old)));assert err<1e-9,err
    vector=[]
    for p in sorted((W/'results/control_vectors').glob('*.npz')):
        d=np.load(p);lookup={str(k):v for k,v in zip(d['labels'],d['estimates'])}
        budgets=[16,32,64] if str(d['domain'])=='controlled' else [32]
        for b in budgets:
            for rep in range(5):
                a=lookup[f'matched_pairs|{b}|{rep}|pccv_full_unclipped'];c=lookup[f'matched_pairs|{b}|{rep}|endpoint_unit_unclipped']
                vector.append({'case_id':p.stem,'domain':str(d['domain']),'family':str(d['family']),'budget':b,'rep':rep,'max_unclipped_component_difference':float(np.max(np.abs(a-c)))})
    writecsv(W/'results/unclipped_vector_equivalence.csv',vector)
    info={'archived_baseline_rows_reproduced':len(merged),'max_archived_nl1_difference':err,'unclipped_vector_comparisons':len(vector),'max_unclipped_component_difference':max(x['max_unclipped_component_difference'] for x in vector),'max_centered_identity_error':float(raw.max_centered_identity_error.max()),'max_mapped_estimator_error':float(raw.max_mapped_estimator_error.max()),'max_efficiency_error':float(raw.efficiency_error.max()),'real_verified_subject_units':int(case[(case.domain=='real')&(case.subject_key!='')].subject_key.nunique()),'not_neural_timing':True}
    savejson(W/'audit/control_analysis.json',info);print('CONTROL',json.dumps(info),flush=True)

def top_set(phi,k,species):return set(np.lexsort((species,-phi))[:min(k,len(phi))])
def metrics(a,b,k,species):
    aa=top_set(a,k,species);bb=top_set(b,k,species)
    return float(spearmanr(a,b).statistic),len(aa&bb)/len(aa|bb)
def stability():
    met=metadata();rows=[];source=[]
    for p in sorted((W/'results/common_schedule').glob('*.npz')):
        d=np.load(p);values=d['estimates'];species=d['species'];sample=str(d['sample_id']);meta=met[sample]
        subject=meta.get('subject_key','') if meta.get('unambiguous_study_subject')=='1' else ''
        base={'case_id':p.stem,'sample_id':sample,'pathway_id':str(d['pathway_id']),'pathway_kind':str(d['pathway_kind']),'subject_key':subject,'m':len(species)}
        for j,method in enumerate(d['methods']):
            for k in [5,10,20]:
                for a,b in combinations(range(3),2):
                    for rep in range(2):
                        rho,jac=metrics(values[a,rep*2+j],values[b,rep*2+j],k,species)
                        rows.append({**base,'method':str(method),'k':k,'kind':'cross_model_common_schedule','seed_a':int(d['model_seeds'][a]),'seed_b':int(d['model_seeds'][b]),'sampling_rep':rep,'spearman':rho,'jaccard':jac})
                for a in range(3):
                    rho,jac=metrics(values[a,j],values[a,2+j],k,species)
                    rows.append({**base,'method':str(method),'k':k,'kind':'within_model_independent_sampling','seed_a':int(d['model_seeds'][a]),'seed_b':int(d['model_seeds'][a]),'sampling_rep':-1,'spearman':rho,'jaccard':jac})
    frame=pd.DataFrame(rows);frame.to_csv(W/'results/stability_case_metrics.csv',index=False,encoding='utf-8-sig');summaries=[]
    # Average the two matched-sampling replicates within a case and model pair.
    pair=frame.groupby(['case_id','sample_id','subject_key','method','k','kind','seed_a','seed_b'])[['spearman','jaccard']].mean().reset_index()
    pair.to_csv(W/'results/stability_case_pair_means.csv',index=False,encoding='utf-8-sig')
    for (method,k,kind,a,b),g in pair.groupby(['method','k','kind','seed_a','seed_b']):
        summaries.append({'method':method,'k':k,'kind':kind,'seed_a':a,'seed_b':b,'cases':len(g),'median_spearman':float(g.spearman.median()),'median_jaccard':float(g.jaccard.median()),'mean_spearman':float(g.spearman.mean()),'mean_jaccard':float(g.jaccard.mean())})
    writecsv(W/'results/stability_seed_pair_summary.csv',summaries)
    # For a compact cross/within contrast first reduce each context to one value.
    compact=pair.groupby(['case_id','sample_id','subject_key','method','k','kind'])[['spearman','jaccard']].mean().reset_index();compact.to_csv(W/'results/stability_context_means.csv',index=False,encoding='utf-8-sig')
    table=[];effects=[]
    for (method,k,kind),g in compact.groupby(['method','k','kind']):
        table.append({'method':method,'k':k,'kind':kind,'n_contexts':len(g),'median_context_spearman':float(g.spearman.median()),'median_context_jaccard':float(g.jaccard.median()),'mean_context_spearman':float(g.spearman.mean()),'mean_context_jaccard':float(g.jaccard.mean())})
    for (method,k),g in compact.groupby(['method','k']):
        g=g[g.subject_key!='']
        for metric in ['spearman','jaccard']:
            pivot=g.pivot(index='subject_key',columns='kind',values=metric);delta=pivot.cross_model_common_schedule-pivot.within_model_independent_sampling
            mean,lo,hi=boot(delta,('stability',method,int(k),metric))
            effects.append({'method':method,'k':k,'metric':metric,'contrast':'cross_model_minus_within_model','verified_subjects':len(delta),'mean_paired_difference':mean,'ci_low':lo,'ci_high':hi})
    writecsv(W/'results/stability_compact_summary.csv',table);writecsv(W/'results/stability_cross_within_effects.csv',effects)
    assert len(frame)==972 and len(pair)==648
    savejson(W/'audit/stability_analysis.json',{'runs':216,'case_metric_rows':len(frame),'case_pair_means':len(pair),'contexts':18,'models':3,'shared_sampling_repetitions':2,'verified_subjects':15,'topk':'Signed scores descending; exact ties broken by species ID lexical order.','sampling_repetitions_not_independent_contexts':True,'old108_case_mixed_schedule_not_pooled_with_new18':True})
    print('STABILITY complete',flush=True)

def references():
    original=pd.read_csv(F/'revision/out/full_clustered_summary.csv');raw=pd.read_csv(F/'revision/out/full_estimator_errors.csv');met=metadata()
    table=original[original.family=='ALL'].copy();checks=[];directions=[]
    for (b,reference),group in table.groupby(['budget','reference']):
        means=raw[raw.budget==b].groupby(['case_id','sample_id','method'])[reference].mean().unstack('method').reset_index()
        means['subject']=means.sample_id.map(lambda s:met[s]['subject_key'] if met[s]['unambiguous_study_subject']=='1' else '')
        delta=means.pccv-means.mc;units=delta[means.subject!=''].groupby(means.loc[means.subject!='','subject']).mean()
        expected=float(group.iloc[0].verified_only_difference);error=abs(float(units.mean())-expected);assert error<1e-14
        checks.append({'budget':b,'reference':reference,'verified_subjects':len(units),'recomputed_difference':float(units.mean()),'archived_difference':expected,'absolute_difference':error})
    for (b,case),g in raw.groupby(['budget','case_id']):
        item={'budget':b,'case_id':case};signs=[]
        for reference in ['nl1_vs_2048_reference','nl1_vs_refA','nl1_vs_refB']:
            means=g.groupby('method')[reference].mean();difference=float(means.pccv-means.mc);item[reference]=difference;signs.append(difference>0)
        item['reference_dependent_direction_flip']=len(set(signs))>1;directions.append(item)
    table.to_csv(W/'results/reference_half_sensitivity.csv',index=False,encoding='utf-8-sig');writecsv(W/'results/reference_half_point_verification.csv',checks);writecsv(W/'results/reference_half_case_directions.csv',directions)
    savejson(W/'audit/reference_half_analysis.json',{'point_estimates_independently_verified':True,'intervals':'Preserved archived verified-subject 10000-percentile-bootstrap intervals; not recalculated with a different seed.','largest_point_difference':max(x['absolute_difference'] for x in checks),'budgets':[16,32,64]})

def timing():
    raw=pd.read_csv(W/'results/neural_timing_runs.csv');out=[];all_rows=[]
    fields=['query_rows','seconds_total','seconds_query_wrapper','seconds_nonquery','seconds_fit','seconds_calibration_compute']
    for (mode,method),g in raw.groupby(['mode','method']):
        d={'mode':mode,'method':method,'repetitions':len(g)}
        for field in fields:
            d[field+'_median']=float(g[field].median());d[field+'_q25']=float(g[field].quantile(.25));d[field+'_q75']=float(g[field].quantile(.75))
        d['nonquery_fraction_median']=float((g.seconds_nonquery/g.seconds_total).median());d['fit_fraction_median']=float((g.seconds_fit/g.seconds_total).median());out.append(d)
    writecsv(W/'results/neural_timing_summary.csv',out)
    all_rows.extend([{'series':'initial_serial',**r} for r in out])
    path=W/'results/neural_timing_counterbalanced_runs.csv'
    if path.exists():
        sensitivity=pd.read_csv(path);rows=[]
        for (mode,method),g in sensitivity.groupby(['mode','method']):
            d={'mode':mode,'method':method,'repetitions':len(g)}
            for field in fields:
                d[field+'_median']=float(g[field].median());d[field+'_q25']=float(g[field].quantile(.25));d[field+'_q75']=float(g[field].quantile(.75))
            d['nonquery_fraction_median']=float((g.seconds_nonquery/g.seconds_total).median());d['fit_fraction_median']=float((g.seconds_fit/g.seconds_total).median());rows.append(d)
        writecsv(W/'results/neural_timing_counterbalanced_summary.csv',rows)
        all_rows.extend([{'series':'counterbalanced_sensitivity',**r} for r in rows])
    writecsv(W/'results/neural_timing_all_series_summary.csv',all_rows)
    savejson(W/'audit/timing_interpretation.json',{'instrumented_equivalent_implementation':True,'original_pccv_point_parity_verified':True,'diagnostic_standard_error_computation_omitted_uniformly_from_instrumented_methods':True,'query_wrapper_time_includes':'Neural forward, tensor/input construction, distance and returned-array conversion.','nonquery_time_includes':'Mask generation, endpoint processing, least-squares fitting where used, proxy evaluation and cross-fit correction; not pure fit time.','published_serial_timing_table_unchanged':True,'current_timing_case_only':'HD-23 / ko04141, 85 carriers; not multi-case runtime generalization.'})

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--part',choices=['all','timing','control'],default='all');args=parser.parse_args()
    if args.part=='control':control();raise SystemExit
    if args.part=='all':control();stability();references()
    timing()
    savejson(W/'protocol/analysis_conventions.json',{'base_bootstrap_seed':BASE_SEED,'contrast_specific_seeds':'base + first 8 hex digits of SHA256(contrast key), modulo 2**32','bootstrap_draws':10000,'intervals':'Pointwise percentile intervals for declared sensitivity contrasts, not simultaneous guarantees.','numerical_equality':'For per-case normalized error fractions, differences <=1e-10 reported as numerical ties; raw values retained.','no_test_tuning':True})
    print('DONE analyses',flush=True)
