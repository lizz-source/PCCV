"""Use one budget-32 estimate per model, rather than averaging only seed 11."""
from boot import *
from scipy.stats import spearmanr
from itertools import combinations
plan=json.loads((REPO/'results/real_case_plan.json').read_text())
rows=[]
for si,sample in enumerate(plan['test_sample_ids']):
    for ki,path in enumerate(plan['pathways']):
        case=f's{si:02}_p{ki:02}'
        data=np.load(REPO/'results/real_cases'/f'{case}.npz')
        for method,key in [('antithetic_mc','mc1'),('probe_cubic_cv','cv1')]:
            for species,value in zip(data['species_ids'],data[key]):
                rows.append({'training_seed':11,'case_id':case,'method':method,'species_id':str(species),'attribution':value})
later=pd.read_csv(PREV/'a8b_full_attribution_seed33.csv')
later=later[later.method.isin(['antithetic_mc','probe_cubic_cv'])]
later=later.drop_duplicates(['training_seed','case_id','method','species_id'])
all_values=pd.concat([pd.DataFrame(rows),later[['training_seed','case_id','method','species_id','attribution']]],ignore_index=True)
results=[]
for (case,method),g in all_values.groupby(['case_id','method']):
    pivot=g.pivot(index='species_id',columns='training_seed',values='attribution')
    assert pivot.notna().all().all()
    for a,b in combinations([11,22,33],2):
        for k in [5,10,20]:
            aa=set(pivot[a].nlargest(k).index);bb=set(pivot[b].nlargest(k).index)
            results.append({'case_id':case,'method':method,'seed_a':a,'seed_b':b,'k':k,
                            'spearman':spearmanr(pivot[a],pivot[b]).statistic,'jaccard':len(aa&bb)/len(aa|bb)})
write_csv('cross_model_matched_rows.csv',results)
result=pd.DataFrame(results)
summary=result.groupby(['method','seed_a','seed_b','k']).agg(n_cases=('case_id','nunique'),
    median_jaccard=('jaccard','median'),mean_jaccard=('jaccard','mean'),median_spearman=('spearman','median')).reset_index()
write_csv('cross_model_stability_matched.csv',summary)
print('DONE matched-budget stability',flush=True)
