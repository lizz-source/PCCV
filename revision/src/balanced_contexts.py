"""Match one community-pathway context across small and complete games."""
from boot import *
metadata=pd.read_csv(REPO/'results/sample_metadata_verified.csv').fillna('').set_index('sample_id')
direct=pd.read_csv(OUT/'exact_direct_20_repetitions.csv')
full=pd.read_csv(OUT/'full_estimator_errors.csv')
rows=[]
for path in sorted((OUT/'full').glob('*.npz')):
    data=np.load(path);sample=str(data['sample_id']);family=str(data['pathway_kind'])
    known=str(metadata.loc[sample,'unambiguous_study_subject'])=='1'
    for m in [8,12,14]:
        key=f'm{m}_{path.stem}'
        g=direct[(direct.case_id==key)&(direct.budget==32)]
        assert g.method.nunique()==2,key
        means=g.groupby('method').nl1.mean()
        rows.append({'sample_id':sample,'pathway_id':str(data['pathway_id']),'family':family,'m':str(m),
                     'verified_subject':known,'mc':means.mc,'pccv':means.pccv,'reference':'exact conditional game'})
    g=full[(full.case_id==path.stem)&(full.budget==32)]
    means=g.groupby('method').nl1_vs_2048_reference.mean()
    rows.append({'sample_id':sample,'pathway_id':str(data['pathway_id']),'family':family,'m':'full',
                 'verified_subject':known,'mc':means.mc,'pccv':means.pccv,'reference':'2048 permutation reference'})
frame=pd.DataFrame(rows);write_csv('matched_context_error_rows.csv',frame)
summary=[]
for m,g in frame.groupby('m'):
    for scope,gg in [('all18',g),('verified15',g[g.verified_subject])]:
        mean,lo,hi=bootstrap((gg.pccv-gg.mc).values)
        summary.append({'m':m,'scope':scope,'n_contexts':len(gg),'mc_mean':gg.mc.mean(),'pccv_mean':gg.pccv.mean(),
                        'mean_paired_difference':mean,'ci_low':lo,'ci_high':hi})
write_csv('matched_context_summary.csv',summary)
print('DONE matched context sensitivity',flush=True)
