"""Audit reusable evidence and compute correctly clustered descriptive uncertainty."""
from boot import *
from scipy.stats import spearmanr, t
import copy

metadata=pd.read_csv(REPO/'results/sample_metadata_verified.csv').fillna('').set_index('sample_id')
def cluster(s):
    if s in metadata.index and str(metadata.loc[s,'unambiguous_study_subject'])=='1':
        return metadata.loc[s,'subject_key']
    return 'unverified::'+s

# Prediction controls: all seeds displayed, subject intervals conditional on trained models.
representations={
    'annotation':(REPO/'results','annotation'),
    'row_permutation_1729':(REPO/'results','fixed_shuffled_annotation'),
    'row_permutation_2027':(PREV/'models','row_permuted_b'),
    'identity_random':(PREV/'models','species_identity_random'),
    'global_column_permutation':(PREV/'models','coord_permuted_annotation')}
rows=[];predictions={}
for label,(folder,prefix) in representations.items():
    for seed in [11,22,33]:
        path=folder/f'{prefix}_seed{seed}_test.csv'
        df=pd.read_csv(path)
        predictions[(label,seed)]=df
        rows.append({'representation':label,'training_seed':seed,'n_samples':len(df),'mean_bc':df.bc.mean()})
write_csv('representation_seed_results.csv',rows)
paired=[]
for label in representations:
    if label=='annotation':continue
    seed_diffs=[];all_samples=[]
    for seed in [11,22,33]:
        df=predictions[(label,seed)].merge(predictions[('annotation',seed)],on='sample_id',suffixes=('_control','_annotation'))
        df['difference']=df.bc_control-df.bc_annotation
        seed_diffs.append(df.difference.mean());all_samples.append(df[['sample_id','difference']])
        subject=df.assign(subject=df.sample_id.map(cluster)).groupby('subject').difference.mean()
        mean,lo,hi=bootstrap(subject.values)
        paired.append({'representation':label,'training_seed':str(seed),'n_clusters':len(subject),'mean_sample_difference':df.difference.mean(),
                       'mean_cluster_difference':mean,'cluster_ci_low':lo,'cluster_ci_high':hi})
    df=pd.concat(all_samples).groupby('sample_id').difference.mean().reset_index()
    subject=df.assign(subject=df.sample_id.map(cluster)).groupby('subject').difference.mean()
    mean,lo,hi=bootstrap(subject.values)
    sd=float(np.std(seed_diffs,ddof=1));h=float(t.ppf(.975,2)*sd/np.sqrt(3))
    paired.append({'representation':label,'training_seed':'mean_of_3','n_clusters':len(subject),'mean_sample_difference':np.mean(seed_diffs),
                   'mean_cluster_difference':mean,'cluster_ci_low':lo,'cluster_ci_high':hi,
                   'seed_mean_difference':np.mean(seed_diffs),'seed_t_ci_low':np.mean(seed_diffs)-h,'seed_t_ci_high':np.mean(seed_diffs)+h})
write_csv('representation_paired.csv',paired)

# Demonstrate exact absorption of a common pathway-column relabeling by the first layer.
sp,sa,pa,A,F,Z=dataset();net=model();permutation=np.random.default_rng(20261121).permutation(463)
permuted=copy.deepcopy(net)
with torch.no_grad():permuted.input_projection.weight.copy_(net.input_projection.weight[:,permutation])
checks=[]
plan=json.loads((REPO/'results/real_case_plan.json').read_text())
with torch.inference_mode():
    for s in plan['test_sample_ids']:
        ids,x,c=compressed_input(sa.index(s),A,Z)
        p=net(x[None],c).numpy();q=permuted(x[:,permutation][None],c).numpy()
        checks.append({'sample_id':s,'max_probability_difference':float(np.max(np.abs(p-q)))})
write_csv('column_permutation_symmetry.csv',checks)

# Only the full-variant diagnostic below is reused. Component ablations are
# rerun in ablation.py because the legacy no-mask branch used a wrong index.
raw=pd.read_csv(PREV/'a2_ablation_raw.csv')

# Diagnostic correlation aggregated per mechanism game, not hundreds of sampling runs.
diag=raw[raw.variant=='full'].copy()
base=raw[raw.variant=='mc'][['family','seed','budget','replicate','normalized_l1_error']]
diag=diag.merge(base,on=['family','seed','budget','replicate'],suffixes=('_pccv','_mc'))
diag['gain']=1-diag.normalized_l1_error_pccv/diag.normalized_l1_error_mc.clip(lower=1e-12)
dg=diag.groupby(['family','seed','budget'])[['corr_ab','gain']].mean().reset_index()
write_csv('diagnostic_per_game.csv',dg)
write_csv('diagnostic_association_game_units.csv',[{'budget':b,'independent_games':len(g),'spearman':spearmanr(g.corr_ab,g.gain).statistic,
         'interpretation':'exploratory association; no validated adaptive threshold'} for b,g in dg.groupby('budget')])

# Alternative baselines retain their actual meaning. Negative scores are not null players.
baseline=pd.read_csv(PREV/'a6_baseline_attributions.csv')
magnitude=[]
for (case,b,method),g in baseline.groupby(['case_id','baseline','method']):
    magnitude.append({'case_id':case,'sample_id':g.sample_id.iloc[0],'baseline':b,'method':method,
                      'absolute_mass':g.attribution.abs().sum(),'signed_mass':g.attribution.sum(),
                      'joint_response':g.joint_response.iloc[0],'negative_fraction':(g.attribution<0).mean(),
                      'near_zero_fraction':(g.attribution.abs()<1e-6*max(g.attribution.abs().sum(),1e-12)).mean()})
write_csv('baseline_magnitudes.csv',magnitude)
stability=pd.read_csv(PREV/'a6_baseline_rank_stability.csv')
write_csv('baseline_stability_reused.csv',stability)
cross=pd.read_csv(PREV/'a8c_cross_seed_full.csv')
write_csv('cross_model_stability_reused.csv',cross)
levels=pd.read_csv(PREV/'a3_target_levels_raw.csv').fillna({'method':'model_only'})
case_levels=levels.groupby(['family','seed','record','method']).median_error.mean().reset_index()
write_csv('generator_predictor_level_case_means.csv',case_levels)
level_summary=case_levels.groupby(['family','record','method']).agg(n_mechanism_seeds=('seed','nunique'),
    median_game_mean_error=('median_error','median'),mean_error=('median_error','mean')).reset_index()
write_csv('generator_predictor_level_summary.csv',level_summary)
print('DONE audits',flush=True)
