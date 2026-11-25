"""Build manuscript tables from verified results without fitting any model."""
from pathlib import Path
import sys, json, hashlib
ROOT=Path(__file__).resolve().parent
EVIDENCE=ROOT.parents[1] / 'revision'
# Use the declared installed dependencies.
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch

OUT=EVIDENCE/'out';DATA=ROOT/'tables';FIG=ROOT/'figures'
DATA.mkdir(exist_ok=True);FIG.mkdir(exist_ok=True)
sources={}
def read(path):
    path=Path(path);sources[str(path.relative_to(ROOT.parents[1]))]=hashlib.sha256(path.read_bytes()).hexdigest()
    return pd.read_csv(path)
def save(name,frame):frame.to_csv(DATA/name,index=False,encoding='utf-8-sig')
design=[]
for rank in [1,2]:
    d=json.loads((OUT/f'holdout_{rank}_design.json').read_text(encoding='utf-8'))
    design.append({'study':d['heldout_study'],'training':len(d['training']),'validation':len(d['validation']),'test':len(d['test'])})
save('new_holdout_designs.csv',pd.DataFrame(design))
held_exact=read(OUT/'holdout_exact12_estimates.csv')
held_means=held_exact.groupby(['study','sample_id','pathway_id','method']).nl1.mean().reset_index()
save('holdout_exact_case_means.csv',held_means)
held_summary=[]
for study,g in held_means.groupby('study'):
    piv=g.pivot(index=['sample_id','pathway_id'],columns='method',values='nl1')
    alloc=held_exact[held_exact.study==study].groupby(['sample_id','pathway_id']).allocation_nl1.first()
    held_summary.append({'study':study,'cases':len(piv),'mc':piv.mc.median(),'pccv':piv.pccv.median(),'allocation':alloc.median(),'repetitions':10})
save('holdout_exact_summary.csv',pd.DataFrame(held_summary))

pred=[]
for label,folder,prefix in [('Random identity',EVIDENCE/'reused_evidence/models','species_identity_random'),
                            ('Row permutation 2027',EVIDENCE/'reused_evidence/models','row_permuted_b')]:
    for seed in [11,22,33]:
        g=read(folder/f'{prefix}_seed{seed}_test.csv')
        pred.append({'design':'Internal','representation':label,'seed':seed,'bc':g.bc.mean(),'jsd':g.jsd.mean()})
for d in design:
    for label,prefix in [('Annotation','annotation'),('Random identity','identity_random')]:
        g=read(OUT/'holdouts'/d['study']/(prefix+'_test.csv'))
        pred.append({'design':d['study'],'representation':label,'seed':11,'bc':g.bc.mean(),'jsd':g.jsd.mean()})
save('prediction_rows_added.csv',pd.DataFrame(pred))

eight_path=ROOT.parents[1]/'base/results/cv_matched_budget_evaluation.csv'
eight=read(eight_path)
eight=eight[eight.family.isin(['heterogeneous','redundant','cooperative','compensatory'])]
eight_case=eight.groupby(['family','seed','budget_permutations','method']).normalized_l1_error.mean().reset_index()
save('eight_carrier_game_means.csv',eight_case)
save('eight_carrier_budget32.csv',eight_case[eight_case.budget_permutations==32].groupby(['family','method']).normalized_l1_error.median().reset_index())
plt.rcParams.update({'font.family':'Times New Roman','font.size':14.5,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,axs=plt.subplots(2,2,figsize=(10,7.8),constrained_layout=True)
for ax,family in zip(axs.flat,['heterogeneous','redundant','cooperative','compensatory']):
    for method,label,color in [('antithetic_mc','Paired permutation','#555C62'),('probe_cubic_cv','PCCV','#087E79')]:
        med=[];low=[];high=[]
        for budget in [16,32,64]:
            vals=eight_case[(eight_case.family==family)&(eight_case.method==method)&(eight_case.budget_permutations==budget)].normalized_l1_error.to_numpy()
            value=np.median(vals);rng=np.random.default_rng(20261124)
            boot=np.median(vals[rng.integers(len(vals),size=(5000,len(vals)))],axis=1)
            med.append(value);low.append(max(0,value-np.quantile(boot,.025)));high.append(max(0,np.quantile(boot,.975)-value))
        ax.errorbar([16,32,64],med,yerr=[low,high],fmt='o-',color=color,label=label,capsize=2,lw=1.3,ms=4)
    ax.set_title(family.capitalize());ax.set_xlabel('Permutation-equivalent query ceiling');ax.set_ylabel('Normalized L1 error');ax.set_xticks([16,32,64]);ax.grid(axis='y',alpha=.15)
fig.legend(*axs[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=2,frameon=False)
fig.savefig(FIG/'eight_carrier_game_units.png',dpi=600,bbox_inches='tight');fig.savefig(FIG/'eight_carrier_game_units.pdf',bbox_inches='tight');plt.close(fig)

comp=read(OUT/'comparison_summary.csv')
ctrl=comp[(comp.domain=='controlled')&(comp.budget==32)]
save('controlled_recent_budget32.csv',ctrl.pivot(index='family',columns='method',values='median_case_mean_nl1').reset_index())
poly=comp[(comp.domain=='controlled')&comp.method.str.startswith('poly_')]
save('polyshap_all_fixed_frontiers.csv',poly.pivot(index=['family','budget'],columns='method',values='median_case_mean_nl1').reset_index())

direct=read(OUT/'exact_direct_clustered_summary.csv')
real=[]
for m,b in [(8,16),(12,32),(14,32)]:
    r=direct[(direct.m==m)&(direct.budget==b)&(direct.family=='ALL')].iloc[0]
    real.append({'target':f'{m}-carrier conditional','m':m,'budget':b,'cases':r.n_cases,
                 'mc':r.median_case_mean_mc,'pccv':r.median_case_mean_pccv,'verified_clusters':r.verified_subject_clusters,
                 'difference':r.verified_only_difference,'low':r.verified_only_ci_low,'high':r.verified_only_ci_high})
full=read(OUT/'full_clustered_summary.csv')
r=full[(full.reference=='nl1_vs_2048_reference')&(full.budget==32)&(full.family=='ALL')].iloc[0]
real.append({'target':'Complete carrier game','m':'all','budget':32,'cases':r.n_cases,
             'mc':r.median_case_mean_mc,'pccv':r.median_case_mean_pccv,'verified_clusters':r.verified_subject_clusters,
             'difference':r.verified_only_difference,'low':r.verified_only_ci_low,'high':r.verified_only_ci_high})
save('primary_real_accuracy.csv',pd.DataFrame(real))

# Evaluate the already-defined proportional rule against the saved complete-game
# reference. This uses existing vectors and frozen inputs, with no model calls.
inputs=EVIDENCE/'frozen_submission/inputs'
abundance=read(inputs/'species_abundance.csv');abundance=abundance.set_index(abundance.columns[0])
annotations=read(inputs/'species_function_matrix_filtered.csv');annotations=annotations.set_index(annotations.columns[0])
allocation_full=[]
for path in sorted((OUT/'full').glob('*.npz')):
    d=np.load(path);phi=d['references'].mean(0);species=[str(s) for s in d['species']]
    sample=str(d['sample_id']);coordinate=str(d['pathway_id'])
    weights=abundance.loc[species,sample].to_numpy()*annotations.loc[species,coordinate].to_numpy()
    allocation=phi.sum()*weights/weights.sum()
    allocation_full.append({'case_id':path.stem,'sample_id':sample,'pathway_id':coordinate,
        'n_carriers':len(phi),'joint_response':phi.sum(),'allocation_nl1_vs_reference':np.abs(allocation-phi).sum()/max(np.abs(phi).sum(),1e-12)})
save('full_allocation_against_saved_reference.csv',pd.DataFrame(allocation_full))
cost=read(OUT/'actual_cost_2x2.csv').groupby(['sample_id','mode','method']).agg(seconds=('seconds','median'),query_rows=('query_rows','first')).reset_index()
save('actual_attribution_cost_medians.csv',cost)

recent=read(OUT/'full_recent_summary.csv').set_index('method')
serial=read(OUT/'serial_recent_method_costs.csv');serial=serial[serial.budget==32]
rows=[]
for method in ['mc','pccv','leverage','oddshap','regmsr_tree','regmsr_linear']:
    row={'method':method,'full_reference_error':recent.loc[method,'median_case_mean_nl1'],
         'serial_seconds':serial[serial.method==method].seconds.median(),
         'serial_calls':int(serial[serial.method==method].calls.median())}
    for m in [12,14]:
        g=comp[(comp.domain=='real')&(comp.m==m)&(comp.budget==32)&(comp.method==method)]
        # Rows are stratified by pathway kind. Recombine at case level before taking a median.
        cases=read(OUT/'comparison_case_means.csv')
        gg=cases[(cases.domain=='real')&(cases.m==m)&(cases.budget==32)&(cases.method==method)]
        row[f'exact{m}_error']=gg.nl1.median()
    rows.append(row)
save('recent_real_accuracy_and_serial_cost.csv',pd.DataFrame(rows))

base=read(OUT/'baseline_stability_reused.csv');mass=read(OUT/'baseline_magnitudes.csv')
mass=mass[mass.method=='probe_cubic_cv'];zero=mass[mass.baseline=='zero'].set_index('case_id').absolute_mass
rows=[]
for label in ['zero','feature_median','carrier_q25','carrier_min']:
    r=base[(base.baseline==label)&(base.k==5)].iloc[0]
    g=mass[mass.baseline==label].set_index('case_id')
    rows.append({'baseline':label,'cases':int(r.n_cases),'rank_rho':r.median_spearman_vs_zero,
                 'top5_jaccard':r.median_jaccard_vs_zero,'absolute_mass':g.absolute_mass.median(),
                 'median_mass_ratio':(g.absolute_mass/zero).median()})
save('baseline_rank_and_magnitude.csv',pd.DataFrame(rows))

ab=read(OUT/'ablation_summary.csv');save('ablation_budget32.csv',ab[ab.budget==32])
alloc=read(OUT/'exact_case_manifest.csv')
save('allocation_error_exact_cases.csv',alloc.groupby('m').allocation_nl1.agg(['count','median']).reset_index())
stats={
 'designs':design,
 'representation_summary':read(OUT/'representation_seed_results.csv').groupby('representation').mean_bc.agg(['mean','std']).to_dict('index'),
 'holdouts':read(OUT/'holdout_prediction_summary.csv').to_dict('records'),
 'reference':read(OUT/'full_reference_convergence.csv').median(numeric_only=True).to_dict(),
 'speed':read(OUT/'compression_60_current.csv').median(numeric_only=True).to_dict(),
 'null_max':read(OUT/'null_players.csv').null_estimate.abs().max(),
 'memory':read(OUT/'isolated_memory.csv').to_dict('records'),
 'allocation_exact':read(OUT/'exact_case_manifest.csv').groupby('m').allocation_nl1.median().to_dict(),
 'allocation_full':float(pd.DataFrame(allocation_full).allocation_nl1_vs_reference.median()),
 'actual_cost_medians':cost.to_dict('records'),
 'matched':read(OUT/'matched_context_summary.csv').to_dict('records'),
 'structure_max':read(OUT/'cubic_control_structure_checks.csv').max(numeric_only=True).to_dict(),
 'source_sha256':sources}
(ROOT/'writing_data.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf-8')

# Rebuild the existing vector diagram from its editable plotting source, changing
# the verification counts and retaining its established visual style.
original=(ROOT.parents[1]/'base/publication/publication_figures.py').read_text(encoding='utf-8')
block=original.split('# Editable vector framework, with operations taken from the manuscript.')[1].split("save(fig,'Figure9_method_framework'")[0]
block=block.replace(r'\Sigma_i',r'\sum_i')
block=block.replace("text(.502,.073,'90 controlled games   |   108 real cases   |   Six exact real conditional subgames',14)",
 "text(.502,.084,'90 controlled games  |  108 explanation cases  |  318 exact internal subgames',13)\ntext(.502,.052,'18 full-game references  |  18 exact holdout subgames  |  3 study holdouts',13)")
plt.rcParams.update({'font.family':'Times New Roman','font.size':13,'pdf.fonttype':42,'savefig.dpi':600,
 'mathtext.fontset':'custom','mathtext.rm':'Times New Roman','mathtext.it':'Times New Roman:italic','mathtext.bf':'Times New Roman:bold'})
exec(compile(block,'editable_framework','exec'))
fig.savefig(FIG/'framework_revised.png',dpi=600,bbox_inches='tight',pad_inches=.08)
fig.savefig(FIG/'framework_revised.pdf',bbox_inches='tight',pad_inches=.08)
fig.savefig(FIG/'framework_revised.svg',bbox_inches='tight',pad_inches=.08)
plt.close(fig)
print('Prepared numeric writing tables and updated vector framework',flush=True)
