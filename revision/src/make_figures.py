"""Scientific evidence figures from frozen tables; no manuscript text is edited."""
from boot import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Times New Roman','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'pdf.fonttype':42,'ps.fonttype':42,'savefig.dpi':300,'axes.labelsize':11})
labels={'mc':'Paired permutation','pccv':'PCCV','leverage':'LeverageSHAP','oddshap':'OddSHAP',
        'regmsr_tree':'RegressionMSR (tree)','regmsr_linear':'RegressionMSR (linear)',
        'poly_3_paired':'PolySHAP cubic (paired)','poly_3_unpaired':'PolySHAP cubic (unpaired)'}
colors={'mc':'#555C62','pccv':'#087E79','leverage':'#B08A34','oddshap':'#345F9A','regmsr_tree':'#B45A47',
        'regmsr_linear':'#8B68A1','poly_3_paired':'#7A8D4D','poly_3_unpaired':'#B5808A'}
main=['mc','pccv','leverage','oddshap','regmsr_tree','regmsr_linear']
def save(fig,name):
    fig.savefig(ROOT/'figures'/f'{name}.png',bbox_inches='tight')
    fig.savefig(ROOT/'figures'/f'{name}.pdf',bbox_inches='tight')
    plt.close(fig)

summary=pd.read_csv(OUT/'comparison_summary.csv')
case_means=pd.read_csv(OUT/'comparison_case_means.csv')
fig,axes=plt.subplots(2,2,figsize=(10,7),constrained_layout=True)
for ax,family in zip(axes.flat,['heterogeneous','redundant','cooperative','compensatory']):
    g=summary[(summary.domain=='controlled')&(summary.family==family)]
    for method in main:
        a=g[g.method==method].sort_values('budget')
        lower=[];upper=[]
        for budget,point in zip(a.budget,a.median_case_mean_nl1):
            values=case_means[(case_means.domain=='controlled')&(case_means.family==family)&(case_means.method==method)&(case_means.budget==budget)].nl1.to_numpy()
            rng=np.random.default_rng(20261123)
            medians=np.median(values[rng.integers(len(values),size=(5000,len(values)))],axis=1)
            lower.append(max(0,point-np.quantile(medians,.025)));upper.append(max(0,np.quantile(medians,.975)-point))
        ax.errorbar(a.budget,a.median_case_mean_nl1,yerr=[lower,upper],fmt='o-',color=colors[method],label=labels[method],lw=1.3,ms=4,capsize=2,elinewidth=.7)
    ax.set_title(family.capitalize());ax.set_yscale('log');ax.set_xticks([16,32,64]);ax.set_xlabel('Permutation-equivalent query ceiling')
    ax.set_ylabel('Median game-mean normalized L1 error');ax.grid(axis='y',alpha=.15)
handles,legend=axes[0,0].get_legend_handles_labels();fig.legend(handles,legend,loc='outside lower center',ncol=3,frameon=False)
save(fig,'controlled_recent_methods')

raw=pd.read_csv(OUT/'comparison_case_means.csv')
fig,axes=plt.subplots(1,3,figsize=(12,4),constrained_layout=True)
for ax,m,budget in zip(axes,[8,12,14],[16,32,32]):
    g=raw[(raw.domain=='real')&(raw.m==m)&(raw.budget==budget)]
    data=[g[g.method==method].nl1.values for method in main]
    boxes=ax.boxplot(data,tick_labels=[labels[x] for x in main],patch_artist=True,showfliers=False,widths=.6)
    for box,method in zip(boxes['boxes'],main):box.set(facecolor=colors[method],alpha=.65)
    ax.tick_params(axis='x',rotation=65);ax.set_yscale('log');ax.set_title(f'{m} carriers, budget {budget}; {g.case_id.nunique()} subgames')
    ax.set_ylabel('Case-mean normalized L1 error');ax.grid(axis='y',alpha=.15)
save(fig,'real_exact_recent_methods')

full=pd.read_csv(OUT/'full_recent_case_means.csv')
fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
piv=full.pivot(index='case_id',columns='method',values='nl1_vs_2048_reference')
limit=max(piv.mc.max(),piv.pccv.max())*1.05
axes[0].plot([0,limit],[0,limit],color='#B5B5B5',ls='--')
axes[0].scatter(piv.mc,piv.pccv,color=colors['pccv'],s=28)
axes[0].set(xlabel='Paired permutation error',ylabel='PCCV error',title='18 complete carrier games',xlim=(0,limit),ylim=(0,limit))
for j,method in enumerate(main):
    vals=full[full.method==method].nl1_vs_2048_reference
    axes[1].scatter(np.full(len(vals),j),vals,color=colors[method],alpha=.5,s=15)
    axes[1].plot([j-.22,j+.22],[vals.median()]*2,color=colors[method],lw=3)
axes[1].set_xticks(range(len(main)),[labels[x] for x in main],rotation=65)
axes[1].set_ylabel('Normalized L1 error\nvs high-budget reference');axes[1].set_title('Dots are case means; bars are medians')
save(fig,'full_game_recent_methods')

speed=pd.read_csv(OUT/'compression_60_current.csv');scaling=pd.read_csv(OUT/'input_size_scaling.csv')
fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
axes[0].scatter(speed.richness,speed.speedup,color=colors['pccv'],s=22,alpha=.8)
axes[0].set(xlabel='Present species',ylabel='Dense / compressed inference time',title='60 communities; identical parameters')
for r,g in scaling.groupby('present_tokens'):
    if r not in [20,80,160]:continue
    axes[1].plot(g.total_tokens,g.speedup,'o-',label=f'{r} present')
axes[1].set(xlabel='Total input tokens',ylabel='Dense / compressed inference time',title='Controlled input-size scaling')
axes[1].legend(frameon=False);save(fig,'compression_scaling')

pred=pd.read_csv(OUT/'representation_seed_results.csv')
stable=pd.read_csv(OUT/'baseline_stability_reused.csv')
fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
names=['annotation','identity_random','row_permutation_1729','row_permutation_2027']
for j,name in enumerate(names):
    v=pred[pred.representation==name].mean_bc
    axes[0].scatter(np.full(len(v),j),v,color=colors['pccv'] if j==0 else '#687E8A',s=35)
    axes[0].plot([j-.18,j+.18],[v.mean()]*2,color='#253A47',lw=2)
axes[0].set_xticks(range(4),['Annotation','Random identity','Row shuffle 1729','Row shuffle 2027'],rotation=35)
axes[0].set_ylabel('Test Bray–Curtis dissimilarity');axes[0].set_title('Three training seeds; internal split')
g=stable[stable.k==5]
axes[1].bar(range(len(g)),g.median_jaccard_vs_zero,color=colors['pccv'],alpha=.8)
baseline_labels={'zero':'Zero','feature_median':'Feature median','carrier_q25':'Carrier quartile','carrier_min':'Carrier minimum','jsd_game':'JSD outcome'}
axes[1].set_xticks(range(len(g)),[baseline_labels.get(x,x) for x in g.baseline],rotation=35);axes[1].set_ylim(0,1.05)
axes[1].set_ylabel('Median top-5 Jaccard overlap');axes[1].set_title('Baseline and outcome sensitivity')
save(fig,'representation_and_baseline_stability')

ab=pd.read_csv(OUT/'ablation_summary.csv')
names=['mc','full','no_masks','no_complement','quadratic','uniform_weights','no_crossfit','no_correction','surrogate_only']
ablation_labels=['Permutation','PCCV','No masks','No complements','Quadratic','Uniform weights','No cross-fitting','No correction','Surrogate only']
fig,axes=plt.subplots(2,2,figsize=(11,7),constrained_layout=True)
for ax,family in zip(axes.flat,['heterogeneous','redundant','cooperative','compensatory']):
    g=ab[(ab.family==family)&(ab.budget==32)].set_index('variant').reindex(names)
    ax.scatter(g.median_case_mean_error,range(len(names)),color=[colors['pccv'] if n=='full' else '#8396A1' for n in names],s=32)
    ax.set_xscale('log');ax.set_yticks(range(len(names)),ablation_labels);ax.invert_yaxis();ax.set_title(family.capitalize())
    ax.set_xlabel('Median game-mean normalized L1 error');ax.grid(axis='x',alpha=.15)
save(fig,'component_ablation_corrected')
print('DONE figures',flush=True)
