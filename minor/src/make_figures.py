from core import *
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
for p in ['C:/Windows/Fonts/times.ttf','C:/Windows/Fonts/timesbd.ttf']:
    if Path(p).exists():font_manager.fontManager.addfont(p)
plt.rcParams.update({'font.family':['Times New Roman','DejaVu Serif'],'font.size':12,'axes.titlesize':14,'axes.labelsize':12,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','figure.dpi':110})
BLUE='#315E82';TEAL='#298B88';GRAY='#7E8790';ORANGE='#C9813C'
METHODS=['paired_mc','pccv_full_clip2','endpoint_unit_unclipped']
NAMES={'paired_mc':'Paired MC','pccv_full_clip2':'Original PCCV','endpoint_unit_unclipped':'Endpoint cubic, no fit'}
COLORS=dict(zip(METHODS,[GRAY,BLUE,TEAL]))
captions=[]
def finish(fig,stem,caption):
    (W/'figures').mkdir(parents=True,exist_ok=True)
    fig.savefig(W/'figures'/f'{stem}.png',dpi=600,bbox_inches='tight',facecolor='white')
    fig.savefig(W/'figures'/f'{stem}.pdf',bbox_inches='tight',facecolor='white')
    fig.savefig(W/'figures'/f'{stem}.svg',bbox_inches='tight',facecolor='white')
    plt.close(fig);captions.append({'file':stem,'caption':caption})
def make():
    summary=pd.read_csv(W/'results/control_accuracy_summary.csv');case=pd.read_csv(W/'results/control_case_means.csv')
    fig,axes=plt.subplots(2,2,figsize=(9.6,6.8))
    for ax,family in zip(axes.flat,['heterogeneous','redundant','cooperative','compensatory']):
        for method in METHODS:
            g=summary[(summary.domain=='controlled')&(summary['mode']=='fixed_ceiling')&(summary.family==family)&(summary.method==method)].sort_values('budget')
            ax.plot(g.budget,g.median_case_mean_nl1,'o-',color=COLORS[method],lw=1.7,label=NAMES[method])
        ax.set(title=family.capitalize(),xticks=[16,32,64],xlabel='Permutation-equivalent ceiling',ylabel='Median case-mean NAE',yscale='log');ax.grid(alpha=.16)
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.5,1.01))
    fig.tight_layout(rect=(0,0,1,.94))
    finish(fig,'Minor_Figure_01_Controlled_Simplification','Fixed query ceilings in 40 twelve-carrier controlled games, ten mechanism seeds per family and five sampling repetitions per case. Original PCCV uses M-4 permutations; the endpoint-only cubic uses M-2 after charging 2m+1 endpoint rows. The unclipped endpoint variant was fixed before the comparison. Each marker is the median of case means; no uniform advantage is implied.')

    fig,axes=plt.subplots(1,2,figsize=(9.6,4.6))
    for ax,mode,title in zip(axes,['matched_pairs','fixed_ceiling'],['Same residual permutations: 28 vs. 28','Same query ceiling: 28 vs. 30']):
        g=case[(case.domain=='real')&(case['mode']==mode)&(case.budget==32)];p=g.pivot(index='case_id',columns='method',values='nl1');x=p.pccv_full_clip2;y=p.endpoint_unit_unclipped
        lim=max(x.max(),y.max())*1.06;ax.plot([0,lim],[0,lim],color=GRAY,lw=1,ls='--');ax.scatter(x,y,c=TEAL,s=25,alpha=.8)
        ax.set(xlim=(0,lim),ylim=(0,lim),xlabel='Original PCCV case-mean NAE',ylabel='Endpoint-only cubic case-mean NAE',title=title);ax.set_aspect('equal');ax.grid(alpha=.15)
        ax.text(.04,.94,f'Medians: {x.median():.5f} / {y.median():.5f}',transform=ax.transAxes,va='top',fontsize=11)
    fig.tight_layout()
    finish(fig,'Minor_Figure_02_Real_Simplification','Paired case means in 51 exact twelve-carrier real conditional games, with five repetitions per method. Left fixes the residual permutation count, while right fixes the total query ceiling of 416 rows. Each dot is a case; inference first averages pathway differences within the 15 verified subjects, rather than treating all 51 cases as independent subjects.')

    compact=pd.read_csv(W/'results/stability_context_means.csv');fig,axes=plt.subplots(1,2,figsize=(9.6,4.7));rng=np.random.default_rng(20261129)
    for ax,metric,title in zip(axes,['spearman','jaccard'],['Full signed-score ranks','Top-five overlap']):
        groups=[];labels=[];colors=[]
        for method in ['paired_mc','pccv_full_clip2']:
            for kind in ['cross_model_common_schedule','within_model_independent_sampling']:
                g=compact[(compact.method==method)&(compact.k==5)&(compact.kind==kind)];groups.append(g[metric].values);labels.append(('MC' if method=='paired_mc' else 'PCCV')+'\n'+('Across models' if kind.startswith('cross') else 'Within model'));colors.append(BLUE if kind.startswith('cross') else TEAL)
        boxes=ax.boxplot(groups,patch_artist=True,widths=.5,showfliers=False,medianprops={'color':'black','linewidth':1.3})
        for patch,color in zip(boxes['boxes'],colors):patch.set_facecolor(color);patch.set_alpha(.32)
        for i,(values,color) in enumerate(zip(groups,colors),1):ax.scatter(i+rng.uniform(-.10,.10,len(values)),values,s=15,color=color,alpha=.75,zorder=3)
        low=min(0,min(float(np.min(v)) for v in groups)-.05)
        ax.set(xticks=range(1,5),xticklabels=labels,ylim=(low,1.04),ylabel='Spearman correlation' if metric=='spearman' else 'Jaccard index',title=title);ax.tick_params(axis='x',labelsize=10);ax.grid(axis='y',alpha=.15)
    fig.tight_layout()
    finish(fig,'Minor_Figure_03_Common_Schedule_Stability','Eighteen prespecified complete-game contexts, three frozen training seeds, two common permutation schedules and budget 32. Across-model metrics are averaged over model pairs and the two sampling replicates within context; within-model metrics average the three independent-repeat comparisons within context. Dots are contexts, not independent sampling runs. New 18-context summaries are separate from the historical 108-case mixed-schedule audit.')

    refs=pd.read_csv(W/'results/reference_half_sensitivity.csv');fig,ax=plt.subplots(figsize=(8,4.7))
    refnames=['nl1_vs_2048_reference','nl1_vs_refA','nl1_vs_refB']
    for j,(ref,label,color) in enumerate(zip(refnames,['2,048-permutation mean','1,024-permutation half A','1,024-permutation half B'],[BLUE,TEAL,ORANGE])):
        g=refs[refs.reference==ref].sort_values('budget');x=np.arange(3)+(j-1)*.13;y=g.verified_only_difference
        ax.errorbar(x,y,yerr=np.vstack([y-g.verified_only_ci_low,g.verified_only_ci_high-y]),fmt='o',capsize=4,lw=1.4,color=color,label=label)
    ax.axhline(0,color=GRAY,ls='--',lw=1);ax.set(xticks=range(3),xticklabels=['16','32','64'],xlabel='Permutation-equivalent ceiling',ylabel='Mean error difference: PCCV minus MC')
    ax.legend(frameon=False,fontsize=10);ax.grid(axis='y',alpha=.15);fig.tight_layout()
    finish(fig,'Minor_Figure_04_Reference_Half_Sensitivity','Saved independent-half sensitivity analyses re-tabulated from the original archive. The differences and 95% percentile-bootstrap intervals use 15 verified subject units, after five repeats per complete game. Positive values favor MC. Half-reference disagreement is not an error bound; the three references do not constitute three independent studies.')

    data=pd.read_csv(W/'results/neural_timing_counterbalanced_summary.csv');g=data[data['mode']=='fixed_ceiling'].set_index('method').loc[METHODS]
    fig,axes=plt.subplots(1,2,figsize=(9.4,4.5));xx=np.arange(3)
    axes[0].bar(xx,g.seconds_total_median,color=[COLORS[m] for m in METHODS],width=.6)
    axes[0].errorbar(xx,g.seconds_total_median,yerr=np.vstack([g.seconds_total_median-g.seconds_total_q25,g.seconds_total_q75-g.seconds_total_median]),fmt='none',color='#333333',capsize=4)
    for i,row in enumerate(g.itertuples()):axes[0].text(i,row.seconds_total_q75+.05,f'{int(row.query_rows_median):,} rows',ha='center',fontsize=10)
    axes[0].set(ylabel='Total method time (s)',ylim=(0,float(g.seconds_total_q75.max())+.22),title='Physical predictor calls')
    axes[1].bar(xx-.16,1000*g.seconds_nonquery_median,width=.3,color=BLUE,label='All non-query work')
    axes[1].bar(xx+.16,1000*g.seconds_fit_median,width=.3,color=ORANGE,label='Least-squares fit only')
    axes[1].set(ylabel='Compute time (ms)',title='Estimator computation');axes[1].legend(frameon=False,fontsize=10)
    for ax in axes:
        ax.set(xticks=xx,xticklabels=['Paired MC','Original\nPCCV','Endpoint\ncubic']);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.tight_layout()
    finish(fig,'Minor_Figure_05_Physical_Cost_Separation','Additional counterbalanced timing check in HD-23/ko04141 with 85 carriers, two CPU threads, batch size 32 and six measured repeats. Left gives median and interquartile range; right separates all non-query work from the least-squares portion. This instrumented, estimate-equivalent comparison omits diagnostic standard-error calculation uniformly. Every requested neural row is re-evaluated; no lookup cache is used. The first serial timing series and published timing records remain available separately.')
    writecsv(W/'figures/figure_captions.csv',captions);print('Wrote five 600dpi figures and vector exports.',flush=True)
if __name__=='__main__':make()
