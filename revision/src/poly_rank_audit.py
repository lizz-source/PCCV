"""Audit both coefficient rank and identifiability of the Shapley transform."""
from estimators import *
rows=[];m=12
for budget in [16,32,64]:
    q=budget*(m+1)
    for degree in [2,3,4]:
        frontier=ExplanationFrontierGenerator(set(range(m))).generate_kadd(degree)
        if len(frontier)>=q:continue
        for paired in [True,False]:
            for rep in range(5):
                sampling=np.r_[0.,1/(np.arange(1,m)*(m-np.arange(1,m))),0.]
                obj=PolySHAP(m,explanation_frontier=frontier,random_state=174000+rep,pairing_trick=paired,replacement=False,sampling_weights=sampling)
                obj._sampler.sample(q)
                coal=obj._sampler.coalitions_matrix[2:]
                normalization=np.sqrt(obj._init_kernel_weights()[obj._sampler.coalitions_size[2:]]*obj._sampler.sampling_adjustment_weights[2:])
                terms=obj.interaction_matrix_binary[1:]
                design=np.stack([np.all(row<=coal,axis=1)*normalization for row in terms],axis=1)
                p=design.shape[1];projection=np.eye(p)-np.ones((p,p))/p
                projected=design@projection
                u,s,vt=np.linalg.svd(projected,full_matrices=True)
                tolerance=np.finfo(float).eps*max(projected.shape)*s[0]
                rank=int((s>tolerance).sum())
                # Rank loss in even coefficients can be harmless for Shapley values.
                transform=terms.T/terms.sum(1)[None,:]
                nullspace=vt[rank:].T
                target_uncertainty=float(np.linalg.norm(transform@projection@nullspace))
                rows.append({'m':m,'budget':budget,'query_ceiling':q,'degree':degree,'paired':paired,'rep':rep,
                             'coefficient_count':p,'free_coefficients_after_efficiency':p-1,'design_rank':rank,
                             'rank_deficit':max(0,p-1-rank),'shapley_nullspace_norm':target_uncertainty,
                             'shapley_identified_at_sample':target_uncertainty<1e-6})
        print('rank audit',budget,degree,flush=True)
write_csv('polyshap_rank_audit.csv',rows)
print('DONE polynomial rank audit',flush=True)
