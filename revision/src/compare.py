"""Independent author implementations on enumerated controlled and real games."""
from estimators import *
import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--part',choices=['controlled','real','certify'],required=True)
parser.add_argument('--carriers', default='8,12,14')
args=parser.parse_args()
base_methods=['mc','pccv','leverage','oddshap','regmsr_tree','regmsr_linear']

def methods_for(m,b,poly=True):
    methods=base_methods.copy()
    if poly:
        for degree in [2,3,4]:
            n=sum(__import__('math').comb(m,j) for j in range(degree+1))
            if n < b*(m+1): methods.extend([f'poly_{degree}_paired',f'poly_{degree}_unpaired'])
    if 2**m<=b*(m+1):methods.append('exact')
    return methods

def run(case,values,truth,m,metadata,budgets,reps=5,poly=True):
    dest=OUT/'comparisons'/f'{case}.csv'
    existing=pd.read_csv(dest).to_dict('records') if dest.exists() else []
    done={(r['budget'],r['rep'],r['method']) for r in existing}
    rows=existing
    lookup=lambda z:values[(np.asarray(z,int)*(1<<np.arange(m))).sum(1)]
    den=max(float(np.abs(truth).sum()),1e-12)
    for b in budgets:
        for rep in range(reps):
            for method in methods_for(m,b,poly):
                if (b,rep,method) in done:continue
                t0=time.perf_counter()
                try:
                    phi,info=estimate(method,lookup,m,b,174000+rep)
                    rec={'case_id':case,**metadata,'m':m,'budget':b,'rep':rep,'method':method,
                         'nl1':float(np.abs(phi-truth).sum()/den),'mse':float(np.square(phi-truth).mean()),
                         'efficiency_error':float(abs(phi.sum()-values[-1]+values[0])),**info,'status':'ok'}
                    assert info['calls']<=info['budget_ceiling'],f"actual calls {info['calls']} exceed ceiling {info['budget_ceiling']}"
                except Exception as exc:
                    rec={'case_id':case,**metadata,'m':m,'budget':b,'rep':rep,'method':method,'status':'failed','exception':repr(exc)}
                rows.append(rec)
            write_csv('comparisons/'+case+'.csv',rows)
        print('DONE comparison',case,b,flush=True)

if args.part=='controlled':
    for family in ['heterogeneous','redundant','cooperative','compensatory']:
        for seed in range(101,111):
            d=np.load(REPO/'results'/f'larger_{family}_seed{seed}.npz')
            run(f'controlled_{family}_{seed}',d['values'],d['exact'],12,{'domain':'controlled','family':family,'game_seed':seed},[16,32,64])

if args.part=='real':
    paths=sorted((OUT/'exact').glob('*.npz'))
    for path in paths:
        parts=path.stem.split('_');m=int(parts[0][1:]);si=int(parts[1][1:])
        if m not in [int(x) for x in args.carriers.split(',')]:continue
        d=np.load(path);kind=str(d['pathway_kind'])
        # Twelve carriers are the main real estimator benchmark. Eight-carrier
        # subset checks explicitly include the exhaustive option once affordable.
        if m==12:budgets=[16,32,64];reps=5;poly=True
        elif m==14:budgets=[32];reps=3;poly=False
        elif si in [0,3,6,9,12,15] and kind=='hash_selected':budgets=[16,32];reps=3;poly=False
        else:continue
        run('real_'+path.stem,d['values'],d['exact'],m,{'domain':'real','family':kind,'sample_id':str(d['sample_id']),'pathway_id':str(d['pathway_id'])},budgets,reps,poly)

if args.part=='certify':
    rows=[]
    for m in [5,8,12]:
        rng=np.random.default_rng(123);w=rng.normal(size=m)
        games={'linear':lambda z:z@w,'quadratic':lambda z:z@w+.3*z[:,0]*z[:,1],
               'cubic':lambda z:z@w+.3*z[:,0]*z[:,1]-.2*z[:,1]*z[:,2]*z[:,3]}
        for family,game in games.items():
            truth=exact_shapley(game(enumerate_masks(m)),m)
            for method in methods_for(m,32):
                phi,info=estimate(method,game,m,32,9901)
                rows.append({'m':m,'family':family,'method':method,'max_abs_error':float(np.abs(phi-truth).max()),
                             'efficiency_error':float(abs(phi.sum()-game(np.ones((1,m)))[0]+game(np.zeros((1,m)))[0])),**info})
    write_csv('estimator_certification.csv',rows)
print('DONE',args.part,flush=True)
