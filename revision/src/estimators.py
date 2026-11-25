"""Budget-counted adapters to locked author releases. No game-value tuning."""
from boot import *
from contextlib import redirect_stdout
import io, warnings
warnings.filterwarnings('ignore',message='X does not have valid feature names')
sys.path.insert(0,str(ROOT/'external'/'oddshap'/'shapiq_local'/'src'))
sys.path.insert(0,str(ROOT/'external'/'oddshap'/'src'))
sys.path.insert(0,str(ROOT/'external'/'regressionMSR'))
from oddshap.oddshap import OddSHAP
from oddshap.polyshap import PolySHAP, ExplanationFrontierGenerator
from regressionMSR.estimators.regMSR import TreeMSR, LinearMSR
from itertools import combinations

class CountedGame:
    def __init__(self, game):
        self.game=game;self.calls=0;self.unique=set()
    def __call__(self,z):
        z=np.asarray(z,dtype=float).reshape(-1,np.asarray(z).shape[-1])
        self.calls+=len(z)
        packed = np.packbits(z.astype(np.uint8), axis=1)
        self.unique.update(row.tobytes() for row in packed)
        # Author OddSHAP normalizes in place. Always provide an owned array.
        return np.asarray(self.game(z),dtype=float).copy()
    def predict(self,z): return self(z)

def estimate(method,game,m,budget,seed):
    tracker=CountedGame(game);start=time.perf_counter()
    q=budget*(m+1)
    degree=None
    exhaustive_fallback = q >= 2**m and method not in ('mc','pccv')
    if exhaustive_fallback:phi=exact_shapley(tracker(enumerate_masks(m)),m)
    elif method=='mc':phi=mc_shapley(tracker,m,budget,seed)[0]
    elif method=='pccv':phi=cv_shapley(tracker,m,budget,seed)[0]
    elif method in ('regmsr_tree','regmsr_linear'):
        cls=TreeMSR if method=='regmsr_tree' else LinearMSR
        obj=cls(tracker,np.zeros((1,m)), 'shapley',seed=seed)
        # Exact fixed evaluation count, ten paired cross-fit folds. Include two explicit
        # endpoint calls in the linear implementation. i.i.d. path has fixed sample count.
        inner=q-(2 if method=='regmsr_linear' else 0)
        phi=obj.explain(np.ones((1,m)),inner,k=10,with_replacement=True)
    elif method=='oddshap':
        obj=OddSHAP(m,random_state=seed,pairing_trick=True,replacement=False)
        with redirect_stdout(io.StringIO()):result=obj.approximate(q,tracker)
        phi=np.array([result[(i,)] for i in range(m)])
    elif method=='leverage' or method.startswith('poly'):
        degree=1 if method=='leverage' else int(method.split('_')[1])
        pairing=not method.endswith('unpaired')
        terms=ExplanationFrontierGenerator(set(range(m))).generate_kadd(degree)
        if len(terms)>=q:raise ValueError('frontier exceeds fixed query ceiling')
        weights=np.ones(m+1) if method=='leverage' else np.r_[0.,1/(np.arange(1,m)*(m-np.arange(1,m))),0.]
        obj=PolySHAP(m,explanation_frontier=terms,random_state=seed,pairing_trick=pairing,replacement=False,sampling_weights=weights)
        with redirect_stdout(io.StringIO()):result=obj.approximate(q,tracker)
        phi=np.array([result[(i,)] for i in range(m)])
    elif method=='exact':
        if 2**m>q:raise ValueError('enumeration exceeds fixed query ceiling')
        phi=exact_shapley(tracker(enumerate_masks(m)),m)
    else:raise ValueError(method)
    return np.asarray(phi, dtype=float), {'calls':tracker.calls,'unique_calls':len(tracker.unique),'seconds':time.perf_counter()-start,'budget_ceiling':q,'degree':degree,'exhaustive_fallback':exhaustive_fallback}

if __name__=='__main__':
    m=8;w=np.arange(1,m+1)/10
    game=lambda z:z@w + .3*z[:,0]*z[:,1]-.2*z[:,2]*z[:,3]*z[:,4]
    truth=exact_shapley(game(enumerate_masks(m)),m)
    rows=[]
    for method in ['mc','pccv','leverage','poly_2_paired','poly_3_paired','oddshap','regmsr_tree','regmsr_linear','exact']:
        b=32 if method=='exact' else 16
        try:
            phi,info=estimate(method,game,m,b,771)
            rows.append({'method':method,'error':np.abs(phi-truth).sum(),**info})
        except Exception as exc:
            rows.append({'method':method,'exception':repr(exc)})
    print(pd.DataFrame(rows).to_string(index=False))
    write_csv('estimator_smoke.csv',rows)
