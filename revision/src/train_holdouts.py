"""Additional entire-study holdouts with subject-disjoint validation and identity controls."""
from boot import *
import copy, argparse

parser=argparse.ArgumentParser()
parser.add_argument('--rank',type=int,required=True)
args=parser.parse_args()
sp,sa,pa,A,F,Zold=dataset()
cfg=json.loads((REPO/'config.json').read_text())
meta=pd.read_csv(REPO/'results/sample_metadata_verified.csv').fillna('')
meta=meta[meta.unambiguous_study_subject.astype(str)=='1'].set_index('sample_id')
counts=meta.groupby('study_name').size().sort_values(ascending=False)
study=counts.index[args.rank]
te=np.array([i for i,s in enumerate(sa) if s in meta.index and meta.loc[s,'study_name']==study])
groups=sorted({meta.loc[s,'subject_key'] for s in sa if s in meta.index and meta.loc[s,'study_name']!=study})
rng=np.random.default_rng(cfg['split_seed']);rng.shuffle(groups)
valid=set(groups[:max(1,int(len(groups)*.15))])
va=np.array([i for i,s in enumerate(sa) if s in meta.index and meta.loc[s,'study_name']!=study and meta.loc[s,'subject_key'] in valid])
tr=np.array([i for i,s in enumerate(sa) if s in meta.index and meta.loc[s,'study_name']!=study and meta.loc[s,'subject_key'] not in valid])
assert not (set(tr)&set(va) or set(tr)&set(te) or set(va)&set(te))
assert not ({meta.loc[sa[i],'subject_key'] for i in tr}&{meta.loc[sa[i],'subject_key'] for i in va})
dump(f'holdout_{args.rank}_design.json',{'heldout_study':study,'selection':'descending verified sample count, rank fixed before training',
    'training':list(np.array(sa)[tr]),'validation':list(np.array(sa)[va]),'test':list(np.array(sa)[te]),'seed':11})
P=A>0;ids=[np.flatnonzero(P[:,g]) for g in range(len(sa))]
Y=[np.r_[A[ii,g],0.].astype('float32') for g,ii in enumerate(ids)]
prior=A[:,tr].mean(1)+1e-10
write_csv(f'holdouts/{study}/prior_test.csv',[{'sample_id':sa[g],'bc':float(common.bc(prior[ids[g]]/prior[ids[g]].sum(),A[ids[g],g]))} for g in te])

def batch(gids,Z):
    length=max(len(ids[g])+1 for g in gids)
    xx=np.zeros((len(gids),length,463),dtype='float32');yy=np.zeros((len(gids),length),dtype='float32');cc=np.zeros_like(yy)
    for j,g in enumerate(gids):
        n=len(ids[g]);xx[j,:n]=Z[ids[g]];yy[j,:n+1]=Y[g];cc[j,:n]=1;cc[j,n]=1090-n
    return torch.from_numpy(xx),torch.from_numpy(yy),torch.from_numpy(cc)

@torch.inference_mode()
def evaluate(net,Z,gids):
    rows=[]
    for start in range(0,len(gids),16):
        gg=gids[start:start+16];x,y,c=batch(gg,Z);pred=net(x,c).numpy();yy=y.numpy()
        for j,g in enumerate(gg):
            mid=(pred[j]+yy[j])/2
            js=.5*(np.where(pred[j]>0,pred[j]*np.log((pred[j]+1e-30)/(mid+1e-30)),0).sum()+np.where(yy[j]>0,yy[j]*np.log((yy[j]+1e-30)/(mid+1e-30)),0).sum())
            rows.append({'sample_id':sa[g],'bc':float(common.bc(pred[j],yy[j])),'jsd':float(js),'absent_mass':float(pred[j,len(ids[g])])})
    return rows

for representation in ['annotation','identity_random']:
    dest=OUT/'holdouts'/study/(representation+'.pth')
    if dest.exists():continue
    dest.parent.mkdir(parents=True,exist_ok=True)
    FF=F.copy()
    if representation=='identity_random':
        nz=np.log1p(F[F>0]);rr=np.random.default_rng(20261121)
        FF=np.maximum(np.expm1(rr.normal(float(nz.mean()),float(nz.std()),F.shape)),F[F>0].min())
    weights=P[:,tr].sum(1);V=FF>0;LL=np.log1p(FF);cnt=(weights[:,None]*V).sum(0)
    mu=(weights[:,None]*LL).sum(0)/np.maximum(cnt,1)
    sd=np.sqrt((weights[:,None]*(LL-mu)**2*V).sum(0)/np.maximum(cnt,1));sd[sd<1e-12]=1
    Z=np.where(V,(LL-mu)/sd,0).astype('float32')
    np.savez_compressed(dest.with_suffix('.npz'),Z=Z,mu=mu,sigma=sd,counts=cnt)
    torch.manual_seed(11);net=Frozen();opt=torch.optim.AdamW(net.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    best=float('inf');best_state=None;stale=0;hist=[];t0=time.perf_counter()
    for epoch in range(cfg['max_epochs']):
        net.train();rr=np.random.default_rng(11000+epoch).permutation(tr);losses=[]
        for start in range(0,len(rr),cfg['batch_size']):
            x,y,c=batch(rr[start:start+cfg['batch_size']],Z);opt.zero_grad(set_to_none=True);pred=net(x,c)
            loss=torch.mean(torch.abs(pred-y).sum(1)/torch.abs(pred+y).sum(1).clamp_min(1e-10))
            loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();losses.append(float(loss.detach()))
        net.eval();score=np.mean([r['bc'] for r in evaluate(net,Z,va)])
        hist.append({'epoch':epoch+1,'training_bc':np.mean(losses),'validation_bc':score,'elapsed_seconds':time.perf_counter()-t0})
        print(study,representation,epoch+1,score,flush=True)
        if score<best-1e-5:best=score;best_state=copy.deepcopy(net.state_dict());stale=0
        else:stale+=1
        if stale>=cfg['early_stopping_patience']:break
    net.load_state_dict(best_state);net.eval()
    write_csv(f'holdouts/{study}/{representation}_test.csv',evaluate(net,Z,te))
    write_csv(f'holdouts/{study}/{representation}_history.csv',hist)
    torch.save(best_state,dest)
    print('DONE MODEL',study,representation,flush=True)
print('DONE HOLDOUT',study,flush=True)
