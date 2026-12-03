"""Serial inference, size scaling, isolated process memory, measured 2x2 costs."""
from boot import *
import argparse, subprocess, ctypes, ctypes.wintypes, platform
parser=argparse.ArgumentParser()
parser.add_argument('--worker',choices=['dense','compressed'])
parser.add_argument('--sample',type=int,default=0)
args=parser.parse_args()
sp,sa,pa,A,F,Z=dataset();net=model()

def memory():
    class PMC(ctypes.Structure):
        _fields_=[('cb',ctypes.wintypes.DWORD),('faults',ctypes.wintypes.DWORD),('peak',ctypes.c_size_t),
                  ('working',ctypes.c_size_t),('qpp',ctypes.c_size_t),('qp',ctypes.c_size_t),('qnpp',ctypes.c_size_t),
                  ('qnp',ctypes.c_size_t),('pagefile',ctypes.c_size_t),('peakfile',ctypes.c_size_t)]
    record=PMC();record.cb=ctypes.sizeof(record)
    kernel=ctypes.WinDLL('kernel32');kernel.GetCurrentProcess.restype=ctypes.c_void_p
    psapi=ctypes.WinDLL('psapi');psapi.GetProcessMemoryInfo.argtypes=[ctypes.c_void_p,ctypes.POINTER(PMC),ctypes.wintypes.DWORD]
    assert psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(),ctypes.byref(record),record.cb)
    return record.working/2**20,record.peak/2**20

@torch.inference_mode()
def pair(g,total=1090,richness=None):
    ids=np.flatnonzero(A[:,g]>0)
    if richness is not None:ids=ids[:richness]
    assert total>len(ids)
    dense=torch.zeros((1,total,463));dense[0,:len(ids)]=torch.from_numpy(Z[ids])
    compressed=torch.cat([torch.from_numpy(Z[ids]),torch.zeros((1,463))])[None]
    counts=torch.tensor([1.]*len(ids)+[float(total-len(ids))])
    return dense,compressed,counts,len(ids)

if args.worker:
    dense,comp,count,r=pair(args.sample)
    before=memory()[0]
    with torch.inference_mode():
        for _ in range(10):
            if args.worker=='dense':net.original_forward(dense)
            else:net(comp,count)
    current,peak=memory()
    print(json.dumps({'sample':args.sample,'mode':args.worker,'richness':r,'before_working_mib':before,'after_working_mib':current,'peak_working_mib':peak}))
    raise SystemExit

replay_log=ROOT/'logs/replay_nulls.log'
while replay_log.exists() and 'DONE controlled replay and null checks' not in replay_log.read_text(encoding='utf-8',errors='replace'):
    time.sleep(15)

def timed(fn,n=5):
    fn();fn();vals=[]
    for _ in range(n):
        t0=time.perf_counter();fn();vals.append(time.perf_counter()-t0)
    return float(np.median(vals))

richness=(A>0).sum(0)
ordered=np.argsort(richness,kind='stable')
chosen=ordered[np.linspace(0,len(sa)-1,60,dtype=int)]
rows=[]
with torch.inference_mode():
    for g in chosen:
        dense,comp,c,r=pair(g)
        a=net.original_forward(dense).numpy()[0];b=net(comp,c).numpy()[0]
        expanded=np.r_[b[:r],np.repeat(b[-1]/(1090-r),1090-r)]
        td=timed(lambda:net.original_forward(dense));tc=timed(lambda:net(comp,c))
        rows.append({'sample_id':sa[g],'richness':r,'absent':1090-r,'dense_seconds':td,'compressed_seconds':tc,'speedup':td/tc,
                     'max_probability_error':float(np.max(np.abs(a-expanded)))})
write_csv('compression_60_current.csv',rows)
rows=[];g=int(np.argmax(richness))
with torch.inference_mode():
    for total in [256,512,1090,2048]:
        for r in [5,20,50,80,120,160]:
            dense,comp,c,rr=pair(g,total,r)
            td=timed(lambda:net.original_forward(dense));tc=timed(lambda:net(comp,c))
            rows.append({'total_tokens':total,'present_tokens':rr,'absent_tokens':total-rr,'dense_seconds':td,'compressed_seconds':tc,
                         'speedup':td/tc,'dense_attention_mib':4*total*total*4/2**20,'compressed_attention_mib':4*(rr+1)**2*4/2**20})
write_csv('input_size_scaling.csv',rows)

memory_rows=[]
for g in chosen[[0,30,59]]:
    for mode in ['dense','compressed']:
        result=subprocess.run([sys.executable,__file__,'--worker',mode,'--sample',str(g)],capture_output=True,text=True,check=True)
        memory_rows.append(json.loads(result.stdout.strip().splitlines()[-1]))
write_csv('isolated_memory.csv',memory_rows)

class BenchGame:
    def __init__(self,g,pid,mode):
        ids,x,c=compressed_input(g,A,Z);self.mode=mode;self.k=pa.index(pid)
        local=np.flatnonzero(F[ids,self.k]>0);self.m=len(local);self.calls=0
        self.c=c
        if mode=='dense':
            self.x=torch.zeros((1090,463));self.x[ids]=torch.from_numpy(Z[ids]);self.players=ids[local]
        else:self.x=x;self.players=local
        with torch.inference_mode():self.ref=self.predict(self.x[None]).numpy()[0]
    def predict(self,x):
        return net.original_forward(x) if self.mode=='dense' else net(x,self.c)
    @torch.inference_mode()
    def __call__(self,masks):
        vals=[]
        for start in range(0,len(masks),4):
            mask=torch.tensor(masks[start:start+4],dtype=torch.float32)
            xx=self.x[None].repeat(len(mask),1,1)
            xx[:,self.players,self.k]*=(1-mask)
            p=self.predict(xx).numpy();vals.extend(common.bc(p,self.ref));self.calls+=len(mask)
        return np.asarray(vals)

plan=json.loads((REPO/'results/real_case_plan.json').read_text())
samples=plan['test_sample_ids']
sample_order=sorted(samples,key=lambda s:int(richness[sa.index(s)]))
selected=[sample_order[i] for i in [0,len(sample_order)//2,-1]]
cost=[]
for s in selected:
    for rep in range(3):
        for mode in ['dense','compressed']:
            for method,fn in [('mc',mc_shapley),('pccv',cv_shapley)]:
                t0=time.perf_counter();game=BenchGame(sa.index(s),'ko02020',mode)
                phi=fn(game,game.m,32,88110+rep)[0]
                elapsed=time.perf_counter()-t0
                cost.append({'sample_id':s,'richness':int(richness[sa.index(s)]),'n_carriers':game.m,'mode':mode,'method':method,
                             'rep':rep,'query_rows':game.calls,'reference_calls':1,'seconds':elapsed,'batch_size':4,
                             'sum_attribution':phi.sum()})
                write_csv('actual_cost_2x2.csv',cost)
                print('cost',s,mode,method,rep,elapsed,flush=True)
dump('compute_environment.json',{'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,
      'cpu':platform.processor(),'threads':torch.get_num_threads(),'logical_cores':os.cpu_count(),
      'timing_policy':'serial after other experiment processes finish; warmup and five medians for single queries; three repetitions for end-to-end; identical batch size 4'})

# Normal entry points, batch size 32, on a richness-median full reference case.
from estimators import estimate
reference_files=list((OUT/'full').glob('*.npz'))
reference_files.sort(key=lambda path:int(richness[sa.index(str(np.load(path)['sample_id']))]))
reference_data=np.load(reference_files[len(reference_files)//2])
s=str(reference_data['sample_id']);pid=str(reference_data['pathway_id']);g=sa.index(s);k=pa.index(pid)
ids,x,c=compressed_input(g,A,Z);players=np.flatnonzero(F[ids,k]>0);m=len(players)
truth=reference_data['references'].mean(0);den=max(np.abs(truth).sum(),1e-12)
normal_cost=[]
for budget in [16,32,64]:
    for method in ['mc','pccv','leverage','oddshap','regmsr_tree','regmsr_linear']:
        # Warm model kernels and package-specific code outside measured repetitions.
        game=DeletionGame(net,x,c,k,players)
        estimate(method,game,m,budget,87600)
        for rep in range(3):
            game=DeletionGame(net,x,c,k,players)
            phi,info=estimate(method,game,m,budget,87601+rep)
            normal_cost.append({'sample_id':s,'pathway_id':pid,'n_carriers':m,'budget':budget,'method':method,'rep':rep,
                                'nl1_vs_reference':np.abs(phi-truth).sum()/den,'normal_entry_batch_size':32,**info})
            write_csv('serial_recent_method_costs.csv',normal_cost)
        print('serial method cost',s,pid,budget,method,flush=True)
print('DONE compute',flush=True)
