from pathlib import Path
import os,sys,csv,json,hashlib,time,math
W=Path(__file__).resolve().parents[1];F=W/'foundation'
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',MPLCONFIGDIR=str(W/'cache/mpl'))
sys.dont_write_bytecode=True
import numpy as np
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def savejson(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False,default=lambda x:x.item() if hasattr(x,'item') else list(x)),encoding='utf-8')
def writecsv(path,rows):
    rows=list(rows);path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if not rows:return
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
def readcsv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def array_hash(a):
    a=np.asarray(a);h=hashlib.sha256();h.update(str(a.shape).encode());h.update(str(a.dtype).encode());h.update(a.tobytes());return h.hexdigest()
def schedules(m,nperm,seed):
    rng=np.random.default_rng(seed);perms=[]
    for _ in range(nperm//2):
        p=rng.permutation(m);perms.extend([p,p[::-1]])
    perms=np.asarray(perms);masks=np.zeros((nperm*(m+1),m),dtype='float32')
    for j,p in enumerate(perms):
        for k in range(m):masks[j*(m+1)+k+1]=masks[j*(m+1)+k];masks[j*(m+1)+k+1,p[k]]=1
    return perms,masks
def probes(m,full=True):
    endpoint=np.r_[np.eye(m),1-np.eye(m),np.ones((1,m))]
    return np.r_[endpoint,np.random.default_rng(913).integers(0,2,(8,m))] if full else endpoint
def legacy():
    sys.path.insert(0,str(F/'base/src'))
    import common,cv_shapley
    common.ROOT=W/'cache';common.DATA=F/'base/inputs';(common.ROOT/'results').mkdir(parents=True,exist_ok=True)
    return common,cv_shapley.cv_shapley
def load_neural_data():
    common,_=legacy();import torch;torch.set_num_threads(2)
    sp,sa,A=common.matrix(F/'base/inputs/species_abundance.csv')
    fs,pa,fun=common.matrix(F/'base/inputs/species_function_matrix_filtered.csv');ix={s:i for i,s in enumerate(fs)}
    fun=fun[[ix[s] for s in sp]];Z=np.load(F/'base/results/annotation_features_scaler.npz')['Z']
    nets=[]
    for seed in [11,22,33]:
        net=common.Frozen();net.load_state_dict(torch.load(F/'base/results'/f'annotation_seed{seed}.pth',map_location='cpu',weights_only=True),strict=True);net.eval()
        for p in net.parameters():p.requires_grad_(False)
        nets.append(net)
    return common,torch,sp,sa,pa,A,fun,Z,nets
class PackedLookup:
    def __init__(self,masks,values):
        self.keys={b.tobytes():i for i,b in enumerate(np.packbits(np.asarray(masks,dtype=np.uint8),axis=1))};self.values=np.asarray(values,dtype=np.float64);self.calls=0;self.unique=set();self.query_seconds=0.
    def __call__(self,z):
        start=time.perf_counter();key=np.packbits(np.asarray(z,dtype=np.uint8),axis=1);self.calls+=len(key);self.unique.update(b.tobytes() for b in key)
        result=np.array([self.values[self.keys[b.tobytes()]] for b in key]);self.query_seconds+=time.perf_counter()-start;return result
class TableLookup:
    def __init__(self,values):self.values=np.asarray(values,dtype=np.float64);self.calls=0;self.unique=set();self.query_seconds=0.
    def __call__(self,z):
        start=time.perf_counter();z=np.asarray(z,dtype=np.int64);ix=z@(1<<np.arange(z.shape[1]));self.calls+=len(ix);self.unique.update(map(int,ix));out=self.values[ix].copy();self.query_seconds+=time.perf_counter()-start;return out
