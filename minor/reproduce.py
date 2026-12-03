"""Run verification or reproduction in a new folder, preserving the delivered evidence."""
from pathlib import Path
import argparse,datetime,hashlib,csv,shutil,subprocess,sys

ROOT=Path(__file__).resolve().parent

def inspect():
    manifest=ROOT/'MANIFEST.csv'
    if not manifest.exists():
        manifest=ROOT/'foundation/MANIFEST.csv';base=ROOT/'foundation'
    else:base=ROOT
    with manifest.open(encoding='utf-8-sig',newline='') as handle:
        rows=list(csv.DictReader(handle))
    for row in rows:
        path=base/row['file']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256'],str(path)
    print(f'PASS: {len(rows)} file hashes matched. No scientific computations were rerun.')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['inspect','verify','summarize','fresh-control','fresh-neural'])
    parser.add_argument('--neural-spotcheck',action='store_true',help='Re-evaluate 774 neural rows after cached verification.')
    args=parser.parse_args()
    if args.mode=='inspect':inspect();return
    tag=datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out=ROOT/'cache'/f'{args.mode}_{tag}';out.mkdir(parents=True,exist_ok=False)
    for name in ['src','foundation','protocol','audit']:
        shutil.copytree(ROOT/name,out/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    ignored=[]
    if args.mode=='fresh-control':ignored=['control_runs','control_vectors','control_comparison_runs.csv']
    if args.mode=='fresh-neural':ignored=['common_schedule','common_schedule_runs.csv','common_schedule_actual_queries.csv','common_schedule_run_log_current.csv']
    shutil.copytree(ROOT/'results',out/'results',ignore=shutil.ignore_patterns(*ignored))
    print('Reproduction directory:',out,flush=True)
    def run(name,*options):subprocess.run([sys.executable,str(out/'src'/name),*options],cwd=out,check=True)
    if args.mode=='fresh-control':run('control_comparison.py')
    if args.mode=='fresh-neural':
        run('common_schedule.py')
        # Serial: do not start the two timing series or other jobs concurrently.
        run('neural_timing.py');run('neural_timing.py','--counterbalanced')
    if args.mode in ['verify','fresh-control','fresh-neural']:
        run('verify_results.py');run('check_scale_limits.py')
    if args.neural_spotcheck:run('check_neural_cache.py')
    if args.mode in ['summarize','fresh-control','fresh-neural']:
        run('analyze_results.py');run('make_figures.py')
        if args.mode!='fresh-neural' and (out/'src/build_result_report.py').exists():run('build_result_report.py')
        else:print('Fresh timing/stability outputs require interpretation; the historical Chinese narrative is not regenerated from changed measurements.')
    print('Completed. Original delivered results have not been overwritten.',flush=True)

if __name__=='__main__':main()
