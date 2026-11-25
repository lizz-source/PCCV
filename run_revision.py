"""Run the revision analyses in an isolated copy of the distributed release."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,csv,json,os,platform,shutil,subprocess,sys,time

ROOT=Path(__file__).resolve().parent

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=['verify','reproduce','retrain'],default='verify')
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--external-dir',type=Path,help='Existing locked OddSHAP and RegressionMSR source setup, copied into the run.')
    args=parser.parse_args()
    if args.mode!='verify' and os.name!='nt':
        parser.error('The full timing workflow uses Windows memory APIs. On other platforms run the numerical stages individually; see docs/REPRODUCIBILITY.md.')
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    work=(args.output_dir or ROOT/'runs'/(args.mode+'_'+stamp)).resolve()
    if work==ROOT or ROOT.is_relative_to(work)or(work.is_relative_to(ROOT)and not work.is_relative_to(ROOT/'runs')):
        raise ValueError('Use a new directory under runs or a separate empty directory outside the repository.')
    if work.exists()and any(work.iterdir()):raise FileExistsError('Output directory must be empty: '+str(work))
    subprocess.run([sys.executable,str(ROOT/'scripts/check_release.py')],check=True,cwd=ROOT)
    work.mkdir(parents=True,exist_ok=True)
    for name in ['base','revision','publication']:
        shutil.copytree(ROOT/name,work/name,ignore=shutil.ignore_patterns('__pycache__','runs','runtime_tmp','cache','logs','external'),dirs_exist_ok=True)
    logs=work/'logs';logs.mkdir();temp=work/'runtime_tmp';temp.mkdir()
    env=os.environ.copy();env.update(PYTHONDONTWRITEBYTECODE='1',TEMP=str(temp),TMP=str(temp),MPLCONFIGDIR=str(temp/'mpl'),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    env.pop('PCCV_BASE_REPO',None)
    stages=[];start=time.perf_counter()
    def run(relative,*extra):
        print('RUN',relative,*extra,flush=True);before=time.perf_counter()
        path=work/relative;log=logs/(f'{len(stages)+1:02d}_'+path.stem+'.log')
        with log.open('w',encoding='utf-8')as stream:
            result=subprocess.run([sys.executable,str(path),*extra],cwd=path.parent,env=env,stdout=stream,stderr=subprocess.STDOUT)
        stages.append({'script':relative,'arguments':list(extra),'exit_code':result.returncode,'seconds':time.perf_counter()-before})
        if result.returncode:
            print('\n'.join(log.read_text(encoding='utf-8',errors='replace').splitlines()[-35:]),file=sys.stderr)
            raise RuntimeError('Stage failed; inspect '+str(log))
    if args.mode!='verify':
        if args.external_dir:
            source=args.external_dir.resolve()
            if not(source/'oddshap').is_dir()or not(source/'regressionMSR').is_dir():raise ValueError('External directory must contain both locked author source folders.')
            shutil.copytree(source,work/'revision/external',dirs_exist_ok=True,ignore=shutil.ignore_patterns('deps','__pycache__','.git'))
        else:
            local=ROOT/'revision/external'
            if local.is_dir():shutil.copytree(local,work/'revision/external',dirs_exist_ok=True,ignore=shutil.ignore_patterns('deps','__pycache__','.git'))
        run('revision/src/download_external.py',*(['--build-windows']if os.name=='nt'else []))
        if os.name!='nt':
            extension=work/'revision/external/oddshap/src/oddshap/interventional'
            # The upstream setup script controls its own platform build.
            setup=work/'revision/external/oddshap/setup.py'
            if setup.is_file():run('revision/external/oddshap/setup.py','build_ext','--inplace')
        if args.mode=='retrain':
            run('base/run_pipeline.py','--mode','retrain')
            baseline_runs=sorted((work/'base/runs').glob('retrain_*'))
            baseline=baseline_runs[-1]
            for name in ['inputs','results','study_holdout','replay']:
                shutil.copytree(baseline/name,work/'base'/name,dirs_exist_ok=True)
            shutil.copytree(work/'base',work/'revision/frozen_submission',ignore=shutil.ignore_patterns('runs','publication','verification','__pycache__','runtime_tmp','logs'),dirs_exist_ok=True)
            model_dir=work/'revision/reused_evidence/models'
            if model_dir.exists():shutil.rmtree(model_dir)
            run('revision/initial_scripts/a1_train_representations.py')
            run('revision/initial_scripts/a6_baselines.py')
            run('revision/initial_scripts/a8_replication.py')
            run('revision/initial_scripts/a8c_cross_seed.py')
            for p in(work/'revision/out/holdouts').rglob('*.pth'):p.unlink()
            run('revision/src/train_holdouts.py','--rank','1')
            run('revision/src/train_holdouts.py','--rank','2')
        # Only task-owned run copies are reset. Frozen release files are untouched.
        out=work/'revision/out'
        for name in ['exact','full','full_recent','comparisons']:
            p=out/name
            if p.exists():shutil.rmtree(p)
        run('revision/src/real_references.py','--part','exact')
        run('revision/src/real_references.py','--part','full')
        run('revision/src/real_references.py','--part','null')
        run('revision/src/compare.py','--part','certify')
        run('revision/src/compare.py','--part','controlled')
        run('revision/src/compare.py','--part','real')
        for name in ['compare_full','replay_and_nulls','poly_rank_audit','ablation','cubic_structure','audits','holdout_explanations','summarize','matched_stability','balanced_contexts','compute_benchmarks']:
            run('revision/src/'+name+'.py')
    run('revision/src/verify_evidence.py')
    # These baseline tests independently check exact sums, nulls, query budgets
    # and dense/grouped probabilities; all write paths remain in this run copy.
    log=logs/'baseline_unit_tests.log'
    with log.open('w',encoding='utf-8')as stream:
        test=subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-v'],cwd=work/'base',env=env,stdout=stream,stderr=subprocess.STDOUT)
    if test.returncode:raise RuntimeError('Baseline numerical tests failed; inspect '+str(log))
    def rows(name):
        with(work/'revision/out'/name).open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
    models=rows('model_reload_verification.csv');exact=rows('exact_reference_verification.csv')
    assert len(models)==60 and len(exact)==318
    assert max(float(r['max_phi_difference'])for r in exact)<1e-10
    report={'all_pass':True,'mode':args.mode,'checkpoint_objects_reloaded':len(models),'exact_references_recomputed':len(exact),'max_exact_reference_difference':max(float(r['max_phi_difference'])for r in exact),'baseline_tests_pass':True,'reference_release_modified':False,'full_pipeline_rerun':args.mode!='verify','real_models_retrained':args.mode=='retrain','elapsed_seconds':time.perf_counter()-start,'python':platform.python_version(),'platform':platform.platform(),'stages':stages,'scope':'Numerical verification in the executing environment; not a claim of clean-machine installation or biological validation.'}
    (work/'run_summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('PASS '+str(work/'run_summary.json'),flush=True)
if __name__=='__main__':main()
