<<<<<<< HEAD
"""Verify the complementary code/data release using only Python's standard library."""
from pathlib import Path,PurePosixPath
import ast,csv,hashlib,json
ROOT=Path(__file__).resolve().parents[1]
def main():
    counts={}
    for name in ['DATA_MANIFEST.csv','SOURCE_MANIFEST.csv','RELEASE_MANIFEST.csv']:
        with(ROOT/name).open(encoding='utf-8-sig',newline='')as f:records=list(csv.DictReader(f))
        for r in records:
            rel=PurePosixPath(r['file'])
            assert not rel.is_absolute()and'..'not in rel.parts and':'not in r['file']
            p=ROOT.joinpath(*rel.parts);assert p.is_file(),r['file']
            assert p.stat().st_size==int(r['bytes']),r['file']
            assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256'],r['file']
        counts[name]=len(records)
    for directory in ['base/src','revision/src','revision/initial_scripts','publication','minor/src']:
        for p in(ROOT/directory).rglob('*.py'):
            ast.parse(p.read_text(encoding='utf-8-sig'),filename=str(p.relative_to(ROOT)))
    assert len(list((ROOT/'revision/out/exact').glob('*.npz')))==318
    assert len(list((ROOT/'revision/out/full').glob('*.npz')))==18
    assert len(list((ROOT/'publication/figures').glob('Figure_*.png')))==11
    with(ROOT/'revision/out/all_comparisons.csv').open(encoding='utf-8-sig',newline='')as f:rows=list(csv.DictReader(f))
    assert len(rows)==15972 and len({r['case_id']for r in rows})==178
    assert all(r['status']=='ok'and float(r['calls'])<=float(r['budget_ceiling'])for r in rows)
    
    with(ROOT/'minor/results/control_comparison_runs.csv').open(encoding='utf-8-sig',newline='')as f:minor_rows=list(csv.DictReader(f))
    assert len(minor_rows)==10260
    with(ROOT/'minor/results/common_schedule_runs.csv').open(encoding='utf-8-sig',newline='')as f:common_rows=list(csv.DictReader(f))
    assert len(common_rows)==216
    print(json.dumps({'minor_control_records':len(minor_rows),'minor_common_vectors':len(common_rows),'all_pass':True,'manifests':counts,'exact_internal_cases':318,'complete_reference_cases':18,'current_main_figures':11,'query_counted_comparison_records':len(rows)}))
if __name__=='__main__':main()
=======
"""Verify the complementary code/data release using only Python's standard library."""
from pathlib import Path,PurePosixPath
import ast,csv,hashlib,json
ROOT=Path(__file__).resolve().parents[1]
def main():
    counts={}
    for name in ['DATA_MANIFEST.csv','SOURCE_MANIFEST.csv','RELEASE_MANIFEST.csv']:
        with(ROOT/name).open(encoding='utf-8-sig',newline='')as f:records=list(csv.DictReader(f))
        for r in records:
            rel=PurePosixPath(r['file'])
            assert not rel.is_absolute()and'..'not in rel.parts and':'not in r['file']
            p=ROOT.joinpath(*rel.parts);assert p.is_file(),r['file']
            assert p.stat().st_size==int(r['bytes']),r['file']
            assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256'],r['file']
        counts[name]=len(records)
    for directory in ['base/src','revision/src','revision/initial_scripts','publication']:
        for p in(ROOT/directory).rglob('*.py'):
            ast.parse(p.read_text(encoding='utf-8-sig'),filename=str(p.relative_to(ROOT)))
    assert len(list((ROOT/'revision/out/exact').glob('*.npz')))==318
    assert len(list((ROOT/'revision/out/full').glob('*.npz')))==18
    assert len(list((ROOT/'publication/figures').glob('Figure_*.png')))==11
    with(ROOT/'revision/out/all_comparisons.csv').open(encoding='utf-8-sig',newline='')as f:rows=list(csv.DictReader(f))
    assert len(rows)==15972 and len({r['case_id']for r in rows})==178
    assert all(r['status']=='ok'and float(r['calls'])<=float(r['budget_ceiling'])for r in rows)
    print(json.dumps({'all_pass':True,'manifests':counts,'exact_internal_cases':318,'complete_reference_cases':18,'current_main_figures':11,'query_counted_comparison_records':len(rows)}))
if __name__=='__main__':main()
>>>>>>> b632070c7337c619fd48ebcaa45c2d003e6b6c54
