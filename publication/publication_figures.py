"""Regenerate the current eleven figure assets from frozen tables; no model fitting."""
from pathlib import Path
import json,subprocess,sys,shutil
ROOT=Path(__file__).resolve().parents[1]
def main():
    # Original retained figures and the revised figures have independent,
    # explicit source paths. Legacy numbering never controls current numbering.
    for p in [ROOT/'base/publication/publication_figures.py',ROOT/'publication/revision/prepare_writing_assets.py',ROOT/'publication/revision/build_writing_figures.py']:
        subprocess.run([sys.executable,str(p)],cwd=p.parent,check=True)
    mapping=json.loads((ROOT/'publication/figure_number_map.json').read_text(encoding='utf-8'))
    for r in mapping:
        source=ROOT/r['regenerated_at'];dest=ROOT/r['file']
        assert source.is_file(),source
        for suffix in ['.png','.pdf','.svg']:
            if source.with_suffix(suffix).is_file():shutil.copy2(source.with_suffix(suffix),dest.with_suffix(suffix))
    print('Regenerated eleven figures. Rendering metadata may vary; verify the displayed data and preserve the archived publication bytes for submission.')
if __name__=='__main__':main()
