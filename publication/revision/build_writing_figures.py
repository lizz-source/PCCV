"""Publication-sized copies of the frozen evidence plots; data are unchanged."""
from pathlib import Path
import hashlib, json, sys

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT.parents[1] / 'revision'
OUT = EVIDENCE / 'out'
# Use the declared installed dependencies.
import numpy as np
import pandas as pd

source = EVIDENCE / 'src/make_figures.py'
code = source.read_text(encoding='utf-8').replace('from boot import *', '')
changes = {
    "'font.size':10": "'font.size':14.5",
    "'savefig.dpi':300": "'savefig.dpi':600",
    "'axes.labelsize':11": "'axes.labelsize':14.5",
    'figsize=(10,7)': 'figsize=(10,7.8)',
    'figsize=(11,7)': 'figsize=(11,7.8)',
    'figsize=(10,4)': 'figsize=(10,4.8)',
    'figsize=(12,4)': 'figsize=(12,4.8)',
    'Median game-mean normalized L1 error': 'Normalized L1 error',
    'Case-mean normalized L1 error': 'Normalized L1 error',
    "f'{m} carriers, budget {budget}; {g.case_id.nunique()} subgames'": "f'{m} carriers, budget {budget}\\n{g.case_id.nunique()} subgames'",
    'Dots are case means; bars are medians': 'Case means and medians',
    'Dense / compressed inference time': 'CPU inference speedup',
    '60 communities; identical parameters': '60 communities',
    'Test Bray–Curtis dissimilarity': 'Test Bray–Curtis error',
    'Median top-5 Jaccard overlap': 'Top-5 Jaccard overlap',
    'Three training seeds; internal split': 'Internal split: three seeds',
    'Baseline and outcome sensitivity': 'Baseline and outcome sensitivity',
}
for old, new in changes.items():
    if old == new:
        continue
    assert old in code, old
    code = code.replace(old, new)

exec(compile(code, str(source), 'exec'))
(ROOT / 'figure_style_provenance.json').write_text(json.dumps({
    'source_script': str(source),
    'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
    'changes': changes,
    'data_changed': False,
    'frozen_evidence_directory_modified': False,
    'numeric_summary_source': str(OUT),
}, ensure_ascii=False, indent=2), encoding='utf-8')
