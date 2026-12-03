# -*- coding: utf-8 -*-
"""Shared bootstrap for revision analyses.

Adds the author's vendored runtime and the frozen repository src to sys.path,
and points every output into revision_20261117/work/out so the frozen
repository is never written to.
"""
import os, sys, json, csv
from pathlib import Path

HERE = Path(__file__).resolve().parent           # revision_20261117/work/analysis
WORK = HERE.parent
PROJ = WORK
ROOT_DIR = WORK.parent
REPO = ROOT_DIR / 'base'
VENDOR = ROOT_DIR / 'vendor'

OUT = WORK / 'reused_evidence'
OUT.mkdir(parents=True, exist_ok=True)

# Scratch root used to redirect common.ROOT, so helpers that write into
# ROOT/results (load_data, table, dump) never touch the frozen repository.
SCRATCH = OUT / '_scratch'
(SCRATCH / 'results').mkdir(parents=True, exist_ok=True)
(SCRATCH / 'runtime_tmp').mkdir(parents=True, exist_ok=True)


def redirect_root(common_module):
    """Point common.ROOT at the scratch tree; returns the previous value."""
    prev = common_module.ROOT
    common_module.ROOT = SCRATCH
    return prev

for p in (str(VENDOR), str(REPO / 'src')):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault('MPLCONFIGDIR', str(WORK / 'runtime_tmp' / 'mpl'))
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')

import numpy as np
import pandas as pd
import torch

torch.set_num_threads(2)

DATA = REPO / 'inputs'
RESULTS = REPO / 'results'


def write_csv(name, rows, fieldnames=None):
    rows = list(rows)
    if not rows:
        print('WARN empty table', name)
        return None
    p = OUT / name
    p.parent.mkdir(parents=True, exist_ok=True)
    fn = fieldnames or list(rows[0])
    with p.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fn)
        w.writeheader()
        w.writerows(rows)
    print('wrote', p, len(rows), 'rows')
    return p


def write_json(name, obj):
    p = OUT / name
    p.parent.mkdir(parents=True, exist_ok=True)

    def conv(v):
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, (np.floating, np.integer)):
            return v.item()
        raise TypeError(repr(v))

    def scrub(v):
        if isinstance(v, float):
            return None if (v != v or v in (float('inf'), float('-inf'))) else v
        if isinstance(v, dict):
            return {k: scrub(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [scrub(x) for x in v]
        return v

    p.write_text(json.dumps(scrub(obj), ensure_ascii=False, indent=2, allow_nan=False, default=conv),
                 encoding='utf-8')
    print('wrote', p)
    return p


def scaler_z(rep):
    """Training-fitted standardized annotation matrix for a representation."""
    with np.load(RESULTS / f'{rep}_features_scaler.npz') as d:
        return d['Z']
