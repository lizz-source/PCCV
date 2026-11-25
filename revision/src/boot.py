"""Read frozen submission inputs and write only to the revision directory."""
from pathlib import Path
import os, sys, json, time, hashlib

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent
default_repo = ROOT / 'frozen_submission'
REPO = Path(os.environ.get('PCCV_BASE_REPO', str(default_repo)))
PREV = ROOT / 'reused_evidence'
OUT = ROOT / 'out'
for name in ('out', 'logs', 'cache', 'figures', 'tables'):
    (ROOT / name).mkdir(exist_ok=True)
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['MPLCONFIGDIR'] = str(ROOT / 'cache' / 'mpl')
for folder in (REPO / 'src', ROOT / 'external' / 'deps'):
    sys.path.insert(0, str(folder))
import numpy as np
import pandas as pd
import torch
torch.set_num_threads(2)
import common
common.ROOT = ROOT / 'cache'
(common.ROOT / 'results').mkdir(parents=True, exist_ok=True)
from common import Frozen, DeletionGame, compressed_input, enumerate_masks, exact_shapley, mc_shapley
from cv_shapley import cv_shapley

def write_csv(name, rows):
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    dest = OUT / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(dest, index=False, encoding='utf-8-sig')

def dump(name, value):
    dest = OUT / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=lambda x: x.item() if isinstance(x, np.generic) else x.tolist()), encoding='utf-8')

def dataset():
    sp, sa, pa, A, F, _ = common.load_data()
    Z = np.load(REPO / 'results' / 'annotation_features_scaler.npz')['Z']
    return sp, sa, pa, A, F, Z

def model(seed=11):
    net = Frozen()
    net.load_state_dict(torch.load(REPO / 'results' / f'annotation_seed{seed}.pth', map_location='cpu', weights_only=True))
    net.eval()
    for p in net.parameters(): p.requires_grad_(False)
    return net

def bootstrap(values, seed=20261123, draws=10000):
    values = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    b = values[rng.integers(len(values), size=(draws, len(values)))].mean(1)
    return float(values.mean()), float(np.quantile(b, .025)), float(np.quantile(b, .975))
