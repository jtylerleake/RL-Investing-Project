"""Load saved experiment outputs for reporting.

Layout (see src/experiments/tracking.py for the per-cell files)::

    experiments/<base>/sweeps/<sweep>/<variant>/analysis/seed_<s>/fold_<f>_window_<w>/
    experiments/<base>/final/analysis/seed_<s>/fold_<f>_window_<w>/

A sweep's variants are named by ``sweeps.grid``: ``<factor>-<level>`` joined
by ``_`` (``arch-large_lr-1e-4``), so the factors and their level order come
from the sweep definition.
"""

import glob
import json
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd

from src.experiments.sweeps import STAGES, final_root, load_best, load_final, load_sweep, sweep_root

BASE = 'Large-Cap'
CELL_DIR = re.compile(r'seed_(\d+)[\\/]fold_(\d+)_window_(\d+)$')


@dataclass
class Stage:
    """One experiment stage: a sweep (factors x levels) or the final run."""
    key: str                                   # 'exp1a', ..., 'final'
    root: str                                  # directory holding the variants / analysis
    sweep: Optional[str] = None                # sweep module name; None for final
    factors: List[str] = field(default_factory=list)
    levels: Dict[str, List[str]] = field(default_factory=dict)   # factor -> ordered levels
    variants: Dict[str, Dict[str, str]] = field(default_factory=dict)  # variant -> {factor: level}
    winner: Optional[str] = None

    @property
    def is_final(self) -> bool:
        return self.sweep is None


def parse_variant(name: str) -> Dict[str, str]:
    """``'arch-large_lr-1e-4'`` -> ``{'arch': 'large', 'lr': '1e-4'}``."""
    return dict(part.split('-', 1) for part in name.split('_'))


def load_stage(key: str, base: str = BASE) -> Stage:
    if key not in STAGES:
        raise ValueError(f"unknown stage {key!r}; one of {list(STAGES)}")
    sweep = STAGES[key]
    if sweep is None:
        return Stage(key=key, root=final_root(base, load_final(key).get('name', 'final')))
    definition = load_sweep(sweep)
    variants = {v: parse_variant(v) for v in definition['variants']}
    factors = list(next(iter(variants.values())))
    levels = {f: list(dict.fromkeys(v[f] for v in variants.values())) for f in factors}
    best = load_best(base, sweep)
    return Stage(key=key, root=sweep_root(base, sweep), sweep=sweep, factors=factors,
                 levels=levels, variants=variants, winner=best and best.get('winner'))


def cell_dirs(analysis_root: str) -> List[Dict]:
    """``[{'seed', 'fold', 'window', 'path'}]`` under one ``analysis`` folder."""
    cells = []
    for path in sorted(glob.glob(os.path.join(analysis_root, 'seed_*', 'fold_*_window_*'))):
        match = CELL_DIR.search(path)
        if match:
            seed, fold, window = map(int, match.groups())
            cells.append({'seed': seed, 'fold': fold, 'window': window, 'path': path})
    return cells


def stage_cells(stage: Stage) -> List[Dict]:
    """Every cell of the stage, with ``variant`` (None for the final run)."""
    if stage.is_final:
        return [{**c, 'variant': None} for c in cell_dirs(os.path.join(stage.root, 'analysis'))]
    cells = []
    for variant in stage.variants:
        for c in cell_dirs(os.path.join(stage.root, variant, 'analysis')):
            cells.append({**c, 'variant': variant})
    return cells


def load_training_logs(stage: Stage) -> pd.DataFrame:
    """All ``training_log.csv`` rows of the stage, one row per (cell, update),
    with ``variant``, ``seed``, ``fold``, ``window`` and one column per factor.
    Cells without a log (not trained yet) are skipped."""
    frames = []
    for cell in stage_cells(stage):
        path = os.path.join(cell['path'], 'training_log.csv')
        if not os.path.isfile(path):
            continue
        df = pd.read_csv(path)
        for key in ('variant', 'seed', 'fold', 'window'):
            df[key] = cell[key]
        for factor, level in (stage.variants.get(cell['variant']) or {}).items():
            df[factor] = level
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def load_meta(cell_path: str) -> Dict:
    with open(os.path.join(cell_path, 'meta.json'), encoding='utf-8') as f:
        return json.load(f)
