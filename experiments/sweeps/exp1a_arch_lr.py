"""Exp. 1, stage a: MLP architecture x learning rate (n_steps fixed at 252).

9 configs x 3 seeds = 27 trainings. Pick the best architecture for stage b
(exp1b_lr_nsteps) from the validation scores in sweep_summary.csv.
"""

from experiments.sweeps._common import FIXED, SEEDS
from src.experiments.sweeps import grid

SWEEP = {
    'base': 'Large-Cap',
    'description': 'Exp. 1a: depth/width x learning rate',
    'fixed': {**FIXED, **SEEDS},
    'variants': grid(
        arch={'small': {'Net arch': [64, 64]},
              'medium': {'Net arch': [128, 128]},
              'large': {'Net arch': [256, 256, 256]}},
        lr={'1e-4': {'Learning rate': 1e-4},
            '3e-4': {'Learning rate': 3e-4},
            '1e-3': {'Learning rate': 1e-3}},
    ),
}
