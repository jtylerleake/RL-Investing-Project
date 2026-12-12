"""Exp. 2: horizon. Discount factor x GAE lambda x training episode length,
with Exp. 1's architecture, learning rate and rollout steps.

27 configs x 3 seeds = 81 trainings. gamma 0.95 / 0.99 / 0.997 is a horizon
of roughly 20 / 100 / 333 trading days (1 / (1 - gamma)).

Inherits exp1b_lr_nsteps's winner (its best.json ``carry``: architecture,
learning rate, rollout steps, checkpoint frequency). Set ``manual_carry`` to
override.
"""

from experiments.sweeps._common import FIXED, SEEDS
from src.experiments.sweeps import grid

SWEEP = {
    'base': 'Large-Cap',
    'description': 'Exp. 2: gamma x GAE lambda x episode length',
    'after': 'exp1b_lr_nsteps',
    'manual_carry': None,
    'fixed': {**FIXED, **SEEDS},
    'variants': grid(
        gamma={'0.95': {'Gamma': 0.95},
               '0.99': {'Gamma': 0.99},
               '0.997': {'Gamma': 0.997}},
        lam={'0.8': {'GAE lambda': 0.8},
             '0.95': {'GAE lambda': 0.95},
             '0.99': {'GAE lambda': 0.99}},
        eplen={'21': {'Training episode length': 21},
               '63': {'Training episode length': 63},
               '252': {'Training episode length': 252}},
    ),
}
