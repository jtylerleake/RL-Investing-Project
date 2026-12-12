"""The final run: the last sweep's winner, trained and evaluated with the full
protocol (3 folds x 3 walk-forward windows x 3 seeds = 27 cells) on test data.

Run with ``python main.py final``. Inherits exp2_horizon's winner (its
best.json ``carry``); set ``manual_carry`` to override.
"""

from experiments.sweeps._common import FIXED, SEEDS

FINAL = {
    'base': 'Large-Cap',
    'after': 'exp2_horizon',
    'manual_carry': None,
    'fixed': {**{k: v for k, v in FIXED.items() if k != 'Protocol'}, **SEEDS, 'Protocol': 'full'},
}
