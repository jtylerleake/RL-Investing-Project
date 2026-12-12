"""The final run for the redesigned (sequential) environment: exp3's winner,
trained and evaluated with the full protocol (3 folds x 3 walk-forward
windows x 3 seeds = 27 cells) on test data.

Run with ``python main.py final final3``.
Uses exp3_sequential's fixed settings (10 bp costs, log-return reward,
drawdown observed, 252-day episodes, late validation: the last 2 training
years of each window) and its winner (``best.json`` ``carry``: gamma and
drawdown penalty on top of exp1b's recipe). Outputs go to
``experiments/Large-Cap/final_exp3/``, separate from ``final`` (the
Experiment 2 recipe).
"""

from experiments.sweeps.exp3_sequential import SWEEP as EXP3

FINAL = {
    'base': 'Large-Cap',
    'name': 'final_exp3',
    'after': 'exp3_sequential',
    'manual_carry': None,
    'fixed': {**EXP3['fixed'], 'Protocol': 'full'},
}
