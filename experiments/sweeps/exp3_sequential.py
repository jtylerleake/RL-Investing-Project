"""Exp. 3: a sequential version of the problem (transaction costs and a
drawdown penalty), with out-of-time validation.

Without fees, and with prices the agent can't move, today's action only
affects today's reward: the original task is a contextual bandit, so gamma
and GAE lambda could only add noise. Here
switching costs 10 bp of the amount traded, and with ``Drawdown penalty`` k
the reward also loses k x (new drawdown), where the drawdown is
log(peak / value) within the episode and is part of the observation. Both
make the allocation held and the drawdown carry over to later rewards.

The reward is the agent's own log return after costs (not the excess over
buy-and-hold) minus the penalty. Episodes last a year (252 days) so
drawdowns can develop. Validation is out of time: training uses 2009-2016,
checkpoints are scored on the validation stocks over 2017-2018 by the
penalized log return (after costs, minus k x new drawdown: the training
objective). Configs are compared on log return after costs, with Sharpe
and max drawdown alongside (the sweep summary).

Questions: does gamma 0.9 beat gamma 0 (is the task now sequential)? Does
k > 0 cut drawdown without losing Sharpe? 2 gammas x 3 penalties = 6 configs
x 3 seeds = 18 trainings, on exp1b_lr_nsteps's winner (3x256, lr 1e-4,
1008-step rollouts). Its final run is ``python main.py final final3``; ``python main.py final``
runs the Experiment 2 recipe. Cost and penalties are fixed in advance, not tuned.
"""

from experiments.sweeps._common import FIXED, SEEDS
from src.experiments.sweeps import grid

SWEEP = {
    'base': 'Large-Cap',
    'description': 'Exp. 3: gamma 0 / 0.9 x drawdown penalty 0 / 0.5 / 2, 10 bp costs, late validation',
    'after': 'exp1b_lr_nsteps',
    'manual_carry': None,
    'fixed': {**FIXED, **SEEDS, 'GAE lambda': 0.95,
              'Training episode length': 252,
              'Reward': 'log return',
              'Transaction cost': 0.001,
              'Observe drawdown': True,
              'Validation period': 'late',
              'Late validation years': 2},
    'variants': grid(
        gamma={'0': {'Gamma': 0.0},
               '0.9': {'Gamma': 0.9}},
        penalty={'0': {'Drawdown penalty': 0.0},
                 '0.5': {'Drawdown penalty': 0.5},
                 '2': {'Drawdown penalty': 2.0}},
    ),
}
