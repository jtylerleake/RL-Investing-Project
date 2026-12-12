"""Exp. 1, stage b: learning rate x rollout steps at the best architecture
from stage a.

9 configs x 3 seeds = 27 trainings. At the fixed budget, n_steps 63 / 252 /
1008 per stock means about 4x / 1x / 0.25x as many updates as the default.

Inherits exp1a_arch_lr's winner (its best.json ``carry``: architecture and
learning rate; the learning rate is overridden by the variants here). Set
``manual_carry`` to override, e.g. ``{'Net arch': [128, 128]}``.
"""

from experiments.sweeps._common import FIXED, SEEDS
from src.experiments.sweeps import grid

SWEEP = {
    'base': 'Large-Cap',
    'description': 'Exp. 1b: learning rate x rollout steps (best architecture)',
    'after': 'exp1a_arch_lr',
    'manual_carry': None,
    'fixed': {**FIXED, **SEEDS},
    'variants': grid(
        lr={'1e-4': {'Learning rate': 1e-4},
            '3e-4': {'Learning rate': 3e-4},
            '1e-3': {'Learning rate': 1e-3}},
        # checkpoint every 4 updates at n_steps 63 (= every 252 steps per stock,
        # like n_steps 252), so the small-rollout variants don't save and score
        # 4x as many checkpoints; at 1008 every update is already coarser
        nsteps={'63': {'Rollout steps': 63, 'Checkpoint frequency': 4},
                '252': {'Rollout steps': 252, 'Checkpoint frequency': 1},
                '1008': {'Rollout steps': 1008, 'Checkpoint frequency': 1}},
    ),
}
