"""Settings shared by every screening sweep."""

FIXED = {
    'Protocol': 'screening',          # fold 1, first window, validation stocks only
    'Training episode length': 63,    # one quarter
    'Rollout steps': 252,             # per stock: 4 episodes per update
    'Batch size': 256,
    'Epochs': 10,                     # held fixed (Exp. 1 design)
    'Clip range': 0.2,                # held fixed (Exp. 1 design)
    # the same training budget for every configuration (about 200 updates at
    # 252 rollout steps x ~26 training stocks)
    'Total timesteps': 1_300_000,
}

# training seeds every screening config runs
SEEDS = {'Training seeds': [0, 1, 2]}
