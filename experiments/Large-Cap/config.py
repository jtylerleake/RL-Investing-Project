
import os
current_directory = os.path.dirname(os.path.abspath(__file__))
experiment_name = os.path.basename(current_directory)


EXPERIMENT_CONFIG = {
    
    'Experiment name': experiment_name,
    # stock splits (folds, validation stocks); the same for every training seed
    'Random seed': 42,
    # the whole experiment is repeated once per training seed (network init,
    # episode starts, action sampling); results go to seed_<s>/ subdirectories
    'Training seeds': [0, 1, 2],
    
    # Model and results save paths
    'Numeric agent save path': f"./experiments/{experiment_name}/numeric_models", 
    'Results save path': f"./experiments/{experiment_name}/aggregated_statistics", 
    'Portfolio factors save path': f"./experiments/{experiment_name}/portfolio_factors", 
    # data for the statistical analysis (see src/experiments/tracking.py)
    'Analysis save path': f"./experiments/{experiment_name}/analysis",
    # validation-stock dates whose policy is probed after every update (x2 positions)
    'Probe ticks': 2048,
    # raw rollout arrays per update (rewards, advantages, values, ...); large
    'Log rollout arrays': True,
    # also score every checkpoint on the test stocks at inference (full
    # protocol; validation scores are always logged)
    'Log checkpoint curves': True,
    
    # -------------------------------------------------------------------------
    # Hyperparameters (hardcoded from hyperparam tuning)
    # -------------------------------------------------------------------------
    
    # target allocations the agent can choose (fraction of the portfolio in
    # the stock); must run from 0.0 to 1.0. [0.0, 1.0] = binary cash/long
    'Allocation levels': [0.0, 1.0],
    # training reward: 'excess log return' = portfolio log return minus the
    # stock's (buy-and-hold earns 0); 'log return' = absolute
    'Reward': 'excess log return',
    'Deterministic' : True,
    # torch device; MLP PPO runs faster on CPU (use parallel workers instead)
    'Device': 'cpu',
    # save a checkpoint every N PPO updates (one update per rollout); the
    # final model is always saved too
    'Checkpoint frequency': 1,
    
    'Numeric agent hyperparameters': {
        # hidden layers of the policy and value MLPs (separate weights)
        'Net arch': [64, 64],
        # Stable-Baselines3 PPO defaults; the sweeps in experiments/sweeps/
        # override these settings
        "Learning rate": 3e-4,
        "Batch size": 256,
        "Rollout steps": 252,
        "Gamma": 0.99,
        "GAE lambda": 0.95,
        "Clip range": 0.2,
        "Entropy coefficient": 0.01,
        "VF coefficient": 0.5,
        "Max grad norm": 0.5,
        "Epochs": 10,
        "Total timesteps": 1_300_000
    },
    
    # -------------------------------------------------------------------------
    # Experiment Design
    # -------------------------------------------------------------------------
    
    'K folds': 3,
    'Stratification type': 'random',
    
    # validation: this fraction of each fold's training stocks is held out
    # and used to pick checkpoints over the training period
    'Validation stock ratio': 0.20,

    # walk-forward windows in calendar years, anchored to 'End date': the
    # last evaluation period ends on the end date, earlier ones step back by
    # 'Evaluation years' (back to back, no overlap), and each is preceded by
    # 'Training years' of training. Only the latest 'Walk-forward windows'
    # windows are used; data before the first one is unused.
    'Training years': 10,
    'Evaluation years': 2,
    'Walk-forward windows': 3,

    # training episodes start on a random (seeded) date in the training
    # period and run this many trading days; validation and evaluation
    # always run once over their whole period
    'Training episode length': 63,
    
    # -------------------------------------------------------------------------
    # Dataset
    # -------------------------------------------------------------------------
    
    # Time and frequency attributes
    'Start date': '2004-12-30',
    'End date': '2024-12-30',
    'Update frequency': '1d',
    
    # Features / target
    # stationary features (see src/pipeline/features.py), z-scored on each
    # window's training period
    'Features': ['Return', 'Return 5d', 'Return 20d', 'Close/SMA', 'Range', 'Close/Open',
                 'RSI scaled', 'Volume/avg'],
    'Feature scaling': 'zscore',
    'Target': 'Close',
    'Observation window': 14, 
    'SMA periods': 20,
    'RSI periods': 14,
    
    'Tickers' : ['AZO', 'CI', 'EMR', 'RCL', 'AEP', 'TRV', 'WMB', 'PWR', 'AMT', 'CDNS', 'GD', 'MMC', 'NEM', 'ORLY', 'SO', 'TT', 'DHR', 'GILD', 'HON', 'PLD', 'SYK', 'TXN', 'ABT', 'AMAT', 'AMGN', 'CAT', 'DIS', 'GS', 'T', 'TMO', 'AAPL', 'BRK.B', 'MU', 'ORCL', 'WFC', 'WMT', 'MAR', 'REGN', 'MCK', 'PH', 'KLAC', 'ETN', 'SPGI', 'UNP', 'MS', 'RTX', 'HD', 'PG', 'MSFT', 'JNJ']

}

