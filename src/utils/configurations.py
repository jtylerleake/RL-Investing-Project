"""Load and validate experiment configs (``experiments/<name>/config.py``)."""

import importlib.util
import os
from datetime import datetime
from typing import Any, Dict, List

PARENT_DIR = "experiments"
CONFIG_VAR = "EXPERIMENT_CONFIG"

# key -> expected type(s)
REQUIRED_KEYS = {
    'Experiment name': str,
    'Random seed': int,
    'Training seeds': list,
    'Numeric agent save path': str,
    'Results save path': str,
    'Portfolio factors save path': str,
    'Analysis save path': str,
    'Checkpoint frequency': int,
    'Numeric agent hyperparameters': dict,
    'K folds': int,
    'Stratification type': str,
    'Training years': int,
    'Evaluation years': int,
    'Walk-forward windows': int,
    'Training episode length': int,
    'Validation stock ratio': (int, float),
    'Start date': str,
    'End date': str,
    'Update frequency': str,
    'Features': list,
    'Target': str,
    'Observation window': int,
    'Tickers': list,
}
OPTIONAL_KEYS = {
    'Deterministic': bool,
    'Protocol': str,
    'Device': str,
    'Allocation levels': list,
    'Reward': str,
    'Feature scaling': str,
    'Probe ticks': int,
    'Log rollout arrays': bool,
    'Log checkpoint curves': bool,
    'SMA periods': int,
    'RSI periods': int,
    # sequential extensions (all optional; defaults keep the original setup)
    'Transaction cost': (int, float),
    'Drawdown penalty': (int, float),
    'Observe drawdown': bool,
    'Validation period': str,
    'Late validation years': int,
}
REQUIRED_AGENT_KEYS = {
    'Learning rate', 'Batch size', 'Rollout steps', 'Gamma', 'GAE lambda',
    'Clip range', 'Entropy coefficient', 'VF coefficient', 'Max grad norm', 'Epochs',
    'Total timesteps',
}
OPTIONAL_AGENT_KEYS = {'Net arch'}
PROTOCOLS = ('full', 'screening')
VALIDATION_PERIODS = ('training', 'late')


def load_config(experiment_name: str) -> Dict[str, Any]:
    """Execute ``experiments/<name>/config.py`` and return its
    ``EXPERIMENT_CONFIG`` dict."""
    config_path = os.path.join(PARENT_DIR, experiment_name, "config.py")
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"No config for experiment {experiment_name!r} at {config_path}")
    spec = importlib.util.spec_from_file_location(f"experiment_config_{experiment_name}", config_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, CONFIG_VAR):
        raise AttributeError(f"{config_path} does not define {CONFIG_VAR}")
    return getattr(module, CONFIG_VAR)


def config_problems(config: Dict[str, Any]) -> List[str]:
    """Every problem found in ``config`` (empty list when it is valid)."""
    problems = []
    for key, expected in REQUIRED_KEYS.items():
        if key not in config:
            problems.append(f"missing key {key!r}")
        elif not isinstance(config[key], expected) or isinstance(config[key], bool) and expected is int:
            problems.append(f"{key!r} should be {expected}, got {type(config[key]).__name__}")
    for key, expected in OPTIONAL_KEYS.items():
        if key in config and not isinstance(config[key], expected):
            problems.append(f"{key!r} should be {expected}, got {type(config[key]).__name__}")
    unknown = set(config) - set(REQUIRED_KEYS) - set(OPTIONAL_KEYS)
    if unknown:
        problems.append(f"unknown keys (typo?): {sorted(unknown)}")
    if problems:
        return problems

    for block in ('Numeric agent hyperparameters',):
        missing = REQUIRED_AGENT_KEYS - set(config[block]) - set(config)
        if missing:
            problems.append(f"{block!r} is missing {sorted(missing)}")
        unknown = set(config[block]) - REQUIRED_AGENT_KEYS - OPTIONAL_AGENT_KEYS
        if unknown:
            problems.append(f"{block!r} has unknown keys (typo?): {sorted(unknown)}")
        net_arch = config[block].get('Net arch')
        if net_arch is not None and (
                not isinstance(net_arch, (list, tuple)) or not net_arch
                or any(not isinstance(n, int) or isinstance(n, bool) or n < 1 for n in net_arch)):
            problems.append(f"{block!r} 'Net arch' must be a non-empty list of positive "
                            f"integers, got {net_arch!r}")
        for key in ('Total timesteps', 'Epochs', 'Rollout steps', 'Batch size'):
            value = config[block].get(key, config.get(key))
            if value is not None and (not isinstance(value, int) or isinstance(value, bool) or value < 1):
                problems.append(f"{block!r} {key!r} must be a positive integer, got {value!r}")
    seeds = config['Training seeds']
    if (not seeds or any(not isinstance(s, int) or isinstance(s, bool) or s < 0 for s in seeds)
            or len(set(seeds)) != len(seeds)):
        problems.append(f"'Training seeds' must be a non-empty list of distinct non-negative "
                        f"integers, got {seeds!r}")
    if config.get('Device', 'cpu') not in ('cpu', 'cuda', 'auto'):
        problems.append(f"'Device' must be 'cpu', 'cuda' or 'auto', got {config['Device']!r}")
    if config.get('Reward', 'log return') not in ('log return', 'excess log return'):
        problems.append(f"'Reward' must be 'log return' or 'excess log return', "
                        f"got {config['Reward']!r}")
    if not 0 <= config.get('Transaction cost', 0.0) < 1:
        problems.append(f"'Transaction cost' must be in [0, 1), got {config['Transaction cost']!r}")
    if config.get('Drawdown penalty', 0.0) < 0:
        problems.append(f"'Drawdown penalty' must be non-negative, got {config['Drawdown penalty']!r}")
    if config.get('Validation period', 'training') not in VALIDATION_PERIODS:
        problems.append(f"'Validation period' must be one of {VALIDATION_PERIODS}, "
                        f"got {config['Validation period']!r}")
    if config.get('Validation period', 'training') == 'late':
        late = config.get('Late validation years', 2)
        if not isinstance(late, int) or isinstance(late, bool) or not 0 < late < config['Training years']:
            problems.append(f"'Late validation years' must be an integer between 1 and "
                            f"'Training years' - 1, got {late!r}")
    if config.get('Protocol', 'full') not in PROTOCOLS:
        problems.append(f"'Protocol' must be one of {PROTOCOLS}, got {config['Protocol']!r}")
    if 'Allocation levels' in config:
        from src.pipeline.environment_pipeline import check_allocation_levels
        try:
            check_allocation_levels(config['Allocation levels'])
        except (ValueError, TypeError) as e:
            problems.append(f"'Allocation levels': {e}")
    if 'Probe ticks' in config and config['Probe ticks'] < 1:
        problems.append("'Probe ticks' must be positive")
    if not config['Tickers']:
        problems.append("'Tickers' must be non-empty")
    if not config['Features']:
        problems.append("'Features' must be non-empty")
    from src.pipeline.features import unknown_features
    if unknown_features(config['Features']):
        problems.append(f"unknown 'Features' {unknown_features(config['Features'])}")
    if config['Target'] not in ('Open', 'High', 'Low', 'Close'):
        problems.append(f"'Target' must be a price column, got {config['Target']!r}")
    if config.get('Feature scaling', 'minmax') not in ('minmax', 'zscore'):
        problems.append(f"'Feature scaling' must be 'minmax' or 'zscore', "
                        f"got {config['Feature scaling']!r}")
    for key in ('Observation window', 'Checkpoint frequency', 'Training years',
                'Evaluation years', 'Training episode length', 'Walk-forward windows'):
        if config[key] <= 0:
            problems.append(f"{key!r} must be positive")
    if config['K folds'] < 2:
        problems.append("'K folds' must be at least 2")
    if len(config['Tickers']) < config['K folds']:
        problems.append("need at least as many tickers as folds")
    # ~250 trading days a year; 240 leaves room for holidays and data gaps
    if config['Training episode length'] > 240 * config['Training years']:
        problems.append(f"'Training episode length' ({config['Training episode length']}) does not "
                        f"fit in {config['Training years']} training year(s) of trading days")
    if not 0 < config['Validation stock ratio'] < 1:
        problems.append("'Validation stock ratio' must be between 0 and 1")
    # smallest training pool: everything outside the largest (ceil-sized) fold
    n, k = len(config['Tickers']), max(config['K folds'], 1)
    if n - -(-n // k) < 2:
        problems.append("each fold needs at least 2 non-test stocks to hold out validation stocks")
    try:
        start = datetime.strptime(config['Start date'], '%Y-%m-%d')
        end = datetime.strptime(config['End date'], '%Y-%m-%d')
        if start >= end:
            problems.append("'Start date' must be before 'End date'")
    except ValueError:
        problems.append("dates must be 'YYYY-MM-DD'")
    if not problems:
        from src.experiments.splits import get_walk_forward_windows
        try:
            get_walk_forward_windows(config)
        except ValueError as e:
            problems.append(str(e))
    return problems


def validate_config(experiment_name: str, config: Dict[str, Any]) -> bool:
    """Raise ``ValueError`` listing every problem; return True when valid."""
    problems = config_problems(config)
    if problems:
        raise ValueError(f"Invalid config for {experiment_name!r}:\n  - " + "\n  - ".join(problems))
    return True


def get_available_experiments() -> List[str]:
    """Names of ``experiments/`` subdirectories that contain a config.py."""
    if not os.path.isdir(PARENT_DIR):
        return []
    return sorted(
        item for item in os.listdir(PARENT_DIR)
        if os.path.isfile(os.path.join(PARENT_DIR, item, "config.py"))
    )
