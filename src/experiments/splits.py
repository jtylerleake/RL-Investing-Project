"""Stock and temporal-window splits shared by cross-validation and tuning.

Stocks: K folds; each fold's stocks are the test set and the other folds'
stocks are split again into training and validation stocks.
Time: calendar walk-forward windows of (training period, evaluation period),
anchored to the end date. The validation stocks are scored over the training
period, so no time is set aside for validation.
"""

import random
from typing import Dict, List, Tuple

import pandas as pd


def get_folds(stocks: List[str], num_folds: int, stratification_type: str) -> Dict[int, List[str]]:
    """Partition ``stocks`` into ``num_folds`` folds.

    ``'random'`` shuffles with the global ``random`` module (seeded by the
    caller) and deals out contiguous chunks; the first ``len % k`` folds get
    one extra stock.
    """
    if not stocks or num_folds <= 1 or len(stocks) < num_folds:
        raise ValueError(f"Invalid fold configuration: {len(stocks)} stocks, {num_folds} folds")
    if stratification_type == 'sector balanced':
        raise NotImplementedError("Sector balanced stratification not implemented")
    if stratification_type != 'random':
        raise ValueError(f"Unknown stratification: {stratification_type}")

    shuffled = list(stocks)
    random.shuffle(shuffled)
    base, remainder = divmod(len(stocks), num_folds)
    folds, start = {}, 0
    for fold in range(num_folds):
        end = start + base + (1 if fold < remainder else 0)
        folds[fold] = shuffled[start:end]
        start = end
    return folds


def split_validation_stocks(stocks: List[str], validation_ratio: float, seed: int,
                            fold_idx: int) -> Dict[str, List[str]]:
    """Hold out ``round(validation_ratio * len(stocks))`` stocks (at least one,
    and leaving at least one for training) as validation stocks.

    The choice depends only on ``(seed, fold_idx)``, through a private RNG, so
    a fold uses the same validation stocks in every window and in both
    training and inference runs, and the global ``random`` stream is not
    consumed. Both lists keep the input order.
    """
    if len(stocks) < 2:
        raise ValueError(f"Need at least 2 training stocks to hold out validation stocks, got {len(stocks)}")
    if not 0 < validation_ratio < 1:
        raise ValueError(f"validation_ratio must be in (0, 1), got {validation_ratio}")
    n_val = min(max(1, round(validation_ratio * len(stocks))), len(stocks) - 1)
    rng = random.Random(seed * 1000 + fold_idx)
    held_out = set(rng.sample(stocks, n_val))
    return {'train': [s for s in stocks if s not in held_out],
            'val': [s for s in stocks if s in held_out]}


def get_walk_forward_windows(config: Dict) -> List[Dict[str, Tuple[pd.Timestamp, pd.Timestamp]]]:
    """Calendar walk-forward windows, anchored to the end date.

    Each window is ``{'training': (start, end), 'evaluation': (start, end)}``
    with half-open date ranges ``[start, end)`` (UTC). The last evaluation
    period ends on ``End date`` (inclusive); each earlier window is shifted
    back by ``Evaluation years``, so evaluation periods are back to back and
    never overlap, and each training period is the ``Training years``
    immediately before its evaluation period. Windows whose training period
    would start before ``Start date`` are dropped, so leftover data at the
    beginning goes unused. ``Walk-forward windows`` (optional) keeps only
    that many of the most recent windows. Returned in chronological order.
    """
    start = pd.Timestamp(config['Start date'], tz='UTC')
    end_exclusive = pd.Timestamp(config['End date'], tz='UTC') + pd.Timedelta(days=1)
    train_len = pd.DateOffset(years=config['Training years'])
    eval_len = pd.DateOffset(years=config['Evaluation years'])

    windows = []
    test_end = end_exclusive
    while True:
        test_start = test_end - eval_len
        train_start = test_start - train_len
        if train_start < start:
            break
        windows.append({'training': (train_start, test_start), 'evaluation': (test_start, test_end)})
        test_end = test_start
    if not windows:
        raise ValueError(
            f"{config['Training years']}y training + {config['Evaluation years']}y evaluation "
            f"does not fit between {config['Start date']} and {config['End date']}")
    wanted = config.get('Walk-forward windows')
    if wanted is not None:
        if wanted > len(windows):
            raise ValueError(
                f"'Walk-forward windows' is {wanted}, but only {len(windows)} windows of "
                f"{config['Training years']}y + {config['Evaluation years']}y fit between "
                f"{config['Start date']} and {config['End date']}")
        windows = windows[:wanted]  # built from the end, so these are the latest
    return windows[::-1]


def add_late_validation(windows: List[Dict], years: int) -> List[Dict]:
    """Windows whose last ``years`` training years become a separate
    ``'validation'`` period: training (and the scaler fit) use the earlier
    years only, and checkpoints are scored on the validation stocks over
    the later ones, so validation is out of time (no dates shared with
    training). Evaluation periods are unchanged."""
    out = []
    for w in windows:
        start, end = w['training']
        cut = end - pd.DateOffset(years=years)
        if not start < cut:
            raise ValueError(f"{years} validation year(s) leave no training period in {w['training']}")
        out.append({'training': (start, cut), 'validation': (cut, end), 'evaluation': w['evaluation']})
    return out


def validation_period(window: Dict) -> Tuple[pd.Timestamp, pd.Timestamp]:
    """The period checkpoints are scored on: the window's ``'validation'``
    period if it has one, else its training period (validation stocks over
    the training dates, the original protocol)."""
    return window.get('validation', window['training'])


def describe_windows(windows) -> List[str]:
    """Readable one-line summary per window (for logs)."""
    def fmt(period):
        return f"{period[0]:%Y-%m-%d} to {(period[1] - pd.Timedelta(days=1)):%Y-%m-%d}"
    return [f"window {i + 1}: train {fmt(w['training'])}, "
            + (f"validate {fmt(w['validation'])}, " if 'validation' in w else '')
            + f"evaluate {fmt(w['evaluation'])}"
            for i, w in enumerate(windows)]
