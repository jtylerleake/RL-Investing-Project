"""Performance metrics and cross-validation result aggregation.

Per-stock metrics are computed at full precision from each daily
portfolio-value path; aggregation averages them equally over the stocks of
a fold / window and then over folds / windows. Nothing is rounded here
(tables round for display).
"""

from typing import Dict, Iterable

import numpy as np

RISK_FREE_RATE = 0.02  # annual
TRADING_DAYS = 252
DAILY_RISK_FREE = (1 + RISK_FREE_RATE) ** (1 / TRADING_DAYS) - 1
TARGET_STRATEGIES = ('Numeric agent',)
NON_AGGREGATED = {'actions', 'num steps', 'action distribution', 'portfolio factors',
                  'allocations', 'dates', 'action probs', 'step rewards'}
METRIC_KEYS = ('cumulative return', 'log return', 'annualized return', 'annualized volatility',
               'sharpe ratio', 'sortino ratio', 'max drawdown')


def get_portfolio_factors(cross_validation_results: Dict) -> Dict:
    """``{strategy: {fold: {window: {stock: {'Factors', 'Actions'}}}}}`` for
    the two agents."""
    factors = {s: {} for s in TARGET_STRATEGIES}
    for fold_id, window_results in cross_validation_results.items():
        for window_id, strategy_results in window_results.items():
            for strategy, stock_results in strategy_results.items():
                if strategy not in TARGET_STRATEGIES:
                    continue
                window = factors[strategy].setdefault(fold_id, {}).setdefault(window_id, {})
                for stock, m in stock_results.items():
                    if not isinstance(m, dict):
                        continue
                    entry = window.setdefault(stock, {})
                    if m.get('portfolio factors') is not None:
                        entry['Factors'] = m['portfolio factors']
                    if m.get('actions') is not None:
                        entry['Actions'] = m['actions']
    return factors


def compute_stats(values: Iterable[float]) -> Dict[str, float]:
    """Mean / median / sample std (ddof=1) / min / max and count ``n`` of
    the finite values (NaN = undefined, skipped). All NaN when there are none."""
    arr = np.asarray(list(values), dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {'mean': float('nan'), 'median': float('nan'), 'std': float('nan'),
                'min': float('nan'), 'max': float('nan'), 'n': 0}
    return {
        'mean': float(np.mean(arr)),
        'median': float(np.median(arr)),
        'std': float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        'min': float(np.min(arr)),
        'max': float(np.max(arr)),
        'n': int(arr.size),
    }


def get_aggregate_stats(cross_validation_results: Dict) -> Dict:
    """Average each metric over stocks within every fold (and every window),
    then report the per-group means plus their mean/median/std/min/max; the
    ``... median`` sections do the same with the median over stocks.

    Returns ``{'Fold-wise': {strategy: {metric: {group: mean, 'mean': ..,
    'std': .., 'min': .., 'max': ..}}}, 'Window-wise': {...}}``.
    """
    fold_data, window_data = {}, {}
    for fold_id, window_results in cross_validation_results.items():
        for window_id, strategy_results in window_results.items():
            for strategy, stock_results in strategy_results.items():
                fold_bucket = fold_data.setdefault(fold_id, {}).setdefault(strategy, {})
                window_bucket = window_data.setdefault(window_id, {}).setdefault(strategy, {})
                for stock_metrics in stock_results.values():
                    for metric, value in stock_metrics.items():
                        if metric in NON_AGGREGATED:
                            continue
                        fold_bucket.setdefault(metric, []).append(value)
                        window_bucket.setdefault(metric, []).append(value)

    def aggregate(grouped: Dict, center: str) -> Dict:
        out = {}
        for group, strategies in grouped.items():
            for strategy, metrics in strategies.items():
                for metric, values in metrics.items():
                    out.setdefault(strategy, {}).setdefault(metric, {})[group] = \
                        compute_stats(values)[center]
        for metrics in out.values():
            for per_group in metrics.values():
                per_group.update(compute_stats(list(per_group.values())))
        return out

    # the median over stocks is robust to a single outlier stock dominating
    # a group's mean (e.g. one +1000% stock)
    return {'Fold-wise': aggregate(fold_data, 'mean'),
            'Window-wise': aggregate(window_data, 'mean'),
            'Fold-wise median': aggregate(fold_data, 'median'),
            'Window-wise median': aggregate(window_data, 'median')}


def get_performance_metrics(portfolio_factors) -> Dict[str, float]:
    """Standard performance metrics of one daily portfolio-value path
    (``portfolio_factors[0]`` is the starting value), at full precision.

    * cumulative return: ``V_end / V_0 - 1``
    * log return: ``log(V_end / V_0)``, additive over time and robust to
      outlier stocks when averaged (equals the episode's total reward)
    * annualized return (CAGR): ``(V_end / V_0) ** (252 / n_days) - 1`` over
      the ``n_days`` daily returns actually evaluated
    * annualized volatility: sample std (ddof=1) of daily returns x sqrt(252)
    * Sharpe: sqrt(252) x mean(daily return - daily risk-free) / sample std
      of daily returns
    * Sortino: sqrt(252) x mean excess / downside deviation
      ``sqrt(mean(min(excess, 0) ** 2))``
    * max drawdown: largest peak-to-trough fall of the path, as a fraction

    Ratios that are undefined (zero volatility, e.g. always in cash; no
    downside) are NaN, which the aggregation skips. Fewer than two daily
    returns gives NaN everywhere. The risk-free rate is a flat 2% a year.
    """
    factors = np.asarray(portfolio_factors, dtype=np.float64)
    nan = float('nan')
    if factors.size < 3 or factors[0] <= 0:
        return dict.fromkeys(METRIC_KEYS, nan)

    with np.errstate(divide='ignore', invalid='ignore'):
        returns = np.diff(factors) / factors[:-1]
    if not np.all(np.isfinite(returns)):
        return dict.fromkeys(METRIC_KEYS, nan)

    growth = factors[-1] / factors[0]
    excess = returns - DAILY_RISK_FREE
    std = float(np.std(returns, ddof=1))
    downside = float(np.sqrt(np.mean(np.minimum(excess, 0.0) ** 2)))
    scale = np.sqrt(TRADING_DAYS)
    running_max = np.maximum.accumulate(factors)
    return {
        'cumulative return': float(growth - 1),
        'log return': float(np.log(growth)),
        'annualized return': float(growth ** (TRADING_DAYS / returns.size) - 1),
        'annualized volatility': float(std * scale),
        'sharpe ratio': float(scale * excess.mean() / std) if std > 0 else nan,
        'sortino ratio': float(scale * excess.mean() / downside) if downside > 0 else nan,
        'max drawdown': float(np.max((running_max - factors) / running_max)),
    }


def add_excess_over_baseline(strategy_results: Dict[str, Dict], baseline: str = 'Long') -> None:
    """Add each strategy's per-stock return in excess of ``baseline``
    (buy-and-hold) on the same stock and period, in place:
    ``excess return vs buy-and-hold`` (cumulative) and ``excess annualized
    return vs buy-and-hold``. The baseline's own rows get 0."""
    base = strategy_results.get(baseline)
    if not base:
        return
    for stocks in strategy_results.values():
        for stock, row in stocks.items():
            if stock in base:
                row['excess return vs buy-and-hold'] = (
                    row['cumulative return'] - base[stock]['cumulative return'])
                row['excess annualized return vs buy-and-hold'] = (
                    row['annualized return'] - base[stock]['annualized return'])
