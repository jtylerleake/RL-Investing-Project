"""Figures and LaTeX tables from saved results files.

Inputs are the JSON files written by inference: ``portfolio_factors``
(``{strategy: {fold: {window: {stock: {'Factors', 'Actions'}}}}}``) and
``aggregated_statistics`` (``{'Fold-wise'|'Window-wise': {strategy: {metric: ...}}}``).
"""

import os
from typing import Optional

import matplotlib
import numpy as np
import pandas as pd

from src.utils.results_io import load_results

STRATEGY_ORDER = ['Long', 'Random', 'MACD', 'Numeric agent']


def _pyplot():
    """pyplot with a non-interactive backend unless one was already chosen
    (scripts and servers have no display)."""
    if 'matplotlib.pyplot' not in __import__('sys').modules:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def _style_axes(ax, xlabel: str, ylabel: str, fontsize: int = 18) -> None:
    ax.set_xlabel(xlabel, fontsize=fontsize, fontweight='bold', labelpad=15)
    ax.set_ylabel(ylabel, fontsize=fontsize, fontweight='bold', labelpad=15)
    ax.tick_params(axis='both', labelsize=16)
    ax.grid(True, alpha=0.8, linestyle='--')
    for side in ('bottom', 'left'):
        ax.spines[side].set_color('black')
        ax.spines[side].set_linewidth(1)


def plot_normalized_test_lines(portfolio_factors_fpath: str, plt_save_directory: str,
                               strategy: str = 'Numeric agent', figsize: tuple = (16, 4)) -> None:
    """One figure per evaluation window: every (fold, stock) portfolio-factor
    path of ``strategy`` in that window, with a dashed line at 1.0. Saved as
    ``<strategy>_window_<w>_normalized_plot.png``."""
    import seaborn as sns
    from matplotlib.ticker import FormatStrFormatter
    plt = _pyplot()

    data = load_results(portfolio_factors_fpath.strip())
    if strategy not in data:
        raise ValueError(f"{strategy} not found in portfolio factors file")

    by_window = {}
    for window_results in data[strategy].values():
        for window_id, stock_results in window_results.items():
            for subset in stock_results.values():
                factors = subset.get('Factors')
                if isinstance(factors, list) and factors:
                    by_window.setdefault(int(window_id), []).append(np.asarray(factors))
    if not by_window:
        raise ValueError("No portfolio factor data found in file")

    save_dir = os.path.abspath(plt_save_directory)
    os.makedirs(save_dir, exist_ok=True)
    total_lines = sum(len(v) for v in by_window.values())

    for window_id, paths in by_window.items():
        sns.set_style("whitegrid")
        sns.set_palette("Paired", n_colors=total_lines)
        fig, ax = plt.subplots(figsize=figsize)
        time_steps = np.arange(len(paths[0]))
        for path in paths:
            ax.plot(time_steps, path, linewidth=2, alpha=0.7)
        _style_axes(ax, 'Time Step', 'Profit Factor')
        ax.set_title(f'Window {window_id}', fontsize=20, fontweight='bold', pad=25, loc='center')
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
        ax.axhline(y=1.0, color='black', linestyle='--', linewidth=1, alpha=0.5, label='Baseline (1.0)')
        fig.tight_layout()
        name = f"{strategy.lower()}_window_{window_id}_normalized_plot.png"
        fig.savefig(os.path.join(save_dir, name), dpi=300, bbox_inches='tight')
        plt.close(fig)


def convert_to_latex_table(metric: str = 'cumulative return', aggregated_stats_fpath: str = None,
                           save_directory: str = None, aggregation_level: str = 'fold',
                           sig_figs: int = 4) -> str:
    """Write one LaTeX row fragment per strategy (``<mean>\\% & ``) for
    ``metric`` to ``<save_directory>/<metric>_<fold|window>_wise_results``.
    Returns the table text."""
    results_file = load_results(aggregated_stats_fpath)
    section = 'Fold-wise' if aggregation_level.lower() == 'fold' else 'Window-wise'
    results = results_file.get(section, {})
    if not results:
        raise ValueError(f"No '{section}' section found in results file")

    # ratios (Sharpe, Sortino, ...) are plain numbers; returns, drawdown,
    # volatility and allocations are fractions shown as percentages
    as_percent = 'ratio' not in metric

    def fmt(value) -> str:
        if value is None or not isinstance(value, (int, float)) or np.isnan(value):
            return "--"  # undefined (e.g. no volatility)
        return f"{float(value) * 100:.{sig_figs}f}\\%" if as_percent else f"{float(value):.{sig_figs}f}"

    lines = [f"{fmt(results.get(s, {}).get(metric, {}).get('mean'))} & "
             for s in STRATEGY_ORDER]
    table = "\n".join(lines)

    save_dir = os.path.abspath(save_directory)
    os.makedirs(save_dir, exist_ok=True)
    out = os.path.join(save_dir, f"{metric}_{section.split('-')[0].lower()}_wise_results")
    with open(out, 'w', encoding='utf-8') as f:
        f.write(table)
    return table


def plot_best_model_overlay(portfolio_factors_fpath: str, plt_save_directory: str,
                            start_date: str, end_date: str, strategy: str = 'Numeric agent',
                            data_dir: str = "dataset", figsize: tuple = (16, 10),
                            show: bool = False) -> Optional[tuple]:
    """Candlestick chart of the stock/window where ``strategy`` ended with the
    highest portfolio factor, with its buy (green) / sell (red) actions.

    The results files don't record calendar dates, so pass the evaluation
    window's ``start_date``/``end_date`` (``YYYY-MM-DD``). Returns
    ``(fold, window, stock)`` of the plotted run.
    """
    from matplotlib.patches import Rectangle
    plt = _pyplot()

    data = load_results(portfolio_factors_fpath)[strategy]
    best_value, best = -np.inf, None
    for fold_id, window_results in data.items():
        for window_id, stock_data in window_results.items():
            for stock, subset in stock_data.items():
                if subset['Factors'][-1] > best_value:
                    best_value, best = subset['Factors'][-1], (fold_id, window_id, stock, subset['Actions'])
    if best is None:
        raise ValueError("No valid portfolio factors found in test results")
    fold_id, window_id, stock, actions = best

    prices = pd.read_csv(os.path.join(data_dir, f"{stock}_data.csv"), index_col=0, parse_dates=True)
    prices = prices.loc[pd.Timestamp(start_date):pd.Timestamp(end_date)]
    actions = actions[:len(prices)]

    fig, ax = plt.subplots(figsize=figsize)
    for i, (_, row) in enumerate(prices.iterrows()):
        color = 'green' if row['Close'] >= row['Open'] else 'red'
        ax.plot([i, i], [row['Low'], row['High']], color='black', linewidth=0.5, alpha=0.7)
        ax.add_patch(Rectangle((i - 0.3, min(row['Open'], row['Close'])), 0.6,
                               abs(row['Close'] - row['Open']), facecolor=color,
                               edgecolor='black', linewidth=0.5, alpha=0.8))
    for label, value, color in (('Buy', 1, 'green'), ('Sell', 0, 'red')):
        idx = [i for i, a in enumerate(actions) if a == value]
        for k, i in enumerate(idx):
            ax.axvline(x=i, color=color, linestyle='--', linewidth=2.5, alpha=0.8,
                       label=label if k == 0 else None, zorder=10)

    ax.set_xlabel('Time Step', fontsize=12, fontweight='bold')
    ax.set_ylabel('Price', fontsize=12, fontweight='bold')
    ax.set_title(f"Best Model Performance: {stock}\n(Fold {fold_id}, Window {window_id})",
                 fontsize=15, fontweight='bold', pad=20)
    ax.set_xticks(range(len(prices)))
    ax.set_xticklabels([d.strftime('%Y-%m-%d') for d in prices.index], rotation=45, ha='right')
    ax.grid(True, alpha=0.3, linestyle='--')
    fig.tight_layout()

    save_dir = os.path.abspath(plt_save_directory)
    os.makedirs(save_dir, exist_ok=True)
    fig.savefig(os.path.join(save_dir, "best_performance_plot.png"), dpi=300, bbox_inches='tight')
    if show:
        plt.show()
    plt.close(fig)
    return fold_id, window_id, stock
