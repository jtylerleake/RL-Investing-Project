"""Training curves (losses and PPO diagnostics) for every stage.

Per stage, from each cell's ``training_log.csv`` (one row per PPO update):

* ``<metric>.png``: one figure per metric laid out by the stage's factors.
  A 2-factor sweep (exp1a, exp1b) gets one panel per level of the first
  factor; a 3-factor sweep (exp2) a grid of the first two. Lines are the
  last factor's levels, each the mean over training seeds, with the range
  over seeds shaded. The selected configuration is drawn thicker. The final
  run gets one panel per fold, lines per window (shaded: range over seeds).
* ``overview.png``: every metric for the selected configuration (sweeps:
  one line per seed; final: one line per fold).

The x axis is environment steps, so configurations with different rollout
lengths (hence different update counts) line up on the same budget. Curves
are smoothed with a centered rolling mean over ~4% of the updates.
"""

import os
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.reporting import style
from src.reporting.results import BASE, Stage, load_stage, load_training_logs

X_LABEL = 'Environment Steps (Millions)'
LEGEND_STRIP = 0.42   # inches kept free under the axes for the legend row


@dataclass(frozen=True)
class Metric:
    key: str
    column: str
    label: str
    scale: float = 1.0
    log: bool = False
    ylim: Optional[Tuple[Optional[float], Optional[float]]] = None
    reference: Optional[Callable[[pd.DataFrame], Tuple[float, str]]] = None


def _max_entropy(df: pd.DataFrame) -> Tuple[float, str]:
    # the probe statistics are in nats with maximum ln K; K is not in the log,
    # so use the binary default unless the run says otherwise
    k = int(df.attrs.get('n_actions', 2))
    return float(np.log(k)), f'Maximum (ln {k})'


METRICS: List[Metric] = [
    Metric('reward', 'reward_mean', 'Mean Reward × 252', scale=252.0),
    Metric('value_loss', 'train/value_loss', 'Value Loss', log=True),
    Metric('policy_loss', 'train/policy_gradient_loss', 'Policy-Gradient Loss'),
    Metric('entropy', 'train/entropy_loss', 'Policy Entropy (Nats)', scale=-1.0,
           reference=_max_entropy),
    Metric('approx_kl', 'train/approx_kl', 'Approximate KL', log=True),
    Metric('clip_fraction', 'train/clip_fraction', 'Clip Fraction'),
    Metric('explained_variance', 'train/explained_variance', 'Explained Variance', ylim=(-1.0, 1.0)),
    Metric('total_loss', 'train/loss', 'Total Loss'),
]
METRIC_BY_KEY = {m.key: m for m in METRICS}

FACTOR_LABELS = {'arch': 'Network', 'lr': 'Learning Rate', 'nsteps': 'Rollout Steps',
                 'gamma': 'γ', 'lam': 'λ', 'eplen': 'Episode Length'}
SHORT_LABELS = {'arch': 'Network', 'lr': 'LR', 'nsteps': 'Rollout', 'gamma': 'γ', 'lam': 'λ',
                'eplen': 'Episode'}
ARCH_LABELS = {'small': 'Small (64×64)', 'medium': 'Medium (128×128)',
               'large': 'Large (256×256×256)'}


# ----------------------------------------------------------------------------
# Labels
# ----------------------------------------------------------------------------

def level_label(factor: str, level: str) -> str:
    if factor == 'arch':
        return ARCH_LABELS.get(level, style.title_case(level))
    if 'e-' in level:  # 1e-4 -> 1 x 10^-4
        mantissa, exponent = level.split('e')
        return rf'${mantissa}\times10^{{{int(exponent)}}}$'
    return level


def factor_label(factor: str) -> str:
    return FACTOR_LABELS.get(factor, style.title_case(factor))


def panel_title(factors: Sequence[str], levels: Sequence[str]) -> str:
    if len(factors) == 1 and factors[0] == 'arch':
        return level_label('arch', levels[0])
    return ',  '.join(f'{SHORT_LABELS.get(f, f)} = {level_label(f, l)}'
                      for f, l in zip(factors, levels))


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------

def smoothing_window(n_updates: int) -> int:
    window = max(1, int(round(n_updates / 25)))
    return window if window % 2 else window + 1


def metric_series(logs: pd.DataFrame, metric: Metric) -> pd.DataFrame:
    """Per cell: ``x`` (millions of steps) and the smoothed ``y``. Update 0
    (the untrained network, probe statistics only) is dropped."""
    df = logs[logs['update'] > 0]
    if metric.column not in df:
        return pd.DataFrame(columns=['variant', 'seed', 'fold', 'window', 'x', 'y'])
    keys = ['variant', 'seed', 'fold', 'window']
    parts = []
    for _, cell in df.groupby(keys, dropna=False, sort=False):
        cell = cell.sort_values('timesteps')
        y = cell[metric.column].astype(float) * metric.scale
        window = smoothing_window(len(cell))
        y = y.rolling(window, center=True, min_periods=1).mean()
        part = cell[keys].copy()
        part['x'] = cell['timesteps'].to_numpy() / 1e6
        part['y'] = y.to_numpy()
        parts.append(part)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def band(series: pd.DataFrame) -> pd.DataFrame:
    """Mean, min and max over cells at each x (cells of one configuration
    share the update grid)."""
    return series.groupby('x')['y'].agg(['mean', 'min', 'max']).reset_index()


# ----------------------------------------------------------------------------
# Drawing
# ----------------------------------------------------------------------------

def _draw(ax, series: pd.DataFrame, color: str, width: float, shade: bool = True) -> None:
    if series.empty:
        return
    b = band(series)
    if shade and series.groupby('x').size().max() > 1:
        ax.fill_between(b['x'], b['min'], b['max'], color=color, alpha=0.15, linewidth=0)
    ax.plot(b['x'], b['mean'], color=color, linewidth=width)


def _finish_axes(ax, metric: Metric, logs: pd.DataFrame) -> None:
    if metric.log:
        ax.set_yscale('log')
    if metric.ylim is not None:
        low, high = ax.get_ylim()
        lo, hi = metric.ylim
        ax.set_ylim(max(low, lo) if lo is not None else low, min(high, hi) if hi is not None else high)
    if metric.reference is not None:
        value, _ = metric.reference(logs)
        ax.axhline(value, color=style.GRAY, linewidth=0.9, linestyle='--')
    ax.set_xlim(left=0)


def _bottom_xlabels(axes) -> None:
    """X label under the bottom visible axes of each column only."""
    nrows, ncols = axes.shape
    for col in range(ncols):
        visible = [r for r in range(nrows) if axes[r, col].get_visible()]
        if visible:
            axes[visible[-1], col].set_xlabel(X_LABEL if ncols <= 3 else 'Steps (M)')


def _grid_shape(n_panels: int, rows: Optional[int]) -> Tuple[int, int]:
    if rows:
        return rows, int(np.ceil(n_panels / rows))
    return 1, n_panels


def _legend_handles(labels: Sequence[str], colors: Sequence[str], extra: Sequence[Tuple]):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Line2D([], [], color=c, linewidth=2.0) for c in colors]
    names = list(labels)
    for kind, label in extra:
        if kind == 'band':
            handles.append(Patch(facecolor=style.GRAY, alpha=0.2, linewidth=0))
        elif kind == 'thick':
            handles.append(Line2D([], [], color='#000000', linewidth=3.0))
        elif kind == 'reference':
            handles.append(Line2D([], [], color=style.GRAY, linewidth=0.9, linestyle='--'))
        names.append(label)
    return handles, names


def panel_figure(panels: Sequence[Tuple[str, pd.DataFrame]], line_key: str,
                 line_levels: Sequence, line_labels: Sequence[str], metric: Metric,
                 logs: pd.DataFrame, rows: Optional[int] = None,
                 highlight: Optional[Callable[[str, object], bool]] = None,
                 band_label: str = 'Range Over Seeds'):
    """Panels side by side (or in ``rows`` rows), one line per
    ``line_levels`` value in each, shared axes, legend centered beneath."""
    plt = style.pyplot()
    style.apply()
    nrows, ncols = _grid_shape(len(panels), rows)
    height = 3.0 if nrows == 1 else min(style.FULL_HEIGHT + 0.4, 1.75 * nrows + 0.9)
    fig, axes = plt.subplots(nrows, ncols, figsize=(style.FULL_WIDTH, height),
                             sharex=True, sharey=True, squeeze=False)
    colors = style.series_colors(len(line_levels))
    for ax, (title, data) in zip(axes.flat, panels):
        for level, color in zip(line_levels, colors):
            subset = data[data[line_key] == level]
            thick = bool(highlight and highlight(title, level))
            _draw(ax, subset, color, 2.8 if thick else 1.5)
        ax.set_title(title, fontsize=11 if nrows > 1 else 12)
        _finish_axes(ax, metric, logs)
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel(metric.label if nrows == 1 else '')
    if nrows > 1:
        fig.supylabel(metric.label, fontsize=11, x=0.005)
    _bottom_xlabels(axes)
    extra = [('band', band_label)]
    if highlight is not None:
        extra.append(('thick', 'Selected'))
    if metric.reference is not None:
        extra.append(('reference', metric.reference(logs)[1]))
    handles, names = _legend_handles(line_labels, colors, extra)
    fig.tight_layout(rect=(0.012 if nrows > 1 else 0, LEGEND_STRIP / height, 1, 1),
                     h_pad=0.6, w_pad=0.8)
    style.centered_legend(fig, handles, names, ncol=len(handles))
    return fig


# ----------------------------------------------------------------------------
# Stage figures
# ----------------------------------------------------------------------------

def sweep_metric_figure(stage: Stage, logs: pd.DataFrame, metric: Metric):
    series = metric_series(logs, metric)
    if series.empty:
        return None
    for factor in stage.factors:
        series[factor] = series['variant'].map(lambda v, f=factor: stage.variants[v][f])
    panel_factors, line_factor = stage.factors[:-1], stage.factors[-1]
    combos = [()]
    for factor in panel_factors:
        combos = [c + (level,) for c in combos for level in stage.levels[factor]]
    panels = []
    titles = {}
    for combo in combos:
        mask = np.ones(len(series), dtype=bool)
        for factor, level in zip(panel_factors, combo):
            mask &= (series[factor] == level).to_numpy()
        title = panel_title(panel_factors, combo)
        titles[title] = combo
        panels.append((title, series[mask]))
    winner = stage.variants.get(stage.winner) if stage.winner else None

    def highlight(title, level):
        if winner is None:
            return False
        return (all(winner[f] == l for f, l in zip(panel_factors, titles[title]))
                and winner[line_factor] == level)

    levels = stage.levels[line_factor]
    labels = [f'{factor_label(line_factor)} = {level_label(line_factor, l)}'
              for l in levels]
    rows = len(stage.levels[panel_factors[0]]) if len(panel_factors) > 1 else None
    return panel_figure(panels, line_factor, levels, labels, metric, logs, rows=rows,
                        highlight=highlight if winner else None)


def final_metric_figure(logs: pd.DataFrame, metric: Metric):
    series = metric_series(logs, metric)
    if series.empty:
        return None
    folds = sorted(series['fold'].unique())
    windows = sorted(series['window'].unique())
    panels = [(f'Fold {f}', series[series['fold'] == f]) for f in folds]
    return panel_figure(panels, 'window', windows, [f'Window {w}' for w in windows], metric, logs)


def overview_figure(logs: pd.DataFrame, line_key: str, line_levels: Sequence,
                    line_labels: Sequence[str], band_label: Optional[str] = None,
                    metrics: Sequence[Metric] = METRICS):
    """Every metric in a 2 x 4 grid, one line per ``line_levels`` value."""
    plt = style.pyplot()
    style.apply()
    ncols = 4
    nrows = int(np.ceil(len(metrics) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(style.FULL_WIDTH, style.FULL_HEIGHT),
                             sharex=True, squeeze=False)
    colors = style.series_colors(len(line_levels))
    for ax, metric in zip(axes.flat, metrics):
        series = metric_series(logs, metric)
        for level, color in zip(line_levels, colors):
            _draw(ax, series[series[line_key] == level] if not series.empty else series,
                  color, 1.5, shade=band_label is not None)
        ax.set_title(metric.label, fontsize=11)
        _finish_axes(ax, metric, logs)
        ax.tick_params(labelsize=10)
    for ax in axes.flat[len(metrics):]:
        ax.set_visible(False)
    _bottom_xlabels(axes)
    extra = [('band', band_label)] if band_label else []
    references = [m for m in metrics if m.reference is not None]
    if references:
        extra.append(('reference', references[0].reference(logs)[1]))
    handles, names = _legend_handles(line_labels, colors, extra)
    fig.tight_layout(rect=(0, LEGEND_STRIP / style.FULL_HEIGHT, 1, 1), h_pad=1.0, w_pad=0.6)
    style.centered_legend(fig, handles, names)
    return fig


# ----------------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------------

def plot_stage(stage_key: str, out_dir: str, base: str = BASE,
               metrics: Sequence[str] = None) -> List[str]:
    """Write every training-curve figure of one stage; returns the paths."""
    stage = load_stage(stage_key, base)
    logs = load_training_logs(stage)
    if logs.empty:
        return []
    chosen = [METRIC_BY_KEY[k] for k in metrics] if metrics else METRICS
    target = os.path.join(out_dir, stage_key)
    written = []
    for metric in chosen:
        fig = (final_metric_figure(logs, metric) if stage.is_final
               else sweep_metric_figure(stage, logs, metric))
        if fig is not None:
            written.append(style.save(fig, os.path.join(target, f'{metric.key}.png')))
    if stage.is_final:
        folds = sorted(logs['fold'].unique())
        fig = overview_figure(logs, 'fold', folds, [f'Fold {f}' for f in folds],
                              band_label='Range Over Windows and Seeds', metrics=chosen)
    else:
        winner = stage.winner or next(iter(stage.variants))
        subset = logs[logs['variant'] == winner]
        seeds = sorted(subset['seed'].unique())
        fig = overview_figure(subset, 'seed', seeds, [f'Seed {s}' for s in seeds], metrics=chosen)
    written.append(style.save(fig, os.path.join(target, 'overview.png')))
    return written


def plot_all(out_dir: str, stages: Optional[Sequence[str]] = None, base: str = BASE) -> Dict[str, List[str]]:
    from src.experiments.sweeps import STAGES
    return {key: plot_stage(key, out_dir, base) for key in (stages or list(STAGES))}
