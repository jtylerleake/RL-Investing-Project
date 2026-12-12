"""Experiment 1 as a calibration step: figures and tables from the two
screening sweeps (exp1a: network x learning rate, exp1b: learning rate x
rollout steps).

The score of a training run is its final checkpoint's log return on each
validation stock (fold 1, window 1, over the training period), the quantity
the sweeps rank by. Uncertainty comes from a two-level bootstrap: the 7
validation stocks are resampled once per draw and shared by every
configuration (they are the same stocks everywhere), and each
configuration's 3 seeds are resampled independently (different training
runs). From the draws: a 95% interval for each configuration's mean and the
probability that it ranks first.

Outputs (``<out>/calibration/``): ``scores.csv`` (one row per run and stock),
``summary_<stage>.csv`` (per configuration: mean, seed SD, interval, P(best)),
``interaction_<stage>.png``, ``curves_exp1b.png``, ``pbest.png``.
"""

import os
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from src.reporting import style
from src.reporting.results import BASE, Stage, load_stage, stage_cells
from src.reporting.training_curves import factor_label, level_label

STAGES = ('exp1a', 'exp1b')
BENCHMARKS = ('Long', 'MACD', 'Random')
BENCH_LABELS = {'Long': 'Buy-and-Hold', 'MACD': 'MACD', 'Random': 'Random'}
N_BOOT = 10_000


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------

def final_scores(stage: Stage) -> pd.DataFrame:
    """One row per (variant, seed, stock): the final checkpoint's validation
    log return, with one column per factor."""
    rows = []
    for cell in stage_cells(stage):
        path = os.path.join(cell['path'], 'checkpoint_curve.csv')
        if not os.path.isfile(path):
            continue
        curve = pd.read_csv(path)
        val = curve[curve['split'] == 'val']
        last = val[val['timesteps'] == val['timesteps'].max()]
        for _, r in last.iterrows():
            row = {'variant': cell['variant'], 'seed': cell['seed'], 'stock': r['stock'],
                   'log return': float(r['log return'])}
            row.update(stage.variants[cell['variant']])
            rows.append(row)
    return pd.DataFrame(rows)


def validation_curves(stage: Stage) -> pd.DataFrame:
    """Mean validation log return over stocks at every checkpoint:
    (variant, seed, timesteps, log return, factors...)."""
    frames = []
    for cell in stage_cells(stage):
        path = os.path.join(cell['path'], 'checkpoint_curve.csv')
        if not os.path.isfile(path):
            continue
        curve = pd.read_csv(path)
        val = curve[curve['split'] == 'val'].groupby('timesteps', as_index=False)['log return'].mean()
        val['variant'], val['seed'] = cell['variant'], cell['seed']
        for f, lv in stage.variants[cell['variant']].items():
            val[f] = lv
        frames.append(val)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def benchmark_scores(stage: Stage) -> Dict[str, float]:
    """Mean validation log return of each benchmark (identical across
    variants and seeds: same stocks, same period)."""
    summary = pd.read_csv(os.path.join(stage.root, 'sweep_summary.csv'))
    return {b: float(summary.loc[summary['strategy'] == b, 'log return'].mean())
            for b in BENCHMARKS if (summary['strategy'] == b).any()}


# ----------------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------------

def bootstrap_summary(scores: pd.DataFrame, n_boot: int = N_BOOT, seed: int = 0) -> pd.DataFrame:
    """Per variant: mean over seeds and stocks, SD of the seed means, 95%
    bootstrap interval of the mean and P(ranked first)."""
    variants = list(dict.fromkeys(scores['variant']))
    stocks = sorted(scores['stock'].unique())
    seeds = sorted(scores['seed'].unique())
    # cube[v, s, k]: score of variant v, seed s, stock k
    cube = np.full((len(variants), len(seeds), len(stocks)), np.nan)
    vi = {v: i for i, v in enumerate(variants)}
    si = {s: i for i, s in enumerate(seeds)}
    ki = {k: i for i, k in enumerate(stocks)}
    for v, s, k, val in zip(scores['variant'], scores['seed'], scores['stock'], scores['log return']):
        cube[vi[v], si[s], ki[k]] = val
    rng = np.random.default_rng(seed)
    nv, ns, nk = cube.shape
    k_idx = rng.integers(0, nk, size=(n_boot, nk))            # shared stock draw
    s_idx = rng.integers(0, ns, size=(n_boot, nv, ns))        # per-variant seed draw
    draws = np.empty((n_boot, nv))
    for b in range(n_boot):
        sub = cube[:, :, k_idx[b]]                            # v x s x k
        seed_means = np.nanmean(sub, axis=2)                  # v x s
        draws[b] = np.take_along_axis(seed_means, s_idx[b], axis=1).mean(axis=1)
    best = np.bincount(draws.argmax(axis=1), minlength=nv) / n_boot
    seed_means = np.nanmean(cube, axis=2)
    out = pd.DataFrame({
        'variant': variants,
        'mean': np.nanmean(cube, axis=(1, 2)),
        'seed sd': seed_means.std(axis=1, ddof=1),
        'ci low': np.percentile(draws, 2.5, axis=0),
        'ci high': np.percentile(draws, 97.5, axis=0),
        'p best': best,
    })
    return out


def stage_summary(stage: Stage, scores: pd.DataFrame) -> pd.DataFrame:
    summary = bootstrap_summary(scores)
    for f in stage.factors:
        summary[f] = summary['variant'].map(lambda v: stage.variants[v][f])
    summary['winner'] = summary['variant'] == stage.winner
    return summary


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------

def interaction_figure(stage: Stage, summary: pd.DataFrame, x_factor: str, line_factor: str,
                       bench: Dict[str, float], width: float = style.HALF_WIDTH, height: float = 3.3):
    """Mean validation log return against ``x_factor``, one line per level
    of ``line_factor``, 95% bootstrap intervals as error bars; buy-and-hold
    as a dashed reference."""
    plt = style.pyplot()
    style.apply()
    fig, ax = plt.subplots(figsize=(width, height))
    xs = stage.levels[x_factor]
    lines = stage.levels[line_factor]
    colors = style.series_colors(len(lines))
    offsets = np.linspace(-0.08, 0.08, len(lines))
    handles, labels = [], []
    for lv, color, off in zip(lines, colors, offsets):
        sub = summary[summary[line_factor] == lv].set_index(x_factor).loc[xs]
        x = np.arange(len(xs)) + off
        err = np.vstack([sub['mean'] - sub['ci low'], sub['ci high'] - sub['mean']])
        h = ax.errorbar(x, sub['mean'], yerr=err, color=color, marker='o', ms=5, lw=1.8, capsize=3,
                        elinewidth=1.0)
        win = sub['winner'].to_numpy()
        if win.any():
            ax.scatter(x[win], sub['mean'][win], s=150, facecolors='none', edgecolors=style.RED, lw=1.8,
                       zorder=5)
        handles.append(h)
        labels.append(_short(line_factor, lv))
    if 'Long' in bench:
        ax.axhline(bench['Long'], color=style.GRAY, ls='--', lw=1.2)
        ax.text(-0.35, bench['Long'] - 0.04, 'Buy-and-Hold', color=style.GRAY, fontsize=10,
                va='top', ha='left')
    ax.set_xticks(np.arange(len(xs)))
    ax.set_xticklabels([level_label(x_factor, v) for v in xs])
    ax.set_xlim(-0.4, len(xs) - 0.6)
    ax.set_xlabel(factor_label(x_factor))
    ax.set_ylabel('Validation Log Return')
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    style.centered_legend(fig, handles, labels, ncol=len(lines), title=None)
    fig.legends[-1].set_title(factor_label(line_factor) + ':', prop={'size': 11})
    fig.legends[-1]._legend_box.align = 'left'
    return fig


def curves_figure(stage: Stage, curves: pd.DataFrame, bench: Dict[str, float],
                  width: float = style.FULL_WIDTH, height: float = 2.35):
    """Validation log return over training, one panel per learning rate,
    one line per rollout length (mean over seeds, range shaded)."""
    plt = style.pyplot()
    style.apply()
    lrs, ns = stage.levels['lr'], stage.levels['nsteps']
    colors = style.series_colors(len(ns))
    fig, axes = plt.subplots(1, len(lrs), figsize=(width, height), sharey=True)
    handles = []
    for ax, lr in zip(axes, lrs):
        for n, color in zip(ns, colors):
            sub = curves[(curves['lr'] == lr) & (curves['nsteps'] == n)]
            g = sub.groupby('timesteps')['log return']
            m, lo, hi = g.mean(), g.min(), g.max()
            x = m.index / 1e6
            win = stage.winner == f'lr-{lr}_nsteps-{n}'
            h, = ax.plot(x, m.values, color=color, lw=2.4 if win else 1.6)
            ax.fill_between(x, lo.values, hi.values, color=color, alpha=0.15, lw=0)
            if lr == lrs[0]:
                handles.append(h)
        if 'Long' in bench:
            ax.axhline(bench['Long'], color=style.GRAY, ls='--', lw=1.0)
        ax.set_title(f'LR = {level_label("lr", lr)}')
        ax.set_xlabel('Environment Steps (Millions)')
    axes[0].set_ylabel('Validation Log Return')
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    labels = [f'{n} Steps per Update' for n in ns]
    from matplotlib.lines import Line2D
    handles.append(Line2D([], [], color=style.GRAY, ls='--', lw=1.0))
    labels.append('Buy-and-Hold')
    style.centered_legend(fig, handles, labels)
    return fig


def pbest_figure(summaries: Dict[str, pd.DataFrame], stages: Dict[str, Stage],
                 width: float = style.HALF_WIDTH, height: float = 4.75):
    """P(ranked first) per configuration, one panel per stage (stacked)."""
    plt = style.pyplot()
    style.apply()
    fig, axes = plt.subplots(len(summaries), 1, figsize=(width, height), sharex=True)
    for ax, (key, summ) in zip(np.atleast_1d(axes), summaries.items()):
        st = stages[key]
        summ = summ.sort_values('mean')
        names = [', '.join(_short(f, summ_row[f]) for f in st.factors) for _, summ_row in summ.iterrows()]
        colors = [style.RED if w else style.NAVY for w in summ['winner']]
        ax.barh(np.arange(len(summ)), summ['p best'], color=colors, height=0.65)
        ax.set_yticks(np.arange(len(summ)))
        ax.set_yticklabels(names, fontsize=10)
        ax.set_xlim(0, 1)
        ax.set_title({'exp1a': 'Stage 1a', 'exp1b': 'Stage 1b'}[key])
        ax.grid(axis='y', visible=False)
    np.atleast_1d(axes)[-1].set_xlabel('P(Ranked First)')
    fig.tight_layout()
    return fig


def _short(factor: str, level: str) -> str:
    if factor == 'arch':
        return {'small': '2×64', 'medium': '2×128', 'large': '3×256'}[level]
    if factor == 'lr':
        return level
    if factor == 'nsteps':
        return f'n={level}'
    return level


# ----------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------

def run(out_dir: str, base: str = BASE) -> List[str]:
    out = os.path.join(out_dir, 'calibration')
    os.makedirs(out, exist_ok=True)
    written = []
    stages = {k: load_stage(k, base) for k in STAGES}
    scores, summaries, benches = {}, {}, {}
    for key, st in stages.items():
        scores[key] = final_scores(st)
        summaries[key] = stage_summary(st, scores[key])
        benches[key] = benchmark_scores(st)
        path = os.path.join(out, f'summary_{key}.csv')
        summaries[key].to_csv(path, index=False)
        written.append(path)
    all_scores = pd.concat([s.assign(stage=k) for k, s in scores.items()], ignore_index=True)
    path = os.path.join(out, 'scores.csv')
    all_scores.to_csv(path, index=False)
    written.append(path)
    pd.DataFrame([{'stage': k, **v} for k, v in benches.items()]).to_csv(os.path.join(out, 'benchmarks.csv'),
                                                                        index=False)
    written.append(style.save(interaction_figure(stages['exp1a'], summaries['exp1a'], 'lr', 'arch',
                                                 benches['exp1a']), os.path.join(out, 'interaction_exp1a.png')))
    written.append(style.save(interaction_figure(stages['exp1b'], summaries['exp1b'], 'lr', 'nsteps',
                                                 benches['exp1b']), os.path.join(out, 'interaction_exp1b.png')))
    written.append(style.save(curves_figure(stages['exp1b'], validation_curves(stages['exp1b']), benches['exp1b']),
                              os.path.join(out, 'curves_exp1b.png')))
    written.append(style.save(pbest_figure(summaries, stages), os.path.join(out, 'pbest.png')))
    return written
