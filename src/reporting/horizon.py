"""Experiment 2 (horizon): simple, distribution-based results.

* Score of a run: final checkpoint's mean validation log return (as the
  sweep ranks), from ``checkpoint_curve.csv``.
* Distributions of the learning signal: every PPO update logs the mean, std,
  skew, excess kurtosis and quantiles (1%..99%) of the rollout's rewards,
  return targets and advantages (``training_log.csv``). Per configuration
  they are averaged over the updates in the second half of training and
  over the 3 seeds.
* Effective horizon of a configuration: 1 / (1 - gamma * lambda) days, how
  far GAE advantages look ahead.

Outputs (``<out>/horizon/``): ``runs.csv``, ``configs.csv``, ``levels.csv``,
``main_effects.png``, ``rewards_fan.png``, ``signal_fan.png``,
``noise_vs_score.png``.
"""

import os
from typing import Dict, List

import numpy as np
import pandas as pd

from src.reporting import style
from src.reporting.calibration import final_scores
from src.reporting.results import BASE, load_stage, load_training_logs

FACTORS = ('gamma', 'lam', 'eplen')
FACTOR_TITLES = {'gamma': 'Discount γ', 'lam': 'GAE λ', 'eplen': 'Episode Length (Days)'}
QUANTS = ('q01', 'q05', 'q25', 'q50', 'q75', 'q95', 'q99')
SIGNALS = ('reward', 'return', 'advantage')


def run_scores(stage) -> pd.DataFrame:
    s = final_scores(stage)
    return s.groupby(['variant', 'seed', *FACTORS], as_index=False)['log return'].mean()


def config_moments(stage) -> pd.DataFrame:
    logs = load_training_logs(stage)
    logs = logs[logs['update'] > logs.groupby(['variant', 'seed'])['update'].transform('max') * 0.5]
    cols = [f'{s}_{m}' for s in SIGNALS for m in ('mean', 'std', 'skew', 'kurtosis', *QUANTS)]
    per_run = logs.groupby(['variant', 'seed'])[cols].mean().reset_index()
    out = per_run.groupby('variant')[cols].mean().reset_index()
    for f in FACTORS:
        out[f] = out['variant'].map(lambda v: stage.variants[v][f])
    g, l = out['gamma'].astype(float), out['lam'].astype(float)
    out['horizon'] = 1.0 / (1.0 - g * l)
    return out


def level_table(runs: pd.DataFrame, configs: pd.DataFrame, stage) -> pd.DataFrame:
    rows = []
    for f in FACTORS:
        for lv in stage.levels[f]:
            r = runs[runs[f] == lv]['log return']
            c = configs[configs[f] == lv]
            half = 1.96 * r.std(ddof=1) / np.sqrt(len(r))
            row = {'factor': f, 'level': lv, 'mean': r.mean(), 'ci low': r.mean() - half, 'ci high': r.mean() + half,
                   'n runs': len(r)}
            for s in SIGNALS:
                for m in ('std', 'skew', 'kurtosis'):
                    row[f'{s} {m}'] = c[f'{s}_{m}'].mean()
            rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------

def main_effects_figure(levels: pd.DataFrame, stage, width=style.FULL_WIDTH, height=2.0):
    plt = style.pyplot()
    style.apply()
    fig, axes = plt.subplots(1, 3, figsize=(width, height), sharey=True)
    for ax, f in zip(axes, FACTORS):
        sub = levels[levels['factor'] == f].set_index('level').loc[stage.levels[f]]
        x = np.arange(len(sub))
        ax.plot(x, sub['mean'], color=style.NAVY, lw=1.6, zorder=2)
        ax.errorbar(x, sub['mean'], yerr=[sub['mean'] - sub['ci low'], sub['ci high'] - sub['mean']], fmt='o',
                    color=style.NAVY, ms=7, capsize=4, lw=1.4, zorder=3)
        ax.scatter([0], [sub['mean'].iloc[0]], s=160, facecolors='none', edgecolors=style.RED, lw=1.8, zorder=4)
        ax.set_xticks(x)
        ax.set_xticklabels(list(sub.index))
        ax.set_xlim(-0.4, len(sub) - 0.6)
        ax.set_title(FACTOR_TITLES[f])
        ax.grid(axis='x', visible=False)
    axes[0].set_ylabel('Validation Log Return')
    axes[1].set_xlabel('Shorter Horizon → Longer Horizon', labelpad=6)
    fig.tight_layout()
    return fig


def fan_axes(ax, configs: pd.DataFrame, prefix: str, color: str, label_x: bool = True):
    c = configs.sort_values(['horizon', 'eplen'], key=lambda s: s.astype(float)).reset_index(drop=True)
    x = np.arange(len(c))
    ax.vlines(x, c[f'{prefix}_q01'], c[f'{prefix}_q99'], color=color, lw=1.0, alpha=0.35)
    ax.vlines(x, c[f'{prefix}_q05'], c[f'{prefix}_q95'], color=color, lw=3.0, alpha=0.55)
    ax.vlines(x, c[f'{prefix}_q25'], c[f'{prefix}_q75'], color=color, lw=6.0, alpha=0.95)
    ax.scatter(x, c[f'{prefix}_q50'], color='white', s=10, zorder=3, edgecolors=style.GRAY, linewidths=0.4)
    ax.axhline(0, color=style.GRAY, lw=0.8, ls='--')
    ticks = [0, len(c) // 2, len(c) - 1]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f'{c.loc[i, "horizon"]:.0f} d' for i in ticks])
    ax.grid(axis='x', visible=False)
    if label_x:
        ax.set_xlabel('27 Configurations, by Effective Horizon 1/(1−γλ)')
    return c


def _fan_legend(fig, color):
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=color, lw=6), Line2D([], [], color=color, lw=3, alpha=0.55),
               Line2D([], [], color=color, lw=1, alpha=0.35)]
    style.centered_legend(fig, handles, ['Middle 50%', 'Middle 90%', 'Middle 98%'])


def rewards_fan_figure(configs, width=style.HALF_WIDTH, height=3.2):
    plt = style.pyplot()
    style.apply()
    fig, ax = plt.subplots(figsize=(width, height))
    fan_axes(ax, configs, 'reward', style.NAVY)
    ax.set_ylabel('Daily Reward')
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    _fan_legend(fig, style.NAVY)
    return fig


def signal_fan_figure(configs, width=style.FULL_WIDTH, height=2.6):
    plt = style.pyplot()
    style.apply()
    fig, axes = plt.subplots(1, 2, figsize=(width, height))
    for ax, (prefix, title, col) in zip(axes, (('return', 'Return Targets', style.NAVY),
                                               ('advantage', 'Advantages', style.RED))):
        fan_axes(ax, configs, prefix, col)
        ax.set_title(title)
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    _fan_legend(fig, style.GRAY)
    return fig


def noise_vs_score_figure(configs, scores: pd.DataFrame, stage, width=style.HALF_WIDTH, height=3.3):
    plt = style.pyplot()
    style.apply()
    m = configs.merge(scores.groupby('variant', as_index=False)['log return'].mean(), on='variant')
    fig, ax = plt.subplots(figsize=(width, height))
    lams = stage.levels['lam']
    colors = style.series_colors(len(lams))
    handles = []
    for lv, col in zip(lams, colors):
        s = m[m['lam'] == lv]
        handles.append(ax.scatter(s['advantage_std'], s['log return'], color=col, s=38, zorder=3))
    b = np.polyfit(m['advantage_std'], m['log return'], 1)
    xs = np.linspace(m['advantage_std'].min(), m['advantage_std'].max(), 50)
    ax.plot(xs, np.polyval(b, xs), color=style.GRAY, lw=1.2, ls='--')
    ax.set_xlabel('Advantage Std (Learning-Signal Noise)')
    ax.set_ylabel('Validation Log Return')
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    style.centered_legend(fig, handles, [f'λ = {lv}' for lv in lams])
    return fig, m


# ----------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------

def run(out_dir: str, base: str = BASE) -> List[str]:
    from scipy.stats import pearsonr, spearmanr
    out = os.path.join(out_dir, 'horizon')
    os.makedirs(out, exist_ok=True)
    stage = load_stage('exp2', base)
    runs = run_scores(stage)
    configs = config_moments(stage)
    levels = level_table(runs, configs, stage)
    written = []
    for df, name in ((runs, 'runs.csv'), (configs, 'configs.csv'), (levels, 'levels.csv')):
        p = os.path.join(out, name)
        df.to_csv(p, index=False)
        written.append(p)
    written.append(style.save(main_effects_figure(levels, stage), os.path.join(out, 'main_effects.png')))
    written.append(style.save(rewards_fan_figure(configs), os.path.join(out, 'rewards_fan.png')))
    written.append(style.save(signal_fan_figure(configs), os.path.join(out, 'signal_fan.png')))
    fig, merged = noise_vs_score_figure(configs, runs, stage)
    written.append(style.save(fig, os.path.join(out, 'noise_vs_score.png')))
    r, p = pearsonr(merged['advantage_std'], merged['log return'])
    rho, prho = spearmanr(merged['advantage_std'], merged['log return'])
    corr = pd.DataFrame([{'pearson r': r, 'pearson p': p, 'spearman rho': rho, 'spearman p': prho, 'n': len(merged)}])
    corr.to_csv(os.path.join(out, 'correlation.csv'), index=False)
    written.append(os.path.join(out, 'correlation.csv'))
    return written
