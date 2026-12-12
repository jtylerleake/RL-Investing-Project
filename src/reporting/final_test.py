"""Final experiment: the selected recipe, 3 folds x 3 windows x 3 seeds, on
test stocks over each window's 2 test years.

Unit of analysis: one (seed, fold, window, stock) daily path per strategy,
from ``test_steps.csv``. Row ``t`` holds the allocation ``w_t`` set at date
``t`` and the portfolio factor after the step ``t -> t+1``; the stock's
growth ``g_t`` over that step is read from the buy-and-hold path.

Uncertainty: each test stock belongs to exactly one fold, so the 50 test
stocks are resampled with replacement (each keeps all its windows and seeds:
a cluster bootstrap). Stocks in the same window share the market, so these
intervals are somewhat optimistic; the window-level breakdown shows that
dependence directly.

Outputs (``<out>/final/``): ``paths.csv`` (one row per path and strategy),
``summary.csv``, ``paired.csv``, ``by_window.csv``, ``timing.csv``,
``transfer.csv`` and the figures ``forest.png``, ``paired.png``,
``timing.png``, ``transfer.png``.
"""

import glob
import json
import os
import re
from typing import Dict, List

import numpy as np
import pandas as pd

from src.reporting import style
from src.reporting.results import BASE
from src.experiments.sweeps import final_root
from src.utils.metrics import get_performance_metrics

AGENT = 'Numeric agent'
BENCHMARKS = ('Long', 'MACD', 'Random')
LABELS = {AGENT: 'PPO Agent', 'Long': 'Buy-and-Hold', 'MACD': 'MACD', 'Random': 'Random'}
ORDER = (AGENT, 'Long', 'MACD', 'Random')
CELL = re.compile(r'seed_(\d+)[\\/]fold_(\d+)_window_(\d+)')
N_BOOT = 10_000
N_PERM = 2_000


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------

def cell_dirs(base: str = BASE) -> List[Dict]:
    out = []
    for path in sorted(glob.glob(os.path.join(final_root(base), 'analysis', 'seed_*', 'fold_*_window_*'))):
        m = CELL.search(path)
        if m and os.path.isfile(os.path.join(path, 'test_steps.csv')):
            s, f, w = map(int, m.groups())
            out.append({'seed': s, 'fold': f, 'window': w, 'path': path})
    return out


def load_paths(base: str = BASE):
    """(metrics per path, raw arrays per agent path). Raw arrays: list of dicts
    with w (allocations), g (stock growth), p1 (P(stock)), keys."""
    rows, raw = [], []
    for cell in cell_dirs(base):
        steps = pd.read_csv(os.path.join(cell['path'], 'test_steps.csv'))
        for stock, sdf in steps.groupby('stock'):
            long = sdf[sdf['strategy'] == 'Long'].sort_values('step')
            L = long['factor'].to_numpy()
            g = L / np.r_[1.0, L[:-1]]
            for strat, p in sdf.groupby('strategy'):
                p = p.sort_values('step')
                factor = np.r_[1.0, p['factor'].to_numpy()]
                w = p['allocation'].to_numpy()
                m = get_performance_metrics(factor)
                m.update({'seed': cell['seed'], 'fold': cell['fold'], 'window': cell['window'], 'stock': stock,
                          'strategy': strat, 'mean allocation': float(w.mean()),
                          'turnover': float(np.abs(np.diff(np.r_[0.0, w])).sum() / len(w)),
                          'start': p['date'].iloc[0], 'end': p['date'].iloc[-1], 'days': len(w)})
                rows.append(m)
                if strat == AGENT:
                    raw.append({'seed': cell['seed'], 'fold': cell['fold'], 'window': cell['window'], 'stock': stock,
                                'w': w, 'g': g, 'p1': p['p_1'].to_numpy()})
    return pd.DataFrame(rows), raw


# ----------------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------------

def cell_means(paths: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Mean over stocks within each (seed, fold, window) cell: cells x strategies."""
    return paths.pivot_table(index=['seed', 'fold', 'window'], columns='strategy', values=metric, aggfunc='mean')


def stock_bootstrap(paths: pd.DataFrame, value_fn, n_boot: int = N_BOOT, seed: int = 0) -> np.ndarray:
    """Cluster bootstrap over test stocks: ``value_fn(frame)`` on resampled
    frames; returns the draws."""
    rng = np.random.default_rng(seed)
    stocks = paths['stock'].unique()
    groups = {s: g for s, g in paths.groupby('stock')}
    draws = []
    for _ in range(n_boot):
        pick = rng.choice(stocks, size=len(stocks), replace=True)
        draws.append(value_fn(pd.concat([groups[s] for s in pick], ignore_index=True)))
    return np.asarray(draws)


def summary_table(paths: pd.DataFrame) -> pd.DataFrame:
    metrics = ['log return', 'annualized return', 'annualized volatility', 'sharpe ratio', 'max drawdown',
               'mean allocation', 'turnover']
    out = {}
    for m in metrics:
        out[m] = cell_means(paths, m).mean()
    tab = pd.DataFrame(out).loc[list(ORDER)]
    # interval for the mean log return (stock cluster bootstrap)
    lr = paths.pivot_table(index=['stock', 'seed', 'window'], columns='strategy', values='log return').reset_index()
    draws = stock_bootstrap(lr, lambda f: f[list(ORDER)].mean().to_numpy(), n_boot=2000)
    tab['log return low'] = np.percentile(draws, 2.5, axis=0)
    tab['log return high'] = np.percentile(draws, 97.5, axis=0)
    return tab


def paired_table(paths: pd.DataFrame) -> pd.DataFrame:
    """Agent minus each benchmark: mean difference with a stock-bootstrap
    interval, stock-window win rate with interval, Wilcoxon signed-rank p on
    stock-window units (seed-averaged), and cells won out of 27."""
    from scipy.stats import wilcoxon
    sw = paths.pivot_table(index=['stock', 'window'], columns='strategy', values='log return', aggfunc='mean').reset_index()
    cells = cell_means(paths, 'log return')
    rows = []
    for b in BENCHMARKS:
        diff = sw[AGENT] - sw[b]
        sub = sw.assign(diff=diff)
        draws = stock_bootstrap(sub, lambda f: np.array([f['diff'].mean(), (f['diff'] > 0).mean()]), n_boot=4000)
        rows.append({'benchmark': b, 'mean diff': diff.mean(), 'diff low': np.percentile(draws[:, 0], 2.5),
                     'diff high': np.percentile(draws[:, 0], 97.5), 'win rate': (diff > 0).mean(),
                     'win low': np.percentile(draws[:, 1], 2.5), 'win high': np.percentile(draws[:, 1], 97.5),
                     'wilcoxon p': float(wilcoxon(diff).pvalue), 'n units': len(diff),
                     'cells won': int((cells[AGENT] > cells[b]).sum()), 'cells': len(cells)})
    return pd.DataFrame(rows)


def by_window(paths: pd.DataFrame) -> pd.DataFrame:
    sw = paths.pivot_table(index=['stock', 'window'], columns='strategy', values='log return', aggfunc='mean').reset_index()
    rows = []
    for w, f in sw.groupby('window'):
        row = {'window': w}
        for s in ORDER:
            row[s] = f[s].mean()
        for b in BENCHMARKS:
            d = f[AGENT] - f[b]
            draws = stock_bootstrap(f.assign(d=d), lambda x: x['d'].mean(), n_boot=2000)
            row[f'vs {b}'] = d.mean()
            row[f'vs {b} low'], row[f'vs {b} high'] = np.percentile(draws, [2.5, 97.5])
        rows.append(row)
    return pd.DataFrame(rows)


def timing_test(raw: List[Dict], n_perm: int = N_PERM, seed: int = 0) -> Dict:
    """Does the order of the agent's positions matter? For every path, shuffle
    its allocations in time (same exposure, random timing) and recompute the
    log return; the null is the mean over paths for each shuffle. Also the
    constant-exposure benchmark (hold the path's mean allocation every day)
    and the information coefficient: Spearman correlation between P(stock)
    at t and the stock's log growth over t -> t+1, per path."""
    from scipy.stats import spearmanr, ttest_1samp
    rng = np.random.default_rng(seed)
    obs, const, null, ics = [], [], np.zeros(n_perm), []
    for r in raw:
        w, g = r['w'], r['g']
        obs.append(np.log1p(w * (g - 1)).sum())
        const.append(np.log1p(w.mean() * (g - 1)).sum())
        perm = rng.permuted(np.broadcast_to(w, (n_perm, len(w))).copy(), axis=1)
        null += np.log1p(perm * (g - 1)).sum(axis=1)
        if np.std(r['p1']) > 0:
            ics.append(spearmanr(r['p1'], np.log(g)).statistic)
    n = len(raw)
    null /= n
    observed = float(np.mean(obs))
    ics = np.asarray(ics)
    return {'observed': observed, 'constant exposure': float(np.mean(const)), 'null mean': float(null.mean()),
            'null low': float(np.percentile(null, 2.5)), 'null high': float(np.percentile(null, 97.5)),
            'p value': float((1 + (null >= observed).sum()) / (n_perm + 1)), 'null': null,
            'ic mean': float(ics.mean()), 'ic t p': float(ttest_1samp(ics, 0).pvalue), 'ic n': int(len(ics)),
            'ic share positive': float((ics > 0).mean()), 'paths': n}


def transfer_table(base: str = BASE) -> pd.DataFrame:
    """Per cell: the selected checkpoint's validation score (validation stocks,
    training years) and test score (test stocks, test years), both as log
    return per year, and buy-and-hold on the same stocks and periods."""
    rows = []
    for cell in cell_dirs(base):
        curve = pd.read_csv(os.path.join(cell['path'], 'checkpoint_curve.csv'))
        sel = curve[curve['selected'] == 1]
        with open(os.path.join(cell['path'], 'meta.json'), encoding='utf-8') as fh:
            meta = json.load(fh)
        tr = [pd.Timestamp(x) for x in meta['training period']]
        ev = [pd.Timestamp(x) for x in meta['evaluation period']]
        years_tr = (tr[1] - tr[0]).days / 365.25
        years_ev = (ev[1] - ev[0]).days / 365.25
        val_bh = _buy_hold(meta['stocks']['val'], tr)
        test = pd.read_csv(os.path.join(cell['path'], 'test_steps.csv'))
        lng = test[test['strategy'] == 'Long'].groupby('stock')['factor'].last()
        rows.append({'seed': cell['seed'], 'fold': cell['fold'], 'window': cell['window'],
                     'val agent': sel.loc[sel['split'] == 'val', 'log return'].mean() / years_tr,
                     'val hold': val_bh / years_tr,
                     'test agent': sel.loc[sel['split'] == 'test', 'log return'].mean() / years_ev,
                     'test hold': float(np.log(lng).mean()) / years_ev})
    out = pd.DataFrame(rows)
    out['val excess'] = out['val agent'] - out['val hold']
    out['test excess'] = out['test agent'] - out['test hold']
    return out


_PRICE_CACHE: Dict[str, pd.Series] = {}


def _buy_hold(stocks, period) -> float:
    """Mean over stocks of log(Close_end / Close_start) inside ``period``
    (total-return closes from the dataset cache)."""
    vals = []
    for s in stocks:
        if s not in _PRICE_CACHE:
            df = pd.read_csv(os.path.join('dataset', f'{s}_data.csv'), index_col=0, parse_dates=True)
            idx = df.index.tz_localize(None) if df.index.tz is not None else df.index
            _PRICE_CACHE[s] = pd.Series(df['Close'].to_numpy(), index=idx)
        c = _PRICE_CACHE[s]
        c = c[(c.index >= period[0].tz_localize(None)) & (c.index < period[1].tz_localize(None))]
        vals.append(np.log(c.iloc[-1] / c.iloc[0]))
    return float(np.mean(vals))


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------

def forest_figure(tab: pd.DataFrame, width: float = style.HALF_WIDTH, height: float = 2.15):
    plt = style.pyplot()
    style.apply()
    fig, ax = plt.subplots(figsize=(width, height))
    ys = np.arange(len(ORDER))[::-1]
    for y, s in zip(ys, ORDER):
        r = tab.loc[s]
        col = style.RED if s == AGENT else style.NAVY
        ax.errorbar(r['log return'], y, xerr=[[r['log return'] - r['log return low']],
                                             [r['log return high'] - r['log return']]],
                    fmt='o', color=col, ms=7, capsize=4, lw=1.6)
        ax.text(r['log return high'] + 0.012, y, f'{r["log return"]:.2f}', va='center', fontsize=10, color=col)
    ax.set_yticks(ys)
    ax.set_yticklabels([LABELS[s] for s in ORDER])
    ax.set_xlabel('Mean Test Log Return (2 Years)')
    ax.grid(axis='y', visible=False)
    ax.set_xlim(left=0)
    fig.tight_layout()
    return fig


def paired_figure(paths: pd.DataFrame, width: float = style.HALF_WIDTH, height: float = 3.2):
    """Distribution of agent-minus-benchmark log return per stock-window
    (seed-averaged), one box per benchmark."""
    plt = style.pyplot()
    style.apply()
    sw = paths.pivot_table(index=['stock', 'window'], columns='strategy', values='log return', aggfunc='mean')
    data = [sw[AGENT] - sw[b] for b in BENCHMARKS]
    fig, ax = plt.subplots(figsize=(width, height))
    parts = ax.violinplot(data, showextrema=False, widths=0.75)
    for pc in parts['bodies']:
        pc.set_facecolor(style.NAVY)
        pc.set_alpha(0.25)
    ax.boxplot(data, widths=0.18, showfliers=False, medianprops={'color': style.RED, 'lw': 2},
               boxprops={'color': style.GRAY}, whiskerprops={'color': style.GRAY}, capprops={'color': style.GRAY})
    for i, d in enumerate(data, start=1):
        ax.plot(i, d.mean(), marker='D', color=style.NAVY, ms=6, zorder=5)
    ax.axhline(0, color=style.GRAY, lw=1.0, ls='--')
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels([f'vs {LABELS[b]}' for b in BENCHMARKS])
    ax.set_ylabel('Agent − Benchmark Log Return')
    ax.grid(axis='x', visible=False)
    fig.tight_layout()
    return fig


def timing_figure(t: Dict, width: float = style.HALF_WIDTH, height: float = 2.9):
    plt = style.pyplot()
    style.apply()
    fig, ax = plt.subplots(figsize=(width, height))
    ax.hist(t['null'], bins=45, color=style.NAVY, alpha=0.55, edgecolor='white', linewidth=0.4)
    ax.axvline(t['observed'], color=style.RED, lw=2.2)
    ax.axvline(t['constant exposure'], color=style.GRAY, lw=1.6, ls='--')
    ymax = ax.get_ylim()[1]
    ax.text(t['observed'], ymax * 0.95, ' Agent', color=style.RED, fontsize=10, va='top')
    ax.text(t['constant exposure'], ymax * 0.80, 'Constant\nExposure ', color=style.GRAY, fontsize=10, va='top',
            ha='right')
    ax.set_xlabel('Mean Test Log Return')
    ax.set_ylabel('Shuffles')
    ax.grid(axis='x', visible=False)
    fig.tight_layout()
    return fig


def transfer_figure(tr: pd.DataFrame, width: float = style.HALF_WIDTH, height: float = 2.9):
    plt = style.pyplot()
    style.apply()
    fig, ax = plt.subplots(figsize=(width, height))
    vals = [tr['val agent'].mean(), tr['val hold'].mean(), tr['test agent'].mean(), tr['test hold'].mean()]
    x = np.array([0, 1, 3, 4])
    cols = [style.RED, style.NAVY, style.RED, style.NAVY]
    ax.bar(x, vals, color=cols, width=0.8)
    for xi, v in zip(x, vals):
        ax.text(xi, v + 0.005, f'{v:.2f}', ha='center', va='bottom', fontsize=10)
    ax.set_xticks([0.5, 3.5])
    ax.set_xticklabels(['Validation\n(Training Years)', 'Test\n(Future Years)'])
    ax.set_ylabel('Log Return per Year')
    ax.grid(axis='x', visible=False)
    from matplotlib.patches import Patch
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    style.centered_legend(fig, [Patch(color=style.RED), Patch(color=style.NAVY)], ['PPO Agent', 'Buy-and-Hold'])
    return fig


# ----------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------

def run(out_dir: str, base: str = BASE) -> List[str]:
    out = os.path.join(out_dir, 'final')
    os.makedirs(out, exist_ok=True)
    paths, raw = load_paths(base)
    written = []

    def save_csv(df, name):
        p = os.path.join(out, name)
        df.to_csv(p)
        written.append(p)

    save_csv(paths, 'paths.csv')
    tab = summary_table(paths)
    save_csv(tab, 'summary.csv')
    save_csv(paired_table(paths), 'paired.csv')
    save_csv(by_window(paths), 'by_window.csv')
    t = timing_test(raw)
    save_csv(pd.Series({k: v for k, v in t.items() if k != 'null'}).to_frame('value'), 'timing.csv')
    tr = transfer_table(base)
    save_csv(tr, 'transfer.csv')
    written.append(style.save(forest_figure(tab), os.path.join(out, 'forest.png')))
    written.append(style.save(paired_figure(paths), os.path.join(out, 'paired.png')))
    written.append(style.save(timing_figure(t), os.path.join(out, 'timing.png')))
    written.append(style.save(transfer_figure(tr), os.path.join(out, 'transfer.png')))
    return written
