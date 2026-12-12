"""Data capture for the statistical analysis of training and evaluation.

Nothing here changes what is trained or evaluated; it only records it. Every
(training seed, fold, window) cell gets its own directory,
``<Analysis save path>/seed_<s>/fold_<f>_window_<w>/``, holding:

``meta.json`` (training)
    the cell: seeds, stocks, periods, hyperparameters, rollout size.
``probe_states.npz`` (training)
    the fixed probe set: observations from the cell's validation stocks over
    its training period, each tick once per allocation level, with the stock
    and date of every state. The same for every training seed.
``training_log.csv`` (training, one row per PPO update, written as it runs)
    * SB3's own update metrics (``train/approx_kl``, ``train/clip_fraction``,
      ``train/entropy_loss`` = -mean policy entropy on the rollout,
      ``train/explained_variance``, losses, learning rate, clip range);
    * moments and quantiles of the rollout's raw per-step rewards, raw GAE
      advantages, value estimates and returns, and of the episode returns
      completed in the rollout; mean allocation of the actions taken;
    * probe-state policy statistics after the update: mean entropy (nats;
      max ln K), mean expected and greedy allocation, and change from the
      previous update (greedy-action agreement, mean KL, mean total
      variation). Row ``update = 0`` is the untrained network (probe only).
``probe_policy.npz`` (training)
    ``probs[k, i, a]``: probability of action ``a`` on probe state ``i``
    after update ``k`` (k = 0 untrained), and the ``allocation_levels``, so
    any policy-change measure can be recomputed.
``rollouts/update_<k>.npz`` (training, optional: ``Log rollout arrays``)
    the raw arrays of update k's rollout, shape ``(n_steps, n_envs)``:
    rewards (before SB3's truncation bootstrap), actions, episode starts,
    values, log-probs, GAE advantages (before minibatch normalization, which
    only shifts and scales them, so shape statistics are the same) and
    returns.
``checkpoint_curve.csv`` (inference)
    every checkpoint scored on every validation stock (training period) and,
    with ``Log checkpoint curves`` in the full protocol, every test stock
    (evaluation period), and which one was selected.
``test_steps.csv`` (inference)
    the agent and every benchmark on every test stock, step by step: date,
    action, target allocation, the agent's action probabilities ``p_<a>``,
    portfolio factor (marked to market) and reward.
"""

import csv
import json
import os
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
from scipy import stats
from stable_baselines3.common.callbacks import BaseCallback

QUANTILES = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)
PROBE_BATCH = 8192
EPS = 1e-12


# ----------------------------------------------------------------------------
# Statistics helpers
# ----------------------------------------------------------------------------

def distribution_stats(values, prefix: str) -> Dict[str, float]:
    """``{prefix_n, _mean, _std, _skew, _kurtosis, _min, _q01 .. _q99, _max}``
    of the finite values. Std is the population std; skew and kurtosis are the
    (biased) sample moments, kurtosis as excess (normal = 0); NaN when
    undefined (fewer than 2 values or zero variance)."""
    x = np.asarray(values, dtype=np.float64).ravel()
    x = x[np.isfinite(x)]
    out = {f'{prefix}_n': int(x.size)}
    if x.size == 0:
        for key in ('mean', 'std', 'skew', 'kurtosis', 'min', 'max',
                    *(f'q{int(q * 100):02d}' for q in QUANTILES)):
            out[f'{prefix}_{key}'] = float('nan')
        return out
    std = float(np.std(x))
    out[f'{prefix}_mean'] = float(np.mean(x))
    out[f'{prefix}_std'] = std
    if x.size > 1 and std > 0:
        out[f'{prefix}_skew'] = float(stats.skew(x))
        out[f'{prefix}_kurtosis'] = float(stats.kurtosis(x))
    else:
        out[f'{prefix}_skew'] = out[f'{prefix}_kurtosis'] = float('nan')
    out[f'{prefix}_min'] = float(np.min(x))
    for q, v in zip(QUANTILES, np.quantile(x, QUANTILES)):
        out[f'{prefix}_q{int(q * 100):02d}'] = float(v)
    out[f'{prefix}_max'] = float(np.max(x))
    return out


def categorical_entropy(probs) -> np.ndarray:
    """Entropy (nats) of each row of action probabilities ``(..., K)``; 0
    for a certain policy, ``ln K`` for a uniform one."""
    p = np.clip(np.asarray(probs, dtype=np.float64), EPS, 1.0)
    return -(p * np.log(p)).sum(axis=-1)


def categorical_kl(p, q) -> np.ndarray:
    """KL(p || q) in nats, row-wise over the last axis."""
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1.0)
    q = np.clip(np.asarray(q, dtype=np.float64), EPS, 1.0)
    return (p * np.log(p / q)).sum(axis=-1)


def policy_action_probabilities(model, observations: Dict[str, np.ndarray]) -> np.ndarray:
    """Action probabilities ``(n, K)`` of ``model``'s policy for a batch of
    dict observations."""
    import torch as th

    policy = model.policy
    chunks = []
    n = len(next(iter(observations.values())))
    with th.no_grad():
        for start in range(0, n, PROBE_BATCH):
            batch = {k: v[start:start + PROBE_BATCH] for k, v in observations.items()}
            obs_tensor, _ = policy.obs_to_tensor(batch)
            chunks.append(policy.get_distribution(obs_tensor).distribution.probs.cpu().numpy())
    return np.concatenate(chunks).astype(np.float64)


def probe_policy_stats(probs: np.ndarray, previous: Optional[np.ndarray],
                       levels: Sequence[float]) -> Dict[str, float]:
    """Policy statistics on the probe states, and change from ``previous``
    (both ``(n, K)`` action probabilities)."""
    levels = np.asarray(levels, dtype=np.float64)
    greedy = probs.argmax(axis=1)
    row = {
        'probe_entropy_mean': float(categorical_entropy(probs).mean()),
        'probe_expected_allocation_mean': float((probs @ levels).mean()),
        'probe_greedy_allocation_mean': float(levels[greedy].mean()),
    }
    if previous is None:
        row.update(probe_action_agreement=float('nan'), probe_kl_mean=float('nan'),
                   probe_tv_mean=float('nan'))
    else:
        row.update(
            probe_action_agreement=float((greedy == previous.argmax(axis=1)).mean()),
            probe_kl_mean=float(categorical_kl(previous, probs).mean()),
            probe_tv_mean=float(0.5 * np.abs(probs - previous).sum(axis=1).mean()),
        )
    return row


def trading_behavior(allocations: Sequence[float], episode_reward: float) -> Dict[str, float]:
    """Over the allocations held during the episode's steps (step ``i`` is
    held at ``allocations[i]``; the episode starts in cash): mean
    allocation, share of steps invested (allocation > 0), mean |change in
    allocation| per step, mean length (steps) of invested spells, and log
    return per allocation-weighted day invested. For binary 0/1 allocations
    these are: share of days long, position changes per day, mean holding
    period, log return per day long."""
    held = np.asarray(allocations, dtype=np.float64)
    n = held.size
    if n == 0:
        return {'mean allocation': 0.0, 'fraction invested': 0.0, 'turnover': 0.0,
                'mean holding period': 0.0, 'log return per allocation-day': 0.0}
    turnover = float(np.abs(np.diff(np.concatenate([[0.0], held]))).sum() / n)
    runs, length = [], 0
    for invested in held > 0:
        if invested:
            length += 1
        elif length:
            runs.append(length)
            length = 0
    if length:
        runs.append(length)
    exposure = float(held.sum())
    return {
        'mean allocation': float(exposure / n),
        'fraction invested': float((held > 0).mean()),
        'turnover': turnover,
        'mean holding period': float(np.mean(runs)) if runs else 0.0,
        'log return per allocation-day': float(episode_reward / exposure) if exposure else 0.0,
    }


def return_moments(portfolio_factors: Sequence[float]) -> Dict[str, float]:
    """Mean, std, skew and excess kurtosis of the daily simple returns of a
    portfolio-factor path (cash days count as 0 return)."""
    f = np.asarray(portfolio_factors, dtype=np.float64)
    with np.errstate(divide='ignore', invalid='ignore'):
        r = np.diff(f) / f[:-1]
    s = distribution_stats(r, 'r')
    return {'daily return mean': s['r_mean'], 'daily return std': s['r_std'],
            'daily return skew': s['r_skew'], 'daily return kurtosis': s['r_kurtosis']}


# ----------------------------------------------------------------------------
# Files
# ----------------------------------------------------------------------------

def cell_dir(root: str, seed: int, fold_idx: int, window_idx: int) -> str:
    return os.path.join(root, f'seed_{seed}', f'fold_{fold_idx + 1}_window_{window_idx + 1}')


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if hasattr(value, 'isoformat'):
        return value.isoformat()
    return str(value)


def write_json(path: str, data: Dict) -> None:
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, default=_json_default)


class CsvLog:
    """Append-only CSV whose columns are fixed by the first row; later rows
    may omit columns (left blank) but not add new ones. Rows are flushed as
    they are written so a crashed run keeps its history."""

    def __init__(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        self.path = path
        self._file = open(path, 'w', newline='', encoding='utf-8')
        self._writer = None

    def write(self, row: Dict) -> None:
        if self._writer is None:
            self._writer = csv.DictWriter(self._file, fieldnames=list(row), restval='',
                                          extrasaction='raise')
            self._writer.writeheader()
        self._writer.writerow(row)
        self._file.flush()

    def write_many(self, rows: Iterable[Dict]) -> None:
        for row in rows:
            self.write(row)

    def close(self) -> None:
        if not self._file.closed:
            self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# ----------------------------------------------------------------------------
# Probe states
# ----------------------------------------------------------------------------

def build_probe_states(datasets: Dict, stocks: List[str], period, max_ticks: int,
                       seed: int, levels: Sequence[float] = (0.0, 1.0),
                       drawdown: bool = False) -> Dict[str, np.ndarray]:
    """Up to ``max_ticks`` (stock, tick) pairs sampled without replacement
    (seeded) from ``stocks`` over ``period``, each paired with every
    allocation level (all ticks at the first level, then all at the next,
    ...). Returns ``{'market', 'position', 'stock', 'date', 'tick'}``, plus
    ``'drawdown'`` (all 0: probed at a portfolio peak) with ``drawdown``."""
    pool = []
    for stock in stocks:
        first, last = datasets[stock].tick_bounds(period)
        pool.extend((stock, t) for t in range(first, last + 1))
    if not pool:
        raise ValueError("No probe states in this period")
    rng = np.random.default_rng(seed)
    chosen = sorted(rng.choice(len(pool), size=min(max_ticks, len(pool)), replace=False))
    picks = [pool[i] for i in chosen]
    market = np.stack([datasets[s].observations[t] for s, t in picks])
    n, k = len(picks), len(levels)
    extra = {'drawdown': np.zeros((n * k, 1), dtype=np.float32)} if drawdown else {}
    return {
        **extra,
        'market': np.concatenate([market] * k),
        'position': np.repeat(np.asarray(levels, dtype=np.float32), n).reshape(-1, 1),
        'stock': np.array([s for s, _ in picks] * k),
        'date': np.array([str(datasets[s].dates[t].date()) for s, t in picks] * k),
        'tick': np.array([t for _, t in picks] * k),
    }


def probe_observations(probe: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    obs = {'market': probe['market'], 'position': probe['position']}
    if 'drawdown' in probe:
        obs['drawdown'] = probe['drawdown']
    return obs


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------

class TrainingTracker(BaseCallback):
    """Records one ``training_log.csv`` row (and optionally the raw rollout
    arrays) per PPO update, plus the policy on the probe states.

    SB3's order per iteration is: rollout start -> steps -> GAE -> rollout
    end -> (log dump) -> update. So the rollout's data is read at rollout
    end, and the update that consumed it is complete at the next rollout
    start (or at training end, for the last one): that is when the update's
    ``train/*`` metrics are still in SB3's logger and the new policy can be
    probed.
    """

    def __init__(self, save_dir: str, probe: Optional[Dict[str, np.ndarray]] = None,
                 log_rollout_arrays: bool = True,
                 allocation_levels: Sequence[float] = (0.0, 1.0), verbose: int = 0) -> None:
        super().__init__(verbose)
        self.save_dir = save_dir
        self.probe = probe
        self.levels = np.asarray(allocation_levels, dtype=np.float64)
        self.log_rollout_arrays = log_rollout_arrays
        self.n_updates = 0
        self.probe_history: List[np.ndarray] = []
        self._log: Optional[CsvLog] = None
        self._steps: Dict[str, list] = {}
        self._pending: Optional[Dict] = None
        self._untrained_row: Optional[Dict] = None

    # -- helpers --------------------------------------------------------
    def _probe(self) -> Dict[str, float]:
        if self.probe is None:
            return {}
        probs = policy_action_probabilities(self.model, probe_observations(self.probe))
        previous = self.probe_history[-1] if self.probe_history else None
        self.probe_history.append(probs.astype(np.float32))
        return probe_policy_stats(probs, previous, self.levels)

    def _save_probe_history(self) -> None:
        # once, at the end: rewriting the growing history every update cost
        # O(updates^2) (minutes per cell); an unfinished cell is redone anyway
        if self.probe_history:
            np.savez_compressed(os.path.join(self.save_dir, 'probe_policy.npz'),
                                probs=np.stack(self.probe_history), allocation_levels=self.levels)

    def _finish_update(self) -> None:
        """Write the row for the update that just consumed ``_pending``."""
        if self._pending is None:
            return
        self.n_updates += 1
        train = {k: float(v) for k, v in self.model.logger.name_to_value.items()
                 if k.startswith('train/')}
        row = {'update': self.n_updates, 'timesteps': self.num_timesteps, **train,
               **self._pending['stats'], **self._probe()}
        if self._untrained_row is not None:
            # update 0 has only probe columns: write it under the full header
            self._log.write({key: self._untrained_row.get(key, '') for key in row})
            self._untrained_row = None
        self._log.write(row)
        if self.log_rollout_arrays:
            np.savez_compressed(
                os.path.join(self.save_dir, 'rollouts', f'update_{self.n_updates:04d}.npz'),
                **self._pending['arrays'])
        self._pending = None

    # -- SB3 hooks -------------------------------------------------------
    def _on_training_start(self) -> None:
        os.makedirs(self.save_dir, exist_ok=True)
        if self.log_rollout_arrays:
            os.makedirs(os.path.join(self.save_dir, 'rollouts'), exist_ok=True)
        if self.probe is not None:
            np.savez_compressed(os.path.join(self.save_dir, 'probe_states.npz'), **self.probe)
        self._log = CsvLog(os.path.join(self.save_dir, 'training_log.csv'))
        # update 0: the untrained network (written with the first full row)
        self._untrained_row = {'update': 0, 'timesteps': 0, **self._probe()}

    def _on_rollout_start(self) -> None:
        self._finish_update()
        self._steps = {'rewards': [], 'actions': [], 'dones': []}
        self._episodes: List[float] = []
        self._episode_lengths: List[int] = []

    def _on_step(self) -> bool:
        # copied now: SB3 adds the truncation bootstrap to `rewards` in place
        # after this hook
        self._steps['rewards'].append(np.array(self.locals['rewards'], dtype=np.float64))
        self._steps['actions'].append(np.array(self.locals['actions']).reshape(-1))
        self._steps['dones'].append(np.array(self.locals['dones'], dtype=bool))
        for info in self.locals.get('infos', ()):
            episode = info.get('episode')
            if episode is not None:
                self._episodes.append(float(episode['r']))
                self._episode_lengths.append(int(episode['l']))
        return True

    def _on_rollout_end(self) -> None:
        buffer = self.model.rollout_buffer
        rewards = np.stack(self._steps['rewards'])
        actions = np.stack(self._steps['actions'])
        arrays = {
            'rewards': rewards.astype(np.float32),
            'actions': actions.astype(np.int8),
            'dones': np.stack(self._steps['dones']),
            'episode_starts': buffer.episode_starts.astype(bool),
            'values': buffer.values.astype(np.float32),
            'log_probs': buffer.log_probs.astype(np.float32),
            'advantages': buffer.advantages.astype(np.float32),
            'returns': buffer.returns.astype(np.float32),
        }
        stats_row = {
            **distribution_stats(rewards, 'reward'),
            **distribution_stats(buffer.advantages, 'advantage'),
            **distribution_stats(buffer.values, 'value'),
            **distribution_stats(buffer.returns, 'return'),
            **distribution_stats(self._episodes, 'episode_return'),
            'episode_length_mean': float(np.mean(self._episode_lengths)) if self._episode_lengths else float('nan'),
            'rollout_allocation_mean': float(self.levels[actions.astype(int)].mean()),
        }
        self._pending = {'stats': stats_row, 'arrays': arrays}

    def _on_training_end(self) -> None:
        self._finish_update()
        if self._untrained_row is not None:  # no update ran
            self._log.write(self._untrained_row)
            self._untrained_row = None
        self._save_probe_history()
        if self._log is not None:
            self._log.close()


# ----------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------

def step_rows(strategy: str, results: Dict[str, Dict], n_actions: int) -> Iterable[Dict]:
    """``test_steps.csv`` rows for one strategy's ``evaluate`` results. Step
    ``i`` is the action taken on ``date`` (target ``allocation``) and the
    factor/reward after it; ``p_<a>`` are the agent's action probabilities
    (blank for benchmarks)."""
    for stock, rec in results.items():
        probs = rec.get('action probs') or [None] * len(rec['actions'])
        for i, (date, action, allocation, p, reward) in enumerate(zip(
                rec['dates'], rec['actions'], rec['allocations'], probs, rec['step rewards'])):
            row = {'strategy': strategy, 'stock': stock, 'step': i, 'date': date,
                   'action': action, 'allocation': allocation}
            row.update({f'p_{a}': '' if p is None else p[a] for a in range(n_actions)})
            row.update(factor=rec['portfolio factors'][i + 1], reward=reward)
            yield row


def checkpoint_rows(timesteps: int, split: str, results: Dict[str, Dict],
                    selected: bool) -> Iterable[Dict]:
    """``checkpoint_curve.csv`` rows: one checkpoint on one split's stocks."""
    for stock, rec in results.items():
        probs = rec.get('action probs') or []
        yield {
            'timesteps': timesteps, 'split': split, 'stock': stock, 'selected': int(selected),
            'cumulative return': rec['cumulative return'],
            'log return': rec['log return'],
            'episode reward': rec['episode reward'],
            'sharpe ratio': rec['sharpe ratio'],
            'mean allocation': rec['mean allocation'],
            'turnover': rec['turnover'],
            'policy entropy mean': float(categorical_entropy(probs).mean()) if probs else float('nan'),
        }
