"""Turn per-ticker timeseries into trading environments.

For each ticker the features are min-max scaled and cut into sliding windows
of ``observation_window`` rows, shape ``(n_windows, observation_window,
n_features)``: the agent's market observations. Window ``i`` ends at row
``i + observation_window - 1`` of the frame, and its price target is the
``target`` column at that row.

No look-ahead: in experiments the scaler of each ticker is fit only on its
rows inside the walk-forward window's training period (``fit_period``), so
training and validation observations lie in [0, 1] and later (test) values
may fall outside it. The arrays depend on the ticker and the window, so
they are built once per window and shared by every fold's environments.
"""

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import VecEnv

from src.pipeline.features import compute_features
from src.utils.logging import get_logger

SCALERS = {'minmax': MinMaxScaler, 'zscore': StandardScaler}


# ----------------------------------------------------------------------------
# Feature arrays
# ----------------------------------------------------------------------------

@dataclass
class TickerDataset:
    """Observation windows, price targets and dates for one ticker. Index
    ``t`` of every array is the observation window ending on ``dates[t]``."""
    observations: np.ndarray  # float32 (n_windows, observation_window, n_features)
    targets: np.ndarray       # (n_windows,)
    dates: pd.Index           # (n_windows,)

    def tick_bounds(self, period) -> List[int]:
        """``[first, last]`` ticks whose dates fall in the half-open date
        range ``period = (start, end)``. An episode over these bounds acts on
        every date in the period and ends on its last one."""
        first = int(self.dates.searchsorted(period[0], side='left'))
        last = int(self.dates.searchsorted(period[1], side='left')) - 1
        if last <= first:
            raise ValueError(f"Fewer than 2 observations between {period[0]} and {period[1]}")
        return [first, last]


def build_ticker_dataset(df: pd.DataFrame, features: List[str], target: str,
                         observation_window: int, fit_period=None,
                         scaling: str = 'minmax') -> TickerDataset:
    """Compute ``features`` (raw columns or derived ones, see
    ``src/pipeline/features.py``), scale them and window them.

    Leading rows where a derived feature is undefined are dropped. The
    scaler (``'minmax'`` to [0, 1], or ``'zscore'`` to mean 0 / std 1) is fit
    on the rows whose dates fall in the half-open ``fit_period = (start,
    end)`` (the training period: no look-ahead) and applied to every row.
    Without a ``fit_period`` it is fit on the whole frame, which looks
    ahead: only for unit tests and toy data."""
    if scaling not in SCALERS:
        raise ValueError(f"scaling must be one of {list(SCALERS)}, got {scaling!r}")
    frame = compute_features(df, features)
    valid = frame.notna().all(axis=1).to_numpy() & np.isfinite(frame.to_numpy(dtype=np.float64)).all(axis=1)
    if not valid.any():
        raise ValueError("no rows with all features defined")
    first = int(np.argmax(valid))
    if not valid[first:].all():
        bad = frame.index[first:][~valid[first:]][0]
        raise ValueError(f"undefined feature value on {bad} (after the warm-up rows)")
    df, frame = df.iloc[first:], frame.iloc[first:]
    values = frame.to_numpy(dtype=np.float64)
    if fit_period is not None:
        fit_rows = (df.index >= fit_period[0]) & (df.index < fit_period[1])
        if fit_rows.sum() < 2:
            raise ValueError(f"fewer than 2 rows to fit the scaler in {fit_period}")
        scaler = SCALERS[scaling]().fit(values[fit_rows])
    else:
        scaler = SCALERS[scaling]().fit(values)
    scaled = scaler.transform(values)
    # (n_windows, n_features, observation_window): a strided view, no copy yet
    windows = sliding_window_view(scaled, observation_window, axis=0)
    if windows.shape[0] == 0:
        raise ValueError(f"Need at least {observation_window} rows to build one window, got {len(df)}")
    # float32 like the observation space; not clipped: values outside the
    # fit period's range are real information (e.g. a new price high)
    observations = np.ascontiguousarray(windows.transpose(0, 2, 1), dtype=np.float32)
    targets = df[target].to_numpy(dtype=np.float64)[observation_window - 1:]
    return TickerDataset(observations=observations, targets=targets,
                         dates=df.index[observation_window - 1:])


def build_ticker_datasets(timeseries: Dict[str, pd.DataFrame], features: List[str],
                          target: str, observation_window: int, fit_period=None,
                          scaling: str = 'minmax', logger=None) -> Dict[str, TickerDataset]:
    """``build_ticker_dataset`` for every ticker, preserving dict order."""
    datasets = {}
    for ticker, df in timeseries.items():
        datasets[ticker] = build_ticker_dataset(df, features, target, observation_window,
                                                fit_period, scaling)
        if logger:
            logger.info(f"Built {len(datasets[ticker].targets)} observation windows for {ticker}")
    return datasets


# ----------------------------------------------------------------------------
# Environments
# ----------------------------------------------------------------------------

DEFAULT_ALLOCATION_LEVELS = (0.0, 1.0)
REWARDS = ('log return', 'excess log return')


def check_allocation_levels(levels) -> np.ndarray:
    """``levels`` as an array, if they are increasing fractions of the
    portfolio in [0, 1] that include 0 (cash, where every episode starts and
    benchmarks go to sell) and 1 (fully invested, where benchmarks buy)."""
    arr = np.asarray(levels, dtype=np.float64)
    if (arr.ndim != 1 or arr.size < 2 or np.any(np.diff(arr) <= 0)
            or arr[0] != 0.0 or arr[-1] != 1.0):
        raise ValueError(f"allocation levels must increase from 0.0 to 1.0, got {list(levels)}")
    return arr


def check_costs(transaction_cost: float, drawdown_penalty: float) -> None:
    """``transaction_cost`` is a fraction of the amount traded, in [0, 1);
    ``drawdown_penalty`` is a non-negative weight."""
    if not 0.0 <= float(transaction_cost) < 1.0:
        raise ValueError(f"transaction cost must be in [0, 1), got {transaction_cost}")
    if float(drawdown_penalty) < 0.0:
        raise ValueError(f"drawdown penalty must be non-negative, got {drawdown_penalty}")


def market_spaces(shape, observe_drawdown: bool = False) -> spaces.Dict:
    """Observation space: the market window, the allocation held and, with
    ``observe_drawdown``, the portfolio's current drawdown."""
    parts = {
        # scaled features: [0, 1] on the scaler's fit period, unbounded after it
        'market': spaces.Box(low=-np.inf, high=np.inf, shape=shape, dtype=np.float32),
        'position': spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32),
    }
    if observe_drawdown:
        parts['drawdown'] = spaces.Box(low=0.0, high=np.inf, shape=(1,), dtype=np.float32)
    return spaces.Dict(parts)


def check_reward(reward: str) -> bool:
    """True for the excess-over-buy-and-hold reward."""
    if reward not in REWARDS:
        raise ValueError(f"reward must be one of {REWARDS}, got {reward!r}")
    return reward == 'excess log return'


class AllocationEnv(gym.Env):
    """One stock and cash, traded daily by choosing a target allocation.

    * Action ``k``: hold fraction ``allocation_levels[k]`` of the portfolio
      in the stock (rest in cash). ``(0, 1)`` is the binary cash/long setup.
    * Timing: the action chosen on tick ``t`` (after seeing the window
      ending at ``t``'s close) is executed at that close and held over the
      step ``t -> t + 1`` (no execution delay).
    * Observation at tick ``t``: ``{'market': observations[t], 'position':
      [allocation]}``, the allocation held coming into ``t`` (0 at reset).
    * Reward (``reward='excess log return'``): the portfolio's log return in
      excess of holding the stock, ``log((1 - w) + w * g) - log(g)`` with
      ``g = prices[t] / prices[t-1]``. Holding (w = 1) earns exactly 0, so an
      episode's total reward is ``log(V_agent / V_buy_and_hold)``.
    * Reward (``reward='log return'``) for the step ``t-1 -> t`` at the chosen allocation ``w``:
      ``log((1 - w) + w * prices[t] / prices[t-1])``, the portfolio's log
      return. No fees, and ``w`` is kept constant between actions (i.e. the
      portfolio is rebalanced to ``w`` daily, free), so an episode's total
      reward is exactly ``log`` of its final portfolio factor.
    * ``info['total_profit']``: the portfolio factor, marked to market every
      step (gym-anytrading only updated it on trades and at the end).
    * Transaction cost ``c`` (default 0): changing the allocation from
      ``w_prev`` to ``w`` costs ``c * |w - w_prev|`` of the portfolio, so the
      step's growth is ``((1 - w) + w * g) * (1 - c * |w - w_prev|)``. It is
      in the portfolio factor and in either reward. Episodes start in cash,
      so the first purchase pays it too.
    * Drawdown penalty ``k`` (default 0): with ``D_t = log(peak / value)``
      the episode's current drawdown (peak: the highest portfolio factor so
      far this episode), the reward also loses ``k * max(0, D_t - D_{t-1})``,
      i.e. only new drawdown is penalized, not recovery. ``observe_drawdown``
      adds ``'drawdown': [D_t]`` to the observation (the state the penalty
      depends on). With costs and the penalty the allocation held and the
      drawdown carry over to later rewards, so the problem is sequential.
    * Episodes are truncated (not terminated) at ``_end_tick``, so PPO
      bootstraps from the value of the last state.

    Episodes run from ``_start_tick`` to ``_end_tick`` (absolute ticks into
    the arrays); ``set_window`` moves them (training / evaluation periods).
    With an ``episode_length``, every reset instead starts at a random tick
    in the window (drawn from the env's own seeded generator) and runs that
    many steps; otherwise every episode covers the whole window.
    """

    metadata = {'render_modes': []}

    def __init__(self, observations: np.ndarray, prices: np.ndarray,
                 allocation_levels: Sequence[float] = DEFAULT_ALLOCATION_LEVELS,
                 reward: str = 'log return', transaction_cost: float = 0.0,
                 drawdown_penalty: float = 0.0, observe_drawdown: bool = False):
        super().__init__()
        if len(observations) != len(prices) or len(prices) < 2:
            raise ValueError("need matching observations and prices, at least 2 ticks")
        self.allocation_levels = check_allocation_levels(allocation_levels)
        self.excess_reward = check_reward(reward)
        check_costs(transaction_cost, drawdown_penalty)
        self.transaction_cost = float(transaction_cost)
        self.drawdown_penalty = float(drawdown_penalty)
        self.observe_drawdown = bool(observe_drawdown)
        self._observations = observations
        self.prices = np.asarray(prices, dtype=np.float64)
        self.action_space = spaces.Discrete(len(self.allocation_levels))
        self.observation_space = market_spaces(observations.shape[1:], self.observe_drawdown)
        self._window = None
        self._episode_length = None
        self._start_rng = None
        self._start_tick, self._end_tick = 0, len(prices) - 1
        self._reset_state()

    def action_for_allocation(self, allocation: float) -> int:
        """The action that targets ``allocation`` (must be a level)."""
        matches = np.flatnonzero(self.allocation_levels == allocation)
        if matches.size == 0:
            raise ValueError(f"{allocation} is not one of {self.allocation_levels.tolist()}")
        return int(matches[0])

    def _reset_state(self) -> None:
        self._current_tick = self._start_tick
        self._allocation = 0.0
        self._total_reward = 0.0
        self._total_profit = 1.0
        self._peak = 1.0
        self._drawdown = 0.0

    def _get_observation(self):
        obs = {
            'market': self._observations[self._current_tick],
            'position': np.array([self._allocation], dtype=np.float32),
        }
        if self.observe_drawdown:
            obs['drawdown'] = np.array([self._drawdown], dtype=np.float32)
        return obs

    def _get_info(self):
        return {'total_reward': self._total_reward, 'total_profit': self._total_profit,
                'allocation': self._allocation}

    def set_window(self, bounds, episode_length: Optional[int] = None,
                   rng: Optional[np.random.Generator] = None) -> None:
        """Run episodes inside ticks ``[bounds[0], bounds[1]]`` and reset.

        Without ``episode_length`` every episode starts at ``bounds[0]`` and
        ends at ``bounds[1]`` (evaluation). With it, each reset draws a start
        uniformly from ``[bounds[0], bounds[1] - episode_length]`` using
        ``rng`` and the episode runs ``episode_length`` steps (training).
        """
        first, last = int(bounds[0]), int(bounds[1])
        if not 0 <= first < last < len(self.prices):
            raise ValueError(f"bounds {bounds} are outside ticks 0..{len(self.prices) - 1}")
        if episode_length is not None:
            if episode_length < 1:
                raise ValueError(f"episode_length must be positive, got {episode_length}")
            if last - first < episode_length:
                raise ValueError(f"episode_length {episode_length} is longer than the "
                                 f"window ({last - first} steps)")
            if rng is None:
                raise ValueError("random starts need a seeded rng")
        self._window = (first, last)
        self._episode_length = episode_length
        self._start_rng = rng
        self._start_tick, self._end_tick = first, last
        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if self._episode_length is not None:
            first, last = self._window
            start = int(self._start_rng.integers(first, last - self._episode_length + 1))
            self._start_tick, self._end_tick = start, start + self._episode_length
        self._reset_state()
        return self._get_observation(), self._get_info()

    def step(self, action):
        if self._current_tick >= self._end_tick:
            raise RuntimeError("step() after the episode ended; call reset()")
        # executed now, held over the step t -> t+1; exact for w in {0, 1}
        w = float(self.allocation_levels[int(action)])
        previous = self._allocation
        self._allocation = w
        self._current_tick += 1
        truncated = self._current_tick == self._end_tick
        ratio = self.prices[self._current_tick] / self.prices[self._current_tick - 1]
        growth = (1.0 - w) + w * ratio
        if self.transaction_cost:
            growth = growth * (1.0 - self.transaction_cost * abs(w - previous))
        reward = float(np.log(growth) - np.log(ratio)) if self.excess_reward else float(np.log(growth))
        self._total_profit *= growth
        self._peak = max(self._peak, self._total_profit)
        drawdown = float(np.log(self._peak / self._total_profit))
        if self.drawdown_penalty:
            reward = reward - self.drawdown_penalty * max(0.0, drawdown - self._drawdown)
        self._drawdown = drawdown
        self._total_reward += reward
        return self._get_observation(), reward, False, truncated, self._get_info()


class VecAllocationEnv(VecEnv):
    """All stocks of a pipeline as one vectorized env: every step is a few
    array operations instead of a Python loop over per-stock envs.

    Same results as ``DummyVecEnv([Monitor(AllocationEnv(...)), ...])``, bit
    for bit: same timing, rewards
    (stored as float32, like DummyVecEnv), truncation, auto-reset with the
    same random-start draws, ``terminal_observation`` /
    ``TimeLimit.truncated`` infos and Monitor's ``episode`` info.

    Per-stock arrays of different lengths are padded to one array; ticks are
    absolute indices into each stock's own series, as in ``AllocationEnv``.
    """

    def __init__(self, observations: Sequence[np.ndarray], prices: Sequence[np.ndarray],
                 allocation_levels: Sequence[float] = DEFAULT_ALLOCATION_LEVELS,
                 reward: str = 'log return', transaction_cost: float = 0.0,
                 drawdown_penalty: float = 0.0, observe_drawdown: bool = False):
        self.allocation_levels = check_allocation_levels(allocation_levels)
        self.excess_reward = check_reward(reward)
        check_costs(transaction_cost, drawdown_penalty)
        self.transaction_cost = float(transaction_cost)
        self.drawdown_penalty = float(drawdown_penalty)
        self.observe_drawdown = bool(observe_drawdown)
        n = len(observations)
        if n == 0 or len(prices) != n:
            raise ValueError("need one observation array and one price array per stock")
        self.lengths = np.array([len(p) for p in prices])
        width = int(self.lengths.max())
        shape = observations[0].shape[1:]
        self._obs = np.zeros((n, width, *shape), dtype=np.float32)
        self._prices = np.ones((n, width), dtype=np.float64)
        for i, (o, p) in enumerate(zip(observations, prices)):
            if len(o) != len(p) or o.shape[1:] != shape:
                raise ValueError("observations and prices must match, with one window shape")
            self._obs[i, :len(o)] = o
            self._prices[i, :len(p)] = p
        self._rows = np.arange(n)
        self.render_mode = None
        observation_space = market_spaces(shape, self.observe_drawdown)
        super().__init__(n, observation_space, spaces.Discrete(len(self.allocation_levels)))
        self._window_first = np.zeros(n, dtype=np.int64)
        self._window_last = self.lengths - 1
        self._episode_length: Optional[int] = None
        self._rngs: Optional[List[np.random.Generator]] = None
        self.start_ticks = np.zeros(n, dtype=np.int64)
        self.end_ticks = self.lengths - 1
        self.current_ticks = np.zeros(n, dtype=np.int64)
        self.allocations = np.zeros(n, dtype=np.float64)
        self._total_reward = np.zeros(n, dtype=np.float64)
        self._total_profit = np.ones(n, dtype=np.float64)
        self._peak = np.ones(n, dtype=np.float64)
        self._drawdown = np.zeros(n, dtype=np.float64)
        self._episode_reward = np.zeros(n, dtype=np.float64)  # Monitor's running sum
        self._episode_steps = np.zeros(n, dtype=np.int64)
        self._t_start = np.full(n, time.time())
        self._actions = np.zeros(n, dtype=np.int64)

    # -- windows and resets -------------------------------------------------
    def set_window(self, bounds: Sequence[Sequence[int]], episode_length: Optional[int] = None,
                   rngs: Optional[Sequence[np.random.Generator]] = None) -> None:
        """Per-stock ``[first, last]`` ticks; see ``AllocationEnv.set_window``.
        Like it, this resets every stock (drawing a start when random)."""
        bounds = np.asarray(bounds, dtype=np.int64).reshape(self.num_envs, 2)
        first, last = bounds[:, 0], bounds[:, 1]
        if np.any(first < 0) or np.any(first >= last) or np.any(last >= self.lengths):
            raise ValueError(f"bounds outside the stocks' ticks: {bounds.tolist()}")
        if episode_length is not None:
            if episode_length < 1:
                raise ValueError(f"episode_length must be positive, got {episode_length}")
            if np.any(last - first < episode_length):
                raise ValueError(f"episode_length {episode_length} is longer than a window")
            if rngs is None or len(rngs) != self.num_envs:
                raise ValueError("random starts need one seeded rng per stock")
        self._window_first, self._window_last = first.copy(), last.copy()
        self._episode_length = episode_length
        self._rngs = list(rngs) if episode_length is not None else None
        for i in range(self.num_envs):
            self._reset_one(i)

    def _reset_one(self, i: int) -> None:
        if self._episode_length is not None:
            start = int(self._rngs[i].integers(self._window_first[i],
                                               self._window_last[i] - self._episode_length + 1))
            self.start_ticks[i], self.end_ticks[i] = start, start + self._episode_length
        else:
            self.start_ticks[i], self.end_ticks[i] = self._window_first[i], self._window_last[i]
        self.current_ticks[i] = self.start_ticks[i]
        self.allocations[i] = 0.0
        self._total_reward[i] = 0.0
        self._total_profit[i] = 1.0
        self._peak[i] = 1.0
        self._drawdown[i] = 0.0
        self._episode_reward[i] = 0.0
        self._episode_steps[i] = 0
        self._t_start[i] = time.time()

    def _observation(self, rows=None) -> Dict[str, np.ndarray]:
        rows = self._rows if rows is None else rows
        obs = {'market': self._obs[rows, self.current_ticks[rows]],
               'position': self.allocations[rows, None].astype(np.float32)}
        if self.observe_drawdown:
            obs['drawdown'] = self._drawdown[rows, None].astype(np.float32)
        return obs

    def reset(self):
        for i in range(self.num_envs):
            self._reset_one(i)
        self._reset_seeds()
        self._reset_options()
        return self._observation()

    # -- stepping -------------------------------------------------------------
    def step_async(self, actions: np.ndarray) -> None:
        self._actions = np.asarray(actions).reshape(self.num_envs).astype(np.int64)

    def step_wait(self):
        # executed now and held over t -> t+1 (exact for allocations 0 and 1)
        w = self.allocation_levels[self._actions]
        previous = self.allocations
        self.allocations = w.copy()
        self.current_ticks += 1
        t = self.current_ticks
        ratio = self._prices[self._rows, t] / self._prices[self._rows, t - 1]
        growth = (1.0 - w) + w * ratio
        if self.transaction_cost:
            growth = growth * (1.0 - self.transaction_cost * np.abs(w - previous))
        rewards = np.log(growth) - np.log(ratio) if self.excess_reward else np.log(growth)
        self._total_profit *= growth
        self._peak = np.maximum(self._peak, self._total_profit)
        drawdown = np.log(self._peak / self._total_profit)
        if self.drawdown_penalty:
            rewards = rewards - self.drawdown_penalty * np.maximum(0.0, drawdown - self._drawdown)
        self._drawdown = drawdown
        self._total_reward += rewards
        self._episode_reward += rewards
        self._episode_steps += 1
        dones = t == self.end_ticks

        infos = [{'total_reward': float(self._total_reward[i]),
                  'total_profit': float(self._total_profit[i]),
                  'allocation': float(self.allocations[i]),
                  'TimeLimit.truncated': bool(dones[i])} for i in range(self.num_envs)]
        for i in np.flatnonzero(dones):
            terminal = self._observation(np.array([i]))
            infos[i]['terminal_observation'] = {k: v[0] for k, v in terminal.items()}
            infos[i]['episode'] = {'r': round(float(self._episode_reward[i]), 6),
                                   'l': int(self._episode_steps[i]),
                                   't': round(time.time() - self._t_start[i], 6)}
            self._reset_one(i)
        return self._observation(), rewards.astype(np.float32), dones, infos

    # -- VecEnv plumbing --------------------------------------------------------
    def close(self) -> None:
        pass

    def get_attr(self, attr_name: str, indices=None) -> List:
        return [getattr(self, attr_name)] * len(self._get_indices(indices))

    def set_attr(self, attr_name: str, value, indices=None) -> None:
        setattr(self, attr_name, value)

    def env_method(self, method_name: str, *method_args, indices=None, **method_kwargs) -> List:
        raise NotImplementedError("VecAllocationEnv has no per-stock env objects")

    def env_is_wrapped(self, wrapper_class, indices=None) -> List[bool]:
        return [False] * len(self._get_indices(indices))


class EnvironmentPipeline:
    """Single-stock environments (one per ticker, used by the rule-based
    benchmarks) and one ``VecAllocationEnv`` over all of them (used to train
    and evaluate the agent). ``set_window`` moves both identically.

    :param timeseries: ``{ticker: frame}`` for the stocks in this pipeline
    :param datasets: optional prebuilt ``{ticker: TickerDataset}``; missing
        tickers are built from ``timeseries``
    """

    def __init__(self, experiment_name: str, timeseries: Dict[str, pd.DataFrame],
                 features: List[str], target: str, observation_window: int,
                 allocation_levels: Sequence[float] = DEFAULT_ALLOCATION_LEVELS,
                 reward: str = 'log return',
                 run_id: Optional[str] = None,
                 datasets: Optional[Dict[str, TickerDataset]] = None,
                 transaction_cost: float = 0.0, drawdown_penalty: float = 0.0,
                 observe_drawdown: bool = False) -> None:
        self.experiment_name = experiment_name
        self.timeseries = timeseries
        self.tickers = list(timeseries.keys())
        self.features = features
        self.target = target
        self.observation_window = observation_window
        self.allocation_levels = check_allocation_levels(allocation_levels)
        self.reward = reward
        check_costs(transaction_cost, drawdown_penalty)
        self.costs = {'transaction_cost': transaction_cost, 'drawdown_penalty': drawdown_penalty,
                      'observe_drawdown': observe_drawdown}
        self.run_id = run_id
        self.logger = get_logger(experiment_name, run_id=run_id)
        datasets = datasets or {}
        self.datasets = {
            t: datasets[t] if t in datasets
            else build_ticker_dataset(timeseries[t], features, target, observation_window)
            for t in self.tickers
        }
        self.environments: Dict[str, Monitor] = {}
        self.vec_environment: Optional[VecAllocationEnv] = None

    def build(self) -> "EnvironmentPipeline":
        """Create the per-ticker environments and the vectorized env."""
        self.environments = {
            ticker: Monitor(AllocationEnv(
                self.datasets[ticker].observations,
                self.datasets[ticker].targets,
                self.allocation_levels,
                self.reward,
                **self.costs,
            ))
            for ticker in self.tickers
        }
        self.vec_environment = VecAllocationEnv(
            [self.datasets[t].observations for t in self.tickers],
            [self.datasets[t].targets for t in self.tickers], self.allocation_levels, self.reward,
            **self.costs)
        self.logger.info(f"Built {len(self.tickers)} environments")
        return self

    def set_window(self, period, episode_length: Optional[int] = None,
                   seed: Optional[Sequence[int]] = None) -> None:
        """Move every environment's episode to the dates in ``period``
        (half-open ``(start, end)``), mapped to ticks per ticker so stocks
        with missing days still line up by date.

        ``episode_length`` turns on random starts (training only); ``seed``
        (a sequence of non-negative ints, e.g. ``(training seed, fold, window,
        EPISODE_STARTS)``) then seeds each ticker's start generator with
        ``seed + (ticker position + 1,)`` (never a trailing zero, which
        ``SeedSequence`` would ignore).
        """
        if episode_length is not None and seed is None:
            raise ValueError("random starts need a seed")
        all_bounds, vec_rngs = [], []
        for position, ticker in enumerate(self.tickers):
            dataset = self.datasets[ticker]
            bounds = dataset.tick_bounds(period)
            slack = pd.Timedelta(days=7)
            if dataset.dates[bounds[0]] > period[0] + slack or dataset.dates[bounds[1]] < period[1] - slack - pd.Timedelta(days=1):
                self.logger.warning(
                    f"{ticker} only has data from {dataset.dates[bounds[0]]:%Y-%m-%d} to "
                    f"{dataset.dates[bounds[1]]:%Y-%m-%d} in this window")
            # the single env and the vectorized env each get their own copy
            # of the same start-date stream
            rng, vec_rng = ((np.random.default_rng(np.random.SeedSequence([*seed, position + 1]))
                             for _ in range(2)) if episode_length is not None else (None, None))
            self.environments[ticker].env.set_window(bounds, episode_length=episode_length, rng=rng)
            all_bounds.append(bounds)
            vec_rngs.append(vec_rng)
        self.vec_environment.set_window(all_bounds, episode_length=episode_length,
                                        rngs=vec_rngs if episode_length is not None else None)
