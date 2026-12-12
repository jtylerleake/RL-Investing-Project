"""Roll strategies through environments and score them."""

import math
from typing import Callable, Dict, List, Optional

import numpy as np

from src.experiments.tracking import (policy_action_probabilities, return_moments,
                                      trading_behavior)
from src.models.agents import LoadedAgent
from src.utils.logging import get_logger
from src.utils.metrics import METRIC_KEYS, get_performance_metrics

MAX_EVAL_STEPS = 10_000  # safety limit on vectorized rollouts


def _stock_record(rollout: Dict) -> Dict:
    """Per-stock result row from one rollout (performance metrics: see
    ``get_performance_metrics``; NaN when undefined).

    Scalar entries are aggregated across stocks by ``get_aggregate_stats``;
    the per-step lists (``portfolio factors``, ``actions``, ``allocations``,
    ``dates``, ``action probs``, ``step rewards``) are not.
    """
    factors, actions = rollout['factors'], rollout['actions']
    unique, counts = np.unique(actions, return_counts=True)
    distribution = dict(zip(unique.tolist(), counts.tolist()))
    m = get_performance_metrics(factors)
    return {
        'portfolio factors': factors,
        'episode reward': rollout['reward'],
        'actions': actions,
        'allocations': rollout['allocations'],
        'dates': rollout['dates'],
        'action probs': rollout.get('probs'),
        'step rewards': rollout['rewards'],
        'action distribution': distribution,
        'num steps': rollout['steps'],
        **{key: m[key] for key in METRIC_KEYS},
        **trading_behavior(rollout['allocations'], m['log return']),
        **return_moments(factors),
    }


def _select(obs, mask: np.ndarray):
    """Rows of a batched observation (array or dict of arrays) where ``mask``."""
    if isinstance(obs, dict):
        return {key: value[mask] for key, value in obs.items()}
    return obs[mask]


def _empty_rollout() -> Dict:
    return {'factors': [1.0], 'reward': 0.0, 'actions': [], 'allocations': [], 'dates': [],
            'rewards': [], 'steps': 0}


def rollout_agent(model, environment, deterministic: bool = True) -> Dict[str, Dict]:
    """Run one episode in every env of ``environment``'s vectorized env,
    predicting all active envs in one batch per step.

    Returns ``{stock: {'factors', 'reward', 'actions', 'allocations',
    'dates', 'rewards', 'probs', 'steps'}}``. Factors start at 1.0 and get
    one entry per step until (and including) the step on which the env
    finishes; ``dates``, ``actions``, ``allocations`` (the target
    allocation of each action), ``probs`` (the policy's action
    probabilities) and ``rewards`` get one entry per step.
    """
    vec_env = environment.vec_environment
    stocks = list(environment.environments.keys())
    if vec_env is None or not stocks:
        raise ValueError("No built environments to evaluate")

    n = len(stocks)
    out = {s: {**_empty_rollout(), 'probs': []} for s in stocks}
    obs = vec_env.reset()
    dones = np.zeros(n, dtype=bool)

    for _ in range(MAX_EVAL_STEPS):
        if dones.all():
            break
        active = ~dones
        active_obs = _select(obs, active)
        probs = policy_action_probabilities(model, active_obs)
        if deterministic:  # the policy's mode, as model.predict would pick, in one pass
            predicted = probs.argmax(axis=1)
        else:
            predicted, _ = model.predict(active_obs, deterministic=False)
            predicted = np.asarray(predicted).reshape(-1).astype(int)
        if len(predicted) != active.sum():
            raise RuntimeError(f"Got {len(predicted)} actions for {active.sum()} active envs")
        actions = np.zeros(n, dtype=int)
        actions[active] = predicted
        for j, idx in enumerate(np.flatnonzero(active)):
            rec, stock = out[stocks[idx]], stocks[idx]
            tick = vec_env.current_ticks[idx]
            rec['dates'].append(str(environment.datasets[stock].dates[tick].date()))
            rec['actions'].append(int(actions[idx]))
            rec['allocations'].append(float(vec_env.allocation_levels[actions[idx]]))
            rec['probs'].append(probs[j].tolist())

        obs, rewards, step_dones, infos = vec_env.step(actions)
        newly_done = step_dones
        dones = dones | newly_done
        for idx, stock in enumerate(stocks):
            if not dones[idx] or newly_done[idx]:
                rec = out[stock]
                rec['factors'].append(infos[idx].get('total_profit', 1.0))
                rec['reward'] += float(rewards[idx])
                rec['rewards'].append(float(rewards[idx]))
                rec['steps'] += 1
    return out


def rollout_benchmark(strategy, environment) -> Dict[str, Dict]:
    """Step a rule-based strategy through each stock's environment.

    On each step the strategy gets the stock's full frame and the frame row
    of the date the environment is on (the date the agent's observation
    ends), so it acts on the same information an agent would have. Its 0/1
    signal (cash / long) is traded as the env's 0.0 / 1.0 allocation.
    """
    out = {}
    for stock, monitor in environment.environments.items():
        env = monitor.env
        data = environment.timeseries[stock]
        dates = environment.datasets[stock].dates
        # frame row of each environment tick's date
        rows = data.index.get_indexer(dates)
        if (rows < 0).any():
            raise ValueError(f"{stock}: observation dates missing from its price frame")
        strategy.reset()
        _, info = env.reset()
        rec = _empty_rollout()
        rec['factors'] = [info.get('total_profit', 1.0)]
        done, signal = False, None
        while not done:
            tick = env._current_tick
            signal = int(np.asarray(strategy.predict(data, signal, int(rows[tick]))).reshape(-1)[0])
            if signal not in (0, 1):
                raise ValueError(f"{type(strategy).__name__} returned {signal}; expected 0 or 1")
            action = env.action_for_allocation(float(signal))
            rec['dates'].append(str(dates[tick].date()))
            rec['actions'].append(action)
            rec['allocations'].append(float(signal))
            _, r, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            rec['factors'].append(info.get('total_profit', 1.0))
            rec['reward'] += float(r)
            rec['rewards'].append(float(r))
            rec['steps'] += 1
        out[stock] = rec
    return out


def evaluate(strategy, environment, config: Dict,
             deterministic: bool = True) -> Dict[str, Dict]:
    """``{stock: result row}`` for an agent or a benchmark strategy."""
    if strategy.strategy_type == 'Agent':
        rollouts = rollout_agent(strategy.model, environment, deterministic)
    else:
        rollouts = rollout_benchmark(strategy, environment)
    return {stock: _stock_record(r) for stock, r in rollouts.items()}


def mean_log_return(results: Dict[str, Dict]) -> float:
    """Checkpoint-selection score: mean log return over the stocks (= mean
    episode reward). Unlike the mean cumulative return, one stock that
    multiplies in value can't dominate it."""
    return float(np.mean([m['log return'] for m in results.values()]))


def new_drawdown(factors) -> float:
    """Sum over steps of the increase in drawdown D_t = log(peak_t /
    value_t) (peak: the highest portfolio factor so far, starting at the
    first factor): what the environment's drawdown penalty charges per unit
    of Drawdown penalty."""
    f = np.asarray(factors, dtype=np.float64)
    if f.size < 2:
        return 0.0
    drawdown = np.log(np.maximum.accumulate(f) / f)
    return float(np.maximum(0.0, np.diff(drawdown)).sum())


def penalized_log_return(results: Dict[str, Dict], penalty: float) -> float:
    """Mean over the stocks of log return (after costs) minus penalty
    x new drawdown: the objective an agent trained with Drawdown
    penalty maximizes, whatever the Reward mode."""
    return float(np.mean([m['log return'] - penalty * new_drawdown(m['portfolio factors'])
                          for m in results.values()]))


def selection_score(results: Dict[str, Dict], config: Dict) -> float:
    """Checkpoint-selection score: penalized_log_return when the config
    has a positive Drawdown penalty (selection then matches training),
    else mean_log_return (the original score). Not comparable across
    penalties; compare configs on log return, Sharpe and max drawdown."""
    penalty = config.get('Drawdown penalty', 0.0)
    return penalized_log_return(results, penalty) if penalty else mean_log_return(results)


def select_best_checkpoint(checkpoint_files: List[str], fallback: Callable[[], object],
                           environment, config: Dict,
                           deterministic: bool = True, strategy_name: str = 'Agent',
                           logger=None,
                           on_result: Optional[Callable[[str, object, Dict], None]] = None):
    """Load each checkpoint, score it on ``environment`` (its current window)
    by ``selection_score`` (mean log return, or the penalized log return with
    a ``Drawdown penalty``), and return the best one; ties keep the earlier
    file. ``fallback()`` is returned when nothing loads.

    ``on_result(path, agent, results)`` is called for every checkpoint that
    loads and evaluates (for logging)."""
    from stable_baselines3 import PPO

    logger = logger or get_logger("evaluation")
    vec_env = environment.vec_environment
    device = config.get('Device', 'cpu')
    candidate = None  # one model, reloaded with each checkpoint's weights
    best_path, best_score = None, -math.inf
    for path in checkpoint_files:
        try:
            if candidate is None:
                candidate = LoadedAgent(PPO.load(path, env=vec_env, device=device), strategy_name)
            else:
                candidate.model.set_parameters(path, device=device)
            results = evaluate(candidate, environment, config, deterministic)
        except Exception as e:
            logger.warning(f"Error loading checkpoint {path}: {e}")
            continue
        if on_result is not None:
            on_result(path, candidate, results)
        if results:
            score = selection_score(results, config)
            if score > best_score:
                best_path, best_score = path, score
    if best_path is None:
        logger.warning("No usable checkpoint; evaluating an untrained model")
        return fallback()
    candidate.model.set_parameters(best_path, device=device)
    candidate.checkpoint_path = best_path
    return candidate
