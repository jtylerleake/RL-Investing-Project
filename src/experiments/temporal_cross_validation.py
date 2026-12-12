"""Temporal walk-forward K-fold cross-validation.

Stocks are split into K folds. For each fold, the fold's own stocks are the
test set; the other folds' stocks are split again into training stocks and
held-out validation stocks (``Validation stock ratio``, fixed per fold).
Each fold walks through calendar windows anchored to the end date
(``Training years`` of training followed by ``Evaluation years`` of
evaluation; evaluation periods are back to back).

The whole K x windows grid is repeated for every seed in ``Training seeds``.
The stock splits come from ``Random seed`` and are the same for every
training seed, so the seeds differ only in training randomness (episode
starts, network init, action sampling, minibatch order): the spread across
seeds within one (fold, window) cell is pure run-to-run variance. Each seed's
checkpoints and results go to a ``seed_<s>`` subdirectory.

``Protocol: 'screening'`` (for hyperparameter sweeps) runs only the first
fold and the first window, and never touches test data: inference scores
the checkpoints on the validation stocks over the training period and
reports the selected checkpoint, the final checkpoint and the benchmarks
there.

Work is split into cells, one per (training seed, fold, window), which are
independent and can run in parallel processes (``run(workers=N)``). Each
cell's training writes ``training_complete.json`` and its inference
``inference_results.json`` (with a fingerprint of the config); finished
cells with an unchanged config are skipped on re-runs, unfinished ones are
redone from scratch, and the per-seed aggregates are built from the cell
files.

Everything the statistical analysis needs (per-update training metrics, raw
rollouts, probe-state policies, checkpoint curves, per-step test data) is
recorded under ``Analysis save path``; see ``src/experiments/tracking.py``.

* ``training`` mode trains and checkpoints the agent on the training
  stocks over the training period, in episodes of ``Training episode
  length`` steps that start at seeded random dates within it.
* ``inference`` mode scores each checkpoint on the validation stocks over the
  same training period, keeps the best, then evaluates it and the benchmarks
  on the test stocks over the evaluation period. Both run one episode over
  the whole period (fixed start).
"""

import glob
import os
import random
import shutil
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.experiments import tracking
from src.experiments.evaluation import evaluate, select_best_checkpoint
from src.experiments.splits import (add_late_validation, describe_windows, get_folds,
                                     get_walk_forward_windows, split_validation_stocks,
                                     validation_period)
from src.models.agents import NumericAgent, checkpoint_steps
from src.models.benchmarks import MACD, Long, Random
from src.pipeline.data_pipeline import DataPipeline
from src.pipeline.environment_pipeline import EnvironmentPipeline, build_ticker_datasets
from src.utils.logging import get_logger
from src.utils.metrics import add_excess_over_baseline, get_aggregate_stats, get_portfolio_factors
from src.utils.results_io import load_results, save_results
from src.utils.seeding import (EPISODE_STARTS, EVALUATION, PPO, PROBE_STATES,
                                RANDOM_BENCHMARK, derive_seed)

MODES = ('training', 'inference')
AGENT_NAME = 'Numeric agent'
FINAL_AGENT_NAME = 'Numeric agent (final checkpoint)'
TRAINING_DONE = 'training_complete.json'
INFERENCE_RESULTS = 'inference_results.json'
STEP_ONLY_KEYS = frozenset({'dates', 'action probs', 'step rewards', 'allocations'})
Cell = Tuple[int, int, int]  # (training seed, fold_idx, window_idx)

# config keys that do not change what a cell trains (so changing them keeps
# finished cells) / what its inference produces
TRAINING_FINGERPRINT_EXCLUDES = frozenset({
    'Experiment name', 'Training seeds', 'Protocol', 'Deterministic', 'Log checkpoint curves',
    'Results save path', 'Portfolio factors save path'})
INFERENCE_FINGERPRINT_EXCLUDES = frozenset({'Experiment name', 'Training seeds'})


def config_fingerprint(config: Dict, exclude=frozenset()) -> str:
    """Short hash of the config without ``exclude``d keys."""
    import hashlib
    import json
    payload = json.dumps({k: v for k, v in config.items() if k not in exclude},
                         sort_keys=True, default=str)
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()[:16]


class TemporalCrossValidation:
    """
    :param experiment_name: name of the experiment config being run
    :param config: experiment configuration dictionary
    :param run_id: optional run differentiator (log file names)
    """

    def __init__(self, experiment_name: str, config: Dict, run_id: Optional[str] = None) -> None:
        self.experiment_name = experiment_name
        self.run_id = run_id
        self.logger = get_logger(experiment_name, run_id=run_id)
        self.config = config

        self.num_folds = config.get('K folds')
        self.stratification_type = config.get('Stratification type')
        self.random_seed = config.get('Random seed')
        self.training_seeds = list(config.get('Training seeds'))
        self.validation_stock_ratio = config.get('Validation stock ratio')
        self.episode_length = config.get('Training episode length')
        self.features = config.get('Features')
        self.target = config.get('Target')
        self.observation_window = config.get('Observation window')
        self.allocation_levels = list(config.get('Allocation levels', [0.0, 1.0]))
        self.reward = config.get('Reward', 'log return')
        self.feature_scaling = config.get('Feature scaling', 'minmax')
        self.checkpoint_freq = config.get('Checkpoint frequency')
        self.deterministic = config.get('Deterministic', True)
        self.agent_save_path = config.get('Numeric agent save path')
        self.results_save_path = config.get('Results save path')
        self.portfolio_save_path = config.get('Portfolio factors save path')
        self.analysis_save_path = config.get('Analysis save path')
        self.probe_ticks = config.get('Probe ticks', 2048)
        self.log_rollout_arrays = config.get('Log rollout arrays', True)
        self.log_checkpoint_curves = config.get('Log checkpoint curves', True)
        self.protocol = config.get('Protocol', 'full')
        # sequential extensions; the defaults are the original environment
        self.transaction_cost = config.get('Transaction cost', 0.0)
        self.drawdown_penalty = config.get('Drawdown penalty', 0.0)
        self.observe_drawdown = config.get('Observe drawdown', False)
        self.validation = config.get('Validation period', 'training')
        self.late_validation_years = config.get('Late validation years', 2)

        self.cross_validation_results = None
        self.aggregated_stats = None

        random.seed(self.random_seed)
        np.random.seed(self.random_seed)
        self.logger.info("Temporal Cross Validation initialized")

    # ------------------------------------------------------------------

    def _env_pipeline(self, stocks: List[str], timeseries, datasets) -> EnvironmentPipeline:
        return EnvironmentPipeline(
            experiment_name=self.experiment_name,
            timeseries={s: timeseries[s] for s in stocks},
            features=self.features,
            target=self.target,
            observation_window=self.observation_window,
            allocation_levels=self.allocation_levels,
            reward=self.reward,
            run_id=self.run_id,
            datasets=datasets,
            transaction_cost=self.transaction_cost,
            drawdown_penalty=self.drawdown_penalty,
            observe_drawdown=self.observe_drawdown,
        ).build()

    def stock_split(self, fold_idx: int, fold_assignments: Dict[int, List[str]]) -> Dict[str, List[str]]:
        """``{'train', 'val', 'test'}`` stock lists for one fold."""
        test = fold_assignments[fold_idx]
        rest = [s for stocks in fold_assignments.values() for s in stocks if s not in test]
        split = split_validation_stocks(rest, self.validation_stock_ratio, self.random_seed, fold_idx)
        return {'train': split['train'], 'val': split['val'], 'test': list(test)}

    @staticmethod
    def seed_path(path: str, seed: int) -> str:
        """``path`` moved into a ``seed_<seed>`` subdirectory of its parent:
        ``./experiments/X/portfolio_factors`` ->
        ``./experiments/X/seed_<seed>/portfolio_factors``."""
        return os.path.join(os.path.dirname(path), f'seed_{seed}', os.path.basename(path))

    def _checkpoint_dir(self, seed: int, fold_idx: int, window_idx: int) -> str:
        return os.path.join(self.agent_save_path, f'seed_{seed}',
                            f'fold_{fold_idx + 1}_window_{window_idx + 1}_checkpoints')

    def _analysis_dir(self, seed: int, fold_idx: int, window_idx: int) -> str:
        return tracking.cell_dir(self.analysis_save_path, seed, fold_idx, window_idx)

    def probe_states(self, datasets, stocks: Dict[str, List[str]], window: Dict,
                     fold_idx: int, window_idx: int) -> Dict:
        """The cell's probe set: validation stocks over the training period,
        sampled from the split seed, so it is the same for every training
        seed."""
        return tracking.build_probe_states(
            datasets, stocks['val'], window['training'], self.probe_ticks,
            derive_seed(self.random_seed, fold_idx, window_idx, PROBE_STATES),
            levels=self.allocation_levels, drawdown=self.observe_drawdown)

    def train_window(self, train_env, window: Dict, seed: int, fold_idx: int,
                     window_idx: int, stocks: Optional[Dict[str, List[str]]] = None,
                     probe: Optional[Dict] = None) -> None:
        """Train and checkpoint the agent on the training stocks. Training
        episodes start at random and last ``Training episode length`` steps;
        episode starts and PPO are seeded from (seed, fold, window). The
        ``TrainingTracker`` logs every update to the cell's analysis dir."""
        cell = (seed, fold_idx, window_idx)
        analysis_dir = self._analysis_dir(*cell)
        done_marker = os.path.join(analysis_dir, TRAINING_DONE)
        fingerprint = config_fingerprint(self.config, TRAINING_FINGERPRINT_EXCLUDES)
        if os.path.isfile(done_marker):
            if load_results(done_marker).get('config fingerprint') == fingerprint:
                self.logger.info(f"  already trained (found {done_marker}); skipping")
                return
            self.logger.warning(f"  {done_marker} is from a different config; retraining")
        # an unfinished earlier attempt: start this cell over
        for stale in (self._checkpoint_dir(*cell), analysis_dir):
            if os.path.isdir(stale):
                shutil.rmtree(stale)
        started = time.time()
        train_env.set_window(window['training'], episode_length=self.episode_length,
                             seed=(*cell, EPISODE_STARTS))
        agent = NumericAgent(train_env, self.config, seed=derive_seed(*cell, PPO))
        tracking.write_json(os.path.join(analysis_dir, 'meta.json'), {
            'experiment': self.experiment_name, 'training seed': seed,
            'fold': fold_idx + 1, 'window': window_idx + 1,
            'split seed': self.random_seed, 'ppo seed': agent.seed,
            'stocks': stocks, 'training period': window['training'],
            'validation period': validation_period(window),
            'evaluation period': window['evaluation'],
            'hyperparameters': self.config.get(agent.hyperparameter_key),
            'n envs': train_env.vec_environment.num_envs,
            'rollout size': agent.model.n_steps * train_env.vec_environment.num_envs,
            'episode length': self.episode_length,
            'allocation levels': self.allocation_levels,
            'reward': self.reward,
            'transaction cost': self.transaction_cost,
            'drawdown penalty': self.drawdown_penalty,
            'observe drawdown': self.observe_drawdown,
            'features': self.features,
            'feature scaling': self.feature_scaling,
            'probe states': None if probe is None else len(probe['tick']),
        })
        tracker = tracking.TrainingTracker(analysis_dir, probe=probe,
                                           log_rollout_arrays=self.log_rollout_arrays,
                                           allocation_levels=self.allocation_levels)
        agent.train(checkpoint_save_path=self._checkpoint_dir(*cell),
                    checkpoint_freq=self.checkpoint_freq, callbacks=[tracker])
        tracking.write_json(done_marker, {
            'seconds': round(time.time() - started, 1),
            'timesteps': agent.model.num_timesteps, 'updates': tracker.n_updates,
            'config fingerprint': fingerprint})

    def evaluate_window(self, val_env, test_env, window: Dict, seed: int, fold_idx: int,
                        window_idx: int) -> Dict:
        """Pick the agent's best checkpoint on the validation stocks (training
        period, or the window's late validation period), then evaluate it and the benchmarks on the test stocks
        (evaluation period). Writes ``test_steps.csv`` and every checkpoint's
        validation score (``checkpoint_curve.csv``), plus, with ``Log
        checkpoint curves``, every checkpoint's test score.

        Without a ``test_env`` (screening) nothing is evaluated on test data:
        the results are the selected checkpoint, the final checkpoint and the
        benchmarks on the validation stocks over the training period, and
        the steps go to ``validation_steps.csv``."""
        from stable_baselines3.common.utils import set_random_seed

        cell = (seed, fold_idx, window_idx)
        analysis_dir = self._analysis_dir(*cell)
        # only matters for stochastic evaluation ('Deterministic': False)
        set_random_seed(derive_seed(*cell, EVALUATION))
        val_env.set_window(validation_period(window))
        if test_env is not None:
            test_env.set_window(window['evaluation'])
        test_curve = self.log_checkpoint_curves and test_env is not None
        curve = []  # (timesteps, path, split, results)
        val_by_path = {}

        def on_result(path, candidate, val_results):
            steps = checkpoint_steps(path)
            val_by_path[path] = val_results
            curve.append((steps, path, 'val', val_results))
            if test_curve:
                curve.append((steps, path, 'test',
                              evaluate(candidate, test_env, self.config, self.deterministic)))

        # chronological, so ties go to the earlier checkpoint
        checkpoints = sorted(glob.glob(os.path.join(
            self._checkpoint_dir(*cell), 'checkpoint_*_steps.zip')), key=checkpoint_steps)
        best = select_best_checkpoint(
            checkpoints,
            fallback=lambda: NumericAgent(val_env, self.config, seed=derive_seed(*cell, PPO)),
            environment=val_env, config=self.config, deterministic=self.deterministic,
            strategy_name=AGENT_NAME, logger=self.logger, on_result=on_result)

        if curve:
            selected = getattr(best, 'checkpoint_path', None)
            with tracking.CsvLog(os.path.join(analysis_dir, 'checkpoint_curve.csv')) as log:
                for steps, path, split, split_results in curve:
                    log.write_many(tracking.checkpoint_rows(steps, split, split_results,
                                                            selected=path == selected))

        if test_env is None:  # screening: validation stocks only
            eval_env, steps_file = val_env, 'validation_steps.csv'
            selected = getattr(best, 'checkpoint_path', None)
            results = {AGENT_NAME: val_by_path[selected] if selected in val_by_path
                       else evaluate(best, val_env, self.config, self.deterministic)}
            if checkpoints and checkpoints[-1] in val_by_path:
                results[FINAL_AGENT_NAME] = val_by_path[checkpoints[-1]]
        else:
            eval_env, steps_file = test_env, 'test_steps.csv'
            results = {AGENT_NAME: evaluate(best, test_env, self.config, self.deterministic)}
        benchmarks = (MACD(), Long(), Random(seed=derive_seed(*cell, RANDOM_BENCHMARK)))
        for benchmark in benchmarks:
            results[type(benchmark).__name__] = evaluate(
                benchmark, eval_env, self.config, self.deterministic)
        add_excess_over_baseline(results, baseline='Long')
        with tracking.CsvLog(os.path.join(analysis_dir, steps_file)) as log:
            for strategy, strategy_results in results.items():
                log.write_many(tracking.step_rows(strategy, strategy_results,
                                                  len(self.allocation_levels)))
        return results

    # ------------------------------------------------------------------
    # Cells: one (training seed, fold, window) each; the unit of parallelism

    def windows(self) -> List[Dict]:
        """The walk-forward windows this protocol runs (screening: the first)."""
        windows = get_walk_forward_windows(self.config)
        if self.validation == 'late':
            windows = add_late_validation(windows, self.late_validation_years)
        return windows[:1] if self.protocol == 'screening' else windows

    def fold_indices(self) -> List[int]:
        return [0] if self.protocol == 'screening' else list(range(self.num_folds))

    def cells(self) -> List[Cell]:
        """Every ``(seed, fold_idx, window_idx)`` of this experiment, in the
        serial run order (fold, then seed, then window)."""
        n_windows = len(self.windows())
        return [(seed, fold_idx, window_idx)
                for fold_idx in self.fold_indices()
                for seed in self.training_seeds
                for window_idx in range(n_windows)]

    def prepare(self) -> Dict:
        """Load the data, split the stocks and build the observation arrays
        once; ``run_cell`` builds environments on demand and caches them."""
        timeseries = DataPipeline(self.experiment_name, run_id=self.run_id).exe_data_pipeline(self.config)
        if not timeseries:
            raise RuntimeError("Failed to load timeseries data")
        # the global RNG was seeded with the split seed in __init__ and nothing
        # has drawn from it since, so every process gets the same folds
        fold_assignments = get_folds(list(timeseries.keys()), self.num_folds,
                                     self.stratification_type)
        windows = self.windows()
        self.logger.info(f"Assigned {len(timeseries)} stocks to {self.num_folds} folds; "
                         f"training seeds {self.training_seeds}")
        if self.protocol == 'screening':
            self.logger.info("Screening protocol: fold 1, first window, validation "
                             "stocks only (no test data)")
        for line in describe_windows(windows):
            self.logger.info(line)
        return {'timeseries': timeseries, 'datasets': {}, 'windows': windows,
                'stocks': {f: self.stock_split(f, fold_assignments) for f in self.fold_indices()},
                'envs': {}, 'probes': {}}

    def _datasets(self, context: Dict, window_idx: int) -> Dict:
        """Observation arrays for one walk-forward window: every ticker's
        scaler fit on that window's training period only (no look-ahead)."""
        if window_idx not in context['datasets']:
            context['datasets'][window_idx] = build_ticker_datasets(
                context['timeseries'], self.features, self.target, self.observation_window,
                fit_period=context['windows'][window_idx]['training'],
                scaling=self.feature_scaling, logger=self.logger)
        return context['datasets'][window_idx]

    def _env(self, context: Dict, fold_idx: int, role: str, window_idx: int) -> EnvironmentPipeline:
        key = (fold_idx, role, window_idx)
        if key not in context['envs']:
            context['envs'][key] = self._env_pipeline(
                context['stocks'][fold_idx][role], context['timeseries'],
                self._datasets(context, window_idx))
        return context['envs'][key]

    def _inference_file(self, seed: int, fold_idx: int, window_idx: int) -> str:
        return os.path.join(self._analysis_dir(seed, fold_idx, window_idx), INFERENCE_RESULTS)

    def run_cell(self, context: Dict, cell: Cell, mode: str, force_inference: bool = False) -> None:
        """Train one cell, or run its inference and save the results to the
        cell's ``inference_results.json`` (skipped when that file exists for
        the same config, unless ``force_inference``)."""
        seed, fold_idx, window_idx = cell
        window = context['windows'][window_idx]
        stocks = context['stocks'][fold_idx]
        self.logger.info(f"Seed {seed}, fold {fold_idx + 1}, window {window_idx + 1}: {mode}")
        if mode == 'training':
            if (fold_idx, window_idx) not in context['probes']:
                context['probes'][fold_idx, window_idx] = self.probe_states(
                    self._datasets(context, window_idx), stocks, window, fold_idx, window_idx)
            self.train_window(self._env(context, fold_idx, 'train', window_idx), window, seed, fold_idx,
                              window_idx, stocks=stocks,
                              probe=context['probes'][fold_idx, window_idx])
            return
        path = self._inference_file(*cell)
        fingerprint = config_fingerprint(self.config, INFERENCE_FINGERPRINT_EXCLUDES)
        if not force_inference and os.path.isfile(path) \
                and load_results(path).get('config fingerprint') == fingerprint:
            self.logger.info(f"  inference already done (found {path}); skipping")
            return
        test_env = (None if self.protocol == 'screening'
                    else self._env(context, fold_idx, 'test', window_idx))
        results = self.evaluate_window(self._env(context, fold_idx, 'val', window_idx), test_env,
                                       window, seed, fold_idx, window_idx)
        # per-step lists are in the cell's *_steps.csv; keep factors/actions
        # (portfolio factors file) and the scalar metrics
        slim = {strategy: {stock: {k: v for k, v in row.items() if k not in STEP_ONLY_KEYS}
                           for stock, row in stocks.items()}
                for strategy, stocks in results.items()}
        save_results({'config fingerprint': fingerprint, 'results': slim}, path)

    def finalize_inference(self) -> Dict:
        """Gather every cell's inference results into ``{seed: {fold:
        {window: results}}}`` (1-based) and write each seed's aggregated
        statistics and portfolio factors."""
        missing = [c for c in self.cells() if not os.path.isfile(self._inference_file(*c))]
        if missing:
            raise RuntimeError(f"no inference results for cells {missing}")
        results = {seed: {} for seed in self.training_seeds}
        for seed, fold_idx, window_idx in self.cells():
            cell_results = load_results(self._inference_file(seed, fold_idx, window_idx))['results']
            results[seed].setdefault(fold_idx + 1, {})[window_idx + 1] = cell_results
        self.cross_validation_results = results
        self.aggregated_stats = {}
        for seed, seed_results in results.items():
            self.aggregated_stats[seed] = get_aggregate_stats(seed_results)
            save_results(self.aggregated_stats[seed],
                         self.seed_path(self.results_save_path, seed), logger=self.logger)
            save_results(get_portfolio_factors(seed_results),
                         self.seed_path(self.portfolio_save_path, seed), logger=self.logger)
        return results

    def run(self, modes: Sequence[str] = MODES, workers: int = 1,
            force_inference: bool = False) -> bool:
        """Run ``modes`` for every cell, then (with inference) aggregate.

        ``workers == 1`` runs the cells in this process. More workers run
        each cell in its own process (all of its modes back to back), one
        PyTorch thread each; results are identical to the serial run. Raises
        on failure (after logging the traceback)."""
        unknown = [m for m in modes if m not in MODES]
        if unknown:
            raise ValueError(f"mode must be one of {MODES}, got {unknown}")
        label = '+'.join(modes)
        self.logger.info(f"Starting Temporal Cross-Validation Experiment ({label}, "
                         f"{workers} worker{'s' if workers != 1 else ''})")
        try:
            if workers <= 1:
                from src.experiments.parallel import pin_single_thread
                pin_single_thread()  # same numerics as the parallel workers
                context = self.prepare()
                for cell in self.cells():
                    for mode in modes:
                        self.run_cell(context, cell, mode, force_inference)
            else:
                from src.experiments.parallel import Job, run_jobs
                run_jobs([Job(self.experiment_name, self.config, cell, tuple(modes),
                              force_inference, self.run_id) for cell in self.cells()],
                         workers, logger=self.logger)
            if 'inference' in modes:
                self.finalize_inference()
            self.logger.info(f"{label.capitalize()} phase completed")
            return True
        except Exception:
            self.logger.exception(f"Error in {label} experiment")
            raise

    def exe_experiment(self, mode: str, workers: int = 1) -> bool:
        """Run one mode (``'training'`` or ``'inference'``) for every cell;
        see ``run``."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        return self.run((mode,), workers=workers)
