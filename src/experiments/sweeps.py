"""Hyperparameter sweeps: one base experiment config plus named variants.

A sweep is a module ``experiments/sweeps/<name>.py`` defining ``SWEEP``::

    SWEEP = {
        'base': 'Large-Cap',                    # experiments/<base>/config.py
        'description': '...',
        'fixed': {'Rollout steps': 252, ...},   # applied to every variant
        'variants': grid(arch={...}, lr={...}), # {variant name: overrides}
        'after': 'exp1a_arch_lr',               # optional upstream sweep
        'manual_carry': None,                   # optional: overrides 'after'
    }

Override keys are config keys; agent hyperparameters (``Learning rate``,
``Net arch``, ...) go into the agent block, the rest into the top level.
Each variant runs as its own experiment under
``experiments/<base>/sweeps/<sweep>/<variant>/`` (models, results, analysis,
logs), with ``Protocol`` defaulting to ``'screening'``. ``run_sweep`` writes
``sweep_summary.csv`` there: one row per (variant, seed, strategy) with the
variant's overrides and its validation (screening) or test (full) metrics.

Hand-off: once every variant has results for every seed, the sweep picks a
winner (``select_best``: highest mean over seeds of the final checkpoint's
mean validation log return; ties go to the faster variant) and writes
``best.json`` with the ranking and ``carry``: the settings to pass on (the
winner's overrides plus everything it inherited). A sweep with ``'after'``
applies its upstream sweep's carry to every variant (before the variant's
own overrides), and is blocked until that ``best.json`` exists;
``'manual_carry'`` replaces it when set. ``run_final`` runs the full
protocol with the last sweep's carry.
"""

import copy
import csv
import importlib
import itertools
import json
import math
import os
import shutil
from datetime import datetime
from typing import Dict, Iterable, List, Optional, Sequence

from src.experiments.parallel import Job, run_jobs
from src.experiments.temporal_cross_validation import (AGENT_NAME, MODES, TRAINING_DONE,
                                                       TemporalCrossValidation)
from src.utils.configurations import (OPTIONAL_AGENT_KEYS, OPTIONAL_KEYS, PARENT_DIR,
                                      REQUIRED_AGENT_KEYS, REQUIRED_KEYS, load_config,
                                      validate_config)
from src.utils.logging import get_logger
from src.utils.results_io import load_results

SWEEP_PACKAGE = 'experiments.sweeps'
BEST_FILE = 'best.json'
FINAL_COMPLETE = 'COMPLETE.json'
FINAL_AGENT = 'Numeric agent (final checkpoint)'
SELECTION_METRIC = 'log return'
SWEEP_DIR = os.path.join(PARENT_DIR, 'sweeps')
AGENT_BLOCK = 'Numeric agent hyperparameters'
AGENT_KEYS = REQUIRED_AGENT_KEYS | OPTIONAL_AGENT_KEYS
MEDIAN_METRICS = ('log return', 'cumulative return', 'excess return vs buy-and-hold', 'sharpe ratio')
SUMMARY_METRICS = ('log return', 'cumulative return', 'annualized return', 'excess return vs buy-and-hold',
                   'excess annualized return vs buy-and-hold', 'annualized volatility',
                   'sharpe ratio', 'sortino ratio',
                   'max drawdown', 'mean allocation', 'fraction invested', 'turnover',
                   'daily return std', 'daily return skew', 'daily return kurtosis')


def grid(**axes: Dict[str, Dict]) -> Dict[str, Dict]:
    """Full factorial of labelled settings. ``grid(lr={'1e-4': {'Learning
    rate': 1e-4}, ...}, arch={...})`` -> ``{'lr-1e-4_arch-small': {...}}``."""
    variants = {}
    names = list(axes)
    for combo in itertools.product(*(axes[n].items() for n in names)):
        label = '_'.join(f'{axis}-{value_label}' for axis, (value_label, _) in zip(names, combo))
        overrides = {}
        for _, settings in combo:
            overrides.update(settings)
        variants[label] = overrides
    return variants


def available_sweeps() -> List[str]:
    if not os.path.isdir(SWEEP_DIR):
        return []
    return sorted(f[:-3] for f in os.listdir(SWEEP_DIR)
                  if f.endswith('.py') and not f.startswith('_'))


def load_sweep(name: str) -> Dict:
    """The ``SWEEP`` dict of ``experiments/sweeps/<name>.py``."""
    if name not in available_sweeps():
        raise ValueError(f"Unknown sweep {name!r}; available: {available_sweeps()}")
    sweep = importlib.import_module(f'{SWEEP_PACKAGE}.{name}').SWEEP
    for key in ('base', 'variants'):
        if key not in sweep:
            raise ValueError(f"sweep {name!r} has no {key!r}")
    return sweep


def apply_overrides(config: Dict, overrides: Dict) -> Dict:
    """A copy of ``config`` with ``overrides`` applied: agent hyperparameters
    into the agent block, other known keys at the top level."""
    config = copy.deepcopy(config)
    for key, value in overrides.items():
        if key in AGENT_KEYS:
            config.setdefault(AGENT_BLOCK, {})[key] = copy.deepcopy(value)
        elif key in REQUIRED_KEYS or key in OPTIONAL_KEYS:
            config[key] = copy.deepcopy(value)
        else:
            raise ValueError(f"unknown override key {key!r}")
    return config


def sweep_root(base: str, sweep_name: str) -> str:
    return os.path.join('.', PARENT_DIR, base, 'sweeps', sweep_name)


def best_path(base: str, sweep_name: str) -> str:
    return os.path.join(sweep_root(base, sweep_name), BEST_FILE)


def load_best(base: str, sweep_name: str) -> Optional[Dict]:
    path = best_path(base, sweep_name)
    if not os.path.isfile(path):
        return None
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def upstream_carry(sweep: Dict) -> Optional[Dict]:
    """Settings inherited from the upstream sweep: ``manual_carry`` when set,
    else the upstream ``best.json``'s carry, else ``{}`` without ``after``;
    ``None`` when the upstream has no winner yet."""
    if sweep.get('manual_carry'):
        return dict(sweep['manual_carry'])
    if not sweep.get('after'):
        return {}
    best = load_best(sweep['base'], sweep['after'])
    return None if best is None else dict(best['carry'])


def blocked_reason(sweep: Dict) -> Optional[str]:
    if sweep.get('blocked'):
        return sweep['blocked']
    if upstream_carry(sweep) is None:
        return f"waiting for {sweep['after']} to finish (no {BEST_FILE} yet)"
    return None


def variant_config(base_config: Dict, base: str, sweep_name: str, variant: str,
                   fixed: Dict, overrides: Dict) -> Dict:
    """The validated config of one variant, with its own output paths."""
    config = apply_overrides(base_config, {'Protocol': 'screening', **fixed, **overrides})
    root = os.path.join(sweep_root(base, sweep_name), variant)
    config.update({
        'Experiment name': f'{base}/sweeps/{sweep_name}/{variant}',
        'Numeric agent save path': os.path.join(root, 'numeric_models'),
        'Results save path': os.path.join(root, 'aggregated_statistics'),
        'Portfolio factors save path': os.path.join(root, 'portfolio_factors'),
        'Analysis save path': os.path.join(root, 'analysis'),
    })
    validate_config(config['Experiment name'], config)
    return config


def sweep_configs(name: str, sweep: Optional[Dict] = None) -> Dict[str, Dict]:
    """``{variant: config}`` for every variant of a sweep (the upstream
    carry, if available, is applied between the fixed settings and the
    variant's own overrides)."""
    sweep = sweep or load_sweep(name)
    base_config = load_config(sweep['base'])
    fixed = {**sweep.get('fixed', {}), **(upstream_carry(sweep) or {})}
    return {variant: variant_config(base_config, sweep['base'], name, variant, fixed, overrides)
            for variant, overrides in sweep['variants'].items()}


def restart_outputs(name: str, sweep: Dict, variants: Optional[Iterable[str]] = None) -> None:
    """Delete a sweep's outputs (or only some variants' outputs, plus the
    sweep's summary and winner) so it starts over."""
    root = sweep_root(sweep['base'], name)
    if not variants:
        if os.path.isdir(root):
            shutil.rmtree(root)
        return
    for variant in variants:
        if os.path.isdir(os.path.join(root, variant)):
            shutil.rmtree(os.path.join(root, variant))
    for file in (BEST_FILE, 'sweep_summary.csv'):
        if os.path.isfile(os.path.join(root, file)):
            os.remove(os.path.join(root, file))


def run_sweep(name: str, modes: Sequence[str] = MODES, variants: Optional[Iterable[str]] = None,
              force_inference: bool = False, sweep: Optional[Dict] = None,
              workers: int = 1, restart: bool = False) -> str:
    """Run ``modes`` for the chosen (default: all) variants, then write the
    sweep summary and, once every variant is complete, ``best.json``. Every
    (variant, cell) is a separate job, run on ``workers`` processes (each
    cell's modes back to back). Finished cells with an unchanged config are
    skipped (inference too, unless ``force_inference``), so a rerun picks up
    where it left off; ``restart`` deletes the outputs first. Returns the
    summary path."""
    sweep = sweep or load_sweep(name)
    reason = blocked_reason(sweep)
    if reason:
        raise RuntimeError(f"sweep {name!r} is blocked: {reason}")
    if restart:
        restart_outputs(name, sweep, variants)
    configs = sweep_configs(name, sweep)
    chosen = list(variants) if variants else list(configs)
    unknown = [v for v in chosen if v not in configs]
    if unknown:
        raise ValueError(f"unknown variants {unknown}; available: {list(configs)}")
    logger = get_logger(f"{sweep['base']}/sweeps/{name}")
    experiments = {v: TemporalCrossValidation(configs[v]['Experiment name'], configs[v])
                   for v in chosen}
    jobs = [Job(tcv.experiment_name, tcv.config, cell, tuple(modes), force_inference)
            for tcv in experiments.values() for cell in tcv.cells()]
    logger.info(f"Sweep {name}: {len(chosen)} variants, {len(jobs)} cells, {workers} workers")
    failure = None
    try:
        run_jobs(jobs, workers, logger=logger)
    except RuntimeError as e:  # finish the variants whose cells all succeeded
        failure = e
    if 'inference' in modes:
        for variant, tcv in experiments.items():
            try:
                tcv.finalize_inference()
            except RuntimeError as e:
                logger.warning(f"{variant}: not aggregated ({e})")
    path = write_summary(name, sweep, configs)
    if failure is not None:
        raise failure
    if 'inference' in modes:
        best = select_best(name, sweep, configs)
        if best:
            logger.info(f"Winner: {best['winner']} ({SELECTION_METRIC} "
                        f"{best['ranking'][0]['mean']:.4f}); carry {best['carry']}")
    return path


def select_best(name: str, sweep: Dict, configs: Dict[str, Dict]) -> Optional[Dict]:
    """Rank the variants by the mean over seeds of the final checkpoint's
    mean validation log return (ties: fewer training seconds) and write
    ``best.json``. Returns None (writes nothing) unless every variant has
    results for every seed."""
    rows = summary_rows(sweep, configs)
    expected = {v: set(c['Training seeds']) for v, c in configs.items()}
    scores = {v: {} for v in configs}
    seconds = {v: [] for v in configs}
    for row in rows:
        value = row.get(SELECTION_METRIC)
        if row['strategy'] == FINAL_AGENT and value not in ('', None) and math.isfinite(value):
            scores[row['variant']][row['seed']] = float(value)
        if row['strategy'] == AGENT_NAME and row.get('training seconds') not in ('', None):
            seconds[row['variant']].append(float(row['training seconds']))
    if any(set(scores[v]) != expected[v] for v in configs):
        return None
    ranking = []
    for variant, by_seed in scores.items():
        values = list(by_seed.values())
        mean = sum(values) / len(values)
        std = (sum((x - mean) ** 2 for x in values) / (len(values) - 1)) ** 0.5 if len(values) > 1 else 0.0
        ranking.append({'variant': variant, 'mean': mean, 'std': std, 'n_seeds': len(values),
                        'by_seed': by_seed,
                        'training_seconds': sum(seconds[variant]) / max(len(seconds[variant]), 1),
                        'overrides': sweep['variants'][variant]})
    ranking.sort(key=lambda r: (-r['mean'], r['training_seconds']))
    winner = ranking[0]['variant']
    best = {
        'sweep': name,
        'created': datetime.now().isoformat(timespec='seconds'),
        'criterion': f"mean over seeds of the final checkpoint's mean validation {SELECTION_METRIC}"
                     " (ties: fewer training seconds)",
        'winner': winner,
        'upstream_carry': upstream_carry(sweep) or {},
        'carry': {**(upstream_carry(sweep) or {}), **sweep['variants'][winner]},
        'ranking': ranking,
    }
    path = best_path(sweep['base'], name)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(best, f, indent=2, default=str)
    return best


# ----------------------------------------------------------------------------
# Final run: the full protocol with the last sweep's winner

# final stages -> their spec module in experiments/sweeps/ (each defines FINAL;
# ``FINAL['name']``, default 'final', is the output folder under experiments/<base>/)
FINAL_SPECS = {'final': '_final', 'final3': '_final_exp3'}


def load_final(stage: str = 'final') -> Dict:
    if stage not in FINAL_SPECS:
        raise ValueError(f"final stage must be one of {list(FINAL_SPECS)}, got {stage!r}")
    return importlib.import_module(f'{SWEEP_PACKAGE}.{FINAL_SPECS[stage]}').FINAL


def final_root(base: str, name: str = 'final') -> str:
    return os.path.join('.', PARENT_DIR, base, name)


def final_config(final: Dict) -> Dict:
    """The final run's validated config: base config + fixed settings + the
    upstream sweep's carry, with output paths under ``experiments/<base>/final``."""
    carry = upstream_carry(final)
    if carry is None:
        raise RuntimeError(f"final run is blocked: waiting for {final['after']} to finish "
                           f"(no {BEST_FILE} yet)")
    config = apply_overrides(load_config(final['base']), {**final.get('fixed', {}), **carry})
    name = final.get('name', 'final')
    root = final_root(final['base'], name)
    config.update({
        'Experiment name': f"{final['base']}/{name}",
        'Numeric agent save path': os.path.join(root, 'numeric_models'),
        'Results save path': os.path.join(root, 'aggregated_statistics'),
        'Portfolio factors save path': os.path.join(root, 'portfolio_factors'),
        'Analysis save path': os.path.join(root, 'analysis'),
    })
    validate_config(config['Experiment name'], config)
    return config


def run_final(workers: int = 1, restart: bool = False, final: Optional[Dict] = None,
              stage: str = 'final') -> Dict:
    """Train and evaluate the final configuration on every fold, window and
    seed (resumable like a sweep; ``restart`` deletes its outputs first).
    ``final`` defaults to ``stage``'s spec (see ``FINAL_SPECS``). Writes
    ``experiments/<base>/<name>/COMPLETE.json`` when done."""
    if final is None:
        final = load_final(stage)
    root = final_root(final['base'], final.get('name', 'final'))
    if restart and os.path.isdir(root):
        shutil.rmtree(root)
    config = final_config(final)
    TemporalCrossValidation(config['Experiment name'], config).run(workers=workers)
    done = {'completed': datetime.now().isoformat(timespec='seconds'),
            'carry': upstream_carry(final), 'source': final.get('after'),
            'cells': len(TemporalCrossValidation(config['Experiment name'], config).cells())}
    with open(os.path.join(root, FINAL_COMPLETE), 'w', encoding='utf-8') as f:
        json.dump(done, f, indent=2, default=str)
    return done


def _flat(value):
    return 'x'.join(map(str, value)) if isinstance(value, (list, tuple)) else value


def summary_rows(sweep: Dict, configs: Dict[str, Dict]) -> List[Dict]:
    """One row per (variant, seed, strategy) for the variants with results."""
    override_keys = sorted({k for o in sweep['variants'].values() for k in o})
    rows = []
    for variant, config in configs.items():
        overrides = sweep['variants'][variant]
        for seed in config['Training seeds']:
            path = TemporalCrossValidation.seed_path(config['Results save path'], seed)
            if not os.path.isfile(path):
                continue
            all_stats = load_results(path)
            stats, medians = all_stats['Fold-wise'], all_stats.get('Fold-wise median', {})
            seconds = _training_seconds(config, seed)
            for strategy, metrics in stats.items():
                row = {'variant': variant, 'seed': seed, 'strategy': strategy,
                       'protocol': config.get('Protocol', 'full')}
                row.update({k: _flat(overrides.get(k, '')) for k in override_keys})
                # mean over the folds x windows run (one cell when screening)
                row.update({m: metrics[m]['mean'] if m in metrics else '' for m in SUMMARY_METRICS})
                # medians over stocks, robust to one outlier stock
                row.update({f'{m} (median over stocks)': medians.get(strategy, {}).get(m, {}).get('mean', '')
                            for m in MEDIAN_METRICS})
                row['training seconds'] = seconds if strategy == AGENT_NAME else ''
                rows.append(row)
    return rows


def _training_seconds(config: Dict, seed: int) -> float:
    import json
    root = os.path.join(config['Analysis save path'], f'seed_{seed}')
    total = 0.0
    for dirpath, _, files in os.walk(root):
        if TRAINING_DONE in files:
            with open(os.path.join(dirpath, TRAINING_DONE)) as f:
                total += json.load(f)['seconds']
    return round(total, 1)


def write_summary(name: str, sweep: Dict, configs: Dict[str, Dict]) -> str:
    rows = summary_rows(sweep, configs)
    path = os.path.join(sweep_root(sweep['base'], name), 'sweep_summary.csv')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    get_logger(f"{sweep['base']}/sweeps/{name}").info(
        f"Sweep summary ({len(rows)} rows) written to {path}")
    return path


# ----------------------------------------------------------------------------
# Stage status (for `python main.py status`)

# final follows exp2, final3 follows exp3 (None marks a final stage; see FINAL_SPECS)
STAGES = {'exp1a': 'exp1a_arch_lr', 'exp1b': 'exp1b_lr_nsteps', 'exp2': 'exp2_horizon',
          'exp3': 'exp3_sequential', 'final': None, 'final3': None}


def _count(root: str, filename: str) -> int:
    return sum(filename in files for _, _, files in os.walk(root)) if os.path.isdir(root) else 0


def stage_status(stage: str) -> Dict:
    """``{'stage', 'done', 'blocked', 'trained', 'inferred', 'cells', 'winner'}``.
    A stage is done only if its result was produced from the current
    upstream winner (restarting an upstream stage makes it stale)."""
    from src.experiments.temporal_cross_validation import INFERENCE_RESULTS
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {list(STAGES)}, got {stage!r}")
    if STAGES[stage] is None:
        spec = load_final(stage)
        root = final_root(spec['base'], spec.get('name', 'final'))
        complete_path = os.path.join(root, FINAL_COMPLETE)
        complete = None
        if os.path.isfile(complete_path):
            with open(complete_path, encoding='utf-8') as fh:
                complete = json.load(fh)
        carry = upstream_carry(spec)
        done = complete is not None and carry is not None and complete.get('carry') == carry
        cells = 3 * 3 * len(spec['fixed'].get('Training seeds', [0]))
        winner = None
    else:
        name = STAGES[stage]
        spec = load_sweep(name)
        root = sweep_root(spec['base'], name)
        best = load_best(spec['base'], name)
        carry = upstream_carry(spec)
        done = best is not None and carry is not None and best.get('upstream_carry', {}) == carry
        seeds = spec.get('fixed', {}).get('Training seeds', [0])
        cells = len(spec['variants']) * len(seeds)
        winner = best['winner'] if done else None
    return {'stage': stage, 'done': done,
            'blocked': None if carry is not None else f"waiting for {spec['after']}",
            'trained': _count(root, TRAINING_DONE), 'inferred': _count(root, INFERENCE_RESULTS),
            'cells': cells, 'winner': winner}
