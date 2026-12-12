"""Run independent cells in parallel worker processes.

A job is one cell, ``(training seed, fold, window)`` of one experiment
config, with the modes to run on it (e.g. training then inference). Cells
share nothing but read-only data, so each worker process:

* uses one PyTorch / BLAS thread (``OMP_NUM_THREADS=1`` etc.), so N workers
  fill N cores without oversubscribing them;
* prepares an experiment's data once and reuses it for every later job of
  the same config;
* logs to its own file and keeps SB3 quiet (``RL_SB3_VERBOSE=0``).

Processes are started with ``spawn`` (safe with PyTorch on every OS). A
failed job is logged and does not stop the others; ``run_jobs`` raises at
the end listing the failures. Results are identical to a serial run: every
cell seeds all of its randomness from (seed, fold, window).
"""

import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from multiprocessing import get_context
from typing import Dict, List, Optional, Tuple

from src.utils.logging import get_logger

SINGLE_THREAD_ENV = {'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
                     'OPENBLAS_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1'}


@dataclass(frozen=True)
class Job:
    experiment_name: str
    config: Dict
    cell: Tuple[int, int, int]
    modes: Tuple[str, ...]
    force_inference: bool = False
    run_id: Optional[str] = None

    @property
    def label(self) -> str:
        seed, fold_idx, window_idx = self.cell
        return (f"{self.experiment_name} seed {seed} fold {fold_idx + 1} "
                f"window {window_idx + 1} ({'+'.join(self.modes)})")


def default_workers() -> int:
    """Physical cores (psutil if installed, else half the logical CPUs)."""
    try:
        import psutil
        cores = psutil.cpu_count(logical=False)
    except ImportError:
        cores = None
    return max(1, cores or (os.cpu_count() or 2) // 2)


def resolve_workers(value) -> int:
    """``'auto'`` -> ``default_workers()``; otherwise a positive int."""
    if value in (None, 'auto'):
        return default_workers()
    workers = int(value)
    if workers < 1:
        raise ValueError(f"workers must be >= 1 or 'auto', got {value!r}")
    return workers


# one prepared experiment per (name, config) per process
_PREPARED: Dict[Tuple[str, str], tuple] = {}


def _prepared(job: Job):
    from src.experiments.temporal_cross_validation import (TemporalCrossValidation,
                                                           config_fingerprint)
    key = (job.experiment_name, config_fingerprint(job.config))
    if key not in _PREPARED:
        tcv = TemporalCrossValidation(job.experiment_name, job.config, run_id=job.run_id)
        _PREPARED[key] = (tcv, tcv.prepare())
    return _PREPARED[key]


def run_job(job: Job) -> Tuple[str, float, Optional[str]]:
    """Run one job; returns ``(label, seconds, error traceback or None)``."""
    started = time.time()
    try:
        tcv, context = _prepared(job)
        for mode in job.modes:
            tcv.run_cell(context, job.cell, mode, force_inference=job.force_inference)
        return job.label, time.time() - started, None
    except Exception:
        return job.label, time.time() - started, traceback.format_exc()


def pin_single_thread() -> None:
    """One PyTorch thread. Float sums are reduced in a thread-count dependent
    order, so this keeps training bit-identical between serial and parallel
    runs and across machines (and a tiny MLP gains nothing from threads)."""
    import torch
    torch.set_num_threads(1)


def _init_worker() -> None:
    os.environ.update(SINGLE_THREAD_ENV)
    os.environ['RL_WORKER'] = '1'
    os.environ['RL_SB3_VERBOSE'] = '0'
    os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
    pin_single_thread()


def run_jobs(jobs: List[Job], workers: int, logger=None) -> None:
    """Run ``jobs`` on ``workers`` processes (in this process if 1)."""
    logger = logger or get_logger("parallel")
    if not jobs:
        return
    failures = []
    if workers <= 1:
        for job in jobs:
            label, seconds, error = run_job(job)
            if error:
                failures.append((label, error))
    else:
        # read the data once up front so workers never download at the same time
        from src.pipeline.data_pipeline import DataPipeline
        DataPipeline(jobs[0].experiment_name).exe_data_pipeline(jobs[0].config)
        # inherited by the spawned children before they import torch
        saved = {k: os.environ.get(k) for k in SINGLE_THREAD_ENV}
        os.environ.update(SINGLE_THREAD_ENV)
        try:
            workers = min(workers, len(jobs))
            logger.info(f"Running {len(jobs)} cells on {workers} worker processes")
            with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn'),
                                     initializer=_init_worker) as pool:
                futures = [pool.submit(run_job, job) for job in jobs]
                for done, future in enumerate(as_completed(futures), 1):
                    label, seconds, error = future.result()
                    status = 'FAILED' if error else 'done'
                    logger.info(f"[{done}/{len(jobs)}] {label}: {status} in {seconds / 60:.1f} min")
                    if error:
                        logger.error(error)
                        failures.append((label, error))
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    if failures:
        raise RuntimeError(f"{len(failures)} of {len(jobs)} cells failed: "
                           + '; '.join(label for label, _ in failures)
                           + f"\nfirst error:\n{failures[0][1]}")
