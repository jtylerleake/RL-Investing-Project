"""Run an experiment's phases end to end and record a run summary.

``run_experiment('Large-Cap', workers=8)`` validates the config, runs
training and then inference (or only the requested phases) for every cell
under one ``run_id``, and writes ``experiments/<name>/run_<run_id>-summary.json``
with the phases, workers, timing and outcome. With several workers each
cell runs both phases back to back in its own process. A failure is logged,
recorded in the summary, and re-raised.
"""

import json
import os
import time
from datetime import datetime
from typing import Any, Dict, Optional, Sequence

from src.experiments.temporal_cross_validation import MODES, TemporalCrossValidation
from src.utils.configurations import PARENT_DIR, load_config, validate_config
from src.utils.logging import get_logger


def run_experiment(experiment_name: str, modes: Sequence[str] = MODES,
                   run_id: Optional[str] = None, workers: int = 1) -> Dict[str, Any]:
    """Run ``modes`` (default: training, then inference) of one experiment.
    Returns the run summary; raises (after writing the summary) on failure."""
    unknown = [m for m in modes if m not in MODES]
    if unknown:
        raise ValueError(f"modes must be in {MODES}, got {unknown}")
    run_id = run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    logger = get_logger(experiment_name, run_id=run_id)
    start = time.time()
    summary = {
        'experiment_name': experiment_name,
        'run_id': run_id,
        'modes': list(modes),
        'workers': workers,
        'start_time': datetime.now().isoformat(timespec='seconds'),
        'data_dir': os.path.join(PARENT_DIR, experiment_name),
    }
    try:
        config = load_config(experiment_name)
        validate_config(experiment_name, config)
        summary['training_seeds'] = config.get('Training seeds')
        TemporalCrossValidation(experiment_name, config, run_id=run_id).run(modes, workers=workers)
        summary['success'] = True
    except Exception as e:
        logger.exception(f"Error running experiment {experiment_name}")
        summary.update(success=False, error=f"{type(e).__name__}: {e}")
        raise
    finally:
        summary['end_time'] = datetime.now().isoformat(timespec='seconds')
        summary['duration_seconds'] = round(time.time() - start, 1)
        _save_summary(summary, logger)
    return summary


def _save_summary(summary: Dict[str, Any], logger) -> None:
    path = os.path.join(summary['data_dir'], f"run_{summary['run_id']}-summary.json")
    try:
        os.makedirs(summary['data_dir'], exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, default=str)
        logger.info(f"Run summary saved to {path}")
    except OSError as e:
        logger.error(f"Could not save run summary: {e}")
