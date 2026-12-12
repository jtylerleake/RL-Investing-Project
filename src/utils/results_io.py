"""Read and write experiment result files (JSON)."""

import json
import os
from typing import Any, Dict

import numpy as np
import pandas as pd


def _convert_numpy_types(obj: Any) -> Any:
    """Recursively convert numpy / pandas scalars and arrays to plain Python
    types so they serialize to JSON."""
    if isinstance(obj, dict):
        return {key: _convert_numpy_types(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_convert_numpy_types(item) for item in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    return obj


def save_results(results: Dict, filepath: str, logger=None) -> str:
    """Write ``results`` as indented JSON. The file is written to a temporary
    name first and then moved into place, so an interrupted save never
    leaves a truncated file."""
    directory = os.path.dirname(filepath)
    if directory:
        os.makedirs(directory, exist_ok=True)
    tmp = filepath + ".tmp"
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(_convert_numpy_types(results), f, indent=2, ensure_ascii=False)
    os.replace(tmp, filepath)
    if logger:
        logger.info(f"Results saved to {filepath}")
    return filepath


def load_results(filepath: str) -> Dict:
    """Load a JSON results file (e.g. ``aggregated_statistics`` or
    ``portfolio_factors``)."""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)
