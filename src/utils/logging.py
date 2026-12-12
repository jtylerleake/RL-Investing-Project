"""Experiment logging.

Each (experiment, run_id) pair gets one console handler and one log file under
``experiments/<name>/experiment-logs/``, created the first time the logger is
requested in a process. Later ``get_logger`` calls return the same logger
instead of opening a new file (the old behaviour opened a new, unclosed file
handle on every call, and split one run across many log files).
"""

import logging
import os
import sys
import threading
from datetime import datetime
from logging.handlers import RotatingFileHandler
from typing import Dict, Optional, Tuple

PARENT_DIR = "experiments"
_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

_loggers: Dict[Tuple[str, Optional[str], bool], "ExperimentLogger"] = {}
_lock = threading.Lock()


class ExperimentLogger:
    """Thin wrapper around ``logging.Logger`` that collapses multi-line
    messages to a single line."""

    def __init__(self, name: str, run_id: Optional[str] = None, save_log_file: bool = True):
        self.name = name
        self.run_id = run_id
        self.save_log_file = save_log_file

        logger_name = f"{name}__run_{run_id}" if run_id else name
        self.logger = logging.getLogger(logger_name)
        for handler in list(self.logger.handlers):
            self.logger.removeHandler(handler)
            handler.close()
        self.logger.propagate = False
        self.logger.setLevel(logging.INFO)
        self._setup_handlers()

    def _setup_handlers(self) -> None:
        formatter = logging.Formatter(_FORMAT)

        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        self.logger.addHandler(console_handler)

        if self.save_log_file:
            log_dir = os.path.normpath(os.path.join(PARENT_DIR, self.name, "experiment-logs"))
            os.makedirs(log_dir, exist_ok=True)
            timestamp = datetime.now().strftime("%Y-%m-%d__%H.%M.%S")
            prefix = f"run_{self.run_id}__" if self.run_id else ""
            # parallel workers each get their own file (no shared rotation)
            worker = f"__worker{os.getpid()}" if os.environ.get("RL_WORKER") else ""
            log_file = os.path.join(log_dir, f"{prefix}{timestamp}{worker}-execution-log.txt")
            file_handler = RotatingFileHandler(
                log_file, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8"
            )
            file_handler.setFormatter(formatter)
            self.logger.addHandler(file_handler)

    @staticmethod
    def clean_message(message) -> str:
        return " ".join(str(message).split())

    def debug(self, message) -> None:
        if self.logger.isEnabledFor(logging.DEBUG):
            self.logger.debug(self.clean_message(message))

    def info(self, message) -> None:
        self.logger.info(self.clean_message(message))

    def warning(self, message) -> None:
        self.logger.warning(self.clean_message(message))

    def error(self, message) -> None:
        self.logger.error(self.clean_message(message))

    def exception(self, message) -> None:
        """Log at ERROR level with the current exception's traceback."""
        self.logger.exception(self.clean_message(message))

    def critical(self, message) -> None:
        self.logger.critical(self.clean_message(message))


def get_logger(experiment_name: str, run_id: Optional[str] = None,
               save_log_file: bool = True) -> ExperimentLogger:
    """Return the process-wide logger for ``(experiment_name, run_id)``,
    creating it (and its log file) on first use."""
    key = (experiment_name, run_id, save_log_file)
    with _lock:
        logger = _loggers.get(key)
        if logger is None:
            logger = ExperimentLogger(experiment_name, run_id=run_id, save_log_file=save_log_file)
            _loggers[key] = logger
        return logger
