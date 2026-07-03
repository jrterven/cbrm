"""Structured logging utilities: console, file, CSV, JSON."""
import csv
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from src.utils.dist import is_main_process


def get_logger(name: str, log_file: Optional[str] = None, level: int = logging.INFO) -> logging.Logger:
    """Create a logger with console and optional file handlers.

    Only logs on rank 0 in distributed settings.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    if logger.handlers:
        return logger

    fmt = logging.Formatter(
        "[%(asctime)s][%(name)s][%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    if is_main_process():
        ch = logging.StreamHandler(sys.stdout)
        ch.setLevel(level)
        ch.setFormatter(fmt)
        logger.addHandler(ch)

        if log_file is not None:
            os.makedirs(os.path.dirname(log_file), exist_ok=True)
            fh = logging.FileHandler(log_file)
            fh.setLevel(level)
            fh.setFormatter(fmt)
            logger.addHandler(fh)
    else:
        # Non-rank-0: add null handler to suppress output
        logger.addHandler(logging.NullHandler())

    return logger


class CSVLogger:
    """Append-only CSV logger for metrics."""

    def __init__(self, filepath: str, fieldnames: list):
        self.filepath = Path(filepath)
        self.filepath.parent.mkdir(parents=True, exist_ok=True)
        self.fieldnames = fieldnames
        file_exists = self.filepath.exists() and self.filepath.stat().st_size > 0
        self._file = open(self.filepath, "a", newline="")
        self._writer = csv.DictWriter(self._file, fieldnames=fieldnames)
        if not file_exists:
            self._writer.writeheader()
        self._file.flush()

    def log(self, row: Dict[str, Any]) -> None:
        self._writer.writerow({k: row.get(k, "") for k in self.fieldnames})
        self._file.flush()

    def close(self) -> None:
        self._file.close()


class JSONLogger:
    """Append JSON-lines logger for metrics."""

    def __init__(self, filepath: str):
        self.filepath = Path(filepath)
        self.filepath.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self.filepath, "w")

    def log(self, data: Dict[str, Any]) -> None:
        self._file.write(json.dumps(data, default=str) + "\n")
        self._file.flush()

    def close(self) -> None:
        self._file.close()
