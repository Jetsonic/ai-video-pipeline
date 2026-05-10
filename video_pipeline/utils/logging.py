"""Structured logging with timing support."""

from __future__ import annotations
import logging
import time
from contextlib import contextmanager


_FMT = "%(asctime)s  %(levelname)-8s  %(name)s  %(message)s"
_DATE = "%H:%M:%S"


def setup(level: str = "INFO") -> None:
    logging.basicConfig(format=_FMT, datefmt=_DATE, level=getattr(logging, level))


def get(name: str) -> logging.Logger:
    return logging.getLogger(name)


@contextmanager
def timed(logger: logging.Logger, label: str):
    t0 = time.perf_counter()
    logger.info(f"→ {label}")
    try:
        yield
    finally:
        elapsed = time.perf_counter() - t0
        logger.info(f"✓ {label}  [{elapsed:.1f}s]")
