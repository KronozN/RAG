"""
utils/logging.py — Structured logging for the First Responder RAG System.

Research Note:
    Structured logging is essential for audit trails in emergency AI systems.
    In high-stakes environments, log provenance enables post-incident review
    of AI-assisted decisions — a requirement identified in responsible AI
    deployment frameworks (NIST AI RMF, 2023; ISO/IEC 42001, 2023).
"""

import logging
import sys
from pathlib import Path


def get_logger(name: str, log_file: str | None = None, level: str = "INFO") -> logging.Logger:
    """
    Create and configure a named logger with console and optional file handlers.

    Args:
        name: Logger namespace (typically __name__ of calling module).
        log_file: Optional path to write log file. If None, console only.
        level: Logging level string (DEBUG, INFO, WARNING, ERROR).

    Returns:
        Configured logging.Logger instance.
    """
    logger = logging.getLogger(name)

    # Avoid duplicate handlers on repeated calls
    if logger.handlers:
        return logger

    logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File handler (optional)
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger
