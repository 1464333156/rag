"""Loguru structured logging configuration."""

from __future__ import annotations

import logging
import os
import sys

from loguru import logger


def setup_logging(log_level: str = "INFO", log_dir: str = "logs") -> None:
    """Configure loguru with JSON-structured file output and colored console.

    File logs: JSON lines with timestamp, level, module, message, extra fields.
    Console logs: colorized human-readable format.
    """

    os.makedirs(log_dir, exist_ok=True)

    logger.remove()

    logger.add(
        sys.stderr,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | "
               "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
               "<level>{message}</level>",
        level=log_level,
        colorize=True,
    )

    logger.add(
        os.path.join(log_dir, "app_{time:YYYY-MM-DD}.log"),
        format="{time} | {level} | {name}:{function}:{line} | {message} | {extra}",
        level="DEBUG",
        rotation="10 MB",
        retention="7 days",
        encoding="utf-8",
        serialize=False,  # human-readable for local dev; set True for prod JSON
    )

    # Redirect stdlib logging to loguru
    logging.basicConfig(handlers=[_InterceptHandler()], level=0, force=True)

    # Silence noisy libs
    for name in ("chromadb", "httpx", "urllib3", "unstructured"):
        logging.getLogger(name).setLevel(logging.WARNING)

    logger.info("Logging configured", level=log_level, log_dir=log_dir)


class _InterceptHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        try:
            level = logger.level(record.levelname).name
        except ValueError:
            level = record.levelno
        frame = logging.currentframe()
        depth = 2
        while frame and frame.f_code.co_filename == logging.__file__:
            frame = frame.f_back
            depth += 1
        logger.opt(depth=depth, exception=record.exc_info).log(
            level, record.getMessage()
        )
