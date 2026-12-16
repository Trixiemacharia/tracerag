"""Logging setup.

Project rule: log identifiers, counts and timings. Never log document text,
user queries verbatim at INFO, or secrets.
"""
import logging


def configure_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
        force=True,
    )
