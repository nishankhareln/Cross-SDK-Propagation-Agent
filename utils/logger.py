"""utils/logger.py — Structured logging."""
import sys
try:
    from loguru import logger as _logger
    def get_logger(name: str):
        return _logger.bind(module=name)
except ImportError:
    import logging
    def get_logger(name: str):
        logging.basicConfig(
            stream=sys.stdout,
            level=logging.INFO,
            format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
        )
        return logging.getLogger(name)
