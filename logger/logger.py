import os
import logging
import sys
from logging.handlers import RotatingFileHandler


def _env_enabled(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def generate_logger(log_dir=None, maxbytes=1 * 1024 * 1024, level=logging.DEBUG, name=None):
    log_dir = log_dir or os.getenv("LOG_DIR", "log")
    log_to_stdout = _env_enabled("LOG_TO_STDOUT", True)
    log_to_file = _env_enabled("LOG_TO_FILE", True)

    logger = logging.getLogger() if name is None else logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s-%(levelname)s-%(message)s")

    if log_to_stdout:
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setFormatter(formatter)
        stream_handler.setLevel(level)
        logger.addHandler(stream_handler)

    if log_to_file:
        if not os.path.exists(log_dir):
            os.makedirs(log_dir)
        log_path = os.path.join(log_dir, f"{name}.log")
        file_handler = RotatingFileHandler(log_path, "a", maxBytes=maxbytes, backupCount=3, encoding="utf-8")
        file_handler.setFormatter(formatter)
        file_handler.setLevel(level)
        logger.addHandler(file_handler)

    return logger


main_logger = generate_logger(level=logging.INFO, name='main_logger')
debug_logger = generate_logger(level=logging.DEBUG, name='debug_logger')
