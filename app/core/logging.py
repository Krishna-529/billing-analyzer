import json
import logging
from typing import Any


LOGGER_NAME = "smartmed"


def get_logger() -> logging.Logger:
    logger = logging.getLogger(LOGGER_NAME)
    if logger.handlers:
        return logger

    handler = logging.StreamHandler()
    formatter = logging.Formatter("%(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger


def log_event(event: str, request_id: str, payload: dict[str, Any] | None = None) -> None:
    logger = get_logger()
    message = {"event": event, "request_id": request_id}
    if payload:
        message.update(payload)
    logger.info(json.dumps(message))


def log_stage(stage: str, request_id: str, data: dict = {}) -> None:
    log_event(f"stage_{stage}_complete", request_id, data)
