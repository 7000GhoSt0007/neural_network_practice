"""Настройка вывода журнала."""

import logging


def configure(level):
    """Настроить журнал с уровнем level (строка); ничего не вернуть."""
    level = level.strip().upper()
    if level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
        raise ValueError(f"Некорректный уровень логирования: {level}")
    logging.basicConfig(
        level=level, format="%(levelname)s [%(threadName)s] %(message)s"
    )
