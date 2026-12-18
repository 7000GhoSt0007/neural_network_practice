"""Чтение числовых CSV и стандартизация признаков."""

import csv
from pathlib import Path

import numpy as np

from .exceptions import (
    FileOperationError, InvalidInputError, MismatchedDataError,
)


def read_csv(path):
    """Прочитать CSV с заголовком из path и вернуть числовую матрицу."""
    try:
        with Path(path).open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            header = next(reader, [])
            rows = [
                [float(value) for value in row]
                for row in reader if row
            ]
        values = np.asarray(rows, dtype=float)
    except OSError as error:
        raise FileOperationError(f"CSV: {error}") from error
    except (ValueError, csv.Error) as error:
        raise MismatchedDataError(f"Некорректный CSV: {error}") from error
    if (
        values.ndim != 2 or values.shape[1] != len(header)
        or not all(name.strip() for name in header)
        or not np.isfinite(values).all()
    ):
        raise MismatchedDataError(
            "Нужен CSV с заголовком и конечными числами."
        )
    return values


class DatasetManager:
    """Хранит train/test для CSV, где последний столбец является целью."""

    def __init__(self, path, test_ratio, seed=42):
        """Прочитать path и выделить долю test_ratio с генератором seed."""
        values = read_csv(path)
        if values.shape[1] < 2 or len(values) < 2:
            raise MismatchedDataError("Нужны два столбца и две строки данных.")
        if not 0 < test_ratio < 1:
            raise InvalidInputError("Доля теста должна лежать между 0 и 1.")
        order = np.random.default_rng(seed).permutation(len(values))
        count = min(len(values) - 1, max(1, round(len(values) * test_ratio)))
        train, test = values[order[count:]], values[order[:count]]
        self.train_features, self.train_targets = train[:, :-1], train[:, -1:]
        self.test_features, self.test_targets = test[:, :-1], test[:, -1:]
        self.mean = self.train_features.mean(axis=0)
        scale = self.train_features.std(axis=0)
        self.scale = np.where(scale == 0, 1, scale)

    def normalize(self, features):
        """Стандартизировать features по train и вернуть числовой массив."""
        return standardize(features, self.mean, self.scale)


def standardize(features, mean, scale):
    """Вернуть признаки, преобразованные по заданным mean и scale."""
    try:
        values = np.asarray(features, dtype=float)
    except (ValueError, TypeError) as error:
        raise MismatchedDataError("Признаки должны быть числами.") from error
    if (
        values.ndim != 2 or values.shape[1] != len(mean)
        or not len(values) or not np.isfinite(values).all()
    ):
        raise MismatchedDataError("Проверьте размер и значения признаков.")
    with np.errstate(over="ignore", invalid="ignore"):
        normalized = (values - mean) / scale
    if not np.isfinite(normalized).all():
        raise MismatchedDataError("Переполнение стандартизации признаков.")
    return normalized
