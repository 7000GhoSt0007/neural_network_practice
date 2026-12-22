"""Чтение числовых CSV и стандартизация признаков."""

import csv
from pathlib import Path

import numpy as np

from .exceptions import (
    FileOperationError, InvalidInputError, MismatchedDataError,
)


def read_csv_with_header(path):
    """Прочитать CSV по пути path.

    Возвращает пару (кортеж заголовков, матрица float).
    Некорректный формат вызывает MismatchedDataError.
    """
    try:
        with Path(path).open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            header = tuple(name.strip() for name in next(reader, []))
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
        or not all(header) or len(set(header)) != len(header)
        or not np.isfinite(values).all()
    ):
        raise MismatchedDataError(
            "Нужен CSV с заголовком и конечными числами."
        )
    return header, values


def read_csv(path):
    """Прочитать числовую матрицу из CSV по пути path без заголовка."""
    return read_csv_with_header(path)[1]


class DatasetManager:
    """Хранит train/test для CSV, где последний столбец является целью."""

    def __init__(self, path, test_ratio, seed=42):
        """Создать выборки из CSV по пути path.

        test_ratio — доля тестовых строк (0 < test_ratio < 1).
        seed — начальное значение генератора случайного разбиения.
        """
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
        with np.errstate(over="ignore", invalid="ignore"):
            self.mean = self.train_features.mean(axis=0)
            scale = self.train_features.std(axis=0)
        if not (np.isfinite(self.mean).all() and np.isfinite(scale).all()):
            raise MismatchedDataError("Переполнение статистик выборки.")
        self.scale = np.where(scale == 0, 1, scale)

    def normalize(self, features):
        """Вернуть матрицу features, стандартизированную по train.

        features — двумерный массив исходных признаков.
        """
        return standardize(features, self.mean, self.scale)


def standardize(features, mean, scale):
    """Вернуть стандартизированную двумерную матрицу features.

    mean и scale — векторы средних и положительных отклонений.
    """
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
