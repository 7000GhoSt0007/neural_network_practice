"""Рекурсивное чтение и объединение CSV либо изображений."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image

from part1_mlp.app.exceptions import MismatchedDataError
from part1_mlp.app.manager import read_csv, read_csv_with_header


def scan(directory, extensions):
    """Вернуть отсортированные пути файлов в directory (Path).

    extensions — множество расширений без точки.
    """
    if not directory.is_dir():
        raise ValueError(f"Каталог недоступен: {directory}")
    files = sorted(
        path for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower().lstrip(".") in extensions
    )
    if not files:
        raise ValueError(f"Подходящие файлы отсутствуют: {directory}")
    return files


def read_array(path):
    """Прочитать файл path, вернуть числовой CSV или RGB float32.

    Значения RGB нормализуются в диапазон от 0 до 1.
    """
    if path.suffix.lower() == ".csv":
        return read_csv(path)
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.float32) / 255


def read_tables(paths):
    """Прочитать CSV из paths и вернуть список матриц с общей схемой.

    Заголовки должны иметь одинаковые имена и порядок столбцов.
    """
    header = None
    arrays = []
    for path in paths:
        current, values = read_csv_with_header(path)
        if header is None:
            header = current
        elif header != current:
            raise MismatchedDataError(
                f"Заголовки CSV не совпадают: {path.name}"
            )
        arrays.append(values)
    return arrays


def combine(arrays, tables):
    """Объединить список arrays в массив NumPy.

    tables=True объединяет строки и применяет min-max по столбцам;
    иначе формирует стек изображений равной формы.
    """
    if not tables:
        return np.stack(arrays)
    values = np.concatenate(arrays, axis=0)
    minimum = values.min(axis=0)
    with np.errstate(over="raise", invalid="raise"):
        span = values.max(axis=0) - minimum
        return ((values - minimum) / np.where(span == 0, 1, span)).astype(
            np.float32
        )


def save_array(path, values):
    """Атомарно записать массив values в NPY по пути path.

    Создаёт каталог при необходимости, ничего не возвращает.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            np.save(stream, values, allow_pickle=False)
            stream.close()
            temporary.replace(path)
        finally:
            stream.close()
            temporary.unlink(missing_ok=True)
