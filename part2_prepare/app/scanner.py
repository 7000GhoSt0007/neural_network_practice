"""Рекурсивное чтение и объединение CSV либо изображений."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image

from part1_mlp.app.manager import read_csv


def scan(directory, extensions):
    """Вернуть отсортированные файлы directory с указанными extensions."""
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
    """Вернуть таблицу или RGB-массив float32 в диапазоне от 0 до 1."""
    if path.suffix.lower() == ".csv":
        return read_csv(path)
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.float32) / 255


def combine(arrays, tables):
    """Вернуть стек изображений или таблицу с общей min-max шкалой."""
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
    """Атомарно записать values в файл path с форматом NumPy."""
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
