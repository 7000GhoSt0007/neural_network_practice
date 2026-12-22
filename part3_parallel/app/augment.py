"""Детерминированные по номеру файла аугментации RGB-изображений."""

import numpy as np


def augment(task):
    """Вернуть (index, блок исходника и аугментированных копий).

    task — (номер файла, RGB-массив, число копий, начальный seed).
    """
    index, image, copies, seed = task
    rng = np.random.default_rng([seed, index])
    variants = [image]
    for _ in range(copies):
        # Для прямоугольных кадров поворот на 180° сохраняет размеры.
        turns = rng.integers(0, 4) if image.shape[0] == image.shape[1] else 2
        variant = np.rot90(image, turns)
        if rng.random() < 0.5:
            variant = np.flip(variant, axis=1)
        noise = rng.normal(0, 0.035, image.shape).astype(np.float32)
        variants.append(np.clip(variant + noise, 0, 1))
    return index, np.stack(variants)
