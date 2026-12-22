"""Полносвязный перцептрон на NumPy с линейным выходом и MSE."""

from pathlib import Path

import numpy as np

from .exceptions import (
    FileOperationError, InvalidInputError, InvalidLayerSizeError,
    MismatchedDataError,
)
from .manager import standardize


class NeuralNetwork:
    """Полносвязная сеть с одним скрытым слоем и одним числовым выходом."""

    def __init__(self, inputs, hidden, activation, seed=42):
        """Инициализировать сеть с inputs входами и hidden нейронами.

        activation — relu или sigmoid; seed — начальное значение ГСЧ.
        Выход один, линейный.
        """
        if (
            not isinstance(inputs, (int, np.integer))
            or not isinstance(hidden, (int, np.integer))
            or min(inputs, hidden) < 1
        ):
            raise InvalidLayerSizeError("Размеры слоёв должны быть больше 0.")
        if not isinstance(activation, str) or activation not in {
            "relu", "sigmoid"
        }:
            raise InvalidInputError("Активация: relu или sigmoid.")
        self.activation = activation
        try:
            self.rng = np.random.default_rng(seed)
        except (ValueError, TypeError) as error:
            raise InvalidInputError("Некорректный seed.") from error
        gain = 2 if activation == "relu" else 1
        self.weights_in = self.rng.normal(
            0, np.sqrt(gain / inputs), (inputs, hidden)
        )
        self.bias_hidden = np.zeros((1, hidden))
        self.weights_out = self.rng.normal(0, hidden ** -0.5, (hidden, 1))
        self.bias_out = np.zeros((1, 1))
        self.mean = np.zeros(inputs)
        self.scale = np.ones(inputs)
        self.history = []

    def _normalize(self, features):
        return standardize(features, self.mean, self.scale)

    def _forward(self, features):
        preactivation = features @ self.weights_in + self.bias_hidden
        if self.activation == "relu":
            hidden = np.maximum(0, preactivation)
        else:
            hidden = 1 / (1 + np.exp(-np.clip(preactivation, -700, 700)))
        return hidden, hidden @ self.weights_out + self.bias_out

    def predict(self, features):
        """Вернуть столбец прогнозов по исходной матрице features.

        features — двумерный массив с числом столбцов, равным входам.
        """
        with np.errstate(over="ignore", invalid="ignore"):
            predictions = self._forward(self._normalize(features))[1]
        if not np.isfinite(predictions).all():
            raise InvalidInputError("Переполнение при прогнозировании.")
        return predictions

    def fit(self, dataset, rate, epochs, batch_size, progress=print):
        """Обучить модель на объекте DatasetManager dataset.

        rate — положительная скорость обучения; epochs — число эпох;
        batch_size — размер батча. progress — функция вывода сообщений.
        Метод изменяет параметры и историю MSE, не возвращает значения.
        """
        if (
            not isinstance(rate, (int, float, np.integer, np.floating))
            or not np.isfinite(rate) or rate <= 0
            or not isinstance(epochs, (int, np.integer))
            or not isinstance(batch_size, (int, np.integer))
            or min(epochs, batch_size) < 1
        ):
            raise InvalidInputError("Скорость, эпохи и батч должны быть > 0.")
        if len(dataset.mean) != len(self.mean):
            raise MismatchedDataError("Число признаков не совпадает с сетью.")
        if self.history and (
            not np.array_equal(self.mean, dataset.mean)
            or not np.array_equal(self.scale, dataset.scale)
        ):
            raise MismatchedDataError("Для новой шкалы создайте новую сеть.")
        self.mean, self.scale = dataset.mean, dataset.scale
        features = dataset.normalize(dataset.train_features)
        targets = dataset.train_targets
        interval = max(1, epochs // 5)
        for epoch in range(1, epochs + 1):
            order = self.rng.permutation(len(features))
            for start in range(0, len(order), batch_size):
                indices = order[start:start + batch_size]
                self._step(features[indices], targets[indices], rate)
            prediction = self._forward(features)[1]
            with np.errstate(over="ignore"):
                loss = float(np.mean((prediction - targets) ** 2))
            if not np.isfinite(loss):
                raise InvalidInputError("Ошибка переполнения. Уменьшите шаг.")
            self.history.append(loss)
            if epoch == 1 or epoch == epochs or epoch % interval == 0:
                progress(f"Epoch {epoch:>5}/{epochs} | train MSE = {loss:.8f}")

    def _step(self, features, targets, rate):
        with np.errstate(over="ignore", invalid="ignore"):
            hidden, prediction = self._forward(features)
            delta_out = 2 * (prediction - targets) / len(features)
            if self.activation == "relu":
                derivative = hidden > 0
            else:
                derivative = hidden * (1 - hidden)
            delta_hidden = (delta_out @ self.weights_out.T) * derivative
            updates = (
                self.weights_in - rate * (features.T @ delta_hidden),
                self.bias_hidden - rate * delta_hidden.sum(axis=0),
                self.weights_out - rate * (hidden.T @ delta_out),
                self.bias_out - rate * delta_out.sum(axis=0),
            )
        if not all(np.isfinite(value).all() for value in updates):
            raise InvalidInputError("Шаг вызвал переполнение. Уменьшите шаг.")
        (self.weights_in, self.bias_hidden,
         self.weights_out, self.bias_out) = updates

    def save(self, path):
        """Записать параметры модели и историю MSE в NPZ по пути path.

        Не возвращает значения. Ошибка записи вызывает FileOperationError.
        """
        try:
            with Path(path).open("wb") as stream:
                np.savez(
                    stream, activation=self.activation, mean=self.mean,
                    scale=self.scale, history=self.history,
                    weights_in=self.weights_in, bias_hidden=self.bias_hidden,
                    weights_out=self.weights_out, bias_out=self.bias_out,
                )
        except OSError as error:
            raise FileOperationError(f"Сохранение: {error}") from error

    @classmethod
    def load(cls, path):
        """Загрузить NPZ по пути path и вернуть экземпляр NeuralNetwork.

        Проверяет форму, конечность параметров и положительность шкалы.
        """
        from zipfile import BadZipFile

        try:
            with np.load(path, allow_pickle=False) as archive:
                inputs, hidden = archive["weights_in"].shape
                network = cls(inputs, hidden, archive["activation"].item())
                for key in (
                    "weights_in", "bias_hidden", "weights_out", "bias_out",
                    "mean", "scale",
                ):
                    values = np.asarray(archive[key], dtype=float)
                    if (
                        values.shape != getattr(network, key).shape
                        or not np.isfinite(values).all()
                    ):
                        raise MismatchedDataError(f"Повреждён массив {key}.")
                    setattr(network, key, values)
                history = np.asarray(archive["history"], dtype=float)
                if (
                    history.ndim != 1 or not np.isfinite(history).all()
                    or np.any(history < 0) or np.any(network.scale <= 0)
                ):
                    raise MismatchedDataError("Некорректная шкала или MSE.")
                network.history = history.tolist()
                return network
        except OSError as error:
            raise FileOperationError(f"Загрузка модели: {error}") from error
        except (
            ValueError, KeyError, TypeError, BadZipFile, EOFError,
        ) as error:
            raise MismatchedDataError(f"Некорректный NPZ: {error}") from error
