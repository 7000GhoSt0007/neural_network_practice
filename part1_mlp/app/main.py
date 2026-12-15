"""Интерактивное меню многослойного перцептрона."""

from pathlib import Path

import numpy as np

from .exceptions import FileOperationError, InvalidInputError, PracticeError
from .manager import DatasetManager, read_csv
from .models import NeuralNetwork

MENU = """
1 Сеть | 2 CSV | 3 Обучение | 4 Прогноз
5 Сохранить / загрузить | 6 График MSE | 7 Выход
"""


def require(value, message):
    """Вернуть value либо сообщить message для отсутствующего объекта."""
    if value is None:
        raise InvalidInputError(message)
    return value


def plot_history(network, path):
    """Сохранить график истории network в PNG по указанному path."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not network.history:
        raise InvalidInputError("История пуста. Сначала обучите модель.")
    figure, axis = plt.subplots()
    try:
        axis.plot(range(1, len(network.history) + 1), network.history)
        axis.set(xlabel="Epoch", ylabel="Train MSE", title="Learning curve")
        axis.grid(alpha=0.3)
        figure.savefig(Path(path), format="png", dpi=150)
    except OSError as error:
        raise FileOperationError(f"График: {error}") from error
    finally:
        plt.close(figure)


def predict_menu(network, dataset):
    """Выполнить прогноз network по ручному вводу, CSV или тесту dataset."""
    source = input("Источник (manual/csv/test): ").strip().lower()
    if source == "manual":
        entries = input("Строки через ;, признаки через пробел: ")
        features = np.array([
            [float(value) for value in row.split()]
            for row in entries.split(";")
        ])
    elif source == "csv":
        features = read_csv(input("CSV только с признаками: ").strip())
    elif source == "test":
        dataset = require(dataset, "Сначала загрузите CSV.")
        features = dataset.test_features
    else:
        raise InvalidInputError("Выберите manual, csv или test.")
    predictions = network.predict(features)
    for index, prediction in enumerate(predictions[:, 0]):
        suffix = ""
        if source == "test":
            suffix = f" | факт {dataset.test_targets[index, 0]:.6f}"
        print(f"Пример {index + 1}: {prediction:.6f}{suffix}")
    if source == "test":
        mse = np.mean((predictions - dataset.test_targets) ** 2)
        print(f"Test MSE = {mse:.8f}")


def main():
    """Запустить меню и завершить его по пункту 7, EOF или Ctrl+C."""
    network = dataset = None
    while True:
        try:
            print(MENU)
            option = input("Пункт: ").strip()
            if option == "1":
                inputs = int(input("Число входов: "))
                hidden = int(input("Нейронов в скрытом слое: "))
                activation = input("Активация (relu/sigmoid): ").strip()
                network = NeuralNetwork(inputs, hidden, activation)
                print(f"Сеть создана: {inputs} → {hidden} → 1 ({activation})")
            elif option == "2":
                path = input("Путь к CSV: ").strip()
                ratio = float(input("Доля теста (например 0.25): "))
                dataset = DatasetManager(path, ratio)
                print(f"Train: {dataset.train_features.shape}, "
                      f"test: {dataset.test_features.shape}")
            elif option == "3":
                require(network, "Сначала создайте или загрузите сеть.")
                require(dataset, "Сначала загрузите CSV.")
                rate = float(input("Скорость обучения: "))
                epochs = int(input("Эпохи: "))
                batch = int(input("Размер батча: "))
                network.fit(dataset, rate, epochs, batch)
            elif option == "4":
                predict_menu(require(network, "Сначала создайте сеть."),
                             dataset)
            elif option == "5":
                action = input("Режим (save/load): ").strip().lower()
                if action not in {"save", "load"}:
                    raise InvalidInputError("Выберите save или load.")
                path = input("Путь к NPZ: ").strip()
                if action == "save":
                    require(network, "Сначала создайте сеть.").save(path)
                    print(f"Модель сохранена: {path}")
                else:
                    network = NeuralNetwork.load(path)
                    print(f"Модель загружена: {path}")
            elif option == "6":
                require(network, "Сначала создайте сеть.")
                path = input("Путь к PNG: ").strip()
                plot_history(network, path)
                print(f"График сохранён: {path}")
            elif option == "7":
                return
            else:
                raise InvalidInputError("Введите номер от 1 до 7.")
        except (EOFError, KeyboardInterrupt):
            print("\nВыход.")
            return
        except ValueError as error:
            message = InvalidInputError(f"Проверьте ввод: {error}")
            print(f"Ошибка: {message}")
        except PracticeError as error:
            print(f"Ошибка: {error}")


if __name__ == "__main__":
    main()
