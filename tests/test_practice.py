"""Проверки трёх частей практической работы."""

import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest

import numpy as np

from part1_mlp.app.exceptions import (
    FileOperationError, InvalidInputError, InvalidLayerSizeError,
    MismatchedDataError,
)
from part1_mlp.app.main import parse_number
from part1_mlp.app.manager import DatasetManager, read_csv
from part1_mlp.app.models import NeuralNetwork
from part2_prepare.app.scanner import read_array, scan
from part3_parallel.app.augment import augment
from part3_parallel.app.producer_consumer import parallel

PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / "data" / "input"


def run_module(module, arguments=(), input_text=None, environment=None,
               no_site=False):
    """Запустить модуль с аргументами и вернуть CompletedProcess."""
    flags = ["-S"] if no_site else []
    env = dict(os.environ if environment is None else environment)
    env["PYTHONIOENCODING"] = "utf-8"
    return subprocess.run(
        [sys.executable, *flags, "-m", module, *arguments],
        cwd=PROJECT, input=input_text, env=env, text=True,
        encoding="utf-8", capture_output=True, timeout=30,
    )


class PracticeTests(unittest.TestCase):
    """Регрессии обучения, CLI и освобождения работников."""

    def test_gradient_and_fit(self):
        """Сравнить аналитические градиенты с численными для двух активаций."""
        features = np.array([[0.7, 0.3], [0.2, 0.9]])
        targets = np.array([[0.8], [-0.4]])
        parameters = ("weights_in", "bias_hidden", "weights_out", "bias_out")
        dataset = DatasetManager(DATA / "mlp.csv", 0.25)
        np.testing.assert_allclose(
            dataset.normalize(dataset.train_features).mean(axis=0),
            0, atol=1e-12,
        )
        for activation in ("relu", "sigmoid"):
            with self.subTest(activation=activation):
                model = NeuralNetwork(2, 3, activation)
                initial = [getattr(model, name).copy()
                           for name in parameters]
                gradients = []
                step = 1e-6
                for name in parameters:
                    values = getattr(model, name)
                    gradient = np.zeros_like(values)
                    for index in np.ndindex(values.shape):
                        original = values[index]
                        values[index] = original + step
                        plus = np.mean(
                            (model.predict(features) - targets) ** 2
                        )
                        values[index] = original - step
                        minus = np.mean(
                            (model.predict(features) - targets) ** 2
                        )
                        values[index] = original
                        gradient[index] = (plus - minus) / (2 * step)
                    gradients.append(gradient)
                model._step(features, targets, 0.01)
                for name, old, gradient in zip(
                    parameters, initial, gradients
                ):
                    np.testing.assert_allclose(
                        (old - getattr(model, name)) / 0.01,
                        gradient, atol=1e-7,
                    )
                model = NeuralNetwork(2, 8, activation)
                model.fit(dataset, 0.03, 300, 12, progress=lambda _: None)
                self.assertEqual(len(model.history), 300)
                self.assertLess(model.history[-1], model.history[0])

    def test_model_roundtrip_and_exceptions(self):
        """Проверить идентичность прогнозов после NPZ и типы исключений."""
        dataset = DatasetManager(DATA / "mlp.csv", 0.25)
        model = NeuralNetwork(2, 8, "relu")
        model.fit(dataset, 0.03, 300, 12, progress=lambda _: None)
        predictions = model.predict(dataset.test_features)
        mse = np.mean((predictions - dataset.test_targets) ** 2)
        self.assertAlmostEqual(mse, 0.00334926, places=7)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "model.npz"
            model.save(path)
            loaded = NeuralNetwork.load(path)
            np.testing.assert_array_equal(
                predictions, loaded.predict(dataset.test_features)
            )
            with self.assertRaises(FileOperationError):
                DatasetManager(Path(temporary) / "missing.csv", 0.25)
            bad = Path(temporary) / "wrong.npy"
            np.save(bad, [1, 2])
            with self.assertRaises(MismatchedDataError):
                NeuralNetwork.load(bad)
        with self.assertRaises(InvalidLayerSizeError):
            NeuralNetwork(0, 8, "relu")
        with self.assertRaises(MismatchedDataError):
            model.predict([[1, 2, 3]])

    def test_menu(self):
        """Проверить ручной и CSV-прогноз, график и обработку ввода."""
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            csv_path = folder / "predict.csv"
            csv_path.write_text("first,second\n0,0\n", encoding="utf-8")
            npz = folder / "model.npz"
            graph = folder / "loss.png"
            entries = [
                "1", "bad", "1", "2", "8", "relu",
                "2", "missing.csv", "0.25",
                "2", str(DATA / "mlp.csv"), "0.25",
                "3", "0.03", "300", "12", "4", "test",
                "5", "save", str(npz), "5", "load", str(npz),
                "4", "manual", "0 0", "4", "csv", str(csv_path),
                "4", "manual", "1 2 3", "6", str(graph), "7",
            ]
            env = dict(os.environ, PYTHONIOENCODING="utf-8")
            result = run_module(
                "part1_mlp.app.main", input_text="\n".join(entries) + "\n",
                environment=env,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Test MSE = 0.00334926", result.stdout)
            self.assertEqual(result.stdout.count("Пример 1: 0.504381"), 2)
            self.assertGreaterEqual(result.stdout.count("Ошибка:"), 3)
            self.assertTrue(graph.is_file())

    def test_prepare_and_doctor(self):
        """Проверить оба формата, ENV и диагностику без библиотек."""
        module = "part2_prepare.app.cli"
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            env = dict(os.environ, DATA_PATH=str(DATA / "csv"),
                       OUTPUT_DIR=temporary, LOG_LEVEL="INFO",
                       PYTHONIOENCODING="utf-8")
            result = run_module(module, ["prepare", "--ext", "csv"],
                                environment=env)
            self.assertEqual(result.returncode, 0, result.stderr)
            table = np.load(output / "prepared.npy")
            np.testing.assert_allclose(
                table, [[0, 0], [1/3, 1/3], [2/3, 2/3], [1, 1]]
            )
            image_path = output / "images.npy"
            result = run_module(module, [
                "prepare", "--path", str(DATA / "images"),
                "--ext", "png", "--output", str(image_path),
            ], environment=env)
            self.assertEqual(result.returncode, 0, result.stderr)
            images = np.load(image_path)
            self.assertEqual(images.shape, (24, 96, 96, 3))
            self.assertEqual(images.dtype, np.float32)
            self.assertTrue((images >= 0).all() and (images <= 1).all())
            result = run_module(module, ["doctor"], environment=env,
                                no_site=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("numpy (required): missing", result.stdout)

    def test_parallel_and_shutdown(self):
        """Сравнить массивы и убедиться в завершении потоков и процессов."""
        directory = DATA / "images"
        expected = np.concatenate([
            augment((index, read_array(path), 2, 42))[1]
            for index, path in enumerate(scan(directory, {"png"}))
        ])
        actual = np.concatenate(parallel(
            directory, {"png"}, 3, 2, 2, 42
        ))
        np.testing.assert_array_equal(actual, expected)
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            with self.assertRaises(ValueError):
                parallel(folder, {"png"}, 3, 2, 2, 42)
            (folder / "broken.png").write_bytes(b"not a PNG")
            with self.assertRaises(OSError):
                parallel(folder, {"png"}, 3, 2, 2, 42)
        self.assertFalse(multiprocessing.active_children())
        self.assertFalse(any(
            thread.name == "producer" or thread.name.startswith("reader-")
            for thread in threading.enumerate()
        ))

    def test_csv_schema_validation(self):
        """Отклонить переставленные и повторяющиеся заголовки CSV."""
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            (folder / "first.csv").write_text(
                "first,second\n1,2\n", encoding="utf-8"
            )
            second = folder / "second.csv"
            second.write_text("second,first\n3,4\n", encoding="utf-8")
            output = folder / "result.npy"
            result = run_module("part2_prepare.app.cli", [
                "prepare", "--path", str(folder), "--ext", "csv",
                "--output", str(output),
            ])
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Заголовки CSV не совпадают", result.stderr)
            self.assertFalse(output.exists())
            second.write_text("first,first\n3,4\n", encoding="utf-8")
            with self.assertRaises(MismatchedDataError):
                read_csv(second)

    def test_invalid_numeric_parameters(self):
        """Проверить собственные исключения для ввода и параметров."""
        with self.assertRaises(InvalidInputError):
            parse_number("bad", int)
        with self.assertRaises(InvalidInputError):
            parse_number("bad", float)
        dataset = DatasetManager(DATA / "mlp.csv", 0.25)
        model = NeuralNetwork(2, 8, "relu")
        for rate, epochs, batch in [
            (0.03, 1.5, 12), (0.03, 300, 1.5), (float("nan"), 300, 12),
        ]:
            with self.assertRaises(InvalidInputError):
                model.fit(dataset, rate, epochs, batch)
        with self.assertRaises(MismatchedDataError):
            model.predict([[1, 2], [3]])

    def test_performance_cli(self):
        """Проверить создание массива, отчёта JSON и коэффициента."""
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "augmented.npy"
            result = run_module("part3_parallel.app.performance", [
                "--path", str(DATA / "images"), "--ext", "png",
                "--output", str(output), "--readers", "3",
                "--processes", "2", "--copies", "2",
            ])
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(output.with_name(
                "performance_report.json"
            ).read_text(encoding="utf-8"))
            self.assertTrue(report["outputs_equal"])
            self.assertEqual(report["images"], 72)
            self.assertEqual(np.load(output).shape, (72, 96, 96, 3))
            self.assertAlmostEqual(
                report["speedup"], report["sequential_seconds"]
                / report["parallel_seconds"],
            )


if __name__ == "__main__":
    unittest.main()
