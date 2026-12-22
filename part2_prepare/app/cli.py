"""Команды prepare и doctor."""

import argparse
import importlib.util
import logging
import platform
import shutil
import subprocess
from pathlib import Path
from time import perf_counter

from part1_mlp.app.exceptions import PracticeError

from .config import add_options, settings
from .logging_config import configure


def doctor():
    """Вывести версию Python, пакеты, рабочую папку и диагностику NVIDIA."""
    print(f"Python: {platform.python_version()}")
    print(f"CWD: {Path.cwd()}")
    for module in ("numpy", "PIL", "matplotlib", "tensorflow", "torch"):
        installed = importlib.util.find_spec(module) is not None
        role = "optional" if module in {"tensorflow", "torch"} else "required"
        print(f"{module} ({role}): {'found' if installed else 'missing'}")
    executable = shutil.which("nvidia-smi")
    if executable is None:
        print("CUDA (nvidia-smi): утилита отсутствует, статус не определён.")
        return
    try:
        result = subprocess.run(
            [executable, "--query-gpu=name,driver_version",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10, check=True,
        )
        print(f"CUDA (nvidia-smi): {result.stdout.strip() or 'GPU не указан'}")
    except (OSError, subprocess.SubprocessError) as error:
        print(f"CUDA (nvidia-smi): проверка не удалась ({error}).")


def prepare(args):
    """Обработать данные по настройкам argparse.Namespace args.

    Печатает статистику и сохраняет массив; не возвращает значения.
    """
    from . import scanner

    extensions, output = settings(args)
    configure(args.log_level)
    start = perf_counter()
    files = scanner.scan(args.path, extensions)
    logging.debug("Найдено файлов: %d", len(files))
    if extensions == {"csv"}:
        arrays = scanner.read_tables(files)
    else:
        arrays = [scanner.read_array(path) for path in files]
    combined = scanner.combine(arrays, extensions == {"csv"})
    scanner.save_array(output, combined)
    sizes = ", ".join(str(shape) for shape in sorted({
        array.shape for array in arrays
    }))
    print(f"Files: {len(files)} | input shapes: {sizes}")
    print(f"Output shape: {combined.shape} | dtype: {combined.dtype}")
    print(f"Saved: {output} | elapsed: {perf_counter() - start:.4f} s")


def main():
    """Разобрать аргументы, выполнить команду, вернуть код завершения."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    add_options(commands.add_parser("prepare"))
    commands.add_parser("doctor")
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            prepare(args)
        else:
            doctor()
    except (
        argparse.ArgumentTypeError, OSError, ValueError, PracticeError,
        ArithmeticError, ImportError,
    ) as error:
        parser.exit(1, f"Ошибка: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
