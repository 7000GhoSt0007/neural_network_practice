"""Сравнение последовательного и параллельного конвейеров."""

import argparse
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np

from part1_mlp.app.exceptions import PracticeError
from part2_prepare.app import scanner
from part2_prepare.app.config import add_options, settings
from part2_prepare.app.logging_config import configure

from .augment import augment
from .producer_consumer import parallel


def main():
    """Запустить обе версии, проверить совпадение и сохранить NPY и JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser)
    parser.add_argument("--readers", type=int, default=3)
    parser.add_argument("--processes", type=int, default=2)
    parser.add_argument("--copies", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if min(args.readers, args.processes, args.copies) < 1 or args.seed < 0:
        parser.error("readers, processes, copies ≥ 1 и seed ≥ 0.")
    try:
        extensions, output = settings(args)
        if extensions == {"csv"}:
            raise ValueError("Для аугментации нужны изображения.")
        default_report = output.with_name("performance_report.json")
        report_path = args.report or default_report
        if report_path.resolve() == output.resolve():
            raise ValueError("Выберите отдельные пути для NPY и отчёта.")
        configure(args.log_level)
        start = perf_counter()
        paths = scanner.scan(args.path, extensions)
        baseline = np.concatenate([
            augment((index, scanner.read_array(path), args.copies,
                     args.seed))[1]
            for index, path in enumerate(paths)
        ])
        sequential_seconds = perf_counter() - start
        start = perf_counter()
        combined = np.concatenate(parallel(
            args.path, extensions, args.readers, args.processes,
            args.copies, args.seed,
        ))
        parallel_seconds = perf_counter() - start
        if not np.array_equal(baseline, combined):
            raise RuntimeError("Результаты двух версий различаются.")
        statistics = {
            "files": len(paths), "images": len(combined),
            "shape": list(combined.shape), "readers": args.readers,
            "processes": args.processes, "copies": args.copies,
            "seed": args.seed, "sequential_seconds": sequential_seconds,
            "parallel_seconds": parallel_seconds,
            "speedup": sequential_seconds / parallel_seconds,
            "outputs_equal": True,
        }
        scanner.save_array(output, combined)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(statistics, indent=2) + "\n", encoding="utf-8"
        )
        print(f"Sequential: {sequential_seconds:.4f} s")
        print(f"Parallel:   {parallel_seconds:.4f} s")
        print(f"Speedup: {statistics['speedup']:.3f}x | outputs equal: True")
        print(f"Saved: {output} and {report_path}")
    except (
        argparse.ArgumentTypeError, OSError, ValueError, RuntimeError,
        PracticeError,
    ) as error:
        logging.error("%s", error)
        return 1
    except KeyboardInterrupt:
        logging.error("Выполнение прервано.")
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
