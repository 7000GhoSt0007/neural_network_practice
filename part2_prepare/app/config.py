"""Общие CLI-аргументы, значения окружения и валидация."""

import argparse
import os
from pathlib import Path


def add_options(parser):
    """Добавить в parser настройки источника, выхода и логирования."""
    parser.add_argument("--path", type=Path,
                        default=os.getenv("DATA_PATH", "data/input"))
    parser.add_argument("--ext", nargs="+", required=True,
                        help="Расширения через пробел или запятую")
    parser.add_argument("--output", type=Path, help="Файл результата .npy")
    parser.add_argument("--log-level", default=os.getenv("LOG_LEVEL", "INFO"))


def settings(args):
    """Вернуть множество расширений и путь результата из args и ENV."""
    extensions = {
        token.strip().lower().lstrip(".")
        for group in args.ext for token in group.split(",") if token.strip()
    }
    directory = Path(os.getenv("OUTPUT_DIR", "data/output"))
    output = args.output or directory / "prepared.npy"
    if output.suffix.lower() != ".npy":
        raise argparse.ArgumentTypeError("Выходной файл должен иметь .npy.")
    supported = {"png", "jpg", "jpeg", "bmp", "gif", "webp", "tiff", "tif"}
    if extensions != {"csv"} and (
        not extensions or not extensions <= supported
    ):
        raise argparse.ArgumentTypeError(
            "Укажите csv либо набор расширений изображений."
        )
    return extensions, output
