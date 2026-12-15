# Основы нейронных сетей — практическая работа

Рекомендуемая версия Python — 3.10 или новее. Из корня проекта:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m part1_mlp.app.main
```

[Перцептрон](part1_mlp/README.md) · [Препроцессинг](part2_prepare/README.md) ·
[Параллельная обработка](part3_parallel/README.md).

## Сдача

Архив включает каталог .git с тремя коммитами. Историю можно проверить
командой `git log --oneline` из корня проекта после распаковки.

Для передачи через GitHub создайте пустой репозиторий в своём аккаунте.
Затем выполните из корня распакованного проекта:

```bash
git remote add origin <URL-репозитория>
git push -u origin main
```

Вставьте URL в начало Word-отчёта и заполните титульный лист.
Результаты демонстрационных запусков находятся в `data/output`,
изображения и выдержки вывода — в `logs/evidence`.
