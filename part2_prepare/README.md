# Часть 2. Препроцессинг

Из корня проекта:

```bash
python -m part2_prepare.app.cli prepare --path data/input/images --ext png --output data/output/images.npy
python -m part2_prepare.app.cli prepare --path data/input/csv --ext .csv --output data/output/table.npy
python -m part2_prepare.app.cli doctor
```

CLI переопределяет переменные DATA_PATH, OUTPUT_DIR и LOG_LEVEL. В
.env.example перечислены переменные для экспорта в оболочке. Изображения
одного размера объединяются в [N, H, W, 3]. CSV с одинаковыми числовыми
колонками в одинаковом порядке объединяются по строкам. Для обучения
с разбиением вычисляйте параметры нормализации только по train.
`nvidia-smi` сообщает о доступности драйвера и GPU для утилиты. Готовность
CUDA в конкретном фреймворке проверяется средствами этого фреймворка.
