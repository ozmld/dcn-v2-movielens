# Воспроизведение

Рабочий dcn_project.py поддерживает выбранные архитектуры, low-rank cross,
неодинаковых экспертов, dropout и EMA. Неизменные исходники соответствующих
серий находятся в reproducibility/original/.

## Просмотр и явный запуск

```bash
python scripts/run_config.py configs/baselines_ema/split2026/mlp_ema_seed42/config.json
python scripts/run_config.py configs/splitcheck_ema/split2027/element_0.1_ema_seed42/config.json
```

Без --train или --evaluate данные не скачиваются и обучение не запускается.
Split seed берётся из соседнего data_manifest.json; конфликтующий --split-seed
отклоняется. Output: <output>/split<seed>/<name>_seed<training_seed>.

```bash
python scripts/run_config.py configs/baselines_ema/split2026/mlp_ema_seed42/config.json \
  --train --device cpu --output runs/reproduction
python scripts/run_config.py configs/baselines_ema/split2026/mlp_ema_seed42/config.json \
  --evaluate --device cpu --output runs/reproduction
```

Сверьте SHA256 исходного MovieLens, признаки и split с manifest. Smoke/max_rows
не соответствуют отчётной оценке. Run-каталог не перезаписывается; для повторной
попытки нужен новый output. Один seed не повторяет всю сводку. Финальные модели
имеют seeds 42/43/44. Выбор вероятности dropout по validation в прежней серии
сохранён отдельно от новой test-оценки с EMA.

По умолчанию используется читаемая реализация cleaned. Для исторического кода
есть main, mixema, unequal, baselines_ema, dropout_ema и splitcheck_ema.
Выбирайте исходник той же серии.

## Оценка и окружение

Для test нужны checkpoint, config и manifest целевого run. Рабочая версия
проверяет manifest перед cache return. Существующий test_metrics.json означает
чтение кэша, а не свежий inference. Для нового пересчёта используйте каталог
с нужными весами без test-кэша; исходные результаты не меняйте.

Рекомендуется Python 3.12. Исходная среда PyTorch 2.6.0+cu124/A100, локальная
проверка PyTorch 2.8/CPU. Seed не гарантирует побитового совпадения между backend.
Фактические проверки и допуски приведены в [VALIDATION.md](VALIDATION.md).

Крупные пакеты с весами и predictions доступны по источникам selection_manifest.json
и в [полном архиве](https://github.com/ozmld/dcn-v2-research-archive). Для нового
обучения достаточно кода, конфига и данных GroupLens.
