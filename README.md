# DCN V2 на MovieLens-1M

Курсовой проект по рекомендательным системам, МФТИ × Сбер.
Команда: Дмитрий Авербух и Иван Эйдлин.

Исследуем Deep & Cross Network V2 на бинарной задаче предсказания оценки:
сравниваем линейную модель, MLP, DCN V1/V2 и проверяем шесть гипотез развития.
Основа — [статья DCN V2](https://arxiv.org/abs/2008.13535).

## Результат

В сохранённой серии выполнено 55 обучений. Итоговое сравнение содержит
16 конфигураций на трёх training seeds: 48 уникальных моделей на одном split.
Повторно использованные контрольные модели не считаются новыми запусками.

Лучший наблюдавшийся вариант — DCN V2 с входным element dropout `p=0.1`:
средний test LogLoss **0.310673**, ROC-AUC **0.899992**.
Для исходной DCN V2: **0.312165** и **0.899091**.
Это результаты ограниченного протокола, а не точное повторение таблицы статьи.

- [Полная таблица](results/all_summary.csv) — средние и std по трём seeds.
- [Результаты каждого seed](results/all_per_seed.csv).
- [Ноутбук разбора результатов](notebooks/results_review.ipynb) — без обучения.
- [HTML-отчёт с гипотезами и графиками](report/hypotheses_and_results.html) — скачать и открыть в браузере.
- [Протокол и ограничения](docs/PROTOCOL.md).

H3–H6 поставлены после просмотра test предыдущей серии и имеют исследовательский
статус. Их результаты не являются независимой финальной проверкой всего процесса
выбора гипотез. Отрицательные результаты сохранены; std по seeds не заменяет
доверительный интервал.

## Что находится в репозитории

| Путь | Содержимое |
| --- | --- |
| [dcn_project.py](dcn_project.py) | Читаемая рабочая версия моделей, данных, обучения и оценки |
| [configs/](configs/) | Исходные конфиги и метаданные отдельных запусков |
| [results/](results/) | Сводки, результаты seeds и парные сравнения |
| [notebooks/](notebooks/) | Разбор результатов и исторические выполненные ноутбуки |
| [reproducibility/original/](reproducibility/original/) | Неизменные версии кода трёх серий |
| [scripts/](scripts/) | Запуск сохранённого конфига и проверки артефактов |
| [tests/](tests/) | Формулы, preprocessing, порядок batches и эквивалентность рефакторинга |

Исходные MovieLens, checkpoints и массивы predictions не включены в Git.
Полный пакет команды доступен [в рабочем чате](https://t.me/c/5690629976/5).
Отчёт PDF и презентация готовятся отдельно.

## Установка

Python 3.10–3.12; локальная проверка репозитория выполняется на Python 3.12/CPU.
Исходная среда обучений записана в [метаданных пакета](reproducibility/handoff/training_environment.json).
Для исторического CUDA-окружения сохранён отдельный
[список версий](reproducibility/requirements-training.txt).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
```

Для ноутбуков дополнительно:

```bash
python -m pip install -r requirements-notebooks.txt
jupyter lab
```

## Проверки без обучения

```bash
python -m unittest discover -s tests -v
python scripts/verify_results.py
python scripts/check_notebooks.py
ruff check .
ruff format --check dcn_project.py scripts tests
```

Тесты используют небольшие синтетические данные и не запускают научную серию.
Сверка сохранённых CSV/JSON не доказывает повторное обучение всех моделей.

## Воспроизведение

Сначала посмотреть конфиг, без скачивания данных и вычислений:

```bash
python scripts/run_config.py configs/main/dcn_v2_seed42/config.json
```

Новое обучение по неизменной версии соответствующей серии:

```bash
python scripts/run_config.py configs/main/dcn_v2_seed42/config.json \
  --implementation main --output runs/reproduction --train
```

Проверять test следует после фиксации конфигураций по validation:

```bash
python scripts/run_config.py configs/main/dcn_v2_seed42/config.json \
  --implementation main --output runs/reproduction --evaluate
```

MovieLens скачивается с GroupLens при первом явном запуске вычислений.
Существующие каталоги обучений не перезаписываются. Для следующих серий выбирайте
`--implementation h3` или `h456`. Подробности, ограничения переносимости и порядок
проверок — в [инструкции воспроизведения](docs/REPRODUCIBILITY.md).

## Источники

- Wang et al. [DCN V2](https://doi.org/10.1145/3442381.3450078), WWW 2021.
- Wang et al. [Deep & Cross Network](https://arxiv.org/abs/1708.05123), 2017.
- [MovieLens-1M](https://grouplens.org/datasets/movielens/1m/). Harper & Konstan,
  [The MovieLens Datasets: History and Context](https://doi.org/10.1145/2827872), 2015.
- [Требования курсового проекта](https://github.com/antklen/mipt_recsys_course/blob/main/Project.md).

Для данных действуют условия GroupLens. Отдельная открытая лицензия на код
командой пока не выбрана.
