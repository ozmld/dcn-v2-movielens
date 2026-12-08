# DCN V2 на MovieLens-1M

Курсовой проект по рекомендательным системам, МФТИ × Сбер.
Команда: Дмитрий Авербух и Иван Эйдлин.

Исследуем Deep & Cross Network V2 на бинарной задаче предсказания оценки:
сравниваем линейную модель, MLP, DCN V1/V2 и проверяем шесть гипотез развития.
Основа — [статья DCN V2](https://arxiv.org/abs/2008.13535).

## Результат

В проекте выполнено 67 обучений: 55 в основной серии и 12 в проверке устойчивости.
Исходное сравнение содержит 16 конфигураций на трёх training seeds:
48 уникальных моделей на split 2026. Дополнение содержит ещё 12 финальных моделей
на split 2027/2028, всего 60 финальных моделей.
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
- [Независимый аудит по критериям курса](docs/AUDIT.md).
- [Обзор статьи и похожих работ](docs/PAPER_REVIEW.md).
- [Дополнительная проверка разбиений](report/split_robustness.html).

На split 2027 и 2028 входной dropout сохранил меньшее среднее LogLoss.
Парный интервал для 2027 исключает ноль, для 2028 включает. Это проверка
устойчивости на том же MovieLens, без утверждения независимого внешнего подтверждения.
Новые split не смешиваются с исходным рейтингом 16 конфигураций.

H3–H6 поставлены после просмотра test предыдущей серии и имеют исследовательский
статус. Их результаты не являются независимой финальной проверкой всего процесса
выбора гипотез. Отрицательные результаты сохранены; std по seeds не заменяет
доверительный интервал.

## Что находится в репозитории

| Путь | Содержимое |
| --- | --- |
| [dcn_project.py](dcn_project.py) | Читаемая рабочая версия моделей, данных, обучения и оценки |
| [configs/](configs/) | Исходные конфиги и метаданные 55 + 12 запусков |
| [results/](results/) | Сводки, результаты seeds и парные сравнения |
| [notebooks/](notebooks/) | Разбор результатов и исторические выполненные ноутбуки |
| [reproducibility/original/](reproducibility/original/) | Неизменные версии кода трёх серий |
| [scripts/](scripts/) | Запуск сохранённого конфига и проверки артефактов |
| [tests/](tests/) | Формулы, preprocessing, порядок batches и эквивалентность рефакторинга |

Исходные MovieLens, checkpoints и массивы predictions не включены в Git.
Полный пакет команды доступен [в рабочем чате](https://t.me/c/5690629976/5).
Дополнение и черновики также приложены к
[приватному release](https://github.com/ozmld/dcn-v2-movielens/releases/tag/audit-2026-12-08).
Планы и черновики отчёта/презентации находятся в [report/](report/).
Перед сдачей авторы проверяют черновики и репетируют выступление.

- [Черновик PDF](report/dcn_v2_report_draft.pdf), [план отчёта](report/REPORT_PLAN.md).
- [Полный текст слайдов и тайминги](report/PRESENTATION_PLAN.md).
- Редактируемая презентация сохранена в Spaces; её данные находятся в
  [presentation_reference.json](report/presentation_reference.json). PPTX можно
  экспортировать из viewer.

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
python scripts/verify_splitcheck.py --check-provenance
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
Существующие каталоги обучений не перезаписываются. Split seed читается из
manifest и отражается в output-пути. Для следующих серий выбирайте
`--implementation h3`, `h456` или `splitcheck`. Подробности, ограничения переносимости и порядок
проверок — в [инструкции воспроизведения](docs/REPRODUCIBILITY.md).

## Источники

- Wang et al. [DCN V2](https://doi.org/10.1145/3442381.3450078), WWW 2021.
- Wang et al. [Deep & Cross Network](https://arxiv.org/abs/1708.05123), 2017.
- [MovieLens-1M](https://grouplens.org/datasets/movielens/1m/). Harper & Konstan,
  [The MovieLens Datasets: History and Context](https://doi.org/10.1145/2827872), 2015.
- [Требования курсового проекта](https://github.com/antklen/mipt_recsys_course/blob/main/Project.md).

Для данных действуют условия GroupLens. Отдельная открытая лицензия на код
командой пока не выбрана.
