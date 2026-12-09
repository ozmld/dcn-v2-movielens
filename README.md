# DCN V2: распределение ранга и регуляризация эмбеддингов

Итоговая учебная версия проекта МФТИ × Сбер.
Авторы: Дмитрий Авербух и Иван Эйдлин.

В отчёте оставлены три направления из финальной презентации команды:

1. Ранги двух cross-слоёв при одинаковом числе параметров.
2. Разная внутренняя размерность экспертов DCN-Mix при близком бюджете.
3. Dropout координат и целых эмбеддингов, включая два дополнительных split.

Сравнение MLP, DCN V1, V2 и Mix выполнено с EMA 0.9999 во всех четырёх моделях.
В опытах с рангами cross-слоёв EMA выключена. Эксперименты с экспертами и
итоговая проверка dropout используют EMA 0.9999.

Полный поиск, включая остальные гипотезы и отрицательные результаты, сохранён
в [исследовательском архиве](https://github.com/ozmld/dcn-v2-research-archive).
Три направления выбраны после этого более широкого исследования.

## Материалы

- [Актуальный PDF](report/dcn_v2_report.pdf) и [редактируемый текст](report/REPORT.md).
- [Презентация для защиты, PDF](presentation/DCN_V2_moskovka.pdf) и [HTML](presentation/DCN_V2_moskovka.html) в дизайн-системе «Московка», также [PPTX для редактирования](presentation/DCN_V2_moskovka_editable.pptx).
- [Протокол](docs/PROTOCOL.md), [воспроизведение](docs/REPRODUCIBILITY.md), [проверки](docs/VALIDATION.md).
- `selection_manifest.json`: выбранные запуски, источники и общие контрольные модели.

В этой версии 48 уникальных моделей с финальной test-оценкой. Повторные ссылки
на контроли учитываются один раз. Предыдущий validation-подбор вероятностей
dropout сохранён как источник выбора настроек; его обучения находятся в полном архиве.

| Каталог | Содержание |
| --- | --- |
| results/replication_ema/ | Четыре архитектуры с EMA |
| results/layer_ranks/ | Ранги cross-слоёв без EMA |
| results/expert_ranks/ | Равномерные и неодинаковые эксперты с EMA |
| results/embedding_dropout/ | Поэлементный dropout и dropout по полям с EMA |
| results/dropout_splitcheck/ | Поэлементный dropout с EMA на разбиениях 2027/2028 |
| configs/ | Неизменные конфиги, history, manifest и метрики |
| notebooks/ | Разбор выбранных сохранённых результатов |

Сырые MovieLens, checkpoints и predictions в Git не включены. Источники полных
пакетов и SHA256 находятся в manifest и исследовательском архиве. Исходные
презентации и отчёт команды также сохранены в архиве.

## Установка и проверки без научного обучения

Рекомендуется Python 3.12. Исходные обучения: PyTorch 2.6.0+cu124/A100.
Локальные проверки: PyTorch 2.8/CPU.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
python scripts/verify_results.py --check-provenance
```

Для Jupyter установите requirements-notebooks.txt, для сборки отчёта
requirements-report.txt. По умолчанию runner только печатает настройки:

```bash
python scripts/run_config.py configs/unequal/split2026/hetero_8_8_24_24_seed42/config.json
```

Новое обучение требует явного флага и нового output-каталога:

```bash
python scripts/run_config.py configs/unequal/split2026/hetero_8_8_24_24_seed42/config.json \
  --train --output runs/reproduction
```

После фиксации конфигураций по validation можно явно вызвать --evaluate.
MovieLens скачивается с GroupLens при первом вычислительном запуске. Split seed
читается из manifest. Пути имеют вид output/split<seed>/<name>_seed<training_seed>;
существующие обучения не перезаписываются.

## Источники

- [DCN V2](https://arxiv.org/abs/2008.13535), Wang et al., WWW 2021.
- [DCN V1](https://arxiv.org/abs/1708.05123), Wang et al., 2017.
- [MovieLens-1M](https://grouplens.org/datasets/movielens/1m/), Harper & Konstan,
  [2015](https://doi.org/10.1145/2827872).
- [Требования курса](https://github.com/antklen/mipt_recsys_course/blob/main/Project.md).

Для данных действуют условия GroupLens. Отдельная открытая лицензия на код
авторами пока не выбрана.
