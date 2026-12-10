# MovieLens-32M: temporal high-order crosses × R-Drop

Фактические [результаты 18 обучений на 8 H100](results/2026-12-10-temporal/RESULTS.md):
self4 с R-Drop немного обошёл full2 с R-Drop на общем временном test, с
выигрышем на двух из трёх сидов. Ожидаемая дополнительная польза R-Drop
для self4 не подтвердилась; взаимодействие получилось противоположного знака.

Это отдельный внешний эксперимент на официальном стабильном MovieLens-32M.
Исходный архив и четыре CSV сверены с официальными checksums. Кэш
`ml32m_clean_polarity_global_chrono_v1` несовместим с прежним ML1M loader;
старое ядро и пакеты экспериментов не изменяются.

После фильтрации rating≥4 → 1, rating≤2 → 0, удаления 2.5/3/3.5 остаётся
19 969 723 взаимодействия. Глобальное хронологическое разбиение 80/10/10:
15 975 778 train, 1 996 972 validation, 1 996 973 test. Все строки с граничным
timestamp идут в следующий split; одинаковые timestamps не разделяются.
Train заканчивается перед 2018-08-25T12:14:28Z, test начинается
2020-10-10T20:31:22Z. Словари и частоты обучаются только на train.

Четыре поля: user ID, movie ID, комбинация genres, release year. Демографических
полей нет. Metadata — снимок 2023 года, исторических версий названий/жанров нет.

**В test 88.27% строк относятся к новым для train пользователям**:
1 762 704 из 1 996 973; оба ID известны train только у 161 278 строк.
Это перенос на другой размер, время, признаки и cold-start mix. Сравнение
с ML1M не изолирует эффект масштабирования. Оба выпуска принадлежат MovieLens;
это не новый рекламный домен и не гарантированно непересекающиеся корпуса.

## Фиксированный план

| Case | Cross recurrence | Layers / ranks | Степень cross branch ≤ |
|---|---|---|---:|
| `full2` | x + x0·(Wx+b) | 2 full | 3 |
| `anchor4` | x + x0·(Wx+b) | 4 / [29,30,30,30] | 5 |
| `self4` | x + x·(Wx+b) | 4 / [29,30,30,30] | 16 |

Все модели имеют ровно 6 437 719 параметров при D=120: embedding 30,
MLP [128,64]. Сохраняются время обучения и пиковая выделенная VRAM;
одинаковое число параметров не гарантирует одинаковое время. Степень относится только к cross
branch над embedding coordinates. Полный MLP+sigmoid не является полиномом;
смена глубины вместе с рангами не устанавливает чистую причинность глубины.

3 архитектуры × `lambda0`/`lambda1` × свежие seeds 51–53 = **18 обучений**.
Оба режима всегда используют два dropout views. Objective:
`mean_two_view_BCE + λ*mean_symmetric_Bernoulli_KL`, где symmetric KL —
половина суммы двух направлений; градиенты проходят через обе views.
`lambda0` контролирует два прохода, `lambda1` добавляет R-Drop.

Embedding dropout 0.1, Adam lr 0.001, weight_decay 1e-5, batch 2048,
gradient clip 10, FP32 без AMP/TF32. EMA равен `0.9999**16`: поправка
на batch, в 16 раз больший прежнего 128. Ровно 10 эпох без early stopping;
EMA checkpoint выбирается только по validation BCE, min_delta 1e-5.
Inference — один проход без dropout/KL. Решения не перенастраиваются по
результатам текущего ML1M test или нового temporal test.

Два заранее заданных контраста, отрицательное значение поддерживает гипотезу:

1. **P:** `self4.lambda1 − full2.lambda1`.
2. **I:** `(self4.lambda1−self4.lambda0)−(anchor4.lambda1−anchor4.lambda0)`.

Primary population — **все строки test**. Девять заранее фиксированных
описательных срезов: all, user warm/cold, movie warm/cold, both warm/cold,
warm-user/cold-movie, cold-user/warm-movie. Срезы не выбираются по результатам;
для пустого среза n=0 и BCE/AUC=null.

BCE каждого объекта сначала усредняется по трём seeds. Далее 10 000 парных
bootstrap повторов выбирают **исходных пользователей `raw_user_id`**
с возвращением, сохраняют все их строки и делят сумму разностей потерь на
число выбранных строк (microaverage). Encoded OOV ID 0 запрещён как bootstrap
кластер: он объединяет множество разных новых пользователей. Seed bootstrap
20261211; 95% интервалы описательные, 97.5% на каждый из двух контрастов —
Bonferroni, familywise α=0.05. Это условная test-user неопределённость для
трёх обученных seeds, не интервал вариативности повторного обучения.

## Запуск

```bash
REPO=/absolute/path/to/dcn-v2
CACHE=/absolute/path/to/ml32m/cache_v1
RUNS=/absolute/path/to/new_large_temporal_runs
PYTHON=python3
NODE_RANK=0 # На втором узле1.

# Только read-only preview; два узла по четыре видимых GPU.
"$PYTHON" "$REPO/experiments/large_temporal/launch.py" --phase train \
  --node-count 2 --node-rank "$NODE_RANK" --data-root "$CACHE" --output-root "$RUNS"

# Явно запустить обучения на обоих выделенных узлах.
"$PYTHON" "$REPO/experiments/large_temporal/launch.py" --phase train \
  --node-count 2 --node-rank "$NODE_RANK" --data-root "$CACHE" --output-root "$RUNS" --train

# После глобального барьера всех18 обучений — только rank0:
"$PYTHON" "$REPO/experiments/large_temporal/analyze.py" authorize \
  --data-root "$CACHE" --output-root "$RUNS"

# После authorization barrier — на обоих узлах:
"$PYTHON" "$REPO/experiments/large_temporal/launch.py" --phase evaluate \
  --node-count 2 --node-rank "$NODE_RANK" --data-root "$CACHE" --output-root "$RUNS" --train

# После общего завершения18 test — только rank0:
"$PYTHON" "$REPO/experiments/large_temporal/analyze.py" final \
  --data-root "$CACHE" --output-root "$RUNS" --output "$RUNS/final_analysis.json"
```

18 jobs распределяются на волны 8+8+2 и на узлы 9+9. Последняя пара занимает
слоты 0 и 4: global indices 0..15,16,20, slot=index%8, owner=slot//4.
Каждый процесс видит один GPU; DDP нет. CUDA_VISIBLE_DEVICES сохраняется,
`--gpus` обязан оставаться в его пределах; без переменной локальные ID 0..3.
CPU/BLAS ограничены `--cpu-threads 2`. Один узел с восемью GPU поддерживается
через `--node-count 1`.

Координатор обеспечивает общие пути, барьеры и остановку обоих узлов при
ошибке. Launcher завершает свои процессы при ненулевом коде. Outputs, логи
и manifests не перезаписываются. `--resume` пропускает только полные
SHA-verified результаты при неизменных исходниках.

`authorize` разрешает test только после проверки всех 18 обучений, их десяти
эпох, конфигураций, источников и checkpoints, при отсутствии test-артефактов.
Разрешение включает hashes кэша и всех моделей. Final требует все 18 test,
проверяет хронологию, hashes, FP32 clipping и метрики, а также сравнивает
каждые row_index/source_row/raw user/movie IDs, labels, timestamp и cold flags
с самим замороженным кэшем. Можно указать локально перенесённый `--data-root`:
его SHA обязаны совпасть. При сбое любой клетки интервалы по оставшемуся
подмножеству не вычисляются. Положительный результат не предполагается.
