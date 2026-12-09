# High-order crosses × R-Drop

Исследование завершено: 4 архитектуры × λ∈{0,1} × свежие сиды 47–50 =
32 обучения. В этой проверке лучшей осталась full2 + R-Drop;
self4 + R-Drop хуже на всех четырёх сидах.
[Результаты и независимый пересчёт](results/2026-12-10-matched/RESULTS.md).
`protocol.json` и его SHA-256 фиксируются до GPU запуска; старое ядро и R-Drop
не меняются. Тот же immutable MovieLens split2026 cache используется только
для чтения. Автоматического выбора «лучшего test» и поиска λ нет.

| Case | Cross recurrence | Layers / ranks | Верхняя степень cross branch |
|---|---|---|---:|
| `full2` | x + x0·(Wx+b) | 2 full | 3 |
| `factor2` | x + x0·(Wx+b) | 2 / [90,90] | 3 |
| `anchor4` | x + x0·(Wx+b) | 4 / [44,45,45,45] | 5 |
| `self4` | x + x·(Wx+b) | 4 / [44,45,45,45] | 16 |

У всех491149параметров при D=180; разница основного матричного weight budget
менее0.6%. Это не гарантия одинаковой фактической latency: время и память
измеряются. Степень относится только к cross branch над embedding coordinates;
весь предиктор с MLP и sigmoid не является полиномом. Смена глубины меняет
ранги, поэтому результаты не устанавливают чистый причинный эффект глубины.
`anchor4` и `self4` имеют одинаковую глубину и ранги, различаясь recurrence.

Оба режима всегда используют два независимых dropout views. Objective:
`0.5*(BCE(a,y)+BCE(b,y)) + λ*0.5*(KL(Bern(p)||Bern(q))+KL(Bern(q)||Bern(p)))`.
Каждый компонент усредняется по объектам; градиенты проходят через обе views.
`lambda0` — контроль двух проходов; `lambda1` — R-Drop. Общие embedding dropout
0.1, EMA0.9999, Adam lr0.001/weight_decay1e-5, batch128, clip10, FP32 без AMP/TF32.
Все модели обучаются ровно20эпох без early stopping. Выбирается EMA checkpoint
по validation BCE с min_delta1e-5; inference — один проход без dropout/KL.

Два заранее заданных контраста, отрицательное значение поддерживает гипотезу:

1. **P:** `self4.lambda1 − full2.lambda1` — качество против текущего incumbent.
2. **I:** `(self4.lambda1−self4.lambda0)−(anchor4.lambda1−anchor4.lambda0)` —
   дополнительный эффект R-Drop при self recurrence на той же глубине/рангах.

Остальные клетки, AUC и разброс validation между seeds — описательные.
Интервалы строятся из среднего per-example BCE четырёх seeds: 10000 парных
user-cluster bootstrap повторов, сумма потерь выбранных кластеров / число их
строк (microaverage). Сохраняются95% описательные и97.5% Bonferroni интервалы
для двух контрастов, familywiseα0.05. Это условная test-user неопределённость
для четырёх обученных seeds, не интервал вариативности повторного обучения.

## Запуск

```bash
REPO=/absolute/path/to/dcn-v2
CACHE=/absolute/path/to/immutable_rdrop_cache_split2026
RUNS=/absolute/path/to/new_high_order_runs
PYTHON=python3
NODE_RANK=0 # На втором узле1.

# Только read-only preview; по умолчанию2узла×4локальныхGPU.
"$PYTHON" "$REPO/experiments/high_order/launch.py" \
  --node-count 2 --node-rank "$NODE_RANK" --data-root "$CACHE" --output-root "$RUNS"

# Явно запустить обучения на обоих выделенных узлах.
"$PYTHON" "$REPO/experiments/high_order/launch.py" \
  --node-count 2 --node-rank "$NODE_RANK" --data-root "$CACHE" --output-root "$RUNS" --train

# После глобального барьера обоих узлов — только rank0:
"$PYTHON" "$REPO/experiments/high_order/analyze.py" authorize --output-root "$RUNS"

# После появления evaluation_manifest.json — на обоих узлах:
"$PYTHON" "$REPO/experiments/high_order/launch.py" \
  --node-count 2 --node-rank "$NODE_RANK" --data-root "$CACHE" --output-root "$RUNS" --evaluate --train

# После общего завершения32test — только rank0:
"$PYTHON" "$REPO/experiments/high_order/analyze.py" final \
  --output-root "$RUNS" --output "$RUNS/final_analysis.json"
```

Это независимые процессы, не DDP: один entrypoint/узел и один видимый GPU/worker.
Каждая из четырёх волн содержит все8архитектура×λ клеток одного seed, по4на узел.
Global slot=`index%8`, owner=`slot//4`, local GPU=`slot%4`; `--node-count1`
поддерживает один узел с8GPU. При отсутствии CUDA_VISIBLE_DEVICES локальные
ID —0..3(или0..7на одном узле); заданный список строго сохраняется, `--gpus`
должен оставаться в его пределах. CPU/BLAS ограничены `--cpu-threads2`.

Координатор обязан обеспечить общие NFS пути, барьеры и остановку обоих узлов
при ошибке одного. Launcher завершает только свои процессы при ненулевом коде.
Логи и manifests раздельны по rank; частичные outputs никогда не перезаписываются.
`--resume` пропускает только полные SHA-verified outputs с прежними исходниками.

`authorize` проверяет все32обучения,20эпох, конфигурации, checkpoints и отсутствие
test-артефактов, затем эксклюзивно создаёт `evaluation_manifest.json`. Любой test
требует этого manifest и повторной проверки32обучений. Анализ сверяет пары
row/user/movie IDs, FP32 clipping со sklearn, BCE/AUC, hashes и хронологию.

MovieLens и исторический test уже просматривались; это не новая внешняя
валидация. Random row split допускает одних пользователей в train/test.
Положительный эффект ни одного контраста не предполагается заранее.
