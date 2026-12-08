# Split robustness: DCN V2 vs input dropout p=.1

Fixed before training: split seeds2027/2028; training seeds42/43/44; same model/optimizer/early stopping as main series.2×2×3=12new trainings, no parameter selection. Test evaluated only after all12trainings complete.

This is robustness under repartition of MovieLens-1M, not a new independent dataset or never-used test. New train/test partitions overlap previous training/evaluation examples. Do not describe the result as independent confirmation. Training-seed repeats share each split and do not provide6independent datasets.

Configurations: baseline Config(name=dcn_v2); dropout Config(name=element_0.1,dropout_kind=element,dropout_p=.1). Parallel full-rank DCN V2, embedding30,2cross layers,MLP128/64, Adam lr=.001,wd1e-5,batch128,max20,patience3,min_delta1e-5,clip10. Frequency regularization/gates/LayerNorm/cross dropout off. Exactly same DataLoader-equivalent GPU-resident minibatches as earlier validated code; CPUthreads1 on existing Jupyter A100.

Artifacts:
- frozen_protocol.json is written before first training; includes configs and source SHA256.
- data/prepared_<split>_full contains split indices/vocab/manifests on NFS; raw MovieLens is downloaded separately, not redistributable in this results archive.
- runs/split2027|split2028/<name>_seed42|43|44 contains config/history/checkpoint/validation/test data.
- all_per_seed.csv:60group rows (12models ×5groups).
- per_split_summary.csv:20rows, means/std of3training seeds within each split.
- overall_descriptive.csv:descriptive means over2split means; not an independence-based confidence interval.
- paired_per_seed.csv:6matched comparisons.
- paired_bootstrap_logloss.csv:user-cluster bootstrap within each split on loss averaged over3training seeds;10000replicates, nominal95% and Bonferroni adjustment for2splitwise comparisons. No pooled bootstrap assuming independent splits.

Remote root: /workspace-SR004.nfs3/averbukh/runs/dcn_v2_splitcheck_UZJLiq6Z
Existing host: averbukh-work-0, NVIDIA A100-SXM4-80GB. No new cluster job or extra GPU allocated.

## Результат и включение в прежний пакет

На обоих новых split dropout лучше по среднему test LogLoss. Для2027 парный user-bootstrap CI отрицателен, включая поправку на2сравнения. Для2028 CI включает0, поэтому уверенное преимущество именно на этом split не установлено.5из6отдельныхпар лучше поLogLoss, одна почти равна (split2028,seed43:dropout хуже на~.000002).

Это12новыхобучений: вместе с прежними55получается67, не считаяпилота/smoke. Новый архив — дополнение, прежний handoff-снимок не перезаписан. Для объединения CSV ключ должен включать split_seed,name,seed,group. У старых серий split_seed=2026. Не смешивайте новые split с прежним рейтингом16конфигураций без явного разделения поразбиению.

Откройте index.html для отчёта, executed.ipynb для оригинальных outputs, portable.ipynb для cached replay на CPU/GPU (новые обучения выключены). MovieLens скачивается отдельно, не включён в архив. Notebook запускайте изпапкирезультатов со свежим kernel.
