# H4–H6: DCN V2 exploratory extensions

Same MovieLens split, architecture and optimizer as baseline; each modification tested independently, frequency penalty off. Existing test has been inspected in earlier rounds: results are exploratory, not independent confirmation.

## Fixed hypotheses and controls

- H4: global LayerNorm of concatenated embeddings improves generalization. Compare normalization only before cross branch vs before both branches; retain both for all3 seeds. Adds360 parameters.
- H5: input-dependent scalar gates per cross layer improve over learned constant gates. Update: h_next=h+2*sigmoid(g(x0))*delta. Both gate types initialize at1, exactly matching baseline predictions. Constant gates add2 parameters, adaptive gates362. Both retained for all3 seeds.
- H6: dropout applied only to multiplicative cross update is better than input element dropout. Identity skip remains unchanged; compare p=.05/.1 on validation seed42 and retain best. Reuse earlier input dropout .1 control on all3 seeds.

6 screening runs on seed42; 5 retained variants x2 additional seeds=16 new runs. Baseline DCN V2 and input dropout controls reused from original series (three seeds each). Test evaluated after freeze/repeats. No stacking of improvements or extra tuning after viewing test.

Code checks: gates initialize to exact baseline outputs; LayerNorm backward works; cross dropout disabled at inference exactly matches baseline and changes train outputs. GPU-resident minibatches retain original DataLoader shuffle/RNG schedule (validated in H3). One CPU thread, existing Jupyter A100; no additional allocation.

Primary endpoint LogLoss; ROC-AUC secondary. Pairwise user-cluster bootstrap uses seed-averaged per-example loss, fixed split,10000 replicates. Report nominal95% and Bonferroni intervals across8 predefined comparisons. These do not resolve repeated-test-selection bias or establish generalization across datasets.

Remote run: /workspace-SR004.nfs3/averbukh/runs/dcn_v2_h456_cKp7lThD

Source: https://arxiv.org/abs/2008.13535 — original DCN V2. These mechanisms are our project experiments, not claims of novel methods; original paper already includes other gated mixture-of-expert designs. Here gates scale full cross residuals, not MoE.
