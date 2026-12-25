# Tiny JEPA: learning rate and regularizer isolation

The experiment compares a random encoder with plain JEPA and three variants: variance only, covariance only, and both penalties. Each trained variant uses learning rates 0.0003, 0.001 and 0.003, with seeds 42, 43 and 44. Training uses the same tiny configuration, 1,024 examples and five epochs. This is a small scale study, not a reproduction of C-JEPA.

Run from the repository root:

```sh
PYTHONPATH=src OMP_NUM_THREADS=2 .venv/bin/python -m jepa_lite experiment --suite experiments/lr_term_isolation.yaml
```

The suite downloads CIFAR-10 if needed. Results are written to `runs/tiny-lr-term-isolation/aggregate.json` and `aggregate.csv`. The raw runs contain seed level results and failures. Completed runs are reused unless `--force` is supplied. The image rank diagnostic uses up to 4,096 validation images and records the actual count. The probe uses the same evaluation function for random and trained encoders.

To inspect paired interactions after the relevant runs finish:

```sh
.venv/bin/python scripts/analyze_lr_interaction.py runs/tiny-lr-term-isolation
```

For runs created before rank reporting was enabled, backfill with `PYTHONPATH=src OMP_NUM_THREADS=2 .venv/bin/python scripts/backfill_image_rank.py runs/tiny-lr-term-isolation`.

## What the comparison can establish

For each seed, compare the high LR gain over plain JEPA with the low LR gain over plain JEPA. Their difference is the interaction. Report individual seed differences alongside their mean and spread. A positive interaction supports a relative benefit at high LR; it does not by itself establish stable training or generalization. Check failed runs and the random baseline as well.

For centered features of shape N by D, the rows sum to zero, so matrix rank is at most min(N−1, D). With N=64 and D=128 the maximum is 63. With N=4096 the sample count no longer limits rank below 128. Effective rank is entropy based and is distinct from algebraic rank.

Mo and Tong's [C-JEPA (NeurIPS 2024)](https://papers.neurips.cc/paper_files/paper/2024/file/04a80267ad46fc730011f8760f265054-Paper-Conference.pdf) already integrates VICReg with I-JEPA. The proposed contribution here is the tiny scale term isolation and LR interaction study. The interaction is a hypothesis until the runs support it.
