# Core learning rate comparison

In this tiny CIFAR-10 experiment, the benefit of the combined variance and covariance penalties was larger at LR 0.003 than at LR 0.0003 in all three paired seeds. The mean interaction was **+1.08 percentage points** (sample SD 0.33 pp). This is an empirical finding for this recipe and budget; it does not establish that high LR requires regularization or that the effect generalizes.

| Seed | Gain at 0.0003 | Gain at 0.003 | Difference |
| --- | ---: | ---: | ---: |
| 42 | 0.44 pp | 1.47 pp | 1.03 pp |
| 43 | 0.64 pp | 2.07 pp | 1.43 pp |
| 44 | 0.63 pp | 1.41 pp | 0.78 pp |

Each gain is the linear test accuracy with both penalties minus the plain model's accuracy at the same LR and seed. Subtracting the low LR gain from the high LR gain gives the interaction. The three differences average 1.08 pp. This paired comparison is the evidence for the claim. Three seeds provide limited evidence about variation across other runs.

The high LR plain model reached 25.62%, 26.26% and 27.03%; the random baseline reached 25.73%, 26.63% and 26.78%. High LR plain training therefore was usable in these runs. The evidence supports a larger relative gain with regularization at high LR, rather than a requirement for regularization to make training possible.

Image effective ranks were computed on 4,096 validation images per run. At high LR the plain ranks were 10.71, 9.98 and 11.57; combined penalty ranks were 15.91, 16.70 and 16.65. Higher rank alone does not demonstrate better representations.

Exact recorded values are in [lr_core_results.json](lr_core_results.json). See [the experiment protocol](lr_term_isolation.md) for reproduction and the remaining term isolation comparisons. This observation is a candidate contribution; establishing novelty requires comparison with prior literature beyond the C-JEPA citation.
