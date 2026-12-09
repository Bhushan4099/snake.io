Extended evaluation: final models, 5 seeds x 1000 games per seed (env seeds 2000000..2000999, identical for every policy, disjoint from the headline evaluation games).

| Policy | Mean of seed means | Std across seeds | Pooled mean [95% bootstrap CI] | Median | Max | Mean steps | Deaths: body / wall / starved |
|---|---|---|---|---|---|---|---|
| Random | 0.16 | 0.02 | 0.16 [0.15, 0.18] | 0.0 | 3 | 28 | 36 / 4949 / 15 |
| DQN | 20.07 | 2.38 | 20.07 [19.86, 20.27] | 20.0 | 45 | 193 | 4521 / 477 / 2 |
| Double DQN | 21.55 | 0.54 | 21.55 [21.34, 21.76] | 21.0 | 49 | 210 | 4469 / 531 / 0 |
| PPO | 9.41 | 2.31 | 9.41 [9.26, 9.56] | 9.0 | 35 | 217 | 2594 / 966 / 1440 |

Pairwise comparisons (Holm-corrected over the pairs; two-sided):

| A vs B | Diff of seed means (A-B) | Exact permutation p (seeds) | Holm | Mann-Whitney p (games) | Holm | A12 = P(A > B) |
|---|---|---|---|---|---|---|
| Random vs DQN | -19.90 | 0.008 | 0.048 | < 0.001 | < 0.001 | 0.000 |
| Random vs Double DQN | -21.39 | 0.008 | 0.048 | < 0.001 | < 0.001 | 0.000 |
| Random vs PPO | -9.25 | 0.008 | 0.048 | < 0.001 | < 0.001 | 0.021 |
| DQN vs Double DQN | -1.49 | 0.135 | 0.135 | < 0.001 | < 0.001 | 0.444 |
| DQN vs PPO | +10.66 | 0.008 | 0.048 | < 0.001 | < 0.001 | 0.875 |
| Double DQN vs PPO | +12.14 | 0.008 | 0.048 | < 0.001 | < 0.001 | 0.904 |

_With 5 seeds per policy, the smallest possible exact permutation p is 0.0079. The game-level test treats games from one trained model as independent, so its p-values are optimistic._
