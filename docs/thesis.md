# Planning with a learned policy and search

[Back to the overview](../README.md) · [Source code](../post_training) · [Experiment archive](https://github.com/Bershco/numeric-asnets-thesis-artifacts/tree/main/thesis_reproducibility_bundle/current_20261004)

## Results by domain

How much can the planner gain by spending extra time thinking after training? Each row compares two ways of using the **same trained network**. One follows the policy directly. The other uses that policy and its value estimates to guide fixed-expansion search.

The entries are mean solved counts over ten paired training seeds, using Stage 2 checkpoints with the value head enabled. The search budget was six hours per problem.

| Domain | Test problems | Policy alone | With search | Difference |
| --- | ---: | ---: | ---: | ---: |
| Drone | 20 | 5.0 | 11.6 | +6.6 |
| FO Counters | 20 | 3.1 | 5.4 | +2.3 |
| Rover | 20 | 3.9 | 4.5 | +0.6 |
| Block Grouping | 20 | 12.8 | 12.6 | −0.2 |
| MPrime | 20 | 16.7 | 16.0 | −0.7 |
| Counters | 59 | 33.5 | 32.0 | −1.5 |

For each column, divide the solved count by the number of test problems in that domain, then average the six fractions. This gives **44.0%** for policy alone and **50.8%** for search, with each domain contributing equally.

Drone and FO Counters showed statistically significant gains at Stage 2. The thesis uses paired sign-flip tests with a Holm correction across the twelve domain and stage comparisons for value-enabled search (RQ4.2). The adjusted p-values were 0.0234 for Drone and 0.0391 for FO Counters.

## Inside the network

A numeric planning state can include facts such as which locations the drone has visited and quantities such as position and battery charge. In [this Drone problem](../problems/numeric/drone/instances/problem_10_10_3.pddl), those variables determine what the drone can do next.

The [original Numeric ASNet](https://github.com/ryanxwang/numeric-asnets) shares weights across instances of the same action or state schema. That lets it handle problems with different numbers of objects. The policy head masks unavailable actions and gives each remaining action a probability.

The new value head reads the last state layer. It averages features within each schema, combines the summaries and maps them to a single value. A problem with more locations can still use the same value head.

![Thesis architecture figure showing the shared layers, the masked policy output and the scalar value head built from pooled state features.](figures/numeric-asnet-value-head.png)

## Following one search

1. The [search tree](../post_training/monte_carlo_tree_search.py) uses action probabilities and the outcomes of earlier simulations to pick a branch.
2. The [network and search integration](../post_training/training_mcts.py) expands a possible next state and estimates its value. Search carries that estimate back along the path and updates the visit counts.
3. After several simulations, the planner chooses an action. It can reuse the relevant subtree at the next step. During training, the search also supplies action distributions and value targets.

[Network implementation](../asnets/asnets/models.py) · [Expansion strategies](mcts_inference_search_design.md) · [Parallel exploration](../asnets/asnets/parllel_explore_spawn_grads.py) · [Training process](../asnets/asnets/spawn_train_worker.py)

## Run an evaluation

For a local statistics replay, the [October 2026 release](https://github.com/Bershco/numeric-asnets-thesis-artifacts/tree/main/thesis_reproducibility_bundle/current_20261004) requires only Python 3.10+ and the standard library.

```bash
git clone https://github.com/Bershco/numeric-asnets-thesis-artifacts.git
cd numeric-asnets-thesis-artifacts
python thesis_reproducibility_bundle/current_20261004/recompute_statistics.py
```

This replays the archived 52 comparisons, with a single global Holm correction, and verifies 240 seed records and 6,360 problem identities. The archive predates the Stage 2 thesis table above and uses a different analysis scope.

For a planner run, use the [installation guide](../asnets/README.md) and [checkpoint evaluation instructions](https://github.com/Bershco/numeric-asnets-thesis-artifacts/blob/main/thesis_reproducibility_bundle/current_20261004/README.md). Begin with a dry run and check the domain, checkpoint hash and seed. Compare policy and search on the same checkpoint. The release includes selected networks and records the provenance of the others.

## Original work

This fork builds on [Numeric ASNets](https://github.com/ryanxwang/numeric-asnets) by Ryan Xiao Wang and Sylvie Thiébaux and the [original ASNet implementation](https://github.com/qxcv/asnets). Please cite the foundation paper when using the original architecture.

```bibtex
@inproceedings{wang2024numericasnets,
  title={Learning Generalised Policies for Numeric Planning},
  author={Wang, Ryan Xiao and Thi{\'e}baux, Sylvie},
  booktitle={International Conference on Automated Planning and Scheduling},
  year={2024}
}
```
