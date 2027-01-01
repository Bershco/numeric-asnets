# Improving Numeric Action Schema Networks with Monte Carlo Tree Search

**M.Sc. thesis research by Roee Hersco at Ben-Gurion University of the Negev.**

A delivery truck can take the shortest route to a customer and still fail its mission if it runs out of fuel on the way back. Can a planner learn which moves look promising, then check their consequences before committing?

I extended Numeric ASNets with neural-guided Monte Carlo Tree Search (MCTS), value prediction and parallel exploration. **Adding search raised the mean per-domain solve rate from 44.0% to 50.8%** in a six-domain comparison using the same trained networks.

[Explore the released experiments](https://github.com/Bershco/numeric-asnets-thesis-artifacts/tree/main/thesis_reproducibility_bundle/current_20261004) · [Search implementation](post_training/training_mcts.py) · [Setup](asnets/README.md)

## When did search help?

The table shows the mean number of test problems solved across ten paired training seeds in the thesis evaluation (Stage 2, value head enabled). Each pair compares the policy alone with fixed-expansion MCTS using the same checkpoint and a six-hour search cutoff per instance.

| Domain | Test problems | Policy alone | With search | Difference |
| --- | ---: | ---: | ---: | ---: |
| Drone | 20 | 5.0 | 11.6 | +6.6 |
| FO Counters | 20 | 3.1 | 5.4 | +2.3 |
| Rover | 20 | 3.9 | 4.5 | +0.6 |
| Block Grouping | 20 | 12.8 | 12.6 | −0.2 |
| MPrime | 20 | 16.7 | 16.0 | −0.7 |
| Counters | 59 | 33.5 | 32.0 | −1.5 |

To reproduce the headline, divide each mean by its domain's test count and average the six rates equally. The rounded rates differ by **6.8 percentage points** (about 15% relative). This comparison measures the benefit of extra inference-time computation. Search cost more and sometimes solved fewer problems.

Only Drone and FO Counters showed significant gains at this stage in the thesis analysis (paired sign-flip tests, Holm correction across the 12 domain–stage comparisons for value-enabled search, adjusted *p* = 0.0234 and 0.0391 respectively). The dated artifact release below uses an earlier evaluation and a different correction scope.

## From a learned policy to a plan

Numeric planning tracks quantities such as fuel, time and capacity alongside facts such as a truck's location. The original Numeric ASNet learns a policy that ranks applicable actions. It shares parameters across problems with the same domain structure, so the number of objects can change.

The extension lets the network guide a look ahead before executing an action.

1. **Select.** The policy gives each legal action a prior. Search balances promising outcomes against alternatives with few visits.
2. **Expand and evaluate.** Simulate a successor. Where enabled, the value head estimates the prospects of a state before a complete plan is known.
3. **Back up the result.** Update estimates and visit counts along the simulated path. Repeat within the search budget.
4. **Act or learn.** At inference, choose a move and continue from the new state. During training, search can also supply action distributions and value targets for further learning.

A key experimental distinction is whether a stronger policy survives when search is switched off, or whether the gain comes from spending more computation at decision time. The table isolates the second question.

## Code guide

| Start here | What to look for |
| --- | --- |
| [Network](asnets/asnets/models.py) | Policy and value predictions |
| [Search tree](post_training/monte_carlo_tree_search.py) and [network integration](post_training/training_mcts.py) | Node statistics, action priors, expansion, targets and reuse of the tree |
| [Exploration workers](asnets/asnets/parllel_explore_spawn_grads.py) and [training worker](asnets/asnets/spawn_train_worker.py) | Separate processes let expensive explorations run in parallel and isolate failures in native planner code |
| [Numeric benchmarks](problems/numeric) | Domain descriptions, constraints and individual problems |
| [Search design notes](docs/mcts_inference_search_design.md) | Why fixed expansion can be costly and how widening changes the search budget |

## Check the evidence

For a quick offline replay of the **October 2026 release**, use Python 3.10 or newer and the standard library in the separate [artifacts repository](https://github.com/Bershco/numeric-asnets-thesis-artifacts).

```bash
git clone https://github.com/Bershco/numeric-asnets-thesis-artifacts.git
cd numeric-asnets-thesis-artifacts
python thesis_reproducibility_bundle/current_20261004/recompute_statistics.py
```

The script checks 240 seed records, 6,360 problem identities and 52 paired comparisons. That release applies one global Holm correction and preserves historical and repaired Counters runs separately. It predates the thesis table above. Its global test results cannot establish the later within-question significance claims.

To run an actual planner, follow the [installation guide](asnets/README.md) and the [checkpoint evaluation instructions](https://github.com/Bershco/numeric-asnets-thesis-artifacts/blob/main/thesis_reproducibility_bundle/current_20261004/README.md). Evaluation requires a compatible checkpoint and native dependencies. The bundle includes selected networks, with other checkpoints identified by provenance.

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
