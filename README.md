# Numeric ASNets with Monte Carlo Tree Search

A drone has several locations left to visit and a limited battery. Flying toward the nearest one is easy. Will it still have enough charge to reach the others?

For my M.Sc. thesis, I extended **Numeric Action Schema Networks** with a value head and Monte Carlo Tree Search (MCTS). The policy suggests which moves to try. The value head estimates how promising a future state looks. Search uses both signals to compare routes before the drone moves.

![The Numeric ASNet encodes a state. Its policy and value heads guide exploration of a search tree, with one path highlighted.](docs/figures/guided-search.png)

## How much did looking ahead help?

On the [Drone benchmark](problems/numeric/drone/domain.pddl), the policy alone solved **5.0 of 20 problems** on average. With search, the same networks solved **11.6 of 20**.

Across six domains, the mean solve rate rose from **44.0% to 50.8%**. I compared the same checkpoints over ten paired seeds, allowing up to six hours of search per problem.

[See all six results](docs/thesis.md#results-by-domain) · [Explore the network](docs/thesis.md#inside-the-network) · [Run an evaluation](docs/thesis.md#run-an-evaluation)

---

M.Sc. research by **Roee Hersco**, Ben-Gurion University of the Negev. Built on [Wang and Thiébaux’s Numeric ASNets](https://github.com/ryanxwang/numeric-asnets). [Original paper and citation](docs/thesis.md#original-work)
