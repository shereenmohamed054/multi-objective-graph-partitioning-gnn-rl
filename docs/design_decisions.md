# Design decisions (Stage 1) - for the oral defense

| Decision | What we did | Why |
|---|---|---|
| Node order | Fixed BFS from the highest-degree node (descending-degree and index orders also available) | Every node (except component starts) has an already-placed neighbour, so the policy always has cut information. Policy-chosen order is future work. |
| Action space | `Discrete(k)` = partition of the *current* node | "Mask assigned nodes" is satisfied by construction because the order is fixed. |
| Action masking | Mask = partitions whose load + node weight <= capacity. Applied by the policy; the env still logs a violation if an agent ignores it | Keeps the "no masking" ablation honest: same env, the policy simply ignores the mask and a penalty is used. |
| Capacity | `ceil((1+eps) W/k)`, computed with `round(...,9)` before `ceil` | Avoids float noise, e.g. 1.1*30/3 = 11.000000000000002 -> 12. |
| Deadlock fallback | If no partition fits (non-unit weights only), the least-loaded partition is allowed and a violation is logged | Episodes can never get stuck. With unit weights a feasible partition always exists (pigeonhole), which a test checks. |
| Cut reward | `-w_cut * delta_cut / total_edge_weight` | Sum over the episode = -w_cut * final edge-cut ratio exactly. |
| Balance reward | `-w_bal * (Phi_t - Phi_{t-1})`, `Phi = max(0, max_load/(W/k) - 1)` | Sum over the episode = -w_bal * final imbalance (the reported metric). Partial loads below the ideal are not penalised, because filling partitions is unavoidable. Because the masks cap loads at the capacity, imbalance can only reach epsilon, so w_bal controls how much of the slack the agent uses. |
| Discount | gamma = 1.0 | Finite episodes and telescoping rewards: the return equals the weighted objective being reported. |
| Feature scaling | Degree divided by mean degree; PageRank times n | Raw degrees grow with graph size and would break the 50-100 -> 200/500 node generalisation test. |
| Connectivity | Generated graphs are chained into one component (extra edges recorded in `G.graph['n_connect_edges']`) | Avoids degenerate disconnected instances. A small, documented change to the pure random-graph models. |
| Seeds | `seed = split_offset + family_id*100000 + n*100 + index`, separate 1M-seed block per split | Train/val/test graphs cannot coincide: no leakage by construction (tested). |
| Observation space | Rebuilt on every `reset()` because graph size varies | Gymnasium spaces are fixed-shape; documented. |
| Internal representation | `GraphData` NumPy arrays, not NetworkX, inside the env | The env is stepped very many times; NetworkX is used only to generate graphs. |
| Environment type | Synthetic simulator | Stated in the report, as required by Section 3.1 of the assignment. |
| Shared mask rule | `metrics.feasible_mask` is used by BOTH the env and the greedy baseline (a test checks they agree at every step) | Baseline and RL agent obey exactly the same capacity constraint, so the comparison is fair. |
| Random baseline | Random order, each node to the least-loaded partition | Perfectly balanced, ignores edges: a floor, not a competitor. |
| Greedy baseline | Same BFS order as the env; most assigned-neighbour weight among feasible partitions | Single pass, no look-ahead, so it fills one partition first and uses all the epsilon slack (imbalance ~ epsilon); that is why its cut is clearly worse than KL / spectral. |
| KL / spectral | Recursive bisection, so k must be a power of two (k = 2, 4 are used). KL via networkx (balances node COUNT, not weight); spectral = Fiedler vector of D - A, split at the weighted median | Standard classical heuristics. METIS is optional in the assignment and was left out to keep installation simple on Windows / Colab. |
| Run-to-run statistics | Metrics are averaged over graphs inside each run seed; mean / std (ddof=1) are taken across run seeds. Deterministic methods (greedy, spectral) run once and show std = 0 with n_seeds = 1 | The replicate is the seed. A std of 0 means "no run-to-run randomness", not "no uncertainty". |
| Timing | Wall-clock of `assign_fn` per graph (GraphData already built) | Same definition for classical and learned methods. |
| Development split | Baseline sample runs use the VALIDATION split by default | Nothing is looked at on the test split before the final experiments. |

Known simplification to mention honestly: the agent decides *where* to put each node but not *which* node comes next.

## Stage 3: models and training

| Decision | What we did | Why |
|---|---|---|
| Encoder | 3 x SAGEConv, 64 units. Input = static features + assignment one-hot. Readout = current-node embedding, mean of all embeddings, global features | The current node says *where* we are, the pooled vector and global features say what the partition looks like. 3 layers give a 3-hop view. |
| Edge weights | SAGEConv / GATConv do not use them | Main experiments use unit weights. With weighted graphs they enter only through degree features (limitation). |
| One model per k | k = 2 and k = 4 are trained separately | The assignment one-hot and the action head depend on k. |
| PPO | Own implementation: masked categorical, GAE (lambda 0.95), clipped objective, value head, entropy bonus, LR annealing, gradient clipping | Required to be self-contained; small enough to explain line by line. No value clipping. |
| Masking | Logits of forbidden actions set to -inf, so their probability is exactly 0 | Same rule in rollouts, updates and inference. |
| MLP-PPO baseline | Current node's features, share of its edge weight per partition and unplaced, global features; 2 x 128 heads | Same observation, env, mask and PPO; only the learned graph encoder is removed. Parameter count is similar to the GNN's. |
| Supervised baseline | Behaviour cloning of Kernighan-Lin (best of 3 starts), same GraphSAGE network, same decoding | Differs from GNN-PPO only in the training signal. |
| Label permutation | Partitions renamed by first appearance in the node order | The label becomes consistent with the partial assignment the model sees. |
| Supervised limitations | No DAgger; value head unused; computing teacher labels costs extra CPU time | Report all three. |
| Equal budget | Same env steps, epochs, minibatch size and therefore gradient steps for every learned method | Assignment requirement 3.3. |
| Tuning | Common default hyperparameters; no search has been done | If any method is tuned later, give every method the same number of trials, on validation only. |
| Checkpoint selection | Lowest validation objective, same rule for all methods; best.pt is used for experiments | The test split is never used for selection. |
| Inference | Greedy (arg-max) decoding, one forward pass per node | Deterministic given a model, so variation across seeds is training variation. No best-of-N sampling for any method. |
| Resume | resume.pt stores model, optimiser, RNG and env states | On CPU a resumed run is bit-identical to an uninterrupted one (tested). Not guaranteed on GPU. |
| Tiny-problem test | 32,000 steps | At 8,000 steps the MLP solved it on 4 of 5 seeds; at 32,000 on 5 of 5. |

## Stage 4: experimental protocol

| Decision | What we did | Why |
|---|---|---|
| Test data | Experiments evaluate on the TEST split (20 graphs per family and size), never used for training or selection | No leakage. |
| Ablation "nocontext" | Assignment one-hot and global features set to zero; the action mask stays | Tests the value of partition context. The mask still leaks a little load information; say so. |
| Ablation "nomask" | Policy ignores the mask in training and testing; violation penalty 1.0 | Shows what masking contributes. Penalty value was not tuned. |
| Reward sweep | w_cut = 1, w_bal in {0, 0.5, 1, 2, 4}, k = 2; cut ratio and imbalance reported separately | A weighted sum can hide trade-offs. The mask caps imbalance near epsilon, so the front may be narrow or flat: report that if so. |
| Robustness | Models from the main comparison, no retraining or fine-tuning | Measures generalisation. |
| Perturbed topology | Method sees the perturbed graph; primary metrics on that graph, `cut_ratio_original` on the unperturbed one | The topology has changed, so the changed graph is the one to partition. The second column covers the "observation error" reading. Decided before seeing results. |
| Noisy features | Learned methods only | Classical baselines do not read node features. |
| Timing | Evaluation on CPU by default, one warm-up call, device saved per record | Fair against CPU baselines. Compare times only from one machine. |
| Paired test | Per-graph seed averages, Wilcoxon signed-rank, bootstrap 95% CI, Holm correction per table | Same graphs for both methods. It ignores training-seed variability, so Welch's test over seed means is reported too (low power with 5 seeds). |
| Error bars | Sample std across seeds; deterministic methods 0 | Zero means "no run-to-run randomness", not "no uncertainty". |
