# Multi-Objective Graph Partitioning with Graph Neural Networks and Reinforcement Learning

A graph partitioning project that combines **GraphSAGE** and **Proximal Policy Optimization (PPO)** to divide weighted graphs into balanced groups while minimizing the number and weight of edges cut between partitions.

The project evaluates the proposed GNN-based RL approach against classical graph partitioning algorithms, a PPO baseline without a graph encoder, and a supervised GraphSAGE baseline.

## Project Overview

Graph partitioning is the process of dividing a graph into smaller groups while minimizing connections between different groups and maintaining a balanced distribution of nodes.

This project formulates graph partitioning as a sequential decision-making problem using a Gymnasium environment. A GraphSAGE encoder extracts graph information, while a PPO agent learns to assign nodes to partitions using action masking to enforce capacity constraints.

The experiments consider two partitioning settings:

- **k = 2:** Dividing a graph into two balanced partitions.
- **k = 4:** Dividing a graph into four balanced partitions.

All graphs are generated synthetically using the project's graph generators. No external dataset is required.

## Main Objectives

- Implement a graph partitioning environment using Gymnasium.
- Apply GraphSAGE to learn graph representations.
- Train a PPO agent to make node-to-partition assignments.
- Use action masking to prevent infeasible partition assignments.
- Minimize edge cut while maintaining partition balance.
- Compare the proposed approach with classical and learning-based baselines.
- Evaluate generalization across graph sizes and graph families.
- Study the effect of reward weights, noisy features, and topology perturbations.

## Methodology

The proposed approach follows this pipeline:

1. **Graph Generation:** Generate synthetic graphs using Erdos-Renyi, Barabasi-Albert, and Stochastic Block Model generators.
2. **Feature Extraction:** Calculate node features such as degree, normalized degree, clustering coefficient, node weight, and PageRank.
3. **Graph Encoding:** Use a three-layer GraphSAGE network with 64 hidden units to learn graph representations.
4. **Partition Assignment:** The PPO agent sequentially assigns each node to one of the available partitions.
5. **Action Masking:** Mask infeasible actions to respect partition capacity constraints.
6. **Reward Calculation:** Calculate rewards based on edge cut and load imbalance.
7. **Evaluation:** Compare the learned models with classical algorithms using cut ratio, imbalance, constraint violations, and inference time.

### Model Architecture

**GraphSAGE + Masked PPO**

- Graph encoder: GraphSAGE.
- Number of GraphSAGE layers: 3.
- Hidden dimension: 64.
- RL algorithm: Proximal Policy Optimization (PPO).
- Action space: Assign the current node to one of k partitions.
- Action masking: Prevents assignments that exceed partition capacity.

## Methods Compared

| Method | Description |
|---|---|
| Random | Random placement into the least-loaded partition. |
| Greedy | Assigns nodes based on their already-assigned neighbors. |
| Kernighan-Lin (KL) | Classical graph partitioning heuristic. |
| Spectral | Uses spectral bisection based on the Fiedler vector. |
| MLP-PPO | PPO using handcrafted node features without a graph encoder. |
| SL-SAGE | GraphSAGE trained using supervised behavior cloning of Kernighan-Lin. |
| GNN-PPO | Proposed GraphSAGE encoder combined with masked PPO. |

## Graph Data and Experiments

The project uses synthetic graphs generated directly from the repository code.

**Training graph families:**
- Erdos-Renyi (ER)
- Barabasi-Albert (BA)
- Stochastic Block Model (SBM)

**Generalization experiments:**
- Random Geometric Graphs (RGG)
- Watts-Strogatz (WS)
- Larger graphs containing 200 and 500 nodes

Training, validation, and test graphs use disjoint graph seeds to avoid overlap between the datasets.

The experiments include:
- Main comparison for k = 2 and k = 4.
- Ablation studies.
- Reward-weight sensitivity analysis.
- Feature-noise robustness.
- Topology perturbation experiments.
- Generalization across graph sizes and graph families.
- Inference-time comparison.

## Evaluation Metrics

The following metrics are used to evaluate the partitioning methods:

- **Cut Ratio:** Measures the proportion of total edge weight connecting nodes assigned to different partitions. Lower values are better.
- **Imbalance:** Measures how far the largest partition load is from the ideal average load. Lower values are better.
- **Constraint Violations:** Counts assignments that violate partition capacity constraints.
- **Inference Time:** Measures the time required to generate a partition.

Cut ratio and imbalance are reported separately to show the trade-off between minimizing edge cuts and maintaining balanced partitions.

## Repository Structure

```text
Graph-Partitioning-GNN-RL/
│
├── README.md
│
├── presentation/
│   └── Graph_Partitioning_GNN_RL_Expanded_Presentation.pptx
│
├── src/
│   ├── generators.py
│   ├── environment.py
│   ├── models.py
│   ├── ppo.py
│   ├── features.py
│   └── metrics.py
│
├── scripts/
│   ├── train.py
│   ├── run_main_comparison.py
│   ├── run_ablations.py
│   ├── run_reward_sweep.py
│   ├── run_robustness.py
│   ├── make_report_tables.py
│   └── make_plots.py
│
├── configs/
│   ├── default.yaml
│   └── experiments.yaml
│
├── notebooks/
│   └── colab_runner.ipynb
│
├── docs/
│   ├── design_decisions.md
│   ├── citations_to_verify.md
│   └── ai_assistance_and_reuse.md
│
├── results/
│   ├── training/
│   ├── experiments/
│   └── tables/
│
├── figures/
│
├── tests/
│
├── requirements.txt
├── requirements-gnn.txt
├── requirements-colab.txt
└── .gitignore
```

*Note: This is the intended organization. Keep only files and folders that actually exist in your repository.*

## Installation

### Requirements

- Python 3.12 or newer.
- CPU is sufficient for running the project.
- GPU is optional.

### Windows

Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
cd Graph-Partitioning-GNN-RL
```

Create and activate a virtual environment:

```bash
py -3.12 -m venv .venv
.venv\Scripts\activate
```

Install the required packages:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-gnn.txt
```

Run the tests:

```bash
python -m pytest -q
```

## Running the Project

All scripts should be executed as Python modules from the repository root.

### 1. Basic Pipeline Check

```bash
python -m scripts.train --smoke
python -m scripts.run_main_comparison --smoke --overwrite
```

### 2. Main Experiments

Run a dry run to identify models that need training:

```bash
python -m scripts.run_main_comparison --dry-run
```

Train missing models and evaluate them:

```bash
python -m scripts.run_main_comparison --resume
```

### 3. Additional Experiments

Run ablation studies:

```bash
python -m scripts.run_ablations --resume
```

Run reward-weight experiments:

```bash
python -m scripts.run_reward_sweep --resume
```

Run robustness experiments:

```bash
python -m scripts.run_robustness --resume
```

### 4. Generate Tables and Figures

```bash
python -m scripts.make_report_tables
python -m scripts.make_plots
```

Generate example visualizations:

```bash
python -m scripts.make_example_figures --family sbm --n 60 --k 2 --seed 0
```

### 5. Monitor Training

TensorBoard can be used to monitor training progress:

```bash
tensorboard --logdir runs
```

## Reproducibility

The experiments follow a consistent evaluation protocol:

- Five training seeds (0–4) for learned methods.
- Disjoint training, validation, and test graph seeds.
- Equal environment-step budgets for learned methods.
- Model selection based on validation performance.
- Evaluation on the test split.
- Results reported using mean and sample standard deviation across seeds.

Training scripts support resuming interrupted experiments using the `--resume` argument.

## Results

All numbers below are test-set results on synthetic graphs (mean ± sd over 5 training seeds, 301,056 environment steps per learned model, lower is better). They are copied from the experiment report; the raw records are in `results/experiments/` and the generated tables in `results/tables/`. Figures are in `figures/`.

### Main comparison (120 in-distribution test graphs, 50-100 nodes)

| Method | Cut ratio (k=2) | Imbalance (k=2) | Cut ratio (k=4) | Imbalance (k=4) | ms/graph (k=2) |
|---|---|---|---|---|---|
| GNN-PPO | 0.261 ± 0.014 | 0.048 ± 0.003 | 0.655 ± 0.011 | 0.120 ± 0.000 | 83.5 |
| MLP-PPO | 0.292 ± 0.016 | 0.055 ± 0.012 | 0.570 ± 0.017 | 0.113 ± 0.007 | 19.8 |
| SL-SAGE | 0.223 ± 0.003 | 0.057 ± 0.002 | 0.397 ± 0.002 | 0.105 ± 0.002 | 82.4 |
| Kernighan-Lin | 0.212 ± 0.001 | 0.000 | 0.385 ± 0.001 | 0.020 | 1.9 |
| Spectral | 0.254 | 0.000 | 0.453 | 0.020 | 0.6 |
| Greedy | 0.373 | 0.110 | 0.531 | 0.120 | 1.6 |
| Random | 0.508 ± 0.003 | 0.000 | 0.761 ± 0.002 | 0.020 | 1.2 |

### Findings

- **k = 2:** GNN-PPO cuts about 30% fewer edges than greedy and 11% fewer than MLP-PPO (both significant after Holm correction). It is statistically indistinguishable from spectral bisection in cut ratio (+0.007, 95% CI [-0.002, +0.016]) but has worse balance. It is clearly behind Kernighan-Lin (0.212) and the supervised SL-SAGE (0.223).
- **k = 4:** the RL agent did **not** learn a competitive policy. Its cut ratio (0.655) is worse than greedy, MLP-PPO, spectral, SL-SAGE and KL, and only 14% below random. Its imbalance sits at the capacity limit. The report does not establish why; single-seed diagnostic runs (Appendix B of the report) are not part of these tables.
- **Representation was not the bottleneck, optimisation was:** SL-SAGE uses the identical GraphSAGE network trained by imitating KL and reaches much better cuts (0.223 / 0.397). This is an upper bound on the architecture, not a like-for-like comparison of learning algorithms, because SL-SAGE gets a strong teacher signal.
- **Ablations (k = 2):** removing the partition context collapses the agent to greedy-equivalent results (cut 0.373); replacing GraphSAGE with an MLP worsens the cut by 0.031; removing the action mask leaves quality unchanged but introduces 0.07 ± 0.03 violations.
- **Reward weights (k = 2, w_cut = 1):** imbalance falls as w_bal grows (0.110, 0.082, 0.048, 0.037, 0.029 for w_bal = 0, 0.5, 1, 2, 4) while cut ratio is U-shaped (0.373, 0.301, 0.261, 0.298, 0.348). w_bal = 1, 2, 4 are non-dominated. Every variant is dominated by KL. Not run for k = 4.
- **Generalisation (k = 2):** cut ratio is flat from 50-100 nodes (0.261) to 200 (0.261) and 500 nodes (0.257), and the advantage over MLP-PPO holds at every size. The k = 2 ordering is the same on Watts-Strogatz graphs; on random geometric graphs (20 graphs) GNN-PPO is not significantly different from greedy, MLP-PPO or spectral. At k = 4 the deficit persists everywhere.
- **Robustness:** feature noise (0.1, 0.3) changes GNN-PPO's cut by at most 0.001; topology perturbation (5%, 10%) leaves the ranking unchanged. The small k = 4 gap of GNN-PPO does not indicate real robustness, since its absolute cut stays far above KL's.
- **Cost:** about 40x slower than KL at inference (roughly 83-89 ms per 50-100 node graph, 800 ms at 500 nodes) and 50-66 minutes of CPU training per model, 9-14x MLP-PPO. Timings depend on machine load.

### Conclusion

GraphSAGE + masked PPO is a standard combination and is not claimed as novel. In this setting, graph structure helps an RL agent at k = 2 (GNN-PPO beats MLP-PPO), but the agent never overtakes Kernighan-Lin or the imitation-trained twin, fails at k = 4, and is much slower. The results come from synthetic, unit-weight graphs only and say nothing about real networks. METIS is not included, so KL and spectral are strong but not state-of-the-art baselines. See the report for statistical caveats (test graphs are shared across seeds, so graph-level p-values overstate precision).

The presentation in the `presentation/` folder gives an overview of the methodology and experiments.

## Limitations

- Experiments use synthetic graphs rather than real-world graph datasets.
- Nodes are assigned in a fixed order rather than allowing the agent to choose the next node.
- GraphSAGE and GAT layers do not directly use edge weights.
- A separate model is trained for each partition count.
- Inference time depends on the hardware and environment.

## Technologies Used

- Python
- PyTorch
- PyTorch Geometric
- Gymnasium
- NetworkX
- NumPy
- Pandas
- SciPy
- Matplotlib
- TensorBoard
- PyYAML
- Pytest

## Presentation

The project presentation includes the proposed architecture, complete pipeline, experimental comparisons, ablation studies, generalization experiments, and performance analysis.

See the `presentation/` directory for the PowerPoint file.

## Author

**Shereen Mohamed**

Undergraduate Computer Science and Information Technology Student

**Instructor:** Ahmed Zaky

## Acknowledgements

This project was developed as part of the GNN + RL undergraduate project assignment.

Open-source libraries were used for graph processing, neural network implementation, reinforcement learning environment support, numerical computation, and visualization.

AI assistance was used during development and documentation. The author is responsible for reviewing the implementation, running the experiments, and verifying the final results.
