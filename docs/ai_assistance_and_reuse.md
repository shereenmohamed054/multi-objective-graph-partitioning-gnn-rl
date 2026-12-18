# Reused open-source code and AI-assisted contributions

(The short version is in README section 10. Edit the AUTHOR parts before submission.)

## Libraries and code written by others
PyTorch and PyTorch Geometric (SAGEConv, GATConv, global_mean_pool), Gymnasium (Env interface and its environment
checker), NetworkX (graph generators, Kernighan-Lin, Zachary's karate club graph), SciPy (dense eigensolver, Wilcoxon and
Welch tests), NumPy, pandas, matplotlib, TensorBoard, PyYAML, tqdm, pytest. No pretrained models. No external datasets.

## Written for this project
Graph container, generators and seed scheme, node features, metrics, the partition environment, baseline wrappers (random,
greedy, spectral; Kernighan-Lin calls NetworkX), masked PPO with GAE, the GraphSAGE / GAT / MLP policies, the supervised
(behaviour-cloning) baseline, training and experiment scripts, statistics, tables, plots, the Colab notebook and the tests.
Stable-Baselines3 is not used.

## AI assistance
Claude (Anthropic) wrote the code, tests, notebook and documentation from the author's specification, stage by stage.
The AI could run only small sandbox tests (Linux, CPU); every reported experiment is run by the author on her own machine or
on Google Colab, and every number in the report must come from the result files those runs produce. The AI also drafted the
list of references to verify; none of them has been checked against the sources.

**AUTHOR to complete:** what you read and understood, what you changed, what you ran yourself, and which parts you can
explain in the oral defence.
