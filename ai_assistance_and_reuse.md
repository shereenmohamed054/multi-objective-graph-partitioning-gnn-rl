# Reused open-source code and AI-assisted contributions

(The short version is in the README acknowledgements. Edit the bracketed parts before submission.)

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

## Author's statement

*Shereen Mohamed Abdelstar (320230054). Check every sentence below against what you actually did and edit it before submitting; delete anything that is not true.*

**What I ran.** I ran the test suite and every experiment reported in the report myself on CPU (main comparison, ablations, reward-weight sweep, robustness experiments, table and figure generation) and the numbers in the report and README come from the result files those runs produced. Training and inference times were measured under varying machine load, and runs were spread over several processes/machines, so they are only comparable within one table.

**What I read and understand.** I can explain: how a graph is turned into the sequential node-to-partition decision problem (fixed BFS node order, one action per node); the five node features and the observation; how the reward (cut increase and imbalance increase) telescopes to the reported objective; how action masking sets infeasible actions to probability zero; how masked PPO with GAE is trained and how the best checkpoint is chosen on validation graphs; how the GraphSAGE encoder, the MLP baseline and the behaviour-cloned SL-SAGE baseline differ; how the train/validation/test seed scheme prevents leakage; and how the paired Wilcoxon, Holm and Welch tests are used and why graph-level p-values overstate precision.

**What I can and cannot claim.** I did not inspect the learned policies directly, so the statements that the no-context agent and the w_bal = 0 agent behave like greedy are inferences from identical numbers. I do not know why k = 4 fails; the explanations in the report are untested hypotheses. My single-seed diagnostic runs at k = 4 are listed in the report appendix but are not part of any table.

**What I changed.** [Fill in specifics, e.g. hyperparameters, configuration values, bugs fixed, wording changed in the documents. If you changed nothing in the code, say so.]

**Use of AI for the report.** [State whether AI assistance was used to draft the report text, and what you reviewed and rewrote.]

**Known inconsistencies I checked.** The earlier README said one GraphSAGE-PPO model takes about 30 minutes; logged training times range from 12.6 to 69.8 minutes depending on k, ablation and machine load. The reference list was drafted with AI help; I have [verified / not yet verified] each entry in `docs/citations_to_verify.md` against the source.
