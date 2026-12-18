"""Robustness / generalisation of the models trained for the main comparison (no retraining):
larger unseen sizes (200, 500), unseen families (rgg, ws), noisy node features, perturbed topology.

    python -m scripts.run_robustness --smoke --overwrite
    python -m scripts.run_robustness --resume
"""
from src.config import load_config
from src.experiments import (baseline_jobs, experiment_parser, learned_jobs, load_experiments,
                             robustness_conditions, run_experiment)


def main(argv=None) -> None:
    args = experiment_parser(__doc__).parse_args(argv)
    ex = load_experiments(args)
    r = ex["robustness"]
    jobs = baseline_jobs(r["baselines"]) + learned_jobs(r["learned"])
    run_experiment("robustness", jobs, robustness_conditions(load_config(), args.smoke), r["k"], args, ex)


if __name__ == "__main__":
    main()
