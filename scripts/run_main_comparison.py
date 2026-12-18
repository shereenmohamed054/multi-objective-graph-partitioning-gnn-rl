"""Main comparison on the in-distribution TEST set: classical baselines, MLP-PPO, supervised
GraphSAGE and GraphSAGE + PPO, k = 2 and 4, 5 seeds.

    python -m scripts.run_main_comparison --smoke --overwrite
    python -m scripts.run_main_comparison --dry-run
    python -m scripts.run_main_comparison --resume
"""
from src.config import load_config
from src.experiments import (baseline_jobs, experiment_parser, id_condition, learned_jobs,
                             load_experiments, run_experiment)


def main(argv=None) -> None:
    args = experiment_parser(__doc__).parse_args(argv)
    ex = load_experiments(args)
    m = ex["main"]
    jobs = baseline_jobs(m["baselines"]) + learned_jobs(m["learned"])
    run_experiment("main", jobs, [id_condition(load_config(), args.smoke)], m["k"], args, ex)


if __name__ == "__main__":
    main()
