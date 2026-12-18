"""Reward-weight sweep (w_cut fixed, w_bal varied) for the Pareto analysis on the TEST set.

A weighted sum can hide trade-offs, so cut ratio and imbalance are always reported separately.
The capacity mask already limits imbalance to about epsilon, so w_bal acts only inside that slack.

    python -m scripts.run_reward_sweep --smoke --overwrite
    python -m scripts.run_reward_sweep --resume
"""
from src.config import load_config
from src.experiments import Job, experiment_parser, id_condition, load_experiments, run_experiment


def sweep_jobs(method: str, w_cut: float, w_bals) -> list[Job]:
    default = load_config()["env"]
    jobs = []
    for w_bal in w_bals:
        is_default = w_bal == default["w_bal"] and w_cut == default["w_cut"]
        jobs.append(Job(
            f"w_bal={w_bal:g}", method, learned=True, tag="" if is_default else f"wc{w_cut:g}_wb{w_bal:g}",
            overrides=() if is_default else (f"env.w_cut={float(w_cut)}", f"env.w_bal={float(w_bal)}")))
    return jobs


def main(argv=None) -> None:
    args = experiment_parser(__doc__).parse_args(argv)
    ex = load_experiments(args)
    s = ex["reward_sweep"]
    jobs = sweep_jobs(s["method"], s["w_cut"], s["w_bal"])
    run_experiment("reward_sweep", jobs, [id_condition(load_config(), args.smoke)], s["k"], args, ex)


if __name__ == "__main__":
    main()
