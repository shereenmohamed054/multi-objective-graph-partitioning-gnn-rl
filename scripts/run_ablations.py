"""Ablations on the in-distribution TEST set: no graph encoder (MLP), no partition-context features,
no action masking (penalty instead), GAT instead of GraphSAGE.

    python -m scripts.run_ablations --smoke --overwrite
    python -m scripts.run_ablations --resume
    python -m scripts.run_ablations --variants full nocontext nomask --resume     # skip GAT if short of time
"""
from src.config import load_config
from src.experiments import Job, experiment_parser, id_condition, load_experiments, run_experiment


def main(argv=None) -> None:
    ap = experiment_parser(__doc__)
    ap.add_argument("--variants", nargs="*", default=None)
    args = ap.parse_args(argv)
    ex = load_experiments(args)
    a = ex["ablations"]
    names = args.variants or list(a["variants"])
    jobs = [Job(n, a["variants"][n]["method"], learned=True, tag=a["variants"][n].get("tag", ""),
                overrides=tuple(a["variants"][n].get("set", []))) for n in names]
    run_experiment("ablations", jobs, [id_condition(load_config(), args.smoke)], a["k"], args, ex)


if __name__ == "__main__":
    main()
