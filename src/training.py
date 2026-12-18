"""Training loop shared by all learned methods: rollouts, updates, validation, checkpoints, logs.

Fair-budget rule: every method sees exactly ``updates * n_envs * n_steps`` environment steps and does
the same number of gradient steps. Checkpoint selection is identical too: the lowest validation
objective (w_cut*cut_ratio + w_bal*imbalance + violation_penalty*overflow/ideal).

Files written per run:
    <results_dir>/<run>/meta.json       config, versions, hardware, parameter counts
    <results_dir>/<run>/metrics.jsonl   one line per update (flushed immediately)
    <ckpt_dir>/<run>/best.pt, final.pt  weights + config
    <ckpt_dir>/<run>/resume.pt          optimiser, RNG and env state (git-ignored)
"""
from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from src.generators import graph_set
from src.learned import decode_graphs
from src.models import build_policy, count_parameters, masked_log_probs
from src.partition_env import PartitionEnv
from src.ppo import compute_gae, ppo_update
from src.results_io import append_jsonl, load_jsonl, write_json
from src.supervised import bc_update, canonical_labels, teacher_partition
from src.utils import collect_environment_info, seed_everything


@dataclass(frozen=True)
class Method:
    arch: str   # sage | gat | mlp
    algo: str   # ppo | bc


METHODS = {
    "gnn_ppo": Method("sage", "ppo"),   # proposed combination
    "mlp_ppo": Method("mlp", "ppo"),    # RL without a learned graph encoder
    "sl_sage": Method("sage", "bc"),    # GNN without RL
    "gat_ppo": Method("gat", "ppo"),    # ablation: encoder type
}


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def num_updates(cfg: dict) -> int:
    rl = cfg["rl"]
    return math.ceil(rl["total_steps"] / (rl["n_envs"] * rl["n_steps"]))


def validation_graphs(cfg: dict) -> list:
    t = cfg["train"]
    return [g for fam in cfg["graphs"]["train_families"] for n in t["val_sizes"]
            for g in graph_set("val", fam, n, t["val_graphs_per_set"], cfg["graphs"])]


def validation_metrics(policy, graphs: list, env_kwargs: dict, device: torch.device) -> dict[str, float]:
    eps_list = decode_graphs(policy, graphs, env_kwargs, device)
    cut = np.mean([e["cut_ratio"] for e in eps_list])
    imb = np.mean([e["imbalance"] for e in eps_list])
    over = np.mean([e["overflow"] * e["k"] / sum(e["loads"]) for e in eps_list])
    cost = env_kwargs["w_cut"] * cut + env_kwargs["w_bal"] * imb + env_kwargs["violation_penalty"] * over
    return {"val_cut_ratio": float(cut), "val_imbalance": float(imb),
            "val_violations": float(np.mean([e["violations"] for e in eps_list])), "val_cost": float(cost)}


def _atomic_save(obj, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)  # atomic, so a disconnect cannot leave a half-written checkpoint


class Trainer:
    def __init__(self, method: str, cfg: dict, seed: int, run_name: str, results_dir: str | Path,
                 ckpt_dir: str | Path, log_dir: str | Path | None = None, device: str = "auto"):
        if method not in METHODS:
            raise ValueError(f"method must be one of {list(METHODS)}")
        self.method, self.spec, self.cfg, self.seed = method, METHODS[method], cfg, int(seed)
        self.rl, self.k = cfg["rl"], int(cfg["env"]["k"])
        self.device = resolve_device(device)
        self.run_dir = Path(results_dir) / run_name
        self.ckpt_dir = Path(ckpt_dir) / run_name
        self.log_dir = None if log_dir is None else Path(log_dir) / run_name
        seed_everything(self.seed)
        self.rng = np.random.default_rng(self.seed)
        self.policy = build_policy(self.spec.arch, self.k, cfg).to(self.device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=self.rl["lr"], eps=1e-5)
        self.envs, self.obs, self.teacher = [], [], []
        self.update = 0
        self.best_cost = float("inf")
        self.train_seconds = 0.0

    # ------------------------------------------------------------------ state
    def _start_envs(self) -> None:
        for i in range(self.rl["n_envs"]):
            env = PartitionEnv.from_config(self.cfg, split="train")
            obs, _ = env.reset(seed=self.seed * 10_000 + i)
            self.envs.append(env)
            self.obs.append(obs)
            self.teacher.append(self._label(env))

    def _label(self, env: PartitionEnv) -> np.ndarray | None:
        if self.spec.algo != "bc":
            return None
        a = teacher_partition(env.gd, self.k, env.epsilon, int(self.rng.integers(0, 2**31 - 100)),
                              self.cfg["supervised"]["teacher_restarts"])
        return canonical_labels(a, env.order)

    def _checkpoint(self) -> dict:
        return {"arch": self.spec.arch, "method": self.method, "k": self.k, "seed": self.seed,
                "update": self.update, "config": self.cfg, "model": self.policy.state_dict()}

    def _save_resume(self) -> None:
        state = self._checkpoint()
        state.update(optimizer=self.optimizer.state_dict(), envs=self.envs, obs=self.obs,
                     teacher=self.teacher, rng=self.rng, best_cost=self.best_cost,
                     train_seconds=self.train_seconds, torch_rng=torch.get_rng_state(),
                     numpy_rng=np.random.get_state(), python_rng=random.getstate())
        if self.device.type == "cuda":
            state["cuda_rng"] = torch.cuda.get_rng_state_all()
        _atomic_save(state, self.ckpt_dir / "resume.pt")

    def _load_resume(self) -> None:
        # our own file containing Python objects (envs), hence weights_only=False
        s = torch.load(self.ckpt_dir / "resume.pt", map_location="cpu", weights_only=False)
        if s["config"] != self.cfg or s["method"] != self.method or s["seed"] != self.seed:
            raise ValueError(f"{self.ckpt_dir} was created with a different config/method/seed; "
                             "use another --tag or --overwrite")
        self.policy.load_state_dict(s["model"])
        self.optimizer.load_state_dict(s["optimizer"])
        self.envs, self.obs, self.teacher, self.rng = s["envs"], s["obs"], s["teacher"], s["rng"]
        self.update, self.best_cost, self.train_seconds = s["update"], s["best_cost"], s["train_seconds"]
        torch.set_rng_state(s["torch_rng"])
        np.random.set_state(s["numpy_rng"])
        random.setstate(s["python_rng"])
        if self.device.type == "cuda" and "cuda_rng" in s:
            torch.cuda.set_rng_state_all(s["cuda_rng"])
        # drop log lines written after the checkpoint (they are about to be recomputed)
        log = self.run_dir / "metrics.jsonl"
        kept = [r for r in load_jsonl(log) if r["update"] <= self.update]
        log.unlink(missing_ok=True)
        append_jsonl(log, kept)

    # ------------------------------------------------------------------ rollout
    def _collect(self) -> tuple[dict, list[dict]]:
        T, N = self.rl["n_steps"], self.rl["n_envs"]
        samples: list[dict] = []
        actions, logps = np.zeros((T, N), np.int64), np.zeros((T, N), np.float32)
        values, rewards, dones = (np.zeros((T, N), np.float32) for _ in range(3))
        valid = np.ones((T, N), np.float32)
        episodes: list[dict] = []
        bc = self.spec.algo == "bc"
        for t in range(T):
            step_samples = [self.policy.encode(o) for o in self.obs]
            samples.extend(step_samples)
            if bc:  # the teacher drives the env; no network call needed
                for i, env in enumerate(self.envs):
                    label = int(self.teacher[i][env.order[env.t]])
                    actions[t, i] = label
                    valid[t, i] = float(env.action_masks()[label])
            else:
                with torch.no_grad():
                    batch = self.policy.collate(step_samples, self.device)
                    logits, v = self.policy(batch)
                    logp = masked_log_probs(logits, batch["mask"])
                    act = torch.multinomial(logp.exp(), 1)
                actions[t] = act.squeeze(1).cpu().numpy()
                logps[t] = logp.gather(1, act).squeeze(1).cpu().numpy()
                values[t] = v.cpu().numpy()
            for i, env in enumerate(self.envs):
                a = int(actions[t, i])
                if bc and not valid[t, i]:
                    a = int(np.flatnonzero(env.action_masks())[0])
                obs, rewards[t, i], done, _, info = env.step(a)
                if done:
                    dones[t, i] = 1.0
                    episodes.append(info["episode"])
                    obs, _ = env.reset()
                    self.teacher[i] = self._label(env)
                self.obs[i] = obs
        last = np.zeros(N, np.float32)
        if not bc:
            with torch.no_grad():
                _, v = self.policy(self.policy.collate([self.policy.encode(o) for o in self.obs], self.device))
            last = v.cpu().numpy()
        data = {"samples": samples, "actions": actions, "logps": logps, "values": values,
                "rewards": rewards, "dones": dones, "valid": valid, "last_values": last}
        return data, episodes

    def _learn(self, d: dict) -> dict[str, float]:
        if self.spec.algo == "bc":
            return bc_update(self.policy, self.optimizer, d["samples"], d["actions"].reshape(-1),
                             d["valid"].reshape(-1), self.rl, self.rng, self.device)
        adv, ret = compute_gae(d["rewards"], d["values"], d["dones"], d["last_values"],
                               self.rl["gamma"], self.rl["gae_lambda"])
        return ppo_update(self.policy, self.optimizer, d["samples"], d["actions"].reshape(-1),
                          d["logps"].reshape(-1), adv.reshape(-1), ret.reshape(-1), self.rl,
                          self.rng, self.device)

    # ------------------------------------------------------------------ main loop
    def train(self, resume: bool = False, stop_after: int | None = None, verbose: bool = True) -> dict:
        """Run (or continue) training. ``stop_after`` ends early after that update (tests)."""
        total = num_updates(self.cfg)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        if resume and (self.ckpt_dir / "resume.pt").exists():
            self._load_resume()
            if verbose:
                print(f"  resumed at update {self.update}/{total}")
        else:
            (self.run_dir / "metrics.jsonl").unlink(missing_ok=True)
            self._start_envs()
        write_json(self.run_dir / "meta.json", {
            "method": self.method, "arch": self.spec.arch, "algo": self.spec.algo, "seed": self.seed,
            "k": self.k, "updates": total, "env_steps": total * self.rl["n_envs"] * self.rl["n_steps"],
            "parameters_total": count_parameters(self.policy),
            "parameters_inference": count_parameters(self.policy, actor_only=True),
            "device": str(self.device), "environment": collect_environment_info(), "config": self.cfg,
        })
        writer = None
        if self.log_dir is not None:
            from torch.utils.tensorboard import SummaryWriter
            writer = SummaryWriter(str(self.log_dir), purge_step=self.update * self.rl["n_envs"] * self.rl["n_steps"] + 1)
        val_graphs = validation_graphs(self.cfg)
        t_cfg = self.cfg["train"]
        while self.update < total and (stop_after is None or self.update < stop_after):
            t0 = time.perf_counter()
            if self.rl["anneal_lr"]:
                for group in self.optimizer.param_groups:
                    group["lr"] = self.rl["lr"] * (1.0 - self.update / total)
            data, episodes = self._collect()
            stats = self._learn(data)
            self.update += 1
            self.train_seconds += time.perf_counter() - t0
            step = self.update * self.rl["n_envs"] * self.rl["n_steps"]
            row = {"update": self.update, "env_steps": step, "train_seconds": self.train_seconds, **stats,
                   "episodes": len(episodes)}
            for key, name in (("cut_ratio", "train_cut_ratio"), ("imbalance", "train_imbalance"),
                              ("violations", "train_violations"), ("return_total", "train_return"),
                              ("invalid_actions", "train_invalid_actions")):
                if episodes:
                    row[name] = float(np.mean([e[key] for e in episodes]))
            evaluate = self.update % t_cfg["eval_every"] == 0 or self.update == total
            if evaluate:
                row.update(validation_metrics(self.policy, val_graphs, self.cfg["env"], self.device))
                if row["val_cost"] < self.best_cost:
                    self.best_cost = row["val_cost"]
                    _atomic_save(self._checkpoint(), self.ckpt_dir / "best.pt")
            append_jsonl(self.run_dir / "metrics.jsonl", row)
            if writer is not None:
                for key, val in row.items():
                    if key not in ("update", "env_steps"):
                        writer.add_scalar(key, val, step)
                writer.flush()
            if evaluate or self.update % t_cfg["checkpoint_every"] == 0 or self.update == stop_after:
                self._save_resume()
            if verbose and evaluate:
                sps = step / max(self.train_seconds, 1e-9)
                print(f"  update {self.update}/{total} steps {step} | val cut {row['val_cut_ratio']:.3f} "
                      f"imb {row['val_imbalance']:.3f} cost {row['val_cost']:.3f} | {sps:.0f} steps/s")
        if writer is not None:
            writer.close()
        done = self.update >= total
        if done:
            _atomic_save(self._checkpoint(), self.ckpt_dir / "final.pt")
        return {"done": done, "updates": self.update, "best_cost": self.best_cost,
                "train_seconds": self.train_seconds}
