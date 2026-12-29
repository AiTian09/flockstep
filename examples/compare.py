"""Matched PyTorch baselines, tied readout depth or relative rank comparisons."""

import argparse
import json
from pathlib import Path
from time import process_time

import numpy as np
import torch
from edge_marl.format import export_model
from edge_marl.imitation import fit
from edge_marl.policy import Policy
from torch import nn

from .evaluate import rollout
from .summary import DEPTHS, RANK_MODELS
from .train import demonstrations
from .worlds import WORLDS


class MLP(Policy):
    def _build_cell(self):
        self.fc = nn.Sequential(nn.Linear(83, 438), nn.Tanh(), nn.Linear(438, 128), nn.Tanh())

    def recurrent(self, z, hidden, dt):
        return self.fc(torch.cat([z, dt], dim=1))


class GRU(Policy):
    def _build_cell(self):
        self.project = nn.Linear(83, 92)
        self.gru = nn.GRUCell(92, 128)

    def recurrent(self, z, hidden, dt):
        return self.gru(self.project(torch.cat([z, dt], dim=1)).tanh(), hidden)


class FixedClock(Policy):
    def recurrent(self, z, hidden, dt):
        return super().recurrent(z, hidden, torch.ones_like(dt))


ACTORS = {"cfc": Policy, "fixed": FixedClock, "gru": GRU, "mlp": MLP}
SCHEDULES = ("mixed", "fixed50", "jitter", "missed", "pause")


def schedule(world, mode, seed):
    """Identical event schedule for every controller in a paired evaluation."""
    ticks = np.arange(world.horizon)[:, None]
    active = ticks % world.period == 0
    rng = np.random.default_rng(seed)
    if mode == "fixed50":
        active[:] = ticks % 2 == 0
    elif mode == "jitter":
        active.fill(False)
        for agent, period in enumerate(world.period):
            t = 0
            while t < world.horizon:
                active[t, agent] = True
                t += max(1, int(period) + int(rng.integers(-1, 2)))
    elif mode == "missed":
        active[1:] &= rng.random(active[1:].shape) >= 0.20
    elif mode == "pause":
        active[25:45] = False
    elif mode != "mixed":
        raise ValueError("Unknown schedule")
    world.set_schedule(active)


def initialize(schema, kind, seed):
    # Use identical initial weights for the shared encoders and score head
    # even when each cell consumes a different number of random draws.
    torch.manual_seed(seed)
    if kind == "rank":
        return Policy(schema, relative_rank=True)
    if kind in DEPTHS:
        return Policy(schema, refinement_steps=DEPTHS[kind])
    template = Policy(schema)
    torch.manual_seed(seed)
    actor = ACTORS[kind](schema)
    for layer in ("own", "peer", "option", "score", "out"):
        getattr(actor, layer).load_state_dict(getattr(template, layer).state_dict())
    return actor


def compare(args):
    args.out.mkdir(parents=True, exist_ok=True)
    config = {
        "steps": args.steps,
        "batch": 48,
        "train_worlds": 48,
        "eval_worlds": args.worlds,
        "agents": 4,
        "horizon": 80,
        "seeds": [7921 + 1100 * i for i in range(args.seeds)],
    }
    kinds = DEPTHS if args.refinement else ACTORS
    if args.refinement:
        config["refinement_steps"] = DEPTHS
    elif args.relative_rank:
        config["relative_rank"] = True
        kinds = RANK_MODELS
    path = args.out / "results.json"
    report = {"config": config, "runs": []}
    if args.resume and path.exists():
        report = json.loads(path.read_text(encoding="utf8"))
        if report["config"] != config:
            raise ValueError("Resume requires identical experiment settings")
    elif path.exists():
        raise FileExistsError(f"Choose another --out directory or use --resume for {path}")

    done = {(r["scenario"], r["seed"], r["model"]) for r in report["runs"]}
    for seed in config["seeds"]:
        for name, scenario in WORLDS.items():
            data = None
            for kind in kinds:
                if (name, seed, kind) in done:
                    continue
                if data is None:
                    data = demonstrations(scenario, config["train_worlds"], seed)
                actor = initialize(scenario.schema, kind, seed)
                start = process_time()
                ce = fit(actor, data, args.steps, config["batch"], seed)
                train_seconds = process_time() - start
                if (args.refinement or args.relative_rank) and seed == config["seeds"][0]:
                    folder = args.out / kind
                    folder.mkdir(exist_ok=True)
                    export_model(actor, folder / f"{name}.emrl")
                scores = {}
                start = process_time()
                for mode in SCHEDULES:
                    world = scenario(args.worlds, config["agents"], 500000 + seed)
                    schedule(world, mode, seed + 600000)
                    scores[mode] = rollout(world, "policy", actor=actor)
                record = {
                    "scenario": name,
                    "seed": seed,
                    "model": kind,
                    "parameters": sum(p.numel() for p in actor.parameters()),
                    "train_cpu_s": round(train_seconds, 3),
                    "evaluation_cpu_s": round(process_time() - start, 3),
                    "mean_final_ce": round(ce, 6),
                    "metrics": scores,
                }
                report["runs"].append(record)
                temp = path.with_suffix(".tmp")
                temp.write_text(
                    json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
                )
                temp.replace(path)
                print(
                    f"{len(report['runs']):2}/{args.seeds * len(WORLDS) * len(kinds)} "
                    f"{name} {kind} seed={seed} "
                    f"train={train_seconds:.1f}s eval={record['evaluation_cpu_s']:.1f}s "
                    f"mixed={scores['mixed']}",
                    flush=True,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--refinement", action="store_true", help="Test 0, 1, 2 and 4 inner rounds")
    group.add_argument("--relative-rank", action="store_true", help="Test direct and ranked heads")
    parser.add_argument("--steps", type=int, default=640)
    parser.add_argument("--worlds", type=int, default=100)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.out is None:
        folder = "refinement" if args.refinement else "comparison"
        args.out = Path("artifacts") / ("rank-rollouts" if args.relative_rank else folder)
    if min(args.steps, args.worlds, args.seeds) <= 0:
        parser.error("Expected positive steps, worlds and seeds")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    compare(args)


if __name__ == "__main__":
    main()
