"""Replay the readout and contention experiments on held-out closed loops."""

import argparse
import csv
from pathlib import Path

import torch
from edge_marl.coordination import Resolver
from edge_marl.format import export_model
from edge_marl.imitation import fit
from edge_marl.policy import Policy

from .compare import schedule
from .coordination import episode
from .evaluate import rollout
from .train import demonstrations
from .worlds import WORLDS

LIVE = (
    "task",
    "train",
    "seed",
    "worlds",
    "schedule",
    "model",
    "decisions",
    "deliveries",
    "expired",
    "conflict_rate",
    "coverage",
    "revisit_rate",
)
CLAIMS = (
    "task",
    "train",
    "seed",
    "worlds",
    "agents",
    "common_start",
    "cap",
    "deliveries",
    "expired",
    "conflict_rate",
    "coverage",
    "revisit_rate",
    "conflicts",
    "forced_waits",
    "round1",
    "round2",
    "round3",
)


def blocks(name, train_seed):
    for root in (941361, 941779):
        for agents in (2, 3, 4):
            yield root + agents * 11, agents, False
    if name == "patrol":
        yield 962301 + (train_seed - 53101) * 97, 4, True


def trials(name, actor, resolve, train_seed, count):
    for seed, n, common in blocks(name, train_seed):
        for cap in (-1, 0, 1, 2, 3):
            result = episode(name, actor, resolve, count, n, seed, cap, common)
            rounds = result.pop("rounds")
            yield dict(
                task=name,
                train=train_seed,
                seed=seed,
                worlds=count,
                agents=n,
                common_start=int(common),
                cap=cap,
                round1=rounds[0],
                round2=rounds[1],
                round3=rounds[2],
                **result,
            )


def study(args, live, claims):
    resolve = Resolver(args.library)
    for seed in range(53101, 53101 + args.seeds):
        for name, scenario in WORLDS.items():
            data = demonstrations(scenario, 48, seed)
            for mode in ("base", "rank", "rank_value"):
                torch.manual_seed(seed)
                actor = Policy(
                    scenario.schema, relative_rank=mode == "rank", rank_value=mode == "rank_value"
                )
                fit(actor, data, args.steps, 48, seed)
                folder = args.out / str(seed) / mode
                folder.mkdir(parents=True, exist_ok=True)
                export_model(actor, folder / f"{name}.emrl")
                for key in ("mixed", "jitter"):
                    world = scenario(args.worlds, 4, seed + 880000)
                    schedule(world, key, seed + 880000)
                    result = rollout(world, "policy", actor=actor)
                    live.writerow(
                        dict(
                            task=name,
                            train=seed,
                            seed=seed + 880000,
                            worlds=args.worlds,
                            schedule=key,
                            model=mode,
                            **result,
                        )
                    )
                if mode == "base":
                    claims.writerows(trials(name, actor, resolve, seed, 2 * args.worlds))
                print(seed, name, mode, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library", type=Path, required=True)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--steps", type=int, default=640)
    p.add_argument("--worlds", type=int, default=128)
    p.add_argument("--out", type=Path, default=Path("artifacts/live"))
    args = p.parse_args()
    if min(args.seeds, args.steps, args.worlds) < 1:
        p.error("Expected positive counts")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args.out.mkdir(parents=True, exist_ok=False)
    with (
        (args.out / "live.csv").open("w", encoding="utf8", newline="") as a,
        (args.out / "coordination.csv").open("w", encoding="utf8", newline="") as b,
    ):
        live, claims = [
            csv.DictWriter(f, cols, lineterminator="\n") for f, cols in ((a, LIVE), (b, CLAIMS))
        ]
        live.writeheader()
        claims.writeheader()
        study(args, live, claims)


if __name__ == "__main__":
    main()
