"""Paired warehouse experiment. Modify the host decision after scoring."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from edge_marl.format import load_model

from .contracts import WAREHOUSE
from .evaluate import rollout
from .worlds import Warehouse


class Bidding:
    """Preserve the recurrent update and change only a voluntary wait."""

    def __init__(self, policy, mode):
        self.policy = policy
        self.hidden_size = policy.hidden_size
        self.mode = mode
        self.deadline_column = WAREHOUSE.option.index("deadline_left")

    def __call__(self, own, peers, visible, options, legal, hidden, dt):
        scores, state = self.policy(own, peers, visible, options, legal, hidden, dt)
        if self.mode == "wait":
            return scores, state
        eligible = legal
        if self.mode == "last_tick":
            # A visible order is available for 24 ticks. Waiting now would
            # forfeit this opportunity, independent of the next local clock.
            eligible = legal & (options[..., self.deadline_column] <= 1 / 24)
        override = (scores.argmax(1) == 0) & eligible.any(1)
        scores[override, 0] = -torch.inf
        scores[:, 1:].masked_fill_(override[:, None] & ~eligible, -torch.inf)
        return scores, state


def paired_summary(base, candidate, draws):
    """Differences per paired world. Resample worlds, never individual ticks."""
    result = {}
    for key in ("deliveries", "expired", "rejected_bids"):
        diff = candidate[key] - base[key]
        lo, hi = np.quantile(diff[draws].mean(1), [0.025, 0.975])
        result[key] = {"mean_delta": float(diff.mean()), "ci95": [float(lo), float(hi)]}
    return result


def study(model, worlds, seed):
    policy = load_model(model, WAREHOUSE)
    result = {"seed": seed, "worlds_per_team": worlds, "teams": {}}
    for n in (2, 3, 4):
        metrics, outcomes = {}, {}
        for mode in ("force_bid", "wait", "last_tick"):
            env = Warehouse(worlds, n, seed + n)
            stats = rollout(env, "policy", actor=Bidding(policy, mode))
            metrics[mode] = {
                **stats,
                "rejected_bids": float(env.conflicts.mean()),
                "bids": float(env.bids.mean()),
            }
            outcomes[mode] = {
                "deliveries": env.complete,
                "expired": env.expired,
                "rejected_bids": env.conflicts,
            }
        draws = np.random.default_rng(seed + n).integers(worlds, size=(2000, worlds))
        result["teams"][n] = {
            "metrics": metrics,
            "wait_minus_force": paired_summary(outcomes["force_bid"], outcomes["wait"], draws),
            "last_minus_wait": paired_summary(outcomes["wait"], outcomes["last_tick"], draws),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("examples/models/warehouse.emrl"))
    parser.add_argument("--worlds", type=int, default=256)
    parser.add_argument("--seed", type=int, default=90031)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if not 2 <= args.worlds <= 4096 or args.seed < 0:
        parser.error("Choose 2-4096 worlds and a nonnegative seed")
    torch.set_num_threads(1)
    report = json.dumps(study(args.model, args.worlds, args.seed), indent=2, allow_nan=False)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(report + "\n", encoding="utf-8")
    else:
        print(report)


if __name__ == "__main__":
    main()
