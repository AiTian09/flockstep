"""Minimal custom adapter. Score two charging stations using distance and delay."""

import argparse
from pathlib import Path

import numpy as np
import torch
from edge_marl import Schema
from edge_marl.format import export_model
from edge_marl.imitation import Trajectories, fit
from edge_marl.native import Observation, Runtime
from edge_marl.policy import Policy

# Widths and action IDs belong to the host. No C code changes are needed.
STATIONS = Schema(
    "charger-v1",
    ("battery_centered",),
    ("unused",),
    ("wait", "distance_centered", "queue_centered"),
    max_peers=0,
    max_options=3,
)


def samples(n, seed, *, centered=True):
    # Generate independent examples in physical fractions, then scale the inputs.
    rng = torch.Generator().manual_seed(seed)
    own = torch.rand(n, 1, 1, generator=rng)
    options = torch.rand(n, 1, 2, 3, generator=rng)
    options[..., 0] = 0  # reserved for the implicit wait option
    legal = torch.rand(n, 1, 2, generator=rng) > 0.15
    cost = 0.6 * options[..., 1] + 0.4 * options[..., 2]
    cheapest = 1 + cost.masked_fill(~legal, torch.inf).argmin(-1)
    # Labels index the submitted candidates from one. Label zero means wait.
    labels = torch.where((own[..., 0] < 0.5) & legal.any(-1), cheapest, 0)
    if centered:
        own = 2 * own - 1
        options[..., 1:] = 2 * options[..., 1:] - 1
    return Trajectories(
        own,
        torch.empty(n, 1, 0, 1),
        torch.empty(n, 1, 0, dtype=torch.bool),
        options,
        legal,
        torch.ones(n, 1, 1),
        labels,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/charger.emrl"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(455)
    policy = Policy(STATIONS)
    fit(policy, samples(4096, 870), steps=360, batch=64, seed=901)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    export_model(policy, args.output)

    # Send the same observations to the C library. The response uses host IDs.
    data = samples(2048, 70123)
    keys = np.array([17, 42], dtype=np.uint32)
    rows = [
        Observation(
            i,
            x[0].numpy(),
            np.empty((0, 1)),
            np.empty(0, dtype=int),
            o[0].numpy(),
            keys,
            mask[0].numpy(),
        )
        for i, (x, o, mask) in enumerate(zip(data.own, data.options, data.legal))
    ]
    with Runtime(args.library, args.output, STATIONS, len(rows)) as runtime:
        decisions = runtime.step(0, rows)
    expected = np.array([0, *keys])[data.actions[:, 0].numpy()]
    chosen = np.array([decision.action for decision in decisions])
    rank = (expected != 0) & data.legal[:, 0].all(-1).numpy()
    print(f"Schema 0x{STATIONS.identifier:016x}")
    print(f"All actions: {np.mean(chosen == expected):.2%}")
    print(f"Wait or charge: {np.mean((chosen == 0) == (expected == 0)):.2%}")
    print(f"Choose between two open stations: {np.mean(chosen[rank] == expected[rank]):.2%}")


if __name__ == "__main__":
    main()
