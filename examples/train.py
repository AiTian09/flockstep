"""Generate original synthetic trajectories and train small CPU policies."""

import argparse
from pathlib import Path

import numpy as np
import torch
from edge_marl.format import export_model
from edge_marl.imitation import Trajectories, fit
from edge_marl.policy import Policy

from .worlds import WORLDS


def demonstrations(scenario, worlds, seed, window=5):
    rng = np.random.default_rng(seed)
    chunks = []
    for agents in range(1, 5):
        world = scenario(worlds, agents, seed + agents)
        records = []
        for _ in range(world.horizon):
            frame = world.observe()
            # Mix in imperfect behavior. Labels always come from the expert.
            chosen = np.where(rng.random(world.shape) < 0.15, frame.greedy, frame.expert)
            chosen[:, world.t % world.period != 0] = 0
            records.append((*frame.inputs(), frame.expert))
            world.advance(chosen, frame)

        for i, period in enumerate(world.period):
            frames = records[::period]
            if len(frames) % window:
                raise ValueError("Choose a window that divides every local trajectory")
            arrays = [np.stack([item[:, i] for item in series], 1) for series in zip(*frames)]
            own, peers, visible, options, legal, action = arrays
            pad = 4 - agents
            peers = np.pad(peers, ((0, 0), (0, 0), (0, pad), (0, 0)))
            visible = np.pad(visible, ((0, 0), (0, 0), (0, pad)))
            dt = np.full((*action.shape, 1), period * 25000 / world.schema.period_us, np.float32)
            arrays = (own, peers, visible, options, legal, dt, action)
            chunks.append([a.reshape(-1, window, *a.shape[2:]) for a in arrays])
    data = Trajectories(*[torch.from_numpy(np.concatenate(col)) for col in zip(*chunks)])
    data.dt[:, 0] = 1  # each truncated window starts with a fresh memory
    return data


def train(name, args):
    torch.manual_seed(args.seed)
    scenario = WORLDS[name]
    demo = demonstrations(scenario, args.worlds, args.seed)
    actor = Policy(
        scenario.schema,
        refinement_steps=args.refinement_steps,
        relative_rank=args.relative_rank,
        rank_value=args.rank_value,
    )
    loss = fit(actor, demo, args.steps, args.batch, args.seed)
    path = args.output / f"{name}.emrl"
    export_model(actor, path)
    print(
        f"{name}: samples={demo.actions.numel()} updates={args.steps} "
        f"last_mean_ce={loss:.5f} bytes={path.stat().st_size} output={path}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=WORLDS)
    parser.add_argument("--steps", type=int, default=640)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--worlds", type=int, default=48)
    readout = parser.add_mutually_exclusive_group()
    readout.add_argument("--refinement-steps", type=int, choices=range(5), default=0)
    readout.add_argument("--relative-rank", action="store_true")
    readout.add_argument("--rank-value", action="store_true")
    parser.add_argument("--seed", type=int, default=7921)
    parser.add_argument("--output", type=Path, default=Path("artifacts/models"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for name in [args.scenario] if args.scenario else WORLDS:
        train(name, args)


if __name__ == "__main__":
    main()
